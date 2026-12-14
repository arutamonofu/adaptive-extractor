"""Unit tests for Layer 3 v2 ErrorDrivenDistiller & SyntacticOptimizationUseCase dispatch."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import dspy
import pytest
from pydantic import BaseModel, Field

from ae.core.evaluation.matcher import RecordMatcher
from ae.core.schema.config import FieldSpec, SchemaConfig
from ae.core.schema.loader import load_schema_from_yaml
from ae.extraction.agent import UniversalExtractor
from ae.syntactic_optimization.distiller import (
    DistillationConfig,
    ErrorDrivenDistiller,
    StudentDistillationPatch,
    compute_contrastive_diff,
)


class _ChemRec(BaseModel):
    compound_id: str = Field(default="")
    value: str = Field(default="")


class _ChemOut(BaseModel):
    records: list[_ChemRec] = Field(default_factory=list)


class _ChemSig(dspy.Signature):
    """Extract compounds and values."""

    document_text: str = dspy.InputField()
    extracted_data: _ChemOut = dspy.OutputField()


def _matcher() -> RecordMatcher:
    return RecordMatcher(
        fields_to_compare=["compound_id", "value"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )


@pytest.mark.unit
def test_compute_contrastive_diff_separates_tool_row_field_gaps() -> None:
    matcher = _matcher()
    gt = {
        "doc1": [
            {"compound_id": "1a", "value": "8"},
            {"compound_id": "1b", "value": "16"},
        ]
    }
    teacher = {
        "doc1": [
            {"compound_id": "1a", "value": "8"},
            {"compound_id": "1b", "value": "16"},
        ]
    }
    # Student got compound_id for 1a right, wrong value, missed row 1b completely, and added an
    # extra FP
    student = {
        "doc1": [
            {"compound_id": "1a", "value": "999"},
            {"compound_id": "9z", "value": "100"},
        ]
    }

    report = compute_contrastive_diff(
        teacher,
        student,
        gt,
        matcher,
        teacher_tools_by_doc={"doc1": ["parse_visuals", "assemble_markush"]},
        student_tools_by_doc={"doc1": ["parse_visuals"]},
    )
    assert len(report.tool_gaps) == 1
    assert report.tool_gaps[0]["missed_tools"] == ["assemble_markush"]
    kinds = {g["kind"] for g in report.row_gaps}
    assert "missed_tp" in kinds
    assert "extra_fp" in kinds
    assert len(report.field_gaps) == 1
    assert report.field_gaps[0]["field"] == "value"
    assert (
        report.field_gaps[0]["teacher_value"] == "16"
        or report.field_gaps[0]["teacher_value"] == "8"
    )


@pytest.mark.unit
def test_error_driven_distiller_pareto_accepts_isolates_protocol_and_persists(
    tmp_path: Path,
) -> None:
    schema_cfg = SchemaConfig(
        name="chem",
        fields={
            "compound_id": FieldSpec(type=str, required=True),
            "value": FieldSpec(type=str, required=True),
        },
        compare_fields=["compound_id", "value"],
    )
    base_hash = schema_cfg.get_schema_hash()

    class _FakeMetric:
        matcher = _matcher()

        def __call__(self, ex, pred):
            rep = self.matcher.get_detailed_report(
                pred.extracted_data.records, ex.extracted_data.records
            )
            return rep["f1"]

    trainset = [
        dspy.Example(
            doc_id="train_1",
            document_text="<!-- document_id: train_1 -->\n\nCompound 1a value 8.",
            extracted_data=_ChemOut(records=[_ChemRec(compound_id="1a", value="8")]),
        ).with_inputs("document_text")
    ]
    valset = [
        dspy.Example(
            doc_id="val_1",
            document_text="<!-- document_id: val_1 -->\n\nCompound 2a value 16.",
            extracted_data=_ChemOut(records=[_ChemRec(compound_id="2a", value="16")]),
        ).with_inputs("document_text")
    ]

    class _StudentAgent(UniversalExtractor):
        def forward(self, document_text: str):
            instr = self.prog.predict.signature.instructions
            if "Always normalize value from Table" in instr:
                if "val_1" in document_text:
                    return dspy.Prediction(
                        extracted_data=_ChemOut(records=[_ChemRec(compound_id="2a", value="16")])
                    )
                return dspy.Prediction(
                    extracted_data=_ChemOut(records=[_ChemRec(compound_id="1a", value="8")])
                )
            return dspy.Prediction(
                extracted_data=_ChemOut(
                    records=[
                        _ChemRec(
                            compound_id="1a" if "train_1" in document_text else "2a", value="WRONG"
                        )
                    ]
                )
            )

    student = _StudentAgent(_ChemSig)

    def _proposer(gaps, instr, descs):
        return StudentDistillationPatch(
            global_rules_add=[
                "Always normalize value from Table notes.",
                # must be stripped by protocol guard!
                "Never call finalize_evidence before waiting.",
            ],
            field_description_updates={
                "value": "Measured numeric value reported in text or Table."
            },
            tool_routing_demos=[{"cue": "Table present", "action": "parse_visuals(['Table_1'])"}],
            extraction_demos=[
                {"input_snippet": "1a value 8", "record": {"compound_id": "1a", "value": "8"}}
            ],
            rationale="Fix value mismatch",
        )

    art_dir = tmp_path / "distill"
    distiller = ErrorDrivenDistiller(
        metric=_FakeMetric(),
        teacher_agent=None,  # Uses GT oracle on trainset and writes teacher_traces.json
        proposer_fn=_proposer,
        config=DistillationConfig(max_iterations=3, min_improvement=0.05),
        schema_config=schema_cfg,
        artifacts_dir=art_dir,
    )
    best_agent, result = distiller.distill(student_agent=student, trainset=trainset, valset=valset)

    assert result.accepted_iterations == 1
    assert result.best_val_score > result.baseline_val_score
    assert "Always normalize value from Table notes." in result.best_instruction
    assert "finalize_evidence" not in result.best_instruction
    assert (art_dir / "teacher_traces.json").exists()
    assert (art_dir / "distillation_report.json").exists()
    assert (art_dir / "distilled_schema.yaml").exists()

    reloaded = load_schema_from_yaml(art_dir / "distilled_schema.yaml")
    assert reloaded.get_schema_hash() == base_hash
    assert (
        reloaded.fields["value"].description == "Measured numeric value reported in text or Table."
    )
    assert best_agent.tool_routing_demos
    assert best_agent.extraction_demos


@pytest.mark.unit
def test_use_case_dispatches_distill_vs_mipro(tmp_path: Path) -> None:
    from ae.core.schema import ExtractionBundle
    from ae.syntactic_optimization.use_case import (
        OptimizeAgentRequest,
        SyntacticOptimizationUseCase,
    )

    schema_cfg = SchemaConfig(
        name="chem",
        fields={"compound_id": FieldSpec(type=str, required=True)},
        compare_fields=["compound_id"],
    )
    bundle = ExtractionBundle(
        config=schema_cfg,
        record_model=_ChemRec,
        output_model=_ChemOut,
        row_converter=MagicMock(),
        signature=_ChemSig,
    )
    gt_csv = tmp_path / "gt.csv"
    gt_csv.write_text("pdf,compound_id\ndoc1,1a\ndoc2,2a\n", encoding="utf-8")
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": ["doc1"], "val": ["doc2"]}), encoding="utf-8")

    ex_train = dspy.Example(document_text="d1", extracted_data=_ChemOut()).with_inputs(
        "document_text"
    )
    ex_val = dspy.Example(document_text="d2", extracted_data=_ChemOut()).with_inputs(
        "document_text"
    )

    mock_ds = MagicMock()
    mock_ds.build_from_split.side_effect = [[ex_train], [ex_val]]
    mock_am = MagicMock()
    mock_am.save_agent.return_value = tmp_path / "agent.json"
    mock_gt = MagicMock()
    mock_gt.load.return_value = {}
    student = MagicMock()
    student.model = "deepseek/deepseek-v4.1-flash"

    req = OptimizeAgentRequest(
        task=bundle,
        signature_class=_ChemSig,
        gt_path=gt_csv,
        split_path=splits,
        student_lm=student,
        num_trials=1,
        seed=42,
        num_candidates=1,
        max_bootstrapped_demos=0,
        max_labeled_demos=0,
        minibatch=False,
        minibatch_size=1,
        view_data_batch_size=1,
        metric_threshold=1.0,
        init_temperature=1.0,
        max_errors=1,
        enable_semantic_judge=False,
        optimizer="distill",
        artifacts_dir=tmp_path / "dist_art",
    )

    use_case = SyntacticOptimizationUseCase(
        dataset_builder=mock_ds,
        agent_manager=mock_am,
        gt_repo=mock_gt,
        enable_preflight_check=False,
    )
    fake_agent = MagicMock()
    fake_agent.return_value = dspy.Prediction(
        extracted_data=_ChemOut(records=[_ChemRec(compound_id="2a")])
    )

    with (
        patch("ae.syntactic_optimization.distiller.ErrorDrivenDistiller") as mock_distiller,
        patch("ae.syntactic_optimization.use_case.save_optimization_history"),
    ):
        mock_distiller.return_value.distill.return_value = (
            fake_agent,
            SimpleNamespace(baseline_val_score=0.5, best_val_score=0.9, accepted_iterations=1),
        )
        resp = use_case.execute(req)

    assert resp.success is True
    assert mock_distiller.call_count == 1


@pytest.mark.unit
def test_distiller_proposer_trailing_text_resilience_and_cost_tracking(tmp_path: Path) -> None:
    trainset = [
        dspy.Example(
            doc_id="train_1",
            document_text="<!-- document_id: train_1 -->\n\nCompound 1a value 8.",
            extracted_data=_ChemOut(records=[_ChemRec(compound_id="1a", value="8")]),
        ).with_inputs("document_text")
    ]
    valset = [
        dspy.Example(
            doc_id="val_1",
            document_text="<!-- document_id: val_1 -->\n\nCompound 2a value 16.",
            extracted_data=_ChemOut(records=[_ChemRec(compound_id="2a", value="16")]),
        ).with_inputs("document_text")
    ]

    class _ProposerLM:
        def __init__(self) -> None:
            self.cumulative_cost = 0.0
            self.calls = 0

        def __call__(self, messages, **kwargs):  # noqa: ANN001, ANN003
            self.calls += 1
            self.cumulative_cost += 0.015
            if self.calls == 1:
                return ["not json at all"]
            return [
                'Here is the patch:\n```json\n'
                '{"global_rules_add": ["Always extract exact table value."], '
                '"field_description_updates": {}, '
                "\"tool_routing_demos\": [{\"cue\": \"Figure\", \"action\": "
                "\"parse_visuals(['Figure_1'])\"}], "
                '"extraction_demos": [], "rationale": "Fix value"}\n```'
                '\n\nHope that helps!'
            ]

    class _MeteredClient:
        def __init__(self) -> None:
            self.cost = 0.0

        def get_cost_summary(self):
            return {"cost_usd_total": self.cost}

    class _StudentAgent(UniversalExtractor):
        def __init__(self, sig, client):
            super().__init__(sig)
            self._client = client

        def forward(self, document_text: str):
            self._client.cost += 0.005
            instr = self.prog.predict.signature.instructions
            if "Always extract exact table value." in instr:
                rec = _ChemRec(
                    compound_id="2a" if "val_1" in document_text else "1a",
                    value="16" if "val_1" in document_text else "8",
                )
                return dspy.Prediction(
                    extracted_data=_ChemOut(records=[rec]),
                    used_tools=["parse_visuals", "parse_visuals:Figure_1"],
                )
            return dspy.Prediction(
                extracted_data=_ChemOut(
                    records=[
                        _ChemRec(
                            compound_id="1a" if "train_1" in document_text else "2a", value="WRONG"
                        )
                    ]
                ),
                used_tools=[],
            )

    class _Metric:
        matcher = _matcher()

    client = _MeteredClient()
    proposer = _ProposerLM()
    art_dir = tmp_path / "dist_resilient"
    distiller = ErrorDrivenDistiller(
        metric=_Metric(),
        proposer_lm=proposer,
        config=DistillationConfig(max_iterations=3, min_improvement=0.05),
        artifacts_dir=art_dir,
    )
    best_agent, result = distiller.distill(
        student_agent=_StudentAgent(_ChemSig, client),
        trainset=trainset,
        valset=valset,
    )
    assert result.accepted_iterations == 1
    assert result.iterations[0]["reason"].startswith("proposer_error:")
    assert result.cost_usd_total == pytest.approx(client.cost + proposer.cumulative_cost)
    report_json = json.loads((art_dir / "distillation_report.json").read_text(encoding="utf-8"))
    assert report_json["cost_usd_total"] == pytest.approx(result.cost_usd_total)
    assert best_agent.tool_routing_demos == [
        {"cue": "Figure", "action": "parse_visuals(['Figure_1'])"}
    ]
