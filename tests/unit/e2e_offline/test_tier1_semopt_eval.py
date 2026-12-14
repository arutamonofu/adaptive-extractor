"""Tier 1 offline E2E tests for Semantic Optimization, Evaluation, and R7/R8 invariants.

Covers Features F1, F2, F3, F4, F16, F23, F24, F25 (semopt), and F26 (semopt/eval/R8)
with >= 5 distinct requirement-driven test cases per feature (>= 45 cases total).
All tests run 100% offline with zero paid LLM/VLM/API calls.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

import dspy
import pandas as pd
import pytest
from pydantic import BaseModel

from ae.core.config.settings import Settings
from ae.core.evaluation.gt_sync import sync_interim_gt_splits
from ae.core.evaluation.matcher import RecordMatcher
from ae.core.evaluation.metrics import TaskMetric
from ae.core.evaluation.runner import evaluate_extractions
from ae.core.evaluation.runner import main as evaluate_main
from ae.core.schema.validators import FieldValidatorSpec
from ae.semantic_optimization.cli import main as semopt_main
from ae.semantic_optimization.context import RunContext
from ae.semantic_optimization.graph import SemanticOptimizationGraph
from ae.semantic_optimization.hitl import (
    GTEditor,
    InteractiveConflictResolver,
    RulingsStore,
)
from ae.semantic_optimization.models import (
    ColumnInstructions,
    ConsolidatedColumnsOutput,
    ConsolidatedRowsOutput,
    ExpertRuling,
    FieldAnalysis,
    GeneralizedColumnsOutput,
    GeneralizedRowsOutput,
    NegativeColumnsOutput,
    NegativeFieldResult,
    NegativeRowsOutput,
    PositiveColumnsOutput,
    PositiveRowsOutput,
    PromptContradictionAuditOutput,
    PromptHarmonizationOutput,
    REConflict,
    ResidualColumnsOutput,
    ResolutionOption,
    RowAnalysis,
    RowInstructions,
)
from ae.semantic_optimization.signatures import (
    ColumnConsolidation,
    ColumnGeneralization,
    NegativeColumnAnalysis,
    NegativeRowAnalysis,
    PositiveColumnAnalysis,
    PositiveRowAnalysis,
    PromptContradictionAudit,
    PromptHarmonization,
    ResidualColumnAnalysis,
    ResidualNegativeRowAnalysis,
    ResidualPositiveRowAnalysis,
    RowConsolidation,
    RowGeneralization,
)
from ae.semantic_optimization.steps.consolidation import run_consolidation
from ae.semantic_optimization.steps.generalization import (
    parse_prompt_sections,
    replace_prompt_sections,
    run_generalization,
)
from ae.semantic_optimization.steps.negative_analysis import run_negative_analysis
from ae.semantic_optimization.steps.positive_analysis import run_positive_analysis
from ae.semantic_optimization.steps.residual_analysis import (
    _partition_items_by_row,
    run_residual_analysis,
)
from tests.unit.e2e_offline.conftest import (
    PROTECTED_AGENT_PATH,
    PROTECTED_AGENT_SHA256,
    build_isolated_config_dir,
    compute_file_sha256,
    make_fake_lm,
    make_fake_re_client,
    make_wide_schema_fields,
    render_schema_yaml,
    verify_protected_agent_untouched,
)

# ---------------------------------------------------------------------------
# Local Offline Test Helpers
# ---------------------------------------------------------------------------


def _make_run_context(
    *,
    task_name: str,
    doc_ids: List[str],
    gt_path: Path,
    ingestion_dir: Path,
    baseline_prompt_path: Path,
    schema_path: Path,
    re_client: Optional[Any] = None,
    teacher_lm: Optional[Any] = None,
    artifacts_dir: Optional[Path] = None,
    **kwargs: Any,
) -> RunContext:
    """Construct RunContext forwarding M3 optional kwargs safely when present."""
    sig_params = inspect.signature(RunContext.__init__).parameters
    init_kwargs: Dict[str, Any] = {
        "task_name": task_name,
        "doc_ids": doc_ids,
        "gt_path": gt_path,
        "ingestion_dir": ingestion_dir,
        "baseline_prompt_path": baseline_prompt_path,
        "schema_path": schema_path,
        "re_client": re_client,
        "teacher_lm": teacher_lm,
        "artifacts_dir": artifacts_dir,
    }
    deferred: Dict[str, Any] = {}
    for key, val in kwargs.items():
        if key in sig_params:
            init_kwargs[key] = val
        else:
            deferred[key] = val

    ctx = RunContext(**init_kwargs)
    for key, val in deferred.items():
        setattr(ctx, key, val)
    return ctx


def _make_field_analysis(
    field_name: str,
    *,
    row_id: str = "row_1",
    raw_text: str = "val",
    ground_truth: str = "val",
) -> FieldAnalysis:
    return FieldAnalysis(
        row_id=row_id,
        field_name=field_name,
        raw_text=raw_text,
        ground_truth=ground_truth,
        Semantic_Core=f"Core meaning of {field_name}",
        Analytical_Method="Not_Specified",
        System_Conditions="Not_Specified",
        Hierarchy_Level_class="Macro_System",
        Hierarchy_Level_description="Record-level attribute",
        Semantic_Binding_class="Syntax_Direct",
        Semantic_Binding_description="Directly stated in source text",
        Text_Precision_class="Exact_Value",
        Text_Precision_description="Exact literal value",
        Value_Multiplicity_class="Single_Instance",
        Value_Multiplicity_description="Single value per record",
        Transformation_description="Direct extraction",
        Suspected_Ingestion_Or_GT_Issue="None",
    )


def _make_row_analysis(row_id: str = "row_1") -> RowAnalysis:
    return RowAnalysis(
        row_id=row_id,
        Row_Instantiation_Trigger_class="Single_Entity",
        Row_Instantiation_Trigger_description="One record per target entity",
        Entity_System_Role_class="Target",
        Entity_System_Role_description="Primary target entity",
        Entity_Filtration_Boundary_class="Exhaustive_Set",
        Entity_Filtration_Boundary_description="Include all target entities",
    )


def _setup_minimal_semopt_workspace(
    tmp_path: Path,
    *,
    fields: Optional[Dict[str, Dict[str, Any]]] = None,
    rows_by_doc: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    doc_ids: Optional[List[str]] = None,
    baseline_text: Optional[str] = None,
    resume: bool = False,
    harmonize_prompt: bool = True,
    infer_schema_constraints: bool = False,
    teacher_lm: Optional[Any] = None,
    tier_4a_lm: Optional[Any] = None,
    re_client: Optional[Any] = None,
    extra_ctx_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build an isolated RunContext workspace with GT CSV, schema YAML, MDs, and config."""
    doc_ids = doc_ids or ["doc_01", "doc_02"]
    if fields is None:
        fields = {
            "record_id": {"type": "str", "required": False},
            "value": {"type": "str", "required": False},
        }
    field_names = list(fields.keys())
    schema_yaml = render_schema_yaml(
        "synth_task",
        {"fields": fields, "compare_fields": field_names},
    )
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        schema_yaml_text=schema_yaml,
        baseline_instruction_text=baseline_text
        or (
            "You are an information extraction assistant.\n\n"
            "---\n\n"
            "RECORD SELECTION\n\n"
            "Include ONLY records satisfying:\n"
            "- Extract all target records.\n\n"
            "---\n\n"
            + "\n\n---\n\n".join(
                f"{fname.upper()}\n\nInclude:\n- Extract {fname}." for fname in field_names
            )
        ),
    )

    data_dir = tmp_path / "data"
    gt_path = data_dir / "raw" / "ground_truth.csv"
    ingestion_dir = data_dir / "interim" / "ingestion"
    artifacts_dir = data_dir / "interim" / "semantic_optimization"

    gt_rows: List[Dict[str, Any]] = []
    for doc_idx, doc_id in enumerate(doc_ids, start=1):
        doc_rows = (rows_by_doc or {}).get(doc_id)
        if doc_rows is None:
            doc_rows = [{fname: f"{fname}_{doc_idx}" for fname in field_names}]
        for r in doc_rows:
            row_dict = {"pdf": f"{doc_id}.pdf"}
            for fname in field_names:
                row_dict[fname] = r.get(fname, f"{fname}_{doc_idx}")
            gt_rows.append(row_dict)

        doc_dir = ingestion_dir / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        (doc_dir / f"{doc_id}.md").write_text(
            f"<!-- document_id: {doc_id} -->\n\n# {doc_id}\n\n"
            f"Data: {json.dumps(doc_rows, ensure_ascii=False)}\n",
            encoding="utf-8",
        )

    pd.DataFrame(gt_rows).to_csv(gt_path, index=False)

    lm = teacher_lm or make_fake_lm("mock-4b")
    ctx_kwargs: Dict[str, Any] = {
        "task_name": "synth_task",
        "doc_ids": list(doc_ids),
        "gt_path": gt_path,
        "ingestion_dir": ingestion_dir,
        "baseline_prompt_path": cfg_dir / "baseline_instruction.txt",
        "schema_path": cfg_dir / "schema.yaml",
        "re_client": re_client or make_fake_re_client(),
        "teacher_lm": lm,
        "artifacts_dir": artifacts_dir,
        "resume": resume,
        "interactive": False,
        "harmonize_prompt": harmonize_prompt,
        "infer_schema_constraints": infer_schema_constraints,
        "generated_prompt_path": artifacts_dir / "generated_instruction.txt",
        "generated_schema_path": artifacts_dir / "generated_schema.yaml",
        "config_path": cfg_dir,
        "tier_4a_lm": tier_4a_lm,
    }
    if extra_ctx_kwargs:
        ctx_kwargs.update(extra_ctx_kwargs)

    ctx = _make_run_context(**ctx_kwargs)
    return {
        "ctx": ctx,
        "cfg_dir": cfg_dir,
        "gt_path": gt_path,
        "ingestion_dir": ingestion_dir,
        "artifacts_dir": artifacts_dir,
        "fields": field_names,
        "doc_ids": doc_ids,
        "lm": lm,
    }


def _seed_pos_neg_artifacts(ctx: RunContext, doc_ids: List[str], fields: List[str]) -> None:
    """Populate positive and negative row/column JSON artifacts for docs and fields."""
    for doc_idx, doc_id in enumerate(doc_ids, start=1):
        pos_row_path = ctx.artifacts.get_path("positive", "rows", f"{doc_id}.json")
        pos_row_path.parent.mkdir(parents=True, exist_ok=True)
        pos_row_path.write_text(
            PositiveRowsOutput(rows=[_make_row_analysis("row_1")]).model_dump_json(indent=2),
            encoding="utf-8",
        )

        neg_row_path = ctx.artifacts.get_path("negative", "rows", f"{doc_id}.json")
        neg_row_path.parent.mkdir(parents=True, exist_ok=True)
        neg_row_path.write_text(
            NegativeRowsOutput(gap_rows=[]).model_dump_json(indent=2),
            encoding="utf-8",
        )

        pos_col_path = ctx.artifacts.get_path("positive", "columns", f"{doc_id}_row_1.json")
        pos_col_path.parent.mkdir(parents=True, exist_ok=True)
        pos_col_path.write_text(
            PositiveColumnsOutput(
                fields=[
                    _make_field_analysis(
                        f, row_id="row_1", raw_text=f"{f}_{doc_idx}", ground_truth=f"{f}_{doc_idx}"
                    )
                    for f in fields
                ]
            ).model_dump_json(indent=2),
            encoding="utf-8",
        )

        neg_col_path = ctx.artifacts.get_path("negative", "columns", f"{doc_id}_row_1.json")
        neg_col_path.parent.mkdir(parents=True, exist_ok=True)
        neg_col_path.write_text(
            NegativeColumnsOutput(
                fields=[
                    NegativeFieldResult(row_id="row_1", field_name=f, candidates=[])
                    for f in fields
                ]
            ).model_dump_json(indent=2),
            encoding="utf-8",
        )


def _default_semopt_routes(
    fields: List[str],
    *,
    col_rule_prefix: str = "Extract",
    harmonized_override: Optional[str] = None,
) -> Dict[Any, Any]:
    """Build deterministic offline dspy.Predict routes for all semantic_optimization signatures."""

    def _pos_row(**kwargs: Any) -> Any:
        return SimpleNamespace(analysis=PositiveRowsOutput(rows=[_make_row_analysis("row_1")]))

    def _pos_col(**kwargs: Any) -> Any:
        import io

        df = pd.read_csv(io.StringIO(kwargs["target_gt_row"]))
        target_fields = [c for c in df.columns if c != "row_id"]
        out_fields: List[FieldAnalysis] = []
        for _, row in df.iterrows():
            r_id = str(row["row_id"])
            for f in target_fields:
                val = str(row[f]) if pd.notna(row[f]) else ""
                out_fields.append(
                    _make_field_analysis(f, row_id=r_id, raw_text=val, ground_truth=val)
                )
        return SimpleNamespace(analysis=PositiveColumnsOutput(fields=out_fields))

    def _neg_row(**kwargs: Any) -> Any:
        return SimpleNamespace(analysis=NegativeRowsOutput(gap_rows=[]))

    def _neg_col(**kwargs: Any) -> Any:
        import io

        df = pd.read_csv(io.StringIO(kwargs["target_gt_row"]))
        target_fields = [c for c in df.columns if c != "row_id"]
        out_fields = []
        for _, row in df.iterrows():
            r_id = str(row["row_id"])
            for f in target_fields:
                out_fields.append(NegativeFieldResult(row_id=r_id, field_name=f, candidates=[]))
        return SimpleNamespace(analysis=NegativeColumnsOutput(fields=out_fields))

    def _row_cons(**kwargs: Any) -> Any:
        return SimpleNamespace(
            consolidation=ConsolidatedRowsOutput(
                Row_Instantiation_Trigger_generalized="Extract one record per target entity",
                Entity_Role_and_Filtration_Policy="Target entities only",
            )
        )

    def _col_cons(**kwargs: Any) -> Any:
        f_name = kwargs["field_name"]
        return SimpleNamespace(
            consolidation=ConsolidatedColumnsOutput(
                Semantic_Core_generalized=f"Generalized core for {f_name}",
                Analytical_and_Binding_Policy=f"Direct binding for {f_name}",
            )
        )

    def _row_gen(**kwargs: Any) -> Any:
        return SimpleNamespace(
            generalization=GeneralizedRowsOutput(
                Row_Instantiation_Trigger_generalized="One record per target entity",
                Entity_Role_and_Filtration_Policy="Target entities only",
                Instructions=RowInstructions(
                    Row_Inclusion_Instructions=["Extract one record per target entity."],
                    Row_Exclusion_Instructions=["Exclude background calibration entries."],
                ),
            )
        )

    def _col_gen(**kwargs: Any) -> Any:
        f_name = kwargs["field_name"]
        return SimpleNamespace(
            generalization=GeneralizedColumnsOutput(
                Semantic_Core_generalized=f"Semantic core for {f_name}",
                Analytical_and_Binding_Policy=f"Binding policy for {f_name}",
                Instructions=ColumnInstructions(
                    Column_Inclusion_Instructions=[f"{col_rule_prefix} {f_name} accurately."],
                    Column_Exclusion_Instructions=[],
                    Transformation_Instructions=[],
                ),
            )
        )

    def _audit(**kwargs: Any) -> Any:
        return SimpleNamespace(audit=PromptContradictionAuditOutput(contradictions=[]))

    def _harmonize(**kwargs: Any) -> Any:
        text = harmonized_override if harmonized_override is not None else kwargs["draft_prompt"]
        return SimpleNamespace(
            harmonization=PromptHarmonizationOutput(
                harmonized_prompt=text,
                harmonization_notes=["No contradictions"],
            )
        )

    return {
        PositiveRowAnalysis: _pos_row,
        PositiveColumnAnalysis: _pos_col,
        NegativeRowAnalysis: _neg_row,
        NegativeColumnAnalysis: _neg_col,
        RowConsolidation: _row_cons,
        ColumnConsolidation: _col_cons,
        RowGeneralization: _row_gen,
        ColumnGeneralization: _col_gen,
        PromptContradictionAudit: _audit,
        PromptHarmonization: _harmonize,
        ResidualPositiveRowAnalysis: _pos_row,
        ResidualNegativeRowAnalysis: _neg_row,
        ResidualColumnAnalysis: lambda **kwargs: SimpleNamespace(
            analysis=ResidualColumnsOutput(positive_fields=[], negative_fields=[])
        ),
    }


# ===========================================================================
# F1: HITL KEEP_BASELINE & ruling hygiene (>= 5 cases)
# ===========================================================================


@pytest.mark.unit
def test_f1_keep_baseline_cleans_decision_text_of_raw_literals(tmp_path: Path) -> None:
    """F1.1: InteractiveConflictResolver(KEEP_BASELINE) strips raw literals from explanation."""
    raw_gt = tmp_path / "gt.csv"
    raw_gt.write_text("pdf,target_value\ndoc_01.pdf,19.5\n", encoding="utf-8")
    corr_gt = tmp_path / "corr_gt.csv"

    editor = GTEditor(source_gt_path=raw_gt, corrected_gt_path=corr_gt)
    store = RulingsStore(storage_path=tmp_path / "rulings.json")
    resolver = InteractiveConflictResolver(
        gt_editor=editor,
        rulings_store=store,
        interactive=False,
    )

    conflict = REConflict(
        conflict_id="conf_keep_baseline_01",
        scope="column:target_value",
        conflict_type="BASELINE_POLICY_CONFLICT",
        document_id="doc_01",
        row_id="row_1",
        raw_text_quote="19.5 mg/L",
        gt_value="19.5",
        conflicting_value_or_rule="19.5",
        explanation=(
            "In doc_01 row_1 Table 2, GT stores numeric 19.5 mg/L while baseline says "
            "keep raw measurement '19.5 mg/L'."
        ),
        options=[
            ResolutionOption(
                action_type="KEEP_BASELINE",
                label="Keep Baseline Prompt Rule",
                proposed_rule_or_value="",
            )
        ],
    )

    ruling, needs_recompute = resolver.resolve(conflict)
    assert needs_recompute is False
    assert ruling.action_type == "KEEP_BASELINE"
    assert ruling.decision_text.strip()
    assert "19.5" not in ruling.decision_text
    assert "doc_01" not in ruling.decision_text
    assert "row_1" not in ruling.decision_text
    assert "Table 2" not in ruling.decision_text


@pytest.mark.unit
def test_f1_format_rulings_only_policy_rules_filters_patches_and_literals(tmp_path: Path) -> None:
    """F1.2: format_rulings_for_prompt(only_policy_rules=True) drops patches and literals."""
    store = RulingsStore(storage_path=tmp_path / "rulings.json")
    store.add_ruling(
        ExpertRuling(
            conflict_id="r_policy_1",
            scope="rows",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="OVERRIDE_BASELINE",
            decision_text="Include all experimental measurements reported in primary tables.",
        )
    )
    store.add_ruling(
        ExpertRuling(
            conflict_id="r_policy_2",
            scope="column:target_value",
            conflict_type="CONDITIONAL_BRANCH_NEEDED",
            action_type="ADD_CONDITION",
            decision_text="Preserve inequality prefix when explicitly stated in the table cell.",
        )
    )
    store.add_ruling(
        ExpertRuling(
            conflict_id="r_patch_gt",
            scope="column:target_value",
            conflict_type="SUSPECTED_GT_ERROR",
            action_type="PATCH_GT_CELL",
            decision_text="Corrected GT [target_value] to '42.75'",
            document_id="doc_01",
            row_id="row_1",
            field_name="target_value",
        )
    )
    store.add_ruling(
        ExpertRuling(
            conflict_id="r_ignore_case",
            scope="column:target_value",
            conflict_type="SUSPECTED_INGESTION_DEFECT",
            action_type="IGNORE_CASE",
            decision_text="Ignored ingestion/GT case doc_01:row_2:target_value",
            document_id="doc_01",
            row_id="row_2",
            field_name="target_value",
        )
    )
    store.add_ruling(
        ExpertRuling(
            conflict_id="r_literal_keep",
            scope="column:target_value",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="KEEP_BASELINE",
            decision_text=(
                "Keep authoritative baseline prompt rule (ignore conflicting GT deviation): "
                "In doc_01 row_1, GT uses 42.75 mg/L whereas Table 3 reports 85.5 mg/L."
            ),
            document_id="doc_01",
            row_id="row_1",
            field_name="target_value",
        )
    )

    formatted = store.format_rulings_for_prompt("all", only_policy_rules=True)
    assert "Include all experimental measurements reported in primary tables." in formatted
    assert "Preserve inequality prefix when explicitly stated in the table cell." in formatted
    assert "PATCH_GT_CELL" not in formatted
    assert "IGNORE_CASE" not in formatted
    assert "Corrected GT" not in formatted
    assert "42.75" not in formatted
    assert "85.5" not in formatted
    assert "doc_01:row_2" not in formatted


@pytest.mark.unit
def test_f1_run_consolidation_passes_only_policy_rules_true(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F1.3: run_consolidation injects only policy rules (only_policy_rules=True)."""
    ws = _setup_minimal_semopt_workspace(tmp_path)
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])

    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="row_pol",
            scope="rows",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="OVERRIDE_BASELINE",
            decision_text="Extract one record per distinct experimental run.",
        )
    )
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="row_patch",
            scope="rows",
            conflict_type="SUSPECTED_GT_ERROR",
            action_type="PATCH_GT_DROP_ROW",
            decision_text="Dropped row_99 for doc_01",
            document_id="doc_01",
            row_id="row_99",
        )
    )
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="col_pol",
            scope="column:record_id",
            conflict_type="CONDITIONAL_BRANCH_NEEDED",
            action_type="ADD_CONDITION",
            decision_text="Normalize compound identifiers without surrounding brackets.",
        )
    )
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="col_patch",
            scope="column:record_id",
            conflict_type="SUSPECTED_GT_ERROR",
            action_type="PATCH_GT_CELL",
            decision_text="Corrected GT [record_id] to 'CMP-123'",
            document_id="doc_01",
            row_id="row_1",
            field_name="record_id",
        )
    )

    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))
    with dspy.context(lm=ws["lm"]):
        run_consolidation(ctx)

    row_rulings_in = router.calls_by_signature["RowConsolidation"][0]["kwargs"]["expert_rulings"]
    assert "Extract one record per distinct experimental run." in row_rulings_in
    assert "Dropped row_99" not in row_rulings_in

    col_calls = [
        c for c in router.calls_by_signature["ColumnConsolidation"]
        if c["kwargs"]["field_name"] == "record_id"
    ]
    assert len(col_calls) == 1
    col_rulings_in = col_calls[0]["kwargs"]["expert_rulings"]
    assert "Normalize compound identifiers without surrounding brackets." in col_rulings_in
    assert "CMP-123" not in col_rulings_in


@pytest.mark.unit
def test_f1_run_generalization_passes_only_policy_rules_true(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F1.4: run_generalization passes only_policy_rules=True for rows and column scopes."""
    ws = _setup_minimal_semopt_workspace(tmp_path)
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])

    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="gen_row_pol",
            scope="rows",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="GENERALIZE",
            decision_text="Separate control runs from target entries.",
        )
    )
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="gen_row_ign",
            scope="rows",
            conflict_type="SUSPECTED_INGESTION_DEFECT",
            action_type="IGNORE_INGESTION_DEFECT",
            decision_text="Ignored ingestion/GT case doc_01:row_7:",
            document_id="doc_01",
            row_id="row_7",
        )
    )
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="gen_col_pol",
            scope="column:value",
            conflict_type="ADD_CONDITION" if False else "CONDITIONAL_BRANCH_NEEDED",
            action_type="ADD_CONDITION",
            decision_text="Retain original decimal precision when converting units.",
        )
    )
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="gen_col_patch",
            scope="column:value",
            conflict_type="SUSPECTED_GT_ERROR",
            action_type="PATCH_GT_CELL",
            decision_text="Corrected GT [value] to '98.765'",
            document_id="doc_01",
            row_id="row_1",
            field_name="value",
        )
    )

    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))
    with dspy.context(lm=ws["lm"]):
        run_generalization(ctx)

    row_gen_rulings = router.calls_by_signature["RowGeneralization"][0]["kwargs"]["expert_rulings"]
    assert "Separate control runs from target entries." in row_gen_rulings
    assert "doc_01:row_7" not in row_gen_rulings

    val_calls = [
        c for c in router.calls_by_signature["ColumnGeneralization"]
        if c["kwargs"]["field_name"] == "value"
    ]
    assert len(val_calls) == 1
    col_gen_rulings = val_calls[0]["kwargs"]["expert_rulings"]
    assert "Retain original decimal precision when converting units." in col_gen_rulings
    assert "98.765" not in col_gen_rulings


@pytest.mark.unit
def test_f1_find_matching_ruling_cross_doc_topic_overlap_and_separation(tmp_path: Path) -> None:
    """F1.5: find_matching_ruling matches overlapping topics across docs & separates others."""
    store = RulingsStore(storage_path=tmp_path / "rulings.json")
    store.add_ruling(
        ExpertRuling(
            conflict_id="c_unit_doc1",
            scope="column:value",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="KEEP_BASELINE",
            decision_text="Preserve unit conversion scaling notation across tables.",
            document_id="doc_01",
            row_id="row_1",
            field_name="value",
        )
    )

    overlapping_other_doc = REConflict(
        conflict_id="c_unit_doc2_new_id",
        scope="column:value",
        conflict_type="BASELINE_POLICY_CONFLICT",
        document_id="doc_02",
        row_id="row_4",
        conflicting_value_or_rule="Unit conversion scaling notation differs in Table 2",
        explanation="Conflict about unit conversion scaling notation across tables",
    )
    distinct_other_doc = REConflict(
        conflict_id="c_taxonomy_doc3_new_id",
        scope="column:value",
        conflict_type="BASELINE_POLICY_CONFLICT",
        document_id="doc_03",
        row_id="row_2",
        conflicting_value_or_rule="Italicized taxonomic strain abbreviation format",
        explanation="Organism strain nomenclature formatting differs from baseline",
    )

    matched = store.find_matching_ruling(overlapping_other_doc)
    assert matched is not None
    assert matched.conflict_id == "c_unit_doc1"
    assert store.find_matching_ruling(distinct_other_doc) is None


# ===========================================================================
# F2: Prompt scoping, deduplication & audit order (>= 5 cases)
# ===========================================================================


@pytest.mark.unit
def test_f2_expert_rulings_scoped_to_target_column_and_deduplicated(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F2.1: EXPERT RULINGS passed to ColumnGeneralization are column-scoped and deduplicated."""
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        fields={
            "col_a": {"type": "str", "required": False},
            "col_b": {"type": "str", "required": False},
        },
    )
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])

    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="r_a1",
            scope="column:col_a",
            conflict_type="CONDITIONAL_BRANCH_NEEDED",
            action_type="ADD_CONDITION",
            decision_text="Extract col_a verbatim without rounding.",
        )
    )
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="r_a2_dup",
            scope="column:col_a",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="KEEP_BASELINE",
            decision_text="Extract col_a verbatim without rounding.",
        )
    )
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="r_b1",
            scope="column:col_b",
            conflict_type="CONDITIONAL_BRANCH_NEEDED",
            action_type="ADD_CONDITION",
            decision_text="Convert col_b values to standard units.",
        )
    )

    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))
    with dspy.context(lm=ws["lm"]):
        run_generalization(ctx)

    col_a_call = [
        c for c in router.calls_by_signature["ColumnGeneralization"]
        if c["kwargs"]["field_name"] == "col_a"
    ][0]
    col_a_rulings = col_a_call["kwargs"]["expert_rulings"]
    assert "Extract col_a verbatim without rounding." in col_a_rulings
    assert col_a_rulings.count("Extract col_a verbatim without rounding.") == 1
    assert "Convert col_b values to standard units." not in col_a_rulings


@pytest.mark.unit
def test_f2_column_generalization_forbids_copying_global_record_constraints() -> None:
    """F2.2: ColumnGeneralization signature/prompt forbids copying global_record_constraints."""
    doc_text = (ColumnGeneralization.__doc__ or "").lower()
    field_info = ColumnGeneralization.model_fields["global_record_constraints"]
    field_desc = str(getattr(field_info, "json_schema_extra", {}).get("desc", "") or "").lower()
    if not field_desc:
        field_desc = str(getattr(field_info, "description", "") or "").lower()

    assert "global_record_constraints" in doc_text
    assert any(
        phrase in doc_text
        for phrase in (
            "do not copy",
            "never copy",
            "must not copy",
            "forbid",
            "do not repeat",
            "never repeat",
            "must not repeat",
            "do not duplicate",
        )
    ) or "read-only" in field_desc


@pytest.mark.unit
def test_f2_prompt_harmonization_does_not_multiply_rules_across_iterations(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F2.3: PromptHarmonization preserves single-copy rules without multiplication."""
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        fields={
            "col_a": {"type": "str", "required": False},
            "col_b": {"type": "str", "required": False},
        },
        resume=True,
    )
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="r_global",
            scope="rows",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="OVERRIDE_BASELINE",
            decision_text="SINGLE_COPY_GLOBAL_POLICY_RULE",
        )
    )

    routes = _default_semopt_routes(ws["fields"])
    router = dspy_predict_router(routes)

    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 1
        run_generalization(ctx)
        prompt_iter1 = ctx.generated_prompt_path.read_text(encoding="utf-8")

        ctx.current_iteration = 2
        run_generalization(ctx, changed_scopes={"column:col_a"})
        prompt_iter2 = ctx.generated_prompt_path.read_text(encoding="utf-8")

    assert router.calls_by_signature["PromptHarmonization"]
    assert prompt_iter1.count("SINGLE_COPY_GLOBAL_POLICY_RULE") == 1
    assert prompt_iter2.count("SINGLE_COPY_GLOBAL_POLICY_RULE") == 1
    assert prompt_iter2.count("Extract col_b accurately.") == 1


@pytest.mark.unit
def test_f2_locked_sections_substituted_before_prompt_contradiction_audit(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F2.4: locked_sections are substituted BEFORE PromptContradictionAudit runs."""
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        fields={
            "col_a": {"type": "str", "required": False},
            "col_b": {"type": "str", "required": False},
        },
        resume=True,
    )
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])

    # Iter 1 produces harmonized candidate_prompt.txt with a specific locked COL_B section
    iter1_prompt = (
        "Preamble text.\n\n---\n\n"
        "RECORD SELECTION\n\nInclude ONLY records satisfying:\n- Extract all.\n\n---\n\n"
        "COL_A\n\nInclude:\n- Iter 1 col_a rule.\n\n---\n\n"
        "COL_B\n\nInclude:\n- LOCKED_COL_B_HARMONIZED_RULE.\n"
    )
    routes_iter1 = _default_semopt_routes(ws["fields"], harmonized_override=iter1_prompt)
    dspy_predict_router(routes_iter1)

    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 1
        run_generalization(ctx)

    # Iter 2: col_b is NOT in changed_scopes, so COL_B must be locked from iter 1
    # BEFORE PromptContradictionAudit inspects draft_prompt.
    routes_iter2 = _default_semopt_routes(ws["fields"], col_rule_prefix="DraftNew")
    router2 = dspy_predict_router(routes_iter2)

    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 2
        run_generalization(ctx, changed_scopes={"column:col_a"})

    audit_calls = router2.calls_by_signature.get("PromptContradictionAudit", [])
    assert len(audit_calls) == 1
    audited_draft = audit_calls[0]["kwargs"]["draft_prompt"]
    assert "LOCKED_COL_B_HARMONIZED_RULE" in audited_draft
    assert "DraftNew col_b accurately." not in audited_draft


@pytest.mark.unit
def test_f2_parse_and_replace_prompt_sections_preserves_separators_and_headers() -> None:
    """F2.5: parse_prompt_sections and replace_prompt_sections preserve headers/separators."""
    target = (
        "System preamble.\n\n---\n\n"
        "EXPERT RULINGS\n\n- Keep units.\n\n---\n\n"
        "RECORD SELECTION\n\nInclude ONLY records satisfying:\n- Target rows.\n\n---\n\n"
        "VALUE\n\nInclude:\n- Old value rule.\n\n---\n\n"
        "UNIT\n\nInclude:\n- Keep original unit.\n\n---\n\n"
        "REASONING STYLE\n\nThink step by step.\n"
    )
    reference = (
        "System preamble.\n\n---\n\n"
        "VALUE\n\nInclude:\n- Rolled back value rule.\n\n---\n\n"
        "UNIT\n\nInclude:\n- Should NOT overwrite unit.\n"
    )

    parsed = parse_prompt_sections(target)
    keys = [k for k, _ in parsed]
    assert keys == [
        "PREAMBLE",
        "EXPERT RULINGS",
        "RECORD SELECTION",
        "VALUE",
        "UNIT",
        "REASONING STYLE",
    ]

    replaced = replace_prompt_sections(target, reference, ["value"])
    assert "---" in replaced
    assert "Rolled back value rule." in replaced
    assert "Old value rule." not in replaced
    assert "Keep original unit." in replaced
    assert "Should NOT overwrite unit." not in replaced
    assert "REASONING STYLE" in replaced


# ===========================================================================
# F3: _should_continue early-stop gate (>= 5 cases)
# ===========================================================================


@pytest.mark.unit
def test_f3_should_continue_iter1_active2_high_f1_does_not_early_stop(tmp_path: Path) -> None:
    """F3.1: With min_train_docs=6, iter 1 (active=2) and F1=0.99 must continue."""
    train_ids = [f"doc_{i:02d}" for i in range(1, 7)]
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        doc_ids=train_ids,
        extra_ctx_kwargs={
            "initial_docs": 2,
            "step_size": 2,
            "min_train_docs": 6,
            "strict_f1_threshold": 0.90,
        },
    )
    graph = SemanticOptimizationGraph(
        context=ws["ctx"],
        train_doc_ids=train_ids,
        val_doc_ids=["doc_06"],
        f1_threshold=0.95,
        initial_docs=2,
        step_size=2,
    )
    state = {
        "current_iteration": 1,
        "train_doc_ids": train_ids,
        "active_doc_ids": train_ids[:2],
        "val_f1_history": [0.99],
        "best_strict_f1": 0.99,
        "f1_threshold": 0.95,
        "context": ws["ctx"],
    }
    assert graph._should_continue(state) == "next_iteration"


@pytest.mark.unit
def test_f3_should_continue_iter2_active4_high_f1_does_not_early_stop(tmp_path: Path) -> None:
    """F3.2: With min_train_docs=6, iter 2 (active=4) and F1=0.99 must continue."""
    train_ids = [f"doc_{i:02d}" for i in range(1, 7)]
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        doc_ids=train_ids,
        extra_ctx_kwargs={
            "initial_docs": 2,
            "step_size": 2,
            "min_train_docs": 6,
            "strict_f1_threshold": 0.90,
        },
    )
    graph = SemanticOptimizationGraph(
        context=ws["ctx"],
        train_doc_ids=train_ids,
        val_doc_ids=["doc_06"],
        f1_threshold=0.95,
        initial_docs=2,
        step_size=2,
    )
    state = {
        "current_iteration": 2,
        "train_doc_ids": train_ids,
        "active_doc_ids": train_ids[:4],
        "val_f1_history": [0.98, 0.99],
        "best_strict_f1": 0.99,
        "f1_threshold": 0.95,
        "context": ws["ctx"],
    }
    assert graph._should_continue(state) == "next_iteration"


@pytest.mark.unit
def test_f3_should_continue_iter3_active6_low_strict_f1_does_not_early_stop(tmp_path: Path) -> None:
    """F3.3: active=6 with semantic F1 >= threshold but low strict_f1 must NOT early-stop."""
    train_ids = [f"doc_{i:02d}" for i in range(1, 9)]
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        doc_ids=train_ids,
        extra_ctx_kwargs={
            "initial_docs": 2,
            "step_size": 2,
            "min_train_docs": 6,
            "strict_f1_threshold": 0.90,
        },
    )
    graph = SemanticOptimizationGraph(
        context=ws["ctx"],
        train_doc_ids=train_ids,
        val_doc_ids=["doc_08"],
        f1_threshold=0.95,
        initial_docs=2,
        step_size=2,
    )
    state = {
        "current_iteration": 3,
        "train_doc_ids": train_ids,
        "active_doc_ids": train_ids[:6],
        "val_f1_history": [0.85, 0.91, 0.99],
        "best_strict_f1": 0.65,
        "f1_threshold": 0.95,
        "context": ws["ctx"],
    }
    assert graph._should_continue(state) == "next_iteration"


@pytest.mark.unit
def test_f3_should_continue_iter3_active6_high_strict_f1_triggers_early_stop(
    tmp_path: Path,
) -> None:
    """F3.4: Satisfying BOTH min_train_docs=6 and strict_f1 >= threshold triggers early_stop."""
    train_ids = [f"doc_{i:02d}" for i in range(1, 9)]
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        doc_ids=train_ids,
        extra_ctx_kwargs={
            "initial_docs": 2,
            "step_size": 2,
            "min_train_docs": 6,
            "strict_f1_threshold": 0.90,
        },
    )
    graph = SemanticOptimizationGraph(
        context=ws["ctx"],
        train_doc_ids=train_ids,
        val_doc_ids=["doc_08"],
        f1_threshold=0.95,
        initial_docs=2,
        step_size=2,
    )
    state = {
        "current_iteration": 3,
        "train_doc_ids": train_ids,
        "active_doc_ids": train_ids[:6],
        "val_f1_history": [0.90, 0.93, 0.99],
        "best_strict_f1": 0.96,
        "f1_threshold": 0.95,
        "context": ws["ctx"],
    }
    assert graph._should_continue(state) == "early_stop"

    fin_out = graph._finalize(
        {
            **state,
            "val_doc_ids": ["doc_08"],
            "best_f1": 0.99,
            "best_prompt": "Prompt",
            "best_iteration": 3,
            "raw_val_f1_history": [0.90, 0.93, 0.99],
        }
    )
    assert fin_out["early_stopped"] is True


@pytest.mark.unit
def test_f3_graph_run_e2e_processes_all_6_train_docs_before_early_stop(
    tmp_path: Path,
    dspy_predict_router: Any,
    fake_re_client_factory: Any,
) -> None:
    """F3.5: SemanticOptimizationGraph.run() processes all 6 train docs before early-stopping."""
    all_docs = [f"doc_{i:02d}" for i in range(1, 9)]
    train_ids = all_docs[:6]
    val_ids = all_docs[6:7]

    records_by_doc = {
        doc_id: [{"record_id": f"record_id_{idx}", "value": f"value_{idx}"}]
        for idx, doc_id in enumerate(all_docs, start=1)
    }
    re_client = fake_re_client_factory(records_by_doc=records_by_doc)
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        doc_ids=all_docs,
        rows_by_doc=records_by_doc,
        re_client=re_client,
        extra_ctx_kwargs={
            "initial_docs": 2,
            "step_size": 2,
            "min_train_docs": 6,
            "strict_f1_threshold": 0.90,
            "enable_semantic_judge": False,
        },
    )
    dspy_predict_router(_default_semopt_routes(ws["fields"]))

    graph = SemanticOptimizationGraph(
        context=ws["ctx"],
        train_doc_ids=train_ids,
        val_doc_ids=val_ids,
        f1_threshold=0.95,
        initial_docs=2,
        step_size=2,
    )
    with dspy.context(lm=ws["lm"]):
        final_state = graph.run()

    assert final_state["current_iteration"] == 3
    assert final_state["active_doc_ids"] == train_ids
    assert final_state["early_stopped"] is True
    assert len(final_state["val_f1_history"]) == 3


# ===========================================================================
# F4: Generalization cache keys (>= 5 cases)
# ===========================================================================


@pytest.mark.unit
def test_f4_run_generalization_cache_hit_when_inputs_unchanged(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F4.1: run_generalization hits cache on resume=True when inputs are unchanged."""
    ws = _setup_minimal_semopt_workspace(tmp_path, resume=True)
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])
    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))

    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 1
        run_generalization(ctx)
        row_calls_first = len(router.calls_by_signature["RowGeneralization"])
        col_calls_first = len(router.calls_by_signature["ColumnGeneralization"])
        assert row_calls_first == 1
        assert col_calls_first == len(ws["fields"])

        run_generalization(ctx)
        assert len(router.calls_by_signature["RowGeneralization"]) == row_calls_first
        assert len(router.calls_by_signature["ColumnGeneralization"]) == col_calls_first


@pytest.mark.unit
def test_f4_changing_consolidated_policy_invalidates_generalization_cache(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F4.2: Modifying consolidated_policy invalidates generalization cache & recomputes."""
    ws = _setup_minimal_semopt_workspace(tmp_path, resume=True)
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])
    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))

    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 1
        run_generalization(ctx)
        col_calls_after_first = len(router.calls_by_signature["ColumnGeneralization"])

        col_cons_path = ctx.artifacts.get_path(
            "consolidation", "columns", "value.json", iteration=1
        )
        updated_policy = ConsolidatedColumnsOutput(
            Semantic_Core_generalized="UPDATED_POLICY_CORE_V2",
            Analytical_and_Binding_Policy="UPDATED_POLICY_BINDING_V2",
        )
        col_cons_path.write_text(updated_policy.model_dump_json(indent=2), encoding="utf-8")

        run_generalization(ctx)

    col_calls = router.calls_by_signature["ColumnGeneralization"]
    assert len(col_calls) > col_calls_after_first
    assert any(
        "UPDATED_POLICY_CORE_V2" in c["kwargs"].get("consolidated_policy", "")
        for c in col_calls[col_calls_after_first:]
    )


@pytest.mark.unit
def test_f4_changing_signature_hash_invalidates_generalization_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dspy_predict_router: Any,
) -> None:
    """F4.3: Changing generalization/harmonization signature invalidates cache."""
    ws = _setup_minimal_semopt_workspace(tmp_path, resume=True)
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])
    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))

    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 1
        run_generalization(ctx)
        col_calls_1 = len(router.calls_by_signature["ColumnGeneralization"])
        harm_calls_1 = len(router.calls_by_signature["PromptHarmonization"])

        monkeypatch.setattr(
            ColumnGeneralization,
            "__doc__",
            (ColumnGeneralization.__doc__ or "") + "\n# signature-version-bump-test",
        )
        monkeypatch.setattr(
            PromptHarmonization,
            "__doc__",
            (PromptHarmonization.__doc__ or "") + "\n# signature-version-bump-test",
        )

        run_generalization(ctx)

    assert len(router.calls_by_signature["ColumnGeneralization"]) > col_calls_1
    assert len(router.calls_by_signature["PromptHarmonization"]) > harm_calls_1


@pytest.mark.unit
def test_f4_rows_hitl_update_recomputes_column_artifacts_cleanly(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F4.4: A 'rows' HITL update invalidates/recomputes column:* artifacts."""
    ws = _setup_minimal_semopt_workspace(tmp_path, resume=True)
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])
    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))

    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 1
        run_generalization(ctx)
        col_calls_iter1 = len(router.calls_by_signature["ColumnGeneralization"])

        # Add a new rows-scoped HITL policy ruling and run iter 2 with changed_scopes={"rows"}
        ctx.rulings_store.add_ruling(
            ExpertRuling(
                conflict_id="rows_hitl_new",
                scope="rows",
                conflict_type="BASELINE_POLICY_CONFLICT",
                action_type="OVERRIDE_BASELINE",
                decision_text="NEW_ROWS_HITL_GLOBAL_CONSTRAINT",
            )
        )
        ctx.current_iteration = 2
        run_generalization(ctx, changed_scopes={"rows"})

    new_col_calls = router.calls_by_signature["ColumnGeneralization"][col_calls_iter1:]
    assert len(new_col_calls) == len(ws["fields"])
    assert all(
        "NEW_ROWS_HITL_GLOBAL_CONSTRAINT" in c["kwargs"].get("global_record_constraints", "")
        for c in new_col_calls
    )


@pytest.mark.unit
def test_f4_recomputing_columns_json_updates_sha256_sidecars(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F4.5: Recomputing columns/*.json updates .sha256 sidecars accurately."""
    ws = _setup_minimal_semopt_workspace(tmp_path, resume=True)
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])
    routes = _default_semopt_routes(ws["fields"])
    base_col_gen = routes[ColumnGeneralization]

    def _sidecar_aware_col_gen(**kwargs: Any) -> Any:
        if "SIDECAR_UPDATE_CORE" in kwargs.get("consolidated_policy", ""):
            f_name = kwargs["field_name"]
            return SimpleNamespace(
                generalization=GeneralizedColumnsOutput(
                    Semantic_Core_generalized=f"Updated semantic core for {f_name}",
                    Analytical_and_Binding_Policy=f"Updated binding policy for {f_name}",
                    Instructions=ColumnInstructions(
                        Column_Inclusion_Instructions=[f"Extract updated {f_name} accurately."],
                        Column_Exclusion_Instructions=[],
                        Transformation_Instructions=[],
                    ),
                )
            )
        return base_col_gen(**kwargs)

    routes[ColumnGeneralization] = _sidecar_aware_col_gen
    router = dspy_predict_router(routes)

    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 1
        run_generalization(ctx)
        col_calls_before = len(router.calls_by_signature["ColumnGeneralization"])

        col_json_path = ctx.artifacts.get_path(
            "generalization", "columns", "value.json", iteration=1
        )
        sha_sidecar = col_json_path.with_suffix(".json.sha256")
        assert col_json_path.exists()
        assert sha_sidecar.exists()
        content_before = col_json_path.read_text(encoding="utf-8")
        digest_before = sha_sidecar.read_text(encoding="utf-8").strip()
        assert len(digest_before) == 64

        col_cons_path = ctx.artifacts.get_path(
            "consolidation", "columns", "value.json", iteration=1
        )
        col_cons_path.write_text(
            ConsolidatedColumnsOutput(
                Semantic_Core_generalized="SIDECAR_UPDATE_CORE",
                Analytical_and_Binding_Policy="SIDECAR_UPDATE_POLICY",
            ).model_dump_json(indent=2),
            encoding="utf-8",
        )

        run_generalization(ctx)
        content_after = col_json_path.read_text(encoding="utf-8")
        digest_after = sha_sidecar.read_text(encoding="utf-8").strip()
        assert len(router.calls_by_signature["ColumnGeneralization"]) > col_calls_before
        assert content_after != content_before
        assert "Updated semantic core for value" in content_after
        assert len(digest_after) == 64
        assert digest_after != digest_before


# ===========================================================================
# F16: Order-independent list / dict / SubRecord matching in RecordMatcher (>= 5 cases)
# ===========================================================================


@pytest.mark.unit
def test_f16_reordered_list_of_str_matches_with_f1_one() -> None:
    """F16.1: RecordMatcher matches reordered list[str] with f1 == 1.0."""
    matcher = RecordMatcher(fields_to_compare=["record_id", "tags"], float_tolerance=0.05)
    gt = [SimpleNamespace(record_id="R1", tags=["a", "b"])]
    pred = [SimpleNamespace(record_id="R1", tags=["b", "a"])]

    assert matcher._is_match(pred[0].tags, gt[0].tags) is True
    report = matcher.evaluate_pairs(pred, gt)
    assert report["f1"] == pytest.approx(1.0)
    assert report["strict_f1"] == pytest.approx(1.0)


@pytest.mark.unit
def test_f16_condition_dict_matches_within_float_tolerance() -> None:
    """F16.2: Condition dict[str, float] matches regardless of key order within tolerance."""
    matcher = RecordMatcher(fields_to_compare=["record_id", "conditions"], float_tolerance=0.05)
    gt = [SimpleNamespace(record_id="R1", conditions={"T": 25.0, "P": 1.0})]
    pred = [SimpleNamespace(record_id="R1", conditions={"P": 1.005, "T": 25.0})]

    assert matcher._is_match(pred[0].conditions, gt[0].conditions) is True
    report = matcher.evaluate_pairs(pred, gt)
    assert report["f1"] == pytest.approx(1.0)


@pytest.mark.unit
def test_f16_nested_list_of_subrecord_reordered_matches() -> None:
    """F16.3: Nested list[SubRecord] reordered items match cleanly."""

    class SubMeasurement(BaseModel):
        channel: str
        reading: float

    matcher = RecordMatcher(
        fields_to_compare=["record_id", "sub_measurements"],
        float_tolerance=0.05,
    )
    gt = [
        SimpleNamespace(
            record_id="R1",
            sub_measurements=[
                SubMeasurement(channel="UV", reading=254.0),
                SubMeasurement(channel="IR", reading=1720.0),
            ],
        )
    ]
    pred = [
        SimpleNamespace(
            record_id="R1",
            sub_measurements=[
                SubMeasurement(channel="IR", reading=1721.0),
                SubMeasurement(channel="UV", reading=254.0),
            ],
        )
    ]

    report = matcher.evaluate_pairs(pred, gt)
    assert report["f1"] == pytest.approx(1.0)


@pytest.mark.unit
def test_f16_mismatched_list_elements_or_dict_keys_score_below_one() -> None:
    """F16.4: Mismatched list elements or dict keys yield similarity < 1.0 and f1 < 1.0."""
    matcher = RecordMatcher(
        fields_to_compare=["tags", "conditions"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    gt = [SimpleNamespace(tags=["a", "b"], conditions={"T": 25.0, "P": 1.0})]
    pred = [SimpleNamespace(tags=["a", "c"], conditions={"T": 25.0, "pH": 7.0})]

    assert matcher._field_alignment_similarity(pred[0].tags, gt[0].tags, field_name="tags") < 1.0
    assert (
        matcher._field_alignment_similarity(
            pred[0].conditions, gt[0].conditions, field_name="conditions"
        )
        < 1.0
    )
    report = matcher.evaluate_pairs(pred, gt)
    assert report["f1"] < 1.0


@pytest.mark.unit
def test_f16_field_alignment_similarity_partial_list_dict_monotonic() -> None:
    """F16.5: _field_alignment_similarity scores partial list/dict overlap monotonically."""
    matcher = RecordMatcher(fields_to_compare=["tags", "conditions"], float_tolerance=0.05)

    sim_list_none = matcher._field_alignment_similarity(
        ["x", "y"], ["a", "b", "c"], field_name="tags"
    )
    sim_list_part = matcher._field_alignment_similarity(
        ["a", "x"], ["a", "b", "c"], field_name="tags"
    )
    sim_list_full = matcher._field_alignment_similarity(
        ["c", "b", "a"], ["a", "b", "c"], field_name="tags"
    )
    assert 0.0 <= sim_list_none < sim_list_part < sim_list_full <= 1.0
    assert sim_list_full == pytest.approx(1.0)

    sim_dict_none = matcher._field_alignment_similarity(
        {"Z": 9.0}, {"T": 25.0, "P": 1.0}, field_name="conditions"
    )
    sim_dict_part = matcher._field_alignment_similarity(
        {"T": 25.0, "P": 5.0}, {"T": 25.0, "P": 1.0}, field_name="conditions"
    )
    sim_dict_full = matcher._field_alignment_similarity(
        {"P": 1.0, "T": 25.0}, {"T": 25.0, "P": 1.0}, field_name="conditions"
    )
    assert 0.0 <= sim_dict_none < sim_dict_part < sim_dict_full <= 1.0
    assert sim_dict_full == pytest.approx(1.0)


# ===========================================================================
# F23: semantic_optimization 20–64 col scaling (>= 5 cases)
# ===========================================================================


@pytest.mark.unit
def test_f23_column_batch_size_batches_positive_analysis_24_cols(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F23.1: column_batch_size=10 batches 24-col positive analysis into ceil(24/10)=3 calls."""
    wide_spec = make_wide_schema_fields(24, include_complex=False)
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        doc_ids=["doc_01"],
        fields=wide_spec["fields"],
        extra_ctx_kwargs={"column_batch_size": 10},
    )
    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))

    with dspy.context(lm=ws["lm"]):
        run_positive_analysis(ws["ctx"])

    pos_col_calls = router.calls_by_signature["PositiveColumnAnalysis"]
    assert len(pos_col_calls) == math.ceil(24 / 10)

    import io

    covered_cols: List[str] = []
    for call in pos_col_calls:
        df_batch = pd.read_csv(io.StringIO(call["kwargs"]["target_gt_row"]))
        batch_cols = [c for c in df_batch.columns if c != "row_id"]
        assert 1 <= len(batch_cols) <= 10
        covered_cols.extend(batch_cols)
    assert len(set(covered_cols)) == 24


@pytest.mark.unit
def test_f23_column_batch_size_batches_negative_and_residual_analysis(
    tmp_path: Path,
    dspy_predict_router: Any,
    fake_re_client_factory: Any,
) -> None:
    """F23.2: column_batch_size=10 batches negative and residual analysis cleanly."""
    wide_spec = make_wide_schema_fields(24, include_complex=False)
    field_names = list(wide_spec["fields"].keys())

    gt_row = {f: f"gt_{f}" for f in field_names}
    # Prediction differs on 14 cols so alignment succeeds (F1 < 0.98)
    pred_row = {f: f"pred_{f}" for f in field_names}
    for anchor_f in field_names[:10]:
        pred_row[anchor_f] = gt_row[anchor_f]

    re_client = fake_re_client_factory(records_by_doc={"doc_01": [pred_row]})
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        doc_ids=["doc_01"],
        fields=wide_spec["fields"],
        rows_by_doc={"doc_01": [gt_row]},
        re_client=re_client,
        extra_ctx_kwargs={
            "column_batch_size": 10,
            "enable_semantic_judge": False,
            "residual_fallback_threshold": 0.1,
            "residual_skip_f1": 0.98,
        },
    )
    ctx: RunContext = ws["ctx"]
    ctx.generated_prompt_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.generated_prompt_path.write_text("Initial prompt.", encoding="utf-8")

    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))
    with dspy.context(lm=ws["lm"]):
        run_negative_analysis(ctx)
        neg_col_calls = router.calls_by_signature["NegativeColumnAnalysis"]
        assert len(neg_col_calls) == math.ceil(24 / 10)

        run_residual_analysis(ctx, doc_ids=["doc_01"])
        res_col_calls = router.calls_by_signature["ResidualColumnAnalysis"]
        # 14 mismatched columns with column_batch_size=10 -> ceil(14/10) = 2 calls
        assert len(res_col_calls) == math.ceil(14 / 10)


@pytest.mark.unit
def test_f23_patch_based_prompt_harmonization_preserves_untouched_sections(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F23.3: Patch-based PromptHarmonization updates affected sections only."""
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        fields={
            "attr_01": {"type": "str", "required": False},
            "attr_02": {"type": "str", "required": False},
            "attr_03": {"type": "str", "required": False},
        },
        resume=True,
    )
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])

    iter1_prompt = (
        "Preamble text.\n\n---\n\n"
        "RECORD SELECTION\n\nInclude ONLY records satisfying:\n- Extract all.\n\n---\n\n"
        "ATTR_01\n\nInclude:\n- Iter1 attr_01 rule.\n\n---\n\n"
        "ATTR_02\n\nInclude:\n- UNTOUCHED_ATTR_02_RULE.\n\n---\n\n"
        "ATTR_03\n\nInclude:\n- UNTOUCHED_ATTR_03_RULE.\n"
    )
    dspy_predict_router(_default_semopt_routes(ws["fields"], harmonized_override=iter1_prompt))
    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 1
        run_generalization(ctx)

    harm_inputs: List[Dict[str, Any]] = []
    routes2 = _default_semopt_routes(ws["fields"], col_rule_prefix="UPDATED_PATCH")

    def _patch_harm(**kwargs: Any) -> Any:
        harm_inputs.append(dict(kwargs))
        return SimpleNamespace(
            harmonization=PromptHarmonizationOutput(
                harmonized_prompt="ATTR_01\n\nInclude:\n- UPDATED_PATCH attr_01 accurately.\n",
                harmonization_notes=["Patched ATTR_01 only"],
            )
        )

    routes2[PromptHarmonization] = _patch_harm
    dspy_predict_router(routes2)

    with dspy.context(lm=ws["lm"]):
        ctx.current_iteration = 2
        run_generalization(ctx, changed_scopes={"column:attr_01"})

    final_prompt = ctx.generated_prompt_path.read_text(encoding="utf-8")
    assert "UPDATED_PATCH attr_01 accurately." in final_prompt
    assert "UNTOUCHED_ATTR_02_RULE." in final_prompt
    assert "UNTOUCHED_ATTR_03_RULE." in final_prompt
    assert len(harm_inputs) == 1
    assert "UNTOUCHED_ATTR_02_RULE." not in harm_inputs[0].get("draft_prompt", "")
    assert "UNTOUCHED_ATTR_03_RULE." not in harm_inputs[0].get("draft_prompt", "")


@pytest.mark.unit
def test_f23_tier_4a_model_scoped_to_1a_1b_visual_prep_residual_and_not_consolidation(
    tmp_path: Path,
    dspy_predict_router: Any,
    fake_re_client_factory: Any,
) -> None:
    """F23.4: tier_4a_model wraps 1A/1B/visual_prep/residual, NOT run_consolidation."""
    lm_4b = make_fake_lm("mock-4b")
    lm_4a = make_fake_lm("mock-4a")
    re_client = fake_re_client_factory(
        records_by_doc={"doc_01": [{"record_id": "record_id_1", "value": "WRONG"}]}
    )
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        doc_ids=["doc_01"],
        teacher_lm=lm_4b,
        tier_4a_lm=lm_4a,
        re_client=re_client,
        extra_ctx_kwargs={
            "enable_semantic_judge": False,
            "residual_fallback_threshold": 0.1,
            "residual_skip_f1": 0.98,
        },
    )
    ctx: RunContext = ws["ctx"]
    ctx.generated_prompt_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.generated_prompt_path.write_text("Initial prompt.", encoding="utf-8")

    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))
    with dspy.context(lm=lm_4b):
        run_positive_analysis(ctx)
        run_negative_analysis(ctx)
        run_consolidation(ctx)
        run_residual_analysis(ctx, doc_ids=["doc_01"])

    assert all(lm is lm_4a for lm in router.lms_by_signature["PositiveRowAnalysis"])
    assert all(lm is lm_4a for lm in router.lms_by_signature["PositiveColumnAnalysis"])
    assert all(lm is lm_4a for lm in router.lms_by_signature["NegativeRowAnalysis"])
    assert all(lm is lm_4a for lm in router.lms_by_signature["NegativeColumnAnalysis"])
    assert all(lm is lm_4a for lm in router.lms_by_signature["ResidualColumnAnalysis"])
    assert all(lm is lm_4b for lm in router.lms_by_signature["RowConsolidation"])
    assert all(lm is lm_4b for lm in router.lms_by_signature["ColumnConsolidation"])


@pytest.mark.unit
def test_f23_residual_per_col_threshold_doc_input_hash_and_strict_row_id_validation(
    tmp_path: Path,
    dspy_predict_router: Any,
    fake_re_client_factory: Any,
) -> None:
    """F23.5: Residual checks per-column floor, doc_input_hash, and strict row_id validation."""
    # 1) Strict row_id validation in _partition_items_by_row
    bad_items = [
        SimpleNamespace(row_id="row_2", field_name="good_col"),
        SimpleNamespace(row_id="row_999", field_name="bad_col"),
    ]
    try:
        partitioned = _partition_items_by_row(bad_items, ["row_1", "row_2"])
    except ValueError:
        partitioned = None
    if partitioned is not None:
        assert partitioned["row_1"] == []
        assert [it.field_name for it in partitioned["row_2"]] == ["good_col"]

    # 2) Per-column threshold with residual_skip_f1 (overall F1 >= 0.98, 1 col F1 = 0.0 -> no skip)
    wide_spec = make_wide_schema_fields(64, include_complex=False)
    field_names = list(wide_spec["fields"].keys())
    gt_row = {f: f"gt_{f}" for f in field_names}
    pred_row = dict(gt_row)
    pred_row[field_names[-1]] = "WRONG_VALUE"  # 63/64 match => F1 = 63/64 = 0.984375 >= 0.98

    re_client = fake_re_client_factory(records_by_doc={"doc_01": [pred_row]})
    ws = _setup_minimal_semopt_workspace(
        tmp_path,
        doc_ids=["doc_01"],
        fields=wide_spec["fields"],
        rows_by_doc={"doc_01": [gt_row]},
        re_client=re_client,
        resume=True,
        extra_ctx_kwargs={
            "enable_semantic_judge": False,
            "residual_skip_f1": 0.98,
            "residual_min_col_f1": 0.90,
            "residual_fallback_threshold": 0.1,
        },
    )
    ctx: RunContext = ws["ctx"]
    ctx.generated_prompt_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.generated_prompt_path.write_text("Initial prompt.", encoding="utf-8")

    router = dspy_predict_router(_default_semopt_routes(ws["fields"]))
    with dspy.context(lm=ws["lm"]):
        summary1 = run_residual_analysis(ctx, doc_ids=["doc_01"])
        assert summary1.zero_delta_doc_ids == []
        assert "doc_01" in summary1.residual_doc_ids
        res_calls_1 = len(router.calls_by_signature["ResidualColumnAnalysis"])
        assert res_calls_1 >= 1

        # 3) Complete doc_input_hash invalidation when residual_max_fn_rows changes
        ctx.residual_max_fn_rows = int(ctx.residual_max_fn_rows) + 5
        run_residual_analysis(ctx, doc_ids=["doc_01"])
        assert len(router.calls_by_signature["ResidualColumnAnalysis"]) > res_calls_1


# ===========================================================================
# F24: RecordMatcher & SemanticJudge 64-col scaling (>= 5 cases)
# ===========================================================================


@pytest.mark.unit
def test_f24_prefix_paired_unit_value_prevents_cross_prefix_leakage(
    stub_judge_llm: Any,
) -> None:
    """F24.1: Prefix-paired _unit/_value prevents a's unit conversion from escalating b_value."""
    judge = stub_judge_llm(default_match="YES")
    validators = {
        "a_value": [FieldValidatorSpec(name="numeric_quantity")],
        "a_unit": [FieldValidatorSpec(name="unit")],
        "b_value": [FieldValidatorSpec(name="numeric_quantity")],
        "b_unit": [FieldValidatorSpec(name="unit")],
    }
    matcher = RecordMatcher(
        fields_to_compare=["a_value", "a_unit", "b_value", "b_unit"],
        float_tolerance=0.05,
        student_llm=judge,
        enable_semantic_judge=True,
        field_validators=validators,
    )
    gt = [SimpleNamespace(a_value="1.0", a_unit="mg/mL", b_value="10.0", b_unit="s")]
    pred = [SimpleNamespace(a_value="1000.0", a_unit="ug/mL", b_value="999.0", b_unit="s")]

    matcher.evaluate_pairs(pred, gt, task_name="assay")
    assert len(judge.calls) == 1
    prompt_text = judge.calls[0]["user_prompt"]
    assert "a_value" in prompt_text
    assert "- b_value:" not in prompt_text


@pytest.mark.unit
def test_f24_semantic_judge_prompt_sends_compact_disputed_and_related_fields_only(
    stub_judge_llm: Any,
) -> None:
    """F24.2: SemanticJudge sends compact JSON of disputed & related fields only."""
    wide_spec = make_wide_schema_fields(64, include_complex=False)
    all_fields = list(wide_spec["fields"].keys())

    judge = stub_judge_llm(default_match="YES")
    matcher = RecordMatcher(
        fields_to_compare=all_fields,
        float_tolerance=0.05,
        student_llm=judge,
        enable_semantic_judge=True,
    )

    gt_dict: Dict[str, Any] = {f: None for f in all_fields}
    pred_dict: Dict[str, Any] = {f: None for f in all_fields}
    gt_dict.update({"record_id": "R1", "entity_label": "Compound Alpha", "metric_a_value": "10"})
    pred_dict.update({"record_id": "R1", "entity_label": "Alpha", "metric_a_value": "10"})

    matcher.evaluate_pairs(
        [SimpleNamespace(**pred_dict)],
        [SimpleNamespace(**gt_dict)],
        task_name="wide",
    )
    assert len(judge.calls) == 1
    user_prompt = judge.calls[0]["user_prompt"]
    assert "entity_label" in user_prompt
    assert "attr_50" not in user_prompt
    assert '\n  "' not in user_prompt


@pytest.mark.unit
def test_f24_projection_context_hash_hits_judge_cache_on_unrelated_changes(
    stub_judge_llm: Any,
) -> None:
    """F24.3: Projection context_hash hits judge cache when unrelated non-disputed fields change."""
    wide_spec = make_wide_schema_fields(20, include_complex=False)
    all_fields = list(wide_spec["fields"].keys())

    judge = stub_judge_llm(default_match="YES")
    matcher = RecordMatcher(
        fields_to_compare=all_fields,
        float_tolerance=0.05,
        student_llm=judge,
        enable_semantic_judge=True,
    )

    gt1 = {f: None for f in all_fields}
    pred1 = {f: None for f in all_fields}
    gt1.update(
        {"record_id": "R1", "entity_label": "Compound Alpha", "attr_01": "X1", "attr_02": "Y1"}
    )
    pred1.update({"record_id": "R1", "entity_label": "Alpha", "attr_01": "X1", "attr_02": "Y1"})

    gt2 = dict(gt1)
    pred2 = dict(pred1)
    gt2.update({"attr_01": "DIFFERENT_X2", "attr_02": "DIFFERENT_Y2"})
    pred2.update({"attr_01": "DIFFERENT_X2", "attr_02": "DIFFERENT_Y2"})

    matcher.evaluate_pairs([SimpleNamespace(**pred1)], [SimpleNamespace(**gt1)], task_name="wide")
    assert len(judge.calls) == 1

    matcher.evaluate_pairs([SimpleNamespace(**pred2)], [SimpleNamespace(**gt2)], task_name="wide")
    assert len(judge.calls) == 1


@pytest.mark.unit
def test_f24_hungarian_weights_scale_by_coverage() -> None:
    """F24.4: Hungarian weights scale by non_null / len(gts) for rare vs dense columns."""
    matcher = RecordMatcher(
        fields_to_compare=["core_id", "rare_note"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    gts = [
        SimpleNamespace(
            core_id=f"C{i:02d}",
            rare_note=("note_A" if i == 0 else ("note_B" if i == 1 else None)),
        )
        for i in range(50)
    ]

    weights, _ = matcher._compute_discriminative_field_weights(gts)
    assert weights["core_id"] == pytest.approx(1.0)
    assert weights["rare_note"] == pytest.approx(2.0 / 50.0)
    assert weights["rare_note"] < 0.1 * weights["core_id"]


@pytest.mark.unit
def test_f24_task_metric_forwards_max_judge_batch_size_and_min_alignment_score(
    stub_judge_llm: Any,
) -> None:
    """F24.5: TaskMetric forwards max_judge_batch_size and min_alignment_score to RecordMatcher."""
    judge = stub_judge_llm(default_match="YES")
    metric = TaskMetric(
        task_config={"name": "assay", "compare_fields": ["record_id", "entity_label", "attr_01"]},
        float_tolerance=0.05,
        student_llm=judge,
        enable_semantic_judge=True,
        max_judge_batch_size=3,
        min_alignment_score=0.55,
    )
    assert metric.matcher.max_judge_batch_size == 3
    assert metric.matcher.min_alignment_score == pytest.approx(0.55)

    gts = [
        {"record_id": "1", "entity_label": "Alpha", "attr_01": "dense"},
        {"record_id": "2", "entity_label": "Beta", "attr_01": "dense"},
        {"record_id": "3", "entity_label": "Gamma", "attr_01": "dense"},
        {"record_id": "4", "entity_label": "Delta", "attr_01": "other"},
    ]
    preds = [
        {"record_id": "1", "entity_label": "A-form", "attr_01": "dense"},
        {"record_id": "2", "entity_label": "B-form", "attr_01": "dense"},
        {"record_id": "3", "entity_label": "G-form", "attr_01": "dense"},
        {"record_id": "999", "entity_label": "Unrelated", "attr_01": "mismatch"},
    ]
    score = metric(
        dspy.Example(extracted_data={"records": gts}),
        dspy.Prediction(extracted_data={"records": preds}),
    )
    assert 0.0 < score < 1.0
    assert len(judge.calls) == 1
    assert '=== PAIR "2" ===' in judge.calls[0]["user_prompt"]
    assert '=== PAIR "3" ===' not in judge.calls[0]["user_prompt"]


# ===========================================================================
# F25: SemOpt Basket 3 cleanup (>= 5 cases)
# ===========================================================================


@pytest.mark.unit
def test_f25_format_rulings_for_prompt_omits_internal_conflict_action_tags(tmp_path: Path) -> None:
    """F25.1: RulingsStore omits internal '[{conflict_type} -> {action_type}]' tags."""
    store = RulingsStore(storage_path=tmp_path / "rulings.json")
    store.add_ruling(
        ExpertRuling(
            conflict_id="r1",
            scope="rows",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="OVERRIDE_BASELINE",
            decision_text="Include target assays only.",
        )
    )
    store.add_ruling(
        ExpertRuling(
            conflict_id="r2",
            scope="column:value",
            conflict_type="CONDITIONAL_BRANCH_NEEDED",
            action_type="GENERALIZE",
            decision_text="Extract numeric values with original precision.",
        )
    )

    formatted_all = store.format_rulings_for_prompt("all", only_policy_rules=True)
    formatted_rows = store.format_rulings_for_prompt("rows", only_policy_rules=True)

    assert "Include target assays only." in formatted_all
    assert "Extract numeric values with original precision." in formatted_all
    assert "BASELINE_POLICY_CONFLICT" not in formatted_all
    assert "OVERRIDE_BASELINE" not in formatted_all
    assert "CONDITIONAL_BRANCH_NEEDED" not in formatted_all
    assert "GENERALIZE" not in formatted_all
    assert "->" not in formatted_all
    assert "->" not in formatted_rows


@pytest.mark.unit
def test_f25_empty_subsections_omitted_from_rulings_and_column_generalization(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    """F25.2: Empty subsections are omitted from EXPERT RULINGS and ColumnGeneralization."""
    store = RulingsStore(storage_path=tmp_path / "empty_rulings.json")
    assert store.format_rulings_for_prompt("all", only_policy_rules=True) == ""

    ws = _setup_minimal_semopt_workspace(tmp_path, harmonize_prompt=False)
    ctx: RunContext = ws["ctx"]
    _seed_pos_neg_artifacts(ctx, ws["doc_ids"], ws["fields"])
    dspy_predict_router(_default_semopt_routes(ws["fields"]))

    with dspy.context(lm=ws["lm"]):
        run_generalization(ctx)

    prompt_text = ctx.generated_prompt_path.read_text(encoding="utf-8")
    assert "EXPERT RULINGS" not in prompt_text
    assert "DO NOT extract:" not in prompt_text
    assert "Transformation rules:" not in prompt_text


@pytest.mark.unit
def test_f25_ae_optimize_semantic_cli_resolves_history_dir_from_settings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F25.3: ae-optimize-semantic CLI resolves history_dir from settings."""
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        extra_semopt={"semantic_optimization": {"execution": {"save_llm_history": True}}},
    )
    mock_re_client = MagicMock()
    saved_history_dirs: List[Path] = []
    mock_re_client.save_history.side_effect = lambda p: saved_history_dirs.append(Path(p))

    monkeypatch.setattr(
        "ae.semantic_optimization.client.SemanticOptimizationClient.from_settings",
        lambda settings: mock_re_client,
    )
    gen_prompt = (
        tmp_path / "data" / "interim" / "semantic_optimization" / "generated_instruction.txt"
    )
    monkeypatch.setattr(
        "ae.semantic_optimization.cli.SemanticOptimizationUseCase.execute",
        lambda self, req: SimpleNamespace(
            success=True,
            generated_prompt_path=gen_prompt,
            anomalies=[],
            error_message=None,
        ),
    )

    rc = semopt_main(["run", "--config", str(cfg_dir), "--non-interactive"])
    assert rc == 0
    assert len(saved_history_dirs) == 1
    assert "research/experiments/_runtime" not in str(saved_history_dirs[0])


@pytest.mark.unit
def test_f25_ae_optimize_semantic_run_and_status_accept_dataset_flags(
    tmp_path: Path,
    synthetic_dataset_builder: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """F25.4: ae-optimize-semantic run and status accept --dataset / --dataset-root."""
    ds = synthetic_dataset_builder(dataset_name="semopt_ds", num_docs=4)
    cfg_dir = build_isolated_config_dir(tmp_path)

    rc_run = semopt_main(
        [
            "run",
            "--config",
            str(cfg_dir),
            "--dataset",
            "semopt_ds",
            "--dataset-root",
            str(ds["dataset_root"]),
            "--dry-run",
        ]
    )
    assert rc_run == 0

    rc_status = semopt_main(
        [
            "status",
            "--config",
            str(cfg_dir),
            "--dataset",
            "semopt_ds",
            "--dataset-root",
            str(ds["dataset_root"]),
        ]
    )
    assert rc_status == 0
    out = capsys.readouterr().out
    assert "semopt_ds" in out


@pytest.mark.unit
def test_f25_ae_evaluate_accepts_dataset_flags_and_resolves_paths(
    tmp_path: Path,
    synthetic_dataset_builder: Any,
) -> None:
    """F25.5: ae-evaluate accepts --dataset / --dataset-root and resolves dataset paths cleanly."""
    ds = synthetic_dataset_builder(
        dataset_name="eval_ds",
        num_docs=4,
        include_extracted_json=True,
    )
    cfg_dir = build_isolated_config_dir(tmp_path)
    out_json = tmp_path / "eval_report.json"

    rc = evaluate_main(
        [
            "--config",
            str(cfg_dir),
            "--dataset",
            "eval_ds",
            "--dataset-root",
            str(ds["dataset_root"]),
            "--split",
            "test",
            "--no-semantic-judge",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["split"] == "test"
    assert payload["variants"]


# ===========================================================================
# F26: R7 "Do Not Touch" & R8 invariants for semopt/eval (>= 5 cases)
# ===========================================================================


@pytest.mark.unit
def test_f26_pareto_auto_rollback_and_hybrid_anchor_residual_routing(tmp_path: Path) -> None:
    """F26.1: Pareto Auto-Rollback and Hybrid Anchor/Residual routing invariants remain intact."""
    train_ids = ["doc_01", "doc_02", "doc_03"]
    ws = _setup_minimal_semopt_workspace(tmp_path, doc_ids=train_ids)
    ctx: RunContext = ws["ctx"]
    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=train_ids,
        val_doc_ids=["doc_03"],
        f1_threshold=0.95,
        initial_docs=1,
        step_size=1,
        pareto_regression_threshold=0.01,
    )

    # Hybrid Anchor -> Residual routing invariants
    assert (
        graph._route_after_init(
            {"current_iteration": 1, "context": ctx, "new_doc_ids": ["doc_01"]}
        )
        == "positive_analysis"
    )
    ctx.generated_prompt_path.parent.mkdir(parents=True, exist_ok=True)
    ctx.generated_prompt_path.write_text("Prompt", encoding="utf-8")
    assert (
        graph._route_after_init(
            {"current_iteration": 2, "context": ctx, "new_doc_ids": ["doc_02"]}
        )
        == "residual_analysis"
    )
    assert graph._route_after_residual({"zero_delta_iteration": True}) == "zero_delta"
    assert graph._route_after_residual({"fallback_doc_ids": ["doc_02"]}) == "fallback_positive"

    # Pareto Auto-Rollback preserves best_prompt / rolls back regressed field section
    best_prompt = (
        "Preamble.\n\n---\n\nRECORD SELECTION\n\n- All.\n\n---\n\n"
        "RECORD_ID\n\n- Best record_id.\n\n---\n\nVALUE\n\n- Best value.\n"
    )
    bad_prompt = (
        "Preamble.\n\n---\n\nRECORD SELECTION\n\n- All.\n\n---\n\n"
        "RECORD_ID\n\n- Best record_id.\n\n---\n\nVALUE\n\n- Regressed value.\n"
    )
    ctx.generated_prompt_path.write_text(bad_prompt, encoding="utf-8")

    eval_responses = [
        {
            "f1_score": 0.70,
            "strict_f1_score": 0.70,
            "macro_f1": 0.70,
            "micro_f1": 0.70,
            "strict_macro_f1": 0.70,
            "strict_micro_f1": 0.70,
            "evaluated_count": 1,
            "doc_scores": {"doc_03": 0.70},
            "per_field_f1": {"record_id": 1.0, "value": 0.40},
            "strict_per_field_f1": {"record_id": 1.0, "value": 0.40},
            "per_field_total": {"record_id": 10, "value": 10},
        },
        {
            "f1_score": 0.95,
            "strict_f1_score": 0.95,
            "macro_f1": 0.95,
            "micro_f1": 0.95,
            "strict_macro_f1": 0.95,
            "strict_micro_f1": 0.95,
            "evaluated_count": 1,
            "doc_scores": {"doc_03": 0.95},
            "per_field_f1": {"record_id": 1.0, "value": 0.90},
            "strict_per_field_f1": {"record_id": 1.0, "value": 0.90},
            "per_field_total": {"record_id": 10, "value": 10},
        },
    ]
    graph._evaluate_prompt_on_val = lambda **kw: eval_responses.pop(0)  # type: ignore[method-assign]

    out = graph._evaluate_val(
        {
            "current_iteration": 2,
            "val_doc_ids": ["doc_03"],
            "context": ctx,
            "best_f1": 0.95,
            "best_strict_f1": 0.95,
            "best_per_field_f1": {"record_id": 1.0, "value": 0.90},
            "best_strict_per_field_f1": {"record_id": 1.0, "value": 0.90},
            "best_prompt": best_prompt,
            "best_iteration": 1,
            "val_f1_history": [0.95],
            "raw_val_f1_history": [0.95],
            "val_per_field_history": [{"record_id": 1.0, "value": 0.90}],
            "pareto_rollback_history": [],
            "zero_delta_iteration": False,
        }
    )
    assert len(out["pareto_rollback_history"]) == 1
    assert out["pareto_rollback_history"][0]["accepted"] is True
    assert "Best value." in ctx.generated_prompt_path.read_text(encoding="utf-8")


@pytest.mark.unit
def test_f26_record_matcher_normalize_text_preserves_case_and_normalizes_dashes_ws() -> None:
    """F26.2: RecordMatcher._normalize_text keeps case while normalizing dashes/whitespace."""
    matcher = RecordMatcher(fields_to_compare=["name"], float_tolerance=0.05)

    assert matcher._normalize_text("Fe3O4") == "Fe3O4"
    assert matcher._normalize_text("fe3o4") == "fe3o4"
    assert matcher._normalize_text("Fe3O4") != matcher._normalize_text("fe3o4")
    assert matcher._is_match("Fe3O4", "fe3o4") is False

    norm_dashes = matcher._normalize_text("IC50 \u2013 10 \u2014 20")
    assert norm_dashes == matcher._normalize_text("IC50-10-20")
    assert matcher._normalize_text("A \u2212 B   C") == "A-BC"


@pytest.mark.unit
def test_f26_semantic_judge_batches_multi_pair_discrepancies(stub_judge_llm: Any) -> None:
    """F26.3: RecordMatcher batches multi-pair discrepancies according to max_judge_batch_size."""
    judge = stub_judge_llm(default_match="YES")
    matcher = RecordMatcher(
        fields_to_compare=["id", "label"],
        float_tolerance=0.05,
        student_llm=judge,
        enable_semantic_judge=True,
        max_judge_batch_size=2,
    )
    gts = [
        SimpleNamespace(id="1", label="Alpha"),
        SimpleNamespace(id="2", label="Beta"),
        SimpleNamespace(id="3", label="Gamma"),
    ]
    preds = [
        SimpleNamespace(id="1", label="Alpha form"),
        SimpleNamespace(id="2", label="Beta form"),
        SimpleNamespace(id="3", label="Gamma form"),
    ]

    report = matcher.evaluate_pairs(preds, gts, task_name="assay")
    assert report["f1"] == pytest.approx(1.0)
    assert len(judge.calls) == 2
    assert judge.calls[0]["is_batch"] is True
    assert '=== PAIR "0" ===' in judge.calls[0]["user_prompt"]
    assert '=== PAIR "1" ===' in judge.calls[0]["user_prompt"]


@pytest.mark.unit
def test_f26_task_metric_uses_include_diagnostics_false_and_gt_sync_preserves_test(
    tmp_path: Path,
) -> None:
    """F26.4: TaskMetric passes include_diagnostics=False and gt_sync preserves test."""
    metric = TaskMetric(
        task_config={"name": "assay", "compare_fields": ["id", "val"]},
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    seen_flags: List[bool] = []
    orig_report = metric.matcher.get_detailed_report

    def _spy_report(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        seen_flags.append(bool(kwargs.get("include_diagnostics", True)))
        return orig_report(*args, **kwargs)

    metric.matcher.get_detailed_report = _spy_report  # type: ignore[method-assign]
    score = metric(
        dspy.Example(extracted_data={"records": [{"id": "1", "val": "10"}]}),
        dspy.Prediction(extracted_data={"records": [{"id": "1", "val": "10"}]}),
    )
    assert score == pytest.approx(1.0)
    assert seen_flags == [False]

    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["doc_tr"], "val": ["doc_va"], "test": ["doc_te"]}),
        encoding="utf-8",
    )
    raw_gt = tmp_path / "raw.csv"
    interim_gt = tmp_path / "interim.csv"
    pd.DataFrame(
        [
            {"pdf": "doc_tr.pdf", "id": "1", "val": "NEW_TR"},
            {"pdf": "doc_va.pdf", "id": "2", "val": "NEW_VA"},
            {"pdf": "doc_te.pdf", "id": "3", "val": "LEAKED_TEST_EDIT"},
        ]
    ).to_csv(raw_gt, index=False)
    pd.DataFrame(
        [
            {"pdf": "doc_tr.pdf", "id": "1", "val": "OLD_TR"},
            {"pdf": "doc_va.pdf", "id": "2", "val": "OLD_VA"},
            {"pdf": "doc_te.pdf", "id": "3", "val": "FROZEN_TEST_VAL"},
        ]
    ).to_csv(interim_gt, index=False)

    res = sync_interim_gt_splits(raw_gt, interim_gt, splits_path)
    assert res["updated"] is True
    synced_df = pd.read_csv(interim_gt, dtype=str)
    assert synced_df.loc[synced_df["pdf"] == "doc_tr.pdf", "val"].iloc[0] == "NEW_TR"
    assert synced_df.loc[synced_df["pdf"] == "doc_te.pdf", "val"].iloc[0] == "FROZEN_TEST_VAL"


@pytest.mark.unit
def test_f26_r8_protected_agent_backup_sha256_and_zero_paid_api_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    synthetic_dataset_builder: Any,
    stub_judge_llm: Any,
) -> None:
    """F26.5: Protected agent backup SHA256 is unchanged with zero paid API calls."""
    assert PROTECTED_AGENT_PATH.exists(), f"Missing protected backup: {PROTECTED_AGENT_PATH}"
    digest = compute_file_sha256(PROTECTED_AGENT_PATH)
    assert digest == PROTECTED_AGENT_SHA256
    assert verify_protected_agent_untouched() == PROTECTED_AGENT_SHA256

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    genai_calls: List[Any] = []

    def _forbid_genai_client(*args: Any, **kwargs: Any) -> Any:
        genai_calls.append((args, kwargs))
        raise AssertionError("Paid google.genai.Client must not be called in offline mode")

    monkeypatch.setattr("google.genai.Client", _forbid_genai_client)

    ds = synthetic_dataset_builder(dataset_name="r8_ds", num_docs=3, include_extracted_json=True)
    offline_api = {
        "provider": "api",
        "model": "mock-offline",
        "api": {
            "max_tokens": 16384,
            "base_url": "http://127.0.0.1:1/v1",
            "api_key": "dummy-offline-key",
        },
    }
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        extra_extraction={"extraction": {"model": offline_api}},
        extra_syntopt={"syntactic_optimization": {"llm": {"student": offline_api}}},
    )
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    judge = stub_judge_llm(enable_cache=False, default_match="YES")

    report = evaluate_extractions(
        extracted_dir=ds["extracted_dir"],
        schema_path=ds["schema_path"],
        splits_file=ds["splits_path"],
        gt_variants={"raw": ds["gt_path"]},
        split="test",
        student_llm=judge,
        enable_semantic_judge=True,
        require_cache_disabled=True,
        settings=settings,
    )
    assert genai_calls == []
    overall = report["variants"]["raw"]["overall"]
    assert overall["semantic_micro_f1"] == pytest.approx(1.0)
    assert overall["strict_micro_f1"] == pytest.approx(1.0)
    assert verify_protected_agent_untouched() == PROTECTED_AGENT_SHA256
