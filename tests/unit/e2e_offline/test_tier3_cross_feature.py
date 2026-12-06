"""Tier 3: Pairwise cross-feature combination E2E tests (offline, >= 30 pairs).

Covers genuine multi-module & pairwise interactions across F1–F26 and R8 using
the offline stubs, synthetic builders, and SHA-256 backup guard from ``conftest.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import dspy
import pandas as pd
import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from tests.unit.e2e_offline.conftest import (
    PROTECTED_AGENT_PATH,
    PROTECTED_AGENT_SHA256,
    FakeChatModel,
    StubJudgeLLM,
    build_isolated_config_dir,
    build_synthetic_dataset,
    build_synthetic_pdf,
    compute_file_sha256,
    make_fake_gemini_client,
    make_fake_lm,
    make_fake_re_client,
    make_wide_schema_fields,
    render_schema_yaml,
    verify_protected_agent_untouched,
)


def _make_standard_dspy_routes(
    fields: List[str],
    *,
    prompt_section_tag: str = "SYNTH_RULE",
) -> Dict[Any, Any]:
    """Create deterministic dspy.Predict routes for full SemOpt steps."""
    from ae.semantic_optimization.models import (
        CandidateAnalysis,
        ColumnInstructions,
        ConsolidatedColumnsOutput,
        ConsolidatedRowsOutput,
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
        ResidualColumnsOutput,
        RowAnalysis,
        RowInstructions,
        SchemaRefinementOutput,
    )

    def _pos_rows(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            analysis=PositiveRowsOutput(
                rows=[
                    RowAnalysis(
                        row_id="row_1",
                        Row_Instantiation_Trigger_class="Single_Entity",
                        Row_Instantiation_Trigger_description="One row per entity.",
                        Entity_System_Role_class="Target",
                        Entity_System_Role_description="Primary target entity.",
                        Entity_Filtration_Boundary_class="Exhaustive_Set",
                        Entity_Filtration_Boundary_description="Present in text.",
                    )
                ]
            )
        )

    def _pos_cols(**kw: Any) -> SimpleNamespace:
        target_csv = str(kw.get("target_gt_row", ""))
        col_names = [c for c in fields if c in target_csv] or fields[:2]
        entries = [
            FieldAnalysis(
                row_id="row_1",
                field_name=f,
                raw_text="Records:",
                ground_truth="val",
                Semantic_Core=f"Semantic core for {f}",
                Analytical_Method="Not_Specified",
                System_Conditions="Not_Specified",
                Hierarchy_Level_class="Macro_System",
                Hierarchy_Level_description="Entity property",
                Semantic_Binding_class="Syntax_Direct",
                Semantic_Binding_description="Direct mention",
                Text_Precision_class="Exact_Value",
                Text_Precision_description="Exact",
                Value_Multiplicity_class="Single_Instance",
                Value_Multiplicity_description="Single",
                Transformation_description="Direct copy",
                Suspected_Ingestion_Or_GT_Issue="None",
            )
            for f in col_names
        ]
        return SimpleNamespace(analysis=PositiveColumnsOutput(fields=entries))

    def _cons_rows(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            consolidation=ConsolidatedRowsOutput(
                Row_Instantiation_Trigger_generalized="Extract every distinct record.",
                Entity_Role_and_Filtration_Policy="Include target entities exhaustively.",
                Conflicts=[],
            )
        )

    def _cons_cols(**kw: Any) -> SimpleNamespace:
        fname = str(kw.get("field_name", fields[0]))
        return SimpleNamespace(
            consolidation=ConsolidatedColumnsOutput(
                Semantic_Core_generalized=f"Core for {fname}",
                Analytical_and_Binding_Policy=f"Extract {fname} directly.",
                Conflicts=[],
            )
        )

    def _neg_rows(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(analysis=NegativeRowsOutput(gap_rows=[]))

    def _neg_cols(**kw: Any) -> SimpleNamespace:
        target_csv = str(kw.get("target_gt_row", ""))
        col_names = [c for c in fields if c in target_csv] or fields[:2]
        return SimpleNamespace(
            analysis=NegativeColumnsOutput(
                fields=[
                    NegativeFieldResult(
                        row_id="row_1",
                        field_name=f,
                        candidates=[
                            CandidateAnalysis(
                                row_id="row_1",
                                raw_text="Records:",
                                candidate_value="alt",
                                ground_truth="val",
                                Semantic_Core="Alt",
                                Analytical_Method="Not_Specified",
                                System_Conditions="Not_Specified",
                                Hierarchy_Level_class="Macro_System",
                                Hierarchy_Level_description="Macro",
                                Semantic_Binding_class="Syntax_Direct",
                                Semantic_Binding_description="Direct",
                                Text_Precision_class="Exact_Value",
                                Text_Precision_description="Exact",
                                Value_Multiplicity_class="Single_Instance",
                                Value_Multiplicity_description="Single",
                            )
                        ],
                    )
                    for f in col_names[:1]
                ]
            )
        )

    def _gen_rows(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            generalization=GeneralizedRowsOutput(
                Row_Instantiation_Trigger_generalized="Extract every distinct entity.",
                Entity_Role_and_Filtration_Policy="Include target entities exhaustively.",
                Instructions=RowInstructions(
                    Row_Inclusion_Instructions=["Extract every entity row."],
                    Row_Exclusion_Instructions=[],
                    Validation_Rationale="Consistent across documents.",
                ),
                Rule_Attributions=[],
                Anomalies=[],
                Conflicts=[],
            )
        )

    def _gen_cols(**kw: Any) -> SimpleNamespace:
        fname = str(kw.get("field_name", fields[0]))
        return SimpleNamespace(
            generalization=GeneralizedColumnsOutput(
                Semantic_Core_generalized=f"{prompt_section_tag}: {fname} core",
                Analytical_and_Binding_Policy=f"Extract {fname} directly.",
                Instructions=ColumnInstructions(
                    Column_Inclusion_Instructions=[f"Extract {fname} faithfully."],
                    Column_Exclusion_Instructions=[],
                    Transformation_Instructions=[],
                ),
                Rule_Attributions=[],
                Anomalies=[],
                Conflicts=[],
            )
        )

    def _residual_cols(**kw: Any) -> SimpleNamespace:
        raw_ctx = kw.get("mismatched_rows_context")
        target_cols: List[str] = []
        if isinstance(raw_ctx, str):
            try:
                parsed = json.loads(raw_ctx)
                if isinstance(parsed, list):
                    for entry in parsed:
                        if isinstance(entry, dict):
                            for mm in entry.get("mismatches") or []:
                                if isinstance(mm, dict) and mm.get("field_name"):
                                    target_cols.append(str(mm["field_name"]))
            except Exception:
                pass
        if not target_cols:
            target_cols = list(fields[:2])
        return SimpleNamespace(
            analysis=ResidualColumnsOutput(
                positive_fields=[
                    FieldAnalysis(
                        row_id="row_1",
                        field_name=str(f),
                        raw_text="Records:",
                        ground_truth="val",
                        Semantic_Core=f"Residual core for {f}",
                        Analytical_Method="Not_Specified",
                        System_Conditions="Not_Specified",
                        Hierarchy_Level_class="Macro_System",
                        Hierarchy_Level_description="Macro",
                        Semantic_Binding_class="Syntax_Direct",
                        Semantic_Binding_description="Direct",
                        Text_Precision_class="Exact_Value",
                        Text_Precision_description="Exact",
                        Value_Multiplicity_class="Single_Instance",
                        Value_Multiplicity_description="Single",
                        Transformation_description="Direct copy",
                        Suspected_Ingestion_Or_GT_Issue="None",
                    )
                    for f in dict.fromkeys(target_cols)
                ],
                negative_fields=[],
            )
        )

    def _audit(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(audit=PromptContradictionAuditOutput(contradictions=[]))

    def _harmonize(**kw: Any) -> SimpleNamespace:
        draft = str(kw.get("draft_prompt", ""))
        return SimpleNamespace(
            harmonization=PromptHarmonizationOutput(
                harmonized_prompt=draft,
                patches=[],
                updated_sections={},
            )
            if "patches" in PromptHarmonizationOutput.model_fields
            else PromptHarmonizationOutput(harmonized_prompt=draft)
        )

    def _refine(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(refinement=SchemaRefinementOutput(fields=[]))

    return {
        "PositiveRowAnalysis": _pos_rows,
        "PositiveColumnAnalysis": _pos_cols,
        "RowConsolidation": _cons_rows,
        "ColumnConsolidation": _cons_cols,
        "NegativeRowAnalysis": _neg_rows,
        "NegativeColumnAnalysis": _neg_cols,
        "RowGeneralization": _gen_rows,
        "ColumnGeneralization": _gen_cols,
        "ResidualPositiveRowAnalysis": _pos_rows,
        "ResidualNegativeRowAnalysis": _neg_rows,
        "ResidualColumnAnalysis": _residual_cols,
        "PromptContradictionAudit": _audit,
        "PromptHarmonization": _harmonize,
        "SchemaConstraintInference": _refine,
    }


# ---------------------------------------------------------------------------
# 1. F5 + F6: --dataset + visual_domain_profile isolated ingestion
# ---------------------------------------------------------------------------
def test_pair_01_f5_f6_dataset_plus_visual_domain_profile_isolated_ingestion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ae.core.config.settings import Settings
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
    from ae.ingestion.service import VisualParsingService

    ds = build_synthetic_dataset(
        tmp_path,
        dataset_name="nano_ds",
        num_docs=2,
        visual_domain_profile="nanomaterials",
        include_ingested_md=False,
    )
    cfg_dir = build_isolated_config_dir(tmp_path)
    settings = Settings.load(
        config_path=cfg_dir,
        load_env_file=False,
        dataset="nano_ds",
        dataset_root=ds["dataset_root"],
    )

    schema_cfg = load_schema_from_yaml(settings.paths.schema_file)
    assert schema_cfg.visual_domain_profile is not None
    assert settings.paths.ingestion_dir == tmp_path / "data" / "interim" / "nano_ds" / "ingestion"

    doc_id = ds["doc_ids"][0]
    art = ArtifactManager(doc_id, base_dir=settings.paths.ingestion_dir)
    art.text_md_path.write_text(
        '# Doc\n<visual id="Fig_1" page="1"></visual>\n',
        encoding="utf-8",
    )
    art.placeholders_json_path.write_text(
        json.dumps([{"id": "Fig_1", "page": 1, "caption": "TEM image"}]),
        encoding="utf-8",
    )
    art.manifest_json_path.write_text(
        json.dumps(
            {
                "visuals": [
                    {
                        "id": "Fig_1",
                        "type": "microscopy",
                        "pages": [1],
                        "description": "Nanoparticle TEM",
                    }
                ],
                "discarded_ids": [],
            }
        ),
        encoding="utf-8",
    )
    art.document_md_path.write_text(
        '<visual id="Fig_1" type="microscopy">\nTEM image\n</visual>\n',
        encoding="utf-8",
    )

    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "localize": {
                "bboxes": [{"visual_id": "Fig_1", "bbox_normalized": [100, 100, 500, 500]}]
            },
            "decompose": {"is_composite": False, "visual_type": "microscopy", "elements": []},
            "default": {"summary": "20 nm spherical particles", "data": {}},
        },
    )
    service = VisualParsingService(
        config=settings.ingestion,
        pdf_dir=settings.paths.pdf_dir,
        ingestion_dir=settings.paths.ingestion_dir,
    )
    service._client = fake_client

    assert service.locate_pdf(doc_id).parent == ds["pdf_dir"]
    assert not (tmp_path / "data" / "interim" / "ingestion" / doc_id).exists()
    assert (settings.paths.ingestion_dir / doc_id).exists()


# ---------------------------------------------------------------------------
# 2. F5 + F7: dataset-isolated ArtifactManager .stage_meta.json fingerprinting
# ---------------------------------------------------------------------------
def test_pair_02_f5_f7_dataset_isolated_artifact_manager_stage_meta(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ae.core.config.settings import Settings
    from ae.ingestion.parsers.gemini.parser import GeminiParser

    monkeypatch.setenv("GEMINI_API_KEY", "offline-dummy-key")
    ds_a = build_synthetic_dataset(
        tmp_path, dataset_name="ds_alpha", num_docs=1, include_ingested_md=False
    )
    ds_b = build_synthetic_dataset(
        tmp_path, dataset_name="ds_beta", num_docs=1, include_ingested_md=False
    )
    cfg_dir = build_isolated_config_dir(tmp_path)

    settings_a = Settings.load(
        config_path=cfg_dir,
        load_env_file=False,
        dataset="ds_alpha",
        dataset_root=ds_a["dataset_root"],
    )
    settings_b = Settings.load(
        config_path=cfg_dir,
        load_env_file=False,
        dataset="ds_beta",
        dataset_root=ds_b["dataset_root"],
    )

    def _run_parse(ing_cfg: Any, pdf_path: Path) -> Path:
        parser = GeminiParser(ing_cfg)
        parser._client = make_fake_gemini_client(
            monkeypatch,
            ing_cfg,
            handlers={
                "parse_text": "Clean text for doc.",
                "classify": {"visuals": [], "discarded_ids": []},
                "default": "Clean text for doc.",
            },
        )
        parser.parse(pdf_path)
        return ing_cfg.ingestion_dir / pdf_path.stem / "01_parse_text" / ".stage_meta.json"

    meta_a = _run_parse(settings_a.ingestion, ds_a["pdf_dir"] / "doc_01.pdf")
    meta_b = _run_parse(settings_b.ingestion, ds_b["pdf_dir"] / "doc_01.pdf")

    assert meta_a.exists()
    assert meta_b.exists()
    assert meta_a != meta_b
    payload_a = json.loads(meta_a.read_text(encoding="utf-8"))
    payload_b = json.loads(meta_b.read_text(encoding="utf-8"))
    assert "fingerprint" in payload_a or "config_hash" in payload_a or "stage" in payload_a
    assert "fingerprint" in payload_b or "config_hash" in payload_b or "stage" in payload_b


# ---------------------------------------------------------------------------
# 3. F5 + F25: ae-optimize-semantic --dataset + ae-evaluate --dataset + history_dir
# ---------------------------------------------------------------------------
def test_pair_03_f5_f25_dataset_cli_wiring_and_isolated_history_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ae.core.evaluation.runner import main as eval_main
    from ae.semantic_optimization.cli import main as semopt_main
    from ae.semantic_optimization.use_case import SemanticOptimizationResponse

    ds = build_synthetic_dataset(
        tmp_path,
        dataset_name="ds_cli_iso",
        num_docs=4,
        include_extracted_json=True,
    )
    cfg_dir = build_isolated_config_dir(tmp_path)
    captured_requests: List[Any] = []

    def _fake_semopt_execute(_self: Any, req: Any) -> SemanticOptimizationResponse:
        captured_requests.append(req)
        return SemanticOptimizationResponse(
            success=True,
            generated_prompt_path=req.generated_prompt_path,
            generated_schema_path=req.generated_schema_path,
            corrected_gt_path=req.corrected_gt_path,
        )

    monkeypatch.setattr(
        "ae.semantic_optimization.client.SemanticOptimizationClient.from_settings",
        lambda *_a, **_kw: make_fake_re_client(),
    )
    monkeypatch.setattr(
        "ae.semantic_optimization.use_case.SemanticOptimizationUseCase.execute",
        _fake_semopt_execute,
    )

    rc_sem = semopt_main(
        [
            "run",
            "--config",
            str(cfg_dir),
            "--dataset",
            "ds_cli_iso",
            "--dataset-root",
            str(ds["dataset_root"]),
            "--non-interactive",
        ]
    )
    assert rc_sem == 0
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert "ds_cli_iso" in str(req.output_dir)
    assert Path("research/experiments/_runtime/logs/llm/semantic_optimization") not in Path(
        str(req.output_dir)
    ).parents

    out_json = tmp_path / "eval_report.json"
    rc_eval = eval_main(
        [
            "--config",
            str(cfg_dir),
            "--dataset",
            "ds_cli_iso",
            "--dataset-root",
            str(ds["dataset_root"]),
            "--split",
            "test",
            "--no-semantic-judge",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc_eval == 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert "variants" in report


# ---------------------------------------------------------------------------
# 4. F6 + F8: visual_domain_profile(keep_microscopy=True) -> manifest_visuals
# ---------------------------------------------------------------------------
def test_pair_04_f6_f8_visual_domain_profile_keep_microscopy_and_manifest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ae.core.config.settings import Settings
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.ingestion.parsers.gemini.parser import GeminiParser

    monkeypatch.setenv("GEMINI_API_KEY", "offline-dummy-key")
    ds = build_synthetic_dataset(
        tmp_path,
        dataset_name="micro_ds",
        num_docs=1,
        visual_domain_profile={
            "name": "nanomaterials",
            "enable_ocsr": False,
            "enable_rdkit": False,
            "enable_markush": False,
            "keep_microscopy": True,
            "default_visual_type": "microscopy",
        },
        include_ingested_md=False,
    )
    cfg_dir = build_isolated_config_dir(tmp_path)
    settings = Settings.load(
        config_path=cfg_dir,
        load_env_file=False,
        dataset="micro_ds",
        dataset_root=ds["dataset_root"],
    )
    schema_cfg = load_schema_from_yaml(settings.paths.schema_file)
    assert schema_cfg.visual_domain_profile is not None

    prompts_seen: List[str] = []

    def _classify_handler(**kw: Any) -> Dict[str, Any]:
        sys_inst = str(kw.get("call_record", {}).get("system_instruction", ""))
        prompts_seen.append(str(kw.get("contents", "")) + sys_inst)
        return {
            "visuals": [
                {
                    "id": "Figure_1",
                    "type": "microscopy",
                    "pages": [1],
                    "description": "SEM micrograph of sample",
                }
            ],
            "discarded_ids": [],
        }

    parser = GeminiParser(settings.ingestion)
    parser._client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "parse_text": 'Sample text.\n<visual id="Figure_1" page="1">SEM micrograph</visual>\n',
            "classify": _classify_handler,
            "default": "Sample text.",
        },
    )
    md = parser.parse(ds["pdf_dir"] / "doc_01.pdf")
    assert 'id="Figure_1"' in md
    assert 'type="microscopy"' in md
    assert prompts_seen
    manifest_text = (
        settings.paths.ingestion_dir / "doc_01" / "02_manifest_visuals" / "manifest.json"
    ).read_text(encoding="utf-8")
    assert "Figure_1" in manifest_text


# ---------------------------------------------------------------------------
# 5. F6 + F10: visual_domain_profile + MoleculeValidationConfig ChEMBL settings
# ---------------------------------------------------------------------------
def test_pair_05_f6_f10_visual_domain_profile_and_chembl_settings(
    tmp_path: Path,
) -> None:
    pytest.importorskip("rdkit")
    from ae.core.config.settings import Settings
    from ae.core.schema.config import FieldSpec, SchemaConfig
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import verify_entities_with_oracle

    cfg_dir = build_isolated_config_dir(
        tmp_path,
        extra_ingestion={
            "ingestion": {
                "stages": {
                    "parse_visuals": {
                        "molecule": {
                            "validation": {
                                "validate_rdkit": True,
                                "enable_ocsr_oracle": True,
                                "enable_chembl_checks": False,
                                "chembl_severity_threshold": 8,
                                "chembl_exempt_macrocycles": True,
                                "chembl_exempt_carbenes": True,
                            }
                        }
                    }
                }
            }
        },
    )
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    mol_val = settings.ingestion.stages.parse_visuals.molecule.validation
    assert mol_val.enable_chembl_checks is False
    assert mol_val.chembl_severity_threshold == 8
    assert mol_val.chembl_exempt_macrocycles is True

    schema_cfg = SchemaConfig(
        name="coord_test",
        fields={
            "compound_id": FieldSpec(type=str, required=True),
            "smiles": FieldSpec(type=str, required=False),
        },
        compare_fields=["compound_id", "smiles"],
        visual_domain_profile="coordination_complexes",
    )
    assert schema_cfg.visual_domain_profile is not None

    entity = SimpleNamespace(
        label="C1",
        smiles="C1CCCCCCCCCCCCC1",
        iupac_name=None,
        formula=None,
        provenance_status="unverified",
        oracle_notes=None,
    )
    result = verify_entities_with_oracle(
        [entity],
        validation_config=mol_val,
    )
    assert result is not None


# ---------------------------------------------------------------------------
# 6. F7 + F8: .stage_meta.json invalidation when keep_microscopy changes
# ---------------------------------------------------------------------------
def test_pair_06_f7_f8_stage_meta_invalidation_on_keep_microscopy_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ae.core.config.settings import Settings
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.ingestion.parsers.gemini.parser import GeminiParser

    monkeypatch.setenv("GEMINI_API_KEY", "offline-dummy-key")
    schema_fields = {
        "fields": {"record_id": {"type": "str"}, "val": {"type": "str"}},
        "compare_fields": ["record_id", "val"],
    }
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        schema_yaml_text=render_schema_yaml(
            "meta_schema",
            schema_fields,
            visual_domain_profile="organic_molecules",
        ),
    )
    settings_1 = Settings.load(config_path=cfg_dir, load_env_file=False)
    prof_1 = load_schema_from_yaml(settings_1.paths.schema_file).get_visual_domain_profile()
    assert prof_1 is not None and prof_1.keep_microscopy is False

    pdf_path = build_synthetic_pdf(
        settings_1.paths.pdf_dir / "doc_meta.pdf",
        ["Page 1\n<visual id='Fig_1'/>"],
    )

    classify_calls = 0

    def _classify(**_kw: Any) -> Dict[str, Any]:
        nonlocal classify_calls
        classify_calls += 1
        return {
            "visuals": [
                {
                    "id": "Fig_1",
                    "type": "microscopy",
                    "pages": [1],
                    "description": "TEM micrograph",
                }
            ],
            "discarded_ids": [],
        }

    handlers = {
        "parse_text": '<visual id="Fig_1" page="1">TEM</visual>',
        "classify": _classify,
        "default": "ok",
    }

    # First run with keep_microscopy=False (organic_molecules on SchemaConfig)
    parser_1 = GeminiParser(settings_1.ingestion)
    parser_1._client = make_fake_gemini_client(monkeypatch, settings_1.ingestion, handlers=handlers)
    parser_1.parse(pdf_path)
    assert classify_calls == 1

    # Second run with keep_microscopy=True (nanomaterials on SchemaConfig) -> invalidates cache
    settings_1.paths.schema_file.write_text(
        render_schema_yaml("meta_schema", schema_fields, visual_domain_profile="nanomaterials"),
        encoding="utf-8",
    )
    settings_2 = Settings.load(config_path=cfg_dir, load_env_file=False)
    prof_2 = load_schema_from_yaml(settings_2.paths.schema_file).get_visual_domain_profile()
    assert prof_2 is not None and prof_2.keep_microscopy is True

    parser_2 = GeminiParser(settings_2.ingestion)
    parser_2._client = make_fake_gemini_client(monkeypatch, settings_2.ingestion, handlers=handlers)
    parser_2.parse(pdf_path)
    assert classify_calls == 2


# ---------------------------------------------------------------------------
# 7. F9 + F11: shared py2opsin runner + allow_coordination_complexes=True
# ---------------------------------------------------------------------------
def test_pair_07_f9_f11_shared_py2opsin_and_coordination_complexes(
    fake_py2opsin: Any,
) -> None:
    pytest.importorskip("rdkit")
    from ae.core.schema.domain_tools.chemistry import resolve_iupac_batch
    from ae.core.schema.domain_validators.chemistry import validate_smiles

    ferrocene_like = "c1cc[c]([Fe][c]2ccccc2)cc1"
    ctrl = fake_py2opsin({"ferrocenylbenzene": ferrocene_like})

    resolved = resolve_iupac_batch(iupac_names=["ferrocenylbenzene"])
    assert len(ctrl.calls) == 1
    assert resolved["resolved"], f"Expected resolved entry, got errors: {resolved.get('errors')}"
    smiles = resolved["resolved"][0]["smiles"]
    assert smiles == ferrocene_like

    res = validate_smiles(smiles, allow_coordination_complexes=True)
    assert res.valid is True


# ---------------------------------------------------------------------------
# 8. F10 + F11: enable_chembl_checks=False + allow_coordination_complexes=True
# ---------------------------------------------------------------------------
def test_pair_08_f10_f11_chembl_disabled_and_coordination_metal_macrocycle(
    tmp_path: Path,
) -> None:
    pytest.importorskip("rdkit")
    from ae.core.config.settings import Settings
    from ae.core.schema.domain_validators.chemistry import validate_smiles
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import verify_entities_with_oracle

    cfg_dir = build_isolated_config_dir(
        tmp_path,
        extra_ingestion={
            "ingestion": {
                "stages": {
                    "parse_visuals": {
                        "molecule": {
                            "validation": {
                                "validate_rdkit": True,
                                "enable_ocsr_oracle": True,
                                "enable_chembl_checks": False,
                                "chembl_exempt_macrocycles": True,
                            }
                        }
                    }
                }
            }
        },
    )
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    mol_val = settings.ingestion.stages.parse_visuals.molecule.validation

    # Macrocyclic/dative copper complex SMILES
    macrocycle_smiles = "C1C[NH]2->[Cu+2]<-[NH]1CC2"
    val_res = validate_smiles(macrocycle_smiles, allow_coordination_complexes=True)
    assert val_res.valid is True

    ent = SimpleNamespace(
        label="Cu-macrocycle",
        smiles=macrocycle_smiles,
        iupac_name=None,
        formula=None,
        provenance_status="unverified",
        oracle_notes=None,
    )
    verify_entities_with_oracle([ent], validation_config=mol_val, allow_coordination_complexes=True)
    assert getattr(ent, "provenance_status", "") != "mismatch_flagged"


# ---------------------------------------------------------------------------
# 9. F11 + F12: coordination complex SMILES + hydrate/salt formulas_compatible
# ---------------------------------------------------------------------------
def test_pair_09_f11_f12_coordination_smiles_and_hydrate_salt_formulas_compatible() -> None:
    pytest.importorskip("rdkit")
    from ae.core.schema.domain_validators.chemistry import validate_smiles
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import formulas_compatible

    cu_complex = "[Cu+2].N.N.N.N.[O-]S(=O)(=O)[O-]"
    res = validate_smiles(cu_complex, allow_coordination_complexes=True)
    assert res.valid is True

    compat = formulas_compatible("CuH12N4O4S", "Cu(NH3)4SO4·2H2O")
    assert compat is True, "Expected hydrate formula compatibility"


# ---------------------------------------------------------------------------
# 10. F13 + F15: decimal_separator="," inside list[SubRecord] / dict[str, float]
# ---------------------------------------------------------------------------
def test_pair_10_f13_f15_decimal_comma_inside_subrecord_and_dict(
    tmp_path: Path,
) -> None:
    from ae.core.schema.dynamic_models import create_all_models, create_row_converter
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.extraction.sanity import SanityCheckConfig, validate_structured_output_sanity

    schema_yaml = render_schema_yaml(
        "comma_nested",
        {
            "fields": {
                "record_id": {"type": "str", "required": True},
                "reading_str": {
                    "type": "str",
                    "decimal_separator": ",",
                    "thousands_sep": False,
                    "validators": [{"name": "numeric_quantity", "on_error": "retry"}],
                },
                "conditions": {"type": "dict[str, float]", "required": False},
                "sub_measurements": {
                    "type": "list[SubRecord]",
                    "required": False,
                    "sub_fields": {
                        "channel": {"type": "str", "required": True},
                        "reading": {
                            "type": "float",
                            "decimal_separator": ",",
                            "thousands_sep": False,
                        },
                    },
                },
            },
            "compare_fields": ["record_id", "reading_str", "conditions", "sub_measurements"],
        },
    )
    sp = tmp_path / "schema.yaml"
    sp.write_text(schema_yaml, encoding="utf-8")
    cfg = load_schema_from_yaml(sp)
    rec_cls, out_cls = create_all_models(cfg)

    rec = rec_cls.model_validate(
        {
            "record_id": "R1",
            "reading_str": "19,1",
            "conditions": {"T": 25.5},
            "sub_measurements": [{"channel": "UV", "reading": "12,4"}],
        }
    )
    out = out_cls(records=[rec])
    validate_structured_output_sanity(
        out,
        output_model=out_cls,
        config=SanityCheckConfig(check_field_validators=True),
    )

    conv = create_row_converter(cfg, rec_cls)
    row = pd.Series(
        {
            "record_id": "R1",
            "reading_str": "19,1",
            "conditions": json.dumps({"T": 25.5}),
            "sub_measurements": json.dumps([{"channel": "UV", "reading": 12.4}]),
        }
    )
    converted = conv(row)
    assert converted is not None
    assert converted.sub_measurements[0].reading == pytest.approx(12.4)


# ---------------------------------------------------------------------------
# 11. F13 + F16: "19,1" decimal comma normalization + RecordMatcher matching
# ---------------------------------------------------------------------------
def test_pair_11_f13_f16_decimal_comma_normalization_and_record_matcher() -> None:
    from ae.core.evaluation.matcher import RecordMatcher

    class _Rec(BaseModel):
        record_id: str
        lgk_value: str
        conditions: Dict[str, float]

    matcher = RecordMatcher(
        fields_to_compare=["record_id", "lgk_value", "conditions"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
        field_validators={"lgk_value": [{"name": "numeric_quantity", "thousands_sep": False}]},
    )
    gt = [_Rec(record_id="C1", lgk_value="19,1", conditions={"T": 25.0, "pH": 7.2})]
    pred = [_Rec(record_id="C1", lgk_value="19.1", conditions={"pH": 7.21, "T": 25.0})]

    report = matcher.evaluate_pairs(pred, gt)
    assert report["strict_f1"] == pytest.approx(1.0)
    assert report["f1"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 12. F13 + F24: "19,1" + prefix-paired _value/_unit in RecordMatcher
# ---------------------------------------------------------------------------
def test_pair_12_f13_f24_decimal_comma_and_prefix_paired_value_unit_matcher() -> None:
    from ae.core.evaluation.matcher import RecordMatcher

    class _Rec(BaseModel):
        record_id: str
        alpha_value: str
        alpha_unit: str
        beta_value: str
        beta_unit: str

    judge = StubJudgeLLM(default_match="YES")
    matcher = RecordMatcher(
        fields_to_compare=["record_id", "alpha_value", "alpha_unit", "beta_value", "beta_unit"],
        float_tolerance=0.05,
        student_llm=judge,
        enable_semantic_judge=True,
        field_validators={
            "alpha_value": [{"name": "numeric_quantity", "thousands_sep": False}],
            "beta_value": [{"name": "numeric_quantity", "thousands_sep": False}],
            "alpha_unit": [{"name": "unit"}],
            "beta_unit": [{"name": "unit"}],
        },
    )
    gt = [
        _Rec(
            record_id="R1",
            alpha_value="19,1",
            alpha_unit="mg/L",
            beta_value="5,0",
            beta_unit="mol/L",
        )
    ]
    pred = [
        _Rec(
            record_id="R1",
            alpha_value="19100",
            alpha_unit="ug/L",
            beta_value="5.0",
            beta_unit="g/L",
        )
    ]

    report = matcher.evaluate_pairs(pred, gt)
    assert report["field_scores"]["alpha_value"] == pytest.approx(1.0)
    assert report["field_scores"]["beta_value"] == pytest.approx(1.0)
    # beta_unit (mol/L vs g/L) mismatch must NOT prevent alpha_value/alpha_unit conversion
    assert len(judge.calls) >= 1


# ---------------------------------------------------------------------------
# 13. F14 + F15: dedup_key_fields + unit_pairs on SubRecord/typed SchemaConfig
# ---------------------------------------------------------------------------
def test_pair_13_f14_f15_dedup_key_fields_unit_pairs_on_typed_schema(tmp_path: Path) -> None:
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml, save_schema_to_yaml

    spec = make_wide_schema_fields(12, include_complex=True)
    yaml_text = render_schema_yaml("typed_schema", spec)
    p1 = tmp_path / "s1.yaml"
    p1.write_text(yaml_text, encoding="utf-8")

    cfg = load_schema_from_yaml(p1)
    assert cfg.dedup_key_fields == ["record_id", "entity_label"]
    assert cfg.unit_pairs == [
        ("metric_a_value", "metric_a_unit"),
        ("metric_b_value", "metric_b_unit"),
    ]

    p2 = tmp_path / "s2.yaml"
    save_schema_to_yaml(cfg, p2)
    cfg2 = load_schema_from_yaml(p2)
    assert cfg2.dedup_key_fields == cfg.dedup_key_fields
    rec_cls, out_cls = create_all_models(cfg2)
    assert "sub_measurements" in rec_cls.model_fields
    assert out_cls is not None


# ---------------------------------------------------------------------------
# 14. F14 + F21: SchemaConfig.dedup_key_fields + ExtractionGraph dedup & .12g
# ---------------------------------------------------------------------------
def test_pair_14_f14_f21_dedup_key_fields_and_tool_component_role_precision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.core.schema.tools import DEFAULT_TOOL_REGISTRY, RegisteredToolProvider
    from ae.extraction.graph import ExtractionGraph

    schema_yaml = render_schema_yaml(
        "dedup_roles",
        {
            "fields": {
                "compound_id": {"type": "str", "required": True},
                "component_role": {"type": "str", "required": True},
                "k_val": {"type": "float", "required": True},
            },
            "compare_fields": ["compound_id", "component_role", "k_val"],
            "dedup_key_fields": ["compound_id", "component_role", "k_val"],
        },
    )
    sp = tmp_path / "schema.yaml"
    sp.write_text(schema_yaml, encoding="utf-8")
    cfg = load_schema_from_yaml(sp)
    _, out_cls = create_all_models(cfg)

    from langchain_core.tools import tool as lc_tool

    @lc_tool
    def resolve_component(compound_id: str, component_role: str) -> str:
        """Resolve a component."""
        return json.dumps(
            {"compound_id": compound_id, "component_role": component_role, "ok": True}
        )

    monkeypatch.setitem(
        DEFAULT_TOOL_REGISTRY._providers,
        "resolve_component",
        RegisteredToolProvider(
            name="resolve_component",
            build_tool=lambda **_: resolve_component,
            is_applicable=lambda _txt: True,
            auto_remind=False,
        ),
    )

    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "resolve_component",
                        "args": {"compound_id": "M1", "component_role": "ligand"},
                        "id": "t1",
                    },
                    {
                        "name": "resolve_component",
                        "args": {"compound_id": "M1", "component_role": "metal_core"},
                        "id": "t2",
                    },
                ],
            ),
            AIMessage(content="READY"),
        ],
        structured_responses=[
            {
                "records": [
                    {"compound_id": "M1", "component_role": "ligand", "k_val": 1.23456789012},
                    {"compound_id": "M1", "component_role": "ligand", "k_val": 1.23456789012},
                    {"compound_id": "M1", "component_role": "ligand", "k_val": 1.23456789013},
                    {"compound_id": "M1", "component_role": "metal_core", "k_val": 1.23456789012},
                ]
            }
        ],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=out_cls,
        tools=["resolve_component"],
        ingestion_dir=tmp_path / "ing",
        dedup_key_fields=cfg.dedup_key_fields,
        enable_record_dedup=True,
    )
    state = graph.run("Doc with M1 ligand and metal_core.", doc_id="doc_01")
    recs = state["extracted_data"].records
    assert len(recs) == 3
    # Tool call results for both roles must survive into structured prompt
    structured_call = [c for c in llm.calls if c["mode"] == "structured"][0]
    joined_msgs = "\n".join(str(m.content) for m in structured_call["messages"])
    assert "ligand" in joined_msgs and "metal_core" in joined_msgs


# ---------------------------------------------------------------------------
# 15. F15 + F16: list/dict/list[SubRecord] -> RecordMatcher order-independent
# ---------------------------------------------------------------------------
def test_pair_15_f15_f16_typed_schema_models_to_order_independent_matcher(tmp_path: Path) -> None:
    from ae.core.evaluation.matcher import RecordMatcher
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml

    spec = make_wide_schema_fields(10, include_complex=True)
    sp = tmp_path / "schema.yaml"
    sp.write_text(render_schema_yaml("complex_eval", spec), encoding="utf-8")
    cfg = load_schema_from_yaml(sp)
    rec_cls, _ = create_all_models(cfg)

    gt_rec = rec_cls.model_validate(
        {
            "record_id": "R1",
            "entity_label": "Catalyst-A",
            "tags": ["alpha", "beta", "gamma"],
            "conditions": {"T": 300.0, "P": 1.0},
            "sub_measurements": [
                {"channel": "ch1", "reading": 10.0},
                {"channel": "ch2", "reading": 20.0},
            ],
        }
    )
    pred_rec = rec_cls.model_validate(
        {
            "record_id": "R1",
            "entity_label": "Catalyst-A",
            "tags": ["gamma", "alpha", "beta"],
            "conditions": {"P": 1.01, "T": 300.0},
            "sub_measurements": [
                {"channel": "ch2", "reading": 20.01},
                {"channel": "ch1", "reading": 10.0},
            ],
        }
    )

    matcher = RecordMatcher(
        fields_to_compare=["record_id", "entity_label", "tags", "conditions", "sub_measurements"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    rep = matcher.evaluate_pairs([pred_rec], [gt_rec])
    assert rep["strict_f1"] == pytest.approx(1.0)
    assert rep["f1"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 16. F15 + F22: nested SubRecord sanity failure -> batched repair
# ---------------------------------------------------------------------------
def test_pair_16_f15_f22_nested_subrecord_sanity_failure_and_batched_repair(
    tmp_path: Path,
) -> None:
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.extraction.graph import ExtractionGraph

    schema_yaml = render_schema_yaml(
        "nested_repair",
        {
            "fields": {
                "record_id": {"type": "str", "required": True},
                "metric_value": {
                    "type": "str",
                    "required": True,
                    "validators": [{"name": "numeric_quantity", "on_error": "retry"}],
                },
                "sub_measurements": {
                    "type": "list[SubRecord]",
                    "required": True,
                    "sub_fields": {
                        "channel": {"type": "str", "required": True},
                        "reading": {"type": "float", "required": True},
                    },
                },
            },
            "compare_fields": ["record_id", "metric_value", "sub_measurements"],
        },
    )
    sp = tmp_path / "schema.yaml"
    sp.write_text(schema_yaml, encoding="utf-8")
    cfg = load_schema_from_yaml(sp)
    _, out_cls = create_all_models(cfg)

    def _structured_handler(_msgs: Any, *, schema: Any, **_kw: Any) -> Any:
        sname = getattr(schema, "__name__", "")
        if "Patch" in sname or "Repair" in sname:
            if "repairs" in getattr(schema, "model_fields", {}):
                return {
                    "repairs": [
                        {
                            "index": 1,
                            "record": {
                                "record_id": "R2",
                                "metric_value": "42.5",
                                "sub_measurements": [{"channel": "c1", "reading": 4.2}],
                            },
                        }
                    ]
                }
            return {"metric_value": "42.5"}
        return {
            "records": [
                {
                    "record_id": "R1",
                    "metric_value": "10.0",
                    "sub_measurements": [{"channel": "c1", "reading": 1.0}],
                },
                {
                    "record_id": "R2",
                    "metric_value": "INVALID_NUM",
                    "sub_measurements": [{"channel": "c1", "reading": 4.2}],
                },
                {
                    "record_id": "R3",
                    "metric_value": "30.0",
                    "sub_measurements": [{"channel": "c1", "reading": 3.0}],
                },
            ]
        }

    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_handler=_structured_handler,
    )
    graph = ExtractionGraph(llm=llm, output_model=out_cls, ingestion_dir=tmp_path / "ing")
    state = graph.run("Doc with R1, R2, R3.", doc_id="doc_repair")
    recs = state["extracted_data"].records
    assert len(recs) == 3
    assert recs[1].metric_value == "42.5"
    assert recs[1].sub_measurements[0].reading == pytest.approx(4.2)


# ---------------------------------------------------------------------------
# 17. F17 + F18: FINISH_REASON_LENGTH auto-switch -> compact cursor >10 batches
# ---------------------------------------------------------------------------
def test_pair_17_f17_f18_truncation_auto_switch_and_compact_cursor(
    tmp_path: Path,
) -> None:
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.extraction.graph import ExtractionGraph

    sp = tmp_path / "schema.yaml"
    sp.write_text(
        render_schema_yaml(
            "auto_batch",
            {
                "fields": {
                    "record_id": {"type": "str", "required": True},
                    "val": {"type": "str"},
                },
                "compare_fields": ["record_id", "val"],
            },
        ),
        encoding="utf-8",
    )
    _, out_cls = create_all_models(load_schema_from_yaml(sp))

    batch_calls: List[int] = []
    human_lengths: List[int] = []

    def _handler(msgs: Any, *, schema: Any, **_kw: Any) -> Any:
        _ = schema
        human = "\n".join(str(m.content) for m in msgs if m.type == "human")
        if not batch_calls:
            batch_calls.append(0)
            return {
                "finish_reason": "FINISH_REASON_LENGTH",
                "data": {"records": [{"record_id": "R0", "val": "0"}]},
            }
        b_idx = len(batch_calls)
        batch_calls.append(b_idx)
        human_lengths.append(len(human))
        if b_idx <= 12:
            return {"records": [{"record_id": f"R{b_idx:02d}", "val": str(b_idx)}]}
        return {"records": []}

    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_handler=_handler,
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=out_cls,
        ingestion_dir=tmp_path / "ing",
        structured_output_batch_size=0,
        max_structured_output_batches=20,
    )
    state = graph.run("Dense document.", doc_id="doc_dense")
    recs = state["extracted_data"].records
    assert len(recs) == 12
    assert len(batch_calls) >= 13
    # Compact cursor keeps prompt growth sub-quadratic (<< 12 * full JSON growth)
    assert max(human_lengths) - min(human_lengths) < 2000


# ---------------------------------------------------------------------------
# 18. F17 + F19: FINISH_REASON_LENGTH auto-batch + prefix-aligned SystemMessage
# ---------------------------------------------------------------------------
def test_pair_18_f17_f19_truncation_auto_batch_with_prefix_aligned_system_message(
    tmp_path: Path,
) -> None:
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.extraction.graph import ExtractionGraph

    spec = make_wide_schema_fields(30, include_complex=False)
    sp = tmp_path / "schema.yaml"
    sp.write_text(render_schema_yaml("wide_prefix", spec), encoding="utf-8")
    _, out_cls = create_all_models(load_schema_from_yaml(sp))

    step = {"n": 0}

    def _handler(_msgs: Any, **_kw: Any) -> Any:
        step["n"] += 1
        if step["n"] == 1:
            return {"finish_reason": "FINISH_REASON_LENGTH", "data": {"records": []}}
        if step["n"] == 2:
            return {"records": [{"record_id": "R1", "entity_label": "E1"}]}
        return {"records": []}

    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_handler=_handler,
    )
    graph = ExtractionGraph(llm=llm, output_model=out_cls, ingestion_dir=tmp_path / "ing")
    state = graph.run(
        "Document content.",
        doc_id="doc_p18",
        system_instruction="SYS_PREFIX_ANCHOR",
    )
    assert len(state["extracted_data"].records) == 1

    prefixes = [c["system_prefix"] for c in llm.calls if c["system_prefix"]]
    assert len(prefixes) >= 3
    # All SystemMessages share identical cacheable prefix across agent -> single -> batched
    assert len(set(prefixes)) == 1


# ---------------------------------------------------------------------------
# 19. F18 + F21: multi-batch cursor + component_role + .12g cross-batch dedup
# ---------------------------------------------------------------------------
def test_pair_19_f18_f21_multibatch_cursor_with_component_role_and_12g_dedup(
    tmp_path: Path,
) -> None:
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.extraction.graph import ExtractionGraph

    sp = tmp_path / "schema.yaml"
    sp.write_text(
        render_schema_yaml(
            "batch_dedup",
            {
                "fields": {
                    "compound_id": {"type": "str", "required": True},
                    "component_role": {"type": "str", "required": True},
                    "reading": {"type": "float", "required": True},
                },
                "compare_fields": ["compound_id", "component_role", "reading"],
                "dedup_key_fields": ["compound_id", "component_role", "reading"],
            },
        ),
        encoding="utf-8",
    )
    _, out_cls = create_all_models(load_schema_from_yaml(sp))

    batches = [
        {"records": [{"compound_id": "C1", "component_role": "ligand", "reading": 1.23456789012}]},
        {"records": [{"compound_id": "C1", "component_role": "ligand", "reading": 1.23456789013}]},
        {
            "records": [
                {"compound_id": "C1", "component_role": "counterion", "reading": 1.23456789012}
            ]
        },
        {"records": [{"compound_id": "C1", "component_role": "ligand", "reading": 1.23456789012}]},
        {"records": []},
    ]
    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=batches,
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=out_cls,
        ingestion_dir=tmp_path / "ing",
        structured_output_batch_size=1,
        max_structured_output_batches=10,
        enable_record_dedup=True,
    )
    state = graph.run("Multi-batch doc.", doc_id="doc_p19")
    recs = state["extracted_data"].records
    # Batch 2 (.12g distinct) and batch 3 (distinct role) kept; batch 4 (dup of batch 1) converges
    assert len(recs) == 3


# ---------------------------------------------------------------------------
# 20. F19 + F25: agent_llm vs llm + SystemMessage prefix stability
# ---------------------------------------------------------------------------
def test_pair_20_f19_f25_agent_llm_vs_llm_and_prefix_stability(tmp_path: Path) -> None:
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.extraction.graph import ExtractionGraph

    sp = tmp_path / "schema.yaml"
    sp.write_text(
        render_schema_yaml(
            "split_llm",
            {
                "fields": {"record_id": {"type": "str"}, "val": {"type": "str"}},
                "compare_fields": ["record_id", "val"],
            },
        ),
        encoding="utf-8",
    )
    _, out_cls = create_all_models(load_schema_from_yaml(sp))

    agent_llm = FakeChatModel(model_name="fast-agent", responses=[AIMessage(content="READY")])
    main_llm = FakeChatModel(
        model_name="main-structured",
        structured_responses=[{"records": [{"record_id": "R1", "val": "ok"}]}],
    )
    repair_llm = FakeChatModel(model_name="repair-llm")

    graph = ExtractionGraph(
        llm=main_llm,
        agent_llm=agent_llm,
        repair_llm=repair_llm,
        output_model=out_cls,
        ingestion_dir=tmp_path / "ing",
    )
    state = graph.run(
        '<visual id="Fig_1" type="table">\n> Summary\n</visual>\nText',
        doc_id="doc_p20",
        system_instruction="UNIFORM_SYSTEM_PREFIX",
    )
    assert len(state["extracted_data"].records) == 1
    assert len(agent_llm.calls) == 1
    assert len(main_llm.calls) == 1
    assert agent_llm.calls[0]["system_prefix"] == main_llm.calls[0]["system_prefix"]


# ---------------------------------------------------------------------------
# 21. F20 + F26: is_markush_applicable suppression + readonly cross-visual
# ---------------------------------------------------------------------------
def test_pair_21_f20_f26_markush_false_loop_suppression_and_readonly_cross_visual(
    tmp_path: Path,
) -> None:
    from ae.core.schema.domain_tools.chemistry import is_markush_applicable
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.extraction.graph import ExtractionGraph
    from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
    from ae.ingestion.service import VisualParsingService, check_cross_visual_label_consistency

    # Non-Markush bioorganic text containing R-like labels (e.g. R-enantiomer, R1=0.99)
    doc_text = (
        "Bioorganic evaluation of (R)-enantiomer inhibitor 1a. "
        "Regression R2 = 0.99 across assay replicates."
    )
    assert is_markush_applicable(doc_text) is False

    sp = tmp_path / "schema.yaml"
    sp.write_text(
        render_schema_yaml(
            "bio_schema",
            {
                "fields": {"compound_id": {"type": "str"}, "ic50": {"type": "str"}},
                "compare_fields": ["compound_id", "ic50"],
            },
            tools=["assemble_markush_smiles"],
        ),
        encoding="utf-8",
    )
    _, out_cls = create_all_models(load_schema_from_yaml(sp))

    llm = FakeChatModel(
        responses=[AIMessage(content="READY")],
        structured_responses=[{"records": [{"compound_id": "1a", "ic50": "5 nM"}]}],
    )
    graph = ExtractionGraph(llm=llm, output_model=out_cls, ingestion_dir=tmp_path / "ing")
    state = graph.run(doc_text, doc_id="bio_doc")
    assert len(state["extracted_data"].records) == 1
    # Must not bounce back into agent_node on false Markush reminder
    assert 1 <= len(llm.calls) <= 2
    assert sum(1 for c in llm.calls if c["mode"] == "agent") <= 1
    assert sum(1 for c in llm.calls if c["mode"] == "structured") == 1

    # Cross-visual read-only check on unrequested cached visuals
    pytest.importorskip("rdkit")
    art = ArtifactManager("bio_doc", base_dir=tmp_path / "ing")
    unreq_json = art.parsed_visuals_dir / "Scheme_2.json"
    unreq_payload = {
        "visual_id": "Scheme_2",
        "entities": [
            {"label": "1a", "smiles": "CC(=O)O", "provenance_status": "verified"}
        ],
    }
    unreq_json.write_text(json.dumps(unreq_payload), encoding="utf-8")
    before_bytes = unreq_json.read_bytes()

    e1 = SimpleNamespace(
        label="1a", smiles="CCO", provenance_status="verified", oracle_notes=""
    )
    e2 = SimpleNamespace(
        label="1a", smiles="CC(=O)O", provenance_status="verified", oracle_notes=""
    )
    flagged = check_cross_visual_label_consistency({"Scheme_1": [e1], "Scheme_2": [e2]})
    assert "Scheme_1" in flagged and "Scheme_2" in flagged

    # Service initialized in same dir did not mutate unrequested Scheme_2.json on disk
    _ = VisualParsingService(ingestion_dir=tmp_path / "ing")
    assert unreq_json.read_bytes() == before_bytes


# ---------------------------------------------------------------------------
# 22. F21 + F22: (tool, compound_id, component_role) preserved across repair
# ---------------------------------------------------------------------------
def test_pair_22_f21_f22_component_role_preserved_across_record_repair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.tools import tool as lc_tool

    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.core.schema.tools import DEFAULT_TOOL_REGISTRY, RegisteredToolProvider
    from ae.extraction.graph import ExtractionGraph

    sp = tmp_path / "schema.yaml"
    sp.write_text(
        render_schema_yaml(
            "repair_roles",
            {
                "fields": {
                    "compound_id": {"type": "str", "required": True},
                    "component_role": {"type": "str", "required": True},
                    "value": {
                        "type": "str",
                        "required": True,
                        "validators": [{"name": "numeric_quantity", "on_error": "retry"}],
                    },
                },
                "compare_fields": ["compound_id", "component_role", "value"],
            },
        ),
        encoding="utf-8",
    )
    _, out_cls = create_all_models(load_schema_from_yaml(sp))

    @lc_tool
    def lookup_role(compound_id: str, component_role: str) -> str:
        """Lookup compound role."""
        return json.dumps(
            {"compound_id": compound_id, "component_role": component_role, "value": "14.2"}
        )

    monkeypatch.setitem(
        DEFAULT_TOOL_REGISTRY._providers,
        "lookup_role",
        RegisteredToolProvider(
            name="lookup_role",
            build_tool=lambda **_: lookup_role,
            is_applicable=lambda _txt: True,
            auto_remind=False,
        ),
    )

    def _structured(msgs: Any, *, schema: Any, **_kw: Any) -> Any:
        sname = getattr(schema, "__name__", "")
        if "Patch" in sname or "Repair" in sname:
            joined = "\n".join(str(m.content) for m in msgs)
            assert "ligand" in joined and "metal_core" in joined
            if "repairs" in getattr(schema, "model_fields", {}):
                return {
                    "repairs": [
                        {
                            "index": 1,
                            "record": {
                                "compound_id": "M1",
                                "component_role": "ligand",
                                "value": "14.2",
                            },
                        }
                    ]
                }
            return {"value": "14.2"}
        return {
            "records": [
                {"compound_id": "M1", "component_role": "metal_core", "value": "1.0"},
                {"compound_id": "M1", "component_role": "ligand", "value": "BAD_VAL"},
                {"compound_id": "M2", "component_role": "ligand", "value": "9.5"},
            ]
        }

    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_role",
                        "args": {"compound_id": "M1", "component_role": "metal_core"},
                        "id": "a",
                    },
                    {
                        "name": "lookup_role",
                        "args": {"compound_id": "M1", "component_role": "ligand"},
                        "id": "b",
                    },
                ],
            ),
            AIMessage(content="READY"),
        ],
        structured_handler=_structured,
    )
    graph = ExtractionGraph(
        llm=llm, output_model=out_cls, tools=["lookup_role"], ingestion_dir=tmp_path / "ing"
    )
    state = graph.run("Complex M1 with ligand and metal_core.", doc_id="doc_p22")
    recs = state["extracted_data"].records
    assert recs[1].component_role == "ligand"
    assert recs[1].value == "14.2"


# ---------------------------------------------------------------------------
# 23. F1 + F2: HITL KEEP_BASELINE + locked_sections before audit
# ---------------------------------------------------------------------------
def test_pair_23_f1_f2_hitl_keep_baseline_to_scoped_rulings_and_audit_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dspy_predict_router: Any,
) -> None:
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.models import (
        ColumnInstructions,
        GeneralizedColumnsOutput,
        REConflict,
        ResolutionOption,
    )
    from ae.semantic_optimization.steps.generalization import (
        _scope_rulings_hash,
        _write_rulings_hash,
        run_generalization,
    )

    ds = build_synthetic_dataset(tmp_path, dataset_name="f1_f2_ds", num_docs=2)
    fields = ["record_id", "entity_label", "value", "unit"]
    router = dspy_predict_router(_make_standard_dspy_routes(fields))

    ctx = RunContext(
        task_name="f1_f2_ds",
        doc_ids=ds["doc_ids"],
        gt_path=ds["gt_path"],
        ingestion_dir=ds["ingestion_dir"],
        baseline_prompt_path=ds["baseline_path"],
        schema_path=ds["schema_path"],
        teacher_lm=make_fake_lm(),
        artifacts_dir=tmp_path / "semopt",
        interactive=True,
    )

    conflict = REConflict(
        conflict_id="c_keep_1",
        scope="column:value",
        conflict_type="BASELINE_POLICY_CONFLICT",
        document_id="doc_01",
        row_id="row_1",
        raw_text_quote="10.0",
        gt_value="10.0",
        conflicting_value_or_rule="RAW_EXPLANATION_LITERAL_42",
        explanation="RAW_EXPLANATION_LITERAL_42 should never leak into KEEP_BASELINE decision_text",
        options=[
            ResolutionOption(
                action_type="KEEP_BASELINE",
                label="Keep baseline",
                proposed_rule_or_value="Keep existing baseline rule for value.",
            )
        ],
    )
    monkeypatch.setattr(ctx.resolver, "input_fn", lambda _p="": "1")
    ruling, _ = ctx.resolver.resolve(conflict)
    assert "RAW_EXPLANATION_LITERAL_42" not in ruling.decision_text

    # Seed iter 1 locked section & iter 2 changed_scopes={"column:unit"}
    iter1_prompt = (
        "RECORD SELECTION\nKeep rows.\n\n---\n\n"
        "VALUE\nLOCKED_VALUE_SECTION\n\n---\n\n"
        "UNIT\nOld unit section\n"
    )
    p1 = ctx.artifacts.get_path("generalization", "", "candidate_prompt.txt", iteration=1)
    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_text(iter1_prompt, encoding="utf-8")
    for f in fields:
        col_p = ctx.artifacts.get_path("generalization", "columns", f"{f}.json", iteration=1)
        col_p.parent.mkdir(parents=True, exist_ok=True)
        col_out = GeneralizedColumnsOutput(
            Semantic_Core_generalized=f"Core for {f}",
            Analytical_and_Binding_Policy=f"Extract {f}.",
            Instructions=ColumnInstructions(
                Column_Inclusion_Instructions=[f"Extract {f}."],
            ),
        )
        col_p.write_text(col_out.model_dump_json(indent=2), encoding="utf-8")
        _write_rulings_hash(col_p, _scope_rulings_hash(ctx, f"column:{f}"))

    # Seed empty positive/negative/consolidation artifacts for iter 2
    ctx.current_iteration = 2
    for phase in ("positive", "negative"):
        (ctx.artifacts.get_phase_dir(phase, "rows")).mkdir(parents=True, exist_ok=True)
    run_generalization(ctx, changed_scopes={"column:unit"})

    audit_calls = router.calls_by_signature.get("PromptContradictionAudit", [])
    if audit_calls:
        draft_passed = audit_calls[0]["kwargs"].get("draft_prompt", "")
        assert "LOCKED_VALUE_SECTION" in draft_passed
    gen_col_calls = router.calls_by_signature.get("ColumnGeneralization", [])
    for call in gen_col_calls:
        assert "RAW_EXPLANATION_LITERAL_42" not in call["kwargs"].get("expert_rulings", "")


# ---------------------------------------------------------------------------
# 24. F1 + F4: "rows" HITL update -> columns/*.json cache invalidation
# ---------------------------------------------------------------------------
def test_pair_24_f1_f4_rows_hitl_update_invalidates_column_generalization_cache(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.models import ExpertRuling
    from ae.semantic_optimization.steps.generalization import run_generalization

    ds = build_synthetic_dataset(tmp_path, dataset_name="f1_f4_ds", num_docs=2)
    fields = ["record_id", "entity_label", "value", "unit"]
    router = dspy_predict_router(_make_standard_dspy_routes(fields))

    ctx = RunContext(
        task_name="f1_f4_ds",
        doc_ids=ds["doc_ids"],
        gt_path=ds["gt_path"],
        ingestion_dir=ds["ingestion_dir"],
        baseline_prompt_path=ds["baseline_path"],
        schema_path=ds["schema_path"],
        teacher_lm=make_fake_lm(),
        artifacts_dir=tmp_path / "semopt",
        resume=True,
        interactive=False,
    )
    ctx.current_iteration = 1
    run_generalization(ctx)
    first_col_calls = len(router.calls_by_signature.get("ColumnGeneralization", []))
    assert first_col_calls >= 1

    # Add a new "rows" policy ruling -> must invalidate columns/*.json under resume=True
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="row_ruling_1",
            scope="rows",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="GENERALIZE",
            decision_text="Include every distinct experimental row.",
        )
    )
    run_generalization(ctx)
    second_col_calls = len(router.calls_by_signature.get("ColumnGeneralization", []))
    assert second_col_calls > first_col_calls


# ---------------------------------------------------------------------------
# 25. F2 + F23: patch PromptHarmonization + column_batch_size + locked_sections
# ---------------------------------------------------------------------------
def test_pair_25_f2_f23_patch_harmonization_column_batch_size_and_locked_sections(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    from ae.core.config.settings import Settings
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.steps.generalization import run_generalization
    from ae.semantic_optimization.steps.positive_analysis import run_positive_analysis

    wide = make_wide_schema_fields(22, include_complex=False)
    ds = build_synthetic_dataset(tmp_path, dataset_name="f2_f23_ds", num_docs=2, fields=wide)
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        extra_semopt={"semantic_optimization": {"execution": {"column_batch_size": 10}}},
    )
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    assert settings.semantic_optimization.execution.column_batch_size == 10

    fields = list(wide["fields"].keys())
    router = dspy_predict_router(_make_standard_dspy_routes(fields))

    ctx = RunContext(
        task_name="f2_f23_ds",
        doc_ids=ds["doc_ids"],
        gt_path=ds["gt_path"],
        ingestion_dir=ds["ingestion_dir"],
        baseline_prompt_path=ds["baseline_path"],
        schema_path=ds["schema_path"],
        teacher_lm=make_fake_lm(),
        artifacts_dir=tmp_path / "semopt",
        config_path=cfg_dir,
        interactive=False,
    )
    ctx.current_iteration = 1
    run_positive_analysis(ctx)
    pos_col_calls = router.calls_by_signature.get("PositiveColumnAnalysis", [])
    # 22 columns / column_batch_size=10 => 3 batches per doc (>= 3 calls)
    assert len(pos_col_calls) >= 3

    run_generalization(ctx)
    harm_calls = router.calls_by_signature.get("PromptHarmonization", [])
    assert len(harm_calls) >= 1


# ---------------------------------------------------------------------------
# 26. F3 + F23: min_train_docs + strict_f1 early-stop + tier_4a_model scope
# ---------------------------------------------------------------------------
def test_pair_26_f3_f23_min_train_docs_strict_f1_and_tier4a_scope(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.graph import SemanticOptimizationGraph

    ds = build_synthetic_dataset(tmp_path, dataset_name="f3_f23_ds", num_docs=8)
    train_docs = ds["doc_ids"][:6]
    val_docs = ds["doc_ids"][6:8]
    fields = ["record_id", "entity_label", "value", "unit"]

    router = dspy_predict_router(_make_standard_dspy_routes(fields))
    lm_4a = make_fake_lm("mock-4a")
    lm_4b = make_fake_lm("mock-4b")

    re_client = make_fake_re_client(
        records_by_doc={
            d: [
                {
                    "record_id": f"R{idx:02d}",
                    "entity_label": f"Entity_{idx:02d}",
                    "value": f"{idx * 10}.0",
                    "unit": "mg/L",
                }
            ]
            for idx, d in enumerate(ds["doc_ids"], 1)
        }
    )

    ctx = RunContext(
        task_name="f3_f23_ds",
        doc_ids=train_docs,
        gt_path=ds["gt_path"],
        ingestion_dir=ds["ingestion_dir"],
        baseline_prompt_path=ds["baseline_path"],
        schema_path=ds["schema_path"],
        re_client=re_client,
        teacher_lm=lm_4b,
        tier_4a_lm=lm_4a,
        artifacts_dir=tmp_path / "semopt",
        initial_docs=2,
        step_size=2,
        interactive=False,
        enable_semantic_judge=False,
    )
    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=train_docs,
        val_doc_ids=val_docs,
        f1_threshold=0.95,
        initial_docs=2,
        step_size=2,
    )
    with dspy.context(lm=lm_4b):
        final_state = graph.run()

    # Must NOT early-stop before all 6 train docs are processed
    assert len(final_state["active_doc_ids"]) == 6
    assert final_state["early_stopped"] is True

    # Consolidation MUST use teacher LM (4b), NOT tier_4a_lm (4a)
    for cons_lm in router.lms_by_signature.get("ColumnConsolidation", []):
        assert cons_lm is not lm_4a
    for pos_lm in router.lms_by_signature.get("PositiveColumnAnalysis", []):
        assert pos_lm is lm_4a


# ---------------------------------------------------------------------------
# 27. F3 + F26: Hybrid Anchor/Residual + Pareto Auto-Rollback + early_stop gate
# ---------------------------------------------------------------------------
def test_pair_27_f3_f26_hybrid_anchor_residual_pareto_rollback_and_early_stop(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.graph import SemanticOptimizationGraph

    ds = build_synthetic_dataset(tmp_path, dataset_name="f3_f26_ds", num_docs=8)
    train_docs = ds["doc_ids"][:6]
    val_docs = ds["doc_ids"][6:8]
    val_set = set(val_docs)
    fields = ["record_id", "entity_label", "value", "unit"]
    dspy_predict_router(_make_standard_dspy_routes(fields))

    val_round = {"n": 0}
    doc3_seen = {"done": False}

    def _extractor(doc_id: str | None, _text: str, _sig: Any) -> List[Dict[str, Any]]:
        idx = int((doc_id or "doc_07").split("_")[-1])
        unit_val = "mg/L"
        if doc_id == "doc_03" and not doc3_seen["done"]:
            # Iter 2 residual check sees a mismatch on doc_03 so it runs generalization + val eval
            doc3_seen["done"] = True
            unit_val = "WRONG"
        if doc_id in val_set:
            val_round["n"] += 1
            # Iter 2 val calls (3 & 4) drop unit accuracy to trigger Pareto Auto-Rollback
            if val_round["n"] in (3, 4):
                unit_val = "WRONG"
        return [
            {
                "record_id": f"R{idx:02d}",
                "entity_label": f"Entity_{idx:02d}",
                "value": f"{idx * 10}.0",
                "unit": unit_val,
            }
        ]

    re_client = make_fake_re_client(extractor_fn=_extractor)
    ctx = RunContext(
        task_name="f3_f26_ds",
        doc_ids=train_docs,
        gt_path=ds["gt_path"],
        ingestion_dir=ds["ingestion_dir"],
        baseline_prompt_path=ds["baseline_path"],
        schema_path=ds["schema_path"],
        re_client=re_client,
        teacher_lm=make_fake_lm(),
        artifacts_dir=tmp_path / "semopt",
        initial_docs=2,
        step_size=2,
        interactive=False,
        enable_semantic_judge=False,
        residual_enabled=True,
        pareto_regression_threshold=0.01,
    )
    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=train_docs,
        val_doc_ids=val_docs,
        f1_threshold=0.95,
        initial_docs=2,
        step_size=2,
        pareto_regression_threshold=0.01,
    )
    with dspy.context(lm=ctx.teacher_lm):
        final_state = graph.run()

    assert len(final_state["active_doc_ids"]) == 6
    assert len(final_state["pareto_rollback_history"]) >= 1
    assert final_state["best_f1"] >= 0.95


# ---------------------------------------------------------------------------
# 28. F4 + F25: generalization.py cache key + clean non-tagged EXPERT RULINGS
# ---------------------------------------------------------------------------
def test_pair_28_f4_f25_generalization_cache_key_and_clean_non_tagged_rulings(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.models import ExpertRuling
    from ae.semantic_optimization.steps.generalization import (
        _compute_col_cache_key,
        run_generalization,
    )

    ds = build_synthetic_dataset(tmp_path, dataset_name="f4_f25_ds", num_docs=2)
    fields = ["record_id", "entity_label", "value", "unit"]
    dspy_predict_router(_make_standard_dspy_routes(fields))

    ctx = RunContext(
        task_name="f4_f25_ds",
        doc_ids=ds["doc_ids"],
        gt_path=ds["gt_path"],
        ingestion_dir=ds["ingestion_dir"],
        baseline_prompt_path=ds["baseline_path"],
        schema_path=ds["schema_path"],
        teacher_lm=make_fake_lm(),
        artifacts_dir=tmp_path / "semopt",
        resume=True,
        interactive=False,
    )
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="r_clean",
            scope="column:value",
            conflict_type="CONDITIONAL_BRANCH_NEEDED",
            action_type="ADD_CONDITION",
            decision_text="Prefer SI unit magnitude.",
        )
    )
    rendered = ctx.rulings_store.format_rulings_for_prompt("column:value", only_policy_rules=True)
    assert "CONDITIONAL_BRANCH_NEEDED -> ADD_CONDITION" not in rendered
    assert "Prefer SI unit magnitude." in rendered

    # Cache key must change when consolidated_policy changes
    ctx.current_iteration = 1
    cons_path = ctx.artifacts.get_path("consolidation", "columns", "value.json", iteration=1)
    cons_path.parent.mkdir(parents=True, exist_ok=True)
    cons_path.write_text(
        json.dumps({"Analytical_and_Binding_Policy": "Policy A"}),
        encoding="utf-8",
    )
    key_a = _compute_col_cache_key(ctx, "value", [], [])

    cons_path.write_text(
        json.dumps({"Analytical_and_Binding_Policy": "Policy B"}),
        encoding="utf-8",
    )
    key_b = _compute_col_cache_key(ctx, "value", [], [])
    assert key_a != key_b

    run_generalization(ctx)
    assert Path(ctx.generated_prompt_path).exists()


# ---------------------------------------------------------------------------
# 29. F16 + F24: list/dict/SubRecord + coverage weights + compact judge JSON
# ---------------------------------------------------------------------------
def test_pair_29_f16_f24_complex_types_coverage_weights_and_compact_judge_json() -> None:
    from ae.core.evaluation.matcher import RecordMatcher

    class _Sub(BaseModel):
        channel: str
        reading: float

    class _Rec(BaseModel):
        record_id: str
        tags: List[str]
        conditions: Dict[str, float]
        sub_measurements: List[_Sub]
        rare_note: str | None = None
        common_note: str = "same"
        extra_01: str | None = None
        extra_02: str | None = None

    judge = StubJudgeLLM(default_match="YES")
    matcher = RecordMatcher(
        fields_to_compare=[
            "record_id",
            "tags",
            "conditions",
            "sub_measurements",
            "rare_note",
            "common_note",
            "extra_01",
            "extra_02",
        ],
        float_tolerance=0.05,
        student_llm=judge,
        enable_semantic_judge=True,
    )
    gts = [
        _Rec(
            record_id=f"R{i}",
            tags=["a", "b"],
            conditions={"T": 25.0 + i, "P": 1.0},
            sub_measurements=[_Sub(channel="ch1", reading=1.0 + i)],
            rare_note="only_row_0" if i == 0 else None,
        )
        for i in range(10)
    ]
    preds = [
        _Rec(
            record_id=f"R{i}",
            tags=["b", "a"],
            conditions={"P": 1.0, "T": 25.0 + i},
            sub_measurements=[_Sub(channel="ch1", reading=1.0 + i)],
            rare_note="row_0_paraphrase" if i == 0 else None,
        )
        for i in range(10)
    ]

    rep = matcher.evaluate_pairs(preds, gts)
    assert rep["f1"] == pytest.approx(1.0)
    assert len(judge.calls) == 1
    user_prompt = judge.calls[0]["user_prompt"]
    # Compact judge JSON omits null==null fields and indent=2 pretty printing
    assert '"extra_01": null' not in user_prompt
    assert '"extra_02": null' not in user_prompt


# ---------------------------------------------------------------------------
# 30. F24 + F26: TaskMetric + _normalize_text + max_judge_batch_size
# ---------------------------------------------------------------------------
def test_pair_30_f24_f26_task_metric_diagnostics_normalize_text_and_batch_size() -> None:
    from ae.core.evaluation.metrics import TaskMetric

    class _Rec(BaseModel):
        record_id: str
        label: str
        a_value: str
        a_unit: str

    judge = StubJudgeLLM(default_match="YES")
    metric = TaskMetric(
        task_config={"name": "t30", "compare_fields": ["record_id", "label", "a_value", "a_unit"]},
        float_tolerance=0.05,
        student_llm=judge,
        enable_semantic_judge=True,
        max_judge_batch_size=2,
    )
    assert metric.matcher._normalize_text("Alpha–Beta  1") == "Alpha-Beta1"
    assert metric.matcher._normalize_text("Alpha") != metric.matcher._normalize_text("alpha")

    gts = [
        _Rec(record_id=f"R{i}", label=f"Compound-{i}", a_value="10", a_unit="mg/L")
        for i in range(4)
    ]
    preds = [
        _Rec(record_id=f"R{i}", label=f"compound {i} salt", a_value="10", a_unit="mg/L")
        for i in range(4)
    ]

    score = metric(
        example=dspy.Example(extracted_data={"records": [g.model_dump() for g in gts]}),
        prediction=dspy.Prediction(extracted_data={"records": [p.model_dump() for p in preds]}),
    )
    assert score == pytest.approx(1.0)
    # 4 discrepant pairs batched at max_judge_batch_size=2 => 2 judge calls
    assert len(judge.calls) == 2
    assert all(c["is_batch"] for c in judge.calls)


# ---------------------------------------------------------------------------
# 31. F5 + R8: isolated --dataset pipeline preserves protected backup SHA256
# ---------------------------------------------------------------------------
def test_pair_31_f5_r8_isolated_dataset_pipeline_preserves_protected_backup_sha256(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ae.core.config.settings import Settings
    from ae.core.evaluation.runner import evaluate_extractions
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.extraction.graph import ExtractionGraph
    from ae.ingestion.parsers.gemini.parser import GeminiParser

    monkeypatch.setenv("GEMINI_API_KEY", "offline-dummy-key")
    before_sha = verify_protected_agent_untouched()
    ds = build_synthetic_dataset(
        tmp_path,
        dataset_name="r8_iso",
        num_docs=2,
        include_ingested_md=False,
    )
    cfg_dir = build_isolated_config_dir(tmp_path)
    settings = Settings.load(
        config_path=cfg_dir,
        load_env_file=False,
        dataset="r8_iso",
        dataset_root=ds["dataset_root"],
    )

    # 1. Ingestion
    parser = GeminiParser(settings.ingestion)
    parser._client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "parse_text": "Synthetic text R01 Entity_01 10.0 mg/L",
            "classify": {"visuals": [], "discarded_ids": []},
            "default": "ok",
        },
    )
    for idx, doc_id in enumerate(ds["doc_ids"], 1):
        md = parser.parse(ds["pdf_dir"] / f"{doc_id}.pdf")
        assert md.strip()
        # 2. Extraction
        _, out_cls = create_all_models(load_schema_from_yaml(settings.paths.schema_file))
        llm = FakeChatModel(
            responses=[AIMessage(content="READY")],
            structured_responses=[
                {
                    "records": [
                        {
                            "record_id": f"R{idx:02d}",
                            "entity_label": f"Entity_{idx:02d}",
                            "value": f"{idx * 10}.0",
                            "unit": "mg/L",
                        }
                    ]
                }
            ],
        )
        graph = ExtractionGraph(
            llm=llm, output_model=out_cls, ingestion_dir=settings.paths.ingestion_dir
        )
        state = graph.run(md, doc_id=doc_id)
        out_path = settings.paths.extracted_dir / f"{doc_id}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"extraction": state["extracted_data"].model_dump(mode="json")}),
            encoding="utf-8",
        )

    # 3. Evaluation
    report = evaluate_extractions(
        extracted_dir=settings.paths.extracted_dir,
        schema_path=settings.paths.schema_file,
        splits_file=settings.paths.splits_file,
        gt_variants={"raw": settings.paths.ground_truth_file},
        split="test",
        enable_semantic_judge=False,
        settings=settings,
    )
    assert report["variants"]["raw"]["overall"]["strict_micro_f1"] == pytest.approx(1.0)

    if PROTECTED_AGENT_PATH.exists():
        after_sha = compute_file_sha256(PROTECTED_AGENT_PATH)
        assert after_sha == PROTECTED_AGENT_SHA256
        assert after_sha == before_sha
