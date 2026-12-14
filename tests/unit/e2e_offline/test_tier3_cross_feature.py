"""Tier 3: Pairwise cross-feature combination E2E tests (offline, >= 30 pairs).

Covers genuine multi-module & pairwise interactions across F1–F26 and R8 using
the offline stubs, synthetic builders, and SHA-256 backup guard from ``conftest.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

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


# ---------------------------------------------------------------------------
# 32. BUG-005 + BUG-006: Distiller -> save_agent -> load_agent_as_object round-trip
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_pair_32_distiller_save_load_roundtrip_and_clean_used_tools(
    tmp_path: Path,
) -> None:
    from ae.core.evaluation.matcher import RecordMatcher
    from ae.core.exceptions import UseCaseExecutionError
    from ae.core.schema.config import FieldSpec, SchemaConfig
    from ae.core.schema.dynamic_models import create_all_models
    from ae.core.schema.loader import create_signature
    from ae.core.storage import AgentRepository
    from ae.extraction.agent import UniversalExtractor
    from ae.extraction.graph import ExtractionGraph
    from ae.extraction.manager import AgentManager
    from ae.syntactic_optimization.distiller import (
        DistillationConfig,
        ErrorDrivenDistiller,
        StudentDistillationPatch,
    )

    instr_file = tmp_path / "base_instr.txt"
    base_instr = "Extract target compound measurements."
    instr_file.write_text(base_instr, encoding="utf-8")

    schema_cfg = SchemaConfig(
        name="DistillRoundtrip",
        fields={
            "compound_id": FieldSpec(type=str, required=True),
            "value": FieldSpec(type=str, required=True),
        },
        compare_fields=["compound_id", "value"],
        instruction_file=str(instr_file),
    )
    rec_cls, out_cls = create_all_models(schema_cfg)
    sig_cls = create_signature(schema_cfg, rec_cls, out_cls, instruction=base_instr)
    task_bundle = {
        "config": schema_cfg,
        "signature": sig_cls,
        "record_model": rec_cls,
        "output_model": out_cls,
    }

    matcher = RecordMatcher(
        fields_to_compare=["compound_id", "value"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )

    class _FakeMetric:
        def __init__(self) -> None:
            self.matcher = matcher

        def __call__(self, ex: Any, pred: Any) -> float:
            rep = self.matcher.get_detailed_report(
                pred.extracted_data.records, ex.extracted_data.records
            )
            return float(rep["f1"])

    trainset = [
        dspy.Example(
            doc_id="tr_1",
            document_text="<!-- document_id: tr_1 -->\n\nCompound 1a value 8 mg/L.",
            extracted_data=out_cls(records=[rec_cls(compound_id="1a", value="8 mg/L")]),
        ).with_inputs("document_text")
    ]
    valset = [
        dspy.Example(
            doc_id="va_1",
            document_text="<!-- document_id: va_1 -->\n\nCompound 2a value 16 mg/L.",
            extracted_data=out_cls(records=[rec_cls(compound_id="2a", value="16 mg/L")]),
        ).with_inputs("document_text")
    ]

    rule_text = "Always preserve exact concentration units in value."

    class _Student(UniversalExtractor):
        def forward(self, document_text: str) -> dspy.Prediction:
            cur_instr = self.prog.predict.signature.instructions
            if rule_text in cur_instr:
                cid = "2a" if "va_1" in document_text else "1a"
                val = "16 mg/L" if "va_1" in document_text else "8 mg/L"
                return dspy.Prediction(
                    extracted_data=out_cls(records=[rec_cls(compound_id=cid, value=val)]),
                    used_tools=["assemble_markush_smiles"],
                )
            cid = "1a" if "tr_1" in document_text else "2a"
            return dspy.Prediction(
                extracted_data=out_cls(records=[rec_cls(compound_id=cid, value="WRONG")]),
                used_tools=[],
            )

    def _proposer(_gaps: Any, _instr: str, _descs: Dict[str, str]) -> StudentDistillationPatch:
        return StudentDistillationPatch(
            global_rules_add=[rule_text],
            rationale="Include exact units",
        )

    distiller = ErrorDrivenDistiller(
        metric=_FakeMetric(),
        proposer_fn=_proposer,
        config=DistillationConfig(max_iterations=2, min_improvement=0.05),
        schema_config=schema_cfg,
        artifacts_dir=tmp_path / "distill_art",
    )
    best_agent, dist_res = distiller.distill(
        student_agent=_Student(sig_cls),
        trainset=trainset,
        valset=valset,
    )
    assert dist_res.accepted_iterations == 1
    assert rule_text in best_agent.prog.predict.signature.instructions
    assert best_agent.prog.predict.demos == []

    # Save via AgentManager with base instruction_hash (standard SyntacticOptimizationUseCase path)
    repo = AgentRepository(agents_dir=tmp_path / "agents")
    manager = AgentManager(agent_repo=repo)
    saved_path = manager.save_agent(
        agent=best_agent,
        schema_config=schema_cfg,
        metrics={"f1": dist_res.best_val_score},
        config={"optimizer": "distill"},
        model_version="distill",
        instruction_hash=schema_cfg.get_instruction_hash(),
    )

    loaded = manager.load_agent_as_object(saved_path, task=task_bundle)
    assert rule_text in loaded.prog.predict.signature.instructions
    assert loaded.distillation_metadata.get("optimizer") == "distill"
    assert loaded.distillation_metadata.get("base_instruction_hash")

    # Verify loaded agent executes forward() with real JSON executed_tool_signatures cleanly
    fake_sig = ExtractionGraph._tool_call_signature(
        "assemble_markush_smiles", {"scaffold": "c1ccccc1[*:1]"}
    )

    class _FakeGraph:
        def run(self, **_kw: Any) -> Dict[str, Any]:
            return {
                "extracted_data": out_cls(records=[rec_cls(compound_id="2a", value="16 mg/L")]),
                "rationale": "ok",
                "messages": [],
                "completed_visuals": [],
                "executed_tool_signatures": [fake_sig],
            }

    loaded._graph = _FakeGraph()
    pred = loaded.forward("<!-- document_id: va_1 -->\n\nCompound 2a value 16 mg/L.")
    assert pred.used_tools == ["assemble_markush_smiles"]
    assert all('{"args"' not in t for t in pred.used_tools)

    # Incompatible base prompt must reject distilled agent unless allow_instruction_mismatch=True
    other_instr_file = tmp_path / "other_instr.txt"
    other_instr = "Completely different base task prompt."
    other_instr_file.write_text(other_instr, encoding="utf-8")
    other_cfg = SchemaConfig(
        name="DistillRoundtrip",
        fields=schema_cfg.fields,
        compare_fields=["compound_id", "value"],
        instruction_file=str(other_instr_file),
    )
    other_sig = create_signature(other_cfg, rec_cls, out_cls, instruction=other_instr)
    other_task = {
        "config": other_cfg,
        "signature": other_sig,
        "record_model": rec_cls,
        "output_model": out_cls,
    }
    with pytest.raises(UseCaseExecutionError) as exc_info:
        manager.load_agent_as_object(saved_path, task=other_task)
    assert isinstance(exc_info.value.__cause__, ValueError)

    overridden = manager.load_agent_as_object(
        saved_path, task=other_task, allow_instruction_mismatch=True
    )
    assert rule_text in overridden.prog.predict.signature.instructions


# ---------------------------------------------------------------------------
# 33. BUG-009 + BUG-012: E2E HITL idempotency + judge_agreement_rate accuracy
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_pair_33_hitl_idempotent_reapplication_and_judge_agreement_on_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.core.evaluation.hitl_audit import apply_audit_verdicts, build_blind_audit_queue
    from ae.core.evaluation.runner import evaluate_extractions

    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(
        "name: hitl_batch3_test\n"
        "float_tolerance: 0.05\n"
        "fields:\n"
        "  compound_id:\n"
        "    type: str\n"
        "    required: false\n"
        "  organism:\n"
        "    type: str\n"
        "    required: false\n"
        "  assay:\n"
        "    type: str\n"
        "    required: false\n"
        "compare_fields:\n"
        "  - compound_id\n"
        "  - organism\n"
        "  - assay\n",
        encoding="utf-8",
    )
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["tr_1"], "test": ["doc_1", "doc_2"]}),
        encoding="utf-8",
    )
    extracted_dir = tmp_path / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    (extracted_dir / "doc_1.json").write_text(
        json.dumps(
            {
                "extraction": {
                    "records": [{"compound_id": "1a", "organism": "E. coli", "assay": "MIC"}]
                }
            }
        ),
        encoding="utf-8",
    )
    (extracted_dir / "doc_2.json").write_text(
        json.dumps(
            {
                "extraction": {
                    "records": [{"compound_id": "2a", "organism": "S. a.", "assay": "MBC"}]
                }
            }
        ),
        encoding="utf-8",
    )
    gt_path = tmp_path / "gt.csv"
    pd.DataFrame(
        [
            ["doc_1", "1a", "B. subtilis", "MBC"],
            ["doc_2", "2a", "Staphylococcus aureus", "MIC"],
        ],
        columns=["pdf", "compound_id", "organism", "assay"],
    ).to_csv(gt_path, index=False)

    # 1. student_llm=None with enable_semantic_judge=True -> all mismatches must have
    # judge_evaluated=False
    monkeypatch.setattr(
        "ae.core.evaluation.runner._resolve_judge_and_cache_guard",
        lambda **kw: (kw.get("student_llm"), False),
    )
    rep_no_llm = evaluate_extractions(
        extracted_dir=extracted_dir,
        schema_path=schema_path,
        splits_file=splits_path,
        gt_variants={"post_audit": gt_path},
        split="test",
        student_llm=None,
        enable_semantic_judge=True,
        require_cache_disabled=True,
        enable_cache=False,
    )
    q_no_llm = build_blind_audit_queue(rep_no_llm)
    assert all(loc["judge_evaluated"] is False for loc in q_no_llm["key_map"].values())
    verdicts_yes = [{**it, "verdict": "YES"} for it in q_no_llm["items"]]
    audited_no_llm = apply_audit_verdicts(rep_no_llm, verdicts_yes, key_map=q_no_llm["key_map"])
    assert audited_no_llm["audit_summary"]["judge_evaluated_reviewed"] == 0
    assert audited_no_llm["audit_summary"]["judge_agreement_rate"] == 1.0

    # 2. Failing judge LLM (API errors) -> judge_evaluated=False & idempotent re-application
    class _BrokenJudge:
        model = "broken-judge"

        def __call__(self, messages, **kwargs):  # noqa: ANN001, ANN003
            raise RuntimeError("API 500")

    rep_api_err = evaluate_extractions(
        extracted_dir=extracted_dir,
        schema_path=schema_path,
        splits_file=splits_path,
        gt_variants={"post_audit": gt_path},
        split="test",
        student_llm=_BrokenJudge(),
        enable_semantic_judge=True,
        require_cache_disabled=True,
        enable_cache=False,
    )
    assert rep_api_err["variants"]["post_audit"]["overall"]["judge_api_errors"] >= 1
    q_err = build_blind_audit_queue(rep_api_err)
    assert all(loc["judge_evaluated"] is False for loc in q_err["key_map"].values())

    # Apply half the verdicts, then re-apply all verdicts on top of the audited report
    half = [{**it, "verdict": "YES"} for it in q_err["items"][:2]]
    all_yes = [{**it, "verdict": "YES"} for it in q_err["items"]]
    aud1 = apply_audit_verdicts(rep_api_err, half, key_map=q_err["key_map"])
    aud2 = apply_audit_verdicts(aud1, all_yes, key_map=q_err["key_map"])
    aud3 = apply_audit_verdicts(aud2, all_yes, key_map=q_err["key_map"])

    assert aud2["audit_summary"]["judge_evaluated_reviewed"] == 0
    assert aud2["audit_summary"]["judge_agreement_rate"] == 1.0
    assert aud2["variants"]["post_audit"]["overall"]["audited_micro_f1"] == pytest.approx(1.0)
    assert aud3["variants"]["post_audit"]["overall"]["audited_micro_f1"] == pytest.approx(1.0)
    assert aud3["variants"]["post_audit"]["per_doc"]["doc_1"]["audited_tp"] == 3
    assert aud3["variants"]["post_audit"]["per_doc"]["doc_2"]["audited_tp"] == 3


# ---------------------------------------------------------------------------
# 34. BUG-018 + BUG-019 + BUG-022 + BUG-023: Mixed-provider Batch + UseCase E2E
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_pair_34_batch5_mixed_provider_batch_and_use_case_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.core.config.optimization_settings import IngestionConfig
    from ae.core.storage import DocumentRepository
    from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
    from ae.ingestion.use_case import IngestDocumentsRequest, IngestDocumentsUseCase

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-t3")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-gem-t3")

    pdf_ok = tmp_path / "pdfs" / "doc_ok.pdf"
    pdf_bad = tmp_path / "pdfs" / "doc_bad.pdf"
    build_synthetic_pdf(pdf_ok, ["Page 1 clean text."])
    build_synthetic_pdf(pdf_bad, ["Page 1 broken visual."])

    ing_dir = tmp_path / "ingest"
    cfg = IngestionConfig.model_validate(
        {
            "ingestion_dir": str(ing_dir),
            "execution": {
                "use_batch_api": True,
                "silent_error_guard": True,
                "overwrite": False,
            },
            "stages": {
                "parse_text": {
                    "model": {"provider": "gemini", "model": "gemini-2.5-flash"}
                },
                "classify": {
                    "model": {"provider": "api", "model": "z-ai/glm-5.3-flash"}
                },
            },
        }
    )

    # Track calls to Gemini Batch API vs OpenRouter HTTP
    batch_create_models: list[str] = []
    openrouter_models: list[str] = []
    allow_bad_fix = {"enabled": False}

    def _fake_batches_create(*, model: str, src: list[Any], config: Any) -> SimpleNamespace:
        batch_create_models.append(model)
        inlined_resps = []
        for req in src:
            key = req.metadata["key"]
            if key.startswith("doc_ok__"):
                txt = '<visual id="Table_1">Table 1 OK</visual>'
            elif allow_bad_fix["enabled"]:
                txt = "Recovered clean text."
            else:
                txt = '<visual id="Table_X">Unclosed visual'
            resp = SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        finish_reason="STOP",
                        content=SimpleNamespace(parts=[SimpleNamespace(text=txt)]),
                    )
                ],
                text=txt,
                usage_metadata=SimpleNamespace(
                    prompt_token_count=100,
                    cached_content_token_count=0,
                    candidates_token_count=50,
                    thoughts_token_count=0,
                    total_token_count=150,
                ),
            )
            inlined_resps.append(SimpleNamespace(error=None, response=resp))
        return SimpleNamespace(
            name="jobs/1",
            state="JOB_STATE_SUCCEEDED",
            dest=SimpleNamespace(inlined_responses=inlined_resps, file_name=None),
        )

    def _fake_openrouter_post(url: str, **kwargs: Any) -> SimpleNamespace:
        payload = kwargs["json"]
        openrouter_models.append(payload["model"])
        manifest_json = json.dumps(
            {
                "visuals": [
                    {
                        "id": "Table_1",
                        "type": "table",
                        "pages": [1],
                        "description": "Table 1",
                    }
                ],
                "discarded_ids": [],
            }
        )
        return SimpleNamespace(
            status_code=200,
            text="ok",
            request=None,
            raise_for_status=lambda: None,
            json=lambda: {
                "choices": [
                    {"finish_reason": "stop", "message": {"content": manifest_json}}
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
        )

    def _fake_genai_ctor(**_kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            batches=SimpleNamespace(create=_fake_batches_create),
            files=SimpleNamespace(),
            models=SimpleNamespace(
                generate_content=lambda **_gk: SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            finish_reason="STOP",
                            content=SimpleNamespace(
                                parts=[
                                    SimpleNamespace(
                                        text=(
                                            "Recovered clean text."
                                            if allow_bad_fix["enabled"]
                                            else '<visual id="Table_X">Still unclosed'
                                        )
                                    )
                                ]
                            ),
                        )
                    ],
                    text=(
                        "Recovered clean text."
                        if allow_bad_fix["enabled"]
                        else '<visual id="Table_X">Still unclosed'
                    ),
                    usage_metadata=None,
                )
            ),
        )

    monkeypatch.setattr("google.genai.Client", _fake_genai_ctor)
    monkeypatch.setattr("ae.ingestion.parsers.gemini.client.httpx.post", _fake_openrouter_post)

    repo = DocumentRepository(ingestion_dir=ing_dir)
    uc = IngestDocumentsUseCase(document_repo=repo)

    # Run 1: doc_ok succeeds (Stage 1 batch Gemini + Stage 2 sync OpenRouter); doc_bad fails Stage 1
    resp1 = uc.execute(
        IngestDocumentsRequest(
            input_paths=[pdf_ok, pdf_bad],
            output_dir=ing_dir,
            parser_name=cfg.engine,
            parser_config=cfg,
            overwrite=False,
        )
    )
    assert resp1.success is False
    assert resp1.documents_parsed == 1
    assert resp1.failed_documents == 1
    assert batch_create_models == ["gemini-2.5-flash"]
    assert openrouter_models == ["z-ai/glm-5.3-flash"]
    assert (ing_dir / "doc_ok" / "doc_ok.md").exists()
    assert not (ing_dir / "doc_bad" / "doc_bad.md").exists()
    assert not ArtifactManager("doc_bad", base_dir=ing_dir).has_manifest_artifact()

    # Run 2: doc_ok is skipped; doc_bad recovers cleanly
    allow_bad_fix["enabled"] = True
    resp2 = uc.execute(
        IngestDocumentsRequest(
            input_paths=[pdf_ok, pdf_bad],
            output_dir=ing_dir,
            parser_name=cfg.engine,
            parser_config=cfg,
            overwrite=False,
        )
    )
    assert resp2.success is True
    assert resp2.documents_skipped == 1
    assert resp2.documents_parsed == 1
    assert (ing_dir / "doc_bad" / "doc_bad.md").exists()


# ---------------------------------------------------------------------------
# 35. Fix Batch 7 (BUG-030 + BUG-032): Pareto rollback syncs 02_consolidation/
#     and never mutates original config/schema.yaml
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_pair_35_batch7_pareto_sync_consolidation_and_preserve_source_schema(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    from unittest.mock import patch

    from ae.core.schema.loader import load_schema_from_yaml, save_schema_to_yaml
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.graph import SemanticOptimizationGraph
    from ae.semantic_optimization.steps.generalization import run_generalization

    ds = build_synthetic_dataset(tmp_path, dataset_name="batch7_pareto", num_docs=4)
    schema_path = ds["schema_path"]
    orig_schema_sha = compute_file_sha256(schema_path)

    fields = ["record_id", "entity_label", "value", "unit"]
    router = dspy_predict_router(_make_standard_dspy_routes(fields))

    art_dir = tmp_path / "semopt_art"
    gen_prompt_path = tmp_path / "out" / "generated_instruction.txt"
    gen_prompt_path.parent.mkdir(parents=True, exist_ok=True)
    # Intentionally NOT created on disk before _evaluate_val (BUG-032 trigger)
    gen_schema_path = tmp_path / "out" / "generated_schema.yaml"

    iter1_prompt = (
        "Preamble\n\n---\n\n"
        "RECORD SELECTION\n\nInclude ONLY records satisfying:\n- Best row rule.\n\n---\n\n"
        "RECORD_ID\n\nExtract ONLY if satisfy:\n- Best record_id.\n\n---\n\n"
        "ENTITY_LABEL\n\nExtract ONLY if satisfy:\n- Best entity_label.\n\n---\n\n"
        "VALUE\n\nExtract ONLY if satisfy:\n- Best value rule.\n\n---\n\n"
        "UNIT\n\nExtract ONLY if satisfy:\n- Best unit rule.\n"
    )
    iter2_prompt = iter1_prompt.replace("Best value rule.", "Bad value rule.")

    re_client = make_fake_re_client(records_by_doc={"__default__": []})
    ctx = RunContext(
        task_name="batch7_pareto",
        doc_ids=ds["doc_ids"][:2],
        gt_path=ds["gt_path"],
        ingestion_dir=ds["ingestion_dir"],
        baseline_prompt_path=ds["baseline_path"],
        schema_path=schema_path,
        re_client=re_client,
        teacher_lm=make_fake_lm(),
        artifacts_dir=art_dir,
        generated_prompt_path=gen_prompt_path,
        generated_schema_path=gen_schema_path,
        interactive=False,
        enable_semantic_judge=False,
        compile_column_rules_to_schema_descriptions=False,
        infer_schema_constraints=False,
    )

    # Seed iter_1 (best) and iter_2 (degraded) 02_consolidation & 04_generalization artifacts
    iter1_cons = art_dir / "iterations" / "iter_1" / "02_consolidation"
    iter2_cons = art_dir / "iterations" / "iter_2" / "02_consolidation"
    iter1_gen = art_dir / "iterations" / "iter_1" / "04_generalization"
    iter2_gen = art_dir / "iterations" / "iter_2" / "04_generalization"
    for d in (
        iter1_cons / "columns",
        iter2_cons / "columns",
        iter1_gen / "columns",
        iter2_gen / "columns",
    ):
        d.mkdir(parents=True, exist_ok=True)

    (iter1_cons / "rows.json").write_text('{"policy": "BEST_ROW_POLICY"}', encoding="utf-8")
    (iter2_cons / "rows.json").write_text('{"policy": "BAD_DEGRADED_ROW_POLICY"}', encoding="utf-8")
    for fname in fields:
        (iter1_cons / "columns" / f"{fname}.json").write_text(
            json.dumps({"policy": f"BEST_{fname.upper()}_POLICY"}), encoding="utf-8"
        )
        (iter1_gen / "columns" / f"{fname}.json").write_text(
            json.dumps(
                {
                    "Semantic_Core_generalized": f"Best {fname} core",
                    "Analytical_and_Binding_Policy": f"Best {fname} policy",
                    "Instructions": {
                        "Column_Inclusion_Instructions": [f"Best {fname} rule."],
                        "Column_Exclusion_Instructions": [],
                        "Transformation_Instructions": [],
                    },
                }
            ),
            encoding="utf-8",
        )
        (iter2_cons / "columns" / f"{fname}.json").write_text(
            json.dumps({"policy": f"BAD_DEGRADED_{fname.upper()}_POLICY"}), encoding="utf-8"
        )
        (iter2_gen / "columns" / f"{fname}.json").write_text(
            json.dumps(
                {
                    "Semantic_Core_generalized": f"Bad {fname} core",
                    "Analytical_and_Binding_Policy": f"Bad {fname} policy",
                    "Instructions": {
                        "Column_Inclusion_Instructions": [f"Bad {fname} rule."],
                        "Column_Exclusion_Instructions": [],
                        "Transformation_Instructions": [],
                    },
                }
            ),
            encoding="utf-8",
        )
    # Extra stale column consolidation file in degraded iter_2 not present in iter_1
    (iter2_cons / "columns" / "extra_stale.json").write_text(
        '{"policy": "STALE"}', encoding="utf-8"
    )
    (iter2_cons / "columns" / "extra_stale.json.sha256").write_text("stale_hash", encoding="utf-8")

    (iter1_gen / "rows.json").write_text(
        json.dumps(
            {
                "Row_Instantiation_Trigger_generalized": "Best row trigger.",
                "Entity_Role_and_Filtration_Policy": "Best row policy.",
                "Instructions": {
                    "Row_Inclusion_Instructions": ["Best row rule."],
                    "Row_Exclusion_Instructions": [],
                    "Validation_Rationale": "Best",
                },
            }
        ),
        encoding="utf-8",
    )
    (iter2_gen / "rows.json").write_text(
        (iter1_gen / "rows.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (iter1_gen / "candidate_prompt.txt").write_text(iter1_prompt, encoding="utf-8")
    (iter2_gen / "candidate_prompt.txt").write_text(iter2_prompt, encoding="utf-8")

    best_cfg = load_schema_from_yaml(schema_path)
    best_cfg.fields["value"].description = "BEST_REFINED_VALUE_DESC"
    save_schema_to_yaml(best_cfg, iter1_gen / "candidate_schema.yaml")

    bad_cfg = load_schema_from_yaml(schema_path)
    bad_cfg.fields["value"].description = "BAD_REFINED_VALUE_DESC"
    save_schema_to_yaml(bad_cfg, iter2_gen / "candidate_schema.yaml")

    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=ds["doc_ids"][:2],
        val_doc_ids=[ds["doc_ids"][2]],
        pareto_regression_threshold=0.01,
    )

    gen_prompt_path.write_text(iter2_prompt, encoding="utf-8")
    eval_side_effects = [
        {
            "f1_score": 0.65,
            "macro_f1": 0.65,
            "micro_f1": 0.65,
            "strict_f1_score": 0.65,
            "strict_micro_f1": 0.65,
            "strict_macro_f1": 0.65,
            "per_field_f1": {"record_id": 1.0, "entity_label": 1.0, "value": 0.40, "unit": 1.0},
            "strict_per_field_f1": {
                "record_id": 1.0,
                "entity_label": 1.0,
                "value": 0.40,
                "unit": 1.0,
            },
            "per_field_total": {"record_id": 5.0, "entity_label": 5.0, "value": 5.0, "unit": 5.0},
            "doc_scores": {ds["doc_ids"][2]: {"f1": 0.65, "gts": 1}},
            "evaluated_count": 1,
        },
        {
            # < best_f1=0.95 -> rejected rollback, triggers _sync_iteration_generalization_from_best
            "f1_score": 0.80,
            "macro_f1": 0.80,
            "micro_f1": 0.80,
            "strict_f1_score": 0.80,
            "strict_micro_f1": 0.80,
            "strict_macro_f1": 0.80,
            "per_field_f1": {"record_id": 1.0, "entity_label": 1.0, "value": 0.95, "unit": 1.0},
            "strict_per_field_f1": {
                "record_id": 1.0,
                "entity_label": 1.0,
                "value": 0.95,
                "unit": 1.0,
            },
            "per_field_total": {"record_id": 5.0, "entity_label": 5.0, "value": 5.0, "unit": 5.0},
            "doc_scores": {ds["doc_ids"][2]: {"f1": 0.80, "gts": 1}},
            "evaluated_count": 1,
        },
    ]
    with patch.object(graph, "_evaluate_prompt_on_val", side_effect=eval_side_effects):
        s2 = graph._evaluate_val(
            {
                "context": ctx,
                "val_doc_ids": [ds["doc_ids"][2]],
                "current_iteration": 2,
                "val_f1_history": [0.95],
                "raw_val_f1_history": [0.95],
                "val_strict_f1_history": [0.95],
                "val_per_field_history": [
                    {"record_id": 1.0, "entity_label": 1.0, "value": 1.0, "unit": 1.0}
                ],
                "best_f1": 0.95,
                "best_per_field_f1": {
                    "record_id": 1.0,
                    "entity_label": 1.0,
                    "value": 1.0,
                    "unit": 1.0,
                },
                "best_strict_f1": 0.95,
                "best_strict_per_field_f1": {
                    "record_id": 1.0,
                    "entity_label": 1.0,
                    "value": 1.0,
                    "unit": 1.0,
                },
                "best_iteration": 1,
                "best_prompt": iter1_prompt,
                "pareto_rollback_history": [],
            }
        )

    assert s2["pareto_rollback_history"][0]["accepted"] is False
    # BUG-032: Source config/schema.yaml must NEVER be mutated even when generated_schema_path
    # didn't exist
    assert compute_file_sha256(schema_path) == orig_schema_sha

    # Also verify generated_schema_path=None cannot mutate config/schema.yaml on direct
    # rollback/sync
    ctx.generated_schema_path = None
    graph._rollback_column_artifacts_and_schema(
        ctx=ctx,
        iter_num=2,
        best_k=1,
        regressed_fields=["value"],
        eval_schema_path=schema_path,
    )
    graph._sync_iteration_generalization_from_best(
        ctx=ctx,
        iter_num=2,
        best_k=1,
        best_prompt=iter1_prompt,
        eval_schema_path=schema_path,
        generated_path=gen_prompt_path,
    )
    assert compute_file_sha256(schema_path) == orig_schema_sha

    # BUG-030: iter_2/02_consolidation/ must match iter_1 and stale extra files must be cleaned
    assert "BEST_ROW_POLICY" in (iter2_cons / "rows.json").read_text(encoding="utf-8")
    assert "BEST_VALUE_POLICY" in (iter2_cons / "columns" / "value.json").read_text(
        encoding="utf-8"
    )
    assert not (iter2_cons / "columns" / "extra_stale.json").exists()
    assert not (iter2_cons / "columns" / "extra_stale.json.sha256").exists()

    # Run generalization on iter_{k+1} = 3 with changed_scopes=["column:value"]
    ctx.current_iteration = 3
    ctx.doc_ids = ds["doc_ids"][:2]
    with dspy.context(lm=ctx.teacher_lm):
        run_generalization(ctx, changed_scopes=["column:value"])

    col_gen_calls = router.calls_by_signature.get("ColumnGeneralization", [])
    value_calls = [c for c in col_gen_calls if c["kwargs"].get("field_name") == "value"]
    assert len(value_calls) == 1
    assert "BEST_VALUE_POLICY" in str(value_calls[0]["kwargs"].get("consolidated_policy", ""))
    assert "BAD_DEGRADED_VALUE_POLICY" not in str(
        value_calls[0]["kwargs"].get("consolidated_policy", "")
    )


# ---------------------------------------------------------------------------
# 36. Fix Batch 7 (BUG-031): zero_delta_iteration syncs iter_k artifacts so
#     iter_{k+1} carry-forward, consolidation fallback, and section lock work
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_pair_36_batch7_zero_delta_iteration_syncs_artifacts_for_next_iteration(
    tmp_path: Path,
    dspy_predict_router: Any,
) -> None:
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.graph import SemanticOptimizationGraph

    ds = build_synthetic_dataset(tmp_path, dataset_name="batch7_zero_delta", num_docs=4)
    train_docs = ds["doc_ids"][:3]  # doc_01, doc_02, doc_03
    val_docs = [ds["doc_ids"][3]]  # doc_04
    fields = ["record_id", "entity_label", "value", "unit"]
    router = dspy_predict_router(_make_standard_dspy_routes(fields))

    # Iter 1 (doc_01): Anchor -> val_04 has unit="WRONG" (F1=0.75 < 0.99 threshold,
    # best_iteration=1)
    # Iter 2 (doc_02): Residual -> exact GT match -> zero_delta_iteration=True
    # Iter 3 (doc_03): Residual -> mismatch ONLY on unit -> changed_scopes=["column:unit"]
    def _extractor(doc_id: str | None, _text: str, _sig: Any) -> List[Dict[str, Any]]:
        idx = int((doc_id or "doc_04").split("_")[-1])
        unit_val = "mg/L"
        if doc_id in ("doc_03", "doc_04"):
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
    art_dir = tmp_path / "semopt_zd"
    ctx = RunContext(
        task_name="batch7_zero_delta",
        doc_ids=train_docs,
        gt_path=ds["gt_path"],
        ingestion_dir=ds["ingestion_dir"],
        baseline_prompt_path=ds["baseline_path"],
        schema_path=ds["schema_path"],
        re_client=re_client,
        teacher_lm=make_fake_lm(),
        artifacts_dir=art_dir,
        initial_docs=1,
        step_size=1,
        interactive=False,
        enable_semantic_judge=False,
        residual_enabled=True,
        compile_column_rules_to_schema_descriptions=False,
        infer_schema_constraints=False,
    )
    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=train_docs,
        val_doc_ids=val_docs,
        f1_threshold=0.99,
        initial_docs=1,
        step_size=1,
    )
    with dspy.context(lm=ctx.teacher_lm):
        final_state = graph.run()

    # Iter 2 (zero_delta_iteration) MUST have synced both 02_consolidation and 04_generalization
    # from iter_1
    iter2_cons = art_dir / "iterations" / "iter_2" / "02_consolidation"
    iter2_gen = art_dir / "iterations" / "iter_2" / "04_generalization"
    assert (iter2_cons / "rows.json").exists()
    assert (iter2_cons / "columns" / "unit.json").exists()
    assert (iter2_gen / "rows.json").exists()
    assert (iter2_gen / "columns" / "record_id.json").exists()
    assert (iter2_gen / "candidate_prompt.txt").exists()

    # Iter 3 only changed column:unit, so carry-forward from iter_2 MUST prevent extra
    # RowGeneralization
    # and MUST call ColumnGeneralization ONLY for 'unit' (4 calls in Iter 1 + 1 call in Iter 3 = 5)
    assert len(router.calls_by_signature.get("RowGeneralization", [])) == 1
    col_gen_calls = router.calls_by_signature.get("ColumnGeneralization", [])
    assert [c["kwargs"]["field_name"] for c in col_gen_calls] == [
        "record_id",
        "entity_label",
        "value",
        "unit",
        "unit",
    ]
    assert final_state["val_f1_history"] == [0.75, 0.75, 0.75]


# ---------------------------------------------------------------------------
# 37. Fix Batch 7 (BUG-035): visual_prep resume=False, ToolMessage pairing,
#     empty/slash visual ID IndexError guard, and turn-2+ error preservation
# ---------------------------------------------------------------------------
@pytest.mark.unit
def test_pair_37_batch7_visual_prep_resume_false_tool_protocol_and_empty_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langchain_core.messages import ToolMessage

    from ae.core.storage.documents import DocumentRepository
    from ae.semantic_optimization.context import ArtifactManager
    from ae.semantic_optimization.steps.visual_prep import prepare_document_visuals

    ing_dir = tmp_path / "ingest"
    ing_dir.mkdir(parents=True, exist_ok=True)
    doc_repo = DocumentRepository(ingestion_dir=ing_dir)

    raw_md = (
        '<visual id="/orphan_sub" type="chart">\nOrphan\n> desc\n</visual>\n\n'
        '<visual id="Table_1" type="table">\nTable 1\n> Main results\n</visual>\n\n'
        '<visual id="Scheme_2" type="molecular_structure">\nScheme 2\n> Structures\n</visual>'
    )
    after_t1_md = (
        '<visual id="/orphan_sub" type="chart">\nOrphan\n> desc\n</visual>\n\n'
        '<visual id="Table_1" type="table">\n| A | B |\n| --- | --- |\n| 1 | 2 |\n</visual>\n\n'
        '<visual id="Scheme_2" type="molecular_structure">\nScheme 2\n> Structures\n</visual>'
    )
    doc_vp_path = ing_dir / "doc_vp" / "doc_vp.md"
    doc_repo.save(raw_md, doc_vp_path)

    # 1. resume=False must NOT reuse pre-existing stale marker; plus empty/slash visual ID must not
    # raise IndexError;
    # plus duplicate/unsupported tool_calls in same AIMessage must all receive matching ToolMessage!
    art_mgr_no_resume = ArtifactManager(tmp_path / "art_no_resume", resume=False)
    stale_marker = art_mgr_no_resume.get_path(
        "positive", "visual_prep", "doc_vp.json", iteration=None
    )
    stale_marker.parent.mkdir(parents=True, exist_ok=True)
    stale_marker.write_text(json.dumps({"doc_id": "doc_vp", "stale": True}), encoding="utf-8")

    observed_turn2_messages: List[Any] = []

    class _MockBound:
        def __init__(self, responses: List[Any]) -> None:
            self._responses = list(responses)

        def invoke(self, messages: List[Any]) -> Any:
            if len(messages) > 2:
                observed_turn2_messages.extend(messages)
            nxt = self._responses.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            return nxt

    class _MockChat:
        def __init__(self, bound: Any) -> None:
            self._bound = bound

        def bind_tools(self, _tools: Any) -> Any:
            return self._bound

    class _MockTool:
        def __init__(self) -> None:
            self.calls: List[Dict[str, Any]] = []

        def invoke(self, args: Dict[str, Any]) -> str:
            self.calls.append(dict(args))
            doc_repo.save(after_t1_md, doc_vp_path)
            return '<visual id="Table_1">| A | B |</visual>'

    bound_1 = _MockBound(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "parse_visuals",
                        "args": {"visual_ids": ["Table_1"]},
                        "id": "tc_valid",
                    },
                    {"name": "parse_visuals", "args": {"visual_ids": ["Table_1"]}, "id": "tc_dup"},
                    {"name": "other_tool", "args": {"x": 1}, "id": "tc_unknown"},
                ],
            ),
            AIMessage(content="READY", tool_calls=[]),
        ]
    )
    tool_1 = _MockTool()
    monkeypatch.setattr(
        "ae.ingestion.service.VisualParsingService", lambda **_kw: SimpleNamespace()
    )
    monkeypatch.setattr("ae.ingestion.tool.make_visual_parsing_tool", lambda *_a, **_kw: tool_1)

    ctx_no_resume = SimpleNamespace(
        ingestion_dir=ing_dir,
        artifacts=art_mgr_no_resume,
        resume=False,
        tier_4a_lm=SimpleNamespace(_chat=_MockChat(bound_1)),
        schema="fields: [a]",
        baseline_prompt="Extract a.",
        max_tool_iterations=3,
        config_path=None,
    )
    # Patch create_chat_model to return our _MockChat directly
    monkeypatch.setattr(
        "ae.core.llm.factory.create_chat_model", lambda *_a, **_kw: _MockChat(bound_1)
    )
    # Ensure tier_4a_lm is recognized as BaseChatModel or fallback reaches create_chat_model
    ctx_no_resume.tier_4a_lm = None

    res_1 = prepare_document_visuals(
        norm_doc_id="doc_vp",
        raw_text=raw_md,
        gt_table_csv="a\n1\n",
        context=ctx_no_resume,  # type: ignore[arg-type]
        doc_repo=doc_repo,
        force_recompute=False,
    )
    assert res_1 == after_t1_md
    assert len(tool_1.calls) == 1
    assert json.loads(stale_marker.read_text(encoding="utf-8")).get("stale") is None

    # Every tool_call ID on turn 0 AIMessage must have a ToolMessage in turn 1 messages
    tool_msg_ids = [m.tool_call_id for m in observed_turn2_messages if isinstance(m, ToolMessage)]
    assert tool_msg_ids == ["tc_valid", "tc_dup", "tc_unknown"]

    # 2. Failure on turn 2+ must return current_text (with turn 1 unpacked Table_1), not initial
    # raw_md
    doc_vp2_path = ing_dir / "doc_vp2" / "doc_vp2.md"
    doc_repo.save(raw_md, doc_vp2_path)
    art_mgr_2 = ArtifactManager(tmp_path / "art_turn2_err", resume=False)
    bound_2 = _MockBound(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "parse_visuals", "args": {"visual_ids": ["Table_1"]}, "id": "tc_t1"},
                ],
            ),
            RuntimeError("Turn 2 transport error"),
        ]
    )

    class _MockTool2:
        def invoke(self, _args: Dict[str, Any]) -> str:
            doc_repo.save(after_t1_md, doc_vp2_path)
            return '<visual id="Table_1">| A | B |</visual>'

    monkeypatch.setattr(
        "ae.ingestion.tool.make_visual_parsing_tool", lambda *_a, **_kw: _MockTool2()
    )
    monkeypatch.setattr(
        "ae.core.llm.factory.create_chat_model", lambda *_a, **_kw: _MockChat(bound_2)
    )
    monkeypatch.setattr("ae.semantic_optimization.steps.visual_prep.time.sleep", lambda _s: None)

    ctx_err = SimpleNamespace(
        ingestion_dir=ing_dir,
        artifacts=art_mgr_2,
        resume=False,
        tier_4a_lm=None,
        schema="fields: [a]",
        baseline_prompt="Extract a.",
        max_tool_iterations=3,
        config_path=None,
    )
    res_2 = prepare_document_visuals(
        norm_doc_id="doc_vp2",
        raw_text=raw_md,
        gt_table_csv="a\n1\n",
        context=ctx_err,  # type: ignore[arg-type]
        doc_repo=doc_repo,
        force_recompute=False,
    )
    assert res_2 == after_t1_md


def test_batch8_bug034_cpse_long_rules_audit_harmonization_and_grounding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dspy_predict_router: Any
) -> None:
    from ae.core.schema.loader import load_schema_from_yaml
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.models import (
        ColumnInstructions,
        ExpertRuling,
        FieldConstraintProposal,
        GeneralizedColumnsOutput,
        GeneralizedRowsOutput,
        PromptContradictionAuditOutput,
        PromptContradictionItem,
        PromptHarmonizationOutput,
        RowInstructions,
        SchemaRefinementOutput,
    )
    from ae.semantic_optimization.signatures import (
        ColumnGeneralization,
        PromptContradictionAudit,
        PromptHarmonization,
        RowGeneralization,
        SchemaConstraintInference,
    )
    from ae.semantic_optimization.steps.generalization import run_generalization

    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(
        "name: batch8_cpse\n"
        "float_tolerance: 0.05\n"
        "fields:\n"
        "  target_relation:\n"
        "    type: str\n"
        "    required: false\n"
        "    description: Base relation desc.\n"
        "  value:\n"
        "    type: float\n"
        "    required: false\n"
        "    description: Curated base value desc.\n"
        "compare_fields:\n"
        "  - target_relation\n"
        "  - value\n",
        encoding="utf-8",
    )
    gt_path = tmp_path / "gt.csv"
    pd.DataFrame(
        {
            "pdf": ["doc_01", "doc_02"],
            "target_relation": ["=", ">"],
            "value": [10.0, 20.0],
        }
    ).to_csv(gt_path, index=False)

    # Unsectioned baseline_prompt (no '---') defines default '=' for target_relation
    baseline_path = tmp_path / "baseline.txt"
    baseline_path.write_text(
        "Extract experimental records. For target_relation use '=', '>', '<'; default '=' if "
        "omitted.",
        encoding="utf-8",
    )
    ing_dir = tmp_path / "ing"
    ing_dir.mkdir()
    art_dir = tmp_path / "art"
    gen_prompt_path = tmp_path / "generated_instruction.txt"
    gen_schema_path = tmp_path / "generated_schema.yaml"

    ctx = RunContext(
        task_name="batch8_cpse",
        doc_ids=["doc_01", "doc_02"],
        gt_path=gt_path,
        ingestion_dir=ing_dir,
        baseline_prompt_path=baseline_path,
        schema_path=schema_path,
        teacher_lm=make_fake_lm(),
        artifacts_dir=art_dir,
        generated_prompt_path=gen_prompt_path,
        generated_schema_path=gen_schema_path,
        compile_column_rules_to_schema_descriptions=True,
        infer_schema_constraints=True,
        max_field_description_chars=300,
        min_enum_doc_support=4,
        harmonize_prompt=True,
        interactive=False,
    )
    ctx.current_iteration = 1
    ctx.rulings_store.add_ruling(
        ExpertRuling(
            conflict_id="r_preserve",
            scope="all",
            conflict_type="BASELINE_POLICY_CONFLICT",
            action_type="GENERALIZE",
            decision_text="Preserve raw abbreviations without normalization.",
        )
    )

    long_overflow_rule = "Very long transformation rule " + ("A" * 280)
    audit_draft_prompts: List[str] = []
    schema_inference_profiles: List[str] = []

    def _audit(**kw: Any) -> SimpleNamespace:
        audit_draft_prompts.append(str(kw.get("draft_prompt", "")))
        return SimpleNamespace(
            audit=PromptContradictionAuditOutput(
                contradictions=[
                    PromptContradictionItem(
                        section_a="EXPERT RULINGS",
                        section_b="TARGET_RELATION",
                        conflict_summary="Preserving raw text conflicts with footnote expansion.",
                        resolution_guidance="Footnote expansion takes precedence locally.",
                    )
                ]
            )
        )

    def _harmonize(**kw: Any) -> SimpleNamespace:
        return SimpleNamespace(
            harmonization=PromptHarmonizationOutput(
                updated_sections={
                    "TARGET_RELATION": (
                        "TARGET_RELATION\n\n"
                        "Include:\n"
                        "- Include '='.\n"
                        "- Include '>'.\n"
                        "- Include '<'.\n"
                        "- Include '~='.\n\n"
                        "DO NOT extract:\n"
                        "- Exclude p-values.\n"
                        "- Exclude fold-change.\n"
                        "- Exclude CI bounds.\n\n"
                        "Transformation rules:\n"
                        "- Expand table footnote markers.\n"
                        "- Align relation with value field.\n"
                        f"- {long_overflow_rule}\n"
                    )
                },
                harmonization_notes=["Aligned TARGET_RELATION with VALUE."],
            )
        )

    def _infer_schema(**kw: Any) -> SimpleNamespace:
        schema_inference_profiles.append(str(kw.get("column_profiles", "")))
        return SimpleNamespace(
            refinement=SchemaRefinementOutput(
                fields=[
                    FieldConstraintProposal(
                        field_name="target_relation",
                        description="Relation operator",
                        default_value="=",
                    )
                ]
            )
        )

    routes = {
        RowGeneralization: lambda **_kw: SimpleNamespace(
            generalization=GeneralizedRowsOutput(
                Row_Instantiation_Trigger_generalized="One row per measurement.",
                Entity_Role_and_Filtration_Policy="Extract all targets.",
                Instructions=RowInstructions(Row_Inclusion_Instructions=["Extract all targets."]),
            )
        ),
        ColumnGeneralization: lambda **kw: SimpleNamespace(
            generalization=(
                GeneralizedColumnsOutput(
                    Semantic_Core_generalized="Comparison operator.",
                    Instructions=ColumnInstructions(
                        Transformation_Instructions=[
                            "Expand table footnote markers.",
                            long_overflow_rule,
                        ],
                        Column_Inclusion_Instructions=[
                            "Include '='.",
                            "Include '>'.",
                            "Include '<'.",
                            "Include '~='.",
                        ],
                        Column_Exclusion_Instructions=[
                            "Exclude p-values.",
                            "Exclude fold-change.",
                            "Exclude CI bounds.",
                        ],
                    ),
                )
                if kw["field_name"] == "target_relation"
                else GeneralizedColumnsOutput(
                    Semantic_Core_generalized="Bare core without instructions.",
                    Instructions=ColumnInstructions(),
                )
            )
        ),
        PromptContradictionAudit: _audit,
        PromptHarmonization: _harmonize,
        SchemaConstraintInference: _infer_schema,
    }
    dspy_predict_router(routes)

    run_generalization(ctx)

    # 1. PromptContradictionAudit must see full column rules, not CPSE stubs
    assert audit_draft_prompts
    assert "Expand table footnote markers." in audit_draft_prompts[0]
    assert "Include '~='." in audit_draft_prompts[0]
    assert "Exclude CI bounds." in audit_draft_prompts[0]

    # 2. column_profiles must carry inclusion & exclusion instructions too
    assert schema_inference_profiles
    parsed_profiles = json.loads(schema_inference_profiles[0])
    assert "Include '~='." in parsed_profiles["target_relation"].get("inclusion_instructions", [])
    assert "Exclude CI bounds." in parsed_profiles["target_relation"].get(
        "exclusion_instructions", []
    )

    # 3. generated_schema.yaml must retain all shorter rules (>3) + harmonized rule,
    #    preserve curated value.description when Instructions empty, and ground default='='
    refined = load_schema_from_yaml(gen_schema_path)
    rel_desc = refined.fields["target_relation"].description or ""
    assert len(rel_desc) <= 300
    assert "Include '='." in rel_desc
    assert "Include '~='." in rel_desc
    assert "Exclude CI bounds." in rel_desc
    assert "Align relation with value field." in rel_desc
    assert refined.fields["target_relation"].default == "="
    assert refined.fields["value"].description == "Curated base value desc."

    # 4. generated_instruction.txt must retain overflowing long rule without silent drop
    gen_prompt_text = gen_prompt_path.read_text(encoding="utf-8")
    assert long_overflow_rule in gen_prompt_text
    assert "See schema `target_relation` description" in gen_prompt_text

    # 5. If run_schema_refinement fails, generated_instruction.txt must NOT contain dangling CPSE
    # stubs
    ctx_fail = RunContext(
        task_name="batch8_cpse_fail",
        doc_ids=["doc_01", "doc_02"],
        gt_path=gt_path,
        ingestion_dir=ing_dir,
        baseline_prompt_path=baseline_path,
        schema_path=schema_path,
        teacher_lm=make_fake_lm(),
        artifacts_dir=tmp_path / "art_fail",
        generated_prompt_path=tmp_path / "fail_instruction.txt",
        generated_schema_path=tmp_path / "fail_schema.yaml",
        compile_column_rules_to_schema_descriptions=True,
        infer_schema_constraints=True,
        max_field_description_chars=300,
        harmonize_prompt=True,
        interactive=False,
    )
    ctx_fail.current_iteration = 1
    monkeypatch.setattr(
        "ae.semantic_optimization.steps.schema_refinement.run_schema_refinement",
        lambda **_kw: (_ for _ in ()).throw(RuntimeError("Schema write failure")),
    )
    run_generalization(ctx_fail)
    fail_prompt_text = (tmp_path / "fail_instruction.txt").read_text(encoding="utf-8")
    assert "See schema `target_relation` description" not in fail_prompt_text
    assert "Include '~='." in fail_prompt_text


def test_batch9_bug040_syntactic_metric_parity_with_evaluation_runner(tmp_path: Path) -> None:
    from ae.core.evaluation.runner import evaluate_extractions
    from ae.core.schema import ExtractionBundle
    from ae.core.schema.config import FieldSpec, SchemaConfig
    from ae.core.schema.dynamic_models import create_all_models, create_row_converter
    from ae.core.schema.loader import create_signature, save_schema_to_yaml
    from ae.core.storage import AgentRepository, DocumentRepository
    from ae.extraction.manager import AgentManager
    from ae.syntactic_optimization.dataset_builder import DatasetBuilder
    from ae.syntactic_optimization.use_case import (
        OptimizeAgentRequest,
        SyntacticOptimizationUseCase,
    )

    schema_cfg = SchemaConfig(
        name="batch9_parity",
        float_tolerance=0.05,
        fields={
            "compound_id": FieldSpec(type=str, required=True, description="Compound ID"),
            "measurement": FieldSpec(
                type=str,
                required=True,
                description="Numeric measurement",
                validators=["numeric_quantity"],
                decimal_separator=",",
            ),
            "scale": FieldSpec(type=str, required=True, description="Measurement unit"),
        },
        compare_fields=["compound_id", "measurement", "scale"],
        unit_pairs=[("measurement", "scale")],
        dedup_key_fields=["compound_id"],
        judge_field_descriptions={"measurement": "Judge-specific concentration value."},
    )
    record_model, output_model = create_all_models(schema_cfg)
    row_converter = create_row_converter(schema_cfg, record_model)
    sig_cls = create_signature(schema_cfg, record_model, output_model, "Extract records.")
    bundle = ExtractionBundle(
        config=schema_cfg,
        record_model=record_model,
        output_model=output_model,
        row_converter=row_converter,
        signature=sig_cls,
    )

    schema_path = tmp_path / "schema.yaml"
    save_schema_to_yaml(schema_cfg, schema_path)
    gt_path = tmp_path / "gt.csv"
    pd.DataFrame(
        [{"pdf": "doc_01.pdf", "compound_id": "1a", "measurement": "1.0", "scale": "mg/mL"}]
    ).to_csv(gt_path, index=False)
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(
        json.dumps({"train": ["doc_01"], "val": ["doc_01"], "test": ["doc_01"]}),
        encoding="utf-8",
    )
    extracted_dir = tmp_path / "extracted"
    extracted_dir.mkdir(parents=True)
    # Prediction uses equivalent non-default value/unit pair (1000 ug/mL == 1.0 mg/mL)
    pred_payload = {
        "extraction": {
            "records": [{"compound_id": "1a", "measurement": "1000.0", "scale": "ug/mL"}]
        }
    }
    (extracted_dir / "doc_01.json").write_text(json.dumps(pred_payload), encoding="utf-8")

    judge_stub = StubJudgeLLM(default_match="YES", enable_cache=False)
    report = evaluate_extractions(
        extracted_dir=extracted_dir,
        schema_path=schema_path,
        splits_file=splits_path,
        gt_variants={"raw": gt_path},
        split="test",
        student_llm=judge_stub,
        enable_semantic_judge=True,
        require_cache_disabled=False,
    )
    runner_f1 = report["variants"]["raw"]["overall"]["semantic_micro_f1"]
    assert runner_f1 == pytest.approx(1.0)
    assert len(judge_stub.calls) >= 1

    use_case = SyntacticOptimizationUseCase(
        dataset_builder=DatasetBuilder(document_repo=DocumentRepository()),
        agent_manager=AgentManager(agent_repo=AgentRepository(agents_dir=tmp_path / "agents")),
        enable_preflight_check=False,
    )
    judge_stub_metric = StubJudgeLLM(default_match="YES", enable_cache=False)

    class _JudgeDspyLM(dspy.LM):
        def __init__(self, stub: StubJudgeLLM) -> None:
            super().__init__(model=stub.model)
            self._stub = stub

        def __call__(self, messages: Any = None, **kwargs: Any) -> Any:
            return self._stub(messages, **kwargs)

    req = OptimizeAgentRequest(
        task=bundle,
        signature_class=sig_cls,
        gt_path=gt_path,
        split_path=splits_path,
        student_lm=make_fake_lm(),
        semantic_judge_lm=_JudgeDspyLM(judge_stub_metric),  # type: ignore[arg-type]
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
        enable_semantic_judge=True,
        schema_config=schema_cfg,
    )
    metric = use_case._create_metric(req)
    assert metric.matcher.unit_pairs == [("measurement", "scale")]
    assert metric.matcher.dedup_key_fields == ["compound_id"]
    assert metric.matcher._field_decimal_settings == {"measurement": (",", None)}
    assert metric.matcher.field_descriptions == {
        "measurement": "Judge-specific concentration value."
    }

    ex = dspy.Example(
        document_text="doc_01",
        extracted_data=output_model(
            records=[record_model(compound_id="1a", measurement="1.0", scale="mg/mL")]
        ),
    ).with_inputs("document_text")
    pred = dspy.Prediction(
        extracted_data=output_model(
            records=[record_model(compound_id="1a", measurement="1000.0", scale="ug/mL")]
        )
    )
    assert metric(ex, pred) == pytest.approx(runner_f1)
    assert len(judge_stub_metric.calls) >= 1


def test_batch9_bug041_cpse_schema_preserved_in_distiller_and_use_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import patch

    from ae.core.evaluation.matcher import RecordMatcher
    from ae.core.schema import ExtractionBundle
    from ae.core.schema.config import FieldSpec, SchemaConfig
    from ae.core.schema.dynamic_models import create_all_models, create_row_converter
    from ae.core.schema.loader import create_signature, load_schema_from_yaml
    from ae.core.storage import AgentRepository
    from ae.extraction.agent import UniversalExtractor
    from ae.extraction.manager import AgentManager
    from ae.syntactic_optimization.distiller import (
        DistillationConfig,
        ErrorDrivenDistiller,
    )
    from ae.syntactic_optimization.use_case import (
        OptimizeAgentRequest,
        SyntacticOptimizationUseCase,
    )

    cpse_schema = SchemaConfig(
        name="batch9_cpse_distill",
        fields={
            "compound_id": FieldSpec(
                type=str,
                required=True,
                description="CPSE rule compound_id: preserve exact alphanumeric label.",
            ),
            "value": FieldSpec(
                type=str,
                required=True,
                description="CPSE rule value: extract in mg/mL without rounding.",
            ),
        },
        compare_fields=["compound_id", "value"],
    )
    record_model, output_model = create_all_models(cpse_schema)
    row_converter = create_row_converter(cpse_schema, record_model)
    long_base_instr = (
        ("Base extraction instructions. " * 60)
        + "\n\n---\n\nDISTILLED STUDENT CORRECTIONS:\n- Prior rule: keep units verbatim."
    )
    sig_cls = create_signature(cpse_schema, record_model, output_model, long_base_instr)

    # 1. UseCase with request.schema_config=None must still resolve request.task.config
    #    for teacher_agent and ErrorDrivenDistiller.
    bundle = ExtractionBundle(
        config=cpse_schema,
        record_model=record_model,
        output_model=output_model,
        row_converter=row_converter,
        signature=sig_cls,
    )
    gt_path = tmp_path / "gt.csv"
    pd.DataFrame(
        [
            {"pdf": "doc_01.pdf", "compound_id": "1a", "value": "8"},
            {"pdf": "doc_02.pdf", "compound_id": "2a", "value": "16"},
        ]
    ).to_csv(gt_path, index=False)
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps({"train": ["doc_01"], "val": ["doc_02"]}), encoding="utf-8")

    ex_train = dspy.Example(
        doc_id="doc_01",
        document_text="<!-- document_id: doc_01 -->\n1a 8",
        extracted_data=output_model(records=[record_model(compound_id="1a", value="8")]),
    ).with_inputs("document_text")
    ex_val = dspy.Example(
        doc_id="doc_02",
        document_text="<!-- document_id: doc_02 -->\n2a 16",
        extracted_data=output_model(records=[record_model(compound_id="2a", value="16")]),
    ).with_inputs("document_text")

    captured_distiller_kwargs: List[Dict[str, Any]] = []

    class _SpyDistiller:
        def __init__(self, **kwargs: Any) -> None:
            captured_distiller_kwargs.append(kwargs)

        def distill(self, *, student_agent: Any, trainset: Any, valset: Any) -> Any:
            return student_agent, SimpleNamespace(
                baseline_val_score=0.5, best_val_score=0.9, accepted_iterations=0
            )

    student_lm = make_fake_lm("student")
    teacher_lm = make_fake_lm("teacher")
    student_lm.model = "student-m"
    teacher_lm.model = "teacher-m"
    fake_teacher_chat = FakeChatModel(responses=[])
    fake_student_chat = FakeChatModel(responses=[])

    use_case = SyntacticOptimizationUseCase(
        dataset_builder=SimpleNamespace(
            build_from_split=lambda **_kw: [ex_train] if _kw["split_name"] == "train" else [ex_val]
        ),  # type: ignore[arg-type]
        agent_manager=AgentManager(agent_repo=AgentRepository(agents_dir=tmp_path / "agents")),
        gt_repo=SimpleNamespace(load=lambda *_a, **_kw: {}),  # type: ignore[arg-type]
        enable_preflight_check=False,
    )
    req = OptimizeAgentRequest(
        task=bundle,
        signature_class=sig_cls,
        gt_path=gt_path,
        split_path=split_path,
        student_lm=fake_student_chat,  # type: ignore[arg-type]
        teacher_lm=fake_teacher_chat,  # type: ignore[arg-type]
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
        semantic_judge_lm=StubJudgeLLM(enable_cache=False),  # type: ignore[arg-type]
        optimizer="distill",
        schema_config=None,
        agents_dir=tmp_path / "agents",
        artifacts_dir=tmp_path / "art_uc",
        history_dir=tmp_path / "hist",
    )
    with (
        patch("ae.syntactic_optimization.distiller.ErrorDrivenDistiller", _SpyDistiller),
        patch("ae.syntactic_optimization.use_case.save_optimization_history"),
        patch.object(
            use_case, "_evaluate_agent", return_value={"f1": 0.9, "validation_examples": 1}
        ),
        patch.object(use_case, "_save_agent", return_value=tmp_path / "agents" / "saved.json"),
    ):
        resp = use_case.execute(req)
    assert resp.success is True
    assert len(captured_distiller_kwargs) == 1
    assert captured_distiller_kwargs[0]["schema_config"] is cpse_schema
    assert captured_distiller_kwargs[0]["teacher_agent"]._schema_config is cpse_schema

    # 2. ErrorDrivenDistiller preserves CPSE descriptions on unoptimized fields,
    #    passes CPSE descriptions + preserve instructions + DISTILLED STUDENT CORRECTIONS
    #    to _default_proposer, and preserves existing student_agent.distilled_field_descriptions.
    proposer_prompts: List[str] = []

    def _proposer_lm(messages: List[Dict[str, Any]], **_kw: Any) -> List[str]:
        prompt_text = str(messages[0]["content"])
        proposer_prompts.append(prompt_text)
        return [
            json.dumps(
                {
                    "global_rules_add": ["Check Table 2 footnotes."],
                    "field_description_updates": {
                        "value": (
                            "CPSE rule value: extract in mg/mL without rounding. "
                            "Check Table 2 footnotes for diluted values."
                        )
                    },
                    "tool_routing_demos": [],
                    "extraction_demos": [],
                    "rationale": "Fix value from footnotes",
                }
            )
        ]

    class _Student(UniversalExtractor):
        def forward(self, document_text: str) -> dspy.Prediction:
            if "Check Table 2 footnotes." in self.prog.predict.signature.instructions:
                rec = (
                    record_model(compound_id="2a", value="16")
                    if "doc_02" in document_text
                    else record_model(compound_id="1a", value="8")
                )
                return dspy.Prediction(extracted_data=output_model(records=[rec]))
            rec = (
                record_model(compound_id="2a", value="WRONG")
                if "doc_02" in document_text
                else record_model(compound_id="1a", value="WRONG")
            )
            return dspy.Prediction(extracted_data=output_model(records=[rec]))

    matcher = RecordMatcher(
        fields_to_compare=["compound_id", "value"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    art_dist = tmp_path / "dist_cpse"
    dist = ErrorDrivenDistiller(
        metric=SimpleNamespace(matcher=matcher),
        teacher_agent=None,
        proposer_lm=_proposer_lm,
        config=DistillationConfig(
            max_iterations=2, min_improvement=0.05, cache_teacher_traces=False
        ),
        schema_config=cpse_schema,
        artifacts_dir=art_dist,
    )
    student_with_prior = _Student(sig_cls)
    student_with_prior.distilled_field_descriptions = {
        "compound_id": "CPSE rule compound_id: preserve exact alphanumeric label."
    }
    best_agent, dist_res = dist.distill(
        student_agent=student_with_prior,
        trainset=[ex_train],
        valset=[ex_val],
    )
    assert dist_res.accepted_iterations == 1
    assert proposer_prompts
    assert "Prior rule: keep units verbatim." in proposer_prompts[0]
    assert "CPSE rule value: extract in mg/mL without rounding." in proposer_prompts[0]
    assert "PRESERVE" in proposer_prompts[0].upper()

    saved_schema = load_schema_from_yaml(art_dist / "distilled_schema.yaml")
    # Unoptimized field retains its CPSE description & prior distilled_field_descriptions untouched
    assert (
        saved_schema.fields["compound_id"].description
        == "CPSE rule compound_id: preserve exact alphanumeric label."
    )
    assert (
        best_agent.distilled_field_descriptions["compound_id"]
        == "CPSE rule compound_id: preserve exact alphanumeric label."
    )
    # Updated field preserves existing CPSE rule AND incorporates the new distilled update
    val_desc = saved_schema.fields["value"].description or ""
    assert "CPSE rule value: extract in mg/mL without rounding." in val_desc
    assert "Check Table 2 footnotes for diluted values." in val_desc
    assert best_agent.distilled_field_descriptions["value"] == val_desc


# ============================================================================
# Fix Batch 10 TDD Tests: BUG-045
# ============================================================================


def test_batch10_bug045_cancel_event_stops_ingestion_extraction_semopt_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BUG-045: SIGINT/cancel_event propagates through CLI -> Request -> UseCase/Graph."""
    import argparse
    import os
    import signal

    from ae.core.cli import run_cli_use_case
    from ae.extraction.cli import extract_command
    from ae.ingestion.cli import ingest_command
    from ae.semantic_optimization import cli as semopt_cli

    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")

    cfg_dir = build_isolated_config_dir(
        tmp_path,
        extra_extraction={"extraction": {"execution": {"save_llm_history": False}}},
        extra_semopt={
            "semantic_optimization": {
                "execution": {
                    "save_llm_history": False,
                    "initial_docs": 1,
                    "step_size": 1,
                    "hitl_mode": "auto",
                    "interactive": False,
                    "enable_semantic_judge": False,
                }
            }
        },
    )

    # 1. run_cli_use_case: 1st SIGINT sets cancel_event; 2nd SIGINT raises KeyboardInterrupt -> 130
    prev_sigint = signal.getsignal(signal.SIGINT)
    captured_events: List[Any] = []

    def _exec_double_sigint(req: Any) -> int:
        captured_events.append(req)
        assert req.is_set() is False
        os.kill(os.getpid(), signal.SIGINT)
        assert req.is_set() is True
        os.kill(os.getpid(), signal.SIGINT)
        return 0

    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    rc_double = run_cli_use_case(
        argv=["--config", str(cfg_dir)],
        parser=p,
        build_request_fn=lambda _a, _s, cancel_ev: cancel_ev,
        execute_use_case_fn=_exec_double_sigint,
        format_response_fn=lambda r: int(r),
    )
    assert rc_double == 130
    assert signal.getsignal(signal.SIGINT) is prev_sigint

    # 2. Ingestion CLI: cancel_event stops batch after doc_1
    pdf_dir = tmp_path / "data" / "raw" / "pdf"
    for idx in (1, 2, 3):
        build_synthetic_pdf(pdf_dir / f"doc_{idx}.pdf", [f"Doc {idx}"])

    ingested_calls: List[str] = []

    class _FakeParser:
        def parse(self, pdf_path: Path) -> str:
            ingested_calls.append(pdf_path.stem)
            if len(ingested_calls) == 1:
                os.kill(os.getpid(), signal.SIGINT)
            return f"# {pdf_path.stem}\n"

    with monkeypatch.context() as mp:
        mp.setattr("ae.ingestion.use_case.get_parser", lambda *_a, **_kw: _FakeParser())
        rc_ing = ingest_command(["--config", str(cfg_dir)])
    assert rc_ing == 2
    assert ingested_calls == ["doc_1"]

    # 3. Extraction CLI: cancel_event stops batch after doc_1
    ing_dir = tmp_path / "data" / "interim" / "ingestion"
    for idx in (1, 2, 3):
        doc_dir = ing_dir / f"doc_{idx}"
        doc_dir.mkdir(parents=True, exist_ok=True)
        (doc_dir / f"doc_{idx}.md").write_text(
            f"<!-- document_id: doc_{idx} -->\nRecord R{idx}", encoding="utf-8"
        )

    extracted_calls: List[str] = []

    class _FakeExtractor:
        def __call__(self, document_text: str) -> SimpleNamespace:
            for idx in (1, 2, 3):
                if f"doc_{idx}" in document_text:
                    extracted_calls.append(f"doc_{idx}")
                    break
            if len(extracted_calls) == 1:
                os.kill(os.getpid(), signal.SIGINT)
            return SimpleNamespace(records=[])

    fake_ext_client = SimpleNamespace(
        configure_dspy=lambda: None,
        save_llm_history=False,
        history_recorder=None,
        save_history=lambda *_a, **_kw: None,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            "ae.extraction.client.ExtractionClient.from_settings",
            classmethod(lambda cls, _s: fake_ext_client),
        )
        mp.setattr(
            "ae.extraction.manager.AgentManager.load_agent_as_object",
            lambda self, *_a, **_kw: _FakeExtractor(),
        )
        mp.setattr(
            "ae.extraction.manager.AgentManager.save_agent",
            lambda self, *_a, **_kw: tmp_path / "data" / "processed" / "agents" / "auto.json",
        )
        # Ensure an agent file exists for explicit --agent
        agent_path = tmp_path / "data" / "processed" / "agents" / "test_agent.json"
        agent_path.write_text("{}", encoding="utf-8")
        rc_ext = extract_command(["--config", str(cfg_dir), "--agent", str(agent_path)])
    assert rc_ext == 2
    assert extracted_calls == ["doc_1"]
    run_sum = json.loads(
        (tmp_path / "data" / "processed" / "extracted" / "run_summary.json").read_text(
            encoding="utf-8"
        )
    )
    assert run_sum["aborted"] is True
    assert run_sum["extractions_saved"] == 1
    assert run_sum["failed_documents"] == 2

    # 4. SemanticOptimization CLI: cancel_event stops SemOpt graph cleanly
    gt_path = tmp_path / "data" / "raw" / "ground_truth.csv"
    pd.DataFrame(
        [
            {
                "pdf": "doc_1.pdf",
                "record_id": "R1",
                "entity_label": "E1",
                "value": "1",
                "unit": "mg",
            },
            {
                "pdf": "doc_2.pdf",
                "record_id": "R2",
                "entity_label": "E2",
                "value": "2",
                "unit": "mg",
            },
            {
                "pdf": "doc_3.pdf",
                "record_id": "R3",
                "entity_label": "E3",
                "value": "3",
                "unit": "mg",
            },
        ]
    ).to_csv(gt_path, index=False)
    (tmp_path / "data" / "raw" / "splits.json").write_text(
        json.dumps({"train": ["doc_1", "doc_2"], "val": ["doc_3"], "test": []}),
        encoding="utf-8",
    )

    semopt_calls: List[str] = []

    def _cancel_on_first_pos(ctx: Any, **_kw: Any) -> None:
        semopt_calls.append("positive")
        os.kill(os.getpid(), signal.SIGINT)

    fake_re_client = SimpleNamespace(
        get_dspy_adapter=lambda: make_fake_lm("fake-re"),
        get_lm_provider=lambda: make_fake_lm("fake-re"),
        save_history=lambda *_a, **_kw: None,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            "ae.semantic_optimization.client.SemanticOptimizationClient.from_settings",
            classmethod(lambda cls, _s: fake_re_client),
        )
        mp.setattr(
            "ae.semantic_optimization.graph.run_positive_analysis",
            _cancel_on_first_pos,
        )
        mp.setattr(
            "ae.semantic_optimization.graph.run_negative_analysis",
            lambda *_a, **_kw: semopt_calls.append("negative"),
        )
        mp.setattr(
            "ae.semantic_optimization.graph.run_generalization",
            lambda *_a, **_kw: semopt_calls.append("generalization"),
        )
        rc_sem = semopt_cli.main(["run", "--config", str(cfg_dir), "--non-interactive"])

    assert rc_sem == 1
    assert semopt_calls == ["positive"]


@pytest.mark.unit
def test_batch15_bug066_bug069_universal_extractor_load_state_and_schema_yaml(
    tmp_path: Path,
) -> None:
    (
        "BUG-066 & BUG-069: load_state resets distillation attrs & _graph; _get_or_create_graph "
        "loads SchemaConfig via load_schema_from_yaml."
    )
    from ae.extraction.agent import UniversalExtractor

    class _Rec(BaseModel):
        compound_id: str
        value: float
        unit: str

    class _Out(BaseModel):
        records: List[_Rec] = []

    _Sig = dspy.make_signature(
        {
            "document_text": (str, dspy.InputField()),
            "extracted_data": (_Out, dspy.OutputField()),
        },
        instructions="Extract measurements.",
    )

    # BUG-066: load_state without _ae_distillation must clear prior distillation fields & _graph
    baseline = UniversalExtractor(_Sig)
    baseline_state = baseline.dump_state()
    assert "_ae_distillation" not in baseline_state

    distilled = UniversalExtractor(_Sig)
    distilled.tool_routing_demos = [{"cue": "table", "action": "parse_visuals(['Table_1'])"}]
    distilled.extraction_demos = [{"input_snippet": "c1", "record": {"compound_id": "1a"}}]
    distilled.distilled_field_descriptions = {"compound_id": "distilled desc"}
    distilled.distillation_metadata = {"best_score": 0.9}
    distilled._graph = object()

    distilled.load_state(baseline_state)
    assert distilled.tool_routing_demos == []
    assert distilled.extraction_demos == []
    assert distilled.distilled_field_descriptions == {}
    assert distilled.distillation_metadata == {}
    assert distilled._graph is None

    # BUG-069: _get_or_create_graph loads schema.yaml via load_schema_from_yaml (not nonexistent
    # SchemaConfig.from_yaml)
    schema_yaml_text = "\n".join(
        [
            "name: test_schema",
            "dedup_key_fields:",
            "  - compound_id",
            "unit_pairs:",
            "  - [value, unit]",
            "fields:",
            "  compound_id:",
            "    type: str",
            "    required: true",
            "  value:",
            "    type: float",
            "    required: true",
            "  unit:",
            "    type: str",
            "    required: true",
            "compare_fields:",
            "  - compound_id",
        ]
    )
    cfg_dir = build_isolated_config_dir(tmp_path, schema_yaml_text=schema_yaml_text)

    ext = UniversalExtractor(
        _Sig,
        chat_model=FakeChatModel(responses=[]),
        config_path=cfg_dir,
        schema_config=None,
    )
    graph = ext._get_or_create_graph()
    assert graph is not None
    assert graph.dedup_key_fields == ["compound_id"]
    assert graph.unit_pairs == [("value", "unit")]


@pytest.mark.unit
def test_batch15_bug070_run_summary_ignored_by_repo_and_failed_doc_cost_accounting(
    tmp_path: Path,
) -> None:
    (
        "BUG-070: run_summary.json is ignored by ExtractionRepository.load() and failed-doc LLM "
        "costs are recorded accurately."
    )
    from ae.core.storage import DocumentRepository, ExtractionRepository
    from ae.extraction.use_case import BatchExtractionRequest, BatchExtractionUseCase

    class _Rec(BaseModel):
        compound_id: str

    class _Out(BaseModel):
        records: List[_Rec] = []

    ing_dir = tmp_path / "ing"
    ing_dir.mkdir()
    for d in ("doc_1", "doc_2", "doc_3"):
        (ing_dir / f"{d}.md").write_text(
            f"<!-- document_id: {d} -->\n\nContent for {d}", encoding="utf-8"
        )

    out_dir = tmp_path / "extracted"
    agent_path = tmp_path / "agent.json"
    agent_path.write_text("{}", encoding="utf-8")

    class _FakeAgent:
        def __init__(self) -> None:
            self._graph = None
            self._ingestion_dir = None
            self._pdf_dir = None
            self._dataset = None
            self._dataset_root = None
            self._schema_config = None

        def forward(self, document_text: str) -> Any:
            if "doc_3" in document_text:
                raise RuntimeError("Simulated LLM failure after spending $0.10")
            cid = "1a" if "doc_1" in document_text else "2b"
            return dspy.Prediction(extracted_data=_Out(records=[_Rec(compound_id=cid)]))

        def __call__(self, document_text: str = "", **_kw: Any) -> Any:
            return self.forward(document_text)

    class _FakeClient:
        def __init__(self) -> None:
            self._costs = {"doc_1": 0.05, "doc_2": 0.05, "doc_3": 0.10}

        def get_doc_cost(self, doc_id: str) -> float:
            return float(self._costs.get(doc_id, 0.0))

        def get_cost_summary(self) -> Dict[str, Any]:
            return {
                "cost_usd_total": 0.20,
                "cost_by_doc": dict(self._costs),
                "prompt_tokens": 100,
                "completion_tokens": 50,
            }

    agent_mgr = SimpleNamespace(
        load_agent_as_object=lambda *_a, **_kw: _FakeAgent(),
    )
    use_case = BatchExtractionUseCase(
        agent_manager=agent_mgr,  # type: ignore[arg-type]
        document_repo=DocumentRepository(ingestion_dir=ing_dir),
        extraction_repo=ExtractionRepository(),
    )
    resp = use_case.execute(
        BatchExtractionRequest(
            task=SimpleNamespace(name="t"),
            agent_path=agent_path,
            document_ids=["doc_1", "doc_2", "doc_3"],
            output_dir=out_dir,
            client=_FakeClient(),
        )
    )
    assert resp.extractions_saved == 2
    assert resp.failed_documents == 1
    assert resp.cost_usd_total == pytest.approx(0.20)
    assert resp.cost_by_doc == {"doc_1": 0.05, "doc_2": 0.05, "doc_3": 0.10}
    assert resp.cost_usd_per_doc == pytest.approx(0.20 / 3, abs=1e-6)

    run_sum = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert run_sum["cost_by_doc"] == {"doc_1": 0.05, "doc_2": 0.05, "doc_3": 0.10}
    assert run_sum["cost_usd_per_billed_doc"] == pytest.approx(0.20 / 3, abs=1e-6)
    assert run_sum["cost_usd_per_succeeded_doc"] == pytest.approx(0.05, abs=1e-6)
    assert run_sum["cost_usd_per_doc"] == pytest.approx(0.20 / 3, abs=1e-6)

    # Loading via ExtractionRepository must ignore run_summary.json
    loaded = ExtractionRepository().load(out_dir, record_model=_Rec, strict=True)
    assert set(loaded.keys()) == {"doc_1", "doc_2"}

    # Even if get_cost_summary omits cost_by_doc, failed doc cost is still captured via get_doc_cost
    class _SummaryWithoutByDocClient(_FakeClient):
        def get_cost_summary(self) -> Dict[str, Any]:
            return {"cost_usd_total": 0.20}

    out_dir_2 = tmp_path / "extracted_2"
    resp_2 = use_case.execute(
        BatchExtractionRequest(
            task=SimpleNamespace(name="t"),
            agent_path=agent_path,
            document_ids=["doc_1", "doc_2", "doc_3"],
            output_dir=out_dir_2,
            client=_SummaryWithoutByDocClient(),
        )
    )
    assert resp_2.cost_by_doc == {"doc_1": 0.05, "doc_2": 0.05, "doc_3": 0.10}
    assert resp_2.cost_usd_per_doc == pytest.approx(0.20 / 3, abs=1e-6)


@pytest.mark.unit
def test_batch16_bug072_batch_extraction_all_failed_returns_false_and_cli_exit_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-072: BatchExtractionUseCase.execute returns success=False when all documents fail "
        "(exit code 1 in CLI)."
    )
    from ae.core.storage import DocumentRepository, ExtractionRepository
    from ae.extraction.cli import extract_command
    from ae.extraction.use_case import BatchExtractionRequest, BatchExtractionUseCase

    class _Rec(BaseModel):
        compound_id: str

    class _Out(BaseModel):
        records: List[_Rec] = []

    ing_dir = tmp_path / "data" / "interim" / "ingestion"
    ing_dir.mkdir(parents=True, exist_ok=True)
    for d in ("doc_1", "doc_2", "doc_3"):
        (ing_dir / f"{d}.md").write_text(f"<!-- document_id: {d} -->\n\nBody {d}", encoding="utf-8")

    agent_path = tmp_path / "data" / "processed" / "agents" / "agent.json"
    agent_path.parent.mkdir(parents=True, exist_ok=True)
    agent_path.write_text("{}", encoding="utf-8")

    class _AlwaysFailAgent:
        def __init__(self) -> None:
            self._graph = None
            self._ingestion_dir = None
            self._pdf_dir = None
            self._dataset = None
            self._dataset_root = None
            self._schema_config = None

        def __call__(self, document_text: str = "", **_kw: Any) -> Any:
            raise RuntimeError("Simulated per-document extraction error")

    use_case = BatchExtractionUseCase(
        agent_manager=SimpleNamespace(load_agent_as_object=lambda *_a, **_kw: _AlwaysFailAgent()),  # type: ignore[arg-type]
        document_repo=DocumentRepository(ingestion_dir=ing_dir),
        extraction_repo=ExtractionRepository(),
    )

    # 1. 100% failure -> success=False, aborted=False, error_message set
    out_all_fail = tmp_path / "extracted_all_fail"
    resp_all_fail = use_case.execute(
        BatchExtractionRequest(
            task=SimpleNamespace(name="t"),
            agent_path=agent_path,
            document_ids=["doc_1", "doc_2", "doc_3"],
            output_dir=out_all_fail,
        )
    )
    assert resp_all_fail.success is False
    assert resp_all_fail.aborted is False
    assert resp_all_fail.extractions_saved == 0
    assert resp_all_fail.total_documents == 3
    assert resp_all_fail.failed_documents == 3
    assert resp_all_fail.error_message

    # 2. Partial success (1 succeeds, 2 fail) -> success=True
    class _OneSuccessAgent(_AlwaysFailAgent):
        def __call__(self, document_text: str = "", **_kw: Any) -> Any:
            if "doc_2" in document_text:
                return dspy.Prediction(extracted_data=_Out(records=[_Rec(compound_id="c2")]))
            raise RuntimeError("boom")

    use_case_partial = BatchExtractionUseCase(
        agent_manager=SimpleNamespace(load_agent_as_object=lambda *_a, **_kw: _OneSuccessAgent()),  # type: ignore[arg-type]
        document_repo=DocumentRepository(ingestion_dir=ing_dir),
        extraction_repo=ExtractionRepository(),
    )
    resp_partial = use_case_partial.execute(
        BatchExtractionRequest(
            task=SimpleNamespace(name="t"),
            agent_path=agent_path,
            document_ids=["doc_1", "doc_2", "doc_3"],
            output_dir=tmp_path / "extracted_partial",
        )
    )
    assert resp_partial.success is True
    assert resp_partial.extractions_saved == 1
    assert resp_partial.failed_documents == 2

    # 3. CLI returns exit code 1 (not 2) on 100% failure
    cfg_dir = build_isolated_config_dir(tmp_path)
    fake_ext_client = SimpleNamespace(
        configure_dspy=lambda: None,
        save_llm_history=False,
        history_recorder=None,
        save_history=lambda *_a, **_kw: None,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            "ae.extraction.client.ExtractionClient.from_settings",
            classmethod(lambda cls, _s: fake_ext_client),
        )
        mp.setattr(
            "ae.extraction.manager.AgentManager.load_agent_as_object",
            lambda self, *_a, **_kw: _AlwaysFailAgent(),
        )
        rc = extract_command(["--config", str(cfg_dir), "--agent", str(agent_path)])
    assert rc == 1


@pytest.mark.unit
def test_batch16_bug073_bug074_semopt_resume_pareto_and_cache_key_fingerprint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-073 & BUG-074: val_metrics cache preserves candidate_cache_key & pareto_rollback on "
        "resume; v2 flags & judge model invalidate caches."
    )
    from ae.core.config.optimization_settings import ExtractionConfig
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.graph import SemanticOptimizationGraph
    from ae.semantic_optimization.steps.residual_analysis import run_residual_analysis

    cfg_dir = build_isolated_config_dir(
        tmp_path,
        extra_extraction={
            "extraction": {
                "execution": {
                    "enable_source_tracking": False,
                    "manifest_first_batching": False,
                    "include_schema_descriptions": False,
                }
            }
        },
        extra_core={
            "semantic_judge": {
                "provider": "gemini",
                "model": "gemini-3.8-flash",
                "gemini": {"thinking_level": "low"},
            }
        },
    )

    ingest_dir = tmp_path / "data" / "interim" / "ingestion"
    ingest_dir.mkdir(parents=True, exist_ok=True)
    (ingest_dir / "val_1.md").write_text("<!-- document_id: val_1 -->\nVal text", encoding="utf-8")
    (ingest_dir / "doc_2.md").write_text(
        "<!-- document_id: doc_2 -->\nDoc 2 text", encoding="utf-8"
    )

    gt_path = tmp_path / "data" / "raw" / "ground_truth.csv"
    pd.DataFrame(
        [
            {"pdf": "val_1", "compound_id": "c1", "yield": "80"},
            {"pdf": "doc_2", "compound_id": "c2", "yield": "90"},
        ]
    ).to_csv(gt_path, index=False)

    schema_path = cfg_dir / "schema.yaml"
    schema_path.write_text(
        "name: test\n"
        "float_tolerance: 0.05\n"
        "fields:\n"
        "  compound_id:\n"
        "    type: str\n"
        "  yield:\n"
        "    type: str\n"
        "compare_fields:\n  - compound_id\n  - yield\n",
        encoding="utf-8",
    )
    baseline_path = tmp_path / "base.txt"
    baseline_path.write_text("Base", encoding="utf-8")
    gen_prompt_path = tmp_path / "generated_instruction.txt"

    iter1_prompt = (
        "Preamble\n\n---\n\n"
        "RECORD SELECTION\n\nInclude:\n- Best row.\n\n---\n\n"
        "COMPOUND_ID\n\nExtract:\n- Best id.\n\n---\n\n"
        "YIELD\n\nExtract:\n- Best yield.\n"
    )
    iter2_candidate = (
        "Preamble\n\n---\n\n"
        "RECORD SELECTION\n\nInclude:\n- Best row.\n\n---\n\n"
        "COMPOUND_ID\n\nExtract:\n- Broken id.\n\n---\n\n"
        "YIELD\n\nExtract:\n- Better yield.\n"
    )

    art_dir = tmp_path / "artifacts"
    ctx = RunContext(
        task_name="test",
        doc_ids=["doc_2"],
        gt_path=gt_path,
        ingestion_dir=ingest_dir,
        baseline_prompt_path=baseline_path,
        schema_path=schema_path,
        teacher_lm=make_fake_lm("fake"),
        artifacts_dir=art_dir,
        generated_prompt_path=gen_prompt_path,
        config_path=cfg_dir,
        enable_semantic_judge=False,
        resume=False,
        interactive=False,
        hitl_mode="auto",
    )
    ctx.re_client = SimpleNamespace(
        extraction_config=ExtractionConfig(
            execution={"enable_source_tracking": False},
            model={"provider": "gemini", "model": "gemini-3.8-flash"},
        ),
        create_validation_extractor=lambda *_a, **_kw: SimpleNamespace(
            forward=lambda **_k: dspy.Prediction(
                extracted_data={"records": [{"compound_id": "c2", "yield": "90"}]}
            )
        ),
    )

    iter1_gen = ctx.artifacts.get_phase_dir("generalization", iteration=1)
    iter1_gen.mkdir(parents=True, exist_ok=True)
    (iter1_gen / "candidate_prompt.txt").write_text(iter1_prompt, encoding="utf-8")

    iter2_gen = ctx.artifacts.get_phase_dir("generalization", iteration=2)
    iter2_gen.mkdir(parents=True, exist_ok=True)
    (iter2_gen / "candidate_prompt.txt").write_text(iter2_candidate, encoding="utf-8")
    (iter2_gen / "candidate_prompt.txt.sha256").write_text("stale_hash", encoding="utf-8")

    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=["doc_1", "doc_2"],
        val_doc_ids=["val_1"],
        pareto_regression_threshold=0.01,
    )

    # 1. Run iter 2 where Pareto rollback fails & reverts to best_prompt (iter1_prompt)
    gen_prompt_path.write_text(iter2_candidate, encoding="utf-8")
    eval_calls = 0

    def _mock_eval(**_kw: Any) -> Dict[str, Any]:
        nonlocal eval_calls
        eval_calls += 1
        if eval_calls == 1:
            return {
                "f1_score": 0.60,
                "macro_f1": 0.60,
                "micro_f1": 0.60,
                "strict_f1_score": 0.60,
                "strict_micro_f1": 0.60,
                "strict_macro_f1": 0.60,
                "per_field_f1": {"compound_id": 0.40, "yield": 0.95},
                "strict_per_field_f1": {"compound_id": 0.40, "yield": 0.95},
                "per_field_total": {"compound_id": 10.0, "yield": 10.0},
                "doc_scores": {"val_1": {"f1": 0.60, "gts": 1}},
                "evaluated_count": 1,
            }
        return {
            "f1_score": 0.80,
            "macro_f1": 0.80,
            "micro_f1": 0.80,
            "strict_f1_score": 0.80,
            "strict_micro_f1": 0.80,
            "strict_macro_f1": 0.80,
            "per_field_f1": {"compound_id": 0.90, "yield": 0.90},
            "strict_per_field_f1": {"compound_id": 0.90, "yield": 0.90},
            "per_field_total": {"compound_id": 10.0, "yield": 10.0},
            "doc_scores": {"val_1": {"f1": 0.80, "gts": 1}},
            "evaluated_count": 1,
        }

    with monkeypatch.context() as mp:
        mp.setattr(graph, "_evaluate_prompt_on_val", _mock_eval)
        s2 = graph._evaluate_val(
            {
                "context": ctx,
                "val_doc_ids": ["val_1"],
                "current_iteration": 2,
                "val_f1_history": [0.90],
                "raw_val_f1_history": [0.90],
                "val_per_field_history": [{"compound_id": 0.90, "yield": 0.90}],
                "best_f1": 0.90,
                "best_per_field_f1": {"compound_id": 0.90, "yield": 0.90},
                "best_strict_f1": 0.90,
                "best_strict_per_field_f1": {"compound_id": 0.90, "yield": 0.90},
                "best_iteration": 1,
                "best_prompt": iter1_prompt,
                "pareto_rollback_history": [],
            }
        )
    assert s2["pareto_rollback_history"][0]["accepted"] is False
    assert gen_prompt_path.read_text(encoding="utf-8") == iter1_prompt

    val_cache_data = json.loads(
        ctx.artifacts.get_path("", "", "val_metrics.json", iteration=2).read_text(encoding="utf-8")
    )
    assert val_cache_data.get("candidate_cache_key")
    assert val_cache_data.get("effective_cache_key")
    assert val_cache_data["candidate_cache_key"] != val_cache_data["effective_cache_key"]

    # 2. Resume on iter 2 even if generalization regenerated iter2_candidate:
    # must hit candidate_cache_key, restore pareto_rollback_history, and revert
    # generated_instruction.txt to iter1_prompt!
    ctx.resume = True
    ctx.artifacts.resume = True
    gen_prompt_path.write_text(iter2_candidate, encoding="utf-8")
    with monkeypatch.context() as mp:
        mp.setattr(
            graph,
            "_evaluate_prompt_on_val",
            lambda **_kw: (_ for _ in ()).throw(
                AssertionError("Should hit val_metrics.json cache via candidate_cache_key")
            ),
        )
        s2_resumed = graph._evaluate_val(
            {
                "context": ctx,
                "val_doc_ids": ["val_1"],
                "current_iteration": 2,
                "val_f1_history": [0.90],
                "raw_val_f1_history": [0.90],
                "val_per_field_history": [{"compound_id": 0.90, "yield": 0.90}],
                "best_f1": 0.90,
                "best_per_field_f1": {"compound_id": 0.90, "yield": 0.90},
                "best_strict_f1": 0.90,
                "best_strict_per_field_f1": {"compound_id": 0.90, "yield": 0.90},
                "best_iteration": 1,
                "best_prompt": iter1_prompt,
                "pareto_rollback_history": [],
            }
        )
    assert len(s2_resumed["pareto_rollback_history"]) == 1
    assert s2_resumed["pareto_rollback_history"][0]["accepted"] is False
    assert gen_prompt_path.read_text(encoding="utf-8") == iter1_prompt

    # 3. BUG-074: Changing enable_source_tracking invalidates val_metrics.json cache
    ctx.re_client.extraction_config = ExtractionConfig(
        execution={"enable_source_tracking": True},
        model={"provider": "gemini", "model": "gemini-3.8-flash"},
    )
    re_eval_calls = 0

    def _spy_re_eval(**_kw: Any) -> Dict[str, Any]:
        nonlocal re_eval_calls
        re_eval_calls += 1
        return {
            "f1_score": 0.95,
            "macro_f1": 0.95,
            "micro_f1": 0.95,
            "strict_f1_score": 0.95,
            "strict_micro_f1": 0.95,
            "strict_macro_f1": 0.95,
            "per_field_f1": {"compound_id": 0.95, "yield": 0.95},
            "strict_per_field_f1": {"compound_id": 0.95, "yield": 0.95},
            "per_field_total": {"compound_id": 10.0, "yield": 10.0},
            "doc_scores": {"val_1": {"f1": 0.95, "gts": 1}},
            "evaluated_count": 1,
        }

    with monkeypatch.context() as mp:
        mp.setattr(graph, "_evaluate_prompt_on_val", _spy_re_eval)
        graph._evaluate_val(
            {
                "context": ctx,
                "val_doc_ids": ["val_1"],
                "current_iteration": 2,
                "val_f1_history": [0.90],
                "raw_val_f1_history": [0.90],
                "val_per_field_history": [{"compound_id": 0.90, "yield": 0.90}],
                "best_f1": 0.90,
                "best_per_field_f1": {"compound_id": 0.90, "yield": 0.90},
                "best_strict_f1": 0.90,
                "best_strict_per_field_f1": {"compound_id": 0.90, "yield": 0.90},
                "best_iteration": 1,
                "best_prompt": iter1_prompt,
                "pareto_rollback_history": [],
            }
        )
    assert re_eval_calls == 1

    # 4. BUG-074: Changing semantic_judge.model (same thinking_level) invalidates residual
    # doc_input_hash
    res_ext_calls = 0

    class _ResExt:
        def forward(self, **_kw: Any) -> Any:
            nonlocal res_ext_calls
            res_ext_calls += 1
            return dspy.Prediction(
                extracted_data={"records": [{"compound_id": "c2", "yield": "90"}]}
            )

    ctx.re_client.create_validation_extractor = lambda *_a, **_kw: _ResExt()
    ctx.resume = False
    ctx.artifacts.resume = False
    run_residual_analysis(ctx, doc_ids=["doc_2"])
    assert res_ext_calls == 1

    # Update semantic_judge.model in core.yaml while keeping thinking_level="low"
    import yaml

    core_yaml_path = cfg_dir / "core.yaml"
    core_data = yaml.safe_load(core_yaml_path.read_text(encoding="utf-8"))
    core_data["semantic_judge"]["model"] = "gemini-3.7-flash"
    core_yaml_path.write_text(yaml.safe_dump(core_data), encoding="utf-8")

    ctx.resume = True
    ctx.artifacts.resume = True
    run_residual_analysis(ctx, doc_ids=["doc_2"])
    assert res_ext_calls == 2


@pytest.mark.unit
def test_batch16_bug075_bug076_semopt_config_path_and_billing_without_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (
        "BUG-075 & BUG-076: config_path propagates to validation client/"
        "extractor & MarkdownEditor; SemOpt bills chat_model with save_llm_history=False and "
        "fallback judge."
    )
    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import HumanMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    from ae.core.config.settings import Settings
    from ae.semantic_optimization.client import SemanticOptimizationClient
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.graph import SemanticOptimizationGraph
    from ae.semantic_optimization.steps.residual_analysis import run_residual_analysis

    custom_cfg_dir = build_isolated_config_dir(
        tmp_path / "custom_ws",
        extra_extraction={
            "extraction": {
                "execution": {"save_llm_history": False},
                "model": {"provider": "gemini", "model": "gemini-3.8-flash"},
            }
        },
        extra_semopt={
            "semantic_optimization": {
                "save_llm_history": False,
            }
        },
    )
    settings = Settings.load(config_path=custom_cfg_dir, load_env_file=False)
    re_client = SemanticOptimizationClient.from_settings(settings)
    assert re_client.save_llm_history is False
    assert re_client.get_callback_handler() is None

    # BUG-075: SemanticOptimizationClient preserves config_path
    assert re_client.config_path == settings.config_path
    re_client_no_ext = SemanticOptimizationClient(
        config=settings.semantic_optimization,
        extraction_config=None,
        config_path=custom_cfg_dir,
        save_llm_history=False,
    )
    seen_settings_paths: List[Any] = []
    orig_settings_load = Settings.load

    def _spy_settings_load(cls, config_path=None, load_env_file=True):
        seen_settings_paths.append(config_path)
        return orig_settings_load(config_path=config_path or custom_cfg_dir, load_env_file=False)

    with monkeypatch.context() as mp:
        mp.setattr(Settings, "load", classmethod(_spy_settings_load))
        val_client = re_client_no_ext.get_validation_client()
        assert val_client is not None
        assert Path(seen_settings_paths[-1]) == custom_cfg_dir

    # BUG-075: residual_analysis passes config_path to create_validation_extractor
    ws = tmp_path / "ws_res"
    ingest_dir = ws / "ingest"
    ingest_dir.mkdir(parents=True)
    (ingest_dir / "doc_1.md").write_text("<!-- document_id: doc_1 -->\nBody", encoding="utf-8")
    gt_path = ws / "gt.csv"
    pd.DataFrame([{"pdf": "doc_1", "compound_id": "c1"}]).to_csv(gt_path, index=False)
    schema_path = ws / "schema.yaml"
    schema_path.write_text(
        "name: test\nfields:\n  compound_id:\n    type: str\ncompare_fields:\n  - compound_id\n",
        encoding="utf-8",
    )
    base_prompt = ws / "base.txt"
    base_prompt.write_text("Base", encoding="utf-8")
    gen_prompt = ws / "gen.txt"
    gen_prompt.write_text("Prompt", encoding="utf-8")

    captured_cfg_args: List[Any] = []

    class _SpyReClient(SemanticOptimizationClient):
        def create_validation_extractor(
            self, signature_class, ingestion_dir=None, config_path=None
        ):
            captured_cfg_args.append(config_path)
            return SimpleNamespace(
                forward=lambda **_kw: dspy.Prediction(
                    extracted_data={"records": [{"compound_id": "c1"}]}
                )
            )

    spy_re = _SpyReClient.from_settings(settings)
    ctx = RunContext(
        task_name="test",
        doc_ids=["doc_1"],
        gt_path=gt_path,
        ingestion_dir=ingest_dir,
        baseline_prompt_path=base_prompt,
        schema_path=schema_path,
        re_client=spy_re,
        artifacts_dir=ws / "art",
        generated_prompt_path=gen_prompt,
        config_path=custom_cfg_dir,
        enable_semantic_judge=False,
        interactive=False,
        hitl_mode="auto",
    )
    run_residual_analysis(ctx, doc_ids=["doc_1"])
    assert captured_cfg_args == [custom_cfg_dir]

    # BUG-075: MarkdownEditor.unpack_visual passes config_path to Settings.load
    unpack_cfg_paths: List[Any] = []

    def _spy_unpack_load(cls, config_path=None, load_env_file=True):
        unpack_cfg_paths.append(config_path)
        return orig_settings_load(config_path=config_path or custom_cfg_dir, load_env_file=False)

    with monkeypatch.context() as mp:
        mp.setattr(Settings, "load", classmethod(_spy_unpack_load))
        mp.setattr(
            "ae.ingestion.tool.make_visual_parsing_tool",
            lambda *_a, **_kw: SimpleNamespace(invoke=lambda *_ia, **_ikw: "ok"),
        )
        ok = ctx.md_editor.unpack_visual("doc_1", ["Figure_1"])
    assert ok is True
    assert unpack_cfg_paths and Path(unpack_cfg_paths[-1]) == custom_cfg_dir

    # BUG-076 (1): SemOpt chat_model still records USD cost when save_llm_history=False
    class _MeteredChat(BaseChatModel):
        model_name: str = "gemini-3.8-flash"

        @property
        def _llm_type(self) -> str:
            return "metered-fake"

        def _generate(
            self,
            messages: List[Any],
            stop: Any = None,
            run_manager: Optional[CallbackManagerForLLMRun] = None,
            **kwargs: Any,
        ) -> ChatResult:
            msg = AIMessage(
                content="ok",
                usage_metadata={"input_tokens": 1000, "output_tokens": 500, "total_tokens": 1500},
                response_metadata={"model_name": "gemini-3.8-flash"},
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])

    with monkeypatch.context() as mp:
        mp.setattr(
            "ae.semantic_optimization.client.create_chat_model",
            lambda cfg, callbacks=None, **_kw: _MeteredChat(callbacks=callbacks),
        )
        chat = re_client.get_chat_model()
        chat.invoke([HumanMessage(content="unpack")])

    cost_sum = re_client.get_cost_summary()
    assert cost_sum["re_cost_usd"] > 0.0
    assert cost_sum["cost_usd_total"] > 0.0
    assert re_client.save_history(ws / "hist", timestamp="nohist") == 0

    # BUG-076 (2): Fallback student LM judge cost in _evaluate_prompt_on_val is tracked in
    # _judge_cost_total
    ctx.enable_semantic_judge = True
    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=["doc_1"],
        val_doc_ids=["doc_1"],
    )
    fallback_settings = orig_settings_load(config_path=custom_cfg_dir, load_env_file=False)
    # Force fallback_student_cfg path: no top-level semantic_judge, no validation_client dspy
    # adapter
    fallback_settings.semantic_judge = None
    fallback_settings.llm.semantic_judge = fallback_settings.llm.student
    fake_student_lm = make_fake_lm("gemini-3.8-flash")
    fake_student_lm.cumulative_cost = 0.042

    with monkeypatch.context() as mp:
        mp.setattr(Settings, "load", classmethod(lambda cls, **_kw: fallback_settings))
        mp.setattr(
            "ae.core.llm.provider.create_lm",
            lambda *_a, **_kw: fake_student_lm,
        )
        mp.setattr(
            spy_re,
            "get_validation_client",
            lambda *_a, **_kw: SimpleNamespace(get_dspy_adapter=None),
        )
        mp.setattr(
            spy_re,
            "create_validation_extractor",
            lambda *_a, **_kw: SimpleNamespace(
                forward=lambda **_k: dspy.Prediction(
                    extracted_data={"records": [{"compound_id": "c1"}]}
                )
            ),
        )
        mp.setattr("ae.core.evaluation.TaskMetric", lambda **_kw: (lambda *_a: 1.0))
        graph._evaluate_prompt_on_val(
            ctx=ctx,
            val_ids=["doc_1"],
            eval_schema_path=schema_path,
            generated_path=gen_prompt,
            selection_metric="micro_f1",
            enable_judge=True,
        )
    assert graph._judge_cost_total == pytest.approx(0.042)
    assert graph._collect_total_cost_usd(ctx) >= 0.042


@pytest.mark.unit
def test_batch16_bug077_auto_hitl_blocks_unpack_visual_and_resets_auto_resolutions(
    tmp_path: Path,
) -> None:
    (
        "BUG-077: Auto-HITL blocks UNPACK_VISUAL_IN_MD and ignores/clears stale "
        "auto_resolutions.json when resume=False."
    )
    from ae.semantic_optimization.context import RunContext
    from ae.semantic_optimization.models import REConflict, ResolutionOption

    gt_path = tmp_path / "gt.csv"
    pd.DataFrame([{"pdf": "doc_1", "organism": "S. aureus"}]).to_csv(gt_path, index=False)
    base_prompt = tmp_path / "base.txt"
    base_prompt.write_text("Extract organism.", encoding="utf-8")
    schema_path = tmp_path / "schema.yaml"
    schema_path.write_text(
        "name: bio\nfields:\n  organism:\n    type: str\ncompare_fields:\n  - organism\n",
        encoding="utf-8",
    )
    ingest_dir = tmp_path / "ingest"
    ingest_dir.mkdir()
    (ingest_dir / "doc_1.md").write_text("<!-- document_id: doc_1 -->\nText", encoding="utf-8")

    art_dir = tmp_path / "art"
    art_dir.mkdir()
    auto_file = art_dir / "auto_resolutions.json"
    auto_file.write_text(
        json.dumps(
            {
                "rulings": [
                    {
                        "conflict_id": "c_unpack_test",
                        "scope": "column:organism",
                        "conflict_type": "SUSPECTED_INGESTION_DEFECT",
                        "action_type": "GENERALIZE",
                        "decision_text": "STALE_PRIOR_RUN_RULE",
                        "document_id": "doc_1",
                        "row_id": "row_1",
                        "field_name": "organism",
                    }
                ],
                "ignored_examples": [],
            }
        ),
        encoding="utf-8",
    )

    # 1. With resume=False and hitl_mode="auto", stale auto_resolutions.json must NOT be loaded
    ctx_fresh = RunContext(
        task_name="bio",
        doc_ids=["doc_1"],
        gt_path=gt_path,
        ingestion_dir=ingest_dir,
        baseline_prompt_path=base_prompt,
        schema_path=schema_path,
        teacher_lm=make_fake_lm("fake"),
        artifacts_dir=art_dir,
        resume=False,
        interactive=False,
        hitl_mode="auto",
    )
    assert ctx_fresh.rulings_store.rulings == {}

    # 2. UNPACK_VISUAL_IN_MD must be blocked in auto mode
    conflict = REConflict(
        conflict_id="c_unpack_test",
        scope="column:organism",
        conflict_type="SUSPECTED_INGESTION_DEFECT",
        explanation="Unparsed visual Table_1.",
        document_id="doc_1",
        row_id="row_1",
        options=[
            ResolutionOption(
                action_type="UNPACK_VISUAL_IN_MD",
                label="Unpack visual",
                proposed_rule_or_value="Unpack Table_1",
            ),
            ResolutionOption(
                action_type="GENERALIZE",
                label="Generalize safely",
                proposed_rule_or_value="Extract organism from available prose.",
            ),
        ],
    )
    ruling, needs_recompute = ctx_fresh.resolver.resolve(conflict)
    assert needs_recompute is False
    assert ruling.action_type == "GENERALIZE"
    assert ruling.decision_text == "Extract organism from available prose."

    # 3. With resume=True and hitl_mode="auto", saved auto_resolutions.json IS loaded
    ctx_resumed = RunContext(
        task_name="bio",
        doc_ids=["doc_1"],
        gt_path=gt_path,
        ingestion_dir=ingest_dir,
        baseline_prompt_path=base_prompt,
        schema_path=schema_path,
        teacher_lm=make_fake_lm("fake"),
        artifacts_dir=art_dir,
        resume=True,
        interactive=False,
        hitl_mode="auto",
    )
    assert "c_unpack_test" in ctx_resumed.rulings_store.rulings


# ===========================================================================
# Fix Batch 18: BUG-088, BUG-089 (CheckpointingMIPROv2)
# ===========================================================================


@pytest.mark.unit
def test_bug088_syntactic_opt_client_circuit_breaker_and_single_history_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        "BUG-088: ExtractionClient receives circuit_breaker_config & save_llm_history; history "
        "saves once with client dialogues and respects False."
    )
    import shutil
    from unittest.mock import MagicMock, patch

    from pydantic import Field, SecretStr

    from ae.core.config.llm_settings import GeminiInstanceConfig, LLMInstanceConfig
    from ae.core.config.optimization_settings import CircuitBreakerConfig
    from ae.core.llm.provider import GeminiLM
    from ae.core.schema import ExtractionBundle
    from ae.core.storage import AgentRepository
    from ae.extraction.manager import AgentManager
    from ae.syntactic_optimization.cli import optimize_command
    from ae.syntactic_optimization.use_case import (
        OptimizeAgentRequest,
        SyntacticOptimizationUseCase,
    )

    repo_cfg = Path(__file__).resolve().parents[3] / "config"
    cfg_dir = tmp_path / "config"
    shutil.copytree(repo_cfg, cfg_dir)

    # Set save_llm_history: false in copied config
    syn_yaml = cfg_dir / "syntactic_optimization.yaml"
    syn_text = syn_yaml.read_text(encoding="utf-8").replace(
        "save_llm_history: true", "save_llm_history: false"
    )
    syn_yaml.write_text(syn_text, encoding="utf-8")

    class _Rec(BaseModel):
        compound_id: str = ""

    class _Out(BaseModel):
        records: List[_Rec] = Field(default_factory=list)

    _Sig = dspy.make_signature(
        {
            "document_text": (str, dspy.InputField()),
            "extracted_data": (_Out, dspy.OutputField()),
        },
        "Extract.",
    )

    student_cfg = LLMInstanceConfig(
        provider="gemini",
        model="gemini-3.8-flash",
        max_retries=1,
        temperature=0.0,
        top_p=0.95,
        enable_cache=False,
        gemini=GeminiInstanceConfig(api_key=SecretStr("k1")),
    )
    teacher_cfg = LLMInstanceConfig(
        provider="gemini",
        model="gemini-3.9-pro",
        max_retries=1,
        temperature=0.0,
        top_p=0.95,
        enable_cache=False,
        gemini=GeminiInstanceConfig(api_key=SecretStr("k2")),
    )
    with patch("google.genai.Client", return_value=MagicMock()):
        student_lm = GeminiLM(student_cfg)
        teacher_lm = GeminiLM(teacher_cfg)

    from ae.core.schema.config import FieldSpec, SchemaConfig

    schema_cfg = SchemaConfig(
        name="chem",
        fields={"compound_id": FieldSpec(type=str, required=True)},
        compare_fields=["compound_id"],
    )
    bundle = ExtractionBundle(
        config=schema_cfg,
        record_model=_Rec,
        output_model=_Out,
        row_converter=lambda r: r,
        signature=_Sig,
    )
    gt_path = tmp_path / "gt.csv"
    gt_path.write_text("pdf,compound_id\nt1,1a\nv1,2a\n", encoding="utf-8")
    split_path = tmp_path / "splits.json"
    split_path.write_text(json.dumps({"train": ["t1"], "val": ["v1"]}), encoding="utf-8")

    ex_train = dspy.Example(
        doc_id="t1", document_text="t1", extracted_data=_Out(records=[_Rec(compound_id="1a")])
    ).with_inputs("document_text")
    ex_val = dspy.Example(
        doc_id="v1", document_text="v1", extracted_data=_Out(records=[_Rec(compound_id="2a")])
    ).with_inputs("document_text")

    use_case = SyntacticOptimizationUseCase(
        dataset_builder=SimpleNamespace(
            build_from_split=lambda **_kw: [ex_train] if _kw["split_name"] == "train" else [ex_val]
        ),  # type: ignore[arg-type]
        agent_manager=AgentManager(agent_repo=AgentRepository(agents_dir=tmp_path / "agents")),
        gt_repo=SimpleNamespace(load=lambda *_a, **_kw: {}),  # type: ignore[arg-type]
        enable_preflight_check=False,
    )

    # 1. With save_llm_history: false in config, clients get circuit_breaker_config &
    # save_llm_history=False, and history is NOT saved
    captured_distiller_agents: List[Any] = []

    class _SpyDistillerFalse:
        def __init__(self, **kw: Any) -> None:
            captured_distiller_agents.append(kw.get("teacher_agent"))

        def distill(self, *, student_agent: Any, **_kw: Any) -> Any:
            captured_distiller_agents.append(student_agent)
            return student_agent, SimpleNamespace(
                baseline_val_score=0.5, best_val_score=0.9, accepted_iterations=0
            )

    req_false = OptimizeAgentRequest(
        task=bundle,
        signature_class=_Sig,
        gt_path=gt_path,
        split_path=split_path,
        student_lm=student_lm,
        teacher_lm=teacher_lm,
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
        config_path=cfg_dir,
        optimizer="distill",
        agents_dir=tmp_path / "agents",
        history_dir=tmp_path / "hist_false",
        artifacts_dir=tmp_path / "art_false",
    )
    save_calls: List[Any] = []
    with (
        patch("ae.syntactic_optimization.distiller.ErrorDrivenDistiller", _SpyDistillerFalse),
        patch(
            "ae.syntactic_optimization.use_case.save_optimization_history",
            side_effect=lambda *a, **kw: save_calls.append((a, kw)) or {},
        ),
        patch.object(use_case, "_save_agent", return_value=tmp_path / "agents" / "saved.json"),
    ):
        resp_false = use_case.execute(req_false)

    assert resp_false.success is True
    assert len(save_calls) == 0
    teacher_agent, student_agent = captured_distiller_agents[0], captured_distiller_agents[1]
    assert isinstance(student_agent._client.circuit_breaker_config, CircuitBreakerConfig)
    assert isinstance(teacher_agent._client.circuit_breaker_config, CircuitBreakerConfig)
    assert student_agent._client.save_llm_history is False
    assert teacher_agent._client.save_llm_history is False

    # 2. With save_llm_history: true, client history_recorder entries are saved into student_*.json
    # / teacher_*.json
    syn_yaml.write_text(
        syn_text.replace("save_llm_history: false", "save_llm_history: true"),
        encoding="utf-8",
    )
    hist_true_dir = tmp_path / "hist_true"

    class _SpyDistillerTrue:
        def __init__(self, **kw: Any) -> None:
            self.teacher = kw.get("teacher_agent")

        def distill(self, *, student_agent: Any, **_kw: Any) -> Any:
            student_agent._client.history_recorder.record(
                {
                    "messages": [{"role": "user", "content": "student prompt"}],
                    "outputs": ["student tool reply"],
                    "model": "gemini-3.8-flash",
                }
            )
            self.teacher._client.history_recorder.record(
                {
                    "messages": [{"role": "user", "content": "teacher prompt"}],
                    "outputs": ["teacher tool reply"],
                    "model": "gemini-3.9-pro",
                }
            )
            return student_agent, SimpleNamespace(
                baseline_val_score=0.5, best_val_score=0.9, accepted_iterations=0
            )

    req_true = OptimizeAgentRequest(
        task=bundle,
        signature_class=_Sig,
        gt_path=gt_path,
        split_path=split_path,
        student_lm=student_lm,
        teacher_lm=teacher_lm,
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
        config_path=cfg_dir,
        optimizer="distill",
        agents_dir=tmp_path / "agents",
        history_dir=hist_true_dir,
        artifacts_dir=tmp_path / "art_true",
    )
    with (
        patch("ae.syntactic_optimization.distiller.ErrorDrivenDistiller", _SpyDistillerTrue),
        patch.object(use_case, "_save_agent", return_value=tmp_path / "agents" / "saved.json"),
    ):
        resp_true = use_case.execute(req_true)

    assert resp_true.success is True
    assert resp_true.history_saved is True
    student_files = list(hist_true_dir.glob("student_*.json"))
    teacher_files = list(hist_true_dir.glob("teacher_*.json"))
    assert len(student_files) == 1
    assert len(teacher_files) == 1
    assert "student tool reply" in student_files[0].read_text(encoding="utf-8")
    assert "teacher tool reply" in teacher_files[0].read_text(encoding="utf-8")

    # 3. CLI optimize_command with save_llm_history=True must NOT save history twice when execute
    # already saved it
    ds_dir = tmp_path / "ds_cli"
    (ds_dir / "ground_truth").mkdir(parents=True)
    (ds_dir / "sampling").mkdir(parents=True)
    (ds_dir / "ground_truth" / "ground_truth.csv").write_text(
        "pdf,compound_id\nt1.pdf,1a\nv1.pdf,2a\n", encoding="utf-8"
    )
    (ds_dir / "sampling" / "splits.json").write_text(
        json.dumps({"train": ["t1"], "val": ["v1"]}), encoding="utf-8"
    )
    (ds_dir / "schema.yaml").write_text(
        "name: ds_cli\n"
        "description: d\n"
        "instruction_file: baseline.txt\n"
        "compare_fields: [compound_id]\n"
        "fields:\n  compound_id:\n    type: str\n",
        encoding="utf-8",
    )
    (ds_dir / "baseline.txt").write_text("Extract.\n", encoding="utf-8")
    ingest_cli = tmp_path / "data" / "interim" / "ds_cli" / "ingestion"
    ingest_cli.mkdir(parents=True)
    (ingest_cli / "t1.md").write_text("t1", encoding="utf-8")
    (ingest_cli / "v1.md").write_text("v1", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    cli_history_calls: List[Any] = []
    with patch(
        "ae.syntactic_optimization.cli.setup_language_models",
        return_value=(student_lm, teacher_lm),
    ), patch("ae.syntactic_optimization.distiller.ErrorDrivenDistiller", _SpyDistillerTrue), patch(
        "ae.syntactic_optimization.use_case.save_optimization_history",
        side_effect=lambda *a, **kw: cli_history_calls.append(("uc", a, kw)) or {"student": 1},
    ), patch(
        "ae.core.llm.history_logger.save_optimization_history",
        side_effect=lambda *a, **kw: cli_history_calls.append(("cli", a, kw)) or {"student": 1},
    ), patch(
        "ae.extraction.manager.AgentManager.save_agent",
        return_value=tmp_path / "saved_cli.json",
    ):
        rc = optimize_command([
            "--config", str(cfg_dir),
            "--dataset", "ds_cli",
            "--dataset-root", str(ds_dir),
            "--optimizer", "distill",
            "--no-mlflow",
        ])
    assert rc == 0
    assert len(cli_history_calls) == 1


@pytest.mark.unit
def test_bug089_checkpointing_mipro_minibatch_params_and_compat_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        "BUG-089: CheckpointingMIPROv2 saves winning full-eval params (not current trial.params) "
        "and validates checkpoint compatibility on resume."
    )
    from unittest.mock import MagicMock, patch

    import optuna

    from ae.syntactic_optimization.mipro import CheckpointingMIPROv2

    class _DummyProg(dspy.Module):
        def __init__(self, tag: str = "init") -> None:
            super().__init__()
            self.tag = tag
            self._pred = dspy.Predict("document_text -> extracted_data")

        def predictors(self) -> List[Any]:
            return [self._pred]

        def dump_state(self, json_mode: bool = True) -> Dict[str, Any]:
            return {"tag": self.tag, "base": super().dump_state(json_mode=json_mode)}

        def load_state(self, state: Dict[str, Any], *, allow_unsafe_lm_state: bool = False) -> None:
            self.tag = state["tag"]
            super().load_state(state["base"], allow_unsafe_lm_state=allow_unsafe_lm_state)

        def deepcopy(self) -> "_DummyProg":
            cp = _DummyProg(self.tag)
            cp._pred = self._pred.deepcopy()
            return cp

    ckpt_dir = tmp_path / "ckpts"
    tele = CheckpointingMIPROv2(
        metric=lambda x, y: 1.0,
        task_name="task_x",
        prompt_model=MagicMock(),
        task_model=MagicMock(),
        num_candidates=3,
        seed=42,
        checkpoint_dir=ckpt_dir,
        schema_hash="schema_A",
        instruction_hash="instr_A",
    )
    tele.log_dir = str(tmp_path / "logs")
    tele.rng = __import__("random").Random(42)

    winning_prog = _DummyProg("winner_from_prev_trial")

    def _fake_select(cand: Any, _ic: Any, _dc: Any, trial: Any, _tl: Any, trial_num: int) -> Any:
        # Trial 1 chooses candidate_idx=0, Trial 2 chooses candidate_idx=1
        idx = 0 if trial_num == 1 else 1
        trial.suggest_int("0_predictor_instruction", idx, idx)
        return [idx], {"0_predictor_instruction": idx}

    def _fake_full_eval(
        trial_num: Any,
        adjusted_num_trials: Any,
        param_score_dict: Any,
        fully_evaled_param_combos: Any,
        evaluate: Any,
        valset: Any,
        trial_logs: Any,
        total_eval_calls: Any,
        score_data: Any,
        best_score: Any,
        best_program: Any,
        study: Any,
        instruction_candidates: Any,
        demo_candidates: Any,
    ) -> Any:
        # Simulate full eval selecting Trial 1's params (0_predictor_instruction=0) even though
        # current Trial 2 had params={0_predictor_instruction: 1}
        full_trial = optuna.trial.create_trial(
            params={"0_predictor_instruction": 0},
            distributions={"0_predictor_instruction": optuna.distributions.IntDistribution(0, 1)},
            value=0.95,
        )
        study.add_trial(full_trial)
        return 0.95, winning_prog.deepcopy(), total_eval_calls + len(valset)

    monkeypatch.setattr(tele, "_select_and_insert_instructions_and_demos", _fake_select)
    monkeypatch.setattr(tele, "_perform_full_evaluation", _fake_full_eval)
    monkeypatch.setattr(
        tele,
        "_get_param_distributions",
        lambda *_a, **_kw: {"0_predictor_instruction": optuna.distributions.IntDistribution(0, 1)},
    )
    monkeypatch.setattr(tele, "_log_minibatch_eval", lambda *_a, **_kw: None)

    with (
        patch(
            "dspy.teleprompt.utils.eval_candidate_program",
            side_effect=[
                SimpleNamespace(score=0.5),
                SimpleNamespace(score=0.8),
                SimpleNamespace(score=0.7),
            ],
        ),
        patch("dspy.teleprompt.utils.save_candidate_program", return_value="p.json"),
    ):
        tele._optimize_prompt_parameters(
            program=_DummyProg("init"),
            instruction_candidates={0: ["a", "b"]},
            demo_candidates=None,
            evaluate=MagicMock(),
            valset=[1, 2],
            num_trials=2,
            minibatch=True,
            minibatch_size=1,
            minibatch_full_eval_steps=1,
            seed=42,
        )

    ckpt_path = ckpt_dir / "task_x_checkpoint.json"
    assert ckpt_path.exists()
    ckpt_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    # Must save winning full-eval params (0), NOT current Trial 2's params (1)
    assert ckpt_data["params"] == {"0_predictor_instruction": 0}
    assert ckpt_data["metadata"]["schema_hash"] == "schema_A"
    assert ckpt_data["metadata"]["instruction_hash"] == "instr_A"
    assert ckpt_data["metadata"]["seed"] == 42
    assert ckpt_data["metadata"]["num_candidates"] == 3

    # Incompatible schema_hash must NOT resume from foreign checkpoint
    tele_incompat = CheckpointingMIPROv2(
        metric=lambda x, y: 1.0,
        task_name="task_x",
        prompt_model=MagicMock(),
        task_model=MagicMock(),
        num_candidates=3,
        seed=42,
        checkpoint_dir=ckpt_dir,
        schema_hash="schema_OTHER",
        instruction_hash="instr_A",
    )
    tele_incompat.log_dir = str(tmp_path / "logs2")
    tele_incompat.rng = __import__("random").Random(42)
    with patch(
        "dspy.teleprompt.utils.eval_candidate_program",
        return_value=SimpleNamespace(score=0.5),
    ), patch("dspy.teleprompt.utils.save_candidate_program", return_value="p.json"):
        res_incompat = tele_incompat._optimize_prompt_parameters(
            program=_DummyProg("init"),
            instruction_candidates={0: ["a", "b"]},
            demo_candidates=None,
            evaluate=MagicMock(),
            valset=[1, 2],
            num_trials=0,
            minibatch=False,
            minibatch_size=1,
            minibatch_full_eval_steps=1,
            seed=42,
        )
    assert res_incompat.tag == "init"

    # Compatible metadata MUST resume winning_prog state
    tele_compat = CheckpointingMIPROv2(
        metric=lambda x, y: 1.0,
        task_name="task_x",
        prompt_model=MagicMock(),
        task_model=MagicMock(),
        num_candidates=3,
        seed=42,
        checkpoint_dir=ckpt_dir,
        schema_hash="schema_A",
        instruction_hash="instr_A",
    )
    tele_compat.log_dir = str(tmp_path / "logs3")
    tele_compat.rng = __import__("random").Random(42)
    with patch(
        "dspy.teleprompt.utils.eval_candidate_program",
        return_value=SimpleNamespace(score=0.5),
    ), patch("dspy.teleprompt.utils.save_candidate_program", return_value="p.json"):
        res_compat = tele_compat._optimize_prompt_parameters(
            program=_DummyProg("init"),
            instruction_candidates={0: ["a", "b"]},
            demo_candidates=None,
            evaluate=MagicMock(),
            valset=[1, 2],
            num_trials=0,
            minibatch=False,
            minibatch_size=1,
            minibatch_full_eval_steps=1,
            seed=42,
        )
    assert res_compat.tag == "winner_from_prev_trial"







