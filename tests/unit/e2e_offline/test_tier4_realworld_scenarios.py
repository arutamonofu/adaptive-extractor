"""Tier 4 offline E2E real-world multi-document application scenarios.

Exercises all features F1-F26 end-to-end across >= 5 realistic synthetic
multi-document pipelines using 100% offline stubs (`FakeChatModel`,
`FakeGeminiClient`, `dspy.Predict` router, `StubJudgeLLM`, `FakeREClient`,
and `install_fake_py2opsin`) with zero paid API calls and zero dataset-specific
repository configuration files.
"""

from __future__ import annotations

import ast
import inspect
import io
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import dspy
import pandas as pd
import pytest
import yaml
from langchain_core.messages import AIMessage

from ae.core.config.settings import Settings
from ae.core.evaluation.gt_sync import sync_interim_gt_splits
from ae.core.evaluation.matcher import RecordMatcher
from ae.core.evaluation.runner import evaluate_extractions
from ae.core.evaluation.runner import main as evaluate_main
from ae.core.schema.domain_tools.chemistry import (
    assemble_markush_single,
    is_markush_applicable,
    resolve_iupac_batch,
)
from ae.core.schema.domain_validators.chemistry import (
    compare_smiles_values,
    validate_inchi,
    validate_inchikey,
    validate_smiles,
)
from ae.core.schema.dynamic_models import create_all_models, create_row_converter
from ae.core.schema.loader import load_schema_from_yaml, save_schema_to_yaml
from ae.core.schema.quantity_validators import (
    compare_numeric_quantity_values,
    parse_numeric_quantity,
    validate_numeric_quantity,
)
from ae.core.schema.validators import FieldValidatorSpec
from ae.extraction.agent import UniversalExtractor
from ae.extraction.graph import ExtractionGraph
from ae.extraction.sanity import SanityCheckConfig, validate_structured_output_sanity
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.parser import GeminiParser
from ae.ingestion.parsers.gemini.schemas import (
    ChemicalEntity,
    Manifest,
    ManifestVisual,
    MolecularParseResult,
    PageLocalization,
    PlaceholderItem,
    VisualBox,
    VisualDecomposition,
    VisualParseRecord,
)
from ae.ingestion.parsers.gemini.stages.manifest_visuals import run_manifest_visuals
from ae.ingestion.parsers.gemini.stages.ocsr_oracle import (
    formulas_compatible,
    same_connectivity,
)
from ae.ingestion.service import (
    VisualParsingService,
    check_cross_visual_label_consistency,
)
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
    run_generalization,
)
from ae.semantic_optimization.steps.negative_analysis import run_negative_analysis
from ae.semantic_optimization.steps.positive_analysis import run_positive_analysis
from ae.semantic_optimization.steps.residual_analysis import run_residual_analysis
from tests.unit.e2e_offline.conftest import (
    PROTECTED_AGENT_PATH,
    PROTECTED_AGENT_SHA256,
    REPO_ROOT,
    FakeChatModel,
    StubJudgeLLM,
    build_isolated_config_dir,
    build_synthetic_dataset,
    build_synthetic_pdf,
    compute_file_sha256,
    install_fake_py2opsin,
    make_dspy_predict_router,
    make_fake_gemini_client,
    make_fake_lm,
    make_fake_re_client,
    make_wide_schema_fields,
    render_schema_yaml,
    verify_protected_agent_untouched,
)

# ---------------------------------------------------------------------------
# Shared Helpers for Tier 4 Real-World Pipelines
# ---------------------------------------------------------------------------


def _make_run_context(**kwargs: Any) -> RunContext:
    """Construct RunContext forwarding M3 optional kwargs safely."""
    sig_params = inspect.signature(RunContext.__init__).parameters
    init_kwargs: Dict[str, Any] = {}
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


def _make_row_analysis(row_id: str = "row_1") -> RowAnalysis:
    return RowAnalysis(
        row_id=row_id,
        Row_Instantiation_Trigger_class="Single_Entity",
        Row_Instantiation_Trigger_description="One record per target entity",
        Entity_System_Role_class="Target",
        Entity_System_Role_description="Primary experimental entity",
        Entity_Filtration_Boundary_class="Exhaustive_Set",
        Entity_Filtration_Boundary_description="Include all reported experimental targets",
    )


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
        Semantic_Core=f"Core definition for {field_name}",
        Analytical_Method="Not_Specified",
        System_Conditions="Not_Specified",
        Hierarchy_Level_class="Macro_System",
        Hierarchy_Level_description="Record-level property",
        Semantic_Binding_class="Syntax_Direct",
        Semantic_Binding_description="Stated directly in document text or table",
        Text_Precision_class="Exact_Value",
        Text_Precision_description="Exact literal reading",
        Value_Multiplicity_class="Single_Instance",
        Value_Multiplicity_description="Single value per row",
        Transformation_description="Direct extraction",
        Suspected_Ingestion_Or_GT_Issue="None",
    )


def _build_dspy_routes_for_fields(
    *,
    col_rule_prefix: str = "Extract",
    on_audit_capture: Optional[List[str]] = None,
    on_col_gen_capture: Optional[List[Dict[str, Any]]] = None,
) -> Dict[Any, Any]:
    """Build deterministic offline dspy.Predict handlers supporting batched columns."""

    def _pos_row(**kwargs: Any) -> Any:
        return SimpleNamespace(analysis=PositiveRowsOutput(rows=[_make_row_analysis("row_1")]))

    def _pos_col(**kwargs: Any) -> Any:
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
        df = pd.read_csv(io.StringIO(kwargs["target_gt_row"]))
        target_fields = [c for c in df.columns if c != "row_id"]
        out_fields: List[NegativeFieldResult] = []
        for _, row in df.iterrows():
            r_id = str(row["row_id"])
            for f in target_fields:
                out_fields.append(NegativeFieldResult(row_id=r_id, field_name=f, candidates=[]))
        return SimpleNamespace(analysis=NegativeColumnsOutput(fields=out_fields))

    def _row_cons(**kwargs: Any) -> Any:
        return SimpleNamespace(
            consolidation=ConsolidatedRowsOutput(
                Row_Instantiation_Trigger_generalized="Create one record per experimental entry.",
                Entity_Role_and_Filtration_Policy="Include target entries only; exclude controls.",
            )
        )

    def _col_cons(**kwargs: Any) -> Any:
        fname = kwargs["field_name"]
        return SimpleNamespace(
            consolidation=ConsolidatedColumnsOutput(
                Semantic_Core_generalized=f"Generalized core for {fname}",
                Analytical_and_Binding_Policy=f"Bind {fname} directly from source",
            )
        )

    def _row_gen(**kwargs: Any) -> Any:
        return SimpleNamespace(
            generalization=GeneralizedRowsOutput(
                Row_Instantiation_Trigger_generalized="One record per target experimental entry.",
                Entity_Role_and_Filtration_Policy="Target entries only.",
                Instructions=RowInstructions(
                    Row_Inclusion_Instructions=["Include one record per target entry."],
                    Row_Exclusion_Instructions=["Exclude calibration blanks."],
                ),
            )
        )

    def _col_gen(**kwargs: Any) -> Any:
        if on_col_gen_capture is not None:
            on_col_gen_capture.append(dict(kwargs))
        fname = kwargs["field_name"]
        return SimpleNamespace(
            generalization=GeneralizedColumnsOutput(
                Semantic_Core_generalized=f"Semantic core for {fname}",
                Analytical_and_Binding_Policy=f"Direct extraction for {fname}",
                Instructions=ColumnInstructions(
                    Column_Inclusion_Instructions=[f"{col_rule_prefix} {fname} accurately."],
                    Column_Exclusion_Instructions=[],
                    Transformation_Instructions=[],
                ),
            )
        )

    def _audit(**kwargs: Any) -> Any:
        if on_audit_capture is not None:
            on_audit_capture.append(str(kwargs.get("draft_prompt", "")))
        return SimpleNamespace(audit=PromptContradictionAuditOutput(contradictions=[]))

    def _harmonize(**kwargs: Any) -> Any:
        return SimpleNamespace(
            harmonization=PromptHarmonizationOutput(
                harmonized_prompt=str(kwargs["draft_prompt"]),
                harmonization_notes=["Harmonized cleanly"],
            )
        )

    def _residual_col(**kwargs: Any) -> Any:
        return SimpleNamespace(
            analysis=ResidualColumnsOutput(positive_fields=[], negative_fields=[])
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
        ResidualColumnAnalysis: _residual_col,
    }


def _collect_top_level_imports(py_path: Path) -> List[str]:
    """Return top-level imported module names in a Python source file."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    modules: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.append(node.module)
    return modules


# ===========================================================================
# Scenario 1: Narrow Organic Markush & IUPAC Pipeline
# Features: F5, F6, F7, F9, F17, F19, F20, F21, F25, F26
# ===========================================================================


@pytest.mark.e2e
def test_scenario1_narrow_organic_markush_and_iupac_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 1: Multi-doc organic Markush + IUPAC ingestion, tools, extraction & eval."""
    pytest.importorskip("rdkit")

    # 1. Domain-neutral synthetic 3-doc organic dataset & isolated config (F5, F6)
    org_fields = {
        "compound_id": {"type": "str", "description": "Compound identifier", "required": True},
        "smiles": {
            "type": "str",
            "description": "Canonical SMILES",
            "required": True,
            "validators": [{"name": "smiles", "on_error": "retry"}],
        },
        "target_value": {"type": "str", "description": "Potency value", "required": True},
        "target_units": {"type": "str", "description": "Potency units", "required": True},
    }
    rows_by_doc = {
        "doc_01": [
            {
                "compound_id": "1a",
                "smiles": "Cc1ccccc1",
                "target_value": "12.34567891",
                "target_units": "uM",
            },
            {
                "compound_id": "1b",
                "smiles": "COc1ccccc1",
                "target_value": "12.34567899",
                "target_units": "uM",
            },
        ],
        "doc_02": [
            {
                "compound_id": "2a",
                "smiles": "CC(=O)Nc1ccccc1",
                "target_value": "4.2",
                "target_units": "uM",
            }
        ],
        "doc_03": [
            {
                "compound_id": "3a",
                "smiles": "c1ccc(O)cc1",
                "target_value": "1.5",
                "target_units": "uM",
            }
        ],
    }
    ds = build_synthetic_dataset(
        tmp_path,
        dataset_name="synth_org_markush",
        num_docs=3,
        fields=org_fields,
        rows_by_doc=rows_by_doc,
        include_pdfs=True,
        include_ingested_md=False,
        visual_domain_profile="organic_molecules",
    )
    schema_yaml_text = render_schema_yaml(
        "synth_org_markush",
        {"fields": org_fields, "compare_fields": list(org_fields.keys())},
        visual_domain_profile="organic_molecules",
        tools=["assemble_markush_smiles", "resolve_iupac_to_smiles"],
    )
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        schema_yaml_text=schema_yaml_text,
        extra_extraction={
            "extraction": {
                "model": {
                    "provider": "api",
                    "model": "mock-student",
                    "api": {"max_tokens": 8192, "base_url": "http://127.0.0.1:1/v1"},
                }
            }
        },
    )

    # F5: Dataset isolation & default dataset check
    base_settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    assert base_settings.paths.dataset == "benzimidazole_antibiotics"
    isolated_settings = base_settings.apply_dataset(
        "synth_org_markush",
        dataset_root=ds["dataset_root"],
    )
    assert "synth_org_markush" in str(isolated_settings.paths.ingestion_dir)
    assert "synth_org_markush" in str(isolated_settings.paths.extracted_dir)
    assert isolated_settings.paths.pdf_dir == ds["pdf_dir"]

    # F6 (ADR-003): service.py and parse_visuals.py must have zero top-level chemistry imports
    service_imports = _collect_top_level_imports(
        REPO_ROOT / "src" / "ae" / "ingestion" / "service.py"
    )
    parse_visuals_imports = _collect_top_level_imports(
        REPO_ROOT
        / "src"
        / "ae"
        / "ingestion"
        / "parsers"
        / "gemini"
        / "stages"
        / "parse_visuals.py"
    )
    for mod in service_imports + parse_visuals_imports:
        assert "ocsr_oracle" not in mod
        assert "rdkit_validation" not in mod
        assert "domain_tools.chemistry" not in mod

    # 2. Multi-doc PDF creation & GeminiParser + .stage_meta.json fingerprinting (F7)
    for doc_id in ds["doc_ids"]:
        build_synthetic_pdf(
            ds["pdf_dir"] / f"{doc_id}.pdf",
            [
                f"Document {doc_id}\n"
                "Synthesis of derivatives from scaffold [*:1]c1ccccc1 with R1=Me, OMe.\n"
                "Compound 2a is N-phenylacetamide."
            ],
        )

    def _parse_text_handler(*, contents: Any, **_: Any) -> str:
        return (
            "Synthetic organic text.\n\n"
            "<visual id=\"Scheme_1\">Markush scaffold [*:1]c1ccccc1 and substituents</visual>\n\n"
            "Compound 2a (N-phenylacetamide) showed IC50 = 4.2 uM.\n"
        )

    def _classify_handler(**_: Any) -> Manifest:
        return Manifest(
            visuals=[
                ManifestVisual(
                    id="Scheme_1",
                    type="molecular_structure",
                    pages=[1],
                    description="Markush scaffold for 1a-1b",
                )
            ],
            discarded_ids=[],
        )

    fake_gemini = make_fake_gemini_client(
        monkeypatch,
        isolated_settings.ingestion,
        handlers={"parse_text": _parse_text_handler, "classify": _classify_handler},
    )
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.parser.GeminiClient", lambda *a, **kw: fake_gemini
    )

    ing_cfg = isolated_settings.ingestion.model_copy(
        update={"ingestion_dir": isolated_settings.paths.ingestion_dir}
    )
    parser = GeminiParser(ing_cfg)
    parser._client = fake_gemini
    md_doc1 = parser.parse(ds["pdf_dir"] / "doc_01.pdf")
    assert "Scheme_1" in md_doc1
    calls_after_first = len(fake_gemini.recorded_calls)
    assert calls_after_first >= 2

    art_mgr = ArtifactManager("doc_01", base_dir=isolated_settings.paths.ingestion_dir)
    stage1_meta = art_mgr.parse_text_dir / ".stage_meta.json"
    stage2_meta = art_mgr.manifest_dir / ".stage_meta.json"
    assert stage1_meta.exists()
    assert stage2_meta.exists()

    # Second run hits cache (zero new calls); changing stage model invalidates cache (F7)
    parser.parse(ds["pdf_dir"] / "doc_01.pdf")
    assert len(fake_gemini.recorded_calls) == calls_after_first

    bumped_cfg = ing_cfg.model_copy(deep=True)
    bumped_cfg.gemini.stages.parse_text.model.model = "gemini-next-test-model"
    parser_bumped = GeminiParser(bumped_cfg)
    parser_bumped._client = fake_gemini
    parser_bumped.parse(ds["pdf_dir"] / "doc_01.pdf")
    assert len(fake_gemini.recorded_calls) > calls_after_first

    # Parse remaining docs into ingestion_dir
    for doc_id in ("doc_02", "doc_03"):
        parser.parse(ds["pdf_dir"] / f"{doc_id}.pdf")

    # 3. F9: Shared py2opsin wrapper + Markush assembly
    opsin_ctrl = install_fake_py2opsin(
        monkeypatch,
        {"N-phenylacetamide": "CC(=O)Nc1ccccc1", "phenol": "Oc1ccccc1"},
    )
    iupac_res = resolve_iupac_batch(
        items=[
            {"compound_id": "2a", "iupac_name": "N-phenylacetamide"},
            {"compound_id": "3a", "iupac_name": "phenol"},
        ]
    )
    assert len(iupac_res["resolved"]) == 2
    assert iupac_res["resolved"][0]["smiles"] == "CC(=O)Nc1ccccc1"
    assert len(opsin_ctrl.calls) == 1

    smi_1a, err_1a = assemble_markush_single("[*:1]c1ccccc1", {"1": "C[*:1]"})
    assert err_1a is None and smi_1a == "Cc1ccccc1"

    # 4. F26 read-only safety on check_cross_visual_label_consistency + unrequested cached visual
    doc1_art = ArtifactManager("doc_01", base_dir=isolated_settings.paths.ingestion_dir)
    unreq_file = doc1_art.parsed_visuals_dir / "Scheme_2.json"
    unreq_payload = VisualParseRecord(
        visual_id="Scheme_2",
        status="success",
        mode="single",
        rendered_markdown="| Label | SMILES |\n|---|---|\n| Cmpd-1a | c1ccccc1 |",
    )
    unreq_file.write_text(unreq_payload.model_dump_json(indent=2), encoding="utf-8")
    unreq_before = unreq_file.read_text(encoding="utf-8")

    ent_a = ChemicalEntity(label="Cmpd-1a", smiles="Cc1ccccc1")
    ent_b = ChemicalEntity(label="Cmpd-1a", smiles="c1ccccc1")
    flagged = check_cross_visual_label_consistency({"Scheme_1": [ent_a], "Scheme_2": [ent_b]})
    assert flagged == {"Scheme_1", "Scheme_2"}
    assert ent_a.provenance_status == "mismatch_flagged"

    # VisualParsingService leaves unrequested Scheme_2.json intact on disk when only Scheme_1 parsed
    svc = VisualParsingService(
        config=ing_cfg,
        pdf_dir=ds["pdf_dir"],
        ingestion_dir=isolated_settings.paths.ingestion_dir,
    )
    svc._client = make_fake_gemini_client(
        monkeypatch,
        ing_cfg,
        handlers={
            "localize_visuals": PageLocalization(
                page=1,
                boxes=[VisualBox(id="Scheme_1", box_2d=[100, 100, 400, 500], found=True)],
            ),
            "decompose": VisualDecomposition(
                mode="single",
                single_type="molecular_structure",
                elements=[],
            ),
            "parse_molecular_structure": MolecularParseResult(
                entities=[ChemicalEntity(label="Cmpd-1a", smiles="Cc1ccccc1")]
            ),
        },
    )
    svc.parse_visuals("doc_01", ["Scheme_1"])
    assert unreq_file.read_text(encoding="utf-8") == unreq_before

    # 5. F17, F19, F20, F21, F25: ExtractionGraph with FakeChatModel + agent_llm/repair_llm
    schema_cfg = load_schema_from_yaml(ds["schema_path"])
    _, out_model = create_all_models(schema_cfg)

    # F20: Plain IUPAC prose without [*:N] dummies does NOT trigger false Markush applicability
    assert is_markush_applicable("Compound 2a is N-phenylacetamide with IC50 = 4.2 uM.") is False
    assert is_markush_applicable("Scaffold [*:1]c1ccccc1 with R1=Me.") is True

    # Run doc_01 with tool calls + tool dedup + FINISH_REASON_LENGTH fallback to batched extraction
    agent_llm = FakeChatModel(
        model_name="fake-agent-llm",
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc_1",
                        "name": "assemble_markush_smiles",
                        "args": {
                            "scaffold_smiles": "[*:1]c1ccccc1",
                            "items": [
                                {"compound_id": "1a", "substituents": {"1": "C[*:1]"}},
                            ],
                        },
                    }
                ],
                response_metadata={"finish_reason": "STOP"},
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc_2",
                        "name": "assemble_markush_smiles",
                        "args": {
                            "scaffold_smiles": "[*:1]c1ccccc1",
                            "items": [
                                {"compound_id": "1a", "substituents": {"1": "C[*:1]"}},
                                {"compound_id": "1b", "substituents": {"1": "CO[*:1]"}},
                            ],
                        },
                    }
                ],
                response_metadata={"finish_reason": "STOP"},
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc_fin",
                        "name": "finalize_evidence",
                        "args": {"confirm": True},
                    }
                ],
                response_metadata={"finish_reason": "STOP"},
            ),
        ],
    )
    main_llm = FakeChatModel(
        model_name="fake-main-llm",
        structured_responses=[
            # F17: Truncated single-shot triggers automatic fallback to _extract_records_batched
            {
                "finish_reason": "FINISH_REASON_LENGTH",
                "raw_text": '{"records": [{"compound_id": "1a"',
            },
            # Batch 1
            out_model(
                records=[
                    {
                        "compound_id": "1a",
                        "smiles": "Cc1ccccc1",
                        "target_value": "12.34567891",
                        "target_units": "uM",
                    },
                    {
                        "compound_id": "1b",
                        "smiles": "COc1ccccc1",
                        "target_value": "12.34567899",
                        "target_units": "uM",
                    },
                ]
            ),
            # Batch 2 terminator
            out_model(records=[]),
        ],
    )
    repair_llm = FakeChatModel(model_name="fake-repair-llm")

    graph = ExtractionGraph(
        llm=main_llm,
        agent_llm=agent_llm,
        repair_llm=repair_llm,
        output_model=out_model,
        service=svc,
        ingestion_dir=isolated_settings.paths.ingestion_dir,
        max_retries=1,
        retry_delay=0.0,
        enable_record_dedup=True,
        config_path=cfg_dir,
    )
    assert graph.agent_llm is agent_llm
    assert graph.repair_llm is repair_llm

    state = graph.run(
        document_text=(
            "<!-- document_id: doc_01 -->\n"
            "Markush scaffold [*:1]c1ccccc1 yields 1a (12.34567891 uM) and 1b (12.34567899 uM)."
        ),
        doc_id="doc_01",
        system_instruction="Extract organic derivatives.",
    )
    extracted_recs = list(state["extracted_data"].records)
    # F21: .12g float dedup preserves 12.34567891 vs 12.34567899 (differing beyond 6 sig figs)
    assert len(extracted_recs) == 2
    assert len(agent_llm.calls) == 3
    assert len(main_llm.calls) == 3  # 1 truncated single + 2 batched calls (F17)

    # F19: Prefix alignment across agent_node -> structured_output_node (shared SystemMessage)
    assert agent_llm.calls[0]["system_prefix"]
    assert main_llm.calls[0]["system_prefix"] == agent_llm.calls[0]["system_prefix"]

    # F25: UniversalExtractor preserves resolved ingestion_dir and wires agent_llm/repair_llm
    sig = dspy.make_signature(
        {
            "document_text": (str, dspy.InputField()),
            "extracted_data": (out_model, dspy.OutputField()),
        },
        "Extract organic compounds",
        signature_name="OrgSig",
    )
    ext = UniversalExtractor(
        signature_class=sig,
        chat_model=main_llm,
        ingestion_dir=isolated_settings.paths.ingestion_dir,
        config_path=cfg_dir,
    )
    g_from_ext = ext._get_or_create_graph()
    assert g_from_ext.ingestion_dir == isolated_settings.paths.ingestion_dir

    # 6. Persist extracted records and evaluate via RecordMatcher (F26)
    isolated_settings.paths.extracted_dir.mkdir(parents=True, exist_ok=True)
    (isolated_settings.paths.extracted_dir / "doc_01.json").write_text(
        json.dumps(
            {"extraction": {"records": [r.model_dump() for r in extracted_recs]}},
            indent=2,
        ),
        encoding="utf-8",
    )
    for did in ("doc_02", "doc_03"):
        (isolated_settings.paths.extracted_dir / f"{did}.json").write_text(
            json.dumps({"extraction": {"records": rows_by_doc[did]}}, indent=2),
            encoding="utf-8",
        )

    matcher = RecordMatcher(
        fields_to_compare=list(org_fields.keys()),
        float_tolerance=0.05,
        enable_semantic_judge=False,
        field_validators={"smiles": [FieldValidatorSpec(name="smiles")]},
    )
    gt_objs = [SimpleNamespace(**r) for r in rows_by_doc["doc_01"]]
    rep = matcher.evaluate_pairs(extracted_recs, gt_objs, task_name="synth_org_markush")
    assert rep["f1"] == pytest.approx(1.0)


# ===========================================================================
# Scenario 2: Coordination & Chelate Metal Complexes Pipeline
# Features: F5, F6, F10, F11, F12, F13, F14, F16, F26
# ===========================================================================


@pytest.mark.e2e
def test_scenario2_coordination_and_chelate_metal_complexes_pipeline(
    tmp_path: Path,
) -> None:
    """Scenario 2: Metal complexes, hydrates, decimal commas, unit_pairs & dedup_key_fields."""
    pytest.importorskip("rdkit")

    # 1. Domain-neutral coordination schema with F6, F11, F13, F14, F15
    coord_fields = {
        "record_id": {"type": "str", "required": True},
        "metal_center": {"type": "str", "required": True},
        "smiles": {
            "type": "str",
            "required": True,
            "validators": [
                {
                    "name": "smiles",
                    "params": {"allow_coordination_complexes": True},
                    "on_error": "retry",
                }
            ],
        },
        "stability_value": {
            "type": "str",
            "required": False,
            "decimal_separator": ",",
            "thousands_sep": False,
            "validators": [{"name": "numeric_quantity", "on_error": "warn"}],
        },
        "stability_unit": {
            "type": "str",
            "required": False,
            "validators": [{"name": "unit", "on_error": "warn"}],
        },
        "ligands": {"type": "list[str]", "required": False},
        "conditions": {"type": "dict[str, float]", "required": False},
    }
    rows_by_doc = {
        "doc_01": [
            {
                "record_id": "M1",
                "metal_center": "Cu(II)",
                "smiles": "[Cu+2].[O-]C(=O)CN",
                "stability_value": "19,1",
                "stability_unit": "lgK",
                "ligands": json.dumps(["glycinate", "aqua"]),
                "conditions": json.dumps({"T_K": 298.15, "ionic_strength": 0.1}),
            }
        ],
        "doc_02": [
            {
                "record_id": "M2",
                "metal_center": "Pt(II)",
                "smiles": "N->[Pt](<-N)(Cl)Cl",
                "stability_value": "85,5",
                "stability_unit": "%",
                "ligands": json.dumps(["ammine", "chlorido"]),
                "conditions": json.dumps({"T_K": 310.0, "ionic_strength": 0.15}),
            }
        ],
        "doc_03": [
            {
                "record_id": "M3",
                "metal_center": "Fe(II)",
                "smiles": "[Fe+2].[O-]C=O.[O-]C=O",
                "stability_value": "1,2 × 10^4",
                "stability_unit": "CFU/mL",
                "ligands": json.dumps(["formate"]),
                "conditions": json.dumps({"T_K": 298.15, "ionic_strength": 0.1}),
            }
        ],
    }

    coord_schema_spec = {
        "fields": coord_fields,
        "compare_fields": list(coord_fields.keys()),
        "unit_pairs": [["stability_value", "stability_unit"]],
        "dedup_key_fields": ["record_id", "metal_center"],
    }
    ds = build_synthetic_dataset(
        tmp_path,
        dataset_name="synth_coord_complexes",
        num_docs=3,
        fields=coord_schema_spec,
        rows_by_doc=rows_by_doc,
        include_pdfs=True,
        include_ingested_md=True,
        include_extracted_json=False,
        visual_domain_profile="coordination_complexes",
    )
    schema_yaml_text = render_schema_yaml(
        "synth_coord_complexes",
        coord_schema_spec,
        visual_domain_profile="coordination_complexes",
    )
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        schema_yaml_text=schema_yaml_text,
        extra_ingestion={
            "ingestion": {
                "stages": {
                    "parse_visuals": {
                        "molecule": {
                            "validation": {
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

    # F5 + F10: Settings isolation & configurable ChEMBL validation checks
    settings = Settings.load(config_path=cfg_dir, load_env_file=False).apply_dataset(
        "synth_coord_complexes",
        dataset_root=ds["dataset_root"],
    )
    mol_val_cfg = settings.ingestion.stages.parse_visuals.molecule.validation
    assert mol_val_cfg.enable_chembl_checks is False
    assert mol_val_cfg.chembl_severity_threshold == 8
    assert mol_val_cfg.chembl_exempt_macrocycles is True
    assert mol_val_cfg.chembl_exempt_carbenes is True

    # F6 + F14: SchemaConfig round-trip preserves coordination profile, unit_pairs, dedup_key_fields
    loaded_schema = load_schema_from_yaml(ds["schema_path"])
    assert loaded_schema.get_visual_domain_profile().allow_coordination_complexes is True
    assert loaded_schema.unit_pairs == [("stability_value", "stability_unit")]
    assert loaded_schema.dedup_key_fields == ["record_id", "metal_center"]
    saved_copy = tmp_path / "roundtrip_coord_schema.yaml"
    save_schema_to_yaml(loaded_schema, saved_copy)
    reloaded = load_schema_from_yaml(saved_copy)
    assert reloaded.unit_pairs == loaded_schema.unit_pairs
    assert reloaded.dedup_key_fields == loaded_schema.dedup_key_fields

    # F11: Coordination complex SMILES, InChI, InChIKey, and same_connectivity fallback
    from rdkit import Chem

    for smi in ("[Cu+2].[O-]C(=O)CN", "N->[Pt](<-N)(Cl)Cl", "[Fe+2].[O-]C=O.[O-]C=O"):
        res = validate_smiles(smi, allow_coordination_complexes=True)
        assert res.valid is True, f"Expected valid coordination SMILES {smi}, got {res.error}"

    match_cis, _ = compare_smiles_values(
        "N->[Pt](<-N)(Cl)Cl",
        "Cl[Pt](Cl)(<-N)<-N",
        allow_coordination_complexes=True,
    )
    assert match_cis is True

    assert validate_inchi("InChI=1S/CH4/h1H4").valid is True
    assert validate_inchikey("VNWKTOKETHGBQD-UHFFFAOYSA-N").valid is True
    assert validate_inchikey("INVALID-KEY").valid is False

    pt_a = Chem.MolFromSmiles("N->[Pt](<-N)(Cl)Cl", sanitize=False)
    pt_b = Chem.MolFromSmiles("Cl[Pt](Cl)(<-N)<-N", sanitize=False)
    assert pt_a is not None and pt_b is not None
    assert same_connectivity(pt_a, pt_b) is True

    # F12: formulas_compatible with hydrates, salts, adducts, and metal centers
    assert formulas_compatible("C10H14CuN2O8", "C10H14CuN2O8·2H2O") is True
    assert formulas_compatible("C6H12N2O4Fe", "C6H12N2O4FeNa", context="ESI-MS [M+Na]+") is True
    assert formulas_compatible("C4H8CuN2O4", "C4H8CuN2O4·HCl") is True
    assert formulas_compatible("C4H8CuN2O4", "C4H8ZnN2O4") is False

    # F13: European decimal comma ("19,1") & extended units (lgK, %, × 10^n, CFU/mL)
    parsed_eu, err_eu = parse_numeric_quantity("19,1", thousands_sep=False)
    assert err_eu is None and parsed_eu is not None and parsed_eu.value == pytest.approx(19.1)
    assert validate_numeric_quantity("19,1", thousands_sep=False).valid is True
    eq_eu, _ = compare_numeric_quantity_values("19,1", "19.1", thousands_sep=False)
    assert eq_eu is True
    assert validate_numeric_quantity("1,2 × 10^4", thousands_sep=False).valid is True

    # F14 + F16 + F26: ExtractionGraph dedup_key_fields + RecordMatcher order-independent list/dict
    _, out_model = create_all_models(loaded_schema)
    rec_model, _ = create_all_models(loaded_schema)
    converter = create_row_converter(loaded_schema, rec_model)
    gt_df = pd.read_csv(ds["gt_path"], dtype=str)
    gt_records = [converter(row) for _, row in gt_df.iterrows()]
    assert all(r is not None for r in gt_records)

    # Simulate ExtractionGraph dedup with dedup_key_fields=["record_id", "metal_center"]
    dup_llm = FakeChatModel(
        structured_responses=[
            out_model(
                records=[
                    {
                        "record_id": "M1",
                        "metal_center": "Cu(II)",
                        "smiles": "[Cu+2].[O-]C(=O)CN",
                        "stability_value": "19,1",
                        "stability_unit": "lgK",
                        "ligands": ["aqua", "glycinate"],
                        "conditions": {"ionic_strength": 0.1, "T_K": 298.15},
                    },
                    {
                        "record_id": "M1",
                        "metal_center": "Cu(II)",
                        "smiles": "[Cu+2].[O-]C(=O)CN",
                        "stability_value": "19.10",
                        "stability_unit": "lgK",
                        "ligands": ["glycinate", "aqua"],
                        "conditions": {"T_K": 298.15, "ionic_strength": 0.1005},
                    },
                ]
            )
        ]
    )
    graph = ExtractionGraph(
        llm=dup_llm,
        output_model=out_model,
        ingestion_dir=settings.paths.ingestion_dir,
        max_tool_iterations=0,
        enable_record_dedup=True,
    )
    ext_state = graph.run(
        "<!-- document_id: doc_01 -->\nCu(II) glycinate lgK = 19,1",
        doc_id="doc_01",
    )
    deduped = list(ext_state["extracted_data"].records)
    assert len(deduped) == 1

    # Write predictions for all 3 docs and evaluate via RecordMatcher / evaluate_extractions
    settings.paths.extracted_dir.mkdir(parents=True, exist_ok=True)
    for doc_id in ds["doc_ids"]:
        doc_preds = []
        for r in rows_by_doc[doc_id]:
            doc_preds.append(
                {
                    "record_id": r["record_id"],
                    "metal_center": r["metal_center"],
                    "smiles": r["smiles"],
                    "stability_value": r["stability_value"].replace(",", "."),
                    "stability_unit": r["stability_unit"],
                    "ligands": list(reversed(json.loads(r["ligands"]))),
                    "conditions": {
                        k: v + 0.001 for k, v in json.loads(r["conditions"]).items()
                    },
                }
            )
        (settings.paths.extracted_dir / f"{doc_id}.json").write_text(
            json.dumps({"extraction": {"records": doc_preds}}, indent=2),
            encoding="utf-8",
        )

    eval_report = evaluate_extractions(
        extracted_dir=settings.paths.extracted_dir,
        schema_path=ds["schema_path"],
        splits_file=ds["splits_path"],
        gt_variants={"raw": ds["gt_path"]},
        split="train",
        enable_semantic_judge=False,
        settings=settings,
    )
    assert eval_report["variants"]["raw"]["overall"]["strict_micro_f1"] == pytest.approx(1.0)


# ===========================================================================
# Scenario 3: Wide 64-Column Nanomaterials & Microscopy Pipeline
# Features: F5, F6, F8, F13, F15, F16, F17, F19, F23, F24, F26
# ===========================================================================


@pytest.mark.e2e
def test_scenario3_wide_64_col_nanomaterials_and_microscopy_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 3: 64-col schema, microscopy retention, SemOpt batch=10 & 64-col eval."""
    # 1. Build 64-col nanomaterials schema with list/dict/SubRecord & decimal comma (F5-F15)
    wide_spec = make_wide_schema_fields(64, include_complex=True)
    assert len(wide_spec["fields"]) == 64

    ds = build_synthetic_dataset(
        tmp_path,
        dataset_name="synth_nanomat_64",
        num_docs=4,
        fields=wide_spec,
        include_pdfs=True,
        include_ingested_md=True,
        visual_domain_profile="nanomaterials",
    )
    schema_yaml_text = render_schema_yaml(
        "synth_nanomat_64",
        wide_spec,
        visual_domain_profile="nanomaterials",
    )
    baseline_sections = [
        "You are an information extraction assistant.",
        "RECORD SELECTION\n\nInclude ONLY records satisfying:\n- Extract all nanomaterial entries.",
    ] + [
        f"{fname.upper()}\n\nInclude:\n- Extract {fname}."
        for fname in wide_spec["compare_fields"]
    ]
    baseline_text = "\n\n---\n\n".join(baseline_sections)

    cfg_dir = build_isolated_config_dir(
        tmp_path,
        schema_yaml_text=schema_yaml_text,
        baseline_instruction_text=baseline_text,
        extra_semopt={
            "semantic_optimization": {
                "execution": {"column_batch_size": 10},
                "tier_4a_model": {
                    "provider": "api",
                    "model": "mock-tier-4a",
                    "api": {"max_tokens": 8192, "base_url": "http://127.0.0.1:1/v1"},
                },
            }
        },
    )

    settings = Settings.load(config_path=cfg_dir, load_env_file=False).apply_dataset(
        "synth_nanomat_64",
        dataset_root=ds["dataset_root"],
    )
    assert settings.semantic_optimization.execution.column_batch_size == 10

    loaded_schema = load_schema_from_yaml(ds["schema_path"])
    prof = loaded_schema.get_visual_domain_profile()
    assert prof is not None and prof.keep_microscopy is True
    rec_model, out_model = create_all_models(loaded_schema)

    # F8: microscopy visual kept in Manifest when keep_microscopy=True (not in Discard prompt)
    micro_visual = ManifestVisual(
        id="Fig_TEM_1",
        type="mixed",
        pages=[1],
        description="TEM microscopy micrograph showing 12 nm nanoparticles",
    )
    nano_ing_cfg = settings.ingestion.model_copy(
        update={"ingestion_dir": settings.paths.ingestion_dir}
    )
    nano_gemini = make_fake_gemini_client(
        monkeypatch,
        nano_ing_cfg,
        handlers={
            "classify": Manifest(visuals=[micro_visual], discarded_ids=[]),
        },
    )
    nano_art = ArtifactManager("doc_01_micro", base_dir=settings.paths.ingestion_dir)
    manifest_out = run_manifest_visuals(
        nano_gemini,
        [PlaceholderItem(id="Fig_TEM_1", caption="TEM microscopy micrograph", page=1)],
        nano_art,
        nano_ing_cfg,
        total_pages=1,
    )
    assert [v.id for v in manifest_out.visuals] == ["Fig_TEM_1"]
    assert "Fig_TEM_1" not in manifest_out.discarded_ids
    classify_sys = str(nano_gemini.recorded_calls[0]["system_instruction"] or "")
    discard_lines = [
        ln.lower() for ln in classify_sys.splitlines() if "discard" in ln.lower()
    ]
    assert discard_lines and not any("microscopy" in ln for ln in discard_lines)

    # 2. F23: Run SemOpt 1A/1B/consolidation/residual/generalization with 64 cols (batch=10)
    teacher_lm = make_fake_lm("mock-teacher-4b")
    tier_4a_lm = make_fake_lm("mock-tier-4a")
    re_client = make_fake_re_client(
        records_by_doc={
            did: [{"record_id": f"R{idx:02d}", "entity_label": f"NP_{idx:02d}"}]
            for idx, did in enumerate(ds["doc_ids"], 1)
        }
    )
    ctx = _make_run_context(
        task_name="synth_nanomat_64",
        doc_ids=ds["splits"]["train"],
        gt_path=ds["gt_path"],
        ingestion_dir=settings.paths.ingestion_dir,
        baseline_prompt_path=ds["baseline_path"],
        schema_path=ds["schema_path"],
        re_client=re_client,
        teacher_lm=teacher_lm,
        artifacts_dir=settings.paths.generated_prompt_file.parent,
        interactive=False,
        harmonize_prompt=True,
        infer_schema_constraints=False,
        generated_prompt_path=settings.paths.generated_prompt_file,
        generated_schema_path=settings.paths.generated_schema_file,
        config_path=cfg_dir,
        tier_4a_lm=tier_4a_lm,
        column_batch_size=10,
    )
    router = make_dspy_predict_router(_build_dspy_routes_for_fields())
    monkeypatch.setattr(dspy, "Predict", router)

    with dspy.context(lm=teacher_lm):
        run_positive_analysis(ctx)
        run_negative_analysis(ctx)
        run_consolidation(ctx)
        run_residual_analysis(ctx, doc_ids=ds["splits"]["train"])
        run_generalization(ctx)

    # Expect ceil(64 / 10) = 7 batches per doc (2 train docs => 14 PositiveColumnAnalysis calls)
    assert len(router.calls_by_signature["PositiveColumnAnalysis"]) == 14
    assert len(router.calls_by_signature["NegativeColumnAnalysis"]) == 14

    # tier_4a_lm active in 1A/1B/residual, NOT active in consolidation
    assert all(lm is tier_4a_lm for lm in router.lms_by_signature["PositiveColumnAnalysis"])
    assert all(lm is tier_4a_lm for lm in router.lms_by_signature["NegativeColumnAnalysis"])
    assert all(lm is teacher_lm for lm in router.lms_by_signature["ColumnConsolidation"])
    assert all(lm is teacher_lm for lm in router.lms_by_signature["RowConsolidation"])

    final_prompt = ctx.generated_prompt_path.read_text(encoding="utf-8")
    sections = dict(parse_prompt_sections(final_prompt))
    assert "RECORD SELECTION" in sections
    assert "ATTR_64" not in sections  # only 64 fields total (up to attr_55)
    assert "SUB_MEASUREMENTS" in sections

    # 3. F17 + F19: ExtractionGraph on 64-col output_model with prefix-cache alignment & fallback
    sample_pred = {f: None for f in wide_spec["compare_fields"]}
    sample_pred.update(
        {
            "record_id": "R01",
            "entity_label": "Fe3O4-NP",
            "metric_a_value": "19.1",
            "metric_a_unit": "nm",
            "tags": ["cubic", "tem"],
            "conditions": {"P": 1.005, "T": 25.0},
            "sub_measurements": [{"channel": "TEM", "reading": 12.4}],
        }
    )
    ext_llm = FakeChatModel(
        model_name="fake-64col-llm",
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "tc_done",
                        "name": "finalize_evidence",
                        "args": {"confirm": True},
                    }
                ],
                response_metadata={"finish_reason": "STOP"},
            )
        ],
        structured_responses=[
            {"finish_reason": "FINISH_REASON_LENGTH", "raw_text": '{"records":[{"record_id":"R01"'},
            out_model(records=[rec_model.model_validate(sample_pred)]),
            out_model(records=[]),
        ],
    )
    ext_graph = ExtractionGraph(
        llm=ext_llm,
        output_model=out_model,
        ingestion_dir=settings.paths.ingestion_dir,
        max_retries=1,
        retry_delay=0.0,
    )
    (settings.paths.ingestion_dir / "doc_01" / "doc_01.md").write_text(
        (
            "<!-- document_id: doc_01 -->\n"
            '<visual id="Fig_TEM_1" type="mixed">\n> TEM micrograph\n</visual>\n'
            "Fe3O4-NP diameter 19,1 nm via TEM."
        ),
        encoding="utf-8",
    )
    ext_state = ext_graph.run(
        "<!-- document_id: doc_01 -->\nFe3O4-NP diameter 19,1 nm via TEM.",
        doc_id="doc_01",
        system_instruction=final_prompt,
    )
    assert len(ext_state["extracted_data"].records) == 1
    # Prefix alignment: structured call shares leading system_prefix with agent call
    agent_calls = [c for c in ext_llm.calls if c["mode"] == "agent"]
    struct_calls = [c for c in ext_llm.calls if c["mode"] == "structured"]
    assert agent_calls and len(struct_calls) == 3
    assert struct_calls[0]["system_prefix"] == agent_calls[0]["system_prefix"]

    # 4. F16 + F24 + F26: 64-col frozen evaluation with StubJudgeLLM & coverage-normalized weights
    settings.paths.extracted_dir.mkdir(parents=True, exist_ok=True)
    gt_df = pd.read_csv(ds["gt_path"], dtype=str)
    converter = create_row_converter(loaded_schema, rec_model)

    # Create predictions for all 4 docs matching GT (reordered list/dict & test label variant)
    for did in ds["doc_ids"]:
        doc_gt_rows = gt_df[gt_df["pdf"] == f"{did}.pdf"]
        preds_for_doc: List[Dict[str, Any]] = []
        for _, row in doc_gt_rows.iterrows():
            rec_obj = converter(row)
            assert rec_obj is not None
            d = rec_obj.model_dump()
            if d.get("tags"):
                d["tags"] = list(reversed(d["tags"]))
            if did == ds["splits"]["test"][0]:
                # Trigger semantic judge ONLY on entity_label while keeping other 63 fields matching
                d["entity_label"] = f"{d['entity_label']} nanoparticle"
            preds_for_doc.append(d)
        (settings.paths.extracted_dir / f"{did}.json").write_text(
            json.dumps({"extraction": {"records": preds_for_doc}}, indent=2),
            encoding="utf-8",
        )

    judge = StubJudgeLLM(enable_cache=False, default_match="YES")
    eval_rep = evaluate_extractions(
        extracted_dir=settings.paths.extracted_dir,
        schema_path=ds["schema_path"],
        splits_file=ds["splits_path"],
        gt_variants={"raw": ds["gt_path"]},
        split="test",
        student_llm=judge,
        enable_semantic_judge=True,
        require_cache_disabled=True,
        settings=settings,
    )
    assert eval_rep["variants"]["raw"]["overall"]["semantic_micro_f1"] == pytest.approx(1.0)
    assert len(judge.calls) == 1
    judge_prompt = judge.calls[0]["user_prompt"]
    # F24: Compact disputed/related JSON without 64-column null==null dump or indent=2
    assert "entity_label" in judge_prompt
    assert "attr_50" not in judge_prompt
    assert '\n  "' not in judge_prompt

    # F24: Coverage-normalized Hungarian weights prevent rare column from outweighing dense IDs
    matcher = RecordMatcher(
        fields_to_compare=wide_spec["compare_fields"],
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    dense_and_rare_gts = [
        SimpleNamespace(
            **{
                **{f: None for f in wide_spec["compare_fields"]},
                "record_id": f"R{i:02d}",
                "attr_55": ("rare_A" if i == 0 else ("rare_B" if i == 1 else None)),
            }
        )
        for i in range(40)
    ]
    weights, _ = matcher._compute_discriminative_field_weights(dense_and_rare_gts)
    assert weights["record_id"] == pytest.approx(1.0)
    assert weights["attr_55"] == pytest.approx(2.0 / 40.0)


# ===========================================================================
# Scenario 4: Dense Multi-Component 210+ Record Extraction Pipeline
# Features: F5, F14, F17, F18, F21, F22, F24, F26
# ===========================================================================


@pytest.mark.e2e
def test_scenario4_dense_multicomponent_210_record_extraction_pipeline(
    tmp_path: Path,
) -> None:
    """Scenario 4: 210 records across >20 continuation batches, cursor prompt, repair & eval."""
    # 1. Multi-component schema & 210-record synthetic dataset (F5, F14)
    dense_fields = {
        "compound_id": {"type": "str", "required": True},
        "component_role": {"type": "str", "required": True},
        "smiles": {
            "type": "str",
            "required": True,
            "validators": [{"name": "not_empty", "on_error": "retry"}],
        },
        "activity_value": {"type": "str", "required": True},
        "activity_unit": {"type": "str", "required": True},
    }
    total_records = 210
    roles = ("ligand", "metal_salt", "co_ligand")
    doc1_rows: List[Dict[str, Any]] = []
    for idx in range(total_records):
        cid = f"CMPD_{(idx // 3) + 1:03d}"
        role = roles[idx % 3]
        # Distinct values differing beyond 6 sig figs to also exercise .12g precision (F21)
        val = f"{1.2345670 + (idx % 7) * 1e-7:.7f}"
        doc1_rows.append(
            {
                "compound_id": cid,
                "component_role": role,
                "smiles": "c1ccccc1" if role != "metal_salt" else "[Cu+2]",
                "activity_value": val,
                "activity_unit": "uM",
            }
        )

    doc2_rows = [
        {
            "compound_id": "VAL_001",
            "component_role": "ligand",
            "smiles": "CCO",
            "activity_value": "5.0",
            "activity_unit": "uM",
        }
    ]
    dense_schema_spec = {
        "fields": dense_fields,
        "compare_fields": list(dense_fields.keys()),
        "unit_pairs": [["activity_value", "activity_unit"]],
        "dedup_key_fields": ["compound_id", "component_role"],
    }
    ds = build_synthetic_dataset(
        tmp_path,
        dataset_name="synth_dense_210",
        num_docs=2,
        fields=dense_schema_spec,
        rows_by_doc={"doc_01": doc1_rows, "doc_02": doc2_rows},
        splits={"train": ["doc_01"], "val": ["doc_02"], "test": ["doc_02"]},
        include_pdfs=True,
        include_ingested_md=True,
    )
    schema_yaml_text = render_schema_yaml(
        "synth_dense_210",
        dense_schema_spec,
    )
    cfg_dir = build_isolated_config_dir(tmp_path, schema_yaml_text=schema_yaml_text)
    settings = Settings.load(config_path=cfg_dir, load_env_file=False).apply_dataset(
        "synth_dense_210",
        dataset_root=ds["dataset_root"],
    )
    schema_cfg = load_schema_from_yaml(ds["schema_path"])
    _, out_model = create_all_models(schema_cfg)

    # 2. F17 + F18 + F21 + F22: >20 continuation batches, compact cursor, tool dedup, field repair
    batch_size = 10
    chunks = [doc1_rows[i : i + batch_size] for i in range(0, total_records, batch_size)]
    assert len(chunks) == 21  # 21 data batches + 1 empty terminator = 22 structured calls (>20)

    # Inject a repairable invalid record in batch 1 (empty smiles) + repair response (F22)
    batch1_corrupted = [dict(r) for r in chunks[0]]
    batch1_corrupted[2]["smiles"] = ""

    structured_script: List[Any] = [
        # Initial single-shot hits FINISH_REASON_LENGTH -> auto-switch to _extract_records_batched
        {
            "finish_reason": "FINISH_REASON_LENGTH",
            "raw_text": '{"records": [{"compound_id": "CMPD_001"',
        },
        # Batch 1 with one invalid record triggering _attempt_local_record_repair
        out_model(records=batch1_corrupted),
        # Repair LLM response fixes index 2
        {"repairs": [{"index": 2, "record": chunks[0][2]}]},
    ]
    for ch in chunks[1:]:
        structured_script.append(out_model(records=ch))
    structured_script.append(out_model(records=[]))

    # F21: Tool outputs with same compound_id ("CMPD_001") across different component_role values
    agent_responses = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "tc_role_1",
                    "name": "finalize_evidence",
                    "args": {"confirm": True},
                }
            ],
            response_metadata={"finish_reason": "STOP"},
        )
    ]

    dense_llm = FakeChatModel(
        model_name="fake-dense-llm",
        responses=agent_responses,
        structured_responses=structured_script,
    )
    graph = ExtractionGraph(
        llm=dense_llm,
        output_model=out_model,
        ingestion_dir=settings.paths.ingestion_dir,
        structured_output_batch_size=batch_size,
        max_structured_output_batches=30,
        max_retries=1,
        retry_delay=0.0,
        enable_sanity_checks=True,
        enable_field_validators=True,
        enable_record_dedup=True,
    )

    # Verify F21 tool-result last-write-wins keyed by (tool, compound_id, component_role)
    formatted_tools = graph._format_tool_results_section(
        {
            "tool_results": [
                {
                    "tool": "resolve_iupac_to_smiles",
                    "output": json.dumps(
                        {
                            "resolved": [
                                {
                                    "compound_id": "CMPD_001",
                                    "component_role": "ligand",
                                    "smiles": "C",
                                },
                                {
                                    "compound_id": "CMPD_001",
                                    "component_role": "metal_salt",
                                    "smiles": "[Cu+2]",
                                },
                            ]
                        }
                    ),
                },
                {
                    "tool": "resolve_iupac_to_smiles",
                    "output": json.dumps(
                        {
                            "resolved": [
                                {
                                    "compound_id": "CMPD_001",
                                    "component_role": "ligand",
                                    "smiles": "c1ccccc1",
                                }
                            ]
                        }
                    ),
                },
            ]
        }
    )
    assert "c1ccccc1" in formatted_tools
    assert "[Cu+2]" in formatted_tools  # metal_salt role NOT overwritten by ligand update

    # Verify F22 sanity + repair path directly as well as inside batched extraction
    partial_bad = out_model(records=batch1_corrupted)
    with pytest.raises(Exception):
        validate_structured_output_sanity(
            partial_bad,
            output_model=out_model,
            config=SanityCheckConfig(enabled=True, check_field_validators=True),
        )

    state = graph.run(
        document_text=(
            "<!-- document_id: doc_01 -->\n"
            "Dense multi-component screening dataset (210 entries)."
        ),
        doc_id="doc_01",
        system_instruction="Extract all compound-role pairs.",
    )
    extracted_recs = list(state["extracted_data"].records)
    assert len(extracted_recs) == 210

    # F18: Verify >20 continuation batches ran (no ceiling at 10) & bounded prompt size
    batch_calls = [
        c for c in dense_llm.calls
        if c["mode"] == "structured" and c["schema_name"] == out_model.__name__
    ]
    assert len(batch_calls) >= 22
    last_batch_cursor = str(batch_calls[-1]["human_messages"][-1])
    # Compact cursor/key index must NOT dump full 210 JSON objects (~15-25 KB+) into prompt
    assert len(last_batch_cursor) < 8000

    # 3. F24 + F26: 210-record RecordMatcher evaluation
    matcher = RecordMatcher(
        fields_to_compare=list(dense_fields.keys()),
        float_tolerance=0.05,
        enable_semantic_judge=False,
    )
    gt_objs = [SimpleNamespace(**r) for r in doc1_rows]
    report = matcher.evaluate_pairs(extracted_recs, gt_objs, task_name="synth_dense_210")
    assert report["f1"] == pytest.approx(1.0)
    assert report["strict_f1"] == pytest.approx(1.0)
    assert report["counts"]["gts"] == 210
    assert report["counts"]["preds"] == 210


# ===========================================================================
# Scenario 5: Full Semantic Opt + HITL + Early-Stop + Frozen Eval + R8 Guard
# Features: F1, F2, F3, F4, F5, F23, F24, F25, F26
# ===========================================================================


@pytest.mark.e2e
def test_scenario5_full_semopt_hitl_early_stop_frozen_eval_and_r8_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario 5: 6 train + 2 val + 2 test SemOpt -> HITL -> Early-stop -> Eval -> R8."""
    # R8 Guard: record protected backup digest before test
    assert PROTECTED_AGENT_PATH.exists(), f"Missing protected agent backup: {PROTECTED_AGENT_PATH}"
    assert compute_file_sha256(PROTECTED_AGENT_PATH) == PROTECTED_AGENT_SHA256

    # 1. 10-doc dataset: 6 train + 2 val + 2 test (F5)
    fields = {
        "record_id": {"type": "str", "required": False},
        "entity_label": {"type": "str", "required": False},
        "value": {"type": "str", "required": False},
        "unit": {"type": "str", "required": False},
    }
    doc_ids = [f"doc_{i:02d}" for i in range(1, 11)]
    splits = {
        "train": doc_ids[:6],
        "val": doc_ids[6:8],
        "test": doc_ids[8:10],
    }
    rows_by_doc = {
        did: [
            {
                "record_id": f"R{idx:02d}",
                "entity_label": f"Entity_{idx:02d}",
                "value": f"{idx * 10}.0",
                "unit": "mg/L",
            }
        ]
        for idx, did in enumerate(doc_ids, 1)
    }
    ds = build_synthetic_dataset(
        tmp_path,
        dataset_name="synth_full_e2e",
        num_docs=10,
        fields=fields,
        rows_by_doc=rows_by_doc,
        splits=splits,
        include_pdfs=True,
        include_ingested_md=True,
        include_extracted_json=True,
    )
    baseline_prompt = (
        "You are an extraction assistant.\n\n---\n\n"
        "RECORD SELECTION\n\nInclude ONLY records satisfying:\n"
        "- Extract all target entities.\n\n---\n\n"
        "RECORD_ID\n\nInclude:\n- Extract record_id.\n\n---\n\n"
        "ENTITY_LABEL\n\nInclude:\n- Extract entity_label.\n\n---\n\n"
        "VALUE\n\nInclude:\n- Extract value.\n\n---\n\n"
        "UNIT\n\nInclude:\n- Extract unit.\n"
    )
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        schema_yaml_text=render_schema_yaml(
            "synth_full_e2e",
            {"fields": fields, "compare_fields": list(fields.keys())},
        ),
        baseline_instruction_text=baseline_prompt,
        extra_semopt={
            "semantic_optimization": {
                "execution": {
                    "f1_threshold": 0.95,
                    "min_train_docs": 6,
                    "strict_f1_threshold": 0.90,
                    "initial_docs": 2,
                    "step_size": 2,
                }
            }
        },
    )
    settings = Settings.load(config_path=cfg_dir, load_env_file=False).apply_dataset(
        "synth_full_e2e",
        dataset_root=ds["dataset_root"],
    )

    # Snapshot frozen test rows before optimization/sync
    raw_gt_df = pd.read_csv(ds["gt_path"], dtype=str)
    test_pdfs = {f"{d}.pdf" for d in splits["test"]}
    frozen_test_before = raw_gt_df[raw_gt_df["pdf"].isin(test_pdfs)].reset_index(drop=True)

    # 2. F1 + F2 + F4 + F25: HITL conflict resolution (PATCH_GT_CELL + clean KEEP_BASELINE)
    artifacts_dir = settings.paths.generated_prompt_file.parent
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    corr_gt_path = artifacts_dir / "ground_truth_corrected.csv"
    gt_editor = GTEditor(source_gt_path=ds["gt_path"], corrected_gt_path=corr_gt_path)
    rulings_store = RulingsStore(storage_path=artifacts_dir / "expert_rulings.json")
    resolver = InteractiveConflictResolver(
        gt_editor=gt_editor,
        rulings_store=rulings_store,
        interactive=False,
    )

    c_keep = REConflict(
        conflict_id="c_keep_01",
        scope="column:value",
        conflict_type="BASELINE_POLICY_CONFLICT",
        document_id="doc_01",
        row_id="row_1",
        raw_text_quote="10.0 mg/L",
        gt_value="10.0",
        conflicting_value_or_rule="10.0",
        explanation="In doc_01 row_1 Table 1, GT says 10.0 mg/L vs baseline.",
        options=[
            ResolutionOption(
                action_type="KEEP_BASELINE",
                label="Keep baseline",
                proposed_rule_or_value="",
            )
        ],
    )
    c_patch = REConflict(
        conflict_id="c_patch_01",
        scope="column:unit",
        conflict_type="SUSPECTED_GT_ERROR",
        document_id="doc_02",
        row_id="row_1",
        raw_text_quote="ug/mL",
        gt_value="mg/L",
        conflicting_value_or_rule="mg/L",
        explanation="GT unit typo fixed.",
        options=[
            ResolutionOption(
                action_type="PATCH_GT_CELL",
                label="Patch GT",
                proposed_rule_or_value="mg/L",
            )
        ],
    )
    r_keep, _ = resolver.resolve(c_keep)
    r_patch, _ = resolver.resolve(c_patch)
    assert r_keep.action_type == "KEEP_BASELINE"
    assert "10.0" not in r_keep.decision_text
    assert "doc_01" not in r_keep.decision_text
    assert r_patch.action_type == "PATCH_GT_CELL"

    formatted_rulings = rulings_store.format_rulings_for_prompt("all", only_policy_rules=True)
    assert "PATCH_GT_CELL" not in formatted_rulings
    assert "->" not in formatted_rulings
    assert "BASELINE_POLICY_CONFLICT" not in formatted_rulings

    # 3. F2 + F3 + F4 + F23 + F26: 3-iteration SemOpt graph across 6 train docs (initial=2, step=2)
    teacher_lm = make_fake_lm("mock-teacher-4b")
    tier_4a_lm = make_fake_lm("mock-tier-4a")
    re_client = make_fake_re_client(records_by_doc=rows_by_doc)

    audited_drafts: List[str] = []
    router = make_dspy_predict_router(
        _build_dspy_routes_for_fields(on_audit_capture=audited_drafts)
    )
    monkeypatch.setattr(dspy, "Predict", router)

    ctx = _make_run_context(
        task_name="synth_full_e2e",
        doc_ids=splits["train"],
        gt_path=ds["gt_path"],
        ingestion_dir=settings.paths.ingestion_dir,
        baseline_prompt_path=ds["baseline_path"],
        schema_path=ds["schema_path"],
        re_client=re_client,
        teacher_lm=teacher_lm,
        artifacts_dir=artifacts_dir,
        resume=True,
        interactive=False,
        harmonize_prompt=True,
        infer_schema_constraints=False,
        generated_prompt_path=settings.paths.generated_prompt_file,
        generated_schema_path=settings.paths.generated_schema_file,
        config_path=cfg_dir,
        tier_4a_lm=tier_4a_lm,
        initial_docs=2,
        step_size=2,
        min_train_docs=6,
        strict_f1_threshold=0.90,
        enable_semantic_judge=False,
        residual_enabled=True,
        pareto_regression_threshold=0.01,
    )

    graph = SemanticOptimizationGraph(
        context=ctx,
        train_doc_ids=splits["train"],
        val_doc_ids=splits["val"],
        f1_threshold=0.95,
        initial_docs=2,
        step_size=2,
        pareto_regression_threshold=0.01,
    )

    # F3: Verify _should_continue rejects early_stop when < 6 train docs processed
    assert (
        graph._should_continue(
            {
                "current_iteration": 1,
                "train_doc_ids": splits["train"],
                "active_doc_ids": splits["train"][:2],
                "val_f1_history": [1.0],
                "best_strict_f1": 1.0,
                "f1_threshold": 0.95,
                "context": ctx,
            }
        )
        == "next_iteration"
    )
    assert (
        graph._should_continue(
            {
                "current_iteration": 2,
                "train_doc_ids": splits["train"],
                "active_doc_ids": splits["train"][:4],
                "val_f1_history": [1.0, 1.0],
                "best_strict_f1": 1.0,
                "f1_threshold": 0.95,
                "context": ctx,
            }
        )
        == "next_iteration"
    )

    with dspy.context(lm=teacher_lm):
        final_state = graph.run()

    # F3: Graph ran all 3 iterations covering all 6 train docs before early_stop
    assert final_state["current_iteration"] == 3
    assert final_state["active_doc_ids"] == splits["train"]
    assert final_state["early_stopped"] is True
    assert len(final_state["val_f1_history"]) == 3
    assert settings.paths.generated_prompt_file.exists()
    assert audited_drafts

    # F26: Verify Pareto Auto-Rollback protects best_prompt when a field regresses
    best_prompt = settings.paths.generated_prompt_file.read_text(encoding="utf-8")
    regressed_prompt = best_prompt.replace("Extract value accurately.", "Regressed value rule.")
    settings.paths.generated_prompt_file.write_text(regressed_prompt, encoding="utf-8")
    orig_eval_fn = graph._evaluate_prompt_on_val
    pareto_evals = [
        {
            "f1_score": 0.72,
            "strict_f1_score": 0.72,
            "macro_f1": 0.72,
            "micro_f1": 0.72,
            "strict_macro_f1": 0.72,
            "strict_micro_f1": 0.72,
            "evaluated_count": 2,
            "doc_scores": {"doc_07": 0.72, "doc_08": 0.72},
            "per_field_f1": {"record_id": 1.0, "entity_label": 1.0, "value": 0.40, "unit": 1.0},
            "strict_per_field_f1": {
                "record_id": 1.0,
                "entity_label": 1.0,
                "value": 0.40,
                "unit": 1.0,
            },
            "per_field_total": {"record_id": 10, "entity_label": 10, "value": 10, "unit": 10},
        },
        {
            "f1_score": 0.96,
            "strict_f1_score": 0.96,
            "macro_f1": 0.96,
            "micro_f1": 0.96,
            "strict_macro_f1": 0.96,
            "strict_micro_f1": 0.96,
            "evaluated_count": 2,
            "doc_scores": {"doc_07": 0.96, "doc_08": 0.96},
            "per_field_f1": {"record_id": 1.0, "entity_label": 1.0, "value": 0.90, "unit": 1.0},
            "strict_per_field_f1": {
                "record_id": 1.0,
                "entity_label": 1.0,
                "value": 0.90,
                "unit": 1.0,
            },
            "per_field_total": {"record_id": 10, "entity_label": 10, "value": 10, "unit": 10},
        },
    ]
    graph._evaluate_prompt_on_val = lambda **kw: pareto_evals.pop(0)  # type: ignore[method-assign]
    pareto_out = graph._evaluate_val(
        {
            "current_iteration": 4,
            "val_doc_ids": splits["val"],
            "context": ctx,
            "best_f1": 0.96,
            "best_strict_f1": 0.96,
            "best_per_field_f1": {
                "record_id": 1.0,
                "entity_label": 1.0,
                "value": 0.90,
                "unit": 1.0,
            },
            "best_strict_per_field_f1": {
                "record_id": 1.0,
                "entity_label": 1.0,
                "value": 0.90,
                "unit": 1.0,
            },
            "best_prompt": best_prompt,
            "best_iteration": 3,
            "val_f1_history": [0.96],
            "raw_val_f1_history": [0.96],
            "val_per_field_history": [
                {"record_id": 1.0, "entity_label": 1.0, "value": 0.90, "unit": 1.0}
            ],
            "pareto_rollback_history": [],
            "zero_delta_iteration": False,
        }
    )
    graph._evaluate_prompt_on_val = orig_eval_fn  # type: ignore[method-assign]
    assert len(pareto_out["pareto_rollback_history"]) == 1
    assert pareto_out["pareto_rollback_history"][0]["accepted"] is True
    assert "Regressed value rule." not in settings.paths.generated_prompt_file.read_text(
        encoding="utf-8"
    )

    # F4: Cache invalidation check when consolidated_policy changes in generalization
    ctx.current_iteration = 1
    col_calls_before = len(router.calls_by_signature["ColumnGeneralization"])
    with dspy.context(lm=teacher_lm):
        run_generalization(ctx)
        col_calls_hit = len(router.calls_by_signature["ColumnGeneralization"])
        assert col_calls_hit == col_calls_before

        # Modify consolidated column policy -> must invalidate ColumnGeneralization cache
        col_cons_path = ctx.artifacts.get_path(
            "consolidation", "columns", "value.json", iteration=1
        )
        cons_data = json.loads(col_cons_path.read_text(encoding="utf-8"))
        cons_data["Semantic_Core_generalized"] = "UPDATED_CONSOLIDATED_POLICY"
        col_cons_path.write_text(json.dumps(cons_data, indent=2), encoding="utf-8")
        run_generalization(ctx)
        assert len(router.calls_by_signature["ColumnGeneralization"]) > col_calls_hit

    # 4. F26: sync_interim_gt_splits syncs train/val while leaving test split byte-identical
    interim_gt_path = artifacts_dir / "interim_gt_for_sync.csv"
    pd.DataFrame(
        [
            {
                "pdf": "doc_01.pdf",
                "record_id": "R01",
                "entity_label": "Entity_01",
                "value": "OLD",
                "unit": "mg/L",
            },
            {
                "pdf": "doc_09.pdf",
                "record_id": "R09",
                "entity_label": "Entity_09",
                "value": "90.0",
                "unit": "mg/L",
            },
            {
                "pdf": "doc_10.pdf",
                "record_id": "R10",
                "entity_label": "Entity_10",
                "value": "100.0",
                "unit": "mg/L",
            },
        ]
    ).to_csv(interim_gt_path, index=False)
    sync_res = sync_interim_gt_splits(ds["gt_path"], interim_gt_path, ds["splits_path"])
    assert sync_res["updated"] is True
    synced_df = pd.read_csv(interim_gt_path, dtype=str)
    frozen_test_after = synced_df[synced_df["pdf"].isin(test_pdfs)].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        frozen_test_before[["pdf", "record_id", "entity_label", "value", "unit"]],
        frozen_test_after[["pdf", "record_id", "entity_label", "value", "unit"]],
    )

    # 5. F5 + F24 + F26: Frozen ae-evaluate CLI with --dataset / --dataset-root & StubJudgeLLM
    # Alter one test prediction slightly so StubJudgeLLM arbitrates (strict_f1 < semantic_f1 == 1.0)
    test_doc9_json = settings.paths.extracted_dir / "doc_09.json"
    doc9_payload = json.loads(test_doc9_json.read_text(encoding="utf-8"))
    doc9_payload["extraction"]["records"][0]["entity_label"] = "Entity_09_variant"
    test_doc9_json.write_text(json.dumps(doc9_payload, indent=2), encoding="utf-8")

    judge = StubJudgeLLM(enable_cache=False, default_match="YES")
    eval_report = evaluate_extractions(
        extracted_dir=settings.paths.extracted_dir,
        schema_path=ds["schema_path"],
        splits_file=ds["splits_path"],
        gt_variants={"raw": ds["gt_path"], "synced": interim_gt_path},
        split="test",
        student_llm=judge,
        enable_semantic_judge=True,
        require_cache_disabled=True,
        settings=settings,
    )
    assert eval_report["variants"]["raw"]["overall"]["strict_micro_f1"] < 1.0
    assert eval_report["variants"]["raw"]["overall"]["semantic_micro_f1"] == pytest.approx(1.0)
    assert eval_report["variants"]["synced"]["overall"]["semantic_micro_f1"] == pytest.approx(1.0)

    out_json = tmp_path / "cli_eval_report.json"
    rc_eval = evaluate_main(
        [
            "--config",
            str(cfg_dir),
            "--dataset",
            "synth_full_e2e",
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
    assert out_json.exists()
    cli_report = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_report["split"] == "test"

    # 6. R8: Protected agent backup SHA256 unchanged and zero dataset-specific repo configs created
    assert verify_protected_agent_untouched() == PROTECTED_AGENT_SHA256
    repo_cfg_yamls = {p.name for p in (REPO_ROOT / "config").glob("*.yaml")}
    assert not any("synth_" in name for name in repo_cfg_yamls)
    loaded_schema_name = yaml.safe_load((cfg_dir / "schema.yaml").read_text(encoding="utf-8"))[
        "name"
    ]
    assert loaded_schema_name == "synth_full_e2e"
