"""Tier 1 offline E2E tests for Ingestion and Extraction pipelines.

Covers Features F6 (ae.ingestion ADR-003 isolation), F7 (.stage_meta.json),
F8 (microscopy retention), F17 (truncation auto-batching), F18 (compact cursor
batching), F19 (prefix-cache alignment & schema dedup), F20 (Markush
applicability & reminder loop prevention), F21 (tool dedup & .12g float dedup),
F22 (batched field repair), F25 (Extraction Basket 3 cleanup), and F26 (R7/1A
ingestion & extraction safety invariants) with >= 5 distinct test cases per scope.

All tests run 100% offline with zero paid LLM/VLM/API calls.
"""

from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Type

import dspy
import pytest
import yaml
from langchain_core.messages import AIMessage
from PIL import Image
from pydantic import BaseModel

from ae.core.config.optimization_settings import (
    ExtractionConfig,
    ExtractionExecutionConfig,
    IngestionConfig,
)
from ae.core.config.settings import Settings
from ae.core.schema.config import FieldSpec, SchemaConfig, VisualDomainProfileConfig
from ae.core.schema.domain_tools.chemistry import (
    is_markush_applicable,
    resolve_iupac_batch,
)
from ae.core.schema.dynamic_models import create_all_models
from ae.extraction.agent import UniversalExtractor
from ae.extraction.cli import extract_command
from ae.extraction.client import ExtractionClient
from ae.extraction.graph import ExtractionGraph
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.parser import GeminiParser
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
from ae.ingestion.parsers.gemini.schemas import (
    AttachmentPoint,
    ChemicalEntity,
    ElementManifestItem,
    Manifest,
    ManifestVisual,
    MolecularParseResult,
    PageLocalization,
    PipelineSummary,
    TableParseResult,
    VisualBox,
    VisualDecomposition,
    VisualParseRecord,
)
from ae.ingestion.parsers.gemini.stages.context import extract_local_text_context
from ae.ingestion.parsers.gemini.stages.manifest_visuals import run_manifest_visuals
from ae.ingestion.parsers.gemini.stages.parse_visuals import parse_single_visual
from ae.ingestion.service import (
    VisualParsingService,
    check_cross_visual_label_consistency,
)
from tests.unit.e2e_offline.conftest import (
    REPO_ROOT,
    FakeChatModel,
    build_isolated_config_dir,
    build_synthetic_pdf,
    install_fake_py2opsin,
    make_fake_gemini_client,
)

# ---------------------------------------------------------------------------
# Local Offline Helpers
# ---------------------------------------------------------------------------


def _build_record_output_models(
    schema_name: str = "synth_records",
    fields: Optional[Dict[str, FieldSpec]] = None,
    compare_fields: Optional[List[str]] = None,
    tools: Optional[List[Any]] = None,
    dedup_key_fields: Optional[List[str]] = None,
    unit_pairs: Optional[List[tuple[str, str]]] = None,
) -> tuple[SchemaConfig, Type[BaseModel], Type[BaseModel]]:
    """Build SchemaConfig and (record_model, output_model) dynamically."""
    if fields is None:
        fields = {
            "record_id": FieldSpec(type=str, description="Unique record ID", required=False),
            "entity_label": FieldSpec(type=str, description="Entity label", required=False),
            "value": FieldSpec(type=str, description="Numeric value", required=False),
            "unit": FieldSpec(type=str, description="Measurement unit", required=False),
        }
    cmp_fields = compare_fields or list(fields.keys())
    extra_kwargs: Dict[str, Any] = {}
    if dedup_key_fields is not None:
        extra_kwargs["dedup_key_fields"] = dedup_key_fields
    if unit_pairs is not None:
        extra_kwargs["unit_pairs"] = unit_pairs
    cfg = SchemaConfig(
        name=schema_name,
        fields=fields,
        compare_fields=cmp_fields,
        tools=tools or [],
        **extra_kwargs,
    )
    record_model, output_model = create_all_models(cfg)
    return cfg, record_model, output_model


def _make_dspy_signature(output_model: Type[BaseModel]) -> Type[dspy.Signature]:
    """Create a minimal DSPy Signature bound to output_model."""
    return dspy.make_signature(
        {
            "document_text": (str, dspy.InputField()),
            "extracted_data": (output_model, dspy.OutputField()),
        },
        "Extract structured records accurately.",
    )


def _load_ingestion_cfg(
    tmp_path: Path,
    *,
    extra_ingestion: Optional[Dict[str, Any]] = None,
    extra_extraction: Optional[Dict[str, Any]] = None,
    schema_yaml_text: Optional[str] = None,
) -> tuple[Path, Settings]:
    """Build an isolated config directory and load Settings offline."""
    merged_ext: Dict[str, Any] = {
        "extraction": {
            "model": {
                "provider": "api",
                "model": "mock-extract",
                "api": {"max_tokens": 16384, "base_url": "http://127.0.0.1:1/v1"},
            }
        }
    }
    if extra_extraction:
        for k, v in extra_extraction.items():
            if k == "extraction" and isinstance(v, dict):
                merged_ext["extraction"].update(v)
            else:
                merged_ext[k] = v

    cfg_dir = build_isolated_config_dir(
        tmp_path,
        schema_yaml_text=schema_yaml_text,
        extra_ingestion=extra_ingestion,
        extra_extraction=merged_ext,
        extra_syntopt={
            "syntactic_optimization": {
                "llm": {
                    "student": {
                        "provider": "api",
                        "model": "mock-student",
                        "api": {"max_tokens": 8192, "base_url": "http://127.0.0.1:1/v1"},
                    }
                }
            }
        },
    )
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    return cfg_dir, settings


def _apply_profile_to_ingestion_cfg(
    cfg: IngestionConfig,
    profile: UnionProfile,
) -> Dict[str, Any]:
    """Attach visual_domain_profile across M2 config/service surfaces when supported."""
    extra_svc_kwargs: Dict[str, Any] = {}
    if hasattr(cfg, "visual_domain_profile"):
        setattr(cfg, "visual_domain_profile", profile)
    if hasattr(cfg, "execution") and hasattr(cfg.execution, "visual_domain_profile"):
        setattr(cfg.execution, "visual_domain_profile", profile)
    svc_params = inspect.signature(VisualParsingService.__init__).parameters
    if "visual_domain_profile" in svc_params:
        extra_svc_kwargs["visual_domain_profile"] = profile
    return extra_svc_kwargs


UnionProfile = Any


def _seed_stage1_and_stage2_for_visual(
    artifacts: ArtifactManager,
    doc_name: str,
    visual: ManifestVisual,
    *,
    caption: str = "Synthetic visual caption.",
    doc_prose: str = "Synthetic document prose.",
) -> None:
    """Seed minimal Stage 01 & Stage 02 artifacts for VisualParsingService tests."""
    stub = (
        f'<visual id="{visual.id}" type="{visual.type}">\n'
        f"{caption}\n"
        f"> {visual.description}\n"
        f"</visual>"
    )
    text_md = f"<!-- document_id: {doc_name} -->\n\n{doc_prose}\n\n{stub}\n"
    artifacts.save_text(artifacts.text_md_path, text_md)
    artifacts.save_json(
        artifacts.placeholders_json_path,
        [{"id": visual.id, "caption": caption, "page": visual.pages[0], "original_tag": stub}],
    )
    manifest = Manifest(visuals=[visual], discarded_ids=[])
    artifacts.save_json(artifacts.manifest_json_path, manifest)
    artifacts.save_text(artifacts.manifest_enriched_text_path, text_md)
    artifacts.save_text(artifacts.document_md_path, text_md)
    artifacts.save_json(artifacts.summary_json_path, PipelineSummary(total_manifest_visuals=1))




def _seed_valid_stage34_metas(
    artifacts: ArtifactManager,
    cfg: IngestionConfig,
    *,
    visual_domain_profile: Any = None,
    parse_visuals_subdir: str | None = None,
) -> None:
    """Stamp valid Stage 03/04 metadata for pre-seeded artifacts."""
    artifacts.write_stage_meta(
        "segment_and_crop_visuals_elements",
        build_stage_fingerprint(
            "segment_and_crop_visuals_elements", cfg, visual_domain_profile=visual_domain_profile
        ),
    )
    artifacts.write_stage_meta(
        "parse_visuals",
        build_stage_fingerprint(
            "parse_visuals",
            cfg,
            visual_domain_profile=visual_domain_profile,
            parse_visuals_subdir=parse_visuals_subdir or artifacts.parse_dir.name,
        ),
    )

def _top_level_import_targets(py_path: Path) -> List[str]:
    """Collect module/symbol strings imported at module top level in a Python file."""
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    targets: List[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                targets.append(f"{mod}.{alias.name}" if mod else alias.name)
    return targets


# ===========================================================================
# F6: ae.ingestion ADR-003 Isolation & visual_domain_profile (5 tests)
# ===========================================================================


def test_f6_service_and_parse_visuals_zero_top_level_chemistry_imports() -> None:
    """service.py & parse_visuals.py must contain zero top-level chemistry imports (ADR-003)."""
    forbidden_markers = (
        "ocsr_oracle",
        "rdkit_validation",
        "domain_tools.chemistry",
        "assemble_markush_single",
    )
    service_path = REPO_ROOT / "src" / "ae" / "ingestion" / "service.py"
    parse_vis_path = (
        REPO_ROOT
        / "src"
        / "ae"
        / "ingestion"
        / "parsers"
        / "gemini"
        / "stages"
        / "parse_visuals.py"
    )

    for src_path in (service_path, parse_vis_path):
        top_imports = _top_level_import_targets(src_path)
        offenders = [
            imp for imp in top_imports if any(marker in imp for marker in forbidden_markers)
        ]
        assert offenders == [], (
            f"{src_path.name} has forbidden top-level chemistry imports: {offenders}"
        )


def test_f6_generic_visual_domain_profile_disables_ocsr_rdkit_in_parse_visuals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under visual_domain_profile='generic', RDKit/OCSR correction must not execute."""
    schema_cfg = SchemaConfig(
        name="generic_materials",
        fields={"record_id": FieldSpec(type=str, required=False)},
        compare_fields=["record_id"],
        visual_domain_profile="generic",
    )
    profile = schema_cfg.get_visual_domain_profile()
    assert isinstance(profile, VisualDomainProfileConfig)
    assert profile.enable_ocsr is False
    assert profile.enable_rdkit is False

    _, settings = _load_ingestion_cfg(tmp_path)
    pdf_path = build_synthetic_pdf(tmp_path / "data" / "raw" / "pdf" / "doc_gen.pdf", ["Page 1"])
    doc_name = pdf_path.stem
    artifacts = ArtifactManager(
        doc_name,
        base_dir=settings.paths.ingestion_dir,
        parse_visuals_subdir=settings.ingestion.execution.parse_visuals_subdir,
    )
    visual = ManifestVisual(
        id="Figure_1",
        type="molecular_structure",
        pages=[1],
        description="Generic diagram",
    )
    _seed_stage1_and_stage2_for_visual(artifacts, doc_name, visual)
    artifacts.save_page_bboxes(
        1, PageLocalization(page=1, boxes=[VisualBox(id="Figure_1", box_2d=[100, 100, 500, 500])])
    )

    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "decompose": VisualDecomposition(mode="single", single_type="molecular_structure"),
            "parse_molecular_structure": MolecularParseResult(
                entities=[ChemicalEntity(label="Sample_A", smiles="NOT_A_SMILES")]
            ),
            "rdkit_correction": AssertionError(
                "rdkit_correction must NOT be called under 'generic' profile"
            ),
        },
    )

    extra_svc_kwargs = _apply_profile_to_ingestion_cfg(settings.ingestion, profile)
    service = VisualParsingService(
        config=settings.ingestion,
        pdf_dir=pdf_path.parent,
        ingestion_dir=settings.paths.ingestion_dir,
        **extra_svc_kwargs,
    )
    service._client = fake_client
    _seed_valid_stage34_metas(
        artifacts,
        settings.ingestion,
        visual_domain_profile=service.visual_domain_profile,
    )

    records = service.parse_visuals(doc_name, ["Figure_1"])
    assert "Figure_1" in records
    stages_called = [c["stage_name"] for c in fake_client.recorded_calls]
    assert "rdkit_correction" not in stages_called


def test_f6_organic_molecules_profile_enables_ocsr_and_rdkit_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under visual_domain_profile='organic_molecules', RDKit/OCSR validation runs."""
    schema_cfg = SchemaConfig(
        name="organic_task",
        fields={"smiles": FieldSpec(type=str, required=False)},
        compare_fields=["smiles"],
        visual_domain_profile="organic_molecules",
    )
    profile = schema_cfg.get_visual_domain_profile()
    assert isinstance(profile, VisualDomainProfileConfig)
    assert profile.enable_ocsr is True
    assert profile.enable_rdkit is True

    _, settings = _load_ingestion_cfg(tmp_path)
    pdf_path = build_synthetic_pdf(tmp_path / "data" / "raw" / "pdf" / "doc_org.pdf", ["Page 1"])
    doc_name = pdf_path.stem
    artifacts = ArtifactManager(
        doc_name,
        base_dir=settings.paths.ingestion_dir,
        parse_visuals_subdir=settings.ingestion.execution.parse_visuals_subdir,
    )
    visual = ManifestVisual(
        id="Scheme_1",
        type="molecular_structure",
        pages=[1],
        description="Compound 1a synthesis",
    )
    _seed_stage1_and_stage2_for_visual(artifacts, doc_name, visual)
    artifacts.save_page_bboxes(
        1, PageLocalization(page=1, boxes=[VisualBox(id="Scheme_1", box_2d=[100, 100, 500, 500])])
    )

    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "decompose": VisualDecomposition(mode="single", single_type="molecular_structure"),
            "parse_molecular_structure": MolecularParseResult(
                entities=[ChemicalEntity(label="1a", smiles="C1CC(INVALID")]
            ),
            "rdkit_correction": {
                "corrections": [{"label": "1a", "corrected_smiles": "c1ccccc1"}]
            },
        },
    )

    extra_svc_kwargs = _apply_profile_to_ingestion_cfg(settings.ingestion, profile)
    service = VisualParsingService(
        config=settings.ingestion,
        pdf_dir=pdf_path.parent,
        ingestion_dir=settings.paths.ingestion_dir,
        **extra_svc_kwargs,
    )
    service._client = fake_client
    _seed_valid_stage34_metas(
        artifacts,
        settings.ingestion,
        visual_domain_profile=service.visual_domain_profile,
    )

    records = service.parse_visuals(doc_name, ["Scheme_1"])
    assert records["Scheme_1"].status == "success"
    assert "c1ccccc1" in records["Scheme_1"].rendered_markdown
    assert any(c["stage_name"] == "rdkit_correction" for c in fake_client.recorded_calls)


def test_f6_default_visual_type_replaces_hardcoded_molecular_structure_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed/untyped visuals use profile default_visual_type instead of molecular_structure."""
    generic_profile = VisualDomainProfileConfig(
        name="nanomaterials",
        enable_ocsr=False,
        enable_rdkit=False,
        enable_markush=False,
        enable_chemistry_callouts=False,
        keep_microscopy=True,
        default_visual_type="mixed",
    )
    _, settings = _load_ingestion_cfg(tmp_path)
    pdf_path = build_synthetic_pdf(tmp_path / "data" / "raw" / "pdf" / "doc_mix.pdf", ["Page 1"])
    doc_name = pdf_path.stem
    artifacts = ArtifactManager(
        doc_name,
        base_dir=settings.paths.ingestion_dir,
        parse_visuals_subdir=settings.ingestion.execution.parse_visuals_subdir,
    )
    visual = ManifestVisual(
        id="Figure_1",
        type="mixed",
        pages=[1],
        description="Mixed characterization data",
    )
    _seed_stage1_and_stage2_for_visual(artifacts, doc_name, visual)

    localized_manifests: List[Manifest] = []

    def _fake_localize(client: Any, page_img: Any, page_num: int, man: Manifest, cfg: Any) -> Any:
        localized_manifests.append(man)
        return PageLocalization(
            page=page_num,
            boxes=[VisualBox(id="Figure_1", box_2d=[100, 100, 500, 500], found=True)],
        )

    monkeypatch.setattr("ae.ingestion.service.localize_page", _fake_localize)
    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "decompose": VisualDecomposition(mode="single", single_type="table"),
            "parse_table": TableParseResult(
                table_format="markdown",
                headers=["Sample", "Size"],
                table_body="| Sample | Size |\n| --- | --- |\n| NP-1 | 12 nm |",
            ),
        },
    )
    extra_svc_kwargs = _apply_profile_to_ingestion_cfg(settings.ingestion, generic_profile)
    service = VisualParsingService(
        config=settings.ingestion,
        pdf_dir=pdf_path.parent,
        ingestion_dir=settings.paths.ingestion_dir,
        **extra_svc_kwargs,
    )
    service._client = fake_client

    service.parse_visuals(doc_name, ["Figure_1"])
    assert localized_manifests, "localize_page should be invoked when bboxes are absent"
    sent_types = [v.type for v in localized_manifests[0].visuals]
    assert "molecular_structure" not in sent_types


def test_f6_context_extraction_organic_regex_decoupled_by_profile() -> None:
    """context.py organic chemistry callouts must be gated by profile/enable_chemistry_callouts."""
    sig = inspect.signature(extract_local_text_context)
    assert any(
        p in sig.parameters
        for p in ("enable_chemistry_callouts", "visual_domain_profile", "callout_mode")
    ), "extract_local_text_context must accept profile or enable_chemistry_callouts gate"

    doc_md = (
        '<visual id="Table_1" type="table">\n'
        "Activity of compounds 12a-12b.\n"
        "> Compound metrics table\n"
        "</visual>\n\n"
        "<!-- page_break -->\n\n"
        "General discussion paragraph without experimental callouts.\n\n"
        "<!-- page_break -->\n\n"
        "### Experimental Section\n\n"
        "Compound 12a: 2-(4-methoxyphenyl)-1H-benzo[d]imidazole, white solid, "
        "1H NMR (400 MHz, DMSO-d6), HRMS calcd for C14H12N2O: 224.0950."
    )
    kwargs_off: Dict[str, Any] = {}
    kwargs_on: Dict[str, Any] = {}
    if "enable_chemistry_callouts" in sig.parameters:
        kwargs_off["enable_chemistry_callouts"] = False
        kwargs_on["enable_chemistry_callouts"] = True
    elif "visual_domain_profile" in sig.parameters:
        kwargs_off["visual_domain_profile"] = "generic"
        kwargs_on["visual_domain_profile"] = "organic_molecules"

    ctx_off = extract_local_text_context(
        doc_md,
        "Table_1",
        caption_map={"Table_1": "Activity of compounds 12a-12b."},
        **kwargs_off,
    )
    ctx_on = extract_local_text_context(
        doc_md,
        "Table_1",
        caption_map={"Table_1": "Activity of compounds 12a-12b."},
        **kwargs_on,
    )
    assert "In-text callouts:" not in ctx_off
    assert "In-text callouts:" in ctx_on


# ===========================================================================
# F7: Versioned .stage_meta.json Fingerprinting in ArtifactManager (5 tests)
# ===========================================================================


def _run_full_offline_ingest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    extra_ingestion: Optional[Dict[str, Any]] = None,
    doc_stem: str = "doc_meta",
) -> tuple[Path, Settings, ArtifactManager, Any]:
    """Run GeminiParser.parse + VisualParsingService.parse_visuals offline."""
    _, settings = _load_ingestion_cfg(tmp_path, extra_ingestion=extra_ingestion)
    pdf_path = build_synthetic_pdf(
        tmp_path / "data" / "raw" / "pdf" / f"{doc_stem}.pdf",
        ["Page 1 text with Table 1 data."],
    )
    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "parse_text": (
                '# Title\n\n<visual id="Table_1">\nTable 1. Measurements\n</visual>\n'
            ),
            "classify": Manifest(
                visuals=[
                    ManifestVisual(
                        id="Table_1",
                        type="table",
                        pages=[1],
                        description="Table of sample measurements",
                    )
                ],
                discarded_ids=[],
            ),
            "localize_visuals": PageLocalization(
                page=1,
                boxes=[VisualBox(id="Table_1", box_2d=[100, 100, 500, 500], found=True)],
            ),
            "decompose": VisualDecomposition(mode="single", single_type="table"),
            "parse_table": TableParseResult(
                table_format="markdown",
                headers=["ID", "Val"],
                table_body="| ID | Val |\n| --- | --- |\n| S1 | 10 |",
            ),
        },
    )
    parser = GeminiParser(settings.ingestion)
    parser._client = fake_client
    parser.parse(pdf_path)

    service = VisualParsingService(
        config=settings.ingestion,
        pdf_dir=pdf_path.parent,
        ingestion_dir=settings.paths.ingestion_dir,
    )
    service._client = fake_client
    service.parse_visuals(doc_stem, ["Table_1"])

    artifacts = ArtifactManager(
        doc_stem,
        base_dir=settings.paths.ingestion_dir,
        parse_visuals_subdir=settings.ingestion.execution.parse_visuals_subdir,
    )
    return pdf_path, settings, artifacts, fake_client


def test_f7_stage_meta_json_created_across_pipeline_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All four ingestion stage directories must contain valid .stage_meta.json files."""
    _, _, artifacts, _ = _run_full_offline_ingest(tmp_path, monkeypatch)

    stage_dirs = [
        artifacts.parse_text_dir,
        artifacts.manifest_dir,
        artifacts.segment_and_crop_dir,
        artifacts.parse_dir,
    ]
    for s_dir in stage_dirs:
        meta_path = s_dir / ".stage_meta.json"
        assert meta_path.is_file(), f"Missing .stage_meta.json in {s_dir}"
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
        assert isinstance(payload, dict)
        assert any(
            k in payload for k in ("fingerprint", "config_hash", "stage_hash", "meta_version")
        ), f"Unexpected .stage_meta.json keys in {meta_path}: {list(payload.keys())}"


def test_f7_stage_meta_cache_hit_reuses_stages_when_fingerprint_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repeating ingestion with unchanged config/profile/DPI must hit cache with 0 API calls."""
    pdf_path, settings, _, fake_client = _run_full_offline_ingest(tmp_path, monkeypatch)
    calls_after_first = len(fake_client.recorded_calls)
    assert calls_after_first > 0

    parser2 = GeminiParser(settings.ingestion)
    parser2._client = fake_client
    parser2.parse(pdf_path)

    service2 = VisualParsingService(
        config=settings.ingestion,
        pdf_dir=pdf_path.parent,
        ingestion_dir=settings.paths.ingestion_dir,
    )
    service2._client = fake_client
    service2.parse_visuals(pdf_path.stem, ["Table_1"])

    assert len(fake_client.recorded_calls) == calls_after_first


def test_f7_stage_meta_invalidates_on_model_or_thinking_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing parse_text model or thinking_level invalidates Stage 01 cache cleanly."""
    pdf_path, _, _, fake_client1 = _run_full_offline_ingest(tmp_path, monkeypatch)
    assert any(c["stage_name"] == "parse_text" for c in fake_client1.recorded_calls)

    # Re-load with a different parse_text model & thinking_level pointing to same ingestion_dir
    cfg_dir2 = tmp_path / "cfg_changed"
    _, settings2 = _load_ingestion_cfg(
        cfg_dir2,
        extra_ingestion={
            "ingestion": {
                "ingestion_dir": str(tmp_path / "data" / "interim" / "ingestion"),
                "stages": {
                    "parse_text": {
                        "model": {
                            "model": "gemini-3.9-pro-alt",
                            "thinking_level": "high",
                        }
                    }
                },
            }
        },
    )
    settings2.ingestion.ingestion_dir = tmp_path / "data" / "interim" / "ingestion"

    fake_client2 = make_fake_gemini_client(
        monkeypatch,
        settings2.ingestion,
        handlers={
            "parse_text": (
                '# Updated\n\n<visual id="Table_1">\nTable 1. Updated\n</visual>\n'
            ),
            "classify": Manifest(
                visuals=[
                    ManifestVisual(
                        id="Table_1",
                        type="table",
                        pages=[1],
                        description="Updated table",
                    )
                ],
                discarded_ids=[],
            ),
        },
    )
    parser2 = GeminiParser(settings2.ingestion)
    parser2._client = fake_client2
    md2 = parser2.parse(pdf_path)

    assert "Updated" in md2
    stages_rerun = [c["stage_name"] for c in fake_client2.recorded_calls]
    assert "parse_text" in stages_rerun


def test_f7_stage_meta_invalidates_on_dpi_or_profile_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Changing crop DPI or visual_domain_profile invalidates Stage 03/04 cache."""
    pdf_path, settings, artifacts, _ = _run_full_offline_ingest(tmp_path, monkeypatch)
    orig_meta = json.loads((artifacts.segment_and_crop_dir / ".stage_meta.json").read_text())

    # Bump crop DPI from 150 -> 300
    settings.ingestion.stages.crop.base_dpi = 300
    fake_client2 = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "localize_visuals": PageLocalization(
                page=1,
                boxes=[VisualBox(id="Table_1", box_2d=[80, 80, 520, 520], found=True)],
            ),
            "decompose": VisualDecomposition(mode="single", single_type="table"),
            "parse_table": TableParseResult(
                table_format="markdown",
                headers=["ID", "Val"],
                table_body="| ID | Val |\n| --- | --- |\n| S1 | 99 |",
            ),
        },
    )
    service2 = VisualParsingService(
        config=settings.ingestion,
        pdf_dir=pdf_path.parent,
        ingestion_dir=settings.paths.ingestion_dir,
    )
    service2._client = fake_client2
    recs = service2.parse_visuals(pdf_path.stem, ["Table_1"])

    assert "99" in recs["Table_1"].rendered_markdown
    new_meta = json.loads((artifacts.segment_and_crop_dir / ".stage_meta.json").read_text())
    assert new_meta != orig_meta


def test_f7_stage_meta_version_mismatch_invalidates_stale_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Corrupt or outdated .stage_meta.json version must invalidate cached stage."""
    pdf_path, settings, artifacts, _ = _run_full_offline_ingest(tmp_path, monkeypatch)

    # Corrupt Stage 02 .stage_meta.json with stale schema/meta version
    meta_path = artifacts.manifest_dir / ".stage_meta.json"
    meta_path.write_text(
        json.dumps({"schema_version": 0, "fingerprint": "stale-v0"}),
        encoding="utf-8",
    )

    fake_client2 = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "classify": Manifest(
                visuals=[
                    ManifestVisual(
                        id="Table_1",
                        type="table",
                        pages=[1],
                        description="Re-manifested after stale version",
                    )
                ],
                discarded_ids=[],
            ),
        },
    )
    parser2 = GeminiParser(settings.ingestion)
    parser2._client = fake_client2
    md2 = parser2.parse(pdf_path)

    assert "Re-manifested after stale version" in md2
    assert any(c["stage_name"] == "classify" for c in fake_client2.recorded_calls)


# ===========================================================================
# F8: Microscopy Retention in manifest_visuals (5 tests)
# ===========================================================================


def _setup_manifest_stage_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    profile: Optional[UnionProfile] = None,
    placeholders: Optional[List[Dict[str, Any]]] = None,
) -> tuple[Settings, ArtifactManager, List[Any]]:
    """Create Stage 01 placeholder artifacts and rendered preview PNG for Stage 02 tests."""
    _, settings = _load_ingestion_cfg(tmp_path)
    if profile is not None:
        _apply_profile_to_ingestion_cfg(settings.ingestion, profile)

    doc_name = "doc_micro"
    artifacts = ArtifactManager(
        doc_name,
        base_dir=settings.paths.ingestion_dir,
        parse_visuals_subdir=settings.ingestion.execution.parse_visuals_subdir,
    )
    ph_dicts = placeholders or [
        {
            "id": "Figure_1",
            "caption": "TEM micrograph showing 15 nm core-shell nanoparticles.",
            "page": 1,
            "original_tag": '<visual id="Figure_1">TEM micrograph</visual>',
        },
        {
            "id": "Figure_2",
            "caption": "Conceptual cartoon of reaction workflow.",
            "page": 1,
            "original_tag": '<visual id="Figure_2">Cartoon</visual>',
        },
    ]
    artifacts.save_json(artifacts.placeholders_json_path, ph_dicts)
    artifacts.save_text(artifacts.text_md_path, f"<!-- document_id: {doc_name} -->\n\nBody.\n")

    # Create a tiny valid PNG on disk so _build_manifest_contents attaches page 1
    pdf_path = build_synthetic_pdf(
        tmp_path / "data" / "raw" / "pdf" / f"{doc_name}.pdf",
        ["Figure 1 TEM and Figure 2 cartoon"],
    )
    import pymupdf as fitz

    with fitz.open(pdf_path) as doc:
        pix = doc[0].get_pixmap(dpi=72, alpha=False)
        artifacts.pages_dir.mkdir(parents=True, exist_ok=True)
        pix.save(str(artifacts.pages_dir / "p1.png"))

    from ae.ingestion.parsers.gemini.schemas import PlaceholderItem

    ph_items = [PlaceholderItem.model_validate(item) for item in ph_dicts]
    return settings, artifacts, ph_items


def test_f8_manifest_visuals_prompt_retains_microscopy_for_nanomaterials_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When profile permits microscopy (nanomaterials), prompt must not discard microscopy."""
    settings, artifacts, ph_items = _setup_manifest_stage_inputs(
        tmp_path, monkeypatch, profile="nanomaterials"
    )
    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "classify": Manifest(
                visuals=[
                    ManifestVisual(
                        id="Figure_1",
                        type="mixed",
                        pages=[1],
                        description="TEM micrograph of nanoparticles",
                    )
                ],
                discarded_ids=["Figure_2"],
            )
        },
    )
    run_manifest_visuals(fake_client, ph_items, artifacts, settings.ingestion, total_pages=1)
    assert fake_client.recorded_calls
    sys_prompt = str(fake_client.recorded_calls[0].get("system_instruction") or "").lower()
    # Under nanomaterials (keep_microscopy=True), discard list must NOT forbid microscopy
    discard_section = sys_prompt.split("**discard", 1)[-1].split("\n", 1)[0]
    assert "microscopy" not in discard_section


def test_f8_manifest_visuals_prompt_discards_microscopy_for_organic_profile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under organic_molecules profile (keep_microscopy=False), microscopy stays discarded."""
    settings, artifacts, ph_items = _setup_manifest_stage_inputs(
        tmp_path, monkeypatch, profile="organic_molecules"
    )
    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "classify": Manifest(
                visuals=[],
                discarded_ids=["Figure_1", "Figure_2"],
            )
        },
    )
    run_manifest_visuals(fake_client, ph_items, artifacts, settings.ingestion, total_pages=1)
    assert fake_client.recorded_calls
    sys_prompt = str(fake_client.recorded_calls[0].get("system_instruction") or "").lower()
    discard_section = sys_prompt.split("**discard", 1)[-1].split("\n", 1)[0]
    assert "microscopy" in discard_section


def test_f8_manifest_visuals_stage_keeps_microscopy_visual_when_profile_permits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage 02 retains a microscopy ManifestVisual when nanomaterials profile is active."""
    settings, artifacts, ph_items = _setup_manifest_stage_inputs(
        tmp_path, monkeypatch, profile="nanomaterials"
    )
    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "classify": {
                "visuals": [
                    {
                        "id": "Figure_1",
                        "type": "microscopy",
                        "pages": [1],
                        "description": "TEM image of Au nanorods with size scale bar",
                    }
                ],
                "discarded_ids": ["Figure_2"],
            }
        },
    )
    manifest = run_manifest_visuals(
        fake_client, ph_items, artifacts, settings.ingestion, total_pages=1
    )
    kept_ids = [v.id for v in manifest.visuals]
    assert "Figure_1" in kept_ids
    assert "Figure_2" in manifest.discarded_ids


def test_f8_manifest_visuals_discards_non_chemical_cartoons_even_when_keep_microscopy_true(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even with keep_microscopy=True, conceptual cartoons and graphical abstracts are discarded."""
    settings, artifacts, ph_items = _setup_manifest_stage_inputs(
        tmp_path,
        monkeypatch,
        profile="nanomaterials",
        placeholders=[
            {
                "id": "Figure_1",
                "caption": "SEM image of porous silica spheres.",
                "page": 1,
                "original_tag": '<visual id="Figure_1">SEM</visual>',
            },
            {
                "id": "TOC_1",
                "caption": "Graphical abstract cartoon.",
                "page": 1,
                "original_tag": '<visual id="TOC_1">TOC</visual>',
            },
            {
                "id": "Figure_3",
                "caption": "Schematic illustration of delivery concept.",
                "page": 1,
                "original_tag": '<visual id="Figure_3">Cartoon</visual>',
            },
        ],
    )
    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "classify": {
                "visuals": [
                    {
                        "id": "Figure_1",
                        "type": "microscopy",
                        "pages": [1],
                        "description": "SEM micrograph of silica spheres",
                    }
                ],
                "discarded_ids": ["TOC_1", "Figure_3"],
            }
        },
    )
    manifest = run_manifest_visuals(
        fake_client, ph_items, artifacts, settings.ingestion, total_pages=1
    )
    assert [v.id for v in manifest.visuals] == ["Figure_1"]
    assert set(manifest.discarded_ids) == {"TOC_1", "Figure_3"}


def test_f8_multicomponent_profile_retains_microscopy_end_to_end_manifest_render(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end GeminiParser.parse under multicomponent keeps microscopy stub in markdown."""
    _, settings = _load_ingestion_cfg(tmp_path)
    _apply_profile_to_ingestion_cfg(settings.ingestion, "multicomponent")
    pdf_path = build_synthetic_pdf(
        tmp_path / "data" / "raw" / "pdf" / "nano_e2e.pdf",
        ["Figure 1 TEM micrograph of catalyst particles."],
    )
    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "parse_text": (
                '# Nano Report\n\n<visual id="Figure_1">\nFigure 1. TEM micrograph.\n</visual>\n'
            ),
            "classify": {
                "visuals": [
                    {
                        "id": "Figure_1",
                        "type": "microscopy",
                        "pages": [1],
                        "description": "TEM micrograph of Pd/C nanoparticles",
                    }
                ],
                "discarded_ids": [],
            },
        },
    )
    parser = GeminiParser(settings.ingestion)
    parser._client = fake_client
    rendered_md = parser.parse(pdf_path)

    assert '<visual id="Figure_1" type="microscopy">' in rendered_md
    assert "TEM micrograph of Pd/C nanoparticles" in rendered_md


# ===========================================================================
# F17: Auto-Switch _run_single -> _extract_records_batched on Truncation (5 tests)
# ===========================================================================


def test_f17_auto_switch_on_finish_reason_length_non_streaming() -> None:
    """FINISH_REASON_LENGTH in single mode auto-switches to _extract_records_batched."""
    _, _, output_model = _build_record_output_models()
    llm = FakeChatModel(
        structured_responses=[
            {
                "finish_reason": "FINISH_REASON_LENGTH",
                "content": '{"records": [{"record_id": "R1"',
            },
            {
                "finish_reason": "STOP",
                "data": output_model(
                    records=[
                        {"record_id": "R1", "entity_label": "A", "value": "10", "unit": "mg"},
                        {"record_id": "R2", "entity_label": "B", "value": "20", "unit": "mg"},
                    ]
                ),
            },
            {"finish_reason": "STOP", "data": output_model(records=[])},
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=0,
        use_streaming=False,
        max_retries=2,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("R1 A 10 mg; R2 B 20 mg.", doc_id="doc_f17_1")
    recs = state["extracted_data"].records
    assert [r.record_id for r in recs] == ["R1", "R2"]
    assert len(llm.calls) == 3
    assert any("remaining" in str(c["human_messages"][-1]).lower() for c in llm.calls[1:])


def test_f17_auto_switch_on_max_tokens_streaming_path() -> None:
    """MAX_TOKENS on streaming path triggers batched extraction cleanly."""
    _, _, output_model = _build_record_output_models()
    llm = FakeChatModel(
        structured_responses=[
            {
                "finish_reason": "MAX_TOKENS",
                "content": '{"records": [{"record_id": "R1", "entity_label": "A"',
            },
            {
                "finish_reason": "STOP",
                "data": output_model(
                    records=[
                        {"record_id": "R1", "entity_label": "A", "value": "1", "unit": "mM"},
                    ]
                ),
            },
            {
                "finish_reason": "STOP",
                "data": output_model(
                    records=[
                        {"record_id": "R2", "entity_label": "B", "value": "2", "unit": "mM"},
                    ]
                ),
            },
            {"finish_reason": "STOP", "data": output_model(records=[])},
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=0,
        use_streaming=True,
        max_retries=2,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("R1 A 1 mM; R2 B 2 mM.", doc_id="doc_f17_2")
    assert [r.record_id for r in state["extracted_data"].records] == ["R1", "R2"]
    assert len(llm.calls) == 4


def test_f17_auto_switch_on_lowercase_length_finish_reason() -> None:
    """Lowercase 'length' finish_reason (OpenAI-style) also triggers batched fallback."""
    _, _, output_model = _build_record_output_models()
    llm = FakeChatModel(
        structured_responses=[
            {"finish_reason": "length", "content": '{"records": [{"record_id": "R1"'},
            {
                "finish_reason": "STOP",
                "data": output_model(
                    records=[
                        {"record_id": "R1", "entity_label": "E1", "value": "5", "unit": "nM"},
                    ]
                ),
            },
            {"finish_reason": "STOP", "data": output_model(records=[])},
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=0,
        use_streaming=True,
        max_retries=1,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("E1 5 nM.", doc_id="doc_f17_3")
    assert [r.record_id for r in state["extracted_data"].records] == ["R1"]
    assert len(llm.calls) == 3


def test_f17_auto_switch_merges_multiple_continuation_batches() -> None:
    """After truncation auto-switch, multi-batch continuation gathers all records in order."""
    _, _, output_model = _build_record_output_models()
    llm = FakeChatModel(
        structured_responses=[
            {"finish_reason": "FINISH_REASON_LENGTH", "content": '{"records": ['},
            {
                "finish_reason": "STOP",
                "data": output_model(
                    records=[
                        {"record_id": "R1", "entity_label": "E1", "value": "10", "unit": "uM"},
                        {"record_id": "R2", "entity_label": "E2", "value": "20", "unit": "uM"},
                    ]
                ),
            },
            {
                "finish_reason": "STOP",
                "data": output_model(
                    records=[
                        {"record_id": "R3", "entity_label": "E3", "value": "30", "unit": "uM"},
                        {"record_id": "R4", "entity_label": "E4", "value": "40", "unit": "uM"},
                    ]
                ),
            },
            {"finish_reason": "STOP", "data": output_model(records=[])},
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=0,
        max_structured_output_batches=10,
        use_streaming=True,
        max_retries=2,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("E1 10; E2 20; E3 30; E4 40 uM.", doc_id="doc_f17_4")
    assert [r.record_id for r in state["extracted_data"].records] == ["R1", "R2", "R3", "R4"]


def test_f17_normal_stop_does_not_trigger_batched_fallback() -> None:
    """Control case: normal STOP response finishes in a single structured call without batching."""
    _, _, output_model = _build_record_output_models()
    llm = FakeChatModel(
        structured_responses=[
            {
                "finish_reason": "STOP",
                "data": output_model(
                    records=[
                        {"record_id": "R1", "entity_label": "E1", "value": "10", "unit": "mg"}
                    ]
                ),
            }
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=0,
        use_streaming=True,
        max_retries=2,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("R1 E1 10 mg.", doc_id="doc_f17_5")
    assert len(state["extracted_data"].records) == 1
    assert len(llm.calls) == 1


# ===========================================================================
# F18: Compact Cursor/Key-Index in _extract_records_batched (5 tests)
# ===========================================================================


def test_f18_batched_prompt_uses_compact_cursor_not_full_json_dump() -> None:
    """Subsequent batches must use a compact cursor/key index, not full JSON of prior records."""
    _, _, output_model = _build_record_output_models(
        fields={
            "record_id": FieldSpec(type=str, required=False),
            "entity_label": FieldSpec(type=str, required=False),
            "notes": FieldSpec(type=str, required=False),
        }
    )
    long_notes_1 = "UNIQUE_LONG_NOTES_BATCH1_" + ("Z" * 280)
    batches = [
        output_model(
            records=[
                {"record_id": "R1", "entity_label": "L1", "notes": long_notes_1},
                {"record_id": "R2", "entity_label": "L2", "notes": "N2_" + ("Y" * 280)},
            ]
        ),
        output_model(
            records=[
                {"record_id": "R3", "entity_label": "L3", "notes": "N3_" + ("X" * 280)},
                {"record_id": "R4", "entity_label": "L4", "notes": "N4_" + ("W" * 280)},
            ]
        ),
        output_model(
            records=[
                {"record_id": "R5", "entity_label": "L5", "notes": "N5_" + ("V" * 280)},
            ]
        ),
        output_model(records=[]),
    ]
    llm = FakeChatModel(structured_responses=batches)
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=2,
        max_structured_output_batches=20,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("Records R1..R5.", doc_id="doc_f18_1")
    assert len(state["extracted_data"].records) == 5
    # Batch 3 (index 2) prompt must NOT replay full 280-char notes from batch 1
    batch3_instruction = str(llm.calls[2]["human_messages"][-1])
    assert long_notes_1 not in batch3_instruction


def test_f18_prompt_length_does_not_grow_quadratically_across_batches() -> None:
    """Across 12 batches of 5 records, prompt size must remain sub-quadratic (no O(B^2) bloat)."""
    _, _, output_model = _build_record_output_models(
        fields={
            "record_id": FieldSpec(type=str, required=False),
            "entity_label": FieldSpec(type=str, required=False),
            "payload": FieldSpec(type=str, required=False),
        }
    )
    batch_responses = []
    idx = 0
    for _ in range(12):
        recs = []
        for _ in range(5):
            idx += 1
            recs.append(
                {
                    "record_id": f"R{idx:03d}",
                    "entity_label": f"Entity_{idx:03d}",
                    "payload": f"PAY_{idx:03d}_" + ("Q" * 220),
                }
            )
        batch_responses.append(output_model(records=recs))
    batch_responses.append(output_model(records=[]))

    llm = FakeChatModel(structured_responses=batch_responses)
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=5,
        max_structured_output_batches=30,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("Dense 60-record doc.", doc_id="doc_f18_2")
    assert len(state["extracted_data"].records) == 60

    inst_lengths = [len(str(c["human_messages"][-1])) for c in llm.calls[:-1]]
    # Full JSON of 55 records would be > 55 * 260 = 14,300 chars in batch 12 alone;
    # compact cursor/key-index must keep batch 12 instruction compact (< 4,500 chars).
    assert inst_lengths[-1] < 4500


def test_f18_executes_more_than_10_batches_without_silent_cutoff() -> None:
    """Batched extraction must process > 10 batches cleanly without silent ceiling at 10."""
    _, _, output_model = _build_record_output_models()
    responses = [
        output_model(
            records=[
                {
                    "record_id": f"R{b}_{j}",
                    "entity_label": f"E{b}_{j}",
                    "value": str(b * 10 + j),
                    "unit": "uM",
                }
                for j in range(3)
            ]
        )
        for b in range(1, 15)
    ]
    responses.append(output_model(records=[]))

    llm = FakeChatModel(structured_responses=responses)
    exec_cfg = ExtractionExecutionConfig(structured_output_batch_size=3)
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=exec_cfg.structured_output_batch_size,
        max_structured_output_batches=exec_cfg.max_structured_output_batches,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("42 records across 14 batches.", doc_id="doc_f18_3")
    assert len(state["extracted_data"].records) == 42


def test_f18_batched_dedup_prevents_boundary_overlap_between_batches() -> None:
    """Cursor boundary overlap repeated between consecutive batches is deduplicated cleanly."""
    _, _, output_model = _build_record_output_models()
    llm = FakeChatModel(
        structured_responses=[
            output_model(
                records=[
                    {"record_id": "R1", "entity_label": "A", "value": "10", "unit": "mg"},
                    {"record_id": "R2", "entity_label": "B", "value": "20", "unit": "mg"},
                ]
            ),
            output_model(
                records=[
                    {"record_id": "R2", "entity_label": "B", "value": "20", "unit": "mg"},
                    {"record_id": "R3", "entity_label": "C", "value": "30", "unit": "mg"},
                ]
            ),
            output_model(records=[]),
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=2,
        max_structured_output_batches=10,
        enable_record_dedup=True,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("R1 A 10; R2 B 20; R3 C 30 mg.", doc_id="doc_f18_4")
    assert [r.record_id for r in state["extracted_data"].records] == ["R1", "R2", "R3"]


def test_f18_config_default_allows_dense_210_record_multi_batch_extraction() -> None:
    """Repo config/extraction.yaml default batch ceiling supports ~210+ records (>10 batches)."""
    ext_yaml_path = REPO_ROOT / "config" / "extraction.yaml"
    ext_yaml = yaml.safe_load(ext_yaml_path.read_text(encoding="utf-8"))
    ext_cfg = ExtractionConfig.model_validate(ext_yaml["extraction"])
    assert ext_cfg.execution.max_structured_output_batches > 10

    _, _, output_model = _build_record_output_models()
    responses = [
        output_model(
            records=[
                {
                    "record_id": f"R{b:02d}_{j:02d}",
                    "entity_label": f"Ent_{b}_{j}",
                    "value": str(b * 15 + j),
                    "unit": "mg",
                }
                for j in range(15)
            ]
        )
        for b in range(15)
    ]
    responses.append(output_model(records=[]))

    llm = FakeChatModel(structured_responses=responses)
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=15,
        max_structured_output_batches=ext_cfg.execution.max_structured_output_batches,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("Dense 225-record document.", doc_id="doc_f18_5")
    assert len(state["extracted_data"].records) == 225


# ===========================================================================
# F19: Prefix-Cache Alignment & Schema Deduplication (5 tests)
# ===========================================================================


def _make_marked_wide_schema(num_fields: int = 30) -> tuple[SchemaConfig, Type[BaseModel]]:
    """Build a wide schema where each field carries a unique description marker."""
    fields: Dict[str, FieldSpec] = {}
    for i in range(1, num_fields + 1):
        fields[f"col_{i:02d}"] = FieldSpec(
            type=str,
            description=f"DESC_MARKER_{i:02d}_VERBOSE_EXPLANATION",
            required=False,
        )
    cfg = SchemaConfig(
        name=f"wide_{num_fields}",
        fields=fields,
        compare_fields=list(fields.keys()),
    )
    _, output_model = create_all_models(cfg)
    return cfg, output_model


def test_f19_system_message_prefix_identical_across_agent_and_structured_output_nodes() -> None:
    """SystemMessage prefix must align identically across agent_node -> structured_output_node."""
    _, output_model = _make_marked_wide_schema(30)
    doc_text = (
        '<!-- document_id: doc_f19_1 -->\n\n'
        '<visual id="Table_1" type="table">\nTable 1\n> Summary\n</visual>\n'
    )
    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "finalize_evidence", "args": {"confirm": True}, "id": "tc1"}],
            )
        ],
        structured_responses=[output_model(records=[{"col_01": "val1"}])],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=2,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    graph.run(doc_text, doc_id="doc_f19_1", system_instruction="Extract domain records cleanly.")

    agent_calls = [c for c in llm.calls if c["mode"] == "agent"]
    struct_calls = [c for c in llm.calls if c["mode"] == "structured"]
    assert agent_calls and struct_calls

    agent_sys = agent_calls[0]["system_prefix"]
    struct_sys = struct_calls[0]["system_prefix"]
    assert agent_sys.startswith("Extract domain records cleanly.")
    assert struct_sys.startswith("Extract domain records cleanly.")
    # Prefix-cache alignment: structured_output SystemMessage shares exact prefix with agent_node
    # or vice versa (one is a strict prefix of / identical to the other)
    assert struct_sys.startswith(agent_sys) or agent_sys.startswith(struct_sys)


def test_f19_field_descriptions_excluded_from_agent_node_system_prompt() -> None:
    """agent_node SystemMessage must NOT bloat with 28-64 column field descriptions."""
    _, output_model = _make_marked_wide_schema(32)
    doc_text = (
        '<!-- document_id: doc_f19_2 -->\n\n'
        '<visual id="Table_1" type="table">\nTable 1\n> Summary\n</visual>\n'
    )
    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "finalize_evidence", "args": {"confirm": True}, "id": "tc1"}],
            )
        ],
        structured_responses=[output_model(records=[{"col_01": "v"}])],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=2,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    graph.run(doc_text, doc_id="doc_f19_2", system_instruction="Base instruction.")

    agent_sys = next(c["system_prefix"] for c in llm.calls if c["mode"] == "agent")
    for i in range(1, 33):
        assert f"DESC_MARKER_{i:02d}_VERBOSE_EXPLANATION" not in agent_sys


def test_f19_no_triple_schema_duplication_in_structured_output_messages() -> None:
    """Field descriptions must not be duplicated multiple times across structured messages."""
    _, output_model = _make_marked_wide_schema(30)
    llm = FakeChatModel(
        structured_responses=[output_model(records=[{"col_01": "v"}])],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    graph.run("Simple text.", doc_id="doc_f19_3", system_instruction="Base instruction.")

    struct_call = llm.calls[0]
    combined_prompt_text = "\n".join(
        str(m.content) for m in struct_call["messages"] if hasattr(m, "content")
    )
    # Schema descriptions are already conveyed via with_structured_output(output_model) JSON schema;
    # text prompt must not repeat each field description multiple times (0 or <=1 times).
    for i in range(1, 31):
        marker = f"DESC_MARKER_{i:02d}_VERBOSE_EXPLANATION"
        assert combined_prompt_text.count(marker) <= 1


def test_f19_system_message_stable_across_multiple_batched_calls() -> None:
    """SystemMessage prefix stays byte-for-byte identical across all batched structured calls."""
    _, output_model = _make_marked_wide_schema(28)
    llm = FakeChatModel(
        structured_responses=[
            output_model(records=[{"col_01": "A1"}]),
            output_model(records=[{"col_01": "A2"}]),
            output_model(records=[{"col_01": "A3"}]),
            output_model(records=[]),
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        structured_output_batch_size=1,
        max_structured_output_batches=10,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    graph.run("Rows A1, A2, A3.", doc_id="doc_f19_4", system_instruction="Consistent sys prefix.")

    prefixes = [c["system_prefix"] for c in llm.calls]
    assert len(prefixes) == 4
    assert len(set(prefixes)) == 1
    assert prefixes[0] != ""


def test_f19_wide_64_column_schema_agent_prompt_stays_compact(
    wide_schema_builder: Any,
) -> None:
    """With 64-column schema, agent_node prompt stays compact and omits field descriptions."""
    wide_spec = wide_schema_builder(64, include_complex=False)
    fields = {
        k: FieldSpec(
            type=str,
            description=f"UNIQUE_64COL_DESC_{k}",
            required=False,
        )
        for k in wide_spec["fields"]
    }
    _, _, output_model = _build_record_output_models("wide_64", fields=fields)
    doc_text = (
        '<!-- document_id: doc_f19_5 -->\n\n'
        '<visual id="Table_1" type="table">\nT1\n> metrics\n</visual>\n'
    )
    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "finalize_evidence", "args": {"confirm": True}, "id": "tc1"}],
            )
        ],
        structured_responses=[output_model(records=[{"record_id": "R1"}])],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=2,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    graph.run(doc_text, doc_id="doc_f19_5", system_instruction="Short system rule.")

    agent_sys = next(c["system_prefix"] for c in llm.calls if c["mode"] == "agent")
    assert "UNIQUE_64COL_DESC_attr_50" not in agent_sys
    assert len(agent_sys) < 4000


# ===========================================================================
# F20: is_markush_applicable & domain_reminder_sent Loop Prevention (5 tests)
# ===========================================================================


def test_f20_is_markush_applicable_false_on_non_markush_document() -> None:
    """Documents with R1/R2 prose or normal SMILES without dummy atoms must return False."""
    non_markush_doc = (
        "Synthesis of derivatives 1a-1d where R1 = Me, R2 = Cl.\n"
        "Reference scaffold benzene: c1ccccc1. Compound 1a was tested at 10 uM."
    )
    assert is_markush_applicable(non_markush_doc) is False


def test_f20_is_markush_applicable_true_on_genuine_markush_scaffold() -> None:
    """Documents containing genuine RDKit Markush attachment dummies [*:1] return True."""
    markush_doc = (
        "Core scaffold extracted from Scheme 1: `c1ccc([*:1])cc1[*:2]`.\n"
        "Substituents: 5a (R1=Me, R2=Cl)."
    )
    assert is_markush_applicable(markush_doc) is True


def test_f20_no_false_domain_reminder_loop_on_non_markush_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-Markush doc with assemble_markush_smiles declared must not trigger reminder loops."""
    _, _, output_model = _build_record_output_models(tools=["assemble_markush_smiles"])
    doc_dir = tmp_path / "ingestion" / "doc_nomarkush"
    doc_dir.mkdir(parents=True, exist_ok=True)

    doc_text = (
        '<!-- document_id: doc_nomarkush -->\n\n'
        '<visual id="Table_1" type="table">\nTable 1\n> Compounds 1a-1b\n</visual>\n\n'
        "Derivatives 1a (R1=Me) and 1b (R1=Et) without dummy SMILES."
    )
    fake_svc = SimpleNamespace(
        parse_visuals=lambda doc_id, visual_ids, target_hint=None: {
            "Table_1": VisualParseRecord(
                visual_id="Table_1",
                status="success",
                mode="single",
                rendered_markdown="| ID | R1 |\n| --- | --- |\n| 1a | Me |",
            )
        }
    )
    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "parse_visuals", "args": {"visual_ids": ["Table_1"]}, "id": "tc1"}
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "finalize_evidence", "args": {"confirm": True}, "id": "tc2"}],
            ),
        ],
        structured_responses=[
            output_model(records=[{"record_id": "1a", "entity_label": "1a", "value": "5"}])
        ],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        service=fake_svc,  # type: ignore[arg-type]
        ingestion_dir=tmp_path / "ingestion",
        max_tool_iterations=4,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run(doc_text, doc_id="doc_nomarkush")

    assert len(state["extracted_data"].records) == 1
    assert state.get("domain_reminder_sent", False) is False
    all_tool_msgs = [m for m in state["messages"] if getattr(m, "type", "") == "tool"]
    assert not any("ACTION REQUIRED" in str(m.content) for m in all_tool_msgs)
    assert 1 <= len([c for c in llm.calls if c["mode"] == "agent"]) <= 2


def test_f20_domain_reminder_sent_fires_at_most_once_when_markush_active(
    tmp_path: Path,
) -> None:
    """When Markush scaffold IS present, reminder fires once (domain_reminder_sent=True)."""
    _, _, output_model = _build_record_output_models(tools=["assemble_markush_smiles"])
    doc_text = (
        "<!-- document_id: doc_markush -->\n\n"
        "Core scaffold: `c1ccc([*:1])cc1` for compounds 1a, 1b."
    )
    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "finalize_evidence", "args": {"confirm": True}, "id": "tc1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "finalize_evidence", "args": {"confirm": True}, "id": "tc2"}],
            ),
        ],
        structured_responses=[
            output_model(records=[{"record_id": "1a", "entity_label": "1a"}])
        ],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        ingestion_dir=tmp_path / "ingestion",
        max_tool_iterations=5,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run(doc_text, doc_id="doc_markush")

    assert state.get("domain_reminder_sent") is True
    tool_msgs = [m for m in state["messages"] if getattr(m, "type", "") == "tool"]
    action_reminders = [m for m in tool_msgs if "ACTION REQUIRED" in str(m.content)]
    assert len(action_reminders) == 1
    assert len([c for c in llm.calls if c["mode"] == "agent"]) == 2


def test_f20_visual_reparse_not_triggered_falsely_after_completion(
    tmp_path: Path,
) -> None:
    """Completed visual must not be re-parsed when agent redundantly requests it again."""
    _, _, output_model = _build_record_output_models()
    parse_calls: List[List[str]] = []

    class _CountingService:
        def parse_visuals(
            self, doc_id: str, visual_ids: List[str], target_hint: Optional[str] = None
        ) -> Dict[str, VisualParseRecord]:
            parse_calls.append(list(visual_ids))
            return {
                "Fig_1": VisualParseRecord(
                    visual_id="Fig_1",
                    status="success",
                    mode="single",
                    rendered_markdown="| Cmpd | SMILES |\n| --- | --- |\n| 1 | c1ccccc1 |",
                )
            }

    doc_text = (
        '<!-- document_id: doc_vis_once -->\n\n'
        '<visual id="Fig_1" type="molecular_structure">\nFig 1\n> Compound 1\n</visual>\n'
    )
    llm = FakeChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "parse_visuals", "args": {"visual_ids": ["Fig_1"]}, "id": "tc1"}
                ],
            ),
            # Redundant duplicate request for Fig_1 should not re-invoke service
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "parse_visuals", "args": {"visual_ids": ["Fig_1"]}, "id": "tc2"}
                ],
            ),
        ],
        structured_responses=[output_model(records=[{"record_id": "1"}])],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        service=_CountingService(),  # type: ignore[arg-type]
        ingestion_dir=tmp_path / "ingestion",
        max_tool_iterations=4,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run(doc_text, doc_id="doc_vis_once")
    assert len(parse_calls) == 1
    assert len(state["extracted_data"].records) == 1


# ===========================================================================
# F21: Tool Dedup (tool, compound_id, component_role) & .12g Float Dedup (5 tests)
# ===========================================================================


def test_f21_tool_results_preserve_distinct_component_roles_for_same_compound_id() -> None:
    """Entries sharing (tool, compound_id) with distinct component_role must both survive."""
    state: Dict[str, Any] = {
        "tool_results": [
            {
                "tool": "resolve_iupac_to_smiles",
                "args": {},
                "output": json.dumps(
                    {
                        "resolved": [
                            {
                                "compound_id": "C1",
                                "component_role": "ligand",
                                "iupac_name": "pyridine",
                                "smiles": "c1ccncc1",
                            }
                        ]
                    }
                ),
            },
            {
                "tool": "resolve_iupac_to_smiles",
                "args": {},
                "output": json.dumps(
                    {
                        "resolved": [
                            {
                                "compound_id": "C1",
                                "component_role": "counterion",
                                "iupac_name": "perchlorate",
                                "smiles": "[O-]Cl(=O)(=O)=O",
                            }
                        ]
                    }
                ),
            },
        ]
    }
    section = ExtractionGraph._format_tool_results_section(state)  # type: ignore[arg-type]
    assert "c1ccncc1" in section
    assert "[O-]Cl(=O)(=O)=O" in section
    assert "ligand" in section
    assert "counterion" in section


def test_f21_tool_results_last_write_wins_overwrites_same_triple() -> None:
    """Identical (tool, compound_id, component_role) keeps only the latest entry."""
    state: Dict[str, Any] = {
        "tool_results": [
            {
                "tool": "assemble_markush_smiles",
                "args": {},
                "output": json.dumps(
                    {
                        "assembled": [
                            {
                                "compound_id": "C1",
                                "component_role": "ligand",
                                "smiles": "CCO",
                            }
                        ]
                    }
                ),
            },
            {
                "tool": "assemble_markush_smiles",
                "args": {},
                "output": json.dumps(
                    {
                        "assembled": [
                            {
                                "compound_id": "C1",
                                "component_role": "ligand",
                                "smiles": "c1ccccc1",
                            }
                        ]
                    }
                ),
            },
        ]
    }
    section = ExtractionGraph._format_tool_results_section(state)  # type: ignore[arg-type]
    assert "c1ccccc1" in section
    assert "CCO" not in section


def test_f21_tool_results_backward_compatible_without_component_role() -> None:
    """Without component_role, later result for (tool, compound_id) still supersedes earlier."""
    state: Dict[str, Any] = {
        "tool_results": [
            {
                "tool": "assemble_markush_smiles",
                "args": {},
                "output": json.dumps(
                    {"assembled": [{"compound_id": "C2", "smiles": "CCN"}]}
                ),
            },
            {
                "tool": "assemble_markush_smiles",
                "args": {},
                "output": json.dumps(
                    {"assembled": [{"compound_id": "C2", "smiles": "CCCl"}]}
                ),
            },
        ]
    }
    section = ExtractionGraph._format_tool_results_section(state)  # type: ignore[arg-type]
    assert "CCCl" in section
    assert "CCN" not in section


def test_f21_record_dedup_preserves_distinct_floats_within_12g_precision() -> None:
    """Scalar floats differing at the 11th significant digit must NOT collapse (.12g)."""
    _, _, output_model = _build_record_output_models(
        fields={
            "record_id": FieldSpec(type=str, required=False),
            "entity_label": FieldSpec(type=str, required=False),
            "ratio": FieldSpec(type=str, required=False),
        }
    )
    llm = FakeChatModel(
        structured_responses=[
            output_model(
                records=[
                    {
                        "record_id": "R1",
                        "entity_label": "X",
                        "ratio": "1.23456789012e-5",
                    },
                    {
                        "record_id": "R1",
                        "entity_label": "X",
                        "ratio": "1.23456789099e-5",
                    },
                ]
            )
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        enable_record_dedup=True,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("1.23456789012e-5 and 1.23456789099e-5.", doc_id="doc_f21_4")
    assert len(state["extracted_data"].records) == 2


def test_f21_record_dedup_collapses_exact_12g_equivalent_floats() -> None:
    """Identical numeric values in different string notations collapse under .12g dedup."""
    _, _, output_model = _build_record_output_models(
        fields={
            "record_id": FieldSpec(type=str, required=False),
            "entity_label": FieldSpec(type=str, required=False),
            "ratio": FieldSpec(type=str, required=False),
        }
    )
    llm = FakeChatModel(
        structured_responses=[
            output_model(
                records=[
                    {
                        "record_id": "R1",
                        "entity_label": "X",
                        "ratio": "0.0000123456789012",
                    },
                    {
                        "record_id": "R1",
                        "entity_label": "X",
                        "ratio": "1.23456789012e-5",
                    },
                ]
            )
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        enable_record_dedup=True,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("0.0000123456789012.", doc_id="doc_f21_5")
    assert len(state["extracted_data"].records) == 1


# ===========================================================================
# F22: Batched Field-Level Repair in _attempt_local_record_repair (5 tests)
# ===========================================================================


def _build_validated_chem_output_model() -> tuple[Type[BaseModel], Type[BaseModel]]:
    """Build a 5-field schema with smiles + numeric_quantity validators (on_error='retry')."""
    fields = {
        "record_id": FieldSpec(type=str, required=False),
        "entity_label": FieldSpec(type=str, required=False),
        "smiles": FieldSpec(
            type=str,
            required=False,
            validators=[{"name": "smiles", "on_error": "retry"}],
        ),
        "value": FieldSpec(
            type=str,
            required=False,
            validators=[{"name": "numeric_quantity", "on_error": "retry"}],
        ),
        "unit": FieldSpec(type=str, required=False),
    }
    _, rec_cls, out_cls = _build_record_output_models("chem_repair", fields=fields)
    return rec_cls, out_cls


def _repair_response_handler(
    patch_by_index: Dict[int, Dict[str, Any]],
) -> Any:
    """Build a FakeChatModel structured_handler for full-record or field-level repair schemas."""

    def _handle(messages: Any, *, schema: Any, kwargs: Any) -> Any:
        _ = (messages, kwargs)
        schema_json = schema.model_json_schema()
        props = schema_json.get("properties", {})
        repairs_prop = props.get("repairs") or {}
        defs = schema_json.get("$defs", {})

        # Inspect patch item structure dynamically so both record-patch and field-patch schemas work
        item_props: Dict[str, Any] = {}
        items_ref = repairs_prop.get("items", {})
        if "$ref" in items_ref:
            def_name = items_ref["$ref"].split("/")[-1]
            item_props = defs.get(def_name, {}).get("properties", {})

        repairs_payload: List[Dict[str, Any]] = []
        if "record" in item_props:
            for idx, rec_patch in patch_by_index.items():
                repairs_payload.append({"index": idx, "record": rec_patch})
        elif "field_patches" in item_props or "patches" in item_props or "fields" in item_props:
            key = (
                "field_patches"
                if "field_patches" in item_props
                else ("patches" if "patches" in item_props else "fields")
            )
            for idx, rec_patch in patch_by_index.items():
                repairs_payload.append({"index": idx, key: rec_patch})
        else:
            # Flat patch-item schema with index + field_name/value or direct field columns
            if "field_name" in item_props and "value" in item_props:
                for idx, rec_patch in patch_by_index.items():
                    for f_name, f_val in rec_patch.items():
                        repairs_payload.append(
                            {"index": idx, "field_name": f_name, "value": f_val}
                        )
            else:
                for idx, rec_patch in patch_by_index.items():
                    repairs_payload.append({"index": idx, **rec_patch})

        return schema.model_validate({"repairs": repairs_payload})

    return _handle


def test_f22_batched_field_repair_fixes_multiple_failed_records_in_one_call() -> None:
    """Two failing records out of six are repaired together in a single batched repair call."""
    _, out_cls = _build_validated_chem_output_model()
    initial_records = [
        {"record_id": "R0", "entity_label": "A", "smiles": "CCO", "value": "1.0", "unit": "uM"},
        {
            "record_id": "R1",
            "entity_label": "B",
            "smiles": "INVALID((",
            "value": "2.0",
            "unit": "uM",
        },
        {"record_id": "R2", "entity_label": "C", "smiles": "CCC", "value": "3.0", "unit": "uM"},
        {"record_id": "R3", "entity_label": "D", "smiles": "CCCN", "value": "4.0", "unit": "uM"},
        {
            "record_id": "R4",
            "entity_label": "E",
            "smiles": "BAD_SMILES!!",
            "value": "5.0",
            "unit": "uM",
        },
        {
            "record_id": "R5",
            "entity_label": "F",
            "smiles": "c1ccccc1",
            "value": "6.0",
            "unit": "uM",
        },
    ]
    main_llm = FakeChatModel(structured_responses=[out_cls(records=initial_records)])
    repair_llm = FakeChatModel(
        structured_handler=_repair_response_handler(
            {
                1: {
                    "record_id": "R1",
                    "entity_label": "B",
                    "smiles": "CCCO",
                    "value": "2.0",
                    "unit": "uM",
                },
                4: {
                    "record_id": "R4",
                    "entity_label": "E",
                    "smiles": "CCCCO",
                    "value": "5.0",
                    "unit": "uM",
                },
            }
        )
    )
    graph = ExtractionGraph(
        llm=main_llm,
        repair_llm=repair_llm,
        output_model=out_cls,
        max_tool_iterations=0,
        enable_sanity_checks=True,
        enable_field_validators=True,
        retry_delay=0.0,
    )
    state = graph.run(
        "A CCO 1.0; B CCCO 2.0; C CCC 3.0; D CCCN 4.0; E CCCCO 5.0; F c1ccccc1 6.0 uM.",
        doc_id="doc_f22_1",
    )
    repaired = state["extracted_data"].records
    assert len(repaired) == 6
    assert repaired[1].smiles == "CCCO"
    assert repaired[4].smiles == "CCCCO"
    assert len(repair_llm.calls) == 1
    assert len(main_llm.calls) == 1


def test_f22_batched_field_repair_preserves_unfailed_fields_on_repaired_records() -> None:
    """Field-level repair updates only failing fields and preserves valid fields on that record."""
    _, out_cls = _build_validated_chem_output_model()
    initial_records = [
        {"record_id": "R0", "entity_label": "A", "smiles": "CCO", "value": "1.0", "unit": "uM"},
        {
            "record_id": "R1_KEEP",
            "entity_label": "B_KEEP",
            "smiles": "BROKEN(",
            "value": "2.5",
            "unit": "nM",
        },
        {"record_id": "R2", "entity_label": "C", "smiles": "CCC", "value": "3.0", "unit": "uM"},
        {"record_id": "R3", "entity_label": "D", "smiles": "CCCN", "value": "4.0", "unit": "uM"},
    ]
    main_llm = FakeChatModel(structured_responses=[out_cls(records=initial_records)])

    def _field_only_handler(messages: Any, *, schema: Any, kwargs: Any) -> Any:
        schema_json = schema.model_json_schema()
        defs = schema_json.get("$defs", {})
        # Assert M4 field-level repair schema does NOT ask LLM to regenerate valid fields like unit
        repairs_ref = schema_json["properties"]["repairs"]["items"].get("$ref", "")
        item_def = defs.get(repairs_ref.split("/")[-1], {})
        item_props = item_def.get("properties", {})
        assert "record" not in item_props, (
            "F22 requires field-level repair schema rather than full record regeneration"
        )
        return _repair_response_handler({1: {"smiles": "c1ccncc1"}})(
            messages, schema=schema, kwargs=kwargs
        )

    repair_llm = FakeChatModel(structured_handler=_field_only_handler)
    graph = ExtractionGraph(
        llm=main_llm,
        repair_llm=repair_llm,
        output_model=out_cls,
        max_tool_iterations=0,
        enable_sanity_checks=True,
        enable_field_validators=True,
        retry_delay=0.0,
    )
    state = graph.run(
        "A CCO 1.0 uM; B_KEEP c1ccncc1 2.5 nM; C CCC 3.0 uM; D CCCN 4.0 uM.",
        doc_id="doc_f22_2",
    )
    rec1 = state["extracted_data"].records[1]
    assert rec1.smiles == "c1ccncc1"
    assert rec1.record_id == "R1_KEEP"
    assert rec1.entity_label == "B_KEEP"
    assert rec1.value == "2.5"
    assert rec1.unit == "nM"


def test_f22_batched_field_repair_handles_multiple_failed_fields_on_same_record() -> None:
    """When one record has two invalid fields (smiles & value), both are repaired in batch."""
    _, out_cls = _build_validated_chem_output_model()
    initial_records = [
        {"record_id": "R0", "entity_label": "A", "smiles": "CCO", "value": "1.0", "unit": "uM"},
        {
            "record_id": "R1",
            "entity_label": "B",
            "smiles": "BAD(",
            "value": "not_a_number",
            "unit": "nM",
        },
        {"record_id": "R2", "entity_label": "C", "smiles": "CCC", "value": "3.0", "unit": "uM"},
        {"record_id": "R3", "entity_label": "D", "smiles": "CCCN", "value": "4.0", "unit": "uM"},
    ]
    main_llm = FakeChatModel(structured_responses=[out_cls(records=initial_records)])
    repair_llm = FakeChatModel(
        structured_handler=_repair_response_handler(
            {
                1: {
                    "record_id": "R1",
                    "entity_label": "B",
                    "smiles": "CCCC",
                    "value": "2.2",
                    "unit": "nM",
                }
            }
        )
    )
    graph = ExtractionGraph(
        llm=main_llm,
        repair_llm=repair_llm,
        output_model=out_cls,
        max_tool_iterations=0,
        enable_sanity_checks=True,
        enable_field_validators=True,
        retry_delay=0.0,
    )
    state = graph.run(
        "A CCO 1.0; B CCCC 2.2 nM; C CCC 3.0; D CCCN 4.0 uM.",
        doc_id="doc_f22_3",
    )
    rec1 = state["extracted_data"].records[1]
    assert rec1.smiles == "CCCC"
    assert rec1.value == "2.2"
    assert rec1.unit == "nM"


def test_f22_batched_field_repair_uses_dedicated_repair_llm() -> None:
    """Local record repair routes exclusively to repair_llm when provided."""
    _, out_cls = _build_validated_chem_output_model()
    initial_records = [
        {"record_id": "R0", "entity_label": "A", "smiles": "CCO", "value": "1.0", "unit": "uM"},
        {
            "record_id": "R1",
            "entity_label": "B",
            "smiles": "INVALID(",
            "value": "2.0",
            "unit": "uM",
        },
        {"record_id": "R2", "entity_label": "C", "smiles": "CCC", "value": "3.0", "unit": "uM"},
        {"record_id": "R3", "entity_label": "D", "smiles": "CCCN", "value": "4.0", "unit": "uM"},
        {"record_id": "R4", "entity_label": "E", "smiles": "BAD(", "value": "5.0", "unit": "uM"},
        {
            "record_id": "R5",
            "entity_label": "F",
            "smiles": "c1ccccc1",
            "value": "6.0",
            "unit": "uM",
        },
    ]
    main_llm = FakeChatModel(structured_responses=[out_cls(records=initial_records)])
    repair_llm = FakeChatModel(
        structured_handler=_repair_response_handler(
            {
                1: {
                    "record_id": "R1",
                    "entity_label": "B",
                    "smiles": "CCCO",
                    "value": "2.0",
                    "unit": "uM",
                },
                4: {
                    "record_id": "R4",
                    "entity_label": "E",
                    "smiles": "CCCCO",
                    "value": "5.0",
                    "unit": "uM",
                },
            }
        )
    )
    graph = ExtractionGraph(
        llm=main_llm,
        repair_llm=repair_llm,
        output_model=out_cls,
        max_tool_iterations=0,
        enable_sanity_checks=True,
        enable_field_validators=True,
        retry_delay=0.0,
    )
    graph.run(
        "A CCO 1.0; B CCCO 2.0; C CCC 3.0; D CCCN 4.0; E CCCCO 5.0; F c1ccccc1 6.0 uM.",
        doc_id="doc_f22_4",
    )
    assert len(main_llm.calls) == 1
    assert len(repair_llm.calls) == 1


def test_f22_batched_field_repair_does_not_degrade_valid_records_on_partial_patch() -> None:
    """Valid records in the batch remain unaltered after repairing failing records."""
    _, out_cls = _build_validated_chem_output_model()
    initial_records = [
        {"record_id": "R0", "entity_label": "A", "smiles": "CCO", "value": "1.0", "unit": "uM"},
        {"record_id": "R1", "entity_label": "B", "smiles": "BAD(", "value": "2.0", "unit": "uM"},
        {"record_id": "R2", "entity_label": "C", "smiles": "CCC", "value": "3.0", "unit": "uM"},
        {"record_id": "R3", "entity_label": "D", "smiles": "CCCN", "value": "4.0", "unit": "uM"},
    ]
    main_llm = FakeChatModel(structured_responses=[out_cls(records=initial_records)])
    repair_llm = FakeChatModel(
        structured_handler=_repair_response_handler(
            {
                1: {
                    "record_id": "R1",
                    "entity_label": "B",
                    "smiles": "CCCO",
                    "value": "2.0",
                    "unit": "uM",
                }
            }
        )
    )
    graph = ExtractionGraph(
        llm=main_llm,
        repair_llm=repair_llm,
        output_model=out_cls,
        max_tool_iterations=0,
        enable_sanity_checks=True,
        enable_field_validators=True,
        retry_delay=0.0,
    )
    state = graph.run(
        "A CCO 1.0; B CCCO 2.0; C CCC 3.0; D CCCN 4.0 uM.",
        doc_id="doc_f22_5",
    )
    recs = state["extracted_data"].records
    assert [r.model_dump() for r in (recs[0], recs[2], recs[3])] == [
        initial_records[0],
        initial_records[2],
        initial_records[3],
    ]


# ===========================================================================
# F25: Extraction Basket 3 Cleanup (5 tests)
# ===========================================================================


def test_f25_extraction_execution_config_wires_agent_llm_and_repair_llm_to_graph(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ExtractionExecutionConfig agent_llm & repair_llm must wire into UniversalExtractor graph."""
    _, output_model = _build_record_output_models()[1:]
    sig_cls = _make_dspy_signature(output_model)

    cfg_dir, settings = _load_ingestion_cfg(
        tmp_path,
        extra_extraction={
            "extraction": {
                "execution": {
                    "agent_llm": {
                        "provider": "api",
                        "model": "mock-agent-node",
                        "api": {"max_tokens": 4096, "base_url": "http://127.0.0.1:1/v1"},
                    },
                    "repair_llm": {
                        "provider": "api",
                        "model": "mock-repair-node",
                        "api": {"max_tokens": 4096, "base_url": "http://127.0.0.1:1/v1"},
                    },
                }
            }
        },
    )
    assert settings.extraction.execution.agent_llm is not None
    assert settings.extraction.execution.repair_llm is not None

    created_models: Dict[str, FakeChatModel] = {}

    def _fake_create_chat_model(llm_cfg: Any, **_kwargs: Any) -> FakeChatModel:
        m_name = getattr(llm_cfg, "model", "unknown")
        fake = FakeChatModel(model_name=m_name, model=m_name)
        created_models[m_name] = fake
        return fake

    monkeypatch.setattr("ae.core.llm.factory.create_chat_model", _fake_create_chat_model)
    monkeypatch.setattr("ae.extraction.client.create_chat_model", _fake_create_chat_model)
    monkeypatch.setattr(
        "ae.extraction.agent.create_chat_model", _fake_create_chat_model, raising=False
    )

    client = ExtractionClient.from_settings(settings)
    extractor = UniversalExtractor(
        signature_class=sig_cls,
        client=client,
        config_path=cfg_dir,
    )
    graph = extractor._get_or_create_graph()
    assert graph is not None
    assert graph.agent_llm is not None
    assert graph.repair_llm is not None
    assert getattr(graph.agent_llm, "model", None) == "mock-agent-node"
    assert getattr(graph.repair_llm, "model", None) == "mock-repair-node"


def test_f25_extraction_graph_routes_agent_and_repair_calls_to_distinct_llms() -> None:
    """ExtractionGraph routes agent_node -> agent_llm, structured -> llm, repair -> repair_llm."""
    _, out_cls = _build_validated_chem_output_model()
    agent_llm = FakeChatModel(
        model_name="agent-only",
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "finalize_evidence", "args": {"confirm": True}, "id": "tc1"}],
            )
        ],
    )
    main_llm = FakeChatModel(
        model_name="main-structured",
        structured_responses=[
            out_cls(
                records=[
                    {
                        "record_id": "R0",
                        "entity_label": "A",
                        "smiles": "CCO",
                        "value": "1.0",
                        "unit": "uM",
                    },
                    {
                        "record_id": "R1",
                        "entity_label": "B",
                        "smiles": "INVALID(",
                        "value": "2.0",
                        "unit": "uM",
                    },
                    {
                        "record_id": "R2",
                        "entity_label": "C",
                        "smiles": "CCC",
                        "value": "3.0",
                        "unit": "uM",
                    },
                    {
                        "record_id": "R3",
                        "entity_label": "D",
                        "smiles": "CCCN",
                        "value": "4.0",
                        "unit": "uM",
                    },
                ]
            )
        ],
    )
    repair_llm = FakeChatModel(
        model_name="repair-only",
        structured_handler=_repair_response_handler(
            {
                1: {
                    "record_id": "R1",
                    "entity_label": "B",
                    "smiles": "CCCO",
                    "value": "2.0",
                    "unit": "uM",
                }
            }
        ),
    )

    doc_text = (
        '<!-- document_id: doc_f25_2 -->\n\n'
        '<visual id="Table_1" type="table">\nTable 1\n> Summary\n</visual>\n\n'
        "A CCO 1.0; B CCCO 2.0; C CCC 3.0; D CCCN 4.0 uM."
    )
    graph = ExtractionGraph(
        llm=main_llm,
        agent_llm=agent_llm,
        repair_llm=repair_llm,
        output_model=out_cls,
        max_tool_iterations=2,
        enable_sanity_checks=True,
        enable_field_validators=True,
        retry_delay=0.0,
    )
    state = graph.run(doc_text, doc_id="doc_f25_2")
    assert state["extracted_data"].records[1].smiles == "CCCO"
    assert len(agent_llm.calls) == 1
    assert len(main_llm.calls) == 1
    assert len(repair_llm.calls) == 1


def test_f25_extraction_cli_no_hardcoded_research_experiments_history_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ae.extraction.cli must not hardcode research/experiments/_runtime history_dir."""
    cli_src = (REPO_ROOT / "src" / "ae" / "extraction" / "cli.py").read_text(encoding="utf-8")
    assert "research/experiments/_runtime" not in cli_src

    cfg_dir, settings = _load_ingestion_cfg(
        tmp_path,
        extra_extraction={"extraction": {"execution": {"save_llm_history": True}}},
    )
    ing_doc_dir = settings.paths.ingestion_dir / "doc_cli"
    ing_doc_dir.mkdir(parents=True, exist_ok=True)
    (ing_doc_dir / "doc_cli.md").write_text("<!-- document_id: doc_cli -->\n\nTest.", "utf-8")

    recorded_history_dirs: List[Path] = []

    class _FakeClient:
        def __init__(self) -> None:
            self.config_path = cfg_dir
            self.extraction_config = settings.extraction
            self.history_recorder = None

        def configure_dspy(self) -> None:
            return None

        def start_history_session(self, output_dir: Path, timestamp: Optional[str] = None) -> Path:
            recorded_history_dirs.append(Path(output_dir))
            return Path(output_dir) / "extraction.jsonl"

        def save_history(self, output_dir: Path, timestamp: Optional[str] = None) -> int:
            recorded_history_dirs.append(Path(output_dir))
            return 0

    monkeypatch.setattr(
        "ae.extraction.client.ExtractionClient.from_settings", lambda _s: _FakeClient()
    )
    monkeypatch.setattr(
        "ae.extraction.cli.BatchExtractionUseCase.execute",
        lambda self, req: SimpleNamespace(
            success=True,
            extractions_saved=1,
            total_documents=1,
            failed_documents=0,
            output_dir=req.output_dir,
            error_message=None,
        ),
    )

    rc = extract_command(["--config", str(cfg_dir), "--agent", "auto"])
    assert rc == 0
    assert recorded_history_dirs
    for h_dir in recorded_history_dirs:
        assert "research/experiments/_runtime" not in str(h_dir)
        assert str(tmp_path) in str(h_dir.resolve())


def test_f25_dead_structured_output_fast_path_removed() -> None:
    """Dead unreachable JSON fast-path in _structured_output_node must be cleaned up."""
    graph_src = (REPO_ROOT / "src" / "ae" / "extraction" / "graph.py").read_text(encoding="utf-8")
    tree = ast.parse(graph_src)
    method_src = ""
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_structured_output_node":
            method_src = ast.get_source_segment(graph_src, node) or ""
            break
    assert method_src, "_structured_output_node not found"
    assert 'startswith("{")' not in method_src

    _, _, output_model = _build_record_output_models()
    # Even if agent_node returns JSON-looking text, structured_output_node calls structured LLM
    llm = FakeChatModel(
        responses=[
            AIMessage(content=output_model(records=[{"record_id": "BYPASS"}]).model_dump_json())
        ],
        structured_responses=[output_model(records=[{"record_id": "PROPER"}])],
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=2,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    doc_text = (
        '<!-- document_id: doc_f25_4 -->\n\n'
        '<visual id="Table_1" type="table">\nT1\n> info\n</visual>\n'
    )
    state = graph.run(doc_text, doc_id="doc_f25_4")
    assert [r.record_id for r in state["extracted_data"].records] == ["PROPER"]
    assert any(c["mode"] == "structured" for c in llm.calls)


def test_f25_universal_extractor_accepts_default_none_agent_and_repair_llms(
    tmp_path: Path,
) -> None:
    """Default agent_llm=None & repair_llm=None still wires UniversalExtractor cleanly."""
    _, _, output_model = _build_record_output_models()
    sig_cls = _make_dspy_signature(output_model)
    cfg_dir, settings = _load_ingestion_cfg(tmp_path)

    chat_model = FakeChatModel(
        structured_responses=[output_model(records=[{"record_id": "R1"}])]
    )
    extractor = UniversalExtractor(
        signature_class=sig_cls,
        chat_model=chat_model,
        ingestion_dir=settings.paths.ingestion_dir,
        config_path=cfg_dir,
    )
    pred = extractor.forward("Simple R1 text.")
    assert pred.extracted_data.records[0].record_id == "R1"
    graph = extractor._get_or_create_graph()
    assert graph is not None
    assert graph.agent_llm is None
    assert graph.repair_llm is None


# ===========================================================================
# F26: R7 "Do Not Touch" + Basket 1A Safety Invariants (6 tests)
# ===========================================================================


def test_f26_two_contour_lazy_ingestion_preserves_inline_pdf_merge_t3_t4_and_adaptive_thinking(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two-contour lazy ingestion keeps inline_pdf, merge_t3_t4, and adaptive_table_thinking."""
    _, settings = _load_ingestion_cfg(tmp_path)
    assert settings.ingestion.execution.use_inline_pdf is True
    assert settings.ingestion.execution.merge_t3_t4 is True
    assert settings.ingestion.execution.adaptive_table_thinking is True

    pdf_path = build_synthetic_pdf(
        tmp_path / "data" / "raw" / "pdf" / "doc_r7_ing.pdf",
        ["Page 1 Table 1", "Page 2 Scheme 1"],
    )
    doc_name = pdf_path.stem

    def _parse_text_handler(*, contents: Any, **_: Any) -> str:
        prompt_txt = " ".join(str(c) for c in contents)
        if "physical page 2" in prompt_txt:
            return '# P2\n\n<visual id="Scheme_1">\nScheme 1\n</visual>\n'
        return '# P1\n\n<visual id="Table_1">\nTable 1\n</visual>\n'

    def _localize_handler(*, contents: Any, **_: Any) -> PageLocalization:
        prompt_txt = " ".join(str(c) for c in contents)
        if "Page 2" in prompt_txt or "page 2" in prompt_txt.lower():
            return PageLocalization(
                page=2,
                boxes=[VisualBox(id="Scheme_1", box_2d=[100, 100, 500, 500], found=True)],
            )
        return PageLocalization(
            page=1,
            boxes=[VisualBox(id="Table_1", box_2d=[100, 100, 500, 500], found=True)],
        )

    def _decompose_handler(*, contents: Any, **_: Any) -> VisualDecomposition:
        prompt_txt = str(contents[-1]) if contents else ""
        if "Composite figure" in prompt_txt:
            return VisualDecomposition(
                mode="composite",
                composition_template='<element id="elem_1" />',
                elements=[
                    ElementManifestItem(
                        element_id="elem_1",
                        type="table",
                        page_index=0,
                        label="Panel A",
                        description="Sub-table",
                        box_2d=[100, 100, 800, 800],
                    )
                ],
            )
        return VisualDecomposition(mode="single", single_type="table")

    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "parse_text": _parse_text_handler,
            "classify": Manifest(
                visuals=[
                    ManifestVisual(
                        id="Table_1",
                        type="table",
                        pages=[1],
                        description="Single-page table",
                    ),
                    ManifestVisual(
                        id="Scheme_1",
                        type="mixed",
                        pages=[2],
                        description="Composite figure",
                    ),
                ],
                discarded_ids=[],
            ),
            "localize_visuals": _localize_handler,
            "decompose": _decompose_handler,
            "parse_table": TableParseResult(
                table_format="markdown",
                headers=["A"],
                table_body="| A |\n| --- |\n| 1 |",
            ),
        },
    )

    parser = GeminiParser(settings.ingestion)
    parser._client = fake_client
    md = parser.parse(pdf_path)
    assert '<visual id="Table_1" type="table">' in md
    # Inline PDF contour: zero files.upload calls
    assert fake_client._client.files.uploaded == []

    service = VisualParsingService(
        config=settings.ingestion,
        pdf_dir=pdf_path.parent,
        ingestion_dir=settings.paths.ingestion_dir,
    )
    service._client = fake_client
    recs = service.parse_visuals(doc_name, ["Table_1", "Scheme_1"])
    assert recs["Table_1"].status == "success"
    assert recs["Scheme_1"].status == "success"

    # adaptive_table_thinking: single-page Table_1 (configured 'medium') downgraded to 'low'
    table_calls = [c for c in fake_client.recorded_calls if c["stage_name"] == "parse_table"]
    assert any(c.get("thinking_level") == "low" for c in table_calls)

    # merge_t3_t4: T4 localize_elements skipped when T3 supplied box_2d
    artifacts = ArtifactManager(
        doc_name,
        base_dir=settings.paths.ingestion_dir,
        parse_visuals_subdir=settings.ingestion.execution.parse_visuals_subdir,
    )
    summary = PipelineSummary.model_validate(artifacts.load_json(artifacts.summary_json_path))
    assert summary.t4_skipped_calls >= 1


def test_f26_silent_error_guard_and_attachment_point_type_preserved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Silent-Error Guard retries at temp>=0.5, and AttachmentPoint.attachment_type works."""
    ap_ring = AttachmentPoint(
        placeholder="[*:1]", variable="R1", attachment_type="ring_variable"
    )
    ap_atom = AttachmentPoint(placeholder="[*:2]", variable="R2")
    assert ap_ring.attachment_type == "ring_variable"
    assert ap_atom.attachment_type == "atom"

    _, settings = _load_ingestion_cfg(tmp_path)
    crop_path = tmp_path / "crop.png"
    Image.new("RGB", (32, 32), "white").save(crop_path)
    visual = ManifestVisual(id="Table_1", type="table", pages=[1], description="Table 1")

    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "parse_table": [
                # First response triggers silent error guard (empty content with status='success')
                TableParseResult(status="success", table_body="", content=""),
                TableParseResult(
                    status="success",
                    table_format="markdown",
                    headers=["Col"],
                    table_body="| Col |\n| --- |\n| ok |",
                ),
            ]
        },
    )
    with fake_client.doc_scope("doc_guard"):
        res = parse_single_visual(
            fake_client,
            visual,
            [crop_path],
            "Table 1",
            settings.ingestion,
            doc_id="doc_guard",
        )
    assert res.status == "success"
    assert "ok" in res.content
    calls = fake_client.recorded_calls
    assert len(calls) == 2
    assert float(calls[1]["temperature"]) >= 0.5
    assert fake_client.get_scope_counters("doc_guard").get("silent_error_retries", 0) == 1


def test_f26_enable_record_dedup_uses_standardize_mol_without_get_parent_mol() -> None:
    """Record dedup canonicalizes via standardize_mol (collapses isomers) without get_parent_mol."""
    pytest.importorskip("rdkit")
    _, _, output_model = _build_record_output_models(
        fields={
            "record_id": FieldSpec(type=str, required=False),
            "smiles": FieldSpec(type=str, required=False),
            "value": FieldSpec(type=str, required=False),
        }
    )
    llm = FakeChatModel(
        structured_responses=[
            output_model(
                records=[
                    # Same parent molecule written in two SMILES orders -> must collapse to 1
                    {"record_id": "R1", "smiles": "c1ccccc1C(=O)O", "value": "10"},
                    {"record_id": "R1", "smiles": "O=C(O)c1ccccc1", "value": "10"},
                    # Salt form must NOT collapse into parent (proves no get_parent_mol!)
                    {"record_id": "R1", "smiles": "c1ccccc1C(=O)O.Cl", "value": "10"},
                ]
            )
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        enable_record_dedup=True,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    state = graph.run("Benzoic acid and HCl salt.", doc_id="doc_f26_dedup")
    recs = state["extracted_data"].records
    assert len(recs) == 2


def test_f26_separate_client_and_graph_retries_with_use_streaming_true(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ExtractionClient sets max_retries=1 on ChatModel while ExtractionGraph owns retry loop."""
    _, settings = _load_ingestion_cfg(tmp_path)
    seen_client_kwargs: List[Dict[str, Any]] = []

    def _capture_create_chat(llm_cfg: Any, **kwargs: Any) -> FakeChatModel:
        seen_client_kwargs.append(dict(kwargs))
        return FakeChatModel(model_name="captured")

    monkeypatch.setattr("ae.extraction.client.create_chat_model", _capture_create_chat)
    ext_client = ExtractionClient.from_settings(settings)
    ext_client.get_chat_model()
    assert seen_client_kwargs and seen_client_kwargs[0].get("max_retries") == 1

    # Now verify ExtractionGraph retries via streaming when use_streaming=True
    _, _, output_model = _build_record_output_models()
    llm = FakeChatModel(
        structured_responses=[
            TimeoutError("transient stream timeout"),
            output_model(records=[{"record_id": "R1", "value": "42", "unit": "mg"}]),
        ]
    )
    graph = ExtractionGraph(
        llm=llm,
        output_model=output_model,
        max_tool_iterations=0,
        max_retries=2,
        retry_delay=0.0,
        use_streaming=True,
        enable_sanity_checks=False,
    )
    state = graph.run("R1 42 mg.", doc_id="doc_f26_retry")
    assert len(state["extracted_data"].records) == 1
    assert len(llm.calls) == 2


def test_f26_py2opsin_core_contains_no_edta_dota_hardcoded_dictionaries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """py2opsin core must not hardcode EDTA/DOTA fallback dictionaries."""
    ctrl = install_fake_py2opsin(monkeypatch, mapping={})
    res = resolve_iupac_batch(iupac_names=["EDTA", "DOTA"])
    assert res["resolved"] == []
    assert len(res["errors"]) == 2
    assert len(ctrl.calls) == 1
    assert set(ctrl.calls[0]["names"]) == {"EDTA", "DOTA"}

    # Ensure source code of domain_tools/chemistry.py has no hardcoded EDTA/DOTA SMILES dict
    chem_src = (
        REPO_ROOT / "src" / "ae" / "core" / "schema" / "domain_tools" / "chemistry.py"
    ).read_text(encoding="utf-8")
    assert '"EDTA":' not in chem_src
    assert '"DOTA":' not in chem_src
    # Clean up sys.modules["py2opsin"] explicitly if needed (monkeypatch handles it too)
    assert "py2opsin" in sys.modules


def test_f26_check_cross_visual_label_consistency_preserves_unrequested_cached_disk_visuals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Basket 1A read-only safety: cross-visual conflict must NOT alter unrequested disk caches."""
    pytest.importorskip("rdkit")
    # Unit-level check of check_cross_visual_label_consistency flagging
    ent_a = ChemicalEntity(label="Cmpd 4-32", smiles="c1ccccc1")
    ent_b = ChemicalEntity(label="Cmpd 4-32", smiles="c1ccncc1")
    flagged = check_cross_visual_label_consistency({"Visual_A": [ent_a], "Visual_B": [ent_b]})
    assert flagged == {"Visual_A", "Visual_B"}
    assert ent_a.provenance_status == "mismatch_flagged"
    assert ent_b.provenance_status == "mismatch_flagged"

    # End-to-end VisualParsingService safety: unrequested Visual_A on disk remains untouched
    _, settings = _load_ingestion_cfg(tmp_path)
    pdf_path = build_synthetic_pdf(
        tmp_path / "data" / "raw" / "pdf" / "doc_1a.pdf",
        ["Visual A and Visual B"],
    )
    doc_name = pdf_path.stem
    artifacts = ArtifactManager(
        doc_name,
        base_dir=settings.paths.ingestion_dir,
        parse_visuals_subdir=settings.ingestion.execution.parse_visuals_subdir,
    )

    vis_a = ManifestVisual(
        id="Visual_A", type="molecular_structure", pages=[1], description="Cmpd 4-32 benzene"
    )
    vis_b = ManifestVisual(
        id="Visual_B", type="molecular_structure", pages=[1], description="Cmpd 4-32 pyridine"
    )
    vis_a_md = "| **Cmpd 4-32** | `c1ccccc1` |"
    doc_md_initial = (
        f"<!-- document_id: {doc_name} -->\n\n"
        f'<visual id="Visual_A" type="molecular_structure">\n{vis_a_md}\n</visual>\n\n'
        f'<visual id="Visual_B" type="molecular_structure">\nScheme B\n> Cmpd 4-32\n</visual>\n'
    )
    artifacts.save_text(artifacts.text_md_path, doc_md_initial)
    artifacts.save_text(artifacts.document_md_path, doc_md_initial)
    artifacts.save_json(
        artifacts.placeholders_json_path,
        [
            {"id": "Visual_A", "caption": "", "page": 1, "original_tag": ""},
            {"id": "Visual_B", "caption": "Scheme B", "page": 1, "original_tag": ""},
        ],
    )
    artifacts.save_json(artifacts.manifest_json_path, Manifest(visuals=[vis_a, vis_b]))
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1,
            boxes=[
                VisualBox(id="Visual_A", box_2d=[50, 50, 300, 300], found=True),
                VisualBox(id="Visual_B", box_2d=[350, 50, 600, 300], found=True),
            ],
        ),
    )
    artifacts.save_json(artifacts.summary_json_path, PipelineSummary(total_manifest_visuals=2))

    # Pre-seed Visual_A on disk
    vis_a_rec = VisualParseRecord(
        visual_id="Visual_A",
        status="success",
        mode="single",
        rendered_markdown=vis_a_md,
    )
    vis_a_cache_path = artifacts.parsed_visuals_dir / "Visual_A.json"
    artifacts.save_json(vis_a_cache_path, vis_a_rec)
    vis_a_raw_before = vis_a_cache_path.read_text(encoding="utf-8")

    fake_client = make_fake_gemini_client(
        monkeypatch,
        settings.ingestion,
        handlers={
            "decompose": VisualDecomposition(mode="single", single_type="molecular_structure"),
            "parse_molecular_structure": MolecularParseResult(
                entities=[ChemicalEntity(label="Cmpd 4-32", smiles="c1ccncc1")]
            ),
        },
    )
    service = VisualParsingService(
        config=settings.ingestion,
        pdf_dir=pdf_path.parent,
        ingestion_dir=settings.paths.ingestion_dir,
    )
    service._client = fake_client
    _seed_valid_stage34_metas(
        artifacts,
        settings.ingestion,
        visual_domain_profile=service.visual_domain_profile,
    )
    recs = service.parse_visuals(doc_name, ["Visual_B"])

    assert "Visual_B" in recs
    assert "mismatch_flagged" in recs["Visual_B"].rendered_markdown
    # Unrequested Visual_A on disk & in document markdown must stay 100% unmodified
    assert vis_a_cache_path.read_text(encoding="utf-8") == vis_a_raw_before
    final_doc_md = artifacts.load_text(artifacts.document_md_path)
    expected_a_block = (
        f'<visual id="Visual_A" type="molecular_structure">\n{vis_a_md}\n</visual>'
    )
    assert expected_a_block in final_doc_md
