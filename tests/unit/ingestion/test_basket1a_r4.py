"""Unit tests for Basket 1A R2b and R4 Stage 04 ingestion fixes & cache isolation."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pymupdf as fitz
import pytest
import yaml
from pydantic import ValidationError

from ae.core.config.optimization_settings import (
    ExecutionConfig,
    GeminiDefaultsConfig,
    GeminiParserConfig,
    IngestionConfig,
)
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
from ae.ingestion.parsers.gemini.client import _CURRENT_DOC_SCOPE, GeminiClient
from ae.ingestion.parsers.gemini.schemas import (
    AttachmentPoint,
    ChemicalEntity,
    ElementLocalizationResult,
    ElementManifestItem,
    ElementSelectionResult,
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
from ae.ingestion.parsers.gemini.stages import ocsr_oracle
from ae.ingestion.parsers.gemini.stages.parse_visuals import (
    parse_single_visual,
    run_parse_visuals,
)
from ae.ingestion.parsers.gemini.stages.render_markdown import extract_unparsed_visual_ids
from ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements import (
    select_elements_by_hint,
)
from ae.ingestion.service import VisualParsingService, check_cross_visual_label_consistency


def _make_mock_fitz(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_page = MagicMock()
    mock_page.rect = fitz.Rect(0, 0, 600, 800)
    mock_doc = MagicMock()
    mock_doc.__getitem__.return_value = mock_page
    monkeypatch.setattr("ae.ingestion.service.fitz.open", lambda *a, **kw: mock_doc)


def _seed_valid_stage34_metas(
    artifacts: ArtifactManager,
    cfg: IngestionConfig,
    *,
    visual_domain_profile: Any = None,
    parse_visuals_subdir: str | None = None,
) -> None:
    """Stamp valid Stage 03/04 metadata for pre-seeded fixtures."""
    artifacts.write_stage_meta(
        "segment_and_crop_visuals_elements",
        build_stage_fingerprint(
            "segment_and_crop_visuals_elements",
            cfg,
            visual_domain_profile=visual_domain_profile,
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


# ---------------------------------------------------------------------------
# R2b: Gemini temperatures in ingestion.yaml & select_elements_by_hint
# ---------------------------------------------------------------------------


def test_ingestion_yaml_stage03_04_temperatures_and_subdir():
    yaml_path = Path(__file__).resolve().parents[3] / "config" / "ingestion.yaml"
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    cfg = IngestionConfig.model_validate(raw["ingestion"])

    # Stage 01-02 untouched
    assert cfg.stages.parse_text.model.temperature == 1.0
    assert cfg.stages.classify.model.temperature == 1.0

    # All stages running on gemini-3.8-flash use temperature=1.0
    assert cfg.stages.localize.model.provider == "gemini"
    assert cfg.stages.localize.model.model == "gemini-3.8-flash"
    assert cfg.stages.localize.model.temperature == 1.0
    assert cfg.stages.decompose.model.provider == "gemini"
    assert cfg.stages.decompose.model.model == "gemini-3.8-flash"
    assert cfg.stages.decompose.model.temperature == 1.0
    assert cfg.stages.decompose.model.thinking_level == "medium"
    assert cfg.stages.parse_visuals.table.model.temperature == 1.0
    assert cfg.stages.parse_visuals.chart.model.temperature == 1.0
    assert cfg.stages.parse_visuals.molecule.model.temperature == 1.0

    def _iter_model_configs(node: Any):
        if isinstance(node, dict):
            if node.get("model") == "gemini-3.8-flash" and "temperature" in node:
                yield node
            for value in node.values():
                yield from _iter_model_configs(value)

    gemini_model_configs = list(_iter_model_configs(raw["ingestion"]))
    assert gemini_model_configs
    assert all(model_cfg["temperature"] == 1.0 for model_cfg in gemini_model_configs)

    # Isolated Stage 04 cache subdir for n=1
    assert cfg.execution.parse_visuals_subdir == "04_parse_visuals_n1"


def test_select_elements_by_hint_uses_stage_temperature_and_fallback():
    cfg = IngestionConfig.model_validate(
        {
            "stages": {
                "decompose": {
                    "model": {
                        "model": "gemini-3.8-flash",
                        "temperature": 1.0,
                    }
                }
            }
        }
    )
    elements = [
        ElementManifestItem(
            element_id="mol_a",
            type="molecular_structure",
            label="A",
            description="Scaffold A",
        ),
        ElementManifestItem(
            element_id="mol_b",
            type="molecular_structure",
            label="B",
            description="Scaffold B",
        ),
    ]
    mock_client = MagicMock()
    mock_client.generate_structured.return_value = ElementSelectionResult(
        selected_element_ids=["mol_b"]
    )
    selected = select_elements_by_hint(
        mock_client, "Scheme_1", elements, "inhibitory activity against MRSA", cfg
    )
    assert selected == ["mol_b"]
    _, kwargs = mock_client.generate_structured.call_args
    assert kwargs["temperature"] == 1.0

    # Configured stage temperature is forwarded as-is
    cfg_custom = IngestionConfig.model_validate(
        {
            "stages": {
                "decompose": {
                    "model": {
                        "model": "gemini-3.8-flash",
                        "temperature": 0.35,
                    }
                }
            }
        }
    )
    mock_client.reset_mock()
    mock_client.generate_structured.return_value = ElementSelectionResult(
        selected_element_ids=["mol_b"]
    )
    selected = select_elements_by_hint(
        mock_client, "Scheme_1", elements, "inhibitory activity against MRSA", cfg_custom
    )
    assert selected == ["mol_b"]
    _, kwargs = mock_client.generate_structured.call_args
    assert kwargs["temperature"] == 0.35

    # Without config, select_elements_by_hint falls back to temperature=1.0
    mock_client.reset_mock()
    mock_client.generate_structured.return_value = ElementSelectionResult(
        selected_element_ids=["mol_b"]
    )
    selected = select_elements_by_hint(
        mock_client, "Scheme_1", elements, "inhibitory activity against MRSA", None
    )
    assert selected == ["mol_b"]
    _, kwargs = mock_client.generate_structured.call_args
    assert kwargs["temperature"] == 1.0


# ---------------------------------------------------------------------------
# R4(a): doc_scope across VisualParsingService & parse_visuals.py
# ---------------------------------------------------------------------------


def test_service_lazy_client_binds_doc_scope_across_stages_and_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = IngestionConfig(
        ingestion_dir=tmp_path / "ingestion",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash", temperature=0.0)
        ),
    )
    doc_id = "doc_scope_lazy"
    artifacts = ArtifactManager(doc_id, base_dir=cfg.ingestion_dir)
    artifacts.save_json(
        artifacts.manifest_json_path,
        Manifest(
            visuals=[
                ManifestVisual(
                    id="Scheme_1",
                    type="molecular_structure",
                    pages=[1],
                    description="Compounds 10a-10b",
                )
            ]
        ),
    )
    artifacts.save_json(
        artifacts.placeholders_json_path,
        [{"id": "Scheme_1", "caption": "Scheme 1. Synthesis.", "page": 1}],
    )
    artifacts.save_text(
        artifacts.document_md_path,
        f"<!-- document_id: {doc_id} -->\n\n"
        '<visual id="Scheme_1" type="molecular_structure">\n'
        "Scheme 1. Synthesis.\n> Reaction scheme\n</visual>",
    )
    artifacts.save_json(
        artifacts.summary_json_path,
        PipelineSummary(total_placeholders=1, total_manifest_visuals=1),
    )
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1, boxes=[VisualBox(id="Scheme_1", found=True, box_2d=[0, 0, 500, 500])]
        ),
    )
    artifacts.crops_dir.mkdir(parents=True, exist_ok=True)
    (artifacts.crops_dir / "Scheme_1__p1.png").write_bytes(b"png")
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
    _make_mock_fitz(monkeypatch)

    # Spy client tracking _CURRENT_DOC_SCOPE at every stage call
    observed_scopes: list[tuple[str, str]] = []

    class _FakeGenAIClient:
        pass

    monkeypatch.setattr("google.genai.Client", lambda **kw: _FakeGenAIClient())
    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key-for-test")

    real_client = GeminiClient(cfg.gemini, api_key="dummy-key-for-test")

    def _fake_generate_structured(contents, response_schema, stage_name="", **kwargs):
        scope = _CURRENT_DOC_SCOPE.get()
        observed_scopes.append((stage_name, scope))
        real_client.record_usage(
            stage_name,
            prompt_tokens=10,
            candidates_tokens=5,
            total_tokens=15,
        )
        if response_schema is VisualDecomposition:
            return VisualDecomposition(
                mode="composite",
                composition_template='<element id="mol_10a" />',
                elements=[
                    ElementManifestItem(
                        element_id="mol_10a",
                        type="molecular_structure",
                        label="10a",
                        description="Compound 10a",
                    )
                ],
            )
        if response_schema is ElementSelectionResult:
            return ElementSelectionResult(selected_element_ids=["mol_10a"])
        if response_schema is ElementLocalizationResult:
            return ElementLocalizationResult(boxes=[])
        return MolecularParseResult(entities=[ChemicalEntity(label="10a", smiles="CCO")])

    monkeypatch.setattr(real_client, "generate_structured", _fake_generate_structured)
    monkeypatch.setattr("ae.ingestion.service.GeminiClient", lambda *a, **kw: real_client)

    _seed_valid_stage34_metas(artifacts, cfg)
    service = VisualParsingService(
        config=cfg, pdf_dir=tmp_path, ingestion_dir=cfg.ingestion_dir
    )
    assert service._client is None

    records = service.parse_visuals(
        doc_id, ["Scheme_1"], target_hint="inhibitory activity"
    )
    assert records["Scheme_1"].status == "success"

    # Every stage (including select_elements_by_hint, localize_elements, parse_molecular_structure)
    # ran inside doc_id scope, never __global__
    assert observed_scopes
    assert all(scope == doc_id for _, scope in observed_scopes), observed_scopes
    assert "__global__" not in real_client._stage_usage_by_scope

    doc_usage = real_client.get_all_stage_usage(doc_id=doc_id)
    assert "decompose" in doc_usage
    assert "select_elements_by_hint" in doc_usage
    assert "parse_molecular_structure" in doc_usage

    loaded_sum = PipelineSummary.model_validate(
        artifacts.load_json(artifacts.summary_json_path)
    )
    assert "parse_molecular_structure" in loaded_sum.stages_usage
    assert loaded_sum.stages_usage["parse_molecular_structure"].calls == 1


def test_parse_single_visual_doc_id_and_run_parse_visuals_contextvars(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = IngestionConfig(
        ingestion_dir=tmp_path / "ingestion",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash", temperature=0.0)
        ),
    )
    monkeypatch.setattr("google.genai.Client", lambda **kw: MagicMock())
    client = GeminiClient(cfg.gemini, api_key="dummy-key")

    mv = ManifestVisual(id="Table_1", type="table", pages=[1], description="Table")
    crop = tmp_path / "t1.png"
    crop.write_bytes(b"png")

    calls = {"n": 0}

    def _gen_silent(contents, response_schema, stage_name="", **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return TableParseResult(status="success", content="")
        return TableParseResult(status="success", content="| A |\n| --- |\n| 1 |")

    monkeypatch.setattr(client, "generate_structured", _gen_silent)
    res = parse_single_visual(client, mv, [crop], "Table 1", cfg, doc_id="doc_retry")
    assert res.content.startswith("| A |")
    assert client.get_scope_counters(doc_id="doc_retry")["silent_error_retries"] == 1
    assert (
        client.get_scope_counters(doc_id="__global__").get("silent_error_retries", 0) == 0
    )

    # Verify run_parse_visuals propagates active doc_scope into worker threads
    doc_id = "doc_run_parse"
    artifacts = ArtifactManager(doc_id, base_dir=cfg.ingestion_dir)
    manifest = Manifest(visuals=[mv])
    thread_scopes: list[str] = []

    def _gen_scoped(contents, response_schema, stage_name="", **kwargs):
        thread_scopes.append(_CURRENT_DOC_SCOPE.get())
        return TableParseResult(status="success", content="| A |\n| --- |\n| 1 |")

    monkeypatch.setattr(client, "generate_structured", _gen_scoped)
    with client.doc_scope(doc_id):
        out = run_parse_visuals(client, manifest, {"Table_1": [crop]}, artifacts, cfg)
    assert out["Table_1"].status == "success"
    assert thread_scopes == [doc_id]


# ---------------------------------------------------------------------------
# R4(b): BUG-2 & Cross-Visual Consistency Mutation
# ---------------------------------------------------------------------------


def test_cross_visual_consistency_skips_bare_digits_and_single_letters():
    e_s1 = ChemicalEntity(label="1", smiles="CCO")
    e_f2 = ChemicalEntity(label="Cmpd 1", smiles="c1ccccc1")
    e_a1 = ChemicalEntity(label="a", smiles="CC")
    e_a2 = ChemicalEntity(label="a", smiles="CCC")
    e_series1 = ChemicalEntity(label="4-32", smiles="c1ccc([*:1])cc1")
    e_series2 = ChemicalEntity(label="Cmpd 4-32", smiles="c1cc[*:1]cc1")

    flagged = check_cross_visual_label_consistency(
        {
            "Scheme_1": [e_s1, e_a1, e_series1],
            "Fig_2": [e_f2, e_a2, e_series2],
        }
    )
    assert flagged == {"Scheme_1", "Fig_2"}
    assert e_s1.provenance_status == "unverified_valid"
    assert e_f2.provenance_status == "unverified_valid"
    assert e_a1.provenance_status == "unverified_valid"
    assert e_a2.provenance_status == "unverified_valid"
    assert e_series1.provenance_status == "mismatch_flagged"
    assert e_series2.provenance_status == "mismatch_flagged"


def test_service_cross_visual_preserves_unrequested_disk_cache_and_table_elements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    cfg = IngestionConfig(
        ingestion_dir=tmp_path / "ingestion",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash", temperature=0.0)
        ),
    )
    doc_id = "doc_bug2_and_no_mutate"
    artifacts = ArtifactManager(doc_id, base_dir=cfg.ingestion_dir)

    # Pre-populate unrequested Table_1 on disk with mixed TableParseResult + MolecularParseResult
    table_decomp = VisualDecomposition(
        mode="composite",
        composition_template='<element id="mol_4_32" />\n\n<element id="table_1" />',
        elements=[
            ElementManifestItem(
                element_id="mol_4_32",
                type="molecular_structure",
                label="4-32",
                description="Markush 4-32",
            ),
            ElementManifestItem(
                element_id="table_1",
                type="table",
                label="Table 1",
                description="MIC table",
            ),
        ],
    )
    artifacts.save_json(artifacts.decompositions_dir / "Table_1.json", table_decomp)
    mol_disk = MolecularParseResult(
        entities=[
            ChemicalEntity(
                label="4-32",
                smiles="c1cc[*:2]cc1-c1nc2ccccc2[nH]1",
                attachment_points=[AttachmentPoint(placeholder="[*:2]", variable="X")],
            )
        ]
    )
    table_disk = TableParseResult(
        status="success",
        content="| Cpd | MIC |\n| :--- | :--- |\n| 4a | 1.0 |",
    )
    artifacts.save_json(artifacts.parsed_elements_dir / "Table_1__mol_4_32.json", mol_disk)
    artifacts.save_json(artifacts.parsed_elements_dir / "Table_1__table_1.json", table_disk)
    orig_table_rec = VisualParseRecord(
        visual_id="Table_1",
        status="success",
        mode="composite",
        rendered_markdown="**4-32**\n\n| Cpd | MIC |\n| :--- | :--- |\n| 4a | 1.0 |",
        parsed_element_ids=["mol_4_32", "table_1"],
    )
    artifacts.save_json(artifacts.parsed_visuals_dir / "Table_1.json", orig_table_rec)
    orig_table_json_text = (artifacts.parsed_visuals_dir / "Table_1.json").read_text(
        encoding="utf-8"
    )
    orig_mol_json_text = (artifacts.parsed_elements_dir / "Table_1__mol_4_32.json").read_text(
        encoding="utf-8"
    )

    # Markdown has stub for Table_1 (unrequested!) and stub for Scheme_1 (requested)
    artifacts.save_text(
        artifacts.document_md_path,
        f"<!-- document_id: {doc_id} -->\n\n"
        '<visual id="Scheme_1" type="molecular_structure">\nScheme 1\n> Core\n</visual>\n\n'
        '<visual id="Table_1" type="table">\nTable 1\n> Table stub\n</visual>',
    )
    artifacts.save_json(
        artifacts.summary_json_path,
        PipelineSummary(total_placeholders=2, total_manifest_visuals=2),
    )
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1, boxes=[VisualBox(id="Scheme_1", found=True, box_2d=[0, 0, 400, 400])]
        ),
    )
    artifacts.crops_dir.mkdir(parents=True, exist_ok=True)
    (artifacts.crops_dir / "Scheme_1__p1.png").write_bytes(b"png")
    artifacts.save_json(
        artifacts.decompositions_dir / "Scheme_1.json",
        VisualDecomposition(mode="single", single_type="molecular_structure"),
    )
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
    _make_mock_fitz(monkeypatch)

    monkeypatch.setattr(
        "ae.ingestion.service.parse_single_visual",
        lambda *a, **kw: MolecularParseResult(
            entities=[
                ChemicalEntity(
                    label="Cmpd 4-32",
                    smiles="c1ccc([*:2])cc1-c1nc2ccccc2[nH]1",
                    attachment_points=[AttachmentPoint(placeholder="[*:2]", variable="R2")],
                )
            ]
        ),
    )

    _seed_valid_stage34_metas(artifacts, cfg)
    service = VisualParsingService(config=cfg, pdf_dir=tmp_path, ingestion_dir=cfg.ingestion_dir)
    service._client = MagicMock()

    with caplog.at_level(logging.WARNING):
        records = service.parse_visuals(doc_id, ["Scheme_1"])

    assert "mismatch_flagged" in records["Scheme_1"].rendered_markdown
    assert "Table_1" in records["Scheme_1"].rendered_markdown

    # Unrequested Table_1 disk caches and document.md stub MUST remain untouched
    assert (
        artifacts.parsed_visuals_dir / "Table_1.json"
    ).read_text(encoding="utf-8") == orig_table_json_text
    assert (
        artifacts.parsed_elements_dir / "Table_1__mol_4_32.json"
    ).read_text(encoding="utf-8") == orig_mol_json_text
    assert (artifacts.parsed_elements_dir / "Table_1__table_1.json").exists()

    updated_md = artifacts.document_md_path.read_text(encoding="utf-8")
    assert "> Table stub" in updated_md
    assert "| Cpd | MIC |" not in updated_md
    assert any("unrequested cached visual 'Table_1'" in rec.message for rec in caplog.records)


def test_service_bug2_composite_table_plus_molecule_preserves_table_on_consistency_re_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """When Table_1 IS requested alongside Scheme_1, TableParseResult is preserved."""
    cfg = IngestionConfig(
        ingestion_dir=tmp_path / "ingestion",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash", temperature=0.0)
        ),
    )
    doc_id = "doc_bug2_requested"
    artifacts = ArtifactManager(doc_id, base_dir=cfg.ingestion_dir)
    artifacts.save_text(
        artifacts.document_md_path,
        f"<!-- document_id: {doc_id} -->\n\n"
        '<visual id="Scheme_1" type="molecular_structure">\nScheme 1\n> Core\n</visual>\n\n'
        '<visual id="Table_1" type="table">\nTable 1\n> Table stub\n</visual>',
    )
    artifacts.save_json(
        artifacts.summary_json_path,
        PipelineSummary(total_placeholders=2, total_manifest_visuals=2),
    )
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1,
            boxes=[
                VisualBox(id="Scheme_1", found=True, box_2d=[0, 0, 300, 300]),
                VisualBox(id="Table_1", found=True, box_2d=[300, 0, 700, 400]),
            ],
        ),
    )
    artifacts.crops_dir.mkdir(parents=True, exist_ok=True)
    (artifacts.crops_dir / "Scheme_1__p1.png").write_bytes(b"png")
    (artifacts.crops_dir / "Table_1__p1.png").write_bytes(b"png")
    artifacts.save_json(
        artifacts.decompositions_dir / "Scheme_1.json",
        VisualDecomposition(mode="single", single_type="molecular_structure"),
    )
    artifacts.save_json(
        artifacts.decompositions_dir / "Table_1.json",
        VisualDecomposition(
            mode="composite",
            composition_template='<element id="mol_4_32" />\n\n<element id="table_1" />',
            elements=[
                ElementManifestItem(
                    element_id="mol_4_32",
                    type="molecular_structure",
                    label="4-32",
                    description="Series 4-32",
                ),
                ElementManifestItem(
                    element_id="table_1",
                    type="table",
                    label="Table 1",
                    description="MIC data",
                ),
            ],
        ),
    )
    artifacts.save_json(
        artifacts.element_bboxes_dir / "Table_1.json", ElementLocalizationResult(boxes=[])
    )
    artifacts.save_json(
        artifacts.parsed_elements_dir / "Table_1__table_1.json",
        TableParseResult(status="success", content="| Cpd | MIC |\n| :--- | :--- |\n| 4a | 1.0 |"),
    )
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
    _make_mock_fitz(monkeypatch)

    def _mock_parse(client, mv, *a, **kw):
        if mv.id == "Scheme_1":
            return MolecularParseResult(
                entities=[
                    ChemicalEntity(
                        label="Cmpd 4-32",
                        smiles="c1ccc([*:2])cc1-c1nc2ccccc2[nH]1",
                        attachment_points=[AttachmentPoint(placeholder="[*:2]", variable="R2")],
                    )
                ]
            )
        return MolecularParseResult(
            entities=[
                ChemicalEntity(
                    label="4-32",
                    smiles="c1cc[*:2]cc1-c1nc2ccccc2[nH]1",
                    attachment_points=[AttachmentPoint(placeholder="[*:2]", variable="X")],
                )
            ]
        )

    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _mock_parse)
    _seed_valid_stage34_metas(artifacts, cfg)
    service = VisualParsingService(config=cfg, pdf_dir=tmp_path, ingestion_dir=cfg.ingestion_dir)
    service._client = MagicMock()

    records = service.parse_visuals(doc_id, ["Scheme_1", "Table_1"])
    assert "| Cpd | MIC |" in records["Table_1"].rendered_markdown
    assert "[Unparsed" not in records["Table_1"].rendered_markdown
    assert "mismatch_flagged" in records["Table_1"].rendered_markdown


# ---------------------------------------------------------------------------
# R4(c): Four Deterministic Fixes
# ---------------------------------------------------------------------------


def test_extract_unparsed_visual_ids_handles_aligned_pipe_tables():
    doc = (
        '<visual id="Table_1" type="table">\n'
        "Table 1. MIC data.\n\n"
        "| Cpd | MIC |\n"
        "| :--- | :--- |\n"
        "| 1a | > 100 µg/mL |\n\n"
        "> 100 µg/mL indicates inactivity.\n"
        "</visual>\n\n"
        '<visual id="Table_2" type="table">\n'
        "Table 2. Centered.\n\n"
        "| A | B |\n"
        "| :---: | :---: |\n"
        "| x | y |\n\n"
        "> Footnote note.\n"
        "</visual>\n\n"
        '<visual id="Table_3" type="table">\n'
        "Table 3. Unparsed stub.\n"
        "> Table showing antibacterial activity\n"
        "</visual>"
    )
    assert extract_unparsed_visual_ids(doc) == ["Table_3"]


def test_select_elements_by_hint_uses_word_boundaries():
    elements = [
        ElementManifestItem(
            element_id="mol_1",
            type="molecular_structure",
            label="1",
            description="Starting compound 1",
        ),
        ElementManifestItem(
            element_id="mol_14",
            type="molecular_structure",
            label="14a-14c",
            description="Products 14a-14c",
        ),
    ]
    mock_client = MagicMock()
    mock_client.generate_structured.return_value = ElementSelectionResult(
        selected_element_ids=["mol_14"]
    )

    # Substring '1' inside '14a-14c' or 'mol_10' must NOT trigger heuristic match for mol_1
    res_no_match = select_elements_by_hint(
        mock_client, "Scheme_1", elements, "derivatives 15a-15c", None
    )
    assert res_no_match == ["mol_14"]
    mock_client.generate_structured.assert_called_once()

    # Exact token '1' or 'mol_1' DOES match without LLM call
    mock_client.reset_mock()
    assert select_elements_by_hint(mock_client, "Scheme_1", elements, "compound 1", None) == [
        "mol_1"
    ]
    assert select_elements_by_hint(mock_client, "Scheme_1", elements, "only mol_1", None) == [
        "mol_1"
    ]
    mock_client.generate_structured.assert_not_called()


def test_service_cached_parse_exact_visual_id_regex_prevents_fig1_fig10_collision(
    tmp_path: Path,
):
    cfg = IngestionConfig(ingestion_dir=tmp_path / "ingestion")
    doc_id = "doc_fig1_fig10"
    artifacts = ArtifactManager(doc_id, base_dir=cfg.ingestion_dir)

    rec1 = VisualParseRecord(
        visual_id="Fig._1",
        status="success",
        mode="single",
        rendered_markdown="| A |\n| :--- |\n| 1 |",
    )
    artifacts.save_json(artifacts.parsed_visuals_dir / "Fig._1.json", rec1)

    orig_md = (
        f"<!-- document_id: {doc_id} -->\n\n"
        '<visual id="Fig._10" type="chart">\n'
        "Fig. 10. Survival plot\n"
        "> Plot stub\n"
        "</visual>"
    )
    artifacts.save_text(artifacts.document_md_path, orig_md)

    _seed_valid_stage34_metas(artifacts, cfg)
    service = VisualParsingService(config=cfg, pdf_dir=tmp_path, ingestion_dir=cfg.ingestion_dir)
    out = service.parse_visuals(doc_id, ["Fig._1"])
    assert out["Fig._1"].status == "success"
    assert artifacts.document_md_path.read_text(encoding="utf-8") == orig_md


def test_service_missing_subelement_and_failed_do_not_overwrite_valid_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = IngestionConfig(
        ingestion_dir=tmp_path / "ingestion",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash", temperature=0.0)
        ),
    )
    doc_id = "doc_protect_cache"
    artifacts = ArtifactManager(doc_id, base_dir=cfg.ingestion_dir)
    orig_md = (
        f"<!-- document_id: {doc_id} -->\n\n"
        '<visual id="Scheme_1" type="molecular_structure">\n'
        "Scheme 1\n> Reaction scheme\n</visual>"
    )
    artifacts.save_text(artifacts.document_md_path, orig_md)
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1, boxes=[VisualBox(id="Scheme_1", found=True, box_2d=[0, 0, 400, 400])]
        ),
    )
    artifacts.crops_dir.mkdir(parents=True, exist_ok=True)
    (artifacts.crops_dir / "Scheme_1__p1.png").write_bytes(b"png")
    artifacts.save_json(
        artifacts.decompositions_dir / "Scheme_1.json",
        VisualDecomposition(
            mode="composite",
            composition_template='<element id="mol_1" />',
            elements=[
                ElementManifestItem(
                    element_id="mol_1",
                    type="molecular_structure",
                    label="1",
                    description="Compound 1",
                )
            ],
        ),
    )
    # Existing partial cache on disk
    partial_rec = VisualParseRecord(
        visual_id="Scheme_1",
        status="partial",
        mode="composite",
        rendered_markdown="**1**",
        parsed_element_ids=[],
        unparsed_element_ids=["mol_1"],
    )
    artifacts.save_json(artifacts.parsed_visuals_dir / "Scheme_1.json", partial_rec)
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
    _make_mock_fitz(monkeypatch)

    _seed_valid_stage34_metas(artifacts, cfg)
    service = VisualParsingService(config=cfg, pdf_dir=tmp_path, ingestion_dir=cfg.ingestion_dir)
    service._client = MagicMock()

    # 1. Requesting nonexistent sub-element returns failed without touching partial cache
    res = service.parse_visuals(doc_id, ["Scheme_1/nonexistent"])
    assert res["Scheme_1/nonexistent"].status == "failed"
    disk_rec = VisualParseRecord.model_validate(
        artifacts.load_json(artifacts.parsed_visuals_dir / "Scheme_1.json")
    )
    assert disk_rec.status == "partial"
    assert artifacts.document_md_path.read_text(encoding="utf-8") == orig_md

    # 2. If root parse fails (e.g., parse_single_visual returns failed), partial cache stays intact
    artifacts.save_json(
        artifacts.element_bboxes_dir / "Scheme_1.json", ElementLocalizationResult(boxes=[])
    )
    monkeypatch.setattr(
        "ae.ingestion.service.parse_single_visual",
        lambda *a, **kw: MolecularParseResult(status="failed"),
    )
    res2 = service.parse_visuals(doc_id, ["Scheme_1"])
    assert res2["Scheme_1"].status == "failed"
    disk_rec2 = VisualParseRecord.model_validate(
        artifacts.load_json(artifacts.parsed_visuals_dir / "Scheme_1.json")
    )
    assert disk_rec2.status == "partial"


# ---------------------------------------------------------------------------
# R4(d): Remove ~5700-char local_context duplication per composite element
# ---------------------------------------------------------------------------


def test_service_composite_element_context_is_compact_and_unpolluted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = IngestionConfig(
        ingestion_dir=tmp_path / "ingestion",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash", temperature=0.0)
        ),
    )
    doc_id = "doc_compact_ctx"
    artifacts = ArtifactManager(doc_id, base_dir=cfg.ingestion_dir)

    long_before = ("Early background filler sentence. " * 40).strip()
    near_before = "Preceding indolin-1-yl precursor synthesis discussion."
    near_after = "Following biological screening summary."
    long_after = ("Late appendix filler sentence. " * 30).strip()
    cross_ref_para = "As depicted earlier in Scheme 1, cross-referenced SAR trends hold."
    exp_13 = (
        "#### 4.5.1. 2-(4-chlorophenyl)-1H-benzo[d]imidazole (13)\n\n"
        "White solid. HRMS calcd for C13H9ClN2."
    )
    exp_37 = (
        "#### 4.5.25. (2-(3-(4-fluorophenyl)-1-phenyl-1H-pyrazol-4-yl)-1H-benzo[d]"
        "imidazole-1-yl)(pyridin-4-yl)methanone (37)\n\n"
        "White powder. ESI-MS: 460.50 (C28H18FN5O, [M+H]+)."
    )

    doc_md = "\n\n".join(
        [
            f"<!-- document_id: {doc_id} -->",
            "### 1. Introduction",
            cross_ref_para,
            "<!-- page_break -->",
            "### 1.5. Methods Overview",
            "General methods overview.",
            "<!-- page_break -->",
            long_before,
            near_before,
            '<visual id="Scheme_1" type="molecular_structure">\n'
            "Scheme 1. Synthesis of 13 and 37.\n> Reaction scheme\n</visual>",
            near_after,
            long_after,
            "<!-- page_break -->",
            "### 4. Experimental",
            exp_13,
            exp_37,
        ]
    )
    artifacts.save_text(artifacts.document_md_path, doc_md)
    artifacts.save_json(
        artifacts.placeholders_json_path,
        [{"id": "Scheme_1", "caption": "Scheme 1. Synthesis of 13 and 37.", "page": 2}],
    )
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1, boxes=[VisualBox(id="Scheme_1", found=True, box_2d=[0, 0, 500, 500])]
        ),
    )
    artifacts.crops_dir.mkdir(parents=True, exist_ok=True)
    (artifacts.crops_dir / "Scheme_1__p1.png").write_bytes(b"png")
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")
    _make_mock_fitz(monkeypatch)

    captured: dict[str, str] = {}

    def _mock_decompose(
        client, vis_id, crops, cap, vtype, arts, c, description="", local_context=""
    ):
        captured["decompose_ctx"] = local_context
        return VisualDecomposition(
            mode="composite",
            composition_template='<element id="mol_37" />',
            elements=[
                ElementManifestItem(
                    element_id="mol_37",
                    type="molecular_structure",
                    label="37",
                    description="Compound 37",
                )
            ],
        )

    def _mock_parse(client, mv, crop_list, cap, c, context=""):
        captured["elem_ctx"] = context
        return MolecularParseResult(entities=[ChemicalEntity(label="37", smiles="CCO")])

    monkeypatch.setattr("ae.ingestion.service.decompose_visual", _mock_decompose)
    monkeypatch.setattr(
        "ae.ingestion.service.localize_elements",
        lambda *a, **kw: ElementLocalizationResult(boxes=[]),
    )
    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _mock_parse)

    _seed_valid_stage34_metas(artifacts, cfg)
    service = VisualParsingService(config=cfg, pdf_dir=tmp_path, ingestion_dir=cfg.ingestion_dir)
    service._client = MagicMock()
    service.parse_visuals(doc_id, ["Scheme_1"])

    # Full context goes to decompose_visual
    assert "Cross-referenced paragraphs:" in captured["decompose_ctx"]
    assert "C13H9ClN2" in captured["decompose_ctx"]

    # Composite element context excludes cross-refs & neighboring compound 13 callout
    elem_ctx = captured["elem_ctx"]
    assert "Surrounding Article Context:" in elem_ctx
    assert "indolin-1-yl" in elem_ctx
    assert near_after in elem_ctx
    assert "Cross-referenced paragraphs:" not in elem_ctx
    assert "C13H9ClN2" not in elem_ctx
    assert "C28H18FN5O" in elem_ctx
    assert len(elem_ctx) < len(captured["decompose_ctx"])


# ---------------------------------------------------------------------------
# R4(e): Cache Isolation (parse_visuals_subdir) & ocsr_oracle Java PATH
# ---------------------------------------------------------------------------


def test_execution_config_parse_visuals_subdir_validation_and_isolation(tmp_path: Path):
    assert ExecutionConfig().parse_visuals_subdir == "04_parse_visuals"
    assert (
        ExecutionConfig(parse_visuals_subdir="04_parse_visuals_n1").parse_visuals_subdir
        == "04_parse_visuals_n1"
    )

    for bad in ("", "   ", "a/b", r"a\b", "..", ".", "foo..bar"):
        with pytest.raises(ValidationError):
            ExecutionConfig(parse_visuals_subdir=bad)
        with pytest.raises(ValueError):
            ArtifactManager("doc_bad", base_dir=tmp_path, parse_visuals_subdir=bad)

    doc_id = "doc_iso"
    old_arts = ArtifactManager(doc_id, base_dir=tmp_path)
    old_rec = VisualParseRecord(
        visual_id="Table_1",
        status="success",
        mode="single",
        rendered_markdown="| Old | Val |\n| :--- | :--- |\n| x | 1 |",
    )
    old_arts.save_json(old_arts.parsed_visuals_dir / "Table_1.json", old_rec)

    # Seed Stage 01 & Stage 02 in shared doc dir
    old_arts.save_text(old_arts.text_md_path, "Stage 01 text.")
    old_arts.save_json(old_arts.manifest_json_path, Manifest(visuals=[]))
    old_arts.save_text(
        old_arts.document_md_path,
        f"<!-- document_id: {doc_id} -->\n\n"
        '<visual id="Table_1" type="table">\nTable 1\n> Stub\n</visual>',
    )

    iso_cfg = IngestionConfig(
        ingestion_dir=tmp_path,
        execution=ExecutionConfig(parse_visuals_subdir="04_parse_visuals_n1"),
    )
    iso_arts = ArtifactManager(
        doc_id, base_dir=tmp_path, parse_visuals_subdir=iso_cfg.execution.parse_visuals_subdir
    )
    assert iso_arts.parse_dir == tmp_path / doc_id / "04_parse_visuals_n1"
    assert not (iso_arts.parsed_visuals_dir / "Table_1.json").exists()

    # Seed isolated cache with distinct record and verify VisualParsingService uses isolated subdir
    iso_rec = VisualParseRecord(
        visual_id="Table_1",
        status="success",
        mode="single",
        rendered_markdown="| New | Val |\n| :--- | :--- |\n| y | 2 |",
    )
    iso_arts.save_json(iso_arts.parsed_visuals_dir / "Table_1.json", iso_rec)
    _seed_valid_stage34_metas(
        iso_arts,
        iso_cfg,
        parse_visuals_subdir=iso_arts.parse_dir.name,
    )

    service = VisualParsingService(config=iso_cfg, pdf_dir=tmp_path, ingestion_dir=tmp_path)
    assert service.parse_visuals_subdir == "04_parse_visuals_n1"
    records = service.parse_visuals(doc_id, ["Table_1"])
    assert "| y | 2 |" in records["Table_1"].rendered_markdown
    assert "| x | 1 |" in old_arts.load_json(old_arts.parsed_visuals_dir / "Table_1.json")[
        "rendered_markdown"
    ]


def test_ocsr_oracle_ensure_java_in_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_home = tmp_path / "home"
    java_bin = fake_home / ".local" / "bin" / "java"
    java_bin.parent.mkdir(parents=True, exist_ok=True)
    java_bin.write_text("#!/bin/sh\necho java\n", encoding="utf-8")
    java_bin.chmod(0o755)

    monkeypatch.setattr(ocsr_oracle.Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setenv("PATH", "/usr/bin")

    def _fake_which(name: str) -> str | None:
        if name == "java" and str(java_bin.parent) in os.environ.get("PATH", "").split(
            os.pathsep
        ):
            return str(java_bin)
        return None

    monkeypatch.setattr(ocsr_oracle.shutil, "which", _fake_which)
    found = ocsr_oracle._ensure_java_in_path()
    assert found == str(java_bin)
    assert os.environ["PATH"].split(os.pathsep)[0] == str(java_bin.parent)

    # When shutil.which is hard-mocked to None (as in offline tests), returns None
    monkeypatch.setattr(ocsr_oracle.shutil, "which", lambda _x: None)
    assert ocsr_oracle._ensure_java_in_path() is None
