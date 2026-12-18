(
    "Unit tests for Layer 1 v2 upgrades: callout prioritization, full-doc oracle fallback, ViCoR, "
    "OpenRouter routing."
)

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image
from pydantic import BaseModel

from ae.core.config.optimization_settings import GeminiParserConfig
from ae.ingestion.parsers.gemini.client import GeminiClient
from ae.ingestion.parsers.gemini.schemas import ChemicalEntity
from ae.ingestion.parsers.gemini.stages.context import _select_callout_paragraphs
from ae.ingestion.parsers.gemini.stages.ocsr_oracle import verify_entities_with_oracle
from ae.ingestion.parsers.gemini.stages.rdkit_validation import (
    VisualRoundTripItem,
    VisualRoundTripResponse,
    _is_roundtrip_risky_molecule,
    validate_and_correct_entities,
)


@pytest.mark.unit
def test_callout_prioritization_and_round_robin_fairness() -> None:
    paragraphs = [
        "Compound 1a NMR: delta 7.2 ppm, HRMS (ESI) calcd for C10H12NO2 [M+H]+.",
        "Compound 1a yield 85%, white solid m.p. 120 C.",
        "Compound 2b NMR: delta 6.9 ppm, HRMS (ESI) calcd for C12H16NO3 [M+H]+.",
        "Compound 3c NMR: delta 8.1 ppm, HRMS (ESI) calcd for C14H18ClN2O [M+H]+.",
    ]
    selected = _select_callout_paragraphs(
        paragraphs,
        compound_tokens=["1a", "2b", "3c"],
        max_callout_chars=160,
        priority_tokens=["3c"],
    )
    assert any("Compound 3c" in p for p in selected)
    assert any("Compound 1a" in p for p in selected)


@pytest.mark.unit
def test_ocsr_oracle_full_doc_fallback_recovers_missing_cues() -> None:
    ent = ChemicalEntity(
        label="5a",
        smiles="CCO",  # C2H6O
        smiles_valid=True,
    )
    truncated_context = "Scheme 1 shows synthesized compounds 5a-5d."
    full_doc_md = (
        "Experimental section.\n\n"
        "Compound 5a: HRMS (ESI-MS) calcd for C10H14N2O [M+H]+.\n"
    )
    findings = verify_entities_with_oracle(
        [ent],
        context=truncated_context,
        full_doc_text=full_doc_md,
        enable_chembl=False,
    )
    assert len(findings) == 1
    assert findings[0].expected_formula == "C10H14N2O"
    assert ent.provenance_status == "mismatch_flagged"


@pytest.mark.unit
def test_vicor_risk_detector_and_visual_roundtrip_check(tmp_path: Path) -> None:
    assert _is_roundtrip_risky_molecule("CCO") is False
    # 7-carbon acyclic aliphatic chain -> risky
    assert _is_roundtrip_risky_molecule("CCCCCCCC(=O)O", min_chain_carbons=6) is True

    crop = tmp_path / "scheme.png"
    Image.new("RGB", (32, 32), color="white").save(crop)

    ent_risky = ChemicalEntity(label="1a", smiles="CCCCCCCC(=O)O", smiles_valid=True)
    mock_client = MagicMock()
    mock_client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="1a",
                matches_drawing=False,
                discrepancy="Chain has 7 carbons instead of 8",
                corrected_smiles="CCCCCCC(=O)O",
            )
        ]
    )
    mol_validation = SimpleNamespace(
        validate_rdkit=True,
        enable_ocsr_oracle=True,
        max_retries=0,
        enable_chembl_checks=False,
        visual_roundtrip_mode="unverified_risky",
        visual_roundtrip_min_chain_carbons=6,
        visual_roundtrip_min_heavy_atoms=35,
    )
    cfg = SimpleNamespace(
        gemini=SimpleNamespace(molecules=mol_validation),
    )

    updated, replacements = validate_and_correct_entities(
        [ent_risky],
        [crop],
        mock_client,
        cfg,
        context="",
    )
    assert mock_client.generate_structured.call_count == 1
    assert updated[0].smiles == "CCCCCCC(=O)O"
    assert replacements.get("CCCCCCCC(=O)O") == "CCCCCCC(=O)O"
    assert "visual_roundtrip_corrected" in (updated[0].oracle_notes or "")


@pytest.mark.unit
def test_vicor_rejects_invalid_smiles_correction(tmp_path: Path) -> None:
    crop = tmp_path / "scheme.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    ent_risky = ChemicalEntity(label="1a", smiles="CCCCCCCC(=O)O", smiles_valid=True)
    mock_client = MagicMock()
    mock_client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="1a",
                matches_drawing=False,
                discrepancy="Bad atom",
                corrected_smiles="not_a_smiles(((123",
            )
        ]
    )
    mol_validation = SimpleNamespace(
        validate_rdkit=True,
        enable_ocsr_oracle=True,
        max_retries=0,
        enable_chembl_checks=False,
        visual_roundtrip_mode="unverified_risky",
        visual_roundtrip_min_chain_carbons=6,
        visual_roundtrip_min_heavy_atoms=35,
    )
    cfg = SimpleNamespace(gemini=SimpleNamespace(molecules=mol_validation))
    updated, _ = validate_and_correct_entities([ent_risky], [crop], mock_client, cfg)
    assert updated[0].smiles == "CCCCCCCC(=O)O"
    assert "visual_roundtrip_rejected_invalid" in (updated[0].oracle_notes or "")


class _ClassifyDummy(BaseModel):
    kind: str


@pytest.mark.unit
def test_gemini_client_routes_openrouter_multimodal_and_records_cost(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")
    img_path = tmp_path / "page1.png"
    Image.new("RGB", (16, 16), color="white").save(img_path)

    fake_resp = MagicMock()
    fake_resp.status_code = 200
    fake_resp.json.return_value = {
        "choices": [{"message": {"content": json.dumps({"kind": "chart"})}}],
        "usage": {
            "prompt_tokens": 500,
            "completion_tokens": 100,
            "total_tokens": 600,
            "cost": 0.00042,
        },
    }

    with (
        patch("ae.ingestion.parsers.gemini.client.httpx.post", return_value=fake_resp) as mock_post,
        patch("google.genai.Client"),
    ):
        client = GeminiClient(GeminiParserConfig(max_retries=1, retry_delay=0.0), api_key="gem-key")
        res = client.generate_structured(
            [img_path, "Classify this visual."],
            _ClassifyDummy,
            stage_name="classify",
            model="z-ai/glm-5.3-flash",
            provider="api",
        )

    assert res.kind == "chart"
    assert mock_post.call_count == 1
    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["model"] == "z-ai/glm-5.3-flash"
    assert any(part.get("type") == "image_url" for part in sent_payload["messages"][0]["content"])
    usage = client.get_all_stage_usage()["classify"]
    assert usage.calls == 1
    assert usage.cost_usd == pytest.approx(0.00042)


@pytest.mark.unit
def test_openrouter_safety_block_retries_once_and_succeeds(monkeypatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")

    payloads = [
        {
            "choices": [{"finish_reason": "content_filter", "message": {"content": ""}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
        },
        {
            "choices": [{"finish_reason": "stop", "message": {"content": "recovered"}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
        {
            "choices": [{"finish_reason": "safety", "message": {"content": ""}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"content": json.dumps({"kind": "chart"})},
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
        },
    ]

    def _post(url: str, **kwargs: Any) -> SimpleNamespace:
        payload = payloads.pop(0)
        return SimpleNamespace(
            status_code=200,
            text="ok",
            request=None,
            raise_for_status=lambda: None,
            json=lambda: payload,
        )

    with (
        patch("ae.ingestion.parsers.gemini.client.httpx.post", side_effect=_post) as mock_post,
        patch("ae.ingestion.parsers.gemini.client.time.sleep") as mock_sleep,
        patch("google.genai.Client"),
    ):
        client = GeminiClient(GeminiParserConfig(max_retries=1, retry_delay=0.0), api_key="gem-key")
        text = client.generate_text(
            ["hello"],
            stage_name="parse_text",
            model="z-ai/glm-5.3-flash",
            provider="api",
        )
        assert text == "recovered"
        assert mock_post.call_count == 2

        parsed = client.generate_structured(
            ["hello"],
            _ClassifyDummy,
            stage_name="classify",
            model="z-ai/glm-5.3-flash",
            provider="api",
        )
        assert parsed.kind == "chart"
        assert mock_post.call_count == 4
        assert mock_sleep.call_count == 2


@pytest.mark.unit
def test_openrouter_pdf_inline_routing_and_parse_text(tmp_path: Path, monkeypatch) -> None:
    from ae.ingestion.parsers.gemini.stages.parse_text import _generate_chunk_markdown

    pdf_part = SimpleNamespace(
        inline_data=SimpleNamespace(mime_type="application/pdf", data=b"%PDF-1.4 dummy")
    )
    img_part = SimpleNamespace(
        inline_data=SimpleNamespace(mime_type="image/jpeg", data=b"\xff\xd8\xff\xe0")
    )
    msgs = GeminiClient._build_openrouter_messages(
        [pdf_part, img_part, "Extract markdown."], system_instruction="Sys"
    )
    assert msgs[0]["role"] == "system"
    user_parts = msgs[1]["content"]
    assert user_parts[0]["type"] == "file"
    assert user_parts[0]["file"]["file_data"].startswith("data:application/pdf;base64,")
    assert user_parts[1]["type"] == "image_url"
    assert user_parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    pdf_path = tmp_path / "chunk.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy")
    stage_cfg = SimpleNamespace(
        provider="api",
        model="z-ai/glm-5.3-flash",
        temperature=0.0,
        max_output_tokens=1024,
        media_resolution="low",
        thinking_level=None,
        thinking_budget=None,
    )
    mock_client = MagicMock()
    mock_client.make_pdf_part.return_value = pdf_part
    mock_client.generate_text.return_value = "# Parsed"
    with patch(
        "ae.ingestion.parsers.gemini.stages.parse_text._should_use_inline_pdf", return_value=False
    ):
        md = _generate_chunk_markdown(
            mock_client,
            pdf_path,
            1,
            2,
            "Sys",
            stage_cfg,
            SimpleNamespace(),
        )
    assert md == "# Parsed"
    mock_client.upload_file.assert_not_called()
    assert mock_client.generate_text.call_args.kwargs["provider"] == "api"


@pytest.mark.unit
def test_rdkit_validation_forwards_stage_provider_to_correction_and_vicor(tmp_path: Path) -> None:
    from ae.ingestion.parsers.gemini.stages.rdkit_validation import (
        SmilesCorrectionItem,
        SmilesCorrectionResponse,
    )

    crop = tmp_path / "scheme.png"
    Image.new("RGB", (24, 24), color="white").save(crop)

    ent_bad = ChemicalEntity(label="1a", smiles="invalid(((smiles", smiles_valid=False)
    ent_risky = ChemicalEntity(label="2a", smiles="CCCCCCCC(=O)O", smiles_valid=True)

    mock_client = MagicMock()
    seen_providers: list[tuple[str | None, str | None]] = []

    def _gen(contents, **kwargs):  # noqa: ANN001, ANN003
        stage = kwargs.get("stage_name")
        seen_providers.append((stage, kwargs.get("provider")))
        if stage == "rdkit_correction":
            return SmilesCorrectionResponse(
                corrections=[SmilesCorrectionItem(label="1a", corrected_smiles="CCO")]
            )
        return VisualRoundTripResponse(
            items=[VisualRoundTripItem(label="2a", matches_drawing=True)]
        )

    mock_client.generate_structured.side_effect = _gen
    mol_validation = SimpleNamespace(
        validate_rdkit=True,
        enable_ocsr_oracle=True,
        max_retries=1,
        enable_chembl_checks=False,
        visual_roundtrip_mode="unverified_risky",
        visual_roundtrip_min_chain_carbons=6,
        visual_roundtrip_min_heavy_atoms=35,
    )
    stage_cfg = SimpleNamespace(
        provider="api",
        model="z-ai/glm-5.3-flash",
        temperature=0.0,
        max_output_tokens=2048,
        media_resolution="high",
        thinking_level=None,
        thinking_budget=None,
    )
    cfg = SimpleNamespace(
        gemini=SimpleNamespace(
            molecules=mol_validation,
            get_stage_config=lambda _name, **_kw: stage_cfg,
        )
    )
    updated, _ = validate_and_correct_entities([ent_bad, ent_risky], [crop], mock_client, cfg)
    assert updated[0].smiles == "CCO"
    assert ("rdkit_correction", "api") in seen_providers
    assert ("visual_roundtrip_check", "api") in seen_providers


@pytest.mark.unit
def test_visual_parsing_service_passes_priority_tokens_for_composite_elements(
    tmp_path: Path,
) -> None:
    import fitz

    from ae.core.config.optimization_settings import IngestionConfig
    from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
    from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
    from ae.ingestion.parsers.gemini.schemas import (
        ElementManifestItem,
        Manifest,
        ManifestVisual,
        MolecularParseResult,
        PageLocalization,
        VisualBox,
        VisualDecomposition,
    )
    from ae.ingestion.service import VisualParsingService

    doc_dir = tmp_path / "ingest" / "doc1"
    (doc_dir / "visuals_geom" / "crops").mkdir(parents=True, exist_ok=True)
    (doc_dir / "visuals_geom" / "bboxes").mkdir(parents=True, exist_ok=True)
    doc_md = doc_dir / "doc1.md"
    doc_md.write_text(
        '<visual id="Scheme_1" type="mixed">\nScheme 1\n</visual>\n\n'
        "Compound 5a HRMS calcd for C10H12O.\n",
        encoding="utf-8",
    )
    manifest = Manifest(
        visuals=[ManifestVisual(id="Scheme_1", type="mixed", description="Scheme 1", pages=[1])]
    )
    (doc_dir / "manifest.json").write_text(manifest.model_dump_json(), encoding="utf-8")
    (doc_dir / "visuals_geom" / "bboxes" / "p1.json").write_text(
        PageLocalization(
            page=1,
            boxes=[VisualBox(id="Scheme_1", found=True, box_2d=[0, 0, 500, 500])],
        ).model_dump_json(),
        encoding="utf-8",
    )
    crop_img = doc_dir / "visuals_geom" / "crops" / "Scheme_1_p1.png"
    Image.new("RGB", (64, 64), color="white").save(crop_img)

    pdf_dir = tmp_path / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf_doc = fitz.open()
    pdf_doc.new_page()
    pdf_doc.save(str(pdf_dir / "doc1.pdf"))
    pdf_doc.close()

    cfg = IngestionConfig(ingestion_dir=tmp_path / "ingest")
    artifacts = ArtifactManager("doc1", base_dir=cfg.ingestion_dir)
    artifacts.write_stage_meta(
        "segment_and_crop_visuals_elements",
        build_stage_fingerprint("segment_and_crop_visuals_elements", cfg),
    )
    artifacts.write_stage_meta(
        "parse_visuals",
        build_stage_fingerprint(
            "parse_visuals", cfg, parse_visuals_subdir=artifacts.parse_dir.name
        ),
    )
    svc = VisualParsingService(
        config=cfg,
        ingestion_dir=tmp_path / "ingest",
        pdf_dir=pdf_dir,
    )
    svc._client = MagicMock()

    decomp = VisualDecomposition(
        mode="composite",
        elements=[
            ElementManifestItem(
                element_id="mol_5a",
                type="molecular_structure",
                label="5a",
                description="Compound 5a",
                box_2d=[0, 0, 200, 200],
            )
        ],
        composition_template='<element id="mol_5a"/>',
    )
    captured_priorities: list[list[str] | None] = []
    captured_visual_ids: list[str | None] = []

    def _spy_elem_callouts(doc_md_text, label, **kwargs):  # noqa: ANN001, ANN003
        captured_priorities.append(kwargs.get("priority_tokens"))
        captured_visual_ids.append(kwargs.get("visual_id"))
        return ""

    page_loc = PageLocalization(
        page=1,
        boxes=[VisualBox(id="Scheme_1", found=True, box_2d=[0, 0, 500, 500])],
    )
    with patch("ae.ingestion.service.localize_page", return_value=page_loc), patch(
        "ae.ingestion.service.decompose_visual", return_value=decomp
    ), patch(
        "ae.ingestion.service.extract_element_callout_context", side_effect=_spy_elem_callouts
    ), patch(
        "ae.ingestion.service.parse_single_visual",
        return_value=MolecularParseResult(status="success", entities=[]),
    ):
        svc.parse_visuals("doc1", ["Scheme_1"])

    assert captured_priorities == [["5a"]]
    assert captured_visual_ids == ["Scheme_1"]
