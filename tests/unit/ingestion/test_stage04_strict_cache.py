"""Strict fail-closed cache validation and cascade invalidation tests for Stage 04."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pymupdf as fitz
import pytest

from ae.core.config.optimization_settings import (
    GeminiDefaultsConfig,
    GeminiParserConfig,
    IngestionConfig,
)
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.client import GeminiClient
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
from ae.ingestion.parsers.gemini.schemas import (
    PageLocalization,
    PipelineSummary,
    StageUsage,
    TableParseResult,
    VisualBox,
    VisualDecomposition,
    VisualParseRecord,
)
from ae.ingestion.service import VisualParsingService


@pytest.fixture
def strict_ingestion_config(tmp_path: Path) -> IngestionConfig:
    return IngestionConfig(
        provider="gemini",
        ingestion_dir=tmp_path / "ingestion",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(
                model="gemini-3.8-flash",
                temperature=0.0,
            ),
        ),
    )


def _seed_stage3_meta(artifacts: ArtifactManager, cfg: IngestionConfig, profile=None) -> None:
    artifacts.write_stage_meta(
        "segment_and_crop_visuals_elements",
        build_stage_fingerprint(
            "segment_and_crop_visuals_elements", cfg, visual_domain_profile=profile
        ),
    )


def _seed_stage4_meta(artifacts: ArtifactManager, cfg: IngestionConfig, profile=None) -> None:
    artifacts.write_stage_meta(
        "parse_visuals",
        build_stage_fingerprint(
            "parse_visuals",
            cfg,
            visual_domain_profile=profile,
            parse_visuals_subdir=artifacts.parse_dir.name,
        ),
    )


def _seed_doc_and_stage3_parse_artifacts(
    tmp_path: Path,
    artifacts: ArtifactManager,
    doc_id: str,
) -> None:
    """Minimal valid fixtures so a fresh Stage 04 parse needs no network call."""
    artifacts.document_md_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts.document_md_path.write_text(
        f"<!-- document_id: {doc_id} -->\n\n"
        '<visual id="Table_1" type="table">\n'
        "Table 1. Metrics\n"
        "> Table 1 description\n"
        "</visual>\n",
        encoding="utf-8",
    )
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1,
            boxes=[VisualBox(id="Table_1", found=True, box_2d=[0, 0, 500, 500])],
        ),
    )
    crop_path = artifacts.crops_dir / "Table_1__p1.png"
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop_path.write_bytes(b"fake_png")
    artifacts.decompositions_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.decompositions_dir / "Table_1.json",
        VisualDecomposition(mode="single", single_type="table"),
    )
    (tmp_path / f"{doc_id}.pdf").write_bytes(b"%PDF-1.4 dummy")


def _install_fake_pdf(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_page = MagicMock()
    mock_page.rect = fitz.Rect(0, 0, 600, 800)
    mock_doc = MagicMock()
    mock_doc.__getitem__.return_value = mock_page
    monkeypatch.setattr("ae.ingestion.service.fitz.open", lambda *a, **kw: mock_doc)


def _seed_stale_stage4_cache(artifacts: ArtifactManager) -> None:
    artifacts.parsed_visuals_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(
        artifacts.parsed_visuals_dir / "Table_1.json",
        VisualParseRecord(
            visual_id="Table_1",
            status="success",
            mode="single",
            rendered_markdown="| Stale | Value |\n|---|---|\n| old | 0 |",
        ),
    )


def test_stage04_valid_meta_yields_cache_hit(
    tmp_path: Path,
    strict_ingestion_config: IngestionConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario (a): artifacts + valid matching .stage_meta.json -> cache hit."""
    doc_id = "strict_hit"
    artifacts = ArtifactManager(doc_id, base_dir=strict_ingestion_config.ingestion_dir)
    _seed_doc_and_stage3_parse_artifacts(tmp_path, artifacts, doc_id)
    _seed_stale_stage4_cache(artifacts)
    _seed_stage3_meta(artifacts, strict_ingestion_config)
    _seed_stage4_meta(artifacts, strict_ingestion_config)

    calls: list[str] = []

    def _fake_parse(*args, **kwargs):
        calls.append("called")
        return TableParseResult(status="success", content="| Fresh | Value |")

    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _fake_parse)
    _install_fake_pdf(monkeypatch)

    service = VisualParsingService(
        config=strict_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=strict_ingestion_config.ingestion_dir,
    )
    service._client = MagicMock()

    results = service.parse_visuals(doc_id, ["Table_1"])

    assert calls == []
    assert results["Table_1"].status == "success"
    assert "Stale" in results["Table_1"].rendered_markdown
    doc_md = artifacts.document_md_path.read_text(encoding="utf-8")
    assert "Stale" in doc_md
    assert "Fresh" not in doc_md


@pytest.mark.parametrize("meta_state", ["missing", "corrupt", "mismatch"])
def test_stage04_missing_corrupt_or_mismatched_meta_forces_regeneration(
    meta_state: str,
    tmp_path: Path,
    strict_ingestion_config: IngestionConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario (b): missing/corrupt/mismatched metadata must miss and regenerate."""
    doc_id = f"strict_miss_{meta_state}"
    artifacts = ArtifactManager(doc_id, base_dir=strict_ingestion_config.ingestion_dir)
    _seed_doc_and_stage3_parse_artifacts(tmp_path, artifacts, doc_id)
    _seed_stale_stage4_cache(artifacts)
    _seed_stage3_meta(artifacts, strict_ingestion_config)

    if meta_state == "corrupt":
        artifacts.stage_meta_path("parse_visuals").write_text("{broken json", encoding="utf-8")
    elif meta_state == "mismatch":
        stale_fp = build_stage_fingerprint(
            "parse_visuals",
            strict_ingestion_config,
            parse_visuals_subdir=artifacts.parse_dir.name,
        )
        stale_fp["oracle_logic_version"] = -1
        artifacts.write_stage_meta("parse_visuals", stale_fp)

    calls: list[str] = []
    stale_cache_still_present_at_parse: list[bool] = []

    def _fake_parse(*args, **kwargs):
        calls.append("called")
        stale_cache_still_present_at_parse.append(
            (artifacts.parsed_visuals_dir / "Table_1.json").exists()
        )
        return TableParseResult(
            status="success",
            content="| Fresh | Value |\n|---|---|\n| new | 1 |",
        )

    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _fake_parse)
    _install_fake_pdf(monkeypatch)

    service = VisualParsingService(
        config=strict_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=strict_ingestion_config.ingestion_dir,
    )
    service._client = MagicMock()

    results = service.parse_visuals(doc_id, ["Table_1"])

    assert calls == ["called"]
    assert stale_cache_still_present_at_parse == [False]
    assert results["Table_1"].status == "success"
    assert "Fresh" in results["Table_1"].rendered_markdown
    doc_md = artifacts.document_md_path.read_text(encoding="utf-8")
    assert "Fresh" in doc_md
    assert "Stale" not in doc_md

    fp_s4 = build_stage_fingerprint(
        "parse_visuals",
        strict_ingestion_config,
        parse_visuals_subdir=artifacts.parse_dir.name,
    )
    assert artifacts.is_stage_cache_valid("parse_visuals", fingerprint=fp_s4)
    assert artifacts.has_valid_stage_meta("parse_visuals", fp_s4)


def test_stage04_oracle_version_bump_resets_cache(
    tmp_path: Path,
    strict_ingestion_config: IngestionConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario (c1): changing oracle_logic_version invalidates and regenerates Stage 04."""
    doc_id = "strict_oracle_bump"
    artifacts = ArtifactManager(doc_id, base_dir=strict_ingestion_config.ingestion_dir)
    _seed_doc_and_stage3_parse_artifacts(tmp_path, artifacts, doc_id)
    _seed_stale_stage4_cache(artifacts)
    _seed_stage3_meta(artifacts, strict_ingestion_config)
    # Cache was produced under the current oracle logic version.
    _seed_stage4_meta(artifacts, strict_ingestion_config)

    calls: list[str] = []

    def _fake_parse(*args, **kwargs):
        calls.append("called")
        return TableParseResult(status="success", content="| Fresh | Value |")

    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _fake_parse)
    _install_fake_pdf(monkeypatch)

    # Simulate a future oracle logic bump.
    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.profile_utils.ORACLE_LOGIC_VERSION",
        build_stage_fingerprint("parse_visuals", strict_ingestion_config)[
            "oracle_logic_version"
        ]
        + 1,
    )

    service = VisualParsingService(
        config=strict_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=strict_ingestion_config.ingestion_dir,
    )
    service._client = MagicMock()

    results = service.parse_visuals(doc_id, ["Table_1"])

    assert calls == ["called"]
    assert results["Table_1"].status == "success"
    assert "Stale" not in artifacts.document_md_path.read_text(encoding="utf-8")
    new_fp = build_stage_fingerprint(
        "parse_visuals",
        strict_ingestion_config,
        parse_visuals_subdir=artifacts.parse_dir.name,
    )
    assert new_fp["oracle_logic_version"] == 2 + 1
    assert artifacts.is_stage_cache_valid("parse_visuals", fingerprint=new_fp)


def test_stage04_profile_change_resets_cache(
    tmp_path: Path,
    strict_ingestion_config: IngestionConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Scenario (c2): changing the visual domain profile invalidates and regenerates Stage 04."""
    doc_id = "strict_profile_change"
    artifacts = ArtifactManager(doc_id, base_dir=strict_ingestion_config.ingestion_dir)
    _seed_doc_and_stage3_parse_artifacts(tmp_path, artifacts, doc_id)
    _seed_stale_stage4_cache(artifacts)

    # Stage 03 cache is already under the new profile; Stage 04 cache is stale (old profile).
    _seed_stage3_meta(artifacts, strict_ingestion_config, profile="generic")
    _seed_stage4_meta(artifacts, strict_ingestion_config, profile=None)

    calls: list[str] = []

    def _fake_parse(*args, **kwargs):
        calls.append("called")
        return TableParseResult(status="success", content="| Fresh | Value |")

    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _fake_parse)
    _install_fake_pdf(monkeypatch)

    service = VisualParsingService(
        config=strict_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=strict_ingestion_config.ingestion_dir,
        visual_domain_profile="generic",
    )
    service._client = MagicMock()

    results = service.parse_visuals(doc_id, ["Table_1"])

    assert calls == ["called"]
    assert results["Table_1"].status == "success"
    assert "Stale" not in artifacts.document_md_path.read_text(encoding="utf-8")
    new_fp = build_stage_fingerprint(
        "parse_visuals",
        strict_ingestion_config,
        visual_domain_profile=service.visual_domain_profile,
        parse_visuals_subdir=artifacts.parse_dir.name,
    )
    assert artifacts.is_stage_cache_valid("parse_visuals", fingerprint=new_fp)


def test_stage03_invalidation_cascades_to_stage04_and_render_outputs(tmp_path: Path) -> None:
    """Scenario (d): Stage 03 invalidation clears Stage 04 cache/meta and render artifacts."""
    artifacts = ArtifactManager("strict_cascade", base_dir=tmp_path)
    artifacts.save_text(artifacts.text_md_path, "Stage 1 text")
    artifacts.save_json(artifacts.placeholders_json_path, [])
    artifacts.save_json(artifacts.manifest_json_path, {"visuals": [], "discarded_ids": []})
    artifacts.save_text(artifacts.manifest_enriched_text_path, "Stage 2 stubs")
    artifacts.save_page_bboxes(
        1,
        PageLocalization(
            page=1,
            boxes=[VisualBox(id="Table_1", found=True, box_2d=[0, 0, 100, 100])],
        ),
    )
    artifacts.crops_dir.mkdir(parents=True, exist_ok=True)
    (artifacts.crops_dir / "Table_1__p1.png").write_bytes(b"png")
    artifacts.write_stage_meta("segment_and_crop_visuals_elements", {"stage": "stub"})
    artifacts.parsed_visuals_dir.mkdir(parents=True, exist_ok=True)
    artifacts.save_json(artifacts.parsed_visuals_dir / "Table_1.json", {"status": "success"})
    artifacts.write_stage_meta("parse_visuals", {"stage": "stub"})
    artifacts.save_text(artifacts.document_md_path, "Enriched document")
    artifacts.save_json(
        artifacts.summary_json_path,
        PipelineSummary(
            total_placeholders=2,
            total_manifest_visuals=1,
            total_parsed_visuals=1,
            counts_by_type={"table": 1},
            counts_by_status={"success": 1},
            not_localized_visual_ids=["Table_1"],
            t4_skipped_calls=1,
            t4_fallback_calls=1,
            silent_error_retries=2,
            stages_usage={
                "parse_text": StageUsage(
                    calls=1,
                    total_tokens=100,
                    cost_usd=0.01,
                ),
                "classify": StageUsage(
                    calls=1,
                    total_tokens=50,
                    cost_usd=0.005,
                ),
                "localize_visuals": StageUsage(
                    calls=1,
                    total_tokens=30,
                    cost_usd=0.002,
                ),
                "parse_table": StageUsage(
                    calls=1,
                    total_tokens=40,
                    cost_usd=0.003,
                ),
            },
        ),
    )
    artifacts.save_json(artifacts.visual_entity_status_path, {"entries": []})

    artifacts.invalidate_from_stage("segment_and_crop_visuals_elements")

    # Earlier stages survive, including Stage 02 clean stub snapshot.
    assert artifacts.has_parse_text_artifact()
    assert artifacts.manifest_json_path.exists()
    assert artifacts.manifest_enriched_text_path.exists()
    assert artifacts.pages_dir.exists()

    # Stage 03 and Stage 04 caches + metadata are removed.
    assert not artifacts.has_localize_artifact()
    assert not artifacts.stage_meta_path("segment_and_crop_visuals_elements").exists()
    assert not (artifacts.crops_dir / "Table_1__p1.png").exists()
    assert not list(artifacts.parsed_visuals_dir.glob("*.json"))
    assert not artifacts.stage_meta_path("parse_visuals").exists()

    # Render outputs depending on Stage 04 are cleared as well, but summary.json
    # survives with Stage 01/02 telemetry and only Stage 03/04 fields reset.
    assert not artifacts.document_md_path.exists()
    assert artifacts.summary_json_path.exists()
    assert not artifacts.visual_entity_status_path.exists()

    summary = PipelineSummary.model_validate(
        artifacts.load_json(artifacts.summary_json_path)
    )
    assert summary.total_placeholders == 2
    assert summary.total_manifest_visuals == 1
    assert summary.counts_by_type == {"table": 1}
    assert summary.total_parsed_visuals == 0
    assert summary.counts_by_status == {}
    assert summary.not_localized_visual_ids == []
    assert summary.t4_skipped_calls == 0
    assert summary.t4_fallback_calls == 0
    assert summary.silent_error_retries == 0
    assert set(summary.stages_usage) == {"parse_text", "classify"}
    assert summary.stages_usage["parse_text"].total_tokens == 100
    assert summary.stages_usage["classify"].total_tokens == 50
    assert summary.cost_usd_total == pytest.approx(0.015)


def test_stage04_invalidation_preserves_stage01_02_usage_and_resets_stage04(
    tmp_path: Path,
    strict_ingestion_config: IngestionConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-running Stage 04 keeps Stage 01/02 usage and does not accumulate old Stage 04 deltas."""
    doc_id = "strict_summary_rerun"
    artifacts = ArtifactManager(doc_id, base_dir=strict_ingestion_config.ingestion_dir)
    _seed_doc_and_stage3_parse_artifacts(tmp_path, artifacts, doc_id)
    _seed_stage3_meta(artifacts, strict_ingestion_config)
    _seed_stage4_meta(artifacts, strict_ingestion_config)
    artifacts.save_json(
        artifacts.summary_json_path,
        PipelineSummary(
            total_placeholders=1,
            total_manifest_visuals=1,
            counts_by_type={"table": 1},
            stages_usage={
                "parse_text": StageUsage(
                    calls=1,
                    prompt_tokens=80,
                    candidates_tokens=20,
                    total_tokens=100,
                    cost_usd=0.01,
                ),
                "classify": StageUsage(
                    calls=1,
                    prompt_tokens=40,
                    candidates_tokens=10,
                    total_tokens=50,
                    cost_usd=0.005,
                ),
            },
        ),
    )
    _install_fake_pdf(monkeypatch)

    client = GeminiClient(strict_ingestion_config.gemini, api_key="dummy")
    parse_calls = {"n": 0}

    def _fake_parse(c, vis, crops, cap, config, context=""):
        parse_calls["n"] += 1
        if parse_calls["n"] == 1:
            c.record_usage(
                "parse_table",
                prompt_tokens=100,
                candidates_tokens=10,
                total_tokens=110,
                cost_usd=0.02,
            )
        else:
            c.record_usage(
                "parse_table",
                prompt_tokens=250,
                candidates_tokens=10,
                total_tokens=260,
                cost_usd=0.03,
            )
        return TableParseResult(status="success", table_body="| A |\n|---|\n| 1 |")

    monkeypatch.setattr("ae.ingestion.service.parse_single_visual", _fake_parse)
    # Avoid a Stage 03 decomposition LLM call: reuse the seeded cache.
    monkeypatch.setattr(
        "ae.ingestion.service.decompose_visual",
        lambda *a, **kw: VisualDecomposition(mode="single", single_type="table"),
    )

    service = VisualParsingService(
        config=strict_ingestion_config,
        pdf_dir=tmp_path,
        ingestion_dir=strict_ingestion_config.ingestion_dir,
    )
    service._client = client

    service.parse_visuals(doc_id, ["Table_1"])
    summary_after_run1 = PipelineSummary.model_validate(
        artifacts.load_json(artifacts.summary_json_path)
    )
    assert summary_after_run1.stages_usage["parse_text"].total_tokens == 100
    assert summary_after_run1.stages_usage["classify"].total_tokens == 50
    assert summary_after_run1.stages_usage["parse_table"].total_tokens == 110
    assert summary_after_run1.stages_usage["parse_table"].calls == 1
    assert summary_after_run1.cost_usd_total == pytest.approx(0.035)

    artifacts.invalidate_from_stage("parse_visuals")
    assert artifacts.summary_json_path.exists()
    summary_after_invalidation = PipelineSummary.model_validate(
        artifacts.load_json(artifacts.summary_json_path)
    )
    assert set(summary_after_invalidation.stages_usage) == {"parse_text", "classify"}
    assert summary_after_invalidation.cost_usd_total == pytest.approx(0.015)
    assert summary_after_invalidation.total_parsed_visuals == 0

    # Recreate pre-Stage-04 render input invalidated as a cascaded artifact.
    _seed_doc_and_stage3_parse_artifacts(tmp_path, artifacts, doc_id)
    service.parse_visuals(doc_id, ["Table_1"])

    summary_after_run2 = PipelineSummary.model_validate(
        artifacts.load_json(artifacts.summary_json_path)
    )
    # Stage 01/02 telemetry survives intact.
    assert summary_after_run2.stages_usage["parse_text"].total_tokens == 100
    assert summary_after_run2.stages_usage["parse_text"].cost_usd == pytest.approx(0.01)
    assert summary_after_run2.stages_usage["classify"].total_tokens == 50
    assert summary_after_run2.stages_usage["classify"].cost_usd == pytest.approx(0.005)
    # Stage 04 reflects only the second run (M), not N + M.
    assert summary_after_run2.stages_usage["parse_table"].total_tokens == 260
    assert summary_after_run2.stages_usage["parse_table"].calls == 1
    assert summary_after_run2.stages_usage["parse_table"].cost_usd == pytest.approx(0.03)
    assert summary_after_run2.cost_usd_total == pytest.approx(0.045)


def test_stage04_isolated_subdir_uses_its_own_meta_and_preserves_sibling(tmp_path: Path) -> None:
    """Fingerprints/cache metadata remain scoped to an isolated parse_visuals_subdir."""
    cfg = IngestionConfig(
        provider="gemini",
        ingestion_dir=tmp_path / "ingestion",
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"),
        ),
    )
    isolated = ArtifactManager(
        "strict_subdir", base_dir=cfg.ingestion_dir, parse_visuals_subdir="04_parse_visuals_n1"
    )
    default = ArtifactManager("strict_subdir", base_dir=cfg.ingestion_dir)

    isolated.save_json(isolated.parsed_visuals_dir / "Table_1.json", {"status": "success"})
    fp_n1 = build_stage_fingerprint(
        "parse_visuals",
        cfg,
        parse_visuals_subdir="04_parse_visuals_n1",
    )
    fp_default = build_stage_fingerprint(
        "parse_visuals",
        cfg,
        parse_visuals_subdir="04_parse_visuals",
    )
    isolated.write_stage_meta("parse_visuals", fp_n1)
    default.save_json(default.parsed_visuals_dir / "Table_1.json", {"status": "success"})
    default.write_stage_meta("parse_visuals", fp_default)

    assert isolated.stage_meta_path("parse_visuals").parent == isolated.parse_dir
    assert isolated.has_valid_stage_meta("parse_visuals", fp_n1)
    assert not isolated.has_valid_stage_meta("parse_visuals", fp_default)

    isolated.invalidate_from_stage("parse_visuals")
    assert not isolated.has_valid_stage_meta("parse_visuals", fp_n1)
    assert not (isolated.parsed_visuals_dir / "Table_1.json").exists()
    # A sibling cache directory for the same document is untouched.
    assert default.has_valid_stage_meta("parse_visuals", fp_default)
    assert (default.parsed_visuals_dir / "Table_1.json").exists()
