"""Targeted tests for Stage 03/04 ingestion improvements."""

from __future__ import annotations

import pymupdf as fitz

from ae.core.config.optimization_settings import (
    GeminiDefaultsConfig,
    GeminiParserConfig,
    IngestionConfig,
)
from ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements import (
    compute_crop_rect_and_dpi,
)


def _cfg() -> IngestionConfig:
    return IngestionConfig(
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"))
    )


def test_compute_crop_padding_uses_bbox_and_clips_to_page() -> None:
    page_rect = fitz.Rect(0, 0, 600, 800)
    cfg = _cfg().gemini.crop
    # bbox: width=60pt (x 480..540), height=80pt (y 560..640)
    clip, _ = compute_crop_rect_and_dpi([700, 800, 800, 900], page_rect, cfg)
    assert clip.x0 == 480 - 3
    assert clip.x1 == 540 + 3
    assert clip.y0 == 560 - 4
    assert clip.y1 == 640 + 4

    # Top-left corner bbox clips padding at page boundary and keeps bbox-based padding.
    clip_tl, _ = compute_crop_rect_and_dpi([0, 0, 250, 200], page_rect, cfg)
    assert clip_tl.x0 == 0
    assert clip_tl.y0 == 0
    assert clip_tl.x1 == 120 + 6
    assert clip_tl.y1 == 200 + 10
