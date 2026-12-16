"""Targeted tests for Stage 03/04 ingestion improvements."""

from __future__ import annotations

from pathlib import Path

import pymupdf as fitz
from PIL import Image

from ae.core.config.optimization_settings import (
    GeminiDefaultsConfig,
    GeminiParserConfig,
    IngestionConfig,
)
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.schemas import ManifestVisual, VisualBox
from ae.ingestion.parsers.gemini.stages.parse_visuals import (
    _COORDINATION_PROMPT_BLOCK,
    compose_parse_prompt,
    split_parse_prompt,
)
from ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements import (
    _expand_clip_rect_for_border_touch,
    compute_crop_rect_and_dpi,
    crop_elements,
    detect_border_touch,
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


def test_detect_border_touch_ignores_antialiased_background() -> None:
    img = Image.new("RGB", (200, 200), (255, 255, 255))
    px = img.load()
    # Near-white antialias noise must not count as ink.
    for x in range(40):
        px[x, 0] = (250, 250, 250)
    assert not any(detect_border_touch(img).values())

    # A dark stroke touching the right side is detected there only.
    for y in range(80, 120):
        px[198, y] = (20, 20, 20)
        px[199, y] = (20, 20, 20)
    touches = detect_border_touch(img)
    assert touches["right"] is True
    assert not touches["left"]
    assert not touches["top"]
    assert not touches["bottom"]


def test_expand_clip_rect_respects_sibling_and_parent_bounds() -> None:
    parent = fitz.Rect(0, 0, 300, 300)
    clip = fitz.Rect(120, 120, 180, 180)
    touches = {"left": True, "top": False, "right": False, "bottom": False}

    # No sibling: left side expands.
    expanded, statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [],
        touches,
        expand_x=10.0,
        expand_y=10.0,
    )
    assert expanded.x0 == 110.0
    assert statuses["left"] == "expanded"

    # Close sibling in left direction: expansion stops before it or blocks.
    sibling = fitz.Rect(100, 120, 112, 180)
    expanded_sib, statuses_sib = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [sibling],
        touches,
        expand_x=10.0,
        expand_y=10.0,
    )
    assert expanded_sib.x0 >= sibling.x1
    assert statuses_sib["left"] in ("expanded_capped_by_sibling", "blocked_by_sibling")

    # Sibling overlapping the current crop cannot be escaped without capture.
    overlapping = fitz.Rect(100, 120, 130, 180)
    blocked, statuses_blocked = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [overlapping],
        touches,
        expand_x=10.0,
        expand_y=10.0,
    )
    assert blocked == clip
    assert statuses_blocked["left"] == "blocked_by_sibling"


def _make_border_touch_pdf(tmp_path: Path) -> Path:
    pdf_path = tmp_path / "border_touch.pdf"
    doc = fitz.open()
    page = doc.new_page(width=300, height=300)
    # Patch touching the left edge of the element crop (box_2d 40..60% -> x 120..180,
    # padded clip x0=117). Only the left side is touched.
    page.draw_rect(fitz.Rect(117, 140, 123, 160), color=None, fill=(0, 0, 0))
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


def test_crop_elements_border_touch_expands_without_sibling_and_logs_blocked_sibling(
    tmp_path: Path,
) -> None:
    pdf_path = _make_border_touch_pdf(tmp_path)
    cfg = _cfg()
    visual_clip_rect = fitz.Rect(0, 0, 300, 300)
    box = VisualBox(id="elem_1", box_2d=[400, 400, 600, 600], found=True)
    far_sibling = VisualBox(id="elem_far", box_2d=[400, 700, 600, 900], found=True)

    artifacts = ArtifactManager("expanded", base_dir=tmp_path / "out")
    crops = crop_elements(
        pdf_path,
        "Figure_X",
        1,
        visual_clip_rect,
        [box, far_sibling],
        artifacts,
        cfg,
    )
    expanded_path = crops["elem_1"][0]
    with Image.open(expanded_path) as im:
        expanded_touches = detect_border_touch(im)
        expanded_size = im.size
    assert expanded_touches["left"] is False
    meta = artifacts.load_json(artifacts.debug_dir / "Figure_X_border_touch.json")
    assert meta["events"][0]["element_id"] == "elem_1"
    assert meta["events"][0]["statuses"]["left"] == "expanded"

    # With an overlapping/close sibling on the left, expansion is blocked and recorded.
    artifacts_blocked = ArtifactManager("blocked", base_dir=tmp_path / "out")
    close_sibling = VisualBox(id="elem_close", box_2d=[450, 300, 550, 500], found=True)
    crops_blocked = crop_elements(
        pdf_path,
        "Figure_Y",
        1,
        visual_clip_rect,
        [box, close_sibling],
        artifacts_blocked,
        cfg,
    )
    blocked_path = crops_blocked["elem_1"][0]
    with Image.open(blocked_path) as im_blocked:
        blocked_touches = detect_border_touch(im_blocked)
        blocked_size = im_blocked.size
    assert blocked_size[0] < expanded_size[0]
    assert blocked_touches["left"] is True
    meta_blocked = artifacts_blocked.load_json(
        artifacts_blocked.debug_dir / "Figure_Y_border_touch.json"
    )
    assert meta_blocked["events"][0]["statuses"]["left"] == "blocked_by_sibling"


def test_coordination_prompt_block_is_profile_gated_and_organic_prompt_unchanged() -> None:
    vis = ManifestVisual(
        id="Figure_1",
        type="molecular_structure",
        pages=[1],
        description="Structure",
        panel_label="A",
    )
    organic_sys, organic_user, _ = split_parse_prompt(
        vis,
        "Caption",
        1,
        context="Context",
        visual_domain_profile="organic_molecules",
    )
    organic_composed, _ = compose_parse_prompt(
        vis,
        "Caption",
        1,
        context="Context",
        visual_domain_profile="organic_molecules",
    )
    coord_sys, coord_user, _ = split_parse_prompt(
        vis,
        "Caption",
        1,
        context="Context",
        visual_domain_profile="coordination_complexes",
    )
    coord_composed, _ = compose_parse_prompt(
        vis,
        "Caption",
        1,
        context="Context",
        visual_domain_profile="coordination_complexes",
    )

    for text in (organic_sys, organic_composed):
        assert _COORDINATION_PROMPT_BLOCK.strip() not in text
        assert "Coordination Complex Rules" not in text
        assert "dative bonds" not in text.lower()
    for text in (coord_sys, coord_composed):
        assert _COORDINATION_PROMPT_BLOCK.strip() in text
        assert "dative bonds" in text.lower()
        assert "[PH]" in text and "[SH]" in text
        assert "attachment_points" in text
    # User prompt does not change with the profile block; only static system rules do.
    assert organic_user == coord_user
