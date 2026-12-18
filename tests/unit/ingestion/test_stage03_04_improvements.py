"""Targeted tests for Stage 03/04 ingestion improvements."""

from __future__ import annotations

import ast
import concurrent.futures
import contextlib
import hashlib
import inspect
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf as fitz
import pytest
from PIL import Image

from ae.core.config.optimization_settings import (
    GeminiDefaultsConfig,
    GeminiParserConfig,
    IngestionConfig,
)
from ae.core.schema.config import resolve_visual_domain_profile
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
from ae.ingestion.parsers.gemini.schemas import (
    ChemicalEntity,
    ElementManifestItem,
    ElementSelectionResult,
    ManifestVisual,
    MolecularParseResult,
    TableParseResult,
    VisualBox,
    VisualDecomposition,
)
from ae.ingestion.parsers.gemini.stages.ocsr_oracle import (
    _is_coordination_chembl_artifact,
    _parse_oracle_mol,
    check_chembl_structure_detailed,
)
from ae.ingestion.parsers.gemini.stages.parse_visuals import (
    _COORDINATION_PROMPT_BLOCK,
    _read_prompt,
    compose_parse_prompt,
    parse_single_visual,
    split_parse_prompt,
)
from ae.ingestion.parsers.gemini.stages.rdkit_validation import _render_smiles_to_pil
from ae.ingestion.parsers.gemini.stages.silent_error_guard import (
    _molecular_entity_panel,
    _panel_range_labels,
    detect_visual_parse_silent_error,
)
from ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements import (
    _expand_clip_rect_for_border_touch,
    _initial_element_crop_rect,
    _is_partial_sibling_overlap,
    compute_crop_rect_and_dpi,
    crop_elements,
    decompose_visual,
    detect_border_touch,
    select_elements_by_hint,
)


@pytest.fixture
def fake_chembl_checker(monkeypatch):
    from chembl_structure_pipeline import checker as chembl_checker

    state: dict[str, list[str]] = {"messages": []}

    def _fake_check_molblock(_molblock):
        return [(6, message) for message in state["messages"]]

    monkeypatch.setattr(chembl_checker, "check_molblock", _fake_check_molblock)
    return state


def _cfg() -> IngestionConfig:
    return IngestionConfig(
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"))
    )


def test_select_elements_by_hint_forwards_minimal_thinking_and_sufficient_max_tokens() -> None:
    cfg = _cfg()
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
    kwargs = mock_client.generate_structured.call_args.kwargs
    assert kwargs["thinking_level"] == "minimal"
    assert kwargs["max_output_tokens"] >= 2048
    assert kwargs["temperature"] == cfg.gemini.stages.decompose.model.temperature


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

    # A shallow/partial overlap with confirmed ink allows only a bounded micro-step.
    partial_sibling = fitz.Rect(115, 140, 130, 150)
    micro, statuses_micro = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [partial_sibling],
        touches,
        expand_x=10.0,
        expand_y=10.0,
    )
    assert statuses_micro["left"] == "expanded_micro_step"
    assert clip.x0 - 0.5 <= micro.x0 < clip.x0


def test_partial_sibling_overlap_accepts_close_non_overlapping_neighbor() -> None:
    clip = fitz.Rect(0, 0, 100, 100)
    sibling = fitz.Rect(100.5, 10, 120, 30)

    assert _is_partial_sibling_overlap(sibling, clip, "right") is True

    expanded, statuses = _expand_clip_rect_for_border_touch(
        clip,
        fitz.Rect(0, 0, 300, 300),
        [sibling],
        {"right": True},
        expand_x=1.0,
        expand_y=1.0,
    )
    assert statuses["right"] == "expanded_micro_step"
    assert expanded.x1 == 100.5
    assert expanded.height >= 1.0
    assert max(0.0, min(expanded.x1, sibling.x1) - max(expanded.x0, sibling.x0)) == 0.0


@pytest.mark.parametrize(
    ("side", "hard", "partial"),
    [
        ("left", fitz.Rect(80, 100, 100, 200), fitz.Rect(80, 100, 105, 115)),
        ("right", fitz.Rect(200, 100, 220, 200), fitz.Rect(195, 100, 220, 115)),
        ("top", fitz.Rect(100, 80, 200, 100), fitz.Rect(100, 80, 115, 105)),
        ("bottom", fitz.Rect(100, 200, 200, 220), fitz.Rect(100, 195, 115, 220)),
    ],
)
def test_expand_clip_rect_micro_step_requires_all_blockers_partial(
    side: str, hard: fitz.Rect, partial: fitz.Rect
) -> None:
    parent = fitz.Rect(0, 0, 300, 300)
    clip = fitz.Rect(100, 100, 200, 200)
    touches = {name: name == side for name in ("left", "right", "top", "bottom")}

    assert _is_partial_sibling_overlap(hard, clip, side) is False
    assert _is_partial_sibling_overlap(partial, clip, side) is True

    expanded, statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [hard, partial],
        touches,
        expand_x=1.0,
        expand_y=1.0,
    )
    assert expanded == clip
    assert statuses[side] == "blocked_by_sibling"
    assert expanded.width >= 1.0
    assert expanded.height >= 1.0


def test_expand_clip_rect_micro_step_is_axis_specific() -> None:
    parent = fitz.Rect(0, 0, 300, 300)
    clip = fitz.Rect(100, 100, 200, 200)

    # Horizontal micro-step follows expand_x (1/3), not the larger expand_y (2.0).
    right_partial = fitz.Rect(198, 150, 220, 165)
    horizontal, horizontal_statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [right_partial],
        {"right": True},
        expand_x=1.0 / 3.0,
        expand_y=2.0,
    )
    assert horizontal_statuses["right"] == "expanded_micro_step"
    assert horizontal.x1 == pytest.approx(clip.x1 + 1.0 / 3.0)

    # Vertical micro-step follows expand_y (0.2), not the larger expand_x (6.0).
    bottom_partial = fitz.Rect(150, 198, 165, 220)
    vertical, vertical_statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [bottom_partial],
        {"bottom": True},
        expand_x=6.0,
        expand_y=0.2,
    )
    assert vertical_statuses["bottom"] == "expanded_micro_step"
    assert vertical.y1 == pytest.approx(clip.y1 + 0.2)

    # Zero horizontal step must not produce a pseudo micro-expansion.
    zero_x, zero_x_statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [right_partial],
        {"right": True},
        expand_x=0.0,
        expand_y=6.0,
    )
    assert zero_x == clip
    assert zero_x_statuses["right"] == "blocked_by_sibling"


def test_expand_clip_rect_bottom_detects_sibling_at_safety_boundary() -> None:
    clip = fitz.Rect(0, 0, 100, 100)
    parent = fitz.Rect(0, 0, 100, 200)
    sibling = fitz.Rect(0, 101.995, 100, 150)

    expanded, statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [sibling],
        {"bottom": True},
        expand_x=0.0,
        expand_y=1.0,
    )

    assert expanded.y1 == pytest.approx(100.995)
    assert statuses["bottom"] == "expanded_capped_by_sibling"


def test_expand_clip_rect_bottom_blocks_equal_safety_boundary_below_min_expand() -> None:
    clip = fitz.Rect(0, 0, 100, 100)
    parent = fitz.Rect(0, 0, 100, 200)
    sibling = fitz.Rect(0, 101.125, 100, 150)

    expanded, statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [sibling],
        {"bottom": True},
        expand_x=0.0,
        expand_y=0.125,
    )

    assert expanded == clip
    assert statuses["bottom"] == "blocked_by_sibling"


@pytest.mark.parametrize(
    ("side", "sibling", "attr", "expected"),
    [
        ("left", fitz.Rect(80, 150, 89.5, 160), "x0", 90.5),
        ("right", fitz.Rect(210.5, 150, 220, 160), "x1", 209.5),
        ("top", fitz.Rect(150, 80, 160, 89.5), "y0", 90.5),
        ("bottom", fitz.Rect(150, 210.5, 160, 220), "y1", 209.5),
    ],
)
def test_expand_clip_rect_respects_safety_gap_for_all_sides(
    side: str, sibling: fitz.Rect, attr: str, expected: float
) -> None:
    parent = fitz.Rect(0, 0, 300, 300)
    clip = fitz.Rect(100, 100, 200, 200)
    touches = {name: name == side for name in ("left", "right", "top", "bottom")}

    expanded, statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [sibling],
        touches,
        expand_x=10.0,
        expand_y=10.0,
    )

    assert statuses[side] in ("expanded_capped_by_sibling", "blocked_by_sibling")
    assert getattr(expanded, attr) == pytest.approx(expected)
    if side == "left":
        assert expanded.x0 - sibling.x1 == pytest.approx(1.0)
    elif side == "right":
        assert sibling.x0 - expanded.x1 == pytest.approx(1.0)
    elif side == "top":
        assert expanded.y0 - sibling.y1 == pytest.approx(1.0)
    else:
        assert sibling.y0 - expanded.y1 == pytest.approx(1.0)
    assert not expanded.is_empty
    assert expanded.width >= 1.0
    assert expanded.height >= 1.0
    assert expanded.x0 < expanded.x1
    assert expanded.y0 < expanded.y1


@pytest.mark.parametrize(
    ("side", "sibling", "attr", "expected"),
    [
        ("left", fitz.Rect(78, 150, 88, 160), "x0", 90.0),
        ("right", fitz.Rect(212, 150, 222, 160), "x1", 210.0),
        ("top", fitz.Rect(150, 78, 160, 88), "y0", 90.0),
        ("bottom", fitz.Rect(150, 212, 160, 222), "y1", 210.0),
    ],
)
def test_expand_clip_rect_ignores_sibling_beyond_safety_gap(
    side: str, sibling: fitz.Rect, attr: str, expected: float
) -> None:
    parent = fitz.Rect(0, 0, 300, 300)
    clip = fitz.Rect(100, 100, 200, 200)
    touches = {name: name == side for name in ("left", "right", "top", "bottom")}

    expanded, statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [sibling],
        touches,
        expand_x=10.0,
        expand_y=10.0,
    )

    assert statuses[side] == "expanded"
    assert getattr(expanded, attr) == pytest.approx(expected)
    assert not expanded.is_empty
    assert expanded.width >= 1.0
    assert expanded.height >= 1.0
    assert expanded.x0 < expanded.x1
    assert expanded.y0 < expanded.y1


@pytest.mark.parametrize(
    ("side", "clip", "sibling", "attr", "expected"),
    [
        ("left", fitz.Rect(101, 100, 200, 200), fitz.Rect(80, 100, 100, 200), "x0", 100.0),
        ("right", fitz.Rect(30, 100, 101, 200), fitz.Rect(102, 100, 130, 200), "x1", 102.0),
        ("top", fitz.Rect(100, 101, 200, 200), fitz.Rect(100, 80, 200, 100), "y0", 100.0),
        ("bottom", fitz.Rect(100, 30, 200, 101), fitz.Rect(100, 102, 200, 130), "y1", 102.0),
    ],
)
def test_expand_clip_rect_keeps_safety_for_foreign_but_reaches_same_element_boundary(
    side: str,
    clip: fitz.Rect,
    sibling: fitz.Rect,
    attr: str,
    expected: float,
) -> None:
    parent = fitz.Rect(0, 0, 300, 300)
    touches = {name: name == side for name in ("left", "right", "top", "bottom")}

    foreign, foreign_statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [sibling],
        touches,
        expand_x=10.0,
        expand_y=10.0,
    )
    assert foreign == clip
    assert foreign_statuses[side] == "blocked_by_sibling"

    same, same_statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [],
        touches,
        expand_x=10.0,
        expand_y=10.0,
        same_element_rects=[sibling],
    )
    assert getattr(same, attr) == pytest.approx(expected)
    assert same_statuses[side] in ("expanded", "expanded_capped_by_sibling")


def test_expand_clip_rect_same_element_does_not_micro_step_into_extra_box() -> None:
    parent = fitz.Rect(0, 0, 300, 300)
    clip = fitz.Rect(30, 100, 201, 200)
    same_element = fitz.Rect(201.1, 150, 220, 165)

    expanded, statuses = _expand_clip_rect_for_border_touch(
        clip,
        parent,
        [],
        {"right": True},
        expand_x=10.0,
        expand_y=10.0,
        same_element_rects=[same_element],
    )

    assert expanded == clip
    assert statuses["right"] == "blocked_by_sibling"


def test_initial_element_padding_capped_at_sibling_gap_midpoint() -> None:
    part = fitz.Rect(100, 100, 200, 200)
    page = fitz.Rect(0, 0, 400, 400)
    right_sib = fitz.Rect(220, 100, 300, 200)  # gap 20 -> midpoint 210
    bottom_sib = fitz.Rect(100, 210, 200, 300)  # gap 10 -> midpoint 205
    diagonal_far = fitz.Rect(260, 260, 300, 300)  # diagonal, must not constrain

    rect = _initial_element_crop_rect(
        part,
        page,
        [right_sib, bottom_sib, diagonal_far],
        pad_x=30.0,
        pad_y=30.0,
    )
    assert rect.x0 == 70.0
    assert rect.y0 == 70.0
    assert rect.x1 == 210.0  # capped at midpoint, not 230 (would enter right sibling)
    assert rect.y1 == 205.0  # capped at midpoint, not 230 (would enter bottom sibling)
    assert not rect.intersects(right_sib)
    assert not rect.intersects(bottom_sib)

    # Overlapping siblings are not treated as non-overlapping gap neighbors.
    overlapping = fitz.Rect(180, 100, 230, 200)
    rect_overlap = _initial_element_crop_rect(
        part, page, [overlapping], pad_x=10.0, pad_y=10.0
    )
    assert rect_overlap.x1 == 210.0


def test_crop_elements_iterative_border_touch_stops_and_caps_at_three_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_path = _make_border_touch_pdf(tmp_path)
    cfg = _cfg()
    visual_clip_rect = fitz.Rect(0, 0, 300, 300)
    box = VisualBox(id="elem_1", box_2d=[400, 400, 600, 600], found=True)

    # Stop as soon as ink no longer touches: initial detect + 2 re-detects, 2 short steps.
    call_count = {"n": 0}

    def _fake_detect_stop(_img):
        call_count["n"] += 1
        touched = call_count["n"] <= 2
        return {"top": False, "bottom": False, "left": touched, "right": False}

    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements."
        "detect_border_touch",
        _fake_detect_stop,
    )
    artifacts_stop = ArtifactManager("iter_stop", base_dir=tmp_path / "out")
    crop_elements(
        pdf_path,
        "Figure_Stop",
        1,
        visual_clip_rect,
        [box],
        artifacts_stop,
        cfg,
    )
    assert call_count["n"] == 3
    meta_stop = artifacts_stop.load_json(
        artifacts_stop.debug_dir / "Figure_Stop_border_touch.json"
    )
    event_stop = meta_stop["events"][0]
    assert event_stop["iterations"] == 2
    assert event_stop["statuses"]["left"].startswith("expanded")
    assert event_stop["original_rect"][0] - event_stop["final_rect"][0] == pytest.approx(
        1.0, abs=0.05
    )

    # Persistent touch reaches the 3-step limit (initial detect + 3 re-detects).
    limit_count = {"n": 0}

    def _fake_detect_always(_img):
        limit_count["n"] += 1
        return {"top": False, "bottom": False, "left": True, "right": False}

    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements."
        "detect_border_touch",
        _fake_detect_always,
    )
    artifacts_limit = ArtifactManager("iter_limit", base_dir=tmp_path / "out")
    crop_elements(
        pdf_path,
        "Figure_Limit",
        1,
        visual_clip_rect,
        [box],
        artifacts_limit,
        cfg,
    )
    assert limit_count["n"] == 4
    meta_limit = artifacts_limit.load_json(
        artifacts_limit.debug_dir / "Figure_Limit_border_touch.json"
    )
    event_limit = meta_limit["events"][0]
    assert event_limit["iterations"] == 3
    assert event_limit["original_rect"][0] - event_limit["final_rect"][0] == pytest.approx(
        1.5, abs=0.05
    )


def test_decompose_visual_retries_composite_with_empty_elements(tmp_path: Path) -> None:
    cfg = _cfg()
    img = tmp_path / "crop.png"
    img.write_bytes(b"png")
    artifacts = ArtifactManager("retry_ok", base_dir=tmp_path / "out")
    client = MagicMock()
    empty = VisualDecomposition(mode="composite", composition_template="<element id=\"x\" />")
    populated = VisualDecomposition(
        mode="composite",
        composition_template='<element id="e1" />',
        elements=[
            ElementManifestItem(
                element_id="e1",
                type="molecular_structure",
                label="A",
                description="left panel",
                box_2d=[10, 10, 500, 500],
            )
        ],
    )
    client.generate_structured.side_effect = [empty, populated]
    result = decompose_visual(
        client,
        "Figure_Retry",
        [img],
        "Figure Retry",
        "molecular_structure",
        artifacts,
        cfg,
    )
    assert client.generate_structured.call_count == 2
    retry_prompt = client.generate_structured.call_args_list[1].args[0][-1]
    assert 'mode="composite"' in retry_prompt
    assert "elements" in retry_prompt
    assert "<element id=" in retry_prompt
    assert len(result.elements) == 1
    assert result.elements[0].element_id == "e1"


def test_decompose_visual_marks_fallback_after_second_empty_composite(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = _cfg()
    img = tmp_path / "crop.png"
    img.write_bytes(b"png")
    artifacts = ArtifactManager("retry_fail", base_dir=tmp_path / "out")
    client = MagicMock()
    empty_a = VisualDecomposition(mode="composite", composition_template="<element id=\"x\" />")
    empty_b = VisualDecomposition(mode="composite", composition_template="<element id=\"y\" />")
    client.generate_structured.side_effect = [empty_a, empty_b]
    with caplog.at_level("WARNING"):
        result = decompose_visual(
            client,
            "Figure_Empty",
            [img],
            "Figure Empty",
            "molecular_structure",
            artifacts,
            cfg,
        )
    assert client.generate_structured.call_count == 2
    assert result.mode == "single"
    assert result.elements == []
    assert result.composition_template is None
    assert "composite_empty_elements_fallback" in caplog.text
    assert "normalizing to mode='single'" in caplog.text

    cached_data = artifacts.load_json(artifacts.decompositions_dir / "Figure_Empty.json")
    assert cached_data["mode"] == "single"
    assert cached_data["elements"] == []
    assert cached_data.get("composition_template") is None

    calls_after_first = client.generate_structured.call_count
    cached_result = decompose_visual(
        client,
        "Figure_Empty",
        [img],
        "Figure Empty",
        "molecular_structure",
        artifacts,
        cfg,
    )
    assert client.generate_structured.call_count == calls_after_first
    assert cached_result.mode == "single"
    assert cached_result.elements == []
    assert cached_result.composition_template is None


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


@pytest.mark.parametrize("same_element", [True, False])
def test_crop_elements_gap_safety_applies_only_to_foreign_elements(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    same_element: bool,
) -> None:
    pdf_path = _make_border_touch_pdf(tmp_path)
    cfg = _cfg()
    visual_clip_rect = fitz.Rect(0, 0, 400, 300)
    # Core x 40..80 pt; separated part x 82..112 pt => gap 2.0 pt, initial midpoint 81 pt.
    box = VisualBox(id="elem_1", box_2d=[100, 100, 200, 200], found=True)
    if same_element:
        box.extra_boxes_2d = [[50, 205, 250, 280]]
        elements = [box]
    else:
        sibling = VisualBox(id="elem_2", box_2d=[50, 205, 250, 280], found=True)
        elements = [box, sibling]

    monkeypatch.setattr(
        "ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements."
        "detect_border_touch",
        lambda _img: {"top": False, "bottom": False, "left": False, "right": True},
    )
    artifacts = ArtifactManager("gap_safety", base_dir=tmp_path / "out")
    crop_elements(pdf_path, "Figure_Gap", 1, visual_clip_rect, elements, artifacts, cfg)

    meta = artifacts.load_json(artifacts.debug_dir / "Figure_Gap_border_touch.json")
    event = next(
        ev
        for ev in meta["events"]
        if ev["element_id"] == "elem_1" and ev["part"] == 0
    )
    if same_element:
        assert event["final_rect"][2] == pytest.approx(82.0, abs=0.02)
        assert event["statuses"]["right"].startswith("expanded")
    else:
        assert event["final_rect"][2] == pytest.approx(81.0, abs=0.02)
        assert event["statuses"]["right"] == "blocked_by_sibling"


def test_chembl_layout_artifact_filter_only_when_coordination_enabled(
    fake_chembl_checker,
) -> None:
    fake_chembl_checker["messages"] = [
        "molecule has a crossed bond in a ring",
        "molecule has two (or more) atoms with exactly the same coordinates",
        "stereo mismatch on double bond",
    ]
    complex_smiles = (
        "C[B-]12O[N]3=C4CCCCC4=[N]([O-])->[Tc]<-345([Cl])"
        "(<-[N](O)=C3CCCCC3=[N]->4O1)<-[N](O)=C1CCCCC1=[N]->5O2"
    )
    mol = _parse_oracle_mol(complex_smiles, allow_coordination_complexes=True)
    assert mol is not None

    off = check_chembl_structure_detailed(mol, allow_coordination_complexes=False)
    off_msgs = [m.lower() for _, m in off]
    assert any("crossed bond in a ring" in m for m in off_msgs)
    assert any("exactly the same coordinates" in m for m in off_msgs)

    on = check_chembl_structure_detailed(mol, allow_coordination_complexes=True)
    on_msgs = [m.lower() for _, m in on]
    assert not any("crossed bond in a ring" in m for m in on_msgs)
    assert not any("exactly the same coordinates" in m for m in on_msgs)
    assert any("stereo mismatch on double bond" in m for m in on_msgs)

    # Direct helper gating: disabled by default, layout filter only for generated coords.
    assert not _is_coordination_chembl_artifact(
        mol,
        "molecule has a crossed bond in a ring",
        allow_coordination_complexes=False,
    )
    assert _is_coordination_chembl_artifact(
        mol,
        "molecule has a crossed bond in a ring",
        allow_coordination_complexes=True,
        generated_2d_layout=True,
    )
    assert not _is_coordination_chembl_artifact(
        mol,
        "molecule has a crossed bond in a ring",
        allow_coordination_complexes=True,
        generated_2d_layout=False,
    )

    # An explicit conformer means the coordinates were not generated by the checker path.
    from rdkit import Chem

    with_conf = Chem.Mol(mol)
    with_conf.AddConformer(Chem.Conformer(with_conf.GetNumAtoms()), assignId=True)
    with_conf_issues = check_chembl_structure_detailed(
        with_conf, allow_coordination_complexes=True
    )
    with_conf_msgs = [m.lower() for _, m in with_conf_issues]
    assert any("crossed bond in a ring" in m for m in with_conf_msgs)


def test_render_smiles_to_pil_high_resolution_organic_and_coordination() -> None:
    cases = [
        ("N[C@@H](Cc1cnc[nH]1)C(=O)O", False),
        ("[O]=[Tc+]123([O]CC[O]1)[N]1CC[N]2CC[N]3CC1", True),
    ]
    for smiles, allow_coord in cases:
        img = _render_smiles_to_pil(smiles, allow_coordination_complexes=allow_coord)
        assert img is not None
        assert isinstance(img, Image.Image)
        assert img.size == (1000, 1000)
        assert img.mode == "RGB"
        assert img.getpixel((0, 0)) == (255, 255, 255)
        # Ensure the drawing is not blank.
        assert img.convert("L").getextrema()[0] < 128


def test_render_smiles_to_pil_falls_back_when_cairo_unavailable(monkeypatch) -> None:
    from rdkit.Chem.Draw import rdMolDraw2D

    class _BrokenDrawer:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("cairo unavailable")

    monkeypatch.setattr(rdMolDraw2D, "MolDraw2DCairo", _BrokenDrawer)
    img = _render_smiles_to_pil("CCO")
    assert img is not None
    assert isinstance(img, Image.Image)
    assert img.mode == "RGB"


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
        assert text.count("### Coordination Complex Rules (OCSR):") == 1
        assert text.count(_COORDINATION_PROMPT_BLOCK.strip()) == 1
        assert text.count("- Use dative bonds") == 1
        assert "dative bonds" in text.lower()
        assert "[PH]" in text and "[SH]" in text
        assert "attachment_points" in text
    # User prompt does not change with the profile block; only static system rules do.
    assert organic_user == coord_user


def test_organic_molecular_prompt_equals_domain_neutral_base() -> None:
    base = _read_prompt("molecular_structure.txt")
    assert "Coordination Complex Rules" not in base
    assert "dative bonds" not in base.lower()
    assert "central metal" not in base.lower()

    idx_cap = base.index("Caption:")
    idx_rules = base.index("\n### ", idx_cap)
    expected_static = f"{base[:idx_cap].strip()}\n\n{base[idx_rules:].strip()}"

    vis = ManifestVisual(
        id="Figure_1",
        type="molecular_structure",
        pages=[1],
        description="Structure",
        panel_label="A",
    )
    organic_sys, _, _ = split_parse_prompt(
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
    assert organic_sys == expected_static
    assert organic_composed.startswith(base.split("Caption:", 1)[0])
    assert "Coordination Complex Rules" not in organic_composed
    assert "dative bonds" not in organic_composed.lower()


def test_coordination_molecular_prompt_has_no_duplicate_block_when_markush_disabled() -> None:
    vis = ManifestVisual(
        id="Figure_1",
        type="molecular_structure",
        pages=[1],
        description="Structure",
        panel_label="A",
    )
    profile = resolve_visual_domain_profile(
        {"name": "coordination_complexes", "enable_markush": False}
    )
    coord_sys, coord_user, _ = split_parse_prompt(
        vis,
        "Caption",
        1,
        context="Context",
        visual_domain_profile=profile,
    )
    coord_composed, _ = compose_parse_prompt(
        vis,
        "Caption",
        1,
        context="Context",
        visual_domain_profile=profile,
    )
    for text in (coord_sys, coord_composed):
        assert text.count("### Coordination Complex Rules (OCSR):") == 1
        assert text.count(_COORDINATION_PROMPT_BLOCK.strip()) == 1
        assert "Series & Markush expansion" not in text
    assert "Coordination Complex Rules" not in coord_user


def test_stage04_fingerprint_hashes_both_molecular_prompt_files() -> None:
    fp_org = build_stage_fingerprint(
        "parse_visuals", _cfg(), visual_domain_profile="organic_molecules"
    )
    fp_coord = build_stage_fingerprint(
        "parse_visuals", _cfg(), visual_domain_profile="coordination_complexes"
    )
    prompt_files = {
        "molecular_structure": "molecular_structure.txt",
        "molecular_structure_coordination": "molecular_structure_coordination.txt",
        "rdkit_correction": "rdkit_correction.txt",
        "rdkit_correction_coordination": "rdkit_correction_coordination.txt",
    }
    for fp in (fp_org, fp_coord):
        hashes = fp["prompts_sha256"]
        for key, filename in prompt_files.items():
            expected = hashlib.sha256(_read_prompt(filename).encode("utf-8")).hexdigest()[:16]
            assert hashes[key] == expected
    assert fp_org["visual_domain_profile"] != fp_coord["visual_domain_profile"]
    assert fp_org != fp_coord


def test_ingestion_yaml_stage03_decompose_gemini_settings() -> None:
    import yaml

    yaml_path = Path(__file__).resolve().parents[3] / "config" / "ingestion.yaml"
    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    cfg = IngestionConfig.model_validate(raw["ingestion"])
    dec = cfg.stages.decompose.model
    assert dec.provider == "gemini"
    assert dec.model == "gemini-3.8-flash"
    assert dec.temperature == 1.0
    assert dec.thinking_level == "medium"


@pytest.mark.parametrize(
    "description",
    [
        "C-N coupling",
        "O-H...O",
        "M-O bond",
        "Structure with C-N coupling and O-H...O bond",
    ],
)
def test_silent_guard_ignores_chemical_bonds_as_panel_ranges(description: str) -> None:
    result = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label="1", smiles="CCO")],
    )
    assert (
        detect_visual_parse_silent_error(
            result,
            "molecular_structure",
            caption=None,
            description=description,
        )
        is None
    )


def test_silent_guard_skips_panel_check_for_single_panel_label() -> None:
    result = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label="C", smiles="CCO")],
    )
    assert (
        detect_visual_parse_silent_error(
            result,
            "molecular_structure",
            caption="Figure 3 (A-E)",
            description="structure in panel C",
            panel_label="C",
        )
        is None
    )


def test_silent_guard_detects_real_missing_panel_with_typographic_dash() -> None:
    result = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label=label, smiles="CCO") for label in ("A", "B", "D", "E")],
    )
    assert (
        detect_visual_parse_silent_error(
            result,
            "molecular_structure",
            caption="Figure 3 (A\u2013E)",
            description="",
        )
        == "incomplete_molecular_panels"
    )


@pytest.mark.parametrize(
    ("text", "expected_labels"),
    [
        ("Figure 3 (A-E)", set("ABCDE")),
        ("Figure 3A\u2013E", set("ABCDE")),
        ("Fig. 3A-E", set("ABCDE")),
        ("Figure 3.1A-C", set("ABC")),
        ("Scheme 2 (A\u2013D)", set("ABCD")),
        ("Panels A-C", set("ABC")),
        ("Figure 3: A\u2013D", set("ABCD")),
        ("[A\u2013D]", set("ABCD")),
        ("(A\u2013C)", set("ABC")),
        ("Figure 1 (A\u2013L)", set("ABCDEFGHIJKL")),
    ],
)
def test_silent_guard_detects_panel_ranges_in_anchored_and_bracket_forms(
    text: str, expected_labels: set[str]
) -> None:
    assert _panel_range_labels(text, "") == expected_labels

    result = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label="A", smiles="CCO")],
    )
    assert (
        detect_visual_parse_silent_error(
            result,
            "molecular_structure",
            caption=text,
            description="",
        )
        == "incomplete_molecular_panels"
    )


@pytest.mark.parametrize(
    "text",
    [
        "2a\u20132l",
        "C-N",
        "O-H",
        "M-O",
        "N-C(O)",
        "Complex M-O",
        "Complexes with (C\u2013N) and (C\u2013O) chelates",
        "(M\u2013O)",
        "(C\u2013N)",
        "(A\u2013T)",
        "(A\u2013U)",
        "Figure 3 (E\u2013A)",
        "PanelsA-C",
    ],
)
def test_silent_guard_ignores_non_panel_ranges(text: str) -> None:
    assert _panel_range_labels(text, "") == set()

    result = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label="A", smiles="CCO")],
    )
    assert (
        detect_visual_parse_silent_error(
            result,
            "molecular_structure",
            caption=text,
            description="",
        )
        is None
    )


def test_silent_guard_molecular_entity_panel_labels() -> None:
    assert _molecular_entity_panel("3A") == "A"
    assert _molecular_entity_panel("3B") == "B"
    assert _molecular_entity_panel("3C") == "C"
    assert _molecular_entity_panel("3D") == "D"
    assert _molecular_entity_panel("3E") == "E"
    assert _molecular_entity_panel("3a") == "A"
    assert _molecular_entity_panel("Figure 3A") == "A"
    assert _molecular_entity_panel("Fig. 3D") == "D"
    assert _molecular_entity_panel("panel B") == "B"
    assert _molecular_entity_panel("Complex A") == "A"
    assert _molecular_entity_panel("Complex 2C") == "C"
    assert _molecular_entity_panel("(A)") == "A"
    assert _molecular_entity_panel("2a") == "A"
    assert _molecular_entity_panel("5f") == "F"


def test_silent_guard_figure_panel_range_with_numeric_compound_labels() -> None:
    result = MolecularParseResult(
        status="success",
        entities=[
            ChemicalEntity(label=label, smiles="CCO") for label in ("2a", "2b", "2c", "2d")
        ],
    )
    assert (
        detect_visual_parse_silent_error(
            result,
            "molecular_structure",
            caption="Figure 1 (A\u2013D)",
            description="",
        )
        is None
    )


def test_silent_guard_accepts_prefixed_panel_labels_and_detects_gap() -> None:
    complete = MolecularParseResult(
        status="success",
        entities=[
            ChemicalEntity(label=label, smiles="CCO") for label in ("3A", "3B", "3C", "3D", "3E")
        ],
    )
    assert (
        detect_visual_parse_silent_error(
            complete,
            "molecular_structure",
            caption="Figure 3 (A\u2013E)",
            description="",
        )
        is None
    )

    missing_c = MolecularParseResult(
        status="success",
        entities=[
            ChemicalEntity(label=label, smiles="CCO") for label in ("3A", "3B", "3D", "3E")
        ],
    )
    assert (
        detect_visual_parse_silent_error(
            missing_c,
            "molecular_structure",
            caption="Figure 3 (A\u2013E)",
            description="",
        )
        == "incomplete_molecular_panels"
    )


def test_silent_guard_keeps_truncated_smiles_check_with_panel_label() -> None:
    result = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label="A", smiles="CCO???")],
    )
    assert (
        detect_visual_parse_silent_error(
            result,
            "molecular_structure",
            caption="Figure 3 (A\u2013E)",
            description="",
            panel_label="A",
        )
        == "truncated_molecular_smiles"
    )


def test_parse_single_visual_forwards_caption_and_panel_label(monkeypatch) -> None:
    cfg = _cfg()
    cfg.execution.silent_error_guard = True
    cfg.stages.parse_visuals.molecule.validation.validate_rdkit = False

    import ae.ingestion.parsers.gemini.stages.parse_visuals as parse_visuals_mod

    original_guard = parse_visuals_mod.detect_visual_parse_silent_error
    captured: list[dict[str, object]] = []

    def _spy_guard(result, visual_type, *, caption=None, description=None, panel_label=None):
        captured.append(
            {
                "visual_type": visual_type,
                "caption": caption,
                "description": description,
                "panel_label": panel_label,
            }
        )
        return original_guard(
            result,
            visual_type,
            caption=caption,
            description=description,
            panel_label=panel_label,
        )

    monkeypatch.setattr(parse_visuals_mod, "detect_visual_parse_silent_error", _spy_guard)

    single_panel = ManifestVisual(
        id="Figure_3_A",
        type="molecular_structure",
        pages=[1],
        description="structure in panel C",
        panel_label="C",
    )
    client = MagicMock()
    client.generate_structured.return_value = MolecularParseResult(
        entities=[ChemicalEntity(label="C", smiles="CCO")]
    )
    parse_single_visual(client, single_panel, [], "Figure 3 (A-E)", cfg)
    assert client.generate_structured.call_count == 1
    assert captured == [
        {
            "visual_type": "molecular_structure",
            "caption": "Figure 3 (A-E)",
            "description": "structure in panel C",
            "panel_label": "C",
        }
    ]

    # Retry call also receives the forwarded caption and panel_label.
    captured.clear()
    multi_panel = ManifestVisual(
        id="Figure_3",
        type="molecular_structure",
        pages=[1],
        description="Coordination complexes A\u2013E",
    )
    incomplete = MolecularParseResult(
        entities=[ChemicalEntity(label=label, smiles="CCO") for label in ("A", "B", "D")]
    )
    client.generate_structured.reset_mock()
    client.generate_structured.side_effect = [incomplete, incomplete]
    parse_single_visual(client, multi_panel, [], "Figure 3 (A\u2013E)", cfg)
    assert client.generate_structured.call_count == 2
    assert len(captured) == 2
    assert captured[0]["caption"] == "Figure 3 (A\u2013E)"
    assert captured[0]["panel_label"] is None
    assert captured[1]["caption"] == "Figure 3 (A\u2013E)"
    assert captured[1]["panel_label"] is None


def test_parse_single_visual_accepts_molecular_retry_on_partial_improvement() -> None:
    cfg = _cfg()
    cfg.execution.silent_error_guard = True
    cfg.stages.parse_visuals.molecule.validation.validate_rdkit = False

    visual = ManifestVisual(
        id="Scheme_1",
        type="molecular_structure",
        pages=[1],
        description="Coordination complexes A\u2013E",
    )
    initial = MolecularParseResult(
        entities=[
            ChemicalEntity(label="A", smiles="CCO"),
            ChemicalEntity(label="B", smiles="CCO???"),
        ]
    )
    retry = MolecularParseResult(
        entities=[
            ChemicalEntity(label="A", smiles="CCO"),
            ChemicalEntity(label="B", smiles="CCO"),
            ChemicalEntity(label="C", smiles="CCO"),
            ChemicalEntity(label="D", smiles="CCO"),
            ChemicalEntity(label="E", smiles="CCO???"),
        ]
    )

    client = MagicMock()
    client.generate_structured.side_effect = [initial, retry]

    result = parse_single_visual(client, visual, [], "Scheme 1 (A\u2013E)", cfg)

    assert client.generate_structured.call_count == 2
    assert result is retry


@pytest.mark.parametrize("retry_status", ["failed", "no_extractable_structure"])
def test_parse_single_visual_keeps_primary_molecular_on_terminal_retry(
    retry_status: str,
) -> None:
    cfg = _cfg()
    cfg.execution.silent_error_guard = True
    cfg.stages.parse_visuals.molecule.validation.validate_rdkit = False

    visual = ManifestVisual(
        id="Scheme_1",
        type="molecular_structure",
        pages=[1],
        description="Chemical structure",
    )
    initial = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label="A", smiles="CCO???")],
    )
    retry = MolecularParseResult(status=retry_status)

    client = MagicMock()
    client.generate_structured.side_effect = [initial, retry]

    result = parse_single_visual(client, visual, [], "Scheme 1", cfg)

    assert client.generate_structured.call_count == 2
    assert result is initial


def test_parse_single_visual_keeps_primary_table_on_failed_retry() -> None:
    cfg = _cfg()
    cfg.execution.silent_error_guard = True

    visual = ManifestVisual(
        id="Table_1",
        type="table",
        pages=[1],
        description="Data table",
    )
    initial = TableParseResult(
        status="success",
        content="<table><tr><td>1</td></tr>",
    )
    retry = TableParseResult(status="failed", content="")

    client = MagicMock()
    client.generate_structured.side_effect = [initial, retry]

    result = parse_single_visual(client, visual, [], "Table 1", cfg)

    assert client.generate_structured.call_count == 2
    assert result is initial


def test_parse_single_visual_accepts_successful_molecular_retry_with_valid_entity() -> None:
    cfg = _cfg()
    cfg.execution.silent_error_guard = True
    cfg.stages.parse_visuals.molecule.validation.validate_rdkit = False

    visual = ManifestVisual(
        id="Scheme_1",
        type="molecular_structure",
        pages=[1],
        description="Chemical structure",
    )
    initial = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label="A", smiles="CCO???")],
    )
    retry = MolecularParseResult(
        status="success",
        entities=[ChemicalEntity(label="A", smiles="CCO")],
    )

    client = MagicMock()
    client.generate_structured.side_effect = [initial, retry]

    result = parse_single_visual(client, visual, [], "Scheme 1", cfg)

    assert client.generate_structured.call_count == 2
    assert result is retry


def test_fitz_lock_shared_reentrant_rlock_and_leaf_module() -> None:
    from ae.ingestion.parsers.gemini import fitz_lock
    from ae.ingestion.parsers.gemini.fitz_lock import FITZ_LOCK
    from ae.ingestion.parsers.gemini.stages import rdkit_validation
    from ae.ingestion.parsers.gemini.stages import (
        segment_and_crop_visuals_elements as segment_module,
    )

    assert isinstance(FITZ_LOCK, type(threading.RLock()))
    assert rdkit_validation._FITZ_SVG_LOCK is FITZ_LOCK
    assert rdkit_validation.FITZ_LOCK is FITZ_LOCK
    assert segment_module.FITZ_LOCK is FITZ_LOCK

    # RLock must allow recursive acquisition from the same thread.
    assert FITZ_LOCK.acquire(timeout=1.0)
    try:
        assert FITZ_LOCK.acquire(timeout=1.0)
        FITZ_LOCK.release()
    finally:
        FITZ_LOCK.release()

    # fitz_lock.py is a leaf module: only stdlib threading may be imported.
    tree = ast.parse(inspect.getsource(fitz_lock))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module is None or not node.module.startswith("ae")
            if node.module:
                imported_modules.add(node.module)
    assert imported_modules <= {"__future__", "threading"}


def test_fitz_lock_no_circular_import_in_fresh_interpreter() -> None:
    code = (
        "from ae.ingestion.parsers.gemini.stages import "
        "segment_and_crop_visuals_elements as seg\n"
        "from ae.ingestion.parsers.gemini.stages import rdkit_validation\n"
        "from ae.ingestion.parsers.gemini.fitz_lock import FITZ_LOCK\n"
        "assert rdkit_validation._FITZ_SVG_LOCK is FITZ_LOCK\n"
        "assert rdkit_validation.FITZ_LOCK is FITZ_LOCK\n"
        "assert seg.FITZ_LOCK is FITZ_LOCK\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_fitz_lock_serializes_stage03_and_stage04_fitz_operations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.core.schema.domain_validators.chemistry import RDKIT_CAPTURE_LOCK
    from ae.ingestion.parsers.gemini.fitz_lock import FITZ_LOCK
    from ae.ingestion.parsers.gemini.stages.rdkit_validation import _render_smiles_to_pil

    pdf_path = tmp_path / "concurrent.pdf"
    real_doc = fitz.open()
    page = real_doc.new_page(width=200, height=200)
    page.draw_rect(fitz.Rect(20, 20, 180, 180), color=None, fill=(0, 0, 0))
    real_doc.save(str(pdf_path))
    real_doc.close()

    real_open = fitz.open
    state_lock = threading.Lock()
    state = {"active": 0, "max_active": 0}
    unguarded: list[str] = []
    rdkit_nested: list[str] = []

    @contextlib.contextmanager
    def _tracked(label: str):
        if not FITZ_LOCK._is_owned():
            unguarded.append(label)
        if getattr(RDKIT_CAPTURE_LOCK, "_is_owned", lambda: False)():
            rdkit_nested.append(label)
        with state_lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        try:
            time.sleep(0.01)
            yield
        finally:
            with state_lock:
                state["active"] -= 1

    class _PixProxy:
        def __init__(self, pix):
            self._pix = pix

        def __getattr__(self, name):
            return getattr(self._pix, name)

        @property
        def samples(self):
            with _tracked("pix.samples"):
                return self._pix.samples

        def tobytes(self, *args, **kwargs):
            with _tracked("pix.tobytes"):
                return self._pix.tobytes(*args, **kwargs)

        def save(self, *args, **kwargs):
            with _tracked("pix.save"):
                return self._pix.save(*args, **kwargs)

    class _PageProxy:
        def __init__(self, real_page):
            self._page = real_page

        @property
        def rect(self):
            return self._page.rect

        def __getattr__(self, name):
            return getattr(self._page, name)

        def get_pixmap(self, *args, **kwargs):
            with _tracked("page.get_pixmap"):
                pix = self._page.get_pixmap(*args, **kwargs)
            return _PixProxy(pix)

    class _DocProxy:
        def __init__(self, real_document):
            self._doc = real_document

        def __len__(self):
            with _tracked("doc.len"):
                return len(self._doc)

        def __getitem__(self, index):
            with _tracked("doc.getitem"):
                return _PageProxy(self._doc[index])

        def close(self):
            with _tracked("doc.close"):
                return self._doc.close()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _tracked_open(*args, **kwargs):
        with _tracked("fitz.open"):
            return _DocProxy(real_open(*args, **kwargs))

    monkeypatch.setattr(fitz, "open", _tracked_open)

    # Force _render_smiles_to_pil into the SVG -> fitz fallback branch.
    from rdkit.Chem import Draw
    from rdkit.Chem.Draw import rdMolDraw2D

    def _raise_render_failure(*args, **kwargs):
        raise RuntimeError("forced SVG fallback")

    monkeypatch.setattr(rdMolDraw2D, "MolDraw2DCairo", _raise_render_failure)
    monkeypatch.setattr(Draw, "MolToImage", _raise_render_failure)

    cfg = _cfg()
    visual_clip_rect = fitz.Rect(0, 0, 200, 200)
    box = VisualBox(id="elem_1", box_2d=[100, 100, 900, 900], found=True)
    barrier = threading.Barrier(3)

    def _crop_worker(idx: int):
        artifacts = ArtifactManager(f"concurrent_{idx}", base_dir=tmp_path / "out")
        barrier.wait(timeout=10)
        return crop_elements(
            pdf_path,
            f"Figure_{idx}",
            1,
            visual_clip_rect,
            [box],
            artifacts,
            cfg,
        )

    def _svg_worker():
        barrier.wait(timeout=10)
        return _render_smiles_to_pil("CCO", size=(200, 200))

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(_crop_worker, 0),
            executor.submit(_crop_worker, 1),
            executor.submit(_svg_worker),
        ]
        results = [future.result(timeout=30) for future in futures]

    assert results[0]["elem_1"]
    assert results[1]["elem_1"]
    assert results[2] is not None
    assert isinstance(results[2], Image.Image)
    assert state["max_active"] == 1, (
        f"fitz operations overlapped: max_active={state['max_active']}"
    )
    assert not unguarded, f"fitz operations outside FITZ_LOCK: {unguarded}"
    assert not rdkit_nested, (
        f"FITZ_LOCK acquired while RDKIT_CAPTURE_LOCK was held: {rdkit_nested}"
    )
