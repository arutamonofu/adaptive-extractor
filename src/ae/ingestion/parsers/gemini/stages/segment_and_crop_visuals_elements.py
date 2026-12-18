"""Stage 03: Segment and Crop Visuals and Elements (03_segment_and_crop_visuals_elements).

Provides:
- Visuals level: full visual bbox localization on pages, vector PDF cropping
- Elements level: element bbox localization on visual crops, element vector PDF cropping
- Visual decomposition: single vs composite with composition_template
- Element filtering: selective sub-element selection by target hint
"""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Any, Optional

import pymupdf as fitz
from PIL import Image, ImageDraw

from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.client import GeminiClient
from ae.ingestion.parsers.gemini.fitz_lock import FITZ_LOCK
from ae.ingestion.parsers.gemini.profile_utils import (
    build_stage_fingerprint,
    resolve_ingestion_profile,
)
from ae.ingestion.parsers.gemini.schemas import (
    ElementLocalizationResult,
    ElementManifestItem,
    ElementSelectionResult,
    Manifest,
    PageLocalization,
    VisualBox,
    VisualDecomposition,
)

logger = logging.getLogger(__name__)

# Fallback DPI settings if configuration is missing
_DEFAULT_DPI_BOUNDS = {
    "molecular_structure": (400, 1200),
    "table": (400, 900),
    "chart": (300, 600),
    "mixed": (400, 1000),
}


# ==============================================================================
# Prompts
# ==============================================================================


def _read_visuals_bboxes_prompt() -> str:
    prompt_file = (
        Path(__file__).resolve().parent.parent
        / "prompts"
        / "03_segment_and_crop_visuals_elements"
        / "visuals_bboxes.txt"
    )
    if not prompt_file.exists():
        prompt_file = (
            Path(__file__).resolve().parent.parent
            / "prompts"
            / "03_segment_and_crop_visuals_atoms"
            / "visuals_bboxes.txt"
        )
    return prompt_file.read_text(encoding="utf-8")


def _read_visuals_segmentations_prompt() -> str:
    path = (
        Path(__file__).resolve().parent.parent
        / "prompts"
        / "03_segment_and_crop_visuals_elements"
        / "visuals_segmentations.txt"
    )
    if not path.exists():
        path = (
            Path(__file__).resolve().parent.parent
            / "prompts"
            / "03_segment_and_crop_visuals_atoms"
            / "visuals_segmentations.txt"
        )
    return path.read_text(encoding="utf-8")


def _read_elements_bboxes_prompt() -> str:
    path = (
        Path(__file__).resolve().parent.parent
        / "prompts"
        / "03_segment_and_crop_visuals_elements"
        / "elements_bboxes.txt"
    )
    if not path.exists():
        path = (
            Path(__file__).resolve().parent.parent
            / "prompts"
            / "03_segment_and_crop_visuals_atoms"
            / "atoms_bboxes.txt"
        )
    return path.read_text(encoding="utf-8")


_read_atoms_bboxes_prompt = _read_elements_bboxes_prompt


# ==============================================================================
# Visuals: Localization & Bounding Boxes
# ==============================================================================


def validate_box(box: VisualBox) -> VisualBox:
    """Validate normalized [ymin, xmin, ymax, xmax] coordinates.

    If invalid, sets found=False.
    """
    if not box.found:
        return box

    coords = box.box_2d
    if len(coords) != 4:
        box.found = False
        return box

    ymin, xmin, ymax, xmax = coords
    if not (0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000):
        box.found = False

    return box


def _split_prompt_at_heading(template: str, marker: str = "\n### ") -> tuple[str, str]:
    (
        "Split a prompt template into static system_instruction (from marker) and dynamic user "
        "header."
    )
    if marker in template:
        idx = template.index(marker)
        return template[idx:].strip(), template[:idx].strip()
    return "", template


def localize_page(
    client: GeminiClient,
    page_img_path: Path,
    page_num: int,
    manifest: Manifest,
    config: Any,
) -> PageLocalization:
    """Run PageLocalization via Gemini structured output for target page visuals."""
    visuals_for_page = [v for v in manifest.visuals if page_num in v.pages]
    if not visuals_for_page:
        logger.info(f"Page {page_num}: No visuals manifested. Returning empty.")
        return PageLocalization(page=page_num, boxes=[])

    visuals_list_text = "\n".join(
        f"- ID: {v.id}, Type: {v.type}, Description: {v.description}"
        for v in visuals_for_page
    )

    static_sys_prompt, user_tpl = _split_prompt_at_heading(_read_visuals_bboxes_prompt())
    prompt = user_tpl.replace("{page_number}", str(page_num)).replace(
        "{visuals_list}", visuals_list_text
    )

    stage_cfg = config.gemini.get_stage_config("localize")
    stage_prov = getattr(stage_cfg, "provider", "gemini")
    prov_kw: dict[str, Any] = (
        {"provider": stage_prov}
        if isinstance(stage_prov, str) and stage_prov.strip().lower() not in ("", "gemini")
        else {}
    )
    contents = [page_img_path, prompt]

    logger.info(
        f"Localizing {len(visuals_for_page)} visuals on page {page_num} using {stage_cfg.provider} "
        f"({stage_cfg.model})..."
    )
    sys_kw = {"system_instruction": static_sys_prompt} if static_sys_prompt else {}
    result: PageLocalization = client.generate_structured(
        contents,
        response_schema=PageLocalization,
        stage_name="localize_visuals",
        model=stage_cfg.model,
        temperature=stage_cfg.temperature,
        max_output_tokens=stage_cfg.max_output_tokens,
        media_resolution=stage_cfg.media_resolution,
        thinking_level=stage_cfg.thinking_level,
        thinking_budget=stage_cfg.thinking_budget,
        **prov_kw,
        **sys_kw,
    )

    result.page = page_num
    manifest_ids = {v.id for v in visuals_for_page}
    boxes_by_id: dict[str, VisualBox] = {}

    for b in result.boxes:
        if b.id in manifest_ids:
            boxes_by_id[b.id] = validate_box(b)

    for v in visuals_for_page:
        if v.id not in boxes_by_id:
            boxes_by_id[v.id] = VisualBox(id=v.id, box_2d=[0, 0, 0, 0], found=False)

    result.boxes = list(boxes_by_id.values())
    found_count = sum(1 for b in result.boxes if b.found)
    logger.info(
        f"Page {page_num}: Localized {found_count}/{len(visuals_for_page)} visuals successfully."
    )
    return result


def _resolve_localize_page_image(
    artifacts: ArtifactManager,
    page_num: int,
    config: Any,
    pdf_path: Optional[Path] = None,
) -> Path:
    """Resolve the 150-DPI localization page image, rendering on demand if pdf_path is given,
    with fallback to the Stage 2 preview image in pages_dir."""
    loc_cfg = (
        config.gemini.get_stage_config("localize") if config and hasattr(config, "gemini") else None
    )
    page_dpi = int(getattr(loc_cfg, "page_dpi", 150) or 150)
    loc_page_img = artifacts.visuals_geom_dir / "pages" / f"p{page_num}_dpi{page_dpi}.png"
    if (
        (not loc_page_img.exists() or loc_page_img.stat().st_size == 0)
        and pdf_path
        and pdf_path.exists()
    ):
        with FITZ_LOCK:
            doc = fitz.open(str(pdf_path))
            try:
                if 1 <= page_num <= len(doc):
                    pix = doc[page_num - 1].get_pixmap(dpi=page_dpi, alpha=False)
                    loc_page_img.parent.mkdir(parents=True, exist_ok=True)
                    pix.save(str(loc_page_img))
            finally:
                doc.close()
    if loc_page_img.exists() and loc_page_img.stat().st_size > 0:
        return loc_page_img
    return artifacts.pages_dir / f"p{page_num}.png"


def run_localize_visuals(
    client: GeminiClient,
    manifest: Manifest,
    artifacts: ArtifactManager,
    config: Any,
    pdf_path: Optional[Path] = None,
    *,
    visual_domain_profile: Any = None,
) -> dict[int, PageLocalization]:
    """Stage 03: Localize bounding boxes for each page containing visuals."""
    stage_fp = build_stage_fingerprint(
        "segment_and_crop_visuals_elements",
        config,
        visual_domain_profile=visual_domain_profile,
    )
    if not artifacts.has_valid_stage_meta("segment_and_crop_visuals_elements", stage_fp):
        artifacts.invalidate_from_stage("segment_and_crop_visuals_elements")

    if not manifest.visuals:
        logger.info("Manifest has zero visuals. Skipping localization.")
        artifacts.mark_visual_bboxes_empty()
        artifacts.write_stage_meta("segment_and_crop_visuals_elements", stage_fp)
        return {}

    needed_pages = sorted({p for v in manifest.visuals for p in v.pages})
    existing = artifacts.load_all_page_bboxes()
    missing_pages = [p for p in needed_pages if p not in existing]

    if not missing_pages:
        logger.info(
            f"All {len(needed_pages)} required pages have existing localization bboxes. Reusing."
        )
        return {p: existing[p] for p in needed_pages if p in existing}

    logger.info(
        f"Localization needed for pages: {missing_pages} (already cached: {list(existing.keys())})"
    )

    results = dict(existing)
    for p_num in missing_pages:
        img_path = _resolve_localize_page_image(artifacts, p_num, config, pdf_path=pdf_path)
        if not img_path.exists():
            logger.warning(
                f"Page image {img_path} not found. Returning empty localization for p{p_num}."
            )
            empty_loc = PageLocalization(page=p_num, boxes=[])
            artifacts.save_page_bboxes(p_num, empty_loc)
            results[p_num] = empty_loc
            continue

        loc = localize_page(client, img_path, p_num, manifest, config)
        artifacts.save_page_bboxes(p_num, loc)
        results[p_num] = loc

    artifacts.write_stage_meta("segment_and_crop_visuals_elements", stage_fp)
    return results


run_localize = run_localize_visuals


# ==============================================================================
# Visuals: Vector PDF Cropping & Adaptive DPI
# ==============================================================================


def _compute_target_dpi(
    clip_rect: fitz.Rect,
    crop_cfg: Any,
    default_base_dpi: int = 400,
    default_min_dpi: int = 200,
    default_max_dpi: int = 1200,
) -> int:
    """Compute adaptive DPI for vector PDF rendering.

    Small physical crops are scaled up to guarantee clear text and fine bonds,
    while large full-page crops stay near base DPI to prevent token explosion.
    """
    base_dpi = getattr(crop_cfg, "base_dpi", default_base_dpi) if crop_cfg else default_base_dpi
    upscale_cfg = getattr(crop_cfg, "upscale", None) if crop_cfg else None
    if upscale_cfg is not None and not getattr(upscale_cfg, "enabled", True):
        return int(base_dpi)

    min_long_side = 2000
    max_dpi = default_max_dpi
    if upscale_cfg:
        min_long_side = getattr(upscale_cfg, "min_long_side_px", 2000)
        max_dpi = getattr(upscale_cfg, "max_dpi", default_max_dpi)

    w = max(clip_rect.width, 1.0)
    h = max(clip_rect.height, 1.0)
    long_side_pt = max(w, h)

    ideal_dpi = int((min_long_side * 72.0) / long_side_pt)
    computed = max(base_dpi, ideal_dpi)
    return int(max(default_min_dpi, min(computed, max_dpi)))


def _normalize_box_2d(box_2d: list[Any] | tuple[Any, ...]) -> tuple[float, float, float, float]:
    """Clamp normalized 0..1000 box coordinates and ensure ymin <= ymax, xmin <= xmax."""
    ymin, xmin, ymax, xmax = (float(v) for v in box_2d)
    ymin = max(0.0, min(1000.0, ymin))
    xmin = max(0.0, min(1000.0, xmin))
    ymax = max(0.0, min(1000.0, ymax))
    xmax = max(0.0, min(1000.0, xmax))
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    if xmin > xmax:
        xmin, xmax = xmax, xmin
    return ymin, xmin, ymax, xmax


def compute_crop_rect_and_dpi(
    arg1: Any,
    arg2: Any,
    crop_cfg: Any = None,
    *args: Any,
) -> tuple[fitz.Rect, int]:
    """Calculate the vector PDF clip rectangle with padding and dynamic DPI."""
    if isinstance(arg1, fitz.Page) or (
        isinstance(arg1, fitz.Rect) and not isinstance(arg2, fitz.Rect)
    ):
        page_or_rect = arg1
        box = arg2
        if (
            args
            and crop_cfg is not None
            and not hasattr(crop_cfg, "base_dpi")
            and not hasattr(crop_cfg, "padding_ratio")
        ):
            crop_cfg = args[0]
    else:
        box = arg1
        page_or_rect = arg2

    box_2d = box.box_2d if hasattr(box, "box_2d") else box
    page_rect = (
        page_or_rect.rect
        if hasattr(page_or_rect, "rect") and not isinstance(page_or_rect, fitz.Rect)
        else page_or_rect
    )
    ymin, xmin, ymax, xmax = _normalize_box_2d(box_2d)
    w = page_rect.width
    h = page_rect.height

    x0 = page_rect.x0 + (xmin / 1000.0) * w
    y0 = page_rect.y0 + (ymin / 1000.0) * h
    x1 = page_rect.x0 + (xmax / 1000.0) * w
    y1 = page_rect.y0 + (ymax / 1000.0) * h

    padding_ratio = getattr(crop_cfg, "padding_ratio", 0.05) if crop_cfg else 0.05
    bbox_w = max(x1 - x0, 0.0)
    bbox_h = max(y1 - y0, 0.0)
    pad_x = padding_ratio * bbox_w
    pad_y = padding_ratio * bbox_h

    clip_rect = fitz.Rect(
        max(page_rect.x0, x0 - pad_x),
        max(page_rect.y0, y0 - pad_y),
        min(page_rect.x1, x1 + pad_x),
        min(page_rect.y1, y1 + pad_y),
    )
    if (clip_rect.is_empty or clip_rect.width < 1.0 or clip_rect.height < 1.0) and (
        not page_rect.is_empty and page_rect.width >= 1.0 and page_rect.height >= 1.0
    ):
        logger.warning(
            f"Degenerate crop rect {clip_rect} from box_2d={box_2d}; falling back to full page_"
            "rect."
        )
        clip_rect = fitz.Rect(page_rect)

    base_dpi = getattr(crop_cfg, "base_dpi", 300) if crop_cfg else 300
    upscale_cfg = getattr(crop_cfg, "upscale", None) if crop_cfg else None

    if upscale_cfg and getattr(upscale_cfg, "enabled", True):
        long_side_pt = max(clip_rect.width, clip_rect.height)
        min_long_side_px = getattr(upscale_cfg, "min_long_side_px", 2000)
        max_dpi = getattr(upscale_cfg, "max_dpi", 1200)
        ideal_dpi = int((min_long_side_px * 72.0) / max(long_side_pt, 1.0))
        dpi = int(min(max(base_dpi, ideal_dpi), max_dpi))
    else:
        dpi = int(base_dpi)

    return clip_rect, dpi


def generate_debug_overlay(
    page_img_path: Path,
    boxes: list[tuple[str, list[int], str]],
    output_path: Path,
    padding_ratio: float = 0.0,
) -> None:
    """Draw bounding boxes and labels onto page preview image for inspection."""
    if not page_img_path.exists():
        return

    type_colors = {
        "molecular_structure": "red",
        "table": "blue",
        "chart": "green",
        "mixed": "purple",
        "microscopy": "teal",
    }

    try:
        with Image.open(page_img_path) as im:
            draw_img = im.convert("RGB")
            draw = ImageDraw.Draw(draw_img)
            w, h = draw_img.size

            for b_id, coords, b_type in boxes:
                if len(coords) != 4:
                    continue
                ymin, xmin, ymax, xmax = coords
                x0 = (xmin / 1000.0) * w
                y0 = (ymin / 1000.0) * h
                x1 = (xmax / 1000.0) * w
                y1 = (ymax / 1000.0) * h

                if padding_ratio > 0.0:
                    px = padding_ratio * (x1 - x0)
                    py = padding_ratio * (y1 - y0)
                    x0 = max(0, x0 - px)
                    y0 = max(0, y0 - py)
                    x1 = min(w, x1 + px)
                    y1 = min(h, y1 + py)

                color = type_colors.get(b_type, "orange")
                draw.rectangle([x0, y0, x1, y1], outline=color, width=4)
                draw.text((x0 + 4, max(0, y0 - 15)), f"{b_id} ({b_type})", fill=color)

            output_path.parent.mkdir(parents=True, exist_ok=True)
            draw_img.save(str(output_path), "PNG")
    except Exception as exc:
        logger.warning(f"Could not generate debug overlay: {exc}")


def run_crop_visuals(
    pdf_path: Path,
    manifest: Manifest,
    localizations: dict[int, PageLocalization],
    artifacts: ArtifactManager,
    config: Any,
    visual_domain_profile: Any = None,
) -> dict[str, list[Path]]:
    """Stage 03: Crop all localized visuals directly from vector PDF pages."""
    crops_by_visual: dict[str, list[Path]] = {v.id: [] for v in manifest.visuals}
    crop_cfg = config.gemini.crop if config and hasattr(config, "gemini") else None

    visual_map = {v.id: v for v in manifest.visuals}
    pending_debug_overlays: list[tuple[int, list[tuple[str, list[int], str]]]] = []

    with FITZ_LOCK:
        doc = fitz.open(str(pdf_path))
        try:
            for page_num, loc in localizations.items():
                if page_num < 1 or page_num > len(doc):
                    continue
                page = doc[page_num - 1]
                debug_boxes: list[tuple[str, list[int], str]] = []

                for box in loc.boxes:
                    if not box.found or box.id not in visual_map:
                        continue

                    v = visual_map[box.id]
                    debug_boxes.append((box.id, box.box_2d, v.type))

                    crop_filename = f"{box.id}__p{page_num}.png"
                    crop_path = artifacts.crops_dir / crop_filename

                    if not crop_path.exists():
                        clip_rect, dpi = compute_crop_rect_and_dpi(page, box, v.type, crop_cfg)
                        if clip_rect.is_empty or clip_rect.width < 1.0 or clip_rect.height < 1.0:
                            logger.warning(
                                f"Skipping degenerate visual crop for '{box.id}' on p{page_num}: "
                                f"{clip_rect}"
                            )
                            continue
                        crop_path.parent.mkdir(parents=True, exist_ok=True)
                        pix = page.get_pixmap(dpi=dpi, clip=clip_rect)
                        pix.save(str(crop_path))
                        logger.debug(
                            f"Cropped {box.id} on p{page_num} at {dpi} DPI -> {crop_filename}"
                        )

                    crops_by_visual[box.id].append(crop_path)

                if debug_boxes:
                    pending_debug_overlays.append((page_num, debug_boxes))
        finally:
            doc.close()

    for page_num, debug_boxes in pending_debug_overlays:
        page_img = _resolve_localize_page_image(artifacts, page_num, config)
        debug_path = artifacts.debug_dir / f"p{page_num}_localized_bboxes.png"
        padding = getattr(crop_cfg, "padding_ratio", 0.05) if crop_cfg else 0.05
        generate_debug_overlay(page_img, debug_boxes, debug_path, padding_ratio=padding)

    resolved_profile = resolve_ingestion_profile(config, visual_domain_profile)
    stage_fp = build_stage_fingerprint(
        "segment_and_crop_visuals_elements",
        config,
        visual_domain_profile=resolved_profile,
    )
    artifacts.write_stage_meta("segment_and_crop_visuals_elements", stage_fp)

    logger.info(
        f"Completed cropping {sum(len(c) for c in crops_by_visual.values())} crop file(s) "
        f"across {len(crops_by_visual)} visual(s).",
    )
    return crops_by_visual


run_crop = run_crop_visuals


def run_segment_and_crop(
    pdf_path: Path,
    manifest: Manifest,
    localizations: dict[int, PageLocalization],
    artifacts: ArtifactManager,
    config: Any,
    visual_domain_profile: Any = None,
) -> dict[str, list[Path]]:
    """Stage 03 orchestration helper: crops visuals from PDF."""
    return run_crop_visuals(
        pdf_path,
        manifest,
        localizations,
        artifacts,
        config,
        visual_domain_profile=visual_domain_profile,
    )


# ==============================================================================
# Visuals: Segmentation & Decomposition
# ==============================================================================


def build_decomposition_system_instruction(
    config: Any = None,
    *,
    visual_domain_profile: Any = None,
) -> tuple[str, str]:
    """Build profile-conditioned (system_instruction, user_template) for visual decomposition."""
    static_sys_prompt, user_tpl = _split_prompt_at_heading(_read_visuals_segmentations_prompt())
    profile = resolve_ingestion_profile(config, visual_domain_profile)
    if profile is not None:
        if not profile.enable_markush or not profile.enable_ocsr:
            filtered_lines: list[str] = []
            for line in static_sys_prompt.splitlines():
                lower = line.lower()
                if not profile.enable_ocsr and (
                    "molecular_structure" in lower
                    or "reaction scheme" in lower
                    or "bioactivity callout" in lower
                    or "chemical structures" in lower
                ):
                    continue
                if not profile.enable_markush and (
                    "markush" in lower or "r-group" in lower or "substituent" in lower
                ):
                    continue
                filtered_lines.append(line)
            static_sys_prompt = "\n".join(filtered_lines).strip()
            if not profile.enable_ocsr:
                static_sys_prompt += (
                    "\n\n### Domain Scope\n"
                    "- Focus strictly on charts, tables, microscopy/characterization panels, "
                    "and printed measurements/annotations without inventing molecular SMILES."
                )
        if profile.keep_microscopy:
            static_sys_prompt += (
                "\n- **`microscopy`**: A single micrograph/characterization image "
                "(e.g. TEM/SEM/AFM) with its scale bar and embedded annotations."
            )
    return static_sys_prompt, user_tpl


def decompose_visual(
    client: GeminiClient,
    visual_id: str,
    crop_paths: list[Path],
    caption: str,
    visual_type: str,
    artifacts: ArtifactManager,
    config: Any,
    description: str = "",
    local_context: str = "",
    *,
    visual_domain_profile: Any = None,
) -> VisualDecomposition:
    """Analyze and segment/decompose a cropped visual into single or composite with elements."""
    cached_path = artifacts.decompositions_dir / f"{visual_id}.json"
    if cached_path.exists():
        logger.debug(f"Loading cached segmentation for '{visual_id}' from {cached_path}")
        data = artifacts.load_json(cached_path)
        cached_decomposition = VisualDecomposition.model_validate(data)
        if not (
            cached_decomposition.mode == "composite" and not cached_decomposition.elements
        ):
            return cached_decomposition
        logger.warning(
            f"Cached composite decomposition for '{visual_id}' has empty elements; "
            "retrying Stage 03 decomposition."
        )

    static_sys_prompt, user_tpl = build_decomposition_system_instruction(
        config,
        visual_domain_profile=visual_domain_profile,
    )
    prompt = (
        user_tpl.replace("{visual_id}", visual_id)
        .replace("{block_id}", visual_id)
        .replace("{caption}", caption or "(none)")
        .replace("{visual_type}", visual_type or "mixed")
        .replace("{block_type}", visual_type or "mixed")
        .replace("{description}", description or "(none)")
        .replace("{local_context}", local_context or "(none)")
    )

    stage_cfg = config.gemini.get_stage_config("decompose")
    stage_prov = getattr(stage_cfg, "provider", "gemini")
    prov_kw: dict[str, Any] = (
        {"provider": stage_prov}
        if isinstance(stage_prov, str) and stage_prov.strip().lower() not in ("", "gemini")
        else {}
    )

    logger.info(
        f"Segmenting visual '{visual_id}' using {getattr(stage_cfg, 'provider', 'gemini')} ("
        f"{stage_cfg.model})..."
    )
    sys_kw = {"system_instruction": static_sys_prompt} if static_sys_prompt else {}

    def _generate_decomposition(user_prompt: str) -> VisualDecomposition:
        return client.generate_structured(
            list(crop_paths) + [user_prompt],
            response_schema=VisualDecomposition,
            stage_name="decompose",
            model=stage_cfg.model,
            temperature=stage_cfg.temperature,
            max_output_tokens=stage_cfg.max_output_tokens,
            media_resolution=stage_cfg.media_resolution,
            thinking_level=stage_cfg.thinking_level,
            thinking_budget=stage_cfg.thinking_budget,
            **prov_kw,
            **sys_kw,
        )

    decomposition = _generate_decomposition(prompt)
    if decomposition.mode == "composite" and not decomposition.elements:
        logger.warning(
            f"Stage 03 decomposition for '{visual_id}' returned mode='composite' with "
            "empty elements=[]; retrying once with explicit schema feedback."
        )
        retry_feedback = (
            "\n\n### Retry Required: Missing Composite Elements\n"
            "Your previous response returned mode=\"composite\" with an empty `elements` list. "
            "When mode=\"composite\", the `elements` list is mandatory and must be non-empty, "
            "and `composition_template` must contain matching `<element id=\"...\" />` "
            "placeholders for every element. Provide a complete list of elements with "
            "element_id, type, label, description and box_2d, plus matching "
            "`<element id=\"...\" />` tags in composition_template. Only use mode=\"single\" "
            "if the image truly contains one elementary unit."
        )
        decomposition = _generate_decomposition(prompt + retry_feedback)
        if decomposition.mode == "composite" and not decomposition.elements:
            logger.warning(
                f"Stage 03 decomposition retry for '{visual_id}' still returned "
                "mode='composite' with empty elements=[]; normalizing to mode='single' "
                "before caching (composite_empty_elements_fallback)."
            )
            decomposition = decomposition.model_copy(
                update={
                    "mode": "single",
                    "elements": [],
                    "composition_template": None,
                }
            )

    artifacts.save_json(cached_path, decomposition)
    elements_count = len(decomposition.elements)
    logger.info(
        f"Visual '{visual_id}': mode='{decomposition.mode}', elements={elements_count}"
    )
    return decomposition


segment_visual = decompose_visual
decompose_block = decompose_visual


def _token_in_hint(token: str, text: str) -> bool:
    """Check whether token appears in text with alphanumeric/underscore boundaries."""
    tok = token.strip().lower()
    if not tok:
        return False
    prefix = r"(?<![A-Za-z0-9_])" if tok[0].isalnum() else ""
    suffix = r"(?![A-Za-z0-9_])" if tok[-1].isalnum() else ""
    return bool(re.search(f"{prefix}{re.escape(tok)}{suffix}", text))


def select_elements_by_hint(
    client: GeminiClient,
    visual_id: str,
    elements: list[ElementManifestItem],
    target_hint: str,
    config: Any,
) -> list[str]:
    """Select relevant element IDs matching target_hint using a fast structured LLM call."""
    if not elements or not target_hint or not target_hint.strip():
        return [e.element_id for e in elements]

    elem_id_set = {e.element_id for e in elements}
    hint_lower = target_hint.lower()
    explicit_matches = [
        e.element_id
        for e in elements
        if (e.label and _token_in_hint(e.label, hint_lower))
        or _token_in_hint(e.element_id, hint_lower)
    ]
    if explicit_matches:
        logger.info(
            f"Heuristic matched {len(explicit_matches)} element(s) for hint '{target_hint}': "
            f"{explicit_matches}"
        )
        return explicit_matches

    elements_list_text = "\n".join(
        f"- ID: '{e.element_id}', Type: '{e.type}', Label: '{e.label}': {e.description}"
        for e in elements
    )
    # LLM prompt text, not a SQL query
    prompt = (
        "You are selecting relevant visual sub-elements of a "  # noqa: S608
        "figure/scheme for extraction.\n\n"
        f"Figure ID: {visual_id}\n\n"
        f"Available elements in this figure:\n"
        f"{elements_list_text}\n\n"
        f"Extraction Target Hint:\n"
        f"\"{target_hint}\"\n\n"
        f"Task:\n"
        f"Identify which element IDs are relevant to the extraction target hint.\n"
        "- If the target asks for specific compounds, products, reactants, or chart panels, select "
        "ONLY the matching elements.\n"
        "- If unsure or if the hint is broad/ambiguous, select all potentially relevant elements.\n"
        f"- Do NOT invent IDs; choose strictly from the IDs listed above."
    )

    stage_cfg = (
        config.gemini.get_stage_config("decompose")
        if config and getattr(config, "gemini", None)
        else None
    )
    model = getattr(stage_cfg, "model", None) or "gemini-2.5-flash"
    stage_prov = getattr(stage_cfg, "provider", "gemini")
    prov_kw: dict[str, Any] = (
        {"provider": stage_prov}
        if isinstance(stage_prov, str) and stage_prov.strip().lower() not in ("", "gemini")
        else {}
    )
    raw_temp = getattr(stage_cfg, "temperature", None)
    temperature = (
        float(raw_temp)
        if isinstance(raw_temp, (int, float)) and not isinstance(raw_temp, bool)
        else 1.0
    )

    try:
        res: ElementSelectionResult = client.generate_structured(
            [prompt],
            response_schema=ElementSelectionResult,
            stage_name="select_elements_by_hint",
            model=model,
            temperature=temperature,
            max_output_tokens=2048,
            thinking_level="minimal",
            **prov_kw,
        )
        valid_selected = [eid for eid in res.selected_element_ids if eid in elem_id_set]
        if valid_selected:
            logger.info(
                f"Selected {len(valid_selected)}/{len(elements)} element(s) for '{visual_id}' "
                f"based on hint '{target_hint}': {valid_selected}"
            )
            return valid_selected
    except Exception as exc:
        logger.warning(
            f"Failed to filter elements by hint '{target_hint}' for '{visual_id}': {exc}. Falling "
            "back to all elements."
        )

    return [e.element_id for e in elements]


select_atoms_by_hint = select_elements_by_hint


# ==============================================================================
# Elements: Localization & Bounding Boxes
# ==============================================================================


def _validate_extra_boxes(raw_extras: list[list[int]]) -> list[list[int]]:
    valid: list[list[int]] = []
    for extra in raw_extras or []:
        if len(extra) == 4:
            eymin, exmin, eymax, exmax = extra
            if 0 <= eymin < eymax <= 1000 and 0 <= exmin < exmax <= 1000:
                valid.append(list(extra))
    return valid


def extract_element_localization_from_decomposition(
    decomp: VisualDecomposition,
    *,
    crop_paths: Optional[list[Path]] = None,
    visual_id: str = "",
    artifacts: Optional[ArtifactManager] = None,
) -> tuple[ElementLocalizationResult, list[ElementManifestItem]]:
    """Extract element bounding boxes returned directly by merged T3+T4 decomposition.

    Returns:
        (ElementLocalizationResult for valid boxes, list of elements missing valid boxes)
    """
    valid_boxes: list[VisualBox] = []
    missing_elements: list[ElementManifestItem] = []

    for elem in decomp.elements or []:
        raw_box = getattr(elem, "box_2d", None)
        valid_raw_box: Optional[list[int]] = None
        if isinstance(raw_box, list) and len(raw_box) == 4:
            ymin, xmin, ymax, xmax = raw_box
            if 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000:
                valid_raw_box = list(raw_box)

        if valid_raw_box is not None:
            valid_extras = _validate_extra_boxes(getattr(elem, "extra_boxes_2d", []))
            valid_boxes.append(
                VisualBox(
                    id=elem.element_id,
                    box_2d=valid_raw_box,
                    extra_boxes_2d=valid_extras,
                    found=True,
                )
            )
        else:
            missing_elements.append(elem)

    loc_result = ElementLocalizationResult(boxes=valid_boxes)
    if artifacts is not None and visual_id and valid_boxes and not missing_elements:
        artifacts.save_json(artifacts.element_bboxes_dir / f"{visual_id}.json", loc_result)
        if crop_paths and crop_paths[0].exists():
            element_type_map = {e.element_id: e.type for e in decomp.elements}
            debug_boxes: list[tuple[str, list[int], str]] = []
            for box in valid_boxes:
                e_type = element_type_map.get(box.id, "mixed")
                debug_boxes.append((box.id, box.box_2d, e_type))
                for idx, extra in enumerate(box.extra_boxes_2d, start=1):
                    debug_boxes.append((f"{box.id}[+{idx}]", extra, e_type))
            if debug_boxes:
                debug_img_path = artifacts.debug_dir / f"{visual_id}_elements_bboxes.png"
                generate_debug_overlay(
                    crop_paths[0], debug_boxes, debug_img_path, padding_ratio=0.05
                )

    return loc_result, missing_elements


def localize_elements(
    client: GeminiClient,
    visual_id: str,
    crop_paths: list[Path],
    elements: list[ElementManifestItem],
    artifacts: ArtifactManager,
    config: Any,
) -> ElementLocalizationResult:
    """Detect bounding boxes of elements on a composite visual crop."""
    cached_path = artifacts.element_bboxes_dir / f"{visual_id}.json"
    if cached_path.exists():
        logger.debug(f"Loading cached element bboxes for '{visual_id}' from {cached_path}")
        data = artifacts.load_json(cached_path)
        return ElementLocalizationResult.model_validate(data)

    elements_list_text = "\n".join(
        f"- id='{e.element_id}', type='{e.type}', label='{e.label}': {e.description}"
        for e in elements
    )
    static_sys_prompt, user_tpl = _split_prompt_at_heading(_read_elements_bboxes_prompt())
    prompt = user_tpl.replace("{visual_id}", visual_id).replace(
        "{elements_list}", elements_list_text
    )

    stage_cfg = config.gemini.get_stage_config("localize")
    stage_prov = getattr(stage_cfg, "provider", "gemini")
    prov_kw: dict[str, Any] = (
        {"provider": stage_prov}
        if isinstance(stage_prov, str) and stage_prov.strip().lower() not in ("", "gemini")
        else {}
    )
    contents = list(crop_paths) + [prompt]

    logger.info(f"Localizing {len(elements)} elements for visual '{visual_id}'...")
    sys_kw = {"system_instruction": static_sys_prompt} if static_sys_prompt else {}
    loc_result: ElementLocalizationResult = client.generate_structured(
        contents,
        response_schema=ElementLocalizationResult,
        stage_name="localize_elements",
        model=stage_cfg.model,
        temperature=stage_cfg.temperature,
        max_output_tokens=stage_cfg.max_output_tokens,
        media_resolution=stage_cfg.media_resolution,
        thinking_level=stage_cfg.thinking_level,
        thinking_budget=stage_cfg.thinking_budget,
        **prov_kw,
        **sys_kw,
    )

    for box in loc_result.boxes:
        coords = box.box_2d
        if len(coords) == 4:
            ymin, xmin, ymax, xmax = coords
            if not (0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000):
                box.found = False
        else:
            box.found = False

        valid_extras: list[list[int]] = []
        for extra in getattr(box, "extra_boxes_2d", []):
            if len(extra) == 4:
                eymin, exmin, eymax, exmax = extra
                if 0 <= eymin < eymax <= 1000 and 0 <= exmin < exmax <= 1000:
                    valid_extras.append(extra)
        box.extra_boxes_2d = valid_extras

    artifacts.save_json(cached_path, loc_result)

    # Render debug overlay for element bounding boxes on first visual crop
    if crop_paths and crop_paths[0].exists():
        element_type_map = {e.element_id: e.type for e in elements}
        debug_boxes: list[tuple[str, list[int], str]] = []
        for box in loc_result.boxes:
            if not box.found:
                continue
            e_type = element_type_map.get(box.id, "mixed")
            debug_boxes.append((box.id, box.box_2d, e_type))
            for idx, extra in enumerate(box.extra_boxes_2d, start=1):
                debug_boxes.append((f"{box.id}[+{idx}]", extra, e_type))
        if debug_boxes:
            debug_img_path = artifacts.debug_dir / f"{visual_id}_elements_bboxes.png"
            generate_debug_overlay(crop_paths[0], debug_boxes, debug_img_path, padding_ratio=0.04)

    return loc_result


localize_atoms = localize_elements


# ==============================================================================
# Elements: Vector PDF Cropping
# ==============================================================================

_BORDER_TOUCH_INK_LUMA_THRESHOLD = 245.0
_BORDER_TOUCH_BAND_PX = 3
_BORDER_TOUCH_MIN_INK_PIXELS = 2
_BORDER_TOUCH_EXTRA_PADDING_FACTOR = 0.5
_BORDER_TOUCH_MIN_MARGIN_PT = 1.0
_BORDER_TOUCH_SAFETY_GAP_PT = 1.0
_BORDER_TOUCH_MIN_EXPAND_PT = 0.25
_BORDER_TOUCH_MAX_ITERATIONS = 3
_BORDER_TOUCH_MICRO_STEP_PT = 0.5
_BORDER_TOUCH_PARTIAL_OVERLAP_MAX_FRACTION = 0.5


def _pixmap_to_pil(pix: Any) -> Image.Image:
    """Convert a PyMuPDF Pixmap into an opaque RGB PIL image."""
    if pix.n == 3:
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    if pix.n == 4:
        return Image.frombytes("RGBA", (pix.width, pix.height), pix.samples).convert("RGB")
    return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")


def detect_border_touch(
    image: Any,
    *,
    ink_luma_threshold: float = _BORDER_TOUCH_INK_LUMA_THRESHOLD,
    band_px: int = _BORDER_TOUCH_BAND_PX,
    min_ink_pixels: int = _BORDER_TOUCH_MIN_INK_PIXELS,
) -> dict[str, bool]:
    """Detect whether ink touches each of the four crop boundaries.

    A pixel is considered ink when its perceived luminance is below
    ``ink_luma_threshold`` (white background is 255; anti-aliased greys are ~250+).
    Each side is examined in an edge band of ``band_px`` pixels; a side touches when
    at least ``min_ink_pixels`` ink pixels are present in that band.
    """
    if isinstance(image, Image.Image):
        rgb = image.convert("RGB")
    elif hasattr(image, "samples") and hasattr(image, "width") and hasattr(image, "height"):
        rgb = _pixmap_to_pil(image)
    else:
        rgb = Image.open(image).convert("RGB")

    w, h = rgb.size
    if w <= 0 or h <= 0:
        return {"top": False, "bottom": False, "left": False, "right": False}

    px = rgb.load()
    band = max(1, int(band_px))

    def _is_ink(r: int, g: int, b: int) -> bool:
        return (r * 299 + g * 587 + b * 114) / 1000.0 < ink_luma_threshold

    counts = {"top": 0, "bottom": 0, "left": 0, "right": 0}
    top_rows = range(0, min(band, h))
    bottom_rows = range(max(0, h - band), h)
    left_cols = range(0, min(band, w))
    right_cols = range(max(0, w - band), w)

    for y in top_rows:
        for x in range(w):
            if _is_ink(*px[x, y]):
                counts["top"] += 1
    for y in bottom_rows:
        for x in range(w):
            if _is_ink(*px[x, y]):
                counts["bottom"] += 1
    for x in left_cols:
        for y in range(h):
            if _is_ink(*px[x, y]):
                counts["left"] += 1
    for x in right_cols:
        for y in range(h):
            if _is_ink(*px[x, y]):
                counts["right"] += 1
    return {side: count >= min_ink_pixels for side, count in counts.items()}


def _normalized_box_to_rect(
    box_2d: list[Any] | tuple[Any, ...],
    visual_clip_rect: fitz.Rect,
) -> fitz.Rect:
    ymin, xmin, ymax, xmax = _normalize_box_2d(box_2d)
    w = visual_clip_rect.width
    h = visual_clip_rect.height
    return fitz.Rect(
        visual_clip_rect.x0 + (xmin / 1000.0) * w,
        visual_clip_rect.y0 + (ymin / 1000.0) * h,
        visual_clip_rect.x0 + (xmax / 1000.0) * w,
        visual_clip_rect.y0 + (ymax / 1000.0) * h,
    )


def _is_partial_sibling_overlap(
    sibling: fitz.Rect,
    clip_rect: fitz.Rect,
    side: str,
) -> bool:
    """Return True when a blocking sibling only partially overlaps the crop edge.

    A sibling that covers the full perpendicular span of the side, or that already
    intrudes deeply into the crop along the expansion axis, remains a hard blocker.
    Partially overlapping neighbours can be probed with a bounded micro-step.
    """
    eps = 0.01
    if side in ("left", "right"):
        perp_span = clip_rect.height
        perp_overlap = max(
            0.0, min(sibling.y1, clip_rect.y1) - max(sibling.y0, clip_rect.y0)
        )
        axis_span = clip_rect.width
        axis_overlap = max(
            0.0, min(sibling.x1, clip_rect.x1) - max(sibling.x0, clip_rect.x0)
        )
    else:
        perp_span = clip_rect.width
        perp_overlap = max(
            0.0, min(sibling.x1, clip_rect.x1) - max(sibling.x0, clip_rect.x0)
        )
        axis_span = clip_rect.height
        axis_overlap = max(
            0.0, min(sibling.y1, clip_rect.y1) - max(sibling.y0, clip_rect.y0)
        )
    if perp_span <= eps or axis_span <= eps:
        return False
    return (
        perp_overlap > eps
        and perp_overlap < perp_span - eps
        and axis_overlap
        < axis_span * _BORDER_TOUCH_PARTIAL_OVERLAP_MAX_FRACTION - eps
    )


def _initial_element_crop_rect(
    part_rect: fitz.Rect,
    page_rect: fitz.Rect,
    sibling_rects: list[fitz.Rect],
    *,
    pad_x: float,
    pad_y: float,
) -> fitz.Rect:
    """Compute initial padded crop rect without entering non-overlapping sibling boxes.

    Each side may expand by ``pad_x``/``pad_y`` at most up to the midpoint of the gap
    to the nearest non-overlapping sibling on that axis.
    """
    eps = 0.01
    x0 = max(page_rect.x0, part_rect.x0 - pad_x)
    y0 = max(page_rect.y0, part_rect.y0 - pad_y)
    x1 = min(page_rect.x1, part_rect.x1 + pad_x)
    y1 = min(page_rect.y1, part_rect.y1 + pad_y)

    def _y_overlap(sib: fitz.Rect) -> bool:
        return sib.y1 > part_rect.y0 + eps and sib.y0 < part_rect.y1 - eps

    def _x_overlap(sib: fitz.Rect) -> bool:
        return sib.x1 > part_rect.x0 + eps and sib.x0 < part_rect.x1 - eps

    for sib in sibling_rects:
        if _y_overlap(sib):
            if sib.x1 <= part_rect.x0 + eps:
                midpoint = (sib.x1 + part_rect.x0) / 2.0
                x0 = min(part_rect.x0, max(x0, midpoint))
            if sib.x0 >= part_rect.x1 - eps:
                midpoint = (part_rect.x1 + sib.x0) / 2.0
                x1 = max(part_rect.x1, min(x1, midpoint))
        if _x_overlap(sib):
            if sib.y1 <= part_rect.y0 + eps:
                midpoint = (sib.y1 + part_rect.y0) / 2.0
                y0 = min(part_rect.y0, max(y0, midpoint))
            if sib.y0 >= part_rect.y1 - eps:
                midpoint = (part_rect.y1 + sib.y0) / 2.0
                y1 = max(part_rect.y1, min(y1, midpoint))

    return fitz.Rect(x0, y0, x1, y1)


def _expand_clip_rect_for_border_touch(
    clip_rect: fitz.Rect,
    parent_rect: fitz.Rect,
    sibling_rects: list[fitz.Rect],
    touches: dict[str, bool],
    *,
    expand_x: float,
    expand_y: float,
    same_element_rects: list[fitz.Rect] | None = None,
) -> tuple[fitz.Rect, dict[str, str]]:
    """Expand touched sides one step, clipped to parent and stopped before siblings.

    Foreign siblings keep the safety gap, while other parts of the same element may be
    approached up to their boundary (safety 0) without being crossed.
    """
    eps = 0.01
    min_expand = _BORDER_TOUCH_MIN_EXPAND_PT
    obstacles: list[tuple[fitz.Rect, float, bool]] = [
        (sib, _BORDER_TOUCH_SAFETY_GAP_PT, True) for sib in sibling_rects
    ]
    obstacles.extend((sib, 0.0, False) for sib in (same_element_rects or []))
    micro_step_x = min(max(expand_x, 0.0), _BORDER_TOUCH_MICRO_STEP_PT)
    micro_step_y = min(max(expand_y, 0.0), _BORDER_TOUCH_MICRO_STEP_PT)
    x0, y0, x1, y1 = clip_rect.x0, clip_rect.y0, clip_rect.x1, clip_rect.y1
    statuses: dict[str, str] = {}

    def _y_overlap(sib: fitz.Rect, x0_: float, x1_: float) -> bool:
        return sib.x1 > x0_ + eps and sib.x0 < x1_ - eps

    def _x_overlap(sib: fitz.Rect, y0_: float, y1_: float) -> bool:
        return sib.y1 > y0_ + eps and sib.y0 < y1_ - eps

    if touches.get("left"):
        raw = clip_rect.x0 - expand_x
        candidate = max(parent_rect.x0, raw)
        bounds_clipped = candidate > raw + eps
        blockers = [
            obstacle
            for obstacle in obstacles
            if _x_overlap(obstacle[0], clip_rect.y0, clip_rect.y1)
            and obstacle[0].x0 < clip_rect.x0 + eps
            and obstacle[0].x1 + obstacle[1] > candidate - eps
        ]
        limiting_blockers = [
            obstacle for obstacle in blockers if obstacle[0].x1 + obstacle[1] > candidate + eps
        ]
        sibling_clipped = False
        if blockers:
            limit = max(sib.x1 + gap for sib, gap, _ in blockers)
            if limit > candidate:
                candidate = limit
                sibling_clipped = True
        if candidate >= clip_rect.x0 - min_expand:
            micro_candidate = None
            if limiting_blockers and all(
                allow_micro and _is_partial_sibling_overlap(sib, clip_rect, "left")
                for sib, _, allow_micro in limiting_blockers
            ):
                micro_candidate = max(parent_rect.x0, clip_rect.x0 - micro_step_x)
                if micro_candidate >= clip_rect.x0 - eps:
                    micro_candidate = None
            if micro_candidate is not None:
                x0 = micro_candidate
                statuses["left"] = "expanded_micro_step"
            elif blockers:
                statuses["left"] = "blocked_by_sibling"
            elif bounds_clipped or raw >= clip_rect.x0 - min_expand:
                statuses["left"] = "blocked_by_bounds"
            else:
                statuses["left"] = "blocked"
        else:
            x0 = candidate
            if sibling_clipped:
                statuses["left"] = "expanded_capped_by_sibling"
            elif bounds_clipped:
                statuses["left"] = "expanded_capped_by_bounds"
            else:
                statuses["left"] = "expanded"

    if touches.get("right"):
        raw = clip_rect.x1 + expand_x
        candidate = min(parent_rect.x1, raw)
        bounds_clipped = candidate < raw - eps
        blockers = [
            obstacle
            for obstacle in obstacles
            if _x_overlap(obstacle[0], clip_rect.y0, clip_rect.y1)
            and obstacle[0].x1 > clip_rect.x1 - eps
            and obstacle[0].x0 - obstacle[1] < candidate + eps
        ]
        limiting_blockers = [
            obstacle for obstacle in blockers if obstacle[0].x0 - obstacle[1] < candidate - eps
        ]
        sibling_clipped = False
        if blockers:
            limit = min(sib.x0 - gap for sib, gap, _ in blockers)
            if limit < candidate:
                candidate = limit
                sibling_clipped = True
        if candidate <= clip_rect.x1 + min_expand:
            micro_candidate = None
            if limiting_blockers and all(
                allow_micro and _is_partial_sibling_overlap(sib, clip_rect, "right")
                for sib, _, allow_micro in limiting_blockers
            ):
                micro_candidate = min(parent_rect.x1, clip_rect.x1 + micro_step_x)
                if micro_candidate <= clip_rect.x1 + eps:
                    micro_candidate = None
            if micro_candidate is not None:
                x1 = micro_candidate
                statuses["right"] = "expanded_micro_step"
            elif blockers:
                statuses["right"] = "blocked_by_sibling"
            elif bounds_clipped or raw <= clip_rect.x1 + min_expand:
                statuses["right"] = "blocked_by_bounds"
            else:
                statuses["right"] = "blocked"
        else:
            x1 = candidate
            if sibling_clipped:
                statuses["right"] = "expanded_capped_by_sibling"
            elif bounds_clipped:
                statuses["right"] = "expanded_capped_by_bounds"
            else:
                statuses["right"] = "expanded"

    if touches.get("top"):
        raw = clip_rect.y0 - expand_y
        candidate = max(parent_rect.y0, raw)
        bounds_clipped = candidate > raw + eps
        blockers = [
            obstacle
            for obstacle in obstacles
            if _y_overlap(obstacle[0], clip_rect.x0, clip_rect.x1)
            and obstacle[0].y0 < clip_rect.y0 + eps
            and obstacle[0].y1 + obstacle[1] > candidate - eps
        ]
        limiting_blockers = [
            obstacle for obstacle in blockers if obstacle[0].y1 + obstacle[1] > candidate + eps
        ]
        sibling_clipped = False
        if blockers:
            limit = max(sib.y1 + gap for sib, gap, _ in blockers)
            if limit > candidate:
                candidate = limit
                sibling_clipped = True
        if candidate >= clip_rect.y0 - min_expand:
            micro_candidate = None
            if limiting_blockers and all(
                allow_micro and _is_partial_sibling_overlap(sib, clip_rect, "top")
                for sib, _, allow_micro in limiting_blockers
            ):
                micro_candidate = max(parent_rect.y0, clip_rect.y0 - micro_step_y)
                if micro_candidate >= clip_rect.y0 - eps:
                    micro_candidate = None
            if micro_candidate is not None:
                y0 = micro_candidate
                statuses["top"] = "expanded_micro_step"
            elif blockers:
                statuses["top"] = "blocked_by_sibling"
            elif bounds_clipped or raw >= clip_rect.y0 - min_expand:
                statuses["top"] = "blocked_by_bounds"
            else:
                statuses["top"] = "blocked"
        else:
            y0 = candidate
            if sibling_clipped:
                statuses["top"] = "expanded_capped_by_sibling"
            elif bounds_clipped:
                statuses["top"] = "expanded_capped_by_bounds"
            else:
                statuses["top"] = "expanded"

    if touches.get("bottom"):
        raw = clip_rect.y1 + expand_y
        candidate = min(parent_rect.y1, raw)
        bounds_clipped = candidate < raw - eps
        blockers = [
            obstacle
            for obstacle in obstacles
            if _y_overlap(obstacle[0], clip_rect.x0, clip_rect.x1)
            and obstacle[0].y1 > clip_rect.y1 - eps
            and obstacle[0].y0 - obstacle[1] < candidate + eps
        ]
        limiting_blockers = [
            obstacle for obstacle in blockers if obstacle[0].y0 - obstacle[1] < candidate - eps
        ]
        sibling_clipped = False
        if blockers:
            limit = min(sib.y0 - gap for sib, gap, _ in blockers)
            if limit < candidate:
                candidate = limit
                sibling_clipped = True
        if candidate <= clip_rect.y1 + min_expand:
            micro_candidate = None
            if limiting_blockers and all(
                allow_micro and _is_partial_sibling_overlap(sib, clip_rect, "bottom")
                for sib, _, allow_micro in limiting_blockers
            ):
                micro_candidate = min(parent_rect.y1, clip_rect.y1 + micro_step_y)
                if micro_candidate <= clip_rect.y1 + eps:
                    micro_candidate = None
            if micro_candidate is not None:
                y1 = micro_candidate
                statuses["bottom"] = "expanded_micro_step"
            elif blockers:
                statuses["bottom"] = "blocked_by_sibling"
            elif bounds_clipped or raw <= clip_rect.y1 + min_expand:
                statuses["bottom"] = "blocked_by_bounds"
            else:
                statuses["bottom"] = "blocked"
        else:
            y1 = candidate
            if sibling_clipped:
                statuses["bottom"] = "expanded_capped_by_sibling"
            elif bounds_clipped:
                statuses["bottom"] = "expanded_capped_by_bounds"
            else:
                statuses["bottom"] = "expanded"

    new_rect = fitz.Rect(x0, y0, x1, y1)
    if new_rect.is_empty or new_rect.width < 1.0 or new_rect.height < 1.0:
        return fitz.Rect(clip_rect), {side: "blocked_degenerate" for side in statuses}
    return new_rect, statuses


def crop_elements(
    pdf_path: Path,
    visual_id: str,
    page_num: int,
    visual_clip_rect: fitz.Rect,
    element_boxes: list[VisualBox],
    artifacts: ArtifactManager,
    config: Any,
) -> dict[str, list[Path]]:
    """Vector-crop elementary units directly from the PDF page."""
    element_crops: dict[str, list[Path]] = {}
    if not element_boxes:
        return element_crops

    element_crops_dir = artifacts.element_crops_dir
    element_crops_dir.mkdir(parents=True, exist_ok=True)

    crop_cfg = config.gemini.crop if config and hasattr(config, "gemini") else None
    pad_ratio = getattr(crop_cfg, "padding_ratio", 0.05) if crop_cfg else 0.05

    border_touch_events: list[dict[str, Any]] = []
    with FITZ_LOCK:
        doc = fitz.open(str(pdf_path))
    try:
        with FITZ_LOCK:
            if page_num < 1 or page_num > len(doc):
                logger.warning(
                    f"Skipping element crops for '{visual_id}': out-of-range page_num={page_num} "
                    f"(len={len(doc)})."
                )
                return element_crops

            page = doc[page_num - 1]
            width_pt = visual_clip_rect.width
            height_pt = visual_clip_rect.height
            if width_pt <= 0 or height_pt <= 0:
                logger.warning(
                    f"Skipping element crops for '{visual_id}': empty visual_clip_rect="
                    f"{visual_clip_rect}."
                )
                return element_crops

            # Pre-compute physical rectangles for every element part so border-touch expansion
            # can stop before neighboring element boxes.
            sibling_parts: list[tuple[str, int, fitz.Rect]] = []
            for sib_box in element_boxes:
                if not sib_box.found:
                    continue
                sib_coords_list = [sib_box.box_2d]
                if getattr(sib_box, "extra_boxes_2d", None):
                    sib_coords_list.extend(sib_box.extra_boxes_2d)
                for sib_part_idx, sib_coords in enumerate(sib_coords_list):
                    sibling_parts.append(
                        (
                            sib_box.id,
                            sib_part_idx,
                            _normalized_box_to_rect(sib_coords, visual_clip_rect),
                        )
                    )

            parent_rect = fitz.Rect(
                max(page.rect.x0, visual_clip_rect.x0),
                max(page.rect.y0, visual_clip_rect.y0),
                min(page.rect.x1, visual_clip_rect.x1),
                min(page.rect.y1, visual_clip_rect.y1),
            )
            if parent_rect.is_empty or parent_rect.width < 1.0 or parent_rect.height < 1.0:
                parent_rect = fitz.Rect(page.rect)

        for box in element_boxes:
            if not box.found:
                continue

            all_box_coords = [box.box_2d]
            if hasattr(box, "extra_boxes_2d") and box.extra_boxes_2d:
                all_box_coords.extend(box.extra_boxes_2d)

            crops_for_elem: list[Path] = []
            for part_idx, coords in enumerate(all_box_coords):
                with FITZ_LOCK:
                    ymin, xmin, ymax, xmax = _normalize_box_2d(coords)
                    part_x0 = visual_clip_rect.x0 + (xmin / 1000.0) * width_pt
                    part_y0 = visual_clip_rect.y0 + (ymin / 1000.0) * height_pt
                    part_x1 = visual_clip_rect.x0 + (xmax / 1000.0) * width_pt
                    part_y1 = visual_clip_rect.y0 + (ymax / 1000.0) * height_pt

                    part_rect = fitz.Rect(part_x0, part_y0, part_x1, part_y1)
                    neighbor_rects = [
                        rect
                        for sib_id, sib_part_idx, rect in sibling_parts
                        if not (sib_id == box.id and sib_part_idx == part_idx)
                    ]
                    sibling_rects = [
                        rect
                        for sib_id, _, rect in sibling_parts
                        if sib_id != box.id
                    ]
                    same_element_rects = [
                        rect
                        for sib_id, sib_part_idx, rect in sibling_parts
                        if sib_id == box.id and sib_part_idx != part_idx
                    ]
                    pad_x = pad_ratio * (part_x1 - part_x0)
                    pad_y = pad_ratio * (part_y1 - part_y0)
                    clip_rect = _initial_element_crop_rect(
                        part_rect,
                        page.rect,
                        neighbor_rects,
                        pad_x=pad_x,
                        pad_y=pad_y,
                    )
                if clip_rect.is_empty or clip_rect.width < 1.0 or clip_rect.height < 1.0:
                    logger.warning(
                        f"Skipping degenerate element crop '{visual_id}__{box.id}' "
                        f"coords={coords} -> clip_rect={clip_rect}"
                    )
                    continue

                part_suffix = f"_part{part_idx}" if len(all_box_coords) > 1 else ""
                crop_file = element_crops_dir / f"{visual_id}__{box.id}{part_suffix}.png"
                if not crop_file.exists():
                    with FITZ_LOCK:
                        target_dpi = _compute_target_dpi(clip_rect, crop_cfg, default_base_dpi=400)
                        pix = page.get_pixmap(dpi=target_dpi, clip=clip_rect)
                        pil_image = _pixmap_to_pil(pix)
                    touches = detect_border_touch(pil_image)
                    if any(touches.values()):
                        with FITZ_LOCK:
                            original_rect = fitz.Rect(clip_rect)
                        original_touching_sides = sorted(
                            side for side, touched in touches.items() if touched
                        )
                        expand_x = max(
                            pad_x * _BORDER_TOUCH_EXTRA_PADDING_FACTOR,
                            _BORDER_TOUCH_MIN_MARGIN_PT,
                        )
                        expand_y = max(
                            pad_y * _BORDER_TOUCH_EXTRA_PADDING_FACTOR,
                            _BORDER_TOUCH_MIN_MARGIN_PT,
                        )
                        step_expand_x = expand_x / _BORDER_TOUCH_MAX_ITERATIONS
                        step_expand_y = expand_y / _BORDER_TOUCH_MAX_ITERATIONS
                        statuses: dict[str, str] = {}
                        terminal_sides: set[str] = set()
                        iterations = 0
                        for _ in range(_BORDER_TOUCH_MAX_ITERATIONS):
                            active_touches = {
                                side: touched
                                for side, touched in touches.items()
                                if touched and side not in terminal_sides
                            }
                            if not any(active_touches.values()):
                                break
                            with FITZ_LOCK:
                                expanded_rect, step_statuses = _expand_clip_rect_for_border_touch(
                                    clip_rect,
                                    parent_rect,
                                    sibling_rects,
                                    active_touches,
                                    expand_x=step_expand_x,
                                    expand_y=step_expand_y,
                                    same_element_rects=same_element_rects,
                                )
                            iterations += 1
                            for side, status in step_statuses.items():
                                statuses[side] = status
                                if not status.startswith("expanded"):
                                    terminal_sides.add(side)
                            if expanded_rect == clip_rect:
                                break
                            clip_rect = expanded_rect
                            with FITZ_LOCK:
                                target_dpi = _compute_target_dpi(
                                    clip_rect, crop_cfg, default_base_dpi=400
                                )
                                pix = page.get_pixmap(dpi=target_dpi, clip=clip_rect)
                                pil_image = _pixmap_to_pil(pix)
                            touches = detect_border_touch(pil_image)
                        event = {
                            "element_id": box.id,
                            "part": part_idx,
                            "crop_file": crop_file.name,
                            "touching_sides": original_touching_sides,
                            "statuses": statuses,
                            "iterations": iterations,
                            "residual_touching_sides": sorted(
                                side for side, touched in touches.items() if touched
                            ),
                            "original_rect": [round(v, 2) for v in original_rect],
                            "final_rect": [round(v, 2) for v in clip_rect],
                        }
                        border_touch_events.append(event)
                        for side in original_touching_sides:
                            status = statuses.get(side, "unknown")
                            if status.startswith("expanded"):
                                logger.info(
                                    f"border_touch {crop_file.name}: side={side} status={status}"
                                )
                            else:
                                logger.warning(
                                    f"border_touch {crop_file.name}: side={side} status={status}"
                                )
                    with FITZ_LOCK:
                        pix.save(str(crop_file))

                crops_for_elem.append(crop_file)

            if crops_for_elem:
                element_crops[box.id] = crops_for_elem

    finally:
        with FITZ_LOCK:
            doc.close()

    if border_touch_events:
        try:
            artifacts.debug_dir.mkdir(parents=True, exist_ok=True)
            artifacts.save_json(
                artifacts.debug_dir / f"{visual_id}_border_touch.json",
                {"visual_id": visual_id, "events": border_touch_events},
            )
        except Exception as exc:
            logger.debug(f"Could not write border-touch metadata for '{visual_id}': {exc}")

    return element_crops


crop_atoms = crop_elements
