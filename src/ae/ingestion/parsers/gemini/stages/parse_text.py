"""Stage 1: Parse PDF text to Markdown with visual block placeholders."""

from __future__ import annotations

import concurrent.futures
import contextvars
import logging
import re
import shutil
from pathlib import Path
from typing import Any, Final, Optional

import pymupdf as fitz

from ae.core.exceptions import GeminiEmptyResponseError, GeminiMaxTokensError
from ae.core.utils import atomic_write_text
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.client import (
    INLINE_PDF_MAX_BYTES,
    BatchRequestSpec,
    GeminiClient,
)
from ae.ingestion.parsers.gemini.fitz_lock import FITZ_LOCK
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
from ae.ingestion.parsers.gemini.schemas import PlaceholderItem
from ae.ingestion.parsers.gemini.stages.silent_error_guard import (
    detect_parse_text_silent_error,
)

logger = logging.getLogger(__name__)

CHUNK_PAGES: Final[int] = 1

_VISUAL_BLOCK_RE = re.compile(
    r"<visual\s+id=[\"'](?P<id>(?!\.\.?[\"'])[A-Za-z0-9_.-]+)[\"'](?:\s*/>|\s*>(?P<caption>.*?)</visual>)",
    re.DOTALL,
)
_PAGE_BREAK_RE = re.compile(r"<!--\s*page_break\s*-->")
_STRICT_VISUAL_ID_RE = re.compile(r"^(?!\.\.?$)[A-Za-z0-9_.-]+$")
_RAW_ID_ATTR_RE = re.compile(
    r"""\bid\s*=\s*(?:"(?P<dq>[^"\n]+)"|'(?P<sq>[^'\n]+)')""",
    re.IGNORECASE,
)


def _sanitize_visual_id(raw_id: str) -> Optional[str]:
    """Return a valid visual ID, stripping parentheses when safe (e.g. Fig._(7) -> Fig._7)."""
    if _STRICT_VISUAL_ID_RE.match(raw_id):
        return raw_id
    if "(" in raw_id or ")" in raw_id:
        cleaned = re.sub(r"_{2,}", "_", raw_id.replace("(", "").replace(")", "")).strip("_")
        if _STRICT_VISUAL_ID_RE.match(cleaned):
            return cleaned
    return None


def _extract_sanitized_id(attrs: str) -> Optional[str]:
    """Extract and sanitize a <visual id=...> attribute value, or return None if invalid."""
    m = _RAW_ID_ATTR_RE.search(attrs)
    if not m:
        return None
    raw_id = m.group("dq") if m.group("dq") is not None else m.group("sq")
    return _sanitize_visual_id(raw_id) if raw_id is not None else None


def _read_prompt_template() -> str:
    prompt_file = (
        Path(__file__).resolve().parent.parent
        / "prompts"
        / "01_parse_text"
        / "parse_text.txt"
    )
    return prompt_file.read_text(encoding="utf-8")


def format_parse_text_page_context(
    start_page: Optional[int] = None,
    end_page: Optional[int] = None,
) -> str:
    """Format dynamic per-chunk page context for user contents (preserving static system prompt)."""
    if start_page is None:
        return ""

    if end_page is None or end_page == start_page:
        page_info = (
            f"Document Page Context: You are transcribing physical page {start_page} of the PDF "
            "document."
        )
        example_id = f"Unlabeled_p{start_page}_1"
    else:
        page_info = (
            f"Document Page Context: You are transcribing physical pages {start_page} to {end_page}"
            " "
            "of the PDF document."
        )
        example_id = f"Unlabeled_p{start_page}_1"

    return (
        f"### Chunk Context\n"
        f"- {page_info}\n"
        f"- When assigning IDs to uncaptioned visuals on this page, use the 1-based document page "
        f"number (e.g., `{example_id}`)."
    )


def compose_parse_text_prompt(
    start_page: Optional[int] = None,
    end_page: Optional[int] = None,
) -> str:
    """Read base prompt template for text parsing and inject chunk page context."""
    template = _read_prompt_template()
    chunk_ctx = format_parse_text_page_context(start_page, end_page)
    if not chunk_ctx:
        return template
    return f"{template}\n\n{chunk_ctx}"


def split_pdf_into_chunks(
    pdf_path: Path,
    temp_dir: Path,
    chunk_pages: int = CHUNK_PAGES,
    *,
    chunks_dir: Optional[Path] = None,
) -> list[tuple[int, int, Path]]:
    """Split a PDF into smaller chunk PDFs, skipping cached pages when chunks_dir is given.

    Args:
        pdf_path: Source PDF path.
        temp_dir: Directory where chunk PDFs will be temporarily stored.
        chunk_pages: Number of pages per chunk (defaults to CHUNK_PAGES = 1).
        chunks_dir: Optional markdown chunk cache directory; cached page ranges are not split.

    Returns:
        List of tuples: (start_page, end_page, chunk_pdf_path) with 1-based page indices.
    """
    chunks: list[tuple[int, int, Path]] = []
    with FITZ_LOCK:
        doc = fitz.open(pdf_path)
        try:
            total_pages = len(doc)
            for start_idx in range(0, total_pages, chunk_pages):
                end_idx = min(start_idx + chunk_pages, total_pages)
                start_p = start_idx + 1
                chunk_path = temp_dir / f"chunk_{start_p}_{end_idx}.pdf"
                if chunks_dir is not None:
                    cache_path = chunks_dir / f"chunk_{start_p}_{end_idx}.md"
                    if cache_path.exists() and cache_path.stat().st_size > 0:
                        chunks.append((start_p, end_idx, chunk_path))
                        continue

                temp_dir.mkdir(parents=True, exist_ok=True)
                chunk_doc = fitz.open()
                try:
                    chunk_doc.insert_pdf(doc, from_page=start_idx, to_page=end_idx - 1)
                    chunk_doc.save(chunk_path)
                finally:
                    chunk_doc.close()
                chunks.append((start_p, end_idx, chunk_path))
        finally:
            doc.close()
    return chunks


def parse_placeholders_from_markdown(
    raw_md: str,
    start_page: int = 1,
    end_page: Optional[int] = None,
    id_counts: Optional[dict[str, int]] = None,
    unlabeled_counts: Optional[dict[int, int]] = None,
) -> tuple[str, list[PlaceholderItem]]:
    """Parse visual tags from raw markdown, tracking page offsets and disambiguating IDs."""
    if id_counts is None:
        id_counts = {}
    if unlabeled_counts is None:
        unlabeled_counts = {}

    placeholders: list[PlaceholderItem] = []
    matches = list(_VISUAL_BLOCK_RE.finditer(raw_md))
    if not matches:
        return raw_md, []

    # Map character offsets to page numbers based on <!-- page_break -->
    page_breaks = [m.start() for m in _PAGE_BREAK_RE.finditer(raw_md)]

    def _offset_to_page(char_offset: int) -> int:
        if not page_breaks:
            return start_page
        idx = 0
        for pb_pos in page_breaks:
            if char_offset > pb_pos:
                idx += 1
            else:
                break
        resolved = start_page + idx
        if end_page is not None and resolved > end_page:
            resolved = end_page
        return resolved

    new_parts: list[str] = []
    last_idx = 0

    for m in matches:
        new_parts.append(raw_md[last_idx:m.start()])
        raw_id = m.group("id")
        raw_caption = m.group("caption") or ""
        caption = raw_caption.strip()

        visual_page = _offset_to_page(m.start())

        if raw_id.lower().startswith("unlabeled"):
            k = unlabeled_counts.get(visual_page, 0) + 1
            unique_id = f"Unlabeled_p{visual_page}_{k}"
            while unique_id in id_counts:
                k += 1
                unique_id = f"Unlabeled_p{visual_page}_{k}"
            unlabeled_counts[visual_page] = k
            id_counts.setdefault(unique_id, 1)
        else:
            # Disambiguate duplicate IDs without colliding with existing IDs
            count = id_counts.get(raw_id, 0) + 1
            unique_id = raw_id if count == 1 else f"{raw_id}_dup{count}"
            while count > 1 and unique_id in id_counts:
                count += 1
                unique_id = f"{raw_id}_dup{count}"
            id_counts[raw_id] = count
            id_counts.setdefault(unique_id, 1)

        item = PlaceholderItem(
            id=unique_id,
            caption=caption,
            page=visual_page,
            original_tag=m.group(0),
        )
        placeholders.append(item)

        if caption:
            replacement = (
                f'<visual id="{unique_id}">\n'
                f"{caption}\n"
                f"</visual>"
            )
        else:
            replacement = f'<visual id="{unique_id}" />'

        new_parts.append(replacement)
        last_idx = m.end()

    new_parts.append(raw_md[last_idx:])
    updated_md = "".join(new_parts)
    return updated_md, placeholders


def strip_outer_code_fences(text: str) -> str:
    """Strip outer ```markdown / ``` code fences if the entire chunk output is wrapped."""
    stripped = text.strip()
    if not stripped.startswith("```"):
        return text
    lines = stripped.splitlines()
    if len(lines) < 2:
        return text
    first = lines[0].strip()
    last = lines[-1].strip()
    if not re.match(r"^```(?:markdown|md)?$", first, re.IGNORECASE) or last != "```":
        return text
    inner_lines = lines[1:-1]
    if any(ln.strip().startswith("```") for ln in inner_lines):
        if not re.match(r"^```(?:markdown|md)$", first, re.IGNORECASE):
            return text
        fence_toggles = sum(1 for ln in inner_lines if ln.strip().startswith("```"))
        if fence_toggles % 2 != 0:
            return text
    return "\n".join(inner_lines).strip()


def _strip_chunk_edge_page_breaks(text: str) -> str:
    """Strip accidental leading and trailing page break tags from a chunk response."""
    text = text.strip()
    text = re.sub(r"^(?:<!--\s*page_break\s*-->\s*)+", "", text)
    text = re.sub(r"(?:\s*<!--\s*page_break\s*-->)+$", "", text)
    return text.strip()


def _extract_pdf_pages_metadata(pdf_path: Path) -> tuple[dict[int, str], dict[int, bool]]:
    """Extract raw PyMuPDF text and visual content flags per 1-based page in a single pass."""
    texts: dict[int, str] = {}
    flags: dict[int, bool] = {}
    try:
        with FITZ_LOCK:
            doc = fitz.open(pdf_path)
            try:
                for idx in range(len(doc)):
                    page = doc[idx]
                    page_num = idx + 1
                    texts[page_num] = page.get_text() or ""
                    flags[page_num] = bool(page.get_images(full=False) or page.get_drawings())
            finally:
                doc.close()
    except Exception as exc:
        logger.debug(f"Could not extract PDF metadata for silent-error check: {exc}")
    return texts, flags


def _extract_pdf_pages_text(pdf_path: Path) -> dict[int, str]:
    """Extract raw PyMuPDF text per 1-based page for silent-error checks."""
    texts, _ = _extract_pdf_pages_metadata(pdf_path)
    return texts


def _extract_pdf_pages_visual_flags(pdf_path: Path) -> dict[int, bool]:
    """Detect per-page embedded images or vector drawings for scan-page silent-error checks."""
    _, flags = _extract_pdf_pages_metadata(pdf_path)
    return flags


def repair_simple_visual_tags(text: str) -> str:
    """Deterministically repair simple recoverable <visual> tag syntax errors.

    Repairs tag case/whitespace (e.g. ``</visual >``, ``<VISUAL ...>``),
    extra attributes when a valid ``id="..."`` is present, and standalone
    angle-bracket-truncated self-closing tags (e.g. ``<visual id="Table_1"`` at EOL).
    Does not guess arbitrary missing ``</visual>`` boundaries or rewrite invalid IDs.
    """
    if not text:
        return text

    # 1. Normalize closing tags like </VISUAL > -> </visual>
    repaired = re.sub(r"</visual\s*>", "</visual>", text, flags=re.IGNORECASE)

    # 2. Repair standalone line-truncated <visual ... id="VALID_ID" without '>' (self-closing)
    def _fix_unclosed_angle(match: re.Match) -> str:
        attrs = match.group(1)
        vis_id = _extract_sanitized_id(attrs)
        if not vis_id:
            return match.group(0)
        return f'<visual id="{vis_id}" />'

    repaired = re.sub(
        r"(?im)^[ \t]*<visual\b([^>\n]*?)[ \t]*$",
        _fix_unclosed_angle,
        repaired,
    )

    # 3. Normalize <visual ...> tags that carry extra attributes, casing, or parentheses around a
    # valid id
    def _normalize_open_tag(match: re.Match) -> str:
        full = match.group(0)
        attrs = match.group(1)
        vis_id = _extract_sanitized_id(attrs)
        if not vis_id:
            return full
        is_self = attrs.rstrip().endswith("/")
        return f'<visual id="{vis_id}" />' if is_self else f'<visual id="{vis_id}">'

    repaired = re.sub(r"<visual\b([^>]*)>", _normalize_open_tag, repaired, flags=re.IGNORECASE)
    return repaired


def is_visual_tag_silent_error(err_reason: Optional[str]) -> bool:
    """Return True if err_reason indicates malformed, nested, or unbalanced <visual> tags."""
    if not err_reason:
        return False
    return err_reason.startswith(
        ("malformed_visual_tag", "unclosed_visual_tag", "stray_visual_close_tag")
    )


def _should_use_inline_pdf(config: Any, chunk_pdf_path: Path) -> bool:
    use_inline = getattr(getattr(config, "execution", None), "use_inline_pdf", None)
    if use_inline is None:
        use_inline = getattr(getattr(config, "gemini", None), "use_inline_pdf", True)
    if not bool(use_inline):
        return False
    try:
        return chunk_pdf_path.stat().st_size <= INLINE_PDF_MAX_BYTES
    except OSError:
        return False


def _is_silent_error_guard_enabled(config: Any) -> bool:
    guard = getattr(getattr(config, "execution", None), "silent_error_guard", None)
    if guard is None:
        guard = getattr(getattr(config, "gemini", None), "silent_error_guard", True)
    return bool(guard)


def assemble_parse_text_chunks(
    chunks: list[tuple[int, int, Path]],
    chunk_results: list[Optional[str]],
    artifacts: ArtifactManager,
    *,
    save_artifacts: bool = True,
    config: Any = None,
) -> tuple[str, list[PlaceholderItem]]:
    """Assemble chronological chunk outputs into text.md and placeholders.json."""
    id_counts: dict[str, int] = {}
    unlabeled_counts: dict[int, int] = {}
    clean_chunk_texts: list[str] = []
    all_placeholders: list[PlaceholderItem] = []

    for (start_page, end_page, _), raw_chunk_md in zip(chunks, chunk_results, strict=True):
        if not raw_chunk_md or not raw_chunk_md.strip():
            raise GeminiEmptyResponseError(
                stage="parse_text",
                details=f"Chunk covering pages {start_page}-{end_page} is empty.",
            )
        sanitized_chunk_md = repair_simple_visual_tags(
            _strip_chunk_edge_page_breaks(strip_outer_code_fences(raw_chunk_md))
        )
        clean_chunk_md, chunk_phs = parse_placeholders_from_markdown(
            sanitized_chunk_md,
            start_page=start_page,
            end_page=end_page,
            id_counts=id_counts,
            unlabeled_counts=unlabeled_counts,
        )
        clean_chunk_texts.append(clean_chunk_md)
        all_placeholders.extend(chunk_phs)

    clean_md_parts: list[str] = []
    has_nonempty_content = False
    for (start_page, end_page, _), chunk_text in zip(chunks, clean_chunk_texts, strict=True):
        cleaned = _strip_chunk_edge_page_breaks(chunk_text)
        if end_page == start_page:
            cleaned = _PAGE_BREAK_RE.sub("", cleaned).strip()
        if cleaned:
            has_nonempty_content = True
            clean_md_parts.append(cleaned)
        else:
            page_span = max(1, end_page - start_page + 1)
            clean_md_parts.append(
                "\n\n<!-- page_break -->\n\n".join(["<!-- omitted -->"] * page_span)
            )

    if not has_nonempty_content:
        raise GeminiEmptyResponseError(
            stage="parse_text",
            details=(
                f"Parsed text markdown for document '{artifacts.doc_name}' "
                f"is empty after combining chunks."
            ),
        )

    clean_md = "\n\n<!-- page_break -->\n\n".join(clean_md_parts)

    if save_artifacts:
        artifacts.save_text(artifacts.text_md_path, clean_md)
        artifacts.save_json(
            artifacts.placeholders_json_path,
            [p.model_dump() for p in all_placeholders],
        )
        artifacts.write_stage_meta("parse_text", build_stage_fingerprint("parse_text", config))
    return clean_md, all_placeholders


def _generate_chunk_markdown(
    client: GeminiClient,
    chunk_pdf_path: Path,
    start_page: int,
    end_page: int,
    static_system_prompt: str,
    stage_cfg: Any,
    config: Any,
    *,
    temperature_override: Optional[float] = None,
) -> str:
    """Invoke Gemini for a single PDF chunk using inline Part.from_bytes (or Files API fallback)."""
    page_ctx = format_parse_text_page_context(start_page, end_page)
    temp = stage_cfg.temperature if temperature_override is None else temperature_override
    stage_prov = getattr(stage_cfg, "provider", "gemini")
    prov_kw: dict[str, Any] = (
        {"provider": stage_prov}
        if isinstance(stage_prov, str) and stage_prov.strip().lower() not in ("", "gemini")
        else {}
    )

    if prov_kw or _should_use_inline_pdf(config, chunk_pdf_path):
        pdf_part = (
            client.make_pdf_part(chunk_pdf_path)
            if hasattr(client, "make_pdf_part")
            else chunk_pdf_path
        )
        contents = [pdf_part, page_ctx] if page_ctx else [pdf_part]
        return client.generate_text(
            contents,
            system_instruction=static_system_prompt,
            stage_name="parse_text",
            model=stage_cfg.model,
            temperature=temp,
            max_output_tokens=stage_cfg.max_output_tokens,
            media_resolution=stage_cfg.media_resolution,
            thinking_level=stage_cfg.thinking_level,
            thinking_budget=stage_cfg.thinking_budget,
            **prov_kw,
        )

    chunk_file_handle = None
    try:
        chunk_file_handle = client.upload_file(chunk_pdf_path)
        contents = [chunk_file_handle, page_ctx] if page_ctx else [chunk_file_handle]
        return client.generate_text(
            contents,
            system_instruction=static_system_prompt,
            stage_name="parse_text",
            model=stage_cfg.model,
            temperature=temp,
            max_output_tokens=stage_cfg.max_output_tokens,
            media_resolution=stage_cfg.media_resolution,
            thinking_level=stage_cfg.thinking_level,
            thinking_budget=stage_cfg.thinking_budget,
            **prov_kw,
        )
    finally:
        if chunk_file_handle is not None:
            client.delete_file(chunk_file_handle)


def validate_and_retry_chunk_markdown(
    client: GeminiClient,
    chunk_md: Optional[str],
    chunk_pdf_path: Path,
    start_page: int,
    end_page: int,
    static_system_prompt: str,
    stage_cfg: Any,
    config: Any,
    raw_pdf_txt: str,
    *,
    doc_name: str = "",
    initial_max_tokens_exc: Optional[GeminiMaxTokensError] = None,
    has_visual_content: bool = False,
) -> str:
    (
        "Validate a Stage 1 chunk output and retry once at temperature >= 0.5 on silent/truncation "
        "errors."
    )
    if chunk_md is not None:
        chunk_md = repair_simple_visual_tags(strip_outer_code_fences(chunk_md))

    initial_was_empty = not (chunk_md and chunk_md.strip())

    err_reason: Optional[str] = None
    if initial_max_tokens_exc is not None:
        err_reason = f"max_tokens_truncation: {initial_max_tokens_exc}"
    elif chunk_md is not None:
        err_reason = detect_parse_text_silent_error(
            chunk_md,
            pdf_page_text=raw_pdf_txt,
            has_visual_content=has_visual_content,
        )

    if not err_reason:
        return chunk_md or ""

    base_temp = getattr(stage_cfg, "temperature", None)
    retry_temp = max(float(base_temp), 0.5) if isinstance(base_temp, (int, float)) else 0.5
    logger.warning(
        f"Silent-Error Guard triggered on '{doc_name}' pages {start_page}-{end_page} "
        f"({err_reason}); retrying at temperature={retry_temp}..."
    )
    if hasattr(client, "record_event"):
        client.record_event("silent_error_retries")

    try:
        retry_md = _generate_chunk_markdown(
            client=client,
            chunk_pdf_path=chunk_pdf_path,
            start_page=start_page,
            end_page=end_page,
            static_system_prompt=static_system_prompt,
            stage_cfg=stage_cfg,
            config=config,
            temperature_override=retry_temp,
        )
    except GeminiMaxTokensError as exc:
        if initial_max_tokens_exc is not None:
            raise initial_max_tokens_exc from exc
        if initial_was_empty:
            raise
        return chunk_md or ""
    except GeminiEmptyResponseError as exc:
        if initial_max_tokens_exc is not None:
            raise initial_max_tokens_exc from exc
        return chunk_md or ""

    if not retry_md or not retry_md.strip():
        if initial_max_tokens_exc is not None:
            raise initial_max_tokens_exc
        return chunk_md or ""

    retry_md = strip_outer_code_fences(retry_md)
    retry_err = detect_parse_text_silent_error(
        retry_md,
        pdf_page_text=raw_pdf_txt,
        has_visual_content=has_visual_content,
    )
    if retry_err is None:
        return retry_md

    if is_visual_tag_silent_error(retry_err):
        repaired_retry = repair_simple_visual_tags(retry_md)
        if (
            detect_parse_text_silent_error(
                repaired_retry,
                pdf_page_text=raw_pdf_txt,
                has_visual_content=has_visual_content,
            )
            is None
        ):
            logger.info(
                f"Silent-Error Guard deterministically repaired visual tag(s) on retry for "
                f"'{doc_name}' pages {start_page}-{end_page}."
            )
            return repaired_retry

    if is_visual_tag_silent_error(err_reason) and chunk_md:
        repaired_orig = repair_simple_visual_tags(chunk_md)
        if (
            detect_parse_text_silent_error(
                repaired_orig,
                pdf_page_text=raw_pdf_txt,
                has_visual_content=has_visual_content,
            )
            is None
        ):
            logger.info(
                "Silent-Error Guard deterministically repaired visual tag(s) in original output "
                "for "
                f"'{doc_name}' pages {start_page}-{end_page}."
            )
            return repaired_orig

    logger.warning(
        f"Silent-Error Guard retry for '{doc_name}' pages {start_page}-{end_page} "
        f"still failed validation ({retry_err}); keeping original output."
    )
    if initial_max_tokens_exc is not None:
        raise initial_max_tokens_exc
    return chunk_md or ""


def run_chunked_parse_text(
    client: GeminiClient,
    pdf_path: Path,
    artifacts: ArtifactManager,
    config: Any,
    chunk_pages: int = CHUNK_PAGES,
    *,
    raise_on_unresolved_visual_errors: bool = False,
) -> tuple[str, list[PlaceholderItem]]:
    """Execute Stage 1 by processing document in 1-page chunks in parallel."""
    stage_cfg = config.gemini.get_stage_config("parse_text")
    temp_dir = artifacts.artifact_dir / "tmp_chunks"
    static_system_prompt = _read_prompt_template()
    use_guard = _is_silent_error_guard_enabled(config)

    logger.info(
        f"Stage 1 [parse_text]: Chunked text parsing enabled for '{artifacts.doc_name}' "
        f"({chunk_pages} page(s) per chunk).",
    )

    chunks = split_pdf_into_chunks(
        pdf_path,
        temp_dir=temp_dir,
        chunk_pages=chunk_pages,
        chunks_dir=artifacts.chunks_dir,
    )
    logger.info(
        f"Stage 1 [parse_text]: Split document into {len(chunks)} chunk(s).",
    )

    has_uncached = any(
        not (artifacts.chunks_dir / f"chunk_{s}_{e}.md").exists()
        or (artifacts.chunks_dir / f"chunk_{s}_{e}.md").stat().st_size == 0
        for s, e, _ in chunks
    )
    if use_guard and has_uncached:
        page_texts, page_visual_flags = _extract_pdf_pages_metadata(pdf_path)
    else:
        page_texts, page_visual_flags = {}, {}

    max_workers = getattr(config.gemini, "max_concurrent_requests", 4)
    chunk_results: list[Optional[str]] = [None] * len(chunks)
    unresolved_visual_errors: list[tuple[int, int, str]] = []

    def _process_chunk(idx: int, start_page: int, end_page: int, chunk_pdf_path: Path) -> str:
        chunk_cache_path = artifacts.chunks_dir / f"chunk_{start_page}_{end_page}.md"

        if chunk_cache_path.exists() and chunk_cache_path.stat().st_size > 0:
            logger.info(
                f"Stage 1 [parse_text]: Reusing cached chunk {idx}/{len(chunks)} "
                f"(pages {start_page}-{end_page}).",
            )
            return chunk_cache_path.read_text(encoding="utf-8")

        logger.info(
            f"Stage 1 [parse_text]: Parsing chunk {idx}/{len(chunks)} "
            f"(pages {start_page}-{end_page}) via Gemini…",
        )
        initial_max_tokens_exc: Optional[GeminiMaxTokensError] = None
        chunk_md: Optional[str] = None
        try:
            chunk_md = _generate_chunk_markdown(
                client=client,
                chunk_pdf_path=chunk_pdf_path,
                start_page=start_page,
                end_page=end_page,
                static_system_prompt=static_system_prompt,
                stage_cfg=stage_cfg,
                config=config,
            )
        except GeminiMaxTokensError as exc:
            if not use_guard:
                raise
            initial_max_tokens_exc = exc
        except GeminiEmptyResponseError:
            if not use_guard:
                raise
            chunk_md = ""

        raw_pdf_txt = ""
        has_visual_content = False
        if use_guard:
            raw_pdf_txt = "\n".join(
                page_texts.get(p, "") for p in range(start_page, end_page + 1)
            )
            has_visual_content = any(
                page_visual_flags.get(p, False) for p in range(start_page, end_page + 1)
            )
            chunk_md = validate_and_retry_chunk_markdown(
                client=client,
                chunk_md=chunk_md if chunk_md is not None else "",
                chunk_pdf_path=chunk_pdf_path,
                start_page=start_page,
                end_page=end_page,
                static_system_prompt=static_system_prompt,
                stage_cfg=stage_cfg,
                config=config,
                raw_pdf_txt=raw_pdf_txt,
                doc_name=artifacts.doc_name,
                initial_max_tokens_exc=initial_max_tokens_exc,
                has_visual_content=has_visual_content,
            )
        else:
            chunk_md = strip_outer_code_fences(chunk_md or "")

        if not chunk_md or not chunk_md.strip():
            raise GeminiEmptyResponseError(
                stage="parse_text",
                details=(
                    f"Gemini returned empty response for chunk {idx} "
                    f"(pages {start_page}-{end_page}) of '{artifacts.doc_name}'."
                ),
            )

        if use_guard:
            final_err = detect_parse_text_silent_error(
                chunk_md,
                pdf_page_text=raw_pdf_txt,
                has_visual_content=has_visual_content,
            )
            if is_visual_tag_silent_error(final_err):
                logger.error(
                    f"Stage 1 [parse_text]: Unresolved visual tag error on '{artifacts.doc_name}' "
                    f"pages {start_page}-{end_page} ({final_err}); skipping chunk and stage "
                    "artifact cache."
                )
                unresolved_visual_errors.append((start_page, end_page, str(final_err)))
                return chunk_md

        atomic_write_text(chunk_cache_path, chunk_md)
        return chunk_md

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {}
            for idx, (start_page, end_page, chunk_pdf_path) in enumerate(chunks, 1):
                ctx = contextvars.copy_context()
                future = executor.submit(
                    ctx.run, _process_chunk, idx, start_page, end_page, chunk_pdf_path
                )
                future_to_idx[future] = idx - 1
            for future in concurrent.futures.as_completed(future_to_idx):
                i = future_to_idx[future]
                chunk_results[i] = future.result()

    finally:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)

    clean_md, all_placeholders = assemble_parse_text_chunks(
        chunks,
        chunk_results,
        artifacts,
        save_artifacts=not unresolved_visual_errors,
        config=config,
    )
    if raise_on_unresolved_visual_errors and unresolved_visual_errors:
        details = "; ".join(
            f"pages {s}-{e}: {err}" for s, e, err in unresolved_visual_errors
        )
        raise GeminiEmptyResponseError(
            stage="parse_text",
            details=(
                f"Unresolved visual tag error(s) in '{artifacts.doc_name}': {details}"
            ),
        )
    logger.info(
        f"Stage 1 [parse_text]: Finished chunked text parsing. "
        f"Found {len(all_placeholders)} visual placeholders across {len(chunks)} chunk(s).",
    )
    return clean_md, all_placeholders


def build_parse_text_batch_specs(
    client: GeminiClient,
    pdf_path: Path,
    artifacts: ArtifactManager,
    config: Any,
    chunk_pages: int = CHUNK_PAGES,
) -> tuple[list[tuple[int, int, Path]], list[BatchRequestSpec], Path]:
    """Prepare BatchRequestSpec objects for all uncached pages of a document."""
    stage_fp = build_stage_fingerprint("parse_text", config)
    if not artifacts.has_valid_stage_meta("parse_text", stage_fp):
        artifacts.invalidate_from_stage("parse_text")
    stage_cfg = config.gemini.get_stage_config("parse_text")
    temp_dir = artifacts.artifact_dir / "tmp_chunks"
    static_system_prompt = _read_prompt_template()
    chunks = split_pdf_into_chunks(
        pdf_path,
        temp_dir=temp_dir,
        chunk_pages=chunk_pages,
        chunks_dir=artifacts.chunks_dir,
    )
    specs: list[BatchRequestSpec] = []

    try:
        for start_page, end_page, chunk_pdf_path in chunks:
            chunk_cache_path = artifacts.chunks_dir / f"chunk_{start_page}_{end_page}.md"
            if chunk_cache_path.exists() and chunk_cache_path.stat().st_size > 0:
                continue
            page_ctx = format_parse_text_page_context(start_page, end_page)
            uploaded_handles: list[Any] = []
            if _should_use_inline_pdf(config, chunk_pdf_path):
                pdf_part = client.make_pdf_part(chunk_pdf_path)
            else:
                pdf_part = client.upload_file(chunk_pdf_path)
                uploaded_handles.append(pdf_part)
            contents = [pdf_part, page_ctx] if page_ctx else [pdf_part]
            specs.append(
                BatchRequestSpec(
                    key=f"{artifacts.doc_name}__chunk_{start_page}_{end_page}",
                    contents=contents,
                    stage_name="parse_text",
                    model=stage_cfg.model,
                    provider=getattr(stage_cfg, "provider", None),
                    system_instruction=static_system_prompt,
                    max_output_tokens=stage_cfg.max_output_tokens,
                    temperature=stage_cfg.temperature,
                    media_resolution=stage_cfg.media_resolution,
                    thinking_level=stage_cfg.thinking_level,
                    thinking_budget=stage_cfg.thinking_budget,
                    doc_scope=artifacts.doc_name,
                    uploaded_handles=uploaded_handles,
                )
            )
    except BaseException:
        for spec in specs:
            for handle in getattr(spec, "uploaded_handles", []) or []:
                client.delete_file(handle)
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return chunks, specs, temp_dir


def run_parse_text(
    client: GeminiClient,
    file_handle: Any = None,
    artifacts: Optional[ArtifactManager] = None,
    config: Any = None,
    pdf_path: Optional[Path] = None,
    *,
    raise_on_unresolved_visual_errors: bool = False,
) -> tuple[str, list[PlaceholderItem]]:
    """Execute Stage 1: parse full text to Markdown and extract placeholders."""
    if artifacts is None:
        raise ValueError("artifacts must not be None")
    stage_fp = build_stage_fingerprint("parse_text", config)
    if not artifacts.has_valid_stage_meta("parse_text", stage_fp):
        artifacts.invalidate_from_stage("parse_text")

    if artifacts.has_parse_text_artifact():
        logger.info(f"Stage 1 [parse_text]: Reusing cached artifacts for '{artifacts.doc_name}'")
        text_md = artifacts.load_text(artifacts.text_md_path)
        items_raw = artifacts.load_json(artifacts.placeholders_json_path)
        placeholders = [PlaceholderItem.model_validate(p) for p in items_raw]
        return text_md, placeholders

    if pdf_path and pdf_path.exists():
        return run_chunked_parse_text(
            client=client,
            pdf_path=pdf_path,
            artifacts=artifacts,
            config=config,
            chunk_pages=CHUNK_PAGES,
            raise_on_unresolved_visual_errors=raise_on_unresolved_visual_errors,
        )

    # Fallback for mock/handle-only invocations (e.g., tests without PDF files)
    stage_cfg = config.gemini.get_stage_config("parse_text")
    stage_prov = getattr(stage_cfg, "provider", "gemini")
    prov_kw: dict[str, Any] = (
        {"provider": stage_prov}
        if isinstance(stage_prov, str) and stage_prov.strip().lower() not in ("", "gemini")
        else {}
    )
    logger.info(f"Stage 1 [parse_text]: Parsing document '{artifacts.doc_name}' text via Gemini…")
    prompt = _read_prompt_template()

    local_handle = file_handle
    handle_created = False
    try:
        if local_handle is None and pdf_path and pdf_path.exists():
            local_handle = client.upload_file(pdf_path)
            handle_created = True

        contents = [local_handle] if local_handle else []
        raw_md = client.generate_text(
            contents,
            system_instruction=prompt,
            stage_name="parse_text",
            model=stage_cfg.model,
            temperature=stage_cfg.temperature,
            max_output_tokens=stage_cfg.max_output_tokens,
            media_resolution=stage_cfg.media_resolution,
            thinking_level=stage_cfg.thinking_level,
            thinking_budget=stage_cfg.thinking_budget,
            **prov_kw,
        )
    finally:
        if handle_created and local_handle is not None:
            client.delete_file(local_handle)

    raw_md = strip_outer_code_fences(raw_md)
    clean_md, placeholders = parse_placeholders_from_markdown(raw_md, start_page=1)
    if not clean_md or not clean_md.strip():
        raise GeminiEmptyResponseError(
            stage="parse_text",
            details=f"Parsed markdown for document '{artifacts.doc_name}' is empty.",
        )

    artifacts.save_text(artifacts.text_md_path, clean_md)
    artifacts.save_json(
        artifacts.placeholders_json_path,
        [p.model_dump() for p in placeholders],
    )
    artifacts.write_stage_meta("parse_text", stage_fp)
    logger.info(
        f"Stage 1 [parse_text]: Finished. Found {len(placeholders)} visual placeholders.",
    )
    return clean_md, placeholders
