"""Silent-error detection guards for Gemini ingestion stages (G-Ing-4)."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Optional

_VALID_VISUAL_BLOCK_RE = re.compile(
    r"<visual\s+id=[\"'](?!\.\.?[\"'])[A-Za-z0-9_.-]+[\"'](?:\s*/>|\s*>.*?</visual>)",
    re.DOTALL,
)
_VALID_VISUAL_OPEN_OR_SELF_RE = re.compile(
    r"^<visual\s+id=[\"'](?!\.\.?[\"'])[A-Za-z0-9_.-]+[\"']\s*/?>$"
)
_ANY_VISUAL_PREFIX_RE = re.compile(r"<visual\b", re.IGNORECASE)
_ANY_VISUAL_OPEN_RE = re.compile(r"<visual\b[^>]*>", re.IGNORECASE)
_VISUAL_TOKEN_RE = re.compile(r"<visual\b[^>]*>|</visual\s*>", re.IGNORECASE)
_OMITTED_RE = re.compile(r"^\s*<!--\s*omitted\s*-->\s*$", re.IGNORECASE)
_TABLE_TAG_OPEN_RE = re.compile(r"<table\b", re.IGNORECASE)
_TABLE_TAG_CLOSE_RE = re.compile(r"</table>", re.IGNORECASE)
_TR_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.DOTALL | re.IGNORECASE)


_INVIS_CHARS_RE = re.compile(r"[\u200b-\u200d\ufeff\u00ad]")

_PANEL_RANGE_RE = re.compile(
    r"(?:"
    # Explicit anchor: Figure/Fig./Scheme/Panel(s)/Structure(s)/Complex(es)
    # with an optional number before the range. When a number is present, the
    # panel letter may be attached directly to it ("Figure 3A-E" / "Figure 3.1A-C").
    r"(?i:Figure|Fig\.?|Scheme|Panels?|Structures?|Complexes?)"
    r"(?:"
    r"\s+\d+(?:\.\d+)*(?:\s*[(\[:,]\s*|\s+|(?<=\d))"
    r"|"
    r"(?:\s*[(\[:,]\s*|\s+)"
    r")"
    r"([A-Z])\s*[\u2013\u2014\u2212-]\s*([A-Z])"
    r"|"
    # Unanchored ranges are only accepted with a typographic dash in brackets.
    r"[(\[]\s*([A-Z])\s*[\u2013\u2014\u2212]\s*([A-Z])\s*[)\]]"
    r")"
    r"(?![A-Za-z0-9])"
)

_BOILERPLATE_HEADING_RE = re.compile(
    r"^(?:[■●•▪▫◆◇*]\s*)?(?:#{1,6}\s+)?(?:\d+(?:\.\d+)*\.?\s+)?(?:"
    r"references|bibliography|notes\s+and\s+references|"
    r"acknowledg(?:e)?ments?|author\s+contributions?|"
    r"authors['’]?\s+contributions?|credit\s+authorship\s+contribution\s+statement|"
    r"competing\s+interests?|declaration\s+of\s+competing\s+interests?|"
    r"conflicts?\s+of\s+interest(?:\s+statement)?|funding(?:\s+(?:information|statement|sources?))?|"
    r"data\s+availability(?:\s+statement)?|ethics\s+(?:statement|approval|declarations?)"
    r")\s*[:.]?\s*$",
    re.IGNORECASE,
)
_SUBSTANTIVE_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+)?(?:\d+(?:\.\d+)*\.?\s+)?(?:"
    r"methods|materials\s+and\s+methods|experimental(?:\s+(?:section|procedures?|details?))?|"
    r"appendix(?:\s+[A-Z0-9]+)?|supplementary(?:\s+(?:information|methods|data|material))?|"
    r"results(?:\s+and\s+discussion)?|discussion|conclusions?"
    r")\b[:.]?\s*$",
    re.IGNORECASE,
)
_REF_PREFIX_RE = re.compile(
    r"^(?:\[\d{1,4}\](?:\s|$)|\(\d{1,4}\)(?:\s|$)|\d{1,4}\.(?:\s+[A-Z(\[]|$)|"
    r"\d{1,4}\s+(?:\([a-z]\)\s+)?[A-Z](?:\.|[a-zA-Z'\u2019-]+(?:\s+[A-Z]{1,4}[.,]|,))|"
    r"\([a-z]\)\s+[A-Z])"
)
_DOI_PMID_RE = re.compile(
    r"(?:\bPMID\s*:|\b(?:https?://)?(?:dx\.)?doi\.org/|\bdoi\s*:\s*10\.|"
    r"\[CrossRef\]|\[PubMed\]|\[Google\s+Scholar\])",
    re.IGNORECASE,
)
_JOURNAL_YEAR_RE = re.compile(
    r"(?:"
    r"\b(?:19|20)\d{2}[;,]\s*(?:[A-Za-z]{3,9}(?:\s+\d{1,2})?[;,]\s*)?\d+"
    r"(?:\s*\([^)]+\))?[,:]\s*[A-Za-z]?\d+(?:\s*[-–—−e]\s*[A-Za-z]?\d+)?\b"
    r"|\b\d+\s*\((?:19|20)\d{2}\)\s*[A-Za-z]?\d+(?:\s*[-–—−e]\s*[A-Za-z]?\d+)?\b"
    r"|\b\d{1,4}\s*[,:]\s*[A-Za-z]?\d{1,6}\s*[-–—−]\s*[A-Za-z]?\d{1,6}"
    r"[^.\n]{0,16}\((?:19|20)\d{2}\)"
    r"|\b\d{1,4}(?:\s*\([^)]+\))?\s*:\s*[A-Za-z]?\d{1,6}\s*[-–—−]\s*[A-Za-z]?\d{1,6}\b"
    r"|[A-Z][a-zA-Z.&-]+\.,?\s+(?:19|20)\d{2}[;,]\s*\d+(?:\([^)]*\))?(?:,|$)"
    r")"
)
_AUTHOR_LIST_RE = re.compile(
    r"(?:"
    r"\b[A-Z]\.(?:\s*[A-Z]\.)?.*,\s*[A-Z]\."
    r"|(?:^|,\s*)[A-Z][a-zA-Z'\u2019-]+\s+[A-Z]{1,3}"
    r"(?:,\s*[A-Z][a-zA-Z'\u2019-]+\s+[A-Z]{1,3}|\s*\((?:19|20)\d{2}\))"
    r")"
)
_PAGE_META_RE = re.compile(
    r"^(?:received|revised|accepted|published|available\s+online|"
    r"page\s+\d+\s+of\s+\d+|\d+\s+of\s+\d+|©)\b",
    re.IGNORECASE,
)


def _is_bib_line(ln: str) -> bool:
    return bool(
        _REF_PREFIX_RE.match(ln)
        or _DOI_PMID_RE.search(ln)
        or _JOURNAL_YEAR_RE.search(ln)
        or _AUTHOR_LIST_RE.search(ln)
        or ln.count(";") >= 2
        or _PAGE_META_RE.match(ln)
    )


def _is_short_top_header(idx: int, ln: str) -> bool:
    if idx >= 2:
        return False
    return (
        ln.isdigit()
        or bool(_PAGE_META_RE.match(ln))
        or (len(ln) <= 90 and len(ln.split()) <= 10 and not ln.endswith("."))
    )


def _is_likely_reference_or_boilerplate_page(raw_pdf_text: str) -> bool:
    cleaned = _INVIS_CHARS_RE.sub("", raw_pdf_text)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return False

    # Never skip a page containing a substantive section heading.
    if any(_SUBSTANTIVE_HEADING_RE.match(ln) for ln in lines):
        return False

    # Rule 1: Page starts with a boilerplate heading (allowing up to 2 short running-header lines).
    bp_indices = [idx for idx, ln in enumerate(lines) if _BOILERPLATE_HEADING_RE.match(ln)]
    if bp_indices:
        first_bp = bp_indices[0]
        if all(_is_short_top_header(i, ln) for i, ln in enumerate(lines[:first_bp])):
            return True
        # Otherwise, check whether everything BEFORE the trailing boilerplate heading is
        # itself a pure reference list (e.g., References followed by Acknowledgements).
        # If lines[:first_bp] is narrative prose/methods, it will have no citation density
        # and cleanly return False below.
        body_lines = lines[:first_bp]
    else:
        body_lines = lines

    if not body_lines:
        return False

    # Ignore top-line running journal banners (e.g. "Antibiotics 2021, 10, 1002") when
    # counting bibliographic signals so a content page with a journal banner isn't misread.
    start_idx = 0
    while (
        start_idx < 2
        and start_idx < len(body_lines) - 1
        and not _REF_PREFIX_RE.match(body_lines[start_idx])
        and _is_short_top_header(start_idx, body_lines[start_idx])
    ):
        start_idx += 1
    content_lines = body_lines[start_idx:]
    if not content_lines:
        return False

    ref_starts = sum(1 for ln in content_lines if _REF_PREFIX_RE.match(ln))
    doi_hits = sum(1 for ln in content_lines if _DOI_PMID_RE.search(ln))
    jy_hits = sum(1 for ln in content_lines if _JOURNAL_YEAR_RE.search(ln))
    auth_hits = sum(
        1 for ln in content_lines if _AUTHOR_LIST_RE.search(ln) or ln.count(";") >= 2
    )

    # Leading non-bibliographic text before the first citation must be at most a wrapped
    # tail of the previous page's last reference (<= 4 lines and <= 45 words).
    first_bib_idx = next((i for i, ln in enumerate(content_lines) if _is_bib_line(ln)), None)
    if first_bib_idx is None:
        return False
    pre_lines = content_lines[:first_bib_idx]
    if len(pre_lines) > 4 or sum(len(ln.split()) for ln in pre_lines) > 45:
        return False

    # Continuity invariant: no long contiguous prose block (> 80 words) without a bib signal.
    max_gap_words = 0
    cur_gap_words = 0
    for ln in content_lines:
        if _is_bib_line(ln):
            cur_gap_words = 0
        else:
            cur_gap_words += len(ln.split())
            if cur_gap_words > max_gap_words:
                max_gap_words = cur_gap_words
    if max_gap_words > 80:
        return False

    # Rule 2a: Standard multi-entry numbered bibliography page.
    if ref_starts >= 3 and (jy_hits + doi_hits) >= 1 and (jy_hits + doi_hits + auth_hits) >= 3:
        return True
    # Rule 2b: Short trailing bibliography page (e.g., final 2 references + dates).
    if (
        ref_starts >= 2
        and (jy_hits + doi_hits) >= 1
        and len(content_lines) <= 20
        and max_gap_words <= 45
    ):
        return True
    # Rule 2c: Unnumbered author-year bibliography page.
    if (
        (jy_hits + doi_hits) >= 5
        and auth_hits >= 4
        and (jy_hits + doi_hits + auth_hits) / len(content_lines) >= 0.20
    ):
        return True
    return False


def detect_parse_text_silent_error(
    chunk_md: str,
    *,
    pdf_page_text: str = "",
    has_visual_content: bool = False,
) -> Optional[str]:
    """Detect silent transcription failures in a Stage 1 chunk response.

    Returns a short diagnostic reason string if a silent failure is detected, else None.
    """
    if not chunk_md or not chunk_md.strip():
        return "empty_chunk_response"

    stripped = chunk_md.strip()
    raw_pdf_text = (pdf_page_text or "").strip()

    # 1. Model output <!-- omitted --> or near-empty text without a valid visual placeholder
    has_valid_visual = bool(_VALID_VISUAL_BLOCK_RE.search(stripped))
    if _OMITTED_RE.match(stripped) or (len(stripped) < 30 and not has_valid_visual):
        is_bp = _is_likely_reference_or_boilerplate_page(raw_pdf_text)
        if (len(raw_pdf_text) >= 150 and not is_bp) or (has_visual_content and not is_bp):
            return (
                f"silent_omission: PDF page has {len(raw_pdf_text)} chars of extractable text "
                f"but transcription returned {len(stripped)} chars"
            )

    # 2. Malformed, nested, or unbalanced <visual ...> tags
    prefix_matches = _ANY_VISUAL_PREFIX_RE.findall(stripped)
    open_tags = _ANY_VISUAL_OPEN_RE.findall(stripped)
    if len(prefix_matches) != len(open_tags):
        return "malformed_visual_tag: unclosed '<visual' angle bracket"

    visual_stack: list[str] = []
    for token_match in _VISUAL_TOKEN_RE.finditer(stripped):
        token = token_match.group(0)
        if token.lower().startswith("</visual"):
            if not visual_stack:
                return f"stray_visual_close_tag: unmatched {token!r}"
            visual_stack.pop()
            continue

        if not _VALID_VISUAL_OPEN_OR_SELF_RE.match(token):
            return f"malformed_visual_tag: {token[:60]!r}"
        if visual_stack:
            return "malformed_visual_tag: nested <visual> tag"
        if not token.rstrip().endswith("/>"):
            visual_stack.append(token)

    if visual_stack:
        return f"unclosed_visual_tag: {len(visual_stack)} unclosed <visual> tag(s)"

    # 3. Soft completeness check for dense text pages truncated silently
    prose_outside = _VALID_VISUAL_BLOCK_RE.sub("", stripped).strip()
    if len(raw_pdf_text) >= 500 and not _is_likely_reference_or_boilerplate_page(raw_pdf_text):
        if not has_valid_visual:
            if (len(prose_outside) / len(raw_pdf_text)) < 0.15:
                return (
                    f"silent_omission: PDF page has {len(raw_pdf_text)} chars of extractable text "
                    f"but transcription returned only {len(stripped)} chars "
                    f"({len(stripped) / len(raw_pdf_text):.1%})"
                )
        else:
            prose_hint_chars = sum(
                len(ln)
                for ln in raw_pdf_text.splitlines()
                if len(re.findall(r"[A-Za-z]{2,}", ln)) >= 6
            )
            if (
                "\n" not in raw_pdf_text
                and len(re.findall(r"[A-Za-z]{2,}", raw_pdf_text)) >= 12
                and re.search(r"[.!?]\s+[A-Z]", raw_pdf_text)
            ):
                prose_hint_chars = max(prose_hint_chars, len(raw_pdf_text))
            if (
                len(raw_pdf_text) >= 600
                and prose_hint_chars >= 400
                and (len(prose_outside) / len(raw_pdf_text)) < 0.05
            ):
                return (
                    f"silent_omission: PDF page has {len(raw_pdf_text)} chars of extractable text "
                    f"({prose_hint_chars} prose-like chars) but prose outside <visual> is only "
                    f"{len(prose_outside)} chars ({len(prose_outside) / len(raw_pdf_text):.1%})"
                )

    # 4. Severe line repetition / decoding collapse
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip() and len(ln.strip()) >= 8]
    if len(lines) >= 8:
        top_line, top_count = Counter(lines).most_common(1)[0]
        if top_count / len(lines) >= 0.60 and top_count >= 5:
            return (
                f"repetition_collapse: line {top_line[:40]!r} repeated {top_count}/{len(lines)} "
                "times"
            )

    return None


def _norm_id(vis_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", vis_id.lower())


def detect_manifest_silent_error(
    raw_manifest: Any,
    reconciled_manifest: Any,
    expected_placeholders: list[Any],
) -> Optional[str]:
    """Detect silent failures in a Stage 2 visual manifest response."""
    if not expected_placeholders:
        return None

    expected_ids = {p.id for p in expected_placeholders}
    norm_map: dict[str, list[str]] = {}
    for eid in expected_ids:
        norm_map.setdefault(_norm_id(eid), []).append(eid)

    def _resolve_id(raw_id: str) -> Optional[str]:
        if raw_id in expected_ids:
            return raw_id
        cands = norm_map.get(_norm_id(raw_id), [])
        return cands[0] if len(cands) == 1 else None

    raw_visuals = getattr(raw_manifest, "visuals", []) or []
    raw_discarded = getattr(raw_manifest, "discarded_ids", []) or []
    reconciled_visuals = getattr(reconciled_manifest, "visuals", []) or []

    if not raw_visuals and not raw_discarded:
        return f"empty_manifest: 0/{len(expected_ids)} placeholders classified"

    reconciled_vis_ids = {v.id for v in reconciled_visuals}
    reconciled_merged_ids = {
        m
        for v in reconciled_visuals
        for m in (getattr(v, "merged_from", None) or [])
    }
    raw_discarded_matched = {
        resolved
        for d in raw_discarded
        if (resolved := _resolve_id(d)) is not None
    }
    accounted_ids = reconciled_vis_ids | reconciled_merged_ids | raw_discarded_matched
    unaccounted_count = len(expected_ids - accounted_ids)
    rejected_raw_count = sum(1 for v in raw_visuals if _resolve_id(v.id) is None)

    if not reconciled_visuals:
        if not expected_ids.issubset(raw_discarded_matched):
            return f"empty_reconciled_visuals: 0/{len(expected_ids)} placeholders manifested"

    if unaccounted_count >= 1:
        return (
            f"high_unexpected_drop: {unaccounted_count}/{len(expected_ids)} placeholders "
            "unaccounted"
        )

    if rejected_raw_count > 0 and (rejected_raw_count / max(1, len(raw_visuals))) >= 0.5:
        return (
            f"high_unmatched_ids: {rejected_raw_count}/{len(raw_visuals)} returned visual IDs "
            "unmatched"
        )

    return None


def _has_truncated_smiles(smiles: str) -> bool:
    if not smiles:
        return False
    if "???" in smiles:
        return True
    paren_depth = 0
    bracket_depth = 0
    for ch in smiles:
        if ch == "[":
            bracket_depth += 1
        elif ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
        elif ch == "(":
            paren_depth += 1
        elif ch == ")":
            paren_depth = max(0, paren_depth - 1)
    return paren_depth > 0 or bracket_depth > 0


def _panel_range_labels(caption: Optional[str], description: Optional[str]) -> set[str]:
    labels: set[str] = set()
    for text in (caption or "", description or ""):
        for match in _PANEL_RANGE_RE.finditer(text):
            is_anchored = match.group(1) is not None
            start = ord(match.group(1) or match.group(3))
            end = ord(match.group(2) or match.group(4))
            # Panel ranges start at A; this filters chemical bond notation such as
            # "(C-N)" / "(M-O)" and labels like "Complex M-O".
            if start != ord("A"):
                continue
            if end <= start:
                continue
            size = end - start + 1
            # Unanchored bracketed ranges are capped to avoid base pairs such as
            # "(A-T)" / "(A-U)" while keeping anchored ranges like "Figure 1 (A-L)".
            max_size = 26 if is_anchored else 10
            if 3 <= size <= max_size:
                labels.update(chr(code) for code in range(start, end + 1))
    return labels


def _molecular_entity_panel(label: Any) -> Optional[str]:
    match = re.match(
        r"^\s*\(?\s*(?:(?i:complex|panel|figure|fig\.?)\s+)?"
        r"(?:(\d+)([A-Za-z])|([A-Za-z]))"
        r"\s*\)?(?![A-Za-z0-9])",
        str(label or ""),
    )
    if not match:
        return None
    return (match.group(2) or match.group(3)).upper()


def detect_visual_parse_silent_error(
    result: Any,
    visual_type: str,
    *,
    caption: Optional[str] = None,
    description: Optional[str] = None,
    panel_label: Optional[str] = None,
) -> Optional[str]:
    """Detect silent parsing failures in a Stage 4 visual parse response.

    Returns a short diagnostic reason string if a silent failure is detected, else None.
    """
    if result is None:
        return "null_parse_result"

    status = getattr(result, "status", "success")
    if status in (
        "failed",
        "no_extractable_table",
        "no_extractable_chart",
        "no_extractable_structure",
    ):
        return None

    effective_type = visual_type
    if visual_type in ("microscopy", "mixed"):
        if (
            hasattr(result, "entities")
            and not hasattr(result, "table_body")
            and not hasattr(result, "data_table")
        ):
            effective_type = "molecular_structure"
        elif hasattr(result, "table_body") or hasattr(result, "table_format"):
            effective_type = "table"
        else:
            effective_type = "chart"

    if effective_type == "table":
        content = (getattr(result, "content", "") or "").strip()
        if not content:
            return "empty_table_content"
        if _TABLE_TAG_OPEN_RE.search(content) and not _TABLE_TAG_CLOSE_RE.search(content):
            return "truncated_html_table"

        # Check degenerate row repetition
        if "<tr" in content.lower():
            rows = [re.sub(r"\s+", " ", r.strip()) for r in _TR_RE.findall(content)]
        else:
            rows = [
                ln.strip()
                for ln in content.splitlines()
                if "|" in ln and not re.match(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*$", ln)
            ]
        if len(rows) >= 6:
            top_row, top_count = Counter(rows).most_common(1)[0]
            if top_count / len(rows) >= 0.75 and top_count >= 5:
                return (
                    f"table_row_collapse: row repeated {top_count}/{len(rows)} times ("
                    f"{top_row[:40]!r})"
                )

    elif effective_type == "chart":
        content = (getattr(result, "content", "") or "").strip()
        if not content:
            return "empty_chart_content"

    elif effective_type == "molecular_structure":
        entities = getattr(result, "entities", None)
        if not entities:
            return "empty_molecular_entities"
        for ent in entities:
            smiles = str(getattr(ent, "smiles", "") or "").strip()
            if _has_truncated_smiles(smiles):
                return "truncated_molecular_smiles"
        if not (panel_label and str(panel_label).strip()):
            panel_labels = _panel_range_labels(caption, description)
            if panel_labels and len(entities) < len(panel_labels):
                present = {
                    panel
                    for ent in entities
                    if (panel := _molecular_entity_panel(getattr(ent, "label", None)))
                    in panel_labels
                }
                if panel_labels - present:
                    return "incomplete_molecular_panels"

    return None
