"""Utilities for extracting local document and intra-visual context."""

from __future__ import annotations

import re
from typing import Any, Optional

from ae.ingestion.parsers.gemini.profile_utils import resolve_ingestion_profile

_ANY_VISUAL_RE = re.compile(
    r"<visual\s+id=[\"'](?P<id>[^\"']+)[\"'][^>]*>(?P<body>.*?)</visual>"
    r"|<visual\s+id=[\"'](?P<self_id>[^\"']+)[\"'][^>]*/>",
    re.DOTALL,
)
_COMMENT_RE = re.compile(
    r"<!--\s*(?:page_break|omitted|document_id:[^>]*)\s*-->",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^#{1,6}\s+.+$", re.MULTILINE)
_TR_RE = re.compile(r"<tr\b[^>]*>.*?</tr>", re.DOTALL | re.IGNORECASE)
_PIPE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-+:?\s*\|)+\s*:?-*:?\s*\|?\s*$")


def _collapse_visual_blocks(
    text: str,
    caption_map: Optional[dict[str, str]] = None,
) -> str:
    """Replace <visual> blocks with compact one-line markers and strip HTML page comments."""

    def _repl(match: re.Match) -> str:
        vid = (match.group("id") or match.group("self_id") or "").strip()
        cap = (caption_map or {}).get(vid, "").strip()
        if not cap and match.group("body"):
            for line in match.group("body").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith(("|", "<", ">", "#", "*")):
                    cap = stripped
                    break
        if cap:
            first_line = cap.splitlines()[0].strip()[:140]
            return f"[Visual {vid}: {first_line}]"
        return f"[Visual {vid}]"

    collapsed = _ANY_VISUAL_RE.sub(_repl, text)
    collapsed = _COMMENT_RE.sub("", collapsed)
    return re.sub(r"\n{3,}", "\n\n", collapsed).strip()


def _build_visual_mention_pattern(visual_id: str) -> Optional[re.Pattern[str]]:
    """Build a case-insensitive regex matching human-readable prose mentions of visual_id."""
    clean_id = re.sub(r"_dup\d+$", "", visual_id.strip())
    if not clean_id or clean_id.lower().startswith("unlabeled"):
        return None

    parts = [p for p in re.split(r"[_\s]+", clean_id) if p]
    if not parts:
        return None

    first = parts[0].lower().rstrip(".")
    if first in ("fig", "figure"):
        head = r"(?:Figure|Fig\.?)"
        rest = parts[1:]
    else:
        head = re.escape(parts[0])
        rest = parts[1:]

    if rest:
        tail = r"[\s._-]+".join(re.escape(p) for p in rest)
        if rest[-1].isdigit():
            # Allow attached panel suffixes such as "Figure 3A–E" or "Fig. 3D",
            # while rejecting longer figure numbers like "Figure 30".
            panel_suffix = r"(?:[A-Za-z](?:\s*[–—,-]\s*[A-Za-z0-9]+)*)?"
            pattern = rf"\b{head}[\s._-]*{tail}(?![0-9]){panel_suffix}\b"
        else:
            pattern = rf"\b{head}[\s._-]*{tail}\b"
    else:
        pattern = rf"\b{head}\b"
    return re.compile(pattern, re.IGNORECASE)


_VISUAL_REFERENCE_RE = re.compile(
    r"\b(?:Figure|Fig\.?|Scheme|Chart|Diagram)\s*"
    r"[A-Z]?\d+[A-Za-z]?(?:\s*[–—,-]\s*[A-Za-z0-9]+)?\b",
    re.IGNORECASE,
)


def _references_other_visual(paragraph: str, target_pattern: Optional[re.Pattern[str]]) -> bool:
    """True when a paragraph explicitly cites a visual other than the target one."""
    if not _VISUAL_REFERENCE_RE.search(paragraph):
        return False
    return target_pattern is None or not target_pattern.search(paragraph)


def _trim_before(text: str, max_chars: int) -> tuple[str, bool]:
    """Take up to max_chars from the end of text, snapping to a paragraph or line boundary."""
    if max_chars <= 0:
        return "", bool(text.strip())
    if len(text) <= max_chars:
        return text.strip(), False
    tail = text[-max_chars:]
    para_idx = tail.find("\n\n")
    if 0 <= para_idx < len(tail) // 2:
        return tail[para_idx + 2 :].strip(), True
    line_idx = tail.find("\n")
    if 0 <= line_idx < len(tail) // 3:
        return tail[line_idx + 1 :].strip(), True
    space_idx = tail.find(" ")
    if 0 <= space_idx < 80:
        return tail[space_idx + 1 :].strip(), True
    return tail.strip(), True


def _trim_after(text: str, max_chars: int) -> str:
    """Take up to max_chars from the start of text, snapping to a paragraph or line boundary."""
    if max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text.strip()
    head = text[:max_chars]
    para_idx = head.rfind("\n\n")
    if para_idx > len(head) // 2:
        return head[:para_idx].strip()
    line_idx = head.rfind("\n")
    if line_idx > len(head) // 2:
        return head[:line_idx].strip()
    space_idx = head.rfind(" ")
    if space_idx > len(head) - 80:
        return head[:space_idx].strip()
    return head.strip()


_PAGE_BREAK_SPLIT_RE = re.compile(r"<!--\s*page_break\s*-->")
_COMPOUND_RANGE_RE = re.compile(
    r"\b(\d{1,3}[a-z]?)\s*[–\-—]\s*(\d{1,3}[a-z]?)\b",
    re.IGNORECASE,
)
_COMPOUND_ALPHA_SHORT_RANGE_RE = re.compile(
    r"\b(\d{1,3})([a-z])\s*[–\-—]\s*([a-z])\b",
    re.IGNORECASE,
)
_COMPOUND_TOKEN_RE = re.compile(r"\b(\d{1,3}[a-z]?)\b", re.IGNORECASE)
_CHEM_CALLOUT_HINT_RE = re.compile(
    r"(?:HRMS|ESI-?MS|Anal\.?\s*Calcd|Calcd\.?\s+for|Molecular\s+Formula|"
    r"\bNMR\b|\byield\b|\bm\.?\s*p\.?|methanone|carbonyl|"
    r"phenyl|chloro|fluoro|bromo|methoxy)",
    re.IGNORECASE,
)
_TIER1_CALLOUT_RE = re.compile(
    r"(?:HRMS|ESI-?MS|Anal\.?\s*Calcd|Calcd\.?\s+for|Molecular\s+Formula|"
    r"\bC\d{1,3}H\d{1,3}[A-Za-z0-9]*\b|"
    r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*{1,2})?(?:\d+(?:\.\d+)*\.?\s+)?[^\n]{12,240}?"
    r"(?:yl|one|amide|ate|acid|azole|dine|ene|ol|ane|ine|ide)\s*\([A-Za-z0-9\-]+\))",
    re.IGNORECASE,
)
_MAX_CONTEXT_RANGE_EXPANSION = 60
_MAX_TARGET_COMPOUND_TOKENS = 80


def _extract_target_compound_tokens(
    caption: str,
    description: str = "",
    extra_tokens: Optional[list[str]] = None,
) -> list[str]:
    """Extract compound labels/ranges (e.g., '13-39', '5a-5d') from caption/description/extra."""
    tokens: list[str] = []

    def _add_token(tok: str) -> None:
        clean = str(tok or "").strip()
        if clean and clean not in tokens:
            tokens.append(clean)

    def _expand_from_text(source: str, *, allow_single_digit: bool = False) -> None:
        if not source:
            return
        for m in _COMPOUND_RANGE_RE.finditer(source):
            start_tok, end_tok = m.group(1), m.group(2)
            if start_tok.isdigit() and end_tok.isdigit():
                start_num, end_num = int(start_tok), int(end_tok)
                if (
                    1 <= start_num < end_num
                    and (end_num - start_num) <= _MAX_CONTEXT_RANGE_EXPANSION
                ):
                    for n in range(start_num, end_num + 1):
                        _add_token(str(n))
            else:
                m_s = re.fullmatch(r"(\d{1,3})([a-z])", start_tok, re.IGNORECASE)
                m_e = re.fullmatch(r"(\d{1,3})([a-z])", end_tok, re.IGNORECASE)
                if m_s and m_e and m_s.group(1) == m_e.group(1):
                    c1, c2 = m_s.group(2).lower(), m_e.group(2).lower()
                    if ord(c1) < ord(c2) and (ord(c2) - ord(c1)) <= _MAX_CONTEXT_RANGE_EXPANSION:
                        for code in range(ord(c1), ord(c2) + 1):
                            _add_token(f"{m_s.group(1)}{chr(code)}")
        for m in _COMPOUND_ALPHA_SHORT_RANGE_RE.finditer(source):
            prefix = m.group(1)
            c1, c2 = m.group(2).lower(), m.group(3).lower()
            if ord(c1) < ord(c2) and (ord(c2) - ord(c1)) <= _MAX_CONTEXT_RANGE_EXPANSION:
                for code in range(ord(c1), ord(c2) + 1):
                    _add_token(f"{prefix}{chr(code)}")
        for m in _COMPOUND_TOKEN_RE.finditer(source):
            tok = m.group(1)
            if tok.isdigit() and int(tok) > 300:
                continue
            if not allow_single_digit and len(tok) == 1 and tok.isdigit():
                continue
            _add_token(tok)

    if extra_tokens:
        for raw_tok in extra_tokens:
            _expand_from_text(str(raw_tok or "").strip(), allow_single_digit=True)

    source = f"{caption}\n{description}".strip()
    _expand_from_text(source, allow_single_digit=False)
    return tokens[:_MAX_TARGET_COMPOUND_TOKENS]


def _build_callout_token_pattern(compound_tokens: list[str]) -> Optional[re.Pattern[str]]:
    """Build regex matching target compound tokens (anchoring single-digit IDs)."""
    multi_tokens = [re.escape(t) for t in compound_tokens if not (len(t) == 1 and t.isdigit())]
    single_digits = [re.escape(t) for t in compound_tokens if len(t) == 1 and t.isdigit()]
    parts: list[str] = []
    if multi_tokens:
        joined = "|".join(multi_tokens)
        parts.append(rf"(?:Compound|compd\.?|hybrid)?\s*\b(?:{joined})\b|\((?:{joined})\)")
    if single_digits:
        joined_s = "|".join(single_digits)
        parts.append(rf"(?:Compound|compd\.?|hybrid)\s*\b(?:{joined_s})\b|\((?:{joined_s})\)")
    if not parts:
        return None
    return re.compile("|".join(parts), re.IGNORECASE)


def _build_single_token_pattern(tok: str) -> Optional[re.Pattern[str]]:
    """Build compiled regex matching a single compound label token."""
    clean = str(tok or "").strip()
    if not clean:
        return None
    esc = re.escape(clean)
    if len(clean) == 1 and clean.isdigit():
        return re.compile(
            rf"(?:Compound|compd\.?|hybrid)\s*\b{esc}\b|\({esc}\)",
            re.IGNORECASE,
        )
    return re.compile(
        rf"(?:Compound|compd\.?|hybrid)?\s*\b{esc}\b|\({esc}\)",
        re.IGNORECASE,
    )


def _select_callout_paragraphs(
    paragraphs: list[str],
    compound_tokens: list[str],
    *,
    already_included: str = "",
    max_callout_chars: int = 2000,
    priority_tokens: Optional[list[str]] = None,
    excluded_indices: Optional[set[int]] = None,
) -> list[str]:
    """Select callout paragraphs sorted in 2 tiers with priority & round-robin token fairness."""
    if max_callout_chars <= 0:
        return []

    effective_tokens: list[str] = []
    seen_tok_lower: set[str] = set()
    for raw_tok in list(priority_tokens or []) + list(compound_tokens or []):
        clean_tok = str(raw_tok or "").strip()
        if clean_tok and clean_tok.lower() not in seen_tok_lower:
            seen_tok_lower.add(clean_tok.lower())
            effective_tokens.append(clean_tok)

    tok_pat = _build_callout_token_pattern(effective_tokens)
    if tok_pat is None:
        return []

    per_token_pats: list[tuple[str, re.Pattern[str]]] = []
    for tok in effective_tokens:
        pat = _build_single_token_pattern(tok)
        if pat is not None:
            per_token_pats.append((tok, pat))

    candidates: list[tuple[int, int, str, set[str]]] = []
    consumed_indices: set[int] = set()
    seen_cands: set[str] = set()

    for idx, p_clean in enumerate(paragraphs):
        if excluded_indices and idx in excluded_indices:
            continue
        if idx in consumed_indices:
            continue
        if p_clean in already_included:
            continue

        cand_text: Optional[str] = None
        if (
            p_clean.startswith("#")
            and tok_pat.search(p_clean)
            and idx + 1 < len(paragraphs)
            and not (excluded_indices and (idx + 1) in excluded_indices)
        ):
            next_p = paragraphs[idx + 1]
            if not next_p.startswith("#"):
                combined = f"{p_clean}\n{next_p}"
                if combined not in already_included and _CHEM_CALLOUT_HINT_RE.search(combined):
                    cand_text = combined
                    consumed_indices.add(idx + 1)
        if cand_text is None and tok_pat.search(p_clean) and _CHEM_CALLOUT_HINT_RE.search(p_clean):
            cand_text = p_clean

        if cand_text is None:
            continue

        norm_cand = re.sub(r"\s+", " ", cand_text).strip()
        if norm_cand in seen_cands:
            continue
        seen_cands.add(norm_cand)

        tier = 0 if _TIER1_CALLOUT_RE.search(cand_text) else 1
        matched_tokens = {
            tok.lower() for tok, pat in per_token_pats if pat.search(cand_text)
        }
        candidates.append((tier, idx, cand_text, matched_tokens))

    if not candidates:
        return []

    priority_order: list[str] = []
    seen_lower: set[str] = set()
    for tok in priority_tokens or []:
        t_low = str(tok or "").strip().lower()
        if t_low and t_low not in seen_lower:
            seen_lower.add(t_low)
            priority_order.append(t_low)
    remaining_order: list[str] = []
    for tok in compound_tokens:
        t_low = str(tok or "").strip().lower()
        if t_low and t_low not in seen_lower:
            seen_lower.add(t_low)
            remaining_order.append(t_low)

    picked_indices: set[int] = set()
    ordered_candidates: list[tuple[int, int, str]] = []

    def _pick_round_robin(target_tier: int, token_ring: list[str]) -> None:
        if not token_ring:
            return
        ring = list(token_ring)
        while ring:
            next_ring: list[str] = []
            for tok in ring:
                chosen_i: Optional[int] = None
                for c_i, (c_tier, _, _, c_tokens) in enumerate(candidates):
                    if c_i in picked_indices or c_tier != target_tier:
                        continue
                    if tok in c_tokens:
                        chosen_i = c_i
                        break
                if chosen_i is not None:
                    picked_indices.add(chosen_i)
                    c_tier, c_doc_idx, c_text, _ = candidates[chosen_i]
                    ordered_candidates.append((c_tier, c_doc_idx, c_text))
                    next_ring.append(tok)
            ring = next_ring

    # Tier 0: priority tokens round-robin -> remaining tokens round-robin -> doc order
    _pick_round_robin(0, priority_order)
    _pick_round_robin(0, remaining_order)
    for c_i, (c_tier, c_doc_idx, c_text, _) in enumerate(candidates):
        if c_i not in picked_indices and c_tier == 0:
            picked_indices.add(c_i)
            ordered_candidates.append((c_tier, c_doc_idx, c_text))

    # Tier 1: priority tokens round-robin -> remaining tokens round-robin -> doc order
    _pick_round_robin(1, priority_order)
    _pick_round_robin(1, remaining_order)
    for c_i, (c_tier, c_doc_idx, c_text, _) in enumerate(candidates):
        if c_i not in picked_indices:
            picked_indices.add(c_i)
            ordered_candidates.append((c_tier, c_doc_idx, c_text))

    callout_paras: list[str] = []
    used_callout_chars = 0
    for _, _, cand_text in ordered_candidates:
        trimmed = cand_text
        if not callout_paras:
            if len(trimmed) > max_callout_chars:
                trimmed = _trim_after(trimmed, max_callout_chars)
            if trimmed:
                callout_paras.append(trimmed)
                used_callout_chars += len(trimmed) + 2
            continue
        if used_callout_chars + len(trimmed) > max_callout_chars:
            continue
        callout_paras.append(trimmed)
        used_callout_chars += len(trimmed) + 2
    return callout_paras


def _should_extract_chemistry_callouts(
    *,
    enable_chemistry_callouts: Optional[bool] = None,
    visual_domain_profile: Any = None,
) -> bool:
    if enable_chemistry_callouts is not None:
        return bool(enable_chemistry_callouts)
    if visual_domain_profile is not None:
        resolved = resolve_ingestion_profile(explicit_profile=visual_domain_profile)
        if resolved is not None:
            return bool(resolved.enable_chemistry_callouts)
    return True


def extract_element_callout_context(
    doc_md: str,
    element_label: str,
    *,
    exclude_text: str = "",
    visual_id: Optional[str] = None,
    max_callout_chars: int = 1200,
    enable_chemistry_callouts: Optional[bool] = None,
    visual_domain_profile: Any = None,
    priority_tokens: Optional[list[str]] = None,
) -> str:
    (
        "Extract callout paragraphs focused specifically on a composite element's compound "
        "label/range."
    )
    if not _should_extract_chemistry_callouts(
        enable_chemistry_callouts=enable_chemistry_callouts,
        visual_domain_profile=visual_domain_profile,
    ):
        return ""
    if not doc_md or not doc_md.strip() or not element_label or not element_label.strip():
        return ""
    tokens = _extract_target_compound_tokens("", extra_tokens=[element_label])
    if not tokens:
        return ""
    prose_only = _ANY_VISUAL_RE.sub("", doc_md)
    prose_only = _COMMENT_RE.sub("", prose_only)
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", prose_only) if p.strip()]
    excluded_indices: Optional[set[int]] = None
    if visual_id:
        mention_re = _build_visual_mention_pattern(visual_id)
        excluded_indices = {
            idx
            for idx, p_clean in enumerate(paragraphs)
            if _references_other_visual(p_clean, mention_re)
        }
    callout_paras = _select_callout_paragraphs(
        paragraphs,
        tokens,
        already_included=exclude_text,
        max_callout_chars=max_callout_chars,
        priority_tokens=priority_tokens,
        excluded_indices=excluded_indices,
    )
    if not callout_paras:
        return ""
    return "In-text callouts:\n" + "\n\n".join(callout_paras)


def extract_local_text_context(
    doc_md: str,
    visual_id: str,
    caption_map: Optional[dict[str, str]] = None,
    max_before_chars: int = 1800,
    max_after_chars: int = 900,
    max_ref_chars: int = 1000,
    max_callout_chars: int = 2000,
    description: str = "",
    extra_tokens: Optional[list[str]] = None,
    enable_chemistry_callouts: Optional[bool] = None,
    visual_domain_profile: Any = None,
    priority_tokens: Optional[list[str]] = None,
) -> str:
    """Extract N±1 page-window prose, cross-referenced paragraphs, and in-text callouts.

    Collapses neighboring <visual> blocks so large parsed tables or SMILES registries do
    not crowd out nearby prose, restricts immediate windowing to pages N-1..N+1 around the
    visual, and searches the rest of the document for explicit visual mentions (e.g. 'Table 11')
    and in-text chemical/compound callouts (IUPAC names, HRMS, substituent notes).
    """
    if not doc_md or not doc_md.strip():
        return ""

    esc_id = re.escape(visual_id)
    target_re = re.compile(
        rf"<visual\s+id=[\"']{esc_id}[\"'][^>]*>.*?</visual>"
        rf"|<visual\s+id=[\"']{esc_id}[\"'][^>]*/>",
        re.DOTALL,
    )

    # Split into physical pages to enforce the N±1 window around the target visual
    pages = _PAGE_BREAK_SPLIT_RE.split(doc_md)
    window_doc = doc_md
    target_page_idx: Optional[int] = None
    for idx, page_txt in enumerate(pages):
        if target_re.search(page_txt):
            target_page_idx = idx
            break
    if target_page_idx is not None and len(pages) > 1:
        p_start = max(0, target_page_idx - 1)
        p_end = min(len(pages), target_page_idx + 2)
        window_doc = "\n\n<!-- page_break -->\n\n".join(pages[p_start:p_end])

    match = target_re.search(window_doc)

    sections: list[str] = []
    window_text = ""

    if match:
        before_raw = window_doc[: match.start()]
        after_raw = window_doc[match.end() :]

        before_collapsed = _collapse_visual_blocks(before_raw, caption_map)
        after_collapsed = _collapse_visual_blocks(after_raw, caption_map)

        before_snippet, was_trimmed = _trim_before(before_collapsed, max_before_chars)
        if was_trimmed:
            headings = list(_HEADING_RE.finditer(before_collapsed))
            if headings:
                last_heading = headings[-1].group(0).strip()
                if last_heading not in before_snippet:
                    before_snippet = f"{last_heading}\n\n{before_snippet}"

        after_snippet = _trim_after(after_collapsed, max_after_chars)

        if before_snippet:
            sections.append(f"Preceding text:\n{before_snippet}")
        if after_snippet:
            sections.append(f"Following text:\n{after_snippet}")
        window_text = f"{before_snippet}\n{after_snippet}"

    prose_only = _ANY_VISUAL_RE.sub("", doc_md)
    prose_only = _COMMENT_RE.sub("", prose_only)
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", prose_only) if p.strip()]

    # Find explicit visual cross-references outside the immediate window
    mention_re = _build_visual_mention_pattern(visual_id)
    ref_paras: list[str] = []
    if mention_re is not None and max_ref_chars > 0:
        used_chars = 0
        seen_refs: set[str] = set()
        for p_clean in paragraphs:
            if p_clean.startswith("#"):
                continue
            if p_clean in window_text:
                continue
            if mention_re.search(p_clean):
                norm_ref = re.sub(r"\s+", " ", p_clean).strip()
                if norm_ref in seen_refs:
                    continue
                seen_refs.add(norm_ref)
                if not ref_paras:
                    trimmed_ref = (
                        _trim_after(p_clean, max_ref_chars)
                        if len(p_clean) > max_ref_chars
                        else p_clean
                    )
                    if trimmed_ref:
                        ref_paras.append(trimmed_ref)
                        used_chars += len(trimmed_ref) + 2
                    if len(p_clean) > max_ref_chars:
                        break
                    continue
                if used_chars + len(p_clean) > max_ref_chars:
                    break
                ref_paras.append(p_clean)
                used_chars += len(p_clean) + 2
        if ref_paras:
            sections.append("Cross-referenced paragraphs:\n" + "\n\n".join(ref_paras))

    # Extract in-text callouts for compound IDs only when chemistry callout extraction is active
    if max_callout_chars > 0 and _should_extract_chemistry_callouts(
        enable_chemistry_callouts=enable_chemistry_callouts,
        visual_domain_profile=visual_domain_profile,
    ):
        caption = (caption_map or {}).get(visual_id, "")
        compound_tokens = _extract_target_compound_tokens(
            caption, description, extra_tokens=extra_tokens
        )
        if (compound_tokens or priority_tokens) and (
            extra_tokens or priority_tokens or not visual_id.lower().startswith("unlabeled")
        ):
            already_included = window_text + "\n" + "\n".join(ref_paras)
            excluded_indices = {
                idx
                for idx, p_clean in enumerate(paragraphs)
                if _references_other_visual(p_clean, mention_re)
            }
            callout_paras = _select_callout_paragraphs(
                paragraphs,
                compound_tokens,
                already_included=already_included,
                max_callout_chars=max_callout_chars,
                priority_tokens=priority_tokens,
                excluded_indices=excluded_indices,
            )
            if callout_paras:
                sections.append("In-text callouts:\n" + "\n\n".join(callout_paras))

    return "\n\n".join(sections).strip()


def extract_element_template_context(
    composition_template: str,
    element_id: str,
    max_chars: int = 1500,
) -> str:
    """Extract the relevant table headers/row or scheme context for an element_id."""
    if not composition_template or not composition_template.strip():
        return ""

    elem_pattern = re.compile(
        rf"<(?:element|atom)\s+id=[\"']{re.escape(element_id)}[\"']\s*/>"
    )
    match = elem_pattern.search(composition_template)

    # Case 1: HTML <table>
    if "<table" in composition_template.lower():
        rows = _TR_RE.findall(composition_template)
        if rows:
            header_rows: list[str] = []
            target_row: Optional[str] = None
            seen_data_row = False
            for row in rows:
                is_target = bool(elem_pattern.search(row))
                if is_target and target_row is None:
                    target_row = row.strip()
                has_th = bool(re.search(r"<th\b", row, re.IGNORECASE))
                if has_th and not seen_data_row:
                    header_rows.append(row.strip())
                elif not has_th:
                    seen_data_row = True

            if target_row:
                parts = header_rows + [target_row]
                snippet = "<table>\n" + "\n".join(parts) + "\n</table>"
                return snippet[:max_chars]

    # Case 2: Markdown pipe table
    lines = composition_template.splitlines()
    for idx, line in enumerate(lines):
        if elem_pattern.search(line) and "|" in line:
            # Find contiguous pipe-table header above idx
            sep_idx = None
            for j in range(idx - 1, -1, -1):
                if _PIPE_SEP_RE.match(lines[j]):
                    sep_idx = j
                    break
                if "|" not in lines[j]:
                    break
            if sep_idx is not None:
                header_start = sep_idx
                while header_start > 0 and "|" in lines[header_start - 1]:
                    header_start -= 1
                header_block = lines[header_start : sep_idx + 1]
                return "\n".join(header_block + [line.strip()])[:max_chars]

    # Case 3: Scheme / narrative template
    if len(composition_template) <= max_chars or not match:
        return composition_template.strip()[:max_chars]

    half = max_chars // 2
    start = max(0, match.start() - half)
    end = min(len(composition_template), match.end() + half)
    return composition_template[start:end].strip()
