# src/ae/reverse_engineering/steps/generalization.py
"""Unified Rule Synthesis, Batch HITL Triage, and Prompt Harmonization step."""

import copy
import hashlib
import inspect
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional, Sequence

import dspy
import pandas as pd
import yaml

from ae.core.utils import (
    atomic_write_json,
    atomic_write_text,
    atomic_write_text_with_sidecar,
    normalize_document_key,
)
from ae.semantic_optimization.context import RunContext
from ae.semantic_optimization.hitl import (
    _get_id_column,
    classify_conflict_priority,
    sort_conflicts_by_priority,
)
from ae.semantic_optimization.models import (
    ColumnInstructions,
    ConsolidatedColumnsOutput,
    ConsolidatedRowsOutput,
    GeneralizedColumnsOutput,
    GeneralizedRowsOutput,
    PromptContradictionAuditOutput,
    REConflict,
    ResidualDocReport,
    RuleAttribution,
)
from ae.semantic_optimization.signatures import (
    ColumnGeneralization,
    PromptContradictionAudit,
    PromptHarmonization,
    RowGeneralization,
)
from ae.semantic_optimization.steps.consolidation import _invalidate_doc_artifacts
from ae.semantic_optimization.steps.positive_analysis import filter_equivalent_conflicts

logger = logging.getLogger(__name__)


_SECTION_SPLIT_RE = re.compile(r"(?m)^[ \t]*---[ \t]*\r?$")


def _clean_header(text: str) -> str:
    first_line = text.splitlines()[0].strip() if text.splitlines() else ""
    return re.sub(r"^[#*\s]+|[:*\s]+$", "", first_line).upper()


def _canonicalize_section_key(
    raw_header: str,
    known_upper_fields: Optional[set[str]] = None,
) -> str:
    """Canonicalize a section header (or full section text) to its standard key."""
    header = _clean_header(raw_header)
    if not header:
        return ""
    if "EXPERT RULINGS" in header:
        return "EXPERT RULINGS"
    if "RECORD SELECTION" in header or "EXPERIMENT SELECTION" in header:
        return "RECORD SELECTION"
    if "REASONING STYLE" in header:
        return "REASONING STYLE"
    if "GENERAL EXTRACTION GUIDELINES" in header:
        return "GENERAL EXTRACTION GUIDELINES"
    if known_upper_fields and header in known_upper_fields:
        return header
    return header


def _ensure_section_header(
    key: str,
    text: str,
    orig_section: Optional[str] = None,
) -> str:
    """Ensure harmonized section patches retain their uppercase section header line."""
    stripped = text.strip()
    if not stripped or key == "PREAMBLE":
        return stripped
    first_header = _clean_header(stripped)
    if first_header == key:
        return stripped
    if key == "RECORD SELECTION" and (
        "RECORD SELECTION" in first_header or "EXPERIMENT SELECTION" in first_header
    ):
        return stripped
    if key in (
        "EXPERT RULINGS",
        "REASONING STYLE",
        "GENERAL EXTRACTION GUIDELINES",
    ) and key in first_header:
        return stripped
    header_line = key
    if orig_section:
        orig_lines = orig_section.splitlines()
        orig_first = orig_lines[0].strip() if orig_lines else ""
        if orig_first and _clean_header(orig_first) == key:
            header_line = orig_first
    return f"{header_line}\n\n{stripped}"


def _strip_cjk_noise(text: str) -> str:
    (
        "Remove accidental CJK/Han characters injected by multilingual reasoning models while "
        "preserving line structure."
    )
    cleaned_lines = []
    for line in text.splitlines():
        no_cjk = re.sub(r"[\u4e00-\u9fff]+", "", line)
        no_cjk = re.sub(r" {2,}", " ", no_cjk).rstrip()
        cleaned_lines.append(no_cjk)
    trailing_nl = "\n" if text.endswith("\n") else ""
    return "\n".join(cleaned_lines) + trailing_nl


_EXAMPLE_PAREN_RE = re.compile(r"\((?=\s*(?:e\.g\.|for example|such as|i\.e\.))", re.IGNORECASE)
_ROW_REF_RE = re.compile(r"\b(?:gap_)?row_\d+\b", re.IGNORECASE)
_INSTANCE_PATCH_RE = re.compile(
    r"(?:\bfor\s+(?:compound|entry|sample|record)\s+[A-Za-z0-9_-]{1,12}\b"
    r"|\bin\s+(?:this\s+(?:article|paper|study)|document|paper)\s+[A-Za-z0-9._-]{4,}\b"
    r"|\boverride\s+(?:only\s+)?for\s+(?:compound|row)\b)",
    re.IGNORECASE,
)
_QUOTED_LITERAL_RE = re.compile(r"['\"]([^'\"]{2,80})['\"]")
_BENIGN_SCALING_NUMBERS = frozenset({"1000", "1000000", "0.05"})
_BENIGN_QUOTED_TOKENS = frozenset(
    {
        "nan",
        "mic",
        "pmic",
        "none",
        "=",
        ">",
        "<",
        "≥",
        "≤",
        "<=",
        ">=",
        "==",
        "!=",
        "~=",
        "<td>",
        "</td>",
        "<th>",
        "</th>",
        "<b>",
        "</b>",
        "<i>",
        "</i>",
        "<em>",
        "</em>",
        "µg/ml",
        "ug/ml",
        "mg/l",
        "mg/ml",
        "ng/ml",
        "pg/ml",
        "mmol/l",
        "µmol/l",
        "umol/l",
        "mm",
        "µm",
        "um",
        "nm",
        "pm",
        "iu/ml",
        "cfu/ml",
        "±",
        "ic50",
        "ec50",
        "cc50",
        "gi50",
        "lc50",
        "ld50",
        "ki",
        "kd",
        "mic50",
        "mic90",
        "mbc",
        "mfc",
        "zoi",
        "auc",
        "nd",
        "na",
        "n/a",
        "null",
        "true",
        "false",
        "not detected",
        "not tested",
        "inactive",
        "n.d.",
        "resistant",
        "sensitive",
    }
)
_OPERATOR_LITERAL_RE = re.compile(r"^[<>≤≥=~!±/%]+$")
_UNIT_LITERAL_RE = re.compile(
    r"^(?:[µuμnmkp]?(?:g|l|m|mol)|iu|cfu|ppm|ppb|hz|khz|mhz)(?:/[µuμnmk]?[gl]|/h|/min)?$",
    re.IGNORECASE,
)
_ASSAY_LITERAL_RE = re.compile(
    r"^(?:ic|ec|cc|gi|lc|ld|mic|mbc|mfc|ed|td)\d{1,3}$",
    re.IGNORECASE,
)


def _is_benign_quoted_literal(token: str) -> bool:
    """Return True if a quoted token is a generic operator, unit, or standard assay symbol."""
    cleaned = token.strip()
    low = cleaned.lower()
    if low in _BENIGN_QUOTED_TOKENS:
        return True
    if _OPERATOR_LITERAL_RE.fullmatch(cleaned):
        return True
    if _UNIT_LITERAL_RE.fullmatch(cleaned):
        return True
    if _ASSAY_LITERAL_RE.fullmatch(cleaned):
        return True
    return False


def _normalize_rule_text(text: str) -> str:
    """Normalize an instruction string for resilient attribution lookup."""
    s = (text or "").strip().lower()
    s = re.sub(r"^(?:[-*•]+|\d+[.)])\s*", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.rstrip(".;:, ")


def _rule_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_]+", _normalize_rule_text(text)))


def _match_rule_attribution(
    inst: str,
    attr_by_text: dict[str, RuleAttribution],
    attr_by_norm: dict[str, RuleAttribution],
    attr_tokens_list: list[tuple[set[str], RuleAttribution]],
) -> Optional[RuleAttribution]:
    (
        "Match an instruction to its RuleAttribution using exact, normalized, then token-Jaccard "
        "fallback."
    )
    exact = attr_by_text.get(inst.strip().lower())
    if exact is not None:
        return exact

    norm_inst = _normalize_rule_text(inst)
    norm_match = attr_by_norm.get(norm_inst)
    if norm_match is not None:
        return norm_match

    inst_tokens = _rule_tokens(inst)
    if not inst_tokens:
        return None

    best_score = 0.0
    best_attr: Optional[RuleAttribution] = None
    min_overlap = 2 if len(inst_tokens) >= 2 else 1
    for cand_tokens, cand_attr in attr_tokens_list:
        if not cand_tokens:
            continue
        overlap = len(inst_tokens & cand_tokens)
        if overlap < min_overlap:
            continue
        union = len(inst_tokens | cand_tokens)
        jaccard = overlap / union if union else 0.0
        if jaccard >= 0.70 and (
            jaccard > best_score
            or (jaccard == best_score and cand_attr.rule_kind == "CASE_PATCH")
        ):
            best_score = jaccard
            best_attr = cand_attr
    return best_attr


def _strip_parenthetical_examples(text: str) -> str:
    """Remove parenthetical example blocks (e.g., ...) while handling nested parentheses."""
    if not text:
        return ""
    out: list[str] = []
    pos = 0
    n = len(text)
    for m in _EXAMPLE_PAREN_RE.finditer(text):
        start = m.start()
        if start < pos:
            continue
        depth = 0
        end = -1
        for i in range(start, n):
            ch = text[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        if end != -1:
            out.append(text[pos:start])
            pos = end
    out.append(text[pos:])
    return "".join(out)


def _is_case_patch_instruction(
    inst: str,
    attr: Optional[RuleAttribution],
    known_doc_ids: set[str],
    active_doc_count: int,
) -> tuple[bool, str]:
    """Return (is_case_patch, reason) if an instruction is a single-document/instance patch."""
    clean = (inst or "").strip()
    if not clean:
        return True, "empty_rule"

    if attr is not None and attr.rule_kind == "CASE_PATCH":
        return True, "attributed_as_CASE_PATCH"

    lower_clean = clean.lower()
    for d_id in known_doc_ids:
        d_norm = d_id.strip().lower()
        if len(d_norm) >= 4 and re.search(
            rf"(?<![a-z0-9]){re.escape(d_norm)}(?![a-z0-9])", lower_clean
        ):
            return True, f"mentions_document_id:{d_norm}"

    if _ROW_REF_RE.search(clean):
        return True, "mentions_row_id"

    stripped = _strip_parenthetical_examples(clean)
    if _INSTANCE_PATCH_RE.search(stripped):
        return True, "instance_specific_patch_phrase"

    has_single_doc_support = (
        attr is not None
        and len({normalize_document_key(d) for d in attr.supporting_doc_ids if d}) == 1
    )
    if active_doc_count >= 3 and attr is None:
        logger.warning(
            f"Rule attribution missing (attr is None) at active_doc_count={active_doc_count}; "
            f"relying on explicit markers instead of auto-banning: {clean}"
        )

    if active_doc_count >= 3 and has_single_doc_support:
        quoted = [
            q.strip()
            for q in _QUOTED_LITERAL_RE.findall(stripped)
            if not _is_benign_quoted_literal(q)
        ]
        specific_nums = [
            num
            for num in re.findall(r"\b\d+\.\d{2,}\b|\b\d{4,}\b", stripped)
            if num not in _BENIGN_SCALING_NUMBERS
        ]
        if quoted or specific_nums:
            return True, "single_doc_support_with_hardcoded_literal"

    return False, ""


def filter_case_patch_instructions(
    instructions: list[str],
    rule_attributions: list[RuleAttribution],
    known_doc_ids: set[str],
    active_doc_count: int,
    scope: str,
) -> tuple[list[str], list[dict[str, str]]]:
    """Filter single-article CASE_PATCH literals out of generalized rule lists."""
    attr_by_text: dict[str, RuleAttribution] = {}
    attr_by_norm: dict[str, RuleAttribution] = {}
    attr_tokens_list: list[tuple[set[str], RuleAttribution]] = []
    for a in rule_attributions:
        if not a.rule_text:
            continue
        raw_k = a.rule_text.strip().lower()
        norm_k = _normalize_rule_text(a.rule_text)
        attr_by_text.setdefault(raw_k, a)
        if norm_k:
            attr_by_norm.setdefault(norm_k, a)
        toks = _rule_tokens(a.rule_text)
        if toks:
            attr_tokens_list.append((toks, a))

    kept: list[str] = []
    blocked: list[dict[str, str]] = []
    for inst in instructions:
        attr = _match_rule_attribution(inst, attr_by_text, attr_by_norm, attr_tokens_list)
        is_patch, reason = _is_case_patch_instruction(
            inst, attr, known_doc_ids, active_doc_count
        )
        if is_patch:
            blocked.append(
                {
                    "scope": scope,
                    "rule_text": inst,
                    "reason": reason,
                    "supporting_doc_ids": ", ".join(attr.supporting_doc_ids) if attr else "",
                }
            )
            logger.warning(f"Filtered CASE_PATCH rule from {scope} ({reason}): {inst}")
        else:
            kept.append(inst)
    return kept, blocked


def _sanitize_row_output_case_patches(
    row_data: GeneralizedRowsOutput,
    known_doc_ids: set[str],
    active_doc_count: int,
) -> tuple[GeneralizedRowsOutput, list[dict[str, str]]]:
    blocked_all: list[dict[str, str]] = []
    kept_inc, b_inc = filter_case_patch_instructions(
        list(row_data.Instructions.Row_Inclusion_Instructions),
        row_data.Rule_Attributions,
        known_doc_ids,
        active_doc_count,
        "rows:inclusion",
    )
    kept_exc, b_exc = filter_case_patch_instructions(
        list(row_data.Instructions.Row_Exclusion_Instructions),
        row_data.Rule_Attributions,
        known_doc_ids,
        active_doc_count,
        "rows:exclusion",
    )
    blocked_all.extend(b_inc)
    blocked_all.extend(b_exc)
    if blocked_all:
        row_data.Instructions.Row_Inclusion_Instructions = kept_inc
        row_data.Instructions.Row_Exclusion_Instructions = kept_exc
    return row_data, blocked_all


def _sanitize_col_output_case_patches(
    field_name: str,
    col_data: GeneralizedColumnsOutput,
    known_doc_ids: set[str],
    active_doc_count: int,
) -> tuple[GeneralizedColumnsOutput, list[dict[str, str]]]:
    blocked_all: list[dict[str, str]] = []
    kept_inc, b_inc = filter_case_patch_instructions(
        list(col_data.Instructions.Column_Inclusion_Instructions),
        col_data.Rule_Attributions,
        known_doc_ids,
        active_doc_count,
        f"column:{field_name}:inclusion",
    )
    kept_exc, b_exc = filter_case_patch_instructions(
        list(col_data.Instructions.Column_Exclusion_Instructions),
        col_data.Rule_Attributions,
        known_doc_ids,
        active_doc_count,
        f"column:{field_name}:exclusion",
    )
    kept_trn, b_trn = filter_case_patch_instructions(
        list(col_data.Instructions.Transformation_Instructions),
        col_data.Rule_Attributions,
        known_doc_ids,
        active_doc_count,
        f"column:{field_name}:transformation",
    )
    blocked_all.extend(b_inc)
    blocked_all.extend(b_exc)
    blocked_all.extend(b_trn)
    if blocked_all:
        col_data.Instructions.Column_Inclusion_Instructions = kept_inc
        col_data.Instructions.Column_Exclusion_Instructions = kept_exc
        col_data.Instructions.Transformation_Instructions = kept_trn
    return col_data, blocked_all


def parse_prompt_sections(
    prompt_text: str,
    known_upper_fields: Optional[set[str]] = None,
    known_section_keys: Optional[set[str]] = None,
) -> list[tuple[str, str]]:
    (
        "Split a sectioned extraction prompt on `---` lines into ordered (header_key,"
        " section_text) pairs."
    )
    raw_sections = [s.strip() for s in _SECTION_SPLIT_RE.split(prompt_text or "") if s.strip()]
    parsed: list[tuple[str, str]] = []
    upper_set = {f.upper() for f in known_upper_fields} if known_upper_fields else set()
    known_non_preamble = (
        {k.upper() for k in known_section_keys if k and k.upper() != "PREAMBLE"}
        if known_section_keys
        else set()
    )
    for idx, sec in enumerate(raw_sections):
        header = _clean_header(sec)
        canon = _canonicalize_section_key(sec, known_upper_fields=upper_set)
        if (
            canon
            in (
                "EXPERT RULINGS",
                "RECORD SELECTION",
                "REASONING STYLE",
                "GENERAL EXTRACTION GUIDELINES",
            )
            or header in upper_set
            or (known_non_preamble and canon in known_non_preamble)
        ):
            parsed.append((canon, sec))
        elif idx == 0:
            parsed.append(("PREAMBLE", sec))
        else:
            parsed.append((canon, sec))
    return parsed


def replace_prompt_sections(
    target_prompt: str,
    reference_prompt: str,
    field_names: list[str],
) -> str:
    (
        "Replace specific field sections (or RECORD SELECTION) in target_prompt from "
        "reference_prompt."
    )
    target_secs = parse_prompt_sections(target_prompt)
    ref_map = {k: v for k, v in parse_prompt_sections(reference_prompt)}
    replace_keys = {
        "RECORD SELECTION" if f.lower().strip() == "rows" else f.strip().upper()
        for f in field_names
        if f and f.strip()
    }
    if not replace_keys or not target_secs:
        return target_prompt

    updated_parts: list[str] = []
    seen_keys: set[str] = set()
    for key, sec_text in target_secs:
        if key in replace_keys and key in ref_map:
            updated_parts.append(ref_map[key])
            seen_keys.add(key)
        else:
            updated_parts.append(sec_text)
            seen_keys.add(key)

    return "\n\n---\n\n".join(updated_parts).strip() + "\n"


def _is_cpse_stub_section(sec_txt: str) -> bool:
    """Return True if a prompt section is a compact CPSE cross-reference stub."""
    low = (sec_txt or "").lower()
    return (
        "(see schema `" in low and "description for full formatting/normalization rules.)" in low
    ) or ("per schema `" in low and "field description." in low)


def _sync_compiled_column_from_section(
    existing_cc: GeneralizedColumnsOutput,
    sec_text: str,
) -> GeneralizedColumnsOutput:
    """Parse harmonized field section rules back into GeneralizedColumnsOutput.Instructions."""
    lines = sec_text.splitlines()
    if lines and lines[0].strip():
        lines = lines[1:]

    inc: list[str] = []
    exc: list[str] = []
    trn: list[str] = []
    mode = "inc"

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        low = line.lower().rstrip(":")
        if low in ("include", "inclusion", "inclusion rules"):
            mode = "inc"
            continue
        if low in ("do not extract", "exclude", "exclusion", "exclusion rules"):
            mode = "exc"
            continue
        if low in ("transformation rules", "transformation", "normalize", "normalization rules"):
            mode = "trn"
            continue

        cleaned = re.sub(r"^(?:[-*]|\d+\.)\s+", "", line).strip()
        if not cleaned or _is_cpse_stub_section(cleaned):
            continue
        if mode == "exc":
            exc.append(cleaned)
        elif mode == "trn":
            trn.append(cleaned)
        else:
            inc.append(cleaned)

    if not (inc or exc or trn):
        return existing_cc

    return existing_cc.model_copy(
        update={
            "Instructions": ColumnInstructions(
                Column_Inclusion_Instructions=inc,
                Column_Exclusion_Instructions=exc,
                Transformation_Instructions=trn,
            )
        }
    )


def _collapse_prompt_sections_for_cpse(
    prompt_text: str,
    compiled_columns: dict[str, GeneralizedColumnsOutput],
    *,
    fields: list[str],
    base_descriptions: dict[str, str],
    max_desc_chars: int,
) -> str:
    """Collapse column sections to CPSE stubs while preserving any overflow rules in prompt_text."""
    from ae.semantic_optimization.steps.schema_refinement import (
        synthesize_compact_field_description_with_overflow,
    )

    upper_to_field = {f.upper(): f for f in fields}
    upper_fields = set(upper_to_field.keys())
    rebuilt: list[str] = []

    for key, sec_txt in parse_prompt_sections(prompt_text, known_upper_fields=upper_fields):
        field = upper_to_field.get(key)
        if field is None or field not in compiled_columns or _is_cpse_stub_section(sec_txt):
            rebuilt.append(sec_txt)
            continue

        cc = compiled_columns[field]
        _, overflow = synthesize_compact_field_description_with_overflow(
            cc,
            existing_description=base_descriptions.get(field),
            max_chars=max_desc_chars,
        )
        core_hint = " ".join(
            str(getattr(cc, "Semantic_Core_generalized", "") or "").split()
        ).strip()
        summary_line = (
            f"{core_hint} (See schema `{field}` description for full formatting/normalization "
            "rules.)"
            if core_hint
            else f"Extract `{field}` per schema `{field}` field description."
        )

        inc_overflow = [text for cat, text in overflow if cat == "inclusion"]
        exc_overflow = [text for cat, text in overflow if cat == "exclusion"]
        trn_overflow = [text for cat, text in overflow if cat == "transformation"]

        subsections: list[str] = [
            "Include:\n" + "\n".join(f"- {item}" for item in [summary_line, *inc_overflow])
        ]
        if exc_overflow:
            subsections.append(
                "DO NOT extract:\n" + "\n".join(f"- {item}" for item in exc_overflow)
            )
        if trn_overflow:
            subsections.append(
                "Transformation rules:\n" + "\n".join(f"- {item}" for item in trn_overflow)
            )
        rebuilt.append(f"{field.upper()}\n\n" + "\n\n".join(subsections))

    trailing_nl = "\n" if prompt_text.endswith("\n") else ""
    return "\n\n---\n\n".join(rebuilt).strip() + trailing_nl


_GENERIC_EXCLUDED_STOPWORDS = frozenset(
    {
        "any",
        "all",
        "the",
        "this",
        "that",
        "such",
        "other",
        "non",
        "records",
        "record",
        "rows",
        "row",
        "values",
        "value",
        "entries",
        "entry",
        "items",
        "item",
        "fields",
        "field",
        "data",
        "null",
        "empty",
        "missing",
    }
)


_COUPLED_FIELD_RE = re.compile(r"^(?:(.+?)_)?(value|units?|relation)$", re.IGNORECASE)


def _extract_unit_pairs_from_schema(schema_yaml: str) -> list[tuple[str, str]]:
    """Parse explicit ``unit_pairs`` entries from raw schema YAML."""
    if not schema_yaml:
        return []
    try:
        data = yaml.safe_load(schema_yaml) or {}
    except Exception:
        return []
    raw_pairs = data.get("unit_pairs") or []
    pairs: list[tuple[str, str]] = []
    if isinstance(raw_pairs, (list, tuple)):
        for item in raw_pairs:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                a = str(item[0]).strip().lower()
                b = str(item[1]).strip().lower()
                if a and b:
                    pairs.append((a, b))
    return pairs


def _get_related_changed_fields(
    fields: list[str],
    changed_scopes: set[str],
    unit_pairs: Optional[Sequence[Sequence[str]]] = None,
) -> set[str]:
    """Return lowercased field names coupled to any changed column (regex or unit_pairs)."""
    changed_cols = {
        s.split(":", 1)[1].strip().lower()
        for s in changed_scopes
        if isinstance(s, str) and s.startswith("column:")
    }
    if not changed_cols:
        return set()

    parent: dict[str, str] = {}

    def _find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: str, y: str) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[ry] = rx

    prefix_first: dict[str, str] = {}
    for f in fields:
        f_low = f.strip().lower()
        if not f_low:
            continue
        _find(f_low)
        m = _COUPLED_FIELD_RE.match(f_low)
        if m:
            prefix = (m.group(1) or "").lower()
            if prefix in prefix_first:
                _union(prefix_first[prefix], f_low)
            else:
                prefix_first[prefix] = f_low

    for pair in unit_pairs or []:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            a = str(pair[0]).strip().lower()
            b = str(pair[1]).strip().lower()
            if a and b:
                _union(a, b)

    changed_roots = {_find(c) for c in changed_cols if c in parent}
    if not changed_roots:
        return set()
    return {name for name in parent if _find(name) in changed_roots}


def _partition_field_keys_into_batches(
    field_keys: list[str],
    batch_size: int,
) -> list[list[str]]:
    (
        "Partition uppercase field keys into batches <= batch_size, keeping coupled "
        "value/unit/relation fields together."
    )
    limit = max(1, int(batch_size or 10))
    if len(field_keys) <= limit:
        return [list(field_keys)] if field_keys else []

    groups: list[list[str]] = []
    prefix_to_idx: dict[str, int] = {}
    for key in field_keys:
        m = _COUPLED_FIELD_RE.match(key.strip())
        if m:
            prefix = (m.group(1) or "").upper()
            if prefix in prefix_to_idx:
                groups[prefix_to_idx[prefix]].append(key)
                continue
            prefix_to_idx[prefix] = len(groups)
        groups.append([key])

    batches: list[list[str]] = []
    curr: list[str] = []
    for grp in groups:
        if len(grp) > limit:
            if curr:
                batches.append(curr)
                curr = []
            for i in range(0, len(grp), limit):
                batches.append(grp[i : i + limit])
            continue
        if curr and len(curr) + len(grp) > limit:
            batches.append(curr)
            curr = []
        curr.extend(grp)
    if curr:
        batches.append(curr)
    return batches


def _build_scoped_prompt(
    sections: list[tuple[str, str]],
    upper_fields: set[str],
    batch_field_keys: set[str],
) -> str:
    (
        "Reassemble prompt keeping shared context sections and only field sections in "
        "batch_field_keys."
    )
    parts = [
        sec_txt
        for key, sec_txt in sections
        if key not in upper_fields or key in batch_field_keys
    ]
    return ("\n\n---\n\n".join(parts).strip() + "\n") if parts else ""


def _detect_prompt_contradictions(
    sections: list[tuple[str, str]],
    general_rulings: str,
    fields: list[str],
    changed_scopes: Optional[set[str]] = None,
    unit_pairs: Optional[Sequence[Sequence[str]]] = None,
) -> tuple[list[str], set[str]]:
    """Detect cross-section contradictions before PromptHarmonization (Contradiction-First)."""
    sec_map = {k: v for k, v in sections}
    findings: list[str] = []
    involved_sections: set[str] = set()

    _no_norm_tokens = (
        "without normalization",
        "preserve source",
        "format they appear",
        "do not normalize",
    )
    has_global_no_norm = False
    field_no_norm_scopes: set[str] = set()
    for line in (general_rulings or "").splitlines():
        line_low = line.strip().lower()
        if not line_low or not any(tok in line_low for tok in _no_norm_tokens):
            continue
        field_tag = re.search(r"\[field:\s*([a-z0-9_]+)\]", line_low)
        if field_tag:
            field_no_norm_scopes.add(field_tag.group(1).upper())
        else:
            has_global_no_norm = True

    rec_sel_low = sec_map.get("RECORD SELECTION", "").lower()
    if "\nexclude:" in rec_sel_low:
        rec_inc_low, rec_exc_low = rec_sel_low.split("\nexclude:", 1)
    else:
        rec_inc_low, rec_exc_low = rec_sel_low, ""

    for field in fields:
        f_key = field.upper()
        f_text = sec_map.get(f_key, "")
        f_low = f_text.lower()
        if not f_text:
            continue
        applies_no_norm = has_global_no_norm or (f_key in field_no_norm_scopes)
        if applies_no_norm and any(
            tok in f_low for tok in ("footnote", "superscript", "legend", "expand")
        ):
            findings.append(
                f"CONFLICT [EXPERT RULINGS vs {f_key}]: Ruling preserves raw source format, "
                f"while {f_key} requires resolving table footnotes/superscripts/legends. "
                "Apply specificity precedence: local footnote/legend/caption definition takes "
                "precedence "
                "over standalone format preservation; separate both scopes explicitly."
            )
            involved_sections.add(f_key)
            involved_sections.add("EXPERT RULINGS")

        if rec_inc_low:
            excluded_phrases = re.findall(
                r"\b(?:exclude|do not extract|omit|skip)\s+([a-z0-9][a-z0-9_\s/-]{1,60})",
                f_low,
            )
            for phrase in excluded_phrases:
                candidate_terms = re.findall(r"[a-z0-9][a-z0-9_/-]{1,40}", phrase)
                matched_term = None
                for term in candidate_terms:
                    if term in _GENERIC_EXCLUDED_STOPWORDS:
                        continue
                    term_pat = rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])"
                    if re.search(term_pat, rec_inc_low) and not re.search(term_pat, rec_exc_low):
                        matched_term = term
                        break
                if matched_term:
                    findings.append(
                        f"CONFLICT [RECORD SELECTION vs {f_key}]: "
                        f"RECORD SELECTION includes '{matched_term}' while {f_key} excludes it."
                    )
                    involved_sections.add(f_key)
                    involved_sections.add("RECORD SELECTION")
                    break

    if changed_scopes:
        for rel_f in _get_related_changed_fields(fields, changed_scopes, unit_pairs=unit_pairs):
            involved_sections.add(rel_f.upper())

    return findings, involved_sections


def _load_residual_doc_diagnostics(context: RunContext) -> dict[str, ResidualDocReport]:
    """Load persisted ResidualDocReport artifacts keyed by normalized doc_id."""
    reports: dict[str, ResidualDocReport] = {}
    res_dir = context.artifacts.get_phase_dir("positive", "residual", iteration=None)
    if not res_dir.exists():
        return reports
    for p in sorted(res_dir.glob("*.json")):
        try:
            rep = ResidualDocReport.model_validate_json(p.read_text(encoding="utf-8"))
            reports[normalize_document_key(rep.doc_id)] = rep
        except Exception as exc:
            logger.debug("Failed to read residual doc report %s: %s", p, exc)
    return reports


def _collect_pos_neg_rows(
    context: RunContext, active_norm_ids: Optional[set[str]]
) -> tuple[list[dict], list[dict]]:
    (
        "Collect positive and negative row analyses across active documents, skipping ignored "
        "examples."
    )
    pos_rows: list[dict] = []
    pos_rows_dir = context.artifacts.get_phase_dir("positive", "rows", iteration=None)
    if pos_rows_dir.exists():
        for file_path in sorted(pos_rows_dir.glob("*.json")):
            doc_id = file_path.stem
            if active_norm_ids is not None and doc_id not in active_norm_ids:
                continue
            try:
                content = json.loads(file_path.read_text(encoding="utf-8"))
                for row in content.get("rows", []):
                    if context.rulings_store.is_ignored(doc_id, row.get("row_id", "")):
                        continue
                    row["document"] = doc_id
                    pos_rows.append(row)
            except Exception as e:
                logger.warning(f"Failed to read row analysis {file_path}: {e}")

    neg_rows: list[dict] = []
    neg_rows_dir = context.artifacts.get_phase_dir("negative", "rows", iteration=None)
    if neg_rows_dir.exists():
        for file_path in sorted(neg_rows_dir.glob("*.json")):
            doc_id = file_path.stem
            if active_norm_ids is not None and doc_id not in active_norm_ids:
                continue
            try:
                content = json.loads(file_path.read_text(encoding="utf-8"))
                for row in content.get("gap_rows", []):
                    if context.rulings_store.is_ignored(doc_id, row.get("gap_row_id", "")):
                        continue
                    row["document"] = doc_id
                    neg_rows.append(row)
            except Exception as e:
                logger.warning(f"Failed to read negative row analysis {file_path}: {e}")

    return pos_rows, neg_rows


def _compact_positive_col_entries(entries: list[dict], max_per_sig: int = 2) -> list[dict]:
    (
        "Deduplicate homogeneous positive column analyses per document while preserving all "
        "anomaly/issue entries."
    )
    if len(entries) <= 6:
        return entries

    anomalous: list[dict] = []
    buckets: dict[tuple[str, ...], list[dict]] = {}
    for entry in entries:
        issue = str(entry.get("Suspected_Ingestion_Or_GT_Issue", "None") or "None").strip()
        if issue.lower() not in ("", "none"):
            anomalous.append(entry)
            continue
        sig = (
            str(entry.get("document", "")).strip(),
            str(entry.get("Semantic_Core", "")).strip().lower(),
            str(entry.get("Analytical_Method", "")).strip().lower(),
            str(entry.get("Hierarchy_Level_class", "")).strip(),
            str(entry.get("Semantic_Binding_class", "")).strip(),
            str(entry.get("Transformation_description", "")).strip().lower(),
        )
        buckets.setdefault(sig, []).append(entry)

    compacted: list[dict] = list(anomalous)
    for group in buckets.values():
        for item in group[:max_per_sig]:
            copied = dict(item)
            if len(group) > max_per_sig:
                copied["occurrence_count"] = len(group)
            compacted.append(copied)
    return compacted


def _collect_pos_neg_cols(
    context: RunContext, active_norm_ids: Optional[set[str]]
) -> tuple[list[dict], list[dict]]:
    (
        "Collect positive and negative column analyses across active documents, skipping ignored "
        "examples."
    )
    pos_cols: list[dict] = []
    pos_cols_dir = context.artifacts.get_phase_dir("positive", "columns", iteration=None)
    if pos_cols_dir.exists():
        for file_path in sorted(pos_cols_dir.glob("*.json")):
            try:
                stem = file_path.stem
                if "_row_" in stem:
                    doc_id, row_num = stem.rsplit("_row_", 1)
                    row_id = f"row_{row_num}"
                else:
                    doc_id = stem
                    row_id = "row_1"

                if active_norm_ids is not None and doc_id not in active_norm_ids:
                    continue

                content = json.loads(file_path.read_text(encoding="utf-8"))
                for field_analysis in content.get("fields", []):
                    f_name = field_analysis.get("field_name", "")
                    if context.rulings_store.is_ignored(doc_id, row_id, f_name):
                        continue
                    field_analysis["document"] = doc_id
                    field_analysis["row_id"] = row_id
                    pos_cols.append(field_analysis)
            except Exception as e:
                logger.warning(f"Failed to read positive column analysis {file_path}: {e}")

    neg_cols: list[dict] = []
    neg_cols_dir = context.artifacts.get_phase_dir("negative", "columns", iteration=None)
    if neg_cols_dir.exists():
        for file_path in sorted(neg_cols_dir.glob("*.json")):
            try:
                stem = file_path.stem
                if "_row_" in stem:
                    doc_id, row_num = stem.rsplit("_row_", 1)
                    row_id = f"row_{row_num}"
                else:
                    doc_id = stem
                    row_id = "row_1"

                if active_norm_ids is not None and doc_id not in active_norm_ids:
                    continue

                content = json.loads(file_path.read_text(encoding="utf-8"))
                for field_result in content.get("fields", []):
                    field_name = field_result.get("field_name", "")
                    for candidate in field_result.get("candidates", []):
                        if context.rulings_store.is_ignored(doc_id, row_id, field_name):
                            continue
                        candidate["field_name"] = field_name
                        candidate["document"] = doc_id
                        candidate["row_id"] = row_id
                        neg_cols.append(candidate)
            except Exception as e:
                logger.warning(f"Failed to read negative column analysis {file_path}: {e}")

    return pos_cols, neg_cols


def _is_conflict_resolved(context: RunContext, conflict: REConflict) -> bool:
    """Check whether conflict is already covered by RulingsStore."""
    store = getattr(context, "rulings_store", None)
    if store is None:
        return False
    if hasattr(store, "has_matching_ruling"):
        return bool(store.has_matching_ruling(conflict))
    if hasattr(store, "has_ruling"):
        return bool(store.has_ruling(conflict.conflict_id))
    return False


def _resolve_consolidation_policy(
    context: RunContext,
    category: str,
    filename: str,
    iter_num: Optional[int],
) -> tuple[str, Path]:
    (
        "Resolve consolidated policy JSON string (with iter_{k-1} and root fallback) plus target "
        "iter path."
    )
    iter_target_path = context.artifacts.get_path(
        "consolidation", category, filename, iteration=iter_num
    )
    candidates: list[Path] = [iter_target_path]
    if iter_num is not None and iter_num > 1:
        candidates.append(
            context.artifacts.get_path(
                "consolidation", category, filename, iteration=iter_num - 1
            )
        )
    candidates.append(
        context.artifacts.get_path("consolidation", category, filename, iteration=None)
    )
    for cand in candidates:
        if cand.exists():
            return cand.read_text(encoding="utf-8"), iter_target_path
    return "", iter_target_path


def _scope_rulings_hash(context: RunContext, scope_key: str) -> str:
    """Compute a deterministic hash of expert rulings and ignored examples for a scope."""
    rulings_text = context.rulings_store.format_rulings_for_prompt(scope_key)
    all_ignored = sorted(getattr(context.rulings_store, "ignored_examples", set()) or [])
    if scope_key.startswith("column:"):
        field_lower = scope_key.split(":", 1)[1].lower().strip()
        relevant_ignored = [
            item for item in all_ignored
            if item.rsplit(":", 1)[-1].lower().strip() == field_lower
        ]
    else:
        relevant_ignored = all_ignored
    return hashlib.sha256(
        json.dumps(
            {
                "rulings_prompt": rulings_text,
                "ignored_examples": relevant_ignored,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def _empty_scope_rulings_hash() -> str:
    """Hash corresponding to an empty rulings_store for a scope."""
    return hashlib.sha256(
        json.dumps(
            {"rulings_prompt": "", "ignored_examples": []},
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def _write_rulings_hash(artifact_path: Path, rulings_hash: str) -> None:
    """Persist the scope rulings hash sidecar next to a generalization artifact."""
    hash_path = artifact_path.with_suffix(artifact_path.suffix + ".rulings.sha256")
    atomic_write_text(hash_path, rulings_hash)


def _can_carry_forward_rulings(prev_path: Path, context: RunContext, scope_key: str) -> bool:
    """Return True if expert_rulings for scope_key have not changed since prev_path was created."""
    curr_hash = _scope_rulings_hash(context, scope_key)
    prev_hash_path = prev_path.with_suffix(prev_path.suffix + ".rulings.sha256")
    if prev_hash_path.exists():
        return prev_hash_path.read_text(encoding="utf-8").strip() == curr_hash
    # Backward compatibility when sidecar is absent: allow carry-forward only if no rulings exist
    return curr_hash == _empty_scope_rulings_hash()


def _compute_signature_hash(*signatures: Any) -> str:
    """Compute a deterministic hash covering DSPy signature source, docstring, and field schemas."""
    parts: list[dict[str, Any]] = []
    for sig in signatures:
        try:
            src = inspect.getsource(sig)
        except Exception:
            src = ""
        parts.append(
            {
                "name": getattr(sig, "__name__", str(sig)),
                "doc": getattr(sig, "__doc__", "") or "",
                "inputs": list(getattr(sig, "input_fields", {}).keys()),
                "outputs": list(getattr(sig, "output_fields", {}).keys()),
                "src": src,
            }
        )
    return hashlib.sha256(
        json.dumps(parts, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _compute_row_cache_key(
    context: RunContext,
    pos_rows: list,
    neg_rows: list,
    consolidated_policy: Optional[str] = None,
) -> str:
    """Compute deterministic cache key for rows.json generalization artifact."""
    resolved_policy = (
        consolidated_policy
        if consolidated_policy is not None
        else _resolve_consolidation_policy(
            context, "", "rows.json", getattr(context, "current_iteration", None)
        )[0]
    )
    return hashlib.sha256(
        json.dumps(
            {
                "schema": context.schema,
                "baseline_prompt": context.baseline_prompt,
                "pos_rows": pos_rows,
                "neg_rows": neg_rows,
                "consolidated_policy": resolved_policy,
                "expert_rulings": context.rulings_store.format_rulings_for_prompt(
                    "rows", only_policy_rules=True
                ),
                "signature_hash": _compute_signature_hash(RowGeneralization),
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def _compute_col_cache_key(
    context: RunContext,
    field: str,
    pos_field_analyses: list,
    neg_field_candidates: list,
    global_record_constraints: Optional[str] = None,
    consolidated_policy: Optional[str] = None,
) -> str:
    """Compute deterministic cache key for columns/{field}.json generalization artifact."""
    resolved_global_constraints = (
        global_record_constraints
        if global_record_constraints is not None
        else (
            context.rulings_store.format_rulings_for_prompt("rows", only_policy_rules=True)
            or "None"
        )
    )
    resolved_policy = (
        consolidated_policy
        if consolidated_policy is not None
        else _resolve_consolidation_policy(
            context, "columns", f"{field}.json", getattr(context, "current_iteration", None)
        )[0]
    )
    return hashlib.sha256(
        json.dumps(
            {
                "schema": context.schema,
                "baseline_prompt": context.baseline_prompt,
                "field": field,
                "pos_cols": pos_field_analyses,
                "neg_cols": neg_field_candidates,
                "consolidated_policy": resolved_policy,
                "expert_rulings": context.rulings_store.format_rulings_for_prompt(
                    f"column:{field}", only_policy_rules=True
                ),
                "global_record_constraints": resolved_global_constraints,
                "signature_hash": _compute_signature_hash(ColumnGeneralization),
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()


def run_generalization(
    context: RunContext,
    changed_scopes: Optional[set[str]] = None,
) -> bool:
    (
        "Execute Unified Rule Synthesis, Batch HITL Triage, and Prompt Harmonization.\n"
        "\n"
        "    Args:\n"
        "        context: Active semantic optimization RunContext.\n"
        "        changed_scopes: Optional set of scopes (e.g. ``{\"rows\", "
        "\"column:bacteria\"}``)\n"
        "            that received new residual/fallback examples in ``iter_num > 1``. When "
        "provided,\n"
        "            unchanged scopes are carried forward directly from ``iter_{k-1}``.\n"
        "\n"
        "    Returns:\n"
        "        needs_doc_recompute (bool): True if human expert patched .md or added a GT row "
        "requiring 1A/1B rerun.\n"
        "    "
    )
    logger.info("Starting Unified Rule Synthesis & Generalization")

    gt_path = context.active_gt_path
    if not gt_path.exists():
        raise FileNotFoundError(f"Active Ground Truth CSV not found at {gt_path}")
    df_gt = pd.read_csv(gt_path)
    df_gt.columns = df_gt.columns.str.lower().str.strip()
    id_col = _get_id_column(df_gt)

    schema_fields = context.schema_fields
    fields = list(
        dict.fromkeys([col for col in df_gt.columns if col in schema_fields] + list(schema_fields))
    )
    unit_pairs = _extract_unit_pairs_from_schema(getattr(context, "schema", "") or "")

    active_norm_ids: Optional[set[str]] = (
        {normalize_document_key(d) for d in context.doc_ids}
        if context.doc_ids is not None
        else None
    )
    all_gt_doc_ids = (
        {
            normalize_document_key(str(d))
            for d in df_gt[id_col].dropna().tolist()
            if str(d).strip()
        }
        if id_col in df_gt.columns
        else set()
    )
    known_doc_ids = (
        set(active_norm_ids) if active_norm_ids is not None else set()
    ) | all_gt_doc_ids
    active_doc_count = len(active_norm_ids) if active_norm_ids is not None else len(all_gt_doc_ids)
    blocked_case_patches: list[dict[str, str]] = []
    iter_num = context.current_iteration
    force_recompute = not getattr(context, "resume", False)
    can_carry_forward = (
        iter_num is not None and iter_num > 1 and changed_scopes is not None
    )

    # 1. Step 2.1: Row Rule Synthesis
    logger.info("Executing Row Rule Synthesis")
    row_rules_path = context.artifacts.get_path(
        "generalization", "", "rows.json", iteration=iter_num
    )
    pos_rows, neg_rows = _collect_pos_neg_rows(context, active_norm_ids)

    cons_policy_str, rows_cons_path = _resolve_consolidation_policy(
        context, "", "rows.json", iter_num
    )

    row_predictor = dspy.Predict(RowGeneralization)

    def compute_row_generalization(p_rows=pos_rows, n_rows=neg_rows):
        pos_str = json.dumps(p_rows, ensure_ascii=False, indent=2)
        neg_str = json.dumps(n_rows, ensure_ascii=False, indent=2)
        expert_rulings = context.rulings_store.format_rulings_for_prompt(
            "rows", only_policy_rules=True
        )

        logger.info("Calling RowGeneralization LLM")
        response = row_predictor(
            extraction_schema=context.schema,
            baseline_prompt=context.baseline_prompt,
            positive_rows_analyses=pos_str,
            negative_rows_analyses=neg_str,
            consolidated_policy=cons_policy_str,
            expert_rulings=expert_rulings,
        )
        return response.generalization

    carried_row_data: Optional[GeneralizedRowsOutput] = None
    if (
        can_carry_forward
        and changed_scopes is not None
        and "rows" not in changed_scopes
        and not (getattr(context, "resume", False) and row_rules_path.exists())
    ):
        assert iter_num is not None
        prev_row_path = context.artifacts.get_path(
            "generalization", "", "rows.json", iteration=iter_num - 1
        )
        if prev_row_path.exists() and _can_carry_forward_rulings(prev_row_path, context, "rows"):
            try:
                carried_row_data = GeneralizedRowsOutput.model_validate_json(
                    prev_row_path.read_text(encoding="utf-8")
                )
                logger.info(
                    f"Iter {iter_num}: Carrying forward unchanged 'rows' rules from iter_"
                    f"{iter_num - 1}."
                )
            except Exception as exc:
                logger.warning(f"Failed to carry forward rows from {prev_row_path}: {exc}")
        elif prev_row_path.exists():
            logger.info(
                f"Iter {iter_num}: Skipping carry-forward for 'rows' because expert_rulings "
                "changed."
            )

    row_cache_key = _compute_row_cache_key(
        context, pos_rows, neg_rows, consolidated_policy=cons_policy_str
    )
    if carried_row_data is not None:
        row_data = context.artifacts.load_or_compute(
            row_rules_path,
            lambda: carried_row_data,
            GeneralizedRowsOutput,
            force_recompute=True,
            cache_key=row_cache_key,
        )
    else:
        row_data = context.artifacts.load_or_compute(
            row_rules_path,
            compute_row_generalization,
            GeneralizedRowsOutput,
            force_recompute=force_recompute,
            cache_key=row_cache_key,
        )
    _write_rulings_hash(row_rules_path, _scope_rulings_hash(context, "rows"))

    # 2. Step 2.2: Column Rule Synthesis
    logger.info("Executing Column Rule Synthesis")
    col_predictor = dspy.Predict(ColumnGeneralization)
    pos_cols, neg_cols = _collect_pos_neg_cols(context, active_norm_ids)

    compiled_columns: dict[str, GeneralizedColumnsOutput] = {}
    col_cons_targets: dict[str, Path] = {}
    col_policy_map: dict[str, str] = {}
    for field in fields:
        field_lower = field.lower().strip()
        pos_field_analyses = _compact_positive_col_entries(
            [pa for pa in pos_cols if pa.get("field_name", "").lower().strip() == field_lower]
        )
        neg_field_candidates = [
            na for na in neg_cols if na.get("field_name", "").lower().strip() == field_lower
        ]

        col_policy_str, col_cons_target = _resolve_consolidation_policy(
            context, "columns", f"{field}.json", iter_num
        )
        col_cons_targets[field] = col_cons_target
        col_policy_map[field] = col_policy_str

        col_rules_path = context.artifacts.get_path(
            "generalization", "columns", f"{field}.json", iteration=iter_num
        )

        def compute_column_generalization(
            f_name=field, pos=pos_field_analyses, neg=neg_field_candidates, pol=col_policy_str
        ):
            pos_str = json.dumps(pos, ensure_ascii=False, indent=2)
            neg_str = json.dumps(neg, ensure_ascii=False, indent=2)
            expert_rulings = context.rulings_store.format_rulings_for_prompt(
                f"column:{f_name}", only_policy_rules=True
            )
            curr_global_constraints = (
                context.rulings_store.format_rulings_for_prompt("rows", only_policy_rules=True)
                or "None"
            )

            logger.info(f"Calling ColumnGeneralization LLM for field {f_name}")
            response = col_predictor(
                extraction_schema=context.schema,
                baseline_prompt=context.baseline_prompt,
                field_name=f_name,
                positive_columns_analyses=pos_str,
                negative_columns_analyses=neg_str,
                consolidated_policy=pol,
                expert_rulings=expert_rulings,
                global_record_constraints=curr_global_constraints,
            )
            return response.generalization

        scope_key = f"column:{field}"
        rows_rulings_unchanged = True
        if can_carry_forward and iter_num is not None:
            prev_row_path = context.artifacts.get_path(
                "generalization", "", "rows.json", iteration=iter_num - 1
            )
            if prev_row_path.with_suffix(".json.rulings.sha256").exists():
                rows_rulings_unchanged = _can_carry_forward_rulings(
                    prev_row_path, context, "rows"
                )
        carried_col_data: Optional[GeneralizedColumnsOutput] = None
        if (
            can_carry_forward
            and changed_scopes is not None
            and "rows" not in changed_scopes
            and rows_rulings_unchanged
            and scope_key not in changed_scopes
            and not (getattr(context, "resume", False) and col_rules_path.exists())
        ):
            assert iter_num is not None
            prev_col_path = context.artifacts.get_path(
                "generalization", "columns", f"{field}.json", iteration=iter_num - 1
            )
            if prev_col_path.exists() and _can_carry_forward_rulings(
                prev_col_path, context, scope_key
            ):
                try:
                    carried_col_data = GeneralizedColumnsOutput.model_validate_json(
                        prev_col_path.read_text(encoding="utf-8")
                    )
                    logger.info(
                        f"Iter {iter_num}: Carrying forward unchanged '{scope_key}' rules from "
                        f"iter_{iter_num - 1}."
                    )
                except Exception as exc:
                    logger.warning(f"Failed to carry forward {field} from {prev_col_path}: {exc}")
            elif prev_col_path.exists():
                logger.info(
                    f"Iter {iter_num}: Skipping carry-forward for '{scope_key}' because expert_"
                    "rulings changed."
                )

        global_record_constraints = (
            context.rulings_store.format_rulings_for_prompt("rows", only_policy_rules=True)
            or "None"
        )
        col_cache_key = _compute_col_cache_key(
            context,
            field,
            pos_field_analyses,
            neg_field_candidates,
            global_record_constraints=global_record_constraints,
            consolidated_policy=col_policy_str,
        )
        if carried_col_data is not None:
            col_data = context.artifacts.load_or_compute(
                col_rules_path,
                lambda: carried_col_data,
                GeneralizedColumnsOutput,
                force_recompute=True,
                cache_key=col_cache_key,
            )
        else:
            col_data = context.artifacts.load_or_compute(
                col_rules_path,
                compute_column_generalization,
                GeneralizedColumnsOutput,
                force_recompute=force_recompute,
                cache_key=col_cache_key,
            )
        _write_rulings_hash(col_rules_path, _scope_rulings_hash(context, scope_key))
        compiled_columns[field] = col_data

    # 3. Unified Batch HITL Conflict Digest
    residual_reports_by_doc = _load_residual_doc_diagnostics(context)

    def _enrich_conflict_diagnostics(conflict: REConflict) -> REConflict:
        norm_d = normalize_document_key(conflict.document_id) if conflict.document_id else ""
        rep = residual_reports_by_doc.get(norm_d)
        updates: dict[str, str] = {}
        if rep is not None and not conflict.diagnostic_tag:
            text_low = (
                f"{conflict.conflict_id} {conflict.explanation} "
                f"{conflict.conflicting_value_or_rule}"
            ).lower()
            if rep.duplicate_of_tp_count > 0 and (
                "duplicate" in text_low or "repeat" in text_low or "table_" in text_low
            ):
                updates["diagnostic_tag"] = "duplicate_of_tp"
            elif rep.row_merge_count > 0 and "merge" in text_low:
                updates["diagnostic_tag"] = "row_merge"
            elif (
                conflict.conflict_type == "SUSPECTED_GT_OMISSION"
                and rep.high_confidence_unlabeled_count > 0
            ):
                updates["diagnostic_tag"] = "high_confidence_unlabeled"
        cand = conflict.model_copy(update=updates) if updates else conflict
        _, _, tier = classify_conflict_priority(cand)
        if cand.priority != tier:
            cand = cand.model_copy(update={"priority": tier})
        return cand

    def _clean_and_collect_conflicts() -> list[REConflict]:
        nonlocal row_data
        collected: list[REConflict] = []

        orig_row_conflicts = list(row_data.Conflicts)
        eq_row_conflicts = filter_equivalent_conflicts(orig_row_conflicts, context.schema)
        unresolved_row_conflicts = [
            _enrich_conflict_diagnostics(c)
            for c in eq_row_conflicts
            if not _is_conflict_resolved(context, c)
        ]
        if [c.conflict_id for c in unresolved_row_conflicts] != [
            c.conflict_id for c in orig_row_conflicts
        ]:
            row_data.Conflicts = unresolved_row_conflicts
            row_data = context.artifacts.load_or_compute(
                row_rules_path,
                lambda: row_data,
                GeneralizedRowsOutput,
                force_recompute=True,
                cache_key=_compute_row_cache_key(
                    context, pos_rows, neg_rows, consolidated_policy=cons_policy_str
                ),
            )
            _write_rulings_hash(row_rules_path, _scope_rulings_hash(context, "rows"))
        else:
            row_data.Conflicts = unresolved_row_conflicts
        collected.extend(row_data.Conflicts)

        curr_global_constraints = (
            context.rulings_store.format_rulings_for_prompt("rows", only_policy_rules=True)
            or "None"
        )
        for field in fields:
            if field not in compiled_columns:
                continue
            col_out = compiled_columns[field]
            orig_col_conflicts = list(col_out.Conflicts)
            if not orig_col_conflicts:
                continue
            eq_col_conflicts = filter_equivalent_conflicts(orig_col_conflicts, context.schema)
            unresolved_col_conflicts = [
                _enrich_conflict_diagnostics(c)
                for c in eq_col_conflicts
                if not _is_conflict_resolved(context, c)
            ]
            if [c.conflict_id for c in unresolved_col_conflicts] != [
                c.conflict_id for c in orig_col_conflicts
            ]:
                col_out.Conflicts = unresolved_col_conflicts
                field_lower = field.lower().strip()
                pos_f = _compact_positive_col_entries(
                    [
                        pa
                        for pa in pos_cols
                        if pa.get("field_name", "").lower().strip() == field_lower
                    ]
                )
                neg_f = [
                    na for na in neg_cols if na.get("field_name", "").lower().strip() == field_lower
                ]
                col_rules_path = context.artifacts.get_path(
                    "generalization", "columns", f"{field}.json", iteration=iter_num
                )
                col_out = context.artifacts.load_or_compute(
                    col_rules_path,
                    lambda: col_out,
                    GeneralizedColumnsOutput,
                    force_recompute=True,
                    cache_key=_compute_col_cache_key(
                        context,
                        field,
                        pos_f,
                        neg_f,
                        global_record_constraints=curr_global_constraints,
                        consolidated_policy=col_policy_map.get(field, ""),
                    ),
                )
                _write_rulings_hash(col_rules_path, _scope_rulings_hash(context, f"column:{field}"))
                compiled_columns[field] = col_out
            else:
                col_out.Conflicts = unresolved_col_conflicts
            collected.extend(compiled_columns[field].Conflicts)

        return sort_conflicts_by_priority(collected)

    did_rule_recompute = False
    max_hitl_rounds = 2
    triage_audit_log: list[dict[str, object]] = []
    for hitl_round in range(1, max_hitl_rounds + 1):
        all_conflicts = _clean_and_collect_conflicts()
        if not all_conflicts:
            break

        triage_audit_log.append(
            {
                "round": hitl_round,
                "queue": [
                    {
                        "conflict_id": c.conflict_id,
                        "priority": c.priority or classify_conflict_priority(c)[2],
                        "conflict_type": c.conflict_type,
                        "scope": c.scope,
                        "document_id": c.document_id,
                        "row_id": c.row_id,
                        "diagnostic_tag": c.diagnostic_tag,
                    }
                    for c in all_conflicts
                ],
            }
        )
        logger.info(
            f"Unified HITL Triage (round {hitl_round}/{max_hitl_rounds}): "
            f"resolving batch of {len(all_conflicts)} conflict(s)."
        )
        if hasattr(context.resolver, "resolve_batch"):
            batch_res = context.resolver.resolve_batch(all_conflicts)
            if batch_res.needs_doc_recompute:
                for doc_id in batch_res.recompute_doc_ids:
                    _invalidate_doc_artifacts(context, doc_id)
                    if hasattr(context.gt_editor, "reindex_doc_rows"):
                        context.gt_editor.reindex_doc_rows(doc_id)
                if row_rules_path.exists():
                    row_rules_path.unlink()
                for field in fields:
                    c_path = context.artifacts.get_path(
                        "generalization", "columns", f"{field}.json", iteration=iter_num
                    )
                    if c_path.exists():
                        c_path.unlink()
                setattr(context, "_recompute_doc_ids", sorted(list(batch_res.recompute_doc_ids)))
                return True

            if batch_res.needs_rule_recompute:
                did_rule_recompute = True
                logger.info(
                    f"Recomputing targeted rule synthesis after HITL rulings (round {hitl_round}) "
                    f"for scopes: {batch_res.recompute_scopes}"
                )
                pos_rows, neg_rows = _collect_pos_neg_rows(context, active_norm_ids)
                pos_cols, neg_cols = _collect_pos_neg_cols(context, active_norm_ids)

                if "rows" in batch_res.recompute_scopes:
                    recomputed_row_cache_key = _compute_row_cache_key(
                        context, pos_rows, neg_rows, consolidated_policy=cons_policy_str
                    )
                    row_data = context.artifacts.load_or_compute(
                        row_rules_path,
                        lambda: compute_row_generalization(pos_rows, neg_rows),
                        GeneralizedRowsOutput,
                        force_recompute=True,
                        cache_key=recomputed_row_cache_key,
                    )
                    _write_rulings_hash(row_rules_path, _scope_rulings_hash(context, "rows"))

                curr_global_constraints = (
                    context.rulings_store.format_rulings_for_prompt("rows", only_policy_rules=True)
                    or "None"
                )
                rows_changed_in_hitl = "rows" in batch_res.recompute_scopes
                for field in fields:
                    scope_key = f"column:{field}"
                    if rows_changed_in_hitl or scope_key in batch_res.recompute_scopes:
                        field_lower = field.lower().strip()
                        pos_f = _compact_positive_col_entries(
                            [
                                pa
                                for pa in pos_cols
                                if pa.get("field_name", "").lower().strip() == field_lower
                            ]
                        )
                        neg_f = [
                            na
                            for na in neg_cols
                            if na.get("field_name", "").lower().strip() == field_lower
                        ]
                        col_rules_path = context.artifacts.get_path(
                            "generalization", "columns", f"{field}.json", iteration=iter_num
                        )
                        col_pol = col_policy_map.get(field, "")
                        recomputed_col_cache_key = _compute_col_cache_key(
                            context,
                            field,
                            pos_f,
                            neg_f,
                            global_record_constraints=curr_global_constraints,
                            consolidated_policy=col_pol,
                        )
                        recomputed_col = context.artifacts.load_or_compute(
                            col_rules_path,
                            lambda: compute_column_generalization(
                                f_name=field, pos=pos_f, neg=neg_f, pol=col_pol
                            ),
                            GeneralizedColumnsOutput,
                            force_recompute=True,
                            cache_key=recomputed_col_cache_key,
                        )
                        _write_rulings_hash(col_rules_path, _scope_rulings_hash(context, scope_key))
                        compiled_columns[field] = recomputed_col

                remaining_conflicts = _clean_and_collect_conflicts()
                if hitl_round == max_hitl_rounds:
                    if remaining_conflicts:
                        logger.warning(
                            f"HITL Triage reached max_hitl_rounds={max_hitl_rounds} with "
                            f"{len(remaining_conflicts)} unresolved conflict(s) remaining."
                        )
                    break
                continue

            _clean_and_collect_conflicts()
            break
        else:
            # Fallback if custom resolver without resolve_batch is injected
            needs_recompute_total = False
            for conflict in all_conflicts:
                _, recompute = context.resolver.resolve(conflict)
                if recompute:
                    _invalidate_doc_artifacts(context, conflict.document_id)
                    if hasattr(context.gt_editor, "reindex_doc_rows"):
                        context.gt_editor.reindex_doc_rows(conflict.document_id)
                    needs_recompute_total = True
            if needs_recompute_total:
                if row_rules_path.exists():
                    row_rules_path.unlink()
                for field in fields:
                    c_path = context.artifacts.get_path(
                        "generalization", "columns", f"{field}.json", iteration=iter_num
                    )
                    if c_path.exists():
                        c_path.unlink()
                return True
            _clean_and_collect_conflicts()
            break

    # Persist HITL triage queue audit if any conflicts were processed
    if triage_audit_log:
        triage_path = context.artifacts.get_path(
            "generalization", "", "hitl_triage_queue.json", iteration=iter_num
        )
        atomic_write_json(triage_path, triage_audit_log, ensure_ascii=False, indent=2)

    # Filter CASE_PATCH literals out of generalized row and column instructions before persistence
    row_data, row_blocked = _sanitize_row_output_case_patches(
        row_data, known_doc_ids, active_doc_count
    )
    if row_blocked:
        blocked_case_patches.extend(row_blocked)
        row_data = context.artifacts.load_or_compute(
            row_rules_path,
            lambda: row_data,
            GeneralizedRowsOutput,
            force_recompute=True,
            cache_key=_compute_row_cache_key(
                context, pos_rows, neg_rows, consolidated_policy=cons_policy_str
            ),
        )
        _write_rulings_hash(row_rules_path, _scope_rulings_hash(context, "rows"))

    final_global_constraints = (
        context.rulings_store.format_rulings_for_prompt("rows", only_policy_rules=True)
        or "None"
    )
    for field in fields:
        if field not in compiled_columns:
            continue
        sanitized_col, col_blocked = _sanitize_col_output_case_patches(
            field, compiled_columns[field], known_doc_ids, active_doc_count
        )
        if col_blocked:
            blocked_case_patches.extend(col_blocked)
            field_lower = field.lower().strip()
            pos_f = _compact_positive_col_entries(
                [pa for pa in pos_cols if pa.get("field_name", "").lower().strip() == field_lower]
            )
            neg_f = [
                na for na in neg_cols if na.get("field_name", "").lower().strip() == field_lower
            ]
            c_path = context.artifacts.get_path(
                "generalization", "columns", f"{field}.json", iteration=iter_num
            )
            sanitized_col = context.artifacts.load_or_compute(
                c_path,
                lambda: sanitized_col,
                GeneralizedColumnsOutput,
                force_recompute=True,
                cache_key=_compute_col_cache_key(
                    context,
                    field,
                    pos_f,
                    neg_f,
                    global_record_constraints=final_global_constraints,
                    consolidated_policy=col_policy_map.get(field, ""),
                ),
            )
            _write_rulings_hash(c_path, _scope_rulings_hash(context, f"column:{field}"))
        compiled_columns[field] = sanitized_col

    case_patch_audit_path = context.artifacts.get_path(
        "generalization", "", "case_patch_audit.json", iteration=iter_num
    )
    atomic_write_json(
        case_patch_audit_path,
        {
            "iteration": iter_num,
            "active_docs_count": active_doc_count,
            "blocked_count": len(blocked_case_patches),
            "blocked_rules": blocked_case_patches,
        },
        ensure_ascii=False,
        indent=2,
    )

    # Persist consolidated artifacts for this iteration so they match final row_data & cols,
    # and keep generalization .sha256 sidecars aligned with persisted 02_consolidation on resume.
    if row_data.Row_Instantiation_Trigger_generalized:
        cons_row_out = ConsolidatedRowsOutput(
            Row_Instantiation_Trigger_generalized=row_data.Row_Instantiation_Trigger_generalized,
            Entity_Role_and_Filtration_Policy=row_data.Entity_Role_and_Filtration_Policy,
            Conflicts=[],
        )
        context.artifacts.load_or_compute(
            rows_cons_path,
            lambda: cons_row_out,
            ConsolidatedRowsOutput,
            force_recompute=True,
        )
        new_row_cons_text = (
            rows_cons_path.read_text(encoding="utf-8") if rows_cons_path.exists() else ""
        )
        if new_row_cons_text and new_row_cons_text != cons_policy_str:
            row_sha_path = row_rules_path.with_suffix(row_rules_path.suffix + ".sha256")
            atomic_write_text(
                row_sha_path,
                _compute_row_cache_key(
                    context, pos_rows, neg_rows, consolidated_policy=new_row_cons_text
                ),
            )

    for field in fields:
        if field in compiled_columns and compiled_columns[field].Semantic_Core_generalized:
            col_cons_target = col_cons_targets.get(
                field,
                context.artifacts.get_path(
                    "consolidation", "columns", f"{field}.json", iteration=iter_num
                ),
            )
            cc_data = compiled_columns[field]
            cons_col_out = ConsolidatedColumnsOutput(
                Semantic_Core_generalized=cc_data.Semantic_Core_generalized,
                Analytical_and_Binding_Policy=cc_data.Analytical_and_Binding_Policy,
                Conflicts=[],
            )
            context.artifacts.load_or_compute(
                col_cons_target,
                lambda: cons_col_out,
                ConsolidatedColumnsOutput,
                force_recompute=True,
            )
            new_col_cons_text = (
                col_cons_target.read_text(encoding="utf-8") if col_cons_target.exists() else ""
            )
            prev_pol_used = col_policy_map.get(field, "")
            if new_col_cons_text and new_col_cons_text != prev_pol_used:
                field_lower = field.lower().strip()
                pos_f = _compact_positive_col_entries(
                    [
                        pa
                        for pa in pos_cols
                        if pa.get("field_name", "").lower().strip() == field_lower
                    ]
                )
                neg_f = [
                    na
                    for na in neg_cols
                    if na.get("field_name", "").lower().strip() == field_lower
                ]
                c_path = context.artifacts.get_path(
                    "generalization", "columns", f"{field}.json", iteration=iter_num
                )
                c_sha_path = c_path.with_suffix(c_path.suffix + ".sha256")
                atomic_write_text(
                    c_sha_path,
                    _compute_col_cache_key(
                        context,
                        field,
                        pos_f,
                        neg_f,
                        global_record_constraints=final_global_constraints,
                        consolidated_policy=new_col_cons_text,
                    ),
                )

    # 4. Final Prompt Assembly & Harmonization
    logger.info("Executing Prompt Assembly")
    baseline_text = context.baseline_prompt
    sections = [s.strip() for s in _SECTION_SPLIT_RE.split(baseline_text or "") if s.strip()]

    preamble = ""
    reasoning_style = ""
    preserved_policy_sections: list[str] = []
    upper_fields = {f.upper() for f in fields}

    candidate_sections = list(sections)
    if len(candidate_sections) > 1:
        preamble_parts = [candidate_sections[0]]
        candidate_sections = candidate_sections[1:]
        if candidate_sections:
            sec_header = _clean_header(candidate_sections[0])
            if (
                sec_header not in upper_fields
                and "RECORD SELECTION" not in sec_header
                and "EXPERIMENT SELECTION" not in sec_header
                and "REASONING STYLE" not in sec_header
            ):
                preamble_parts.append(candidate_sections[0])
                candidate_sections = candidate_sections[1:]
        preamble = "\n\n---\n\n".join(preamble_parts)

        for sec in candidate_sections:
            sec_header = _clean_header(sec)
            if "REASONING STYLE" in sec_header or "REASONING STYLE" in sec.upper():
                reasoning_style = sec
            elif (
                sec_header not in upper_fields
                and "EXPERIMENT SELECTION" not in sec_header
                and "RECORD SELECTION" not in sec_header
            ):
                preserved_policy_sections.append(sec)
    else:
        # Baseline prompt is unsectioned (arbitrary format such as XML, Markdown, or free-form
        # text);
        # use a neutral preamble here and let PromptHarmonization integrate non-conflicting
        # guidance.
        preamble = (
            "You are an information extraction system. "
            "Your task is to extract structured data from scientific articles.\n\n"
            "Each record must be represented as a separate JSON object."
        )

    assembled_prompt_parts = [preamble]
    assembled_prompt_parts.extend(preserved_policy_sections)

    # Add authoritative rulings if any exist
    general_rulings = context.rulings_store.format_rulings_for_prompt("all", only_policy_rules=True)
    if general_rulings:
        assembled_prompt_parts.append(general_rulings)

    # Record Selection rules (never emit an empty Include ONLY records satisfying: block)
    row_inc_list = [
        inst.strip()
        for inst in row_data.Instructions.Row_Inclusion_Instructions
        if inst and inst.strip()
    ]
    if not row_inc_list:
        trig = (row_data.Row_Instantiation_Trigger_generalized or "").strip()
        if trig:
            row_inc_list = [f"Extract one record per valid target instance matching: {trig}"]
        else:
            row_inc_list = [
                "Extract all target records that match the extraction schema and non-conflicting "
                "baseline guidelines."
            ]
    row_exc_list = [
        inst.strip()
        for inst in row_data.Instructions.Row_Exclusion_Instructions
        if inst and inst.strip()
    ]
    record_selection_text = (
        "RECORD SELECTION\n\n"
        "Include ONLY records satisfying:\n"
        + "\n".join(f"- {inst}" for inst in row_inc_list)
    )
    if row_exc_list:
        record_selection_text += "\n\nExclude:\n" + "\n".join(
            f"- {inst}" for inst in row_exc_list
        )
    assembled_prompt_parts.append(record_selection_text)

    # Field specific rules (build full rules first so audit & harmonization never go blind in CPSE
    # mode)
    compile_to_desc = bool(
        getattr(context, "compile_column_rules_to_schema_descriptions", True)
        and getattr(context, "infer_schema_constraints", True)
    )
    full_field_sections: dict[str, str] = {}
    for field in fields:
        if field not in compiled_columns:
            continue
        cc = compiled_columns[field]
        inc_items = [
            inst.strip()
            for inst in (cc.Instructions.Column_Inclusion_Instructions or [])
            if inst and inst.strip()
        ]
        exc_items = [
            inst.strip()
            for inst in (cc.Instructions.Column_Exclusion_Instructions or [])
            if inst and inst.strip()
        ]
        trn_items = [
            inst.strip()
            for inst in (cc.Instructions.Transformation_Instructions or [])
            if inst and inst.strip()
        ]

        subsections: list[str] = []
        if inc_items:
            subsections.append("Include:\n" + "\n".join(f"- {inst}" for inst in inc_items))
        if exc_items:
            subsections.append("DO NOT extract:\n" + "\n".join(f"- {inst}" for inst in exc_items))
        if trn_items:
            subsections.append(
                "Transformation rules:\n" + "\n".join(f"- {inst}" for inst in trn_items)
            )

        if subsections:
            field_section = f"{field.upper()}\n\n" + "\n\n".join(subsections)
        else:
            field_section = f"{field.upper()}\n\nExtract {field} when present."

        full_field_sections[field.upper()] = field_section.strip()
        assembled_prompt_parts.append(field_section.strip())

    if reasoning_style:
        assembled_prompt_parts.append(reasoning_style)

    # Substitute carried-forward locked sections BEFORE Contradiction-First audit
    prev_sections_map: dict[str, str] = {}
    if iter_num is not None and iter_num > 1 and can_carry_forward:
        prev_prompt_path = context.artifacts.get_path(
            "generalization", "", "candidate_prompt.txt", iteration=iter_num - 1
        )
        if prev_prompt_path.exists():
            prev_sections_map = {
                k: v
                for k, v in parse_prompt_sections(
                    prev_prompt_path.read_text(encoding="utf-8"),
                    known_upper_fields=upper_fields,
                )
            }

    # Substitute carried-forward sections BEFORE Contradiction-First audit so
    # PromptContradictionAudit inspects iter_{k-1} section text (even if later unlocked).
    related_changed_fields = (
        _get_related_changed_fields(fields, changed_scopes, unit_pairs=unit_pairs)
        if changed_scopes is not None
        else set()
    )
    rows_changed_scope = (
        changed_scopes is not None
        and (
            "rows" in changed_scopes
            or (
                iter_num is not None
                and iter_num > 1
                and context.artifacts.get_path(
                    "generalization", "", "rows.json", iteration=iter_num - 1
                ).with_suffix(".json.rulings.sha256").exists()
                and not _can_carry_forward_rulings(
                    context.artifacts.get_path(
                        "generalization", "", "rows.json", iteration=iter_num - 1
                    ),
                    context,
                    "rows",
                )
            )
        )
    )
    locked_sections: dict[str, str] = {}
    if (
        prev_sections_map
        and changed_scopes is not None
        and not rows_changed_scope
        and iter_num is not None
    ):
        for field in fields:
            f_upper = field.upper()
            scope_key = f"column:{field}"
            col_rules_prev = context.artifacts.get_path(
                "generalization", "columns", f"{field}.json", iteration=iter_num - 1
            )
            if (
                scope_key not in changed_scopes
                and f_upper in prev_sections_map
                and col_rules_prev.exists()
                and _can_carry_forward_rulings(col_rules_prev, context, scope_key)
            ):
                locked_sections[f_upper] = prev_sections_map[f_upper]

    full_draft_prompt = "\n\n---\n\n".join(assembled_prompt_parts) + "\n"
    audit_draft_prompt = full_draft_prompt
    if locked_sections:
        audit_parts_draft: list[str] = []
        for key, sec_txt in parse_prompt_sections(
            full_draft_prompt, known_upper_fields=upper_fields
        ):
            if key in locked_sections:
                locked_txt = locked_sections[key]
                if (
                    compile_to_desc
                    and _is_cpse_stub_section(locked_txt)
                    and key in full_field_sections
                ):
                    audit_parts_draft.append(full_field_sections[key])
                else:
                    audit_parts_draft.append(locked_txt)
            else:
                audit_parts_draft.append(sec_txt)
        audit_draft_prompt = "\n\n---\n\n".join(audit_parts_draft) + "\n"

    contradictions, det_involved = _detect_prompt_contradictions(
        parse_prompt_sections(audit_draft_prompt, known_upper_fields=upper_fields),
        general_rulings or "",
        fields,
        changed_scopes=changed_scopes,
        unit_pairs=unit_pairs,
    )
    contradiction_sections: set[str] = set(det_involved)

    raw_col_batch_size = getattr(context, "column_batch_size", 10)
    col_batch_size = (
        max(1, int(raw_col_batch_size))
        if isinstance(raw_col_batch_size, int) and not isinstance(raw_col_batch_size, bool)
        else 10
    )

    if getattr(context, "harmonize_prompt", True):
        try:
            audit_cache_key = hashlib.sha256(
                json.dumps(
                    {
                        "draft_prompt": audit_draft_prompt,
                        "expert_rulings": general_rulings or "None",
                        "schema": context.schema,
                        "column_batch_size": col_batch_size,
                        "signature_hash": _compute_signature_hash(PromptContradictionAudit),
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()
            audit_path = context.artifacts.get_path(
                "generalization", "", "prompt_contradiction_audit.json", iteration=iter_num
            )

            def _run_llm_audit():
                auditor = dspy.Predict(PromptContradictionAudit)
                audit_secs = parse_prompt_sections(
                    audit_draft_prompt, known_upper_fields=upper_fields
                )
                audit_field_keys = [k for k, _ in audit_secs if k in upper_fields]
                audit_batches = _partition_field_keys_into_batches(
                    audit_field_keys, col_batch_size
                )
                if len(audit_batches) <= 1:
                    audit_resp = auditor(
                        extraction_schema=context.schema,
                        expert_rulings=general_rulings or "None",
                        draft_prompt=audit_draft_prompt,
                    )
                    raw_audit = getattr(audit_resp, "audit", None)
                    if isinstance(raw_audit, PromptContradictionAuditOutput):
                        return raw_audit
                    if raw_audit is not None:
                        return PromptContradictionAuditOutput.model_validate(raw_audit)
                    return PromptContradictionAuditOutput()

                merged_items = []
                seen_items: set[tuple[str, str, str]] = set()
                for batch_keys in audit_batches:
                    scoped_draft = _build_scoped_prompt(
                        audit_secs, upper_fields, set(batch_keys)
                    )
                    audit_resp = auditor(
                        extraction_schema=context.schema,
                        expert_rulings=general_rulings or "None",
                        draft_prompt=scoped_draft,
                    )
                    raw_audit = getattr(audit_resp, "audit", None)
                    if isinstance(raw_audit, PromptContradictionAuditOutput):
                        batch_out = raw_audit
                    elif raw_audit is not None:
                        batch_out = PromptContradictionAuditOutput.model_validate(raw_audit)
                    else:
                        batch_out = PromptContradictionAuditOutput()
                    for item in batch_out.contradictions:
                        dedup_k = (
                            _canonicalize_section_key(item.section_a, upper_fields),
                            _canonicalize_section_key(item.section_b, upper_fields),
                            item.conflict_summary.strip(),
                        )
                        if dedup_k not in seen_items:
                            seen_items.add(dedup_k)
                            merged_items.append(item)
                return PromptContradictionAuditOutput(contradictions=merged_items)

            audit_out = context.artifacts.load_or_compute(
                audit_path,
                _run_llm_audit,
                PromptContradictionAuditOutput,
                force_recompute=force_recompute,
                cache_key=audit_cache_key,
            )
            fields_upper = {f.upper() for f in fields}
            for item in getattr(audit_out, "contradictions", []) or []:
                sec_a = _canonicalize_section_key(
                    str(getattr(item, "section_a", "") or ""), known_upper_fields=fields_upper
                )
                sec_b = _canonicalize_section_key(
                    str(getattr(item, "section_b", "") or ""), known_upper_fields=fields_upper
                )
                summary = str(getattr(item, "conflict_summary", "") or "").strip()
                guidance = str(getattr(item, "resolution_guidance", "") or "").strip()
                if not summary:
                    continue
                finding = f"CONFLICT [{sec_a or 'GENERAL'} vs {sec_b or 'GENERAL'}]: {summary}"
                if guidance:
                    finding += f" Guidance: {guidance}"
                if finding not in contradictions:
                    contradictions.append(finding)
                for raw_sec in (sec_a, sec_b):
                    if not raw_sec:
                        continue
                    if raw_sec in fields_upper or raw_sec in ("EXPERT RULINGS", "RECORD SELECTION"):
                        contradiction_sections.add(raw_sec)
                    else:
                        for tok in re.findall(r"[A-Z0-9_]+", raw_sec):
                            if tok in fields_upper:
                                contradiction_sections.add(tok)
        except Exception as exc:
            logger.warning(
                f"PromptContradictionAudit skipped or fell back to deterministic audit: {exc}"
            )

    # Unlock any section flagged with contradictions or coupled to changed scopes for harmonization
    for sec_k in list(locked_sections.keys()):
        if sec_k in contradiction_sections or sec_k.lower() in related_changed_fields:
            del locked_sections[sec_k]

    if locked_sections:
        rebuilt_draft = [
            locked_sections[key] if key in locked_sections else sec_txt
            for key, sec_txt in parse_prompt_sections(
                full_draft_prompt, known_upper_fields=upper_fields
            )
        ]
        final_prompt = "\n\n---\n\n".join(rebuilt_draft) + "\n"
    else:
        final_prompt = full_draft_prompt

    audit_parts: list[str] = []
    if general_rulings:
        audit_parts.append(general_rulings)
    if contradictions:
        audit_parts.append(
            "[CONTRADICTION-FIRST AUDIT — RESOLVE FIRST]\n"
            + "\n".join(f"- {item}" for item in contradictions)
        )
    if locked_sections and iter_num is not None:
        audit_parts.append(
            "[LOCKED UNCHANGED SECTIONS — PRESERVE VERBATIM]\n"
            f"Sections unchanged since iter_{iter_num - 1}: "
            f"{', '.join(sorted(locked_sections.keys()))}"
        )
    harmonize_rulings_input = "\n\n".join(audit_parts) if audit_parts else "None"

    # Build patch-scoped draft for PromptHarmonization omitting locked untouched sections
    if locked_sections:
        harm_parts = [
            sec_txt
            for key, sec_txt in parse_prompt_sections(final_prompt, known_upper_fields=upper_fields)
            if key not in locked_sections
        ]
        harm_draft_prompt = ("\n\n---\n\n".join(harm_parts) + "\n") if harm_parts else final_prompt
    else:
        harm_draft_prompt = final_prompt

    raw_max_desc = getattr(context, "max_field_description_chars", 400)
    max_desc_chars = (
        int(raw_max_desc)
        if isinstance(raw_max_desc, int) and not isinstance(raw_max_desc, bool)
        else 400
    )
    prompt_cache_key = hashlib.sha256(
        json.dumps(
            {
                "draft_prompt": final_prompt,
                "general_rulings": harmonize_rulings_input,
                "schema": context.schema,
                "baseline_prompt": context.baseline_prompt,
                "harmonize_prompt": bool(getattr(context, "harmonize_prompt", True)),
                "compile_column_rules_to_schema_descriptions": compile_to_desc,
                "max_field_description_chars": max_desc_chars,
                "column_batch_size": col_batch_size,
                "signature_hash": _compute_signature_hash(PromptHarmonization),
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    cached_iter_prompt_path: Optional[Path] = None
    cached_iter_prompt_hash_path: Optional[Path] = None
    if iter_num is not None:
        cached_iter_prompt_path = context.artifacts.get_path(
            "generalization", "", "candidate_prompt.txt", iteration=iter_num
        )
        cached_iter_prompt_hash_path = cached_iter_prompt_path.with_suffix(".txt.sha256")

    reused_cached_prompt = False
    if (
        getattr(context, "resume", False)
        and not did_rule_recompute
        and cached_iter_prompt_path is not None
        and cached_iter_prompt_path.exists()
        and cached_iter_prompt_hash_path is not None
        and cached_iter_prompt_hash_path.exists()
        and cached_iter_prompt_hash_path.read_text(encoding="utf-8").strip() == prompt_cache_key
    ):
        cached_text = cached_iter_prompt_path.read_text(encoding="utf-8")
        if cached_text.strip():
            final_prompt = cached_text
            reused_cached_prompt = True
            logger.info(
                f"Iter {iter_num}: Reusing cached candidate prompt from {cached_iter_prompt_path} "
                "on resume."
            )

    effective_compiled_columns = copy.deepcopy(compiled_columns)
    harmonized_cols_cache_path = (
        context.artifacts.get_path(
            "generalization", "", "harmonized_columns.json", iteration=iter_num
        )
        if iter_num is not None
        else None
    )
    if (
        reused_cached_prompt
        and harmonized_cols_cache_path is not None
        and harmonized_cols_cache_path.exists()
    ):
        try:
            cached_hcols = json.loads(harmonized_cols_cache_path.read_text(encoding="utf-8"))
            if isinstance(cached_hcols, dict):
                for h_field, h_payload in cached_hcols.items():
                    if h_field in effective_compiled_columns:
                        effective_compiled_columns[h_field] = (
                            GeneralizedColumnsOutput.model_validate(h_payload)
                        )
        except Exception as exc:
            logger.warning(f"Failed to load cached harmonized_columns.json: {exc}")

    # Optional LLM Prompt Harmonization step (Patch-based Sectional Isolation)
    if not reused_cached_prompt and getattr(context, "harmonize_prompt", True):
        try:
            harmonizer = dspy.Predict(PromptHarmonization)
            draft_secs = parse_prompt_sections(
                final_prompt, known_upper_fields=upper_fields
            )
            draft_keys = {k for k, _ in draft_secs}
            draft_secs_map = {k: v for k, v in draft_secs}

            def _extract_patch_map(harm_out_obj: Any) -> dict[str, str]:
                extracted: dict[str, str] = {}
                for patch in getattr(harm_out_obj, "patches", None) or []:
                    p_key = _canonicalize_section_key(
                        str(getattr(patch, "section", "") or ""),
                        known_upper_fields=upper_fields,
                    )
                    p_txt = str(getattr(patch, "content", "") or "").strip()
                    if p_key and p_txt and p_key not in locked_sections:
                        extracted[p_key] = p_txt
                for u_key, u_txt in (getattr(harm_out_obj, "updated_sections", None) or {}).items():
                    clean_k = _canonicalize_section_key(
                        str(u_key or ""), known_upper_fields=upper_fields
                    )
                    clean_v = str(u_txt or "").strip()
                    if clean_k and clean_v and clean_k not in locked_sections:
                        extracted[clean_k] = clean_v
                raw_harm = str(getattr(harm_out_obj, "harmonized_prompt", "") or "").strip()
                if raw_harm:
                    harm_secs = parse_prompt_sections(
                        raw_harm,
                        known_upper_fields=upper_fields,
                        known_section_keys=draft_keys,
                    )
                    for h_key, h_txt in harm_secs:
                        if h_key not in locked_sections and h_txt.strip():
                            extracted[h_key] = h_txt.strip()
                return extracted

            harm_secs_all = parse_prompt_sections(
                harm_draft_prompt, known_upper_fields=upper_fields
            )
            harm_field_keys = [k for k, _ in harm_secs_all if k in upper_fields]
            harm_batches = _partition_field_keys_into_batches(
                harm_field_keys, col_batch_size
            )

            patch_map: dict[str, str] = {}
            if len(harm_batches) <= 1:
                harm_resp = harmonizer(
                    extraction_schema=context.schema,
                    baseline_prompt=context.baseline_prompt,
                    expert_rulings=harmonize_rulings_input,
                    draft_prompt=harm_draft_prompt,
                )
                harm_out = getattr(harm_resp, "harmonization", None)
                if harm_out is not None:
                    patch_map = _extract_patch_map(harm_out)
            else:
                for batch_keys in harm_batches:
                    batch_key_set = set(batch_keys)
                    scoped_harm_draft = _build_scoped_prompt(
                        harm_secs_all, upper_fields, batch_key_set
                    )
                    try:
                        harm_resp = harmonizer(
                            extraction_schema=context.schema,
                            baseline_prompt=context.baseline_prompt,
                            expert_rulings=harmonize_rulings_input,
                            draft_prompt=scoped_harm_draft,
                        )
                        harm_out = getattr(harm_resp, "harmonization", None)
                        if harm_out is None:
                            continue
                        batch_patches = _extract_patch_map(harm_out)
                        for p_k, p_val in batch_patches.items():
                            if p_k in upper_fields:
                                if p_k in batch_key_set:
                                    patch_map[p_k] = p_val
                            else:
                                orig_val = draft_secs_map.get(p_k, "").strip()
                                if p_k not in patch_map or p_val.strip() != orig_val:
                                    patch_map[p_k] = p_val
                    except Exception as batch_exc:
                        logger.warning(
                            f"PromptHarmonization batch ({batch_keys[:3]}...) skipped: {batch_exc}"
                        )

            if patch_map:
                rebuilt: list[str] = []
                for key, sec_txt in draft_secs:
                    if key in locked_sections:
                        rebuilt.append(locked_sections[key])
                    elif key in patch_map:
                        rebuilt.append(_ensure_section_header(key, patch_map[key], sec_txt))
                    else:
                        rebuilt.append(sec_txt)
                for p_key, p_txt in patch_map.items():
                    if p_key not in draft_keys and p_key not in locked_sections:
                        ensured_txt = _ensure_section_header(p_key, p_txt)
                        if (
                            rebuilt
                            and _canonicalize_section_key(
                                rebuilt[-1], known_upper_fields=upper_fields
                            )
                            == "REASONING STYLE"
                        ):
                            rebuilt.insert(-1, ensured_txt)
                        else:
                            rebuilt.append(ensured_txt)
                final_prompt = "\n\n---\n\n".join(rebuilt).strip() + "\n"

                # Synchronize harmonized column sections back into effective_compiled_columns for
                # CPSE
                upper_to_field = {f.upper(): f for f in fields}
                synced_payload: dict[str, Any] = {}
                for sec_key, sec_body in parse_prompt_sections(
                    final_prompt, known_upper_fields=upper_fields
                ):
                    f_name = upper_to_field.get(sec_key)
                    if (
                        f_name is not None
                        and sec_key in patch_map
                        and sec_key not in locked_sections
                        and f_name in effective_compiled_columns
                    ):
                        updated_cc = _sync_compiled_column_from_section(
                            effective_compiled_columns[f_name], sec_body
                        )
                        effective_compiled_columns[f_name] = updated_cc
                        synced_payload[f_name] = updated_cc.model_dump()
                if synced_payload and harmonized_cols_cache_path is not None:
                    atomic_write_json(
                        harmonized_cols_cache_path,
                        synced_payload,
                        ensure_ascii=False,
                        indent=2,
                    )
                logger.info(
                    "Successfully harmonized final prompt via sectional patch merge."
                )
        except Exception as e:
            logger.warning(
                f"PromptHarmonization skipped or fell back to assembled draft prompt: {e}"
            )

    uncollapsed_prompt = _strip_cjk_noise(final_prompt)
    final_prompt = uncollapsed_prompt

    if getattr(context, "generated_prompt_path", None) is not None:
        generated_instruction_path = Path(context.generated_prompt_path).resolve()
    else:
        from ae.core.config.settings import Settings

        raw_cfg = getattr(context, "config_path", None)
        cfg_path = raw_cfg if isinstance(raw_cfg, (str, Path)) else None
        settings = Settings.load(config_path=cfg_path, load_env_file=False)
        generated_instruction_path = Path(settings.paths.generated_prompt_file).resolve()

    if getattr(context, "infer_schema_constraints", True):
        candidate_prompt_for_write = uncollapsed_prompt
        if compile_to_desc and not reused_cached_prompt:
            try:
                raw_schema_dict = yaml.safe_load(context.schema) or {}
                raw_fields = raw_schema_dict.get("fields") or {}
                base_desc_map = {
                    k: str(v.get("description") or "").strip()
                    for k, v in raw_fields.items()
                    if isinstance(v, dict)
                }
            except Exception:
                base_desc_map = {}
            candidate_prompt_for_write = _collapse_prompt_sections_for_cpse(
                uncollapsed_prompt,
                effective_compiled_columns,
                fields=fields,
                base_descriptions=base_desc_map,
                max_desc_chars=max_desc_chars,
            )

        try:
            from ae.semantic_optimization.steps.schema_refinement import run_schema_refinement

            refined_schema_path = run_schema_refinement(
                context=context,
                df_gt=df_gt,
                id_col=id_col,
                compiled_columns=effective_compiled_columns,
                final_prompt=candidate_prompt_for_write,
                active_norm_ids=active_norm_ids,
            )
            if refined_schema_path is not None:
                logger.info(f"Saved refined schema configuration to {refined_schema_path}")
                if compile_to_desc:
                    final_prompt = candidate_prompt_for_write
        except Exception as e:
            logger.warning(f"Schema constraint inference skipped or fell back to base schema: {e}")
            final_prompt = uncollapsed_prompt

    atomic_write_text(generated_instruction_path, final_prompt)

    if iter_num is not None:
        iter_prompt_path = context.artifacts.get_path(
            "generalization", "", "candidate_prompt.txt", iteration=iter_num
        )
        atomic_write_text_with_sidecar(
            iter_prompt_path,
            final_prompt,
            iter_prompt_path.with_suffix(".txt.sha256"),
            prompt_cache_key,
        )

    logger.info(
        "Successfully assembled and saved generated instruction prompt to "
        f"{generated_instruction_path}"
    )

    logger.info("Finished Unified Rule Synthesis & Generalization")
    return False
