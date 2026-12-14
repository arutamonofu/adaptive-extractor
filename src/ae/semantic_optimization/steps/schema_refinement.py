"""Schema constraint inference and safe refinement step for Reverse Engineering."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import dspy
import pandas as pd

from ae.core.schema.config import FieldSpec, SchemaConfig
from ae.core.schema.loader import load_schema_from_yaml, save_schema_to_yaml
from ae.core.schema.quantity_validators import _parse_decimal_number
from ae.core.utils import normalize_document_key
from ae.semantic_optimization.context import RunContext
from ae.semantic_optimization.models import (
    FieldConstraintProposal,
    GeneralizedColumnsOutput,
    SchemaRefinementOutput,
)
from ae.semantic_optimization.signatures.schema import SchemaConstraintInference

logger = logging.getLogger(__name__)

_MAX_ENUM_CHOICES = 25
_DEFAULT_MIN_ENUM_DOC_SUPPORT = 4
_MAX_EXHAUSTIVE_DISTINCT_VALUES = 50


def _is_value_explicit_in_prompt(value: str, prompt_text: str) -> bool:
    (
        "Return True if a discrete value appears explicitly (quoted if 1-char) in the extraction "
        "prompt."
    )
    return _is_quoted_or_word_explicit_in_prompt(value, prompt_text)


def build_column_profiles(
    df_gt: pd.DataFrame,
    schema_config: SchemaConfig,
    active_norm_ids: Optional[set[str]],
    id_col: str,
    compiled_columns: Dict[str, GeneralizedColumnsOutput],
) -> Dict[str, Dict[str, Any]]:
    """Build per-column empirical profiles strictly from active training documents."""
    if active_norm_ids is not None:
        if id_col in df_gt.columns:
            doc_keys = df_gt[id_col].astype(str).apply(normalize_document_key)
            train_df = df_gt[doc_keys.isin(active_norm_ids)]
        elif len(active_norm_ids) == 0:
            train_df = df_gt.iloc[0:0]
        else:
            train_df = df_gt
    else:
        train_df = df_gt

    profiles: Dict[str, Dict[str, Any]] = {}
    total_rows = int(len(train_df))
    has_id_col = id_col in train_df.columns and not train_df.empty
    train_doc_keys = (
        train_df[id_col].astype(str).apply(normalize_document_key).tolist()
        if has_id_col
        else []
    )
    active_docs_count = (
        len(active_norm_ids)
        if active_norm_ids is not None
        else (len(set(train_doc_keys)) if train_doc_keys else 0)
    )

    for field_name, spec in schema_config.fields.items():
        col_key = field_name.lower().strip()
        observed: List[str] = []
        value_counts: Dict[str, int] = {}
        value_docs: Dict[str, set[str]] = {}
        null_count = total_rows

        if col_key in train_df.columns:
            series = train_df[col_key]
            for row_idx, raw_val in enumerate(series.tolist()):
                if pd.isna(raw_val):
                    continue
                val = str(raw_val).strip()
                if not val:
                    continue
                observed.append(val)
                value_counts[val] = value_counts.get(val, 0) + 1
                if train_doc_keys:
                    value_docs.setdefault(val, set()).add(train_doc_keys[row_idx])
            null_count = total_rows - len(observed)

        sorted_counts = sorted(value_counts.items(), key=lambda x: (-x[1], x[0]))
        distinct_count = len(value_counts)
        non_null_count = len(observed)
        uniqueness_ratio = round(distinct_count / non_null_count, 4) if non_null_count > 0 else 0.0

        profile: Dict[str, Any] = {
            "declared_type": getattr(spec.type, "__name__", str(spec.type)),
            "required": spec.required,
            "active_docs_count": active_docs_count,
            "total_rows": total_rows,
            "non_null_count": non_null_count,
            "null_count": null_count,
            "distinct_count": distinct_count,
            "uniqueness_ratio": uniqueness_ratio,
            "single_doc_values_count": sum(1 for docs in value_docs.values() if len(docs) == 1),
            "multi_doc_values_count": sum(1 for docs in value_docs.values() if len(docs) >= 2),
            "top_values": [
                {
                    "value": v,
                    "count": c,
                    "doc_count": len(value_docs.get(v, set())),
                }
                for v, c in sorted_counts[:20]
            ],
        }

        if distinct_count <= 50:
            profile["all_observed_values"] = [v for v, _ in sorted_counts]
            if value_docs:
                profile["value_doc_support"] = {
                    v: len(value_docs.get(v, set())) for v, _ in sorted_counts
                }

        if observed:
            lengths = [len(v) for v in observed]
            profile["min_length"] = min(lengths)
            profile["max_length"] = max(lengths)

            if spec.type in (int, float):
                nums: List[float] = []
                for v in observed:
                    parsed = _parse_decimal_number(
                        v,
                        thousands_sep=getattr(spec, "thousands_sep", None),
                        decimal_separator=getattr(spec, "decimal_separator", None),
                    )
                    if parsed is not None:
                        nums.append(parsed)
                if nums and len(nums) == len(observed):
                    profile["numeric_min"] = min(nums)
                    profile["numeric_max"] = max(nums)

        cc = compiled_columns.get(field_name) or compiled_columns.get(col_key)
        if cc is not None:
            if cc.Semantic_Core_generalized:
                profile["semantic_core"] = cc.Semantic_Core_generalized
            if cc.Instructions.Transformation_Instructions:
                profile["transformation_instructions"] = list(
                    cc.Instructions.Transformation_Instructions
                )
            if cc.Instructions.Column_Inclusion_Instructions:
                profile["inclusion_instructions"] = list(
                    cc.Instructions.Column_Inclusion_Instructions
                )
            if cc.Instructions.Column_Exclusion_Instructions:
                profile["exclusion_instructions"] = list(
                    cc.Instructions.Column_Exclusion_Instructions
                )

        profiles[field_name] = profile

    return profiles


def _extract_field_prompt_scope(field_name: str, prompt_text: str) -> str:
    (
        "Return only the target field's section from a sectioned prompt (or whole text if "
        "unsectioned)."
    )
    if not prompt_text or not prompt_text.strip():
        return ""
    from ae.semantic_optimization.steps.generalization import _clean_header, parse_prompt_sections

    sections = parse_prompt_sections(prompt_text)
    target_key = field_name.strip().upper()
    matched = [
        sec_text
        for key, sec_text in sections
        if key == target_key or _clean_header(sec_text) == target_key
    ]
    if matched:
        return "\n\n".join(matched)
    # If the prompt is sectioned (contains '---' or multiple sections), do NOT fall back
    # to other fields' sections or preamble!
    if re.search(r"(?m)^[ \t]*---[ \t]*\r?$", prompt_text) or len(sections) > 1:
        return ""
    return prompt_text


def _format_compiled_col_for_grounding(
    compiled_col: Optional[GeneralizedColumnsOutput],
) -> str:
    """Format a column's generalized rules into text for prompt-grounding checks."""
    if compiled_col is None:
        return ""
    lines: List[str] = []
    if compiled_col.Semantic_Core_generalized:
        lines.append(compiled_col.Semantic_Core_generalized)
    instr = getattr(compiled_col, "Instructions", None)
    if instr is not None:
        lines.extend(getattr(instr, "Column_Inclusion_Instructions", None) or [])
        lines.extend(getattr(instr, "Column_Exclusion_Instructions", None) or [])
        lines.extend(getattr(instr, "Transformation_Instructions", None) or [])
    return "\n".join(str(x).strip() for x in lines if str(x or "").strip())


def _resolve_field_grounding_scope(
    field_name: str,
    prompt_text: str,
    *,
    baseline_prompt: str = "",
    compiled_col: Optional[GeneralizedColumnsOutput] = None,
) -> str:
    """Collect field-scoped text from final prompt, baseline prompt, and compiled column rules."""
    parts: List[str] = []
    final_scope = _extract_field_prompt_scope(field_name, prompt_text)
    if final_scope:
        parts.append(final_scope)
    if baseline_prompt and baseline_prompt.strip():
        base_scope = _extract_field_prompt_scope(field_name, baseline_prompt)
        if base_scope:
            parts.append(base_scope)
    col_scope = _format_compiled_col_for_grounding(compiled_col)
    if col_scope:
        parts.append(col_scope)
    return "\n\n".join(parts)


def _passes_enum_doc_support_gate(
    field_name: str,
    profile: Dict[str, Any],
    min_enum_doc_support: int,
    prompt_text: str = "",
    *,
    baseline_prompt: str = "",
    compiled_col: Optional[GeneralizedColumnsOutput] = None,
) -> bool:
    """Return True if empirical document support justifies closing a string field into an enum."""
    distinct_count = profile.get("distinct_count")
    observed_values = profile.get("all_observed_values")
    if (
        not observed_values
        or (isinstance(distinct_count, int) and distinct_count > _MAX_EXHAUSTIVE_DISTINCT_VALUES)
    ):
        logger.warning(
            f"Skipping proposed closed enum for '{field_name}': "
            f"distinct_count={distinct_count} exceeds {_MAX_EXHAUSTIVE_DISTINCT_VALUES} or "
            "observed values unavailable"
        )
        return False

    active_docs = profile.get("active_docs_count")
    if active_docs is not None and active_docs < min_enum_doc_support:
        logger.warning(
            f"Skipping proposed closed enum for '{field_name}': "
            f"active_docs_count={active_docs} < {min_enum_doc_support} (doc_support gate)"
        )
        return False

    field_prompt = _resolve_field_grounding_scope(
        field_name,
        prompt_text,
        baseline_prompt=baseline_prompt,
        compiled_col=compiled_col,
    )
    value_doc_support = profile.get("value_doc_support")
    if isinstance(value_doc_support, dict) and value_doc_support:
        unbacked_singletons = [
            v
            for v, dc in value_doc_support.items()
            if dc == 1 and not _is_value_explicit_in_prompt(v, field_prompt)
        ]
        if unbacked_singletons:
            logger.warning(
                f"Skipping proposed closed enum for '{field_name}': "
                f"unbacked doc_count==1 value(s) ({unbacked_singletons[:5]})"
            )
            return False

    return True


def _is_quoted_or_word_explicit_in_prompt(value: str, prompt_text: str) -> bool:
    """Return True if a literal value appears explicitly (quoted if 1-char) in prompt_text."""
    if not prompt_text or not value:
        return False
    val = value.strip()
    if not val:
        return False
    if len(val) == 1:
        return f"'{val}'" in prompt_text or f'"{val}"' in prompt_text
    if re.fullmatch(r"[A-Za-z0-9_.-]+", val):
        return bool(
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(val)}(?![A-Za-z0-9_])", prompt_text)
        )
    return val in prompt_text


def _is_default_prompt_grounded(
    field_name: str,
    default_val: str,
    prompt_text: str,
    *,
    baseline_prompt: str = "",
    compiled_col: Optional[GeneralizedColumnsOutput] = None,
) -> bool:
    (
        "Return True when default_val is explicitly grounded in the target field's section of "
        "prompt_text."
    )
    field_prompt = _resolve_field_grounding_scope(
        field_name,
        prompt_text,
        baseline_prompt=baseline_prompt,
        compiled_col=compiled_col,
    )
    if not field_prompt or not default_val:
        return False
    val = default_val.strip()
    if not val:
        return False
    if len(val) == 1:
        if not (f"'{val}'" in field_prompt or f'"{val}"' in field_prompt):
            return False
    elif not _is_quoted_or_word_explicit_in_prompt(val, field_prompt):
        return False
    low_prompt = field_prompt.lower()
    return (
        field_name.lower() in low_prompt
        or "default" in low_prompt
        or "omitted" in low_prompt
        or "not stated" in low_prompt
        or "if absent" in low_prompt
        or "if missing" in low_prompt
    )


def _is_pattern_prompt_grounded(
    field_name: str,
    pattern: str,
    prompt_text: str,
    *,
    baseline_prompt: str = "",
    compiled_col: Optional[GeneralizedColumnsOutput] = None,
) -> bool:
    (
        "Return True when regex pattern (or its explicit closed alternatives) is grounded in target"
        " field's section."
    )
    field_prompt = _resolve_field_grounding_scope(
        field_name,
        prompt_text,
        baseline_prompt=baseline_prompt,
        compiled_col=compiled_col,
    )
    if not field_prompt or not pattern:
        return False
    pat = pattern.strip()
    if not pat:
        return False
    core = re.sub(r"^\^|\$$", "", pat)
    if (len(pat) >= 4 and pat in field_prompt) or (len(core) >= 4 and core in field_prompt):
        return True
    m = re.fullmatch(r"\^?\((?:\?:)?([^()]+)\)\$?", pat)
    if m and "|" in m.group(1):
        branches = [b.strip() for b in m.group(1).split("|") if b.strip()]
        if branches and all(
            _is_quoted_or_word_explicit_in_prompt(b.replace("\\", ""), field_prompt)
            for b in branches
        ):
            return field_name.lower() in field_prompt.lower() or all(
                f"'{b}'" in field_prompt or f'"{b}"' in field_prompt
                for b in branches
                if len(b) == 1
            )
    return False


def _passes_constraint_doc_support_gate(
    field_name: str,
    profile: Dict[str, Any],
    min_doc_support: int,
    constraint_kind: str,
) -> bool:
    (
        "Return True if active training document count meets min_doc_support for pattern/default "
        "constraints."
    )
    active_docs = profile.get("active_docs_count")
    if active_docs is not None and active_docs < min_doc_support:
        logger.warning(
            f"Skipping proposed {constraint_kind} for '{field_name}': "
            f"active_docs_count={active_docs} < {min_doc_support} (doc_support gate)"
        )
        return False
    return True


def _coerce_default_for_field_spec(raw_default: Any, spec: FieldSpec) -> tuple[bool, Any]:
    """Validate and coerce a proposed default value to match ``spec.type``."""
    if raw_default is None:
        return (False, None)

    target_type = spec.type
    if target_type is str:
        s = str(raw_default).strip()
        return (True, s) if s else (False, None)

    if target_type is bool:
        if isinstance(raw_default, bool):
            return (True, raw_default)
        if isinstance(raw_default, str):
            low = raw_default.strip().lower()
            if low in ("true", "1", "yes"):
                return (True, True)
            if low in ("false", "0", "no"):
                return (True, False)
        return (False, None)

    if target_type is int:
        if isinstance(raw_default, bool):
            return (False, None)
        val_int: Optional[int] = None
        if isinstance(raw_default, int):
            val_int = raw_default
        elif isinstance(raw_default, float):
            if math.isfinite(raw_default) and raw_default.is_integer():
                val_int = int(raw_default)
        elif isinstance(raw_default, str):
            s = raw_default.strip()
            if re.fullmatch(r"[+-]?\d+", s):
                val_int = int(s)
        if val_int is None:
            return (False, None)
        if spec.min_value is not None and val_int < spec.min_value:
            return (False, None)
        if spec.max_value is not None and val_int > spec.max_value:
            return (False, None)
        return (True, val_int)

    if target_type is float:
        if isinstance(raw_default, bool):
            return (False, None)
        val_float: Optional[float] = None
        if isinstance(raw_default, (int, float)):
            cand = float(raw_default)
            if math.isfinite(cand):
                val_float = cand
        elif isinstance(raw_default, str):
            s = raw_default.strip()
            if s:
                if spec.decimal_separator == ",":
                    s = s.replace(",", ".")
                try:
                    cand = float(s)
                    if math.isfinite(cand):
                        val_float = cand
                except ValueError:
                    val_float = None
        if val_float is None:
            return (False, None)
        if spec.min_value is not None and val_float < spec.min_value:
            return (False, None)
        if spec.max_value is not None and val_float > spec.max_value:
            return (False, None)
        return (True, val_float)

    # Disallow automatic default_value for list/dict/SubRecord/Literal/other complex types
    return (False, None)


def synthesize_compact_field_description_with_overflow(
    compiled_col: Optional[GeneralizedColumnsOutput] = None,
    existing_description: Optional[str] = None,
    *,
    proposal_description: Optional[str] = None,
    max_chars: int = 400,
) -> tuple[Optional[str], List[tuple[str, str]]]:
    (
        "Compile concise per-column semantic rules into field.description and return overflow "
        "rules."
    )
    budget = max(80, int(max_chars or 400))
    core_text = ""
    trn_items: List[str] = []
    inc_items: List[str] = []
    exc_items: List[str] = []

    if compiled_col is not None:
        core_text = " ".join(
            str(getattr(compiled_col, "Semantic_Core_generalized", "") or "").split()
        ).strip()
        instr = getattr(compiled_col, "Instructions", None)
        if instr is not None:
            trn_items = [
                " ".join(str(x or "").split()).strip()
                for x in (getattr(instr, "Transformation_Instructions", None) or [])
                if str(x or "").strip()
            ]
            inc_items = [
                " ".join(str(x or "").split()).strip()
                for x in (getattr(instr, "Column_Inclusion_Instructions", None) or [])
                if str(x or "").strip()
            ]
            exc_items = [
                " ".join(str(x or "").split()).strip()
                for x in (getattr(instr, "Column_Exclusion_Instructions", None) or [])
                if str(x or "").strip()
            ]

    has_instructions = bool(trn_items or inc_items or exc_items)
    if not has_instructions:
        if existing_description and str(existing_description).strip():
            return (existing_description, [])
        fallback = core_text or " ".join(str(proposal_description or "").split()).strip()
        if not fallback:
            return (existing_description, [])
        if len(fallback) <= budget:
            return (fallback, [])
        return (fallback[: max(1, budget - 3)].rstrip() + "...", [])

    ordered_items: List[tuple[str, str, str]] = []
    seen_norm: set[str] = set()

    def _queue_item(cat: str, prefix: str, raw_text: str) -> None:
        if not raw_text:
            return
        full = f"{prefix}{raw_text}" if prefix else raw_text
        norm = full.lower().rstrip(".")
        if norm in seen_norm:
            return
        seen_norm.add(norm)
        ordered_items.append((cat, prefix, raw_text))

    if core_text:
        _queue_item("core", "", core_text)
    if trn_items:
        _queue_item("transformation", "Normalize: ", trn_items[0])
    if inc_items:
        _queue_item("inclusion", "Include: ", inc_items[0])
    if exc_items:
        _queue_item("exclusion", "Exclude: ", exc_items[0])
    for item in trn_items[1:]:
        _queue_item("transformation", "Normalize: ", item)
    for item in inc_items[1:]:
        _queue_item("inclusion", "Include: ", item)
    for item in exc_items[1:]:
        _queue_item("exclusion", "Exclude: ", item)

    assembled = ""
    overflow: List[tuple[str, str]] = []
    for cat, prefix, raw_text in ordered_items:
        full = f"{prefix}{raw_text}" if prefix else raw_text
        punct_part = full.rstrip(".") + "."
        cand = f"{assembled} {punct_part}".strip() if assembled else punct_part
        if len(cand) <= budget:
            assembled = cand
        elif not assembled and cat == "core":
            assembled = punct_part[: max(1, budget - 3)].rstrip() + "..."
        else:
            if cat != "core":
                overflow.append((cat, raw_text))
            continue

    if not assembled and overflow:
        first_cat, first_raw = overflow[0]
        prefix = {
            "transformation": "Normalize: ",
            "inclusion": "Include: ",
            "exclusion": "Exclude: ",
        }.get(first_cat, "")
        punct_part = f"{prefix}{first_raw}".rstrip(".") + "."
        assembled = punct_part[: max(1, budget - 3)].rstrip() + "..."

    if overflow:
        logger.warning(
            f"CPSE field description budget ({budget} chars) overflowed for {len(overflow)} "
            "rule(s); "
            "retaining overflow rules in prompt section."
        )

    return (assembled or existing_description, overflow)


def synthesize_compact_field_description(
    compiled_col: Optional[GeneralizedColumnsOutput] = None,
    existing_description: Optional[str] = None,
    *,
    proposal_description: Optional[str] = None,
    max_chars: int = 400,
) -> Optional[str]:
    (
        "Compile concise per-column semantic definition & normalization rules into "
        "field.description (CPSE)."
    )
    desc, _ = synthesize_compact_field_description_with_overflow(
        compiled_col=compiled_col,
        existing_description=existing_description,
        proposal_description=proposal_description,
        max_chars=max_chars,
    )
    return desc


def apply_schema_refinements(
    base_config: SchemaConfig,
    refinement: SchemaRefinementOutput,
    column_profiles: Dict[str, Dict[str, Any]],
    min_enum_doc_support: int = _DEFAULT_MIN_ENUM_DOC_SUPPORT,
    prompt_text: str = "",
    *,
    baseline_prompt: str = "",
    compiled_columns: Optional[Dict[str, GeneralizedColumnsOutput]] = None,
    update_descriptions: bool = False,
    max_description_chars: int = 400,
) -> SchemaConfig:
    """Safely merge proposed field constraints into a copy of SchemaConfig with guardrails."""
    refined = copy.deepcopy(base_config)
    proposals_exact: Dict[str, FieldConstraintProposal] = {
        p.field_name.strip(): p for p in refinement.fields if p.field_name and p.field_name.strip()
    }
    proposals_lower: Dict[str, FieldConstraintProposal] = {
        k.lower(): v for k, v in proposals_exact.items()
    }
    compiled_exact = {
        str(k).strip(): v for k, v in (compiled_columns or {}).items() if k and str(k).strip()
    }
    compiled_lower = {k.lower(): v for k, v in compiled_exact.items()}
    profiles_lower = {str(k).strip().lower(): v for k, v in column_profiles.items()}

    for field_name, spec in refined.fields.items():
        field_key = field_name.strip().lower()
        proposal = proposals_exact.get(field_name) or proposals_lower.get(field_key)
        cc = compiled_exact.get(field_name) or compiled_lower.get(field_key)

        # 1. Description: CPSE iterative update when enabled, else legacy fill-when-empty
        if update_descriptions:
            synthesized = synthesize_compact_field_description(
                cc,
                spec.description,
                proposal_description=proposal.description if proposal is not None else None,
                max_chars=max_description_chars,
            )
            if synthesized:
                spec.description = synthesized
        elif (
            proposal is not None
            and not spec.description
            and proposal.description
            and proposal.description.strip()
        ):
            spec.description = proposal.description.strip()

        if proposal is None:
            continue

        profile = column_profiles.get(field_name) or profiles_lower.get(field_key, {})
        observed_values: Optional[List[str]] = profile.get("all_observed_values")
        distinct_count = profile.get("distinct_count")
        exceeds_exhaustive = observed_values is None or (
            isinstance(distinct_count, int) and distinct_count > _MAX_EXHAUSTIVE_DISTINCT_VALUES
        )

        # 2. Closed enum choices (only for str fields without existing choices + doc_support gate)
        if (
            spec.type is str
            and not spec.choices
            and proposal.is_closed_enum
            and proposal.choices
        ):
            cleaned_choices = list(
                dict.fromkeys(str(c).strip() for c in proposal.choices if str(c).strip())
            )
            if (
                not exceeds_exhaustive
                and observed_values
                and 1 <= len(cleaned_choices) <= _MAX_ENUM_CHOICES
                and _passes_enum_doc_support_gate(
                    field_name,
                    profile,
                    min_enum_doc_support,
                    prompt_text=prompt_text,
                    baseline_prompt=baseline_prompt,
                    compiled_col=cc,
                )
            ):
                if all(v in cleaned_choices for v in observed_values):
                    spec.choices = cleaned_choices
                else:
                    missing = [v for v in observed_values if v not in cleaned_choices]
                    logger.warning(
                        f"Skipping proposed choices for '{field_name}': missing observed train GT "
                        f"values {missing}"
                    )

        # 3. Default value (only for optional scalar fields without existing default + doc_support
        # gate)
        if not spec.required and spec.default is None and proposal.default_value is not None:
            raw_cand_default = str(proposal.default_value).strip()
            ok_default, typed_default = _coerce_default_for_field_spec(proposal.default_value, spec)
            if not ok_default:
                logger.warning(
                    f"Skipping proposed default {proposal.default_value!r} for '{field_name}': "
                    f"incompatible with declared type {spec.type}"
                )
            elif raw_cand_default:
                default_min_support = (
                    1
                    if _is_default_prompt_grounded(
                        field_name,
                        raw_cand_default,
                        prompt_text,
                        baseline_prompt=baseline_prompt,
                        compiled_col=cc,
                    )
                    else min_enum_doc_support
                )
                if _passes_constraint_doc_support_gate(
                    field_name, profile, default_min_support, "default_value"
                ):
                    if not spec.choices or typed_default in spec.choices:
                        spec.default = typed_default
                    else:
                        logger.warning(
                            f"Skipping proposed default {typed_default!r} for '{field_name}': not "
                            f"in choices {spec.choices}"
                        )

        # 4. Regex pattern (conservative: doc_support gate, full observed coverage, no >50 bypass)
        if spec.type is str and not spec.pattern and proposal.pattern:
            pattern_min_support = (
                1
                if _is_pattern_prompt_grounded(
                    field_name,
                    proposal.pattern,
                    prompt_text,
                    baseline_prompt=baseline_prompt,
                    compiled_col=cc,
                )
                else min_enum_doc_support
            )
            if exceeds_exhaustive or not observed_values:
                logger.warning(
                    f"Skipping proposed pattern {proposal.pattern!r} for '{field_name}': "
                    "cannot verify regex against full observed values (empty or distinct_count > "
                    "50)"
                )
            elif _passes_constraint_doc_support_gate(
                field_name, profile, pattern_min_support, "pattern"
            ):
                try:
                    compiled_re = re.compile(proposal.pattern)
                    if all(compiled_re.search(v) for v in observed_values):
                        spec.pattern = proposal.pattern
                    else:
                        logger.warning(
                            f"Skipping proposed pattern {proposal.pattern!r} for '{field_name}': "
                            "does not match all observed train GT values"
                        )
                except re.error as exc:
                    logger.warning(
                        f"Skipping invalid regex pattern {proposal.pattern!r} for '{field_name}': "
                        f"{exc}"
                    )

        # 5. Numeric bounds (only for int/float fields, gated by doc_support and consistent with
        # observed values)
        if spec.type in (int, float) and (
            (spec.min_value is None and proposal.min_value is not None)
            or (spec.max_value is None and proposal.max_value is not None)
        ):
            if _passes_constraint_doc_support_gate(
                field_name, profile, min_enum_doc_support, "numeric_bounds"
            ):
                obs_min = profile.get("numeric_min")
                obs_max = profile.get("numeric_max")
                cand_min = proposal.min_value if spec.min_value is None else spec.min_value
                cand_max = proposal.max_value if spec.max_value is None else spec.max_value

                if (
                    spec.min_value is None
                    and proposal.min_value is not None
                    and obs_min is not None
                    and cand_min is not None
                    and math.isfinite(cand_min)
                    and cand_min <= obs_min
                ):
                    if cand_max is None or cand_min <= cand_max:
                        if (
                            not isinstance(spec.default, (int, float))
                            or isinstance(spec.default, bool)
                            or cand_min <= spec.default
                        ):
                            spec.min_value = cand_min
                if (
                    spec.max_value is None
                    and proposal.max_value is not None
                    and obs_max is not None
                    and cand_max is not None
                    and math.isfinite(cand_max)
                    and cand_max >= obs_max
                ):
                    if spec.min_value is None or spec.min_value <= cand_max:
                        if (
                            not isinstance(spec.default, (int, float))
                            or isinstance(spec.default, bool)
                            or spec.default <= cand_max
                        ):
                            spec.max_value = cand_max

    if refined.get_schema_hash() != base_config.get_schema_hash():
        raise AssertionError(
            "Schema refinement mutated structural schema_hash "
            f"({base_config.get_schema_hash()} -> {refined.get_schema_hash()})"
        )
    return refined


def run_schema_refinement(
    context: RunContext,
    df_gt: pd.DataFrame,
    id_col: str,
    compiled_columns: Dict[str, GeneralizedColumnsOutput],
    final_prompt: str,
    active_norm_ids: Optional[set[str]] = None,
) -> Optional[Path]:
    """Infer and persist refined schema constraints without mutating source schema.yaml."""
    if not getattr(context, "infer_schema_constraints", True):
        return None

    base_config = load_schema_from_yaml(
        context.schema_path,
        instruction_path=context.generated_prompt_path,
    )
    norm_ids = active_norm_ids if active_norm_ids is not None else (
        {normalize_document_key(d) for d in context.doc_ids} if context.doc_ids else set()
    )
    column_profiles = build_column_profiles(
        df_gt=df_gt,
        schema_config=base_config,
        active_norm_ids=norm_ids,
        id_col=id_col,
        compiled_columns=compiled_columns,
    )

    iter_num = context.current_iteration
    force_recompute = not getattr(context, "resume", False)
    refinement_artifact = context.artifacts.get_path(
        "generalization", "", "schema_refinement.json", iteration=iter_num
    )

    raw_min_support = getattr(context, "min_enum_doc_support", _DEFAULT_MIN_ENUM_DOC_SUPPORT)
    min_support = (
        raw_min_support
        if isinstance(raw_min_support, int) and raw_min_support >= 1
        else _DEFAULT_MIN_ENUM_DOC_SUPPORT
    )
    raw_col_batch_size = getattr(context, "column_batch_size", 10)
    col_batch_size = (
        max(1, int(raw_col_batch_size))
        if isinstance(raw_col_batch_size, int) and not isinstance(raw_col_batch_size, bool)
        else 10
    )
    compile_descs = getattr(context, "compile_column_rules_to_schema_descriptions", True)
    update_descriptions = compile_descs if isinstance(compile_descs, bool) else True

    def _scope_prompt_for_batch(
        prompt_text: str, batch_fields: List[str], all_fields: List[str]
    ) -> str:
        if not prompt_text or not prompt_text.strip():
            return prompt_text
        from ae.semantic_optimization.steps.generalization import parse_prompt_sections

        all_upper = {f.strip().upper() for f in all_fields}
        batch_upper = {f.strip().upper() for f in batch_fields}
        secs = parse_prompt_sections(prompt_text, known_upper_fields=all_upper)
        if len(secs) <= 1:
            return prompt_text
        scoped = [sec_txt for key, sec_txt in secs if key not in all_upper or key in batch_upper]
        return ("\n\n---\n\n".join(scoped).strip() + "\n") if scoped else prompt_text

    def _compute_refinement() -> SchemaRefinementOutput:
        predictor = dspy.Predict(SchemaConstraintInference)
        field_names = list(column_profiles.keys())
        field_batches = [
            field_names[i : i + col_batch_size]
            for i in range(0, len(field_names), col_batch_size)
        ]
        if len(field_batches) <= 1:
            profiles_json = json.dumps(column_profiles, ensure_ascii=False, indent=2)
            resp = predictor(
                extraction_schema=context.schema,
                baseline_prompt=context.baseline_prompt,
                generated_prompt=final_prompt,
                column_profiles=profiles_json,
                min_enum_doc_support=min_support,
            )
            return resp.refinement

        merged_fields: List[FieldConstraintProposal] = []
        seen_lower: set[str] = set()
        for batch_fields in field_batches:
            batch_profiles = {f: column_profiles[f] for f in batch_fields}
            profiles_json = json.dumps(batch_profiles, ensure_ascii=False, indent=2)
            scoped_prompt = _scope_prompt_for_batch(final_prompt, batch_fields, field_names)
            try:
                resp = predictor(
                    extraction_schema=context.schema,
                    baseline_prompt=context.baseline_prompt,
                    generated_prompt=scoped_prompt,
                    column_profiles=profiles_json,
                    min_enum_doc_support=min_support,
                )
                batch_out = getattr(resp, "refinement", None)
                for item in getattr(batch_out, "fields", None) or []:
                    key = str(getattr(item, "field_name", "") or "").strip().lower()
                    if key and key not in seen_lower:
                        seen_lower.add(key)
                        merged_fields.append(item)
            except Exception as batch_exc:
                if not update_descriptions:
                    raise
                logger.warning(
                    f"SchemaConstraintInference batch ({batch_fields[:3]}...) failed: {batch_exc}"
                )
        return SchemaRefinementOutput(fields=merged_fields)

    cache_key = hashlib.sha256(
        json.dumps(
            {
                "extraction_schema": context.schema,
                "baseline_prompt": context.baseline_prompt,
                "generated_prompt": final_prompt,
                "column_profiles": column_profiles,
                "min_enum_doc_support": min_support,
                "column_batch_size": col_batch_size,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    try:
        refinement: SchemaRefinementOutput = context.artifacts.load_or_compute(
            refinement_artifact,
            _compute_refinement,
            SchemaRefinementOutput,
            force_recompute=force_recompute,
            cache_key=cache_key,
        )
    except Exception as exc:
        if not update_descriptions:
            raise
        logger.warning(
            f"SchemaConstraintInference failed ({exc}); compiling deterministic CPSE "
            "field descriptions without inferred enum/numeric constraints."
        )
        refinement = SchemaRefinementOutput(fields=[])

    raw_max_desc = getattr(context, "max_field_description_chars", 400)
    max_desc_chars = (
        int(raw_max_desc)
        if isinstance(raw_max_desc, int) and not isinstance(raw_max_desc, bool)
        else 400
    )
    refine_kwargs: Dict[str, Any] = {
        "min_enum_doc_support": min_support,
        "prompt_text": final_prompt or "",
        "baseline_prompt": getattr(context, "baseline_prompt", "") or "",
    }
    if update_descriptions:
        refine_kwargs["compiled_columns"] = compiled_columns
        refine_kwargs["update_descriptions"] = True
        refine_kwargs["max_description_chars"] = max_desc_chars
    refined_config = apply_schema_refinements(
        base_config,
        refinement,
        column_profiles,
        **refine_kwargs,
    )
    output_schema_path = Path(context.generated_schema_path).resolve()
    save_schema_to_yaml(refined_config, output_schema_path)

    if iter_num is not None:
        iter_schema_path = context.artifacts.get_path(
            "generalization", "", "candidate_schema.yaml", iteration=iter_num
        )
        save_schema_to_yaml(refined_config, iter_schema_path)

    return output_schema_path
