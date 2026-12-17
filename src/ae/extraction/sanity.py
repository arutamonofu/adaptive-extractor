"""Domain-independent sanity checks for LLM structured extraction outputs."""

from __future__ import annotations

import logging
import re
import types
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import (
    Annotated,
    Any,
    Dict,
    Iterable,
    List,
    Optional,
    Sequence,
    Type,
    Union,
    get_args,
    get_origin,
)

from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, ValidationError

from ae.core.schema.dynamic_models import (
    _resolve_record_model,
    extract_compute_validators,
    extract_field_validators,
    extract_schema_field_constraints,
)
from ae.core.schema.normalization import is_missing_value_marker
from ae.core.schema.quantity_validators import (
    _extract_referenced_names,
    validate_record_compute_validators,
)
from ae.core.schema.validators import validate_field_value

logger = logging.getLogger(__name__)

# Scripts universally permitted in scientific/technical extraction regardless of document language.
_ALWAYS_ALLOWED_SCRIPTS = frozenset({"LATIN", "GREEK"})

_XML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_XML_TAG_RE = re.compile(r"<[^>]+>")
_BLOCKQUOTE_RE = re.compile(r"(?m)^>\s*")
_REACTION_ARROW_RE = re.compile(r"<-->|-->|->|<-")


class StructuredOutputSanityError(OutputParserException):
    """Raised when structured output passes JSON syntax but fails decoding sanity checks."""

    def __init__(
        self,
        message: str,
        *,
        reasons: Optional[Sequence[str]] = None,
        field_names: Optional[Sequence[str]] = None,
        failed_record_indices: Optional[Sequence[int]] = None,
        partial_output: Optional[Any] = None,
    ) -> None:
        super().__init__(message)
        self.reasons = list(reasons or [])
        self.field_names = list(field_names or [])
        self.failed_record_indices: list[int] = sorted(
            set(int(i) for i in (failed_record_indices or []))
        )
        self.partial_output = partial_output


@dataclass(frozen=True)
class SanityCheckConfig:
    """Configuration for domain-independent structured output sanity validation."""

    enabled: bool = True
    check_control_chars: bool = True
    check_ungrounded_scripts: bool = True
    check_sticky_ungrounded_symbols: bool = True
    check_field_validators: bool = True
    min_records_for_collapse: int = 4
    collapse_ratio_threshold: float = 0.85


def _letter_script(ch: str) -> Optional[str]:
    """Return the Unicode script family for a letter character, or None for non-letters."""
    if not unicodedata.category(ch).startswith("L"):
        return None
    name = unicodedata.name(ch, "")
    if not name:
        return None
    return name.split(" ", 1)[0]


def _extract_scripts(text: str) -> set[str]:
    """Extract all Unicode letter script families present in text."""
    scripts: set[str] = set()
    for ch in text:
        script = _letter_script(ch)
        if script is not None:
            scripts.add(script)
    return scripts


def _find_corrupted_char(text: str) -> Optional[str]:
    """Return a description of the first replacement, control, or surrogate char if present."""
    for ch in text:
        code = ord(ch)
        if ch == "\ufffd":
            return "U+FFFD replacement character"
        if (code < 32 and ch not in ("\t", "\n", "\r")) or code == 0x7F:
            return f"control character U+{code:04X}"
        cat = unicodedata.category(ch)
        if cat in ("Co", "Cs"):
            return f"invalid/private-use character U+{code:04X}"
    return None


def _strip_document_markup(text: str) -> str:
    (
        "Strip XML/HTML tags, markdown blockquotes, and reaction arrows so markup does not falsely "
        "ground symbols."
    )
    cleaned = _XML_COMMENT_RE.sub(" ", text)
    cleaned = _XML_TAG_RE.sub(" ", cleaned)
    cleaned = _BLOCKQUOTE_RE.sub(" ", cleaned)
    cleaned = _REACTION_ARROW_RE.sub(" ", cleaned)
    return cleaned


def _schema_metadata_text(
    output_model: Optional[Type[BaseModel]],
    constraints: Dict[str, Dict[str, Any]],
) -> str:
    """Collect field names, descriptions, enum choices, and defaults as grounding text."""
    parts: List[str] = []
    if output_model is not None and getattr(output_model, "__name__", None):
        parts.append(output_model.__name__)
    for field_name, info in constraints.items():
        parts.append(field_name)
        desc = info.get("description")
        if isinstance(desc, str) and desc:
            parts.append(desc)
        default = info.get("default")
        if isinstance(default, str) and default:
            parts.append(default)
        for choice in info.get("enum") or []:
            if isinstance(choice, str) and choice:
                parts.append(choice)
    if output_model is not None and hasattr(output_model, "model_json_schema"):
        try:
            schema_json = output_model.model_json_schema()
            defs = schema_json.get("$defs", {}) if isinstance(schema_json, dict) else {}
            for def_name, def_schema in defs.items():
                if def_name in ("Record", "ExtractionOutput") or not isinstance(def_schema, dict):
                    continue
                props = def_schema.get("properties", {})
                if not isinstance(props, dict):
                    continue
                for sub_name, sub_prop in props.items():
                    parts.append(sub_name)
                    if not isinstance(sub_prop, dict):
                        continue
                    sub_desc = sub_prop.get("description")
                    if isinstance(sub_desc, str) and sub_desc:
                        parts.append(sub_desc)
                    sub_default = sub_prop.get("default")
                    if isinstance(sub_default, str) and sub_default:
                        parts.append(sub_default)
                    for sub_choice in sub_prop.get("enum") or []:
                        if isinstance(sub_choice, str) and sub_choice:
                            parts.append(sub_choice)
        except Exception:
            pass
    return "\n".join(parts)


def _iter_record_dicts(output: Any) -> List[Dict[str, Any]]:
    """Extract a list of record dictionaries from a BaseModel, dict, or list."""
    if output is None:
        return []
    if isinstance(output, BaseModel):
        if hasattr(output, "records") and isinstance(getattr(output, "records"), list):
            records = getattr(output, "records")
        else:
            return [output.model_dump(mode="python")]
    elif isinstance(output, dict):
        if isinstance(output.get("records"), list):
            records = output["records"]
        else:
            return [output]
    elif isinstance(output, list):
        records = output
    else:
        return []

    dicts: List[Dict[str, Any]] = []
    for rec in records:
        if isinstance(rec, BaseModel):
            dicts.append(rec.model_dump(mode="python"))
        elif isinstance(rec, dict):
            dicts.append(rec)
    return dicts


def _iter_string_values(value: Any) -> Iterable[str]:
    """Yield all string leaves from nested dict/list/BaseModel/scalar values."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, BaseModel):
        yield from _iter_string_values(value.model_dump(mode="python"))
    elif isinstance(value, dict):
        for k, v in value.items():
            yield from _iter_string_values(k)
            yield from _iter_string_values(v)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_string_values(item)


def _iter_record_objects(output: Any) -> List[Any]:
    """Extract mutable record objects (BaseModel or dict) from output."""
    if output is None:
        return []
    if isinstance(output, BaseModel):
        if hasattr(output, "records") and isinstance(getattr(output, "records"), list):
            return list(getattr(output, "records"))
        return [output]
    if isinstance(output, dict):
        if isinstance(output.get("records"), list):
            return list(output["records"])
        return [output]
    if isinstance(output, list):
        return list(output)
    return []


def _get_record_field(rec: Any, field_name: str) -> Any:
    if isinstance(rec, dict):
        return rec.get(field_name)
    return getattr(rec, field_name, None)


def _set_record_field(rec: Any, field_name: str, value: Any) -> None:
    if isinstance(rec, dict):
        rec[field_name] = value
    elif isinstance(rec, BaseModel):
        setattr(rec, field_name, value)


def _extract_nested_model_container(
    annotation: Any,
) -> tuple[Optional[str], Optional[Type[BaseModel]]]:
    """Return ('single'|'list'|'dict', SubModel) when an annotation holds a BaseModel."""
    if annotation is None:
        return None, None
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        return _extract_nested_model_container(args[0]) if args else (None, None)
    if origin in (Union, types.UnionType):
        for arg in get_args(annotation):
            if arg is type(None):
                continue
            kind, sub_cls = _extract_nested_model_container(arg)
            if sub_cls is not None:
                return kind, sub_cls
        return None, None
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return "single", annotation
    if origin in (list, tuple, set, frozenset):
        for arg in get_args(annotation):
            kind, sub_cls = _extract_nested_model_container(arg)
            if kind == "single" and sub_cls is not None:
                return "list", sub_cls
        return None, None
    if origin is dict:
        args = get_args(annotation)
        if len(args) == 2:
            kind, sub_cls = _extract_nested_model_container(args[1])
            if kind == "single" and sub_cls is not None:
                return "dict", sub_cls
        return None, None
    return None, None


def _annotation_allows_none(annotation: Any) -> bool:
    """Return True if a Pydantic field annotation accepts ``None``."""
    if annotation is Any or annotation is type(None):
        return True
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        return _annotation_allows_none(args[0]) if args else False
    if origin in (Union, types.UnionType):
        return any(arg is type(None) for arg in get_args(annotation))
    return False


def normalize_output_missing_markers(
    output: Any,
    *,
    output_model: Optional[Type[BaseModel]] = None,
) -> Any:
    """Normalize string/NaN missing-value sentinels to ``None`` in parsed output records.

    Domain-agnostic post-processing safeguard: operates only on fields whose model
    annotation accepts ``None`` (plus dict records without a model), leaving required
    non-nullable fields untouched so schema validation can reject them.
    """
    records = _iter_record_objects(output)
    if not records:
        return output
    record_model = _resolve_record_model(output_model) if output_model is not None else None

    def _normalize_node(obj: Any, model_cls: Optional[Type[BaseModel]]) -> None:
        if isinstance(obj, BaseModel):
            model_fields = getattr(model_cls or type(obj), "model_fields", {}) or {}
            for field_name, finfo in model_fields.items():
                current = _get_record_field(obj, field_name)
                if is_missing_value_marker(current):
                    if _annotation_allows_none(finfo.annotation):
                        _set_record_field(obj, field_name, None)
                    continue
                kind, sub_cls = _extract_nested_model_container(finfo.annotation)
                if sub_cls is not None and current is not None:
                    if kind == "single":
                        _normalize_node(current, sub_cls)
                    elif kind == "list" and isinstance(current, (list, tuple)):
                        for item in current:
                            _normalize_node(item, sub_cls)
                    elif kind == "dict" and isinstance(current, dict):
                        for item in current.values():
                            _normalize_node(item, sub_cls)
        elif isinstance(obj, dict):
            model_fields = getattr(model_cls, "model_fields", {}) if model_cls else {}
            for field_name, current in list(obj.items()):
                finfo = model_fields.get(field_name)
                if is_missing_value_marker(current):
                    if finfo is None or _annotation_allows_none(finfo.annotation):
                        obj[field_name] = None
                    continue
                if finfo is not None and current is not None:
                    kind, sub_cls = _extract_nested_model_container(finfo.annotation)
                    if sub_cls is not None:
                        if kind == "single":
                            _normalize_node(current, sub_cls)
                        elif kind == "list" and isinstance(current, (list, tuple)):
                            for item in current:
                                _normalize_node(item, sub_cls)
                        elif kind == "dict" and isinstance(current, dict):
                            for item in current.values():
                                _normalize_node(item, sub_cls)

    for rec in records:
        _normalize_node(rec, record_model)
    return output


def validate_output_field_validators(
    output: Any,
    *,
    output_model: Optional[Type[BaseModel]] = None,
) -> Any:
    """Run declarative FieldSpec and schema-level compute validators attached to ``output_model``.

    Completely domain-agnostic: delegates validation to the registered
    ``FieldValidatorRegistry`` handlers declared on each field and schema-level
    cross-column ``compute_validators``.
    """
    if output_model is None:
        return output

    output = normalize_output_missing_markers(output, output_model=output_model)
    records = _iter_record_objects(output)
    if not records:
        return output

    record_model = _resolve_record_model(output_model)
    reasons: List[str] = []
    flagged_fields: set[str] = set()
    failed_indices: set[int] = set()

    def _validate_node(
        obj: Any,
        model_cls: Type[BaseModel],
        *,
        rec_idx: int,
        top_field: Optional[str] = None,
        path_prefix: str = "",
    ) -> None:
        validators_by_field = extract_field_validators(model_cls)
        compute_validators = extract_compute_validators(model_cls)
        constraints = extract_schema_field_constraints(model_cls)
        tolerated_fields: set[str] = set()
        retry_failed_fields: set[str] = set()

        for field_name, specs in validators_by_field.items():
            field_info = constraints.get(field_name, {})
            is_required = bool(field_info.get("required", True))
            default_val = field_info.get("default")
            current_val = _get_record_field(obj, field_name)
            disp_name = f"{path_prefix}.{field_name}" if path_prefix else field_name
            flag_name = top_field or field_name

            for spec in specs:
                res = validate_field_value(
                    spec,
                    current_val,
                    field_name=field_name,
                    required=is_required,
                    record=obj,
                )
                if res.valid:
                    if res.value != current_val:
                        _set_record_field(obj, field_name, res.value)
                        current_val = res.value
                    continue

                err_detail = res.error or "validation failed"
                if spec.on_error == "nullify":
                    logger.warning(
                        f"Field '{disp_name}' at record {rec_idx} failed validator "
                        f"'{spec.name}' ({err_detail}); nullifying to {default_val!r}"
                    )
                    _set_record_field(obj, field_name, default_val)
                    tolerated_fields.add(field_name)
                    break
                if spec.on_error == "warn":
                    logger.warning(
                        f"Field '{disp_name}' at record {rec_idx} failed validator "
                        f"'{spec.name}' ({err_detail}); keeping value {current_val!r}"
                    )
                    tolerated_fields.add(field_name)
                    continue

                # Default policy: "retry" -> raise StructuredOutputSanityError
                retry_failed_fields.add(field_name)
                flagged_fields.add(flag_name)
                failed_indices.add(rec_idx)
                reasons.append(
                    f"field '{disp_name}' at record {rec_idx} failed validator '{spec.name}': "
                    f"{err_detail} (value={current_val!r})"
                )
                break

        model_fields = getattr(model_cls, "model_fields", {}) or {}
        for field_name, finfo in model_fields.items():
            kind, sub_cls = _extract_nested_model_container(finfo.annotation)
            if sub_cls is None:
                continue
            sub_val = _get_record_field(obj, field_name)
            if sub_val is None:
                continue
            child_top = top_field or field_name
            child_prefix = f"{path_prefix}.{field_name}" if path_prefix else field_name
            if kind == "single" and isinstance(sub_val, (BaseModel, dict)):
                _validate_node(
                    sub_val,
                    sub_cls,
                    rec_idx=rec_idx,
                    top_field=child_top,
                    path_prefix=child_prefix,
                )
            elif kind == "list" and isinstance(sub_val, (list, tuple)):
                for item_i, item in enumerate(sub_val):
                    if isinstance(item, (BaseModel, dict)):
                        _validate_node(
                            item,
                            sub_cls,
                            rec_idx=rec_idx,
                            top_field=child_top,
                            path_prefix=f"{child_prefix}[{item_i}]",
                        )
            elif kind == "dict" and isinstance(sub_val, dict):
                for sub_k, item in sub_val.items():
                    if isinstance(item, (BaseModel, dict)):
                        _validate_node(
                            item,
                            sub_cls,
                            rec_idx=rec_idx,
                            top_field=child_top,
                            path_prefix=f"{child_prefix}[{sub_k}]",
                        )

        if path_prefix and isinstance(obj, (BaseModel, dict)):
            try:
                payload = obj.model_dump(mode="python") if isinstance(obj, BaseModel) else obj
                model_cls.model_validate(payload)
            except ValidationError as val_exc:
                flag_name = top_field or path_prefix
                for err in val_exc.errors():
                    loc_parts = err.get("loc") or ()
                    loc_head = str(loc_parts[0]) if loc_parts else ""
                    if loc_head in tolerated_fields or loc_head in retry_failed_fields:
                        continue
                    err_loc = ".".join(str(p) for p in loc_parts)
                    disp_loc = f"{path_prefix}.{err_loc}" if err_loc else path_prefix
                    flagged_fields.add(flag_name)
                    failed_indices.add(rec_idx)
                    reasons.append(
                        f"field '{disp_loc}' at record {rec_idx} failed Pydantic validation: "
                        f"{err.get('msg', 'validation failed')}"
                    )

        if compute_validators:
            compute_results = validate_record_compute_validators(obj, compute_validators)
            for spec, res in zip(compute_validators, compute_results, strict=True):
                if res.valid:
                    continue
                err_detail = res.error or "compute validation failed"
                if spec.on_error == "warn":
                    logger.warning(
                        f"Record {rec_idx} failed compute validator '{spec.name}' ({err_detail})"
                    )
                    continue

                expr = str(spec.params.get("expression") or spec.params.get("expr") or "")
                ref_fields = _extract_referenced_names(expr) & set(constraints.keys())
                if top_field:
                    flagged_fields.add(top_field)
                else:
                    flagged_fields.update(ref_fields or {"__record__"})
                failed_indices.add(rec_idx)
                reasons.append(
                    f"record {rec_idx} failed compute validator '{spec.name}': {err_detail}"
                )

    for rec_idx, rec in enumerate(records):
        _validate_node(rec, record_model, rec_idx=rec_idx)

    if reasons:
        unique_reasons = list(dict.fromkeys(reasons))
        summary = "; ".join(unique_reasons[:5])
        if len(unique_reasons) > 5:
            summary += f" (+{len(unique_reasons) - 5} more)"
        raise StructuredOutputSanityError(
            f"Structured output field validation failed: {summary}",
            reasons=unique_reasons,
            field_names=sorted(flagged_fields),
            failed_record_indices=sorted(failed_indices),
            partial_output=output,
        )

    return output


def validate_structured_output_sanity(
    output: Any,
    *,
    document_text: str = "",
    system_instruction: str = "",
    output_model: Optional[Type[BaseModel]] = None,
    config: Optional[SanityCheckConfig] = None,
) -> Any:
    """Validate structured output against domain-independent decoding sanity checks.

    Checks performed:
    1. Re-validates against `output_model` if output is a raw dict/list.
    2. Detects corrupted/replacement/control characters in any string field.
    3. Detects ungrounded non-Latin/non-Greek Unicode scripts absent from the
       document text, system instruction, and schema metadata.
    4. Detects sticky/collapsed purely symbolic values across multi-record arrays
       that are absent from markup-stripped document text.

    Raises:
        StructuredOutputSanityError: If any sanity check fails.
    """
    cfg = config or SanityCheckConfig()
    if not cfg.enabled:
        return output

    if output_model is not None and not isinstance(output, output_model):
        try:
            output = output_model.model_validate(output)
        except Exception as exc:
            raise StructuredOutputSanityError(
                f"Structured output failed schema validation: {exc}",
                reasons=[f"schema_validation: {exc}"],
            ) from exc

    if output_model is not None:
        output = normalize_output_missing_markers(output, output_model=output_model)
    constraints = extract_schema_field_constraints(output_model) if output_model is not None else {}
    records = _iter_record_dicts(output)
    if not records:
        return output

    schema_text = _schema_metadata_text(output_model, constraints)
    reference_corpus = f"{document_text}\n{system_instruction}\n{schema_text}"
    reference_scripts = _extract_scripts(reference_corpus) | _ALWAYS_ALLOWED_SCRIPTS
    clean_doc_text = _strip_document_markup(document_text)

    reasons: List[str] = []
    flagged_fields: set[str] = set()
    failed_indices: set[int] = set()

    # Track per-field string values for collapse detection
    field_values: Dict[str, List[str]] = {}

    for rec_idx, rec in enumerate(records):
        for field_name, raw_val in rec.items():
            for str_val in _iter_string_values(raw_val):
                stripped = str_val.strip()
                if not stripped:
                    continue

                if cfg.check_control_chars:
                    bad_char = _find_corrupted_char(stripped)
                    if bad_char is not None:
                        flagged_fields.add(field_name)
                        failed_indices.add(rec_idx)
                        reasons.append(
                            f"corrupted character ({bad_char}) in field '{field_name}' at record "
                            f"{rec_idx}"
                        )

                if cfg.check_ungrounded_scripts:
                    val_scripts = _extract_scripts(stripped)
                    foreign = sorted(val_scripts - reference_scripts)
                    if foreign:
                        flagged_fields.add(field_name)
                        failed_indices.add(rec_idx)
                        reasons.append(
                            f"ungrounded script(s) {foreign} in field '{field_name}' "
                            f"(value={stripped!r}) at record {rec_idx}"
                        )

                if isinstance(raw_val, str):
                    field_values.setdefault(field_name, []).append(stripped)

    if cfg.check_sticky_ungrounded_symbols and len(records) >= cfg.min_records_for_collapse:
        for field_name, vals in field_values.items():
            if len(vals) < cfg.min_records_for_collapse:
                continue
            # Skip fields constrained by an explicit schema enum or matching default
            field_constraint = constraints.get(field_name, {})
            if field_constraint.get("enum"):
                continue

            counts = Counter(vals)
            top_val, top_count = counts.most_common(1)[0]
            default_val = field_constraint.get("default")
            if default_val is not None and top_val == str(default_val).strip():
                continue
            ratio = top_count / len(vals)
            if top_count >= cfg.min_records_for_collapse and ratio >= cfg.collapse_ratio_threshold:
                is_purely_symbolic = not any(ch.isalnum() for ch in top_val)
                if is_purely_symbolic:
                    grounded = top_val in clean_doc_text
                    if not grounded:
                        flagged_fields.add(field_name)
                        reasons.append(
                            f"sticky ungrounded symbolic collapse in field '{field_name}': "
                            f"{top_val!r} repeated {top_count}/{len(vals)} times without grounding "
                            "in document"
                        )

    if reasons:
        # Deduplicate while preserving order and cap length for concise retry feedback
        unique_reasons = list(dict.fromkeys(reasons))
        summary = "; ".join(unique_reasons[:5])
        if len(unique_reasons) > 5:
            summary += f" (+{len(unique_reasons) - 5} more)"
        raise StructuredOutputSanityError(
            f"Structured output sanity check failed: {summary}",
            reasons=unique_reasons,
            field_names=sorted(flagged_fields),
            failed_record_indices=sorted(failed_indices),
            partial_output=output,
        )

    if cfg.check_field_validators and output_model is not None:
        validate_output_field_validators(output, output_model=output_model)

    return output


_VISUAL_TAG_ID_RE = re.compile(
    r"<(?:visual|element)\s+id=[\"']([^\"']+)[\"']"
    r"|\[Visual\s+([^:\]]+)",
    re.IGNORECASE,
)
_STRUCTURAL_REF_RE = re.compile(
    r"\b(?i:(table|figure|fig\.?|scheme|chart|panel))\s*[-_#]?\s*"
    r"((?i:(?:s[-_]?)?\d+[a-z]?)|(?:XL(?:IX|IV|V?I{0,3})?|L?X{1,3}(?:IX|IV|V?I{0,3})?|L(?:IX|IV|V?I{0,3})?|IX|IV|V?I{1,3}|V))\b"
)
_EVIDENCE_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def _normalize_grounding_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def _normalize_grounding_separators(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", (text or "").strip()).lower().strip()


def _extract_structural_refs(text: str) -> set[str]:
    (
        "Normalize structural references like 'Table 1', 'Table_1', 'Table S1', 'Fig. 2a' -> "
        "'table_1', 'table_s1', 'figure_2a'."
    )
    refs: set[str] = set()
    for m in _STRUCTURAL_REF_RE.finditer(text or ""):
        raw_kind = m.group(1).lower().rstrip(".")
        kind = "figure" if raw_kind in ("fig", "figure") else raw_kind
        num = re.sub(r"[-_]", "", m.group(2)).lower()
        refs.add(f"{kind}_{num}")
    return refs


def check_source_grounding(
    records: Sequence[Any],
    evidence_values: Sequence[Optional[str]],
    *,
    document_text: str,
    tool_results_text: str = "",
) -> Dict[str, Any]:
    """Deterministically verify compact ``source_evidence`` anchors against doc/tool corpus."""
    corpus = f"{document_text or ''}\n{tool_results_text or ''}"
    norm_corpus = _normalize_grounding_text(corpus)
    space_norm_corpus = _normalize_grounding_separators(norm_corpus)
    corpus_tokens = set(_EVIDENCE_WORD_RE.findall(norm_corpus))
    corpus_tokens_all = set(re.findall(r"[a-z0-9]+", space_norm_corpus))
    corpus_refs = _extract_structural_refs(corpus)

    visual_ids: set[str] = set()
    for match in _VISUAL_TAG_ID_RE.finditer(corpus):
        vid = (match.group(1) or match.group(2) or "").strip()
        if vid:
            visual_ids.add(vid.lower())

    total = len(records)
    grounded_count = 0
    ungrounded_indices: List[int] = []
    missing_evidence_count = 0
    details: List[Dict[str, Any]] = []

    for idx in range(total):
        raw_ev = evidence_values[idx] if idx < len(evidence_values) else None
        ev = str(raw_ev).strip() if raw_ev is not None else ""
        if not ev:
            missing_evidence_count += 1
            ungrounded_indices.append(idx)
            details.append({"index": idx, "status": "missing_evidence", "evidence": None})
            continue

        norm_ev = _normalize_grounding_text(ev)
        space_norm_ev = _normalize_grounding_separators(norm_ev)
        grounded = False
        match_kind = "unmatched"

        # 1. Exact or normalized substring match (>= 4 chars, separator-tolerant for Table_1 / Table
        # 1)
        if (len(norm_ev) >= 4 and norm_ev in norm_corpus) or (
            len(space_norm_ev) >= 4 and space_norm_ev in space_norm_corpus
        ):
            grounded = True
            match_kind = "verbatim_substring"

        # 2. Direct visual/element ID or normalized structural reference present in doc
        if not grounded:
            for tok in re.findall(r"[A-Za-z0-9_.\-/]+", norm_ev):
                cleaned_tok = tok.strip(".,;:()[]{}")
                if cleaned_tok in visual_ids:
                    grounded = True
                    match_kind = "visual_id"
                    break
        if not grounded and corpus_refs:
            ev_refs = _extract_structural_refs(ev)
            if ev_refs & corpus_refs:
                grounded = True
                match_kind = "visual_id"

        # 3. Multi-token overlap >= 0.70 (separator-normalized; supports Table 1 / compound IDs)
        if not grounded:
            ev_tokens = re.findall(r"[a-z0-9]+", space_norm_ev)
            if len(ev_tokens) >= 2 and any(len(t) >= 2 for t in ev_tokens):
                hits = sum(
                    1 for t in ev_tokens if t in corpus_tokens_all or t in corpus_tokens
                )
                if hits / len(ev_tokens) >= 0.70:
                    grounded = True
                    match_kind = "token_overlap"

        if grounded:
            grounded_count += 1
        else:
            ungrounded_indices.append(idx)
        details.append(
            {
                "index": idx,
                "status": "grounded" if grounded else match_kind,
                "match_kind": match_kind,
                "evidence": ev,
            }
        )

    grounded_ratio = round(grounded_count / total, 6) if total > 0 else 1.0
    return {
        "total_records": total,
        "grounded_count": grounded_count,
        "ungrounded_count": len(ungrounded_indices),
        "grounded_ratio": grounded_ratio,
        "ungrounded_indices": ungrounded_indices,
        "missing_evidence_count": missing_evidence_count,
        "details": details,
    }
