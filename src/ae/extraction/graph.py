"""ExtractionGraph: LangGraph ReAct extraction workflow with tool calling."""

from __future__ import annotations

import functools
import http.client
import inspect
import json
import logging
import math
import operator
import random
import re
import ssl
import threading
import time
from collections import deque
from pathlib import Path
from typing import (
    Annotated,
    Any,
    Callable,
    Dict,
    NotRequired,
    Optional,
    Sequence,
    Type,
    TypedDict,
    Union,
    get_args,
    get_origin,
)
from unittest.mock import NonCallableMock

import httpx
import requests
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    create_model,
    model_validator,
)

from ae.core.config.settings import Settings
from ae.core.llm.circuit_breaker import CircuitBreakerError
from ae.core.llm.history_logger import (
    ExtractionHistoryCallbackHandler,
    LLMHistoryRecorder,
    extraction_log_context,
    format_error_payload,
    get_extraction_log_context,
    normalize_finish_reason,
    update_extraction_log_context,
)
from ae.core.llm.provider import model_supports_sampling_params
from ae.core.schema.dynamic_models import (
    extract_schema_field_constraints,
    extract_schema_tools,
)
from ae.core.schema.normalization import is_missing_value_marker
from ae.core.schema.tools import (
    DEFAULT_TOOL_REGISTRY,
    ExtractionToolSpec,
    RegisteredToolProvider,
    normalize_tool_spec,
)
from ae.core.storage.artifact_status import (
    ARTIFACT_STATUS_FILENAME,
    ArtifactStatusEntry,
    filter_artifact_statuses_for_document,
    format_artifact_status_block,
    load_artifact_status_registry,
    merge_artifact_status_entries,
    normalize_artifact_statuses,
)
from ae.core.storage.documents import DocumentRepository
from ae.core.utils import (
    atomic_write_text as _atomic_write_text,
)
from ae.core.utils import (
    get_doc_file_lock as _get_doc_file_lock,
)
from ae.extraction.sanity import (
    SanityCheckConfig,
    StructuredOutputSanityError,
    check_source_grounding,
    validate_output_field_validators,
    validate_structured_output_sanity,
)
from ae.ingestion.parsers.gemini.stages.render_markdown import (
    extract_artifact_statuses_from_markdown,
    extract_unparsed_visual_ids,
    has_unparsed_visuals,
    replace_manifest_with_enrichment,
    strip_oracle_notes_comments,
)
from ae.ingestion.service import VisualParsingService
from ae.ingestion.tool import make_visual_parsing_tool

logger = logging.getLogger(__name__)

_DOC_ID_RE = re.compile(r"<!--\s*document_id:\s*([^\s>]+)\s*-->")
_VISUAL_BLOCK_EXTRACT_RE = re.compile(
    r'<visual\s+id=["\'](?P<id>[^"\']+)["\'][^>]*>.*?</visual>',
    re.DOTALL,
)
_UNPARSED_ELEMENT_TAG_RE = re.compile(
    r"<(?:element|atom)\s+id=[\"'](?P<id>[^\"']+)[\"'][^>]*>\[Unparsed",
    re.IGNORECASE,
)
_RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
_RETRYABLE_MSG_MARKERS = (
    "connection reset",
    "readerror",
    "remoteprotocolerror",
    "timeout",
    "timed out",
    "unavailable",
    "resource_exhausted",
    "deadline_exceeded",
    "rate limit",
    "connection aborted",
    "broken pipe",
    "eof occurred",
    "429",
    "500",
    "502",
    "503",
    "504",
)


class StructuredOutputTruncatedError(OutputParserException):
    """Raised when a structured LLM response is truncated by an output token limit."""

    def __init__(self, finish_reason: Optional[str] = None, message: Optional[str] = None):
        self.finish_reason = finish_reason
        reason = finish_reason or "unknown"
        super().__init__(
            message
            or f"Structured output truncated by token limit (finish_reason={reason})"
        )


def _is_parse_or_truncation_error(exc: Exception) -> bool:
    """Return True if exception looks like malformed/truncated structured output."""
    if isinstance(
        exc,
        (
            StructuredOutputTruncatedError,
            OutputParserException,
            ValidationError,
            json.JSONDecodeError,
        ),
    ):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg for tok in ("unterminated", "eof while parsing", "truncat", "jsondecodeerror")
    )


_TRUNCATION_FINISH_REASONS = frozenset(
    {
        "length",
        "max_tokens",
        "finish_reason_length",
        "model_length",
    }
)
_FINISH_REASON_MSG_RE = re.compile(
    r"(?:finish_reason|stop_reason)\s*[=:]\s*['\"]?(length|max_tokens|finish_reason_length)['\"]?",
    re.IGNORECASE,
)


def _is_truncation_finish_reason(reason: Any) -> bool:
    """Return True when an LLM finish_reason / stop_reason indicates token truncation."""
    if isinstance(reason, (list, tuple)):
        return any(_is_truncation_finish_reason(item) for item in reason)
    normalized = normalize_finish_reason(reason)
    if not normalized:
        return False
    cleaned = normalized.strip().lower()
    if cleaned in _TRUNCATION_FINISH_REASONS:
        return True
    return (
        cleaned.endswith(".max_tokens")
        or cleaned.endswith(".length")
        or cleaned.endswith("_max_tokens")
        or cleaned.endswith("_length")
    )


def _extract_finish_reason_from_exc(exc: BaseException) -> Optional[str]:
    """Walk an exception chain to extract finish_reason / stop_reason if present."""
    visited: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        for attr in ("finish_reason", "stop_reason"):
            val = normalize_finish_reason(getattr(cur, attr, None))
            if val:
                return val
        meta = getattr(cur, "response_metadata", None)
        if isinstance(meta, dict):
            for key in ("finish_reason", "finish_reasons", "stop_reason", "stop_reasons"):
                val = normalize_finish_reason(meta.get(key))
                if val:
                    return val
        msg = str(cur)
        m = _FINISH_REASON_MSG_RE.search(msg)
        if m:
            return m.group(1)
        upper_msg = msg.upper()
        if "FINISH_REASON_LENGTH" in upper_msg:
            return "finish_reason_length"
        if "MAX_TOKENS" in upper_msg:
            return "max_tokens"
        cur = cur.__cause__ or cur.__context__
    return None


def _is_truncation_error(exc: BaseException) -> bool:
    """Return True if an exception (or its LLM finish_reason) indicates token-limit truncation."""
    ctx_reason = get_extraction_log_context().get("last_finish_reason")
    if _is_truncation_finish_reason(ctx_reason):
        return True
    exc_reason = _extract_finish_reason_from_exc(exc)
    if _is_truncation_finish_reason(exc_reason):
        return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "finish_reason_length",
            "max_tokens",
            "output truncated",
            "eof while parsing",
            "unterminated string",
            "unterminated json",
        )
    )


class _FinishReasonCallbackHandler(BaseCallbackHandler):
    """Lightweight callback handler capturing LLM finish_reason into log context."""

    def __init__(self) -> None:
        super().__init__()
        self._attempt_state = threading.local()

    def reset_attempt_state(self) -> None:
        self._attempt_state.last_finish_reason = None

    def get_attempt_state(self) -> Dict[str, Any]:
        return {
            "callback_invoked": False,
            "last_run_id": None,
            "llm_error_recorded_run_id": None,
            "last_finish_reason": getattr(self._attempt_state, "last_finish_reason", None),
        }

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: list[str],
        **kwargs: Any,
    ) -> None:
        self._attempt_state.last_finish_reason = None
        update_extraction_log_context(last_finish_reason=None)

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: list[list[BaseMessage]],
        **kwargs: Any,
    ) -> None:
        self._attempt_state.last_finish_reason = None
        update_extraction_log_context(last_finish_reason=None)

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        finish_reason: Optional[str] = None
        reason_keys = ("finish_reason", "finish_reasons", "stop_reason", "stop_reasons")
        llm_output = getattr(response, "llm_output", None)
        if isinstance(llm_output, dict):
            for key in reason_keys:
                finish_reason = normalize_finish_reason(llm_output.get(key))
                if finish_reason is not None:
                    break
        if finish_reason is None:
            generations = getattr(response, "generations", None) or []
            for gen_group in generations:
                for gen in gen_group if isinstance(gen_group, (list, tuple)) else [gen_group]:
                    gen_info = getattr(gen, "generation_info", None)
                    if isinstance(gen_info, dict):
                        for key in reason_keys:
                            finish_reason = normalize_finish_reason(gen_info.get(key))
                            if finish_reason is not None:
                                break
                    if finish_reason is None:
                        msg = getattr(gen, "message", None)
                        resp_meta = (
                            getattr(msg, "response_metadata", None) if msg is not None else None
                        )
                        if isinstance(resp_meta, dict):
                            for key in reason_keys:
                                finish_reason = normalize_finish_reason(resp_meta.get(key))
                                if finish_reason is not None:
                                    break
                    if finish_reason is not None:
                        break
                if finish_reason is not None:
                    break
        if finish_reason is not None:
            self._attempt_state.last_finish_reason = finish_reason
            update_extraction_log_context(last_finish_reason=finish_reason)


def _is_retryable_error(exc: Exception) -> bool:
    """Determine whether an LLM/network error is transient and safe to retry."""
    if isinstance(exc, (CircuitBreakerError, KeyboardInterrupt, SystemExit)):
        return False

    if _is_parse_or_truncation_error(exc):
        return True

    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(status_code, int):
        if status_code in _RETRYABLE_STATUS_CODES:
            return True
        if 400 <= status_code < 500:
            return False

    if isinstance(
        exc,
        (
            ConnectionError,
            TimeoutError,
            OSError,
            httpx.HTTPError,
            requests.RequestException,
            http.client.HTTPException,
            ssl.SSLError,
        ),
    ):
        return True

    msg = str(exc).lower()
    return any(marker in msg for marker in _RETRYABLE_MSG_MARKERS)


def _supports_record_batching(output_model: Type[BaseModel]) -> bool:
    """Return True if output_model is a collection schema with a `records` list field."""
    if not output_model or not hasattr(output_model, "model_fields"):
        return False
    field_info = output_model.model_fields.get("records")
    if field_info is None:
        return False
    annotation = field_info.annotation
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        if args:
            annotation = args[0]
            origin = get_origin(annotation)
    return origin in (list, Sequence, tuple) or (
        isinstance(annotation, type) and issubclass(annotation, list)
    )


def _extract_record_model(output_model: Type[BaseModel]) -> Optional[Type[BaseModel]]:
    """Extract the record BaseModel class from an output_model with a `records: list[...]` field."""
    if not output_model or not hasattr(output_model, "model_fields"):
        return None
    field_info = output_model.model_fields.get("records")
    if field_info is None:
        return None
    annotation = field_info.annotation
    origin = get_origin(annotation)
    if origin is Annotated:
        args = get_args(annotation)
        if args:
            annotation = args[0]
            origin = get_origin(annotation)
    if origin in (list, Sequence, tuple):
        args = get_args(annotation)
        if args and isinstance(args[0], type) and issubclass(args[0], BaseModel):
            return args[0]
    return None


def _extract_records_from_result(raw_res: Any) -> list[Any]:
    """Extract a list of records from BaseModel, dict, or bare list outputs."""
    if raw_res is None:
        return []
    if isinstance(raw_res, dict):
        recs = raw_res.get("records")
        if recs is None:
            recs = raw_res.get("experiments")
        return list(recs or [])
    if isinstance(raw_res, list):
        if len(raw_res) == 1 and isinstance(raw_res[0], dict):
            if "records" in raw_res[0]:
                return list(raw_res[0].get("records") or [])
            if "experiments" in raw_res[0]:
                return list(raw_res[0].get("experiments") or [])
        return list(raw_res)
    recs = getattr(raw_res, "records", None)
    if recs is None:
        recs = getattr(raw_res, "experiments", None)
    return list(recs or [])


def _tool_output_has_error(output: str) -> bool:
    """Return True if a domain tool output string represents an error or non-empty errors list."""
    stripped = output.strip()
    if not stripped.startswith("{"):
        return False
    try:
        parsed = json.loads(stripped)
    except Exception:
        return False
    if not isinstance(parsed, dict):
        return False
    return bool(parsed.get("error") or parsed.get("errors"))


def _tool_output_completely_failed(output: str) -> bool:
    """Return True if a domain tool output failed completely with no usable payload."""
    stripped = output.strip()
    if not stripped.startswith("{"):
        return False
    try:
        parsed = json.loads(stripped)
    except Exception:
        return False
    if not isinstance(parsed, dict):
        return False
    if not (parsed.get("error") or parsed.get("errors")):
        return False
    if "assembled" in parsed or "resolved" in parsed:
        return not (parsed.get("assembled") or parsed.get("resolved"))
    payload_values = [v for k, v in parsed.items() if k not in ("error", "errors")]
    return not any(bool(v) for v in payload_values)


_DASH_TRANS = str.maketrans(
    {"−": "-", "–": "-", "—": "-", "\u03bc": "\u00b5", "≥": ">=", "≤": "<="}
)
_WS_RE = re.compile(r"\s+")
_FLOAT_STR_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_IDENT_FIELD_RE = re.compile(r"(?:^|_)ids?(?:$|_)", re.IGNORECASE)
_COLLECTION_ID_RE = re.compile(
    r"\b(CGMCC|CCTCC|NCIMB|ATCC|MTCC|NCTC|CMCC|NBRC|NCIM|KCTC|BCRC|KCCM|CECT|PTCC|DSM|JCM|CIP|LMG|CCM)\s*[-#]?\s*([A-Za-z0-9]+)\b",
    re.IGNORECASE,
)

@functools.lru_cache(maxsize=1)
def _get_unit_registry() -> Any:
    """Return a cached pint.UnitRegistry singleton."""
    import pint

    return pint.UnitRegistry()


def _is_identifier_field(key: str) -> bool:
    """Return True if field name represents an identifier/label rather than a numeric value."""
    key_l = key.lower()
    if any(tok in key_l for tok in ("code", "label", "name", "compound", "identifier")):
        return True
    return bool(_IDENT_FIELD_RE.search(key_l))


def _preprocess_unit_str(cleaned: str) -> str:
    """Normalize micro symbols, middle dots, and inverse-unit exponents before pint parsing."""
    s = re.sub(r"\bug\b", "\u00b5g", cleaned, flags=re.IGNORECASE)
    s = re.sub(r"\buM\b", "\u00b5M", s)
    s = re.sub(r"\s*[·•⋅]\s*", " ", s)
    # Fix double-inversion OCR typos like "µg/mL⁻¹" or "mg/L^-1" before slash/space rewriting
    s = re.sub(r"(/\s*[A-Za-zµ]+)\s*(?:\^\s*-1|[-⁻]1|⁻¹)(?=\s|$)", r"\1", s)
    s = re.sub(
        r"\s+([A-Za-zµ]+)\s*(?:\^\s*-1|[-⁻]1|⁻¹)(?=\s|$)",
        r"/\1",
        s,
    )
    s = re.sub(
        r"\b([A-Za-zµ]+)\s*(?:\^\s*-(\d+)|-(\d+))\b",
        lambda m: f"{m.group(1)}**-{m.group(2) or m.group(3)}",
        s,
    )
    return s


def _extract_finite_float(raw_val: Any) -> Optional[float]:
    """Parse finite float from numeric or numeric-string scalar; return None otherwise."""
    if isinstance(raw_val, bool) or raw_val is None:
        return None
    if isinstance(raw_val, (int, float)):
        num = float(raw_val)
        return num if math.isfinite(num) else None
    if isinstance(raw_val, str):
        cleaned = _WS_RE.sub(" ", raw_val.translate(_DASH_TRANS)).strip()
        if _FLOAT_STR_RE.match(cleaned):
            try:
                num = float(cleaned)
                return num if math.isfinite(num) else None
            except (ValueError, OverflowError):
                return None
        if "," in cleaned and " " not in cleaned and "\u00a0" not in cleaned:
            from ae.core.schema.quantity_validators import _parse_decimal_number

            return _parse_decimal_number(cleaned)
    return None


@functools.lru_cache(maxsize=4096)
def _canonicalize_smiles_for_dedup(raw_smiles: str) -> str:
    """Canonicalize SMILES to InChIKey (via chembl_structure_pipeline + RDKit) for dedup."""
    cleaned = raw_smiles.strip()
    if not cleaned:
        return ""
    try:
        from rdkit import Chem, rdBase

        rdBase.DisableLog("rdApp.error")
        rdBase.DisableLog("rdApp.warning")
    except ImportError:
        return cleaned

    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        return cleaned

    try:
        from chembl_structure_pipeline import standardizer

        mol = standardizer.standardize_mol(mol)
    except Exception:
        pass

    try:
        inchi_key = Chem.MolToInchiKey(mol)
        if inchi_key:
            return inchi_key
    except Exception:
        pass

    try:
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        return cleaned


def _normalize_scalar_for_dedup(key: str, value: Any) -> Any:
    """Normalize field values canonically for deduplication without fuzzy string matching."""
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return str(value)
        return int(value) if value.is_integer() else value
    if not isinstance(value, str):
        return value

    cleaned = _WS_RE.sub(" ", value.translate(_DASH_TRANS)).strip()
    if is_missing_value_marker(cleaned):
        return None

    key_l = key.lower()
    if "smiles" in key_l:
        return _canonicalize_smiles_for_dedup(cleaned)

    if key_l == "unit" or key_l.endswith(("_unit", "_units", "units")):
        pre_unit = _preprocess_unit_str(cleaned)
        try:
            ureg = _get_unit_registry()
            qty = ureg.Quantity(1.0, pre_unit)
            try:
                base_qty = qty.to_base_units()
                if math.isfinite(base_qty.magnitude):
                    return f"{base_qty.magnitude:.12g}|{base_qty.units}"
            except Exception:
                return f"offset|{qty.units}"
        except Exception:
            pass
        return pre_unit

    if any(tok in key_l for tok in ("bacteria", "strain", "organism")):
        norm = re.sub(r"[()\[\]]+", " ", cleaned)
        norm = re.sub(r"\b([A-Za-z]{1,6})\.([A-Za-z]{2,})\b", r"\1. \2", norm)
        norm = _COLLECTION_ID_RE.sub(r"\1 \2", norm)
        if _COLLECTION_ID_RE.search(norm):
            norm = re.sub(r"[|,;/]+", " ", norm)
        return _WS_RE.sub(" ", norm).strip().lower()

    if "±" in cleaned:
        cleaned = re.sub(r"\s*±\s*", " ± ", cleaned)

    if not _is_identifier_field(key) and (
        _FLOAT_STR_RE.match(cleaned)
        or ("," in cleaned and " " not in cleaned and "\u00a0" not in cleaned)
    ):
        num = _extract_finite_float(cleaned)
        if num is not None:
            return str(int(num)) if num.is_integer() else f"{num:.12g}"

    return cleaned


def _normalize_value_unit_pairs(
    raw_dict: dict[Any, Any],
    norm_dict: dict[Any, Any],
    *,
    unit_pairs: Optional[Sequence[tuple[str, str]]] = None,
) -> None:
    """Jointly normalize matching (value, unit) field pairs to SI base units via pint."""
    lower_to_key = {str(k).lower(): k for k in raw_dict}
    normalized_pairs: set[tuple[Any, Any]] = set()

    def _apply_unit_conversion(val_key: Any, unit_key: Any) -> None:
        if (val_key, unit_key) in normalized_pairs:
            return
        raw_unit = raw_dict.get(unit_key)
        if not isinstance(raw_unit, str):
            return
        cleaned_unit = _WS_RE.sub(" ", raw_unit.translate(_DASH_TRANS)).strip()
        if not cleaned_unit or cleaned_unit.lower() == "nan":
            return
        num_val = _extract_finite_float(raw_dict.get(val_key))
        if num_val is None:
            return
        pre_unit = _preprocess_unit_str(cleaned_unit)
        try:
            ureg = _get_unit_registry()
            qty = ureg.Quantity(num_val, pre_unit)
            try:
                base_qty = qty.to_base_units()
            except Exception:
                base_qty = qty.to("kelvin")
            if math.isfinite(base_qty.magnitude):
                norm_dict[val_key] = f"{base_qty.magnitude:.12g}"
                norm_dict[unit_key] = f"1|{base_qty.units}"
                normalized_pairs.add((val_key, unit_key))
        except Exception:
            return

    if unit_pairs:
        for pair in unit_pairs:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                continue
            val_name, unit_name = str(pair[0]), str(pair[1])
            vk = val_name if val_name in raw_dict else lower_to_key.get(val_name.lower())
            uk = unit_name if unit_name in raw_dict else lower_to_key.get(unit_name.lower())
            if vk is not None and uk is not None:
                _apply_unit_conversion(vk, uk)

    for unit_key, raw_unit in raw_dict.items():
        uk_l = str(unit_key).lower()
        candidate_val_lowers: tuple[str, ...]
        if uk_l in ("unit", "units"):
            candidate_val_lowers = ("value",)
        elif uk_l.endswith("_unit"):
            prefix = uk_l[:-5]
            candidate_val_lowers = (f"{prefix}_value", prefix)
        elif uk_l.endswith("_units"):
            prefix = uk_l[:-6]
            candidate_val_lowers = (f"{prefix}_value", prefix)
        else:
            continue

        if not isinstance(raw_unit, str):
            continue
        cleaned_unit = _WS_RE.sub(" ", raw_unit.translate(_DASH_TRANS)).strip()
        if not cleaned_unit or cleaned_unit.lower() == "nan":
            continue

        val_key = None
        for cand_l in candidate_val_lowers:
            if cand_l in lower_to_key and not _is_identifier_field(cand_l):
                val_key = lower_to_key[cand_l]
                break
        if val_key is None:
            continue

        _apply_unit_conversion(val_key, unit_key)


def _normalize_for_dedup(
    value: Any,
    *,
    field_key: str = "",
    unit_pairs: Optional[Sequence[tuple[str, str]]] = None,
) -> Any:
    if isinstance(value, list):
        return [_normalize_for_dedup(v, field_key=field_key, unit_pairs=unit_pairs) for v in value]
    if isinstance(value, dict):
        norm_dict = {
            k: _normalize_for_dedup(v, field_key=str(k), unit_pairs=unit_pairs)
            for k, v in value.items()
        }
        _normalize_value_unit_pairs(value, norm_dict, unit_pairs=unit_pairs)
        return norm_dict
    return _normalize_scalar_for_dedup(field_key, value)


def _record_dedup_key(
    record: Any,
    *,
    dedup_key_fields: Optional[Sequence[str]] = None,
    unit_pairs: Optional[Sequence[tuple[str, str]]] = None,
) -> str:
    """Build a canonical deduplication key for an extracted record."""
    if isinstance(record, BaseModel):
        data = record.model_dump(mode="json")
    elif isinstance(record, dict):
        data = record
    else:
        return repr(record)
    norm_data = _normalize_for_dedup(data, unit_pairs=unit_pairs)
    if isinstance(norm_data, dict):
        norm_data.pop("source_evidence", None)
    if dedup_key_fields and isinstance(norm_data, dict):
        projected = {f: norm_data.get(f) for f in dedup_key_fields}
        has_non_empty_key = any(
            val is not None and val != "" and val != [] and val != {}
            for val in projected.values()
        )
        target_payload: Any = projected if has_non_empty_key else norm_data
    else:
        target_payload = norm_data
    return json.dumps(
        target_payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _make_finalize_evidence_tool() -> Any:
    """Build the terminal tool allowing the agent to exit tool-routing without text drafts."""
    from langchain_core.tools import StructuredTool

    class _FinalizeEvidenceInput(BaseModel):
        confirm: bool = Field(
            default=True,
            description="Set to true when all required visual and domain tools have been called.",
        )

    def _finalize(confirm: bool = True) -> str:
        return "Evidence gathering finalized."

    return StructuredTool.from_function(
        func=_finalize,
        name="finalize_evidence",
        description=(
            "Call this tool when all needed visual parsing and domain tools have completed "
            "and you are ready to proceed to structured extraction."
        ),
        args_schema=_FinalizeEvidenceInput,
    )


def _split_visual_id(visual_id: str) -> tuple[str, bool]:
    """Return (root_visual_id, is_subelement) for a visual or element ID."""
    cleaned = str(visual_id).strip()
    if "/" in cleaned:
        return cleaned.partition("/")[0].strip(), True
    if "#" in cleaned:
        return cleaned.partition("#")[0].strip(), True
    return cleaned, False


def _normalize_hint(target_hint: Optional[str]) -> Optional[str]:
    """Normalize target_hint string; return None when empty or absent."""
    if isinstance(target_hint, str):
        stripped = target_hint.strip()
        if stripped:
            return stripped.lower()
    return None


def _extract_visual_block(text: str, visual_id: str) -> Optional[str]:
    """Extract the <visual id='visual_id'>...</visual> block from text if present."""
    if not text or "<visual" not in text:
        return None
    for match in _VISUAL_BLOCK_EXTRACT_RE.finditer(text):
        if match.group("id").strip() == visual_id:
            return match.group(0)
    return None


def _classify_visual_outcome(
    vid: str,
    tool_output: str,
    updated_doc_text: str,
) -> tuple[str, bool]:
    """Classify the outcome of a parse_visuals call for `vid`.

    Returns:
        (outcome, root_fully_resolved) where outcome is 'completed', 'partial', or 'failed',
        and root_fully_resolved is True when a sub-element parse resolved the last remaining
        unparsed element of its root visual.
    """
    out = (tool_output or "").strip()
    root_id, is_sub = _split_visual_id(vid)

    if (
        not out
        or out.startswith("Parsing failed for")
        or out == "No visual_ids provided."
        or f"[{vid}: parsing failed]" in out
        or f"[{root_id}: parsing failed]" in out
    ):
        return "failed", False

    block_in_out = _extract_visual_block(out, root_id)
    block_in_doc = _extract_visual_block(updated_doc_text, root_id)
    ref_block = block_in_out or block_in_doc

    if ref_block is None or "*[Parsing failed]*" in ref_block:
        return "failed", False

    unparsed_in_block = {
        m.group("id").strip() for m in _UNPARSED_ELEMENT_TAG_RE.finditer(ref_block)
    }
    has_partial_note = f"[Partial parse for {root_id}" in out

    if is_sub:
        if vid in unparsed_in_block:
            return "failed", False
        root_resolved = not unparsed_in_block and not has_partial_note
        return "completed", root_resolved

    if has_partial_note or bool(unparsed_in_block):
        return "partial", False
    return "completed", True


def _copy_message_with_content(message: Any, content: str) -> Any:
    """Return a shallow copy of a message with replaced string content."""
    model_copy = getattr(message, "model_copy", None)
    if callable(model_copy):
        try:
            return model_copy(update={"content": content})
        except Exception:
            pass
    legacy_copy = getattr(message, "copy", None)
    if callable(legacy_copy):
        try:
            return legacy_copy(update={"content": content})
        except Exception:
            pass
    return message


def _strip_oracle_notes_from_message(message: Any) -> Any:
    """Return a copy of a message with only string content stripped of oracle_notes comments."""
    content = getattr(message, "content", None)
    if not isinstance(content, str):
        return message
    cleaned = strip_oracle_notes_comments(content)
    if cleaned == content:
        return message
    return _copy_message_with_content(message, cleaned)


def _strip_oracle_notes_from_messages(messages: Sequence[Any]) -> list[Any]:
    """Return a copied message list with oracle_notes comments removed from string content."""
    return [_strip_oracle_notes_from_message(message) for message in messages]


def _merge_tool_visuals_into_document(
    doc_text: str,
    tool_messages: Sequence[BaseMessage],
) -> str:
    """Merge <visual> blocks from tool messages into doc_text if not already enriched."""
    updated = doc_text
    for msg in tool_messages:
        content = getattr(msg, "content", "")
        if not isinstance(content, str) or "<visual" not in content:
            continue
        for match in _VISUAL_BLOCK_EXTRACT_RE.finditer(content):
            vis_id = match.group("id").strip()
            block = match.group(0).strip()
            updated = replace_manifest_with_enrichment(updated, vis_id, block)
    return updated


class EntityManifest(BaseModel):
    """Lightweight manifest of unique target entities before bounded extraction batches."""

    entities: list[str] = Field(
        default_factory=list,
        description="Ordered unique target entity identifiers/names present in the document.",
    )
    notes: Optional[str] = Field(default=None, description="Optional brief scope note.")


class ExtractionState(TypedDict):
    """State for multi-turn extraction agent with tool calling."""

    doc_id: str
    document_text: str
    system_instruction: str
    messages: Annotated[list[BaseMessage], operator.add]
    artifact_statuses: NotRequired[list[dict[str, Any]]]
    tool_iterations: int
    attempted_visuals: list[str]
    completed_visuals: NotRequired[list[str]]
    partial_visuals: NotRequired[list[str]]
    attempted_hints: NotRequired[dict[str, list[str]]]
    visual_attempt_counts: NotRequired[dict[str, int]]
    tool_results: NotRequired[Annotated[list[dict[str, Any]], operator.add]]
    executed_tool_signatures: NotRequired[list[str]]
    failed_tool_sig_counts: NotRequired[dict[str, int]]
    non_visual_tools_called_since_doc_change: NotRequired[list[str]]
    last_turn_had_non_visual: NotRequired[bool]
    last_turn_had_tool_error: NotRequired[bool]
    last_turn_doc_changed: NotRequired[bool]
    domain_reminder_sent: NotRequired[bool]
    domain_reminder_ever_sent: NotRequired[bool]
    visual_attempts: NotRequired[int]
    extracted_data: Optional[Any]
    rationale: Optional[str]


class ExtractionGraph:
    (
        "LangGraph ReAct extraction workflow.\n"
        "\n"
        "    Workflow:\n"
        "      START -> prepare_input -> (conditional: agent_node vs structured_output_node)\n"
        "                                      |\n"
        "                                      +--> agent_node -> (conditional: tool_node vs "
        "structured_output_node)\n"
        "                                                               |\n"
        "                                            tool_node <--------+\n"
        "                                                |\n"
        "                                                +--> (conditional: agent_node vs "
        "structured_output_node)\n"
        "      structured_output_node -> END\n"
        "    "
    )

    def __init__(
        self,
        llm: BaseChatModel,
        output_model: Type[BaseModel],
        service: Optional[VisualParsingService] = None,
        max_tool_iterations: int = 5,
        max_visual_attempts: int = 2,
        ingestion_dir: Optional[Path] = None,
        max_retries: int = 5,
        retry_delay: float = 2.0,
        inter_batch_delay: float = 0.0,
        structured_output_batch_size: int = 0,
        max_structured_output_batches: int = 50,
        use_streaming: bool = True,
        history_recorder: Optional[LLMHistoryRecorder] = None,
        enable_sanity_checks: bool = True,
        enable_field_validators: bool = True,
        agent_thinking_level: Optional[str] = "low",
        tools: Optional[Sequence[Union[str, Dict[str, Any], ExtractionToolSpec, Any]]] = None,
        enable_record_dedup: bool = True,
        agent_llm: Optional[BaseChatModel] = None,
        repair_llm: Optional[BaseChatModel] = None,
        config_path: Optional[Path] = None,
        pdf_dir: Optional[Union[str, Path]] = None,
        dataset: Optional[str] = None,
        dataset_root: Optional[Union[str, Path]] = None,
        schema_config: Optional[Any] = None,
        dedup_key_fields: Optional[Sequence[str]] = None,
        unit_pairs: Optional[Sequence[tuple[str, str]]] = None,
        enable_source_tracking: bool = False,
        source_tracking_policy: str = "warn",
        tool_routing_demos: Optional[Sequence[Dict[str, Any]]] = None,
        extraction_demos: Optional[Sequence[Dict[str, Any]]] = None,
        manifest_first_batching: bool = False,
        manifest_batch_size: int = 8,
        distilled_field_descriptions: Optional[Dict[str, str]] = None,
        include_schema_descriptions: bool = False,
    ) -> None:
        self.llm = llm
        self.agent_llm = agent_llm
        self.repair_llm = repair_llm
        self.config_path = Path(config_path) if config_path else None
        self.pdf_dir = Path(pdf_dir) if pdf_dir else None
        self.dataset = dataset.strip() if isinstance(dataset, str) and dataset.strip() else None
        self.dataset_root = Path(dataset_root) if dataset_root else None
        self.schema_config = schema_config
        self.output_model = output_model
        raw_dedup_fields = (
            list(dedup_key_fields)
            if dedup_key_fields is not None
            else (
                getattr(schema_config, "dedup_key_fields", None)
                if schema_config is not None
                else None
            )
        )
        if raw_dedup_fields is None:
            raw_dedup_fields = getattr(output_model, "__ae_dedup_key_fields__", None)
        self.dedup_key_fields: Optional[list[str]] = (
            [str(f) for f in raw_dedup_fields] if raw_dedup_fields else None
        )
        raw_unit_pairs = (
            list(unit_pairs)
            if unit_pairs is not None
            else (
                getattr(schema_config, "unit_pairs", None)
                if schema_config is not None
                else None
            )
        )
        if raw_unit_pairs is None:
            raw_unit_pairs = getattr(output_model, "__ae_unit_pairs__", None)
        self.unit_pairs: Optional[list[tuple[str, str]]] = (
            [(str(p[0]), str(p[1])) for p in raw_unit_pairs if len(p) == 2]
            if raw_unit_pairs
            else None
        )
        self.service = service
        self.max_tool_iterations = max_tool_iterations
        self.max_visual_attempts = max(1, int(max_visual_attempts))
        if ingestion_dir:
            self.ingestion_dir = Path(ingestion_dir)
        else:
            from ae.core.config.paths_settings import PathsConfig

            self.ingestion_dir = PathsConfig().resolve_dataset(
                dataset=self.dataset,
                dataset_root=self.dataset_root,
            ).ingestion_dir
        self.document_repo = DocumentRepository(self.ingestion_dir)
        self.max_retries = max(0, int(max_retries))
        self.retry_delay = max(0.0, float(retry_delay))
        self.inter_batch_delay = max(0.0, float(inter_batch_delay))
        self.structured_output_batch_size = max(0, int(structured_output_batch_size))
        self.max_structured_output_batches = max(1, int(max_structured_output_batches))
        self.use_streaming = use_streaming
        self.enable_sanity_checks = bool(enable_sanity_checks)
        self.enable_field_validators = bool(enable_field_validators)
        self.agent_thinking_level = agent_thinking_level
        self.enable_record_dedup = bool(enable_record_dedup)
        self.enable_source_tracking = bool(enable_source_tracking)
        self.source_tracking_policy = (
            str(source_tracking_policy or "warn").strip().lower()
            if str(source_tracking_policy or "warn").strip().lower() in ("warn", "repair")
            else "warn"
        )
        self.tool_routing_demos: list[dict[str, Any]] = [
            dict(d) for d in (tool_routing_demos or []) if isinstance(d, dict)
        ]
        self.extraction_demos: list[dict[str, Any]] = [
            dict(d) for d in (extraction_demos or []) if isinstance(d, dict)
        ]
        self.manifest_first_batching = bool(manifest_first_batching)
        self.manifest_batch_size = max(1, int(manifest_batch_size or 8))
        self.include_schema_descriptions = bool(include_schema_descriptions)
        self.distilled_field_descriptions: dict[str, str] = {
            str(k): str(v)
            for k, v in (distilled_field_descriptions or {}).items()
            if str(k).strip() and str(v).strip()
        }
        self._last_source_tracking: dict[str, dict[str, Any]] = {}
        self._source_tracked_model_cache: dict[Type[BaseModel], Type[BaseModel]] = {}
        self._sanity_config = SanityCheckConfig(
            enabled=self.enable_sanity_checks,
            check_field_validators=self.enable_field_validators,
        )
        self.history_recorder = history_recorder
        self._callback_handler: Optional[ExtractionHistoryCallbackHandler] = (
            ExtractionHistoryCallbackHandler(history_recorder)
            if history_recorder is not None
            else None
        )
        self._finish_reason_handler = _FinishReasonCallbackHandler()
        self._state_cache_lock = threading.Lock()
        self._last_document_texts: dict[str, str] = {}
        self._last_disk_texts: dict[str, str] = {}

        self._custom_visual_tool: Optional[Any] = None
        self._tool_specs: list[ExtractionToolSpec] = []
        self._domain_tool_providers: list[RegisteredToolProvider] = []
        self._domain_tool_params: dict[str, dict[str, Any]] = {}
        raw_tools: Sequence[Any] = (
            tools if tools is not None else extract_schema_tools(output_model)
        )
        for raw_tool in raw_tools:
            if isinstance(raw_tool, RegisteredToolProvider):
                self._domain_tool_providers.append(raw_tool)
                self._domain_tool_params[raw_tool.name] = {}
                continue
            if isinstance(raw_tool, BaseTool) or (
                hasattr(raw_tool, "invoke") and hasattr(raw_tool, "name")
            ):
                tool_name = str(getattr(raw_tool, "name", "") or "").strip()
                if tool_name == "parse_visuals":
                    self._custom_visual_tool = raw_tool
                elif tool_name:
                    hint = str(getattr(raw_tool, "description", "") or "")
                    provider = RegisteredToolProvider(
                        name=tool_name,
                        build_tool=lambda _t=raw_tool, **_: _t,
                        is_applicable=lambda _doc_text: True,
                        policy_hint=hint,
                        auto_remind=True,
                    )
                    self._domain_tool_providers.append(provider)
                    self._domain_tool_params[provider.name] = {}
                continue
            t_spec = normalize_tool_spec(raw_tool)
            self._tool_specs.append(t_spec)
            if not t_spec.enabled:
                continue
            try:
                provider = DEFAULT_TOOL_REGISTRY.resolve(t_spec)
                self._domain_tool_providers.append(provider)
                self._domain_tool_params[provider.name] = dict(t_spec.params)
            except Exception as exc:
                logger.warning(f"Could not resolve schema extraction tool '{t_spec.name}': {exc}")

        # Compile LangGraph
        self.app = self._build_graph()

    def _active_domain_tools(self, doc_text: str) -> list[RegisteredToolProvider]:
        """Return schema-configured domain tool providers applicable to ``doc_text``."""
        active: list[RegisteredToolProvider] = []
        for provider in self._domain_tool_providers:
            try:
                if provider.is_applicable(doc_text):
                    active.append(provider)
            except Exception as exc:
                logger.debug(f"Tool applicability check failed for '{provider.name}': {exc}")
        return active

    def _build_domain_tool_instance(
        self,
        provider: RegisteredToolProvider,
        *,
        doc_id: str,
        doc_text: str,
    ) -> Any:
        """Instantiate a LangChain tool from ``provider``, passing only accepted context kwargs."""
        params = dict(self._domain_tool_params.get(provider.name, {}))
        candidate_kwargs: dict[str, Any] = {
            "doc_id": doc_id,
            "doc_text": doc_text,
            **params,
        }
        try:
            sig = inspect.signature(provider.build_tool)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            if accepts_var_kw:
                return provider.build_tool(**candidate_kwargs)
            accepted = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
            return provider.build_tool(**accepted)
        except (ValueError, TypeError):
            return provider.build_tool()

    @staticmethod
    def _format_domain_tools_policy(providers: Sequence[RegisteredToolProvider]) -> str:
        """Format policy instructions for active schema-declared domain tools."""
        enabled_names = {p.name for p in providers}
        hints: list[str] = []
        for p in providers:
            hint = (p.policy_hint or "").strip()
            if not hint:
                continue
            if "resolve_iupac_to_smiles" not in enabled_names and "resolve_iupac_to_smiles" in hint:
                hint = hint.replace(
                    "prefer `resolve_iupac_to_smiles` when prose gives an explicit IUPAC name, or ",
                    "",
                )
            hints.append(hint)
        if not hints:
            return ""
        return "DOMAIN EXTRACTION TOOLS:\n" + "\n\n".join(hints)

    @staticmethod
    def _tool_call_signature(tool_name: str, tool_args: Any) -> str:
        """Build a canonical signature string for deduplicating identical non-visual tool calls."""
        return json.dumps(
            {"name": tool_name, "args": tool_args},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

    @staticmethod
    def _normalize_tool_compound_id(raw_cid: Any) -> Optional[str]:
        """Normalize a tool output compound_id for last-write-wins deduplication."""
        if raw_cid is None:
            return None
        cleaned = str(raw_cid).strip()
        if not cleaned or cleaned == "?":
            return None
        return cleaned.lower()

    @staticmethod
    def _normalize_tool_component_role(raw_role: Any) -> str:
        """Normalize an optional component_role for multi-component tool deduplication."""
        if raw_role is None:
            return ""
        return str(raw_role).strip().lower()

    @staticmethod
    def _format_tool_results_section(state: ExtractionState) -> str:
        (
            "Format computed non-visual tool outputs as an authoritative section for structured "
            "extraction."
        )
        results = state.get("tool_results") or []
        if not results:
            return ""

        tools_with_later_non_failed: set[str] = set()
        seen_success_keys: set[tuple[str, str, str]] = set()
        kept_reversed: list[tuple[str, str]] = []

        for entry in reversed(results):
            t_name = str(entry.get("tool", "tool"))
            t_out = str(entry.get("output", ""))

            if _tool_output_completely_failed(t_out):
                if t_name in tools_with_later_non_failed:
                    continue
                kept_reversed.append((t_name, t_out))
                continue

            tools_with_later_non_failed.add(t_name)

            stripped = t_out.strip()
            if not stripped.startswith("{"):
                kept_reversed.append((t_name, t_out))
                continue

            try:
                parsed = json.loads(stripped)
            except Exception:
                kept_reversed.append((t_name, t_out))
                continue

            if not isinstance(parsed, dict):
                kept_reversed.append((t_name, t_out))
                continue

            result_keys = [k for k in ("assembled", "resolved") if isinstance(parsed.get(k), list)]
            has_errors_list = isinstance(parsed.get("errors"), list)
            if not result_keys and not has_errors_list:
                kept_reversed.append((t_name, t_out))
                continue

            changed = False
            new_success_keys: list[tuple[str, str]] = []

            for key in result_keys:
                kept_items: list[Any] = []
                for item in parsed[key]:
                    if isinstance(item, dict):
                        norm_cid = ExtractionGraph._normalize_tool_compound_id(
                            item.get("compound_id")
                        )
                        norm_role = ExtractionGraph._normalize_tool_component_role(
                            item.get("component_role")
                        )
                        if norm_cid is not None:
                            if (t_name, norm_cid, norm_role) in seen_success_keys:
                                changed = True
                                continue
                            new_success_keys.append((norm_cid, norm_role))
                    kept_items.append(item)
                if len(kept_items) != len(parsed[key]):
                    parsed[key] = kept_items

            if has_errors_list:
                kept_errors: list[Any] = []
                for err_item in parsed["errors"]:
                    if isinstance(err_item, dict):
                        norm_cid = ExtractionGraph._normalize_tool_compound_id(
                            err_item.get("compound_id")
                        )
                        norm_role = ExtractionGraph._normalize_tool_component_role(
                            err_item.get("component_role")
                        )
                        if (
                            norm_cid is not None
                            and (t_name, norm_cid, norm_role) in seen_success_keys
                        ):
                            changed = True
                            continue
                    kept_errors.append(err_item)
                if len(kept_errors) != len(parsed["errors"]):
                    parsed["errors"] = kept_errors

            for norm_cid, norm_role in new_success_keys:
                seen_success_keys.add((t_name, norm_cid, norm_role))

            if changed:
                has_useful_results = any(bool(parsed.get(k)) for k in ("assembled", "resolved"))
                has_unsuperseded_errors = bool(parsed.get("error") or parsed.get("errors"))
                if not has_useful_results and not has_unsuperseded_errors:
                    continue
                t_out = json.dumps(parsed, ensure_ascii=False, indent=2)

            kept_reversed.append((t_name, t_out))

        if not kept_reversed:
            return ""

        chunks: list[str] = ["--- COMPUTED TOOL RESULTS (AUTHORITATIVE) ---"]
        for t_name, t_out in reversed(kept_reversed):
            chunks.append(f"[{t_name}]\n{t_out}")
        return "\n\n".join(chunks)

    def get_last_document_text(self, doc_id: str) -> Optional[str]:
        """Return the latest in-memory document text recorded for doc_id, if any."""
        with self._state_cache_lock:
            return self._last_document_texts.get(doc_id)

    def get_last_source_tracking(self, doc_id: str) -> Optional[dict[str, Any]]:
        """Return the latest deterministic source grounding report for doc_id, if any."""
        with self._state_cache_lock:
            rep = self._last_source_tracking.get(doc_id)
            return dict(rep) if isinstance(rep, dict) else None

    def clear_last_source_tracking(self, doc_id: Optional[str]) -> None:
        """Clear any cached source tracking report for doc_id."""
        key = (doc_id or "").strip() or "unknown_document"
        with self._state_cache_lock:
            self._last_source_tracking.pop(key, None)

    def _record_history_event(
        self,
        *,
        status: str,
        node: Optional[str] = None,
        stage: Optional[str] = None,
        doc_id: Optional[str] = None,
        messages: Optional[Sequence[Any]] = None,
        outputs: Optional[Sequence[Any]] = None,
        tool_calls: Optional[Sequence[Any]] = None,
        error: Optional[BaseException] = None,
        latency_s: Optional[float] = None,
        attempt: Optional[int] = None,
        batch_idx: Optional[int] = None,
        llm_run_id: Optional[str] = None,
    ) -> None:
        if self.history_recorder is None:
            return
        ctx = get_extraction_log_context()
        entry: dict[str, Any] = {
            "source": ctx.get("source") or "extraction_graph",
            "doc_id": doc_id or ctx.get("doc_id"),
            "node": node or ctx.get("node"),
            "stage": stage or ctx.get("stage"),
            "attempt": attempt if attempt is not None else ctx.get("attempt"),
            "batch_idx": batch_idx if batch_idx is not None else ctx.get("batch_idx"),
            "status": status,
            "model": getattr(self.llm, "model", None) or getattr(self.llm, "model_name", "") or "",
            "messages": list(messages) if messages is not None else [],
            "outputs": list(outputs) if outputs is not None else [],
        }
        if tool_calls:
            entry["tool_calls"] = list(tool_calls)
        if latency_s is not None:
            entry["latency_s"] = latency_s
        if error is not None:
            entry["error"] = format_error_payload(error)
        if llm_run_id:
            entry["llm_run_id"] = llm_run_id
        self.history_recorder.record(entry)

    def _build_graph(self) -> Any:
        workflow = StateGraph(ExtractionState)

        workflow.add_node("prepare_input", self._prepare_input)
        workflow.add_node("agent_node", self._agent_node)
        workflow.add_node("tool_node", self._tool_node)
        workflow.add_node("structured_output_node", self._structured_output_node)

        workflow.add_edge(START, "prepare_input")
        workflow.add_conditional_edges(
            "prepare_input",
            self._route_after_prepare,
            {
                "agent": "agent_node",
                "structured_output": "structured_output_node",
            },
        )
        workflow.add_conditional_edges(
            "agent_node",
            self._should_continue,
            {
                "tools": "tool_node",
                "structured_output": "structured_output_node",
            },
        )
        workflow.add_conditional_edges(
            "tool_node",
            self._route_after_tool,
            {
                "agent": "agent_node",
                "structured_output": "structured_output_node",
            },
        )
        workflow.add_edge("structured_output_node", END)

        return workflow.compile()

    def _resolve_service(self) -> VisualParsingService:
        if self.service is not None:
            return self.service
        try:
            load_kwargs: dict[str, Any] = {"load_env_file": True}
            if self.config_path is not None:
                load_kwargs["config_path"] = self.config_path
            if self.dataset is not None:
                load_kwargs["dataset"] = self.dataset
            if self.dataset_root is not None:
                load_kwargs["dataset_root"] = self.dataset_root
            settings = Settings.load(**load_kwargs)
            self.service = VisualParsingService(
                config=settings.ingestion,
                pdf_dir=self.pdf_dir or settings.paths.pdf_dir,
                ingestion_dir=self.ingestion_dir or settings.paths.ingestion_dir,
            )
        except Exception:
            self.service = VisualParsingService(
                pdf_dir=self.pdf_dir,
                ingestion_dir=self.ingestion_dir,
            )
        return self.service

    def _format_schema_summary(self, *, include_descriptions: bool = False) -> str:
        """Extract a compact summary of target fields and constraints from output_model."""
        constraints = extract_schema_field_constraints(self.output_model)
        if not constraints:
            return ""

        summary_lines: list[str] = []
        plain_optional_names: list[str] = []
        for name, info in constraints.items():
            constraint_parts = []
            if info.get("enum"):
                allowed = ", ".join(repr(c) for c in info["enum"])
                constraint_parts.append(f"allowed: [{allowed}]")
            if info.get("pattern"):
                constraint_parts.append(f"pattern: {info['pattern']!r}")
            if "minimum" in info or "maximum" in info:
                bounds = []
                if "minimum" in info:
                    bounds.append(f"min={info['minimum']}")
                if "maximum" in info:
                    bounds.append(f"max={info['maximum']}")
                constraint_parts.append(", ".join(bounds))
            if info.get("validators"):
                constraint_parts.append(f"validators: [{', '.join(info['validators'])}]")

            has_default = "default" in info and info["default"] is not None
            is_required = bool(info.get("required"))
            raw_desc = (
                (self.distilled_field_descriptions.get(name) or info.get("description"))
                if include_descriptions
                else None
            )
            desc: Optional[str] = None
            if isinstance(raw_desc, str) and raw_desc.strip():
                clean_desc = re.sub(r"\s+", " ", raw_desc.strip())
                if len(clean_desc) <= 800:
                    desc = clean_desc
                else:
                    truncated = clean_desc[:797]
                    if " " in truncated:
                        truncated = truncated.rsplit(" ", 1)[0]
                    desc = truncated.rstrip() + "..."

            if not is_required and not has_default and not constraint_parts and not desc:
                plain_optional_names.append(f"`{name}`")
                continue

            if is_required:
                req_str = "required"
            elif has_default:
                req_str = f"optional, default: {info['default']!r}"
            else:
                req_str = "optional"

            suffix = f" [{' | '.join(constraint_parts)}]" if constraint_parts else ""
            if desc:
                summary_lines.append(f"- `{name}` ({req_str}){suffix}: {desc}")
            else:
                summary_lines.append(f"- `{name}` ({req_str}){suffix}")

        if plain_optional_names:
            summary_lines.append(f"- Optional fields: {', '.join(plain_optional_names)}")

        if summary_lines:
            return "TARGET SCHEMA FIELDS:\n" + "\n".join(summary_lines)
        return ""

    def _build_system_prompt(
        self,
        sys_inst: str,
        *,
        include_tool_policies: bool = True,
    ) -> str:
        """Build a stable system prompt prefix aligned across agent and structured output calls."""
        cleaned_inst = (sys_inst or "").strip()
        include_descs = bool(
            self.include_schema_descriptions or self.distilled_field_descriptions
        )
        schema_summary = self._format_schema_summary(include_descriptions=include_descs)
        domain_tools_policy = (
            self._format_domain_tools_policy(self._domain_tool_providers)
            if include_tool_policies
            else ""
        )
        structured_hints: list[str] = []
        seen_hints: set[str] = set()
        for provider in self._domain_tool_providers:
            hint = str(getattr(provider, "structured_output_hint", "") or "").strip()
            if hint and hint not in seen_hints:
                seen_hints.add(hint)
                structured_hints.append(hint)

        parts: list[str] = []
        if cleaned_inst:
            parts.append(cleaned_inst)
        if schema_summary:
            parts.append(schema_summary)
        if self.max_tool_iterations > 0:
            parts.append(
                "VISUAL PARSING POLICY:\n"
                f"TOOL ITERATION BUDGET: You have at most {self.max_tool_iterations} "
                "tool-calling iteration(s) for this document.\n"
                "1. Priority Cascade & Budget-Aware Batching:\n"
                '   - If required target data resides in unparsed manifest stubs '
                '(`<visual id="..." ...>`), call `parse_visuals`.\n'
                "   - Complementary batching: Request MULTIPLE visual IDs in one call when "
                "they contain complementary parts of the target data (e.g., "
                "definitions/entities in one visual and measurements/attributes in another).\n"
                "   - Budget-aware batching: When there are many relevant unparsed visuals "
                "relative to your remaining iterations (e.g., dense multi-visual documents, or "
                "when <= 2 iterations remain), batch ALL clearly relevant unparsed visuals "
                "together in a single `parse_visuals` call so you are not cut off by the "
                "iteration limit.\n"
                "   - Selective staggering: Only defer lower-confidence competing candidates "
                "to a later iteration when you have ample remaining iterations (> 2 left). On "
                "your FINAL remaining iteration, batch ALL remaining needed or plausible "
                "visuals in one call.\n"
                "   - Scoped vs full parsing: You may provide `target_hint` (e.g. 'section A "
                "items', 'panel c metrics') for complex multi-part figures to selectively "
                "parse matching sub-elements. If a partial result is insufficient, you may "
                'later request specific `<element id="...">[Unparsed: ...]</element>` stubs OR '
                "re-call `parse_visuals` on the root visual ID WITHOUT `target_hint` for a "
                "full parse.\n"
                "   - Failure recovery: If a visual parsing call fails, you may retry it once "
                "within your remaining budget.\n"
                "2. Manifest Plausibility Gate (No Blind Hunting & No Premature Null):\n"
                "   - Do NOT call `finalize_evidence` if target data is missing from text, but "
                "there are unparsed visuals whose manifest metadata (`> description` or "
                "caption) indicates relevant entity IDs, metrics, categories, or column names.\n"
                "   - Do NOT call `parse_visuals` blindly if missing fields are absent from "
                "text AND none of the remaining unparsed visual manifest stubs describe such "
                "data. In that case, missing fields should remain null — call "
                "`finalize_evidence`.\n"
                "3. Output Constraint: During tool-routing turns, do NOT output prose "
                "explanations or text drafts of the final extracted records. You MAY read and "
                "cross-reference parsed tables/visuals and document prose to gather accurate "
                "arguments for domain tool calls. When no (more) tool calls are needed, call "
                "`finalize_evidence`."
            )
        parts.extend(structured_hints)
        if domain_tools_policy:
            parts.append(domain_tools_policy)
        return "\n\n".join(parts).strip()

    def _collect_artifact_status_entries(
        self,
        doc_id: str,
        raw_text: str,
        doc_file: Optional[Path] = None,
    ) -> list[ArtifactStatusEntry]:
        """Collect structured artifact warnings before comments are stripped from prompts."""
        entries: list[Any] = []
        try:
            entries.extend(extract_artifact_statuses_from_markdown(raw_text))
        except Exception as exc:
            logger.debug(f"Could not extract legacy artifact statuses from markdown: {exc}")

        candidate_paths: list[Path] = []
        if doc_file is not None:
            candidate_paths.append(Path(doc_file).parent / ARTIFACT_STATUS_FILENAME)
        if doc_id and self.ingestion_dir:
            candidate_paths.append(Path(self.ingestion_dir) / doc_id / ARTIFACT_STATUS_FILENAME)
        seen_paths: set[Path] = set()
        for path in candidate_paths:
            try:
                resolved = path.resolve()
            except Exception:
                resolved = path
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            registry = load_artifact_status_registry(path)
            if registry and registry.entries:
                entries.extend(registry.entries)
                break

        merged = merge_artifact_status_entries(entries)
        return filter_artifact_statuses_for_document(merged, raw_text)

    def _artifact_statuses_from_state(
        self,
        state: ExtractionState,
        *,
        include_messages: bool = False,
    ) -> list[ArtifactStatusEntry]:
        """Resolve compact artifact warnings from state, comments, and optional sidecar."""
        raw_state_entries = state.get("artifact_statuses") or []
        entries: list[Any] = list(raw_state_entries)
        doc_text = state.get("document_text", "") or ""
        try:
            entries.extend(extract_artifact_statuses_from_markdown(doc_text))
        except Exception:
            pass
        if include_messages:
            for msg in state.get("messages", []) or []:
                content = getattr(msg, "content", "")
                if isinstance(content, str) and "oracle_notes" in content:
                    try:
                        entries.extend(extract_artifact_statuses_from_markdown(content))
                    except Exception:
                        pass
        if not raw_state_entries:
            doc_id = state.get("doc_id") or ""
            if doc_id and self.ingestion_dir:
                path = Path(self.ingestion_dir) / doc_id / ARTIFACT_STATUS_FILENAME
                registry = load_artifact_status_registry(path)
                if registry and registry.entries:
                    entries.extend(registry.entries)
        return normalize_artifact_statuses(entries)

    @staticmethod
    def _serialize_artifact_statuses(
        entries: Sequence[ArtifactStatusEntry],
    ) -> list[dict[str, Any]]:
        return [
            entry.model_dump(mode="json")
            for entry in normalize_artifact_statuses(entries)
        ]

    @staticmethod
    def _select_repair_artifact_statuses(
        entries: Sequence[ArtifactStatusEntry],
        batch_records: Sequence[Any],
        repair_instruction: str,
    ) -> list[ArtifactStatusEntry]:
        if not entries:
            return []
        parts = [str(repair_instruction or "")]
        for rec in batch_records or []:
            dumped: Any
            if isinstance(rec, BaseModel):
                dumped = rec.model_dump(mode="json")
            elif isinstance(rec, dict):
                dumped = rec
            else:
                dumped = str(rec)
            try:
                parts.append(json.dumps(dumped, ensure_ascii=False))
            except Exception:
                parts.append(str(dumped))
        haystack = " ".join(parts).casefold()
        matched = [
            entry
            for entry in entries
            if entry.entity_id and entry.entity_id.casefold() in haystack
        ]
        return matched or list(entries)

    def _prepare_input(self, state: ExtractionState) -> dict[str, Any]:
        """Extract doc_id, re-read fresh document from disk, and init message sequence."""
        raw_text = state.get("document_text", "")
        doc_id = state.get("doc_id", "")

        if not doc_id:
            m = _DOC_ID_RE.search(raw_text)
            if m:
                doc_id = m.group(1).strip()
            else:
                doc_id = "unknown_document"

        # Read latest document markdown from disk (resetting from Stage 02 manifest stubs if
        # available
        # so inference/validation starts clean while reusing cached 04_parse_visuals/ for 0 VLM
        # tokens)
        doc_file = self.document_repo._find_document_path(doc_id, self.ingestion_dir)

        if doc_file and doc_file.exists():
            try:
                manifest_md_file = (
                    doc_file.parent / "02_manifest_visuals" / "manifest_enriched_text.md"
                )
                with _get_doc_file_lock(doc_file):
                    if manifest_md_file.is_file() and manifest_md_file.stat().st_size > 0:
                        raw_text = manifest_md_file.read_text(encoding="utf-8")
                        existing_doc = (
                            doc_file.read_text(encoding="utf-8") if doc_file.exists() else None
                        )
                        if existing_doc != raw_text:
                            _atomic_write_text(doc_file, raw_text)
                        logger.debug(
                            f"Reset document '{doc_id}' from clean manifest stubs "
                            f"{manifest_md_file}"
                        )
                    else:
                        raw_text = doc_file.read_text(encoding="utf-8")
                        logger.debug(f"Re-read fresh document text for '{doc_id}' from {doc_file}")
                with self._state_cache_lock:
                    self._last_disk_texts[doc_id] = raw_text
            except Exception as e:
                logger.warning(f"Could not read document file {doc_file}: {e}")

        # Ensure doc_id tag
        if not raw_text.startswith(f"<!-- document_id: {doc_id} -->"):
            raw_text = f"<!-- document_id: {doc_id} -->\n\n" + raw_text

        with self._state_cache_lock:
            self._last_document_texts[doc_id] = raw_text
        update_extraction_log_context(doc_id=doc_id, node="prepare_input", stage="prepare_input")

        sys_inst = state.get("system_instruction", "")
        sys_prompt = self._build_system_prompt(sys_inst)

        artifact_status_entries = self._collect_artifact_status_entries(
            doc_id, raw_text, doc_file
        )
        status_block = format_artifact_status_block(artifact_status_entries)
        prompt_text = strip_oracle_notes_comments(raw_text)
        human_prompt = f"Document `{doc_id}`:\n\n{prompt_text}"
        if status_block:
            human_prompt = f"{human_prompt}\n\n{status_block}"

        return {
            "doc_id": doc_id,
            "document_text": raw_text,
            "artifact_statuses": self._serialize_artifact_statuses(artifact_status_entries),
            "tool_iterations": 0,
            "attempted_visuals": list(state.get("attempted_visuals", [])),
            "completed_visuals": list(state.get("completed_visuals", [])),
            "partial_visuals": list(state.get("partial_visuals", [])),
            "attempted_hints": {
                k: list(v) for k, v in state.get("attempted_hints", {}).items()
            },
            "visual_attempt_counts": dict(state.get("visual_attempt_counts", {})),
            "visual_attempts": int(state.get("visual_attempts", 0)),
            "executed_tool_signatures": list(state.get("executed_tool_signatures", [])),
            "failed_tool_sig_counts": dict(state.get("failed_tool_sig_counts", {})),
            "non_visual_tools_called_since_doc_change": list(
                state.get("non_visual_tools_called_since_doc_change", [])
            ),
            "last_turn_had_non_visual": False,
            "last_turn_had_tool_error": False,
            "last_turn_doc_changed": False,
            "domain_reminder_sent": bool(state.get("domain_reminder_sent", False)),
            "domain_reminder_ever_sent": bool(state.get("domain_reminder_ever_sent", False)),
            "messages": [
                SystemMessage(content=sys_prompt),
                HumanMessage(content=human_prompt),
            ],
        }

    def _route_after_prepare(self, state: ExtractionState) -> str:
        """Route after preparing input: enter ReAct tool loop when visuals or domain tools apply."""
        if self.max_tool_iterations <= 0:
            return "structured_output"
        doc_text = state.get("document_text", "")
        if (
            self._custom_visual_tool is not None
            or has_unparsed_visuals(doc_text)
            or self._active_domain_tools(doc_text)
        ):
            return "agent"
        return "structured_output"

    def _active_callback_handler(self) -> Any:
        return (
            self._callback_handler
            if self._callback_handler is not None
            else self._finish_reason_handler
        )

    def _get_attempt_telemetry(self) -> dict[str, Any]:
        ctx = get_extraction_log_context()
        cb_state = self._active_callback_handler().get_attempt_state()
        return {
            "callback_invoked": bool(
                ctx.get("callback_invoked") or cb_state.get("callback_invoked")
            ),
            "last_run_id": ctx.get("last_run_id") or cb_state.get("last_run_id"),
            "llm_error_recorded_run_id": (
                ctx.get("llm_error_recorded_run_id") or cb_state.get("llm_error_recorded_run_id")
            ),
            "last_finish_reason": ctx.get("last_finish_reason")
            or cb_state.get("last_finish_reason"),
        }

    def _invoke_with_retry(
        self,
        operation_name: str,
        fn: Callable[[], Any],
        on_retry: Optional[Callable[[int, Exception], None]] = None,
        max_retries: Optional[int] = None,
        stop_on_truncation: bool = False,
    ) -> Any:
        """Execute an LLM call with exponential backoff on transient/network errors."""
        effective_retries = self.max_retries if max_retries is None else max(0, int(max_retries))
        total_attempts = max(1, effective_retries + 1)
        last_exc: Optional[Exception] = None

        for attempt in range(1, total_attempts + 1):
            self._active_callback_handler().reset_attempt_state()
            update_extraction_log_context(
                attempt=attempt,
                callback_invoked=False,
                last_run_id=None,
                llm_error_recorded_run_id=None,
                last_finish_reason=None,
            )
            call_start = time.perf_counter()
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                telemetry = self._get_attempt_telemetry()
                last_run_id = telemetry.get("last_run_id")
                err_run_id = telemetry.get("llm_error_recorded_run_id")
                callback_invoked = bool(telemetry.get("callback_invoked"))
                if self.history_recorder is not None and (
                    err_run_id is None or err_run_id != last_run_id
                ):
                    is_post_validation = (
                        isinstance(exc, StructuredOutputSanityError) or callback_invoked
                    )
                    self._record_history_event(
                        status="error",
                        stage="post_validation_error" if is_post_validation else None,
                        error=exc,
                        latency_s=0.0
                        if is_post_validation
                        else round(time.perf_counter() - call_start, 4),
                        attempt=attempt,
                        llm_run_id=last_run_id,
                    )
                is_trunc = _is_truncation_error(exc) or _is_truncation_finish_reason(
                    telemetry.get("last_finish_reason")
                )
                if stop_on_truncation and is_trunc:
                    raise
                if attempt >= total_attempts or not _is_retryable_error(exc):
                    raise

                if on_retry is not None:
                    on_retry(attempt, exc)

                if self.retry_delay > 0:
                    base_delay = self.retry_delay * (2 ** (attempt - 1))
                    jitter = random.uniform(0.25, 1.25)
                    delay = min(60.0, base_delay + jitter)
                    logger.warning(
                        f"{operation_name} failed (attempt {attempt}/{total_attempts}): {exc}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
                else:
                    logger.warning(
                        f"{operation_name} failed (attempt {attempt}/{total_attempts}): {exc}. "
                        "Retrying..."
                    )

        assert last_exc is not None
        raise last_exc

    def _apply_retry_temperature(
        self,
        runnable: Any,
        is_retry: bool,
        base_llm: Optional[Any] = None,
    ) -> Any:
        (
            "Raise temperature to at least 0.7 on retry/repair for real chat models that support "
            "it."
        )
        target_llm = base_llm if base_llm is not None else self.llm
        model_id = getattr(target_llm, "model", None) or getattr(target_llm, "model_name", None)
        base_temp = getattr(target_llm, "temperature", None)
        needs_temp_bump = not isinstance(base_temp, (int, float)) or float(base_temp) < 0.7
        if (
            is_retry
            and needs_temp_bump
            and isinstance(target_llm, BaseChatModel)
            and not isinstance(target_llm, NonCallableMock)
            and model_supports_sampling_params(model_id)
            and hasattr(runnable, "bind")
        ):
            try:
                return runnable.bind(temperature=0.7)
            except Exception:
                return runnable
        return runnable

    @staticmethod
    def _build_aggregated_source_tracking(details: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Build summary source-tracking metrics from index-aligned record details."""
        normalized_details: list[dict[str, Any]] = []
        grounded_count = 0
        ungrounded_indices: list[int] = []
        missing_count = 0
        for new_idx, entry in enumerate(details):
            copy_entry = dict(entry)
            copy_entry["index"] = new_idx
            normalized_details.append(copy_entry)
            status = copy_entry.get("status")
            if status == "grounded":
                grounded_count += 1
            else:
                ungrounded_indices.append(new_idx)
                if status == "missing_evidence":
                    missing_count += 1
        total_recs = len(normalized_details)
        return {
            "total_records": total_recs,
            "grounded_count": grounded_count,
            "ungrounded_count": len(ungrounded_indices),
            "grounded_ratio": round(grounded_count / total_recs, 6) if total_recs > 0 else 1.0,
            "ungrounded_indices": ungrounded_indices,
            "missing_evidence_count": missing_count,
            "details": normalized_details,
        }

    def _merge_batch_records(
        self,
        batch_records: Sequence[Any],
        batch_details: Sequence[Dict[str, Any]],
        *,
        accumulated: list[Any],
        all_details: list[Dict[str, Any]],
        seen_keys: set[str],
    ) -> list[Any]:
        """Deterministically append unique batch records and aligned source-tracking details."""
        new_records: list[Any] = []
        for orig_idx, rec in enumerate(batch_records):
            if self.enable_record_dedup:
                key = _record_dedup_key(
                    rec,
                    dedup_key_fields=self.dedup_key_fields,
                    unit_pairs=self.unit_pairs,
                )
                if key in seen_keys:
                    continue
                seen_keys.add(key)
            accumulated.append(rec)
            new_records.append(rec)
            if orig_idx < len(batch_details):
                all_details.append(batch_details[orig_idx])
        return new_records

    def _deduplicate_output(self, result: Any, *, doc_id: Optional[str] = None) -> Any:
        """Apply canonical record deduplication across all structured_output_node modes."""
        if not self.enable_record_dedup or result is None:
            return result
        if isinstance(result, dict):
            records = (
                result.get("records")
                if "records" in result
                else result.get("experiments")
            )
        else:
            records = getattr(result, "records", None)
        if not isinstance(records, list) or len(records) <= 1:
            return result

        kept_records: list[Any] = []
        kept_indices: list[int] = []
        seen_keys: set[str] = set()
        for orig_idx, rec in enumerate(records):
            key = _record_dedup_key(
                rec,
                dedup_key_fields=self.dedup_key_fields,
                unit_pairs=self.unit_pairs,
            )
            if key not in seen_keys:
                seen_keys.add(key)
                kept_records.append(rec)
                kept_indices.append(orig_idx)

        if len(kept_records) == len(records):
            return result

        logger.info(
            f"Canonical post-deduplication removed {len(records) - len(kept_records)} "
            f"duplicate record(s) ({len(records)} -> {len(kept_records)})"
        )
        if doc_id:
            with self._state_cache_lock:
                prev_rep = self._last_source_tracking.get(doc_id)
                if isinstance(prev_rep, dict):
                    old_details = list(prev_rep.get("details") or [])
                    if len(old_details) == len(records):
                        filtered_details = [old_details[i] for i in kept_indices]
                        self._last_source_tracking[doc_id] = self._build_aggregated_source_tracking(
                            filtered_details
                        )
        if isinstance(result, BaseModel):
            return result.model_copy(update={"records": kept_records})
        return self.output_model(records=kept_records)

    def _agent_node(self, state: ExtractionState) -> dict[str, Any]:
        """Invoke LLM with statically bound visual, domain, and terminal tools."""
        update_extraction_log_context(
            doc_id=state["doc_id"],
            node="agent_node",
            stage="agent_node",
            batch_idx=None,
        )
        doc_text = state.get("document_text", "")
        if self._custom_visual_tool is not None:
            tools_to_bind: list[Any] = [self._custom_visual_tool]
        else:
            service = self._resolve_service()
            tools_to_bind = [make_visual_parsing_tool(state["doc_id"], service)]
        for provider in self._domain_tool_providers:
            tools_to_bind.append(
                self._build_domain_tool_instance(
                    provider,
                    doc_id=state["doc_id"],
                    doc_text=doc_text,
                )
            )
        tools_to_bind.append(_make_finalize_evidence_tool())

        target_agent_llm = self.agent_llm if self.agent_llm is not None else self.llm
        bind_kwargs: dict[str, Any] = {}
        is_real_chat_model = (
            isinstance(target_agent_llm, BaseChatModel)
            and not isinstance(target_agent_llm, NonCallableMock)
        )
        if (
            self.agent_thinking_level is not None
            and is_real_chat_model
            and hasattr(target_agent_llm, "thinking_level")
        ):
            bind_kwargs["thinking_level"] = self.agent_thinking_level
        if is_real_chat_model:
            try:
                sig = inspect.signature(target_agent_llm.bind_tools)
                if "tool_choice" in sig.parameters:
                    llm_type = str(getattr(target_agent_llm, "_llm_type", "") or "").lower()
                    bind_kwargs["tool_choice"] = "required" if "openai" in llm_type else "any"
            except (ValueError, TypeError):
                pass
        model_with_tools = target_agent_llm.bind_tools(tools_to_bind, **bind_kwargs)

        is_retry = False
        agent_messages = list(state["messages"])
        routing_demos_block = self._format_tool_routing_demos()
        if routing_demos_block:
            if agent_messages and isinstance(agent_messages[0], SystemMessage):
                base_sys = str(agent_messages[0].content or "")
                agent_messages[0] = SystemMessage(
                    content=f"{base_sys}\n\n{routing_demos_block}"
                    if base_sys
                    else routing_demos_block
                )
            else:
                agent_messages = [SystemMessage(content=routing_demos_block), *agent_messages]

        llm_messages = _strip_oracle_notes_from_messages(agent_messages)
        agent_status_entries = self._artifact_statuses_from_state(state)
        agent_status_block = format_artifact_status_block(agent_status_entries)
        if agent_status_block:
            joined_agent_text = "\n".join(
                str(getattr(msg, "content", "") or "") for msg in llm_messages
            )
            if agent_status_block not in joined_agent_text and llm_messages:
                last_idx = len(llm_messages) - 1
                last_content = getattr(llm_messages[last_idx], "content", "")
                if isinstance(last_content, str):
                    llm_messages[last_idx] = _copy_message_with_content(
                        llm_messages[last_idx],
                        f"{last_content}\n\n{agent_status_block}",
                    )

        def _call_agent() -> Any:
            target = self._apply_retry_temperature(
                model_with_tools, is_retry, base_llm=target_agent_llm
            )
            return target.invoke(llm_messages)

        def _on_agent_retry(_attempt: int, exc: Exception) -> None:
            nonlocal is_retry
            if isinstance(exc, StructuredOutputSanityError) or _is_parse_or_truncation_error(exc):
                is_retry = True

        call_start = time.perf_counter()
        response = self._invoke_with_retry(
            f"agent_node[{state['doc_id']}]",
            _call_agent,
            on_retry=_on_agent_retry,
        )
        if self.history_recorder is not None and not self._get_attempt_telemetry().get(
            "callback_invoked"
        ):
            self._record_history_event(
                status="success",
                node="agent_node",
                stage="agent_node",
                doc_id=state["doc_id"],
                messages=llm_messages,
                outputs=[getattr(response, "content", response)],
                tool_calls=getattr(response, "tool_calls", None),
                latency_s=round(time.perf_counter() - call_start, 4),
            )
        return {
            "messages": [response],
        }

    def _is_visual_call_eligible(
        self,
        vid: str,
        norm_hint: Optional[str],
        attempted_visuals: set[str],
        completed_visuals: set[str],
        partial_visuals: set[str],
        attempted_hints: dict[str, set[str]],
        attempt_counts: dict[str, int],
    ) -> bool:
        """Return True if requesting (vid, norm_hint) is allowed and not a redundant loop."""
        cleaned = str(vid).strip()
        if not cleaned:
            return False

        root_id, is_sub = _split_visual_id(cleaned)

        if is_sub:
            if cleaned in completed_visuals or cleaned in attempted_visuals:
                return False
            if root_id in completed_visuals:
                return False
            return attempt_counts.get(cleaned, 0) < self.max_visual_attempts

        if cleaned in completed_visuals:
            return False
        if cleaned in attempted_visuals and cleaned not in partial_visuals:
            return False
        if attempt_counts.get(cleaned, 0) >= self.max_visual_attempts:
            return False

        if cleaned in partial_visuals:
            if norm_hint is not None:
                hint_key = f"{cleaned}::hint::{norm_hint}"
                if hint_key in attempt_counts:
                    return attempt_counts[hint_key] < self.max_visual_attempts
                if norm_hint in attempted_hints.get(cleaned, set()):
                    return False
                return True
            return attempt_counts.get(f"{cleaned}::__full__", 0) < self.max_visual_attempts

        if norm_hint is not None:
            if norm_hint in attempted_hints.get(cleaned, set()):
                return (
                    attempt_counts.get(f"{cleaned}::hint::{norm_hint}", 0)
                    < self.max_visual_attempts
                )
        return True

    def _eligible_unparsed_visuals(
        self,
        doc_text: str,
        attempted_visuals: set[str],
        completed_visuals: set[str],
        partial_visuals: set[str],
        attempted_hints: dict[str, set[str]],
        attempt_counts: dict[str, int],
    ) -> list[str]:
        """Return unparsed or partial visual/element IDs still eligible for tool calls."""
        eligible: list[str] = []
        seen: set[str] = set()
        for v in extract_unparsed_visual_ids(doc_text):
            if v not in seen and self._is_visual_call_eligible(
                v,
                None,
                attempted_visuals,
                completed_visuals,
                partial_visuals,
                attempted_hints,
                attempt_counts,
            ):
                eligible.append(v)
                seen.add(v)
        for pv in partial_visuals:
            if pv not in seen and self._is_visual_call_eligible(
                pv,
                None,
                attempted_visuals,
                completed_visuals,
                partial_visuals,
                attempted_hints,
                attempt_counts,
            ):
                eligible.append(pv)
                seen.add(pv)
        return eligible

    @staticmethod
    def _tracking_sets_from_state(
        state: ExtractionState,
    ) -> tuple[set[str], set[str], set[str], dict[str, set[str]], dict[str, int]]:
        """Extract normalized tracking collections from ExtractionState."""
        attempted = set(state.get("attempted_visuals", []))
        completed = set(state.get("completed_visuals", []))
        partial = set(state.get("partial_visuals", []))
        hints = {k: set(v) for k, v in state.get("attempted_hints", {}).items()}
        counts = dict(state.get("visual_attempt_counts", {}))
        return attempted, completed, partial, hints, counts

    def _should_continue(self, state: ExtractionState) -> str:
        """Route to tool execution or finalize structured output."""
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None)

        if state.get("tool_iterations", 0) >= self.max_tool_iterations:
            return "structured_output"

        if not tool_calls:
            if not state.get("domain_reminder_sent", False):
                doc_text = state.get("document_text", "")
                active_names = {
                    p.name
                    for p in self._active_domain_tools(doc_text)
                    if getattr(p, "auto_remind", True)
                }
                called_names = set(state.get("non_visual_tools_called_since_doc_change", []))
                if active_names - called_names:
                    return "tools"
            return "structured_output"

        attempted, completed, partial, hints, counts = self._tracking_sets_from_state(state)
        executed_sigs = set(state.get("executed_tool_signatures", []))
        custom_visual_exhausted = (
            self._custom_visual_tool is not None
            and int(state.get("visual_attempts", 0)) >= self.max_visual_attempts
        )
        has_new_calls = False
        for tc in tool_calls:
            tc_name = tc.get("name")
            if tc_name == "finalize_evidence":
                continue
            args = tc.get("args", {}) or {}
            if tc_name == "parse_visuals":
                if custom_visual_exhausted:
                    continue
                v_ids = args.get("visual_ids", []) or []
                norm_hint = _normalize_hint(args.get("target_hint"))
                if any(
                    self._is_visual_call_eligible(
                        v, norm_hint, attempted, completed, partial, hints, counts
                    )
                    for v in v_ids
                ):
                    has_new_calls = True
                    break
            else:
                sig = self._tool_call_signature(str(tc_name or ""), args)
                if sig not in executed_sigs:
                    has_new_calls = True
                    break

        if has_new_calls:
            return "tools"

        if not state.get("domain_reminder_sent", False):
            doc_text = state.get("document_text", "")
            active_names = {
                p.name
                for p in self._active_domain_tools(doc_text)
                if getattr(p, "auto_remind", True)
            }
            called_names = set(state.get("non_visual_tools_called_since_doc_change", []))
            if active_names - called_names:
                return "tools"

        if any(tc.get("name") == "finalize_evidence" for tc in tool_calls):
            return "structured_output"

        return "structured_output"

    def _tool_node(self, state: ExtractionState) -> dict[str, Any]:
        """Execute tool calls, update visual state tracking, and refresh document context."""
        update_extraction_log_context(
            doc_id=state["doc_id"],
            node="tool_node",
            stage="tool_node",
            batch_idx=None,
        )
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []

        doc_id = state["doc_id"]
        prev_doc_text = state.get("document_text", "")
        prev_active_providers = self._active_domain_tools(prev_doc_text)
        prev_active_names = {p.name for p in prev_active_providers}

        domain_tools_by_name: dict[str, Any] = {}
        for provider in self._domain_tool_providers:
            domain_tools_by_name[provider.name] = self._build_domain_tool_instance(
                provider, doc_id=doc_id, doc_text=prev_doc_text
            )

        tool_messages: list[BaseMessage] = []
        attempted = list(state.get("attempted_visuals", []))
        completed = list(state.get("completed_visuals", []))
        partial = list(state.get("partial_visuals", []))
        hints_map: dict[str, list[str]] = {
            k: list(v) for k, v in state.get("attempted_hints", {}).items()
        }
        attempt_counts: dict[str, int] = dict(state.get("visual_attempt_counts", {}))
        curr_visual_attempts = int(state.get("visual_attempts", 0))
        executed_sigs = list(state.get("executed_tool_signatures", []))
        executed_sigs_set = set(executed_sigs)
        failed_tool_sig_counts: dict[str, int] = dict(state.get("failed_tool_sig_counts", {}))
        non_visual_called = list(state.get("non_visual_tools_called_since_doc_change", []))
        new_tool_results: list[dict[str, Any]] = []
        ran_non_visual = False
        ran_non_visual_error = False

        executed_batches: list[tuple[list[str], Optional[str], str]] = []

        for tc in tool_calls:
            tool_name = tc.get("name", "")
            tool_args = tc.get("args", {}) or {}
            call_id = tc.get("id", "")

            if tool_name == "parse_visuals":
                if self._custom_visual_tool is not None:
                    tool = self._custom_visual_tool
                else:
                    service = self._resolve_service()
                    tool = make_visual_parsing_tool(doc_id, service)
                raw_ids = [
                    str(v).strip()
                    for v in (tool_args.get("visual_ids", []) or [])
                    if str(v).strip()
                ]
                raw_hint = tool_args.get("target_hint")
                norm_hint = _normalize_hint(raw_hint)

                attempted_set = set(attempted)
                completed_set = set(completed)
                partial_set = set(partial)
                hints_set_map = {k: set(v) for k, v in hints_map.items()}

                eligible_ids: list[str] = []
                skipped_ids: list[str] = []
                if (
                    self._custom_visual_tool is not None
                    and curr_visual_attempts >= self.max_visual_attempts
                ):
                    skipped_ids = list(raw_ids)
                else:
                    for vid in raw_ids:
                        if vid not in eligible_ids and self._is_visual_call_eligible(
                            vid,
                            norm_hint,
                            attempted_set,
                            completed_set,
                            partial_set,
                            hints_set_map,
                            attempt_counts,
                        ):
                            eligible_ids.append(vid)
                        elif vid not in eligible_ids:
                            skipped_ids.append(vid)

                if not eligible_ids:
                    if raw_ids:
                        res = (
                            f"Visuals {raw_ids} have already been fully parsed, attempted with the "
                            "same hint, "
                            f"or reached the retry limit."
                        )
                    else:
                        res = "No visual_ids provided."
                else:
                    invoke_kwargs: dict[str, Any] = {"visual_ids": eligible_ids}
                    if norm_hint is not None and isinstance(raw_hint, str):
                        invoke_kwargs["target_hint"] = raw_hint.strip()
                    res = str(tool.invoke(invoke_kwargs))
                    curr_visual_attempts += 1
                    executed_batches.append((eligible_ids, norm_hint, res))
                    if skipped_ids:
                        res = (
                            f"[Skipped already-completed/exhausted visuals: {skipped_ids}]\n\n{res}"
                        )
            elif tool_name == "finalize_evidence":
                res = "Evidence gathering finalized."
            elif tool_name in domain_tools_by_name:
                sig = self._tool_call_signature(tool_name, tool_args)
                fail_limit = max(1, int(self.max_visual_attempts))
                if sig in executed_sigs_set:
                    if failed_tool_sig_counts.get(sig, 0) >= fail_limit:
                        res = f"Tool `{tool_name}` reached retry limit with identical arguments."
                    else:
                        res = f"Tool `{tool_name}` with identical arguments was already executed."
                else:
                    tool_failed_completely = False
                    try:
                        res = str(domain_tools_by_name[tool_name].invoke(tool_args))
                        if _tool_output_has_error(res):
                            ran_non_visual_error = True
                        tool_failed_completely = _tool_output_completely_failed(res)
                    except Exception as exc:
                        logger.warning(
                            f"Domain tool '{tool_name}' failed for doc '{doc_id}': {exc}"
                        )
                        res = json.dumps({"error": f"Tool execution failed: {exc}"})
                        ran_non_visual_error = True
                        tool_failed_completely = True
                    if not tool_failed_completely:
                        executed_sigs.append(sig)
                        executed_sigs_set.add(sig)
                        if tool_name not in non_visual_called:
                            non_visual_called.append(tool_name)
                        new_tool_results.append(
                            {"tool": tool_name, "args": tool_args, "output": res}
                        )
                    else:
                        fail_count = failed_tool_sig_counts.get(sig, 0) + 1
                        failed_tool_sig_counts[sig] = fail_count
                        if fail_count >= fail_limit:
                            logger.warning(
                                f"Domain tool '{tool_name}' failed {fail_count} times with "
                                "identical "
                                f"arguments for doc '{doc_id}'; stopping retries. Last output: "
                                f"{res}"
                            )
                            executed_sigs.append(sig)
                            executed_sigs_set.add(sig)
                            if tool_name not in non_visual_called:
                                non_visual_called.append(tool_name)
                            res = (
                                f"Tool `{tool_name}` reached retry limit with identical arguments."
                            )
                    ran_non_visual = True
            else:
                res = f"Tool {tool_name} not recognized."
                sig = self._tool_call_signature(str(tool_name), tool_args)
                if sig not in executed_sigs_set:
                    executed_sigs.append(sig)
                    executed_sigs_set.add(sig)

            tool_messages.append(ToolMessage(content=str(res), tool_call_id=call_id))

        # Re-read freshly enriched document from disk only if disk actually changed
        doc_file = self.document_repo._find_document_path(doc_id, self.ingestion_dir)
        enriched_content = ""
        if doc_file and doc_file.exists():
            try:
                with _get_doc_file_lock(doc_file):
                    enriched_content = doc_file.read_text(encoding="utf-8")
            except Exception:
                pass

        with self._state_cache_lock:
            prev_disk = self._last_disk_texts.get(doc_id)
            if enriched_content and enriched_content != prev_disk:
                self._last_disk_texts[doc_id] = enriched_content
                if doc_id and not enriched_content.startswith(f"<!-- document_id: {doc_id} -->"):
                    updated_doc_text = f"<!-- document_id: {doc_id} -->\n\n" + enriched_content
                else:
                    updated_doc_text = enriched_content
            else:
                updated_doc_text = state["document_text"]
                if tool_messages:
                    updated_doc_text = _merge_tool_visuals_into_document(
                        updated_doc_text, tool_messages
                    )

        # Classify each executed visual outcome after merging so partial/failed visuals remain
        # retryable
        for eligible_ids, norm_hint, batch_res in executed_batches:
            for vid in eligible_ids:
                root_id, is_sub = _split_visual_id(vid)
                outcome, root_resolved = _classify_visual_outcome(vid, batch_res, updated_doc_text)

                if outcome == "completed":
                    if vid not in completed:
                        completed.append(vid)
                    if vid not in attempted:
                        attempted.append(vid)
                    if root_resolved:
                        if root_id not in completed:
                            completed.append(root_id)
                        if root_id not in attempted:
                            attempted.append(root_id)
                        if root_id in partial:
                            partial.remove(root_id)
                elif outcome == "partial":
                    if root_id not in partial:
                        partial.append(root_id)
                    if norm_hint is not None:
                        hint_list = hints_map.setdefault(root_id, [])
                        if norm_hint not in hint_list:
                            hint_list.append(norm_hint)
                        attempt_counts.pop(f"{root_id}::hint::{norm_hint}", None)
                    else:
                        full_key = f"{root_id}::__full__"
                        attempt_counts[full_key] = attempt_counts.get(full_key, 0) + 1
                else:
                    # Failed attempt: increment retry counter; exhaust only at max_visual_attempts
                    if norm_hint is not None and not is_sub:
                        hint_list = hints_map.setdefault(root_id, [])
                        if norm_hint not in hint_list:
                            hint_list.append(norm_hint)
                        hint_key = f"{root_id}::hint::{norm_hint}"
                        attempt_counts[hint_key] = attempt_counts.get(hint_key, 0) + 1
                    else:
                        new_count = attempt_counts.get(vid, 0) + 1
                        attempt_counts[vid] = new_count
                        if new_count >= self.max_visual_attempts and vid not in attempted:
                            attempted.append(vid)
                        if not is_sub and norm_hint is None:
                            full_key = f"{root_id}::__full__"
                            attempt_counts[full_key] = attempt_counts.get(full_key, 0) + 1

        with self._state_cache_lock:
            self._last_document_texts[doc_id] = updated_doc_text

        tool_artifact_statuses = self._collect_artifact_status_entries(
            doc_id, updated_doc_text, doc_file
        )

        eligible_remaining = self._eligible_unparsed_visuals(
            updated_doc_text,
            set(attempted),
            set(completed),
            set(partial),
            {k: set(v) for k, v in hints_map.items()},
            attempt_counts,
        )

        newly_active_hint = ""
        sent_reminder = bool(state.get("domain_reminder_sent", False))
        ever_reminded = bool(state.get("domain_reminder_ever_sent", False))
        doc_changed = updated_doc_text != prev_doc_text
        is_domain_reminder_intercept = False
        if doc_changed:
            non_visual_called = []
            curr_active = self._active_domain_tools(updated_doc_text)
            newly_active = [p for p in curr_active if p.name not in prev_active_names]
            newly_active_auto = [p for p in newly_active if getattr(p, "auto_remind", True)]
            if newly_active_auto:
                sent_reminder = False
            if newly_active:
                system_text = "\n".join(
                    str(getattr(m, "content", "") or "")
                    for m in state.get("messages", [])
                    if isinstance(m, SystemMessage)
                )
                providers_needing_policy = []
                for provider in newly_active:
                    provider_hint = (provider.policy_hint or "").strip()
                    provider_policy = self._format_domain_tools_policy([provider])
                    provider_policy_body = (
                        provider_policy.split("\n", 1)[1]
                        if "\n" in provider_policy
                        else provider_policy
                    )
                    already_in_system = bool(
                        (provider_hint and provider_hint in system_text)
                        or (provider_policy_body and provider_policy_body in system_text)
                    )
                    if not already_in_system:
                        providers_needing_policy.append(provider)
                policy_txt = self._format_domain_tools_policy(providers_needing_policy)
                if policy_txt:
                    newly_active_hint = f"\n\n{policy_txt}"
                else:
                    active_names = ", ".join(p.name for p in newly_active)
                    newly_active_hint = f"\n\n[Domain tool now active: {active_names}]"
        elif not ran_non_visual and not executed_batches and not sent_reminder:
            curr_active = [
                p
                for p in self._active_domain_tools(updated_doc_text)
                if getattr(p, "auto_remind", True)
            ]
            pending_providers = [p for p in curr_active if p.name not in set(non_visual_called)]
            if pending_providers:
                pending_names = ", ".join(p.name for p in pending_providers)
                system_text = "\n".join(
                    str(getattr(m, "content", "") or "")
                    for m in state.get("messages", [])
                    if isinstance(m, SystemMessage)
                )
                providers_needing_policy = []
                for provider in pending_providers:
                    provider_hint = (provider.policy_hint or "").strip()
                    provider_policy = self._format_domain_tools_policy([provider])
                    provider_policy_body = (
                        provider_policy.split("\n", 1)[1]
                        if "\n" in provider_policy
                        else provider_policy
                    )
                    already_in_system = bool(
                        (provider_hint and provider_hint in system_text)
                        or (provider_policy_body and provider_policy_body in system_text)
                    )
                    if not already_in_system:
                        providers_needing_policy.append(provider)
                policy_txt = self._format_domain_tools_policy(providers_needing_policy)
                status_prefix = (
                    "Visual parsing is complete, but active domain tool(s) "
                    if not eligible_remaining
                    else "Active domain tool(s) "
                )
                newly_active_hint = (
                    f"[ACTION REQUIRED: {status_prefix}"
                    f"({pending_names}) have not been called yet. If this tool is genuinely "
                    f"needed for the target (non-excluded) record(s), call `{pending_names}` now. "
                    "If all matching fragments belong to excluded records or otherwise do not "
                    "require this tool, do not fabricate or call it with synthetic arguments — "
                    "immediately call finalize_evidence again to proceed.]"
                )
                if policy_txt:
                    newly_active_hint += f"\n{policy_txt}"
                sent_reminder = True
                is_domain_reminder_intercept = True

        grant_free_intercept = is_domain_reminder_intercept and not ever_reminded
        new_iterations = state.get("tool_iterations", 0) + (0 if grant_free_intercept else 1)
        if is_domain_reminder_intercept:
            ever_reminded = True
        remaining = max(0, self.max_tool_iterations - new_iterations)

        if remaining == 1:
            budget_note = (
                f"\n\n[Budget status: {new_iterations}/{self.max_tool_iterations} "
                "tool iteration(s) used, 1 FINAL iteration remaining; "
                f"{len(eligible_remaining)} eligible unparsed/partial visual(s). "
                "Batch all remaining needed visuals in your next call or call finalize_evidence.]"
            )
        else:
            budget_note = (
                f"\n\n[Budget status: {new_iterations}/{self.max_tool_iterations} "
                f"tool iteration(s) used, {remaining} remaining; "
                f"{len(eligible_remaining)} eligible unparsed/partial visual(s).]"
            )

        if tool_messages:
            last_tool_msg = tool_messages[-1]
            if (
                is_domain_reminder_intercept
                and last_tool_msg.content == "Evidence gathering finalized."
            ):
                combined_content = f"{newly_active_hint}{budget_note}"
            else:
                hint_suffix = f"\n\n{newly_active_hint}" if newly_active_hint else ""
                combined_content = f"{last_tool_msg.content}{hint_suffix}{budget_note}"
            if isinstance(last_tool_msg, ToolMessage):
                tool_messages[-1] = ToolMessage(
                    content=combined_content,
                    tool_call_id=last_tool_msg.tool_call_id,
                )
            else:
                tool_messages[-1] = HumanMessage(content=combined_content)
        elif is_domain_reminder_intercept and newly_active_hint:
            tool_messages.append(HumanMessage(content=f"{newly_active_hint}{budget_note}"))

        out_state: dict[str, Any] = {
            "messages": tool_messages,
            "document_text": updated_doc_text,
            "artifact_statuses": self._serialize_artifact_statuses(tool_artifact_statuses),
            "tool_iterations": new_iterations,
            "attempted_visuals": attempted,
            "completed_visuals": completed,
            "partial_visuals": partial,
            "attempted_hints": hints_map,
            "visual_attempt_counts": attempt_counts,
            "visual_attempts": curr_visual_attempts,
            "executed_tool_signatures": executed_sigs,
            "failed_tool_sig_counts": failed_tool_sig_counts,
            "non_visual_tools_called_since_doc_change": non_visual_called,
            "last_turn_had_non_visual": ran_non_visual,
            "last_turn_had_tool_error": ran_non_visual_error,
            "last_turn_doc_changed": doc_changed,
            "domain_reminder_sent": sent_reminder,
            "domain_reminder_ever_sent": ever_reminded,
        }
        if new_tool_results:
            out_state["tool_results"] = new_tool_results
        return out_state

    def _route_after_tool(self, state: ExtractionState) -> str:
        """Route after tool execution: to agent_node or structured_output_node."""
        if state.get("tool_iterations", 0) >= self.max_tool_iterations:
            return "structured_output"
        doc_text = state.get("document_text", "")
        custom_visual_exhausted = (
            self._custom_visual_tool is not None
            and int(state.get("visual_attempts", 0)) >= self.max_visual_attempts
        )
        if custom_visual_exhausted:
            eligible: list[str] = []
        else:
            attempted, completed, partial, hints, counts = self._tracking_sets_from_state(state)
            eligible = self._eligible_unparsed_visuals(
                doc_text,
                attempted,
                completed,
                partial,
                hints,
                counts,
            )
        if eligible:
            return "agent"
        doc_changed = bool(state.get("last_turn_doc_changed", False))
        active_providers = self._active_domain_tools(doc_text)
        if doc_changed:
            active_names = {p.name for p in active_providers}
        else:
            active_names = {
                p.name for p in active_providers if getattr(p, "auto_remind", True)
            }
        called_names = set(state.get("non_visual_tools_called_since_doc_change", []))
        if active_names - called_names:
            return "agent"
        if state.get("last_turn_had_tool_error", False):
            return "agent"
        if state.get("last_turn_had_non_visual", False):
            return "agent"
        return "structured_output"

    @staticmethod
    def _anchor_match_pattern(anchor: str) -> Optional[re.Pattern[str]]:
        """Compile a separator-tolerant regex for an anchor (e.g. `Figure 3` ~ `Figure_3`)."""
        tokens = [t for t in re.split(r"[\s_]+", anchor.strip()) if t]
        if not tokens:
            return None
        body = r"[\s_]+".join(re.escape(t) for t in tokens)
        prefix = r"(?<![A-Za-z0-9])" if tokens[0][0].isalnum() else ""
        suffix = r"(?![A-Za-z0-9])" if tokens[-1][-1].isalnum() else ""
        try:
            return re.compile(f"{prefix}{body}{suffix}", re.IGNORECASE)
        except re.error:
            return None

    @staticmethod
    def _document_paragraph_spans(doc_text: str) -> list[tuple[int, int]]:
        """Return trimmed (start, end) offsets of blank-line-separated paragraphs."""
        spans: list[tuple[int, int]] = []
        pos = 0
        text_len = len(doc_text)
        for match in re.finditer(r"\n[ \t]*\n+", doc_text):
            sep_start, sep_end = match.span()
            if sep_start > pos:
                chunk = doc_text[pos:sep_start]
                stripped = chunk.strip()
                if stripped:
                    left = pos + (len(chunk) - len(chunk.lstrip()))
                    right = sep_start - (len(chunk) - len(chunk.rstrip()))
                    spans.append((left, right))
            pos = sep_end
        if pos < text_len:
            chunk = doc_text[pos:text_len]
            if chunk.strip():
                left = pos + (len(chunk) - len(chunk.lstrip()))
                right = text_len - (len(chunk) - len(chunk.rstrip()))
                spans.append((left, right))
        return spans

    def _collect_repair_anchors(
        self,
        state: ExtractionState,
        batch_records: Sequence[Any],
        *,
        record_indices: Optional[Sequence[int]] = None,
        source_tracking_report: Optional[dict[str, Any]] = None,
    ) -> tuple[list[str], list[str]]:
        """Collect primary source anchors and secondary field anchors for a repair batch."""
        primary: list[str] = []
        secondary: list[str] = []
        seen: set[str] = set()

        def _add(raw: Any, target: list[str]) -> None:
            if not isinstance(raw, str):
                return
            cleaned = re.sub(r"\s+", " ", raw.strip())
            if not cleaned or len(cleaned) > 200:
                return
            key = cleaned.lower()
            if key in seen:
                return
            seen.add(key)
            target.append(cleaned)

        tracking_details: list[dict[str, Any]] = []
        report: Any = source_tracking_report
        if not isinstance(report, dict):
            report = state.get("source_tracking")
        if not isinstance(report, dict):
            doc_id = str(state.get("doc_id") or "")
            if doc_id:
                with self._state_cache_lock:
                    report = self._last_source_tracking.get(doc_id)
        if isinstance(report, dict):
            tracking_details = [
                dict(entry)
                for entry in (report.get("details") or [])
                if isinstance(entry, dict)
            ]
        if tracking_details:
            by_index: dict[int, dict[str, Any]] = {}
            for position, entry in enumerate(tracking_details):
                raw_idx = entry.get("index", position)
                if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
                    by_index[raw_idx] = entry
            if record_indices:
                for idx in record_indices:
                    entry = by_index.get(idx)
                    if entry:
                        _add(entry.get("evidence"), primary)
            else:
                for entry in tracking_details:
                    _add(entry.get("evidence"), primary)

        for rec in batch_records:
            if isinstance(rec, BaseModel):
                data: dict[str, Any] = rec.model_dump(mode="python")
            elif isinstance(rec, dict):
                data = rec
            elif isinstance(rec, str):
                _add(rec, primary)
                continue
            else:
                continue
            _add(data.get("source_evidence"), primary)
            for key, value in data.items():
                if key == "source_evidence":
                    continue
                if isinstance(value, str):
                    _add(value, secondary)
        return primary, secondary

    def _schema_choice_values(self) -> set[str]:
        """Return normalized schema enum/choices values for secondary anchor filtering."""
        values: set[str] = set()
        constraints = extract_schema_field_constraints(self.output_model)
        for info in constraints.values():
            for choice in info.get("enum") or []:
                if isinstance(choice, str):
                    cleaned = choice.strip().casefold()
                    if cleaned:
                        values.add(cleaned)
        fields = getattr(self.schema_config, "fields", None)
        if isinstance(fields, dict):
            for spec in fields.values():
                for choice in getattr(spec, "choices", None) or []:
                    if isinstance(choice, str):
                        cleaned = choice.strip().casefold()
                        if cleaned:
                            values.add(cleaned)
        return values

    def _build_localized_repair_messages(
        self,
        state: ExtractionState,
        batch_records: Sequence[Any],
        repair_instruction: str,
        *,
        record_indices: Optional[Sequence[int]] = None,
        source_tracking_report: Optional[dict[str, Any]] = None,
    ) -> list[BaseMessage]:
        """Build compact repair messages localized around the defective records' anchors."""
        all_status_entries = self._artifact_statuses_from_state(state)
        repair_status_entries = self._select_repair_artifact_statuses(
            all_status_entries,
            batch_records,
            repair_instruction,
        )
        repair_status_block = format_artifact_status_block(repair_status_entries)
        full_doc_text = strip_oracle_notes_comments(state.get("document_text", ""))
        primary_anchors, secondary_anchors = self._collect_repair_anchors(
            state,
            batch_records,
            record_indices=record_indices,
            source_tracking_report=source_tracking_report,
        )
        paragraph_spans = (
            self._document_paragraph_spans(full_doc_text) if full_doc_text else []
        )

        def _compile_patterns(anchors: Sequence[str]) -> list[re.Pattern[str]]:
            return [
                pattern
                for anchor in anchors
                if (pattern := self._anchor_match_pattern(anchor)) is not None
            ]

        def _localize(patterns: Sequence[re.Pattern[str]]) -> str:
            if not full_doc_text or not patterns or not paragraph_spans:
                return ""
            selected_paragraphs: set[int] = set()

            for match in _VISUAL_BLOCK_EXTRACT_RE.finditer(full_doc_text):
                visual_id_text = match.group("id") or ""
                block_text = match.group(0)
                if not any(
                    pattern.search(visual_id_text) or pattern.search(block_text)
                    for pattern in patterns
                ):
                    continue
                start, end = match.span()
                overlapping = [
                    idx
                    for idx, (para_start, para_end) in enumerate(paragraph_spans)
                    if para_start < end and para_end > start
                ]
                if overlapping:
                    lo = max(0, min(overlapping) - 2)
                    hi = min(len(paragraph_spans) - 1, max(overlapping) + 2)
                    selected_paragraphs.update(range(lo, hi + 1))

            for pattern in patterns:
                for match in pattern.finditer(full_doc_text):
                    pos = match.start()
                    for idx, (para_start, para_end) in enumerate(paragraph_spans):
                        if para_start <= pos < para_end:
                            lo = max(0, idx - 2)
                            hi = min(len(paragraph_spans) - 1, idx + 2)
                            selected_paragraphs.update(range(lo, hi + 1))
                            break

            if not selected_paragraphs:
                return ""
            return "\n\n".join(
                full_doc_text[paragraph_spans[idx][0] : paragraph_spans[idx][1]]
                for idx in sorted(selected_paragraphs)
            )

        primary_patterns = _compile_patterns(primary_anchors)
        localized_text = _localize(primary_patterns)

        if not localized_text and secondary_anchors:
            schema_choices = self._schema_choice_values()
            total_paragraphs = len(paragraph_spans)
            secondary_patterns: list[re.Pattern[str]] = []
            for anchor in secondary_anchors:
                cleaned_anchor = anchor.strip()
                if len(cleaned_anchor) < 3:
                    continue
                if cleaned_anchor.casefold() in schema_choices:
                    continue
                pattern = self._anchor_match_pattern(cleaned_anchor)
                if pattern is None:
                    continue
                if total_paragraphs:
                    matched_paragraphs = sum(
                        1
                        for para_start, para_end in paragraph_spans
                        if pattern.search(full_doc_text[para_start:para_end])
                    )
                    if matched_paragraphs / total_paragraphs > 0.30:
                        continue
                secondary_patterns.append(pattern)
            localized_text = _localize(secondary_patterns)

        # Fall back to full structured messages when localization fails or is not compact.
        if (
            not localized_text
            or not full_doc_text
            or len(localized_text) > 0.7 * len(full_doc_text)
        ):
            return self._build_structured_messages(
                state,
                repair_instruction,
                include_tool_policies=False,
            )

        sys_inst = state.get("system_instruction", "")
        full_sys_inst = self._build_system_prompt(sys_inst, include_tool_policies=False)
        tool_results_section = strip_oracle_notes_comments(
            self._format_tool_results_section(state)
        )
        tool_results_part = f"\n\n{tool_results_section}" if tool_results_section else ""
        status_part = f"\n\n{repair_status_block}" if repair_status_block else ""
        extraction_demos_block = self._format_extraction_demos()
        doc_id = state.get("doc_id") or "unknown_document"

        messages: list[BaseMessage] = []
        if full_sys_inst:
            messages.append(SystemMessage(content=full_sys_inst))
        messages.append(
            HumanMessage(
                content=(
                    f"Document `{doc_id}`:\n\n{localized_text}{status_part}{tool_results_part}"
                )
            )
        )
        if extraction_demos_block:
            messages.append(HumanMessage(content=extraction_demos_block))
        messages.append(HumanMessage(content=repair_instruction))
        return messages

    def _build_structured_messages(
        self,
        state: ExtractionState,
        user_instruction: str,
        *,
        include_tool_policies: bool = True,
    ) -> list[BaseMessage]:
        """Build a prefix-cache-aligned prompt from enriched document_text and tool results."""
        status_entries = self._artifact_statuses_from_state(state)
        status_block = format_artifact_status_block(status_entries)
        doc_text = strip_oracle_notes_comments(state.get("document_text", ""))
        sys_inst = state.get("system_instruction", "")
        full_sys_inst = self._build_system_prompt(
            sys_inst,
            include_tool_policies=include_tool_policies,
        )

        tool_results_section = strip_oracle_notes_comments(
            self._format_tool_results_section(state)
        )
        tool_results_part = f"\n\n{tool_results_section}" if tool_results_section else ""
        status_part = f"\n\n{status_block}" if status_block else ""
        extraction_demos_block = self._format_extraction_demos()

        if doc_text and doc_text.strip():
            messages: list[BaseMessage] = []
            if full_sys_inst:
                messages.append(SystemMessage(content=full_sys_inst))
            doc_id = state.get("doc_id") or "unknown_document"
            messages.append(
                HumanMessage(
                    content=(
                        f"Document `{doc_id}`:\n\n{doc_text}{status_part}{tool_results_part}"
                    )
                )
            )
            if extraction_demos_block:
                messages.append(HumanMessage(content=extraction_demos_block))
            messages.append(HumanMessage(content=user_instruction))
            return messages

        # Fallback for unit tests providing only messages without document_text
        structured_messages: list[BaseMessage] = _strip_oracle_notes_from_messages(
            state.get("messages", [])
        )
        if structured_messages and isinstance(structured_messages[0], SystemMessage):
            structured_messages[0] = SystemMessage(content=full_sys_inst)
        while (
            structured_messages
            and isinstance(structured_messages[-1], AIMessage)
            and not getattr(structured_messages[-1], "tool_calls", None)
        ):
            structured_messages.pop()
        fallback_status_block = format_artifact_status_block(
            self._artifact_statuses_from_state(state, include_messages=True)
        )
        if fallback_status_block:
            joined_existing = "\n".join(
                str(getattr(msg, "content", "") or "") for msg in structured_messages
            )
            if fallback_status_block not in joined_existing:
                structured_messages.append(HumanMessage(content=fallback_status_block))
        if tool_results_section:
            structured_messages.append(HumanMessage(content=tool_results_section))
        if extraction_demos_block:
            structured_messages.append(HumanMessage(content=extraction_demos_block))
        if not structured_messages or not isinstance(structured_messages[-1], HumanMessage):
            structured_messages.append(HumanMessage(content=user_instruction))
        return _strip_oracle_notes_from_messages(structured_messages)

    def _raise_if_truncated_response(self) -> None:
        """Raise when the last LLM attempt ended with a truncation finish reason."""
        finish_reason = self._get_attempt_telemetry().get("last_finish_reason")
        if _is_truncation_finish_reason(finish_reason):
            raise StructuredOutputTruncatedError(normalize_finish_reason(finish_reason))

    def _call_structured_model(
        self,
        structured_model: Any,
        messages: list[BaseMessage],
        base_llm: Optional[Any] = None,
    ) -> Any:
        """Invoke structured_model using streaming keep-alive for real chat models."""
        target_llm = base_llm if base_llm is not None else self.llm
        can_stream = (
            self.use_streaming
            and isinstance(target_llm, BaseChatModel)
            and not isinstance(target_llm, NonCallableMock)
            and isinstance(structured_model, Runnable)
            and not isinstance(structured_model, NonCallableMock)
        )
        if can_stream:
            try:
                last_parsed: Any = None
                for chunk in structured_model.stream(messages):
                    if chunk is not None:
                        last_parsed = chunk
            except NotImplementedError:
                last_parsed = None
            except Exception as exc:
                if isinstance(exc, CircuitBreakerError):
                    raise
                finish_reason = self._get_attempt_telemetry().get("last_finish_reason")
                if _is_truncation_finish_reason(finish_reason):
                    normalized = normalize_finish_reason(finish_reason)
                    try:
                        setattr(exc, "finish_reason", normalized)
                    except Exception:
                        raise StructuredOutputTruncatedError(normalized) from exc
                raise
            else:
                # Streaming PydanticOutputParser can yield a valid partial object even when the
                # underlying response was cut off by MAX_TOKENS. Always check finish_reason
                # before accepting the parsed result.
                self._raise_if_truncated_response()
                if last_parsed is not None:
                    return last_parsed
        try:
            result = structured_model.invoke(messages)
        except Exception as exc:
            if isinstance(exc, CircuitBreakerError):
                raise
            finish_reason = self._get_attempt_telemetry().get("last_finish_reason")
            if _is_truncation_finish_reason(finish_reason):
                normalized = normalize_finish_reason(finish_reason)
                try:
                    setattr(exc, "finish_reason", normalized)
                except Exception:
                    raise StructuredOutputTruncatedError(normalized) from exc
            raise
        self._raise_if_truncated_response()
        return result

    def _validate_structured_result(self, result: Any, state: ExtractionState) -> Any:
        (
            "Run domain-independent sanity checks and declarative field validators on parsed "
            "output."
        )
        if not self.enable_sanity_checks:
            if self.enable_field_validators:
                return validate_output_field_validators(
                    result,
                    output_model=self.output_model,
                )
            return result
        grounding_doc_text = state.get("document_text", "")
        tool_results_section = self._format_tool_results_section(state)
        if tool_results_section:
            grounding_doc_text = f"{grounding_doc_text}\n\n{tool_results_section}"
        return validate_structured_output_sanity(
            result,
            document_text=grounding_doc_text,
            system_instruction=state.get("system_instruction", ""),
            output_model=self.output_model,
            config=self._sanity_config,
        )

    @staticmethod
    def _format_sanity_retry_feedback(exc: Exception) -> str:
        """Build a concise, domain-independent corrective prompt suffix after a sanity failure."""
        return (
            "\n"
            "\n"
            f"[CORRECTIVE INSTRUCTION: Your previous structured output failed a sanity check ({exc}"
            "). "
            "Re-extract carefully from the document, ensuring all field values strictly match the "
            "schema "
            "constraints and are grounded in the document text and language without extraneous or "
            "repeated "
            "hallucinated tokens.]"
        )

    def _attempt_local_record_repair(
        self,
        state: ExtractionState,
        exc: StructuredOutputSanityError,
        *,
        is_retry: bool = False,
        source_tracking_report: Optional[dict[str, Any]] = None,
    ) -> Optional[Any]:
        """Attempt batched field-level repair of failing records without full regeneration."""
        partial = exc.partial_output
        if partial is None:
            return None
        record_model = _extract_record_model(self.output_model)
        if record_model is None:
            return None
        records = list(getattr(partial, "records", None) or [])
        if not records:
            return None

        failed = list(
            dict.fromkeys(idx for idx in exc.failed_record_indices if 0 <= idx < len(records))
        )
        if not failed:
            return None

        failing_field_names = [f for f in exc.field_names if f in record_model.model_fields]
        threshold = min(15, max(1, len(records) // 3))
        is_field_scoped_large = bool(failing_field_names) and len(records) > 6
        if not is_field_scoped_large and (len(records) <= len(failed) or len(failed) > threshold):
            return None

        target_field_names = (
            failing_field_names if failing_field_names else list(record_model.model_fields.keys())
        )
        patch_field_defs: dict[str, Any] = {}
        for fname in target_field_names:
            finfo = record_model.model_fields[fname]
            fann = finfo.annotation if finfo.annotation is not None else Any
            patch_field_defs[fname] = (
                Optional[fann],  # type: ignore[valid-type]
                Field(default=None, description=finfo.description),
            )
        patch_fields_model = create_model(
            f"{record_model.__name__}PatchFields",
            **patch_field_defs,
        )

        class _PatchItemBase(BaseModel):
            model_config = ConfigDict(extra="ignore")

            @model_validator(mode="before")
            @classmethod
            def _coerce_legacy_record_to_patches(cls, data: Any) -> Any:
                if isinstance(data, dict) and "patches" not in data and "record" in data:
                    remapped = dict(data)
                    rec_val = remapped.pop("record")
                    if isinstance(rec_val, BaseModel):
                        rec_val = rec_val.model_dump(mode="python")
                    remapped["patches"] = rec_val
                    return remapped
                return data

        patched_item_model = create_model(
            f"{record_model.__name__}PatchItem",
            __base__=_PatchItemBase,
            index=(int, Field(..., description="0-based index of the failed record to repair")),
            patches=(
                patch_fields_model,
                Field(..., description="Only the repaired values for the failing fields"),
            ),
        )
        patched_output_model = create_model(
            f"{self.output_model.__name__}PatchOutput",
            repairs=(
                list[patched_item_model],  # type: ignore[valid-type]
                Field(..., description="List of field-level record patches"),
            ),
        )

        target_repair_llm = self.repair_llm if self.repair_llm is not None else self.llm
        base_repair_model = target_repair_llm.with_structured_output(patched_output_model)
        reasons_text = "\n".join(f"- {r}" for r in exc.reasons) if exc.reasons else f"- {exc}"

        patched_records = list(records)
        target_field_set = set(target_field_names)
        applied = 0
        repair_batch_size = 15

        for batch_start in range(0, len(failed), repair_batch_size):
            batch_indices = failed[batch_start : batch_start + repair_batch_size]
            failed_items: list[str] = []
            for idx in batch_indices:
                rec = records[idx]
                dumped: Any
                if isinstance(rec, BaseModel):
                    dumped = rec.model_dump(mode="json")
                elif isinstance(rec, dict):
                    dumped = rec
                else:
                    dumped = str(rec)
                dumped_json = json.dumps(dumped, ensure_ascii=False, separators=(",", ":"))
                failed_items.append(f"- index {idx}: {dumped_json}")

            fields_label = ", ".join(target_field_names)
            repair_instruction = (
                f"The following extracted record(s) failed validation on field(s): {fields_label}\n"
                f"{chr(10).join(failed_items)}\n\n"
                "Validation error(s):\n"
                f"{reasons_text}\n\n"
                f"Repair ONLY the failing field(s) ({fields_label}) for these {len(batch_indices)} "
                "record(s) at their exact 0-based index using the document and tool results. "
                "Return `{index, patches}` entries in `repairs`."
            )
            repair_messages = self._build_localized_repair_messages(
                state,
                [records[idx] for idx in batch_indices],
                repair_instruction,
                record_indices=batch_indices,
                source_tracking_report=source_tracking_report,
            )
            is_repair_retry = is_retry

            def _call_repair() -> Any:
                repair_model = self._apply_retry_temperature(
                    base_repair_model,
                    is_repair_retry,
                    base_llm=target_repair_llm,
                )
                return self._call_structured_model(
                    repair_model,
                    repair_messages,
                    base_llm=target_repair_llm,
                )

            def _on_repair_retry(_attempt: int, retry_exc: Exception) -> None:
                nonlocal is_repair_retry
                if isinstance(retry_exc, StructuredOutputSanityError) or (
                    _is_parse_or_truncation_error(retry_exc)
                ):
                    is_repair_retry = True

            repair_res = self._invoke_with_retry(
                f"local_record_repair[{state.get('doc_id', '')}]",
                _call_repair,
                on_retry=_on_repair_retry,
                max_retries=min(self.max_retries, 2),
            )

            batch_set = set(batch_indices)
            for item in getattr(repair_res, "repairs", None) or []:
                repair_idx = getattr(item, "index", None)
                patches_obj = getattr(item, "patches", None)
                if (
                    not isinstance(repair_idx, int)
                    or isinstance(repair_idx, bool)
                    or repair_idx not in batch_set
                    or patches_obj is None
                ):
                    continue
                if isinstance(patches_obj, BaseModel):
                    raw_patch = patches_obj.model_dump(mode="python")
                    explicit_fields = set(getattr(patches_obj, "model_fields_set", set()) or set())
                    update_keys = (
                        (explicit_fields & target_field_set)
                        if (explicit_fields & target_field_set)
                        else {k for k in target_field_set if raw_patch.get(k) is not None}
                    )
                    patch_updates = {k: raw_patch[k] for k in update_keys if k in raw_patch}
                elif isinstance(patches_obj, dict):
                    patch_updates = {
                        k: v for k, v in patches_obj.items() if k in target_field_set
                    }
                else:
                    patch_updates = {}

                if not patch_updates:
                    continue
                existing = patched_records[repair_idx]
                if isinstance(existing, BaseModel):
                    merged_data = existing.model_dump(mode="python")
                    merged_data.update(patch_updates)
                    try:
                        patched_records[repair_idx] = type(existing).model_validate(merged_data)
                        applied += 1
                    except ValidationError as val_exc:
                        logger.warning(
                            f"Rejected invalid local repair patch for doc "
                            f"'{state.get('doc_id', '')}' record {repair_idx}: {val_exc}"
                        )
                        continue
                elif isinstance(existing, dict):
                    merged_dict = dict(existing)
                    merged_dict.update(patch_updates)
                    patched_records[repair_idx] = merged_dict
                    applied += 1

        if applied == 0:
            return None

        if isinstance(partial, BaseModel):
            candidate = partial.model_copy(update={"records": patched_records})
        else:
            candidate = self.output_model(records=patched_records)
        return self._validate_structured_result(candidate, state)

    def _validate_or_repair_structured_result(
        self,
        raw_res: Any,
        state: ExtractionState,
        max_local_repairs: int = 1,
        source_tracking_report: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Validate structured output, attempting local record repair before full retry."""
        try:
            return self._validate_structured_result(raw_res, state)
        except StructuredOutputSanityError as exc:
            current_exc: StructuredOutputSanityError = exc
            for repair_attempt in range(max_local_repairs):
                try:
                    repaired = self._attempt_local_record_repair(
                        state,
                        current_exc,
                        is_retry=repair_attempt > 0,
                        source_tracking_report=source_tracking_report,
                    )
                    if repaired is not None:
                        return repaired
                    break
                except StructuredOutputSanityError as repair_exc:
                    current_exc = repair_exc
                except CircuitBreakerError:
                    raise
                except Exception as repair_err:
                    logger.warning(
                        f"Local record repair failed for doc '{state.get('doc_id', '')}': "
                        f"{repair_err}"
                    )
                    break
            raise

    def _format_batch_cursor_index(
        self,
        accumulated: list[Any],
        *,
        max_recent: int = 30,
    ) -> str:
        """Build a bounded, compact key-index cursor instead of dumping full JSON records."""
        total = len(accumulated)
        recent = accumulated[-max_recent:] if total > max_recent else accumulated
        start_num = total - len(recent) + 1

        cursor_entries: list[str] = []
        for offset, rec in enumerate(recent):
            if isinstance(rec, BaseModel):
                dumped = rec.model_dump(mode="json", exclude_none=True)
            elif isinstance(rec, dict):
                dumped = {k: v for k, v in rec.items() if v is not None}
            else:
                dumped = rec

            if not isinstance(dumped, dict):
                cursor_entries.append(
                    json.dumps(dumped, ensure_ascii=False, separators=(",", ":"))
                )
                continue

            compact: dict[str, Any] = {}
            if self.dedup_key_fields:
                for kf in self.dedup_key_fields:
                    val = dumped.get(kf)
                    if val is not None and val != "":
                        compact[kf] = (
                            val if not isinstance(val, str) or len(val) <= 60 else val[:57] + "..."
                        )
            else:
                for k, val in dumped.items():
                    if _is_identifier_field(str(k)) and val is not None and val != "":
                        compact[str(k)] = (
                            val if not isinstance(val, str) or len(val) <= 60 else val[:57] + "..."
                        )

            if not compact:
                for k, val in dumped.items():
                    kl = str(k).lower()
                    if (
                        kl in ("unit", "units", "notes", "description")
                        or kl.endswith(("_unit", "_units"))
                    ):
                        continue
                    if isinstance(val, (str, int, float, bool)):
                        compact[str(k)] = (
                            val if not isinstance(val, str) or len(val) <= 48 else val[:45] + "..."
                        )
                        if len(compact) >= 2:
                            break

            if compact:
                cursor_entries.append(
                    json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
                )
            else:
                cursor_entries.append(json.dumps({"record_num": start_num + offset}))

        header = (
            f"(showing last {len(cursor_entries)} of {total} extracted record keys)"
            if total > max_recent
            else f"({total} extracted record keys)"
        )
        return header + "\n" + "\n".join(cursor_entries)

    def _format_tool_routing_demos(self) -> str:
        """Format compact routing-isolated tool demos for _agent_node only."""
        if not self.tool_routing_demos:
            return ""
        lines = [
            "TOOL ROUTING EXAMPLES (tool/visual selection guidance; do NOT alter finalize_evidence "
            "rules):"
        ]
        for idx, demo in enumerate(self.tool_routing_demos[:5], 1):
            cue = str(demo.get("cue") or demo.get("context") or "").strip()[:160]
            action = str(demo.get("action") or demo.get("tool") or "").strip()[:160]
            why = str(demo.get("rationale") or "").strip()[:140]
            part = f"{idx}. Cue: {cue} -> Call: {action}"
            if why:
                part += f" ({why})"
            lines.append(part)
        return "\n".join(lines)

    def _format_extraction_demos(self) -> str:
        """Format compact extraction demos for structured_output_node only."""
        if not self.extraction_demos:
            return ""
        lines = ["EXTRACTION EXAMPLES (compact; match target schema format):"]
        for idx, demo in enumerate(self.extraction_demos[:5], 1):
            snippet = str(demo.get("input_snippet") or demo.get("context") or "").strip()[:220]
            output = demo.get("record") or demo.get("output") or {}
            out_json = (
                json.dumps(output, ensure_ascii=False, separators=(",", ":"))
                if isinstance(output, (dict, list))
                else str(output)
            )[:280]
            lines.append(f"{idx}. Text: {snippet}\n   Record: {out_json}")
        return "\n".join(lines)

    def _get_source_tracked_output_model(self) -> tuple[Type[BaseModel], bool]:
        """Return wrapper container model adding optional `source_evidence` if enabled."""
        if not self.enable_source_tracking:
            return self.output_model, False
        record_model = _extract_record_model(self.output_model)
        if record_model is None:
            return self.output_model, False
        with self._state_cache_lock:
            cached = self._source_tracked_model_cache.get(self.output_model)
            if cached is not None:
                return cached, True
            tracked_rec = create_model(
                f"{record_model.__name__}WithSource",
                __base__=record_model,
                source_evidence=(
                    Optional[str],
                    Field(
                        default=None,
                        description=(
                            "Short verbatim anchor quote (<=12 words) or visual/table ID "
                            "(e.g. Table_1, Scheme_2) grounding this record in the document."
                        ),
                    ),
                ),
            )
            orig_records_field = self.output_model.model_fields.get("records")
            records_alias = (
                orig_records_field.validation_alias
                if orig_records_field is not None
                and orig_records_field.validation_alias is not None
                else AliasChoices("records", "experiments")
            )
            tracked_container = create_model(
                f"{self.output_model.__name__}WithSource",
                __base__=self.output_model,
                records=(
                    list[tracked_rec],  # type: ignore[valid-type]
                    Field(
                        default_factory=list,
                        validation_alias=records_alias,
                        description="Extracted records with source_evidence anchors.",
                    ),
                ),
            )
            self._source_tracked_model_cache[self.output_model] = tracked_container
            return tracked_container, True

    def _attempt_local_source_evidence_repair(
        self,
        state: ExtractionState,
        clean_records: list[Any],
        evidence_values: list[Optional[str]],
        ungrounded_indices: list[int],
    ) -> Optional[list[Optional[str]]]:
        """Attempt batched local repair of `source_evidence` only for ungrounded records."""
        total = len(clean_records)
        if total <= 1 or not ungrounded_indices:
            return None
        failed = list(dict.fromkeys(idx for idx in ungrounded_indices if 0 <= idx < total))
        if not failed:
            return None
        threshold = min(15, max(1, total // 3))
        if len(failed) >= total or (total <= 6 and len(failed) > threshold):
            return None

        class _SourcePatchItem(BaseModel):
            model_config = ConfigDict(extra="ignore")
            index: int = Field(
                ..., description="0-based index of the record needing source_evidence"
            )
            source_evidence: Optional[str] = Field(
                default=None,
                description=(
                    "Short verbatim anchor quote (<=12 words) or visual/table ID "
                    "(e.g. Table_1, Scheme_2) grounding this record in the document."
                ),
            )

        class _SourcePatchOutput(BaseModel):
            repairs: list[_SourcePatchItem] = Field(
                default_factory=list,
                description="List of repaired source_evidence anchors by 0-based index",
            )

        target_repair_llm = self.repair_llm if self.repair_llm is not None else self.llm
        base_repair_model = target_repair_llm.with_structured_output(_SourcePatchOutput)
        updated_evidence = list(evidence_values)
        applied = 0
        repair_batch_size = 15

        for batch_start in range(0, len(failed), repair_batch_size):
            batch_indices = failed[batch_start : batch_start + repair_batch_size]
            failed_items: list[str] = []
            for idx in batch_indices:
                rec = clean_records[idx]
                dumped_rec: Any
                if isinstance(rec, BaseModel):
                    dumped_rec = rec.model_dump(mode="json")
                elif isinstance(rec, dict):
                    dumped_rec = rec
                else:
                    dumped_rec = str(rec)
                dumped_json = json.dumps(dumped_rec, ensure_ascii=False, separators=(",", ":"))
                prev_ev = evidence_values[idx] if idx < len(evidence_values) else None
                failed_items.append(
                    f"- index {idx} (bad source_evidence={prev_ev!r}): {dumped_json}"
                )

            repair_instruction = (
                "The following extracted record(s) have missing or ungrounded `source_evidence`:\n"
                f"{chr(10).join(failed_items)}\n\n"
                "Provide ONLY a valid, verifiable `source_evidence` anchor (verbatim quote <=12 "
                "words "
                "or exact visual/table ID such as Table_1, Scheme_2) from the document or tool "
                "results "
                f"for these {len(batch_indices)} record(s) at their exact 0-based index. "
                "Return `{index, source_evidence}` entries in `repairs`."
            )
            repair_messages = self._build_structured_messages(state, repair_instruction)
            is_repair_retry = False

            def _call_repair() -> Any:
                repair_model = self._apply_retry_temperature(
                    base_repair_model,
                    is_repair_retry,
                    base_llm=target_repair_llm,
                )
                return self._call_structured_model(
                    repair_model,
                    repair_messages,
                    base_llm=target_repair_llm,
                )

            def _on_repair_retry(_attempt: int, retry_exc: Exception) -> None:
                nonlocal is_repair_retry
                if isinstance(retry_exc, StructuredOutputSanityError) or (
                    _is_parse_or_truncation_error(retry_exc)
                ):
                    is_repair_retry = True

            repair_res = self._invoke_with_retry(
                f"local_source_repair[{state.get('doc_id', '')}]",
                _call_repair,
                on_retry=_on_repair_retry,
                max_retries=min(self.max_retries, 2),
            )

            batch_set = set(batch_indices)
            for item in getattr(repair_res, "repairs", None) or []:
                repair_idx = getattr(item, "index", None)
                new_ev = getattr(item, "source_evidence", None)
                if (
                    not isinstance(repair_idx, int)
                    or isinstance(repair_idx, bool)
                    or repair_idx not in batch_set
                    or not isinstance(new_ev, str)
                    or not new_ev.strip()
                ):
                    continue
                updated_evidence[repair_idx] = new_ev.strip()
                applied += 1

        return updated_evidence if applied > 0 else None

    def _unwrap_source_tracked_result(
        self,
        raw_res: Any,
        state: ExtractionState,
        *,
        is_source_tracked: bool,
        allow_source_repair: bool = True,
        record_tracking: bool = True,
    ) -> tuple[Any, Optional[dict[str, Any]]]:
        (
            "Strip `source_evidence`, run deterministic grounding check, and rebuild clean "
            "output_model."
        )
        if not is_source_tracked or raw_res is None:
            return raw_res, None

        record_model = _extract_record_model(self.output_model)
        if record_model is None:
            return raw_res, None

        raw_records = _extract_records_from_result(raw_res)
        clean_records: list[Any] = []
        evidence_values: list[Optional[str]] = []
        for rec in raw_records:
            if isinstance(rec, BaseModel):
                ev = getattr(rec, "source_evidence", None)
                dumped = rec.model_dump(mode="python", exclude={"source_evidence"})
                clean_rec = record_model.model_validate(dumped)
            elif isinstance(rec, dict):
                ev = rec.get("source_evidence")
                dumped = {k: v for k, v in rec.items() if k != "source_evidence"}
                clean_rec = record_model.model_validate(dumped)
            else:
                ev = None
                clean_rec = rec
            evidence_values.append(str(ev) if ev is not None else None)
            clean_records.append(clean_rec)

        clean_out = self.output_model(records=clean_records)
        doc_id = state.get("doc_id") or "unknown_document"
        doc_text = state.get("document_text", "")
        tool_text = self._format_tool_results_section(state)
        report = check_source_grounding(
            clean_records,
            evidence_values,
            document_text=doc_text,
            tool_results_text=tool_text,
        )

        if report["ungrounded_count"] > 0:
            logger.warning(
                f"Source tracking for doc '{doc_id}': {report['ungrounded_count']}/"
                f"{report['total_records']} "
                f"record(s) ungrounded (policy={self.source_tracking_policy})."
            )
            if allow_source_repair and self.source_tracking_policy == "repair":
                try:
                    repaired_ev = self._attempt_local_source_evidence_repair(
                        state,
                        clean_records,
                        evidence_values,
                        list(report["ungrounded_indices"]),
                    )
                    if repaired_ev is not None:
                        report = check_source_grounding(
                            clean_records,
                            repaired_ev,
                            document_text=doc_text,
                            tool_results_text=tool_text,
                        )
                except CircuitBreakerError:
                    raise
                except Exception as repair_err:
                    logger.warning(
                        f"Local source_evidence repair failed for doc '{doc_id}': {repair_err}"
                    )

                if report["ungrounded_count"] > 0:
                    if self.max_retries > 0:
                        if record_tracking:
                            with self._state_cache_lock:
                                self._last_source_tracking[doc_id] = report
                        raise StructuredOutputSanityError(
                            f"Source grounding failed for {report['ungrounded_count']} record(s).",
                            reasons=[
                                f"record {idx} lacks verifiable source_evidence anchor in document/"
                                "tool results"
                                for idx in report["ungrounded_indices"][:5]
                            ],
                            failed_record_indices=report["ungrounded_indices"],
                            partial_output=clean_out,
                        )
                    logger.warning(
                        f"Source tracking policy 'repair' degraded to 'warn' for doc '{doc_id}' "
                        f"because max_retries=0 ({report['ungrounded_count']}/"
                        f"{report['total_records']} ungrounded)."
                    )

        if record_tracking:
            with self._state_cache_lock:
                self._last_source_tracking[doc_id] = report

        return clean_out, report

    def _extract_entity_manifest(self, state: ExtractionState) -> list[str]:
        """Extract lightweight ordered list of unique target entities before bounded batching."""
        doc_id = state.get("doc_id", "unknown_document")
        update_extraction_log_context(
            doc_id=doc_id,
            node="structured_output_node",
            stage="entity_manifest",
            batch_idx=None,
        )
        prompt = (
            "List ONLY the unique target entity/compound/"
            "sample identifiers present in the document "
            "and computed tool results (in document order). Do not extract full attributes yet."
        )
        messages = self._build_structured_messages(state, prompt)
        try:
            manifest_model = self.llm.with_structured_output(EntityManifest)
            res = self._invoke_with_retry(
                f"entity_manifest[{doc_id}]",
                lambda: self._call_structured_model(manifest_model, messages),
                stop_on_truncation=False,
            )
            raw_entities = list(getattr(res, "entities", None) or [])
        except CircuitBreakerError:
            raise
        except Exception as exc:
            logger.warning(
                f"EntityManifest extraction failed for doc '{state.get('doc_id', '')}': {exc}; "
                "falling back to standard extraction."
            )
            return []

        deduped: list[str] = []
        seen: set[str] = set()
        for ent in raw_entities:
            clean = str(ent or "").strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                deduped.append(clean)
        return deduped

    def _extract_records_manifest_batched(
        self,
        state: ExtractionState,
        target_schema: Type[BaseModel],
        *,
        is_source_tracked: bool,
    ) -> Any:
        """Extract records via EntityManifest -> Bounded Batch (chunks of manifest_batch_size)."""
        doc_id = state.get("doc_id", "unknown_document")
        entities = self._extract_entity_manifest(state)
        structured_model = self.llm.with_structured_output(target_schema)
        if not entities:
            if self.structured_output_batch_size > 0:
                return self._extract_records_batched(
                    state, structured_model, is_source_tracked=is_source_tracked
                )
            return None

        batch_size = self.manifest_batch_size
        pending_chunks: deque[list[str]] = deque(
            entities[start : start + batch_size] for start in range(0, len(entities), batch_size)
        )
        accumulated: list[Any] = []
        seen_keys: set[str] = set()
        all_details: list[dict[str, Any]] = []
        safety_ceiling = max(1, int(self.max_structured_output_batches))
        chunk_idx = 0

        while pending_chunks and chunk_idx < safety_ceiling:
            chunk_idx += 1
            chunk = pending_chunks.popleft()
            chunk_str = ", ".join(chunk)
            batch_stage = f"manifest_batch_{chunk_idx}"
            update_extraction_log_context(
                doc_id=doc_id,
                node="structured_output_node",
                stage=batch_stage,
                batch_idx=chunk_idx,
            )
            retry_feedback: Optional[str] = None
            is_batch_retry = False
            source_repair_done = False
            last_chunk_messages: list[BaseMessage] = []

            def _run_chunk() -> Any:
                nonlocal source_repair_done, last_chunk_messages
                inst = (
                    f"Extract complete structured records ONLY for the following target entities "
                    f"(batch {chunk_idx}): [{chunk_str}]. "
                    "Do not include entities outside this list."
                )
                if retry_feedback:
                    inst = f"{inst}{retry_feedback}"
                last_chunk_messages = self._build_structured_messages(state, inst)
                target_model = self._apply_retry_temperature(structured_model, is_batch_retry)
                raw_res = self._call_structured_model(target_model, last_chunk_messages)
                allow_repair = not source_repair_done
                clean_res, rep = self._unwrap_source_tracked_result(
                    raw_res,
                    state,
                    is_source_tracked=is_source_tracked,
                    allow_source_repair=allow_repair,
                    record_tracking=False,
                )
                validated = self._validate_or_repair_structured_result(
                    clean_res,
                    state,
                    source_tracking_report=rep,
                )
                return validated, rep

            def _on_chunk_retry(_attempt: int, exc: Exception) -> None:
                nonlocal retry_feedback, is_batch_retry, source_repair_done
                if isinstance(exc, StructuredOutputSanityError):
                    if "Source grounding failed" in str(exc):
                        source_repair_done = True
                    is_batch_retry = True
                    retry_feedback = self._format_sanity_retry_feedback(exc)
                elif _is_parse_or_truncation_error(exc):
                    is_batch_retry = True

            chunk_start = time.perf_counter()
            try:
                chunk_res, chunk_rep = self._invoke_with_retry(
                    f"manifest_batch[{doc_id}][batch={chunk_idx}]",
                    _run_chunk,
                    on_retry=_on_chunk_retry,
                    stop_on_truncation=(len(chunk) > 1),
                )
            except CircuitBreakerError:
                raise
            except Exception as exc:
                is_chunk_trunc = _is_truncation_error(exc) or _is_truncation_finish_reason(
                    self._get_attempt_telemetry().get("last_finish_reason")
                )
                if is_chunk_trunc and len(chunk) > 1:
                    mid = len(chunk) // 2
                    left = chunk[:mid]
                    right = chunk[mid:]
                    logger.warning(
                        f"Manifest batch {chunk_idx} for doc '{doc_id}' truncated at {len(chunk)} "
                        "entities "
                        f"({exc}); splitting into chunks of {len(left)} and {len(right)}."
                    )
                    pending_chunks.appendleft(right)
                    pending_chunks.appendleft(left)
                    continue
                if chunk_idx > 1 and accumulated:
                    logger.warning(
                        f"Manifest batch {chunk_idx} failed for doc '{doc_id}' ({exc}); "
                        f"preserving {len(accumulated)} already-extracted records."
                    )
                    break
                raise

            if (
                self.history_recorder is not None
                and not self._get_attempt_telemetry().get("callback_invoked")
            ):
                self._record_history_event(
                    status="success",
                    node="structured_output_node",
                    stage=batch_stage,
                    doc_id=doc_id,
                    messages=last_chunk_messages,
                    outputs=[chunk_res],
                    batch_idx=chunk_idx,
                    latency_s=round(time.perf_counter() - chunk_start, 4),
                )

            chunk_records = _extract_records_from_result(chunk_res)
            chunk_details = list((chunk_rep or {}).get("details") or [])
            self._merge_batch_records(
                chunk_records,
                chunk_details,
                accumulated=accumulated,
                all_details=all_details,
                seen_keys=seen_keys,
            )

            if pending_chunks and chunk_idx < safety_ceiling and self.inter_batch_delay > 0:
                time.sleep(self.inter_batch_delay)

        if pending_chunks and chunk_idx >= safety_ceiling:
            logger.warning(
                f"Reached safety batch ceiling {safety_ceiling} for doc '{doc_id}' in manifest "
                "batching "
                f"(max_structured_output_batches={self.max_structured_output_batches}, "
                f"total={len(accumulated)} records, remaining_chunks={len(pending_chunks)})."
            )

        if is_source_tracked:
            with self._state_cache_lock:
                self._last_source_tracking[doc_id] = self._build_aggregated_source_tracking(
                    all_details
                )

        return self.output_model(records=accumulated)

    def _extract_records_batched(
        self,
        state: ExtractionState,
        structured_model: Any,
        *,
        batch_size_override: Optional[int] = None,
        is_source_tracked: bool = False,
        stop_on_short_batch: Optional[bool] = None,
    ) -> Any:
        """Extract records iteratively in bounded batches for dense documents."""
        doc_id = state.get("doc_id", "unknown_document")
        current_batch_size = (
            max(1, int(batch_size_override))
            if batch_size_override is not None
            else self.structured_output_batch_size
        )
        if stop_on_short_batch is None:
            # Preventive mode (configured batch size) can stop without an extra empty call.
            # Reactive fallback after truncation keeps probing until empty/converged.
            stop_on_short_batch = batch_size_override is None
        accumulated: list[Any] = []
        seen_keys: set[str] = set()
        prev_batch_sig: Optional[str] = None
        safety_ceiling = max(1, int(self.max_structured_output_batches))
        batch_idx = 0
        all_details: list[dict[str, Any]] = []

        while batch_idx < safety_ceiling:
            batch_idx += 1
            batch_stage = f"structured_output_batch_{batch_idx}"
            update_extraction_log_context(
                doc_id=doc_id,
                node="structured_output_node",
                stage=batch_stage,
                batch_idx=batch_idx,
            )
            last_batch_messages: list[BaseMessage] = []
            retry_feedback: Optional[str] = None
            is_batch_retry = False
            source_repair_done = False

            def _run_batch() -> Any:
                nonlocal last_batch_messages
                if batch_idx == 1:
                    instruction = (
                        "Extract the structured records according to the schema based on the "
                        "document "
                        "and extracted visual objects. "
                        f"If the document contains many records, return up to {current_batch_size} "
                        "complete records in document order (starting from the beginning) so the "
                        "response stays concise and complete. Returning fewer than "
                        f"{current_batch_size} records means no further records remain. "
                        "Do not invent or truncate records."
                    )
                else:
                    cursor_block = self._format_batch_cursor_index(accumulated)
                    instruction = (
                        f"{len(accumulated)} records have ALREADY been extracted from the document "
                        f"(compact key cursor; do NOT repeat them):\n{cursor_block}\n\n"
                        f"Extract the NEXT up to {current_batch_size} remaining unique records "
                        "from "
                        "the document in document order starting after the cursor above. "
                        "If all records in the document have already been extracted, return an "
                        "empty "
                        "`records` list."
                    )
                if retry_feedback:
                    instruction = f"{instruction}{retry_feedback}"
                last_batch_messages = self._build_structured_messages(state, instruction)
                target_model = self._apply_retry_temperature(structured_model, is_batch_retry)
                raw_res = self._call_structured_model(target_model, last_batch_messages)
                clean_res, rep = self._unwrap_source_tracked_result(
                    raw_res,
                    state,
                    is_source_tracked=is_source_tracked,
                    allow_source_repair=not source_repair_done,
                    record_tracking=False,
                )
                return self._validate_or_repair_structured_result(
                    clean_res,
                    state,
                    source_tracking_report=rep,
                ), rep

            def _on_batch_retry(attempt: int, exc: Exception) -> None:
                nonlocal current_batch_size, retry_feedback, is_batch_retry, source_repair_done
                if isinstance(exc, StructuredOutputSanityError) or _is_parse_or_truncation_error(
                    exc
                ):
                    is_batch_retry = True
                if isinstance(exc, StructuredOutputSanityError):
                    if "Source grounding failed" in str(exc):
                        source_repair_done = True
                    retry_feedback = self._format_sanity_retry_feedback(exc)
                if (
                    (_is_parse_or_truncation_error(exc) or _is_truncation_error(exc))
                    and current_batch_size > 5
                ):
                    new_size = max(5, current_batch_size // 2)
                    logger.warning(
                        f"Parse/truncation error on doc '{doc_id}' batch {batch_idx} "
                        f"(attempt {attempt}): reducing batch size {current_batch_size} -> "
                        f"{new_size}"
                    )
                    current_batch_size = new_size

            batch_start = time.perf_counter()
            try:
                batch_res, batch_rep = self._invoke_with_retry(
                    f"structured_output[{doc_id}][batch={batch_idx}]",
                    _run_batch,
                    on_retry=_on_batch_retry,
                )
            except CircuitBreakerError:
                raise
            except Exception as exc:
                if batch_idx > 1 and accumulated:
                    logger.warning(
                        f"Continuation batch {batch_idx} failed for doc '{doc_id}' ({exc}); "
                        f"preserving {len(accumulated)} already-extracted records."
                    )
                    break
                raise

            if self.history_recorder is not None and not self._get_attempt_telemetry().get(
                "callback_invoked"
            ):
                self._record_history_event(
                    status="success",
                    node="structured_output_node",
                    stage=batch_stage,
                    doc_id=doc_id,
                    messages=last_batch_messages,
                    outputs=[batch_res],
                    batch_idx=batch_idx,
                    latency_s=round(time.perf_counter() - batch_start, 4),
                )

            batch_records = _extract_records_from_result(batch_res)
            if not batch_records:
                logger.info(
                    f"Batched extraction for doc '{doc_id}' completed in {batch_idx} batch(es) "
                    f"(empty batch, total={len(accumulated)} records)."
                )
                break

            batch_payload = [
                r.model_dump(mode="json") if isinstance(r, BaseModel) else r
                for r in batch_records
            ]
            batch_sig = json.dumps(
                batch_payload,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                default=str,
            )
            if batch_idx > 1 and prev_batch_sig is not None and batch_sig == prev_batch_sig:
                logger.info(
                    f"Batched extraction for doc '{doc_id}' converged at batch {batch_idx} "
                    f"(consecutive identical batch, total={len(accumulated)})."
                )
                break
            prev_batch_sig = batch_sig

            batch_details = list((batch_rep or {}).get("details") or [])
            new_records = self._merge_batch_records(
                batch_records,
                batch_details,
                accumulated=accumulated,
                all_details=all_details,
                seen_keys=seen_keys,
            )

            if batch_idx > 1 and not new_records:
                logger.info(
                    f"Batched extraction for doc '{doc_id}' converged at batch {batch_idx} "
                    f"(0 new records, total={len(accumulated)})."
                )
                break

            if stop_on_short_batch and len(batch_records) < current_batch_size:
                logger.info(
                    f"Batched extraction for doc '{doc_id}' completed in {batch_idx} batch(es) "
                    f"(short batch {len(batch_records)}/{current_batch_size}, "
                    f"total={len(accumulated)} records)."
                )
                break

            if batch_idx == safety_ceiling:
                logger.warning(
                    f"Reached safety batch ceiling {safety_ceiling} for doc '{doc_id}' "
                    f"(max_structured_output_batches={self.max_structured_output_batches}, "
                    f"total={len(accumulated)} records)."
                )
            elif self.inter_batch_delay > 0:
                time.sleep(self.inter_batch_delay)

        if is_source_tracked:
            with self._state_cache_lock:
                self._last_source_tracking[doc_id] = self._build_aggregated_source_tracking(
                    all_details
                )

        return self.output_model(records=accumulated)

    def _structured_output_node(self, state: ExtractionState) -> dict[str, Any]:
        """Produce final structured output conforming to output_model."""
        update_extraction_log_context(
            doc_id=state["doc_id"],
            node="structured_output_node",
            stage="structured_output",
            batch_idx=None,
        )
        logger.info(f"Producing structured output for doc '{state['doc_id']}'...")
        try:
            target_schema, is_source_tracked = self._get_source_tracked_output_model()
            res: Any = None
            if self.manifest_first_batching and _supports_record_batching(self.output_model):
                res = self._extract_records_manifest_batched(
                    state, target_schema, is_source_tracked=is_source_tracked
                )

            if res is None:
                structured_model = self.llm.with_structured_output(target_schema)

                if self.structured_output_batch_size > 0 and _supports_record_batching(
                    self.output_model
                ):
                    res = self._extract_records_batched(
                        state, structured_model, is_source_tracked=is_source_tracked
                    )
                else:
                    base_instruction = (
                        "Extract the structured records according to the schema based on the "
                        "document "
                        "and extracted visual objects."
                    )
                    retry_feedback: Optional[str] = None
                    last_messages: list[BaseMessage] = []
                    is_single_retry = False
                    source_repair_done = False
                    supports_batching = _supports_record_batching(self.output_model)

                    def _run_single() -> Any:
                        nonlocal last_messages
                        inst = (
                            f"{base_instruction}{retry_feedback}"
                            if retry_feedback
                            else base_instruction
                        )
                        last_messages = self._build_structured_messages(state, inst)
                        target_model = self._apply_retry_temperature(
                            structured_model, is_single_retry
                        )
                        raw_res = self._call_structured_model(target_model, last_messages)
                        clean_res, single_rep = self._unwrap_source_tracked_result(
                            raw_res,
                            state,
                            is_source_tracked=is_source_tracked,
                            allow_source_repair=not source_repair_done,
                            record_tracking=False,
                        )
                        validated_res = self._validate_or_repair_structured_result(
                            clean_res,
                            state,
                            source_tracking_report=single_rep,
                        )
                        return validated_res, single_rep

                    def _on_single_retry(_attempt: int, exc: Exception) -> None:
                        nonlocal retry_feedback, is_single_retry, source_repair_done
                        if isinstance(
                            exc, StructuredOutputSanityError
                        ) or _is_parse_or_truncation_error(exc):
                            is_single_retry = True
                        if isinstance(exc, StructuredOutputSanityError):
                            if "Source grounding failed" in str(exc):
                                source_repair_done = True
                            retry_feedback = self._format_sanity_retry_feedback(exc)

                    call_start = time.perf_counter()
                    single_rep: Optional[dict[str, Any]] = None
                    used_batched_fallback = False
                    try:
                        res, single_rep = self._invoke_with_retry(
                            f"structured_output[{state['doc_id']}]",
                            _run_single,
                            on_retry=_on_single_retry,
                            stop_on_truncation=supports_batching,
                        )
                    except Exception as exc:
                        is_single_trunc = _is_truncation_error(exc) or _is_truncation_finish_reason(
                            self._get_attempt_telemetry().get("last_finish_reason")
                        )
                        if supports_batching and is_single_trunc:
                            logger.warning(
                                "Single-shot structured output truncated for doc '"
                                f"{state['doc_id']}' "
                                f"({exc}); auto-switching to batched extraction (batch_size=20)."
                            )
                            used_batched_fallback = True
                            res = self._extract_records_batched(
                                state,
                                structured_model,
                                batch_size_override=20,
                                is_source_tracked=is_source_tracked,
                            )
                        else:
                            raise
                    if self.history_recorder is not None and not self._get_attempt_telemetry().get(
                        "callback_invoked"
                    ):
                        self._record_history_event(
                            status="success",
                            node="structured_output_node",
                            stage="structured_output",
                            doc_id=state["doc_id"],
                            messages=last_messages,
                            outputs=[res],
                            latency_s=round(time.perf_counter() - call_start, 4),
                        )
                    if (
                        not used_batched_fallback
                        and is_source_tracked
                        and single_rep is not None
                        and res is not None
                    ):
                        tracking_doc_id = state.get("doc_id") or "unknown_document"
                        with self._state_cache_lock:
                            self._last_source_tracking[tracking_doc_id] = single_rep
                    res = self._deduplicate_output(res, doc_id=state["doc_id"])

            return {
                "extracted_data": res,
                "rationale": "",
            }
        except Exception as exc:
            self.clear_last_source_tracking(state.get("doc_id"))
            logger.error(f"Failed to produce structured output: {exc}")
            raise

    def run(
        self,
        document_text: str,
        doc_id: Optional[str] = None,
        system_instruction: str = "",
    ) -> ExtractionState:
        """Run extraction workflow end-to-end."""
        resolved_doc_id = doc_id or ""
        if not resolved_doc_id and document_text:
            m = _DOC_ID_RE.search(document_text)
            if m:
                resolved_doc_id = m.group(1).strip()
        self.clear_last_source_tracking(resolved_doc_id)

        initial_state: ExtractionState = {
            "doc_id": doc_id or "",
            "document_text": document_text,
            "system_instruction": system_instruction,
            "messages": [],
            "tool_iterations": 0,
            "attempted_visuals": [],
            "completed_visuals": [],
            "partial_visuals": [],
            "attempted_hints": {},
            "visual_attempt_counts": {},
            "visual_attempts": 0,
            "tool_results": [],
            "executed_tool_signatures": [],
            "failed_tool_sig_counts": {},
            "non_visual_tools_called_since_doc_change": [],
            "last_turn_had_non_visual": False,
            "last_turn_had_tool_error": False,
            "last_turn_doc_changed": False,
            "domain_reminder_sent": False,
            "domain_reminder_ever_sent": False,
            "extracted_data": None,
            "rationale": None,
        }
        active_cb = (
            self._callback_handler
            if self._callback_handler is not None
            else self._finish_reason_handler
        )
        with extraction_log_context(
            doc_id=resolved_doc_id or None,
            source="extraction_graph",
        ):
            try:
                final_state: ExtractionState = self.app.invoke(
                    initial_state,
                    config={"callbacks": [active_cb]},
                )
                if final_state.get("extracted_data") is None:
                    self.clear_last_source_tracking(resolved_doc_id)
                return final_state
            except Exception as exc:
                self.clear_last_source_tracking(resolved_doc_id)
                if self.history_recorder is not None:
                    ctx = get_extraction_log_context()
                    telemetry = self._get_attempt_telemetry()
                    self._record_history_event(
                        status="error",
                        node="graph",
                        stage="graph_failure",
                        doc_id=ctx.get("doc_id") or resolved_doc_id or None,
                        error=exc,
                        llm_run_id=telemetry.get("last_run_id"),
                    )
                raise
