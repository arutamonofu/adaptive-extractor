"""ExtractionGraph: LangGraph ReAct extraction workflow with tool calling."""

from __future__ import annotations

import functools
import http.client
import inspect
import json
import logging
import math
import operator
import os
import random
import re
import ssl
import tempfile
import threading
import time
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, model_validator

from ae.core.config.settings import Settings
from ae.core.llm.circuit_breaker import CircuitBreakerError
from ae.core.llm.history_logger import (
    ExtractionHistoryCallbackHandler,
    LLMHistoryRecorder,
    extraction_log_context,
    format_error_payload,
    get_extraction_log_context,
    update_extraction_log_context,
)
from ae.core.llm.provider import model_supports_sampling_params
from ae.core.schema.dynamic_models import (
    extract_schema_field_constraints,
    extract_schema_tools,
)
from ae.core.schema.tools import (
    DEFAULT_TOOL_REGISTRY,
    ExtractionToolSpec,
    RegisteredToolProvider,
    normalize_tool_spec,
)
from ae.core.storage.documents import DocumentRepository
from ae.extraction.sanity import (
    SanityCheckConfig,
    StructuredOutputSanityError,
    validate_output_field_validators,
    validate_structured_output_sanity,
)
from ae.ingestion.parsers.gemini.stages.render_markdown import (
    extract_unparsed_visual_ids,
    has_unparsed_visuals,
    replace_manifest_with_enrichment,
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


def _is_parse_or_truncation_error(exc: Exception) -> bool:
    """Return True if exception looks like malformed/truncated structured output."""
    if isinstance(exc, (OutputParserException, ValidationError, json.JSONDecodeError)):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("unterminated", "eof while parsing", "truncat", "jsondecodeerror"))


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
    if not isinstance(reason, str):
        return False
    cleaned = reason.strip().lower()
    if not cleaned:
        return False
    if cleaned in _TRUNCATION_FINISH_REASONS:
        return True
    return cleaned.endswith(".max_tokens") or cleaned.endswith(".length")


def _extract_finish_reason_from_exc(exc: BaseException) -> Optional[str]:
    """Walk an exception chain to extract finish_reason / stop_reason if present."""
    visited: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        for attr in ("finish_reason", "stop_reason"):
            val = getattr(cur, attr, None)
            if isinstance(val, str) and val.strip():
                return val.strip()
        meta = getattr(cur, "response_metadata", None)
        if isinstance(meta, dict):
            for key in ("finish_reason", "stop_reason"):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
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

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: list[str],
        **kwargs: Any,
    ) -> None:
        update_extraction_log_context(last_finish_reason=None)

    def on_chat_model_start(
        self,
        serialized: Dict[str, Any],
        messages: list[list[BaseMessage]],
        **kwargs: Any,
    ) -> None:
        update_extraction_log_context(last_finish_reason=None)

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        finish_reason: Optional[str] = None
        llm_output = getattr(response, "llm_output", None)
        if isinstance(llm_output, dict):
            for key in ("finish_reason", "stop_reason"):
                val = llm_output.get(key)
                if isinstance(val, str) and val.strip():
                    finish_reason = val.strip()
                    break
        if finish_reason is None:
            generations = getattr(response, "generations", None) or []
            for gen_group in generations:
                for gen in gen_group if isinstance(gen_group, (list, tuple)) else [gen_group]:
                    gen_info = getattr(gen, "generation_info", None)
                    if isinstance(gen_info, dict):
                        for key in ("finish_reason", "stop_reason"):
                            val = gen_info.get(key)
                            if isinstance(val, str) and val.strip():
                                finish_reason = val.strip()
                                break
                    if finish_reason is None:
                        msg = getattr(gen, "message", None)
                        resp_meta = (
                            getattr(msg, "response_metadata", None) if msg is not None else None
                        )
                        if isinstance(resp_meta, dict):
                            for key in ("finish_reason", "stop_reason"):
                                val = resp_meta.get(key)
                                if isinstance(val, str) and val.strip():
                                    finish_reason = val.strip()
                                    break
                    if finish_reason is not None:
                        break
                if finish_reason is not None:
                    break
        if finish_reason is not None:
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

_DOC_FILE_LOCKS: dict[Path, threading.Lock] = {}
_DOC_FILE_LOCKS_GUARD = threading.Lock()


def _get_doc_file_lock(path: Path) -> threading.Lock:
    """Return a per-file threading.Lock for coordinating disk reads/writes."""
    resolved = path.resolve()
    with _DOC_FILE_LOCKS_GUARD:
        lock = _DOC_FILE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.Lock()
            _DOC_FILE_LOCKS[resolved] = lock
        return lock


def _atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via a sibling temporary file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_file.write(content)
            tmp_file.flush()
            tmp_path = Path(tmp_file.name)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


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
    if not cleaned or cleaned.lower() == "nan":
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

    unparsed_in_block = {m.group("id").strip() for m in _UNPARSED_ELEMENT_TAG_RE.finditer(ref_block)}
    has_partial_note = f"[Partial parse for {root_id}" in out

    if is_sub:
        if vid in unparsed_in_block:
            return "failed", False
        root_resolved = not unparsed_in_block and not has_partial_note
        return "completed", root_resolved

    if has_partial_note or bool(unparsed_in_block):
        return "partial", False
    return "completed", True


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


class ExtractionState(TypedDict):
    """State for multi-turn extraction agent with tool calling."""

    doc_id: str
    document_text: str
    system_instruction: str
    messages: Annotated[list[BaseMessage], operator.add]
    tool_iterations: int
    attempted_visuals: list[str]
    completed_visuals: NotRequired[list[str]]
    partial_visuals: NotRequired[list[str]]
    attempted_hints: NotRequired[dict[str, list[str]]]
    visual_attempt_counts: NotRequired[dict[str, int]]
    tool_results: NotRequired[Annotated[list[dict[str, Any]], operator.add]]
    executed_tool_signatures: NotRequired[list[str]]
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
    """LangGraph ReAct extraction workflow.

    Workflow:
      START -> prepare_input -> (conditional: agent_node vs structured_output_node)
                                      |
                                      +--> agent_node -> (conditional: tool_node vs structured_output_node)
                                                               |
                                            tool_node <--------+
                                                |
                                                +--> (conditional: agent_node vs structured_output_node)
      structured_output_node -> END
    """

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
        self.ingestion_dir = (
            Path(ingestion_dir) if ingestion_dir else Path("data/interim/ingestion")
        )
        self.document_repo = DocumentRepository(self.ingestion_dir)
        self.max_retries = max(0, int(max_retries))
        self.retry_delay = max(0.0, float(retry_delay))
        self.structured_output_batch_size = max(0, int(structured_output_batch_size))
        self.max_structured_output_batches = max(1, int(max_structured_output_batches))
        self.use_streaming = use_streaming
        self.enable_sanity_checks = bool(enable_sanity_checks)
        self.enable_field_validators = bool(enable_field_validators)
        self.agent_thinking_level = agent_thinking_level
        self.enable_record_dedup = bool(enable_record_dedup)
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
        """Format computed non-visual tool outputs as an authoritative section for structured extraction."""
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
                        norm_cid = ExtractionGraph._normalize_tool_compound_id(item.get("compound_id"))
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
            desc = info.get("description") if include_descriptions else None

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
        schema_summary = self._format_schema_summary(include_descriptions=False)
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

        # Read latest document markdown from disk (resetting from Stage 02 manifest stubs if available
        # so inference/validation starts clean while reusing cached 04_parse_visuals/ for 0 VLM tokens)
        doc_file = self.document_repo._find_document_path(doc_id, self.ingestion_dir)

        if doc_file and doc_file.exists():
            try:
                manifest_md_file = doc_file.parent / "02_manifest_visuals" / "manifest_enriched_text.md"
                with _get_doc_file_lock(doc_file):
                    if manifest_md_file.is_file() and manifest_md_file.stat().st_size > 0:
                        raw_text = manifest_md_file.read_text(encoding="utf-8")
                        existing_doc = doc_file.read_text(encoding="utf-8") if doc_file.exists() else None
                        if existing_doc != raw_text:
                            _atomic_write_text(doc_file, raw_text)
                        logger.debug(
                            f"Reset document '{doc_id}' from clean manifest stubs {manifest_md_file}"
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

        human_prompt = f"Document `{doc_id}`:\n\n{raw_text}"

        return {
            "doc_id": doc_id,
            "document_text": raw_text,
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
                ctx = get_extraction_log_context()
                last_run_id = ctx.get("last_run_id")
                err_run_id = ctx.get("llm_error_recorded_run_id")
                callback_invoked = bool(ctx.get("callback_invoked"))
                if self.history_recorder is not None and (
                    err_run_id is None or err_run_id != last_run_id
                ):
                    is_post_validation = isinstance(exc, StructuredOutputSanityError) or callback_invoked
                    self._record_history_event(
                        status="error",
                        stage="post_validation_error" if is_post_validation else None,
                        error=exc,
                        latency_s=0.0 if is_post_validation else round(time.perf_counter() - call_start, 4),
                        attempt=attempt,
                        llm_run_id=last_run_id,
                    )
                if stop_on_truncation and _is_truncation_error(exc):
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
                        f"{operation_name} failed (attempt {attempt}/{total_attempts}): {exc}. Retrying..."
                    )

        assert last_exc is not None
        raise last_exc

    def _apply_retry_temperature(
        self,
        runnable: Any,
        is_retry: bool,
        base_llm: Optional[Any] = None,
    ) -> Any:
        """Raise temperature to at least 0.7 on retry/repair for real chat models that support it."""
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

    def _deduplicate_output(self, result: Any) -> Any:
        """Apply canonical record deduplication across all structured_output_node modes."""
        if not self.enable_record_dedup or result is None:
            return result
        records = getattr(result, "records", None)
        if not isinstance(records, list) or len(records) <= 1:
            return result

        deduped: list[Any] = []
        seen_keys: set[str] = set()
        for rec in records:
            key = _record_dedup_key(
                rec,
                dedup_key_fields=self.dedup_key_fields,
                unit_pairs=self.unit_pairs,
            )
            if key not in seen_keys:
                seen_keys.add(key)
                deduped.append(rec)

        if len(deduped) == len(records):
            return result

        logger.info(
            f"Canonical post-deduplication removed {len(records) - len(deduped)} "
            f"duplicate record(s) ({len(records)} -> {len(deduped)})"
        )
        if isinstance(result, BaseModel):
            return result.model_copy(update={"records": deduped})
        return self.output_model(records=deduped)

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

        def _call_agent() -> Any:
            target = self._apply_retry_temperature(model_with_tools, is_retry, base_llm=target_agent_llm)
            return target.invoke(state["messages"])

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
        if self.history_recorder is not None and not get_extraction_log_context().get("callback_invoked"):
            self._record_history_event(
                status="success",
                node="agent_node",
                stage="agent_node",
                doc_id=state["doc_id"],
                messages=state["messages"],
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
                return attempt_counts.get(f"{cleaned}::hint::{norm_hint}", 0) < self.max_visual_attempts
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
                v, None, attempted_visuals, completed_visuals, partial_visuals, attempted_hints, attempt_counts
            ):
                eligible.append(v)
                seen.add(v)
        for pv in partial_visuals:
            if pv not in seen and self._is_visual_call_eligible(
                pv, None, attempted_visuals, completed_visuals, partial_visuals, attempted_hints, attempt_counts
            ):
                eligible.append(pv)
                seen.add(pv)
        return eligible

    @staticmethod
    def _tracking_sets_from_state(
        state: ExtractionState,
    ) -> tuple[set[str], set[str], dict[str, set[str]], dict[str, int], set[str]]:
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
                p.name for p in self._active_domain_tools(doc_text) if getattr(p, "auto_remind", True)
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
                raw_ids = [str(v).strip() for v in (tool_args.get("visual_ids", []) or []) if str(v).strip()]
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
                            f"Visuals {raw_ids} have already been fully parsed, attempted with the same hint, "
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
                        res = f"[Skipped already-completed/exhausted visuals: {skipped_ids}]\n\n{res}"
            elif tool_name == "finalize_evidence":
                res = "Evidence gathering finalized."
            elif tool_name in domain_tools_by_name:
                sig = self._tool_call_signature(tool_name, tool_args)
                if sig in executed_sigs_set:
                    res = f"Tool `{tool_name}` with identical arguments was already executed."
                else:
                    tool_failed_completely = False
                    try:
                        res = str(domain_tools_by_name[tool_name].invoke(tool_args))
                        if _tool_output_has_error(res):
                            ran_non_visual_error = True
                        tool_failed_completely = _tool_output_completely_failed(res)
                    except Exception as exc:
                        logger.warning(f"Domain tool '{tool_name}' failed for doc '{doc_id}': {exc}")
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
                updated_doc_text = enriched_content
                self._last_disk_texts[doc_id] = enriched_content
            else:
                updated_doc_text = state["document_text"]
                if tool_messages:
                    updated_doc_text = _merge_tool_visuals_into_document(
                        updated_doc_text, tool_messages
                    )

        # Classify each executed visual outcome after merging so partial/failed visuals remain retryable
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
                policy_txt = self._format_domain_tools_policy(newly_active)
                if policy_txt:
                    newly_active_hint = f"\n\n{policy_txt}"
        elif not ran_non_visual and not executed_batches and not sent_reminder:
            curr_active = [
                p for p in self._active_domain_tools(updated_doc_text) if getattr(p, "auto_remind", True)
            ]
            pending_providers = [p for p in curr_active if p.name not in set(non_visual_called)]
            if pending_providers:
                pending_names = ", ".join(p.name for p in pending_providers)
                policy_txt = self._format_domain_tools_policy(pending_providers)
                status_prefix = (
                    "Visual parsing is complete, but active domain tool(s) "
                    if not eligible_remaining
                    else "Active domain tool(s) "
                )
                newly_active_hint = (
                    f"[ACTION REQUIRED: {status_prefix}"
                    f"({pending_names}) have not been called yet. Call `{pending_names}` before finalizing.]"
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
            if is_domain_reminder_intercept and last_tool_msg.content == "Evidence gathering finalized.":
                combined_content = f"{newly_active_hint}{budget_note}"
            else:
                hint_suffix = f"\n\n{newly_active_hint}" if newly_active_hint else ""
                combined_content = f"{last_tool_msg.content}{hint_suffix}{budget_note}"
            tool_messages[-1] = ToolMessage(
                content=combined_content,
                tool_call_id=last_tool_msg.tool_call_id,
            )
        elif is_domain_reminder_intercept and newly_active_hint:
            tool_messages.append(HumanMessage(content=f"{newly_active_hint}{budget_note}"))

        out_state: dict[str, Any] = {
            "messages": tool_messages,
            "document_text": updated_doc_text,
            "tool_iterations": new_iterations,
            "attempted_visuals": attempted,
            "completed_visuals": completed,
            "partial_visuals": partial,
            "attempted_hints": hints_map,
            "visual_attempt_counts": attempt_counts,
            "visual_attempts": curr_visual_attempts,
            "executed_tool_signatures": executed_sigs,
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

    def _build_structured_messages(
        self,
        state: ExtractionState,
        user_instruction: str,
    ) -> list[BaseMessage]:
        """Build a prefix-cache-aligned prompt from enriched document_text and tool results."""
        doc_text = state.get("document_text", "")
        sys_inst = state.get("system_instruction", "")
        full_sys_inst = self._build_system_prompt(sys_inst, include_tool_policies=True)

        tool_results_section = self._format_tool_results_section(state)
        tool_results_part = f"\n\n{tool_results_section}" if tool_results_section else ""

        if doc_text and doc_text.strip():
            messages: list[BaseMessage] = []
            if full_sys_inst:
                messages.append(SystemMessage(content=full_sys_inst))
            doc_id = state.get("doc_id") or "unknown_document"
            messages.append(
                HumanMessage(
                    content=f"Document `{doc_id}`:\n\n{doc_text}{tool_results_part}"
                )
            )
            messages.append(HumanMessage(content=user_instruction))
            return messages

        # Fallback for unit tests providing only messages without document_text
        structured_messages: list[BaseMessage] = list(state.get("messages", []))
        if structured_messages and isinstance(structured_messages[0], SystemMessage):
            structured_messages[0] = SystemMessage(content=full_sys_inst)
        while (
            structured_messages
            and isinstance(structured_messages[-1], AIMessage)
            and not getattr(structured_messages[-1], "tool_calls", None)
        ):
            structured_messages.pop()
        if tool_results_section:
            structured_messages.append(HumanMessage(content=tool_results_section))
        if not structured_messages or not isinstance(structured_messages[-1], HumanMessage):
            structured_messages.append(HumanMessage(content=user_instruction))
        return structured_messages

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
                if last_parsed is not None:
                    return last_parsed
            except NotImplementedError:
                pass
        return structured_model.invoke(messages)

    def _validate_structured_result(self, result: Any, state: ExtractionState) -> Any:
        """Run domain-independent sanity checks and declarative field validators on parsed output."""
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
            f"\n\n[CORRECTIVE INSTRUCTION: Your previous structured output failed a sanity check ({exc}). "
            "Re-extract carefully from the document, ensuring all field values strictly match the schema "
            "constraints and are grounded in the document text and language without extraneous or repeated "
            "hallucinated tokens.]"
        )

    def _attempt_local_record_repair(
        self,
        state: ExtractionState,
        exc: StructuredOutputSanityError,
        *,
        is_retry: bool = False,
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
            repair_messages = self._build_structured_messages(state, repair_instruction)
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
                idx = getattr(item, "index", None)
                patches_obj = getattr(item, "patches", None)
                if idx not in batch_set or patches_obj is None:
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
                existing = patched_records[idx]
                if isinstance(existing, BaseModel):
                    merged_data = existing.model_dump(mode="python")
                    merged_data.update(patch_updates)
                    try:
                        patched_records[idx] = type(existing).model_validate(merged_data)
                        applied += 1
                    except ValidationError as val_exc:
                        logger.warning(
                            f"Rejected invalid local repair patch for doc "
                            f"'{state.get('doc_id', '')}' record {idx}: {val_exc}"
                        )
                        continue
                elif isinstance(existing, dict):
                    merged_dict = dict(existing)
                    merged_dict.update(patch_updates)
                    patched_records[idx] = merged_dict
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
                        f"Local record repair failed for doc '{state.get('doc_id', '')}': {repair_err}"
                    )
                    break
            raise exc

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

    def _extract_records_batched(
        self,
        state: ExtractionState,
        structured_model: Any,
        *,
        batch_size_override: Optional[int] = None,
    ) -> Any:
        """Extract records iteratively in bounded batches for dense documents."""
        doc_id = state.get("doc_id", "unknown_document")
        current_batch_size = (
            max(1, int(batch_size_override))
            if batch_size_override is not None
            else self.structured_output_batch_size
        )
        accumulated: list[Any] = []
        seen_keys: set[str] = set()
        prev_batch_sig: Optional[str] = None
        safety_ceiling = max(1, int(self.max_structured_output_batches))
        batch_idx = 0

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

            def _run_batch() -> Any:
                nonlocal last_batch_messages
                if batch_idx == 1:
                    instruction = (
                        "Extract the structured records according to the schema based on the document "
                        "and extracted visual objects. "
                        f"If the document contains many records, return up to {current_batch_size} "
                        "complete records in document order (starting from the beginning) so the "
                        "response stays concise and complete. Do not invent or truncate records."
                    )
                else:
                    cursor_block = self._format_batch_cursor_index(accumulated)
                    instruction = (
                        f"{len(accumulated)} records have ALREADY been extracted from the document "
                        f"(compact key cursor; do NOT repeat them):\n{cursor_block}\n\n"
                        f"Extract the NEXT up to {current_batch_size} remaining unique records from "
                        "the document in document order starting after the cursor above. "
                        "If all records in the document have already been extracted, return an empty "
                        "`records` list."
                    )
                if retry_feedback:
                    instruction = f"{instruction}{retry_feedback}"
                last_batch_messages = self._build_structured_messages(state, instruction)
                target_model = self._apply_retry_temperature(structured_model, is_batch_retry)
                raw_res = self._call_structured_model(target_model, last_batch_messages)
                return self._validate_or_repair_structured_result(raw_res, state)

            def _on_batch_retry(attempt: int, exc: Exception) -> None:
                nonlocal current_batch_size, retry_feedback, is_batch_retry
                if isinstance(exc, StructuredOutputSanityError) or _is_parse_or_truncation_error(exc):
                    is_batch_retry = True
                if isinstance(exc, StructuredOutputSanityError):
                    retry_feedback = self._format_sanity_retry_feedback(exc)
                if (
                    (_is_parse_or_truncation_error(exc) or _is_truncation_error(exc))
                    and current_batch_size > 5
                ):
                    new_size = max(5, current_batch_size // 2)
                    logger.warning(
                        f"Parse/truncation error on doc '{doc_id}' batch {batch_idx} "
                        f"(attempt {attempt}): reducing batch size {current_batch_size} -> {new_size}"
                    )
                    current_batch_size = new_size

            batch_start = time.perf_counter()
            try:
                batch_res = self._invoke_with_retry(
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

            if self.history_recorder is not None and not get_extraction_log_context().get("callback_invoked"):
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

            batch_records = list(getattr(batch_res, "records", []) or [])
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

            new_records: list[Any] = []
            for rec in batch_records:
                if self.enable_record_dedup:
                    key = _record_dedup_key(
                        rec,
                        dedup_key_fields=self.dedup_key_fields,
                        unit_pairs=self.unit_pairs,
                    )
                    if key not in seen_keys:
                        seen_keys.add(key)
                        new_records.append(rec)
                else:
                    new_records.append(rec)

            accumulated.extend(new_records)

            if batch_idx > 1 and not new_records:
                logger.info(
                    f"Batched extraction for doc '{doc_id}' converged at batch {batch_idx} "
                    f"(0 new records, total={len(accumulated)})."
                )
                break

            if batch_idx == safety_ceiling:
                logger.warning(
                    f"Reached safety batch ceiling {safety_ceiling} for doc '{doc_id}' "
                    f"(max_structured_output_batches={self.max_structured_output_batches}, "
                    f"total={len(accumulated)} records)."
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
            structured_model = self.llm.with_structured_output(self.output_model)

            if self.structured_output_batch_size > 0 and _supports_record_batching(
                self.output_model
            ):
                res = self._extract_records_batched(state, structured_model)
            else:
                base_instruction = (
                    "Extract the structured records according to the schema based on the document "
                    "and extracted visual objects."
                )
                retry_feedback: Optional[str] = None
                last_messages: list[BaseMessage] = []
                is_single_retry = False
                supports_batching = _supports_record_batching(self.output_model)

                def _run_single() -> Any:
                    nonlocal last_messages
                    inst = f"{base_instruction}{retry_feedback}" if retry_feedback else base_instruction
                    last_messages = self._build_structured_messages(state, inst)
                    target_model = self._apply_retry_temperature(structured_model, is_single_retry)
                    raw_res = self._call_structured_model(target_model, last_messages)
                    return self._validate_or_repair_structured_result(raw_res, state)

                def _on_single_retry(_attempt: int, exc: Exception) -> None:
                    nonlocal retry_feedback, is_single_retry
                    if isinstance(exc, StructuredOutputSanityError) or _is_parse_or_truncation_error(exc):
                        is_single_retry = True
                    if isinstance(exc, StructuredOutputSanityError):
                        retry_feedback = self._format_sanity_retry_feedback(exc)

                call_start = time.perf_counter()
                try:
                    res = self._invoke_with_retry(
                        f"structured_output[{state['doc_id']}]",
                        _run_single,
                        on_retry=_on_single_retry,
                        stop_on_truncation=supports_batching,
                    )
                except Exception as exc:
                    if supports_batching and _is_truncation_error(exc):
                        logger.warning(
                            f"Single-shot structured output truncated for doc '{state['doc_id']}' "
                            f"({exc}); auto-switching to batched extraction (batch_size=20)."
                        )
                        res = self._extract_records_batched(
                            state,
                            structured_model,
                            batch_size_override=20,
                        )
                    else:
                        raise
                if self.history_recorder is not None and not get_extraction_log_context().get("callback_invoked"):
                    self._record_history_event(
                        status="success",
                        node="structured_output_node",
                        stage="structured_output",
                        doc_id=state["doc_id"],
                        messages=last_messages,
                        outputs=[res],
                        latency_s=round(time.perf_counter() - call_start, 4),
                    )
                res = self._deduplicate_output(res)

            return {
                "extracted_data": res,
                "rationale": "",
            }
        except Exception as exc:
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
                return final_state
            except Exception as exc:
                if self.history_recorder is not None:
                    ctx = get_extraction_log_context()
                    self._record_history_event(
                        status="error",
                        node="graph",
                        stage="graph_failure",
                        doc_id=ctx.get("doc_id") or resolved_doc_id or None,
                        error=exc,
                        llm_run_id=ctx.get("last_run_id"),
                    )
                raise
