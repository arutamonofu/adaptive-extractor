"""Gemini API client wrapping the google-genai SDK for Ingestion v2."""

from __future__ import annotations

import base64
import contextlib
import contextvars
import inspect
import io
import json
import logging
import math
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, TypeVar, Union

import httpx
from PIL import Image as PILImage
from pydantic import BaseModel

from ae.core.exceptions import (
    GeminiEmptyResponseError,
    GeminiMaxTokensError,
    GeminiRecitationError,
    GeminiSafetyError,
)
from ae.core.llm.pricing import compute_usage_cost
from ae.ingestion.parsers.gemini.schemas import StageUsage

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_CURRENT_DOC_SCOPE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ae_gemini_doc_scope", default="__global__"
)

INLINE_PDF_MAX_BYTES = 18 * 1024 * 1024  # 18 MB safe inline threshold below 20 MB API limit
INLINE_BATCH_MAX_BYTES = 18 * 1024 * 1024


@dataclass
class BatchRequestSpec:
    """Single request specification for Gemini Batch API execution."""

    key: str
    contents: list[Any]
    stage_name: str
    model: Optional[str] = None
    provider: Optional[str] = None
    system_instruction: Optional[str] = None
    max_output_tokens: Optional[int] = None
    temperature: Optional[float] = None
    media_resolution: Optional[str] = None
    thinking_level: Optional[str] = None
    thinking_budget: Optional[int] = None
    response_schema: Optional[type[BaseModel]] = None
    doc_scope: Optional[str] = None
    uploaded_handles: list[Any] = field(default_factory=list, repr=False, compare=False)


@dataclass
class BatchItemResult:
    """Result of a single item in a Gemini Batch API job."""

    key: str
    text: Optional[str] = None
    parsed: Optional[Any] = None
    error: Optional[str] = None
    error_type: Optional[str] = None

_MEDIA_RESOLUTION_MAP = {
    "high": "MEDIA_RESOLUTION_HIGH",
    "medium": "MEDIA_RESOLUTION_MEDIUM",
    "low": "MEDIA_RESOLUTION_LOW",
    "unspecified": "MEDIA_RESOLUTION_UNSPECIFIED",
}

_SAFETY_CATEGORIES = (
    "HARM_CATEGORY_DANGEROUS_CONTENT",
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
)

_STANDARD_SAFETY_THRESHOLDS = frozenset(
    {
        "OFF",
        "BLOCK_NONE",
        "BLOCK_ONLY_HIGH",
        "BLOCK_MEDIUM_AND_ABOVE",
        "BLOCK_LOW_AND_ABOVE",
    }
)


class _UnsupportedSafetyThreshold(RuntimeError):
    """Internal signal that the API rejected the configured BLOCK_NONE threshold."""

    def __init__(self, original_exc: Exception) -> None:
        super().__init__(str(original_exc))
        self.original_exc = original_exc


class GeminiClient:
    """Wrapper around google-genai SDK with retry logic, rate limiting, and token tracking."""

    def __init__(
        self,
        config: Any,
        api_key: Optional[str] = None,
        *,
        api_key_resolver: Optional[Callable[[], str]] = None,
    ) -> None:
        """Initialize client.

        Args:
            config: GeminiParserConfig or compatible configuration.
            api_key: Gemini API key string (optional when using non-Gemini stage providers).
            api_key_resolver: Optional lazy resolver called only when Gemini SDK is needed.
        """
        from google import genai

        self._config = config
        self._genai = genai
        self._api_key = api_key
        self._api_key_resolver = api_key_resolver
        max_retries = getattr(config, "max_retries", 5)
        self._max_retries: int = max_retries if isinstance(max_retries, int) else 5
        retry_delay = getattr(config, "retry_delay", 2.0)
        self._retry_delay: float = (
            float(retry_delay) if isinstance(retry_delay, (int, float)) else 2.0
        )
        timeout = getattr(config, "timeout", 300)
        self._timeout: int = timeout if isinstance(timeout, int) else 300

        self._sdk_client: Optional[Any] = (
            self._build_sdk_client(api_key) if api_key else None
        )

        max_concurrent = getattr(config, "max_concurrent_requests", 4)
        if not isinstance(max_concurrent, int):
            max_concurrent = 4
        self._semaphore = threading.Semaphore(max_concurrent)

        # Default parameters from config.defaults
        defaults = getattr(config, "defaults", None)
        self._default_model = getattr(defaults, "model", "gemini-3-flash-preview")
        self._default_temperature = getattr(defaults, "temperature", 0.0)
        self._default_max_output_tokens = getattr(defaults, "max_output_tokens", 65536)
        self._default_media_resolution = getattr(defaults, "media_resolution", "high")
        self._default_thinking_level = getattr(defaults, "thinking_level", "low")
        self._default_thinking_budget = getattr(defaults, "thinking_budget", None)

        # Thread-safe usage statistics tracking scoped by doc_id
        self._usage_lock = threading.Lock()
        self._stage_usage_by_scope: dict[str, dict[str, StageUsage]] = {}
        self._counters_by_scope: dict[str, dict[str, int]] = {}

        # Thread-safe per-model cache for a BLOCK_NONE -> BLOCK_ONLY_HIGH safety fallback
        self._safety_lock = threading.Lock()
        self._resolved_safety_thresholds: dict[str, str] = {}

        # Thread-safe lazy initialization of the underlying Gemini SDK client
        self._client_lock = threading.Lock()

    def _build_sdk_client(self, api_key: str) -> Any:
        """Construct the underlying google.genai.Client with configured timeout."""
        genai = self._genai
        client_kwargs: dict[str, Any] = {"api_key": api_key}
        if self._timeout > 0:
            try:
                sig = inspect.signature(genai.Client)
                accepts_http_options = "http_options" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if accepts_http_options:
                    timeout_ms = int(self._timeout * 1000)
                    http_options_cls = getattr(getattr(genai, "types", None), "HttpOptions", None)
                    if http_options_cls is not None:
                        client_kwargs["http_options"] = http_options_cls(timeout=timeout_ms)
                    else:
                        client_kwargs["http_options"] = {"timeout": timeout_ms}
            except (TypeError, ValueError):
                pass

        try:
            return genai.Client(**client_kwargs)
        except TypeError:
            client_kwargs.pop("http_options", None)
            return genai.Client(**client_kwargs)

    @staticmethod
    def _resolve_default_gemini_api_key() -> str:
        """Resolve GEMINI_API_KEY from environment or Settings when Gemini SDK is needed."""
        key = os.environ.get("GEMINI_API_KEY")
        if key:
            return key
        try:
            from ae.core.config.settings import Settings

            settings = Settings.load(load_env_file=True)
            if settings.gemini_api_key:
                return settings.gemini_api_key.get_secret_value()
        except Exception:
            pass
        raise EnvironmentError(
            "GEMINI_API_KEY not found. Set environment variable or configure in .env",
        )

    @property
    def _client(self) -> Any:
        """Lazily initialize google.genai.Client only when a Gemini provider call runs."""
        if self._sdk_client is None:
            with self._client_lock:
                if self._sdk_client is None:
                    resolved_key = self._api_key
                    if not resolved_key and self._api_key_resolver is not None:
                        resolved_key = self._api_key_resolver()
                    if not resolved_key:
                        resolved_key = self._resolve_default_gemini_api_key()
                    self._api_key = resolved_key
                    self._sdk_client = self._build_sdk_client(resolved_key)
        return self._sdk_client

    @_client.setter
    def _client(self, value: Any) -> None:
        self._sdk_client = value

    @property
    def _stage_usage(self) -> dict[str, StageUsage]:
        """Backward-compatible view of stage usage for the active scope."""
        scope = _CURRENT_DOC_SCOPE.get()
        return self._stage_usage_by_scope.setdefault(scope, {})

    @contextlib.contextmanager
    def doc_scope(self, doc_id: Optional[str]) -> Iterator[None]:
        """Bind token and counter tracking to a specific document ID."""
        scope_key = doc_id.strip() if isinstance(doc_id, str) and doc_id.strip() else "__global__"
        token = _CURRENT_DOC_SCOPE.set(scope_key)
        try:
            yield
        finally:
            _CURRENT_DOC_SCOPE.reset(token)

    def reset_stage_usage(self, doc_id: Optional[str] = None) -> None:
        """Clear accumulated usage statistics for a scope."""
        scope = doc_id or _CURRENT_DOC_SCOPE.get()
        with self._usage_lock:
            self._stage_usage_by_scope.pop(scope, None)
            self._counters_by_scope.pop(scope, None)

    def record_event(self, metric_name: str, count: int = 1, doc_id: Optional[str] = None) -> None:
        """Increment a per-document operational counter (e.g., t4_skipped_calls)."""
        scope = doc_id or _CURRENT_DOC_SCOPE.get()
        with self._usage_lock:
            counters = self._counters_by_scope.setdefault(scope, {})
            counters[metric_name] = counters.get(metric_name, 0) + count

    def get_scope_counters(self, doc_id: Optional[str] = None) -> dict[str, int]:
        """Return operational counters for the active or specified document scope."""
        scope = doc_id or _CURRENT_DOC_SCOPE.get()
        with self._usage_lock:
            return dict(self._counters_by_scope.get(scope, {}))

    # ------------------------------------------------------------------
    # Usage metrics
    # ------------------------------------------------------------------

    def record_usage(
        self,
        stage: str,
        prompt_tokens: int = 0,
        candidates_tokens: int = 0,
        total_tokens: int = 0,
        *,
        cached_tokens: int = 0,
        reasoning_tokens: int = 0,
        doc_id: Optional[str] = None,
        model: Optional[str] = None,
        cost_usd: Optional[float] = None,
        reasoning_included_in_output: bool = False,
        cost_multiplier: float = 1.0,
    ) -> None:
        resolved_cost = cost_usd
        if resolved_cost is None and model:
            resolved_cost = compute_usage_cost(
                model,
                {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": candidates_tokens,
                    "cached_tokens": cached_tokens,
                    "reasoning_tokens": reasoning_tokens,
                    "total_tokens": total_tokens,
                },
                reasoning_included_in_output=reasoning_included_in_output,
            )
        scope = doc_id or _CURRENT_DOC_SCOPE.get()
        with self._usage_lock:
            scope_map = self._stage_usage_by_scope.setdefault(scope, {})
            if stage not in scope_map:
                scope_map[stage] = StageUsage()
            usage = scope_map[stage]
            usage.calls += 1
            usage.prompt_tokens += prompt_tokens
            usage.cached_tokens += cached_tokens
            usage.candidates_tokens += candidates_tokens
            usage.reasoning_tokens += reasoning_tokens
            usage.total_tokens += total_tokens
            if resolved_cost is not None:
                scaled_cost = float(resolved_cost) * float(cost_multiplier)
                usage.cost_usd = round(float(usage.cost_usd) + scaled_cost, 8)

    def get_all_stage_usage(self, doc_id: Optional[str] = None) -> dict[str, StageUsage]:
        scope = doc_id or _CURRENT_DOC_SCOPE.get()
        with self._usage_lock:
            scope_map = self._stage_usage_by_scope.get(scope, {})
            return {k: v.model_copy() for k, v in scope_map.items()}

    # ------------------------------------------------------------------
    # Files API & Inline Parts
    # ------------------------------------------------------------------

    def make_pdf_part(self, pdf_source: Union[Path, bytes]) -> Any:
        """Create an inline Gemini Part from PDF bytes or a PDF file path."""
        data = pdf_source.read_bytes() if isinstance(pdf_source, Path) else pdf_source
        return self._genai.types.Part.from_bytes(data=data, mime_type="application/pdf")

    def upload_file(self, file_path: Path) -> Any:
        """Upload a file via the Files API and return the file handle."""
        logger.info(f"Uploading {file_path.name} to Gemini Files API…")
        file_handle = self._client.files.upload(file=str(file_path))
        self.record_event("files_api_uploads")
        logger.info(f"Uploaded: {file_handle.name}")
        return file_handle

    def delete_file(self, file_handle: Any) -> None:
        """Delete an uploaded file handle."""
        if file_handle is None:
            return
        try:
            name = getattr(file_handle, "name", str(file_handle))
            self._client.files.delete(name=name)
            self.record_event("files_api_deletes")
            logger.debug(f"Deleted uploaded file: {name}")
        except Exception as exc:
            logger.warning(f"Failed to delete uploaded file: {exc}")

    # ------------------------------------------------------------------
    # Content normalization
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_contents(contents: list[Any]) -> list[Any]:
        """Convert image Path items to in-memory PIL Images and close file handles."""
        normalized = []
        for item in contents:
            if isinstance(item, Path) and item.suffix.lower() != ".pdf":
                with PILImage.open(item) as img:
                    img.load()
                    copied = img.copy()
                    copied.format = img.format
                normalized.append(copied)
            else:
                normalized.append(item)
        return normalized

    # ------------------------------------------------------------------
    # Config builder
    # ------------------------------------------------------------------

    def _default_safety_threshold(self) -> str:
        raw = (
            getattr(self._config, "safety_block_threshold", None)
            or getattr(self._config, "safety_threshold", None)
            or "BLOCK_NONE"
        )
        name = getattr(raw, "name", raw)
        value = str(name or "BLOCK_NONE").strip().upper()
        if value in _STANDARD_SAFETY_THRESHOLDS:
            return value
        logger.warning(
            "Unknown Gemini safety threshold %r; falling back to 'BLOCK_NONE'",
            raw,
        )
        return "BLOCK_NONE"

    def _safety_threshold_key(self, model_name: Optional[str] = None) -> str:
        return (model_name or self._default_model).strip().lower().removeprefix("models/")

    def _get_safety_threshold(self, model_name: Optional[str] = None) -> str:
        key = self._safety_threshold_key(model_name)
        with self._safety_lock:
            resolved = self._resolved_safety_thresholds.get(key)
        if resolved is not None:
            return resolved
        return self._default_safety_threshold()

    def _remember_safety_threshold_fallback(self, model_name: Optional[str] = None) -> None:
        key = self._safety_threshold_key(model_name)
        should_log = False
        with self._safety_lock:
            if self._resolved_safety_thresholds.get(key) != "BLOCK_ONLY_HIGH":
                self._resolved_safety_thresholds[key] = "BLOCK_ONLY_HIGH"
                should_log = True
        if should_log:
            logger.warning(
                "Gemini API rejected BLOCK_NONE safety threshold for model %s; "
                "using BLOCK_ONLY_HIGH for subsequent requests",
                key,
            )

    def _build_safety_settings(self, threshold: str) -> list[Any]:
        settings: list[Any] = []
        setting_cls = getattr(self._genai.types, "SafetySetting", None)
        for category in _SAFETY_CATEGORIES:
            if setting_cls is not None:
                try:
                    settings.append(setting_cls(category=category, threshold=threshold))
                    continue
                except Exception:
                    pass
            settings.append({"category": category, "threshold": threshold})
        return settings

    def _build_config(
        self,
        *,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        media_resolution: Optional[str] = None,
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        response_schema: Optional[type[T]] = None,
        safety_threshold: Optional[str] = None,
    ) -> Any:
        temp = temperature if temperature is not None else self._default_temperature
        tokens = max_output_tokens or self._default_max_output_tokens
        res_str = media_resolution or self._default_media_resolution
        norm_res = _MEDIA_RESOLUTION_MAP.get(res_str.lower(), res_str)

        raw_threshold = (
            safety_threshold
            if safety_threshold is not None
            else self._get_safety_threshold()
        )
        name = getattr(raw_threshold, "name", raw_threshold)
        threshold = str(name or "BLOCK_NONE").strip().upper()
        if threshold not in _STANDARD_SAFETY_THRESHOLDS:
            logger.warning(
                "Unknown Gemini safety threshold %r; falling back to 'BLOCK_NONE'",
                raw_threshold,
            )
            threshold = "BLOCK_NONE"
        kwargs: dict[str, Any] = {
            "temperature": temp,
            "max_output_tokens": tokens,
            "media_resolution": norm_res,
            "safety_settings": self._build_safety_settings(threshold),
            "automatic_function_calling": self._genai.types.AutomaticFunctionCallingConfig(
                disable=True,
            ),
        }

        if system_instruction is not None:
            kwargs["system_instruction"] = system_instruction

        if thinking_budget is not None:
            t_budget: Optional[int] = thinking_budget
            t_level: Optional[str] = None
        elif thinking_level is not None:
            t_budget = None
            t_level = thinking_level
        else:
            t_budget = self._default_thinking_budget
            t_level = self._default_thinking_level

        if t_budget is not None:
            kwargs["thinking_config"] = self._genai.types.ThinkingConfig(
                thinking_budget=t_budget,
            )
        elif t_level:
            lvl = t_level.lower()
            if lvl == "none":
                kwargs["thinking_config"] = self._genai.types.ThinkingConfig(thinking_budget=0)
            else:
                try:
                    resolved_lvl: Any = self._genai.types.ThinkingLevel(lvl)
                except (AttributeError, ValueError, TypeError):
                    resolved_lvl = lvl
                kwargs["thinking_config"] = self._genai.types.ThinkingConfig(
                    thinking_level=resolved_lvl
                )

        if response_schema is not None:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_schema"] = response_schema

        return self._genai.types.GenerateContentConfig(**kwargs)

    # ------------------------------------------------------------------
    # Generation helpers & Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _enum_name(value: Any) -> Optional[str]:
        if value is None:
            return None
        name = getattr(value, "name", None)
        if isinstance(name, str) and name:
            return name
        if isinstance(value, str) and value:
            return value
        return None

    def _summarize_safety_ratings(
        self,
        *sources: Any,
    ) -> list[dict[str, Any]]:
        summary: list[dict[str, Any]] = []
        for ratings in sources:
            if not isinstance(ratings, (list, tuple)):
                continue
            for rating in ratings:
                if isinstance(rating, dict):
                    category = self._enum_name(rating.get("category"))
                    probability = self._enum_name(rating.get("probability"))
                    blocked = rating.get("blocked")
                    severity = self._enum_name(rating.get("severity"))
                else:
                    category = self._enum_name(getattr(rating, "category", None))
                    probability = self._enum_name(getattr(rating, "probability", None))
                    blocked = getattr(rating, "blocked", None)
                    severity = self._enum_name(getattr(rating, "severity", None))
                item: dict[str, Any] = {}
                if category:
                    item["category"] = category
                if probability:
                    item["probability"] = probability
                if blocked is not None and isinstance(blocked, bool):
                    item["blocked"] = blocked
                if severity:
                    item["severity"] = severity
                if item:
                    summary.append(item)
        return summary

    @staticmethod
    def _format_safety_summary(ratings: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        for item in ratings:
            label = str(item.get("category") or "UNKNOWN")
            if label.startswith("HARM_CATEGORY_"):
                label = label[len("HARM_CATEGORY_") :]
            details: list[str] = []
            for key in ("probability", "severity"):
                if item.get(key):
                    details.append(str(item[key]))
            if item.get("blocked") is True:
                details.append("blocked")
            parts.append(f"{label}={'/'.join(details) if details else 'unspecified'}")
        return ", ".join(parts)

    def _raise_safety_error(
        self,
        *,
        stage_name: str,
        finish_reason: str,
        block_reason: Optional[str],
        ratings: list[dict[str, Any]],
    ) -> None:
        summary_text = self._format_safety_summary(ratings)
        logger.warning(
            "Gemini safety block: stage=%s finish_reason=%s block_reason=%s "
            "safety_ratings=%s",
            stage_name,
            finish_reason,
            block_reason,
            ratings,
            extra={
                "event": "gemini_safety_block",
                "stage_name": stage_name,
                "finish_reason": finish_reason,
                "block_reason": block_reason,
                "safety_ratings": ratings,
            },
        )
        error = GeminiSafetyError(
            stage=stage_name,
            finish_reason=finish_reason,
            block_reason=block_reason,
            safety_ratings=ratings or None,
        )
        if summary_text:
            error.reason = f"{error.reason}; safety_ratings=[{summary_text}]"
            error.args = (f"LLM provider 'gemini' error: {error.reason}",)
        raise error

    def _validate_response(
        self,
        response: Any,
        stage_name: str,
        allow_empty: bool = False,
    ) -> None:
        """Validate Gemini API response for safety blocks, recitation, and missing content."""
        if response is None:
            raise GeminiEmptyResponseError(
                stage=stage_name,
                details=f"Gemini API returned None response in stage '{stage_name}'.",
            )

        # Check prompt-level feedback/blocks
        prompt_feedback = getattr(response, "prompt_feedback", None)
        prompt_ratings = self._summarize_safety_ratings(
            getattr(prompt_feedback, "safety_ratings", None)
            if prompt_feedback is not None
            else None
        )
        if prompt_feedback is not None:
            block_reason = getattr(prompt_feedback, "block_reason", None)
            if block_reason:
                block_reason_str = self._enum_name(block_reason) or str(block_reason)
                self._raise_safety_error(
                    stage_name=stage_name,
                    finish_reason=block_reason_str,
                    block_reason=block_reason_str,
                    ratings=prompt_ratings,
                )

        # Check candidate availability
        candidates = getattr(response, "candidates", None)
        if not candidates:
            raise GeminiEmptyResponseError(
                stage=stage_name,
                details=f"Gemini API returned response without candidates in stage '{stage_name}'.",
            )

        candidate = candidates[0]
        finish_reason_raw = getattr(candidate, "finish_reason", None)
        finish_reason_str = (
            getattr(finish_reason_raw, "name", str(finish_reason_raw))
            if finish_reason_raw is not None
            else "UNKNOWN"
        )
        if "." in finish_reason_str:
            finish_reason_str = finish_reason_str.split(".")[-1]
        finish_reason_str = finish_reason_str.upper()

        if finish_reason_str == "RECITATION":
            raise GeminiRecitationError(stage=stage_name)

        if finish_reason_str in ("SAFETY", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"):
            ratings = prompt_ratings + self._summarize_safety_ratings(
                getattr(candidate, "safety_ratings", None)
            )
            self._raise_safety_error(
                stage_name=stage_name,
                finish_reason=finish_reason_str,
                block_reason=None,
                ratings=ratings,
            )

        parts = getattr(getattr(candidate, "content", None), "parts", None)
        if finish_reason_str == "MAX_TOKENS":
            detail = (
                f"Gemini reached MAX_TOKENS without generating any content in stage '{stage_name}'."
                if not parts
                else f"Gemini generation truncated due to MAX_TOKENS limit in stage '{stage_name}'."
            )
            raise GeminiMaxTokensError(stage=stage_name, details=detail)

        if not parts and not allow_empty:
            raise GeminiEmptyResponseError(
                stage=stage_name,
                details=(
                    f"Gemini returned candidate with empty content parts "
                    f"(finish_reason={finish_reason_str}) in stage '{stage_name}'."
                ),
            )

    @staticmethod
    def _normalize_provider(provider: Optional[str]) -> str:
        raw = str(provider or "gemini").strip().lower()
        if raw in ("api", "openrouter", "openai"):
            return "openrouter"
        return "gemini"

    @staticmethod
    def _extract_first_json(text: str, *, expect_object: bool = False) -> Optional[str]:
        """Extract first valid JSON object or array from model text (handles fences & prose)."""
        if not text:
            return None
        stripped = text.strip()
        fence = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", stripped, re.DOTALL | re.IGNORECASE)
        candidates = [fence.group(1).strip(), stripped] if fence else [stripped]
        decoder = json.JSONDecoder()

        for cand in candidates:
            fallback_array: Optional[str] = None
            idx = 0
            n = len(cand)
            while idx < n:
                ch = cand[idx]
                if ch == "{" or (ch == "[" and not expect_object):
                    try:
                        val, end_idx = decoder.raw_decode(cand, idx)
                        snippet = cand[idx:end_idx]
                        if isinstance(val, dict):
                            return snippet
                        if isinstance(val, list):
                            if any(isinstance(el, dict) for el in val):
                                return snippet
                            if fallback_array is None:
                                fallback_array = snippet
                    except json.JSONDecodeError:
                        pass
                idx += 1
            if fallback_array is not None:
                return fallback_array
        return None

    @staticmethod
    def _build_openrouter_messages(
        norm_contents: list[Any],
        *,
        system_instruction: Optional[str] = None,
        media_resolution: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if system_instruction and system_instruction.strip():
            messages.append({"role": "system", "content": system_instruction})

        img_detail: Optional[str] = None
        if isinstance(media_resolution, str):
            mr = media_resolution.strip().lower()
            if mr in ("low", "high"):
                img_detail = mr
            elif mr == "medium":
                img_detail = "auto"

        user_parts: list[dict[str, Any]] = []
        for item in norm_contents:
            if isinstance(item, str):
                user_parts.append({"type": "text", "text": item})
            elif isinstance(item, PILImage.Image):
                buf = io.BytesIO()
                img_to_save = item.convert("RGB") if item.mode not in ("RGB", "RGBA", "L") else item
                img_to_save.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode("ascii")
                img_url: dict[str, Any] = {"url": f"data:image/png;base64,{b64}"}
                if img_detail:
                    img_url["detail"] = img_detail
                user_parts.append({"type": "image_url", "image_url": img_url})
            elif isinstance(item, Path) and item.suffix.lower() == ".pdf":
                b64 = base64.b64encode(item.read_bytes()).decode("ascii")
                user_parts.append(
                    {
                        "type": "file",
                        "file": {
                            "filename": item.name or "document.pdf",
                            "file_data": f"data:application/pdf;base64,{b64}",
                        },
                    }
                )
            elif getattr(getattr(item, "inline_data", None), "data", None) is not None:
                inline = item.inline_data
                mime_type = str(getattr(inline, "mime_type", "") or "").strip().lower()
                raw_data = inline.data
                if not isinstance(raw_data, (bytes, bytearray)):
                    raise ValueError(
                        "Unsupported inline Part payload type for OpenRouter routing: "
                        f"{type(raw_data).__name__}"
                    )
                b64 = base64.b64encode(bytes(raw_data)).decode("ascii")
                if mime_type.startswith("image/"):
                    img_url = {"url": f"data:{mime_type};base64,{b64}"}
                    if img_detail:
                        img_url["detail"] = img_detail
                    user_parts.append({"type": "image_url", "image_url": img_url})
                elif mime_type == "application/pdf":
                    user_parts.append(
                        {
                            "type": "file",
                            "file": {
                                "filename": "document.pdf",
                                "file_data": f"data:application/pdf;base64,{b64}",
                            },
                        }
                    )
                else:
                    raise ValueError(
                        f"Unsupported inline Part mime_type '{mime_type}' for OpenRouter stage "
                        "routing."
                    )
            elif getattr(item, "uri", None) is not None and getattr(item, "name", None) is not None:
                raise ValueError(
                    "OpenRouter stage routing requires inline PDF bytes rather than Gemini Files "
                    "API handles."
                )
            else:
                raise ValueError(
                    "Unsupported content type for OpenRouter multimodal stage routing: "
                    f"{type(item).__name__}"
                )
        messages.append({"role": "user", "content": user_parts})
        return messages

    def _resolve_openrouter_credentials(self, model_name: str) -> tuple[str, str]:
        """Resolve API key and base URL for OpenRouter/OpenAI-compatible stage routing."""
        from ae.core.config.llm_settings import resolve_env_api_key

        base_url = (
            getattr(self._config, "openrouter_base_url", None)
            or os.getenv("OPENROUTER_BASE_URL")
            or "https://openrouter.ai/api/v1"
        ).rstrip("/")

        api_key = getattr(self._config, "openrouter_api_key", None) or resolve_env_api_key(
            "api", model=model_name, base_url=base_url
        )
        if not api_key:
            try:
                from ae.core.config.settings import Settings

                settings = Settings.load(load_env_file=True)
                base_url = (
                    getattr(self._config, "openrouter_base_url", None)
                    or os.getenv("OPENROUTER_BASE_URL")
                    or base_url
                ).rstrip("/")
                or_key = (
                    settings.openrouter_api_key.get_secret_value()
                    if settings.openrouter_api_key
                    else None
                )
                gem_key = (
                    settings.gemini_api_key.get_secret_value()
                    if settings.gemini_api_key
                    else None
                )
                api_key = resolve_env_api_key(
                    "api",
                    model=model_name,
                    base_url=base_url,
                    fallback_openrouter_key=or_key,
                    fallback_gemini_key=gem_key,
                )
                if not api_key and "api.openai.com" in base_url.lower() and settings.openai_api_key:
                    api_key = settings.openai_api_key.get_secret_value()
                if (
                    not api_key
                    and "api.anthropic.com" in base_url.lower()
                    and settings.anthropic_api_key
                ):
                    api_key = settings.anthropic_api_key.get_secret_value()
            except Exception:
                pass

        if not api_key:
            raise ValueError(
                "OPENROUTER_API_KEY or OPENAI_API_KEY is required when stage provider is "
                "'api'/'openrouter'."
            )
        return api_key, base_url

    def _call_openrouter_chat(
        self,
        *,
        model_name: str,
        norm_contents: list[Any],
        stage_name: str,
        system_instruction: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        media_resolution: Optional[str] = None,
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        response_schema: Optional[type[BaseModel]] = None,
    ) -> str:
        api_key, base_url = self._resolve_openrouter_credentials(model_name)
        url = f"{base_url}/chat/completions"

        messages = self._build_openrouter_messages(
            norm_contents,
            system_instruction=system_instruction,
            media_resolution=media_resolution,
        )
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature if temperature is not None else self._default_temperature,
            "max_tokens": max_output_tokens or self._default_max_output_tokens,
        }
        if thinking_budget is not None:
            payload["reasoning"] = (
                {"enabled": False}
                if thinking_budget == 0
                else {"max_tokens": thinking_budget}
            )
        elif thinking_level is not None:
            lvl = str(thinking_level).strip().lower()
            if lvl == "none":
                payload["reasoning"] = {"enabled": False}
            elif lvl in ("minimal", "low", "medium", "high"):
                payload["reasoning"] = {"effort": lvl}

        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema.__name__,
                    "schema": response_schema.model_json_schema(),
                },
            }

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        last_exc: Optional[Exception] = None
        response_json: Optional[dict[str, Any]] = None
        total_attempts = max(1, self._max_retries)
        for attempt in range(1, total_attempts + 1):
            try:
                with self._semaphore:
                    resp = httpx.post(
                        url,
                        json=payload,
                        headers=headers,
                        timeout=float(self._timeout),
                    )
                    if resp.status_code == 400 and (
                        ("response_format" in payload and response_schema is not None)
                        or "reasoning" in payload
                    ):
                        # Fallback cleanly if an OpenRouter upstream rejects strict json_schema or
                        # reasoning
                        payload_no_fmt = dict(payload)
                        payload_no_fmt.pop("response_format", None)
                        payload_no_fmt.pop("reasoning", None)
                        resp = httpx.post(
                            url,
                            json=payload_no_fmt,
                            headers=headers,
                            timeout=float(self._timeout),
                        )
                if resp.status_code in (408, 429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"OpenRouter HTTP {resp.status_code}: {resp.text[:300]}",
                        request=resp.request,
                        response=resp,
                    )
                if 400 <= resp.status_code < 500:
                    resp.raise_for_status()
                resp.raise_for_status()
                response_json = resp.json()
                break
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code if exc.response is not None else None
                if (
                    status_code is not None
                    and 400 <= status_code < 500
                    and status_code not in (408, 429)
                ):
                    raise
                last_exc = exc
                logger.warning(
                    f"OpenRouter ingestion call failed (attempt {attempt}/{total_attempts}): {exc}"
                )
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    f"OpenRouter ingestion call failed (attempt {attempt}/{total_attempts}): {exc}"
                )
            if attempt < total_attempts:
                base_delay = self._retry_delay * (2 ** (attempt - 1))
                jitter = random.uniform(0.5, 2.0)
                delay = min(60.0, base_delay + jitter)
                time.sleep(delay)

        if response_json is None:
            raise RuntimeError(
                f"OpenRouter ingestion call failed after {total_attempts} attempts: {last_exc}"
            ) from last_exc

        usage = response_json.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
        prompt_details = usage.get("prompt_tokens_details") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        cached_tokens = int(prompt_details.get("cached_tokens") or 0)
        reasoning_tokens = int(comp_details.get("reasoning_tokens") or 0)
        raw_cost = usage.get("cost")
        provider_cost = (
            float(raw_cost)
            if isinstance(raw_cost, (int, float))
            and not isinstance(raw_cost, bool)
            and math.isfinite(float(raw_cost))
            and float(raw_cost) >= 0
            else None
        )
        self.record_usage(
            stage_name,
            prompt_tokens,
            completion_tokens,
            total_tokens,
            cached_tokens=cached_tokens,
            reasoning_tokens=reasoning_tokens,
            model=model_name,
            cost_usd=provider_cost,
            reasoning_included_in_output=True,
        )

        choices = response_json.get("choices") or []
        if not choices:
            raise GeminiEmptyResponseError(
                stage=stage_name,
                details=f"OpenRouter returned empty choices in stage '{stage_name}'.",
            )
        choice0 = choices[0]
        finish_reason = str(choice0.get("finish_reason") or "").strip().lower()
        if finish_reason == "length":
            raise GeminiMaxTokensError(
                stage=stage_name,
                details=(
                    "OpenRouter generation truncated due to finish_reason='length' in stage '"
                    f"{stage_name}'."
                ),
            )
        if finish_reason in ("content_filter", "safety"):
            raise GeminiSafetyError(
                stage=stage_name,
                finish_reason=finish_reason,
            )

        msg = choice0.get("message") or {}
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text") or "") for part in content if isinstance(part, dict)
            )
        return str(content or "")

    @staticmethod
    def _extract_http_status_code(exc: Exception) -> Optional[int]:
        """Extract a valid HTTP status code from an exception's attributes."""
        response = getattr(exc, "response", None)
        candidates = (
            getattr(exc, "code", None),
            getattr(exc, "status_code", None),
            getattr(response, "status_code", None),
        )
        for value in candidates:
            if (
                isinstance(value, int)
                and not isinstance(value, bool)
                and 100 <= value <= 599
            ):
                return value
        return None

    @staticmethod
    def _is_unsupported_safety_threshold_error(exc: Exception) -> bool:
        text = str(exc).lower()
        validation_hint = any(
            token in text
            for token in (
                "400",
                "invalid_argument",
                "unsupported",
                "not supported",
                "rejected",
            )
        )
        safety_hint = any(
            token in text
            for token in ("block_none", "safety_settings", "safety threshold")
        )
        return validation_hint and safety_hint

    def _call_gemini_with_safety_fallback(
        self,
        model_name: str,
        norm_contents: list[Any],
        config_kwargs: dict[str, Any],
    ) -> Any:
        threshold = self._get_safety_threshold(model_name)

        def _invoke(safety_threshold: str) -> Any:
            config = self._build_config(
                safety_threshold=safety_threshold, **config_kwargs
            )
            return self._call_with_retry(
                model_name,
                norm_contents,
                config,
                safety_threshold=safety_threshold,
            )

        try:
            return _invoke(threshold)
        except Exception as exc:
            if isinstance(exc, _UnsupportedSafetyThreshold):
                if threshold != "BLOCK_NONE":
                    raise exc.original_exc from exc.__cause__
            elif threshold != "BLOCK_NONE" or not self._is_unsupported_safety_threshold_error(
                exc
            ):
                raise

            try:
                response = _invoke("BLOCK_ONLY_HIGH")
            except _UnsupportedSafetyThreshold as fallback_exc:
                raise fallback_exc.original_exc from fallback_exc.__cause__

            self._remember_safety_threshold_fallback(model_name)
            return response

    def _call_with_safety_retry(
        self,
        call: Callable[[], Any],
        *,
        stage_name: str,
        safety_attempts: int = 2,
    ) -> Any:
        for attempt in range(1, safety_attempts + 1):
            try:
                return call()
            except GeminiSafetyError as exc:
                if attempt >= safety_attempts:
                    raise
                delay = min(2.0, random.uniform(0.1, 0.4) * attempt)
                logger.info(
                    "Retrying stage '%s' after safety block in %.2fs "
                    "(attempt %d/%d, finish_reason=%s, block_reason=%s)",
                    stage_name,
                    delay,
                    attempt + 1,
                    safety_attempts,
                    getattr(exc, "finish_reason", None),
                    getattr(exc, "block_reason", None),
                )
                time.sleep(delay)
        raise AssertionError("unreachable")

    def _call_and_validate_gemini(
        self,
        model_name: str,
        norm_contents: list[Any],
        config_kwargs: dict[str, Any],
        *,
        stage_name: str,
        allow_empty: bool = False,
    ) -> Any:
        def _call() -> Any:
            response = self._call_gemini_with_safety_fallback(
                model_name, norm_contents, config_kwargs
            )
            self._record_response_usage(stage_name, response, model=model_name)
            self._validate_response(
                response, stage_name=stage_name, allow_empty=allow_empty
            )
            return response

        return self._call_with_safety_retry(_call, stage_name=stage_name)

    def generate_text(
        self,
        contents: list[Any],
        *,
        stage_name: str = "text",
        model: Optional[str] = None,
        provider: Optional[str] = None,
        system_instruction: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        media_resolution: Optional[str] = None,
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        allow_empty: bool = False,
    ) -> str:
        """Generate plain-text response with retry logic and rate limiting."""
        model_name = model or self._default_model
        norm_contents = self._normalize_contents(contents)
        if self._normalize_provider(provider) == "openrouter":
            text = self._call_with_safety_retry(
                lambda: self._call_openrouter_chat(
                    model_name=model_name,
                    norm_contents=norm_contents,
                    stage_name=stage_name,
                    system_instruction=system_instruction,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                    media_resolution=media_resolution,
                    thinking_level=thinking_level,
                    thinking_budget=thinking_budget,
                ),
                stage_name=stage_name,
            )
            if not allow_empty and not text.strip():
                raise GeminiEmptyResponseError(
                    stage=stage_name,
                    details=f"OpenRouter returned empty text in stage '{stage_name}'.",
                )
            return text
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "media_resolution": media_resolution,
            "thinking_level": thinking_level,
            "thinking_budget": thinking_budget,
        }
        response = self._call_and_validate_gemini(
            model_name,
            norm_contents,
            config_kwargs,
            stage_name=stage_name,
            allow_empty=allow_empty,
        )

        text = response.text
        if text is None or (not allow_empty and not text.strip()):
            raise GeminiEmptyResponseError(
                stage=stage_name,
                details=f"Gemini returned empty or whitespace-only text in stage '{stage_name}'.",
            )
        return text

    def generate_structured(
        self,
        contents: list[Any],
        response_schema: type[T],
        *,
        stage_name: str = "structured",
        model: Optional[str] = None,
        provider: Optional[str] = None,
        system_instruction: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        media_resolution: Optional[str] = None,
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
    ) -> T:
        """Generate structured Pydantic response with retry logic."""
        model_name = model or self._default_model
        norm_contents = self._normalize_contents(contents)
        if self._normalize_provider(provider) == "openrouter":
            raw_text = self._call_with_safety_retry(
                lambda: self._call_openrouter_chat(
                    model_name=model_name,
                    norm_contents=norm_contents,
                    stage_name=stage_name,
                    system_instruction=system_instruction,
                    max_output_tokens=max_output_tokens,
                    temperature=temperature,
                    media_resolution=media_resolution,
                    thinking_level=thinking_level,
                    thinking_budget=thinking_budget,
                    response_schema=response_schema,
                ),
                stage_name=stage_name,
            )
            if not raw_text.strip():
                raise GeminiEmptyResponseError(
                    stage=stage_name,
                    details=(
                        f"OpenRouter returned empty text for schema {response_schema.__name__} "
                        f"in stage '{stage_name}'."
                    ),
                )
            json_text = self._extract_first_json(raw_text, expect_object=True) or raw_text
            return response_schema.model_validate_json(json_text)
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "media_resolution": media_resolution,
            "thinking_level": thinking_level,
            "thinking_budget": thinking_budget,
            "response_schema": response_schema,
        }
        response = self._call_and_validate_gemini(
            model_name,
            norm_contents,
            config_kwargs,
            stage_name=stage_name,
        )

        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            return parsed  # type: ignore[return-value]

        # Fallback parsing if .parsed is not populated
        text = response.text
        if not text or not text.strip():
            raise GeminiEmptyResponseError(
                stage=stage_name,
                details=(
                    f"Gemini returned empty text for schema {response_schema.__name__} "
                    f"in stage '{stage_name}'."
                ),
            )
        return response_schema.model_validate_json(text)

    # ------------------------------------------------------------------
    # Retry loop & Token tracking
    # ------------------------------------------------------------------

    def _call_with_retry(
        self,
        model: str,
        contents: list,
        config: Any,
        *,
        safety_threshold: Optional[str] = None,
    ) -> Any:
        sdk_client = self._client
        last_exc: Exception | None = None
        total_attempts = max(1, self._max_retries)
        for attempt in range(1, total_attempts + 1):
            try:
                with self._semaphore:
                    return sdk_client.models.generate_content(
                        model=model,
                        contents=contents,
                        config=config,
                    )
            except Exception as exc:
                if self._is_unsupported_safety_threshold_error(exc):
                    if safety_threshold == "BLOCK_NONE":
                        raise _UnsupportedSafetyThreshold(exc) from exc
                    raise
                status_code = self._extract_http_status_code(exc)
                if (
                    status_code is not None
                    and 400 <= status_code < 500
                    and status_code not in (408, 429, 499)
                ):
                    raise
                last_exc = exc
                logger.warning(
                    f"Gemini API call failed (attempt {attempt}/{total_attempts}): {exc}",
                )
                if attempt < total_attempts:
                    base_delay = self._retry_delay * (2 ** (attempt - 1))
                    jitter = random.uniform(0.5, 2.0)
                    delay = min(60.0, base_delay + jitter)
                    exc_str = str(exc)
                    if any(
                        c in exc_str for c in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED")
                    ):
                        delay = max(delay, min(60.0, 4.0 * attempt + jitter))
                    logger.info(f"Retrying Gemini API call in {delay:.1f}s...")
                    time.sleep(delay)

        raise RuntimeError(
            f"Gemini API call failed after {total_attempts} attempts: {last_exc}",
        ) from last_exc

    def _record_response_usage(
        self,
        stage: str,
        response: Any,
        *,
        doc_id: Optional[str] = None,
        model: Optional[str] = None,
        cost_multiplier: float = 1.0,
    ) -> None:
        usage = getattr(response, "usage_metadata", None)
        eff_model = model or self._default_model
        if usage is not None:
            prompt_tokens = getattr(usage, "prompt_token_count", 0) or 0
            cached_tokens = getattr(usage, "cached_content_token_count", 0) or 0
            candidates_tokens = getattr(usage, "candidates_token_count", 0) or 0
            reasoning_tokens = getattr(usage, "thoughts_token_count", 0) or 0
            total_tokens = getattr(usage, "total_token_count", 0) or (
                prompt_tokens + candidates_tokens + reasoning_tokens
            )
            self.record_usage(
                stage,
                prompt_tokens,
                candidates_tokens,
                total_tokens,
                cached_tokens=cached_tokens,
                reasoning_tokens=reasoning_tokens,
                doc_id=doc_id,
                model=eff_model,
                reasoning_included_in_output=False,
                cost_multiplier=cost_multiplier,
            )
        else:
            self.record_usage(
                stage,
                0,
                0,
                0,
                doc_id=doc_id,
                model=eff_model,
                cost_multiplier=cost_multiplier,
            )

    # ------------------------------------------------------------------
    # Gemini Batch API support
    # ------------------------------------------------------------------

    def _to_batch_part(self, item: Any) -> Any:
        """Normalize a content item into a Gemini types.Part or string for Batch API."""
        types = self._genai.types
        if isinstance(item, Path):
            suffix = item.suffix.lower()
            mime = "image/png" if suffix == ".png" else "image/jpeg"
            if suffix == ".pdf":
                mime = "application/pdf"
            return types.Part.from_bytes(data=item.read_bytes(), mime_type=mime)
        return item

    def run_batch_requests(
        self,
        specs: list[BatchRequestSpec],
        *,
        display_name: str = "ae-ingest-batch",
        poll_interval: float = 5.0,
        timeout_s: float = 1800.0,
    ) -> dict[str, BatchItemResult]:
        """Execute heterogeneous requests via Gemini Batch API (50% discount tier).

        Routes non-Gemini specs (e.g. OpenRouter ``provider="api"``) to sync execution,
        groups Gemini specs by ``model``, and chunks each model group below
        ``INLINE_BATCH_MAX_BYTES``.
        """
        results: dict[str, BatchItemResult] = {}
        if not specs:
            return results

        openrouter_specs: list[BatchRequestSpec] = []
        gemini_specs: list[BatchRequestSpec] = []
        for spec in specs:
            if self._normalize_provider(getattr(spec, "provider", None)) == "openrouter":
                openrouter_specs.append(spec)
            else:
                gemini_specs.append(spec)

        for spec in openrouter_specs:
            scope_cm = (
                self.doc_scope(spec.doc_scope)
                if spec.doc_scope
                else contextlib.nullcontext()
            )
            with scope_cm:
                try:
                    if spec.response_schema is not None:
                        parsed = self.generate_structured(
                            spec.contents,
                            spec.response_schema,
                            stage_name=spec.stage_name,
                            model=spec.model,
                            provider=spec.provider,
                            system_instruction=spec.system_instruction,
                            max_output_tokens=spec.max_output_tokens,
                            temperature=spec.temperature,
                            media_resolution=spec.media_resolution,
                            thinking_level=spec.thinking_level,
                            thinking_budget=spec.thinking_budget,
                        )
                        results[spec.key] = BatchItemResult(
                            key=spec.key,
                            text=parsed.model_dump_json(),
                            parsed=parsed,
                        )
                    else:
                        text = self.generate_text(
                            spec.contents,
                            stage_name=spec.stage_name,
                            model=spec.model,
                            provider=spec.provider,
                            system_instruction=spec.system_instruction,
                            max_output_tokens=spec.max_output_tokens,
                            temperature=spec.temperature,
                            media_resolution=spec.media_resolution,
                            thinking_level=spec.thinking_level,
                            thinking_budget=spec.thinking_budget,
                        )
                        results[spec.key] = BatchItemResult(key=spec.key, text=text)
                except Exception as exc:
                    results[spec.key] = BatchItemResult(
                        key=spec.key,
                        error=str(exc),
                        error_type=type(exc).__name__,
                    )

        if not gemini_specs:
            return results

        types = self._genai.types

        # Group specs by model, then partition each group into payload-bounded inline chunks
        specs_by_model: dict[str, list[BatchRequestSpec]] = {}
        for spec in gemini_specs:
            eff_model = spec.model or self._default_model
            specs_by_model.setdefault(eff_model, []).append(spec)

        chunks: list[list[BatchRequestSpec]] = []
        for model_specs in specs_by_model.values():
            current_chunk: list[BatchRequestSpec] = []
            current_bytes = 0
            for spec in model_specs:
                est_bytes = 0
                for item in spec.contents:
                    if isinstance(item, Path) and item.exists():
                        est_bytes += item.stat().st_size
                    elif isinstance(item, str):
                        est_bytes += len(item.encode("utf-8"))
                    elif hasattr(item, "inline_data") and getattr(item.inline_data, "data", None):
                        est_bytes += len(item.inline_data.data)
                    else:
                        est_bytes += 4096
                # Base64 expansion (~1.34x) + JSON overhead
                est_wire = int(est_bytes * 1.4) + 2048
                if current_chunk and current_bytes + est_wire > INLINE_BATCH_MAX_BYTES:
                    chunks.append(current_chunk)
                    current_chunk = []
                    current_bytes = 0
                current_chunk.append(spec)
                current_bytes += est_wire
            if current_chunk:
                chunks.append(current_chunk)

        terminal_states = {
            "JOB_STATE_SUCCEEDED",
            "JOB_STATE_FAILED",
            "JOB_STATE_CANCELLED",
            "JOB_STATE_EXPIRED",
            "JOB_STATE_PARTIALLY_SUCCEEDED",
        }

        for chunk_idx, chunk_specs in enumerate(chunks, 1):
            model_name = chunk_specs[0].model or self._default_model
            threshold = self._get_safety_threshold(model_name)

            def _build_chunk_requests(safety_threshold: str) -> list[Any]:
                requests = []
                for spec in chunk_specs:
                    norm_contents = [self._to_batch_part(c) for c in spec.contents]
                    cfg = self._build_config(
                        system_instruction=spec.system_instruction,
                        temperature=spec.temperature,
                        max_output_tokens=spec.max_output_tokens,
                        media_resolution=spec.media_resolution,
                        thinking_level=spec.thinking_level,
                        thinking_budget=spec.thinking_budget,
                        response_schema=spec.response_schema,
                        safety_threshold=safety_threshold,
                    )
                    requests.append(
                        types.InlinedRequest(
                            model=spec.model or model_name,
                            contents=norm_contents,
                            metadata={"key": spec.key},
                            config=cfg,
                        )
                    )
                return requests

            inlined_requests = _build_chunk_requests(threshold)
            logger.info(
                f"Submitting Gemini Batch job '{display_name}' chunk {chunk_idx}/{len(chunks)} "
                f"({len(chunk_specs)} requests, model={model_name})..."
            )
            try:
                job = self._client.batches.create(
                    model=model_name,
                    src=inlined_requests,
                    config=types.CreateBatchJobConfig(
                        display_name=f"{display_name}-{chunk_idx}"
                    ),
                )
            except Exception as exc:
                if threshold != "BLOCK_NONE" or not self._is_unsupported_safety_threshold_error(
                    exc
                ):
                    raise

                fallback_requests = _build_chunk_requests("BLOCK_ONLY_HIGH")
                try:
                    job = self._client.batches.create(
                        model=model_name,
                        src=fallback_requests,
                        config=types.CreateBatchJobConfig(
                            display_name=f"{display_name}-{chunk_idx}"
                        ),
                    )
                except _UnsupportedSafetyThreshold as fallback_exc:
                    raise fallback_exc.original_exc from fallback_exc.__cause__
                self._remember_safety_threshold_fallback(model_name)

            deadline = time.monotonic() + timeout_s
            while True:
                state_str = str(getattr(job, "state", ""))
                if "." in state_str:
                    state_str = state_str.split(".")[-1]
                state_str = state_str.upper()
                if state_str in terminal_states:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Batch job {getattr(job, 'name', display_name)} timed out after "
                        f"{timeout_s}s"
                    )
                time.sleep(poll_interval)
                job = self._client.batches.get(name=job.name)

            dest = getattr(job, "dest", None)
            inlined_responses = getattr(dest, "inlined_responses", None) or []

            dest_file_name = getattr(dest, "file_name", None)
            # Also support JSONL file destination if SDK returns file_name instead of
            # inlined_responses
            if not inlined_responses and dest_file_name:
                raw_bytes = self._client.files.download(file=dest_file_name)
                parsed_rows = [
                    json.loads(line)
                    for line in raw_bytes.decode("utf-8").splitlines()
                    if line.strip()
                ]
                rows_by_key: dict[str, dict[str, Any]] = {}
                for row in parsed_rows:
                    row_key = row.get("key")
                    if not row_key and isinstance(row.get("metadata"), dict):
                        row_key = row["metadata"].get("key")
                    if row_key is not None:
                        rows_by_key[str(row_key)] = row

                for idx, spec in enumerate(chunk_specs):
                    if rows_by_key:
                        row = rows_by_key.get(spec.key)
                        if row is None:
                            results[spec.key] = BatchItemResult(
                                key=spec.key,
                                error=f"Missing batch output for key '{spec.key}'",
                            )
                            continue
                    else:
                        if idx >= len(parsed_rows):
                            results[spec.key] = BatchItemResult(
                                key=spec.key, error="Missing batch output line"
                            )
                            continue
                        row = parsed_rows[idx]

                    resp_dict = row.get("response")
                    if not resp_dict:
                        results[spec.key] = BatchItemResult(
                            key=spec.key, error=str(row.get("error") or "Empty batch response")
                        )
                        continue
                    resp_obj = types.GenerateContentResponse.model_validate(resp_dict)
                    self._record_response_usage(
                        spec.stage_name,
                        resp_obj,
                        doc_id=spec.doc_scope,
                        model=spec.model or model_name,
                        cost_multiplier=0.5,
                    )
                    try:
                        self._validate_response(resp_obj, stage_name=spec.stage_name)
                        text = resp_obj.text or ""
                        parsed_obj: Optional[BaseModel] = (
                            spec.response_schema.model_validate_json(text)
                            if spec.response_schema is not None and text.strip()
                            else None
                        )
                        if spec.response_schema is not None and parsed_obj is None:
                            raise GeminiEmptyResponseError(
                                stage=spec.stage_name,
                                details=(
                                    f"Batch item '{spec.key}' returned empty text for schema "
                                    f"{spec.response_schema.__name__}."
                                ),
                            )
                        results[spec.key] = BatchItemResult(
                            key=spec.key, text=text, parsed=parsed_obj
                        )
                    except Exception as exc:
                        results[spec.key] = BatchItemResult(
                            key=spec.key,
                            error=str(exc),
                            error_type=type(exc).__name__,
                        )
                continue

            for idx, spec in enumerate(chunk_specs):
                if idx >= len(inlined_responses):
                    results[spec.key] = BatchItemResult(
                        key=spec.key, error=f"Missing inlined batch response (state={state_str})"
                    )
                    continue
                ir = inlined_responses[idx]
                if getattr(ir, "error", None):
                    results[spec.key] = BatchItemResult(key=spec.key, error=str(ir.error))
                    continue
                resp = getattr(ir, "response", None)
                self._record_response_usage(
                    spec.stage_name,
                    resp,
                    doc_id=spec.doc_scope,
                    model=spec.model or model_name,
                    cost_multiplier=0.5,
                )
                try:
                    self._validate_response(resp, stage_name=spec.stage_name)
                    text = getattr(resp, "text", None) or ""
                    parsed_item: Optional[BaseModel] = getattr(resp, "parsed", None)
                    if parsed_item is None and spec.response_schema is not None and text.strip():
                        parsed_item = spec.response_schema.model_validate_json(text)
                    if spec.response_schema is not None and parsed_item is None:
                        raise GeminiEmptyResponseError(
                            stage=spec.stage_name,
                            details=(
                                f"Batch item '{spec.key}' returned empty text for schema "
                                f"{spec.response_schema.__name__}."
                            ),
                        )
                    results[spec.key] = BatchItemResult(key=spec.key, text=text, parsed=parsed_item)
                except Exception as exc:
                    results[spec.key] = BatchItemResult(
                        key=spec.key,
                        error=str(exc),
                        error_type=type(exc).__name__,
                    )

        return results
