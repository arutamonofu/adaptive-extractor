"""Shared 100% offline test infrastructure for E2E tests (Tiers 1–4).

Provides deterministic, zero-network stubs and workspace builders:
1. R8 Protected Backup Guard (`PROTECTED_AGENT_PATH`, `PROTECTED_AGENT_SHA256`,
   `assert_protected_agent_untouched`).
2. `FakeChatModel(BaseChatModel)` with `bind_tools`, `with_structured_output`
   (`include_raw=True`, `.invoke()`, `.stream()`, `.bind(temperature=...)`),
   truncation simulation (`MAX_TOKENS` / `FINISH_REASON_LENGTH` / `length`),
   and detailed `.calls` telemetry.
3. `make_fake_gemini_client` wrapping real `GeminiClient` + `google.genai.Client`
   monkeypatch while preserving `doc_scope`, `StageUsage`, and `Silent-Error Guard`.
4. `make_dspy_predict_router`, `make_fake_lm`, `StubJudgeLLM`, `make_fake_re_client`.
5. `install_fake_py2opsin` stubbing `sys.modules["py2opsin"]`, `shutil.which`,
   and OPSIN caches cleanly.
6. Synthetic PDF (`build_synthetic_pdf`), isolated modular config dir
   (`build_isolated_config_dir`), wide schema (`make_wide_schema_fields`), and
   dataset workspace (`build_synthetic_dataset`) builders.
"""

import contextvars
import hashlib
import tempfile
import json
import re
import shutil
import sys
import threading
import time
import types
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

import dspy
import pandas as pd
import pymupdf as fitz
import pytest
import yaml
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable
from langchain_core.runnables.config import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field

from ae.ingestion.parsers.gemini.client import GeminiClient

# ============================================================================
# 1. R8 Protected Backup Guard
# ============================================================================

REPO_ROOT = Path(__file__).resolve().parents[3]
# R8 guard operates on a self-contained synthetic agent file (no dependency on local data/).
_PROTECTED_AGENT_CONTENT = b'{"agent": "protected-synthetic-backup", "version": 1}\n'
PROTECTED_AGENT_REL_PATH = Path("data/processed/_protected/agents/agent_protected.json")
_PROTECTED_AGENT_TMP_ROOT = Path(tempfile.mkdtemp(prefix="ae_r8_protected_"))
PROTECTED_AGENT_PATH = _PROTECTED_AGENT_TMP_ROOT / PROTECTED_AGENT_REL_PATH
PROTECTED_AGENT_PATH.parent.mkdir(parents=True, exist_ok=True)
PROTECTED_AGENT_PATH.write_bytes(_PROTECTED_AGENT_CONTENT)
PROTECTED_AGENT_SHA256 = hashlib.sha256(_PROTECTED_AGENT_CONTENT).hexdigest()


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file using buffered reads."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_protected_agent_untouched(
    agent_path: Path = PROTECTED_AGENT_PATH,
    expected_sha256: str = PROTECTED_AGENT_SHA256,
) -> Optional[str]:
    """Assert protected backup SHA-256 matches if present; return digest or None."""
    if not agent_path.exists():
        return None
    actual = compute_file_sha256(agent_path)
    assert actual == expected_sha256, (
        f"Protected agent backup modified: {agent_path} "
        f"(expected {expected_sha256}, got {actual})"
    )
    return actual


@pytest.fixture
def assert_protected_agent_untouched() -> Iterator[Path]:
    """Opt-in fixture verifying R8 protected agent backup before & after a test."""
    if not PROTECTED_AGENT_PATH.exists():
        pytest.skip(f"Protected agent backup not present: {PROTECTED_AGENT_PATH}")
    verify_protected_agent_untouched()
    yield PROTECTED_AGENT_PATH
    verify_protected_agent_untouched()


@pytest.fixture(autouse=True, scope="module")
def _autouse_protected_agent_guard() -> Iterator[None]:
    """Module-scoped R8 safety guard verifying protected backup if present."""
    verify_protected_agent_untouched()
    yield
    verify_protected_agent_untouched()


# ============================================================================
# 2. Offline FakeChatModel(BaseChatModel)
# ============================================================================

_TRUNCATION_FINISH_REASONS = frozenset({"MAX_TOKENS", "FINISH_REASON_LENGTH", "LENGTH"})


def _normalize_lc_messages(input_val: Any) -> List[BaseMessage]:
    """Normalize LangChain runnable input (messages, dicts, or PromptValue) to BaseMessage list."""
    if isinstance(input_val, PromptValue):
        return list(input_val.to_messages())
    if isinstance(input_val, BaseMessage):
        return [input_val]
    if isinstance(input_val, Sequence) and not isinstance(input_val, (str, bytes)):
        out: List[BaseMessage] = []
        for item in input_val:
            if isinstance(item, BaseMessage):
                out.append(item)
            elif isinstance(item, Mapping):
                role = str(item.get("role", "user")).lower()
                content = item.get("content", "")
                if role == "system":
                    out.append(SystemMessage(content=content))
                elif role in ("assistant", "ai"):
                    out.append(AIMessage(content=content))
                else:
                    out.append(HumanMessage(content=content))
            else:
                out.append(HumanMessage(content=str(item)))
        return out
    return [HumanMessage(content=str(input_val))]


def _extract_system_prefix(messages: Sequence[BaseMessage]) -> str:
    """Return text of the leading SystemMessage, or empty string if absent."""
    for msg in messages:
        if isinstance(msg, SystemMessage):
            if isinstance(msg.content, str):
                return msg.content
            return json.dumps(msg.content, ensure_ascii=False)
    return ""


def _coerce_scripted_message(item: Any) -> Tuple[AIMessage, Optional[Any]]:
    """Convert a scripted response item into (AIMessage, optional_pre_parsed_model)."""
    if isinstance(item, AIMessage):
        meta = dict(item.response_metadata or {})
        meta.setdefault("finish_reason", "STOP")
        msg = item.model_copy(update={"response_metadata": meta})
        return msg, None

    if isinstance(item, BaseModel):
        raw_text = item.model_dump_json()
        return (
            AIMessage(
                content=raw_text,
                response_metadata={"finish_reason": "STOP"},
            ),
            item,
        )

    if isinstance(item, dict):
        is_envelope = any(
            k in item for k in ("finish_reason", "response_metadata", "usage_metadata")
        ) and any(k in item for k in ("content", "raw_text", "parsed", "data", "tool_calls"))
        if is_envelope:
            meta = dict(item.get("response_metadata") or {})
            if "finish_reason" in item:
                meta["finish_reason"] = item["finish_reason"]
            meta.setdefault("finish_reason", "STOP")

            pre_parsed = item.get("parsed")
            if "raw_text" in item:
                raw_text = str(item["raw_text"])
            elif "content" in item:
                c = item["content"]
                raw_text = c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
            elif "data" in item:
                d = item["data"]
                raw_text = (
                    d.model_dump_json()
                    if isinstance(d, BaseModel)
                    else json.dumps(d, ensure_ascii=False)
                )
            elif isinstance(pre_parsed, BaseModel):
                raw_text = pre_parsed.model_dump_json()
            elif pre_parsed is not None:
                raw_text = json.dumps(pre_parsed, ensure_ascii=False)
            else:
                raw_text = ""

            msg_kwargs: Dict[str, Any] = {
                "content": raw_text,
                "response_metadata": meta,
            }
            if item.get("usage_metadata") is not None:
                msg_kwargs["usage_metadata"] = dict(item["usage_metadata"])
            if item.get("tool_calls") is not None:
                msg_kwargs["tool_calls"] = list(item["tool_calls"])
            return AIMessage(**msg_kwargs), pre_parsed

        raw_text = json.dumps(item, ensure_ascii=False)
        return (
            AIMessage(
                content=raw_text,
                response_metadata={"finish_reason": "STOP"},
            ),
            None,
        )

    if isinstance(item, str):
        return (
            AIMessage(
                content=item,
                response_metadata={"finish_reason": "STOP"},
            ),
            None,
        )

    raw_text = json.dumps(item, ensure_ascii=False, default=str)
    return (
        AIMessage(
            content=raw_text,
            response_metadata={"finish_reason": "STOP"},
        ),
        None,
    )


class _FakeBoundToolsRunnable(Runnable[Any, AIMessage]):
    """Runnable returned by ``FakeChatModel.bind_tools`` supporting invoke/stream/bind."""

    def __init__(
        self,
        model: "FakeChatModel",
        tools: List[Any],
        bound_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.bound_kwargs = dict(bound_kwargs or {})

    def bind(self, **kwargs: Any) -> "_FakeBoundToolsRunnable":
        merged = {**self.bound_kwargs, **kwargs}
        return _FakeBoundToolsRunnable(model=self.model, tools=self.tools, bound_kwargs=merged)

    def invoke(
        self,
        input: Any,  # noqa: A002
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> AIMessage:
        merged = {**self.bound_kwargs, **kwargs}
        return self.model.invoke(input, config=config, **merged)

    def stream(
        self,
        input: Any,  # noqa: A002
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> Iterator[AIMessageChunk]:
        merged = {**self.bound_kwargs, **kwargs}
        yield from self.model.stream(input, config=config, **merged)


class _FakeStructuredRunnable(Runnable[Any, Any]):
    """Runnable returned by ``FakeChatModel.with_structured_output``."""

    def __init__(
        self,
        model: "FakeChatModel",
        schema: Any,
        *,
        method: Optional[str] = None,
        include_raw: bool = False,
        strict: Optional[bool] = None,
        bound_kwargs: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.schema = schema
        self.method = method
        self.include_raw = include_raw
        self.strict = strict
        self.bound_kwargs = dict(bound_kwargs or {})

    def bind(self, **kwargs: Any) -> "_FakeStructuredRunnable":
        merged = {**self.bound_kwargs, **kwargs}
        return _FakeStructuredRunnable(
            model=self.model,
            schema=self.schema,
            method=self.method,
            include_raw=self.include_raw,
            strict=self.strict,
            bound_kwargs=merged,
        )

    def _validate_payload(
        self,
        raw_text: str,
        pre_parsed: Optional[Any],
    ) -> Tuple[Optional[Any], Optional[Exception]]:
        if pre_parsed is not None:
            if isinstance(self.schema, type) and isinstance(pre_parsed, self.schema):
                return pre_parsed, None
        try:
            if isinstance(self.schema, type) and issubclass(self.schema, BaseModel):
                return self.schema.model_validate_json(raw_text), None
            return json.loads(raw_text), None
        except Exception as exc:  # noqa: BLE001
            return None, exc

    def _execute(self, input_val: Any, **kwargs: Any) -> Any:
        messages = _normalize_lc_messages(input_val)
        merged_kwargs = {**self.bound_kwargs, **kwargs}
        system_prefix = _extract_system_prefix(messages)
        temperature = merged_kwargs.get("temperature", self.model.temperature)

        item = self.model._resolve_next_item(
            messages=messages,
            mode="structured",
            schema=self.schema,
            kwargs=merged_kwargs,
        )

        if isinstance(item, type) and issubclass(item, BaseException):
            item = item("Scripted structured output error")
        if isinstance(item, BaseException):
            self.model.calls.append(
                {
                    "mode": "structured",
                    "messages": messages,
                    "system_prefix": system_prefix,
                    "human_messages": [
                        m.content for m in messages if isinstance(m, HumanMessage)
                    ],
                    "schema": self.schema,
                    "schema_name": getattr(self.schema, "__name__", str(self.schema)),
                    "method": self.method,
                    "include_raw": self.include_raw,
                    "strict": self.strict,
                    "temperature": temperature,
                    "kwargs": merged_kwargs,
                    "raw_text": None,
                    "finish_reason": None,
                    "usage_metadata": None,
                    "error": repr(item),
                }
            )
            raise item

        raw_msg, pre_parsed = _coerce_scripted_message(item)
        raw_text = (
            raw_msg.content
            if isinstance(raw_msg.content, str)
            else json.dumps(raw_msg.content, ensure_ascii=False)
        )
        finish_reason = (raw_msg.response_metadata or {}).get("finish_reason")
        norm_reason = str(finish_reason or "").strip().upper()
        is_truncated = norm_reason in _TRUNCATION_FINISH_REASONS

        parsed_obj, parse_err = self._validate_payload(raw_text, pre_parsed)

        self.model.calls.append(
            {
                "mode": "structured",
                "messages": messages,
                "system_prefix": system_prefix,
                "human_messages": [
                    m.content for m in messages if isinstance(m, HumanMessage)
                ],
                "schema": self.schema,
                "schema_name": getattr(self.schema, "__name__", str(self.schema)),
                "method": self.method,
                "include_raw": self.include_raw,
                "strict": self.strict,
                "temperature": temperature,
                "kwargs": merged_kwargs,
                "raw_text": raw_text,
                "finish_reason": finish_reason,
                "usage_metadata": getattr(raw_msg, "usage_metadata", None),
                "tool_calls": list(getattr(raw_msg, "tool_calls", None) or []),
            }
        )

        if self.include_raw:
            return {
                "raw": raw_msg,
                "parsed": parsed_obj if parse_err is None else None,
                "parsing_error": parse_err,
            }

        if parse_err is not None:
            raise OutputParserException(
                f"Structured output parse failed (finish_reason={finish_reason}): {parse_err}",
                llm_output=raw_text,
            ) from parse_err

        if is_truncated and self.model.raise_on_truncation:
            raise OutputParserException(
                f"Structured output truncated (finish_reason={finish_reason})",
                llm_output=raw_text,
            )

        return parsed_obj

    def invoke(
        self,
        input: Any,  # noqa: A002
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> Any:
        _ = config
        return self._execute(input, **kwargs)

    def stream(
        self,
        input: Any,  # noqa: A002
        config: Optional[RunnableConfig] = None,
        **kwargs: Any,
    ) -> Iterator[Any]:
        _ = config
        yield self._execute(input, **kwargs)


class FakeChatModel(BaseChatModel):
    """Deterministic offline LangChain BaseChatModel for ExtractionGraph tests."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "fake-gemini-flash"
    model: str = "fake-gemini-flash"
    temperature: float = 0.0
    thinking_level: Optional[str] = "medium"
    llm_type_name: str = "fake-gemini"
    raise_on_truncation: bool = True

    responses: List[Any] = Field(default_factory=list)
    structured_responses: List[Any] = Field(default_factory=list)
    handler: Optional[Callable[..., Any]] = None
    structured_handler: Optional[Callable[..., Any]] = None

    calls: List[Dict[str, Any]] = Field(default_factory=list)
    bind_tools_calls: List[Dict[str, Any]] = Field(default_factory=list)
    structured_schemas: List[Dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return self.llm_type_name

    def _resolve_next_item(
        self,
        *,
        messages: List[BaseMessage],
        mode: str,
        schema: Optional[Any],
        kwargs: Dict[str, Any],
    ) -> Any:
        if mode == "structured":
            if self.structured_handler is not None:
                return self.structured_handler(messages, schema=schema, kwargs=kwargs)
            if self.structured_responses:
                return self.structured_responses.pop(0)

        if self.handler is not None:
            return self.handler(messages, mode=mode, schema=schema, kwargs=kwargs)

        if self.responses:
            return self.responses.pop(0)

        raise AssertionError(
            f"FakeChatModel '{self.model_name}' exhausted scripted responses in mode='{mode}'"
        )

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: Optional[Any] = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        self.bind_tools_calls.append(
            {
                "tools": [getattr(t, "name", str(t)) for t in tools],
                "tool_choice": tool_choice,
                "thinking_level": kwargs.get("thinking_level"),
                "kwargs": dict(kwargs),
            }
        )
        bound = dict(kwargs)
        if tool_choice is not None:
            bound["tool_choice"] = tool_choice
        return _FakeBoundToolsRunnable(model=self, tools=list(tools), bound_kwargs=bound)

    def with_structured_output(
        self,
        schema: Any,
        *,
        method: Optional[str] = None,
        include_raw: bool = False,
        strict: Optional[bool] = None,
        **kwargs: Any,
    ) -> Runnable[Any, Any]:
        self.structured_schemas.append(
            {
                "schema": schema,
                "schema_name": getattr(schema, "__name__", str(schema)),
                "method": method,
                "include_raw": include_raw,
                "strict": strict,
                "kwargs": dict(kwargs),
            }
        )
        return _FakeStructuredRunnable(
            model=self,
            schema=schema,
            method=method,
            include_raw=include_raw,
            strict=strict,
            bound_kwargs=dict(kwargs),
        )

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        _ = (stop, run_manager)
        system_prefix = _extract_system_prefix(messages)
        temperature = kwargs.get("temperature", self.temperature)
        mode = "agent" if ("tool_choice" in kwargs or self.bind_tools_calls) else "chat"

        item = self._resolve_next_item(
            messages=messages,
            mode=mode,
            schema=None,
            kwargs=dict(kwargs),
        )

        if isinstance(item, type) and issubclass(item, BaseException):
            item = item("Scripted chat model error")
        if isinstance(item, BaseException):
            self.calls.append(
                {
                    "mode": mode,
                    "messages": list(messages),
                    "system_prefix": system_prefix,
                    "human_messages": [
                        m.content for m in messages if isinstance(m, HumanMessage)
                    ],
                    "schema": None,
                    "schema_name": None,
                    "temperature": temperature,
                    "kwargs": dict(kwargs),
                    "raw_text": None,
                    "finish_reason": None,
                    "usage_metadata": None,
                    "error": repr(item),
                }
            )
            raise item

        ai_msg, _ = _coerce_scripted_message(item)
        raw_text = (
            ai_msg.content
            if isinstance(ai_msg.content, str)
            else json.dumps(ai_msg.content, ensure_ascii=False)
        )
        finish_reason = (ai_msg.response_metadata or {}).get("finish_reason")
        self.calls.append(
            {
                "mode": mode,
                "messages": list(messages),
                "system_prefix": system_prefix,
                "human_messages": [
                    m.content for m in messages if isinstance(m, HumanMessage)
                ],
                "schema": None,
                "schema_name": None,
                "temperature": temperature,
                "kwargs": dict(kwargs),
                "raw_text": raw_text,
                "finish_reason": finish_reason,
                "usage_metadata": getattr(ai_msg, "usage_metadata", None),
                "tool_calls": list(getattr(ai_msg, "tool_calls", None) or []),
            }
        )
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=ai_msg,
                    generation_info=dict(ai_msg.response_metadata or {}),
                )
            ]
        )

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        result = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        msg = result.generations[0].message
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content=msg.content,
                tool_calls=getattr(msg, "tool_calls", []),
                usage_metadata=getattr(msg, "usage_metadata", None),
                response_metadata=dict(getattr(msg, "response_metadata", {}) or {}),
            ),
            generation_info=dict(getattr(msg, "response_metadata", {}) or {}),
        )


FakeChatModel.model_rebuild(_types_namespace=globals())


@pytest.fixture
def make_fake_chat_model() -> Callable[..., FakeChatModel]:
    """Factory fixture creating configured FakeChatModel instances."""

    def _factory(**kwargs: Any) -> FakeChatModel:
        return FakeChatModel(**kwargs)

    return _factory


# ============================================================================
# 3. Offline FakeGeminiClient & google.genai.Client Stub Factory
# ============================================================================

_GEMINI_STAGE_CTX: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "ae_test_gemini_stage_ctx", default=None
)


def _build_fake_genai_response(
    payload: Any,
    response_schema: Optional[Type[BaseModel]] = None,
    *,
    finish_reason: str = "STOP",
    prompt_tokens: int = 100,
    candidates_tokens: int = 40,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> SimpleNamespace:
    """Construct a duck-typed GenerateContentResponse matching GeminiClient expectations."""
    if isinstance(payload, SimpleNamespace) and hasattr(payload, "candidates"):
        return payload

    parsed_obj: Optional[Any] = None
    if isinstance(payload, BaseModel):
        parsed_obj = payload
        text = payload.model_dump_json()
    elif isinstance(payload, dict):
        text = json.dumps(payload, ensure_ascii=False)
        if response_schema is not None:
            parsed_obj = response_schema.model_validate(payload)
    elif payload is None:
        text = ""
    else:
        text = str(payload)
        if response_schema is not None and text.strip():
            try:
                parsed_obj = response_schema.model_validate_json(text)
            except Exception:
                parsed_obj = None

    parts = [SimpleNamespace(text=text)] if text else []
    candidate = SimpleNamespace(
        finish_reason=finish_reason,
        content=SimpleNamespace(parts=parts, role="model"),
        safety_ratings=None,
    )
    usage_metadata = SimpleNamespace(
        prompt_token_count=prompt_tokens,
        cached_content_token_count=cached_tokens,
        candidates_token_count=candidates_tokens,
        thoughts_token_count=reasoning_tokens,
        total_token_count=prompt_tokens + candidates_tokens + reasoning_tokens,
    )
    return SimpleNamespace(
        candidates=[candidate],
        text=text,
        parsed=parsed_obj,
        usage_metadata=usage_metadata,
        prompt_feedback=None,
    )


class _FakeGenAIModels:
    """Stub ``google.genai.Client.models`` routing generate_content calls offline."""

    def __init__(self, router_fn: Callable[..., Any]) -> None:
        self._router_fn = router_fn

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        return self._router_fn(model=model, contents=contents, config=config)


class _FakeGenAIFiles:
    """Stub ``google.genai.Client.files`` preventing real file uploads."""

    def __init__(self) -> None:
        self.uploaded: List[str] = []
        self.deleted: List[str] = []

    def upload(self, *, file: str) -> SimpleNamespace:
        name = f"files/offline-{len(self.uploaded) + 1}"
        self.uploaded.append(file)
        return SimpleNamespace(name=name, uri=f"offline://{name}")

    def delete(self, *, name: str) -> None:
        self.deleted.append(name)


class _FakeGenAIBatches:
    """Stub ``google.genai.Client.batches``."""

    def create(self, **kwargs: Any) -> SimpleNamespace:
        raise NotImplementedError(
            f"Offline FakeGenAIClient batches.create not scripted for {kwargs.get('model')}"
        )

    def get(self, **kwargs: Any) -> SimpleNamespace:
        raise NotImplementedError(f"Offline FakeGenAIClient batches.get: {kwargs}")


class FakeGenAISDKClient:
    """Stub replacing ``google.genai.Client`` with zero network calls."""

    def __init__(self, router_fn: Callable[..., Any]) -> None:
        self.models = _FakeGenAIModels(router_fn)
        self.files = _FakeGenAIFiles()
        self.batches = _FakeGenAIBatches()


class FakeGeminiClient(GeminiClient):
    """Real ``GeminiClient`` subclass backed by offline scripted handlers."""

    def __init__(
        self,
        config: Any,
        *,
        api_key: str = "test-offline-key",
        handlers: Optional[Mapping[Any, Any]] = None,
        text_handler: Optional[Callable[..., Any]] = None,
        structured_handler: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._handlers: Dict[Any, Any] = dict(handlers or {})
        self._text_handler = text_handler
        self._structured_handler = structured_handler
        self._stage_call_counts: Dict[str, int] = {}
        self._sdk_lock = threading.Lock()
        self.recorded_calls: List[Dict[str, Any]] = []
        super().__init__(config, api_key=api_key)

    def _select_handler_entry(
        self,
        stage_name: str,
        response_schema: Optional[Type[BaseModel]],
        call_idx: int,
    ) -> Any:
        schema_name = getattr(response_schema, "__name__", None)
        candidates = [
            (stage_name, call_idx),
            stage_name,
        ]
        if response_schema is not None:
            candidates.extend([(response_schema, call_idx), response_schema])
        if schema_name:
            candidates.extend([(schema_name, call_idx), schema_name])
        candidates.append("default")

        for key in candidates:
            if key in self._handlers:
                return self._handlers[key]
        return None

    def _dispatch_sdk_call(
        self,
        *,
        model: str,
        contents: Any,
        config: Any,
    ) -> Any:
        ctx = _GEMINI_STAGE_CTX.get() or {}
        stage_name = str(ctx.get("stage_name") or "unknown")
        response_schema = ctx.get("response_schema") or getattr(config, "response_schema", None)

        with self._sdk_lock:
            call_idx = self._stage_call_counts.get(stage_name, 0)
            self._stage_call_counts[stage_name] = call_idx + 1

        call_record = {
            "stage_name": stage_name,
            "call_idx": call_idx,
            "model": model,
            "contents": contents,
            "response_schema": response_schema,
            "schema_name": getattr(response_schema, "__name__", None),
            "system_instruction": ctx.get("system_instruction")
            or getattr(config, "system_instruction", None),
            "temperature": ctx.get("temperature") or getattr(config, "temperature", None),
            "thinking_level": ctx.get("thinking_level"),
            "media_resolution": ctx.get("media_resolution"),
        }
        self.recorded_calls.append(call_record)

        if response_schema is None and self._text_handler is not None:
            result = self._text_handler(stage_name, contents, call_idx, call_record)
            return _build_fake_genai_response(result, None)

        if response_schema is not None and self._structured_handler is not None:
            result = self._structured_handler(
                stage_name, contents, response_schema, call_idx, call_record
            )
            return _build_fake_genai_response(result, response_schema)

        entry = self._select_handler_entry(stage_name, response_schema, call_idx)
        if entry is None:
            raise AssertionError(
                f"No offline Gemini handler registered for stage='{stage_name}', "
                f"schema='{getattr(response_schema, '__name__', None)}', call_idx={call_idx}"
            )

        if isinstance(entry, list):
            if not entry:
                raise AssertionError(
                    f"Offline Gemini handler list exhausted for stage='{stage_name}'"
                )
            resolved = entry.pop(0)
        elif callable(entry):
            resolved = entry(
                stage_name=stage_name,
                contents=contents,
                response_schema=response_schema,
                call_idx=call_idx,
                call_record=call_record,
            )
        else:
            resolved = entry

        if isinstance(resolved, type) and issubclass(resolved, BaseException):
            raise resolved("Scripted Gemini error")
        if isinstance(resolved, BaseException):
            raise resolved

        return _build_fake_genai_response(resolved, response_schema)

    def generate_text(
        self,
        contents: list[Any],
        *,
        stage_name: str = "text",
        model: Optional[str] = None,
        system_instruction: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        media_resolution: Optional[str] = None,
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
        allow_empty: bool = False,
    ) -> str:
        token = _GEMINI_STAGE_CTX.set(
            {
                "stage_name": stage_name,
                "response_schema": None,
                "system_instruction": system_instruction,
                "temperature": temperature,
                "thinking_level": thinking_level,
                "media_resolution": media_resolution,
            }
        )
        try:
            return super().generate_text(
                contents,
                stage_name=stage_name,
                model=model,
                system_instruction=system_instruction,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                media_resolution=media_resolution,
                thinking_level=thinking_level,
                thinking_budget=thinking_budget,
                allow_empty=allow_empty,
            )
        finally:
            _GEMINI_STAGE_CTX.reset(token)

    def generate_structured(
        self,
        contents: list[Any],
        response_schema: type[Any],
        *,
        stage_name: str = "structured",
        model: Optional[str] = None,
        system_instruction: Optional[str] = None,
        max_output_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        media_resolution: Optional[str] = None,
        thinking_level: Optional[str] = None,
        thinking_budget: Optional[int] = None,
    ) -> Any:
        token = _GEMINI_STAGE_CTX.set(
            {
                "stage_name": stage_name,
                "response_schema": response_schema,
                "system_instruction": system_instruction,
                "temperature": temperature,
                "thinking_level": thinking_level,
                "media_resolution": media_resolution,
            }
        )
        try:
            return super().generate_structured(
                contents,
                response_schema,
                stage_name=stage_name,
                model=model,
                system_instruction=system_instruction,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                media_resolution=media_resolution,
                thinking_level=thinking_level,
                thinking_budget=thinking_budget,
            )
        finally:
            _GEMINI_STAGE_CTX.reset(token)


def make_fake_gemini_client(
    monkeypatch: pytest.MonkeyPatch,
    cfg: Any,
    handlers: Optional[Mapping[Any, Any]] = None,
    *,
    text_handler: Optional[Callable[..., Any]] = None,
    structured_handler: Optional[Callable[..., Any]] = None,
    api_key: str = "test-offline-key",
    patch_env: bool = True,
) -> FakeGeminiClient:
    """Instantiate a real ``GeminiClient`` backed by a monkeypatched ``google.genai.Client``."""
    if patch_env:
        monkeypatch.setenv("GEMINI_API_KEY", api_key)

    gemini_cfg = getattr(cfg, "gemini", cfg)
    client_holder: Dict[str, FakeGeminiClient] = {}

    def _fake_sdk_ctor(**_kw: Any) -> FakeGenAISDKClient:
        return FakeGenAISDKClient(lambda **kw: client_holder["client"]._dispatch_sdk_call(**kw))

    monkeypatch.setattr("google.genai.Client", _fake_sdk_ctor)

    fake_client = FakeGeminiClient.__new__(FakeGeminiClient)
    client_holder["client"] = fake_client
    FakeGeminiClient.__init__(
        fake_client,
        gemini_cfg,
        api_key=api_key,
        handlers=handlers,
        text_handler=text_handler,
        structured_handler=structured_handler,
    )
    return fake_client


@pytest.fixture
def fake_gemini_client_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., FakeGeminiClient]:
    """Fixture returning ``make_fake_gemini_client`` bound to pytest's ``monkeypatch``."""

    def _factory(
        cfg: Any,
        handlers: Optional[Mapping[Any, Any]] = None,
        *,
        text_handler: Optional[Callable[..., Any]] = None,
        structured_handler: Optional[Callable[..., Any]] = None,
        api_key: str = "test-offline-key",
        patch_env: bool = True,
    ) -> FakeGeminiClient:
        return make_fake_gemini_client(
            monkeypatch,
            cfg,
            handlers=handlers,
            text_handler=text_handler,
            structured_handler=structured_handler,
            api_key=api_key,
            patch_env=patch_env,
        )

    return _factory


# ============================================================================
# 4. Offline dspy.Predict Router, FakeLM, StubJudgeLLM & make_fake_re_client
# ============================================================================


def make_fake_lm(name: str = "mock-lm") -> dspy.LM:
    """Create an offline ``dspy.LM`` instance safe for ``dspy.context(lm=...)``."""
    model_id = name if "/" in name else f"openai/{name}"
    return dspy.LM(model_id)


class FakePredictFactory:
    """Drop-in replacement for ``dspy.Predict`` recording LM routing and kwargs."""

    def __init__(
        self,
        routes: Optional[Mapping[Any, Any]] = None,
        *,
        default_handler: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.routes: Dict[str, Any] = {}
        for key, handler in (routes or {}).items():
            key_name = key if isinstance(key, str) else getattr(key, "__name__", str(key))
            self.routes[key_name] = handler
        self.default_handler = default_handler
        self.calls: List[Dict[str, Any]] = []
        self.calls_by_signature: Dict[str, List[Dict[str, Any]]] = {}
        self.lms_by_signature: Dict[str, List[Any]] = {}

    def __call__(self, signature: Any, **init_kwargs: Any) -> Any:
        sig_name = (
            signature
            if isinstance(signature, str)
            else getattr(signature, "__name__", str(signature))
        )
        factory = self

        class _Predictor:
            def __call__(self, **call_kwargs: Any) -> Any:
                current_lm = getattr(dspy.settings, "lm", None)
                record = {
                    "signature": sig_name,
                    "lm": current_lm,
                    "lm_model": getattr(current_lm, "model", None),
                    "kwargs": dict(call_kwargs),
                    "init_kwargs": dict(init_kwargs),
                }
                factory.calls.append(record)
                factory.calls_by_signature.setdefault(sig_name, []).append(record)
                factory.lms_by_signature.setdefault(sig_name, []).append(current_lm)

                target = factory.routes.get(sig_name, factory.default_handler)
                if target is None:
                    raise AssertionError(
                        f"No dspy.Predict route registered for signature '{sig_name}'"
                    )
                if isinstance(target, list):
                    if not target:
                        raise AssertionError(
                            f"dspy.Predict route list exhausted for signature '{sig_name}'"
                        )
                    item = target.pop(0)
                    res = item(**call_kwargs) if callable(item) else item
                elif callable(target):
                    res = target(**call_kwargs)
                else:
                    res = target

                if isinstance(res, type) and issubclass(res, BaseException):
                    raise res("Scripted dspy.Predict error")
                if isinstance(res, BaseException):
                    raise res
                return res

            def forward(self, **call_kwargs: Any) -> Any:
                return self(**call_kwargs)

        return _Predictor()


def make_dspy_predict_router(
    routes: Optional[Mapping[Any, Any]] = None,
    *,
    default_handler: Optional[Callable[..., Any]] = None,
) -> FakePredictFactory:
    """Create a ``FakePredictFactory`` for ``monkeypatch.setattr(dspy, 'Predict', ...)``."""
    return FakePredictFactory(routes=routes, default_handler=default_handler)


_DISCREPANCY_FIELD_RE = re.compile(r"^- ([A-Za-z0-9_.-]+):\s*GT=", re.MULTILINE)
_BATCH_PAIR_HEADER_RE = re.compile(r'=== PAIR "(\d+)" ===')


class StubJudgeLLM:
    """Offline callable stub for ``SemanticJudge`` ``student_llm``."""

    def __init__(
        self,
        *,
        model: str = "stub-judge-v1",
        enable_cache: bool = False,
        mode: str = "verdict",
        default_match: str = "YES",
        field_verdicts: Optional[Mapping[str, str]] = None,
        handler: Optional[Callable[[List[Dict[str, str]], Dict[str, Any]], Any]] = None,
        scripted_responses: Optional[Sequence[Any]] = None,
        error_to_raise: Optional[Exception] = None,
    ) -> None:
        self.model = model
        self.enable_cache = enable_cache
        self.mode = mode
        self.default_match = default_match
        self.field_verdicts = dict(field_verdicts or {})
        self.handler = handler
        self.scripted_responses: List[Any] = list(scripted_responses or [])
        self.error_to_raise = error_to_raise or RuntimeError("429 stub rate limit")
        self.calls: List[Dict[str, Any]] = []

    def _verdict_for(self, field_name: str) -> Dict[str, str]:
        verdict = self.field_verdicts.get(field_name, self.default_match)
        return {
            "reasoning": f"Stub evaluation for {field_name}: {verdict}.",
            "match": verdict,
        }

    def __call__(self, messages: List[Dict[str, str]], **kwargs: Any) -> List[str]:
        sys_prompt = ""
        user_prompt = ""
        for msg in messages:
            if msg.get("role") == "system":
                sys_prompt = str(msg.get("content", ""))
            elif msg.get("role") == "user":
                user_prompt = str(msg.get("content", ""))

        is_batch = bool(_BATCH_PAIR_HEADER_RE.search(user_prompt))
        self.calls.append(
            {
                "messages": list(messages),
                "system_prompt": sys_prompt,
                "user_prompt": user_prompt,
                "is_batch": is_batch,
                "kwargs": dict(kwargs),
            }
        )

        if self.handler is not None:
            out = self.handler(messages, kwargs)
            return out if isinstance(out, list) else [str(out)]

        if self.scripted_responses:
            nxt = self.scripted_responses.pop(0)
            if isinstance(nxt, BaseException):
                raise nxt
            if isinstance(nxt, dict):
                return [json.dumps(nxt, ensure_ascii=False)]
            return nxt if isinstance(nxt, list) else [str(nxt)]

        if self.mode == "error":
            raise self.error_to_raise

        if self.mode == "malformed_json":
            return ["not valid json {{{"]

        if is_batch:
            payload: Dict[str, Dict[str, Dict[str, str]]] = {}
            parts = _BATCH_PAIR_HEADER_RE.split(user_prompt)
            for idx in range(1, len(parts), 2):
                pair_id = parts[idx]
                section = parts[idx + 1] if idx + 1 < len(parts) else ""
                fields = _DISCREPANCY_FIELD_RE.findall(section)
                payload[pair_id] = {f: self._verdict_for(f) for f in fields}
            return [json.dumps(payload, ensure_ascii=False)]

        fields = _DISCREPANCY_FIELD_RE.findall(user_prompt)
        single_payload = {f: self._verdict_for(f) for f in fields}
        return [json.dumps(single_payload, ensure_ascii=False)]


_DOC_ID_COMMENT_RE = re.compile(r"<!--\s*document_id:\s*([^\s>]+)\s*-->")


class FakeREClient:
    """Offline ``re_client`` matching ``inspect.signature(create_validation_extractor)``."""

    def __init__(
        self,
        records_by_doc: Optional[Mapping[str, List[Dict[str, Any]]]] = None,
        *,
        extractor_fn: Optional[Callable[[Optional[str], str, Any], List[Dict[str, Any]]]] = None,
        judge_llm: Optional[Any] = None,
    ) -> None:
        self.records_by_doc: Dict[str, List[Dict[str, Any]]] = {
            str(k): list(v) for k, v in (records_by_doc or {}).items()
        }
        self.extractor_fn = extractor_fn
        self.judge_llm = judge_llm
        self.create_calls: List[Dict[str, Any]] = []
        self.forward_calls: List[Dict[str, Any]] = []

    def get_lm_provider(self) -> SimpleNamespace:
        return SimpleNamespace(name="offline-lm-provider")

    def get_validation_client(self) -> SimpleNamespace:
        judge = self.judge_llm
        return SimpleNamespace(get_dspy_adapter=lambda: judge)

    def create_validation_extractor(
        self,
        signature: Any,
        ingestion_dir: Optional[Path] = None,
        config_path: Optional[Path] = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        self.create_calls.append(
            {
                "signature": signature,
                "ingestion_dir": ingestion_dir,
                "config_path": config_path,
                "kwargs": dict(kwargs),
            }
        )
        parent = self

        def _forward(*args: Any, **fwd_kwargs: Any) -> dspy.Prediction:
            doc_text = str(
                fwd_kwargs.get("document_text")
                or (args[0] if args else "")
                or ""
            )
            doc_id = fwd_kwargs.get("doc_id")
            if not doc_id:
                m = _DOC_ID_COMMENT_RE.search(doc_text)
                if m:
                    doc_id = m.group(1).strip()

            parent.forward_calls.append(
                {
                    "doc_id": doc_id,
                    "document_text": doc_text,
                    "signature": signature,
                }
            )

            if parent.extractor_fn is not None:
                recs = parent.extractor_fn(doc_id, doc_text, signature)
            elif doc_id and doc_id in parent.records_by_doc:
                recs = list(parent.records_by_doc[doc_id])
            else:
                recs = list(parent.records_by_doc.get("__default__", []))
            return dspy.Prediction(extracted_data={"records": recs})

        return SimpleNamespace(forward=_forward)


def make_fake_re_client(
    records_by_doc: Optional[Mapping[str, List[Dict[str, Any]]]] = None,
    *,
    extractor_fn: Optional[Callable[[Optional[str], str, Any], List[Dict[str, Any]]]] = None,
    judge_llm: Optional[Any] = None,
) -> FakeREClient:
    """Create a ``FakeREClient`` preserving ``ingestion_dir``/``config_path`` signature params."""
    return FakeREClient(
        records_by_doc=records_by_doc,
        extractor_fn=extractor_fn,
        judge_llm=judge_llm,
    )


@pytest.fixture
def fake_lm() -> dspy.LM:
    """Fixture providing an offline ``dspy.LM``."""
    return make_fake_lm()


@pytest.fixture
def dspy_predict_router(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., FakePredictFactory]:
    """Fixture installing ``make_dspy_predict_router`` onto ``dspy.Predict``."""

    def _install(
        routes: Optional[Mapping[Any, Any]] = None,
        *,
        default_handler: Optional[Callable[..., Any]] = None,
    ) -> FakePredictFactory:
        factory = make_dspy_predict_router(routes=routes, default_handler=default_handler)
        monkeypatch.setattr(dspy, "Predict", factory)
        return factory

    return _install


@pytest.fixture
def stub_judge_llm() -> Callable[..., StubJudgeLLM]:
    """Factory fixture creating configured ``StubJudgeLLM`` instances."""

    def _factory(**kwargs: Any) -> StubJudgeLLM:
        return StubJudgeLLM(**kwargs)

    return _factory


@pytest.fixture
def fake_re_client_factory() -> Callable[..., FakeREClient]:
    """Factory fixture creating ``FakeREClient`` instances."""

    def _factory(
        records_by_doc: Optional[Mapping[str, List[Dict[str, Any]]]] = None,
        *,
        extractor_fn: Optional[Callable[[Optional[str], str, Any], List[Dict[str, Any]]]] = None,
        judge_llm: Optional[Any] = None,
    ) -> FakeREClient:
        return make_fake_re_client(
            records_by_doc=records_by_doc,
            extractor_fn=extractor_fn,
            judge_llm=judge_llm,
        )

    return _factory


# ============================================================================
# 5. Offline py2opsin Stub Factory
# ============================================================================


class FakeOpsinController:
    """Controller tracking offline ``py2opsin`` invocations and temp file paths."""

    def __init__(self) -> None:
        self.calls: List[Dict[str, Any]] = []
        self.tmp_paths_seen: List[str] = []


def _reset_opsin_module_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset OPSIN caches on loaded chemistry / OCSR modules if imported."""
    chem_mod = sys.modules.get("ae.core.schema.domain_tools.chemistry")
    if chem_mod is not None:
        for attr in ("_IUPAC_CACHE", "_IUPAC_NEGATIVE_CACHE"):
            if hasattr(chem_mod, attr):
                monkeypatch.setattr(chem_mod, attr, OrderedDict())

    oracle_mod = sys.modules.get("ae.ingestion.parsers.gemini.stages.ocsr_oracle")
    if oracle_mod is not None and hasattr(oracle_mod, "_OPSIN_CACHE"):
        monkeypatch.setattr(oracle_mod, "_OPSIN_CACHE", OrderedDict())

    shared_mod = sys.modules.get("ae.core.schema.domain_tools.opsin")
    if shared_mod is not None:
        for attr in ("_IUPAC_CACHE", "_IUPAC_NEGATIVE_CACHE", "_OPSIN_CACHE"):
            if hasattr(shared_mod, attr):
                monkeypatch.setattr(shared_mod, attr, OrderedDict())


def install_fake_py2opsin(
    monkeypatch: pytest.MonkeyPatch,
    mapping: Optional[Union[Mapping[str, Optional[str]], Callable[[str], Optional[str]]]] = None,
    *,
    delay_s: float = 0.0,
    raise_exc: Optional[BaseException] = None,
    java_path: Optional[str] = "/fake/java",
    clear_caches: bool = True,
) -> FakeOpsinController:
    """Install an offline ``sys.modules['py2opsin']`` stub and mock ``shutil.which``."""
    if clear_caches:
        _reset_opsin_module_caches(monkeypatch)

    orig_which = shutil.which

    def _fake_which(cmd: str, *args: Any, **kwargs: Any) -> Optional[str]:
        if cmd == "java":
            return java_path
        return orig_which(cmd, *args, **kwargs)

    monkeypatch.setattr(shutil, "which", _fake_which)
    for mod_name in (
        "ae.core.schema.domain_tools.chemistry",
        "ae.core.schema.domain_tools.opsin",
        "ae.ingestion.parsers.gemini.stages.ocsr_oracle",
    ):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, "shutil"):
            monkeypatch.setattr(mod.shutil, "which", _fake_which)

    controller = FakeOpsinController()
    mapping_dict = dict(mapping) if isinstance(mapping, Mapping) else None
    mapping_fn = mapping if callable(mapping) else None

    def _fake_py2opsin(names: Sequence[str], **kwargs: Any) -> List[Optional[str]]:
        tmp_fpath = kwargs.get("tmp_fpath")
        tmp_exists = bool(tmp_fpath and Path(str(tmp_fpath)).exists())
        if tmp_fpath is not None:
            controller.tmp_paths_seen.append(str(tmp_fpath))
        controller.calls.append(
            {
                "names": list(names),
                "tmp_fpath": tmp_fpath,
                "tmp_exists_at_start": tmp_exists,
                "kwargs": dict(kwargs),
                "thread_name": threading.current_thread().name,
            }
        )
        if delay_s > 0:
            time.sleep(delay_s)
        if raise_exc is not None:
            raise raise_exc

        out: List[Optional[str]] = []
        for name in names:
            if mapping_fn is not None:
                out.append(mapping_fn(name))
            elif mapping_dict is not None:
                out.append(mapping_dict.get(name))
            else:
                out.append(None)
        return out

    fake_module = types.SimpleNamespace(py2opsin=_fake_py2opsin)
    monkeypatch.setitem(sys.modules, "py2opsin", fake_module)
    return controller


@pytest.fixture
def fake_py2opsin(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[..., FakeOpsinController]:
    """Fixture installing ``install_fake_py2opsin`` with automatic cleanup."""

    def _install(
        mapping: Optional[
            Union[Mapping[str, Optional[str]], Callable[[str], Optional[str]]]
        ] = None,
        *,
        delay_s: float = 0.0,
        raise_exc: Optional[BaseException] = None,
        java_path: Optional[str] = "/fake/java",
        clear_caches: bool = True,
    ) -> FakeOpsinController:
        return install_fake_py2opsin(
            monkeypatch,
            mapping=mapping,
            delay_s=delay_s,
            raise_exc=raise_exc,
            java_path=java_path,
            clear_caches=clear_caches,
        )

    return _install


# ============================================================================
# 6. Synthetic PDF, Modular Config, Wide Schema & Dataset Workspace Builders
# ============================================================================


def _deep_merge(base: Dict[str, Any], updates: Mapping[str, Any]) -> Dict[str, Any]:
    for key, val in updates.items():
        if isinstance(val, Mapping) and isinstance(base.get(key), dict):
            _deep_merge(base[key], val)
        else:
            base[key] = val
    return base


def build_synthetic_pdf(
    path: Path,
    pages_text: Sequence[str],
    *,
    draw_boxes: bool = True,
) -> Path:
    """Create a real multi-page synthetic PDF via PyMuPDF (``fitz.open()``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    try:
        for idx, text in enumerate(pages_text or ["Synthetic Page 1"]):
            page = doc.new_page(width=612, height=792)
            page.insert_text((72, 72), text, fontsize=11)
            if draw_boxes:
                rect = fitz.Rect(72, 160, 520, 340)
                page.draw_rect(rect, color=(0, 0, 0), width=1.2)
                page.insert_text((84, 190), f"Synthetic Figure/Table {idx + 1}", fontsize=10)
        doc.save(str(path))
    finally:
        doc.close()
    return path


def make_wide_schema_fields(
    num_columns: int = 64,
    *,
    include_complex: bool = True,
) -> Dict[str, Any]:
    """Generate a domain-neutral 20–64 column schema definition dictionary."""
    if num_columns < 4:
        raise ValueError("num_columns must be >= 4")

    fields: Dict[str, Dict[str, Any]] = {
        "record_id": {"type": "str", "description": "Unique identifier", "required": False},
        "entity_label": {"type": "str", "description": "Primary entity name", "required": False},
        "metric_a_value": {
            "type": "str",
            "description": "Primary numeric measurement",
            "required": False,
            "decimal_separator": ",",
            "thousands_sep": False,
            "validators": [{"name": "numeric_quantity", "on_error": "warn"}],
        },
        "metric_a_unit": {
            "type": "str",
            "description": "Unit for metric_a_value",
            "required": False,
            "validators": [{"name": "unit", "on_error": "warn"}],
        },
        "metric_b_value": {
            "type": "str",
            "description": "Secondary numeric measurement",
            "required": False,
            "validators": [{"name": "numeric_quantity", "on_error": "warn"}],
        },
        "metric_b_unit": {
            "type": "str",
            "description": "Unit for metric_b_value",
            "required": False,
            "validators": [{"name": "unit", "on_error": "warn"}],
        },
    }

    if include_complex and num_columns >= 10:
        fields["tags"] = {
            "type": "list[str]",
            "description": "Associated labels",
            "required": False,
        }
        fields["conditions"] = {
            "type": "dict[str, float]",
            "description": "Scalar experimental conditions",
            "required": False,
        }
        fields["sub_measurements"] = {
            "type": "list[SubRecord]",
            "description": "Nested measurement entries",
            "required": False,
            "sub_fields": {
                "channel": {"type": "str", "required": True},
                "reading": {"type": "float", "required": True},
            },
        }

    idx = 1
    while len(fields) < num_columns:
        col_name = f"attr_{idx:02d}"
        fields[col_name] = {
            "type": "str",
            "description": f"Domain-neutral attribute {idx:02d}",
            "required": False,
        }
        idx += 1

    compare_fields = list(fields.keys())[:num_columns]
    selected_fields = {k: fields[k] for k in compare_fields}
    unit_pairs = [
        pair
        for pair in (
            ["metric_a_value", "metric_a_unit"],
            ["metric_b_value", "metric_b_unit"],
        )
        if pair[0] in selected_fields and pair[1] in selected_fields
    ]
    return {
        "fields": selected_fields,
        "compare_fields": compare_fields,
        "unit_pairs": unit_pairs,
        "dedup_key_fields": ["record_id", "entity_label"],
    }


def render_schema_yaml(
    name: str,
    schema_spec: Mapping[str, Any],
    *,
    float_tolerance: float = 0.05,
    visual_domain_profile: Optional[Union[str, Dict[str, Any]]] = None,
    tools: Optional[List[Any]] = None,
) -> str:
    """Serialize a schema specification dict into YAML text."""
    payload: Dict[str, Any] = {
        "name": name,
        "fields": dict(schema_spec["fields"]),
        "compare_fields": list(schema_spec["compare_fields"]),
        "float_tolerance": float_tolerance,
    }
    if "unit_pairs" in schema_spec:
        payload["unit_pairs"] = list(schema_spec["unit_pairs"])
    if "dedup_key_fields" in schema_spec:
        payload["dedup_key_fields"] = list(schema_spec["dedup_key_fields"])
    if visual_domain_profile is not None:
        payload["visual_domain_profile"] = visual_domain_profile
    if tools is not None:
        payload["tools"] = list(tools)
    return yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)


def build_isolated_config_dir(
    tmp_path: Path,
    *,
    schema_yaml_text: Optional[str] = None,
    extra_core: Optional[Mapping[str, Any]] = None,
    extra_ingestion: Optional[Mapping[str, Any]] = None,
    extra_extraction: Optional[Mapping[str, Any]] = None,
    extra_semopt: Optional[Mapping[str, Any]] = None,
    extra_syntopt: Optional[Mapping[str, Any]] = None,
    baseline_instruction_text: Optional[str] = None,
) -> Path:
    """Write a complete isolated modular config directory with all paths under ``tmp_path``."""
    config_dir = tmp_path / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    data_dir = tmp_path / "data"
    (data_dir / "raw" / "pdf").mkdir(parents=True, exist_ok=True)
    (data_dir / "interim" / "ingestion").mkdir(parents=True, exist_ok=True)
    (data_dir / "interim" / "semantic_optimization").mkdir(parents=True, exist_ok=True)
    (data_dir / "processed" / "agents").mkdir(parents=True, exist_ok=True)
    (data_dir / "processed" / "extracted").mkdir(parents=True, exist_ok=True)

    schema_file = config_dir / "schema.yaml"
    if schema_yaml_text is None:
        schema_yaml_text = (
            "name: synth_task\n"
            "fields:\n"
            "  record_id:\n"
            "    type: str\n"
            "    required: false\n"
            "  entity_label:\n"
            "    type: str\n"
            "    required: false\n"
            "  value:\n"
            "    type: str\n"
            "    required: false\n"
            "  unit:\n"
            "    type: str\n"
            "    required: false\n"
            "compare_fields:\n"
            "  - record_id\n"
            "  - entity_label\n"
            "  - value\n"
            "  - unit\n"
            "float_tolerance: 0.05\n"
        )
    schema_file.write_text(schema_yaml_text, encoding="utf-8")

    baseline_file = config_dir / "baseline_instruction.txt"
    baseline_file.write_text(
        baseline_instruction_text or "Extract structured records accurately.",
        encoding="utf-8",
    )

    gt_file = data_dir / "raw" / "ground_truth.csv"
    if not gt_file.exists():
        gt_file.write_text("pdf,record_id,entity_label,value,unit\n", encoding="utf-8")

    splits_file = data_dir / "raw" / "splits.json"
    if not splits_file.exists():
        splits_file.write_text(
            json.dumps({"train": [], "val": [], "test": []}),
            encoding="utf-8",
        )

    core_cfg: Dict[str, Any] = {
        "version": 1,
        "project": {"log_level": "INFO"},
        "paths": {
            "config_dir": str(config_dir),
            "schema_file": str(schema_file),
            "baseline_prompt_file": str(baseline_file),
            "pdf_dir": str(data_dir / "raw" / "pdf"),
            "ground_truth_file": str(gt_file),
            "splits_file": str(splits_file),
            "ingestion_dir": str(data_dir / "interim" / "ingestion"),
            "generated_prompt_file": str(
                data_dir / "interim" / "semantic_optimization" / "generated_instruction.txt"
            ),
            "generated_schema_file": str(
                data_dir / "interim" / "semantic_optimization" / "generated_schema.yaml"
            ),
            "agents_dir": str(data_dir / "processed" / "agents"),
            "extracted_dir": str(data_dir / "processed" / "extracted"),
        },
        "cache": {"disk_size_limit_bytes": 100_000_000, "memory_max_entries": 10_000},
        "circuit_breaker": {
            "failure_threshold": 8,
            "reset_timeout": 30.0,
            "half_open_max_calls": 1,
        },
    }
    if extra_core:
        _deep_merge(core_cfg, extra_core)

    def _stage_model(
        temp: float = 0.0,
        max_tokens: int = 16384,
        thinking: str = "low",
    ) -> Dict[str, Any]:
        return {
            "model": {
                "provider": "gemini",
                "model": "gemini-3.8-flash",
                "temperature": temp,
                "max_output_tokens": max_tokens,
                "media_resolution": "high",
                "thinking_level": thinking,
                "thinking_budget": None,
            }
        }

    ingestion_cfg: Dict[str, Any] = {
        "ingestion": {
            "execution": {
                "overwrite": False,
                "from_stage": None,
                "save_llm_history": False,
                "concurrency": {"max_documents": 1, "max_requests_per_document": 2},
                "use_inline_pdf": True,
                "merge_t3_t4": True,
                "use_batch_api": False,
                "silent_error_guard": True,
                "adaptive_table_thinking": True,
                "parse_visuals_subdir": "04_parse_visuals_n1",
            },
            "api_client": {"timeout": 30, "max_retries": 1, "retry_delay": 0.0},
            "stages": {
                "parse_text": _stage_model(1.0, 32768, "low"),
                "classify": {"render_page_max_size": 768, **_stage_model(1.0, 16384, "low")},
                "localize": {"page_dpi": 150, **_stage_model(0.0, 16384, "low")},
                "crop": {
                    "padding_ratio": 0.05,
                    "base_dpi": 150,
                    "upscale": {"enabled": True, "min_long_side_px": 1000, "max_dpi": 600},
                },
                "decompose": _stage_model(0.0, 32768, "medium"),
                "parse_visuals": {
                    "table": _stage_model(0.0, 32768, "medium"),
                    "chart": _stage_model(0.0, 32768, "medium"),
                    "molecule": {
                        **_stage_model(0.0, 32768, "medium"),
                        "validation": {
                            "validate_rdkit": True,
                            "enable_ocsr_oracle": True,
                            "max_retries": 1,
                        },
                    },
                },
            },
        }
    }
    if extra_ingestion:
        _deep_merge(ingestion_cfg, extra_ingestion)

    extraction_cfg: Dict[str, Any] = {
        "extraction": {
            "execution": {
                "max_tool_iterations": 5,
                "enable_cache": False,
                "save_llm_history": False,
                "structured_output_batch_size": 0,
                "max_structured_output_batches": 10,
                "agent_thinking_level": "low",
                "enable_record_dedup": True,
            },
            "api_client": {"timeout": 30, "max_retries": 1, "rate_limit_delay": 0.0},
            "model": {
                "provider": "gemini",
                "model": "gemini-3.8-flash",
                "temperature": 0.0,
                "top_p": 0.95,
                "gemini": {
                    "max_output_tokens": 65536,
                    "thinking_level": "medium",
                    "thinking_budget": None,
                },
            },
        }
    }
    if extra_extraction:
        _deep_merge(extraction_cfg, extra_extraction)

    semopt_cfg: Dict[str, Any] = {
        "semantic_optimization": {
            "execution": {
                "use_split": "train",
                "val_split": "val",
                "f1_threshold": 0.98,
                "initial_docs": 2,
                "step_size": 2,
                "row_batch_size": 5,
                "max_rows_per_doc": 20,
                "harmonize_prompt": True,
                "min_enum_doc_support": 4,
                "pareto_regression_threshold": 0.01,
                "enable_semantic_judge": False,
                "residual_enabled": True,
                "residual_fallback_threshold": 0.35,
                "residual_skip_f1": 0.98,
                "residual_max_examples_per_sig": 3,
                "residual_max_fn_rows": 8,
                "residual_max_fp_rows": 10,
                "max_tool_iterations": 5,
                "artifacts_dir": str(data_dir / "interim" / "semantic_optimization"),
                "resume": False,
                "interactive": False,
                "corrected_gt_file": str(
                    data_dir / "interim" / "semantic_optimization" / "ground_truth_corrected.csv"
                ),
                "enable_cache": False,
                "save_llm_history": False,
            },
            "api_client": {"timeout": 30, "max_retries": 1, "rate_limit_delay": 0.0},
            "model": {
                "provider": "api",
                "model": "mock-teacher",
                "temperature": 0.3,
                "top_p": 0.9,
                "api": {"max_tokens": 16384, "base_url": "http://127.0.0.1:1/v1"},
            },
            "tier_4a_model": None,
        }
    }
    if extra_semopt:
        _deep_merge(semopt_cfg, extra_semopt)

    syntopt_cfg: Dict[str, Any] = {
        "syntactic_optimization": {
            "total_load": 4,
            "train_split": 2,
            "num_candidates": 2,
            "num_trials": 2,
            "max_bootstrapped_demos": 0,
            "max_labeled_demos": 1,
            "minibatch": False,
            "minibatch_size": 2,
            "view_data_batch_size": 1,
            "metric_threshold": 1.0,
            "init_temperature": 1.0,
            "random_seed": 42,
            "enable_cache": False,
            "verbose": False,
            "max_errors": 3,
            "save_llm_history": False,
            "enable_semantic_judge": False,
            "llm": {
                "student": {
                    "provider": "gemini",
                    "model": "gemini-3.8-flash",
                    "temperature": 0.0,
                    "top_p": 0.95,
                    "enable_cache": False,
                    "timeout": 30,
                    "rate_limit_delay": 0.0,
                    "max_retries": 1,
                    "gemini": {"max_output_tokens": 65536, "thinking_level": "medium"},
                },
                "teacher": {
                    "provider": "api",
                    "model": "mock-teacher",
                    "temperature": 0.3,
                    "top_p": 0.9,
                    "enable_cache": False,
                    "timeout": 30,
                    "rate_limit_delay": 0.0,
                    "max_retries": 1,
                    "api": {"max_tokens": 16384, "base_url": "http://127.0.0.1:1/v1"},
                },
            },
        }
    }
    if extra_syntopt:
        _deep_merge(syntopt_cfg, extra_syntopt)

    (config_dir / "core.yaml").write_text(
        yaml.safe_dump(core_cfg, sort_keys=False), encoding="utf-8"
    )
    (config_dir / "ingestion.yaml").write_text(
        yaml.safe_dump(ingestion_cfg, sort_keys=False), encoding="utf-8"
    )
    (config_dir / "extraction.yaml").write_text(
        yaml.safe_dump(extraction_cfg, sort_keys=False), encoding="utf-8"
    )
    (config_dir / "semantic_optimization.yaml").write_text(
        yaml.safe_dump(semopt_cfg, sort_keys=False), encoding="utf-8"
    )
    (config_dir / "syntactic_optimization.yaml").write_text(
        yaml.safe_dump(syntopt_cfg, sort_keys=False), encoding="utf-8"
    )
    return config_dir


def build_synthetic_dataset(
    tmp_path: Path,
    dataset_name: str = "synth_ds",
    num_docs: int = 6,
    *,
    fields: Optional[Mapping[str, Any]] = None,
    rows_by_doc: Optional[Mapping[str, List[Dict[str, Any]]]] = None,
    splits: Optional[Mapping[str, List[str]]] = None,
    include_pdfs: bool = True,
    include_ingested_md: bool = True,
    include_extracted_json: bool = False,
    visual_domain_profile: Optional[Union[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Create a complete synthetic dataset workspace under ``tmp_path/data/datasets/<name>``."""
    dataset_root = tmp_path / "data" / "datasets" / dataset_name
    pdf_dir = dataset_root / "pdf"
    gt_dir = dataset_root / "ground_truth"
    sampling_dir = dataset_root / "sampling"
    ingestion_dir = tmp_path / "data" / "interim" / dataset_name / "ingestion"
    extracted_dir = tmp_path / "data" / "processed" / dataset_name / "extracted"

    for d in (pdf_dir, gt_dir, sampling_dir, ingestion_dir, extracted_dir):
        d.mkdir(parents=True, exist_ok=True)

    doc_ids = [f"doc_{i + 1:02d}" for i in range(num_docs)]

    if fields is None:
        schema_spec = {
            "fields": {
                "record_id": {"type": "str", "required": False},
                "entity_label": {"type": "str", "required": False},
                "value": {"type": "str", "required": False},
                "unit": {"type": "str", "required": False},
            },
            "compare_fields": ["record_id", "entity_label", "value", "unit"],
        }
    elif "fields" in fields and "compare_fields" in fields:
        schema_spec = dict(fields)
    else:
        field_dict = {k: dict(v) for k, v in fields.items()}
        schema_spec = {"fields": field_dict, "compare_fields": list(field_dict.keys())}

    schema_path = dataset_root / "schema.yaml"
    schema_path.write_text(
        render_schema_yaml(
            dataset_name,
            schema_spec,
            visual_domain_profile=visual_domain_profile,
        ),
        encoding="utf-8",
    )

    baseline_path = dataset_root / "baseline_instruction.txt"
    baseline_path.write_text(
        f"Extract all structured records for dataset '{dataset_name}'.",
        encoding="utf-8",
    )

    if splits is None:
        if num_docs >= 6:
            n_train = num_docs - 2
            n_val = 1
            splits_dict = {
                "train": doc_ids[:n_train],
                "val": doc_ids[n_train : n_train + n_val],
                "test": doc_ids[n_train + n_val :],
            }
        elif num_docs >= 3:
            splits_dict = {
                "train": doc_ids[:-2],
                "val": [doc_ids[-2]],
                "test": [doc_ids[-1]],
            }
        else:
            splits_dict = {"train": doc_ids, "val": doc_ids[:1], "test": doc_ids[:1]}
    else:
        splits_dict = {k: list(v) for k, v in splits.items()}

    splits_path = sampling_dir / "splits.json"
    splits_path.write_text(json.dumps(splits_dict, indent=2), encoding="utf-8")

    gt_rows: List[Dict[str, Any]] = []
    field_names = list(schema_spec["fields"].keys())

    for doc_idx, doc_id in enumerate(doc_ids, 1):
        if rows_by_doc is not None and doc_id in rows_by_doc:
            doc_rows = list(rows_by_doc[doc_id])
        else:
            default_row: Dict[str, Any] = {}
            for fname, fmeta in schema_spec["fields"].items():
                ftype = str(fmeta.get("type", "str"))
                if fname == "record_id":
                    default_row[fname] = f"R{doc_idx:02d}"
                elif fname == "entity_label":
                    default_row[fname] = f"Entity_{doc_idx:02d}"
                elif fname in ("value", "metric_a_value", "metric_b_value"):
                    default_row[fname] = f"{doc_idx * 10}.0"
                elif fname in ("unit", "metric_a_unit", "metric_b_unit"):
                    default_row[fname] = "mg/L"
                elif ftype.startswith("list[SubRecord]"):
                    default_row[fname] = json.dumps([{"channel": "c1", "reading": float(doc_idx)}])
                elif ftype.startswith("list["):
                    default_row[fname] = json.dumps([f"tag_{doc_idx}"])
                elif ftype.startswith("dict["):
                    default_row[fname] = json.dumps({"T": 25.0 + doc_idx})
                elif ftype in ("float", "number"):
                    default_row[fname] = float(doc_idx)
                elif ftype in ("int", "integer"):
                    default_row[fname] = doc_idx
                elif ftype in ("bool", "boolean"):
                    default_row[fname] = True
                else:
                    default_row[fname] = f"val_{doc_id}_{fname}"
            doc_rows = [default_row]

        for row in doc_rows:
            gt_row = {"pdf": f"{doc_id}.pdf"}
            for fname in field_names:
                gt_row[fname] = row.get(fname)
            gt_rows.append(gt_row)

        if include_pdfs:
            build_synthetic_pdf(
                pdf_dir / f"{doc_id}.pdf",
                [f"Document {doc_id}\nSynthetic scientific report #{doc_idx}."],
            )

        if include_ingested_md:
            doc_ing_dir = ingestion_dir / doc_id
            doc_ing_dir.mkdir(parents=True, exist_ok=True)
            md_body = (
                f"<!-- document_id: {doc_id} -->\n\n"
                f"# {doc_id}\n\n"
                f"Records: {json.dumps(doc_rows, ensure_ascii=False)}\n"
            )
            (doc_ing_dir / f"{doc_id}.md").write_text(md_body, encoding="utf-8")

        if include_extracted_json:
            (extracted_dir / f"{doc_id}.json").write_text(
                json.dumps({"extraction": {"records": doc_rows}}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    gt_path = gt_dir / "ground_truth.csv"
    pd.DataFrame(gt_rows).to_csv(gt_path, index=False)

    return {
        "dataset_name": dataset_name,
        "dataset_root": dataset_root,
        "pdf_dir": pdf_dir,
        "gt_path": gt_path,
        "splits_path": splits_path,
        "schema_path": schema_path,
        "baseline_path": baseline_path,
        "ingestion_dir": ingestion_dir,
        "extracted_dir": extracted_dir,
        "doc_ids": doc_ids,
        "splits": splits_dict,
    }


@pytest.fixture
def synthetic_pdf_builder() -> Callable[..., Path]:
    """Fixture returning ``build_synthetic_pdf``."""
    return build_synthetic_pdf


@pytest.fixture
def isolated_config_builder(tmp_path: Path) -> Callable[..., Path]:
    """Fixture returning a builder bound to ``tmp_path`` for modular configs."""

    def _build(**kwargs: Any) -> Path:
        return build_isolated_config_dir(tmp_path, **kwargs)

    return _build


@pytest.fixture
def wide_schema_builder() -> Callable[..., Dict[str, Any]]:
    """Fixture returning ``make_wide_schema_fields``."""
    return make_wide_schema_fields


@pytest.fixture
def synthetic_dataset_builder(tmp_path: Path) -> Callable[..., Dict[str, Any]]:
    """Fixture returning a builder bound to ``tmp_path`` for synthetic datasets."""

    def _build(**kwargs: Any) -> Dict[str, Any]:
        return build_synthetic_dataset(tmp_path, **kwargs)

    return _build


__all__ = [
    "FakeChatModel",
    "FakeGenAISDKClient",
    "FakeGeminiClient",
    "FakeOpsinController",
    "FakePredictFactory",
    "FakeREClient",
    "PROTECTED_AGENT_PATH",
    "PROTECTED_AGENT_REL_PATH",
    "PROTECTED_AGENT_SHA256",
    "REPO_ROOT",
    "StubJudgeLLM",
    "assert_protected_agent_untouched",
    "build_isolated_config_dir",
    "build_synthetic_dataset",
    "build_synthetic_pdf",
    "compute_file_sha256",
    "dspy_predict_router",
    "fake_gemini_client_factory",
    "fake_lm",
    "fake_py2opsin",
    "fake_re_client_factory",
    "install_fake_py2opsin",
    "isolated_config_builder",
    "make_dspy_predict_router",
    "make_fake_chat_model",
    "make_fake_gemini_client",
    "make_fake_lm",
    "make_fake_re_client",
    "make_wide_schema_fields",
    "render_schema_yaml",
    "stub_judge_llm",
    "synthetic_dataset_builder",
    "synthetic_pdf_builder",
    "verify_protected_agent_untouched",
    "wide_schema_builder",
]
