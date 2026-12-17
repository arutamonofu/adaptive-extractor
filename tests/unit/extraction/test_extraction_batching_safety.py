"""Regression tests for safe extraction batching, truncation detection, and merging."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator, List, Optional
from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import BaseModel, ConfigDict, Field

from ae.core.llm.history_logger import LLMHistoryRecorder
from ae.extraction.graph import (
    EntityManifest,
    ExtractionGraph,
    _is_truncation_finish_reason,
)


class _BatchRec(BaseModel):
    record_id: str
    entity_label: str
    value: str
    unit: str = "mM"


class _BatchOut(BaseModel):
    records: List[_BatchRec] = Field(default_factory=list)


def _make_record(idx: int) -> dict[str, str]:
    return {
        "record_id": f"R{idx:02d}",
        "entity_label": f"E{idx:02d}",
        "value": str(idx),
        "unit": "mM",
    }


class _TruncatingStreamChatModel(BaseChatModel):
    """Real BaseChatModel returning truncated JSON with MAX_TOKENS first, then full batches."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = "fake-truncating"
    responses: List[tuple[str, str]]
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "fake-truncating"

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        return self | PydanticOutputParser(pydantic_object=schema)

    def _next_response(self) -> tuple[str, str]:
        if self.call_count >= len(self.responses):
            return json.dumps({"records": []}), "STOP"
        text, finish_reason = self.responses[self.call_count]
        self.call_count += 1
        return text, finish_reason

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        text, finish_reason = self._next_response()
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content=text,
                        response_metadata={"finish_reason": finish_reason},
                    ),
                    generation_info={"finish_reason": finish_reason},
                )
            ]
        )

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        text, finish_reason = self._next_response()
        chunk_size = max(1, len(text) // 3)
        for start in range(0, len(text), chunk_size):
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=text[start : start + chunk_size]),
                generation_info={},
            )
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                response_metadata={"finish_reason": finish_reason},
            ),
            generation_info={"finish_reason": finish_reason},
        )


@pytest.mark.parametrize("use_history_recorder", [False, True])
@pytest.mark.unit
def test_reactive_fallback_from_streaming_max_tokens_restores_all_records(
    tmp_path: Path,
    use_history_recorder: bool,
) -> None:
    all_records = [_make_record(i) for i in range(25)]
    truncated_text = (
        '{"records":['
        + ",".join(json.dumps(r) for r in all_records[:3])
        + ',{"record_id":"R03"'
    )
    responses = [
        (truncated_text, "MAX_TOKENS"),
        (json.dumps({"records": all_records[:20]}), "STOP"),
        (json.dumps({"records": all_records[20:]}), "STOP"),
        (json.dumps({"records": []}), "STOP"),
    ]
    llm = _TruncatingStreamChatModel(responses=responses)
    recorder = LLMHistoryRecorder() if use_history_recorder else None

    graph = ExtractionGraph(
        llm=llm,
        output_model=_BatchOut,
        ingestion_dir=tmp_path,
        max_tool_iterations=0,
        structured_output_batch_size=0,
        max_retries=2,
        retry_delay=0.0,
        use_streaming=True,
        enable_sanity_checks=False,
        history_recorder=recorder,
    )
    res = graph.run("Dense document with 25 records.", doc_id="doc_trunc_stream")

    records = res["extracted_data"].records
    assert [r.record_id for r in records] == [r["record_id"] for r in all_records]
    assert len({r.record_id for r in records}) == 25
    # Single truncated call + 20-record batch + 5-record batch + empty completion probe.
    assert llm.call_count == 4
    if recorder is not None:
        finish_reasons = [entry.get("finish_reason") for entry in recorder._buffer]
        assert "MAX_TOKENS" in finish_reasons


@pytest.mark.unit
def test_manifest_first_batching_dense_65_records_uses_four_batches(
    tmp_path: Path,
) -> None:
    total = 65
    entities = [f"Compound_{i:02d}" for i in range(total)]
    doc_lines = [f"{entity} value={i}" for i, entity in enumerate(entities)]
    document_text = "Dense document.\n" + "\n".join(doc_lines)
    chunk_calls: list[list[str]] = []

    class _ManifestMockStructured:
        def __init__(self, schema: Any) -> None:
            self.schema = schema

        def invoke(self, messages: Any) -> Any:
            last_text = str(messages[-1].content)
            if self.schema is EntityManifest:
                return EntityManifest(entities=list(entities))
            match = re.search(r"target entities \(batch \d+\): \[([^\]]*)\]", last_text)
            assert match is not None, last_text
            batch_entities = [part.strip() for part in match.group(1).split(",") if part.strip()]
            chunk_calls.append(batch_entities)
            payload = []
            for entity in batch_entities:
                idx = int(entity.split("_")[1])
                payload.append(
                    {
                        "record_id": entity,
                        "entity_label": entity,
                        "value": str(idx),
                        "unit": "mM",
                        "source_evidence": f"{entity} value={idx}",
                    }
                )
            return self.schema.model_validate({"records": payload})

    llm = MagicMock()
    llm.with_structured_output.side_effect = lambda schema: _ManifestMockStructured(schema)

    graph = ExtractionGraph(
        llm=llm,
        output_model=_BatchOut,
        ingestion_dir=tmp_path,
        max_tool_iterations=0,
        manifest_first_batching=True,
        manifest_batch_size=20,
        enable_source_tracking=True,
        source_tracking_policy="warn",
        enable_sanity_checks=False,
        retry_delay=0.0,
    )
    res = graph.run(document_text, doc_id="doc_manifest_65")

    assert len(chunk_calls) == 4
    assert [len(chunk) for chunk in chunk_calls] == [20, 20, 20, 5]
    records = res["extracted_data"].records
    assert len(records) == total
    assert [r.record_id for r in records] == entities
    assert len({r.record_id for r in records}) == total

    report = graph.get_last_source_tracking("doc_manifest_65")
    assert report is not None
    assert report["total_records"] == total
    assert report["grounded_count"] == total
    assert [d["index"] for d in report["details"]] == list(range(total))
    assert [d["evidence"] for d in report["details"]] == doc_lines


@pytest.mark.unit
def test_preventive_batching_small_doc_uses_single_llm_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    records = [_BatchRec(**_make_record(i)) for i in range(5)]
    llm = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = _BatchOut(records=records)
    llm.with_structured_output.return_value = structured

    graph = ExtractionGraph(
        llm=llm,
        output_model=_BatchOut,
        ingestion_dir=tmp_path,
        max_tool_iterations=0,
        structured_output_batch_size=20,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    res = graph.run("Small document with 5 records.", doc_id="doc_small_preventive")

    assert [r.record_id for r in res["extracted_data"].records] == [r.record_id for r in records]
    assert structured.invoke.call_count == 1


@pytest.mark.unit
def test_preventive_reactive_batching_dense_65_records_uses_four_batches(
    tmp_path: Path,
) -> None:
    all_records = [_BatchRec(**_make_record(i)) for i in range(65)]
    llm = MagicMock()
    structured = MagicMock()
    structured.invoke.side_effect = [
        _BatchOut(records=all_records[0:20]),
        _BatchOut(records=all_records[20:40]),
        _BatchOut(records=all_records[40:60]),
        _BatchOut(records=all_records[60:65]),
    ]
    llm.with_structured_output.return_value = structured

    graph = ExtractionGraph(
        llm=llm,
        output_model=_BatchOut,
        ingestion_dir=tmp_path,
        max_tool_iterations=0,
        structured_output_batch_size=20,
        max_structured_output_batches=10,
        retry_delay=0.0,
        enable_sanity_checks=False,
    )
    res = graph.run("Dense document with 65 records.", doc_id="doc_dense_preventive")

    records = res["extracted_data"].records
    assert structured.invoke.call_count == 4
    assert len(records) == 65
    assert [r.record_id for r in records] == [r.record_id for r in all_records]
    assert len({r.record_id for r in records}) == 65


@pytest.mark.unit
def test_batch_seam_dedup_preserves_source_tracking_alignment(tmp_path: Path) -> None:
    document_text = (
        "Compound_A value=1. Compound_B value=2. Compound_C value=3."
    )
    calls: list[int] = []

    class _SeamMockStructured:
        def __init__(self, schema: Any) -> None:
            self.schema = schema

        def invoke(self, messages: Any) -> Any:
            calls.append(1)
            if len(calls) == 1:
                payload = [
                    {
                        "record_id": "A",
                        "entity_label": "A",
                        "value": "1",
                        "unit": "mM",
                        "source_evidence": "Compound_A value=1",
                    },
                    {
                        "record_id": "B",
                        "entity_label": "B",
                        "value": "2",
                        "unit": "mM",
                        "source_evidence": "Compound_B value=2",
                    },
                ]
            elif len(calls) == 2:
                payload = [
                    {
                        "record_id": "A",
                        "entity_label": "A",
                        "value": "1",
                        "unit": "mM",
                        "source_evidence": "Compound_A value=1",
                    },
                    {
                        "record_id": "C",
                        "entity_label": "C",
                        "value": "3",
                        "unit": "mM",
                        "source_evidence": "Compound_C value=3",
                    },
                ]
            else:
                payload = []
            return self.schema.model_validate({"records": payload})

    llm = MagicMock()
    llm.with_structured_output.side_effect = lambda schema: _SeamMockStructured(schema)

    graph = ExtractionGraph(
        llm=llm,
        output_model=_BatchOut,
        ingestion_dir=tmp_path,
        max_tool_iterations=0,
        structured_output_batch_size=2,
        enable_source_tracking=True,
        source_tracking_policy="warn",
        enable_sanity_checks=False,
        retry_delay=0.0,
    )
    res = graph.run(document_text, doc_id="doc_seam")

    records = res["extracted_data"].records
    assert [r.record_id for r in records] == ["A", "B", "C"]
    report = graph.get_last_source_tracking("doc_seam")
    assert report is not None
    assert report["total_records"] == 3
    assert [d["index"] for d in report["details"]] == [0, 1, 2]
    assert [d["evidence"] for d in report["details"]] == [
        "Compound_A value=1",
        "Compound_B value=2",
        "Compound_C value=3",
    ]


@pytest.mark.unit
def test_truncation_finish_reason_normalization_supports_enum_and_sequences() -> None:
    class _FinishReasonEnum:
        name = "MAX_TOKENS"

    assert _is_truncation_finish_reason(_FinishReasonEnum()) is True
    assert _is_truncation_finish_reason(["STOP", "MAX_TOKENS"]) is True
    assert _is_truncation_finish_reason("FinishReason.MAX_TOKENS") is True
    assert _is_truncation_finish_reason("STOP") is False
