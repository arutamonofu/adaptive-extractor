(
    "Unit tests for v2 Source Tracking, Manifest -> Bounded Batch, demo injection, and "
    "cross-provider keys."
)

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import dspy
import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field, SecretStr

from ae.core.config.llm_settings import (
    ApiConfig,
    ConfigurableModelSpec,
    GeminiInstanceConfig,
    StageApiClientConfig,
)
from ae.core.config.optimization_settings import ExtractionConfig, ExtractionExecutionConfig
from ae.extraction.agent import UniversalExtractor
from ae.extraction.client import ExtractionClient
from ae.extraction.graph import EntityManifest, ExtractionGraph, _record_dedup_key
from ae.extraction.manager import AgentManager
from ae.extraction.sanity import check_source_grounding


class _AssayRec(BaseModel):
    compound_id: str = Field(description="Identifier of compound")
    mic_ug_ml: float = Field(description="MIC value in ug/mL")


class _AssayOut(BaseModel):
    records: list[_AssayRec] = Field(default_factory=list)


class _AssaySig(dspy.Signature):
    """Extract antimicrobial assay measurements."""

    document_text: str = dspy.InputField()
    extracted_data: _AssayOut = dspy.OutputField()


@pytest.mark.unit
def test_check_source_grounding_variants() -> None:
    doc = (
        '<visual id="Table_1" type="table">\n'
        "Compound 1a showed MIC = 4 ug/mL against S. aureus.\n"
        "</visual>\n"
        "Compound 2b inhibited bacterial growth at 8 ug/mL."
    )
    recs = [
        _AssayRec(compound_id="1a", mic_ug_ml=4.0),
        _AssayRec(compound_id="2b", mic_ug_ml=8.0),
        _AssayRec(compound_id="9z", mic_ug_ml=99.0),
    ]
    evs = ["Table_1", "inhibited bacterial growth at 8 ug/mL", "completely invented moon citation"]

    rep = check_source_grounding(recs, evs, document_text=doc)
    assert rep["total_records"] == 3
    assert rep["grounded_count"] == 2
    assert rep["ungrounded_count"] == 1
    assert rep["ungrounded_indices"] == [2]


@pytest.mark.unit
def test_record_dedup_key_ignores_source_evidence() -> None:
    k1 = _record_dedup_key({"compound_id": "1a", "mic_ug_ml": 4.0, "source_evidence": "Table 1"})
    k2 = _record_dedup_key(
        {"compound_id": "1a", "mic_ug_ml": 4.0, "source_evidence": "page 3 text"}
    )
    assert k1 == k2


@pytest.mark.unit
def test_extraction_graph_source_tracking_strips_field_and_supports_repair(tmp_path: Path) -> None:
    doc = "<!-- document_id: doc_st -->\n\nCompound 1a exhibited MIC = 4 ug/mL in Table 1."

    calls: list[Any] = []

    class _FakeStructured:
        def __init__(self, schema: type[BaseModel]) -> None:
            self.schema = schema

        def invoke(self, messages: Any) -> Any:
            calls.append(self.schema)
            fields = self.schema.model_fields["records"]
            inner = fields.annotation.__args__[0]
            assert "source_evidence" in inner.model_fields
            if len(calls) == 1:
                return self.schema(
                    records=[
                        inner(
                            compound_id="1a",
                            mic_ug_ml=4.0,
                            source_evidence="completely fabricated non-existent text",
                        )
                    ]
                )
            return self.schema(
                records=[
                    inner(
                        compound_id="1a",
                        mic_ug_ml=4.0,
                        source_evidence="Compound 1a exhibited MIC = 4 ug/mL",
                    )
                ]
            )

    llm = MagicMock()
    llm.with_structured_output.side_effect = lambda schema: _FakeStructured(schema)

    graph = ExtractionGraph(
        llm=llm,
        output_model=_AssayOut,
        max_tool_iterations=0,
        ingestion_dir=tmp_path,
        max_retries=2,
        retry_delay=0.0,
        enable_source_tracking=True,
        source_tracking_policy="repair",
    )
    out = graph.run(document_text=doc, doc_id="doc_st")
    recs = out["extracted_data"].records
    assert len(recs) == 1
    assert isinstance(recs[0], _AssayRec)
    assert not hasattr(recs[0], "source_evidence")
    assert len(calls) == 2  # First failed source repair, second succeeded!
    report = graph.get_last_source_tracking("doc_st")
    assert report is not None
    assert report["grounded_count"] == 1
    assert report["ungrounded_count"] == 0


@pytest.mark.unit
def test_extraction_graph_manifest_first_batching_chunks_entities(tmp_path: Path) -> None:
    seen_instructions: list[str] = []

    class _MockModel:
        def __init__(self, schema: type[BaseModel]) -> None:
            self.schema = schema

        def invoke(self, messages: Any) -> Any:
            last_text = str(messages[-1].content)
            seen_instructions.append(last_text)
            if self.schema is EntityManifest:
                return EntityManifest(entities=["1a", "1b", "2a"])
            if "1a, 1b" in last_text:
                return _AssayOut(
                    records=[
                        _AssayRec(compound_id="1a", mic_ug_ml=2.0),
                        _AssayRec(compound_id="1b", mic_ug_ml=4.0),
                    ]
                )
            return _AssayOut(records=[_AssayRec(compound_id="2a", mic_ug_ml=8.0)])

    llm = MagicMock()
    llm.with_structured_output.side_effect = lambda schema: _MockModel(schema)

    graph = ExtractionGraph(
        llm=llm,
        output_model=_AssayOut,
        max_tool_iterations=0,
        ingestion_dir=tmp_path,
        manifest_first_batching=True,
        manifest_batch_size=2,
    )
    out = graph.run(
        document_text="<!-- document_id: doc_mb -->\n\nCompounds 1a, 1b, 2a.", doc_id="doc_mb"
    )
    assert [r.compound_id for r in out["extracted_data"].records] == ["1a", "1b", "2a"]
    assert len(seen_instructions) == 3  # 1 manifest call + 2 bounded batches (2 + 1)


@pytest.mark.unit
def test_demo_isolation_and_agent_distillation_persistence(tmp_path: Path) -> None:
    captured_agent_msgs: list[Any] = []
    llm = MagicMock()

    def _bind_tools(tools: Any, **kwargs: Any) -> Any:
        runner = MagicMock()

        def _invoke(msgs: Any) -> Any:
            captured_agent_msgs.append(msgs)
            return AIMessage(
                content="",
                tool_calls=[{"name": "finalize_evidence", "args": {"confirm": True}, "id": "1"}],
            )

        runner.invoke.side_effect = _invoke
        return runner

    llm.bind_tools.side_effect = _bind_tools

    graph = ExtractionGraph(
        llm=llm,
        output_model=_AssayOut,
        max_tool_iterations=2,
        ingestion_dir=tmp_path,
        tool_routing_demos=[{"cue": "Table mentions MIC", "action": "parse_visuals(['Table_1'])"}],
        extraction_demos=[
            {"input_snippet": "1a had MIC 4", "record": {"compound_id": "1a", "mic_ug_ml": 4.0}}
        ],
    )
    struct_msgs = graph._build_structured_messages(
        {"doc_id": "d1", "document_text": "Plain text", "system_instruction": "Sys"},
        "Extract.",
    )
    struct_text = "\n".join(str(m.content) for m in struct_msgs)
    assert "TOOL ROUTING EXAMPLES" not in struct_text
    assert "EXTRACTION EXAMPLES" in struct_text

    # UniversalExtractor save/load round-trip via AgentManager
    ext = UniversalExtractor(_AssaySig)
    ext.tool_routing_demos = [{"cue": "c", "action": "parse_visuals(['Table_1'])"}]
    ext.extraction_demos = [
        {"input_snippet": "x", "record": {"compound_id": "1a", "mic_ug_ml": 4.0}}
    ]
    ext.distilled_field_descriptions = {
        "compound_id": "Distilled compact compound identifier rule."
    }
    ext.distillation_metadata = {"optimizer": "distill", "best_val_score": 0.92}

    save_path = tmp_path / "distilled_agent.json"
    ext.save(save_path, write_meta=False)
    saved_json = json.loads(save_path.read_text(encoding="utf-8"))
    assert "_ae_distillation" in saved_json

    normalized = AgentManager(MagicMock())._normalize_agent_state(saved_json)
    assert "_ae_distillation" in normalized

    reloaded = UniversalExtractor(_AssaySig)
    reloaded.load(str(save_path))
    assert reloaded.tool_routing_demos == ext.tool_routing_demos
    assert reloaded.extraction_demos == ext.extraction_demos
    assert reloaded.distilled_field_descriptions == ext.distilled_field_descriptions


@pytest.mark.unit
def test_extraction_client_resolves_cross_provider_optional_api_keys(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")

    ext_cfg = ExtractionConfig(
        model=ConfigurableModelSpec(
            provider="api",
            model="deepseek/deepseek-v4.1-flash",
            api=ApiConfig(max_tokens=1024, api_key=SecretStr("or-secret")),
        ),
        execution=ExtractionExecutionConfig(
            agent_llm=ConfigurableModelSpec(
                provider="gemini",
                model="gemini-3.8-flash",
                gemini=GeminiInstanceConfig(max_output_tokens=1024),
            ),
        ),
        api_client=StageApiClientConfig(timeout=60, max_retries=1, rate_limit_delay=0.0),
    )
    client = ExtractionClient(ext_cfg)
    captured: list[Any] = []

    with patch(
        "ae.extraction.client.create_chat_model",
        side_effect=lambda cfg, **kw: captured.append(cfg) or MagicMock(),
    ):
        client.get_agent_chat_model()

    assert len(captured) == 1
    assert captured[0].provider == "gemini"
    assert captured[0].gemini.api_key.get_secret_value() == "gem-secret"


@pytest.mark.unit
def test_check_source_grounding_handles_table_and_scheme_separators() -> None:
    doc = "Results are listed in Table 1 and reaction Scheme 2 below."
    recs = [_AssayRec(compound_id="1a", mic_ug_ml=4.0), _AssayRec(compound_id="2b", mic_ug_ml=8.0)]
    rep = check_source_grounding(recs, ["Table_1", "Scheme_2"], document_text=doc)
    assert rep["grounded_count"] == 2
    assert rep["ungrounded_count"] == 0


@pytest.mark.unit
def test_manifest_batching_dedup_tracking_split_on_truncation_and_history(tmp_path: Path) -> None:
    from ae.core.llm.history_logger import LLMHistoryRecorder

    seen_chunks: list[str] = []
    call_count = 0

    class _SplitModel:
        def __init__(self, schema: type[BaseModel]) -> None:
            self.schema = schema

        def invoke(self, messages: Any) -> Any:
            nonlocal call_count
            call_count += 1
            last_text = str(messages[-1].content)
            if self.schema is EntityManifest:
                return EntityManifest(entities=["1a", "1b", "2a"])
            seen_chunks.append(last_text)
            if "[1a, 1b, 2a]" in last_text:
                raise RuntimeError("JSONDecodeError: Unterminated string (finish_reason=length)")
            inner = self.schema.model_fields["records"].annotation.__args__[0]
            if "[1a]" in last_text:
                return self.schema(
                    records=[
                        inner(compound_id="1a", mic_ug_ml=2.0, source_evidence="Compound 1a MIC 2")
                    ]
                )
            # Batch [1b, 2a] repeats 1a as duplicate plus real 1b (grounded) and 2a (ungrounded)
            return self.schema(
                records=[
                    inner(compound_id="1a", mic_ug_ml=2.0, source_evidence="Compound 1a MIC 2"),
                    inner(compound_id="1b", mic_ug_ml=4.0, source_evidence="Compound 1b MIC 4"),
                    inner(compound_id="2a", mic_ug_ml=8.0, source_evidence="totally bogus quote"),
                ]
            )

    llm = MagicMock()
    llm.with_structured_output.side_effect = lambda schema: _SplitModel(schema)
    rec = LLMHistoryRecorder()

    graph = ExtractionGraph(
        llm=llm,
        output_model=_AssayOut,
        max_tool_iterations=0,
        ingestion_dir=tmp_path,
        manifest_first_batching=True,
        manifest_batch_size=3,
        enable_source_tracking=True,
        source_tracking_policy="warn",
        history_recorder=rec,
        max_retries=0,
        retry_delay=0.0,
    )
    doc = "<!-- document_id: doc_split -->\n\nCompound 1a MIC 2. Compound 1b MIC 4."
    out = graph.run(document_text=doc, doc_id="doc_split")
    recs = out["extracted_data"].records
    assert [r.compound_id for r in recs] == ["1a", "1b", "2a"]
    # Truncation split [1a, 1b, 2a] into [1a] and [1b, 2a]
    assert any("[1a]" in txt for txt in seen_chunks)
    assert any("[1b, 2a]" in txt for txt in seen_chunks)

    # Deduplicated 1a must NOT inflate total_records above 3 or shift ungrounded_indices
    st = graph.get_last_source_tracking("doc_split")
    assert st is not None
    assert st["total_records"] == 3
    assert st["grounded_count"] == 2
    assert st["ungrounded_count"] == 1
    assert st["ungrounded_indices"] == [2]
    # Fallback history recorded for the two successful manifest batches (+1 error from split chunk)
    success_entries = [e for e in rec.get_entries() if e.get("status") == "success"]
    assert len(success_entries) == 2


@pytest.mark.unit
def test_agent_node_merges_tool_routing_demos_at_leading_system_message(tmp_path: Path) -> None:
    from langchain_core.messages import HumanMessage, SystemMessage

    captured_msgs: list[Any] = []
    llm = MagicMock()

    def _bind_tools(tools: Any, **kwargs: Any) -> Any:
        runner = MagicMock()

        def _invoke(msgs: Any) -> Any:
            captured_msgs.append(msgs)
            return AIMessage(
                content="", tool_calls=[{"name": "finalize_evidence", "args": {}, "id": "1"}]
            )

        runner.invoke.side_effect = _invoke
        return runner

    llm.bind_tools.side_effect = _bind_tools

    graph = ExtractionGraph(
        llm=llm,
        output_model=_AssayOut,
        max_tool_iterations=1,
        ingestion_dir=tmp_path,
        tool_routing_demos=[{"cue": "Table mentions MIC", "action": "parse_visuals(['Table_1'])"}],
    )
    orig_msgs = [SystemMessage(content="Base system rules"), HumanMessage(content="Doc body")]
    graph._agent_node(
        {
            "doc_id": "d1",
            "document_text": "Doc body",
            "system_instruction": "Base system rules",
            "messages": orig_msgs,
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
    )
    assert len(captured_msgs) == 1
    sent = captured_msgs[0]
    assert len(sent) == 2
    assert isinstance(sent[0], SystemMessage)
    assert "Base system rules" in sent[0].content
    assert "TOOL ROUTING EXAMPLES" in sent[0].content
    assert isinstance(sent[1], HumanMessage)
    # Must not mutate caller state messages
    assert "TOOL ROUTING EXAMPLES" not in orig_msgs[0].content


@pytest.mark.unit
def test_universal_extractor_propagates_used_tools() -> None:
    ext = UniversalExtractor(_AssaySig)
    fake_graph = MagicMock()
    fake_graph.run.return_value = {
        "extracted_data": _AssayOut(records=[_AssayRec(compound_id="1a", mic_ug_ml=4.0)]),
        "rationale": "ok",
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "parse_visuals", "args": {"visual_ids": ["Table_1"]}, "id": "t1"},
                    {"name": "finalize_evidence", "args": {}, "id": "t2"},
                ],
            )
        ],
        "completed_visuals": ["Figure_2"],
        "executed_tool_signatures": [
            ExtractionGraph._tool_call_signature("assemble_markush", {"compound": "1a"}),
            ExtractionGraph._tool_call_signature("finalize_evidence", {"confirm": True}),
        ],
    }
    ext._graph = fake_graph
    pred = ext.forward("<!-- document_id: d1 -->\n\ntext")
    assert pred.used_tools == [
        "parse_visuals",
        "parse_visuals:Table_1",
        "parse_visuals:Figure_2",
        "assemble_markush",
    ]
    assert not any('{"args"' in t for t in pred.used_tools)
