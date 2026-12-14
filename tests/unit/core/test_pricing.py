"""Tests for the unified LLM pricing registry and cost accumulation."""

from types import SimpleNamespace

import pytest

from ae.core.llm.history_logger import (
    ExtractionHistoryCallbackHandler,
    LLMHistoryRecorder,
    extraction_log_context,
)
from ae.core.llm.pricing import (
    MODEL_PRICING,
    compute_usage_cost,
    extract_usage_tokens,
    is_reasoning_included_in_output,
    lookup_model_pricing,
    summarize_cost_entries,
)


@pytest.mark.unit
class TestLookupModelPricing:
    """Model id -> per-1M-token pricing resolution."""

    def test_exact_model_id(self) -> None:
        pricing = lookup_model_pricing("gemini-3.8-flash")
        assert pricing["input"] == pytest.approx(0.75)
        assert pricing["output"] == pytest.approx(3.75)
        assert pricing["cache_read"] == pytest.approx(0.075)

    def test_bare_gemini_name_resolves_before_google_prefixed_alias(self) -> None:
        # Both keys exist with different prices; exact match must win.
        assert MODEL_PRICING["gemini-3.8-flash"]["input"] == pytest.approx(0.75)
        assert MODEL_PRICING["google/gemini-3.8-flash"]["input"] == pytest.approx(0.825)
        assert lookup_model_pricing("gemini-3.8-flash")["input"] == pytest.approx(0.75)

    def test_provider_prefixed_and_case_insensitive_forms(self) -> None:
        assert lookup_model_pricing("anthropic/claude-haiku-5.5")["input"] == pytest.approx(0.1)
        assert lookup_model_pricing("Anthropic/Claude-Haiku-5.5")["input"] == pytest.approx(0.1)

    def test_bare_tail_does_not_resolve_foreign_provider_prefix(self) -> None:
        # Only Google-prefixed aliases are synthesized; other providers need the prefix.
        assert lookup_model_pricing("claude-haiku-5.5")["input"] == pytest.approx(0.0)

    def test_unknown_model_returns_zero_fallback(self) -> None:
        assert lookup_model_pricing("totally/unknown-model") == {
            "input": 0.0,
            "output": 0.0,
            "cache_read": 0.0,
        }

    def test_empty_and_non_string_models(self) -> None:
        for value in (None, "", "   ", 123):
            assert lookup_model_pricing(value)["input"] == pytest.approx(0.0)  # type: ignore[arg-type]

    def test_custom_default_pricing(self) -> None:
        pricing = lookup_model_pricing(
            "unknown-model", default_pricing={"input": 1.0, "output": 2.0, "cache_read": 0.5}
        )
        assert pricing == {"input": 1.0, "output": 2.0, "cache_read": 0.5}

    def test_returned_dict_is_a_copy(self) -> None:
        pricing = lookup_model_pricing("gemini-3.8-flash")
        pricing["input"] = 999.0
        assert MODEL_PRICING["gemini-3.8-flash"]["input"] == pytest.approx(0.75)


@pytest.mark.unit
class TestExtractUsageTokens:
    """Token normalization across LangChain/OpenRouter/Gemini payload shapes."""

    def test_none_usage(self) -> None:
        assert extract_usage_tokens(None) == {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "provider_cost": None,
            "cost": None,
        }

    def test_openrouter_dict_with_details(self) -> None:
        tokens = extract_usage_tokens(
            {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
                "prompt_tokens_details": {"cached_tokens": 10},
                "completion_tokens_details": {"reasoning_tokens": 20},
                "cost": 0.004,
            }
        )
        assert tokens["prompt_tokens"] == 100
        assert tokens["completion_tokens"] == 50
        assert tokens["cached_tokens"] == 10
        assert tokens["reasoning_tokens"] == 20
        assert tokens["total_tokens"] == 150
        assert tokens["cost"] == pytest.approx(0.004)

    def test_gemini_attribute_style(self) -> None:
        usage = SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=50,
            cached_content_token_count=10,
            thoughts_token_count=20,
            total_token_count=170,
        )
        tokens = extract_usage_tokens(usage)
        assert tokens["prompt_tokens"] == 100
        assert tokens["completion_tokens"] == 50
        assert tokens["cached_tokens"] == 10
        assert tokens["reasoning_tokens"] == 20
        assert tokens["total_tokens"] == 170

    def test_total_tokens_derived_when_missing(self) -> None:
        tokens = extract_usage_tokens({"prompt_tokens": 7, "completion_tokens": 3})
        assert tokens["total_tokens"] == 10

    def test_input_output_alias_keys(self) -> None:
        tokens = extract_usage_tokens({"input_tokens": 11, "output_tokens": 5})
        assert tokens["prompt_tokens"] == 11
        assert tokens["completion_tokens"] == 5

    def test_provider_cost_is_preserved(self) -> None:
        tokens = extract_usage_tokens({"prompt_tokens": 1, "provider_cost": 0.02})
        assert tokens["provider_cost"] == pytest.approx(0.02)

    def test_garbage_values_degrade_to_zero(self) -> None:
        tokens = extract_usage_tokens(
            {"prompt_tokens": "abc", "completion_tokens": None, "cached_tokens": object()}
        )
        assert tokens["prompt_tokens"] == 0
        assert tokens["completion_tokens"] == 0
        assert tokens["cached_tokens"] == 0


@pytest.mark.unit
class TestComputeUsageCost:
    """Per-call USD computation."""

    def test_gemini_flash_known_model_math(self) -> None:
        # 800 non-cached input @0.75 + 200 cached @0.075 + 500 output @3.75
        cost = compute_usage_cost(
            "gemini-3.8-flash",
            {"prompt_tokens": 1000, "completion_tokens": 500, "cached_tokens": 200},
        )
        assert cost == pytest.approx(0.00249)

    def test_reasoning_tokens_billed_separately_when_excluded_from_output(self) -> None:
        usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 500,
            "cached_tokens": 200,
            "reasoning_tokens": 200,
        }
        included = compute_usage_cost(
            "gemini-3.8-flash", usage, reasoning_included_in_output=True
        )
        separate = compute_usage_cost(
            "gemini-3.8-flash", usage, reasoning_included_in_output=False
        )
        assert included == pytest.approx(0.00249)
        assert separate == pytest.approx(0.00324)
        assert separate > included

    def test_provider_reported_cost_wins(self) -> None:
        cost = compute_usage_cost(
            "gemini-3.8-flash",
            {"prompt_tokens": 10, "completion_tokens": 5, "provider_cost": 0.5},
        )
        assert cost == pytest.approx(0.5)

    def test_explicit_cost_wins_without_provider_cost(self) -> None:
        cost = compute_usage_cost(
            "gemini-3.8-flash", {"prompt_tokens": 10, "completion_tokens": 5, "cost": 0.25}
        )
        assert cost == pytest.approx(0.25)

    def test_explicit_prices_override_registry(self) -> None:
        cost = compute_usage_cost(
            "unknown-model",
            {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
            input_price_per_1m=2.0,
            output_price_per_1m=10.0,
            cache_read_price_per_1m=0.0,
        )
        assert cost == pytest.approx(12.0)

    def test_default_pricing_fallback(self) -> None:
        cost = compute_usage_cost(
            "unknown-model",
            {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
            default_pricing={"input": 1.0, "output": 1.0, "cache_read": 0.5},
        )
        assert cost == pytest.approx(2.0)

    def test_zero_tokens_cost_nothing(self) -> None:
        assert compute_usage_cost("gemini-3.8-flash", {"prompt_tokens": 0,
                                                       "completion_tokens": 0}) == 0.0

    def test_unknown_model_without_fallback_costs_nothing(self) -> None:
        cost = compute_usage_cost(
            "unknown-model", {"prompt_tokens": 1000, "completion_tokens": 1000}
        )
        assert cost == 0.0

    def test_cache_read_price_falls_back_to_tenth_of_input(self) -> None:
        cost = compute_usage_cost(
            "unknown-model",
            {"prompt_tokens": 1000, "completion_tokens": 0, "cached_tokens": 1000},
            default_pricing={"input": 10.0, "output": 20.0},
        )
        # 1000 cached tokens at 10% of the input price
        assert cost == pytest.approx(1000 * 1.0 / 1_000_000.0)

    def test_negative_provider_cost_is_ignored(self) -> None:
        cost = compute_usage_cost(
            "gemini-3.8-flash",
            {"prompt_tokens": 1000, "completion_tokens": 0, "provider_cost": -5.0},
        )
        assert cost == pytest.approx(1000 * 0.75 / 1_000_000.0)


@pytest.mark.unit
class TestSummarizeCostEntries:
    """Aggregation over recorded history entries."""

    def test_mixed_entries(self) -> None:
        entries = [
            {
                "model": "gemini-3.8-flash",
                "provider": "openrouter",
                "doc_id": "doc_1",
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "cached_tokens": 200},
                "cost_usd": 0.00249,
            },
            {
                "model": "google/gemma-4-31b-it",
                "provider": "api",
                "doc_id": "doc_1",
                "usage": {"prompt_tokens": 1000, "completion_tokens": 1000},
            },
            {"doc_id": "doc_2", "cost_usd": 0.5},
            {"cost_usd": 0.1},
        ]
        summary = summarize_cost_entries(entries)
        assert summary["calls"] == 4
        assert summary["cost_usd_total"] == pytest.approx(0.60309)
        assert summary["doc_count"] == 2
        assert summary["cost_by_doc"]["doc_1"] == pytest.approx(0.00309)
        assert summary["cost_by_doc"]["doc_2"] == pytest.approx(0.5)
        assert summary["cost_usd_per_doc"] == pytest.approx(0.301545)
        assert summary["prompt_tokens"] == 2000
        assert summary["completion_tokens"] == 1500

    def test_gemini_reasoning_is_billed_as_output(self) -> None:
        summary = summarize_cost_entries(
            [
                {
                    "model": "gemini-3.8-flash",
                    "provider": "gemini",
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 1000,
                    },
                }
            ]
        )
        assert summary["cost_usd_total"] == pytest.approx(1000 * 3.75 / 1_000_000.0)

    def test_empty_and_invalid_entries(self) -> None:
        summary = summarize_cost_entries([])
        assert summary["cost_usd_total"] == 0.0
        assert summary["cost_usd_per_doc"] == 0.0
        assert summary["calls"] == 0
        assert summarize_cost_entries([None, "nope"])["calls"] == 0  # type: ignore[list-item]


@pytest.mark.unit
class TestRecorderCostAccounting:
    """LLMHistoryRecorder must surface real per-document billing."""

    def test_records_cost_and_tokens(self) -> None:
        recorder = LLMHistoryRecorder()
        recorder.record(
            {
                "model": "gemini-3.8-flash",
                "provider": "gemini",
                "doc_id": "doc_1",
                "usage": {
                    "prompt_tokens": 1000,
                    "completion_tokens": 500,
                    "cached_tokens": 200,
                },
            }
        )
        summary = recorder.get_cost_summary()
        assert summary["cost_usd_total"] == pytest.approx(0.00249)
        assert summary["cost_usd_per_doc"] == pytest.approx(0.00249)
        assert summary["doc_count"] == 1
        assert summary["calls"] == 1
        assert summary["prompt_tokens"] == 1000
        assert summary["completion_tokens"] == 500
        assert summary["cached_tokens"] == 200
        assert recorder.get_doc_cost("doc_1") == pytest.approx(0.00249)
        assert recorder.get_doc_cost("missing") == 0.0

    def test_precomputed_cost_usd_is_not_recomputed(self) -> None:
        recorder = LLMHistoryRecorder()
        recorder.record(
            {
                "model": "gemini-3.8-flash",
                "provider": "gemini",
                "doc_id": "doc_1",
                "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 0},
                "cost_usd": 0.25,
            }
        )
        assert recorder.get_cost_summary()["cost_usd_total"] == pytest.approx(0.25)

    def test_multiple_documents_aggregate(self) -> None:
        recorder = LLMHistoryRecorder()
        for doc_id, cost in (("doc_1", 0.1), ("doc_2", 0.3), ("doc_1", 0.1)):
            recorder.record({"doc_id": doc_id, "usage": {"prompt_tokens": 1}, "cost_usd": cost})
        summary = recorder.get_cost_summary()
        assert summary["cost_usd_total"] == pytest.approx(0.5)
        assert summary["doc_count"] == 2
        assert summary["cost_usd_per_doc"] == pytest.approx(0.25)
        assert summary["cost_by_doc"]["doc_1"] == pytest.approx(0.2)
        assert summary["tokens_by_doc"]["doc_1"]["prompt_tokens"] == 2
        assert summary["calls"] == 3

    def test_empty_recorder(self) -> None:
        summary = LLMHistoryRecorder().get_cost_summary()
        assert summary["cost_usd_total"] == 0.0
        assert summary["cost_usd_per_doc"] == 0.0
        assert summary["calls"] == 0


@pytest.mark.unit
class TestProviderBackwardCompatibility:
    """The provider module must keep re-exporting the shared registry."""

    def test_model_pricing_is_reexported(self) -> None:
        from ae.core.llm import pricing, provider

        assert provider.MODEL_PRICING is pricing.MODEL_PRICING


@pytest.mark.unit
class TestBillingRegressionFixes:
    (
        "Regression coverage for Gemini thinking tokens, free provider cost, and disabled history "
        "billing."
    )

    def test_gemini_reasoning_smaller_than_completion_still_billed(self) -> None:
        # Gemini returns candidates=1500, thoughts=500, total=2200 (separate reasoning)
        usage = {
            "prompt_tokens": 200,
            "completion_tokens": 1500,
            "reasoning_tokens": 500,
            "total_tokens": 2200,
        }
        assert is_reasoning_included_in_output("google_genai", usage) is False
        # Without total_tokens, provider still disambiguates Gemini vs OpenRouter
        assert (
            is_reasoning_included_in_output(
                "google_genai",
                {"prompt_tokens": 200, "completion_tokens": 1500, "reasoning_tokens": 500},
            )
            is False
        )
        assert (
            is_reasoning_included_in_output(
                "openrouter",
                {
                    "prompt_tokens": 200,
                    "completion_tokens": 1500,
                    "reasoning_tokens": 500,
                    "total_tokens": 1700,
                },
            )
            is True
        )

        # Summarize and recorder must both bill the 500 thinking tokens at output rate ($3.75/1M)
        expected = (200 * 0.75 + (1500 + 500) * 3.75) / 1_000_000.0
        summary = summarize_cost_entries(
            [{"model": "gemini-3.8-flash", "provider": "google_genai", "usage": dict(usage)}]
        )
        assert summary["cost_usd_total"] == pytest.approx(expected)

        rec = LLMHistoryRecorder()
        rec.record(
            {
                "model": "gemini-3.8-flash",
                "provider": "google_genai",
                "doc_id": "d1",
                "usage": dict(usage),
            }
        )
        assert rec.get_cost_summary()["cost_usd_total"] == pytest.approx(expected)

    def test_langchain_callback_bills_gemini_thinking_tokens(self) -> None:
        from uuid import uuid4

        from langchain_core.messages import AIMessage, HumanMessage
        from langchain_core.outputs import ChatGeneration, LLMResult

        rec = LLMHistoryRecorder()
        handler = ExtractionHistoryCallbackHandler(rec)
        run_id = uuid4()
        ai_msg = AIMessage(
            content="result",
            usage_metadata={
                "input_tokens": 1000,
                "output_tokens": 1500,
                "total_tokens": 3000,
                "output_token_details": {"reasoning": 500},
            },
        )
        with extraction_log_context(doc_id="doc_gem", stage="extract"):
            handler.on_chat_model_start(
                serialized={},
                messages=[[HumanMessage(content="go")]],
                run_id=run_id,
                invocation_params={"model": "gemini-3.8-flash"},
                metadata={"ls_provider": "google_genai", "ls_model_name": "gemini-3.8-flash"},
            )
            handler.on_llm_end(
                LLMResult(generations=[[ChatGeneration(message=ai_msg)]]),
                run_id=run_id,
            )

        expected = (1000 * 0.75 + (1500 + 500) * 3.75) / 1_000_000.0
        assert rec.get_doc_cost("doc_gem") == pytest.approx(expected)

    def test_provider_cost_zero_is_respected(self) -> None:
        cost = compute_usage_cost(
            "google/gemma-4-31b-it",
            {"prompt_tokens": 1000, "completion_tokens": 1000, "provider_cost": 0.0},
        )
        assert cost == 0.0

    def test_extract_usage_tokens_total_includes_gemini_thoughts(self) -> None:
        tokens = extract_usage_tokens(
            SimpleNamespace(
                prompt_token_count=100, candidates_token_count=200, thoughts_token_count=50
            )
        )
        assert tokens["total_tokens"] == 350

    def test_extraction_client_tracks_billing_when_history_disabled(self, tmp_path) -> None:
        from unittest.mock import patch

        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import AIMessage, HumanMessage
        from langchain_core.outputs import ChatGeneration, ChatResult

        from ae.core.config.optimization_settings import ExtractionConfig
        from ae.extraction.client import ExtractionClient

        class _MeteredFakeChat(BaseChatModel):
            @property
            def _llm_type(self) -> str:
                return "fake-metered"

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):  # noqa: ANN001, ANN003
                msg = AIMessage(
                    content="done",
                    usage_metadata={
                        "input_tokens": 1000,
                        "output_tokens": 500,
                        "total_tokens": 1500,
                    },
                    response_metadata={"model_name": "gemini-3.8-flash"},
                )
                return ChatResult(generations=[ChatGeneration(message=msg)])

        client = ExtractionClient(
            config=ExtractionConfig(
                execution={"save_llm_history": False},
                model={"provider": "gemini", "model": "gemini-3.8-flash"},
            )
        )
        assert client.history_recorder is None
        assert client.get_callback_handler() is None

        with patch("ae.extraction.client.create_chat_model") as mock_create:
            mock_create.side_effect = lambda cfg, callbacks=None, **kwargs: _MeteredFakeChat(
                callbacks=callbacks
            )
            chat = client.get_chat_model()
            with extraction_log_context(doc_id="doc_nobill_test", stage="extract"):
                chat.invoke([HumanMessage(content="extract")])

        expected = (1000 * 0.75 + 500 * 3.75) / 1_000_000.0
        assert client.get_doc_cost("doc_nobill_test") == pytest.approx(expected)
        assert client.get_cost_summary()["cost_usd_total"] == pytest.approx(expected)
        assert client.save_history(tmp_path, timestamp="x") == 0

    def test_configurable_model_spec_preserves_custom_client_settings(self, tmp_path) -> None:
        from ae.core.config.llm_settings import ConfigurableModelSpec
        from ae.core.config.settings import Settings

        spec = ConfigurableModelSpec(
            provider="api",
            model="google/gemma-4-31b-it",
            timeout=90,
            max_retries=2,
            rate_limit_delay=0.25,
            enable_cache=True,
            api={
                "base_url": "https://openrouter.ai/api/v1",
                "api_key": "sk-test",
                "max_tokens": 4096,
            },
        )
        settings = Settings.model_construct(
            version=1,
            semantic_judge=spec,
            llm=None,
            syntactic_optimization=None,
            openrouter_api_key=None,
            gemini_api_key=None,
        )
        resolved = settings.get_semantic_judge_llm_config()
        assert resolved is not None
        assert resolved.timeout == 90
        assert resolved.max_retries == 2
        assert resolved.rate_limit_delay == pytest.approx(0.25)
        assert resolved.enable_cache is True

    def test_bug047_prefixes_tags_clamping_sdk_objects_and_cache_write(self) -> None:
        # Prefixes (gemini/, models/) and :tag suffixes
        assert (
            lookup_model_pricing("gemini/gemini-2.5-pro") == MODEL_PRICING["google/gemini-2.5-pro"]
        )
        assert (
            lookup_model_pricing("models/gemini-2.5-pro") == MODEL_PRICING["google/gemini-2.5-pro"]
        )
        assert (
            lookup_model_pricing("google/gemini-2.5-pro:free")
            == MODEL_PRICING["google/gemini-2.5-pro"]
        )
        assert lookup_model_pricing("gemini/gemini-3.8-flash") == MODEL_PRICING["gemini-3.8-flash"]

        # Bool rejection, negative clamping, SDK object details
        sdk = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=40,
            prompt_tokens_details=SimpleNamespace(cached_tokens=25),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=10),
        )
        parsed = extract_usage_tokens(sdk)
        assert parsed["cached_tokens"] == 25
        assert parsed["reasoning_tokens"] == 10
        assert (
            extract_usage_tokens({"prompt_tokens": True, "cached_tokens": -5})["prompt_tokens"] == 0
        )
        assert (
            extract_usage_tokens({"prompt_tokens": True, "cached_tokens": -5})["cached_tokens"] == 0
        )

        # Clamped cached_tokens and non-finite provider_cost
        assert compute_usage_cost(
            "gemini-3.8-flash",
            {"prompt_tokens": 1000, "cached_tokens": 5000, "provider_cost": float("inf")},
        ) == pytest.approx(1000 * 0.075 / 1_000_000.0)

        # LangChain google_genai total_tokens=0 with output_token_details vs Gemini
        # thoughts_token_count
        assert (
            is_reasoning_included_in_output(
                "google_genai",
                {
                    "input_tokens": 100,
                    "output_tokens": 826,
                    "total_tokens": 0,
                    "output_token_details": {"reasoning": 777},
                },
            )
            is True
        )
        assert (
            is_reasoning_included_in_output(
                "google_genai",
                {
                    "prompt_token_count": 100,
                    "candidates_token_count": 49,
                    "thoughts_token_count": 777,
                    "total_token_count": 0,
                },
            )
            is False
        )

        # cache_write pricing
        assert compute_usage_cost(
            "anthropic/claude-sonnet-4.6",
            {
                "prompt_tokens": 1000,
                "completion_tokens": 0,
                "cached_tokens": 200,
                "cache_write_tokens": 300,
            },
        ) == pytest.approx((500 * 3.0 + 200 * 0.3 + 300 * 3.75) / 1_000_000.0)

