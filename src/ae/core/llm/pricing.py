"""Unified LLM pricing registry and token-usage cost calculation."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

MODEL_PRICING: Dict[str, Dict[str, float]] = {
    "anthropic/claude-3-5-sonnet": {"input": 3.0, "output": 15.0, "cache_read": 0.3},
    "anthropic/claude-3.5-sonnet": {"input": 3.0, "output": 15.0, "cache_read": 0.3},
    "anthropic/claude-3-sonnet": {"input": 3.0, "output": 15.0, "cache_read": 0.3},
    "anthropic/claude-sonnet-4.6": {
        "input": 3.0,
        "output": 15.0,
        "cache_read": 0.3,
        "cache_write": 3.75,
    },
    "anthropic/claude-sonnet-5.5": {
        "input": 2.0,
        "output": 10.0,
        "cache_read": 0.1,
        "cache_write": 2.5,
    },
    "anthropic/claude-haiku-5.5": {
        "input": 0.1,
        "output": 0.5,
        "cache_read": 0.01,
        "cache_write": 0.125,
    },
    "google/gemini-2.5-pro": {"input": 1.25, "output": 5.0, "cache_read": 0.125},
    "google/gemini-2.5-flash": {"input": 0.075, "output": 0.3, "cache_read": 0.0075},
    "gemini-3.8-flash": {"input": 0.75, "output": 3.75, "cache_read": 0.075},
    "google/gemini-3.8-flash": {"input": 0.825, "output": 4.125, "cache_read": 0.0825},
    "gemini-3.7-flash": {"input": 0.75, "output": 3.75, "cache_read": 0.075},
    "google/gemini-3.7-flash": {"input": 0.75, "output": 3.75, "cache_read": 0.075},
    "gemini-4-hydrogen": {"input": 1.5, "output": 7.5, "cache_read": 0.075},
    "google/gemini-4-hydrogen": {"input": 1.5, "output": 7.5, "cache_read": 0.075},
    "gemini-4-neon": {"input": 3.0, "output": 15.0, "cache_read": 0.15},
    "google/gemini-4-neon": {"input": 3.0, "output": 15.0, "cache_read": 0.15},
    "google/gemma-4-31b-it": {"input": 0.2, "output": 0.4, "cache_read": 0.2},
    "meta-llama/llama-3-70b-instruct": {"input": 0.59, "output": 0.79, "cache_read": 0.059},
    "deepseek/deepseek-chat": {"input": 0.14, "output": 0.28, "cache_read": 0.014},
    "deepseek/deepseek-v4.1-flash": {
        "input": 0.0498,
        "output": 0.1992,
        "cache_read": 0.000996,
    },
    "deepseek/deepseek-v4-pro": {"input": 0.9, "output": 1.5, "cache_read": 0.2},
    "openai/gpt-6-luna": {"input": 0.1, "output": 0.5, "cache_read": 0.01, "cache_write": 0.125},
    "openai/gpt-6.1-terra": {
        "input": 1.0,
        "output": 5.0,
        "cache_read": 0.05,
        "cache_write": 1.25,
    },
    "openai/gpt-6.1-sol": {"input": 2.0, "output": 10.0, "cache_read": 0.1, "cache_write": 2.5},
    "qwen/qwen3.8-flash": {"input": 0.15, "output": 0.47, "cache_read": 0.016},
    "qwen/qwen3-vl-235b-a22b-instruct": {"input": 0.21, "output": 1.9, "cache_read": 0.1},
    "qwen/qwen3.5-397b-a17b": {"input": 0.45, "output": 3.0, "cache_read": 0.22},
    "z-ai/glm-5.3-flash": {"input": 0.15, "output": 0.5, "cache_read": 0.03},
    "inclusionai/ling-3.0-flash-vl": {"input": 0.06, "output": 0.18, "cache_read": 0.012},
}


def _to_int(val: Any) -> int:
    if val is None or isinstance(val, bool):
        return 0
    try:
        return max(0, int(val))
    except (TypeError, ValueError, OverflowError):
        return 0


def _to_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
        return fval if math.isfinite(fval) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _obj_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_cache_write_tokens(usage: Any) -> int:
    if usage is None:
        return 0
    prompt_details = _obj_get(usage, "prompt_tokens_details") or _obj_get(
        usage, "input_token_details"
    )
    return _to_int(
        _obj_get(usage, "cache_write_tokens")
        or _obj_get(usage, "cache_creation_input_tokens")
        or _obj_get(prompt_details, "cache_write_tokens")
        or _obj_get(prompt_details, "cache_write")
        or _obj_get(prompt_details, "cache_creation")
    )


def lookup_model_pricing(
    model: Optional[str],
    *,
    default_pricing: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Resolve per-1M token pricing dictionary for a model identifier."""
    fallback = dict(default_pricing) if default_pricing is not None else {
        "input": 0.0,
        "output": 0.0,
        "cache_read": 0.0,
    }
    if not model or not isinstance(model, str):
        return fallback
    cleaned = model.strip()
    if not cleaned:
        return fallback

    no_tag = cleaned.rsplit(":", 1)[0].strip() if ":" in cleaned else ""
    candidates = [cleaned, cleaned.lower()]
    if no_tag and no_tag != cleaned:
        candidates.extend([no_tag, no_tag.lower()])

    variants = [cleaned] + ([no_tag] if no_tag and no_tag != cleaned else [])
    for variant in variants:
        if "/" in variant:
            prefix, tail = variant.split("/", 1)
            candidates.extend([tail, tail.lower()])
            if prefix.lower() in ("gemini", "models"):
                candidates.extend([f"google/{tail}", f"google/{tail.lower()}"])
        else:
            candidates.extend([f"google/{variant}", f"google/{variant.lower()}"])

    for cand in candidates:
        if cand in MODEL_PRICING:
            return dict(MODEL_PRICING[cand])
    return fallback


def extract_usage_tokens(usage: Any) -> Dict[str, Any]:
    """Normalize token usage across LangChain, OpenRouter, and Gemini SDK formats."""
    if usage is None:
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "provider_cost": None,
            "cost": None,
        }

    prompt_tokens = _to_int(
        _obj_get(usage, "prompt_tokens")
        or _obj_get(usage, "prompt_token_count")
        or _obj_get(usage, "input_tokens")
    )
    completion_tokens = _to_int(
        _obj_get(usage, "completion_tokens")
        or _obj_get(usage, "candidates_token_count")
        or _obj_get(usage, "output_tokens")
    )

    prompt_details = _obj_get(usage, "prompt_tokens_details") or _obj_get(
        usage, "input_token_details"
    )
    completion_details = _obj_get(usage, "completion_tokens_details") or _obj_get(
        usage, "output_token_details"
    )

    cached_tokens = _to_int(
        _obj_get(usage, "cached_tokens")
        or _obj_get(usage, "cached_content_token_count")
        or _obj_get(prompt_details, "cached_tokens")
        or _obj_get(prompt_details, "cache_read")
    )
    raw_thoughts = _obj_get(usage, "thoughts_token_count")
    reasoning_tokens = _to_int(
        _obj_get(usage, "reasoning_tokens")
        or raw_thoughts
        or _obj_get(completion_details, "reasoning_tokens")
        or _obj_get(completion_details, "reasoning")
    )
    total_tokens = _to_int(_obj_get(usage, "total_tokens") or _obj_get(usage, "total_token_count"))
    if total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens + (
            reasoning_tokens if raw_thoughts is not None else 0
        )

    provider_cost = _to_float(_obj_get(usage, "provider_cost"))
    raw_cost = _to_float(_obj_get(usage, "cost"))

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "provider_cost": provider_cost,
        "cost": raw_cost,
    }


def is_reasoning_included_in_output(provider: Optional[str], usage: Any) -> bool:
    """Determine whether ``reasoning_tokens`` are already folded into ``completion_tokens``.

    Prefers the explicit ``total_tokens`` invariant when available, falling back to
    payload shape (LangChain ``output_token_details`` vs Gemini ``thoughts_token_count``)
    and normalized provider identity.
    """
    if usage is None:
        return True

    parsed = extract_usage_tokens(usage)
    reasoning_tokens = int(parsed["reasoning_tokens"])
    if reasoning_tokens <= 0:
        return True

    raw_total = _to_int(_obj_get(usage, "total_tokens") or _obj_get(usage, "total_token_count"))
    if raw_total > 0:
        prompt_tokens = int(parsed["prompt_tokens"])
        completion_tokens = int(parsed["completion_tokens"])
        if raw_total >= prompt_tokens + completion_tokens + reasoning_tokens:
            return False
        if raw_total == prompt_tokens + completion_tokens:
            return True

    if _obj_get(usage, "thoughts_token_count") is not None:
        return False
    if _obj_get(usage, "output_token_details") is not None:
        return True

    prov = str(provider or "").strip().lower()
    if "gemini" in prov or "google" in prov:
        return False
    return True


def compute_usage_cost(
    model: Optional[str],
    usage: Any,
    *,
    input_price_per_1m: Optional[float] = None,
    output_price_per_1m: Optional[float] = None,
    cache_read_price_per_1m: Optional[float] = None,
    cache_write_price_per_1m: Optional[float] = None,
    reasoning_included_in_output: bool = True,
    default_pricing: Optional[Dict[str, float]] = None,
) -> float:
    """Compute USD cost for a single LLM call from normalized token usage."""
    parsed = extract_usage_tokens(usage)
    provider_cost = parsed.get("provider_cost")
    if (
        isinstance(provider_cost, (int, float))
        and math.isfinite(provider_cost)
        and provider_cost >= 0
    ):
        return float(provider_cost)
    explicit_cost = parsed.get("cost")
    if (
        isinstance(explicit_cost, (int, float))
        and math.isfinite(explicit_cost)
        and explicit_cost >= 0
    ):
        return float(explicit_cost)

    prompt_tokens = int(parsed["prompt_tokens"])
    completion_tokens = int(parsed["completion_tokens"])
    cached_tokens = int(parsed["cached_tokens"])
    reasoning_tokens = int(parsed["reasoning_tokens"])
    if prompt_tokens <= 0 and completion_tokens <= 0 and reasoning_tokens <= 0:
        return 0.0

    pricing = lookup_model_pricing(model, default_pricing=default_pricing)
    in_price = input_price_per_1m if input_price_per_1m is not None else pricing["input"]
    out_price = output_price_per_1m if output_price_per_1m is not None else pricing["output"]
    cache_price = (
        cache_read_price_per_1m
        if cache_read_price_per_1m is not None
        else pricing.get("cache_read", in_price * 0.1)
    )
    if cache_price is None:
        cache_price = in_price * 0.1

    effective_cached = min(max(0, cached_tokens), max(0, prompt_tokens))
    remaining_prompt = max(0, prompt_tokens - effective_cached)
    raw_cache_write_price = (
        cache_write_price_per_1m
        if cache_write_price_per_1m is not None
        else pricing.get("cache_write")
    )
    if raw_cache_write_price is not None:
        cache_write_tokens = _extract_cache_write_tokens(usage)
        effective_cache_write = min(cache_write_tokens, remaining_prompt)
        cache_write_price = float(raw_cache_write_price)
    else:
        effective_cache_write = 0
        cache_write_price = 0.0

    non_cached_prompt = max(0, remaining_prompt - effective_cache_write)
    billable_output = (
        completion_tokens
        if reasoning_included_in_output
        else (completion_tokens + reasoning_tokens)
    )

    cost = (
        (non_cached_prompt * float(in_price))
        + (effective_cached * float(cache_price))
        + (effective_cache_write * cache_write_price)
        + (billable_output * float(out_price))
    ) / 1_000_000.0
    return max(0.0, float(cost))


def summarize_cost_entries(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate USD costs and token totals across history entries."""
    cost_total = 0.0
    cost_by_doc: Dict[str, float] = {}
    prompt_total = 0
    completion_total = 0
    cached_total = 0
    reasoning_total = 0
    calls = 0

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        calls += 1
        model_name = entry.get("model")
        usage = entry.get("usage")
        entry_cost = _to_float(entry.get("cost_usd"))
        if entry_cost is None and usage is not None:
            reasoning_included = is_reasoning_included_in_output(entry.get("provider"), usage)
            entry_cost = compute_usage_cost(
                model_name,
                usage,
                reasoning_included_in_output=reasoning_included,
            )
        entry_cost = max(0.0, float(entry_cost or 0.0))
        cost_total += entry_cost

        doc_id = entry.get("doc_id")
        if isinstance(doc_id, str) and doc_id.strip():
            key = doc_id.strip()
            cost_by_doc[key] = round(cost_by_doc.get(key, 0.0) + entry_cost, 8)

        if usage is not None:
            tokens = extract_usage_tokens(usage)
            prompt_total += int(tokens["prompt_tokens"])
            completion_total += int(tokens["completion_tokens"])
            cached_total += int(tokens["cached_tokens"])
            reasoning_total += int(tokens["reasoning_tokens"])

    doc_count = len(cost_by_doc)
    cost_per_doc = (cost_total / doc_count) if doc_count > 0 else 0.0
    return {
        "cost_usd_total": round(cost_total, 8),
        "cost_usd_per_doc": round(cost_per_doc, 8),
        "doc_count": doc_count,
        "cost_by_doc": cost_by_doc,
        "calls": calls,
        "prompt_tokens": prompt_total,
        "completion_tokens": completion_total,
        "cached_tokens": cached_total,
        "reasoning_tokens": reasoning_total,
    }
