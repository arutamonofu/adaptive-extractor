"""Unified Contrastive Visual Unpacking for Reverse Engineering (Phase 1A + 1B)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

from ae.core.llm.history_logger import extraction_log_context
from ae.core.storage.documents import DocumentRepository
from ae.core.utils import atomic_write_json
from ae.ingestion.parsers.gemini.stages.render_markdown import (
    extract_unparsed_visual_ids,
    has_unparsed_visuals,
)
from ae.ingestion.tool import _normalize_to_root_visual_ids
from ae.semantic_optimization.context import RunContext

logger = logging.getLogger(__name__)


_CONTRASTIVE_VISUAL_PREP_SYSTEM_PROMPT = (
    "You are preparing a scientific document's visual blocks for Contrastive Reverse Engineering "
    "(both Positive Analysis of Ground Truth rows/cells and Negative Analysis of excluded "
    "distractor entities, controls, preparatory/intermediate items, and competing measurements).\n"
    "\n"
    "Inspect the Extraction Schema, Baseline Prompt, Ground Truth table, and the document's "
    "unparsed visual manifest stubs (`<visual id=\"...\" type=\"...\">Caption\\n> "
    "description</visual>`) or partially unpacked visuals containing `[Unparsed: ...]`.\n"
    "\n"
    "APPLY THIS STRICT TWO-TIER UNPACKING POLICY:\n"
    "\n"
    "1. TIER 1 — UNPACK IN FULL (Call `parse_visuals`):\n"
    "   - **Ground Truth-bearing visuals**: Any table, diagram/schematic, chart, or figure from "
    "which Ground Truth entities, structured entity encodings, conditions, or metric values "
    "originate.\n"
    "   - **Competing / Ambiguous / Borderline candidate visuals**:"
    " Any visual whose caption and `> description` involve the **same target entity class or target"
    " property/assay** defined in the Schema, Baseline Prompt, and Ground Truth (e.g., secondary "
    "tables of analogous entities, diagrams or schematics showing preparatory/intermediate items "
    "for the target series, or alternative plots of the target property) where full table/"
    "schematic contents are needed to formulate precise inclusion/exclusion boundaries or verify "
    "potential Ground Truth omissions.\n"
    "   - **Chained references**: If an unpacked table references entity labels whose definitions, "
    "structured encodings, or experimental parameters reside in an unparsed diagram/figure, unpack "
    "that diagram/figure as well.\n"
    "\n"
    "2. TIER 2 — KEEP AS MANIFEST STUB (Do NOT call `parse_visuals`):\n"
    "   - **Clearly off-target visuals**:"
    " Visuals whose irrelevance or distractor role is **already unambiguous from their manifest "
    "caption and `> description` alone** — such as clearly off-target/orthogonal experiments, "
    "routine diagnostic/calibration plots, or generic schematic illustrations. Leave these as "
    "manifest stubs; downstream negative analysis will cite their stub descriptions directly "
    "without wasting VLM compute.\n"
    "\n"
    "Call `parse_visuals` with the list of all Tier 1 `visual_ids`. If no Tier 1 visuals remain "
    "unparsed, reply ONLY with `READY`."
)


def _invoke_visual_prep_with_retry(
    bound_model: Any,
    messages: list[Any],
    norm_doc_id: str,
    max_attempts: int = 3,
    base_delay: float = 1.0,
) -> Any:
    """Invoke bound visual_prep chat model with exponential backoff retry."""
    last_exc: Optional[Exception] = None
    attempts = max(1, int(max_attempts))
    for attempt in range(attempts):
        try:
            return bound_model.invoke(messages)
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    f"visual_prep invoke failed for '{norm_doc_id}' "
                    f"(attempt {attempt + 1}/{attempts}): {exc}; retrying in {delay:.1f}s"
                )
                time.sleep(delay)
            else:
                logger.error(
                    f"visual_prep invoke failed for '{norm_doc_id}' after {attempts} attempts: "
                    f"{exc}",
                    exc_info=True,
                )
    assert last_exc is not None
    raise last_exc


def prepare_document_visuals(
    norm_doc_id: str,
    raw_text: str,
    gt_table_csv: str,
    context: RunContext,
    doc_repo: DocumentRepository,
    force_recompute: bool = False,
    max_unpack_turns: Optional[int] = None,
    extra_context: str = "",
) -> str:
    """Unpack Tier 1 visuals (GT-bearing + competing/ambiguous candidates) in full before 1A & 1B.

    Preserves a stable document markdown across Positive (1A) and Negative (1B) analyses
    to maximize Prompt Prefix Cache reuse and avoid partial sub-element fragmentation.
    """
    if not has_unparsed_visuals(raw_text):
        return raw_text

    artifacts_mgr = getattr(context, "artifacts", None)
    marker_path: Optional[Path] = None
    if artifacts_mgr is not None and hasattr(artifacts_mgr, "get_path"):
        cand_marker = artifacts_mgr.get_path(
            "positive", "visual_prep", f"{norm_doc_id}.json", iteration=None
        )
        if isinstance(cand_marker, Path):
            marker_path = cand_marker

    resume_enabled = bool(getattr(artifacts_mgr, "resume", True)) and bool(
        getattr(context, "resume", True)
    )
    if not force_recompute and resume_enabled and marker_path is not None and marker_path.exists():
        logger.debug(
            f"Visual preparation marker exists for '{norm_doc_id}' ({marker_path}); reusing "
            "prepared document."
        )
        return doc_repo.get(norm_doc_id) or raw_text

    current_text = raw_text
    try:
        from langchain_core.language_models.chat_models import BaseChatModel
        from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage, ToolMessage

        from ae.core.config.llm_settings import LLMInstanceConfig
        from ae.core.config.settings import Settings
        from ae.core.llm.factory import create_chat_model
        from ae.extraction.client import ExtractionClient
        from ae.ingestion.service import VisualParsingService
        from ae.ingestion.tool import make_visual_parsing_tool
        from ae.semantic_optimization.client import SemanticOptimizationClient

        raw_cfg = getattr(context, "config_path", None)
        cfg_path = raw_cfg if isinstance(raw_cfg, (str, Path)) else None
        settings = Settings.load(config_path=cfg_path, load_env_file=True)

        re_client = getattr(context, "re_client", None)
        tier_4a_lm = getattr(context, "tier_4a_lm", None)
        callbacks = None
        if isinstance(re_client, SemanticOptimizationClient):
            handler = (
                re_client._get_effective_callback_handler()
                if hasattr(re_client, "_get_effective_callback_handler")
                else re_client.get_callback_handler()
            )
            if handler is not None:
                callbacks = [handler]

        chat_model: Optional[BaseChatModel] = None
        if tier_4a_lm is not None:
            if isinstance(tier_4a_lm, BaseChatModel):
                chat_model = tier_4a_lm
            elif isinstance(tier_4a_lm, (SemanticOptimizationClient, ExtractionClient)):
                chat_model = tier_4a_lm.get_chat_model()
            elif isinstance(tier_4a_lm, LLMInstanceConfig):
                chat_model = create_chat_model(tier_4a_lm, callbacks=callbacks)
            else:
                direct_cfg = getattr(tier_4a_lm, "_config", None)
                provider_obj = getattr(tier_4a_lm, "provider", None)
                provider_cfg = (
                    getattr(provider_obj, "_config", None) if provider_obj is not None else None
                )
                llm_cfg = getattr(tier_4a_lm, "llm_config", None)
                if isinstance(direct_cfg, LLMInstanceConfig):
                    chat_model = create_chat_model(direct_cfg, callbacks=callbacks)
                elif isinstance(provider_cfg, LLMInstanceConfig):
                    chat_model = create_chat_model(provider_cfg, callbacks=callbacks)
                elif isinstance(llm_cfg, LLMInstanceConfig):
                    chat_model = create_chat_model(llm_cfg, callbacks=callbacks)

        if chat_model is None:
            if isinstance(re_client, SemanticOptimizationClient):
                if getattr(re_client, "extraction_config", None) is not None:
                    chat_model = re_client.get_validation_client().get_chat_model()
                else:
                    chat_model = re_client.get_chat_model()
            else:
                fallback_cfg = None
                if getattr(settings, "extraction", None) is not None:
                    try:
                        fallback_cfg = settings.extraction.get_llm_config()
                    except Exception:
                        fallback_cfg = None
                if fallback_cfg is None:
                    fallback_cfg = settings.semantic_optimization.get_llm_config()
                chat_model = create_chat_model(fallback_cfg)

        pdf_dir = getattr(context, "pdf_dir", None) or settings.paths.pdf_dir
        service = VisualParsingService(
            config=settings.ingestion,
            pdf_dir=pdf_dir,
            ingestion_dir=context.ingestion_dir,
        )
        tool = make_visual_parsing_tool(norm_doc_id, service, mode="semantic_optimization")
        bound = chat_model.bind_tools([tool])

        schema_str = getattr(context, "schema", "") or ""
        baseline_str = getattr(context, "baseline_prompt", "") or ""

        user_parts = []
        if schema_str:
            user_parts.append(f"Extraction Schema:\n{schema_str}")
        if baseline_str:
            user_parts.append(f"Baseline Prompt:\n{baseline_str}")
        if extra_context:
            user_parts.append(extra_context.strip())
        user_parts.append(f"Ground Truth Table:\n{gt_table_csv}")
        user_parts.append(f"Document:\n{raw_text}")

        messages: list = [
            SystemMessage(content=_CONTRASTIVE_VISUAL_PREP_SYSTEM_PROMPT),
            HumanMessage(content="\n\n".join(user_parts)),
        ]

        if max_unpack_turns is None:
            ctx_turns = getattr(context, "max_tool_iterations", None)
            effective_max_turns = ctx_turns if isinstance(ctx_turns, int) and ctx_turns >= 1 else 3
        else:
            effective_max_turns = max(1, max_unpack_turns)

        attempted_root_ids: list[str] = []
        turns_used = 0

        for turn in range(effective_max_turns):
            unparsed_now = extract_unparsed_visual_ids(current_text)
            remaining_unattempted: list[str] = []
            for vid in unparsed_now:
                roots = _normalize_to_root_visual_ids([vid])
                if roots and roots[0] not in attempted_root_ids:
                    remaining_unattempted.append(vid)
            if not remaining_unattempted:
                break

            turns_used += 1
            with extraction_log_context(
                doc_id=norm_doc_id,
                source="visual_prep",
                stage="visual_prep",
                node="prepare_document_visuals",
            ):
                msg = _invoke_visual_prep_with_retry(bound, messages, norm_doc_id)
            tool_calls = getattr(msg, "tool_calls", None) or []
            parse_calls = [tc for tc in tool_calls if tc.get("name") == "parse_visuals"]
            if not parse_calls:
                break

            unpacked_any_in_turn = False
            tool_messages: list[ToolMessage] = []

            for idx, tc in enumerate(tool_calls):
                tc_id = tc.get("id") or f"call_visual_prep_{turn}_{idx}"
                if tc.get("name") != "parse_visuals":
                    tool_messages.append(
                        ToolMessage(
                            content=(
                                f"Unsupported tool '{tc.get('name', '')}'. Only 'parse_visuals' is "
                                "supported."
                            ),
                            tool_call_id=tc_id,
                        )
                    )
                    continue

                args = tc.get("args", {}) or {}
                raw_ids = args.get("visual_ids", []) or []
                root_ids = _normalize_to_root_visual_ids(raw_ids)
                new_root_ids = [rid for rid in root_ids if rid not in attempted_root_ids]
                if not new_root_ids:
                    tool_messages.append(
                        ToolMessage(
                            content="Already unpacked or empty visual_ids.",
                            tool_call_id=tc_id,
                        )
                    )
                    continue

                attempted_root_ids.extend(new_root_ids)
                unpacked_any_in_turn = True
                tool_out = tool.invoke({"visual_ids": new_root_ids})
                tool_messages.append(
                    ToolMessage(
                        content=str(tool_out),
                        tool_call_id=tc_id,
                    )
                )

            current_text = doc_repo.get(norm_doc_id) or current_text

            if not unpacked_any_in_turn:
                break

            if isinstance(msg, BaseMessage) and tool_messages:
                messages.append(msg)
                messages.extend(tool_messages)
                messages.append(
                    HumanMessage(
                        content=(
                            "Inspect the newly unpacked visual content above. "
                            "If it references entity identifiers, definitions, or parameters "
                            "located in another still-unparsed Tier 1 visual "
                            "(e.g. a companion diagram, schematic, or table), call `parse_visuals` "
                            "with those visual IDs. "
                            "Otherwise reply ONLY with `READY`."
                        )
                    )
                )
            else:
                # Fallback for non-BaseMessage test mocks
                updated_parts = list(user_parts[:-1]) + [f"Document:\n{current_text}"]
                messages = [
                    SystemMessage(content=_CONTRASTIVE_VISUAL_PREP_SYSTEM_PROMPT),
                    HumanMessage(content="\n\n".join(updated_parts)),
                ]

        # Save preparation marker so subsequent cached runs do not re-invoke the LLM
        if marker_path is not None:
            try:
                marker_payload = {
                    "doc_id": norm_doc_id,
                    "unpacked_visual_ids": attempted_root_ids,
                    "remaining_stub_ids": extract_unparsed_visual_ids(current_text),
                    "turns_used": turns_used,
                }
                atomic_write_json(marker_path, marker_payload, ensure_ascii=False, indent=2)
            except Exception as marker_err:
                logger.debug(
                    f"Could not write visual_prep marker for '{norm_doc_id}': {marker_err}"
                )

        return current_text
    except Exception as exc:
        logger.error(
            f"Contrastive visual preparation failed for '{norm_doc_id}': {exc}",
            exc_info=True,
        )
        return current_text
