"""SemanticOptimizationGraph: Iterative LangGraph for Semantic Prompt Engineering."""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Mapping, Optional, TypedDict

import pandas as pd
from langgraph.graph import END, START, StateGraph

from ae.core.config.settings import Settings
from ae.core.storage.documents import DocumentRepository
from ae.core.utils import (
    atomic_write_json,
    atomic_write_text,
    normalize_document_key,
)
from ae.semantic_optimization.context import (
    RunContext,
    build_extraction_judge_fingerprint,
)
from ae.semantic_optimization.hitl import _get_id_column
from ae.semantic_optimization.steps.generalization import (
    replace_prompt_sections,
    run_generalization,
)
from ae.semantic_optimization.steps.negative_analysis import run_negative_analysis
from ae.semantic_optimization.steps.positive_analysis import run_positive_analysis
from ae.semantic_optimization.steps.residual_analysis import run_residual_analysis

logger = logging.getLogger(__name__)


class SemanticOptimizationState(TypedDict, total=False):
    """State for iterative Reverse Engineering LangGraph."""

    current_iteration: int  # 1-based index (k)
    train_doc_ids: list[str]  # Ordered training doc IDs
    val_doc_ids: list[str]  # Validation doc IDs
    active_doc_ids: list[str]  # Active slice of training doc IDs
    new_doc_ids: list[str]  # Newly added doc IDs in the current iteration batch
    current_doc_id: str  # Last doc ID in current batch

    context: Any  # RunContext
    f1_threshold: float
    min_train_docs: int
    strict_f1_threshold: Optional[float]
    max_tool_iterations: int

    # Hybrid Anchor + Residual tracking
    iteration_mode: str  # "anchor" | "residual"
    fallback_doc_ids: list[str]
    changed_scopes: Optional[list[str]]
    zero_delta_iteration: bool

    # Metrics
    val_f1_history: list[float]
    raw_val_f1_history: list[float]
    val_strict_f1_history: list[float]
    val_per_field_history: list[dict[str, float]]
    best_f1: float
    best_per_field_f1: dict[str, float]
    best_strict_f1: float
    best_strict_per_field_f1: dict[str, float]
    best_prompt: str
    best_iteration: int
    pareto_rollback_history: list[dict[str, Any]]
    early_stopped: bool
    step_artifacts: dict[str, Path]
    _gt_modified_in_generalization: bool


class SemanticOptimizationGraph:
    """Iterative LangGraph for Reverse Engineering with Human-in-the-Loop."""

    def __init__(
        self,
        context: RunContext,
        train_doc_ids: list[str],
        val_doc_ids: Optional[list[str]] = None,
        f1_threshold: float = 0.98,
        max_tool_iterations: int = 5,
        initial_docs: Optional[int] = None,
        step_size: Optional[int] = None,
        pareto_regression_threshold: Optional[float] = None,
        min_train_docs: Optional[int] = None,
        strict_f1_threshold: Optional[float] = None,
    ) -> None:
        self.context = context
        self.train_doc_ids = train_doc_ids
        self.val_doc_ids = val_doc_ids or []
        self.f1_threshold = f1_threshold
        self.max_tool_iterations = max_tool_iterations

        ctx_init = getattr(context, "initial_docs", None)
        ctx_step = getattr(context, "step_size", None)
        ctx_pareto = getattr(context, "pareto_regression_threshold", None)
        ctx_min_train = getattr(context, "min_train_docs", None)
        ctx_strict_thresh = getattr(context, "strict_f1_threshold", None)
        self.initial_docs = (
            initial_docs
            if initial_docs is not None
            else (ctx_init if isinstance(ctx_init, int) and ctx_init >= 1 else 1)
        )
        self.step_size = (
            step_size
            if step_size is not None
            else (ctx_step if isinstance(ctx_step, int) and ctx_step >= 1 else 1)
        )
        self.min_train_docs = (
            max(1, int(min_train_docs))
            if min_train_docs is not None
            else (
                max(1, ctx_min_train)
                if isinstance(ctx_min_train, int) and not isinstance(ctx_min_train, bool)
                else 6
            )
        )
        self.strict_f1_threshold: Optional[float] = (
            float(strict_f1_threshold)
            if strict_f1_threshold is not None
            else (
                float(ctx_strict_thresh)
                if isinstance(ctx_strict_thresh, (int, float))
                and not isinstance(ctx_strict_thresh, bool)
                else 0.90
            )
        )
        self.pareto_regression_threshold = (
            float(pareto_regression_threshold)
            if pareto_regression_threshold is not None
            else (
                float(ctx_pareto)
                if isinstance(ctx_pareto, (int, float)) and not isinstance(ctx_pareto, bool)
                else 0.01
            )
        )
        if not isinstance(getattr(self.context, "max_tool_iterations", None), int):
            self.context.max_tool_iterations = self.max_tool_iterations

        self._judge_cost_total: float = 0.0
        self.app = self._build_graph()

    def _collect_total_cost_usd(self, ctx: RunContext) -> float:
        total = 0.0
        re_client = getattr(ctx, "re_client", None)
        if re_client is not None and hasattr(re_client, "get_cost_summary"):
            try:
                total += float(re_client.get_cost_summary().get("cost_usd_total", 0.0) or 0.0)
            except Exception:
                pass
        tier_4a_lm = getattr(ctx, "tier_4a_lm", None)
        if tier_4a_lm is not None:
            t4_cost = getattr(tier_4a_lm, "cumulative_cost", 0.0)
            if isinstance(t4_cost, (int, float)) and not isinstance(t4_cost, bool):
                total += float(t4_cost)
        total += float(self._judge_cost_total)
        res_judge_cost = getattr(ctx, "_residual_judge_cost_usd", 0.0)
        if isinstance(res_judge_cost, (int, float)) and not isinstance(res_judge_cost, bool):
            total += float(res_judge_cost)
        return round(max(0.0, total), 8)

    def _build_graph(self) -> Any:
        workflow = StateGraph(SemanticOptimizationState)

        workflow.add_node("init_iteration", self._init_iteration)
        workflow.add_node("residual_analysis", self._residual_analysis)
        workflow.add_node("positive_analysis", self._positive_analysis)
        workflow.add_node("negative_analysis", self._negative_analysis)
        workflow.add_node("generalization", self._generalization)
        workflow.add_node("evaluate_val", self._evaluate_val)
        workflow.add_node("next_iteration", self._next_iteration)
        workflow.add_node("finalize", self._finalize)

        workflow.add_edge(START, "init_iteration")
        workflow.add_conditional_edges(
            "init_iteration",
            self._route_after_init,
            {
                "positive_analysis": "positive_analysis",
                "residual_analysis": "residual_analysis",
                "finalize": "finalize",
            },
        )
        workflow.add_conditional_edges(
            "residual_analysis",
            self._route_after_residual,
            {
                "fallback_positive": "positive_analysis",
                "generalization": "generalization",
                "zero_delta": "evaluate_val",
                "finalize": "finalize",
            },
        )
        workflow.add_edge("positive_analysis", "negative_analysis")
        workflow.add_edge("negative_analysis", "generalization")

        workflow.add_conditional_edges(
            "generalization",
            self._route_after_generalization,
            {
                "recompute_positive": "positive_analysis",
                "recompute_residual": "residual_analysis",
                "proceed_to_evaluate": "evaluate_val",
                "finalize": "finalize",
            },
        )

        workflow.add_conditional_edges(
            "evaluate_val",
            self._should_continue,
            {
                "next_iteration": "next_iteration",
                "finalize": "finalize",
                "early_stop": "finalize",
            },
        )

        workflow.add_edge("next_iteration", "init_iteration")
        workflow.add_edge("finalize", END)

        return workflow.compile()

    def _resolve_prompt_path(self, ctx: RunContext) -> Path:
        if getattr(ctx, "generated_prompt_path", None) is not None:
            return Path(ctx.generated_prompt_path).resolve()
        raw_cfg = getattr(ctx, "config_path", None)
        cfg_path = raw_cfg if isinstance(raw_cfg, (str, Path)) else None
        settings = Settings.load(config_path=cfg_path, load_env_file=False)
        return Path(settings.paths.generated_prompt_file).resolve()

    @staticmethod
    def _is_cancelled(state: Mapping[str, Any]) -> bool:
        """Return True when the state's RunContext carries a set cancel_event."""
        ctx = state.get("context")
        if ctx is None:
            return False
        ev = getattr(ctx, "cancel_event", None)
        if ev is None:
            return False
        is_set = getattr(ev, "is_set", None)
        return callable(is_set) and (is_set() is True)

    def _route_after_init(self, state: SemanticOptimizationState) -> str:
        """Select Anchor full analysis (Iter 1) or Error-Driven Residual (Iter >= 2)."""
        if self._is_cancelled(state):
            return "finalize"
        ctx: RunContext = state["context"]
        k = state["current_iteration"]
        if (
            k >= 2
            and getattr(ctx, "residual_enabled", True) is not False
            and bool(state.get("new_doc_ids"))
        ):
            prompt_path = self._resolve_prompt_path(ctx)
            if prompt_path.exists() and prompt_path.read_text(encoding="utf-8").strip():
                return "residual_analysis"
        return "positive_analysis"

    def _init_iteration(self, state: SemanticOptimizationState) -> dict[str, Any]:
        """Initialize iteration k with configurable batching (initial_docs + step_size)."""
        k = state["current_iteration"]
        train_ids = state["train_doc_ids"]
        total_docs = len(train_ids)

        if total_docs == 0:
            active_ids: list[str] = []
            new_ids: list[str] = []
            current_doc = ""
        elif k == 1:
            end_idx = min(total_docs, self.initial_docs)
            active_ids = train_ids[:end_idx]
            new_ids = active_ids
            current_doc = active_ids[-1]
        else:
            prev_end = min(total_docs, self.initial_docs + (k - 2) * self.step_size)
            end_idx = min(total_docs, prev_end + self.step_size)
            active_ids = train_ids[:end_idx]
            new_ids = train_ids[prev_end:end_idx]
            current_doc = new_ids[-1] if new_ids else active_ids[-1]

        logger.info(
            f"=== Starting Semantic Prompt Optimization Iteration {k} | "
            f"New Batch: {new_ids} | Active Set: {len(active_ids)}/{total_docs} docs ==="
        )

        ctx: RunContext = state["context"]
        ctx.current_iteration = k

        return {
            "current_doc_id": current_doc,
            "new_doc_ids": new_ids,
            "active_doc_ids": active_ids,
            "iteration_mode": "anchor" if k == 1 else "residual",
            "fallback_doc_ids": [],
            "changed_scopes": None,
            "zero_delta_iteration": False,
        }

    def _residual_analysis(self, state: SemanticOptimizationState) -> dict[str, Any]:
        (
            "Execute Error-Driven / Residual analysis for new_doc_ids or recompute_doc_ids in "
            "Iteration >= 2."
        )
        if self._is_cancelled(state):
            return {}
        ctx: RunContext = state["context"]
        recompute_ids = getattr(ctx, "_recompute_doc_ids", None)
        is_hitl_recompute = (recompute_ids is not None) or bool(
            state.get("_gt_modified_in_generalization")
        )
        raw_targets = recompute_ids if recompute_ids else (state.get("new_doc_ids") or [])
        target_ids = [d for d in raw_targets if d]
        if recompute_ids is not None:
            setattr(ctx, "_recompute_doc_ids", None)
        ctx.doc_ids = target_ids

        logger.info(
            f"Iteration {state['current_iteration']}: Running Error-Driven Residual Analysis for "
            f"docs {ctx.doc_ids}"
        )
        summary = run_residual_analysis(ctx)

        step_artifacts = dict(state.get("step_artifacts", {}))
        step_artifacts["residual"] = ctx.artifacts.get_phase_dir("positive", "residual")

        if summary.fallback_doc_ids:
            return {
                "step_artifacts": step_artifacts,
                "fallback_doc_ids": list(summary.fallback_doc_ids),
                "changed_scopes": None,
                "zero_delta_iteration": False,
                "_gt_modified_in_generalization": False,
            }

        if summary.is_zero_delta and not is_hitl_recompute:
            ctx.doc_ids = list(state.get("active_doc_ids") or self.train_doc_ids)
            logger.info(
                f"Iteration {state['current_iteration']}: Zero-Delta Fast-Forward — skipping rule "
                "synthesis and validation."
            )
            return {
                "step_artifacts": step_artifacts,
                "fallback_doc_ids": [],
                "changed_scopes": [],
                "zero_delta_iteration": True,
            }

        if summary.is_zero_delta and is_hitl_recompute:
            logger.info(
                f"Iteration {state['current_iteration']}: Recomputed doc(s) reached zero-delta "
                "after HITL edit; "
                "proceeding to generalization to rebuild iteration artifacts and evaluate "
                "validation."
            )

        return {
            "step_artifacts": step_artifacts,
            "fallback_doc_ids": [],
            "changed_scopes": None if is_hitl_recompute else sorted(summary.affected_scopes),
            "zero_delta_iteration": False,
            "_gt_modified_in_generalization": False,
        }

    def _route_after_residual(self, state: dict[str, Any]) -> str:
        if self._is_cancelled(state):
            return "finalize"
        if state.get("fallback_doc_ids"):
            return "fallback_positive"
        if state.get("zero_delta_iteration"):
            return "zero_delta"
        return "generalization"

    def _positive_analysis(self, state: SemanticOptimizationState) -> dict[str, Any]:
        (
            "Execute Step 1A: Positive Analysis for new_doc_ids, fallback_doc_ids, or "
            "recompute_doc_ids."
        )
        if self._is_cancelled(state):
            return {}
        ctx: RunContext = state["context"]
        recompute_ids = getattr(ctx, "_recompute_doc_ids", None)
        fallback_ids = state.get("fallback_doc_ids") or []
        target_ids = (
            recompute_ids
            if recompute_ids
            else (
                fallback_ids
                if fallback_ids
                else (state.get("new_doc_ids") or [state["current_doc_id"]])
            )
        )
        ctx.doc_ids = [d for d in target_ids if d]

        logger.info(
            f"Iteration {state['current_iteration']}: Running 1A Positive Analysis for docs "
            f"{ctx.doc_ids}"
        )
        run_positive_analysis(ctx)

        step_artifacts = dict(state.get("step_artifacts", {}))
        step_artifacts["positive"] = ctx.artifacts.get_phase_dir("positive")
        return {"step_artifacts": step_artifacts}

    def _negative_analysis(self, state: SemanticOptimizationState) -> dict[str, Any]:
        (
            "Execute Step 1B: Negative Analysis immediately after Positive Analysis for the same "
            "docs."
        )
        if self._is_cancelled(state):
            return {}
        ctx: RunContext = state["context"]
        recompute_ids = getattr(ctx, "_recompute_doc_ids", None)
        fallback_ids = state.get("fallback_doc_ids") or []
        target_ids = (
            recompute_ids
            if recompute_ids
            else (
                fallback_ids
                if fallback_ids
                else (state.get("new_doc_ids") or [state["current_doc_id"]])
            )
        )
        ctx.doc_ids = [d for d in target_ids if d]

        if recompute_ids is not None:
            setattr(ctx, "_recompute_doc_ids", None)

        logger.info(
            f"Iteration {state['current_iteration']}: Running 1B Negative Analysis for docs "
            f"{ctx.doc_ids}"
        )
        run_negative_analysis(ctx)

        step_artifacts = dict(state.get("step_artifacts", {}))
        step_artifacts["negative"] = ctx.artifacts.get_phase_dir("negative")
        return {"step_artifacts": step_artifacts}

    def _generalization(self, state: SemanticOptimizationState) -> dict[str, Any]:
        (
            "Execute Unified Rule Synthesis (Consolidation + Generalization), HITL Triage & Prompt "
            "Harmonization."
        )
        if self._is_cancelled(state):
            return {}
        active_ids = state["active_doc_ids"]
        ctx: RunContext = state["context"]
        ctx.doc_ids = active_ids

        logger.info(
            f"Iter {state['current_iteration']}: Unified Rule Synthesis over {len(active_ids)} "
            "active docs"
        )
        raw_changed = state.get("changed_scopes")
        if (
            raw_changed is not None
            and "changed_scopes" in inspect.signature(run_generalization).parameters
        ):
            gt_modified = run_generalization(ctx, changed_scopes=set(raw_changed))
        else:
            gt_modified = run_generalization(ctx)

        generated_path = self._resolve_prompt_path(ctx)
        candidate_prompt = ""
        if generated_path.exists():
            candidate_prompt = generated_path.read_text(encoding="utf-8")

        step_artifacts = dict(state.get("step_artifacts", {}))
        step_artifacts["consolidation"] = ctx.artifacts.get_phase_dir(
            "consolidation", iteration=state["current_iteration"]
        )
        step_artifacts["generalization"] = ctx.artifacts.get_phase_dir(
            "generalization", iteration=state["current_iteration"]
        )

        out: dict[str, Any] = {
            "step_artifacts": step_artifacts,
            "best_prompt": candidate_prompt if not state["best_prompt"] else state["best_prompt"],
            "_gt_modified_in_generalization": gt_modified,
        }
        if gt_modified:
            out["changed_scopes"] = None
            out["fallback_doc_ids"] = []
        return out

    def _route_after_generalization(self, state: dict[str, Any]) -> str:
        if self._is_cancelled(state):
            return "finalize"
        if state.get("_gt_modified_in_generalization"):
            ctx: Optional[RunContext] = state.get("context")
            if (
                ctx is not None
                and state.get("iteration_mode") == "residual"
                and getattr(ctx, "residual_enabled", True) is not False
            ):
                prompt_path = self._resolve_prompt_path(ctx)
                if prompt_path.exists() and prompt_path.read_text(encoding="utf-8").strip():
                    logger.info(
                        "Document .md or GT rows modified during HITL Triage in residual mode. "
                        "Recomputing Residual Analysis..."
                    )
                    return "recompute_residual"
            logger.info(
                "Document .md or GT rows modified during HITL Triage. Recomputing Document "
                "Analysis..."
            )
            return "recompute_positive"
        return "proceed_to_evaluate"

    def _evaluate_prompt_on_val(
        self,
        ctx: RunContext,
        val_ids: list[str],
        eval_schema_path: Path,
        generated_path: Path,
        selection_metric: str,
        enable_judge: bool,
    ) -> dict[str, Any]:
        """Run extraction + evaluation on val_ids and return micro/macro/per-field metrics."""
        import dspy

        from ae.core.evaluation import TaskMetric
        from ae.core.schema import load_schema_complete
        from ae.core.schema.loader import create_row_converter, load_schema_with_models
        from ae.extraction.agent import UniversalExtractor

        cfg_path_raw = getattr(ctx, "config_path", None)
        cfg_path = cfg_path_raw if isinstance(cfg_path_raw, (str, Path)) else None
        doc_repo = DocumentRepository(ingestion_dir=ctx.ingestion_dir)

        extract_task = load_schema_complete(
            yaml_path=eval_schema_path,
            instruction_path=generated_path if generated_path.exists() else None,
        )
        if Path(eval_schema_path).resolve() != Path(ctx.schema_path).resolve():
            gt_cfg, gt_rec_model, gt_output_model = load_schema_with_models(
                yaml_path=ctx.schema_path,
                instruction_path=None,
            )
            gt_row_converter = create_row_converter(gt_cfg, gt_rec_model)
        else:
            gt_output_model = extract_task.output_model
            gt_row_converter = getattr(extract_task, "row_converter", None)

        metric_config = getattr(extract_task.config, "metric_config", {})
        if not metric_config and hasattr(extract_task.config, "model_dump"):
            metric_config = extract_task.config.model_dump()

        if "compare_fields" not in metric_config:
            metric_config["compare_fields"] = list(extract_task.config.compare_fields)
        if not metric_config.get("name"):
            metric_config["name"] = (
                getattr(extract_task.config, "name", None)
                or getattr(ctx, "task_name", None)
                or "unknown"
            )

        descriptions = extract_task.config.judge_field_descriptions or {
            name: spec.description for name, spec in extract_task.config.fields.items()
        }

        settings = Settings.load(config_path=cfg_path, load_env_file=False)
        flt_tol = getattr(
            settings.syntactic_optimization,
            "float_tolerance",
            extract_task.config.float_tolerance,
        )

        student_llm = None
        judge_lm_created = None
        if enable_judge:
            from ae.core.config.llm_settings import ConfigurableModelSpec, LLMInstanceConfig
            from ae.core.llm.provider import DSPyLMAdapter, create_lm

            llm_cfg = getattr(settings, "llm", None) or getattr(
                getattr(settings, "syntactic_optimization", None), "llm", None
            )
            judge_cfg = None
            if hasattr(settings, "get_semantic_judge_llm_config"):
                try:
                    candidate_j = settings.get_semantic_judge_llm_config()
                    if isinstance(candidate_j, LLMInstanceConfig):
                        judge_cfg = candidate_j
                except Exception as judge_res_exc:
                    logger.warning(f"Could not resolve semantic_judge config: {judge_res_exc}")
            if not isinstance(judge_cfg, LLMInstanceConfig):
                judge_cfg = getattr(llm_cfg, "semantic_judge", None)
            student_cfg = getattr(llm_cfg, "student", None)
            has_top_judge = isinstance(
                getattr(settings, "semantic_judge", None),
                (LLMInstanceConfig, ConfigurableModelSpec),
            )
            if isinstance(judge_cfg, LLMInstanceConfig) and (
                has_top_judge or judge_cfg != student_cfg
            ):
                try:
                    cb_cfg = getattr(settings, "circuit_breaker", None)
                    judge_lm = create_lm(
                        judge_cfg,
                        circuit_breaker_config=cb_cfg,
                        enable_circuit_breaker=bool(cb_cfg is not None),
                        enable_cache=bool(getattr(judge_cfg, "enable_cache", True)),
                    )
                    judge_lm_created = judge_lm
                    student_llm = DSPyLMAdapter(judge_lm)
                except Exception as judge_exc:
                    logger.warning(
                        f"Could not instantiate semantic_judge LM from LLMConfig: {judge_exc}"
                    )

            if (
                student_llm is None
                and hasattr(ctx, "re_client")
                and hasattr(ctx.re_client, "get_validation_client")
            ):
                try:
                    val_client = ctx.re_client.get_validation_client()
                    if val_client is not None and hasattr(val_client, "get_dspy_adapter"):
                        student_llm = val_client.get_dspy_adapter()
                except Exception as val_exc:
                    logger.warning(
                        f"Could not resolve validation student_llm for Semantic Judge: {val_exc}"
                    )

            if student_llm is None:
                fallback_student_cfg = getattr(llm_cfg, "student", None)
                if isinstance(fallback_student_cfg, LLMInstanceConfig):
                    try:
                        cb_cfg = getattr(settings, "circuit_breaker", None)
                        student_lm = create_lm(
                            fallback_student_cfg,
                            circuit_breaker_config=cb_cfg,
                            enable_circuit_breaker=bool(cb_cfg is not None),
                            enable_cache=bool(getattr(fallback_student_cfg, "enable_cache", True)),
                        )
                        judge_lm_created = student_lm
                        student_llm = DSPyLMAdapter(student_lm)
                    except Exception as stu_exc:
                        logger.warning(
                            "Could not instantiate fallback student LM for Semantic Judge: "
                            f"{stu_exc}"
                        )

        if enable_judge and student_llm is not None:
            logger.info(
                f"Validation evaluation: Semantic Judge ENABLED "
                f"(model={getattr(student_llm, 'model', type(student_llm).__name__)})"
            )
        elif enable_judge:
            logger.warning(
                "Validation evaluation: enable_semantic_judge=True, but student_llm could not be "
                "resolved; "
                "falling back to strict matching."
            )
        else:
            logger.info("Validation evaluation: Semantic Judge DISABLED (strict matching only).")

        raw_constraints = getattr(extract_task.config, "field_constraints", None)
        field_constraints = raw_constraints if isinstance(raw_constraints, dict) else None
        raw_validators = getattr(extract_task.config, "field_validators", None)
        field_validators = raw_validators if isinstance(raw_validators, dict) else None

        metric = TaskMetric(
            task_config=metric_config,
            float_tolerance=flt_tol,
            student_llm=student_llm,
            field_descriptions=descriptions,
            enable_semantic_judge=enable_judge,
            field_constraints=field_constraints,
            field_validators=field_validators,
        )

        df_gt = pd.read_csv(ctx.active_gt_path)
        df_gt.columns = df_gt.columns.str.lower().str.strip()
        id_col = _get_id_column(df_gt)

        if hasattr(ctx, "re_client") and hasattr(ctx.re_client, "create_validation_extractor"):
            try:
                sig_params = inspect.signature(ctx.re_client.create_validation_extractor).parameters
                val_ext_kwargs: dict[str, Any] = {}
                if "ingestion_dir" in sig_params:
                    val_ext_kwargs["ingestion_dir"] = ctx.ingestion_dir
                cfg_path_val = getattr(ctx, "config_path", None)
                if "config_path" in sig_params and isinstance(cfg_path_val, (str, Path)):
                    val_ext_kwargs["config_path"] = Path(cfg_path_val)
                extractor = ctx.re_client.create_validation_extractor(
                    extract_task.signature, **val_ext_kwargs
                )
            except (TypeError, ValueError):
                extractor = ctx.re_client.create_validation_extractor(extract_task.signature)
        else:
            cfg_path_val = getattr(ctx, "config_path", None)
            extractor = UniversalExtractor(
                extract_task.signature,
                ingestion_dir=ctx.ingestion_dir,
                config_path=Path(cfg_path_val) if isinstance(cfg_path_val, (str, Path)) else None,
            )

        compare_fields = list(metric_config.get("compare_fields") or [])
        scores: list[float] = []
        strict_scores: list[float] = []
        doc_scores_detail: dict[str, dict[str, Any]] = {}
        total_weight = 0
        weighted_f1_sum = 0.0
        weighted_strict_sum = 0.0
        field_correct_sum: dict[str, float] = {f: 0.0 for f in compare_fields}
        field_total_sum: dict[str, float] = {f: 0.0 for f in compare_fields}
        strict_field_correct_sum: dict[str, float] = {f: 0.0 for f in compare_fields}
        strict_field_total_sum: dict[str, float] = {f: 0.0 for f in compare_fields}
        fb_field_num: dict[str, float] = {f: 0.0 for f in compare_fields}
        fb_field_den: dict[str, float] = {f: 0.0 for f in compare_fields}
        fb_strict_num: dict[str, float] = {f: 0.0 for f in compare_fields}
        fb_strict_den: dict[str, float] = {f: 0.0 for f in compare_fields}
        saw_detailed_report = False
        total_judge_parse_failures = 0
        total_judge_api_errors = 0

        can_use_detailed_report = (
            hasattr(metric, "matcher")
            and callable(getattr(metric.matcher, "get_detailed_report", None))
            and isinstance(getattr(metric.matcher, "fields", None), list)
            and callable(getattr(metric, "_extract_records", None))
        )

        for v_id in val_ids:
            norm_v_id = normalize_document_key(v_id)
            v_text = doc_repo.get(norm_v_id)
            if not v_text:
                continue
            gt_rows = df_gt[
                df_gt[id_col].astype(str).apply(normalize_document_key) == norm_v_id
            ]
            gt_records = gt_rows.to_dict(orient="records")
            if not gt_records:
                continue

            clean_gt_records = []
            for rec in gt_records:
                clean_rec = {k: (None if pd.isna(v) else v) for k, v in rec.items()}
                if callable(gt_row_converter):
                    converted = gt_row_converter(clean_rec)
                    if converted is not None:
                        clean_gt_records.append(converted)
                else:
                    clean_gt_records.append(clean_rec)

            doc_header = f"<!-- document_id: {norm_v_id} -->\n\n"
            eval_text = v_text if norm_v_id in v_text else doc_header + v_text
            pred = extractor.forward(document_text=eval_text)

            example = dspy.Example(
                extracted_data=gt_output_model(records=clean_gt_records)
            )
            if can_use_detailed_report:
                gt_ents = metric._extract_records(example)
                pred_ents = metric._extract_records(pred)
                rep = metric.matcher.get_detailed_report(
                    pred_ents,
                    gt_ents,
                    task_name=getattr(metric, "task_name", metric_config["name"]),
                )
                saw_detailed_report = True
                if logger.isEnabledFor(logging.INFO) and hasattr(metric, "_log_metrics"):
                    metric._log_metrics(rep)
                score = float(rep["f1"])
                strict_doc_f1 = float(rep.get("strict_f1", score))
                doc_judge_parse_failures = int(rep.get("judge_parse_failures", 0) or 0)
                doc_judge_api_errors = int(rep.get("judge_api_errors", 0) or 0)
                total_judge_parse_failures += doc_judge_parse_failures
                total_judge_api_errors += doc_judge_api_errors
                n_p = int((rep.get("counts") or {}).get("preds", len(pred_ents)))
                n_g = int((rep.get("counts") or {}).get("gts", len(gt_ents)))
                doc_fields = {k: float(v) for k, v in (rep.get("fields") or {}).items()}
                doc_strict_fields = {
                    k: float(v) for k, v in (rep.get("strict_fields") or doc_fields).items()
                }
                raw_fc = rep.get("field_correct")
                raw_ft = rep.get("field_total")
                if isinstance(raw_fc, dict) and isinstance(raw_ft, dict):
                    for f in compare_fields:
                        field_correct_sum[f] = field_correct_sum.get(f, 0.0) + float(
                            raw_fc.get(f, 0.0)
                        )
                        field_total_sum[f] = field_total_sum.get(f, 0.0) + float(
                            raw_ft.get(f, 0.0)
                        )
                    raw_sfc = rep.get("strict_field_correct")
                    raw_sft = rep.get("strict_field_total")
                    strict_tot_map = raw_sft if isinstance(raw_sft, dict) else raw_ft
                    if isinstance(raw_sfc, dict):
                        for f in compare_fields:
                            strict_field_correct_sum[f] = strict_field_correct_sum.get(
                                f, 0.0
                            ) + float(raw_sfc.get(f, 0.0))
                            strict_field_total_sum[f] = strict_field_total_sum.get(
                                f, 0.0
                            ) + float(strict_tot_map.get(f, 0.0))
                    else:
                        for f in compare_fields:
                            ft_val = float(strict_tot_map.get(f, 0.0))
                            sf_sc = doc_strict_fields.get(f, 0.0)
                            strict_field_correct_sum[f] = (
                                strict_field_correct_sum.get(f, 0.0) + sf_sc * ft_val
                            )
                            strict_field_total_sum[f] = (
                                strict_field_total_sum.get(f, 0.0) + ft_val
                            )
                else:
                    doc_weight = float(max(n_p, n_g, 1 if doc_fields else 0))
                    for f, f_sc in doc_fields.items():
                        fb_field_num[f] = fb_field_num.get(f, 0.0) + f_sc * doc_weight
                        fb_field_den[f] = fb_field_den.get(f, 0.0) + doc_weight
                    for f, sf_sc in doc_strict_fields.items():
                        fb_strict_num[f] = fb_strict_num.get(f, 0.0) + sf_sc * doc_weight
                        fb_strict_den[f] = fb_strict_den.get(f, 0.0) + doc_weight
                doc_scores_detail[norm_v_id] = {
                    "f1": score,
                    "strict_f1": strict_doc_f1,
                    "gts": n_g,
                    "preds": n_p,
                    "fields": doc_fields,
                    "judge_parse_failures": doc_judge_parse_failures,
                    "judge_api_errors": doc_judge_api_errors,
                    "diagnostics": rep.get("diagnostics", {}),
                }
            else:
                score = float(metric(example, pred))
                strict_doc_f1 = score
                doc_scores_detail[norm_v_id] = {
                    "f1": score,
                    "gts": len(clean_gt_records),
                }

            row_weight = max(1, len(clean_gt_records))
            scores.append(score)
            strict_scores.append(strict_doc_f1)
            weighted_f1_sum += score * row_weight
            weighted_strict_sum += strict_doc_f1 * row_weight
            total_weight += row_weight

        macro_f1 = (sum(scores) / len(scores)) if scores else 0.0
        micro_f1 = (weighted_f1_sum / total_weight) if total_weight > 0 else macro_f1
        strict_macro_f1 = (sum(strict_scores) / len(strict_scores)) if strict_scores else 0.0
        strict_micro_f1 = (
            (weighted_strict_sum / total_weight) if total_weight > 0 else strict_macro_f1
        )
        f1_score = micro_f1 if selection_metric == "micro_f1" else macro_f1
        strict_f1_score = strict_micro_f1 if selection_metric == "micro_f1" else strict_macro_f1

        per_field_f1: dict[str, float] = {}
        strict_per_field_f1: dict[str, float] = {}
        per_field_total: dict[str, float] = {}
        if can_use_detailed_report and saw_detailed_report:
            for f in compare_fields:
                num = field_correct_sum.get(f, 0.0) + fb_field_num.get(f, 0.0)
                den = field_total_sum.get(f, 0.0) + fb_field_den.get(f, 0.0)
                per_field_total[f] = float(den)
                per_field_f1[f] = (
                    round(min(1.0, max(0.0, num / den)), 6) if den > 0.0 else 1.0
                )

                s_num = strict_field_correct_sum.get(f, 0.0) + fb_strict_num.get(f, 0.0)
                s_den = strict_field_total_sum.get(f, 0.0) + fb_strict_den.get(f, 0.0)
                strict_per_field_f1[f] = (
                    round(min(1.0, max(0.0, s_num / s_den)), 6) if s_den > 0.0 else 1.0
                )

        if judge_lm_created is not None:
            j_cost = getattr(judge_lm_created, "cumulative_cost", 0.0)
            if isinstance(j_cost, (int, float)) and not isinstance(j_cost, bool):
                self._judge_cost_total += float(j_cost)

        return {
            "f1_score": f1_score,
            "macro_f1": macro_f1,
            "micro_f1": micro_f1,
            "strict_f1_score": strict_f1_score,
            "strict_micro_f1": strict_micro_f1,
            "strict_macro_f1": strict_macro_f1,
            "per_field_f1": per_field_f1,
            "strict_per_field_f1": strict_per_field_f1,
            "per_field_total": per_field_total,
            "judge_parse_failures": total_judge_parse_failures,
            "judge_api_errors": total_judge_api_errors,
            "doc_scores": doc_scores_detail,
            "evaluated_count": len(scores),
        }

    @staticmethod
    def _copy_artifact_with_sidecars(
        src_path: Path,
        dst_path: Path,
        backup_dst: bool = False,
    ) -> None:
        """Copy an artifact file and its hash sidecars from src_path to dst_path."""
        if not src_path.exists() or src_path == dst_path:
            return
        if backup_dst and dst_path.exists():
            backup = dst_path.with_suffix(f".pre_rollback{dst_path.suffix}")
            atomic_write_text(backup, dst_path.read_text(encoding="utf-8"))
        atomic_write_text(dst_path, src_path.read_text(encoding="utf-8"))
        for suffix in (".sha256", ".rulings.sha256"):
            src_sidecar = src_path.with_suffix(src_path.suffix + suffix)
            dst_sidecar = dst_path.with_suffix(dst_path.suffix + suffix)
            if src_sidecar.exists():
                atomic_write_text(dst_sidecar, src_sidecar.read_text(encoding="utf-8"))
            elif dst_sidecar.exists():
                dst_sidecar.unlink()

    def _find_regressed_fields(
        self,
        curr_pf: dict[str, float],
        best_pf: dict[str, float],
        curr_strict_pf: dict[str, float],
        best_strict_pf: dict[str, float],
        field_totals: Optional[dict[str, float]] = None,
    ) -> list[str]:
        (
            "Identify fields that regressed beyond threshold in semantic OR strict per-field "
            "accuracy."
        )
        regressed: list[str] = []
        seen: set[str] = set()

        def _threshold_for(field_name: str) -> float:
            total_val = field_totals.get(field_name) if field_totals else None
            if (
                isinstance(total_val, (int, float))
                and not isinstance(total_val, bool)
                and total_val > 0
            ):
                return max(
                    self.pareto_regression_threshold, (1.0 / max(float(total_val), 1.0)) + 1e-6
                )
            return self.pareto_regression_threshold

        for f, score_val in curr_pf.items():
            eff_threshold = _threshold_for(f)
            if (
                f in best_pf
                and (score_val - best_pf[f]) < -eff_threshold
            ):
                regressed.append(f)
                seen.add(f)
        if best_strict_pf and curr_strict_pf:
            for f, strict_val in curr_strict_pf.items():
                eff_threshold = _threshold_for(f)
                if (
                    f not in seen
                    and f in best_strict_pf
                    and (strict_val - best_strict_pf[f]) < -eff_threshold
                ):
                    regressed.append(f)
                    seen.add(f)
        return regressed

    @staticmethod
    def _resolve_writable_schema_target(
        ctx: RunContext, eval_schema_path: Path
    ) -> Optional[Path]:
        """Return writable generated schema path, or None if it would overwrite ctx.schema_path."""
        base_schema_raw = getattr(ctx, "schema_path", None)
        base_resolved: Optional[Path] = None
        if isinstance(base_schema_raw, (str, Path)) and str(base_schema_raw).strip():
            base_resolved = Path(base_schema_raw).resolve()

        has_gen_attr = hasattr(ctx, "generated_schema_path")
        gen_schema_raw = getattr(ctx, "generated_schema_path", None)
        if isinstance(gen_schema_raw, (str, Path)) and str(gen_schema_raw).strip():
            target = Path(gen_schema_raw)
            if base_resolved is not None and target.resolve() == base_resolved:
                return None
            return target

        if not has_gen_attr and base_resolved is None:
            return eval_schema_path
        return None

    def _sync_phase_from_best(
        self,
        artifacts_mgr: Any,
        phase: str,
        iter_num: int,
        best_k: int,
    ) -> None:
        """Sync rows.json and columns/*.json (plus sidecars) for a phase from best_k to iter_num."""
        if iter_num == best_k:
            return

        best_rows_art = artifacts_mgr.get_path(phase, "", "rows.json", iteration=best_k)
        curr_rows_art = artifacts_mgr.get_path(phase, "", "rows.json", iteration=iter_num)
        if isinstance(best_rows_art, Path) and isinstance(curr_rows_art, Path):
            if best_rows_art.exists():
                self._copy_artifact_with_sidecars(best_rows_art, curr_rows_art)
            elif curr_rows_art.exists():
                curr_rows_art.unlink()
                for suffix in (".sha256", ".rulings.sha256"):
                    sidecar = curr_rows_art.with_suffix(curr_rows_art.suffix + suffix)
                    if sidecar.exists():
                        sidecar.unlink()

        if not hasattr(artifacts_mgr, "get_phase_dir"):
            return
        best_cols_dir = artifacts_mgr.get_phase_dir(phase, "columns", iteration=best_k)
        curr_cols_dir = artifacts_mgr.get_phase_dir(phase, "columns", iteration=iter_num)
        if not (isinstance(best_cols_dir, Path) and isinstance(curr_cols_dir, Path)):
            return
        if best_cols_dir == curr_cols_dir:
            return

        best_col_names: set[str] = set()
        if best_cols_dir.exists():
            curr_cols_dir.mkdir(parents=True, exist_ok=True)
            for best_col_file in sorted(best_cols_dir.glob("*.json")):
                if best_col_file.name.endswith(".pre_rollback.json"):
                    continue
                best_col_names.add(best_col_file.name)
                self._copy_artifact_with_sidecars(
                    best_col_file, curr_cols_dir / best_col_file.name
                )
        if curr_cols_dir.exists():
            for curr_col_file in sorted(curr_cols_dir.glob("*.json")):
                if curr_col_file.name.endswith(".pre_rollback.json"):
                    continue
                if curr_col_file.name not in best_col_names:
                    curr_col_file.unlink()
                    for suffix in (".sha256", ".rulings.sha256"):
                        sidecar = curr_col_file.with_suffix(curr_col_file.suffix + suffix)
                        if sidecar.exists():
                            sidecar.unlink()

    def _rollback_column_artifacts_and_schema(
        self,
        ctx: RunContext,
        iter_num: int,
        best_k: int,
        regressed_fields: list[str],
        eval_schema_path: Path,
    ) -> bool:
        (
            "Restore regressed row/column generalization & consolidation artifacts and schema field"
            " specs from best_k."
        )
        schema_changed = False
        artifacts_mgr = getattr(ctx, "artifacts", None)
        if artifacts_mgr is not None and hasattr(artifacts_mgr, "get_path"):
            col_targets: list[str] = []
            for target in regressed_fields:
                if target.lower().strip() == "rows":
                    curr_rows_art = artifacts_mgr.get_path(
                        "generalization", "", "rows.json", iteration=iter_num
                    )
                    best_rows_art = artifacts_mgr.get_path(
                        "generalization", "", "rows.json", iteration=best_k
                    )
                    self._copy_artifact_with_sidecars(
                        best_rows_art, curr_rows_art, backup_dst=True
                    )
                    curr_rows_cons = artifacts_mgr.get_path(
                        "consolidation", "", "rows.json", iteration=iter_num
                    )
                    best_rows_cons = artifacts_mgr.get_path(
                        "consolidation", "", "rows.json", iteration=best_k
                    )
                    self._copy_artifact_with_sidecars(
                        best_rows_cons, curr_rows_cons, backup_dst=True
                    )
                else:
                    col_targets.append(target)
                    curr_col_art = artifacts_mgr.get_path(
                        "generalization", "columns", f"{target}.json", iteration=iter_num
                    )
                    best_col_art = artifacts_mgr.get_path(
                        "generalization", "columns", f"{target}.json", iteration=best_k
                    )
                    self._copy_artifact_with_sidecars(
                        best_col_art, curr_col_art, backup_dst=True
                    )
                    curr_col_cons = artifacts_mgr.get_path(
                        "consolidation", "columns", f"{target}.json", iteration=iter_num
                    )
                    best_col_cons = artifacts_mgr.get_path(
                        "consolidation", "columns", f"{target}.json", iteration=best_k
                    )
                    self._copy_artifact_with_sidecars(
                        best_col_cons, curr_col_cons, backup_dst=True
                    )

            best_schema_cand = artifacts_mgr.get_path(
                "generalization", "", "candidate_schema.yaml", iteration=best_k
            )
            curr_schema_cand = artifacts_mgr.get_path(
                "generalization", "", "candidate_schema.yaml", iteration=iter_num
            )
            target_schema_path = self._resolve_writable_schema_target(ctx, eval_schema_path)
            if col_targets and best_schema_cand.exists():
                schema_read_path: Optional[Path] = None
                if target_schema_path is not None and target_schema_path.exists():
                    schema_read_path = target_schema_path
                elif isinstance(curr_schema_cand, Path) and curr_schema_cand.exists():
                    schema_read_path = curr_schema_cand
                elif eval_schema_path.exists():
                    schema_read_path = eval_schema_path

                if schema_read_path is not None:
                    try:
                        from ae.core.schema.loader import load_schema_from_yaml, save_schema_to_yaml

                        best_cfg = load_schema_from_yaml(best_schema_cand)
                        curr_cfg = load_schema_from_yaml(schema_read_path)
                        for f in col_targets:
                            if f in best_cfg.fields and f in curr_cfg.fields:
                                if curr_cfg.fields[f] != best_cfg.fields[f]:
                                    curr_cfg.fields[f] = copy.deepcopy(best_cfg.fields[f])
                                    schema_changed = True
                        if schema_changed:
                            if target_schema_path is not None:
                                target_schema_path.parent.mkdir(parents=True, exist_ok=True)
                                save_schema_to_yaml(curr_cfg, target_schema_path)
                            if curr_schema_cand != target_schema_path:
                                curr_schema_cand.parent.mkdir(parents=True, exist_ok=True)
                                save_schema_to_yaml(curr_cfg, curr_schema_cand)
                    except Exception as exc:
                        logger.warning(f"Could not roll back schema fields {col_targets}: {exc}")

        return schema_changed

    def _sync_iteration_generalization_from_best(
        self,
        ctx: RunContext,
        iter_num: int,
        best_k: int,
        best_prompt: str,
        eval_schema_path: Path,
        generated_path: Path,
    ) -> None:
        (
            "Synchronize iter_num generalization & consolidation artifacts and active prompt/"
            "schema from best_k."
        )
        if best_prompt:
            atomic_write_text(generated_path, best_prompt)
        artifacts_mgr = getattr(ctx, "artifacts", None)
        if artifacts_mgr is None or not hasattr(artifacts_mgr, "get_path"):
            return

        best_prompt_art = artifacts_mgr.get_path(
            "generalization", "", "candidate_prompt.txt", iteration=best_k
        )
        curr_prompt_art = artifacts_mgr.get_path(
            "generalization", "", "candidate_prompt.txt", iteration=iter_num
        )
        if isinstance(best_prompt_art, Path) and best_prompt_art.exists():
            self._copy_artifact_with_sidecars(best_prompt_art, curr_prompt_art)
        elif best_prompt and isinstance(curr_prompt_art, Path):
            atomic_write_text(curr_prompt_art, best_prompt)
            stale_hash = curr_prompt_art.with_suffix(".txt.sha256")
            if stale_hash.exists():
                stale_hash.unlink()

        self._sync_phase_from_best(artifacts_mgr, "generalization", iter_num, best_k)
        self._sync_phase_from_best(artifacts_mgr, "consolidation", iter_num, best_k)

        best_schema = artifacts_mgr.get_path(
            "generalization", "", "candidate_schema.yaml", iteration=best_k
        )
        curr_schema = artifacts_mgr.get_path(
            "generalization", "", "candidate_schema.yaml", iteration=iter_num
        )
        if isinstance(best_schema, Path) and best_schema.exists():
            target_schema_path = self._resolve_writable_schema_target(ctx, eval_schema_path)
            if target_schema_path is not None:
                target_schema_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_schema, target_schema_path)
            if isinstance(curr_schema, Path) and curr_schema != best_schema:
                curr_schema.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(best_schema, curr_schema)

    def _evaluate_val(self, state: SemanticOptimizationState) -> dict[str, Any]:
        """Evaluate candidate prompt on validation split with per-column Pareto Auto-Rollback."""
        if self._is_cancelled(state):
            return {}
        if state.get("zero_delta_iteration"):
            ctx: RunContext = state["context"]
            iter_num = int(state["current_iteration"])
            best_k = int(state.get("best_iteration", max(1, iter_num - 1)))
            if iter_num >= 2 and (best_k < 1 or best_k >= iter_num):
                best_k = iter_num - 1
            generated_path = self._resolve_prompt_path(ctx)
            effective_best_prompt = str(state.get("best_prompt", "") or "")
            if not effective_best_prompt and generated_path.exists():
                effective_best_prompt = generated_path.read_text(encoding="utf-8")
            if iter_num >= 2 and best_k != iter_num:
                target_schema_path = self._resolve_writable_schema_target(
                    ctx, Path(ctx.schema_path)
                )
                eval_schema_path = (
                    target_schema_path
                    if target_schema_path is not None and target_schema_path.exists()
                    else Path(ctx.schema_path)
                )
                self._sync_iteration_generalization_from_best(
                    ctx=ctx,
                    iter_num=iter_num,
                    best_k=best_k,
                    best_prompt=effective_best_prompt,
                    eval_schema_path=eval_schema_path,
                    generated_path=generated_path,
                )

            val_history = state.get("val_f1_history", [])
            raw_val_history = list(state.get("raw_val_f1_history", val_history))
            val_strict_history = list(state.get("val_strict_f1_history", []))
            val_pf_history = state.get("val_per_field_history", [])
            prev_f1 = val_history[-1] if val_history else float(state.get("best_f1", 0.0))
            prev_strict_f1 = (
                val_strict_history[-1]
                if val_strict_history
                else float(state.get("best_strict_f1", prev_f1))
            )
            prev_pf = (
                dict(val_pf_history[-1])
                if val_pf_history
                else dict(state.get("best_per_field_f1", {}))
            )
            logger.info(
                f"Iter {state['current_iteration']}: Zero-Delta Fast-Forward — "
                f"reusing previous validation F1 ({prev_f1:.4f}) without re-running extraction."
            )
            return {
                "val_f1_history": val_history + [prev_f1],
                "raw_val_f1_history": raw_val_history + [prev_f1],
                "val_strict_f1_history": val_strict_history + [prev_strict_f1],
                "val_per_field_history": val_pf_history + [prev_pf],
                "best_f1": state.get("best_f1", prev_f1),
                "best_per_field_f1": state.get("best_per_field_f1", prev_pf),
                "best_strict_f1": state.get("best_strict_f1", prev_f1),
                "best_strict_per_field_f1": state.get("best_strict_per_field_f1", {}),
                "best_prompt": state.get("best_prompt", ""),
                "best_iteration": state.get("best_iteration", 1),
            }

        ctx = state["context"]
        generated_path = self._resolve_prompt_path(ctx)
        current_prompt = (
            generated_path.read_text(encoding="utf-8") if generated_path.exists() else ""
        )

        val_ids = state["val_doc_ids"]
        if not val_ids:
            logger.info("No validation document IDs provided. Skipping validation evaluation.")
            return {
                "val_f1_history": state["val_f1_history"] + [0.0],
                "raw_val_f1_history": list(state.get("raw_val_f1_history", state["val_f1_history"]))
                + [0.0],
                "val_strict_f1_history": list(state.get("val_strict_f1_history", [])) + [0.0],
                "val_per_field_history": state.get("val_per_field_history", []) + [{}],
                "best_prompt": current_prompt or state["best_prompt"],
                "best_iteration": state["current_iteration"],
            }

        f1_score = 0.0
        raw_f1_score = 0.0
        strict_f1_score = 0.0
        raw_strict_f1_score = 0.0
        per_field_f1: dict[str, float] = {}
        strict_per_field_f1: dict[str, float] = {}
        per_field_total: dict[str, float] = {}
        reverted_to_best = False
        pareto_history = list(state.get("pareto_rollback_history", []))
        best_f1 = float(state.get("best_f1", 0.0))
        best_per_field_f1 = dict(state.get("best_per_field_f1", {}))
        best_strict_f1 = float(state.get("best_strict_f1", 0.0))
        best_strict_per_field_f1 = dict(state.get("best_strict_per_field_f1", {}))
        best_prompt = str(state.get("best_prompt", ""))
        best_iteration = int(state.get("best_iteration", 1))
        iter_num = int(state["current_iteration"])
        eval_schema_path = Path(ctx.schema_path)
        gen_schema_candidate = getattr(ctx, "generated_schema_path", None)
        if gen_schema_candidate is not None and Path(gen_schema_candidate).exists():
            eval_schema_path = Path(gen_schema_candidate)

        def _is_candidate_better(
            cand_f1: float,
            cand_strict_f1: float,
            cand_pf: dict[str, float],
            cand_strict_pf: dict[str, float],
            cand_pf_total: dict[str, float],
            cand_prompt: str,
        ) -> bool:
            has_uncompensated_col_reg = bool(
                best_per_field_f1
                and cand_pf
                and self._find_regressed_fields(
                    cand_pf,
                    best_per_field_f1,
                    cand_strict_pf,
                    best_strict_per_field_f1,
                    field_totals=cand_pf_total,
                )
            )
            strict_ok_for_best = (
                not best_prompt
                or cand_strict_f1 >= best_strict_f1 - self.pareto_regression_threshold
            )
            is_strictly_better_f1 = (cand_f1 > best_f1 + 1e-9) and strict_ok_for_best
            is_tie_better = (
                abs(cand_f1 - best_f1) <= 1e-9
                and bool(cand_prompt)
                and (
                    not best_prompt
                    or (cand_strict_f1 > best_strict_f1 + 1e-9)
                    or (
                        abs(cand_strict_f1 - best_strict_f1) <= 1e-9
                        and iter_num > best_iteration
                    )
                )
            )
            return (
                not has_uncompensated_col_reg
                and (is_strictly_better_f1 or is_tie_better)
            )

        try:
            enable_judge = getattr(ctx, "enable_semantic_judge", True) is not False
            selection_metric = getattr(ctx, "selection_metric", "micro_f1")
            if selection_metric not in ("micro_f1", "macro_f1"):
                selection_metric = "micro_f1"
            schema_text_for_key = (
                eval_schema_path.read_text(encoding="utf-8")
                if eval_schema_path.exists()
                else ""
            )
            doc_repo = DocumentRepository(ingestion_dir=ctx.ingestion_dir)
            gt_hash = (
                hashlib.sha256(Path(ctx.active_gt_path).read_bytes()).hexdigest()
                if Path(ctx.active_gt_path).exists()
                else ""
            )
            val_md_hashes = {
                normalize_document_key(v_id): hashlib.sha256(
                    (
                        doc_repo.get_canonical_manifest_text(normalize_document_key(v_id))
                        or ""
                    ).encode("utf-8")
                ).hexdigest()
                for v_id in sorted(val_ids)
            }

            fp = build_extraction_judge_fingerprint(ctx)

            def _compute_val_cache_key(prompt_text: str, schema_text: str) -> str:
                return hashlib.sha256(
                    json.dumps(
                        {
                            "prompt": prompt_text,
                            "schema": schema_text,
                            "judge": enable_judge,
                            "selection_metric": selection_metric,
                            "val_ids": sorted(val_ids),
                            "gt_hash": gt_hash,
                            "val_md_hashes": val_md_hashes,
                            **fp,
                        },
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest()

            candidate_cache_key = _compute_val_cache_key(current_prompt, schema_text_for_key)
            val_cache_key = candidate_cache_key

            val_cache_path: Optional[Path] = None
            artifacts_mgr = getattr(ctx, "artifacts", None)
            if artifacts_mgr is not None and hasattr(artifacts_mgr, "get_path"):
                cand_cache_path = artifacts_mgr.get_path(
                    "", "", "val_metrics.json", iteration=iter_num
                )
                if isinstance(cand_cache_path, Path):
                    val_cache_path = cand_cache_path

            used_cache = False
            if (
                getattr(ctx, "resume", False) is True
                and val_cache_path is not None
                and val_cache_path.exists()
            ):
                try:
                    cached_val = json.loads(val_cache_path.read_text(encoding="utf-8"))
                    cached_keys = {
                        k
                        for k in (
                            cached_val.get("cache_key"),
                            cached_val.get("candidate_cache_key"),
                            cached_val.get("effective_cache_key"),
                        )
                        if k
                    }
                    if val_cache_key in cached_keys:
                        f1_score = float(cached_val["f1_score"])
                        raw_f1_score = float(cached_val.get("raw_f1_score", f1_score))
                        strict_f1_score = float(
                            cached_val.get(
                                "strict_micro_f1"
                                if selection_metric == "micro_f1"
                                else "strict_macro_f1",
                                f1_score,
                            )
                        )
                        raw_strict_f1_score = float(
                            cached_val.get("raw_strict_f1_score", strict_f1_score)
                        )
                        per_field_f1 = dict(cached_val.get("per_field_f1", {}))
                        strict_per_field_f1 = dict(cached_val.get("strict_per_field_f1", {}))
                        per_field_total = dict(cached_val.get("per_field_total", {}))
                        cached_pareto = cached_val.get("pareto_rollback")
                        if isinstance(cached_pareto, dict):
                            pareto_history.append(cached_pareto)
                        reverted_to_best = bool(
                            cached_val.get("reverted_to_best", False)
                            or ((cached_pareto or {}).get("accepted") is False)
                        )
                        effective_key = cached_val.get("effective_cache_key") or cached_val.get(
                            "cache_key"
                        )
                        if val_cache_key != effective_key:
                            if reverted_to_best and iter_num >= 2 and best_prompt:
                                self._sync_iteration_generalization_from_best(
                                    ctx=ctx,
                                    iter_num=iter_num,
                                    best_k=best_iteration,
                                    best_prompt=best_prompt,
                                    eval_schema_path=eval_schema_path,
                                    generated_path=generated_path,
                                )
                                current_prompt = best_prompt
                            elif (
                                not reverted_to_best
                                and isinstance(cached_pareto, dict)
                                and cached_pareto.get("accepted") is True
                            ):
                                rollback_targets = list(cached_pareto.get("rollback_targets") or [])
                                if rollback_targets:
                                    self._rollback_column_artifacts_and_schema(
                                        ctx,
                                        iter_num,
                                        best_iteration,
                                        rollback_targets,
                                        eval_schema_path,
                                    )
                                eff_prompt = cached_val.get("effective_prompt")
                                if isinstance(eff_prompt, str) and eff_prompt:
                                    atomic_write_text(generated_path, eff_prompt)
                                    if artifacts_mgr is not None and hasattr(
                                        artifacts_mgr, "get_path"
                                    ):
                                        iter_p = artifacts_mgr.get_path(
                                            "generalization",
                                            "",
                                            "candidate_prompt.txt",
                                            iteration=iter_num,
                                        )
                                        if isinstance(iter_p, Path):
                                            atomic_write_text(iter_p, eff_prompt)
                                            stale_hash = iter_p.with_suffix(".txt.sha256")
                                            if stale_hash.exists():
                                                stale_hash.unlink()
                                    current_prompt = eff_prompt
                        used_cache = True
                        logger.info(
                            f"Iter {iter_num}: Loaded cached validation F1={f1_score:.4f} from "
                            f"{val_cache_path}"
                        )
                except Exception as cache_exc:
                    logger.debug(
                        f"Could not read cached validation metrics {val_cache_path}: {cache_exc}"
                    )

            if not used_cache:
                eval_out = self._evaluate_prompt_on_val(
                    ctx=ctx,
                    val_ids=val_ids,
                    eval_schema_path=eval_schema_path,
                    generated_path=generated_path,
                    selection_metric=selection_metric,
                    enable_judge=enable_judge,
                )
                f1_score = float(eval_out["f1_score"])
                raw_f1_score = f1_score
                strict_f1_score = float(
                    eval_out.get(
                        "strict_f1_score",
                        eval_out.get(
                            "strict_micro_f1"
                            if selection_metric == "micro_f1"
                            else "strict_macro_f1",
                            f1_score,
                        ),
                    )
                )
                raw_strict_f1_score = strict_f1_score
                per_field_f1 = dict(eval_out.get("per_field_f1", {}))
                strict_per_field_f1 = dict(eval_out.get("strict_per_field_f1", {}))
                per_field_total = dict(eval_out.get("per_field_total", {}))
                pareto_event: Optional[dict[str, Any]] = None
                reverted_to_best = False

                # Per-Column Dual-Gate (semantic + strict) & Row-Level Pareto Auto-Rollback when
                # iter >= 2
                if iter_num >= 2 and best_prompt and current_prompt:
                    regressed_fields = (
                        self._find_regressed_fields(
                            per_field_f1,
                            best_per_field_f1,
                            strict_per_field_f1,
                            best_strict_per_field_f1,
                            field_totals=per_field_total,
                        )
                        if (best_per_field_f1 and per_field_f1)
                        else []
                    )
                    row_only_regression = not regressed_fields and (
                        (f1_score < best_f1 - self.pareto_regression_threshold)
                        or (strict_f1_score < best_strict_f1 - self.pareto_regression_threshold)
                    )
                    if regressed_fields or row_only_regression:
                        deltas = {
                            f: round(per_field_f1[f] - best_per_field_f1[f], 6)
                            for f in regressed_fields
                            if f in per_field_f1 and f in best_per_field_f1
                        }
                        strict_deltas = {
                            f: round(strict_per_field_f1[f] - best_strict_per_field_f1[f], 6)
                            for f in regressed_fields
                            if f in strict_per_field_f1 and f in best_strict_per_field_f1
                        }
                        if row_only_regression:
                            logger.warning(
                                f"Iter {iter_num}: Row-only Pareto regression detected "
                                f"(F1 {f1_score:.4f} vs best {best_f1:.4f}, "
                                f"strict_F1 {strict_f1_score:.4f} vs best {best_strict_f1:.4f}, "
                                f"threshold=-{self.pareto_regression_threshold}); rolling back "
                                "'rows'."
                            )
                            rollback_targets = ["rows"]
                        else:
                            logger.warning(
                                f"Iter {iter_num}: Pareto Auto-Rollback triggered for regressed "
                                "fields "
                                f"{regressed_fields} (deltas={deltas}, strict_deltas="
                                f"{strict_deltas}, "
                                f"threshold=-{self.pareto_regression_threshold})"
                            )
                            uniform_all_regressed = (
                                len(regressed_fields) == len(per_field_f1) and len(per_field_f1) > 1
                            )
                            rollback_targets = (
                                ["rows"] + regressed_fields
                                if uniform_all_regressed
                                else regressed_fields
                            )
                        repaired_prompt = replace_prompt_sections(
                            current_prompt, best_prompt, rollback_targets
                        )
                        if artifacts_mgr is not None and hasattr(artifacts_mgr, "get_path"):
                            iter_p = artifacts_mgr.get_path(
                                "generalization", "", "candidate_prompt.txt", iteration=iter_num
                            )
                            if isinstance(iter_p, Path) and iter_p.exists():
                                shutil.copy2(iter_p, iter_p.with_suffix(".pre_rollback.txt"))

                        schema_changed = self._rollback_column_artifacts_and_schema(
                            ctx, iter_num, best_iteration, rollback_targets, eval_schema_path
                        )

                        if repaired_prompt != current_prompt or schema_changed:
                            atomic_write_text(generated_path, repaired_prompt)
                            if artifacts_mgr is not None and hasattr(artifacts_mgr, "get_path"):
                                iter_p = artifacts_mgr.get_path(
                                    "generalization", "", "candidate_prompt.txt", iteration=iter_num
                                )
                                if isinstance(iter_p, Path):
                                    atomic_write_text(iter_p, repaired_prompt)
                                    stale_hash = iter_p.with_suffix(".txt.sha256")
                                    if stale_hash.exists():
                                        stale_hash.unlink()

                            target_schema_path = self._resolve_writable_schema_target(
                                ctx, eval_schema_path
                            )
                            repaired_schema_path = (
                                target_schema_path
                                if target_schema_path is not None and target_schema_path.exists()
                                else eval_schema_path
                            )
                            repaired_out = self._evaluate_prompt_on_val(
                                ctx=ctx,
                                val_ids=val_ids,
                                eval_schema_path=repaired_schema_path,
                                generated_path=generated_path,
                                selection_metric=selection_metric,
                                enable_judge=enable_judge,
                            )
                            repaired_f1 = float(repaired_out["f1_score"])
                            repaired_strict_f1 = float(
                                repaired_out.get(
                                    "strict_f1_score",
                                    repaired_out.get(
                                        "strict_micro_f1"
                                        if selection_metric == "micro_f1"
                                        else "strict_macro_f1",
                                        repaired_f1,
                                    ),
                                )
                            )
                            repaired_pf = dict(repaired_out.get("per_field_f1", {}))
                            repaired_strict_pf = dict(repaired_out.get("strict_per_field_f1", {}))
                            repaired_pf_total = dict(repaired_out.get("per_field_total", {}))
                            still_regressed = (
                                self._find_regressed_fields(
                                    repaired_pf,
                                    best_per_field_f1,
                                    repaired_strict_pf,
                                    best_strict_per_field_f1,
                                    field_totals=repaired_pf_total,
                                )
                                if (best_per_field_f1 and repaired_pf)
                                else []
                            )
                            accepted = (
                                (repaired_f1 >= best_f1 - 1e-9)
                                and (
                                    repaired_strict_f1
                                    >= best_strict_f1 - self.pareto_regression_threshold
                                )
                                and not still_regressed
                            )

                            pareto_event = {
                                "iteration": iter_num,
                                "regressed_fields": regressed_fields,
                                "rollback_targets": rollback_targets,
                                "pre_rollback_f1": round(f1_score, 6),
                                "pre_rollback_strict_f1": round(strict_f1_score, 6),
                                "pre_rollback_per_field_f1": dict(per_field_f1),
                                "pre_rollback_strict_per_field_f1": dict(strict_per_field_f1),
                                "post_rollback_f1": round(repaired_f1, 6),
                                "post_rollback_strict_f1": round(repaired_strict_f1, 6),
                                "post_rollback_per_field_f1": repaired_pf,
                                "post_rollback_strict_per_field_f1": repaired_strict_pf,
                                "still_regressed": still_regressed,
                                "accepted": accepted,
                            }
                            pareto_history.append(pareto_event)

                            if accepted:
                                logger.info(
                                    f"Iter {iter_num}: Per-column Pareto Auto-Rollback ACCEPTED "
                                    f"(F1 {f1_score:.4f} -> {repaired_f1:.4f}, rolled_back="
                                    f"{rollback_targets})"
                                )
                                current_prompt = repaired_prompt
                                eval_out = repaired_out
                                f1_score = repaired_f1
                                strict_f1_score = repaired_strict_f1
                                per_field_f1 = repaired_pf
                                strict_per_field_f1 = repaired_strict_pf
                                per_field_total = repaired_pf_total
                            else:
                                logger.warning(
                                    f"Iter {iter_num}: Rollback did not restore Pareto frontier "
                                    f"({repaired_f1:.4f} vs best {best_f1:.4f}, "
                                    f"strict {repaired_strict_f1:.4f} vs best {best_strict_f1:.4f},"
                                    " "
                                    f"still_regressed={still_regressed}); "
                                    f"reverting active prompt and iter_{iter_num} generalization "
                                    f"artifacts to iter_{best_iteration}."
                                )
                                self._sync_iteration_generalization_from_best(
                                    ctx=ctx,
                                    iter_num=iter_num,
                                    best_k=best_iteration,
                                    best_prompt=best_prompt,
                                    eval_schema_path=eval_schema_path,
                                    generated_path=generated_path,
                                )
                                current_prompt = best_prompt
                                f1_score = best_f1
                                strict_f1_score = best_strict_f1
                                per_field_f1 = dict(best_per_field_f1)
                                strict_per_field_f1 = dict(best_strict_per_field_f1)
                                reverted_to_best = True
                        else:
                            logger.warning(
                                f"Iter {iter_num}: Section replacement produced no diff for "
                                f"{rollback_targets}; "
                                f"reverting active prompt and iter_{iter_num} generalization "
                                f"artifacts to iter_{best_iteration}."
                            )
                            pareto_event = {
                                "iteration": iter_num,
                                "regressed_fields": regressed_fields,
                                "rollback_targets": rollback_targets,
                                "pre_rollback_f1": round(f1_score, 6),
                                "pre_rollback_strict_f1": round(strict_f1_score, 6),
                                "pre_rollback_per_field_f1": dict(per_field_f1),
                                "pre_rollback_strict_per_field_f1": dict(strict_per_field_f1),
                                "post_rollback_f1": round(f1_score, 6),
                                "post_rollback_strict_f1": round(strict_f1_score, 6),
                                "post_rollback_per_field_f1": dict(per_field_f1),
                                "post_rollback_strict_per_field_f1": dict(strict_per_field_f1),
                                "still_regressed": list(regressed_fields),
                                "accepted": False,
                            }
                            pareto_history.append(pareto_event)
                            self._sync_iteration_generalization_from_best(
                                ctx=ctx,
                                iter_num=iter_num,
                                best_k=best_iteration,
                                best_prompt=best_prompt,
                                eval_schema_path=eval_schema_path,
                                generated_path=generated_path,
                            )
                            current_prompt = best_prompt
                            f1_score = best_f1
                            strict_f1_score = best_strict_f1
                            per_field_f1 = dict(best_per_field_f1)
                            strict_per_field_f1 = dict(best_strict_per_field_f1)
                            reverted_to_best = True
                    elif (f1_score < best_f1 - 1e-9) or (
                        abs(f1_score - best_f1) <= 1e-9
                        and strict_f1_score < best_strict_f1 - 1e-9
                    ):
                        logger.info(
                            f"Iter {iter_num}: Validation score ({f1_score:.4f}, strict="
                            f"{strict_f1_score:.4f}) "
                            f"below best ({best_f1:.4f}, strict={best_strict_f1:.4f}) with "
                            "regressed_fields=[]; "
                            f"syncing active prompt and iter_{iter_num} generalization artifacts "
                            f"from iter_{best_iteration} to prevent base drift."
                        )
                        self._sync_iteration_generalization_from_best(
                            ctx=ctx,
                            iter_num=iter_num,
                            best_k=best_iteration,
                            best_prompt=best_prompt,
                            eval_schema_path=eval_schema_path,
                            generated_path=generated_path,
                        )
                        current_prompt = best_prompt
                        f1_score = best_f1
                        strict_f1_score = best_strict_f1
                        per_field_f1 = dict(best_per_field_f1)
                        strict_per_field_f1 = dict(best_strict_per_field_f1)
                        reverted_to_best = True

                # Base drift guard: if best_prompt is not updated on iter >= 2, always sync from
                # best_k
                if (
                    iter_num >= 2
                    and best_prompt
                    and not reverted_to_best
                    and not _is_candidate_better(
                        f1_score,
                        strict_f1_score,
                        per_field_f1,
                        strict_per_field_f1,
                        per_field_total,
                        current_prompt,
                    )
                ):
                    logger.info(
                        f"Iter {iter_num}: Candidate did not improve best frontier "
                        f"(F1={f1_score:.4f}, strict={strict_f1_score:.4f} vs best={best_f1:.4f}, "
                        f"strict={best_strict_f1:.4f}); "
                        f"syncing active prompt and iter_{iter_num} artifacts from iter_"
                        f"{best_iteration} to prevent base drift."
                    )
                    self._sync_iteration_generalization_from_best(
                        ctx=ctx,
                        iter_num=iter_num,
                        best_k=best_iteration,
                        best_prompt=best_prompt,
                        eval_schema_path=eval_schema_path,
                        generated_path=generated_path,
                    )
                    current_prompt = best_prompt
                    f1_score = best_f1
                    strict_f1_score = best_strict_f1
                    per_field_f1 = dict(best_per_field_f1)
                    strict_per_field_f1 = dict(best_strict_per_field_f1)
                    reverted_to_best = True

                target_schema_path = self._resolve_writable_schema_target(
                    ctx, eval_schema_path
                )
                effective_final_schema = (
                    target_schema_path
                    if target_schema_path is not None and target_schema_path.exists()
                    else eval_schema_path
                )
                final_schema_text = (
                    effective_final_schema.read_text(encoding="utf-8")
                    if effective_final_schema.exists()
                    else ""
                )
                effective_cache_key = _compute_val_cache_key(current_prompt, final_schema_text)
                val_cache_key = effective_cache_key
                if reverted_to_best:
                    best_cached_payload: dict[str, Any] = {}
                    if artifacts_mgr is not None and hasattr(artifacts_mgr, "get_path"):
                        best_cache_p = artifacts_mgr.get_path(
                            "", "", "val_metrics.json", iteration=best_iteration
                        )
                        if isinstance(best_cache_p, Path) and best_cache_p.exists():
                            try:
                                best_cached_payload = json.loads(
                                    best_cache_p.read_text(encoding="utf-8")
                                )
                            except Exception:
                                best_cached_payload = {}
                    eval_out = {
                        "evaluated_count": eval_out.get("evaluated_count", 1),
                        "macro_f1": best_cached_payload.get("macro_f1", best_f1),
                        "micro_f1": best_cached_payload.get("micro_f1", best_f1),
                        "strict_micro_f1": best_cached_payload.get(
                            "strict_micro_f1", best_strict_f1
                        ),
                        "strict_macro_f1": best_cached_payload.get(
                            "strict_macro_f1", best_strict_f1
                        ),
                        "judge_parse_failures": best_cached_payload.get(
                            "judge_parse_failures", 0
                        ),
                        "judge_api_errors": best_cached_payload.get(
                            "judge_api_errors", 0
                        ),
                        "doc_scores": best_cached_payload.get(
                            "doc_scores", eval_out.get("doc_scores", {})
                        ),
                    }

                if val_cache_path is not None and eval_out.get("evaluated_count", 0) > 0:
                    try:
                        cache_payload: dict[str, Any] = {
                            "iteration": iter_num,
                            "cache_key": effective_cache_key,
                            "candidate_cache_key": candidate_cache_key,
                            "effective_cache_key": effective_cache_key,
                            "selection_metric": selection_metric,
                            "f1_score": f1_score,
                            "raw_f1_score": raw_f1_score,
                            "macro_f1": eval_out["macro_f1"],
                            "micro_f1": eval_out["micro_f1"],
                            "strict_micro_f1": eval_out["strict_micro_f1"],
                            "strict_macro_f1": eval_out["strict_macro_f1"],
                            "raw_strict_f1_score": raw_strict_f1_score,
                            "per_field_f1": per_field_f1,
                            "strict_per_field_f1": strict_per_field_f1,
                            "per_field_total": per_field_total,
                            "judge_parse_failures": eval_out.get("judge_parse_failures", 0),
                            "judge_api_errors": eval_out.get("judge_api_errors", 0),
                            "doc_scores": eval_out["doc_scores"],
                            "pareto_rollback": pareto_event,
                            "reverted_to_best": reverted_to_best,
                        }
                        if isinstance(pareto_event, dict) and pareto_event.get("accepted") is True:
                            cache_payload["effective_prompt"] = current_prompt
                        atomic_write_json(
                            val_cache_path,
                            cache_payload,
                            indent=2,
                        )
                    except Exception as write_exc:
                        logger.debug(
                            f"Could not write validation cache {val_cache_path}: {write_exc}"
                        )

        except Exception as e:
            logger.warning(f"Error during validation evaluation: {e}")
            raw_f1_score = 0.0
            f1_score = 0.0
            if iter_num >= 2 and best_prompt:
                try:
                    self._sync_iteration_generalization_from_best(
                        ctx=ctx,
                        iter_num=iter_num,
                        best_k=best_iteration,
                        best_prompt=best_prompt,
                        eval_schema_path=eval_schema_path,
                        generated_path=generated_path,
                    )
                except Exception as sync_exc:
                    logger.warning(
                        f"Iter {iter_num}: Failed to sync artifacts from iter_{best_iteration} "
                        f"after eval error: {sync_exc}"
                    )
                current_prompt = best_prompt
                f1_score = best_f1
                strict_f1_score = best_strict_f1
                per_field_f1 = dict(best_per_field_f1)
                strict_per_field_f1 = dict(best_strict_per_field_f1)
                reverted_to_best = True

        new_history = state["val_f1_history"] + [f1_score]
        new_raw_history = list(state.get("raw_val_f1_history", state["val_f1_history"])) + [
            raw_f1_score
        ]
        new_strict_history = list(state.get("val_strict_f1_history", [])) + [strict_f1_score]
        new_pf_history = state.get("val_per_field_history", []) + [per_field_f1]

        if not reverted_to_best and _is_candidate_better(
            f1_score,
            strict_f1_score,
            per_field_f1,
            strict_per_field_f1,
            per_field_total,
            current_prompt,
        ):
            logger.info(
                f"Updating best validation F1 score: {f1_score:.4f} (previous: {best_f1:.4f}) "
                f"at iteration {iter_num}"
            )
            best_f1 = f1_score
            best_per_field_f1 = dict(per_field_f1)
            best_strict_f1 = strict_f1_score
            best_strict_per_field_f1 = dict(strict_per_field_f1)
            best_prompt = current_prompt
            best_iteration = iter_num

        return {
            "val_f1_history": new_history,
            "raw_val_f1_history": new_raw_history,
            "val_strict_f1_history": new_strict_history,
            "val_per_field_history": new_pf_history,
            "best_f1": best_f1,
            "best_per_field_f1": best_per_field_f1,
            "best_strict_f1": best_strict_f1,
            "best_strict_per_field_f1": best_strict_per_field_f1,
            "best_prompt": best_prompt,
            "best_iteration": best_iteration,
            "pareto_rollback_history": pareto_history,
        }

    def _early_stop_criteria_met(self, state: SemanticOptimizationState) -> bool:
        """Return True iff F1 threshold, min_train_docs, and strict_f1_threshold are all met."""
        val_history = state.get("val_f1_history", [])
        current_f1 = float(val_history[-1]) if val_history else 0.0
        f1_thresh = float(state.get("f1_threshold", self.f1_threshold))
        if current_f1 < f1_thresh:
            return False

        ctx = state.get("context", self.context)
        raw_min_docs = state.get("min_train_docs", None)
        if not isinstance(raw_min_docs, int) or isinstance(raw_min_docs, bool):
            ctx_min_docs = getattr(ctx, "min_train_docs", None)
            raw_min_docs = (
                ctx_min_docs
                if isinstance(ctx_min_docs, int) and not isinstance(ctx_min_docs, bool)
                else self.min_train_docs
            )
        train_docs = state.get("train_doc_ids", [])
        active_docs = state.get("active_doc_ids", [])
        required_docs = min(raw_min_docs, len(train_docs)) if train_docs else raw_min_docs
        if len(active_docs) < required_docs:
            return False

        raw_strict_thresh = state.get("strict_f1_threshold", None)
        if not isinstance(raw_strict_thresh, (int, float)) or isinstance(raw_strict_thresh, bool):
            ctx_strict = getattr(ctx, "strict_f1_threshold", None)
            raw_strict_thresh = (
                float(ctx_strict)
                if isinstance(ctx_strict, (int, float)) and not isinstance(ctx_strict, bool)
                else self.strict_f1_threshold
            )

        if raw_strict_thresh is not None:
            val_strict_history = state.get("val_strict_f1_history", [])
            if val_strict_history:
                current_strict_f1 = float(val_strict_history[-1])
            else:
                current_strict_f1 = float(state.get("best_strict_f1", 0.0) or 0.0)
            if current_strict_f1 < float(raw_strict_thresh):
                return False

        return True

    def _should_continue(self, state: SemanticOptimizationState) -> str:
        """Route to early stop, next iteration, or finalize."""
        if self._is_cancelled(state):
            logger.info("Cancellation requested; routing SemanticOptimizationGraph to finalize.")
            return "finalize"
        if self._early_stop_criteria_met(state):
            val_history = state.get("val_f1_history", [])
            current_f1 = float(val_history[-1]) if val_history else 0.0
            logger.info(
                f"Early stopping thresholds reached: F1 {current_f1:.4f} >= "
                f"{state['f1_threshold']} "
                f"(active_docs={len(state.get('active_doc_ids', []))})"
            )
            return "early_stop"

        if len(state.get("active_doc_ids", [])) < len(state["train_doc_ids"]):
            return "next_iteration"

        logger.info("All training documents processed. Finalizing.")
        return "finalize"

    def _next_iteration(self, state: SemanticOptimizationState) -> dict[str, Any]:
        """Advance iteration counter."""
        return {
            "current_iteration": state["current_iteration"] + 1,
        }

    def _finalize(self, state: SemanticOptimizationState) -> dict[str, Any]:
        """Save final prompt, best iteration artifacts, and metrics summary."""
        early_stopped = self._early_stop_criteria_met(state)

        comp_dir = state["context"].artifacts.get_phase_dir("compilation")
        comp_dir.mkdir(parents=True, exist_ok=True)
        metrics_file = comp_dir / "iteration_metrics.json"

        best_k = state.get("best_iteration", 1)
        ctx_for_cost = state.get("context", self.context)
        cost_usd_total = self._collect_total_cost_usd(ctx_for_cost)
        n_active_docs = max(1, len(state.get("active_doc_ids") or self.train_doc_ids or []))
        cost_usd_per_doc = round(cost_usd_total / n_active_docs, 8) if cost_usd_total > 0 else 0.0
        summary_data = {
            "total_iterations": state["current_iteration"],
            "best_iteration": best_k,
            "early_stopped": early_stopped,
            "best_f1": state["best_f1"],
            "best_per_field_f1": state.get("best_per_field_f1", {}),
            "best_strict_f1": state.get("best_strict_f1", 0.0),
            "best_strict_per_field_f1": state.get("best_strict_per_field_f1", {}),
            "f1_history": state["val_f1_history"],
            "raw_f1_history": state.get("raw_val_f1_history", state["val_f1_history"]),
            "per_field_history": state.get("val_per_field_history", []),
            "pareto_rollback_history": state.get("pareto_rollback_history", []),
            "train_doc_ids": state["train_doc_ids"],
            "val_doc_ids": state.get("val_doc_ids", self.val_doc_ids),
            "corrected_gt_file": str(state["context"].active_gt_path),
            "hitl_mode": getattr(
                ctx_for_cost,
                "hitl_mode",
                "interactive" if getattr(ctx_for_cost, "interactive", True) else "auto",
            ),
            "human_interventions": int(
                getattr(getattr(ctx_for_cost, "resolver", None), "human_interventions", 0) or 0
            ),
            "expert_rulings_count": len(state["context"].rulings_store.rulings),
            "cost_usd_total": cost_usd_total,
            "cost_usd_per_doc": cost_usd_per_doc,
        }
        atomic_write_json(metrics_file, summary_data, indent=2)

        # Copy best iteration artifacts to root consolidation and generalization directories
        ctx: RunContext = state["context"]
        ctx.doc_ids = list(state.get("active_doc_ids") or self.train_doc_ids)
        best_cons = ctx.artifacts.get_phase_dir("consolidation", iteration=best_k)
        root_cons = ctx.artifacts.get_phase_dir("consolidation", iteration=None)
        if best_cons.exists() and best_cons != root_cons:
            shutil.copytree(best_cons, root_cons, dirs_exist_ok=True)

        best_gen = ctx.artifacts.get_phase_dir("generalization", iteration=best_k)
        root_gen = ctx.artifacts.get_phase_dir("generalization", iteration=None)
        if best_gen.exists() and best_gen != root_gen:
            shutil.copytree(best_gen, root_gen, dirs_exist_ok=True)

        raw_cfg = getattr(ctx, "config_path", None)
        cfg_path = raw_cfg if isinstance(raw_cfg, (str, Path)) else None
        best_schema_candidate = best_gen / "candidate_schema.yaml"
        if best_schema_candidate.exists():
            if getattr(ctx, "generated_schema_path", None) is not None:
                schema_out = Path(ctx.generated_schema_path).resolve()
            else:
                settings = Settings.load(config_path=cfg_path, load_env_file=False)
                schema_out = Path(settings.paths.generated_schema_file).resolve()
            schema_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_schema_candidate, schema_out)
            logger.info(f"Final best schema from iteration {best_k} saved to {schema_out}")

        # Save best prompt
        if state["best_prompt"]:
            if getattr(ctx, "generated_prompt_path", None) is not None:
                prompt_file = Path(ctx.generated_prompt_path).resolve()
            else:
                settings = Settings.load(config_path=cfg_path, load_env_file=False)
                prompt_file = Path(settings.paths.generated_prompt_file).resolve()
            atomic_write_text(prompt_file, state["best_prompt"])
            logger.info(f"Final best prompt from iteration {best_k} saved to {prompt_file}")

        return {
            "early_stopped": early_stopped,
        }

    def run(self) -> SemanticOptimizationState:
        """Run the iterative RE graph to completion."""
        initial_state: SemanticOptimizationState = {
            "current_iteration": 1,
            "train_doc_ids": self.train_doc_ids,
            "val_doc_ids": self.val_doc_ids,
            "active_doc_ids": [],
            "new_doc_ids": [],
            "current_doc_id": "",
            "iteration_mode": "anchor",
            "fallback_doc_ids": [],
            "changed_scopes": None,
            "zero_delta_iteration": False,
            "context": self.context,
            "f1_threshold": self.f1_threshold,
            "min_train_docs": self.min_train_docs,
            "strict_f1_threshold": self.strict_f1_threshold,
            "max_tool_iterations": self.max_tool_iterations,
            "val_f1_history": [],
            "raw_val_f1_history": [],
            "val_strict_f1_history": [],
            "val_per_field_history": [],
            "best_f1": 0.0,
            "best_per_field_f1": {},
            "best_strict_f1": 0.0,
            "best_strict_per_field_f1": {},
            "best_prompt": "",
            "best_iteration": 1,
            "pareto_rollback_history": [],
            "early_stopped": False,
            "step_artifacts": {},
        }

        final_state: SemanticOptimizationState = self.app.invoke(initial_state)
        return final_state
