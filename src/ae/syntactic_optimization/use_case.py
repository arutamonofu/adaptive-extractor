"""Optimize agent use case.

This use case orchestrates the entire agent optimization workflow,
from dataset preparation through optimization to agent persistence.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import dspy

from ae.core.evaluation import TaskMetric
from ae.core.exceptions import UseCaseExecutionError
from ae.core.llm import DSPyLMAdapter, LMProvider
from ae.core.llm.history_logger import save_optimization_history
from ae.core.llm.provider import TeacherWrapper
from ae.core.schema import ExtractionBundle
from ae.core.storage import DataSplitRepository, GroundTruthRepository
from ae.extraction.agent import BaseAgent
from ae.extraction.manager import AgentManager
from ae.syntactic_optimization.data_validator import DataValidator
from ae.syntactic_optimization.dataset_builder import DatasetBuilder
from ae.syntactic_optimization.mipro import CheckpointingMIPROv2
from ae.syntactic_optimization.tracking import ExperimentTracker

logger = logging.getLogger(__name__)


@dataclass
class OptimizeAgentRequest:
    """Request for agent optimization.

    Attributes:
        task: Task definition to optimize for (TaskBundle).
        signature_class: DSPy signature class for the task.
        gt_path: Path to ground truth CSV.
        split_path: Path to data splits JSON.
        train_split_name: Name of training split (default: "train").
        val_split_name: Name of validation split (default: "val").
        student_lm: Student language model for optimization (LMProvider).
        teacher_lm: Optional teacher model for demonstrations (LMProvider).
        num_trials: Number of optimization trials (required).
        train_limit: Optional limit on training examples.
        val_limit: Optional limit on validation examples.
        model_version: Version string for the model.
        description: Optional description for the agent.
        seed: Random seed for reproducibility (required).
        mlflow_experiment_name: Optional MLflow experiment name.
        run_name_prefix: Optional prefix for MLflow run name (e.g., "A1_high").
        num_candidates: Number of candidate prompts to generate (required).
        max_bootstrapped_demos: Maximum number of bootstrapped demonstrations (required).
        max_labeled_demos: Maximum number of labeled demonstrations (required).
        minibatch: Whether to use minibatch evaluation (required).
        minibatch_size: Size of minibatches for evaluation (required).
        view_data_batch_size: Number of data examples to view per batch (required).
        metric_threshold: Metric threshold for early stopping (required).
        init_temperature: Initial temperature for prompt generation (required).
        verbose: Whether to enable verbose logging (default: True).
        initial_instruction_file: Path to the initial instruction file (relative to config dir).
        instruction_hash: SHA256 hash (first 12 chars) of the initial instruction.
        max_errors: Maximum number of errors allowed before stopping optimization (required).
    """

    task: ExtractionBundle
    signature_class: Any
    gt_path: Path
    split_path: Path
    student_lm: Optional[LMProvider]
    num_trials: int
    seed: int
    num_candidates: int
    max_bootstrapped_demos: int
    max_labeled_demos: int
    minibatch: bool
    minibatch_size: int
    view_data_batch_size: int
    metric_threshold: float
    init_temperature: float
    max_errors: int
    train_split_name: str = "train"
    val_split_name: str = "val"
    teacher_lm: Optional[LMProvider] = None
    train_limit: Optional[int] = None
    val_limit: Optional[int] = None
    model_version: str = "unknown"
    description: Optional[str] = None
    mlflow_experiment_name: Optional[str] = None
    run_name_prefix: Optional[str] = None
    verbose: bool = True
    initial_instruction_file: Optional[str] = None
    instruction_hash: Optional[str] = None
    cancel_event: Optional[Any] = None
    dry_run: bool = False
    enable_semantic_judge: bool = True
    semantic_judge_lm: Optional[LMProvider] = None
    config_path: Optional[Path] = None
    ingestion_dir: Optional[Path] = None
    agents_dir: Optional[Path] = None
    history_dir: Optional[Path] = None
    dataset: Optional[str] = None
    dataset_root: Optional[Path] = None
    pdf_dir: Optional[Path] = None
    schema_config: Optional[Any] = None
    optimizer: str = "mipro"
    distill_max_iterations: int = 4
    distill_min_improvement: float = 0.005
    distill_max_tool_demos: int = 3
    distill_max_extraction_demos: int = 3
    distill_max_patch_rules: int = 6
    distill_cache_teacher_traces: bool = True
    artifacts_dir: Optional[Path] = None
    save_llm_history: Optional[bool] = None
    circuit_breaker_config: Optional[Any] = None


@dataclass
class OptimizeAgentResponse:
    """Response from agent optimization.

    Attributes:
        success: Whether optimization succeeded.
        agent_path: Path to saved agent (if successful).
        final_metrics: Final validation metrics.
        trial_count: Number of trials completed.
        error_message: Error message (if failed).
        optimization_config: Configuration used for optimization.
        history_saved: Whether optimization LLM history was already persisted.
    """

    success: bool
    agent_path: Optional[Path] = None
    final_metrics: Optional[Dict[str, float]] = None
    trial_count: int = 0
    error_message: Optional[str] = None
    optimization_config: Optional[Dict[str, Any]] = None
    history_saved: bool = False


class SyntacticOptimizationUseCase:
    """Use case for optimizing an agent.

    This use case handles the complete agent optimization workflow:
    1. Load and prepare datasets
    2. Configure optimization
    3. Run optimization (MIPROv2)
    4. Evaluate on validation set
    5. Save optimized agent with metadata
    6. Track experiment with MLflow (optional)
    """

    def __init__(
        self,
        dataset_builder: DatasetBuilder,
        agent_manager: AgentManager,
        gt_repo: Optional[GroundTruthRepository] = None,
        split_repo: Optional[DataSplitRepository] = None,
        tracker: Optional[ExperimentTracker] = None,
        validator: Optional[DataValidator] = None,
        enable_preflight_check: bool = True,
    ):
        """Initialize the use case.

        Args:
            dataset_builder: Service for building datasets.
            agent_manager: Service for managing agents.
            gt_repo: Repository for ground truth data.
            split_repo: Repository for split configurations.
            tracker: Optional experiment tracker.
            validator: Optional data validator for pre-flight checks.
            enable_preflight_check: Whether to run pre-flight validation (default: True).
        """
        from ae.core.storage import DataSplitRepository, GroundTruthRepository
        self.dataset_builder = dataset_builder
        self.agent_manager = agent_manager
        self.gt_repo = gt_repo or GroundTruthRepository()
        self.split_repo = split_repo or DataSplitRepository()
        self.tracker = tracker
        self.validator = validator
        self.enable_preflight_check = enable_preflight_check
        self._last_distill_metrics: Optional[Dict[str, float]] = None
        self._last_distill_iterations: Optional[int] = None
        self._history_saved_in_run: bool = False

        # Only create default validator if explicitly enabled
        if enable_preflight_check and validator is None:
            self.validator = DataValidator(gt_repo=gt_repo, split_repo=split_repo)

        logger.debug(
            f"Initialized SyntacticOptimizationUseCase "
            f"(preflight_check={enable_preflight_check}, validator={validator is not None})"
        )

    def _resolve_agents_dir(self, request: OptimizeAgentRequest) -> Path:
        """Resolve agents directory from request, repository, or active dataset PathsConfig."""
        explicit = request.agents_dir or getattr(
            getattr(self.agent_manager, "agent_repo", None), "agents_dir", None
        )
        if explicit:
            return Path(explicit)
        from ae.core.config.paths_settings import PathsConfig

        return PathsConfig().resolve_dataset(
            dataset=getattr(request, "dataset", None),
            dataset_root=getattr(request, "dataset_root", None),
        ).agents_dir

    def execute(self, request: OptimizeAgentRequest) -> OptimizeAgentResponse:
        """Execute the agent optimization workflow.

        Args:
            request: Optimization request with all parameters.

        Returns:
            Response with optimization results.
        """
        try:
            self._last_distill_metrics = None
            self._last_distill_iterations = None
            self._history_saved_in_run = False
            # Get task name from config object (TaskConfig has .name attribute)
            task_name = request.task.config.name
            eff_optimizer_hdr = (
                str(getattr(request, "optimizer", "mipro") or "mipro").strip().lower()
            )
            budget_label = (
                f"up to {request.distill_max_iterations} distillation iterations"
                if eff_optimizer_hdr == "distill"
                else f"{request.num_trials} trials"
            )
            logger.info(
                f"Starting agent optimization for task '{task_name}' "
                f"(optimizer={eff_optimizer_hdr}, {budget_label})"
            )

            # Start MLflow run if tracker provided
            if self.tracker:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                if request.run_name_prefix:
                    run_name = f"{request.run_name_prefix}_{timestamp}"
                else:
                    run_name = f"optimization_{timestamp}"
                self.tracker.start_run(run_name=run_name)

            # Step 1: Load ground truth (once, reuse for validation and dataset building)
            logger.info(f"Loading ground truth from {request.gt_path}")
            gt_data = self.gt_repo.load(request.gt_path, request.task.row_converter)

            # Step 1.5: Pre-flight validation (optional, enabled by default)
            if self.enable_preflight_check:
                self._run_preflight_check(request, gt_data)
            else:
                logger.debug("Pre-flight validation skipped (disabled)")

            # Step 2: Prepare datasets
            trainset, valset = self._prepare_datasets(request, gt_data)

            if not trainset:
                raise UseCaseExecutionError(
                    "OptimizeAgent",
                    "Training set is empty. Cannot optimize."
                )

            if not valset:
                raise UseCaseExecutionError(
                    "OptimizeAgent",
                    "Validation set is empty. Cannot evaluate."
                )

            logger.info(f"Dataset sizes: train={len(trainset)}, val={len(valset)}")

            if request.dry_run:
                validator = self.validator or DataValidator(
                    gt_repo=self.gt_repo, split_repo=self.split_repo
                )
                train_val_res = validator.validate_dataset(trainset, request.train_split_name)
                val_val_res = validator.validate_dataset(valset, request.val_split_name)

                validator.log_validation_result(train_val_res, "Train Dataset Validation")
                validator.log_validation_result(val_val_res, "Validation Dataset Validation")

                if not train_val_res.success or not val_val_res.success:
                    errors = train_val_res.errors + val_val_res.errors
                    error_msg = f"Dataset dry run validation failed with {len(errors)} error(s):\n"
                    for i, error in enumerate(errors, 1):
                        error_msg += f"  {i}. {error}\n"
                    raise UseCaseExecutionError("OptimizeAgent (Dry Run)", error_msg)

                logger.info(
                    "✓ Dry run dataset checks completed successfully. All datasets are valid."
                )
                return OptimizeAgentResponse(
                    success=True,
                    agent_path=None,
                    final_metrics={"train_size": len(trainset), "val_size": len(valset)},
                    trial_count=0,
                    optimization_config={},
                )

            # Step 3: Create metric
            metric = self._create_metric(request)

            # Step 4: Create base agent
            base_agent = self._create_base_agent(request, request.signature_class)

            # Step 5: Configure optimization
            config = self._build_optimization_config(request, len(trainset), len(valset))

            # Log config to MLflow
            if self.tracker:
                self.tracker.log_params(config)

            # Step 6: Run optimization
            eff_optimizer = str(getattr(request, "optimizer", "mipro") or "mipro").strip().lower()
            if eff_optimizer == "distill":
                logger.info(
                    f"Running syntactic optimization (optimizer={eff_optimizer}, "
                    f"max_iterations={request.distill_max_iterations}, seed={request.seed})"
                )
            else:
                logger.info(
                    f"Running syntactic optimization (optimizer={eff_optimizer}, "
                    f"trials={request.num_trials}, seed={request.seed})"
                )
            optimized_agent = self._run_optimization(
                base_agent=base_agent,
                trainset=trainset,
                valset=valset,
                metric=metric,
                request=request,
            )

            # Step 7: Evaluate on validation set (reuse distiller valset evaluation when available)
            if eff_optimizer == "distill" and self._last_distill_metrics is not None:
                final_metrics = dict(self._last_distill_metrics)
            else:
                final_metrics = self._evaluate_agent(optimized_agent, valset, metric)

            logger.info(f"Optimization complete. Final metrics: {final_metrics}")

            # Step 8: Save optimized agent
            agent_path = self._save_agent(
                agent=optimized_agent,
                request=request,
                metrics=final_metrics,
                config=config,
            )

            # Log to MLflow
            if self.tracker:
                self.tracker.log_optimization_results(
                    metrics=final_metrics,
                    config=config,
                    agent_path=agent_path,
                    task_name=request.task.config.name,
                    dspy_model=optimized_agent,
                )

            # Remove checkpoint after successful completion
            agents_dir = self._resolve_agents_dir(request)
            checkpoint_path = Path(agents_dir) / f"{request.task.config.name}_checkpoint.json"
            if checkpoint_path.exists():
                try:
                    checkpoint_path.unlink()
                    logger.info("Cleaned up optimization checkpoint.")
                except Exception as e:
                    logger.warning(f"Failed to clean up checkpoint: {e}")

            # Success!
            trial_count = (
                self._last_distill_iterations
                if eff_optimizer == "distill" and self._last_distill_iterations is not None
                else request.num_trials
            )
            return OptimizeAgentResponse(
                success=True,
                agent_path=agent_path,
                final_metrics=final_metrics,
                trial_count=trial_count,
                optimization_config=config,
                history_saved=self._history_saved_in_run,
            )

        except Exception as e:
            logger.error(f"Optimization failed: {e}", exc_info=True)

            return OptimizeAgentResponse(
                success=False,
                error_message=str(e),
                trial_count=0,
                history_saved=self._history_saved_in_run,
            )

        finally:
            # End MLflow run
            if self.tracker:
                self.tracker.end_run()

    def _prepare_datasets(
        self, request: OptimizeAgentRequest, gt_data: Dict[str, Any]
    ) -> Tuple[List[dspy.Example], List[dspy.Example]]:
        """Prepare training and validation datasets."""
        logger.info("Preparing datasets...")

        # Build training set
        trainset = self.dataset_builder.build_from_split(
            task=request.task,
            gt_path=request.gt_path,
            split_path=request.split_path,
            split_name=request.train_split_name,
            gt_data=gt_data,
            limit=request.train_limit,
            seed=request.seed,
        )

        # Build validation set
        valset = self.dataset_builder.build_from_split(
            task=request.task,
            gt_path=request.gt_path,
            split_path=request.split_path,
            split_name=request.val_split_name,
            gt_data=gt_data,
            limit=request.val_limit,
            seed=request.seed,
        )

        logger.info(
            f"Datasets prepared: Train={len(trainset)}, Val={len(valset)}"
        )

        return trainset, valset

    def _create_metric(self, request: OptimizeAgentRequest) -> TaskMetric:
        """Create evaluation metric for the task."""
        task_config = request.task.config
        judge_lm = getattr(request, "semantic_judge_lm", None)
        if judge_lm is None:
            try:
                from ae.core.config.llm_settings import ConfigurableModelSpec, LLMInstanceConfig
                from ae.core.config.settings import Settings
                from ae.core.llm.provider import create_lm

                settings = Settings.load(
                    config_path=getattr(request, "config_path", None),
                    load_env_file=False,
                )
                llm_cfg = getattr(settings, "llm", None) or getattr(
                    getattr(settings, "syntactic_optimization", None), "llm", None
                )
                judge_cfg = None
                if hasattr(settings, "get_semantic_judge_llm_config"):
                    cand = settings.get_semantic_judge_llm_config()
                    if isinstance(cand, LLMInstanceConfig):
                        judge_cfg = cand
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
                    judge_lm = create_lm(
                        judge_cfg,
                        circuit_breaker_config=getattr(settings, "circuit_breaker", None),
                        enable_circuit_breaker=bool(getattr(settings, "circuit_breaker", None)),
                        enable_cache=bool(getattr(judge_cfg, "enable_cache", False)),
                    )
            except Exception as exc:
                logger.debug(f"Could not resolve semantic_judge from config: {exc}")

        if judge_lm is not None:
            student_lm_adapter = self._to_dspy_lm(judge_lm)
        else:
            student_lm_adapter = self._to_dspy_lm(request.student_lm)

        task_config = request.task.config
        schema_cfg = self._resolve_schema_config(request)
        cfg_source = schema_cfg if schema_cfg is not None else task_config

        def _pick(attr: str, expected_types: Any) -> Any:
            val = getattr(cfg_source, attr, None)
            if isinstance(val, expected_types):
                return val
            fallback = getattr(task_config, attr, None)
            return fallback if isinstance(fallback, expected_types) else None

        field_constraints = _pick("field_constraints", dict)
        field_validators = _pick("field_validators", dict)
        raw_unit_pairs = _pick("unit_pairs", (list, tuple))
        unit_pairs = [tuple(p) for p in raw_unit_pairs] if raw_unit_pairs is not None else None
        field_specs = _pick("fields", dict)
        raw_dedup = _pick("dedup_key_fields", (list, tuple))
        dedup_key_fields = list(raw_dedup) if raw_dedup is not None else None
        field_descriptions = _pick("judge_field_descriptions", dict) or _pick(
            "field_descriptions", dict
        )
        return TaskMetric(
            task_config={
                "compare_fields": task_config.compare_fields,
                "name": task_config.name,
            },
            float_tolerance=task_config.float_tolerance,
            student_llm=student_lm_adapter,
            field_descriptions=field_descriptions,
            enable_semantic_judge=request.enable_semantic_judge,
            field_constraints=field_constraints,
            field_validators=field_validators,
            unit_pairs=unit_pairs,  # type: ignore[arg-type]
            field_specs=field_specs,
            dedup_key_fields=dedup_key_fields,
        )

    def _resolve_schema_config(self, request: OptimizeAgentRequest) -> Optional[Any]:
        """Resolve SchemaConfig from request.schema_config or request.task.config."""
        schema_cfg = getattr(request, "schema_config", None)
        if schema_cfg is None:
            from ae.core.schema.config import SchemaConfig

            task_cfg = getattr(getattr(request, "task", None), "config", None)
            if isinstance(task_cfg, SchemaConfig):
                schema_cfg = task_cfg
        return schema_cfg

    def _resolve_execution_policies(
        self, request: OptimizeAgentRequest
    ) -> Tuple[Optional[Any], bool]:
        """Resolve circuit_breaker_config and save_llm_history from request or Settings."""
        cb_cfg = getattr(request, "circuit_breaker_config", None)
        save_hist = getattr(request, "save_llm_history", None)
        if cb_cfg is not None and save_hist is not None:
            return cb_cfg, bool(save_hist)

        try:
            from ae.core.config.settings import Settings

            settings = Settings.load(
                config_path=getattr(request, "config_path", None),
                load_env_file=False,
            )
            if cb_cfg is None:
                cb_cfg = getattr(settings, "circuit_breaker", None)
            if save_hist is None:
                syn_cfg = getattr(settings, "syntactic_optimization", None)
                if syn_cfg is not None and hasattr(syn_cfg, "save_llm_history"):
                    save_hist = bool(syn_cfg.save_llm_history)
        except Exception as exc:
            logger.debug(f"Could not load Settings for execution policies: {exc}")

        return cb_cfg, (True if save_hist is None else bool(save_hist))

    def _build_extraction_client(
        self,
        lm: Any,
        request: OptimizeAgentRequest,
        *,
        circuit_breaker_config: Optional[Any],
        save_llm_history: bool,
    ) -> Tuple[Optional[Any], Optional[Any]]:
        """Resolve ExtractionClient or BaseChatModel from an LM wrapper with policy propagation."""
        from langchain_core.language_models.chat_models import BaseChatModel

        from ae.core.config.llm_settings import LLMInstanceConfig
        from ae.extraction.client import ExtractionClient

        client: Optional[Any] = None
        chat_model: Optional[Any] = None
        if isinstance(lm, ExtractionClient):
            client = lm
        elif isinstance(lm, BaseChatModel):
            chat_model = lm
        else:
            llm_cfg = getattr(lm, "_config", None)
            if not isinstance(llm_cfg, LLMInstanceConfig):
                llm_cfg = getattr(lm, "llm_config", None)
            if not isinstance(llm_cfg, LLMInstanceConfig):
                inner_prov = getattr(lm, "_llm_provider", None) or getattr(lm, "provider", None)
                llm_cfg = getattr(inner_prov, "_config", None) if inner_prov is not None else None
            if isinstance(llm_cfg, LLMInstanceConfig):
                client = ExtractionClient(
                    config=llm_cfg,
                    circuit_breaker_config=circuit_breaker_config,
                    enable_circuit_breaker=circuit_breaker_config is not None,
                    save_llm_history=save_llm_history,
                    config_path=getattr(request, "config_path", None),
                    dataset=getattr(request, "dataset", None),
                    dataset_root=getattr(request, "dataset_root", None),
                    pdf_dir=getattr(request, "pdf_dir", None),
                    ingestion_dir=getattr(request, "ingestion_dir", None),
                )
        return client, chat_model

    def _to_dspy_lm(self, lm: Any) -> Any:
        (
            "Convert LMProvider, ExtractionClient, BaseChatModel, or dspy.LM to a callable LM "
            "adapter."
        )
        if lm is None:
            return None
        if isinstance(lm, dspy.LM):
            return lm
        if hasattr(lm, "get_dspy_adapter"):
            return lm.get_dspy_adapter()

        from langchain_core.language_models.chat_models import BaseChatModel

        if isinstance(lm, BaseChatModel):
            def _chat_proposer(
                messages: Optional[List[Dict[str, Any]]] = None,
                prompt: Optional[str] = None,
                **_kw: Any,
            ) -> List[str]:
                from langchain_core.messages import HumanMessage, SystemMessage

                lc_msgs: List[Any] = []
                if messages:
                    for m in messages:
                        role = str(m.get("role", "user")).lower() if isinstance(m, dict) else "user"
                        content = m.get("content", "") if isinstance(m, dict) else str(m)
                        if role == "system":
                            lc_msgs.append(SystemMessage(content=str(content)))
                        else:
                            lc_msgs.append(HumanMessage(content=str(content)))
                elif prompt is not None:
                    lc_msgs.append(HumanMessage(content=str(prompt)))
                res = lm.invoke(lc_msgs)
                return [str(getattr(res, "content", res) or "")]

            return _chat_proposer

        inner_prov = getattr(lm, "_llm_provider", None)
        if inner_prov is not None:
            return DSPyLMAdapter(inner_prov)
        return DSPyLMAdapter(lm)

    def _build_history_lm(
        self,
        lm: Any,
        client: Optional[Any],
        history_dir: Path,
        timestamp: str,
    ) -> Any:
        """Combine LMProvider.history and ExtractionClient.history_recorder entries for export."""
        if lm is None and client is None:
            return None
        lm_entries = list(getattr(lm, "history", None) or []) if lm is not None else []
        client_entries: List[Dict[str, Any]] = []
        recorder = getattr(client, "history_recorder", None) if client is not None else None
        if recorder is not None:
            if getattr(recorder, "is_streaming", False):
                stream_path = getattr(recorder, "stream_path", None)
                if client is not None and hasattr(client, "save_history"):
                    try:
                        client.save_history(history_dir, timestamp=timestamp)
                    except Exception as exc:
                        logger.debug(f"Failed flushing streaming client history: {exc}")
                if stream_path is not None and Path(stream_path).exists():
                    try:
                        for line in Path(stream_path).read_text(encoding="utf-8").splitlines():
                            line_s = line.strip()
                            if line_s:
                                client_entries.append(json.loads(line_s))
                    except Exception as exc:
                        logger.debug(f"Failed reading streamed history {stream_path}: {exc}")
            elif hasattr(recorder, "get_entries"):
                try:
                    client_entries = list(recorder.get_entries() or [])
                except Exception as exc:
                    logger.debug(f"Failed reading buffered client history: {exc}")
        if not client_entries:
            return lm
        return SimpleNamespace(history=lm_entries + client_entries)

    def _save_run_history(
        self,
        *,
        request: OptimizeAgentRequest,
        agents_dir: Path,
        student_client: Optional[Any],
        teacher_client: Optional[Any],
    ) -> Optional[Dict[str, int]]:
        """Persist optimization LLM history once when save_llm_history is enabled."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        history_dir = (
            request.history_dir
            or (Path(agents_dir).parent / "logs" / "llm" / "syntactic_optimization")
        )
        student_hist = self._build_history_lm(
            request.student_lm, student_client, history_dir, timestamp
        )
        teacher_hist = self._build_history_lm(
            request.teacher_lm, teacher_client, history_dir, timestamp
        )
        counts = save_optimization_history(
            student_lm=student_hist,
            teacher_lm=teacher_hist,
            output_dir=history_dir,
            timestamp=timestamp,
        )
        self._history_saved_in_run = True
        return counts

    def _create_base_agent(
        self, request: OptimizeAgentRequest, signature_class: Any
    ) -> BaseAgent:
        """Create the base agent to optimize."""
        from ae.extraction.agent import UniversalExtractor

        cb_cfg, save_hist = self._resolve_execution_policies(request)
        client, chat_model = self._build_extraction_client(
            request.student_lm,
            request,
            circuit_breaker_config=cb_cfg,
            save_llm_history=save_hist,
        )
        schema_cfg = self._resolve_schema_config(request)

        return UniversalExtractor(
            signature_class=signature_class,
            client=client,
            chat_model=chat_model,
            ingestion_dir=getattr(request, "ingestion_dir", None),
            config_path=getattr(request, "config_path", None),
            pdf_dir=getattr(request, "pdf_dir", None),
            dataset=getattr(request, "dataset", None),
            dataset_root=getattr(request, "dataset_root", None),
            schema_config=schema_cfg,
        )

    def _run_distillation(
        self,
        base_agent: BaseAgent,
        trainset: List[dspy.Example],
        valset: List[dspy.Example],
        metric: TaskMetric,
        request: OptimizeAgentRequest,
    ) -> BaseAgent:
        """Run lightweight error-driven Teacher->Student distillation."""
        from ae.syntactic_optimization.distiller import (
            DistillationConfig,
            ErrorDrivenDistiller,
        )

        agents_dir = self._resolve_agents_dir(request)
        raw_artifacts_dir = getattr(request, "artifacts_dir", None)
        artifacts_dir = (
            Path(raw_artifacts_dir)
            if raw_artifacts_dir is not None
            else (Path(agents_dir).parent / "syntactic_optimization" / "distillation")
        )

        cb_cfg, save_hist = self._resolve_execution_policies(request)
        schema_cfg = self._resolve_schema_config(request)
        teacher_agent = None
        if request.teacher_lm is not None and not request.dry_run:
            from ae.extraction.agent import UniversalExtractor

            t_client, t_chat = self._build_extraction_client(
                request.teacher_lm,
                request,
                circuit_breaker_config=cb_cfg,
                save_llm_history=save_hist,
            )

            if t_client is not None or t_chat is not None:
                teacher_agent = UniversalExtractor(
                    signature_class=request.signature_class,
                    client=t_client,
                    chat_model=t_chat,
                    ingestion_dir=getattr(request, "ingestion_dir", None),
                    config_path=getattr(request, "config_path", None),
                    pdf_dir=getattr(request, "pdf_dir", None),
                    dataset=getattr(request, "dataset", None),
                    dataset_root=getattr(request, "dataset_root", None),
                    schema_config=schema_cfg,
                )

        proposer_lm = (
            self._to_dspy_lm(request.teacher_lm)
            if request.teacher_lm is not None
            else self._to_dspy_lm(request.student_lm)
        )
        raw_max_iters = getattr(request, "distill_max_iterations", None)
        raw_min_imp = getattr(request, "distill_min_improvement", None)
        raw_max_tool = getattr(request, "distill_max_tool_demos", None)
        raw_max_ext = getattr(request, "distill_max_extraction_demos", None)
        raw_max_rules = getattr(request, "distill_max_patch_rules", None)
        raw_cache_traces = getattr(request, "distill_cache_teacher_traces", None)
        dist_cfg = DistillationConfig(
            max_iterations=max(1, int(4 if raw_max_iters is None else raw_max_iters)),
            min_improvement=float(0.005 if raw_min_imp is None else raw_min_imp),
            max_tool_demos=max(0, int(3 if raw_max_tool is None else raw_max_tool)),
            max_extraction_demos=max(0, int(3 if raw_max_ext is None else raw_max_ext)),
            max_patch_rules=max(1, int(6 if raw_max_rules is None else raw_max_rules)),
            seed=request.seed,
            cache_teacher_traces=bool(True if raw_cache_traces is None else raw_cache_traces),
        )
        distiller = ErrorDrivenDistiller(
            metric=metric,
            teacher_agent=teacher_agent,
            proposer_lm=proposer_lm,
            config=dist_cfg,
            schema_config=schema_cfg,
            artifacts_dir=artifacts_dir,
            cancel_event=getattr(request, "cancel_event", None),
        )
        try:
            optimized_agent, dist_result = distiller.distill(
                student_agent=base_agent,
                trainset=trainset,
                valset=valset,
            )
            self._last_distill_metrics = {
                "f1": float(dist_result.best_val_score),
                "validation_examples": len(valset),
            }
            raw_iters = getattr(dist_result, "iterations", None)
            if isinstance(raw_iters, (list, tuple)):
                self._last_distill_iterations = len(raw_iters)
            else:
                raw_acc = getattr(dist_result, "accepted_iterations", None)
                self._last_distill_iterations = (
                    int(raw_acc)
                    if isinstance(raw_acc, int) and not isinstance(raw_acc, bool)
                    else None
                )
            logger.info(
                f"ErrorDrivenDistiller finished: baseline_val={dist_result.baseline_val_score:.4f},"
                " "
                f"best_val={dist_result.best_val_score:.4f}, accepted_iters="
                f"{dist_result.accepted_iterations}"
            )
            return optimized_agent
        finally:
            if save_hist:
                self._save_run_history(
                    request=request,
                    agents_dir=Path(agents_dir),
                    student_client=getattr(base_agent, "_client", None),
                    teacher_client=(
                        getattr(teacher_agent, "_client", None)
                        if teacher_agent is not None
                        else None
                    ),
                )

    def _run_optimization(
        self,
        base_agent: BaseAgent,
        trainset: List[dspy.Example],
        valset: List[dspy.Example],
        metric: TaskMetric,
        request: OptimizeAgentRequest,
    ) -> BaseAgent:
        """Run the optimization process (ErrorDrivenDistiller or legacy CheckpointingMIPROv2)."""
        eff_optimizer = str(getattr(request, "optimizer", "mipro") or "mipro").strip().lower()
        if eff_optimizer == "distill":
            return self._run_distillation(
                base_agent=base_agent,
                trainset=trainset,
                valset=valset,
                metric=metric,
                request=request,
            )
        _, save_hist = self._resolve_execution_policies(request)
        schema_cfg = self._resolve_schema_config(request)
        schema_hash = (
            schema_cfg.get_schema_hash()
            if schema_cfg is not None and hasattr(schema_cfg, "get_schema_hash")
            else None
        )
        instruction_hash = getattr(request, "instruction_hash", None)
        if (
            not instruction_hash
            and schema_cfg is not None
            and hasattr(schema_cfg, "get_instruction_hash")
        ):
            try:
                instruction_hash = schema_cfg.get_instruction_hash()
            except Exception:
                instruction_hash = None

        # Wrap LMs with DSPyLMAdapter for DSPy integration
        student_lm_adapter = self._to_dspy_lm(request.student_lm)
        teacher_lm_adapter = self._to_dspy_lm(request.teacher_lm) if request.teacher_lm else None

        # Create teacher module for bootstrapping
        teacher_module = TeacherWrapper(
            signature_class=request.signature_class,
            teacher_lm=teacher_lm_adapter
        )

        # Configure MIPROv2
        agents_dir = self._resolve_agents_dir(request)
        teleprompter = CheckpointingMIPROv2(
            metric=metric,
            prompt_model=teacher_lm_adapter,
            task_model=student_lm_adapter,
            teacher_settings={"lm": teacher_lm_adapter},
            auto=None,  # Intentionally None: allows custom values
            num_candidates=request.num_candidates,
            max_bootstrapped_demos=request.max_bootstrapped_demos,
            max_labeled_demos=request.max_labeled_demos,
            seed=request.seed,
            init_temperature=request.init_temperature,
            verbose=request.verbose,
            metric_threshold=request.metric_threshold,
            num_threads=1,
            max_errors=request.max_errors,
            task_name=request.task.config.name,
            cancel_event=request.cancel_event,
            checkpoint_dir=Path(agents_dir),
            schema_hash=schema_hash,
            instruction_hash=instruction_hash,
        )

        try:
            try:
                with dspy.context(
                    lm=student_lm_adapter,
                    provide_traceback=True,
                    num_threads=1,
                    async_max_workers=1,
                ):
                    # Run optimization with explicit valset
                    optimized_agent = teleprompter.compile(
                        base_agent,
                        trainset=trainset,
                        valset=valset,
                        teacher=teacher_module,
                        num_trials=request.num_trials,
                        max_bootstrapped_demos=request.max_bootstrapped_demos,
                        max_labeled_demos=request.max_labeled_demos,
                        seed=request.seed,
                        minibatch=request.minibatch,
                        minibatch_size=request.minibatch_size,
                        view_data_batch_size=request.view_data_batch_size,
                    )
            except Exception as e:
                logger.warning(
                    f"Teacher LLM is unavailable (error: {e}). Switching to degraded mode..."
                )
                try:
                    logger.info(
                        "Attempting degraded mode fallback: using student LLM as teacher..."
                    )
                    degraded_teacher_module = TeacherWrapper(
                        signature_class=request.signature_class,
                        teacher_lm=student_lm_adapter
                    )
                    degraded_teleprompter = CheckpointingMIPROv2(
                        metric=metric,
                        prompt_model=student_lm_adapter,
                        task_model=student_lm_adapter,
                        teacher_settings={"lm": student_lm_adapter},
                        auto=None,
                        num_candidates=request.num_candidates,
                        max_bootstrapped_demos=request.max_bootstrapped_demos,
                        max_labeled_demos=request.max_labeled_demos,
                        seed=request.seed,
                        init_temperature=request.init_temperature,
                        verbose=request.verbose,
                        metric_threshold=request.metric_threshold,
                        num_threads=1,
                        max_errors=request.max_errors,
                        task_name=request.task.config.name,
                        cancel_event=request.cancel_event,
                        checkpoint_dir=Path(agents_dir),
                        schema_hash=schema_hash,
                        instruction_hash=instruction_hash,
                    )
                    with dspy.context(
                        lm=student_lm_adapter,
                        provide_traceback=True,
                        num_threads=1,
                        async_max_workers=1,
                    ):
                        optimized_agent = degraded_teleprompter.compile(
                            base_agent,
                            trainset=trainset,
                            valset=valset,
                            teacher=degraded_teacher_module,
                            num_trials=request.num_trials,
                            max_bootstrapped_demos=request.max_bootstrapped_demos,
                            max_labeled_demos=request.max_labeled_demos,
                            seed=request.seed,
                            minibatch=request.minibatch,
                            minibatch_size=request.minibatch_size,
                            view_data_batch_size=request.view_data_batch_size,
                        )
                except Exception as e_inner:
                    logger.warning(
                        f"Degraded mode fallback with student LLM failed (error: {e_inner}). "
                        "Switching to zero-shot training / optimization without bootstrapping..."
                    )
                    zero_shot_teleprompter = CheckpointingMIPROv2(
                        metric=metric,
                        prompt_model=student_lm_adapter,
                        task_model=student_lm_adapter,
                        teacher_settings={"lm": student_lm_adapter},
                        auto=None,
                        num_candidates=request.num_candidates,
                        max_bootstrapped_demos=0,
                        max_labeled_demos=request.max_labeled_demos,
                        seed=request.seed,
                        init_temperature=request.init_temperature,
                        verbose=request.verbose,
                        metric_threshold=request.metric_threshold,
                        num_threads=1,
                        max_errors=request.max_errors,
                        task_name=request.task.config.name,
                        cancel_event=request.cancel_event,
                        checkpoint_dir=Path(agents_dir),
                        schema_hash=schema_hash,
                        instruction_hash=instruction_hash,
                    )
                    with dspy.context(
                        lm=student_lm_adapter,
                        provide_traceback=True,
                        num_threads=1,
                        async_max_workers=1,
                    ):
                        optimized_agent = zero_shot_teleprompter.compile(
                            base_agent,
                            trainset=trainset,
                            valset=valset,
                            teacher=None,
                            num_trials=request.num_trials,
                            max_bootstrapped_demos=0,
                            max_labeled_demos=request.max_labeled_demos,
                            seed=request.seed,
                            minibatch=request.minibatch,
                            minibatch_size=request.minibatch_size,
                            view_data_batch_size=request.view_data_batch_size,
                        )
            return optimized_agent
        finally:
            if save_hist:
                history_counts = self._save_run_history(
                    request=request,
                    agents_dir=Path(agents_dir),
                    student_client=getattr(base_agent, "_client", None),
                    teacher_client=None,
                )
                logger.info(f"LLM history saved: {history_counts}")

    def _evaluate_agent(
        self, agent: Any, valset: List[dspy.Example], metric: TaskMetric
    ) -> Dict[str, float]:
        """Evaluate agent on validation set."""
        logger.info(f"Evaluating agent on {len(valset)} validation examples...")

        total_score = 0.0
        for example in valset:
            try:
                prediction = agent(document_text=example.document_text)
                score = metric(example, prediction)
                total_score += score
            except Exception as e:
                logger.warning(f"Evaluation error: {e}")
                continue

        avg_score = total_score / len(valset) if valset else 0.0

        return {
            "f1": avg_score,
            "validation_examples": len(valset),
        }

    def _save_agent(
        self,
        agent: Any,
        request: OptimizeAgentRequest,
        metrics: Dict[str, float],
        config: Dict[str, Any],
    ) -> Path:
        """Save the optimized agent."""
        logger.info("Saving optimized agent...")
        eff_optimizer = str(getattr(request, "optimizer", "mipro") or "mipro").strip().lower()
        default_desc = (
            f"Distilled in up to {request.distill_max_iterations} iterations"
            if eff_optimizer == "distill"
            else f"Optimized with {request.num_trials} trials"
        )

        return self.agent_manager.save_agent(
            agent=agent,
            schema_config=request.task.config,
            metrics=metrics,
            config=config,
            model_version=request.model_version,
            description=request.description or default_desc,
            initial_instruction_file=request.initial_instruction_file,
            instruction_hash=request.instruction_hash,
        )

    def _build_optimization_config(
        self, request: OptimizeAgentRequest, train_size: int, val_size: int
    ) -> Dict[str, Any]:
        """Build configuration dictionary for logging."""
        eff_optimizer = str(getattr(request, "optimizer", "mipro") or "mipro").strip().lower()
        base_cfg: Dict[str, Any] = {
            "task_name": request.task.config.name,
            "optimizer": eff_optimizer,
            "train_size": train_size,
            "val_size": val_size,
            "train_split": request.train_split_name,
            "val_split": request.val_split_name,
            "model_version": request.model_version,
            "seed": request.seed,
            "verbose": request.verbose,
        }
        if eff_optimizer == "distill":
            base_cfg.update(
                {
                    "distill_max_iterations": request.distill_max_iterations,
                    "distill_min_improvement": request.distill_min_improvement,
                    "distill_max_tool_demos": request.distill_max_tool_demos,
                    "distill_max_extraction_demos": request.distill_max_extraction_demos,
                    "distill_max_patch_rules": request.distill_max_patch_rules,
                    "distill_cache_teacher_traces": request.distill_cache_teacher_traces,
                }
            )
            return base_cfg
        base_cfg.update(
            {
                "num_trials": request.num_trials,
                "num_candidates": request.num_candidates,
                "max_bootstrapped_demos": request.max_bootstrapped_demos,
                "max_labeled_demos": request.max_labeled_demos,
                "minibatch": request.minibatch,
                "minibatch_size": request.minibatch_size,
                "view_data_batch_size": request.view_data_batch_size,
                "metric_threshold": request.metric_threshold,
                "init_temperature": request.init_temperature,
            }
        )
        return base_cfg

    def _run_preflight_check(
        self,
        request: OptimizeAgentRequest,
        gt_data: Dict[str, Any],
    ) -> None:
        """Run pre-flight validation checks before optimization.

        Raises:
            UseCaseExecutionError: If critical validation checks fail.
        """
        logger.info("Running pre-flight validation checks...")

        # Validate splits
        assert self.validator is not None, "Validator must be initialized for pre-flight checks"
        split_result = self.validator.validate_splits(
            gt_path=request.gt_path,
            split_path=request.split_path,
            task=request.task,
            gt_data=gt_data,
            required_splits=[request.train_split_name, request.val_split_name],
        )

        # Log validation result
        self.validator.log_validation_result(split_result, "Data Splits Validation")

        # Validate ground truth
        gt_result = self.validator.validate_ground_truth(
            gt_path=request.gt_path,
            task=request.task,
            gt_data=gt_data,
        )

        if gt_result.warnings or gt_result.errors:
            self.validator.log_validation_result(gt_result, "Ground Truth Validation")

        # Check for critical errors
        all_errors = split_result.errors + gt_result.errors
        if all_errors:
            error_msg = f"Pre-flight validation failed with {len(all_errors)} error(s):\n"
            for i, error in enumerate(all_errors, 1):
                error_msg += f"  {i}. {error}\n"
            raise UseCaseExecutionError("OptimizeAgent", error_msg)

        # Log warnings
        all_warnings = split_result.warnings + gt_result.warnings
        if all_warnings:
            logger.warning(
                f"Pre-flight validation passed with {len(all_warnings)} warning(s). "
                f"Review logs for details."
            )

        logger.info("✓ Pre-flight validation passed")
