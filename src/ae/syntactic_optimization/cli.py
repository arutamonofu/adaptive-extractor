"""CLI command for syntactic prompt optimization.

This module provides the command-line interface for syntactic prompt optimization
using the SyntacticOptimizationUseCase.
"""

import argparse
import logging
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from ae.core.cli import add_dataset_arguments, run_cli_use_case
from ae.core.config.settings import Settings
from ae.core.storage import (
    AgentRepository,
    DataSplitRepository,
    DocumentRepository,
    GroundTruthRepository,
)
from ae.extraction.manager import AgentManager
from ae.syntactic_optimization.dataset_builder import DatasetBuilder
from ae.syntactic_optimization.tracking import ExperimentTracker
from ae.syntactic_optimization.use_case import (
    OptimizeAgentRequest,
    OptimizeAgentResponse,
    SyntacticOptimizationUseCase,
)

logger = logging.getLogger(__name__)


def create_argument_parser() -> argparse.ArgumentParser:
    """Create argument parser for optimize command."""
    parser = argparse.ArgumentParser(
        description="Run syntactic prompt optimization (ErrorDrivenDistiller / DSPy MIPROv2)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to configuration directory (defaults to root config/ directory)",
    )

    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Short name prefix for this MLflow run (e.g., 'A1_high', 'A2_temp1.0'). "
             "Timestamp will be added automatically.",
    )

    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Run pre-flight validation checks on datasets and configurations without starting "
            "optimization"
        ),
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=["distill", "mipro"],
        default=None,
        help=(
            "Syntactic optimization engine: 'distill' (ErrorDrivenDistiller) or 'mipro' (legacy "
            "MIPROv2)"
        ),
    )
    add_dataset_arguments(parser)

    return parser


def setup_language_models(config=None, enable_cache: bool = True):
    """Setup student and teacher language models.

    Args:
        config: Optional Settings object to use (defaults to global settings).
        enable_cache: Whether to enable LLM caching (default: True for optimization).

    Returns:
        Tuple of (student_lm, teacher_lm).
    """
    import dspy
    if enable_cache:
        cache_dir = Path.cwd() / ".cache" / "dspy"
        cache_dir.mkdir(parents=True, exist_ok=True)
        dspy.configure_cache(
            enable_disk_cache=True,
            enable_memory_cache=True,
            disk_cache_dir=str(cache_dir),
        )
        logger.debug("DSPy cache enabled (disk + memory)")
    else:
        dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)
        logger.info("DSPy cache disabled for fresh predictions")

    # Import LLM setup functions
    from ae.core.llm import setup_student, setup_teacher

    opt_llm = (
        config.syntactic_optimization.llm
        if getattr(config.syntactic_optimization, "llm", None) is not None
        else getattr(config, "llm", None)
    )
    if opt_llm is None or getattr(opt_llm, "student", None) is None:
        raise ValueError("Optimization requires optimization.llm.student configuration")

    student_lm = setup_student(opt_llm.student, config.circuit_breaker, enable_cache=enable_cache)
    teacher_lm = (
        setup_teacher(opt_llm.teacher, config.circuit_breaker, enable_cache=enable_cache)
        if getattr(opt_llm, "teacher", None)
        else None
    )

    logger.info(
        f"Configured LMs: Student={type(student_lm).__name__}, "
        f"Teacher={type(teacher_lm).__name__ if teacher_lm else 'None'} "
        f"(cache={enable_cache})"
    )

    return student_lm, teacher_lm


def optimize_command(argv: Optional[List[str]] = None) -> int:
    """Execute the optimize command."""
    parser = create_argument_parser()

    # Optuna study check, strip 'optimize' subcommand if it exists
    if argv and argv[0] == "optimize":
        argv = argv[1:]

    settings_container: Dict[str, Any] = {}
    student_lm_container: Dict[str, Any] = {}
    teacher_lm_container: Dict[str, Any] = {}
    args_container: Dict[str, Any] = {}

    raw_argv = argv if argv is not None else sys.argv[1:]
    parsed_preview, _ = parser.parse_known_args(raw_argv)
    is_dry_run = bool(getattr(parsed_preview, "dry_run", False))

    def setup_llms(settings: Settings) -> None:
        settings_container["settings"] = settings
        if is_dry_run:
            logger.info("Skipping LLM initialization in --dry-run mode.")
            return
        student_lm, teacher_lm = setup_language_models(
            settings, enable_cache=settings.syntactic_optimization.use_cache
        )
        student_lm_container["lm"] = student_lm
        teacher_lm_container["lm"] = teacher_lm

    def build_request(
        args: argparse.Namespace,
        settings: Settings,
        cancel_event: threading.Event,
    ) -> OptimizeAgentRequest:
        args_container["args"] = args

        # Load schema definition
        from ae.core.schema import load_schema_complete
        task = load_schema_complete(
            yaml_path=settings.paths.schema_file,
            instruction_path=settings.paths.baseline_prompt_file,
        )

        # Validate task has signature for agent optimization
        if task.signature is None:
            raise ValueError("Task signature not found - required for agent optimization")

        # Validate ingestion_dir exists
        if not settings.paths.ingestion_dir.exists():
            raise FileNotFoundError(
                f"Parsed directory not found: {settings.paths.ingestion_dir}\n"
                f"Please ensure documents are parsed before optimization."
            )

        gt_path = settings.paths.ground_truth_file
        split_path = settings.paths.splits_file

        num_trials = settings.syntactic_optimization.num_trials
        train_limit = settings.syntactic_optimization.train_split
        total_load = settings.syntactic_optimization.total_load
        val_limit = max(1, total_load - train_limit) if total_load > train_limit else total_load

        student_lm = student_lm_container.get("lm")
        teacher_lm = teacher_lm_container.get("lm")

        eff_optimizer = str(
            getattr(args, "optimizer", None)
            or getattr(settings.syntactic_optimization, "optimizer", "distill")
            or "distill"
        ).strip().lower()
        distill_max_iters = getattr(settings.syntactic_optimization, "distill_max_iterations", 4)
        distill_min_imp = getattr(settings.syntactic_optimization, "distill_min_improvement", 0.005)
        distill_max_tool = getattr(settings.syntactic_optimization, "distill_max_tool_demos", 3)
        distill_max_ext = getattr(
            settings.syntactic_optimization, "distill_max_extraction_demos", 3
        )
        distill_max_rules = getattr(settings.syntactic_optimization, "distill_max_patch_rules", 6)
        distill_cache_traces = getattr(
            settings.syntactic_optimization, "distill_cache_teacher_traces", True
        )

        # Log all optimization settings for transparency
        logger.info("=" * 60)
        logger.info("SYNTACTIC PROMPT OPTIMIZATION CONFIGURATION")
        logger.info("=" * 60)
        logger.info(f"Schema: {task.config.name}")
        logger.info(f"Optimizer: {eff_optimizer}")
        logger.info(f"Config file: {args.config}")
        logger.info(
            f"Instruction: {task.config.instruction_file} "
            f"(hash: {task.config.get_instruction_hash()})"
        )
        logger.info("-" * 60)
        logger.info("DATASET:")
        logger.info(f"  Ground truth: {gt_path}")
        logger.info(f"  Data splits: {split_path}")
        logger.info(f"  Train limit: {train_limit}")
        logger.info(f"  Val limit: {val_limit}")
        logger.info("-" * 60)
        if eff_optimizer == "distill":
            logger.info("DISTILL PARAMETERS:")
            logger.info(f"  distill_max_iterations: {distill_max_iters}")
            logger.info(f"  distill_min_improvement: {distill_min_imp}")
            logger.info(f"  distill_max_tool_demos: {distill_max_tool}")
            logger.info(f"  distill_max_extraction_demos: {distill_max_ext}")
            logger.info(f"  distill_max_patch_rules: {distill_max_rules}")
            logger.info(f"  distill_cache_teacher_traces: {distill_cache_traces}")
            logger.info(f"  seed: {settings.syntactic_optimization.random_seed}")
        else:
            logger.info("MIPROv2 PARAMETERS:")
            logger.info(f"  num_trials: {num_trials}")
            logger.info(f"  seed: {settings.syntactic_optimization.random_seed}")
            logger.info(f"  num_candidates: {settings.syntactic_optimization.num_candidates}")
            logger.info(
                "  max_bootstrapped_demos: "
                f"{settings.syntactic_optimization.max_bootstrapped_demos}"
            )
            logger.info(f"  max_labeled_demos: {settings.syntactic_optimization.max_labeled_demos}")
            logger.info(
                f"  minibatch: {settings.syntactic_optimization.minibatch} "
                f"(size={settings.syntactic_optimization.minibatch_size})"
            )
            logger.info(
                f"  view_data_batch_size: {settings.syntactic_optimization.view_data_batch_size}"
            )
            logger.info(f"  metric_threshold: {settings.syntactic_optimization.metric_threshold}")
            logger.info(f"  init_temperature: {settings.syntactic_optimization.init_temperature}")
            logger.info(f"  max_errors: {settings.syntactic_optimization.max_errors}")
            logger.info(f"  verbose: {settings.syntactic_optimization.verbose}")
        logger.info("-" * 60)
        logger.info("LLM CONFIGURATION:")
        opt_llm = (
            settings.syntactic_optimization.llm
            if getattr(settings.syntactic_optimization, "llm", None) is not None
            else getattr(settings, "llm", None)
        )
        student_model = opt_llm.student.model if opt_llm and opt_llm.student else "unknown"
        student_temp = opt_llm.student.temperature if opt_llm and opt_llm.student else 0.0
        logger.info(f"  Student: {student_model} (temp={student_temp})")
        if opt_llm and opt_llm.teacher:
            logger.info(f"  Teacher: {opt_llm.teacher.model} (temp={opt_llm.teacher.temperature})")
        else:
            logger.info("  Teacher: None")
        logger.info(
            f"  Cache: {'ENABLED' if settings.syntactic_optimization.use_cache else 'DISABLED'}"
        )
        logger.info("-" * 60)
        logger.info("MLFLOW:")
        logger.info(f"  Enabled: {not args.no_mlflow}")
        logger.info(f"  Run name prefix: {args.run_name if args.run_name else 'auto'}")
        logger.info("=" * 60)

        return OptimizeAgentRequest(
            task=task,
            signature_class=task.signature,
            gt_path=gt_path,
            split_path=split_path,
            student_lm=student_lm,
            teacher_lm=teacher_lm,
            num_trials=num_trials,
            train_limit=train_limit,
            val_limit=val_limit,
            model_version=str(student_lm.model) if student_lm is not None else str(student_model),
            description=(
                f"Distilled in up to {distill_max_iters} iterations"
                if eff_optimizer == "distill"
                else f"Optimized with {num_trials} trials"
            ),
            seed=settings.syntactic_optimization.random_seed,
            num_candidates=settings.syntactic_optimization.num_candidates,
            max_bootstrapped_demos=settings.syntactic_optimization.max_bootstrapped_demos,
            max_labeled_demos=settings.syntactic_optimization.max_labeled_demos,
            minibatch=settings.syntactic_optimization.minibatch,
            minibatch_size=settings.syntactic_optimization.minibatch_size,
            view_data_batch_size=settings.syntactic_optimization.view_data_batch_size,
            metric_threshold=settings.syntactic_optimization.metric_threshold,
            init_temperature=settings.syntactic_optimization.init_temperature,
            max_errors=settings.syntactic_optimization.max_errors,
            verbose=settings.syntactic_optimization.verbose,
            run_name_prefix=args.run_name,
            initial_instruction_file=task.config.instruction_file,
            instruction_hash=task.config.get_instruction_hash(),
            cancel_event=cancel_event,
            dry_run=args.dry_run,
            enable_semantic_judge=getattr(
                settings.syntactic_optimization, "enable_semantic_judge", True
            ),
            config_path=args.config,
            ingestion_dir=settings.paths.ingestion_dir,
            agents_dir=settings.paths.agents_dir,
            history_dir=(
                settings.paths.agents_dir.parent / "logs" / "llm" / "syntactic_optimization"
            ),
            dataset=getattr(settings.paths, "dataset", None),
            dataset_root=getattr(settings.paths, "dataset_root", None),
            pdf_dir=getattr(settings.paths, "pdf_dir", None),
            schema_config=getattr(task, "config", None),
            optimizer=eff_optimizer,
            distill_max_iterations=distill_max_iters,
            distill_min_improvement=distill_min_imp,
            distill_max_tool_demos=distill_max_tool,
            distill_max_extraction_demos=distill_max_ext,
            distill_max_patch_rules=distill_max_rules,
            distill_cache_teacher_traces=distill_cache_traces,
            artifacts_dir=(
                settings.paths.agents_dir.parent / "syntactic_optimization" / "distillation"
            ),
            save_llm_history=settings.syntactic_optimization.save_llm_history,
            circuit_breaker_config=settings.circuit_breaker,
        )

    def execute_use_case(request: OptimizeAgentRequest) -> OptimizeAgentResponse:
        settings = settings_container["settings"]
        args = args_container["args"]

        # Create repositories
        doc_repo = DocumentRepository(ingestion_dir=settings.paths.ingestion_dir)
        gt_repo = GroundTruthRepository()
        agent_repo = AgentRepository(agents_dir=settings.paths.agents_dir)
        split_repo = DataSplitRepository()

        # Create services
        dataset_builder = DatasetBuilder(
            document_repo=doc_repo,
            gt_repo=gt_repo,
        )

        agent_manager = AgentManager(agent_repo=agent_repo)

        # Create experiment tracker (optional)
        tracker = None
        if not args.no_mlflow:
            try:
                tracker = ExperimentTracker(
                    experiment_name="syntactic_optimization",
                    tracking_uri=settings.mlflow_tracking_uri,
                    enabled=True,
                )
            except Exception as e:
                logger.warning(f"MLflow tracking disabled: {e}")

        # Create use case
        use_case = SyntacticOptimizationUseCase(
            dataset_builder=dataset_builder,
            agent_manager=agent_manager,
            gt_repo=gt_repo,
            split_repo=split_repo,
            tracker=tracker,
            enable_preflight_check=True,
        )

        response: Optional[OptimizeAgentResponse] = None
        try:
            response = use_case.execute(request)
            return response
        finally:
            # Save LLM histories on dry-run / crash when use_case has not already persisted them
            if settings.syntactic_optimization.save_llm_history and not getattr(
                response, "history_saved", False
            ):
                student_lm = student_lm_container.get("lm")
                teacher_lm = teacher_lm_container.get("lm")
                if student_lm is not None or args.dry_run:
                    from ae.core.llm.history_logger import save_optimization_history
                    history_dir = (
                        request.history_dir
                        or (
                            settings.paths.agents_dir.parent
                            / "logs"
                            / "llm"
                            / "syntactic_optimization"
                        )
                    )
                    save_optimization_history(student_lm, teacher_lm, history_dir)

    def format_response(response: OptimizeAgentResponse) -> int:
        args = args_container["args"]
        if response.success:
            metrics = response.final_metrics or {}
            if args.dry_run:
                logger.info("=" * 60)
                logger.info("DRY RUN VALIDATION COMPLETED SUCCESSFULLY")
                logger.info(f"  Train set size: {metrics.get('train_size', 0)}")
                logger.info(f"  Val set size:   {metrics.get('val_size', 0)}")
                logger.info("✓ Success! All dataset files exist, load correctly, and match splits.")
                logger.info("=" * 60)
                print("✓ Success! All dataset files exist, load correctly, and match splits.")
                return 0

            logger.info("Optimization completed successfully")
            logger.info(f"Agent saved: {response.agent_path}")
            logger.info(f"Metrics: {metrics}")
            logger.info(f"Trials: {response.trial_count}")
            logger.info(f"✓ Success! Agent saved to: {response.agent_path}")
            logger.info(f"✓ Final F1 Score: {metrics.get('f1', 0):.3f}")
            return 0
        else:
            logger.error(f"Optimization failed: {response.error_message}")
            return 1

    return run_cli_use_case(
        argv=argv,
        parser=parser,
        build_request_fn=build_request,
        execute_use_case_fn=execute_use_case,
        format_response_fn=format_response,
        setup_llms_fn=setup_llms,
    )


def main():
    """Main entry point."""
    sys.exit(optimize_command())


if __name__ == "__main__":
    main()
