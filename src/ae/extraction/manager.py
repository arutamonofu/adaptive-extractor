"""Agent lifecycle management.

This module provides services for saving, loading, comparing,
and versioning extraction agents.
"""

import copy
import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Type, Union

from ae.core.exceptions import AgentNotFoundError, UseCaseExecutionError
from ae.core.storage import AgentMetadata, AgentRepository

from .agent import SaveableAgent, SerializableAgent, UniversalExtractor

logger = logging.getLogger(__name__)


class AgentManager:
    """Service for managing agent lifecycle.

    Handles training, saving, loading, and versioning of agents.
    """

    def __init__(self, agent_repo: AgentRepository):
        """Initialize the agent manager."""
        self.agent_repo = agent_repo
        logger.debug("Initialized AgentManager")

    def save_agent(
        self,
        agent: Union[SerializableAgent, SaveableAgent, Dict[str, Any]],
        schema_config: Any,
        metrics: Dict[str, float],
        config: Dict[str, Any],
        model_version: str = "unknown",
        description: Optional[str] = None,
        git_commit: Optional[str] = None,
        initial_instruction_file: Optional[str] = None,
        instruction_hash: Optional[str] = None,
    ) -> Path:
        """Save a trained agent with metadata."""
        try:
            schema_hash = None
            if schema_config is not None:
                if not isinstance(schema_config, dict):
                    if hasattr(schema_config, "get_schema_hash"):
                        schema_hash = schema_config.get_schema_hash()
                    elif hasattr(schema_config, "config") and hasattr(
                        schema_config.config, "get_schema_hash"
                    ):
                        schema_hash = schema_config.config.get_schema_hash()
                else:
                    config_val = schema_config.get("config")
                    if config_val and hasattr(config_val, "get_schema_hash"):
                        schema_hash = config_val.get_schema_hash()

            metadata = AgentMetadata(
                created_at=datetime.now(),
                model_version=model_version,
                metrics=metrics,
                config_snapshot=config,
                git_commit=git_commit,
                description=description,
                initial_instruction_file=initial_instruction_file,
                instruction_hash=instruction_hash,
                schema_hash=schema_hash,
            )

            agent_dict = self._serialize_agent(agent)

            agent_path = self.agent_repo.save(
                agent=agent_dict,
                metadata=metadata,
            )

            logger.info(
                f"Saved agent to {agent_path} (metrics: {metrics})"
            )

            return agent_path

        except Exception as e:
            raise UseCaseExecutionError(
                "AgentManager.save_agent",
                f"Failed to save agent: {e}"
            ) from e

    def load_agent(self, agent_path: Path) -> Dict[str, Any]:
        """Load an agent from a file."""
        try:
            agent_dict, metadata = self.agent_repo.load(agent_path)

            logger.info(
                f"Loaded agent from {agent_path} (created={metadata.created_at})"
            )

            return agent_dict

        except AgentNotFoundError:
            raise
        except Exception as e:
            raise UseCaseExecutionError(
                "AgentManager.load_agent",
                f"Failed to load agent: {e}"
            ) from e

    def load_agent_as_object(
        self,
        agent_path: Path,
        task: Optional[Any] = None,
        task_dict: Optional[Dict[str, Any]] = None,
        client: Optional[Any] = None,
        allow_instruction_mismatch: bool = False,
        config_path: Optional[Union[str, Path]] = None,
    ) -> Any:
        """Load an agent and reconstruct it as a callable object."""
        try:
            agent_dict, metadata = self.agent_repo.load(agent_path)

            # Resolve signature class
            signature_class = None
            if task_dict and "signature" in task_dict:
                signature_class = task_dict["signature"]
            elif task:
                if isinstance(task, dict):
                    signature_class = task.get("signature")
                else:
                    signature_class = getattr(task, "signature", None)

            if signature_class is None:
                raise UseCaseExecutionError(
                    "AgentManager.load_agent_as_object",
                    "Task must contain signature for agent reconstruction"
                )

            # Check prompt hash mismatch and schema compatibility
            task_config = None
            if task_dict and "config" in task_dict:
                task_config = task_dict["config"]
            elif task:
                if isinstance(task, dict):
                    task_config = task.get("config")
                else:
                    task_config = getattr(task, "config", None)
                    if task_config is None:
                        from ae.core.schema.config import SchemaConfig
                        if isinstance(task, SchemaConfig):
                            task_config = task

            if task_config is not None:
                # Check schema hash mismatch first and raise clear validation exception if differ
                if getattr(metadata, "schema_hash", None) is not None:
                    try:
                        current_schema_hash = task_config.get_schema_hash()
                        if current_schema_hash != metadata.schema_hash:
                            raise ValueError(
                                f"Schema hash mismatch for agent loaded from {agent_path}! "
                                f"Saved schema hash: {metadata.schema_hash}, "
                                f"current schema hash: {current_schema_hash}. "
                                "The loaded agent was trained on a different task schema "
                                "and is incompatible."
                            )
                    except ValueError:
                        raise
                    except Exception as e:
                        logger.warning(f"Failed to check schema hash: {e}")

            state_to_load = copy.deepcopy(self._normalize_agent_state(agent_dict))
            predict_state = state_to_load.get("prog.predict")
            saved_sig = (
                predict_state.get("signature") if isinstance(predict_state, dict) else None
            )
            saved_instr = saved_sig.get("instructions") if isinstance(saved_sig, dict) else None
            demos = (
                predict_state.get("demos") if isinstance(predict_state, dict) else None
            ) or []
            dist_state = state_to_load.get("_ae_distillation")
            raw_dist_meta = (
                dist_state.get("distillation_metadata")
                if isinstance(dist_state, dict)
                else None
            )
            dist_meta: Dict[str, Any] = (
                raw_dist_meta if isinstance(raw_dist_meta, dict) else {}
            )
            has_distillation = bool(
                isinstance(dist_state, dict)
                and (
                    dist_meta.get("optimizer") == "distill"
                    or dist_state.get("tool_routing_demos")
                    or dist_state.get("extraction_demos")
                    or dist_state.get("distilled_field_descriptions")
                    or dist_meta
                )
            )

            expected_instruction = getattr(signature_class, "__doc__", None) or ""
            if not expected_instruction.strip() and task_config is not None:
                try:
                    expected_instruction = task_config.get_instruction() or ""
                except Exception:
                    expected_instruction = ""

            accepted_hashes: set[str] = set()
            current_hash: Optional[str] = None
            if task_config is not None:
                try:
                    current_hash = task_config.get_instruction_hash()
                    if current_hash:
                        accepted_hashes.add(current_hash)
                except Exception as e:
                    logger.warning(f"Failed to check prompt hash: {e}")
            if expected_instruction.strip():
                accepted_hashes.add(
                    hashlib.sha256(expected_instruction.strip().encode("utf-8")).hexdigest()[:12]
                )
                accepted_hashes.add(
                    hashlib.sha256(expected_instruction.encode("utf-8")).hexdigest()[:12]
                )

            hash_mismatch = bool(
                metadata.instruction_hash
                and accepted_hashes
                and metadata.instruction_hash not in accepted_hashes
            )
            text_mismatch = bool(
                isinstance(saved_instr, str)
                and expected_instruction.strip()
                and saved_instr.strip() != expected_instruction.strip()
            )
            instruction_mismatch = hash_mismatch or text_mismatch

            restore_zero_shot_instruction = False
            if has_distillation:
                base_instr_hash = dist_meta.get("base_instruction_hash")
                if isinstance(base_instr_hash, str) and base_instr_hash:
                    distilled_base_mismatch = bool(
                        accepted_hashes and base_instr_hash not in accepted_hashes
                    )
                else:
                    dist_marker = "\n\n---\n\nDISTILLED STUDENT CORRECTIONS:\n"
                    saved_base = (
                        saved_instr.split(dist_marker, 1)[0]
                        if isinstance(saved_instr, str) and dist_marker in saved_instr
                        else saved_instr
                    )
                    text_base_mismatch = bool(
                        isinstance(saved_base, str)
                        and expected_instruction.strip()
                        and saved_base.strip() != expected_instruction.strip()
                    )
                    saved_instr_hashes: set[str] = set()
                    if isinstance(saved_instr, str) and saved_instr.strip():
                        saved_instr_hashes.add(
                            hashlib.sha256(saved_instr.strip().encode("utf-8")).hexdigest()[:12]
                        )
                        saved_instr_hashes.add(
                            hashlib.sha256(saved_instr.encode("utf-8")).hexdigest()[:12]
                        )
                    non_distilled_hash_mismatch = bool(
                        hash_mismatch and metadata.instruction_hash not in saved_instr_hashes
                    )
                    distilled_base_mismatch = non_distilled_hash_mismatch or text_base_mismatch
                if distilled_base_mismatch and not allow_instruction_mismatch:
                    raise ValueError(
                        f"Prompt/instruction mismatch for distilled agent loaded from {agent_path} "
                        f"(saved_base_hash={base_instr_hash or metadata.instruction_hash}, "
                        f"current_hash={current_hash}). Cannot silently load distilled state "
                        "trained "
                        "on a different base prompt; pass allow_instruction_mismatch=True to "
                        "override."
                    )
            elif instruction_mismatch and not allow_instruction_mismatch:
                if demos:
                    raise ValueError(
                        f"Prompt/instruction mismatch for few-shot agent loaded from {agent_path} "
                        f"(saved_hash={metadata.instruction_hash}, current_hash={current_hash}, "
                        f"demos={len(demos)}). Cannot silently load few-shot demos trained on a "
                        "different prompt; pass allow_instruction_mismatch=True to override."
                    )
                restore_zero_shot_instruction = bool(expected_instruction)
                logger.warning(
                    f"Instruction mismatch for zero-shot agent loaded from {agent_path} "
                    f"(saved_hash={metadata.instruction_hash}, current_hash={current_hash}); "
                    "preserving current task.signature.__doc__ instead of rolling back."
                )
                if restore_zero_shot_instruction and isinstance(saved_sig, dict):
                    saved_sig["instructions"] = expected_instruction

            resolved_cfg_path = config_path or getattr(client, "config_path", None)
            client_ingestion_dir = getattr(client, "ingestion_dir", None)
            client_pdf_dir = getattr(client, "pdf_dir", None)
            client_dataset = getattr(client, "dataset", None)
            client_dataset_root = getattr(client, "dataset_root", None)
            reconstructed_agent = UniversalExtractor(
                signature_class,
                client=client,
                ingestion_dir=(
                    client_ingestion_dir
                    if isinstance(client_ingestion_dir, (str, Path))
                    else None
                ),
                pdf_dir=(
                    client_pdf_dir if isinstance(client_pdf_dir, (str, Path)) else None
                ),
                dataset=client_dataset if isinstance(client_dataset, str) else None,
                dataset_root=(
                    client_dataset_root
                    if isinstance(client_dataset_root, (str, Path))
                    else None
                ),
                schema_config=task_config,
                config_path=resolved_cfg_path,
            )
            reconstructed_agent.load_state(state_to_load)

            if restore_zero_shot_instruction and expected_instruction:
                if (
                    hasattr(reconstructed_agent, "prog")
                    and hasattr(reconstructed_agent.prog, "predict")
                    and hasattr(reconstructed_agent.prog.predict, "signature")
                ):
                    cur_sig = reconstructed_agent.prog.predict.signature
                    if getattr(cur_sig, "instructions", None) != expected_instruction:
                        if hasattr(cur_sig, "with_instructions"):
                            reconstructed_agent.prog.predict.signature = (
                                cur_sig.with_instructions(expected_instruction)
                            )
                        else:
                            cur_sig.instructions = expected_instruction

            logger.info(
                f"Reconstructed agent from {agent_path}"
            )

            return reconstructed_agent

        except AgentNotFoundError:
            raise
        except Exception as e:
            raise UseCaseExecutionError(
                "AgentManager.load_agent_as_object",
                f"Failed to reconstruct agent: {e}"
            ) from e

    def _normalize_agent_state(
        self, agent_dict: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Normalize agent state to DSPy native format."""
        if "prog.predict" in agent_dict or any(
            key.startswith("prog.") for key in agent_dict.keys()
        ):
            return agent_dict

        if "prog" in agent_dict and isinstance(agent_dict["prog"], dict):
            prog_dict = agent_dict["prog"]
            if "predict" in prog_dict:
                predict_dict = prog_dict["predict"]

                if "signature" not in predict_dict:
                    predict_dict["signature"] = {
                        "instructions": "Given the fields `input`, produce the fields `output`.",
                        "fields": [
                            {"prefix": "Input:", "description": "${input}"},
                            {
                                "prefix": "Reasoning: Let's think step by step in order to",
                                "description": "${reasoning}",
                            },
                            {"prefix": "Output:", "description": "${output}"},
                        ]
                    }

                if "traces" not in predict_dict:
                    predict_dict["traces"] = []
                if "train" not in predict_dict:
                    predict_dict["train"] = []
                if "demos" not in predict_dict:
                    predict_dict["demos"] = []
                if "lm" not in predict_dict:
                    predict_dict["lm"] = None

                native_state = {"prog.predict": predict_dict}
                for key, value in prog_dict.items():
                    if key != "predict":
                        native_state[f"prog.{key}"] = value
                if "_ae_distillation" in agent_dict:
                    native_state["_ae_distillation"] = agent_dict["_ae_distillation"]
                return native_state

        if "lm" in agent_dict or "traces" in agent_dict or "settings" in agent_dict:
            traces = agent_dict.get("traces", [])
            lm_config = agent_dict.get("lm")
            settings = agent_dict.get("settings", {})

            native_state = {
                "prog.predict": {
                    "traces": traces if isinstance(traces, list) else [],
                    "train": [],
                    "demos": [],
                    "signature": {
                        "instructions": "Given the fields `input`, produce the fields `output`.",
                        "fields": [
                            {"prefix": "Input:", "description": "${input}"},
                            {
                                "prefix": "Reasoning: Let's think step by step in order to",
                                "description": "${reasoning}",
                            },
                            {"prefix": "Output:", "description": "${output}"},
                        ]
                    },
                    "lm": lm_config if isinstance(lm_config, dict) else None,
                }
            }

            if settings:
                native_state["_settings"] = settings
            if "_ae_distillation" in agent_dict:
                native_state["_ae_distillation"] = agent_dict["_ae_distillation"]

            return native_state

        raise UseCaseExecutionError(
            "AgentManager._normalize_agent_state",
            "Agent state format not recognized."
        )

    def load_agent_with_metadata(
        self, agent_path: Path
    ) -> tuple[Dict[str, Any], AgentMetadata]:
        """Load an agent with its metadata."""
        try:
            return self.agent_repo.load(agent_path)
        except AgentNotFoundError:
            raise
        except Exception as e:
            raise UseCaseExecutionError(
                "AgentManager.load_agent_with_metadata",
                f"Failed to load agent with metadata: {e}"
            ) from e

    def load_latest_agent(self) -> Optional[Any]:
        """Load the most recent agent."""
        try:
            latest_path = self.agent_repo.get_latest()

            if latest_path is None:
                logger.warning("No agents found")
                return None

            return self.load_agent(latest_path)

        except Exception as e:
            raise UseCaseExecutionError(
                "AgentManager.load_latest_agent",
                f"Failed to load latest agent: {e}"
            ) from e

    def get_agent_history(
        self, limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """Get history of agents."""
        try:
            agent_paths = self.agent_repo.list_agents(
                sort_by="created_at"
            )

            if limit:
                agent_paths = agent_paths[:limit]

            history = []
            for path in agent_paths:
                try:
                    info = self.agent_repo.get_agent_info(path)
                    history.append(info)
                except Exception as e:
                    logger.warning(f"Failed to get info for {path}: {e}")
                    continue

            logger.debug(
                f"Retrieved {len(history)} agents"
            )

            return history

        except Exception as e:
            logger.error(f"Failed to get agent history: {e}")
            return []

    def compare_agents(
        self, agent_paths: List[Path]
    ) -> Dict[str, Any]:
        """Compare multiple agents."""
        comparisons = []

        for path in agent_paths:
            try:
                _, metadata = self.agent_repo.load(path)
                comparisons.append({
                    "path": str(path),
                    "created_at": metadata.created_at,
                    "model_version": metadata.model_version,
                    "metrics": metadata.metrics,
                    "description": metadata.description,
                })
            except Exception as e:
                logger.warning(f"Failed to load {path} for comparison: {e}")
                continue

        if comparisons:
            first_metrics = comparisons[0].get("metrics")
            if isinstance(first_metrics, dict) and "f1" in first_metrics:
                def get_f1(x: dict) -> float:
                    metrics = x.get("metrics")
                    if isinstance(metrics, dict):
                        f1_val = metrics.get("f1", 0)
                        return float(f1_val) if f1_val is not None else 0.0
                    return 0.0

                comparisons.sort(
                    key=get_f1,
                    reverse=True
                )

        return {
            "total_agents": len(comparisons),
            "agents": comparisons,
        }

    def delete_agent(self, agent_path: Path) -> None:
        """Delete an agent."""
        try:
            self.agent_repo.delete(agent_path)
            logger.info(f"Deleted agent: {agent_path}")

        except AgentNotFoundError:
            raise
        except Exception as e:
            raise UseCaseExecutionError(
                "AgentManager.delete_agent",
                f"Failed to delete agent: {e}"
            ) from e

    def _serialize_agent(
        self, agent: Union[SerializableAgent, SaveableAgent, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Serialize agent to dictionary format."""
        if isinstance(agent, SerializableAgent):
            return agent.dump_state()

        if isinstance(agent, dict):
            return agent

        if isinstance(agent, SaveableAgent):
            import json
            import os
            import tempfile

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".json", delete=False
            ) as f:
                temp_path = f.name

            try:
                if isinstance(agent, UniversalExtractor):
                    agent.save(temp_path, write_meta=False)
                else:
                    agent.save(temp_path)
                with open(temp_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            finally:
                if os.path.exists(temp_path):
                    os.unlink(temp_path)
                meta_temp = Path(temp_path).with_suffix(".meta.json")
                if meta_temp.exists():
                    meta_temp.unlink()

        if hasattr(agent, "dump_state") and callable(agent.dump_state):
            return agent.dump_state()

        raise UseCaseExecutionError(
            "AgentManager._serialize_agent",
            f"Agent of type {type(agent).__name__} cannot be serialized"
        )

    def create_agent_with_demos(
        self,
        signature_class: Type,  # type: ignore[type-arg]
        demos: List[Any],
    ) -> Any:
        """Create a fresh agent with few-shot demonstrations."""
        logger.info(f"Creating agent with {len(demos)} few-shot demonstrations")

        agent = UniversalExtractor(signature_class)

        if hasattr(agent.prog, "predict") and hasattr(agent.prog.predict, "demos"):
            agent.prog.predict.demos = demos
        else:
            logger.warning(
                "Agent prog.predict.demos not found, "
                "demos will not be used"
            )

        return agent

    def get_best_agent(
        self, metric: str = "f1"
    ) -> Optional[Path]:
        """Get the best performing agent."""
        try:
            history = self.get_agent_history()

            if not history:
                return None

            agents_with_metric = [
                h for h in history
                if metric in h.get("metrics", {})
            ]

            if not agents_with_metric:
                logger.warning(
                    f"No agents found with metric '{metric}'"
                )
                return None

            best = max(
                agents_with_metric,
                key=lambda x: x["metrics"][metric]
            )

            best_path = Path(best["path"])
            logger.info(
                f"Best agent by {metric}: "
                f"{best_path.name} ({metric}={best['metrics'][metric]:.3f})"
            )

            return best_path

        except Exception as e:
            logger.error(f"Failed to find best agent: {e}")
            return None
