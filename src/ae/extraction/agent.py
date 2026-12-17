"""Extraction agents and lifecycle management.

This module defines base agent interfaces, concrete extractor implementations,
and protocols for serialization.
"""

import json
import logging
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Type, Union, runtime_checkable

import dspy

from ae.core.llm.circuit_breaker import CircuitBreakerError
from ae.core.llm.history_logger import extraction_log_context
from ae.core.utils import atomic_write_json

logger = logging.getLogger(__name__)

_DOC_ID_RE = re.compile(r"<!--\s*document_id:\s*([^\s>]+)\s*-->")


def _extract_used_tools_from_graph_state(res: Dict[str, Any]) -> list[str]:
    (
        "Collect ordered, deduplicated tool/visual trace identifiers from ExtractionGraph output "
        "state."
    )
    used: list[str] = []
    seen: set[str] = set()

    def _add(entry: str) -> None:
        clean = str(entry or "").strip()
        if clean and clean not in seen:
            seen.add(clean)
            used.append(clean)

    for msg in res.get("messages") or []:
        tcs = getattr(msg, "tool_calls", None)
        if tcs is None and isinstance(msg, dict):
            tcs = msg.get("tool_calls")
        for tc in tcs or []:
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("name") or "").strip()
            if not name or name == "finalize_evidence":
                continue
            _add(name)
            if name == "parse_visuals":
                args = tc.get("args") or {}
                if isinstance(args, dict):
                    for vid in args.get("visual_ids") or []:
                        vid_s = str(vid or "").strip()
                        if vid_s:
                            _add(f"parse_visuals:{vid_s}")

    for vid in res.get("completed_visuals") or []:
        vid_s = str(vid or "").strip()
        if vid_s:
            _add("parse_visuals")
            _add(f"parse_visuals:{vid_s}")

    for sig in res.get("executed_tool_signatures") or []:
        tool_name = ""
        if isinstance(sig, dict):
            tool_name = str(sig.get("name") or "").strip()
            if not tool_name:
                continue
        else:
            raw_sig = str(sig or "").strip()
            if raw_sig.startswith("{"):
                try:
                    parsed = json.loads(raw_sig)
                except Exception:
                    parsed = None
                if isinstance(parsed, dict):
                    tool_name = str(parsed.get("name") or "").strip()
                    if not tool_name:
                        continue
            if not tool_name:
                tool_name = raw_sig.split(":", 1)[0].strip()
        if tool_name and tool_name != "finalize_evidence":
            _add(tool_name)

    return used


class BaseAgent(ABC):
    """Abstract base class for extraction agents.

    Allows the application layer to work with agents without depending on
    specific DSPy implementations.
    """

    @abstractmethod
    def forward(self, document_text: str) -> Any:
        """Execute the extraction pipeline.

        Args:
            document_text: The input text to process.

        Returns:
            Extraction result.
        """
        pass

    @abstractmethod
    def save(self, path: str, *args: Any, **kwargs: Any) -> None:
        """Save the agent to a file."""
        pass

    @abstractmethod
    def load(self, path: str, *args: Any, **kwargs: Any) -> None:
        """Load the agent from a file."""
        pass


class UniversalExtractorMeta(type(BaseAgent), type(dspy.Module)):  # type: ignore[misc]
    """Metaclass for UniversalExtractor to resolve metaclass conflict."""
    pass


class UniversalExtractor(BaseAgent, dspy.Module, metaclass=UniversalExtractorMeta):
    """Task-agnostic extraction agent.

    Wraps a specific task signature with Chain-of-Thought reasoning,
    executing a LangGraph ReAct ExtractionGraph with tool-calling capabilities.
    """

    def __init__(
        self,
        signature_class: Type[dspy.Signature],
        client: Optional[Any] = None,
        chat_model: Optional[Any] = None,
        ingestion_dir: Optional[Union[str, Path]] = None,
        config_path: Optional[Union[str, Path]] = None,
        pdf_dir: Optional[Union[str, Path]] = None,
        dataset: Optional[str] = None,
        dataset_root: Optional[Union[str, Path]] = None,
        schema_config: Optional[Any] = None,
    ):
        """Initialize the UniversalExtractor."""
        BaseAgent.__init__(self)
        dspy.Module.__init__(self)
        self.prog = dspy.ChainOfThought(signature_class)
        self.signature_class = signature_class
        self._client = client
        self._chat_model = chat_model
        self._ingestion_dir = Path(ingestion_dir) if ingestion_dir else None
        self._config_path = Path(config_path) if config_path else None
        self._pdf_dir = Path(pdf_dir) if pdf_dir else None
        self._dataset = dataset if isinstance(dataset, str) and dataset.strip() else None
        self._dataset_root = Path(dataset_root) if dataset_root else None
        self._schema_config = schema_config
        self._graph: Optional[Any] = None
        self.tool_routing_demos: list[Dict[str, Any]] = []
        self.extraction_demos: list[Dict[str, Any]] = []
        self.distilled_field_descriptions: Dict[str, str] = {}
        self.distillation_metadata: Dict[str, Any] = {}

    def _resolve_config_path(self) -> Optional[Path]:
        """Return explicit config_path from self or attached client when available."""
        if isinstance(self._config_path, Path):
            return self._config_path
        raw_cfg = getattr(self._client, "config_path", None)
        if isinstance(raw_cfg, (str, Path)):
            return Path(raw_cfg)
        return None

    def _resolve_dataset_context(self) -> tuple[Optional[str], Optional[Path]]:
        """Resolve dataset / dataset_root from self or client when explicitly set."""
        dataset = self._dataset
        if dataset is None:
            raw_ds = getattr(self._client, "dataset", None)
            if isinstance(raw_ds, str) and raw_ds.strip():
                dataset = raw_ds.strip()

        dataset_root = self._dataset_root
        if dataset_root is None:
            raw_root = getattr(self._client, "dataset_root", None)
            if isinstance(raw_root, (str, Path)):
                dataset_root = Path(raw_root)

        return dataset, dataset_root

    def _get_or_create_graph(self) -> Optional[Any]:
        """Lazy initialization of ExtractionGraph from application settings."""
        if self._graph is not None:
            return self._graph

        try:
            from ae.core.config.settings import Settings
            from ae.extraction.client import ExtractionClient
            from ae.extraction.graph import ExtractionGraph

            output_field = self.signature_class.output_fields.get("extracted_data")
            output_model = getattr(output_field, "annotation", None)
            if output_model is None or not (
                isinstance(output_model, type) and issubclass(output_model, object)
            ):
                return None

            cfg_path = self._resolve_config_path()
            dataset, dataset_root = self._resolve_dataset_context()
            load_kwargs: Dict[str, Any] = {"load_env_file": True}
            if cfg_path is not None:
                load_kwargs["config_path"] = cfg_path
            if dataset is not None:
                load_kwargs["dataset"] = dataset
            if dataset_root is not None:
                load_kwargs["dataset_root"] = dataset_root
            settings = Settings.load(**load_kwargs)

            raw_client_pdf = getattr(self._client, "pdf_dir", None)
            pdf_dir = (
                self._pdf_dir
                or (Path(raw_client_pdf) if isinstance(raw_client_pdf, (str, Path)) else None)
                or settings.paths.pdf_dir
            )
            raw_client_ing = getattr(self._client, "ingestion_dir", None)
            ingestion_dir = (
                self._ingestion_dir
                or (Path(raw_client_ing) if isinstance(raw_client_ing, (str, Path)) else None)
                or settings.paths.ingestion_dir
            )

            if self._chat_model is not None:
                llm = self._chat_model
            elif self._client is not None:
                llm = self._client.get_chat_model()
            else:
                client = ExtractionClient.from_settings(
                    settings,
                    dataset=dataset,
                    dataset_root=dataset_root,
                    pdf_dir=pdf_dir,
                    ingestion_dir=ingestion_dir,
                )
                self._client = client
                llm = client.get_chat_model()

            ext_cfg = getattr(self._client, "extraction_config", None) or settings.extraction
            max_iterations = getattr(ext_cfg, "max_tool_iterations", 5)
            api_cfg = getattr(ext_cfg, "api_client", None)
            max_retries = getattr(api_cfg, "max_retries", 5) if api_cfg else 5
            retry_delay = getattr(api_cfg, "rate_limit_delay", 2.0) if api_cfg else 2.0
            batch_size = getattr(ext_cfg, "structured_output_batch_size", 0)
            max_batches = getattr(ext_cfg, "max_structured_output_batches", 50)
            enable_sanity_checks = getattr(ext_cfg, "enable_sanity_checks", True)
            agent_thinking_level = getattr(ext_cfg, "agent_thinking_level", "low")
            exec_cfg = getattr(ext_cfg, "execution", None)
            enable_record_dedup = bool(
                getattr(
                    ext_cfg,
                    "enable_record_dedup",
                    getattr(exec_cfg, "enable_record_dedup", True)
                    if exec_cfg is not None
                    else True,
                )
            )
            raw_src_track = getattr(
                ext_cfg,
                "enable_source_tracking",
                getattr(exec_cfg, "enable_source_tracking", False)
                if exec_cfg is not None
                else False,
            )
            enable_source_tracking = raw_src_track if isinstance(raw_src_track, bool) else False
            raw_src_policy = getattr(
                ext_cfg,
                "source_tracking_policy",
                getattr(exec_cfg, "source_tracking_policy", "warn")
                if exec_cfg is not None
                else "warn",
            )
            source_tracking_policy = raw_src_policy if isinstance(raw_src_policy, str) else "warn"
            raw_manifest_batch = getattr(
                ext_cfg,
                "manifest_first_batching",
                getattr(exec_cfg, "manifest_first_batching", False)
                if exec_cfg is not None
                else False,
            )
            manifest_first_batching = (
                raw_manifest_batch if isinstance(raw_manifest_batch, bool) else False
            )
            raw_manifest_size = getattr(
                ext_cfg,
                "manifest_batch_size",
                getattr(exec_cfg, "manifest_batch_size", 8) if exec_cfg is not None else 8,
            )
            manifest_batch_size = (
                int(raw_manifest_size)
                if isinstance(raw_manifest_size, int) and not isinstance(raw_manifest_size, bool)
                else 8
            )
            raw_inc_desc = getattr(
                ext_cfg,
                "include_schema_descriptions",
                getattr(exec_cfg, "include_schema_descriptions", False)
                if exec_cfg is not None
                else False,
            )
            include_schema_descriptions = (
                raw_inc_desc if isinstance(raw_inc_desc, bool) else False
            )

            agent_llm = None
            repair_llm = None
            if self._chat_model is None and isinstance(self._client, ExtractionClient):
                agent_llm = self._client.get_agent_chat_model()
                repair_llm = self._client.get_repair_chat_model()

            schema_cfg = self._schema_config
            if schema_cfg is None:
                schema_file = getattr(settings.paths, "schema_file", None)
                if isinstance(schema_file, (str, Path)) and Path(schema_file).is_file():
                    try:
                        from ae.core.schema.loader import load_schema_from_yaml

                        schema_cfg = load_schema_from_yaml(Path(schema_file))
                    except Exception as e:
                        logger.debug(f"Could not load SchemaConfig from {schema_file}: {e}")

            dedup_key_fields = (
                getattr(schema_cfg, "dedup_key_fields", None) if schema_cfg is not None else None
            )
            if dedup_key_fields is None:
                dedup_key_fields = getattr(output_model, "__ae_dedup_key_fields__", None)
            unit_pairs = getattr(schema_cfg, "unit_pairs", None) if schema_cfg is not None else None
            if unit_pairs is None:
                unit_pairs = getattr(output_model, "__ae_unit_pairs__", None)

            history_recorder = getattr(self._client, "history_recorder", None)

            self._graph = ExtractionGraph(
                llm=llm,
                output_model=output_model,
                max_tool_iterations=max_iterations,
                ingestion_dir=ingestion_dir,
                pdf_dir=pdf_dir,
                dataset=dataset,
                dataset_root=dataset_root,
                schema_config=schema_cfg,
                dedup_key_fields=(
                    list(dedup_key_fields)
                    if isinstance(dedup_key_fields, (list, tuple)) and dedup_key_fields
                    else None
                ),
                unit_pairs=(
                    [(str(p[0]), str(p[1])) for p in unit_pairs if len(p) == 2]
                    if isinstance(unit_pairs, (list, tuple)) and unit_pairs
                    else None
                ),
                max_retries=max_retries,
                retry_delay=retry_delay,
                inter_batch_delay=retry_delay,
                structured_output_batch_size=batch_size,
                max_structured_output_batches=max_batches,
                history_recorder=history_recorder,
                enable_sanity_checks=enable_sanity_checks,
                agent_thinking_level=agent_thinking_level,
                enable_record_dedup=enable_record_dedup,
                agent_llm=agent_llm,
                repair_llm=repair_llm,
                config_path=cfg_path,
                enable_source_tracking=enable_source_tracking,
                source_tracking_policy=source_tracking_policy,
                tool_routing_demos=self.tool_routing_demos or None,
                extraction_demos=self.extraction_demos or None,
                manifest_first_batching=manifest_first_batching,
                manifest_batch_size=manifest_batch_size,
                distilled_field_descriptions=self.distilled_field_descriptions or None,
                include_schema_descriptions=bool(
                    include_schema_descriptions or self.distilled_field_descriptions
                ),
            )
            return self._graph
        except Exception as e:
            logger.warning(f"Could not initialize ExtractionGraph, falling back to DSPy prog: {e}")
            return None

    def _resolve_latest_document_text(
        self,
        document_text: str,
        graph: Optional[Any],
    ) -> str:
        """Resolve the most enriched document text from disk and/or graph state for fallback."""
        m = _DOC_ID_RE.search(document_text)
        if not m:
            return document_text

        doc_id = m.group(1).strip()
        candidates: list[str] = []

        # 1. Fresh read from disk via DocumentRepository
        try:
            from ae.core.storage.documents import DocumentRepository

            if graph is not None and getattr(graph, "document_repo", None) is not None:
                disk_text = graph.document_repo.get(doc_id, getattr(graph, "ingestion_dir", None))
            else:
                ingestion_dir = self._ingestion_dir
                if ingestion_dir is None:
                    raw_client_ing = getattr(self._client, "ingestion_dir", None)
                    if isinstance(raw_client_ing, (str, Path)):
                        ingestion_dir = Path(raw_client_ing)
                if ingestion_dir is None:
                    from ae.core.config.settings import Settings

                    cfg_path = self._resolve_config_path()
                    dataset, dataset_root = self._resolve_dataset_context()
                    load_kwargs: Dict[str, Any] = {"load_env_file": False}
                    if cfg_path is not None:
                        load_kwargs["config_path"] = cfg_path
                    if dataset is not None:
                        load_kwargs["dataset"] = dataset
                    if dataset_root is not None:
                        load_kwargs["dataset_root"] = dataset_root
                    ingestion_dir = Settings.load(**load_kwargs).paths.ingestion_dir
                disk_text = DocumentRepository(ingestion_dir).get(doc_id)

            if disk_text:
                candidates.append(disk_text)
        except Exception as e:
            logger.debug(f"Could not refresh document '{doc_id}' from disk for fallback: {e}")

        # 2. In-memory enriched text recorded by ExtractionGraph
        if graph is not None and hasattr(graph, "get_last_document_text"):
            graph_text = graph.get_last_document_text(doc_id)
            if graph_text:
                candidates.append(graph_text)

        # 3. Original input text
        candidates.append(document_text)

        from ae.ingestion.parsers.gemini.stages.render_markdown import extract_unparsed_visual_ids

        # Pick candidate with fewest remaining unparsed visuals (ties prefer disk -> graph ->
        # original)
        best_text = min(
            candidates,
            key=lambda txt: len(extract_unparsed_visual_ids(txt)),
        )
        if not best_text.startswith(f"<!-- document_id: {doc_id} -->"):
            best_text = f"<!-- document_id: {doc_id} -->\n\n{best_text}"

        remaining = len(extract_unparsed_visual_ids(best_text))
        if best_text != document_text:
            logger.info(
                f"Refreshed fallback document_text for '{doc_id}' "
                f"(len={len(best_text)}, remaining_unparsed_visuals={remaining})"
            )
        return best_text

    def _run_dspy_fallback(self, document_text: str) -> dspy.Prediction:
        """Execute DSPy ChainOfThought fallback, respecting client adapter if configured."""
        from ae.core.storage.artifact_status import (
            ARTIFACT_STATUS_FILENAME,
            filter_artifact_statuses_for_document,
            format_artifact_status_block,
            load_artifact_status_registry,
            merge_artifact_status_entries,
        )
        from ae.ingestion.parsers.gemini.stages.render_markdown import (
            extract_artifact_statuses_from_markdown,
            strip_oracle_notes_comments,
        )

        status_entries: list[Any] = []
        try:
            status_entries.extend(extract_artifact_statuses_from_markdown(document_text))
        except Exception:
            pass
        doc_match = _DOC_ID_RE.search(document_text or "")
        if doc_match:
            doc_id = doc_match.group(1).strip()
            ingestion_dir = self._ingestion_dir
            if ingestion_dir is None:
                raw_client_ing = getattr(self._client, "ingestion_dir", None)
                if isinstance(raw_client_ing, (str, Path)):
                    ingestion_dir = Path(raw_client_ing)
            if ingestion_dir is not None and doc_id:
                registry = load_artifact_status_registry(
                    Path(ingestion_dir) / doc_id / ARTIFACT_STATUS_FILENAME
                )
                if registry and registry.entries:
                    status_entries.extend(registry.entries)
        merged_statuses = filter_artifact_statuses_for_document(
            merge_artifact_status_entries(status_entries),
            document_text,
        )
        status_block = format_artifact_status_block(merged_statuses)
        llm_document_text = strip_oracle_notes_comments(document_text)
        if status_block:
            llm_document_text = f"{llm_document_text}\n\n{status_block}"
        if self._client is not None and hasattr(self._client, "get_dspy_adapter"):
            try:
                adapter = self._client.get_dspy_adapter()
                if isinstance(adapter, dspy.LM):
                    with dspy.context(lm=adapter):
                        return self.prog(document_text=llm_document_text)
            except Exception as e:
                logger.debug(f"Could not bind client DSPy adapter for fallback: {e}")
        return self.prog(document_text=llm_document_text)

    def forward(self, document_text: str) -> dspy.Prediction:
        """Execute the extraction pipeline via ExtractionGraph or DSPy fallback."""
        graph = self._get_or_create_graph()
        if graph is not None:
            try:
                instruction = ""
                if (
                    hasattr(self.prog, "predict")
                    and hasattr(self.prog.predict, "signature")
                    and getattr(self.prog.predict.signature, "instructions", None)
                ):
                    instruction = self.prog.predict.signature.instructions or ""
                elif hasattr(self.prog, "extended_signature") and hasattr(
                    self.prog.extended_signature, "instructions"
                ):
                    instruction = self.prog.extended_signature.instructions or ""
                elif self.signature_class.__doc__:
                    instruction = self.signature_class.__doc__

                res = graph.run(
                    document_text=document_text,
                    system_instruction=instruction,
                )
                if res.get("extracted_data") is not None:
                    return dspy.Prediction(
                        extracted_data=res["extracted_data"],
                        rationale=res.get("rationale", ""),
                        used_tools=_extract_used_tools_from_graph_state(res),
                    )
            except CircuitBreakerError:
                raise
            except Exception as exc:
                logger.warning(
                    f"ExtractionGraph execution failed: {exc}. Falling back to DSPy prog."
                )

        fallback_text = self._resolve_latest_document_text(document_text, graph)
        m = _DOC_ID_RE.search(fallback_text)
        fallback_doc_id = m.group(1).strip() if m else None
        if graph is not None and fallback_doc_id and hasattr(graph, "clear_last_source_tracking"):
            graph.clear_last_source_tracking(fallback_doc_id)
        with extraction_log_context(
            doc_id=fallback_doc_id,
            source="dspy_fallback",
            stage="dspy_fallback",
        ):
            return self._run_dspy_fallback(fallback_text)

    def save(
        self,
        path: Union[str, Path],
        *args: Any,
        schema_config: Optional[Any] = None,
        model_version: str = "zero-shot",
        metrics: Optional[Dict[str, float]] = None,
        config_snapshot: Optional[Dict[str, Any]] = None,
        description: Optional[str] = None,
        initial_instruction_file: Optional[str] = None,
        instruction_hash: Optional[str] = None,
        schema_hash: Optional[str] = None,
        write_meta: bool = True,
        **kwargs: Any,
    ) -> None:
        """Save the agent to a file and optionally write companion .meta.json metadata."""
        path_str = str(path)
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
        dspy.Module.save(self, path_str, *args, **kwargs)

        if not write_meta:
            return

        import hashlib
        from datetime import datetime

        from ae.core.storage.agents import AgentMetadata

        resolved_schema_hash = schema_hash
        if resolved_schema_hash is None and schema_config is not None:
            if hasattr(schema_config, "get_schema_hash"):
                resolved_schema_hash = schema_config.get_schema_hash()
            elif hasattr(schema_config, "config") and hasattr(
                schema_config.config, "get_schema_hash"
            ):
                resolved_schema_hash = schema_config.config.get_schema_hash()
            elif isinstance(schema_config, dict):
                cfg_obj = schema_config.get("config")
                if cfg_obj is not None and hasattr(cfg_obj, "get_schema_hash"):
                    resolved_schema_hash = cfg_obj.get_schema_hash()

        resolved_instruction_hash = instruction_hash
        if resolved_instruction_hash is None and schema_config is not None:
            if hasattr(schema_config, "get_instruction_hash") and getattr(
                schema_config, "instruction_file", None
            ):
                try:
                    resolved_instruction_hash = schema_config.get_instruction_hash()
                except Exception:
                    pass
        if resolved_instruction_hash is None:
            instr_text = None
            if (
                hasattr(self, "prog")
                and hasattr(self.prog, "predict")
                and hasattr(self.prog.predict, "signature")
            ):
                instr_text = getattr(self.prog.predict.signature, "instructions", None)
            if not instr_text:
                instr_text = getattr(self.signature_class, "__doc__", None)
            if isinstance(instr_text, str) and instr_text:
                resolved_instruction_hash = hashlib.sha256(
                    instr_text.encode("utf-8")
                ).hexdigest()[:12]

        resolved_initial_instr_file = initial_instruction_file
        if resolved_initial_instr_file is None and schema_config is not None:
            resolved_initial_instr_file = getattr(schema_config, "instruction_file", None)

        meta = AgentMetadata(
            created_at=datetime.now(),
            model_version=model_version,
            metrics=dict(metrics) if metrics is not None else {},
            config_snapshot=dict(config_snapshot) if config_snapshot is not None else {},
            description=description,
            initial_instruction_file=resolved_initial_instr_file,
            instruction_hash=resolved_instruction_hash,
            schema_hash=resolved_schema_hash,
        )
        meta_path = Path(path_str).with_suffix(".meta.json")
        atomic_write_json(meta_path, meta.model_dump(mode="json"), indent=2, ensure_ascii=False)

    def dump_state(self, json_mode: bool = True) -> Dict[str, Any]:
        """Serialize DSPy parameters plus any persisted v2 distillation artifacts."""
        state = dspy.Module.dump_state(self, json_mode=json_mode)
        if (
            self.tool_routing_demos
            or self.extraction_demos
            or self.distilled_field_descriptions
            or self.distillation_metadata
        ):
            state["_ae_distillation"] = {
                "tool_routing_demos": list(self.tool_routing_demos),
                "extraction_demos": list(self.extraction_demos),
                "distilled_field_descriptions": dict(self.distilled_field_descriptions),
                "distillation_metadata": dict(self.distillation_metadata),
            }
        return state

    def load_state(
        self, state: Dict[str, Any], *, allow_unsafe_lm_state: bool = False
    ) -> None:
        """Restore DSPy parameters and optional v2 distillation artifacts."""
        dspy.Module.load_state(self, state, allow_unsafe_lm_state=allow_unsafe_lm_state)
        dist = state.get("_ae_distillation") if isinstance(state, dict) else None
        if isinstance(dist, dict):
            self.tool_routing_demos = [
                dict(d) for d in (dist.get("tool_routing_demos") or []) if isinstance(d, dict)
            ]
            self.extraction_demos = [
                dict(d) for d in (dist.get("extraction_demos") or []) if isinstance(d, dict)
            ]
            self.distilled_field_descriptions = {
                str(k): str(v)
                for k, v in (dist.get("distilled_field_descriptions") or {}).items()
                if str(k).strip() and str(v).strip()
            }
            meta = dist.get("distillation_metadata")
            self.distillation_metadata = dict(meta) if isinstance(meta, dict) else {}
        else:
            self.tool_routing_demos = []
            self.extraction_demos = []
            self.distilled_field_descriptions = {}
            self.distillation_metadata = {}
        self._graph = None

    def load(self, path: str, *args: Any, **kwargs: Any) -> None:
        """Load the agent from a file."""
        dspy.Module.load(self, path, *args, **kwargs)


@runtime_checkable
class SerializableAgent(Protocol):
    """Protocol for agents that can be serialized."""

    def dump_state(self) -> Dict[str, Any]:
        """Dump agent state to a dictionary."""
        ...


@runtime_checkable
class SaveableAgent(Protocol):
    """Protocol for agents that can be saved to a file."""

    def save(self, path: str, *args: Any, **kwargs: Any) -> None:
        """Save agent to a file."""
        ...
