"""Batch extraction use case.

This use case handles running extraction on multiple documents
using a trained agent.
"""

import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ae.core.llm.circuit_breaker import CircuitBreakerError
from ae.core.storage import DocumentRepository, ExtractionRepository
from ae.core.utils import atomic_write_json
from ae.extraction.manager import AgentManager

logger = logging.getLogger(__name__)

_DOC_ID_RE = re.compile(r"<!--\s*document_id:\s*([^\s>]+)\s*-->")


@dataclass
class BatchExtractionRequest:
    """Request for batch extraction.

    Attributes:
        task: Task definition (TaskBundle).
        agent_path: Path to trained agent.
        document_ids: List of document IDs to process.
        output_dir: Directory to save extractions.
    """

    task: Any
    agent_path: Path
    document_ids: List[str]
    output_dir: Path
    task_dict: Optional[Dict[str, Any]] = None
    client: Optional[Any] = None
    history_dir: Optional[Path] = None
    save_llm_history: Optional[bool] = None
    config_path: Optional[Path] = None
    pdf_dir: Optional[Path] = None
    dataset: Optional[str] = None
    dataset_root: Optional[Path] = None
    schema_config: Optional[Any] = None
    cancel_event: Optional[threading.Event] = None


@dataclass
class BatchExtractionResponse:
    """Response from batch extraction.

    Attributes:
        success: Whether extraction succeeded.
        extractions_saved: Number of extractions saved.
        total_documents: Total documents processed.
        failed_documents: Number of failed documents.
        output_dir: Directory where extractions were saved.
        error_message: Error message if failed.
        aborted: Whether the extraction was aborted due to a fatal error/interruption.
    """

    success: bool
    extractions_saved: int = 0
    total_documents: int = 0
    failed_documents: int = 0
    output_dir: Optional[Path] = None
    error_message: Optional[str] = None
    aborted: bool = False
    cost_usd_total: float = 0.0
    cost_usd_per_doc: float = 0.0
    cost_by_doc: Dict[str, float] = field(default_factory=dict)


class BatchExtractionUseCase:
    """Use case for batch extraction.

    This use case handles:
    1. Loading the trained agent
    2. Loading documents
    3. Running extractions
    4. Saving results
    """

    def __init__(
        self,
        agent_manager: AgentManager,
        document_repo: DocumentRepository,
        extraction_repo: ExtractionRepository,
    ):
        """Initialize the use case.

        Args:
            agent_manager: Service for managing agents.
            document_repo: Repository for loading documents.
            extraction_repo: Repository for saving extractions.
        """
        self.agent_manager = agent_manager
        self.document_repo = document_repo
        self.extraction_repo = extraction_repo
        logger.debug("Initialized BatchExtractionUseCase")

    def execute(self, request: BatchExtractionRequest) -> BatchExtractionResponse:
        """Execute batch extraction.

        Args:
            request: Extraction request.

        Returns:
            Response with results.
        """
        history_started_here = False
        try:
            logger.info(
                f"Starting batch extraction for {len(request.document_ids)} documents"
            )

            if request.client is not None and request.history_dir is not None:
                save_history_enabled = (
                    request.save_llm_history
                    if request.save_llm_history is not None
                    else bool(getattr(request.client, "save_llm_history", True))
                )
                if (
                    save_history_enabled
                    and hasattr(request.client, "start_history_session")
                ):
                    recorder = getattr(request.client, "history_recorder", None)
                    was_streaming = bool(recorder and recorder.is_streaming)
                    request.client.start_history_session(request.history_dir)
                    history_started_here = not was_streaming

            # Load agent as callable object (reconstruct from saved state)
            agent = self.agent_manager.load_agent_as_object(
                request.agent_path,
                task=request.task,
                task_dict=request.task_dict,
                client=request.client,
                config_path=request.config_path,
            )
            if (
                getattr(agent, "_ingestion_dir", None) is None
                and self.document_repo.ingestion_dir is not None
            ):
                agent._ingestion_dir = self.document_repo.ingestion_dir
            if getattr(agent, "_pdf_dir", None) is None and request.pdf_dir is not None:
                agent._pdf_dir = Path(request.pdf_dir)
            if getattr(agent, "_dataset", None) is None and request.dataset is not None:
                agent._dataset = request.dataset
            if getattr(agent, "_dataset_root", None) is None and request.dataset_root is not None:
                agent._dataset_root = Path(request.dataset_root)
            if getattr(agent, "_schema_config", None) is None and request.schema_config is not None:
                agent._schema_config = request.schema_config

            # Create output directory
            request.output_dir.mkdir(parents=True, exist_ok=True)

            # Log starting extraction
            logger.info("Starting extraction")

            # Run extractions
            stats = {"success": 0, "failed": 0, "total": len(request.document_ids)}
            aborted = False
            abort_reason = "Batch processing was aborted due to CircuitBreakerError."
            cost_by_doc: Dict[str, float] = {}
            succeeded_doc_ids: List[str] = []
            recorder = getattr(request.client, "history_recorder", None) if request.client else None

            def _read_doc_cost(target_doc_id: str) -> Optional[float]:
                if request.client is not None and hasattr(request.client, "get_doc_cost"):
                    return float(request.client.get_doc_cost(target_doc_id))
                if recorder is not None and hasattr(recorder, "get_doc_cost"):
                    return float(recorder.get_doc_cost(target_doc_id))
                return None

            for idx, doc_id in enumerate(request.document_ids):
                if request.cancel_event is not None and request.cancel_event.is_set():
                    logger.warning(
                        f"[{idx + 1}/{len(request.document_ids)}] Cancellation requested; "
                        "stopping batch extraction."
                    )
                    stats["failed"] += len(request.document_ids) - idx
                    aborted = True
                    abort_reason = "Batch extraction cancelled by user."
                    break
                try:
                    # Get document text
                    doc_text = self.document_repo.get(doc_id)
                    if doc_text is None:
                        logger.warning(f"Document not found: {doc_id}")
                        stats["failed"] += 1
                        continue

                    if not _DOC_ID_RE.search(doc_text):
                        doc_text = f"<!-- document_id: {doc_id} -->\n\n{doc_text}"

                    # Log progress before extraction
                    logger.info(
                        f"[{idx + 1}/{len(request.document_ids)}] Processing document: {doc_id}"
                    )

                    # Run extraction
                    prediction = self._run_extraction(agent, doc_text)

                    # Save extraction
                    recs = getattr(prediction, "records", getattr(prediction, "experiments", []))
                    doc_meta: Dict[str, Any] = {"document_id": doc_id}
                    doc_cost = _read_doc_cost(doc_id)
                    if doc_cost is not None:
                        doc_meta["cost_usd"] = round(doc_cost, 8)
                        cost_by_doc[doc_id] = round(doc_cost, 8)
                    graph_obj = getattr(agent, "_graph", None)
                    if graph_obj is not None and hasattr(graph_obj, "get_last_source_tracking"):
                        st_report = graph_obj.get_last_source_tracking(doc_id)
                        if isinstance(st_report, dict) and st_report:
                            doc_meta["source_tracking"] = st_report

                    output_path = request.output_dir / f"{doc_id}.json"
                    self.extraction_repo.save(
                        extractions=recs,
                        output_path=output_path,
                        document_metadata=doc_meta,
                    )

                    stats["success"] += 1
                    succeeded_doc_ids.append(doc_id)
                    logger.debug(
                        f"[{idx + 1}/{len(request.document_ids)}] Completed {doc_id}: "
                        f"{len(recs)} records"
                    )

                except CircuitBreakerError as e:
                    doc_cost = _read_doc_cost(doc_id)
                    if doc_cost is not None and doc_cost > 0:
                        cost_by_doc[doc_id] = round(doc_cost, 8)
                    logger.error(
                        f"[{idx + 1}/{len(request.document_ids)}] Circuit breaker OPEN for {doc_id}"
                        ": "
                        f"{e}. Stopping batch processing."
                    )
                    stats["failed"] += len(request.document_ids) - idx
                    aborted = True
                    break
                except Exception as e:
                    doc_cost = _read_doc_cost(doc_id)
                    if doc_cost is not None and doc_cost > 0:
                        cost_by_doc[doc_id] = round(doc_cost, 8)
                    logger.error(
                        f"[{idx + 1}/{len(request.document_ids)}] Failed to process {doc_id}: {e}"
                    )
                    stats["failed"] += 1
                    continue

            cost_summary: Dict[str, Any] = {}
            if request.client is not None and hasattr(request.client, "get_cost_summary"):
                cost_summary = request.client.get_cost_summary()
            elif recorder is not None and hasattr(recorder, "get_cost_summary"):
                cost_summary = recorder.get_cost_summary()

            summary_cost_by_doc = cost_summary.get("cost_by_doc")
            if isinstance(summary_cost_by_doc, dict):
                for raw_key, raw_val in summary_cost_by_doc.items():
                    key = str(raw_key).strip()
                    if not key:
                        continue
                    try:
                        val = round(float(raw_val), 8)
                    except (TypeError, ValueError):
                        continue
                    if key not in cost_by_doc or val > cost_by_doc[key]:
                        cost_by_doc[key] = val

            cost_usd_total = float(
                cost_summary.get("cost_usd_total", sum(cost_by_doc.values())) or 0.0
            )
            billed_docs = len(cost_by_doc) if cost_by_doc else stats["success"]
            cost_usd_per_billed_doc = (
                round(cost_usd_total / billed_docs, 8) if billed_docs > 0 else 0.0
            )
            if cost_by_doc:
                succeeded_cost_total = sum(cost_by_doc.get(d, 0.0) for d in succeeded_doc_ids)
            else:
                succeeded_cost_total = cost_usd_total
            cost_usd_per_succeeded_doc = (
                round(succeeded_cost_total / stats["success"], 8)
                if stats["success"] > 0
                else 0.0
            )
            cost_usd_per_doc = cost_usd_per_billed_doc

            try:
                summary_payload = {
                    "total_documents": stats["total"],
                    "extractions_saved": stats["success"],
                    "failed_documents": stats["failed"],
                    "aborted": aborted,
                    "cost_usd_total": round(cost_usd_total, 8),
                    "cost_usd_per_doc": cost_usd_per_doc,
                    "cost_usd_per_billed_doc": cost_usd_per_billed_doc,
                    "cost_usd_per_succeeded_doc": cost_usd_per_succeeded_doc,
                    "cost_by_doc": cost_by_doc,
                    "prompt_tokens": int(cost_summary.get("prompt_tokens", 0) or 0),
                    "completion_tokens": int(cost_summary.get("completion_tokens", 0) or 0),
                    "cached_tokens": int(cost_summary.get("cached_tokens", 0) or 0),
                    "reasoning_tokens": int(cost_summary.get("reasoning_tokens", 0) or 0),
                }
                atomic_write_json(
                    request.output_dir / "run_summary.json",
                    summary_payload,
                    indent=2,
                    ensure_ascii=False,
                )
            except Exception as sum_exc:
                logger.debug(f"Could not write extraction run_summary.json: {sum_exc}")

            if aborted:
                return BatchExtractionResponse(
                    success=False,
                    aborted=True,
                    extractions_saved=stats["success"],
                    total_documents=stats["total"],
                    failed_documents=stats["failed"],
                    output_dir=request.output_dir,
                    error_message=abort_reason,
                    cost_usd_total=round(cost_usd_total, 8),
                    cost_usd_per_doc=cost_usd_per_doc,
                    cost_by_doc=cost_by_doc,
                )

            all_failed = stats["total"] > 0 and stats["success"] == 0 and stats["failed"] > 0
            if all_failed:
                logger.error(
                    f"Batch extraction failed: 0/{stats['total']} succeeded "
                    f"({stats['failed']} failed, cost_usd_total=${cost_usd_total:.6f})"
                )
                return BatchExtractionResponse(
                    success=False,
                    extractions_saved=stats["success"],
                    total_documents=stats["total"],
                    failed_documents=stats["failed"],
                    output_dir=request.output_dir,
                    error_message="All documents failed during extraction.",
                    cost_usd_total=round(cost_usd_total, 8),
                    cost_usd_per_doc=cost_usd_per_doc,
                    cost_by_doc=cost_by_doc,
                )

            logger.info(
                f"Batch extraction complete: {stats['success']}/{stats['total']} succeeded "
                f"(cost_usd_total=${cost_usd_total:.6f}, cost_usd_per_doc=${cost_usd_per_doc:.6f})"
            )

            return BatchExtractionResponse(
                success=True,
                extractions_saved=stats["success"],
                total_documents=stats["total"],
                failed_documents=stats["failed"],
                output_dir=request.output_dir,
                cost_usd_total=round(cost_usd_total, 8),
                cost_usd_per_doc=cost_usd_per_doc,
                cost_by_doc=cost_by_doc,
            )

        except Exception as e:
            logger.error(f"Batch extraction failed: {e}", exc_info=True)

            return BatchExtractionResponse(
                success=False,
                error_message=str(e),
            )
        finally:
            if (
                history_started_here
                and request.client is not None
                and request.history_dir is not None
                and hasattr(request.client, "save_history")
            ):
                try:
                    request.client.save_history(request.history_dir)
                except Exception as hist_exc:
                    logger.warning(f"Failed to save LLM history: {hist_exc}")

    def _run_extraction(self, agent: Any, document_text: str) -> Any:
        """Run extraction on a single document.

        Args:
            agent: Trained agent.
            document_text: Document text to process.

        Returns:
            Extraction result.
        """
        # Call agent with document text
        result = agent(document_text=document_text)

        # Return extracted data
        return result.extracted_data if hasattr(result, "extracted_data") else result
