import concurrent.futures
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

from ae.core.config.optimization_settings import IngestionConfig
from ae.core.llm.circuit_breaker import CircuitBreakerError
from ae.core.schema.config import VisualDomainProfileConfig
from ae.core.storage import DocumentRepository
from ae.ingestion.parsers import get_parser
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.profile_utils import (
    build_stage_fingerprint,
    resolve_ingestion_profile,
)

logger = logging.getLogger(__name__)


@dataclass
class IngestDocumentsRequest:
    """Request for document ingestion.

    Attributes:
        input_paths: List of PDF file paths to ingest.
        output_dir: Directory to save ingested documents.
        parser_name: Name of parser/ingester to use (e.g., "gemini").
        overwrite: Whether to overwrite existing files.
        parser_config: Optional configuration for the parser/ingester.
        concurrency: Number of concurrent threads to use.
        from_stage: Optional stage name to invalidate and run from.
    """

    input_paths: List[Path]
    output_dir: Path
    parser_name: str = "gemini"
    overwrite: bool = False
    parser_config: Optional[Any] = None
    concurrency: int = 4
    from_stage: Optional[str] = None
    cancel_event: Optional[threading.Event] = None


@dataclass
class IngestDocumentsResponse:
    """Response from document ingestion.

    Attributes:
        success: Whether ingestion succeeded overall.
        documents_parsed: Number of documents successfully ingested.
        documents_skipped: Number of documents skipped.
        total_documents: Total documents attempted.
        failed_documents: Number of failed documents.
        output_dir: Directory where documents were saved.
        error_message: Error message if failed.
        aborted: Whether ingestion was aborted due to a fatal error/interruption.
    """

    success: bool
    documents_parsed: int = 0
    documents_skipped: int = 0
    total_documents: int = 0
    failed_documents: int = 0
    output_dir: Optional[Path] = None
    error_message: Optional[str] = None
    aborted: bool = False


class IngestDocumentsUseCase:
    """Use case for ingesting PDF documents into structured format.

    This use case handles:
    1. Loading ingester/parser
    2. Ingesting documents
    3. Saving results
    """

    def __init__(self, document_repo: DocumentRepository):
        """Initialize the use case.

        Args:
            document_repo: Repository for saving documents.
        """
        self.document_repo = document_repo
        logger.debug("Initialized IngestDocumentsUseCase")

    def _can_skip_existing(
        self,
        pdf_path: Path,
        output_path: Path,
        request: IngestDocumentsRequest,
        parser: Any,
    ) -> bool:
        """Return True iff existing output can be skipped without invalidating Stage 01/02."""
        if not output_path.exists() or request.overwrite or request.from_stage:
            return False
        if request.parser_name != "gemini":
            return True

        cfg = (
            request.parser_config
            if request.parser_config is not None
            else getattr(parser, "cfg", None)
        )
        if not isinstance(cfg, IngestionConfig) or getattr(cfg, "gemini", None) is None:
            return True

        raw_prof = getattr(parser, "visual_domain_profile", None)
        explicit_prof = (
            raw_prof if isinstance(raw_prof, (str, dict, VisualDomainProfileConfig)) else None
        )
        profile = resolve_ingestion_profile(cfg, explicit_prof)
        exec_cfg = getattr(cfg, "execution", None)
        subdir = str(getattr(exec_cfg, "parse_visuals_subdir", None) or "04_parse_visuals").strip()
        artifacts = ArtifactManager(
            pdf_path.stem,
            base_dir=request.output_dir,
            parse_visuals_subdir=subdir,
        )
        fp_s1 = build_stage_fingerprint("parse_text", cfg, visual_domain_profile=profile)
        fp_s2 = build_stage_fingerprint("manifest_visuals", cfg, visual_domain_profile=profile)
        return artifacts.has_valid_stage_meta(
            "parse_text", fp_s1
        ) and artifacts.has_valid_stage_meta("manifest_visuals", fp_s2)

    def execute(self, request: IngestDocumentsRequest) -> IngestDocumentsResponse:
        """Execute document ingestion.

        Args:
            request: Ingestion request.

        Returns:
            Response with results.
        """
        try:
            logger.info(
                f"Starting document ingestion: {len(request.input_paths)} documents"
            )

            # Create output directory
            request.output_dir.mkdir(parents=True, exist_ok=True)

            # Configure from_stage and overwrite if requested
            if (
                request.from_stage
                and request.parser_config
                and hasattr(request.parser_config, "from_stage")
            ):
                request.parser_config.from_stage = request.from_stage
            if (
                request.overwrite
                and request.parser_config
                and hasattr(request.parser_config, "overwrite")
            ):
                request.parser_config.overwrite = True

            # Ensure parser writes artifacts into request.output_dir
            if request.parser_config is not None and hasattr(
                request.parser_config, "ingestion_dir"
            ):
                request.parser_config.ingestion_dir = request.output_dir

            # Get parser
            parser = get_parser(request.parser_name, request.parser_config)
            logger.info(f"Using parser: {request.parser_name}")

            # Parse documents
            stats = {
                "success": 0,
                "failed": 0,
                "skipped": 0,
                "total": len(request.input_paths),
            }

            if request.cancel_event is not None and request.cancel_event.is_set():
                logger.warning("Ingestion cancelled before starting.")
                return IngestDocumentsResponse(
                    success=False,
                    aborted=True,
                    documents_parsed=0,
                    documents_skipped=0,
                    total_documents=stats["total"],
                    failed_documents=stats["total"],
                    output_dir=request.output_dir,
                    error_message="Ingestion cancelled by user.",
                )

            use_batch = (
                getattr(
                    getattr(request.parser_config, "execution", None),
                    "use_batch_api",
                    False,
                )
                is True
            )
            if use_batch and hasattr(parser, "parse_batch"):
                pending_paths: list[Path] = []
                for pdf_path in request.input_paths:
                    output_path = request.output_dir / pdf_path.stem / f"{pdf_path.stem}.md"
                    if self._can_skip_existing(pdf_path, output_path, request, parser):
                        stats["skipped"] += 1
                    else:
                        pending_paths.append(pdf_path)

                if pending_paths:
                    try:
                        batch_outputs = parser.parse_batch(pending_paths)
                    except Exception as exc:
                        logger.error(f"Batch parsing failed: {exc}")
                        return IngestDocumentsResponse(
                            success=False,
                            documents_parsed=stats["success"],
                            documents_skipped=stats["skipped"],
                            total_documents=stats["total"],
                            failed_documents=stats["failed"] + len(pending_paths),
                            output_dir=request.output_dir,
                            error_message=str(exc),
                        )
                    for idx, pdf_path in enumerate(pending_paths):
                        if request.cancel_event is not None and request.cancel_event.is_set():
                            remaining = len(pending_paths) - idx
                            return IngestDocumentsResponse(
                                success=False,
                                aborted=True,
                                documents_parsed=stats["success"],
                                documents_skipped=stats["skipped"],
                                total_documents=stats["total"],
                                failed_documents=stats["failed"] + remaining,
                                output_dir=request.output_dir,
                                error_message="Ingestion cancelled by user.",
                            )
                        output_path = request.output_dir / pdf_path.stem / f"{pdf_path.stem}.md"
                        hybrid_text = batch_outputs.get(pdf_path.resolve()) or batch_outputs.get(
                            pdf_path
                        )
                        if hybrid_text:
                            self.document_repo.save(hybrid_text, output_path)
                            stats["success"] += 1
                        else:
                            stats["failed"] += 1

                return IngestDocumentsResponse(
                    success=stats["failed"] == 0,
                    documents_parsed=stats["success"],
                    documents_skipped=stats["skipped"],
                    total_documents=stats["total"],
                    failed_documents=stats["failed"],
                    output_dir=request.output_dir,
                )

            concurrency = getattr(request, "concurrency", 4)
            if concurrency < 1:
                concurrency = 4

            logger.info(f"Concurrency set to: {concurrency}")

            def parse_worker(i: int, pdf_path: Path) -> Tuple[str, str, Optional[Exception]]:
                try:
                    if request.cancel_event is not None and request.cancel_event.is_set():
                        return "cancelled", pdf_path.name, None

                    # Generate output path
                    output_path = request.output_dir / pdf_path.stem / f"{pdf_path.stem}.md"

                    # Check if already exists and Stage 01/02 metadata is still valid
                    if self._can_skip_existing(pdf_path, output_path, request, parser):
                        logger.debug(f"Skipping existing: {pdf_path.name}")
                        return "skipped", pdf_path.name, None

                    # Only delay if concurrency is 1 (sequential)
                    if (
                        concurrency == 1
                        and i > 0
                        and request.parser_config
                        and hasattr(request.parser_config, "request_delay")
                    ):
                        delay = float(request.parser_config.request_delay or 0.0)
                        if delay > 0.0:
                            if request.cancel_event is not None:
                                if request.cancel_event.wait(timeout=delay):
                                    return "cancelled", pdf_path.name, None
                            else:
                                time.sleep(delay)

                    if request.cancel_event is not None and request.cancel_event.is_set():
                        return "cancelled", pdf_path.name, None

                    # Parse document
                    logger.info(f"Parsing: {pdf_path.name}")
                    hybrid_text = parser.parse(pdf_path)

                    # Save document
                    self.document_repo.save(hybrid_text, output_path)
                    logger.info(f"✓ Parsed: {pdf_path.name}")
                    return "success", pdf_path.name, None

                except Exception as e:
                    logger.error(f"✗ Failed to parse {pdf_path.name}: {e}")
                    return "failed", pdf_path.name, e

            aborted = False
            abort_reason = "Batch processing was aborted due to CircuitBreakerError."
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
                # Submit tasks
                futures: dict[concurrent.futures.Future, Path] = {}
                for i, pdf_path in enumerate(request.input_paths):
                    if request.cancel_event is not None and request.cancel_event.is_set():
                        aborted = True
                        abort_reason = "Ingestion cancelled by user."
                        break
                    futures[executor.submit(parse_worker, i, pdf_path)] = pdf_path

                for future in concurrent.futures.as_completed(futures):
                    try:
                        status, _file_name, worker_exc = future.result()
                        if status == "success":
                            stats["success"] += 1
                        elif status == "skipped":
                            stats["skipped"] += 1
                        elif status == "cancelled":
                            aborted = True
                            abort_reason = "Ingestion cancelled by user."
                            for f in futures:
                                f.cancel()
                            break
                        else:
                            stats["failed"] += 1
                            if worker_exc and isinstance(worker_exc, CircuitBreakerError):
                                aborted = True
                                abort_reason = (
                                    "Batch processing was aborted due to CircuitBreakerError."
                                )
                                for f in futures:
                                    f.cancel()
                                break
                        if request.cancel_event is not None and request.cancel_event.is_set():
                            aborted = True
                            abort_reason = "Ingestion cancelled by user."
                            for f in futures:
                                f.cancel()
                            break
                    except Exception as e:
                        pdf_path = futures[future]
                        stats["failed"] += 1
                        logger.error(f"✗ Future threw exception for {pdf_path.name}: {e}")
                        if isinstance(e, CircuitBreakerError):
                            aborted = True
                            abort_reason = (
                                "Batch processing was aborted due to CircuitBreakerError."
                            )
                            for f in futures:
                                f.cancel()
                            break

            if aborted:
                processed_so_far = stats["success"] + stats["skipped"] + stats["failed"]
                remaining = stats["total"] - processed_so_far
                if remaining > 0:
                    stats["failed"] += remaining

                return IngestDocumentsResponse(
                    success=False,
                    aborted=True,
                    documents_parsed=stats["success"],
                    documents_skipped=stats["skipped"],
                    total_documents=stats["total"],
                    failed_documents=stats["failed"],
                    output_dir=request.output_dir,
                    error_message=abort_reason,
                )

            # Log summary
            logger.info(
                f"Ingestion complete: {stats['success']}/{stats['total']} succeeded "
                f"({stats['skipped']} skipped, {stats['failed']} failed)"
            )

            return IngestDocumentsResponse(
                success=stats["failed"] == 0,
                documents_parsed=stats["success"],
                documents_skipped=stats["skipped"],
                total_documents=stats["total"],
                failed_documents=stats["failed"],
                output_dir=request.output_dir,
            )

        except Exception as e:
            logger.error(f"Document ingestion failed: {e}", exc_info=True)

            return IngestDocumentsResponse(
                success=False,
                error_message=str(e),
            )
