"""GeminiParser: orchestrator for Ingestion v2 pipeline."""

from __future__ import annotations

import contextlib
import logging
import shutil
from pathlib import Path
from typing import Any, Optional, Union

import pymupdf as fitz

from ae.core.config.settings import IngestionConfig
from ae.core.exceptions import GeminiEmptyResponseError, GeminiMaxTokensError
from ae.ingestion.parsers.base import BaseParser
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.client import BatchRequestSpec, GeminiClient
from ae.ingestion.parsers.gemini.fitz_lock import FITZ_LOCK
from ae.ingestion.parsers.gemini.profile_utils import (
    build_stage_fingerprint,
    resolve_ingestion_profile,
)
from ae.ingestion.parsers.gemini.schemas import Manifest
from ae.ingestion.parsers.gemini.stages import (
    run_manifest_visuals,
    run_parse_text,
    run_render_manifest,
    run_render_pages_with_visuals,
)
from ae.ingestion.parsers.gemini.stages.manifest_visuals import (
    build_manifest_visuals_batch_spec,
    validate_and_retry_manifest,
)
from ae.ingestion.parsers.gemini.stages.parse_text import (
    _extract_pdf_pages_metadata,
    _generate_chunk_markdown,
    _is_silent_error_guard_enabled,
    _read_prompt_template,
    assemble_parse_text_chunks,
    atomic_write_text,
    build_parse_text_batch_specs,
    is_visual_tag_silent_error,
    strip_outer_code_fences,
    validate_and_retry_chunk_markdown,
)
from ae.ingestion.parsers.gemini.stages.silent_error_guard import (
    detect_parse_text_silent_error,
)

logger = logging.getLogger(__name__)


class GeminiParser(BaseParser):
    """End-to-end PDF parser using Google Gemini API (Ingestion v2 Lazy Agentic Pipeline).

    Orchestrates the 4-stage ingestion pipeline:
    1. parse_text: PDF → Markdown + <visual id="..."> placeholders (with 1-based page)
    2. render_pages: PyMuPDF: pages from placeholders → PNG (scaled to <= 768 px, 1 tile)
    3. classify: Placeholders + targeted page previews → manifest (blocks, types, pages)
    4. render_manifest: Lightweight manifest stubs <visual id="{id}" type="{type}"> into document.md
    """

    def __init__(
        self,
        config: IngestionConfig,
        visual_domain_profile: Any = None,
    ) -> None:
        if config is None:
            raise ValueError("IngestionConfig is required for GeminiParser")

        self.cfg = config
        self._gemini_cfg = config.gemini
        if self._gemini_cfg is None:
            raise ValueError("GeminiParser requires a 'gemini' section in IngestionConfig")

        self.visual_domain_profile = resolve_ingestion_profile(
            config, visual_domain_profile
        )
        self._api_key: Optional[str] = None
        self._client: Optional[GeminiClient] = None
        logger.info("Initialised GeminiParser (Ingestion v2).")

    @property
    def client(self) -> GeminiClient:
        """Lazy initialization of GeminiClient."""
        if self._client is None:
            self._client = GeminiClient(
                self._gemini_cfg,
                self._api_key,
                api_key_resolver=self._resolve_api_key,
            )
        return self._client

    # ------------------------------------------------------------------
    # API key resolution
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_api_key() -> str:
        """Retrieve Gemini API key from environment or Settings."""
        import os

        key = os.environ.get("GEMINI_API_KEY")
        if key:
            return key

        try:
            from ae.core.config.settings import Settings

            settings = Settings.load(load_env_file=True)
            if settings.gemini_api_key:
                return settings.gemini_api_key.get_secret_value()
        except Exception:
            pass

        raise EnvironmentError(
            "GEMINI_API_KEY not found. Set environment variable or configure in .env",
        )

    def _parse_visuals_subdir(self) -> str:
        subdir = getattr(getattr(self.cfg, "execution", None), "parse_visuals_subdir", None)
        return str(subdir).strip() if subdir else "04_parse_visuals"

    # ------------------------------------------------------------------
    # Parse entrypoint
    # ------------------------------------------------------------------

    def parse(self, file_path: Union[str, Path]) -> str:
        """Execute the full Ingestion v2 pipeline on a single PDF."""
        pdf_path = Path(file_path).resolve()
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        doc_name = pdf_path.stem
        artifacts = ArtifactManager(
            doc_name,
            base_dir=self.cfg.ingestion_dir,
            parse_visuals_subdir=self._parse_visuals_subdir(),
        )

        # Handle stage invalidation
        from_stage = getattr(self.cfg, "from_stage", None)
        overwrite = getattr(self.cfg, "overwrite", False)

        if overwrite:
            artifacts.invalidate_from_stage("parse_text")
        elif from_stage:
            artifacts.invalidate_from_stage(from_stage)

        with FITZ_LOCK:
            with fitz.open(pdf_path) as pdf_doc:
                total_pages = len(pdf_doc)

        scope_cm = (
            self.client.doc_scope(doc_name)
            if hasattr(self.client, "doc_scope")
            else contextlib.nullcontext()
        )
        with scope_cm:
            # Stage 1: parse_text (parses 1-page chunks in parallel via inline PDF)
            clean_md, placeholders = run_parse_text(
                self.client,
                None,
                artifacts,
                self.cfg,
                pdf_path=pdf_path,
                raise_on_unresolved_visual_errors=True,
            )

            # Stage 2: manifest_visuals (invalidate before rendering pages if fingerprint changed)
            fp_s2 = build_stage_fingerprint(
                "manifest_visuals",
                self.cfg,
                visual_domain_profile=self.visual_domain_profile,
            )
            if not artifacts.has_valid_stage_meta("manifest_visuals", fp_s2):
                artifacts.invalidate_from_stage("manifest_visuals")

            run_render_pages_with_visuals(
                pdf_path,
                placeholders,
                artifacts,
                self.cfg,
            )

            manifest_kwargs = (
                {"visual_domain_profile": self.visual_domain_profile}
                if self.visual_domain_profile is not None
                else {}
            )
            manifest = run_manifest_visuals(
                self.client,
                placeholders,
                artifacts,
                self.cfg,
                total_pages=total_pages,
                **manifest_kwargs,
            )

            # Stage 4: render_manifest (embeds lightweight manifest stubs)
            manifest_md = run_render_manifest(
                clean_md,
                manifest,
                artifacts,
                self.client,
            )

        if not manifest_md or not manifest_md.strip():
            raise GeminiEmptyResponseError(
                stage="render_manifest",
                details=f"Final rendered Markdown for document '{doc_name}' is empty.",
            )

        return manifest_md

    def parse_batch(self, file_paths: list[Union[str, Path]]) -> dict[Path, str]:
        """Execute Stage 01 (parse_text) and Stage 02 (classify) via Gemini Batch API."""
        resolved_paths = [Path(p).resolve() for p in file_paths]
        if not resolved_paths:
            return {}

        from_stage = getattr(self.cfg, "from_stage", None)
        overwrite = getattr(self.cfg, "overwrite", False)
        use_guard = _is_silent_error_guard_enabled(self.cfg)
        stage1_cfg = self.cfg.gemini.get_stage_config("parse_text")
        stage1_provider = GeminiClient._normalize_provider(getattr(stage1_cfg, "provider", None))
        stage2_cfg = self.cfg.gemini.get_stage_config("classify")
        stage2_provider = GeminiClient._normalize_provider(getattr(stage2_cfg, "provider", None))
        static_sys_prompt = _read_prompt_template()

        doc_states: dict[Path, dict] = {}
        all_chunk_specs: list[BatchRequestSpec] = []
        tmp_dirs: list[Path] = []
        unresolved_docs: list[str] = []

        try:
            # 1. Stage invalidation + prepare Stage 1 batch specs (or run sync/pool for non-Gemini
            # providers)
            for pdf_path in resolved_paths:
                if not pdf_path.exists():
                    raise FileNotFoundError(f"PDF file not found: {pdf_path}")
                doc_name = pdf_path.stem
                artifacts = ArtifactManager(
                    doc_name,
                    base_dir=self.cfg.ingestion_dir,
                    parse_visuals_subdir=self._parse_visuals_subdir(),
                )
                if overwrite:
                    artifacts.invalidate_from_stage("parse_text")
                elif from_stage:
                    artifacts.invalidate_from_stage(from_stage)

                with FITZ_LOCK:
                    with fitz.open(pdf_path) as pdf_doc:
                        total_pages = len(pdf_doc)

                fp_s1 = build_stage_fingerprint("parse_text", self.cfg)
                if not artifacts.has_valid_stage_meta("parse_text", fp_s1):
                    artifacts.invalidate_from_stage("parse_text")

                if artifacts.has_parse_text_artifact() or stage1_provider != "gemini":
                    try:
                        with self.client.doc_scope(doc_name):
                            clean_md, placeholders = run_parse_text(
                                self.client,
                                None,
                                artifacts,
                                self.cfg,
                                pdf_path=pdf_path,
                                raise_on_unresolved_visual_errors=True,
                            )
                        doc_states[pdf_path] = {
                            "artifacts": artifacts,
                            "clean_md": clean_md,
                            "placeholders": placeholders,
                            "chunks": [],
                            "total_pages": total_pages,
                        }
                    except GeminiEmptyResponseError as exc:
                        if len(resolved_paths) == 1:
                            raise
                        logger.error(
                            f"Stage 1 [parse_text] failed for '{doc_name}': {exc}"
                        )
                        unresolved_docs.append(doc_name)
                    continue

                chunks, specs, tmp_dir = build_parse_text_batch_specs(
                    self.client, pdf_path, artifacts, self.cfg
                )
                tmp_dirs.append(tmp_dir)
                all_chunk_specs.extend(specs)
                has_uncached = len(specs) > 0
                if use_guard and has_uncached:
                    page_texts, page_visual_flags = _extract_pdf_pages_metadata(pdf_path)
                else:
                    page_texts, page_visual_flags = {}, {}
                doc_states[pdf_path] = {
                    "artifacts": artifacts,
                    "chunks": chunks,
                    "total_pages": total_pages,
                    "page_texts": page_texts,
                    "page_visual_flags": page_visual_flags,
                }

            batch_chunk_results = (
                self.client.run_batch_requests(all_chunk_specs, display_name="ae-parse-text")
                if all_chunk_specs
                else {}
            )

            # Finalize Stage 1 per document (with Silent-Error Guard & sync fallback on any missing
            # chunk)
            for pdf_path, state in list(doc_states.items()):
                if "clean_md" in state:
                    continue
                artifacts = state["artifacts"]
                chunks = state["chunks"]
                page_texts = state["page_texts"]
                page_visual_flags = state.get("page_visual_flags", {})
                chunk_texts: list[Optional[str]] = []
                has_unresolved_visual_errors = False

                with self.client.doc_scope(artifacts.doc_name):
                    for start_page, end_page, chunk_pdf_path in chunks:
                        cache_path = artifacts.chunks_dir / f"chunk_{start_page}_{end_page}.md"
                        if cache_path.exists() and cache_path.stat().st_size > 0:
                            chunk_texts.append(cache_path.read_text(encoding="utf-8"))
                            continue

                        key = f"{artifacts.doc_name}__chunk_{start_page}_{end_page}"
                        item_res = batch_chunk_results.get(key)
                        chunk_md = item_res.text if (item_res and not item_res.error) else None
                        initial_max_tokens_exc: Optional[GeminiMaxTokensError] = None

                        if (
                            item_res is not None
                            and getattr(item_res, "error_type", None) == "GeminiMaxTokensError"
                        ):
                            max_tok_exc = GeminiMaxTokensError(
                                stage="parse_text",
                                details=item_res.error
                                or f"Batch item '{key}' truncated at MAX_TOKENS.",
                            )
                            if not use_guard:
                                raise max_tok_exc
                            initial_max_tokens_exc = max_tok_exc
                        elif not chunk_md or not chunk_md.strip():
                            logger.warning(
                                f"Batch item '{key}' failed/empty ("
                                f"{getattr(item_res, 'error', None)}); "
                                f"falling back to sync generate_text."
                            )
                            try:
                                chunk_md = _generate_chunk_markdown(
                                    self.client,
                                    chunk_pdf_path,
                                    start_page,
                                    end_page,
                                    static_sys_prompt,
                                    stage1_cfg,
                                    self.cfg,
                                )
                            except GeminiMaxTokensError as exc:
                                if not use_guard:
                                    raise
                                initial_max_tokens_exc = exc
                            except GeminiEmptyResponseError:
                                if not use_guard:
                                    raise
                                chunk_md = ""

                        raw_txt = ""
                        has_visual_content = False
                        if use_guard:
                            raw_txt = "\n".join(
                                page_texts.get(p, "") for p in range(start_page, end_page + 1)
                            )
                            has_visual_content = any(
                                page_visual_flags.get(p, False)
                                for p in range(start_page, end_page + 1)
                            )
                            chunk_md = validate_and_retry_chunk_markdown(
                                client=self.client,
                                chunk_md=chunk_md if chunk_md is not None else "",
                                chunk_pdf_path=chunk_pdf_path,
                                start_page=start_page,
                                end_page=end_page,
                                static_system_prompt=static_sys_prompt,
                                stage_cfg=stage1_cfg,
                                config=self.cfg,
                                raw_pdf_txt=raw_txt,
                                doc_name=artifacts.doc_name,
                                initial_max_tokens_exc=initial_max_tokens_exc,
                                has_visual_content=has_visual_content,
                            )
                        else:
                            chunk_md = strip_outer_code_fences(chunk_md or "")

                        if not chunk_md or not chunk_md.strip():
                            raise GeminiEmptyResponseError(
                                stage="parse_text",
                                details=(
                                    f"Empty chunk response for '{key}' of '{artifacts.doc_name}'."
                                ),
                            )

                        should_cache = True
                        if use_guard:
                            final_err = detect_parse_text_silent_error(
                                chunk_md,
                                pdf_page_text=raw_txt,
                                has_visual_content=has_visual_content,
                            )
                            if is_visual_tag_silent_error(final_err):
                                logger.error(
                                    f"Stage 1 [parse_text]: Unresolved visual tag error for '{key}"
                                    "' "
                                    f"({final_err}); skipping chunk and stage artifact cache."
                                )
                                should_cache = False
                                has_unresolved_visual_errors = True

                        if should_cache:
                            atomic_write_text(cache_path, chunk_md)
                        chunk_texts.append(chunk_md)

                    clean_md, placeholders = assemble_parse_text_chunks(
                        chunks,
                        chunk_texts,
                        artifacts,
                        save_artifacts=not has_unresolved_visual_errors,
                        config=self.cfg,
                    )
                    if has_unresolved_visual_errors:
                        unresolved_docs.append(artifacts.doc_name)
                        doc_states.pop(pdf_path, None)
                        continue
                    state["clean_md"] = clean_md
                    state["placeholders"] = placeholders
        finally:
            for spec in all_chunk_specs:
                for handle in getattr(spec, "uploaded_handles", []) or []:
                    self.client.delete_file(handle)
            for td in tmp_dirs:
                if td.exists():
                    shutil.rmtree(td, ignore_errors=True)

        if unresolved_docs and not doc_states:
            raise GeminiEmptyResponseError(
                stage="parse_text",
                details=(
                    f"Unresolved visual tag error(s) in Stage 1 for: {', '.join(unresolved_docs)}"
                ),
            )

        # 2. Render page previews and prepare Stage 2 (classify) batch specs (only for Gemini
        # provider)
        fp_s2 = build_stage_fingerprint(
            "manifest_visuals",
            self.cfg,
            visual_domain_profile=self.visual_domain_profile,
        )
        classify_kwargs: dict[str, Any] = (
            {"visual_domain_profile": self.visual_domain_profile}
            if self.visual_domain_profile is not None
            else {}
        )
        classify_specs: list[BatchRequestSpec] = []
        for pdf_path, state in doc_states.items():
            artifacts = state["artifacts"]
            placeholders = state["placeholders"]
            if not artifacts.has_valid_stage_meta("manifest_visuals", fp_s2):
                artifacts.invalidate_from_stage("manifest_visuals")
            run_render_pages_with_visuals(pdf_path, placeholders, artifacts, self.cfg)
            if stage2_provider == "gemini":
                classify_spec = build_manifest_visuals_batch_spec(
                    placeholders,
                    artifacts,
                    self.cfg,
                    total_pages=state.get("total_pages"),
                    **classify_kwargs,
                )
                if classify_spec is not None:
                    classify_specs.append(classify_spec)

        classify_results = (
            self.client.run_batch_requests(classify_specs, display_name="ae-classify")
            if classify_specs
            else {}
        )

        # 3. Finalize Stage 2 + Stage 4 render_manifest per document
        outputs: dict[Path, str] = {}
        for pdf_path, state in doc_states.items():
            artifacts = state["artifacts"]
            placeholders = state["placeholders"]
            clean_md = state["clean_md"]
            doc_total_pages = state.get("total_pages")
            with self.client.doc_scope(artifacts.doc_name):
                if stage2_provider != "gemini" or artifacts.has_manifest_artifact():
                    manifest = run_manifest_visuals(
                        self.client,
                        placeholders,
                        artifacts,
                        self.cfg,
                        total_pages=doc_total_pages,
                        **classify_kwargs,
                    )
                else:
                    c_key = f"{artifacts.doc_name}__classify"
                    c_res = classify_results.get(c_key)
                    if c_res and not c_res.error and isinstance(c_res.parsed, Manifest):
                        manifest = validate_and_retry_manifest(
                            self.client,
                            c_res.parsed,
                            placeholders,
                            artifacts,
                            self.cfg,
                            total_pages=doc_total_pages,
                            **classify_kwargs,
                        )
                        artifacts.save_json(artifacts.manifest_json_path, manifest)
                        artifacts.write_stage_meta("manifest_visuals", fp_s2)
                    elif (
                        c_res is not None
                        and getattr(c_res, "error_type", None) == "GeminiMaxTokensError"
                    ):
                        classify_max_tok_exc = GeminiMaxTokensError(
                            stage="classify",
                            details=c_res.error or f"Batch item '{c_key}' truncated at MAX_TOKENS.",
                        )
                        if not use_guard:
                            raise classify_max_tok_exc
                        manifest = validate_and_retry_manifest(
                            self.client,
                            None,
                            placeholders,
                            artifacts,
                            self.cfg,
                            total_pages=doc_total_pages,
                            initial_max_tokens_exc=classify_max_tok_exc,
                            **classify_kwargs,
                        )
                        artifacts.save_json(artifacts.manifest_json_path, manifest)
                        artifacts.write_stage_meta("manifest_visuals", fp_s2)
                    else:
                        logger.warning(
                            f"Batch classify failed for '{artifacts.doc_name}' "
                            f"({getattr(c_res, 'error', None)}); falling back to sync."
                        )
                        manifest = run_manifest_visuals(
                            self.client,
                            placeholders,
                            artifacts,
                            self.cfg,
                            total_pages=doc_total_pages,
                            **classify_kwargs,
                        )

                manifest_md = run_render_manifest(clean_md, manifest, artifacts, self.client)
                outputs[pdf_path] = manifest_md

        return outputs
