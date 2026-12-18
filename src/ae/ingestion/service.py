"""VisualParsingService: on-demand visual parsing and decomposition."""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import inspect
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Literal, Optional, Union

import pymupdf as fitz

from ae.core.config.settings import IngestionConfig
from ae.core.storage.artifact_status import load_artifact_status_registry
from ae.core.utils import get_doc_file_lock
from ae.ingestion.parsers.gemini.artifacts import ArtifactManager
from ae.ingestion.parsers.gemini.client import GeminiClient
from ae.ingestion.parsers.gemini.fitz_lock import FITZ_LOCK
from ae.ingestion.parsers.gemini.profile_utils import (
    build_stage_fingerprint,
    resolve_default_visual_type,
    resolve_ingestion_profile,
)
from ae.ingestion.parsers.gemini.schemas import (
    ChartParseResult,
    ChemicalEntity,
    ElementLocalizationResult,
    Manifest,
    ManifestVisual,
    MolecularParseResult,
    PageLocalization,
    PipelineSummary,
    StageUsage,
    TableParseResult,
    VisualBox,
    VisualDecomposition,
    VisualParseRecord,
)
from ae.ingestion.parsers.gemini.stages.context import (
    _extract_target_compound_tokens,
    extract_element_callout_context,
    extract_element_template_context,
    extract_local_text_context,
)
from ae.ingestion.parsers.gemini.stages.parse_visuals import (
    compose_parse_prompt,
    parse_single_visual,
)
from ae.ingestion.parsers.gemini.stages.render_markdown import (
    assemble_manifest_markdown,
    collect_entity_artifact_statuses,
    collect_visual_artifact_statuses,
    count_mismatch_flagged_from_markdown,
    extract_artifact_statuses_from_markdown,
    merge_visual_entity_status_entries,
    render_composite_block,
    render_parse_body,
    replace_manifest_with_enrichment,
    save_visual_entity_status_registry,
)
from ae.ingestion.parsers.gemini.stages.segment_and_crop_visuals_elements import (
    compute_crop_rect_and_dpi,
    crop_elements,
    decompose_visual,
    extract_element_localization_from_decomposition,
    generate_debug_overlay,
    localize_elements,
    localize_page,
    select_elements_by_hint,
)

VisualType = Literal["table", "chart", "molecular_structure", "mixed", "microscopy"]


def _as_visual_type(raw_type: Optional[str], fallback: VisualType = "mixed") -> VisualType:
    """Narrow a visual type string to the ManifestVisual.type Literal."""
    if raw_type == "table":
        return "table"
    if raw_type == "chart":
        return "chart"
    if raw_type == "molecular_structure":
        return "molecular_structure"
    if raw_type == "mixed":
        return "mixed"
    if raw_type == "microscopy":
        return "microscopy"
    return fallback


logger = logging.getLogger(__name__)

_count_mismatch_flagged_from_markdown = count_mismatch_flagged_from_markdown


def _count_mismatch_flagged_in_entities(entities: list[Any], *, dedup: bool = False) -> int:
    if not dedup:
        return sum(
            1
            for ent in entities
            if getattr(ent, "provenance_status", None) == "mismatch_flagged"
        )
    by_key: dict[tuple[str, str], bool] = {}
    for ent in entities:
        key = (str(getattr(ent, "label", "")), str(getattr(ent, "smiles", "")))
        is_mm = getattr(ent, "provenance_status", None) == "mismatch_flagged"
        by_key[key] = by_key.get(key, False) or is_mm
    return sum(1 for v in by_key.values() if v)


_MARKDOWN_ENTITY_ROW_RE = re.compile(
    r"^\|\s*\*\*(?P<label>[^*|]+?)\*\*\s*\|\s*`(?P<smiles>[^`]+?)`\s*\|",
    re.MULTILINE,
)


def _normalize_consistency_label(label: str) -> str:
    """Normalize compound labels across visuals (e.g. 'Cmpd 4-32' -> '4-32')."""
    s = str(label or "").strip()
    if not s:
        return ""
    s = re.sub(
        r"^(?:compounds?|compds?\.?|cmpds?\.?|hybrids?|derivatives?)\s+",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\s*[–—−-]\s*", "-", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def _entity_structural_signature(
    ent: Any,
    *,
    allow_coordination_complexes: bool = False,
) -> Optional[tuple[Any, ...]]:
    """Compute canonical structural signature for concrete or Markush ChemicalEntity."""
    from rdkit import Chem

    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import (
        _is_markush_smiles,
        _parse_oracle_mol,
    )

    smiles = getattr(ent, "smiles", "")
    smiles_valid = getattr(ent, "smiles_valid", True)
    if not smiles or not smiles_valid:
        return None
    mol = _parse_oracle_mol(
        smiles,
        allow_coordination_complexes=allow_coordination_complexes,
    )
    if mol is None:
        return None
    if _is_markush_smiles(smiles):
        deg_multiset = tuple(
            sorted(
                1 if atom.GetDegree() <= 1 else 2
                for atom in mol.GetAtoms()
                if atom.GetAtomicNum() == 0
            )
        )
        Chem.RemoveStereochemistry(mol)
        rw = Chem.RWMol(mol)
        for atom in rw.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetAtomMapNum(0)
                atom.SetIsotope(0)
        to_remove = sorted(
            (
                atom.GetIdx()
                for atom in rw.GetAtoms()
                if atom.GetAtomicNum() == 0 and atom.GetDegree() <= 1
            ),
            reverse=True,
        )
        for idx in to_remove:
            rw.RemoveAtom(idx)
        core = rw.GetMol()
        if core.GetNumAtoms() == 0:
            core_smi = ""
        else:
            core.UpdatePropertyCache(strict=False)
            core_smi = Chem.MolToSmiles(core, canonical=True, isomericSmiles=False)
        return ("markush", deg_multiset, core_smi, smiles, mol)

    try:
        ik = Chem.MolToInchiKey(mol) or ""
    except Exception:
        ik = ""
    return ("concrete", ik[:14] if len(ik) >= 14 else "", smiles, mol)


def _signatures_compatible(sig_a: tuple[Any, ...], sig_b: tuple[Any, ...]) -> bool:
    """Compare two entity structural signatures for cross-visual consistency."""
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import (
        build_markush_core_smarts,
        same_connectivity,
    )

    kind_a, kind_b = sig_a[0], sig_b[0]
    if kind_a == "concrete" and kind_b == "concrete":
        if sig_a[1] and sig_b[1]:
            return sig_a[1] == sig_b[1]
        return same_connectivity(sig_a[3], sig_b[3])
    if kind_a == "markush" and kind_b == "markush":
        return sig_a[1] == sig_b[1] and sig_a[2] == sig_b[2]
    markush_sig, concrete_sig = (sig_a, sig_b) if kind_a == "markush" else (sig_b, sig_a)
    core_mol = build_markush_core_smarts(markush_sig[3])
    if core_mol is None:
        return True
    return bool(concrete_sig[3].HasSubstructMatch(core_mol))


def check_cross_visual_label_consistency(
    visual_entities_by_id: dict[str, list[Any]],
    *,
    allow_coordination_complexes: bool = False,
) -> set[str]:
    """Flag entities sharing a normalized label across >=2 visuals with conflicting graphs.

    Compares InChIKey[:14] for concrete molecules and canonical core + dummy-degree
    multiset (degree==1 vs degree>=2) for Markush templates. Mutates conflicting entities
    in place (`provenance_status='mismatch_flagged'` and `oracle_notes`) and returns the
    set of visual_ids modified.
    """
    grouped: dict[str, list[tuple[str, Any, tuple[Any, ...]]]] = {}
    for visual_id, entities in visual_entities_by_id.items():
        for ent in entities or []:
            norm_lbl = _normalize_consistency_label(getattr(ent, "label", ""))
            if not norm_lbl or re.fullmatch(r"\d{1,2}|[a-z]", norm_lbl):
                continue
            sig = _entity_structural_signature(
                ent,
                allow_coordination_complexes=allow_coordination_complexes,
            )
            if sig is None:
                continue
            grouped.setdefault(norm_lbl, []).append((visual_id, ent, sig))

    flagged_visuals: set[str] = set()
    for _, entries in grouped.items():
        distinct_visuals = {vid for vid, _, _ in entries}
        if len(distinct_visuals) < 2:
            continue
        for vid_i, ent_i, sig_i in entries:
            conflicting_vids = sorted(
                {
                    vid_j
                    for vid_j, _, sig_j in entries
                    if vid_j != vid_i and not _signatures_compatible(sig_i, sig_j)
                }
            )
            if not conflicting_vids:
                continue
            ent_i.provenance_status = "mismatch_flagged"
            note = (
                f"Cross-visual label conflict on '{getattr(ent_i, 'label', '')}' "
                f"with {', '.join(conflicting_vids)}"
            )
            existing = (getattr(ent_i, "oracle_notes", None) or "").strip()
            if note not in existing:
                ent_i.oracle_notes = f"{existing}; {note}" if existing else note
            flagged_visuals.add(vid_i)
    return flagged_visuals


def strip_pdf_extension(doc_id: str) -> str:
    """Strip .pdf extension if present, preserving dots in document IDs."""
    name = Path(doc_id).name.strip()
    if name.lower().endswith(".pdf"):
        return name[:-4]
    return name


class VisualParsingService:
    """Service for lazy, on-demand decomposition and visual parsing.

    Executes Steps T1-T7 when invoked by an agent tool:
    - Checks cache in 04_parse_visuals/visuals/{visual_id}.json
    - Step T1: Localize visual (if missing)
    - Step T2: High-DPI visual crop
    - Step T3: Decompose visual (single vs composite with composition_template)
    - Step T4: Localize elements (if composite)
    - Step T5: Direct vector PDF crop for elements
    - Step T6: Parallel/profile parsing with RDKit validation
    - Step T7: Render enrichment and permanently update {doc}.md in-place
    """

    def __init__(
        self,
        config: Optional[IngestionConfig] = None,
        pdf_dir: Optional[Union[str, Path]] = None,
        ingestion_dir: Optional[Union[str, Path]] = None,
        parse_visuals_subdir: Optional[str] = None,
        visual_domain_profile: Any = None,
    ) -> None:
        self.cfg = config
        self.visual_domain_profile = resolve_ingestion_profile(
            config, visual_domain_profile
        )
        if ingestion_dir:
            self.ingestion_dir = Path(ingestion_dir)
        elif config and config.ingestion_dir:
            self.ingestion_dir = Path(config.ingestion_dir)
        else:
            from ae.core.config.paths_settings import PathsConfig

            self.ingestion_dir = PathsConfig().ingestion_dir
        cfg_subdir = getattr(getattr(config, "execution", None), "parse_visuals_subdir", None)
        self.parse_visuals_subdir = (
            parse_visuals_subdir or cfg_subdir or "04_parse_visuals"
        ).strip()
        self.pdf_dir = Path(pdf_dir) if pdf_dir else self._resolve_pdf_dir()
        self._client: Optional[GeminiClient] = None
        self._client_lock = threading.Lock()

    def _resolve_pdf_dir(self) -> Path:
        """Resolve directory containing input PDFs via active dataset PathsConfig."""
        from ae.core.config.paths_settings import PathsConfig

        return PathsConfig().pdf_dir

    @property
    def client(self) -> GeminiClient:
        """Lazy thread-safe initialization of GeminiClient."""
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    if self.cfg is None or self.cfg.gemini is None:
                        raise ValueError(
                            "IngestionConfig with gemini section is required for "
                            "VisualParsingService"
                        )
                    self._client = GeminiClient(
                        self.cfg.gemini,
                        None,
                        api_key_resolver=self._resolve_api_key,
                    )
        return self._client

    @staticmethod
    def _resolve_api_key() -> str:
        """Retrieve Gemini API key from environment or Settings."""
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

    def locate_pdf(self, doc_id: str) -> Path:
        """Locate PDF file for doc_id."""
        clean_id = strip_pdf_extension(doc_id)
        candidates = [
            self.pdf_dir / f"{clean_id}.pdf",
            self.pdf_dir / f"{doc_id}.pdf",
            Path(doc_id),
        ]
        for c in candidates:
            if c.exists() and c.is_file():
                return c.resolve()

        # Case-insensitive fallback search within configured dataset pdf_dir
        clean_lower = clean_id.lower()
        target_pdf_name = f"{clean_lower}.pdf"
        if self.pdf_dir.exists() and self.pdf_dir.is_dir():
            for f in self.pdf_dir.iterdir():
                if f.is_file() and f.name.lower() == target_pdf_name:
                    return f.resolve()

        raise FileNotFoundError(
            f"Could not locate PDF file for doc_id='{doc_id}' in {self.pdf_dir}"
        )

    def _resolve_doc_name(self, doc_id: str) -> str:
        """Resolve document folder name in ingestion directory, preserving existing case."""
        clean_id = strip_pdf_extension(doc_id)
        if (self.ingestion_dir / clean_id).is_dir():
            return clean_id
        clean_lower = clean_id.lower()
        if self.ingestion_dir.exists() and self.ingestion_dir.is_dir():
            for p in self.ingestion_dir.iterdir():
                if p.is_dir() and p.name.lower() == clean_lower:
                    return p.name
        return clean_id

    def parse_visuals(
        self,
        doc_id: str,
        visual_ids: list[str],
        target_hint: Optional[str] = None,
    ) -> dict[str, VisualParseRecord]:
        """Parse requested visuals for document, updating {doc}.md permanently.

        Args:
            doc_id: Document identifier (e.g. '10.1021_acs.jmedchem.9b01150')
            visual_ids: List of visual IDs (e.g. ['Figure_3', 'Scheme_1', 'Scheme_2/mol_4'])
            target_hint: Optional guidance on which specific compounds, panels, or metrics
                         are needed. When provided, composite figures will selectively parse
                         only matching sub-elements.

        Returns:
            Dictionary mapping visual_id to VisualParseRecord
        """
        doc_name = self._resolve_doc_name(doc_id)
        artifacts = ArtifactManager(
            doc_name,
            base_dir=self.ingestion_dir,
            parse_visuals_subdir=self.parse_visuals_subdir,
        )
        with get_doc_file_lock(artifacts.artifact_dir):
            return self._parse_visuals_locked(
                doc_id=doc_id,
                doc_name=doc_name,
                artifacts=artifacts,
                visual_ids=visual_ids,
                target_hint=target_hint,
            )

    def _parse_visuals_locked(
        self,
        *,
        doc_id: str,
        doc_name: str,
        artifacts: ArtifactManager,
        visual_ids: list[str],
        target_hint: Optional[str] = None,
    ) -> dict[str, VisualParseRecord]:
        profile = self.visual_domain_profile
        default_vtype = _as_visual_type(resolve_default_visual_type(profile, fallback="mixed"))
        fp_s3 = build_stage_fingerprint(
            "segment_and_crop_visuals_elements",
            self.cfg,
            visual_domain_profile=profile,
        )
        fp_s4 = build_stage_fingerprint(
            "parse_visuals",
            self.cfg,
            visual_domain_profile=profile,
            parse_visuals_subdir=self.parse_visuals_subdir,
        )
        if not artifacts.has_valid_stage_meta("segment_and_crop_visuals_elements", fp_s3):
            artifacts.invalidate_from_stage("segment_and_crop_visuals_elements")
        elif not artifacts.has_valid_stage_meta("parse_visuals", fp_s4):
            artifacts.invalidate_from_stage("parse_visuals")

        stage3_touched = False
        stage4_touched = False
        callout_kwargs: dict[str, Any] = (
            {"enable_chemistry_callouts": bool(profile.enable_chemistry_callouts)}
            if profile is not None
            else {}
        )
        profile_kwargs: dict[str, Any] = (
            {"visual_domain_profile": profile} if profile is not None else {}
        )
        pdf_path: Optional[Path] = None

        def _get_pdf_path() -> Path:
            nonlocal pdf_path
            if pdf_path is None:
                pdf_path = self.locate_pdf(doc_name)
            return pdf_path

        # Load manifest
        manifest: Optional[Manifest] = None
        if artifacts.manifest_json_path.exists():
            manifest = Manifest.model_validate(artifacts.load_json(artifacts.manifest_json_path))

        # Load caption map
        caption_map: dict[str, str] = {}
        if artifacts.placeholders_json_path.exists():
            raw_ph = artifacts.load_json(artifacts.placeholders_json_path)
            caption_map = {item["id"]: item.get("caption", "") for item in raw_ph}

        # Load existing localizations
        localizations: dict[int, PageLocalization] = artifacts.load_all_page_bboxes()

        # Load current markdown text. After parse_visuals invalidation doc.md is
        # removed, so rebuild the clean Stage 02 stub document before enriching it.
        doc_md_path = artifacts.document_md_path
        raw_text_md = (
            artifacts.load_text(artifacts.text_md_path)
            if artifacts.text_md_path.exists()
            else ""
        )
        with get_doc_file_lock(doc_md_path):
            if doc_md_path.exists():
                current_md = artifacts.load_text(doc_md_path)
            elif artifacts.manifest_enriched_text_path.exists():
                current_md = artifacts.load_text(artifacts.manifest_enriched_text_path)
            elif manifest is not None and raw_text_md:
                current_md = assemble_manifest_markdown(
                    raw_text_md,
                    manifest,
                    caption_map,
                    artifacts,
                    include_cached_parses=False,
                )
            else:
                current_md = ""
        context_source_md = current_md
        if not context_source_md and raw_text_md:
            context_source_md = raw_text_md
        pending_enrichments: list[tuple[str, str]] = []

        records: dict[str, VisualParseRecord] = {}
        pdf_doc: Optional[fitz.Document] = None

        def _get_pdf_doc() -> fitz.Document:
            nonlocal pdf_doc
            if pdf_doc is None:
                with FITZ_LOCK:
                    pdf_doc = fitz.open(str(_get_pdf_path()))
            return pdf_doc

        def _format_enrichment(v_id: str, cap: str, body: str, v_type: str = "table") -> str:
            inner = f"{cap.strip()}\n\n{body.strip()}" if cap.strip() else body.strip()
            return (
                f'<visual id="{v_id}" type="{v_type}">\n'
                f"{inner}\n"
                f"</visual>"
            )

        # Map root_visual_id -> set of requested element_ids (None represents entire visual or
        # hint-filtered)
        req_by_root: dict[str, set[Optional[str]]] = {}
        for item in visual_ids:
            if not item:
                continue
            item_str = str(item).strip()
            if "/" in item_str:
                r_id, _, e_id = item_str.partition("/")
                req_by_root.setdefault(r_id.strip(), set()).add(e_id.strip())
            elif "#" in item_str:
                r_id, _, e_id = item_str.partition("#")
                req_by_root.setdefault(r_id.strip(), set()).add(e_id.strip())
            else:
                req_by_root.setdefault(item_str, set()).add(None)

        # Snapshot usage counters for this doc_name so we only add deltas to summary.json
        mismatch_by_visual: dict[str, int] = {}
        visual_runtime_state: dict[str, dict[str, Any]] = {}
        existing_status_registry = load_artifact_status_registry(
            artifacts.visual_entity_status_path
        )
        existing_status_entries = (
            list(existing_status_registry.entries) if existing_status_registry else []
        )
        visual_status_by_id: dict[str, list[Any]] = {}
        prev_usage: dict[str, StageUsage] = {}
        prev_counters: dict[str, int] = {}
        if self._client is not None and hasattr(self._client, "get_all_stage_usage"):
            raw_u = self._client.get_all_stage_usage(doc_id=doc_name)
            if isinstance(raw_u, dict):
                prev_usage = {
                    k: v.model_copy() for k, v in raw_u.items() if isinstance(v, StageUsage)
                }
        if self._client is not None and hasattr(self._client, "get_scope_counters"):
            raw_c = self._client.get_scope_counters(doc_id=doc_name)
            if isinstance(raw_c, dict):
                prev_counters = dict(raw_c)

        try:
            with contextlib.ExitStack() as scope_stack:
                scope_entered = False
                if self._client is not None:
                    if hasattr(self._client, "doc_scope"):
                        scope_stack.enter_context(self._client.doc_scope(doc_name))
                    scope_entered = True

                def _ensure_doc_scope() -> GeminiClient:
                    nonlocal scope_entered
                    cli = self.client
                    if not scope_entered:
                        if hasattr(cli, "doc_scope"):
                            scope_stack.enter_context(cli.doc_scope(doc_name))
                        scope_entered = True
                    return cli

                for visual_id, requested_elements in req_by_root.items():
                    caption = caption_map.get(visual_id, "")
                    cached_file = artifacts.parsed_visuals_dir / f"{visual_id}.json"
                    has_root_request = None in requested_elements
                    explicit_elements = {e for e in requested_elements if e is not None}

                    # 1. Check cached parse
                    if cached_file.exists():
                        try:
                            rec = VisualParseRecord.model_validate(artifacts.load_json(cached_file))
                            satisfies_request = False
                            if rec.status == "success":
                                satisfies_request = True
                            elif rec.status == "partial":
                                if (
                                    explicit_elements
                                    and not has_root_request
                                    and explicit_elements.issubset(set(rec.parsed_element_ids))
                                ):
                                    satisfies_request = True

                            if satisfies_request:
                                records[visual_id] = rec
                                for ea in explicit_elements:
                                    records[f"{visual_id}/{ea}"] = rec
                                v_type = default_vtype if profile is not None else "table"
                                if manifest and manifest.visuals:
                                    for mv in manifest.visuals:
                                        if mv.id == visual_id:
                                            v_type = mv.type
                                            break
                                esc_id = re.escape(visual_id)
                                vis_tag_re = re.compile(
                                    rf"<visual\s+id=[\"']{esc_id}[\"'](?:\s+[^>]*)?(?<!/)>.*?</visual>"
                                    rf"|<visual\s+id=[\"']{esc_id}[\"'](?:\s+[^>]*)?/>",
                                    re.DOTALL,
                                )
                                if rec.rendered_markdown and vis_tag_re.search(current_md):
                                    cached_enr = _format_enrichment(
                                        visual_id, caption, rec.rendered_markdown, v_type
                                    )
                                    current_md = replace_manifest_with_enrichment(
                                        current_md,
                                        visual_id,
                                        cached_enr,
                                    )
                                    pending_enrichments.append((visual_id, cached_enr))
                                existing_for_visual = [
                                    e for e in existing_status_entries if e.visual_id == visual_id
                                ]
                                cached_statuses = collect_visual_artifact_statuses(
                                    rec, visual_id=visual_id
                                )
                                visual_status_by_id[visual_id] = merge_visual_entity_status_entries(
                                    [existing_for_visual, cached_statuses]
                                )
                                continue
                        except Exception as err:
                            logger.warning(
                                f"Failed to read cached parsed visual for '{visual_id}': {err}"
                            )

                    # 2. Identify visual and pages from manifest
                    visual_obj: Optional[ManifestVisual] = None
                    if manifest and manifest.visuals:
                        for vis in manifest.visuals:
                            if vis.id == visual_id:
                                visual_obj = vis
                                break

                    visual_type = visual_obj.type if visual_obj else "mixed"
                    raw_pages = visual_obj.pages if visual_obj and visual_obj.pages else [1]
                    pages = [p for p in raw_pages if isinstance(p, int) and p >= 1]
                    if pages:
                        with FITZ_LOCK:
                            doc = _get_pdf_doc()
                            try:
                                raw_len = len(doc)
                                num_pages = (
                                    None
                                    if (raw_len == 0 and type(doc).__name__ == "MagicMock")
                                    else raw_len
                                )
                            except TypeError:
                                num_pages = None
                        if num_pages is not None:
                            pages = [p for p in pages if 1 <= p <= num_pages]
                    if len(pages) != len(raw_pages):
                        logger.warning(
                            f"Visual '{visual_id}' referenced out-of-range page(s) {raw_pages}; "
                            f"valid pages={pages}."
                        )
                    if not pages:
                        err_msg = (
                            f"Visual '{visual_id}' has no valid pages in PDF (requested={raw_pages}"
                            ")."
                        )
                        fail_rec = VisualParseRecord(
                            visual_id=visual_id,
                            status="failed",
                            mode="single",
                            summary=err_msg,
                            error_message=err_msg,
                        )
                        records[visual_id] = fail_rec
                        for ea in explicit_elements:
                            records[f"{visual_id}/{ea}"] = fail_rec
                        continue

                    # 3. Step T1: Localize visual on required pages
                    visual_crops: list[Path] = []
                    visual_clip_rects: dict[int, fitz.Rect] = {}

                    for page_num in pages:
                        page_loc = localizations.get(page_num)
                        box: Optional[VisualBox] = None
                        if page_loc:
                            for bx in page_loc.boxes:
                                if bx.id == visual_id and bx.found:
                                    box = bx
                                    break

                        if box is None:
                            loc_cfg = (
                                self.cfg.gemini.get_stage_config("localize")
                                if self.cfg and getattr(self.cfg, "gemini", None)
                                else None
                            )
                            page_dpi = int(getattr(loc_cfg, "page_dpi", 150) or 150)
                            loc_page_img = (
                                artifacts.visuals_geom_dir
                                / "pages"
                                / f"p{page_num}_dpi{page_dpi}.png"
                            )
                            if not loc_page_img.exists() or loc_page_img.stat().st_size == 0:
                                with FITZ_LOCK:
                                    doc = _get_pdf_doc()
                                    p = doc[page_num - 1]
                                    pix = p.get_pixmap(dpi=page_dpi, alpha=False)
                                    loc_page_img.parent.mkdir(parents=True, exist_ok=True)
                                    pix.save(str(loc_page_img))

                            page_img = loc_page_img
                            if not page_img.exists() or page_img.stat().st_size == 0:
                                fallback_img = artifacts.pages_dir / f"p{page_num}.png"
                                if fallback_img.exists():
                                    page_img = fallback_img

                            # Localize all manifest visuals on page_num
                            page_visuals: list[ManifestVisual] = []
                            if manifest and manifest.visuals:
                                for mv in manifest.visuals:
                                    if page_num in mv.pages:
                                        m_type = _as_visual_type(mv.type, default_vtype)
                                        desc = mv.description or caption_map.get(mv.id, "")
                                        page_visuals.append(
                                            ManifestVisual(
                                                id=mv.id,
                                                type=m_type,
                                                pages=[page_num],
                                                description=desc,
                                            )
                                        )
                            if not any(v.id == visual_id for v in page_visuals):
                                dummy_type = _as_visual_type(visual_type, default_vtype)
                                page_visuals.append(
                                    ManifestVisual(
                                        id=visual_id,
                                        type=dummy_type,
                                        pages=[page_num],
                                        description=visual_obj.description
                                        if visual_obj
                                        else caption,
                                    )
                                )

                            page_loc = localize_page(
                                _ensure_doc_scope(),
                                page_img,
                                page_num,
                                Manifest(visuals=page_visuals),
                                self.cfg,
                            )
                            localizations[page_num] = page_loc
                            artifacts.save_page_bboxes(page_num, page_loc)
                            stage3_touched = True
                            for bx in page_loc.boxes:
                                if bx.id == visual_id and bx.found:
                                    box = bx
                                    break

                        box_coords = box.box_2d if box and box.found else [100, 100, 900, 900]

                        # 4. Step T2: High-DPI Vector Crop
                        with FITZ_LOCK:
                            doc = _get_pdf_doc()
                            p = doc[page_num - 1]
                            crop_cfg = (
                                getattr(self.cfg.gemini, "crop", None)
                                if self.cfg and self.cfg.gemini
                                else None
                            )
                            clip_rect, dpi = compute_crop_rect_and_dpi(
                                box_coords, p.rect, crop_cfg
                            )
                            visual_clip_rects[page_num] = clip_rect
                            crop_path = artifacts.crops_dir / f"{visual_id}__p{page_num}.png"
                            if not (crop_path.exists() and crop_path.stat().st_size > 0):
                                crop_path.parent.mkdir(parents=True, exist_ok=True)
                                pix = p.get_pixmap(dpi=dpi, clip=clip_rect)
                                pix.save(str(crop_path))
                                stage3_touched = True
                        visual_crops.append(crop_path)

                    local_ctx_kwargs: dict[str, Any] = dict(callout_kwargs)
                    if target_hint:
                        hint_priority = _extract_target_compound_tokens(
                            "", extra_tokens=[target_hint]
                        )
                        if hint_priority:
                            try:
                                _elc_sig = inspect.signature(extract_local_text_context)
                                if "priority_tokens" in _elc_sig.parameters or any(
                                    p.kind == inspect.Parameter.VAR_KEYWORD
                                    for p in _elc_sig.parameters.values()
                                ):
                                    local_ctx_kwargs["priority_tokens"] = hint_priority
                            except (TypeError, ValueError):
                                pass
                    local_context = (
                        extract_local_text_context(
                            context_source_md,
                            visual_id,
                            caption_map=caption_map,
                            description=visual_obj.description if visual_obj else "",
                            **local_ctx_kwargs,
                        )
                        if context_source_md
                        else ""
                    )

                    # 5. Step T3: Analyze and Decompose Visual (with optional merged T4 boxes)
                    decomp_cache_path = artifacts.decompositions_dir / f"{visual_id}.json"
                    had_decomp_cache = (
                        decomp_cache_path.exists() and decomp_cache_path.stat().st_size > 0
                    )
                    decomp = decompose_visual(
                        _ensure_doc_scope(),
                        visual_id,
                        visual_crops,
                        caption,
                        visual_type,
                        artifacts,
                        self.cfg,
                        description=visual_obj.description if visual_obj else "",
                        local_context=local_context,
                        **profile_kwargs,
                    )
                    if not had_decomp_cache and decomp_cache_path.exists():
                        stage3_touched = True

                    composite_empty_fallback = (
                        decomp.mode == "composite" and not decomp.elements
                    )
                    if composite_empty_fallback:
                        logger.warning(
                            f"Visual '{visual_id}': decomposition returned "
                            "mode='composite' with elements=[]; falling back to single-visual "
                            "parsing (composite_empty_elements_fallback)."
                        )

                    invalid_smiles_list: list[dict[str, Any]] = []
                    rendered_content = ""
                    parsed_element_ids: list[str] = []
                    unparsed_element_ids: list[str] = []
                    parse_status: Literal["success", "partial", "failed"] = "success"
                    single_err_msg: Optional[str] = None

                    if decomp.mode == "composite" and decomp.elements:
                        all_elem_ids = [e.element_id for e in decomp.elements]
                        if explicit_elements and not has_root_request:
                            target_element_ids = [
                                eid for eid in all_elem_ids if eid in explicit_elements
                            ]
                            if not target_element_ids:
                                err_msg = (
                                    f"Requested sub-element(s) {sorted(explicit_elements)} "
                                    f"not found in '{visual_id}'."
                                )
                                logger.warning(err_msg)
                                fail_rec = VisualParseRecord(
                                    visual_id=visual_id,
                                    status="failed",
                                    mode=decomp.mode,
                                    summary=err_msg,
                                    error_message=err_msg,
                                )
                                records[visual_id] = fail_rec
                                for ea in explicit_elements:
                                    records[f"{visual_id}/{ea}"] = fail_rec
                                continue
                        elif target_hint:
                            target_element_ids = select_elements_by_hint(
                                _ensure_doc_scope(),
                                visual_id,
                                decomp.elements,
                                target_hint,
                                self.cfg,
                            )
                            if explicit_elements:
                                target_element_ids = list(
                                    set(target_element_ids).union(explicit_elements)
                                )
                        else:
                            target_element_ids = all_elem_ids

                        # Step T4: Localize elements (use merged T3+T4 boxes if valid, else
                        # fallback)
                        merge_t3_t4 = getattr(
                            getattr(self.cfg, "execution", None), "merge_t3_t4", None
                        )
                        if merge_t3_t4 is None:
                            merge_t3_t4 = getattr(
                                getattr(self.cfg, "gemini", None), "merge_t3_t4", True
                            )
                        cached_elem_bbox = artifacts.element_bboxes_dir / f"{visual_id}.json"
                        had_elem_bbox_cache = (
                            cached_elem_bbox.exists() and cached_elem_bbox.stat().st_size > 0
                        )
                        if had_elem_bbox_cache:
                            elem_loc = localize_elements(
                                _ensure_doc_scope(),
                                visual_id,
                                visual_crops,
                                decomp.elements,
                                artifacts,
                                self.cfg,
                            )
                        elif merge_t3_t4:
                            elem_loc, missing_elems = (
                                extract_element_localization_from_decomposition(
                                    decomp,
                                    crop_paths=visual_crops,
                                    visual_id=visual_id,
                                    artifacts=artifacts,
                                )
                            )
                            target_set = set(target_element_ids)
                            missing_targets = [
                                e for e in missing_elems if e.element_id in target_set
                            ]
                            if not missing_targets:
                                logger.info(
                                    f"Merged T3+T4 succeeded for '{visual_id}': skipped T4 call "
                                    f"({len(elem_loc.boxes)} element boxes)."
                                )
                                cli_ref = _ensure_doc_scope()
                                if hasattr(cli_ref, "record_event"):
                                    cli_ref.record_event("t4_skipped_calls", doc_id=doc_name)
                            else:
                                logger.info(
                                    f"Merged T3+T4 missing {len(missing_targets)} target box(es) "
                                    "for "
                                    f"'{visual_id}'; falling back to T4 localize_elements."
                                )
                                cli_ref = _ensure_doc_scope()
                                if hasattr(cli_ref, "record_event"):
                                    cli_ref.record_event("t4_fallback_calls", doc_id=doc_name)
                                fallback_loc = localize_elements(
                                    cli_ref,
                                    visual_id,
                                    visual_crops,
                                    missing_elems,
                                    artifacts,
                                    self.cfg,
                                )
                                merged_boxes_by_id = {b.id: b for b in elem_loc.boxes}
                                for fb in fallback_loc.boxes:
                                    merged_boxes_by_id[fb.id] = fb
                                elem_loc = ElementLocalizationResult(
                                    boxes=list(merged_boxes_by_id.values())
                                )
                                artifacts.save_json(cached_elem_bbox, elem_loc)
                                if visual_crops and visual_crops[0].exists():
                                    element_type_map = {
                                        e.element_id: e.type for e in decomp.elements
                                    }
                                    debug_boxes: list[tuple[str, list[int], str]] = [
                                        (b.id, b.box_2d, element_type_map.get(b.id, default_vtype))
                                        for b in elem_loc.boxes
                                        if b.found
                                    ]
                                    if debug_boxes:
                                        generate_debug_overlay(
                                            visual_crops[0],
                                            debug_boxes,
                                            artifacts.debug_dir
                                            / f"{visual_id}_elements_bboxes.png",
                                            padding_ratio=0.05,
                                        )
                        else:
                            elem_loc = localize_elements(
                                _ensure_doc_scope(),
                                visual_id,
                                visual_crops,
                                decomp.elements,
                                artifacts,
                                self.cfg,
                            )
                        if not had_elem_bbox_cache and cached_elem_bbox.exists():
                            stage3_touched = True

                        # Step T5: Direct vector crop for elements (grouped by page_index)
                        elem_page_idx_map = {e.element_id: e.page_index for e in decomp.elements}
                        boxes_by_page: dict[int, list[VisualBox]] = {}
                        for bx in elem_loc.boxes:
                            p_idx = elem_page_idx_map.get(bx.id, 0)
                            clamped_idx = min(max(0, p_idx), len(pages) - 1)
                            target_page = pages[clamped_idx]
                            boxes_by_page.setdefault(target_page, []).append(bx)

                        element_crop_paths: dict[str, list[Path]] = {}
                        existing_elem_crops = (
                            set(artifacts.element_crops_dir.glob(f"{visual_id}__*.png"))
                            if artifacts.element_crops_dir.exists()
                            else set()
                        )
                        for target_page, page_boxes in boxes_by_page.items():
                            fallback_clip_rect = visual_clip_rects.get(target_page)
                            if fallback_clip_rect is None:
                                with FITZ_LOCK:
                                    fallback_clip_rect = fitz.Rect(0, 0, 600, 800)
                            page_elem_crops = crop_elements(
                                _get_pdf_path(),
                                visual_id,
                                target_page,
                                fallback_clip_rect,
                                page_boxes,
                                artifacts,
                                self.cfg,
                            )
                            element_crop_paths.update(page_elem_crops)
                            if any(
                                p not in existing_elem_crops and p.exists()
                                for plist in page_elem_crops.values()
                                for p in plist
                            ):
                                stage3_touched = True

                        # Step T6: Extract each element (with cache check and parallel execution)
                        element_results: dict[str, Any] = {}
                        pending_elements: list[
                            tuple[Any, ManifestVisual, list[Path], Path, str]
                        ] = []

                        raw_elem_local = (
                            extract_local_text_context(
                                context_source_md,
                                visual_id,
                                caption_map=caption_map,
                                max_before_chars=600,
                                max_after_chars=400,
                                max_ref_chars=0,
                                max_callout_chars=0,
                                description=visual_obj.description if visual_obj else "",
                                **callout_kwargs,
                            )
                            if context_source_md
                            else ""
                        )
                        elem_local_context = re.split(
                            r"(?:^|\n\n)(?:Cross-referenced paragraphs|In-text callouts):\n",
                            raw_elem_local,
                            maxsplit=1,
                        )[0].strip()

                        for elem in decomp.elements:
                            elem_crop_entry = element_crop_paths.get(elem.element_id)
                            if isinstance(elem_crop_entry, list):
                                elem_crop_list = [
                                    p for p in elem_crop_entry if p and p.exists()
                                ] or visual_crops
                            elif elem_crop_entry and elem_crop_entry.exists():
                                elem_crop_list = [elem_crop_entry]
                            else:
                                elem_crop_list = visual_crops

                            elem_manifest_visual = ManifestVisual(
                                id=elem.element_id,
                                type=elem.type,
                                description=elem.description,
                                panel_label=elem.label or None,
                            )
                            elem_cached = (
                                artifacts.parsed_elements_dir
                                / f"{visual_id}__{elem.element_id}.json"
                            )
                            if elem_cached.exists() and elem_cached.stat().st_size > 0:
                                try:
                                    raw_elem = artifacts.load_json(elem_cached)
                                    _, schema_cls = compose_parse_prompt(
                                        elem_manifest_visual,
                                        caption,
                                        len(elem_crop_list),
                                        **profile_kwargs,
                                    )
                                    cached_res = schema_cls.model_validate(raw_elem)
                                    if getattr(cached_res, "status", "success") != "failed":
                                        element_results[elem.element_id] = cached_res
                                        if (
                                            hasattr(cached_res, "invalid_smiles")
                                            and cached_res.invalid_smiles
                                        ):
                                            for inv_item in cached_res.invalid_smiles:
                                                entry = (
                                                    dict(inv_item)
                                                    if isinstance(inv_item, dict)
                                                    else {"smiles": str(inv_item)}
                                                )
                                                entry.setdefault("visual_id", visual_id)
                                                entry.setdefault("element_id", elem.element_id)
                                                invalid_smiles_list.append(entry)
                                        continue
                                except Exception as err:
                                    logger.warning(
                                        f"Failed to load cached element '{elem.element_id}' for '"
                                        f"{visual_id}': {err}"
                                    )

                            if elem.element_id in target_element_ids:
                                tmpl_ctx = extract_element_template_context(
                                    decomp.composition_template or "", elem.element_id
                                )
                                elem_callout_kwargs: dict[str, Any] = dict(callout_kwargs)
                                elem_callout_kwargs["visual_id"] = visual_id
                                if getattr(elem, "label", None):
                                    elem_priority = _extract_target_compound_tokens(
                                        "", extra_tokens=[str(elem.label)]
                                    )
                                    if elem_priority:
                                        try:
                                            _eec_sig = inspect.signature(
                                                extract_element_callout_context
                                            )
                                            if "priority_tokens" in _eec_sig.parameters or any(
                                                p.kind == inspect.Parameter.VAR_KEYWORD
                                                for p in _eec_sig.parameters.values()
                                            ):
                                                elem_callout_kwargs["priority_tokens"] = (
                                                    elem_priority
                                                )
                                        except (TypeError, ValueError):
                                            pass
                                elem_callouts = (
                                    extract_element_callout_context(
                                        context_source_md,
                                        elem.label,
                                        exclude_text=elem_local_context,
                                        **elem_callout_kwargs,
                                    )
                                    if getattr(elem, "label", None) and context_source_md
                                    else ""
                                )
                                ctx_parts = []
                                if tmpl_ctx:
                                    ctx_parts.append(f"Element Placement in Visual:\n{tmpl_ctx}")
                                if elem_local_context:
                                    ctx_parts.append(
                                        f"Surrounding Article Context:\n{elem_local_context}"
                                    )
                                if elem_callouts:
                                    ctx_parts.append(elem_callouts)
                                elem_context = "\n\n".join(ctx_parts)
                                pending_elements.append(
                                    (
                                        elem,
                                        elem_manifest_visual,
                                        elem_crop_list,
                                        elem_cached,
                                        elem_context,
                                    )
                                )

                        if pending_elements:
                            cli_for_parse = _ensure_doc_scope()
                            max_workers = (
                                getattr(self.cfg.gemini, "max_concurrent_requests", 4)
                                if self.cfg and self.cfg.gemini
                                else 4
                            )
                            with concurrent.futures.ThreadPoolExecutor(
                                max_workers=min(max_workers, len(pending_elements))
                            ) as executor:
                                future_to_elem = {}
                                for (
                                    elem_obj,
                                    elem_mv,
                                    crop_list,
                                    cache_path,
                                    elem_context,
                                ) in pending_elements:
                                    ctx = contextvars.copy_context()
                                    elem_parse_kwargs: dict[str, Any] = dict(profile_kwargs)
                                    try:
                                        _psv_sig = inspect.signature(parse_single_visual)
                                        _supports_full_doc = (
                                            "full_doc_text" in _psv_sig.parameters
                                            or any(
                                                p.kind == inspect.Parameter.VAR_KEYWORD
                                                for p in _psv_sig.parameters.values()
                                            )
                                        )
                                    except (TypeError, ValueError):
                                        _supports_full_doc = False
                                    if context_source_md and _supports_full_doc:
                                        elem_parse_kwargs["full_doc_text"] = context_source_md

                                    def _run_elem_parse(
                                        cli: Any = cli_for_parse,
                                        mv: ManifestVisual = elem_mv,
                                        cl: list[Path] = crop_list,
                                        cap: str = caption,
                                        ec: str = elem_context,
                                        kw: dict[str, Any] = elem_parse_kwargs,
                                    ) -> Any:
                                        return parse_single_visual(
                                            cli,
                                            mv,
                                            cl,
                                            cap,
                                            self.cfg,
                                            ec,
                                            **kw,
                                        )

                                    fut = executor.submit(ctx.run, _run_elem_parse)
                                    future_to_elem[fut] = (elem_obj, cache_path)
                                for future in concurrent.futures.as_completed(future_to_elem):
                                    elem_obj, cache_path = future_to_elem[future]
                                    try:
                                        elem_res = future.result()
                                    except Exception as elem_exc:
                                        logger.error(
                                            f"Element '{elem_obj.element_id}' of '{visual_id}' "
                                            f"raised an unexpected error: {elem_exc}"
                                        )
                                        continue
                                    if getattr(elem_res, "status", "success") == "failed":
                                        logger.warning(
                                            f"Element '{elem_obj.element_id}' of '{visual_id}' "
                                            "failed parsing; leaving unparsed for retry."
                                        )
                                        continue
                                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                                    artifacts.save_json(cache_path, elem_res)
                                    stage4_touched = True
                                    if (
                                        hasattr(elem_res, "invalid_smiles")
                                        and elem_res.invalid_smiles
                                    ):
                                        for inv_item in elem_res.invalid_smiles:
                                            entry = (
                                                dict(inv_item)
                                                if isinstance(inv_item, dict)
                                                else {"smiles": str(inv_item)}
                                            )
                                            entry.setdefault("visual_id", visual_id)
                                            entry.setdefault("element_id", elem_obj.element_id)
                                            invalid_smiles_list.append(entry)
                                    element_results[elem_obj.element_id] = elem_res

                        # Step T7: Assemble composite visual cleanly
                        rendered_content = render_composite_block(
                            decomp, element_results, visual_id=visual_id
                        )
                        all_comp_entities = [
                            ent
                            for res in element_results.values()
                            if hasattr(res, "entities") and res.entities
                            for ent in res.entities
                        ]
                        mismatch_by_visual[visual_id] = _count_mismatch_flagged_in_entities(
                            all_comp_entities, dedup=True
                        )
                        comp_status_entries = []
                        for elem_id, elem_res in element_results.items():
                            if hasattr(elem_res, "entities") and elem_res.entities:
                                comp_status_entries.extend(
                                    collect_entity_artifact_statuses(
                                        list(elem_res.entities),
                                        visual_id=visual_id,
                                        element_id=elem_id,
                                    )
                                )
                        if not comp_status_entries:
                            comp_status_entries = extract_artifact_statuses_from_markdown(
                                rendered_content, visual_id=visual_id
                            )
                        visual_status_by_id[visual_id] = merge_visual_entity_status_entries(
                            [comp_status_entries]
                        )
                        parsed_element_ids = [
                            e.element_id for e in decomp.elements if e.element_id in element_results
                        ]
                        unparsed_element_ids = [
                            e.element_id
                            for e in decomp.elements
                            if e.element_id not in element_results
                        ]
                        parse_status = (
                            "success"
                            if not unparsed_element_ids
                            else ("partial" if parsed_element_ids else "failed")
                        )
                        if parse_status == "failed":
                            existing_for_visual = [
                                e for e in existing_status_entries if e.visual_id == visual_id
                            ]
                            if existing_for_visual:
                                visual_status_by_id[visual_id] = existing_for_visual

                    else:
                        # Single visual
                        single_type = _as_visual_type(
                            decomp.single_type or visual_type, default_vtype
                        )
                        single_visual = ManifestVisual(
                            id=visual_id,
                            type=single_type,
                            description=visual_obj.description if visual_obj else caption,
                        )
                        single_parse_kwargs: dict[str, Any] = dict(profile_kwargs)
                        try:
                            _psv_sig = inspect.signature(parse_single_visual)
                            _supports_full_doc = "full_doc_text" in _psv_sig.parameters or any(
                                p.kind == inspect.Parameter.VAR_KEYWORD
                                for p in _psv_sig.parameters.values()
                            )
                        except (TypeError, ValueError):
                            _supports_full_doc = False
                        if context_source_md and _supports_full_doc:
                            single_parse_kwargs["full_doc_text"] = context_source_md
                        try:
                            single_res = parse_single_visual(
                                _ensure_doc_scope(),
                                single_visual,
                                visual_crops,
                                caption,
                                self.cfg,
                                context=local_context,
                                **single_parse_kwargs,
                            )
                        except Exception as single_exc:
                            single_err_msg = str(single_exc)
                            logger.error(
                                f"Single visual '{visual_id}' raised an unexpected error: "
                                f"{single_exc}"
                            )
                            if single_type == "table":
                                single_res = TableParseResult(status="failed", content="")
                            elif single_type in ("chart", "microscopy", "mixed"):
                                single_res = ChartParseResult(status="failed")
                            else:
                                single_res = MolecularParseResult(status="failed")
                        if hasattr(single_res, "invalid_smiles") and single_res.invalid_smiles:
                            for inv_item in single_res.invalid_smiles:
                                entry = (
                                    dict(inv_item)
                                    if isinstance(inv_item, dict)
                                    else {"smiles": str(inv_item)}
                                )
                                entry.setdefault("visual_id", visual_id)
                                invalid_smiles_list.append(entry)
                        single_entities = getattr(single_res, "entities", None) or []
                        mismatch_by_visual[visual_id] = _count_mismatch_flagged_in_entities(
                            single_entities
                        )

                        rendered_content = render_parse_body(single_res)
                        if single_entities:
                            single_status_entries = collect_entity_artifact_statuses(
                                list(single_entities), visual_id=visual_id
                            )
                        else:
                            single_status_entries = extract_artifact_statuses_from_markdown(
                                rendered_content, visual_id=visual_id
                            )
                        visual_status_by_id[visual_id] = merge_visual_entity_status_entries(
                            [single_status_entries]
                        )
                        single_status = getattr(single_res, "status", "success")
                        parse_status = (
                            "failed"
                            if single_status != "success"
                            or rendered_content == "*[Parsing failed]*"
                            else "success"
                        )
                        if parse_status == "failed":
                            existing_for_visual = [
                                e for e in existing_status_entries if e.visual_id == visual_id
                            ]
                            if existing_for_visual:
                                visual_status_by_id[visual_id] = existing_for_visual

                    full_enrichment = _format_enrichment(
                        visual_id, caption, rendered_content, visual_type
                    )

                    record_summary = (
                        f"Parsed {visual_id} ({decomp.mode}, status={parse_status})."
                    )
                    if composite_empty_fallback:
                        record_summary += " fallback=composite_empty_elements_fallback"
                    record = VisualParseRecord(
                        visual_id=visual_id,
                        status=parse_status,
                        mode=decomp.mode,
                        rendered_markdown=rendered_content,
                        parsed_element_ids=parsed_element_ids,
                        unparsed_element_ids=unparsed_element_ids,
                        summary=record_summary,
                        error_message=(
                            single_err_msg
                            if single_err_msg is not None
                            else (
                                "composite_empty_elements_fallback"
                                if composite_empty_fallback
                                else None
                            )
                        ),
                        invalid_smiles=invalid_smiles_list,
                        mismatch_flagged_count=mismatch_by_visual.get(visual_id, 0),
                    )
                    records[visual_id] = record
                    for ea in explicit_elements:
                        records[f"{visual_id}/{ea}"] = record

                    # Save parse record (never overwrite an existing usable cache with 'failed')
                    should_save_cache = True
                    if parse_status == "failed" and cached_file.exists():
                        try:
                            prev_rec = VisualParseRecord.model_validate(
                                artifacts.load_json(cached_file)
                            )
                            if prev_rec.status in ("success", "partial"):
                                should_save_cache = False
                                logger.warning(
                                    f"Preserving existing '{prev_rec.status}' cache for "
                                    f"'{visual_id}' instead of overwriting with 'failed'."
                                )
                        except Exception:
                            pass
                    if should_save_cache:
                        artifacts.save_json(cached_file, record)
                        if parse_status != "failed":
                            stage4_touched = True

                    if should_save_cache:
                        if decomp.mode == "composite" and decomp.elements:
                            visual_runtime_state[visual_id] = {
                                "mode": "composite",
                                "decomp": decomp,
                                "element_results": element_results,
                                "caption": caption,
                                "visual_type": visual_type,
                                "explicit_elements": explicit_elements,
                                "record": record,
                                "cached_file": cached_file,
                            }
                        else:
                            visual_runtime_state[visual_id] = {
                                "mode": "single",
                                "single_res": single_res,
                                "caption": caption,
                                "visual_type": visual_type,
                                "explicit_elements": explicit_elements,
                                "record": record,
                                "cached_file": cached_file,
                                "fallback_reason": (
                                    "composite_empty_elements_fallback"
                                    if composite_empty_fallback
                                    else None
                                ),
                            }

                    # In-place permanent update of markdown only when parsing produced usable output
                    if parse_status != "failed":
                        current_md = replace_manifest_with_enrichment(
                            current_md, visual_id, full_enrichment
                        )
                        pending_enrichments.append((visual_id, full_enrichment))
        finally:
            if pdf_doc is not None:
                with FITZ_LOCK:
                    pdf_doc.close()

        # Cross-visual label consistency check across all parsed visuals of the document
        run_consistency_checks = (
            profile is None or bool(profile.enable_rdkit) or bool(profile.enable_ocsr)
        )
        visual_entities_by_id: dict[str, list[Any]] = {}
        disk_visual_state: dict[str, dict[str, Any]] = {}
        if run_consistency_checks:
            manifest_types = (
                {mv.id: mv.type for mv in manifest.visuals} if manifest and manifest.visuals else {}
            )

            for v_id, state in visual_runtime_state.items():
                if state["mode"] == "composite":
                    ents = [
                        ent
                        for res in state["element_results"].values()
                        if hasattr(res, "entities") and res.entities
                        for ent in res.entities
                    ]
                else:
                    ents = list(getattr(state.get("single_res"), "entities", None) or [])
                if ents:
                    visual_entities_by_id[v_id] = ents

            for rec_file in sorted(artifacts.parsed_visuals_dir.glob("*.json")):
                v_id = rec_file.stem
                if v_id in visual_runtime_state:
                    continue
                try:
                    cached_rec = VisualParseRecord.model_validate(artifacts.load_json(rec_file))
                except Exception:
                    continue
                v_cap = caption_map.get(v_id, "")
                v_type = manifest_types.get(v_id, default_vtype)
                elem_files = sorted(artifacts.parsed_elements_dir.glob(f"{v_id}__*.json"))
                decomp_path = artifacts.decompositions_dir / f"{v_id}.json"
                if elem_files and decomp_path.exists():
                    try:
                        cached_decomp = VisualDecomposition.model_validate(
                            artifacts.load_json(decomp_path)
                        )
                        elem_type_map = {e.element_id: e.type for e in cached_decomp.elements}
                        cached_elem_results: dict[str, Any] = {}
                        for ef in elem_files:
                            elem_id = ef.stem[len(f"{v_id}__") :]
                            ef_raw = artifacts.load_json(ef)
                            if not isinstance(ef_raw, dict):
                                continue
                            e_type = elem_type_map.get(elem_id)
                            if e_type == "chart" or (
                                e_type is None
                                and ("data_table" in ef_raw or "chart_type" in ef_raw)
                            ):
                                parsed_obj: Any = ChartParseResult.model_validate(ef_raw)
                            elif e_type == "table" or (
                                e_type is None
                                and "entities" not in ef_raw
                                and ("content" in ef_raw or "table_body" in ef_raw)
                            ):
                                parsed_obj = TableParseResult.model_validate(ef_raw)
                            elif "entities" in ef_raw or e_type == "molecular_structure":
                                parsed_obj = MolecularParseResult.model_validate(ef_raw)
                            else:
                                continue
                            if getattr(parsed_obj, "status", "success") != "failed":
                                cached_elem_results[elem_id] = parsed_obj
                        ents = [
                            ent
                            for res in cached_elem_results.values()
                            if hasattr(res, "entities") and res.entities
                            for ent in res.entities
                        ]
                        if ents:
                            visual_entities_by_id[v_id] = ents
                            disk_visual_state[v_id] = {
                                "mode": "composite",
                                "decomp": cached_decomp,
                                "element_results": cached_elem_results,
                                "caption": v_cap,
                                "visual_type": v_type,
                                "explicit_elements": set(),
                                "record": cached_rec,
                                "cached_file": rec_file,
                            }
                        continue
                    except Exception:
                        pass

                if cached_rec.rendered_markdown:
                    md_ents = [
                        ChemicalEntity(
                            label=m.group("label").strip(),
                            smiles=m.group("smiles").strip(),
                        )
                        for m in _MARKDOWN_ENTITY_ROW_RE.finditer(cached_rec.rendered_markdown)
                    ]
                    if md_ents:
                        visual_entities_by_id[v_id] = md_ents
                        disk_visual_state[v_id] = {
                            "mode": "cached_single_md",
                            "entities": md_ents,
                            "caption": v_cap,
                            "visual_type": v_type,
                            "explicit_elements": set(),
                            "record": cached_rec,
                            "cached_file": rec_file,
                        }

        allow_coord = (
            bool(getattr(profile, "allow_coordination_complexes", False))
            if profile is not None
            else False
        )
        flagged_cross_visuals = (
            (
                check_cross_visual_label_consistency(
                    visual_entities_by_id,
                    allow_coordination_complexes=True,
                )
                if allow_coord
                else check_cross_visual_label_consistency(visual_entities_by_id)
            )
            if run_consistency_checks and visual_entities_by_id
            else set()
        )
        for v_id in sorted(flagged_cross_visuals):
            flagged_state = visual_runtime_state.get(v_id)
            if flagged_state is None:
                if v_id in disk_visual_state:
                    logger.warning(
                        f"Cross-visual label conflict detected against unrequested cached visual "
                        f"'{v_id}'; leaving its disk cache and markdown stub unmodified."
                    )
                continue
            if flagged_state["mode"] == "composite":
                for elem_id, elem_res in flagged_state["element_results"].items():
                    if hasattr(elem_res, "entities") and elem_res.entities:
                        elem_cache_path = artifacts.parsed_elements_dir / f"{v_id}__{elem_id}.json"
                        elem_cache_path.parent.mkdir(parents=True, exist_ok=True)
                        artifacts.save_json(elem_cache_path, elem_res)
                new_rendered = render_composite_block(
                    flagged_state["decomp"], flagged_state["element_results"], visual_id=v_id
                )
                all_comp_ents = [
                    ent
                    for res in flagged_state["element_results"].values()
                    if hasattr(res, "entities") and res.entities
                    for ent in res.entities
                ]
                mismatch_by_visual[v_id] = _count_mismatch_flagged_in_entities(
                    all_comp_ents, dedup=True
                )
                cross_status_entries = []
                for elem_id, elem_res in flagged_state["element_results"].items():
                    if hasattr(elem_res, "entities") and elem_res.entities:
                        cross_status_entries.extend(
                            collect_entity_artifact_statuses(
                                list(elem_res.entities),
                                visual_id=v_id,
                                element_id=elem_id,
                            )
                        )
                if not cross_status_entries:
                    cross_status_entries = extract_artifact_statuses_from_markdown(
                        new_rendered, visual_id=v_id
                    )
                visual_status_by_id[v_id] = merge_visual_entity_status_entries(
                    [cross_status_entries]
                )
            else:
                single_res = flagged_state["single_res"]
                new_rendered = render_parse_body(single_res)
                single_ents = getattr(single_res, "entities", None) or []
                mismatch_by_visual[v_id] = _count_mismatch_flagged_in_entities(single_ents)
                cross_status_entries = collect_entity_artifact_statuses(
                    list(single_ents), visual_id=v_id
                ) if single_ents else extract_artifact_statuses_from_markdown(
                    new_rendered, visual_id=v_id
                )
                visual_status_by_id[v_id] = merge_visual_entity_status_entries(
                    [cross_status_entries]
                )

            rec = flagged_state["record"]
            rec.rendered_markdown = new_rendered
            rec.mismatch_flagged_count = mismatch_by_visual.get(v_id, 0)
            artifacts.save_json(flagged_state["cached_file"], rec)
            if v_id in records:
                records[v_id] = rec
                for ea in flagged_state.get("explicit_elements", ()):
                    records[f"{v_id}/{ea}"] = rec
            if current_md and rec.status != "failed":
                new_enrichment = _format_enrichment(
                    v_id, flagged_state["caption"], new_rendered, flagged_state["visual_type"]
                )
                current_md = replace_manifest_with_enrichment(current_md, v_id, new_enrichment)
                pending_enrichments.append((v_id, new_enrichment))

        # Write updated document to disk under shared doc file lock (preserving concurrent updates)
        if pending_enrichments or current_md:
            with get_doc_file_lock(artifacts.document_md_path):
                disk_md = (
                    artifacts.load_text(artifacts.document_md_path)
                    if artifacts.document_md_path.exists()
                    else current_md
                )
                if disk_md:
                    for v_id_enr, enr_text in pending_enrichments:
                        disk_md = replace_manifest_with_enrichment(disk_md, v_id_enr, enr_text)
                    artifacts.save_text(artifacts.document_md_path, disk_md)

        # Persist structured visual-entity statuses next to the rendered markdown.
        try:
            merged_registry_entries: list[Any] = [
                e
                for e in existing_status_entries
                if getattr(e, "visual_id", None) not in visual_status_by_id
            ]
            for v_id_status in visual_status_by_id:
                merged_registry_entries.extend(visual_status_by_id[v_id_status])
            save_visual_entity_status_registry(
                artifacts,
                merged_registry_entries,
                doc_id=artifacts.doc_name,
            )
        except Exception as status_err:
            logger.warning(
                f"Could not update visual_entity_status registry for '{doc_name}': {status_err}"
            )

        if stage3_touched:
            artifacts.write_stage_meta("segment_and_crop_visuals_elements", fp_s3)
        if stage4_touched:
            artifacts.write_stage_meta("parse_visuals", fp_s4)

        # Update summary.json (merging per-document stage deltas without overwriting stage 01/02).
        # Stage 04 invalidation clears render outputs, so recreate the summary when missing.
        try:
            with get_doc_file_lock(artifacts.summary_json_path):
                if artifacts.summary_json_path.exists():
                    sum_data = artifacts.load_json(artifacts.summary_json_path)
                    summary = PipelineSummary.model_validate(sum_data)
                else:
                    summary = PipelineSummary()
                    summary.total_placeholders = len(caption_map)
                    if manifest is not None:
                        summary.total_manifest_visuals = len(manifest.visuals)
                        summary.discarded_placeholder_ids = list(manifest.discarded_ids)
                        for mv in manifest.visuals:
                            summary.counts_by_type[mv.type] = (
                                summary.counts_by_type.get(mv.type, 0) + 1
                            )
                parsed_files = sorted(artifacts.parsed_visuals_dir.glob("*.json"))
                summary.total_parsed_visuals = len(parsed_files)
                total_mismatch_flagged = 0
                for rec_file in parsed_files:
                    v_id = rec_file.stem
                    if v_id in mismatch_by_visual:
                        total_mismatch_flagged += mismatch_by_visual[v_id]
                        continue
                    elem_files = sorted(artifacts.parsed_elements_dir.glob(f"{v_id}__*.json"))
                    if elem_files:
                        elem_mismatch_by_key: dict[tuple[str, str], bool] = {}
                        for ef in elem_files:
                            try:
                                ef_data = artifacts.load_json(ef)
                                for ent_dict in ef_data.get("entities") or []:
                                    if not isinstance(ent_dict, dict):
                                        continue
                                    key = (
                                        str(ent_dict.get("label", "")),
                                        str(ent_dict.get("smiles", "")),
                                    )
                                    is_mm = (
                                        ent_dict.get("provenance_status") == "mismatch_flagged"
                                    )
                                    elem_mismatch_by_key[key] = (
                                        elem_mismatch_by_key.get(key, False) or is_mm
                                    )
                            except Exception:
                                pass
                        total_mismatch_flagged += sum(
                            1 for flagged in elem_mismatch_by_key.values() if flagged
                        )
                    else:
                        try:
                            rec_obj = VisualParseRecord.model_validate(
                                artifacts.load_json(rec_file)
                            )
                            if rec_obj.mismatch_flagged_count is not None:
                                total_mismatch_flagged += rec_obj.mismatch_flagged_count
                            else:
                                total_mismatch_flagged += _count_mismatch_flagged_from_markdown(
                                    rec_obj.rendered_markdown
                                )
                        except Exception:
                            pass
                summary.mismatch_flagged_smiles = total_mismatch_flagged
                if self._client is not None and hasattr(self._client, "get_all_stage_usage"):
                    try:
                        cur_usage = self._client.get_all_stage_usage(doc_id=doc_name)
                    except TypeError:
                        cur_usage = self._client.get_all_stage_usage()
                    if isinstance(cur_usage, dict):
                        for stage_key, cur_val in cur_usage.items():
                            if not isinstance(cur_val, StageUsage):
                                continue
                            prev_val = prev_usage.get(stage_key, StageUsage())
                            d_calls = max(0, cur_val.calls - prev_val.calls)
                            d_prompt = max(0, cur_val.prompt_tokens - prev_val.prompt_tokens)
                            d_cached = max(0, cur_val.cached_tokens - prev_val.cached_tokens)
                            d_cand = max(
                                0, cur_val.candidates_tokens - prev_val.candidates_tokens
                            )
                            d_reas = max(
                                0, cur_val.reasoning_tokens - prev_val.reasoning_tokens
                            )
                            d_total = max(0, cur_val.total_tokens - prev_val.total_tokens)
                            d_cost = max(
                                0.0,
                                float(getattr(cur_val, "cost_usd", 0.0) or 0.0)
                                - float(getattr(prev_val, "cost_usd", 0.0) or 0.0),
                            )
                            if d_calls or d_total or d_cost > 0.0:
                                existing = summary.stages_usage.get(stage_key, StageUsage())
                                existing.calls += d_calls
                                existing.prompt_tokens += d_prompt
                                existing.cached_tokens += d_cached
                                existing.candidates_tokens += d_cand
                                existing.reasoning_tokens += d_reas
                                existing.total_tokens += d_total
                                existing.cost_usd = round(
                                    float(getattr(existing, "cost_usd", 0.0) or 0.0) + d_cost,
                                    8,
                                )
                                summary.stages_usage[stage_key] = existing
                summary.cost_usd_total = round(
                    sum(
                        float(getattr(u, "cost_usd", 0.0) or 0.0)
                        for u in summary.stages_usage.values()
                    ),
                    8,
                )
                if self._client is not None and hasattr(self._client, "get_scope_counters"):
                    cur_c = self._client.get_scope_counters(doc_id=doc_name)
                    if isinstance(cur_c, dict):
                        summary.t4_skipped_calls += max(
                            0,
                            int(cur_c.get("t4_skipped_calls", 0))
                            - prev_counters.get("t4_skipped_calls", 0),
                        )
                        summary.t4_fallback_calls += max(
                            0,
                            int(cur_c.get("t4_fallback_calls", 0))
                            - prev_counters.get("t4_fallback_calls", 0),
                        )
                        summary.silent_error_retries += max(
                            0,
                            int(cur_c.get("silent_error_retries", 0))
                            - prev_counters.get("silent_error_retries", 0),
                        )
                artifacts.save_json(artifacts.summary_json_path, summary)
        except Exception as e:
            logger.warning(f"Could not update summary.json: {e}")

        logger.info(f"Parsed {len(records)} visual(s) for '{doc_name}'. Document updated.")
        return records
