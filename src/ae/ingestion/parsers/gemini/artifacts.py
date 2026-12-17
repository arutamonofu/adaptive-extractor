"""Artifacts management and stage resumption for Gemini Ingestion v2."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Optional

from ae.core.utils import atomic_write_json, atomic_write_text
from ae.ingestion.parsers.gemini.schemas import PageLocalization, PipelineSummary

logger = logging.getLogger(__name__)

STAGES = [
    "parse_text",
    "manifest_visuals",
    "segment_and_crop_visuals_elements",
    "parse_visuals",
]

_STAGE_ALIASES = {
    "classify": "manifest_visuals",
    "segment_and_crop_visuals_atoms": "segment_and_crop_visuals_elements",
}

# Maps Summary.stages_usage keys (LLM call stage names) to canonical pipeline stages.
_STAGE_USAGE_OWNERS: dict[str, str] = {
    "parse_text": "parse_text",
    "classify": "manifest_visuals",
    "localize_visuals": "segment_and_crop_visuals_elements",
    "decompose": "segment_and_crop_visuals_elements",
    "select_elements_by_hint": "segment_and_crop_visuals_elements",
    "localize_elements": "segment_and_crop_visuals_elements",
    "parse_visuals": "parse_visuals",
    "rdkit_correction": "parse_visuals",
    "visual_roundtrip_check": "parse_visuals",
    "visual_roundtrip_repair": "parse_visuals",
}


def _usage_stage_owner(stage_key: str) -> Optional[str]:
    owner = _STAGE_USAGE_OWNERS.get(stage_key)
    if owner is not None:
        return owner
    # Stage 04 calls are recorded as ``parse_<visual.type>`` (parse_table,
    # parse_molecular_structure, parse_chart, parse_mixed, parse_microscopy).
    if stage_key.startswith("parse_") and stage_key != "parse_text":
        return "parse_visuals"
    return None


class ArtifactManager:
    """Manages reading, writing, and stage invalidation for ingestion artifacts."""

    STAGE_META_VERSION: int = 1
    STAGE_META_FILENAME: str = ".stage_meta.json"

    def __init__(
        self,
        doc_name: str,
        base_dir: Optional[Path] = None,
        parse_visuals_subdir: str = "04_parse_visuals",
    ) -> None:
        """Initialize artifact manager for a specific document.

        Args:
            doc_name: PDF stem name (e.g., 'acsomega.2c06142').
            base_dir: Base directory for ingestion outputs. Defaults to
                      active dataset's ``PathsConfig().ingestion_dir``.
            parse_visuals_subdir: Subdirectory name under doc artifact dir for
                                  Stage 04 parse_visuals artifacts.
        """
        if base_dir is None:
            from ae.core.config.paths_settings import PathsConfig

            base_dir = PathsConfig().ingestion_dir
        subdir = (
            "04_parse_visuals"
            if parse_visuals_subdir is None
            else str(parse_visuals_subdir).strip()
        )
        if not subdir or "/" in subdir or "\\" in subdir or ".." in subdir or subdir in (".", ".."):
            raise ValueError(
                "parse_visuals_subdir must be a non-empty single directory name "
                "without '/', '\\', or '..'"
            )
        self._parse_visuals_subdir = subdir
        self.base_dir = Path(base_dir)
        self.doc_name = doc_name
        self.artifact_dir = self.base_dir / doc_name
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        # Pre-create subdirectories
        self.parse_text_dir.mkdir(parents=True, exist_ok=True)
        self.chunks_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        self.pages_dir.mkdir(parents=True, exist_ok=True)
        self.visuals_geom_dir.mkdir(parents=True, exist_ok=True)
        self.visual_bboxes_dir.mkdir(parents=True, exist_ok=True)
        self.elements_geom_dir.mkdir(parents=True, exist_ok=True)
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        self.decompositions_dir.mkdir(parents=True, exist_ok=True)
        self.element_bboxes_dir.mkdir(parents=True, exist_ok=True)
        self.element_crops_dir.mkdir(parents=True, exist_ok=True)
        self.parse_dir.mkdir(parents=True, exist_ok=True)
        self.parsed_visuals_dir.mkdir(parents=True, exist_ok=True)
        self.parsed_elements_dir.mkdir(parents=True, exist_ok=True)
        self.debug_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Stage 01: parse_text
    # ------------------------------------------------------------------

    @property
    def parse_text_dir(self) -> Path:
        return self.artifact_dir / "01_parse_text"

    @property
    def chunks_dir(self) -> Path:
        return self.parse_text_dir / "chunks"

    @property
    def text_md_path(self) -> Path:
        return self.parse_text_dir / "text.md"

    @property
    def placeholders_json_path(self) -> Path:
        return self.parse_text_dir / "placeholders.json"

    # ------------------------------------------------------------------
    # Stage 02: manifest_visuals
    # ------------------------------------------------------------------

    @property
    def manifest_dir(self) -> Path:
        return self.artifact_dir / "02_manifest_visuals"

    @property
    def manifest_json_path(self) -> Path:
        return self.manifest_dir / "manifest.json"

    @property
    def manifest_enriched_text_path(self) -> Path:
        return self.manifest_dir / "manifest_enriched_text.md"

    @property
    def manifest_text_path(self) -> Path:
        """Alias for manifest_enriched_text_path."""
        return self.manifest_enriched_text_path

    @property
    def rendered_pages_with_visuals_dir(self) -> Path:
        return self.manifest_dir / "rendered_pages_with_visuals"

    @property
    def pages_dir(self) -> Path:
        """Alias for rendered_pages_with_visuals_dir."""
        return self.rendered_pages_with_visuals_dir

    # ------------------------------------------------------------------
    # Stage 03: segment_and_crop_visuals_elements
    # ------------------------------------------------------------------

    @property
    def segment_and_crop_dir(self) -> Path:
        return self.artifact_dir / "03_segment_and_crop_visuals_elements"

    @property
    def visuals_geom_dir(self) -> Path:
        return self.segment_and_crop_dir / "visuals"

    @property
    def elements_geom_dir(self) -> Path:
        return self.segment_and_crop_dir / "elements"

    @property
    def atoms_geom_dir(self) -> Path:
        """Alias for elements_geom_dir."""
        return self.elements_geom_dir

    @property
    def visual_bboxes_dir(self) -> Path:
        return self.visuals_geom_dir / "bboxes"

    @property
    def bboxes_json_path(self) -> Path:
        """Legacy path for monolithic bboxes.json (maintained for backward compatibility)."""
        return self.visuals_geom_dir / "bboxes.json"

    def page_bboxes_path(self, page_num: int) -> Path:
        return self.visual_bboxes_dir / f"p{page_num}.json"

    def mark_visual_bboxes_empty(self) -> None:
        """Mark visual bboxes stage as complete when document has no visuals."""
        self.visual_bboxes_dir.mkdir(parents=True, exist_ok=True)
        (self.visual_bboxes_dir / ".empty").touch()

    def save_page_bboxes(self, page_num: int, loc: PageLocalization | dict[str, Any]) -> None:
        """Save localization bounding boxes for a single page."""
        self.visual_bboxes_dir.mkdir(parents=True, exist_ok=True)
        self.save_json(self.page_bboxes_path(page_num), loc)

    def load_page_bboxes(self, page_num: int) -> Optional[PageLocalization]:
        """Load localization bounding boxes for a specific page if present."""
        path = self.page_bboxes_path(page_num)
        if not path.exists() or path.stat().st_size == 0:
            return None
        try:
            data = self.load_json(path)
            return PageLocalization.model_validate(data)
        except Exception as e:
            logger.warning(f"Could not load page bboxes from {path}: {e}")
            return None

    def load_all_page_bboxes(self) -> dict[int, PageLocalization]:
        """Load all page localization bounding boxes.

        Reads from visual_bboxes_dir (p*.json), falling back to legacy bboxes.json.
        """
        results: dict[int, PageLocalization] = {}
        if self.visual_bboxes_dir.exists():
            for p in sorted(self.visual_bboxes_dir.glob("p*.json")):
                if p.stat().st_size > 0:
                    try:
                        data = self.load_json(p)
                        loc = PageLocalization.model_validate(data)
                        results[loc.page] = loc
                    except Exception as e:
                        logger.warning(f"Could not load page bboxes from {p}: {e}")

        if (
            not results
            and self.bboxes_json_path.exists()
            and self.bboxes_json_path.stat().st_size > 0
        ):
            try:
                raw = self.load_json(self.bboxes_json_path)
                if isinstance(raw, dict) and "pages" in raw:
                    for p in raw["pages"]:
                        loc = PageLocalization.model_validate(p)
                        results[loc.page] = loc
                elif isinstance(raw, dict):
                    for k, v in raw.items():
                        if isinstance(v, dict):
                            loc = PageLocalization.model_validate(v)
                            results[int(k)] = loc
            except Exception as e:
                logger.warning(
                    f"Could not load legacy bboxes.json from {self.bboxes_json_path}: {e}"
                )

        return results

    @property
    def crops_dir(self) -> Path:
        return self.visuals_geom_dir / "crops"

    @property
    def decompositions_dir(self) -> Path:
        return self.visuals_geom_dir / "segmentations"

    @property
    def element_bboxes_dir(self) -> Path:
        return self.elements_geom_dir / "bboxes"

    @property
    def atom_bboxes_dir(self) -> Path:
        """Alias for element_bboxes_dir."""
        return self.element_bboxes_dir

    @property
    def element_crops_dir(self) -> Path:
        return self.elements_geom_dir / "crops"

    @property
    def atom_crops_dir(self) -> Path:
        """Alias for element_crops_dir."""
        return self.element_crops_dir

    # ------------------------------------------------------------------
    # Stage 04: parse_visuals
    # ------------------------------------------------------------------

    @property
    def parse_dir(self) -> Path:
        return self.artifact_dir / self._parse_visuals_subdir

    @property
    def parsed_visuals_dir(self) -> Path:
        return self.parse_dir / "visuals"

    @property
    def parsed_elements_dir(self) -> Path:
        return self.parse_dir / "elements"

    @property
    def parsed_atoms_dir(self) -> Path:
        """Alias for parsed_elements_dir."""
        return self.parsed_elements_dir

    # ------------------------------------------------------------------
    # Document-level root files & Debug
    # ------------------------------------------------------------------

    @property
    def debug_dir(self) -> Path:
        return self.artifact_dir / "debug"

    @property
    def document_md_path(self) -> Path:
        return self.artifact_dir / f"{self.doc_name}.md"

    @property
    def summary_json_path(self) -> Path:
        return self.debug_dir / "summary.json"

    @property
    def visual_entity_status_path(self) -> Path:
        """Document-level structured registry of problematic visual entity statuses.

        Stored at the document artifact root (independent of ``parse_visuals_subdir``)
        so extraction consumers can reliably locate it next to the rendered markdown.
        """
        return self.artifact_dir / "visual_entity_status.json"

    # ------------------------------------------------------------------
    # Stage readiness
    # ------------------------------------------------------------------

    def has_parse_text_artifact(self) -> bool:
        return (
            self.text_md_path.exists()
            and self.text_md_path.stat().st_size > 0
            and self.placeholders_json_path.exists()
            and self.placeholders_json_path.stat().st_size > 0
        )

    def has_manifest_artifact(self) -> bool:
        return self.manifest_json_path.exists() and self.manifest_json_path.stat().st_size > 0

    def has_render_pages_artifact(self, expected_pages: set[int]) -> bool:
        if not expected_pages:
            return True
        for p in expected_pages:
            img_path = self.pages_dir / f"p{p}.png"
            if not img_path.exists() or img_path.stat().st_size == 0:
                return False
        return True

    def has_localize_artifact(self) -> bool:
        if (self.visual_bboxes_dir / ".empty").exists():
            return True
        if self.visual_bboxes_dir.exists():
            json_files = list(self.visual_bboxes_dir.glob("p*.json"))
            if json_files and all(f.stat().st_size > 0 for f in json_files):
                return True
        return self.bboxes_json_path.exists() and self.bboxes_json_path.stat().st_size > 0

    def has_crop_artifact(self, expected_crops: list[str]) -> bool:
        if not expected_crops:
            return True
        for name in expected_crops:
            crop_path = self.crops_dir / name
            if not crop_path.exists() or crop_path.stat().st_size == 0:
                return False
        return True

    def has_parsed_for_object(self, object_id: str) -> bool:
        path = self.parsed_visuals_dir / f"{object_id}.json"
        if not path.exists() or path.stat().st_size == 0:
            return False
        try:
            data = self.load_json(path)
            return data.get("status") != "failed"
        except Exception:
            return False

    def has_parse_artifact(self, expected_object_ids: list[str]) -> bool:
        if not expected_object_ids:
            return True
        return all(self.has_parsed_for_object(oid) for oid in expected_object_ids)

    def has_render_artifact(self) -> bool:
        return (
            self.document_md_path.exists()
            and self.document_md_path.stat().st_size > 0
            and self.summary_json_path.exists()
            and self.summary_json_path.stat().st_size > 0
        )

    # ------------------------------------------------------------------
    # Stage Metadata Fingerprinting (.stage_meta.json)
    # ------------------------------------------------------------------

    @staticmethod
    def _canonicalize_stage_name(stage_name: str) -> str:
        canonical = _STAGE_ALIASES.get(stage_name, stage_name)
        if canonical not in STAGES:
            raise ValueError(f"Unknown stage: {stage_name}. Valid stages: {STAGES}")
        return canonical

    def stage_dir(self, stage_name: str) -> Path:
        """Return the directory path for a canonical ingestion stage."""
        canonical = self._canonicalize_stage_name(stage_name)
        if canonical == "parse_text":
            return self.parse_text_dir
        if canonical == "manifest_visuals":
            return self.manifest_dir
        if canonical == "segment_and_crop_visuals_elements":
            return self.segment_and_crop_dir
        return self.parse_dir

    def stage_meta_path(self, stage_name: str) -> Path:
        """Return the .stage_meta.json path for a stage."""
        return self.stage_dir(stage_name) / self.STAGE_META_FILENAME

    @classmethod
    def compute_fingerprint_hash(cls, fingerprint: Any) -> str:
        """Compute deterministic SHA-256 hex digest of a fingerprint payload."""
        payload = cls._to_jsonable(fingerprint)
        serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def write_stage_meta(
        self,
        stage_name: str,
        fingerprint: Any,
        *,
        schema_version: Optional[int] = None,
    ) -> Path:
        """Write versioned .stage_meta.json fingerprint into the stage directory."""
        canonical = self._canonicalize_stage_name(stage_name)
        version = self.STAGE_META_VERSION if schema_version is None else int(schema_version)
        norm_fp = self._to_jsonable(fingerprint)
        meta_path = self.stage_meta_path(canonical)
        payload = {
            "schema_version": version,
            "meta_version": version,
            "stage": canonical,
            "fingerprint_hash": self.compute_fingerprint_hash(norm_fp),
            "fingerprint": norm_fp,
        }
        self.save_json(meta_path, payload)
        return meta_path

    def is_stage_cache_valid(
        self,
        stage_name: str,
        fingerprint: Any = None,
        *,
        expected_version: Optional[int] = None,
    ) -> bool:
        """Return True iff .stage_meta.json matches schema_version and fingerprint."""
        canonical = self._canonicalize_stage_name(stage_name)
        meta_path = self.stage_meta_path(canonical)
        if not meta_path.exists() or meta_path.stat().st_size == 0:
            return False
        try:
            data = self.load_json(meta_path)
        except Exception:
            return False
        if not isinstance(data, dict):
            return False
        if data.get("stage") != canonical:
            return False

        target_version = (
            self.STAGE_META_VERSION if expected_version is None else int(expected_version)
        )
        stored_version = data.get("schema_version", data.get("meta_version"))
        if stored_version != target_version:
            return False

        # Fail closed: a fingerprint must match the current expected payload.
        if fingerprint is None:
            return False
        expected_hash = self.compute_fingerprint_hash(fingerprint)
        if "fingerprint_hash" in data:
            if data["fingerprint_hash"] != expected_hash:
                return False
        elif "fingerprint" in data:
            if self.compute_fingerprint_hash(data["fingerprint"]) != expected_hash:
                return False
        else:
            return False

        return True

    def has_valid_stage_meta(self, stage_name: str, fingerprint: Any = None) -> bool:
        """Strict fail-closed validation of .stage_meta.json for a stage."""
        return self.is_stage_cache_valid(stage_name, fingerprint=fingerprint)

    # ------------------------------------------------------------------
    # Invalidation & Resumption
    # ------------------------------------------------------------------

    def invalidate_from_stage(self, stage_name: str) -> None:
        """Delete artifacts for stage_name and all subsequent stages."""
        stage_name = self._canonicalize_stage_name(stage_name)

        start_idx = STAGES.index(stage_name)
        stages_to_clear = STAGES[start_idx:]
        logger.info(
            f"Invalidating artifacts for doc '{self.doc_name}' from stage '{stage_name}': "
            f"{stages_to_clear}",
        )

        for s in stages_to_clear:
            self._clear_stage_artifacts(s)
        self._reset_summary_from_stage(stage_name)

    def _reset_summary_from_stage(self, stage_name: str) -> None:
        """Drop summary.json metrics owned by invalidated stages only.

        Stage 01/02 (and earlier) telemetry must survive a Stage 03/04 re-run while
        Stage 03/04 counters are reset so a fresh run does not accumulate on top of
        stale values.
        """
        if not self.summary_json_path.exists():
            return
        start_idx = STAGES.index(stage_name)
        cleared = set(STAGES[start_idx:])
        if "parse_text" in cleared:
            try:
                self.summary_json_path.unlink()
            except OSError:
                pass
            return
        try:
            summary = PipelineSummary.model_validate(
                self.load_json(self.summary_json_path)
            )
            for stage_key in list(summary.stages_usage):
                owner = _usage_stage_owner(stage_key)
                if owner is not None and STAGES.index(owner) >= start_idx:
                    del summary.stages_usage[stage_key]
            if "manifest_visuals" in cleared:
                summary.total_manifest_visuals = 0
                summary.counts_by_type = {}
                summary.discarded_placeholder_ids = []
            if "segment_and_crop_visuals_elements" in cleared:
                summary.not_localized_visual_ids = []
            if "parse_visuals" in cleared:
                summary.total_parsed_visuals = 0
                summary.mismatch_flagged_smiles = 0
                summary.invalid_smiles = []
                summary.counts_by_status = {}
                summary.t4_skipped_calls = 0
                summary.t4_fallback_calls = 0
                summary.silent_error_retries = 0
            summary.cost_usd_total = round(
                sum(
                    float(getattr(u, "cost_usd", 0.0) or 0.0)
                    for u in summary.stages_usage.values()
                ),
                8,
            )
            self.save_json(self.summary_json_path, summary)
        except Exception as exc:
            logger.warning(
                f"Could not preserve summary.json while invalidating '{self.doc_name}' "
                f"from '{stage_name}': {exc}; removing summary."
            )
            try:
                self.summary_json_path.unlink()
            except OSError:
                pass

    def _clear_stage_artifacts(self, stage: str) -> None:
        if stage == "parse_text":
            if self.parse_text_dir.exists():
                shutil.rmtree(self.parse_text_dir)
            self.parse_text_dir.mkdir(parents=True, exist_ok=True)
            self.chunks_dir.mkdir(parents=True, exist_ok=True)
        elif stage == "manifest_visuals":
            if self.manifest_dir.exists():
                shutil.rmtree(self.manifest_dir)
            self.manifest_dir.mkdir(parents=True, exist_ok=True)
            self.pages_dir.mkdir(parents=True, exist_ok=True)
        elif stage in ("segment_and_crop_visuals_elements", "segment_and_crop_visuals_atoms"):
            if self.segment_and_crop_dir.exists():
                shutil.rmtree(self.segment_and_crop_dir)
            self.segment_and_crop_dir.mkdir(parents=True, exist_ok=True)
            self.visuals_geom_dir.mkdir(parents=True, exist_ok=True)
            self.visual_bboxes_dir.mkdir(parents=True, exist_ok=True)
            self.elements_geom_dir.mkdir(parents=True, exist_ok=True)
            self.crops_dir.mkdir(parents=True, exist_ok=True)
            self.decompositions_dir.mkdir(parents=True, exist_ok=True)
            self.element_bboxes_dir.mkdir(parents=True, exist_ok=True)
            self.element_crops_dir.mkdir(parents=True, exist_ok=True)
            if self.debug_dir.exists():
                # Keep summary.json so earlier-stage telemetry survives; its
                # Stage 03/04 sections are cleared in _reset_summary_from_stage.
                for debug_entry in list(self.debug_dir.iterdir()):
                    if debug_entry.name == self.summary_json_path.name:
                        continue
                    try:
                        if debug_entry.is_dir():
                            shutil.rmtree(debug_entry)
                        else:
                            debug_entry.unlink()
                    except OSError:
                        pass
                self.debug_dir.mkdir(parents=True, exist_ok=True)
        elif stage == "parse_visuals":
            if self.parse_dir.exists():
                shutil.rmtree(self.parse_dir)
            self.parse_dir.mkdir(parents=True, exist_ok=True)
            self.parsed_visuals_dir.mkdir(parents=True, exist_ok=True)
            self.parsed_elements_dir.mkdir(parents=True, exist_ok=True)
            # Stage 04 feeds the rendered Markdown outputs; clear them together
            # with the parse_visuals cache so stale enrichments cannot survive.
            # summary.json is rewritten by _reset_summary_from_stage instead of
            # being deleted, preserving earlier-stage metrics.
            for render_path in (
                self.document_md_path,
                self.visual_entity_status_path,
            ):
                if render_path.exists():
                    try:
                        render_path.unlink()
                    except OSError:
                        pass

    # ------------------------------------------------------------------
    # File I/O helpers
    # ------------------------------------------------------------------

    @classmethod
    def _to_jsonable(cls, obj: Any) -> Any:
        if hasattr(obj, "model_dump"):
            return obj.model_dump(mode="json")
        if hasattr(obj, "dict") and callable(obj.dict):
            return obj.dict()
        if isinstance(obj, dict):
            return {str(k): cls._to_jsonable(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [cls._to_jsonable(item) for item in obj]
        return obj

    def save_json(self, path: Path, data: Any) -> None:
        """Atomically write JSON data to path (supporting Pydantic models and dicts)."""
        payload = self._to_jsonable(data)
        atomic_write_json(path, payload, indent=2, ensure_ascii=False)

    def load_json(self, path: Path) -> Any:
        """Load JSON data from path."""
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_text(self, path: Path, text: str) -> None:
        """Atomically write text to path."""
        atomic_write_text(path, text)

    def load_text(self, path: Path) -> str:
        """Read text from path."""
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
