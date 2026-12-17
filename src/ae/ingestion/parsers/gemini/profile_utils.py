"""Domain-neutral helpers for resolving visual_domain_profile and stage cache fingerprints."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

from ae.core.schema.config import VisualDomainProfileConfig, resolve_visual_domain_profile

_PROMPTS_ROOT = Path(__file__).resolve().parent / "prompts"

# Bump whenever deterministic OCSR/RDKit oracle logic changes in a way that is
# not already captured by prompt file hashes or configuration fields.
ORACLE_LOGIC_VERSION: int = 2

_VALID_MANIFEST_VISUAL_TYPES = frozenset(
    {"table", "chart", "molecular_structure", "mixed", "microscopy"}
)


def resolve_ingestion_profile(
    config: Any = None,
    explicit_profile: Any = None,
) -> Optional[VisualDomainProfileConfig]:
    """Resolve VisualDomainProfileConfig from explicit arg or config/execution."""
    candidate = explicit_profile
    if candidate is None and config is not None:
        candidate = getattr(config, "visual_domain_profile", None)
        if candidate is None:
            execution = getattr(config, "execution", None)
            if execution is not None:
                candidate = getattr(execution, "visual_domain_profile", None)
    if candidate is None:
        return None
    return resolve_visual_domain_profile(candidate)


def serialize_profile_for_fingerprint(
    profile: Optional[VisualDomainProfileConfig],
) -> Optional[dict[str, Any]]:
    """Convert VisualDomainProfileConfig to a deterministic JSON-serializable dict."""
    if profile is None:
        return None
    return {
        "name": profile.name,
        "enable_ocsr": bool(profile.enable_ocsr),
        "enable_rdkit": bool(profile.enable_rdkit),
        "enable_markush": bool(profile.enable_markush),
        "enable_chemistry_callouts": bool(profile.enable_chemistry_callouts),
        "keep_microscopy": bool(profile.keep_microscopy),
        "default_visual_type": str(profile.default_visual_type),
        "allow_coordination_complexes": bool(profile.allow_coordination_complexes),
    }


def normalize_manifest_visual_type(
    raw_type: Optional[str],
    *,
    default: str = "mixed",
) -> str:
    """Normalize a visual type string to a valid ManifestVisual.type literal."""
    if not raw_type:
        return default
    cleaned = str(raw_type).strip().lower()
    if cleaned == "molecule":
        return "molecular_structure"
    if cleaned in _VALID_MANIFEST_VISUAL_TYPES:
        return cleaned
    return default


def resolve_default_visual_type(
    profile: Optional[VisualDomainProfileConfig],
    *,
    fallback: str = "mixed",
) -> str:
    """Resolve fallback ManifestVisual.type from profile cleanly."""
    if profile is None:
        return fallback
    return normalize_manifest_visual_type(profile.default_visual_type, default=fallback)


def _prompt_sha256(rel_path: str) -> Optional[str]:
    path = _PROMPTS_ROOT / rel_path
    if not path.is_file():
        return None
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def _stage_model_dict(stage_cfg: Any) -> Optional[dict[str, Any]]:
    if stage_cfg is None:
        return None
    out: dict[str, Any] = {
        "provider": getattr(stage_cfg, "provider", None),
        "model": getattr(stage_cfg, "model", None),
        "temperature": getattr(stage_cfg, "temperature", None),
        "max_output_tokens": getattr(stage_cfg, "max_output_tokens", None),
        "media_resolution": getattr(stage_cfg, "media_resolution", None),
        "thinking_level": getattr(stage_cfg, "thinking_level", None),
        "thinking_budget": getattr(stage_cfg, "thinking_budget", None),
    }
    page_dpi = getattr(stage_cfg, "page_dpi", None)
    if page_dpi is not None:
        out["page_dpi"] = page_dpi
    return out


def _get_stage_cfg_safe(config: Any, stage_name: str, sub_stage: Optional[str] = None) -> Any:
    if config is None:
        return None
    gemini_cfg = getattr(config, "gemini", None)
    if gemini_cfg is not None and callable(getattr(gemini_cfg, "get_stage_config", None)):
        try:
            return gemini_cfg.get_stage_config(stage_name, sub_stage=sub_stage)
        except Exception:
            return None
    if callable(getattr(config, "get_stage_config", None)):
        try:
            return config.get_stage_config(stage_name, sub_stage=sub_stage)
        except Exception:
            return None
    return None


def build_stage_fingerprint(
    stage_name: str,
    config: Any = None,
    *,
    visual_domain_profile: Any = None,
    parse_visuals_subdir: Optional[str] = None,
) -> dict[str, Any]:
    """Build a deterministic, stage-scoped configuration fingerprint for .stage_meta.json."""
    profile = resolve_ingestion_profile(config, visual_domain_profile)
    profile_dict = serialize_profile_for_fingerprint(profile)
    exec_cfg = getattr(config, "execution", None) if config is not None else None
    gemini_cfg = getattr(config, "gemini", None) if config is not None else None

    if stage_name == "parse_text":
        return {
            "stage": "parse_text",
            "model": _stage_model_dict(_get_stage_cfg_safe(config, "parse_text")),
            "use_inline_pdf": getattr(
                exec_cfg,
                "use_inline_pdf",
                getattr(gemini_cfg, "use_inline_pdf", True),
            ),
            "silent_error_guard": getattr(
                exec_cfg,
                "silent_error_guard",
                getattr(gemini_cfg, "silent_error_guard", True),
            ),
            "prompt_sha256": _prompt_sha256("01_parse_text/parse_text.txt"),
        }

    if stage_name in ("manifest_visuals", "classify"):
        render_max = None
        stages = getattr(config, "stages", None)
        classify_stage = getattr(stages, "classify", None) if stages is not None else None
        if classify_stage is not None:
            render_max = getattr(classify_stage, "render_page_max_size", None)
        if render_max is None:
            render_max = getattr(
                exec_cfg,
                "render_page_max_size",
                getattr(gemini_cfg, "render_page_max_size", 768),
            )
        return {
            "stage": "manifest_visuals",
            "model": _stage_model_dict(_get_stage_cfg_safe(config, "classify")),
            "render_page_max_size": render_max,
            "silent_error_guard": getattr(
                exec_cfg,
                "silent_error_guard",
                getattr(gemini_cfg, "silent_error_guard", True),
            ),
            "keep_microscopy": bool(profile.keep_microscopy) if profile is not None else False,
            "visual_domain_profile": profile_dict,
            "prompt_sha256": _prompt_sha256("02_manifest_visuals/manifest_visuals.txt"),
        }

    if stage_name in ("segment_and_crop_visuals_elements", "segment_and_crop_visuals_atoms"):
        crop_cfg = getattr(gemini_cfg, "crop", None) if gemini_cfg is not None else None
        if crop_cfg is None and config is not None:
            crop_cfg = getattr(getattr(config, "stages", None), "crop", None)
        upscale_cfg = getattr(crop_cfg, "upscale", None) if crop_cfg is not None else None
        crop_dict = (
            {
                "padding_ratio": getattr(crop_cfg, "padding_ratio", None),
                "base_dpi": getattr(crop_cfg, "base_dpi", None),
                "upscale": (
                    {
                        "enabled": getattr(upscale_cfg, "enabled", None),
                        "min_long_side_px": getattr(upscale_cfg, "min_long_side_px", None),
                        "max_dpi": getattr(upscale_cfg, "max_dpi", None),
                    }
                    if upscale_cfg is not None
                    else None
                ),
            }
            if crop_cfg is not None
            else None
        )
        return {
            "stage": "segment_and_crop_visuals_elements",
            "localize": _stage_model_dict(_get_stage_cfg_safe(config, "localize")),
            "decompose": _stage_model_dict(_get_stage_cfg_safe(config, "decompose")),
            "crop": crop_dict,
            "merge_t3_t4": getattr(
                exec_cfg,
                "merge_t3_t4",
                getattr(gemini_cfg, "merge_t3_t4", True),
            ),
            "visual_domain_profile": profile_dict,
            "prompts_sha256": {
                "visuals_bboxes": _prompt_sha256(
                    "03_segment_and_crop_visuals_elements/visuals_bboxes.txt"
                ),
                "visuals_segmentations": _prompt_sha256(
                    "03_segment_and_crop_visuals_elements/visuals_segmentations.txt"
                ),
                "elements_bboxes": _prompt_sha256(
                    "03_segment_and_crop_visuals_elements/elements_bboxes.txt"
                ),
            },
        }

    # Stage 04: parse_visuals
    mol_cfg = getattr(gemini_cfg, "molecules", None) if gemini_cfg is not None else None
    if mol_cfg is None and config is not None:
        pv = getattr(getattr(config, "stages", None), "parse_visuals", None)
        mol_cfg = getattr(getattr(pv, "molecule", None), "validation", None) if pv else None
    mol_val_dict = (
        {
            "validate_rdkit": getattr(mol_cfg, "validate_rdkit", True),
            "enable_ocsr_oracle": getattr(mol_cfg, "enable_ocsr_oracle", True),
            "max_retries": getattr(mol_cfg, "max_retries", 1),
            "enable_chembl_checks": getattr(mol_cfg, "enable_chembl_checks", True),
            "chembl_severity_threshold": getattr(mol_cfg, "chembl_severity_threshold", 5),
            "chembl_exempt_macrocycles": getattr(mol_cfg, "chembl_exempt_macrocycles", False),
            "chembl_exempt_carbenes": getattr(mol_cfg, "chembl_exempt_carbenes", False),
            "visual_roundtrip_mode": getattr(mol_cfg, "visual_roundtrip_mode", "unverified_risky"),
            "visual_roundtrip_min_chain_carbons": getattr(
                mol_cfg, "visual_roundtrip_min_chain_carbons", 6
            ),
            "visual_roundtrip_min_heavy_atoms": getattr(
                mol_cfg, "visual_roundtrip_min_heavy_atoms", 35
            ),
        }
        if mol_cfg is not None
        else None
    )
    resolved_subdir = (
        str(parse_visuals_subdir).strip()
        if parse_visuals_subdir
        else getattr(exec_cfg, "parse_visuals_subdir", "04_parse_visuals")
    )
    return {
        "stage": "parse_visuals",
        "oracle_logic_version": ORACLE_LOGIC_VERSION,
        "parse_visuals_subdir": resolved_subdir,
        "table": _stage_model_dict(_get_stage_cfg_safe(config, "parse_visuals", "table")),
        "chart": _stage_model_dict(_get_stage_cfg_safe(config, "parse_visuals", "chart")),
        "molecule": _stage_model_dict(_get_stage_cfg_safe(config, "parse_visuals", "molecule")),
        "molecule_validation": mol_val_dict,
        "adaptive_table_thinking": getattr(
            exec_cfg,
            "adaptive_table_thinking",
            getattr(gemini_cfg, "adaptive_table_thinking", True),
        ),
        "silent_error_guard": getattr(
            exec_cfg,
            "silent_error_guard",
            getattr(gemini_cfg, "silent_error_guard", True),
        ),
        "visual_domain_profile": profile_dict,
        "prompts_sha256": {
            "table": _prompt_sha256("04_parse_visuals/table.txt"),
            "chart": _prompt_sha256("04_parse_visuals/chart.txt"),
            "molecular_structure": _prompt_sha256("04_parse_visuals/molecular_structure.txt"),
            "molecular_structure_coordination": _prompt_sha256(
                "04_parse_visuals/molecular_structure_coordination.txt"
            ),
            "rdkit_correction": _prompt_sha256("04_parse_visuals/rdkit_correction.txt"),
            "rdkit_correction_coordination": _prompt_sha256(
                "04_parse_visuals/rdkit_correction_coordination.txt"
            ),
        },
    }
