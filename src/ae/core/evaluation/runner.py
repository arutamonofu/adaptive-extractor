"""Systemic dual-reporting evaluation runner for frozen extraction outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from tabulate import tabulate  # type: ignore[import-untyped]

from ae.core.config.settings import Settings
from ae.core.evaluation.hitl_audit import (
    apply_audit_verdicts,
    build_blind_audit_queue,
    load_audit_verdicts_and_keys,
    run_interactive_blind_audit,
    save_blind_audit_queue,
)
from ae.core.evaluation.matcher import RecordMatcher
from ae.core.schema.dynamic_models import create_row_converter
from ae.core.schema.loader import load_schema_with_models
from ae.core.storage.extractions import ExtractionRepository
from ae.core.storage.ground_truth import load_ground_truth
from ae.core.storage.splits import load_split_ordered
from ae.core.utils import (
    atomic_write_json,
    atomic_write_text,
    json_safe_value,
    normalize_document_key,
)

logger = logging.getLogger(__name__)


def _sha256_file(path: Optional[Path]) -> Optional[str]:
    """Compute SHA256 hex digest of a file if it exists."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_safe_row(row: Any) -> Any:
    """Convert a pydantic record (or dict) into a JSON-serializable plain dict."""
    return json_safe_value(row)


def _json_safe_pair_results(pair_results: Any) -> List[Dict[str, Any]]:
    """Normalize matcher ``pair_results`` so the report stays JSON-serializable.

    The matcher stores raw ``ExperimentEntity``/``Record``/nested ``BaseModel``
    instances in ``pred``, ``gold``, ``mismatched_fields``, and
    ``soft_match_details``; those must be recursively converted before the
    report is serialized to disk, otherwise ``json.dumps`` fails.
    """
    if not isinstance(pair_results, list):
        return []
    normalized: List[Dict[str, Any]] = []
    for pair in pair_results:
        if not isinstance(pair, dict):
            continue
        entry = json_safe_value(pair)
        if isinstance(entry, dict):
            normalized.append(entry)
    return normalized


def _format_metric(value: Any) -> str:
    """Format an optional F1 metric for the Markdown report ('—' when absent)."""
    if value is None:
        return "—"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return "—"


def _write_report_outputs(
    report: Dict[str, Any],
    output_json: Optional[Path],
    output_markdown: Optional[Path],
) -> None:
    """Serialize an evaluation report to JSON and/or Markdown."""
    if output_json is not None:
        out_json_path = Path(output_json)
        atomic_write_json(out_json_path, report, indent=2, ensure_ascii=False)
    if output_markdown is not None:
        out_md_path = Path(output_markdown)
        atomic_write_text(out_md_path, format_dual_report_markdown(report))


def _read_lm_cumulative_cost(lm: Any) -> float:
    """Read numeric ``cumulative_cost`` from an LLM adapter or its underlying provider."""
    if lm is None:
        return 0.0
    for obj in (lm, getattr(lm, "provider", None)):
        if obj is None:
            continue
        raw = getattr(obj, "cumulative_cost", None)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            return float(raw)
    return 0.0


def _collect_config_digests(config_path: Optional[Path]) -> Dict[str, str]:
    """Collect SHA256 digests for YAML/TXT config files at config_path."""
    if config_path is None:
        return {}
    p = Path(config_path)
    if not p.exists():
        return {}
    if p.is_file():
        digest = _sha256_file(p)
        return {p.name: digest} if digest else {}
    digests: Dict[str, str] = {}
    for child in sorted(p.iterdir()):
        if child.is_file() and child.suffix.lower() in {".yaml", ".yml", ".txt"}:
            digest = _sha256_file(child)
            if digest:
                digests[child.name] = digest
    return digests


def _get_git_commit(cwd: Optional[Path] = None) -> Optional[str]:
    """Return current HEAD git commit hash if available."""
    git_bin = shutil.which("git")
    if not git_bin:
        return None
    try:
        # Trusted git binary resolved via shutil.which with static arguments
        out = subprocess.check_output(  # noqa: S603
            [git_bin, "rev-parse", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode("utf-8").strip() or None
    except Exception:
        return None


def _get_git_dirty(cwd: Optional[Path] = None) -> Optional[bool]:
    """Return whether git working tree has uncommitted changes."""
    git_bin = shutil.which("git")
    if not git_bin:
        return None
    try:
        # Trusted git binary resolved via shutil.which with static arguments
        out = subprocess.check_output(  # noqa: S603
            [git_bin, "status", "--porcelain"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return bool(out.decode("utf-8").strip())
    except Exception:
        return None


def _normalize_slices(
    slices: Optional[Dict[str, Sequence[str]]],
    split_docs: Sequence[str],
) -> Dict[str, List[str]]:
    """Normalize slice document IDs case-insensitively against split_docs."""
    if not slices:
        return {}
    split_set = set(split_docs)
    lower_map = {d.lower(): d for d in split_docs}
    normalized: Dict[str, List[str]] = {}
    for slice_name, raw_ids in slices.items():
        matched: List[str] = []
        seen: set[str] = set()
        for raw_id in raw_ids:
            norm = normalize_document_key(str(raw_id))
            resolved: Optional[str] = None
            if norm in split_set:
                resolved = norm
            elif norm.lower() in lower_map:
                resolved = lower_map[norm.lower()]
            else:
                stripped_lower = str(raw_id).strip().lower()
                if stripped_lower in lower_map:
                    resolved = lower_map[stripped_lower]
            if resolved is not None and resolved not in seen:
                matched.append(resolved)
                seen.add(resolved)
        normalized[str(slice_name)] = matched
    return normalized


def _aggregate_doc_metrics(
    doc_ids: Sequence[str],
    per_doc: Dict[str, Dict[str, Any]],
    compare_fields: Sequence[str],
) -> Dict[str, Any]:
    """Aggregate per-document detailed reports into micro/macro/per-field summary."""
    docs = [d for d in doc_ids if d in per_doc]
    if not docs:
        return {
            "doc_count": 0,
            "doc_ids": [],
            "total_gts": 0,
            "total_preds": 0,
            "semantic_micro_f1": 0.0,
            "semantic_macro_f1": 0.0,
            "strict_micro_f1": 0.0,
            "strict_macro_f1": 0.0,
            "per_field_f1": {f: 0.0 for f in compare_fields},
            "strict_per_field_f1": {f: 0.0 for f in compare_fields},
            "judge_parse_failures": 0,
            "judge_api_errors": 0,
        }

    sem_scores: List[float] = []
    strict_scores: List[float] = []
    weighted_sem_sum = 0.0
    weighted_strict_sum = 0.0
    total_weight = 0
    total_gts = 0
    total_preds = 0
    total_parse_failures = 0
    total_api_errors = 0

    fc_sum: Dict[str, float] = {f: 0.0 for f in compare_fields}
    ft_sum: Dict[str, float] = {f: 0.0 for f in compare_fields}
    sfc_sum: Dict[str, float] = {f: 0.0 for f in compare_fields}
    sft_sum: Dict[str, float] = {f: 0.0 for f in compare_fields}

    for doc_id in docs:
        entry = per_doc[doc_id]
        sem_f1 = float(entry["semantic_f1"])
        strict_f1 = float(entry["strict_f1"])
        n_g = int(entry["gts"])
        n_p = int(entry["preds"])
        weight = max(1, n_g)

        sem_scores.append(sem_f1)
        strict_scores.append(strict_f1)
        weighted_sem_sum += sem_f1 * weight
        weighted_strict_sum += strict_f1 * weight
        total_weight += weight
        total_gts += n_g
        total_preds += n_p
        total_parse_failures += int(entry.get("judge_parse_failures", 0))
        total_api_errors += int(entry.get("judge_api_errors", 0))

        fc = entry.get("field_correct") or {}
        ft = entry.get("field_total") or {}
        sfc = entry.get("strict_field_correct") or {}
        sft = entry.get("strict_field_total") or ft
        for f in compare_fields:
            fc_sum[f] += float(fc.get(f, 0.0))
            ft_sum[f] += float(ft.get(f, 0.0))
            sfc_sum[f] += float(sfc.get(f, 0.0))
            sft_sum[f] += float(sft.get(f, 0.0))

    semantic_macro_f1 = sum(sem_scores) / len(sem_scores)
    strict_macro_f1 = sum(strict_scores) / len(strict_scores)
    semantic_micro_f1 = (
        weighted_sem_sum / total_weight if total_weight > 0 else semantic_macro_f1
    )
    strict_micro_f1 = (
        weighted_strict_sum / total_weight if total_weight > 0 else strict_macro_f1
    )

    per_field_f1: Dict[str, float] = {}
    strict_per_field_f1: Dict[str, float] = {}
    for f in compare_fields:
        den = ft_sum[f]
        per_field_f1[f] = round(min(1.0, max(0.0, fc_sum[f] / den)), 6) if den > 0.0 else 1.0
        s_den = sft_sum[f]
        strict_per_field_f1[f] = (
            round(min(1.0, max(0.0, sfc_sum[f] / s_den)), 6) if s_den > 0.0 else 1.0
        )

    return {
        "doc_count": len(docs),
        "doc_ids": list(docs),
        "total_gts": total_gts,
        "total_preds": total_preds,
        "semantic_micro_f1": semantic_micro_f1,
        "semantic_macro_f1": semantic_macro_f1,
        "strict_micro_f1": strict_micro_f1,
        "strict_macro_f1": strict_macro_f1,
        "per_field_f1": per_field_f1,
        "strict_per_field_f1": strict_per_field_f1,
        "judge_parse_failures": total_parse_failures,
        "judge_api_errors": total_api_errors,
    }


def _resolve_judge_and_cache_guard(
    *,
    student_llm: Optional[Any],
    enable_semantic_judge: bool,
    require_cache_disabled: bool,
    enable_cache: Optional[bool],
    config_path: Optional[Path],
    settings: Optional[Settings],
) -> tuple[Optional[Any], bool]:
    """Enforce frozen cache guard and resolve semantic judge LLM if needed."""
    if require_cache_disabled and enable_cache is True:
        raise ValueError(
            "Frozen evaluation protocol requires enable_cache=False "
            "when require_cache_disabled=True."
        )

    loaded_settings = settings
    if loaded_settings is None and (
        config_path is not None or (enable_semantic_judge and student_llm is None)
    ):
        try:
            loaded_settings = Settings.load(config_path=config_path, load_env_file=True)
        except Exception as exc:
            if config_path is not None or (enable_semantic_judge and student_llm is None):
                raise RuntimeError(
                    f"Failed to load Settings for evaluation runner: {exc}"
                ) from exc

    if loaded_settings is not None:
        ext_cache = bool(getattr(loaded_settings.extraction, "enable_cache", False))
        if require_cache_disabled and ext_cache:
            raise ValueError(
                "Frozen evaluation protocol requires settings.extraction.enable_cache=False, "
                f"got {ext_cache!r}."
            )
        effective_enable_cache = bool(enable_cache) if enable_cache is not None else ext_cache
    else:
        effective_enable_cache = bool(enable_cache) if enable_cache is not None else False

    if require_cache_disabled and effective_enable_cache:
        raise ValueError(
            "Frozen evaluation protocol requires enable_cache=False "
            "when require_cache_disabled=True."
        )

    def _obj_has_cache_enabled(obj: Any) -> bool:
        if obj is None:
            return False
        if getattr(obj, "enable_cache", None) is True:
            return True
        if getattr(obj, "openrouter_cache", None) is True:
            return True
        cfg = getattr(obj, "_config", None)
        if getattr(cfg, "enable_cache", None) is True:
            return True
        if getattr(getattr(cfg, "api", None), "openrouter_cache", None) is True:
            return True
        return False

    if student_llm is not None:
        prov = getattr(student_llm, "provider", None)
        if require_cache_disabled and (
            _obj_has_cache_enabled(student_llm) or _obj_has_cache_enabled(prov)
        ):
            raise ValueError(
                "Frozen evaluation protocol requires student_llm with enable_cache=False."
            )
        return student_llm, effective_enable_cache

    if not enable_semantic_judge:
        return None, effective_enable_cache

    if loaded_settings is None:
        raise ValueError(
            "Settings must be available to construct semantic judge LLM when student_llm is None."
        )

    from ae.core.config.llm_settings import LLMInstanceConfig
    from ae.core.llm.provider import DSPyLMAdapter, create_lm

    top_judge = getattr(loaded_settings, "semantic_judge", None)
    if require_cache_disabled and top_judge is not None:
        if (
            getattr(top_judge, "enable_cache", None) is True
            or getattr(getattr(top_judge, "api", None), "openrouter_cache", None) is True
        ):
            raise ValueError(
                "Frozen evaluation protocol requires semantic_judge.enable_cache=False "
                "when require_cache_disabled=True."
            )

    llm_cfg = getattr(loaded_settings, "llm", None) or getattr(
        getattr(loaded_settings, "syntactic_optimization", None), "llm", None
    )
    judge_cfg = None
    if hasattr(loaded_settings, "get_semantic_judge_llm_config"):
        try:
            candidate = loaded_settings.get_semantic_judge_llm_config()
            if isinstance(candidate, LLMInstanceConfig):
                judge_cfg = candidate
        except Exception as exc:
            logger.warning(f"Could not resolve top-level semantic_judge config: {exc}")
    if not isinstance(judge_cfg, LLMInstanceConfig):
        judge_cfg = getattr(llm_cfg, "semantic_judge", None)
    student_cfg = getattr(llm_cfg, "student", None)

    is_explicit_judge = top_judge is not None or (
        isinstance(judge_cfg, LLMInstanceConfig) and judge_cfg is not student_cfg
    )
    if require_cache_disabled and is_explicit_judge and judge_cfg is not None:
        if (
            getattr(judge_cfg, "enable_cache", None) is True
            or getattr(getattr(judge_cfg, "api", None), "openrouter_cache", None) is True
        ):
            raise ValueError(
                "Frozen evaluation protocol requires semantic_judge.enable_cache=False "
                "when require_cache_disabled=True."
            )

    chosen_cfg: Optional[LLMInstanceConfig] = None
    if isinstance(judge_cfg, LLMInstanceConfig):
        chosen_cfg = judge_cfg
    elif isinstance(student_cfg, LLMInstanceConfig):
        chosen_cfg = student_cfg
    else:
        chosen_cfg = loaded_settings.extraction.get_llm_config()

    if not require_cache_disabled and enable_cache is None:
        judge_cfg_cache = bool(getattr(chosen_cfg, "enable_cache", False))
        judge_or_cache = bool(getattr(getattr(chosen_cfg, "api", None), "openrouter_cache", False))
        effective_enable_cache = effective_enable_cache or judge_cfg_cache or judge_or_cache

    cb_cfg = getattr(loaded_settings, "circuit_breaker", None)
    if not effective_enable_cache:
        chosen_cfg = chosen_cfg.model_copy(deep=True)
        chosen_cfg.enable_cache = False
        api_cfg = chosen_cfg.api
        if api_cfg is not None:
            api_cfg.openrouter_cache = False
    judge_lm = create_lm(
        chosen_cfg,
        circuit_breaker_config=cb_cfg,
        enable_circuit_breaker=bool(cb_cfg is not None),
        enable_cache=effective_enable_cache,
    )
    return DSPyLMAdapter(judge_lm), effective_enable_cache


def evaluate_extractions(
    extracted_dir: Path,
    schema_path: Path,
    splits_file: Path,
    gt_variants: Dict[str, Path],
    split: str = "test",
    slices: Optional[Dict[str, Sequence[str]]] = None,
    student_llm: Optional[Any] = None,
    enable_semantic_judge: bool = True,
    require_cache_disabled: bool = True,
    enable_cache: Optional[bool] = None,
    config_path: Optional[Path] = None,
    instruction_path: Optional[Path] = None,
    agent_path: Optional[Path] = None,
    output_json: Optional[Path] = None,
    output_markdown: Optional[Path] = None,
    include_diagnostics: bool = True,
    max_judge_batch_size: int = 15,
    min_alignment_score: float = 0.25,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """Evaluate frozen extraction outputs across one or more GT variants and doc slices.

    Computes ``(strict_f1, semantic_f1)`` (micro & macro), per-field scores,
    ``judge_parse_failures``, ``judge_api_errors``, and per-document breakdowns,
    recording full provenance metadata.
    """
    extracted_dir = Path(extracted_dir)
    schema_path = Path(schema_path)
    splits_file = Path(splits_file)

    if not gt_variants:
        raise ValueError("gt_variants must contain at least one named ground truth CSV path.")

    resolved_judge_llm, effective_enable_cache = _resolve_judge_and_cache_guard(
        student_llm=student_llm,
        enable_semantic_judge=enable_semantic_judge,
        require_cache_disabled=require_cache_disabled,
        enable_cache=enable_cache,
        config_path=config_path,
        settings=settings,
    )
    judge_cost_before = _read_lm_cumulative_cost(resolved_judge_llm)

    split_docs = load_split_ordered(splits_file, split, normalize_keys=True)
    if not split_docs:
        raise ValueError(f"Split '{split}' is empty or missing in {splits_file}")

    normalized_slices = _normalize_slices(slices, split_docs)

    schema_config, record_model, _ = load_schema_with_models(schema_path)
    row_converter = create_row_converter(schema_config, record_model)
    compare_fields = list(schema_config.compare_fields)

    repo = ExtractionRepository()
    predictions_by_doc = repo.load(
        results_dir=extracted_dir,
        record_model=record_model,
        strict=False,
    )

    matcher = RecordMatcher(
        fields_to_compare=compare_fields,
        float_tolerance=float(schema_config.float_tolerance),
        student_llm=resolved_judge_llm,
        field_descriptions=dict(schema_config.field_descriptions),
        enable_semantic_judge=enable_semantic_judge,
        field_constraints=dict(schema_config.field_constraints)
        if schema_config.field_constraints
        else None,
        field_validators=dict(schema_config.field_validators)
        if schema_config.field_validators
        else None,
        max_judge_batch_size=max_judge_batch_size,
        min_alignment_score=min_alignment_score,
        unit_pairs=schema_config.unit_pairs,
        field_specs=schema_config.fields,
        dedup_key_fields=schema_config.dedup_key_fields,
    )

    variant_results: Dict[str, Dict[str, Any]] = {}
    gt_sha256_map: Dict[str, Optional[str]] = {}

    for variant_name, gt_csv_path in gt_variants.items():
        gt_path = Path(gt_csv_path)
        gt_sha256_map[variant_name] = _sha256_file(gt_path)
        gt_by_doc = load_ground_truth(gt_path, row_converter)

        per_doc: Dict[str, Dict[str, Any]] = {}
        for doc_id in split_docs:
            preds = predictions_by_doc.get(doc_id, [])
            gts = gt_by_doc.get(doc_id, [])
            rep = matcher.get_detailed_report(
                preds,
                gts,
                task_name=schema_config.name,
                include_diagnostics=include_diagnostics,
            )
            sem_f1 = float(rep["f1"])
            strict_f1 = float(rep.get("strict_f1", sem_f1))
            sem_prec = float(rep["precision"])
            sem_rec = float(rep["recall"])
            per_doc[doc_id] = {
                "semantic_f1": sem_f1,
                "semantic_precision": sem_prec,
                "semantic_recall": sem_rec,
                "strict_f1": strict_f1,
                "strict_precision": float(rep.get("strict_precision", sem_prec)),
                "strict_recall": float(rep.get("strict_recall", sem_rec)),
                "gts": int((rep.get("counts") or {}).get("gts", len(gts))),
                "preds": int((rep.get("counts") or {}).get("preds", len(preds))),
                "fields": {k: float(v) for k, v in (rep.get("fields") or {}).items()},
                "strict_fields": {
                    k: float(v) for k, v in (rep.get("strict_fields") or {}).items()
                },
                "field_correct": dict(rep.get("field_correct") or {}),
                "field_total": dict(rep.get("field_total") or {}),
                "strict_field_correct": dict(rep.get("strict_field_correct") or {}),
                "strict_field_total": dict(rep.get("strict_field_total") or {}),
                "judge_parse_failures": int(rep.get("judge_parse_failures", 0) or 0),
                "judge_api_errors": int(rep.get("judge_api_errors", 0) or 0),
                "diagnostics": rep.get("diagnostics", {}),
                # Audit cascade inputs: raw tp/fp/fn counters and pair-level
                # evidence used to rebuild a blinded Selective HITL queue.
                "tp": int(rep.get("tp", 0) or 0),
                "fp": int(rep.get("fp", 0) or 0),
                "fn": int(rep.get("fn", 0) or 0),
                "pair_results": _json_safe_pair_results(rep.get("pair_results")),
            }

        overall_summary = _aggregate_doc_metrics(split_docs, per_doc, compare_fields)
        slice_summaries: Dict[str, Dict[str, Any]] = {
            slice_name: _aggregate_doc_metrics(slice_docs, per_doc, compare_fields)
            for slice_name, slice_docs in normalized_slices.items()
        }

        variant_results[variant_name] = {
            "gt_path": str(gt_path),
            "overall": overall_summary,
            "slices": slice_summaries,
            "per_doc": per_doc,
        }

    judge_cost_after = _read_lm_cumulative_cost(resolved_judge_llm)
    judge_cost_usd = round(max(0.0, judge_cost_after - judge_cost_before), 8)

    judge_model_name: Optional[str] = None
    if resolved_judge_llm is not None:
        judge_model_name = str(
            getattr(resolved_judge_llm, "model", None) or type(resolved_judge_llm).__name__
        )

    provenance: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "enable_cache": effective_enable_cache,
        "require_cache_disabled": bool(require_cache_disabled),
        "enable_semantic_judge": bool(enable_semantic_judge),
        "judge_model": judge_model_name,
        "judge_cost_usd": judge_cost_usd,
        "git_commit": _get_git_commit(),
        "git_dirty": _get_git_dirty(),
        "schema_path": str(schema_path),
        "schema_name": schema_config.name,
        "schema_hash": schema_config.get_schema_hash(),
        "validation_hash": schema_config.get_validation_hash(),
        "splits_file": str(splits_file),
        "split": split,
        "extracted_dir": str(extracted_dir),
        "sha256": {
            "schema": _sha256_file(schema_path),
            "splits": _sha256_file(splits_file),
            "gt_variants": gt_sha256_map,
            "instruction": _sha256_file(instruction_path),
            "agent": _sha256_file(agent_path),
            "config": _collect_config_digests(config_path),
        },
    }

    report: Dict[str, Any] = {
        "provenance": provenance,
        "split": split,
        "doc_ids": split_docs,
        "slices": normalized_slices,
        "variants": variant_results,
    }

    _write_report_outputs(report, output_json, output_markdown)

    return report


def format_dual_report_markdown(report: Dict[str, Any]) -> str:
    """Format an evaluation report dictionary into a Markdown summary."""
    prov = report.get("provenance") or {}
    sha_info = prov.get("sha256") or {}
    variants = report.get("variants") or {}

    lines: List[str] = [
        f"# Evaluation Dual Report (`split={report.get('split', '')}`)",
        "",
        "## Provenance",
        f"- **Timestamp (UTC)**: `{prov.get('timestamp_utc')}`",
        f"- **Schema**: `{prov.get('schema_name')}` (`schema_hash={prov.get('schema_hash')}`, "
        f"`validation_hash={prov.get('validation_hash')}`)",
        f"- **Cache Disabled Guard**: `enable_cache={prov.get('enable_cache')}` "
        f"(`require_cache_disabled={prov.get('require_cache_disabled')}`)",
        f"- **Semantic Judge**: `enabled={prov.get('enable_semantic_judge')}`, "
        f"`model={prov.get('judge_model')}`, "
        f"`cost_usd=${float(prov.get('judge_cost_usd') or 0.0):.6f}`",
        f"- **Git Commit**: `{prov.get('git_commit')}` (dirty=`{prov.get('git_dirty')}`)",
        f"- **Schema SHA256**: `{sha_info.get('schema')}`",
    ]
    if sha_info.get("instruction"):
        lines.append(f"- **Instruction SHA256**: `{sha_info['instruction']}`")
    if sha_info.get("agent"):
        lines.append(f"- **Agent SHA256**: `{sha_info['agent']}`")
    gt_hashes = sha_info.get("gt_variants") or {}
    for v_name, digest in gt_hashes.items():
        lines.append(f"- **GT `{v_name}` SHA256**: `{digest}`")

    overall_rows: List[List[Any]] = []
    for v_name, v_data in variants.items():
        ov = v_data.get("overall") or {}
        overall_rows.append(
            [
                v_name,
                ov.get("doc_count", 0),
                ov.get("total_gts", 0),
                ov.get("total_preds", 0),
                f"{ov.get('semantic_micro_f1', 0.0):.4f}",
                f"{ov.get('semantic_macro_f1', 0.0):.4f}",
                f"{ov.get('strict_micro_f1', 0.0):.4f}",
                f"{ov.get('strict_macro_f1', 0.0):.4f}",
                _format_metric(ov.get("audited_micro_f1")),
                _format_metric(ov.get("audited_macro_f1")),
                ov.get("judge_parse_failures", 0),
                ov.get("judge_api_errors", 0),
            ]
        )

    lines.extend(
        [
            "",
            "## Overall Dual Metrics",
            tabulate(
                overall_rows,
                headers=[
                    "GT Variant",
                    "Docs",
                    "GTs",
                    "Preds",
                    "Semantic Micro F1",
                    "Semantic Macro F1",
                    "Strict Micro F1",
                    "Strict Macro F1",
                    "Audited Micro F1",
                    "Audited Macro F1",
                    "Parse Failures",
                    "API Errors",
                ],
                tablefmt="github",
            ),
        ]
    )

    slice_rows: List[List[Any]] = []
    for v_name, v_data in variants.items():
        for slice_name, s_data in (v_data.get("slices") or {}).items():
            slice_rows.append(
                [
                    v_name,
                    slice_name,
                    s_data.get("doc_count", 0),
                    s_data.get("total_gts", 0),
                    s_data.get("total_preds", 0),
                    f"{s_data.get('semantic_micro_f1', 0.0):.4f}",
                    f"{s_data.get('semantic_macro_f1', 0.0):.4f}",
                    f"{s_data.get('strict_micro_f1', 0.0):.4f}",
                    f"{s_data.get('strict_macro_f1', 0.0):.4f}",
                    _format_metric(s_data.get("audited_micro_f1")),
                    _format_metric(s_data.get("audited_macro_f1")),
                    s_data.get("judge_parse_failures", 0),
                    s_data.get("judge_api_errors", 0),
                ]
            )

    if slice_rows:
        lines.extend(
            [
                "",
                "## Slice Breakdown",
                tabulate(
                    slice_rows,
                    headers=[
                        "GT Variant",
                        "Slice",
                        "Docs",
                        "GTs",
                        "Preds",
                        "Semantic Micro F1",
                        "Semantic Macro F1",
                        "Strict Micro F1",
                        "Strict Macro F1",
                        "Audited Micro F1",
                        "Audited Macro F1",
                        "Parse Failures",
                        "API Errors",
                    ],
                    tablefmt="github",
                ),
            ]
        )

    for v_name, v_data in variants.items():
        ov = v_data.get("overall") or {}
        per_field = ov.get("per_field_f1") or {}
        strict_per_field = ov.get("strict_per_field_f1") or {}
        audited_per_field = ov.get("audited_per_field_f1")
        field_headers = ["Field", "Semantic F1", "Strict F1"]
        field_rows = [
            [
                f,
                f"{per_field.get(f, 0.0):.4f}",
                f"{strict_per_field.get(f, 0.0):.4f}",
            ]
            for f in per_field
        ]
        if isinstance(audited_per_field, dict):
            field_headers.append("Audited F1")
            for row in field_rows:
                row.append(_format_metric(audited_per_field.get(row[0])))
        if field_rows:
            lines.extend(
                [
                    "",
                    f"## Per-Field Metrics (`{v_name}`)",
                    tabulate(field_rows, headers=field_headers, tablefmt="github"),
                ]
            )

        per_doc = v_data.get("per_doc") or {}
        has_audited_docs = any(
            isinstance(d_data.get("audited_f1"), (int, float)) for d_data in per_doc.values()
        )
        doc_headers = [
            "Doc ID",
            "GTs",
            "Preds",
            "Semantic F1",
            "Strict F1",
            "Parse Failures",
            "API Errors",
        ]
        doc_rows = [
            [
                doc_id,
                d_data.get("gts", 0),
                d_data.get("preds", 0),
                f"{d_data.get('semantic_f1', 0.0):.4f}",
                f"{d_data.get('strict_f1', 0.0):.4f}",
                d_data.get("judge_parse_failures", 0),
                d_data.get("judge_api_errors", 0),
            ]
            for doc_id, d_data in per_doc.items()
        ]
        if has_audited_docs:
            doc_headers.insert(5, "Audited F1")
            for row, d_data in zip(doc_rows, per_doc.values(), strict=True):
                row.insert(5, _format_metric(d_data.get("audited_f1")))
        if doc_rows:
            lines.extend(
                [
                    "",
                    f"## Per-Document Breakdown (`{v_name}`)",
                    tabulate(doc_rows, headers=doc_headers, tablefmt="github"),
                ]
            )

    audit_summary = report.get("audit_summary")
    if isinstance(audit_summary, dict) and audit_summary:
        agreement = audit_summary.get("judge_agreement_rate")
        lines.extend(
            [
                "",
                "## Selective HITL Audit Summary",
                f"- **Items reviewed**: `{audit_summary.get('total_reviewed', 0)}`",
                f"- **Judge=NO reviewed**: `{audit_summary.get('judge_no_reviewed', 0)}` "
                f"(flipped to YES: `{audit_summary.get('judge_no_flipped_to_yes', 0)}`)",
                f"- **Judge=YES soft reviewed**: "
                f"`{audit_summary.get('judge_yes_soft_reviewed', 0)}` "
                f"(flipped to NO: `{audit_summary.get('judge_yes_soft_flipped_to_no', 0)}`)",
                f"- **Unmatched rows reviewed**: `{audit_summary.get('unmatched_reviewed', 0)}` "
                f"(flipped to YES: `{audit_summary.get('unmatched_flipped_to_yes', 0)}`)",
                f"- **Judge agreement rate**: `{_format_metric(agreement)}`",
            ]
        )

    return "\n".join(lines) + "\n"


def _parse_key_value_items(items: Sequence[str], flag_name: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected NAME=VALUE for {flag_name}, got {item!r}")
        key, val = item.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key or not val:
            raise ValueError(f"Empty key or value in {flag_name}: {item!r}")
        parsed[key] = val
    return parsed


def create_argument_parser() -> argparse.ArgumentParser:
    """Create argument parser for the ae-evaluate CLI."""
    parser = argparse.ArgumentParser(
        description="Run dual-reporting evaluation on frozen extraction outputs",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config directory")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Dataset profile name for isolated interim/processed paths",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Optional root directory for raw dataset inputs",
    )
    parser.add_argument(
        "--extracted-dir", type=Path, default=None, help="Directory with extraction JSONs"
    )
    parser.add_argument("--schema", type=Path, default=None, help="Path to schema YAML")
    parser.add_argument("--splits-file", type=Path, default=None, help="Path to splits JSON")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate")
    parser.add_argument(
        "--gt-variant",
        action="append",
        default=[],
        help="Named ground truth CSV in the form name=path (repeatable)",
    )
    parser.add_argument(
        "--slice",
        action="append",
        default=[],
        help="Named document slice in the form name=doc1,doc2,... (repeatable)",
    )
    parser.add_argument(
        "--slices-file",
        type=Path,
        default=None,
        help="Optional JSON file mapping slice names to document ID lists",
    )
    parser.add_argument(
        "--instruction", type=Path, default=None, help="Instruction path for provenance"
    )
    parser.add_argument("--agent", type=Path, default=None, help="Agent JSON path for provenance")
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON report path")
    parser.add_argument(
        "--output-markdown", type=Path, default=None, help="Output Markdown summary path"
    )
    parser.add_argument(
        "--no-semantic-judge",
        action="store_true",
        help="Disable semantic judge and evaluate strict matching only",
    )
    parser.add_argument(
        "--allow-cache",
        action="store_true",
        help="Disable frozen enable_cache=False guard",
    )
    parser.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="Skip POT structural diagnostics",
    )
    parser.add_argument(
        "--export-audit-queue",
        type=Path,
        default=None,
        help="Write a blinded Selective HITL audit queue JSON (+ companion .key.json)",
    )
    parser.add_argument(
        "--audit-soft-sample-rate",
        type=float,
        default=1.0,
        help="Fraction of Strict=0/Judge=YES soft matches sampled into the audit queue",
    )
    parser.add_argument(
        "--audit-include-unmatched",
        action="store_true",
        help="Include unmatched FP/FN rows in the audit queue",
    )
    parser.add_argument(
        "--apply-audit-verdicts",
        type=Path,
        default=None,
        help=(
            "Apply human audit verdicts JSON and emit Audited F1 metrics "
            "(the blinded key map is auto-discovered from the sibling <name>.key.json "
            "unless --audit-key is specified)"
        ),
    )
    parser.add_argument(
        "--audit-key",
        type=Path,
        default=None,
        help="Optional explicit path to the companion .key.json file for --apply-audit-verdicts",
    )
    parser.add_argument(
        "--interactive-audit",
        action="store_true",
        help="Run an interactive blinded audit over the exported queue, then apply it",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help=(
            "Load an existing frozen evaluation report JSON directly instead of re-running "
            "evaluation/LLM judge (recommended with --export-audit-queue or --apply-audit-verdicts)"
        ),
    )
    return parser


def _default_audit_queue_path(
    output_json: Optional[Path],
    output_markdown: Optional[Path],
) -> Path:
    """Pick a default location for the blinded audit queue artifact."""
    anchor = output_json or output_markdown
    if anchor is not None:
        return Path(anchor).parent / "audit_queue.json"
    return Path("audit_queue.json")


def _run_audit_cascade(report: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    """Export / review / apply the Selective HITL audit cascade and return the report."""
    wants_export = args.export_audit_queue is not None or bool(args.interactive_audit)
    wants_apply = args.apply_audit_verdicts is not None
    if not wants_export and not wants_apply:
        return report

    queue_path: Optional[Path] = None
    if wants_export:
        queue_path = (
            Path(args.export_audit_queue)
            if args.export_audit_queue is not None
            else _default_audit_queue_path(args.output_json, args.output_markdown)
        )
        queue = build_blind_audit_queue(
            report,
            soft_sample_rate=float(args.audit_soft_sample_rate),
            include_unmatched_rows=bool(args.audit_include_unmatched),
        )
        stats = queue.get("stats") or {}
        if not queue.get("items"):
            logger.warning(
                "Audit queue is empty: no judge_no/judge_yes_soft/unmatched candidates found "
                "(does the report contain pair_results?)"
            )
        saved_queue, saved_key = save_blind_audit_queue(queue, queue_path)
        print(
            f"Audit queue: {saved_queue} (items={stats.get('total_items', 0)}, "
            f"key map: {saved_key})"
        )

        did_apply = False
        if args.interactive_audit:
            reviewed_items = run_interactive_blind_audit(queue)
            answered = [it for it in reviewed_items if it.get("verdict") in ("YES", "NO")]
            if not answered:
                logger.warning("No audit answers collected; Audited F1 will not be computed.")
            else:
                updated_queue = {
                    "schema_version": queue.get("schema_version", 1),
                    "items": reviewed_items,
                }
                atomic_write_json(
                    saved_queue,
                    updated_queue,
                    indent=2,
                    ensure_ascii=False,
                )
                print(
                    f"Audit answers written: {saved_queue} "
                    f"({len(answered)} answered / {len(reviewed_items)} total)"
                )
                report = apply_audit_verdicts(
                    report,
                    reviewed_items,
                    key_map=queue.get("key_map"),
                    queue_stats=queue.get("stats"),
                )
                _write_report_outputs(report, args.output_json, args.output_markdown)
                did_apply = True
    else:
        did_apply = False

    if wants_apply and not args.interactive_audit:
        verdicts_path = Path(args.apply_audit_verdicts)
        audit_key_path = getattr(args, "audit_key", None)
        raw_verdicts, key_map = load_audit_verdicts_and_keys(verdicts_path, key_path=audit_key_path)
        queue_ts = (
            raw_verdicts.get("report_timestamp_utc") if isinstance(raw_verdicts, dict) else None
        )
        queue_stats = (
            raw_verdicts.get("stats")
            if isinstance(raw_verdicts, dict) and isinstance(raw_verdicts.get("stats"), dict)
            else None
        )
        key_meta_path = (
            Path(audit_key_path)
            if audit_key_path is not None
            else verdicts_path.with_suffix(".key.json")
        )
        if (not queue_ts or queue_stats is None) and key_meta_path.is_file():
            try:
                key_meta = json.loads(key_meta_path.read_text(encoding="utf-8"))
                if isinstance(key_meta, dict):
                    if not queue_ts:
                        queue_ts = key_meta.get("report_timestamp_utc")
                    if queue_stats is None and isinstance(key_meta.get("stats"), dict):
                        queue_stats = key_meta.get("stats")
            except Exception as exc:
                logger.debug("Failed reading audit key metadata from %s: %s", key_meta_path, exc)
        report_ts = (report.get("provenance") or {}).get("timestamp_utc")
        if queue_ts and report_ts and str(queue_ts) != str(report_ts):
            logger.warning(
                "Applying audit verdicts from report timestamp %s onto report timestamp %s; "
                "pass --report-json pointing to the frozen report that generated this queue.",
                queue_ts,
                report_ts,
            )
        report = apply_audit_verdicts(
            report, raw_verdicts, key_map=key_map, queue_stats=queue_stats
        )
        _write_report_outputs(report, args.output_json, args.output_markdown)
        did_apply = True

    if did_apply:
        summary = report.get("audit_summary") or {}
        print(
            f"Audit applied: reviewed={summary.get('total_reviewed', 0)}, "
            f"judge_agreement_rate={summary.get('judge_agreement_rate')}"
        )
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point for ``ae-evaluate``."""
    parser = create_argument_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.interactive_audit and args.apply_audit_verdicts is not None:
            raise ValueError(
                "--interactive-audit and --apply-audit-verdicts cannot be used together."
            )

        if args.report_json is not None:
            report_path = Path(args.report_json)
            if not report_path.is_file():
                raise FileNotFoundError(f"Evaluation report JSON not found: {report_path}")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(report, dict) or "variants" not in report:
                raise ValueError(f"Invalid evaluation report JSON in {report_path}")
            report = _run_audit_cascade(report=report, args=args)
            did_audit = (
                args.export_audit_queue is not None
                or bool(args.interactive_audit)
                or args.apply_audit_verdicts is not None
            )
            if not did_audit and (args.output_json is not None or args.output_markdown is not None):
                _write_report_outputs(report, args.output_json, args.output_markdown)
            print(format_dual_report_markdown(report))
            return 0

        if args.apply_audit_verdicts is not None and not args.no_semantic_judge:
            logger.warning(
                "Applying audit verdicts onto a fresh non-cached LLM judge evaluation run; "
                "pass --report-json <eval.json> to apply verdicts deterministically onto the frozen"
                " report."
            )

        settings: Optional[Settings] = None
        if (
            args.config is not None
            or args.dataset is not None
            or args.dataset_root is not None
            or args.extracted_dir is None
            or args.schema is None
            or args.splits_file is None
            or not args.gt_variant
            or not args.no_semantic_judge
        ):
            settings = Settings.load(
                config_path=args.config,
                load_env_file=True,
                dataset=args.dataset,
                dataset_root=args.dataset_root,
            )

        extracted_dir = args.extracted_dir or (
            settings.paths.extracted_dir if settings is not None else None
        )
        schema_path = args.schema or (
            settings.paths.schema_file if settings is not None else None
        )
        splits_file = args.splits_file or (
            settings.paths.splits_file if settings is not None else None
        )
        if extracted_dir is None or schema_path is None or splits_file is None:
            raise ValueError("--extracted-dir, --schema, and --splits-file are required.")

        if args.gt_variant:
            gt_raw = _parse_key_value_items(args.gt_variant, "--gt-variant")
            gt_variants = {name: Path(p) for name, p in gt_raw.items()}
        elif settings is not None:
            gt_variants = {}
            pre_audit = getattr(
                getattr(settings.semantic_optimization, "execution", None),
                "corrected_gt_file",
                None,
            )
            if pre_audit is not None and Path(pre_audit).is_file():
                gt_variants["pre_audit"] = Path(pre_audit)
            if settings.paths.ground_truth_file is not None:
                gt_variants["post_audit"] = Path(settings.paths.ground_truth_file)
            if not gt_variants:
                raise ValueError("No GT variants configured; specify --gt-variant name=path.")
        else:
            raise ValueError("At least one --gt-variant name=path is required.")

        slices: Dict[str, Sequence[str]] = {}
        if args.slices_file is not None:
            raw_slices = json.loads(Path(args.slices_file).read_text(encoding="utf-8"))
            if not isinstance(raw_slices, dict):
                raise ValueError(f"Expected JSON object in {args.slices_file}")
            for s_name, s_docs in raw_slices.items():
                slices[str(s_name)] = [str(d) for d in s_docs]
        if args.slice:
            parsed_slices = _parse_key_value_items(args.slice, "--slice")
            for s_name, s_csv in parsed_slices.items():
                slices[s_name] = [item.strip() for item in s_csv.split(",") if item.strip()]

        report = evaluate_extractions(
            extracted_dir=extracted_dir,
            schema_path=schema_path,
            splits_file=splits_file,
            gt_variants=gt_variants,
            split=args.split,
            slices=slices or None,
            enable_semantic_judge=not args.no_semantic_judge,
            require_cache_disabled=not args.allow_cache,
            config_path=args.config,
            instruction_path=args.instruction,
            agent_path=args.agent,
            output_json=args.output_json,
            output_markdown=args.output_markdown,
            include_diagnostics=not args.no_diagnostics,
            settings=settings,
        )

        report = _run_audit_cascade(report=report, args=args)
        print(format_dual_report_markdown(report))
        return 0
    except Exception as exc:
        logger.error(f"Evaluation failed: {exc}")
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
