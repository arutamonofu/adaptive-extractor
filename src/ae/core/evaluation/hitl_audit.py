"""Blinded Selective HITL audit cascade (Strict -> LLM Judge -> Selective HITL)."""

from __future__ import annotations

import copy
import json
import logging
import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

from ae.core.schema.normalization import is_missing_value_marker
from ae.core.utils import atomic_write_text_with_sidecar, json_safe_value

logger = logging.getLogger(__name__)


def _to_plain_dict(obj: Any) -> Dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return {str(k): json_safe_value(v) for k, v in obj.items()}
    if hasattr(obj, "model_dump") and not isinstance(obj, type):
        try:
            dumped = obj.model_dump(mode="json")
            if isinstance(dumped, dict):
                return json_safe_value(dumped)
        except Exception:
            pass
    if hasattr(obj, "__dict__"):
        return {
            str(k): json_safe_value(v)
            for k, v in vars(obj).items()
            if not str(k).startswith("_") and not callable(v)
        }
    return {}


def _is_row_val_empty(val: Any) -> bool:
    """Return True if value is None, NaN, empty/whitespace string, or empty collection.

    Mirrors ``RecordMatcher._is_empty_or_na`` so unmatched-row deltas and
    ``audited_field_total`` stay strictly aligned with ``RecordMatcher``.
    """
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return True
    if isinstance(val, (list, tuple, set)):
        return len(val) == 0
    if isinstance(val, dict):
        return all(_is_row_val_empty(v) for v in val.values())
    if hasattr(val, "model_dump") and not isinstance(val, type):
        try:
            return _is_row_val_empty(val.model_dump(mode="python"))
        except Exception:
            pass
    if isinstance(val, str):
        return is_missing_value_marker(val)
    return str(val).strip() == ""


def _extract_non_empty_row_fields(
    row: Any,
    compare_fields: Optional[Sequence[str]] = None,
) -> List[str]:
    """Return non-empty field names in a row (aligned with RecordMatcher._is_empty_or_na)."""
    raw = _to_plain_dict(row)
    if compare_fields:
        keys = [str(f) for f in compare_fields]
    else:
        keys = [str(k) for k in raw.keys() if k != "source_evidence"]
    return [f for f in keys if not _is_row_val_empty(raw.get(f))]


def _compact_row_context(row: Any, *, exclude_field: Optional[str] = None) -> Dict[str, Any]:
    raw = _to_plain_dict(row)
    out: Dict[str, Any] = {}
    for k, v in raw.items():
        if k == exclude_field or k == "source_evidence":
            continue
        if not _is_row_val_empty(v):
            out[str(k)] = v
    return out


def _has_inline_locator(item: Dict[str, Any]) -> bool:
    return bool(
        item.get("variant")
        and item.get("doc_id")
        and item.get("field")
        and item.get("bucket")
    )


def build_blind_audit_queue(
    report: Dict[str, Any],
    *,
    soft_sample_rate: float = 1.0,
    include_unmatched_rows: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build a strictly blinded Selective HITL audit queue from an evaluation report.

    Collects:
    - ``judge_no``: fields in ``mismatched_fields`` (Strict=0, Judge=NO)
    - ``judge_yes_soft``: fields in ``soft_matched_fields`` whose
      ``soft_match_details[f]['method'] == 'semantic_judge'`` (Strict=0, Judge=YES)
    - Optional ``unmatched_row``: unmatched FP/FN rows when ``include_unmatched_rows=True``

    Returns ``{"items": [...], "key_map": {...}, "stats": {...}}`` where ``items``
    contains zero model, method, variant, bucket, or judge-reasoning leaks.
    """
    if not (0.0 <= float(soft_sample_rate) <= 1.0):
        raise ValueError(f"soft_sample_rate must be in [0.0, 1.0], got {soft_sample_rate}")

    variants = report.get("variants") or {}
    judge_no_records: List[tuple[Dict[str, Any], Dict[str, Any]]] = []
    judge_yes_soft_records: List[tuple[Dict[str, Any], Dict[str, Any]]] = []
    unmatched_records: List[tuple[Dict[str, Any], Dict[str, Any]]] = []

    for variant_name, v_data in variants.items():
        overall_meta = v_data.get("overall") or {}
        variant_compare_fields = list((overall_meta.get("per_field_f1") or {}).keys())
        per_doc = v_data.get("per_doc") or {}
        for doc_id, doc_entry in per_doc.items():
            doc_compare_fields = variant_compare_fields or list(
                (doc_entry.get("field_total") or doc_entry.get("fields") or {}).keys()
            )
            pair_results = doc_entry.get("pair_results") or []
            for pair_pos, pair in enumerate(pair_results):
                status = pair.get("status")
                pred_idx = pair.get("pred_index")
                gt_idx = pair.get("gt_index")
                pred_ctx = _compact_row_context(pair.get("pred"))
                gold_ctx = _compact_row_context(pair.get("gold"))

                if status in ("fp", "fn"):
                    if include_unmatched_rows:
                        target_row = pair.get("pred") if status == "fp" else pair.get("gold")
                        row_fields = _extract_non_empty_row_fields(
                            target_row,
                            compare_fields=doc_compare_fields or None,
                        )
                        locator = {
                            "variant": str(variant_name),
                            "doc_id": str(doc_id),
                            "pair_pos": pair_pos,
                            "pred_index": pred_idx,
                            "gt_index": gt_idx,
                            "field": "__row__",
                            "bucket": "unmatched_row",
                            "reason": "unmatched_fp" if status == "fp" else "unmatched_fn",
                            "status": status,
                            "current_verdict": "NO",
                            "row_fields": row_fields,
                            "field_count": len(row_fields),
                            "diagnostic_tag": pair.get("diagnostic_tag"),
                        }
                        item_body = {
                            "field": "__row__",
                            "pred_value": pred_ctx if status == "fp" else None,
                            "gold_value": gold_ctx if status == "fn" else None,
                            "pred_row_context": pred_ctx,
                            "gold_row_context": gold_ctx,
                            "verdict": None,
                            "note": "",
                        }
                        unmatched_records.append((item_body, locator))
                    continue

                # 1. Strict=0, Judge=NO (mismatched_fields)
                mismatched = pair.get("mismatched_fields") or {}
                for field_name, m_info in mismatched.items():
                    reason = str((m_info or {}).get("reason") or "value_mismatch")
                    if isinstance(m_info, dict) and "judge_evaluated" in m_info:
                        judge_evaluated = bool(m_info.get("judge_evaluated"))
                    else:
                        judge_evaluated = True
                    locator = {
                        "variant": str(variant_name),
                        "doc_id": str(doc_id),
                        "pair_pos": pair_pos,
                        "pred_index": pred_idx,
                        "gt_index": gt_idx,
                        "field": str(field_name),
                        "bucket": "judge_no",
                        "reason": reason,
                        "status": str(status or "field_mismatch"),
                        "current_verdict": "NO",
                        "judge_evaluated": judge_evaluated,
                    }
                    item_body = {
                        "field": str(field_name),
                        "pred_value": json_safe_value((m_info or {}).get("pred")),
                        "gold_value": json_safe_value((m_info or {}).get("gold")),
                        "pred_row_context": _compact_row_context(
                            pair.get("pred"), exclude_field=str(field_name)
                        ),
                        "gold_row_context": _compact_row_context(
                            pair.get("gold"), exclude_field=str(field_name)
                        ),
                        "verdict": None,
                        "note": "",
                    }
                    judge_no_records.append((item_body, locator))

                # 2. Strict=0, Judge=YES (semantic_judge soft matches only,
                #    never deterministic validators)
                soft_fields = pair.get("soft_matched_fields") or []
                soft_details = pair.get("soft_match_details") or {}
                for field_name in soft_fields:
                    detail = soft_details.get(field_name) or {}
                    if detail.get("method") != "semantic_judge":
                        continue
                    locator = {
                        "variant": str(variant_name),
                        "doc_id": str(doc_id),
                        "pair_pos": pair_pos,
                        "pred_index": pred_idx,
                        "gt_index": gt_idx,
                        "field": str(field_name),
                        "bucket": "judge_yes_soft",
                        "reason": "semantic_judge",
                        "status": str(status or "tp"),
                        "current_verdict": "YES",
                    }
                    item_body = {
                        "field": str(field_name),
                        "pred_value": json_safe_value(detail.get("pred")),
                        "gold_value": json_safe_value(detail.get("gold")),
                        "pred_row_context": _compact_row_context(
                            pair.get("pred"), exclude_field=str(field_name)
                        ),
                        "gold_row_context": _compact_row_context(
                            pair.get("gold"), exclude_field=str(field_name)
                        ),
                        "verdict": None,
                        "note": "",
                    }
                    judge_yes_soft_records.append((item_body, locator))

    rng = random.Random(seed)
    total_soft = len(judge_yes_soft_records)
    if soft_sample_rate == 0.0:
        sampled_soft: List[tuple[Dict[str, Any], Dict[str, Any]]] = []
    elif soft_sample_rate < 1.0 and total_soft > 0:
        sample_k = max(1, int(round(total_soft * float(soft_sample_rate))))
        sample_k = min(total_soft, sample_k)
        sampled_indices = sorted(rng.sample(range(total_soft), sample_k))
        sampled_soft = [judge_yes_soft_records[i] for i in sampled_indices]
    else:
        sampled_soft = list(judge_yes_soft_records)

    combined = judge_no_records + sampled_soft + unmatched_records
    rng.shuffle(combined)

    items: List[Dict[str, Any]] = []
    key_map: Dict[str, Dict[str, Any]] = {}
    for idx, (body, locator) in enumerate(combined, start=1):
        audit_id = f"audit_{idx:05d}"
        blinded = {"audit_id": audit_id, **body}
        items.append(blinded)
        key_map[audit_id] = locator

    return {
        "schema_version": 1,
        "report_timestamp_utc": (report.get("provenance") or {}).get("timestamp_utc"),
        "items": items,
        "key_map": key_map,
        "stats": {
            "total_items": len(items),
            "judge_no_count": len(judge_no_records),
            "judge_yes_soft_total": total_soft,
            "judge_yes_soft_sampled": len(sampled_soft),
            "unmatched_row_count": len(unmatched_records),
            "soft_sample_rate": float(soft_sample_rate),
            "seed": seed,
        },
    }


def save_blind_audit_queue(
    queue: Dict[str, Any],
    queue_path: Path,
) -> tuple[Path, Path]:
    """Write blinded queue JSON (for reviewer) and companion key map JSON."""
    q_path = Path(queue_path)
    q_path.parent.mkdir(parents=True, exist_ok=True)
    key_path = q_path.with_suffix(".key.json")

    public_payload = {
        "schema_version": queue.get("schema_version", 1),
        "items": json_safe_value(queue.get("items", [])),
    }
    key_payload = {
        "schema_version": queue.get("schema_version", 1),
        "report_timestamp_utc": queue.get("report_timestamp_utc"),
        "key_map": queue.get("key_map", {}),
        "stats": queue.get("stats", {}),
    }
    public_json = json.dumps(public_payload, indent=2, ensure_ascii=False)
    key_json = json.dumps(key_payload, indent=2, ensure_ascii=False)
    atomic_write_text_with_sidecar(q_path, public_json, key_path, key_json)
    return q_path, key_path


def run_interactive_blind_audit(
    queue: Dict[str, Any],
    *,
    input_fn: Callable[[str], str] = input,
) -> List[Dict[str, Any]]:
    """Run an interactive blinded terminal review over ``queue['items']``."""
    items = list(queue.get("items") or [])
    total = len(items)
    if not items:
        return []

    print(f"\n=== Blinded Selective HITL Audit ({total} items) ===")
    print("Enter: [y]=equivalent/correct, [n]=mismatch/incorrect, [s]=skip, [q]=quit\n")

    for idx, item in enumerate(items, start=1):
        if item.get("verdict") in ("YES", "NO"):
            continue
        print("-" * 60)
        print(f"[{idx}/{total}] Audit ID: {item.get('audit_id')} | Field: {item.get('field')}")
        print(f"  Pred: {item.get('pred_value')!r}")
        print(f"  Gold: {item.get('gold_value')!r}")
        if item.get("pred_row_context"):
            print(f"  Pred Context: {item['pred_row_context']}")
        if item.get("gold_row_context"):
            print(f"  Gold Context: {item['gold_row_context']}")

        while True:
            ans = input_fn("Equivalent/Correct? [y/n/s/q]: ").strip().lower()
            if ans in ("y", "yes"):
                item["verdict"] = "YES"
                break
            if ans in ("n", "no"):
                item["verdict"] = "NO"
                break
            if ans in ("s", "skip", ""):
                item["verdict"] = None
                break
            if ans in ("q", "quit"):
                return items
            print("Invalid input. Enter y, n, s, or q.")
    return items


def _normalize_verdict(raw: Any) -> Optional[str]:
    if isinstance(raw, bool):
        return "YES" if raw else "NO"
    if not isinstance(raw, str):
        return None
    s = raw.strip().upper()
    if s in ("YES", "Y", "TRUE", "1", "MATCH", "EQUIVALENT"):
        return "YES"
    if s in ("NO", "N", "FALSE", "0", "MISMATCH", "DIFFERENT"):
        return "NO"
    return None


def _f1_from_counts(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return f1, prec, rec


def _aggregate_audited_doc_metrics(
    doc_ids: Sequence[str],
    per_doc: Dict[str, Dict[str, Any]],
    compare_fields: Sequence[str],
) -> Dict[str, Any]:
    docs = [d for d in doc_ids if d in per_doc]
    if not docs:
        return {
            "audited_micro_f1": 0.0,
            "audited_macro_f1": 0.0,
            "audited_per_field_f1": {f: 0.0 for f in compare_fields},
        }

    aud_scores: List[float] = []
    weighted_aud_sum = 0.0
    total_weight = 0
    afc_sum: Dict[str, float] = {f: 0.0 for f in compare_fields}
    aft_sum: Dict[str, float] = {f: 0.0 for f in compare_fields}

    for doc_id in docs:
        entry = per_doc[doc_id]
        aud_f1 = float(entry.get("audited_f1", entry.get("semantic_f1", 0.0)))
        weight = max(1, int(entry.get("gts", 0)))
        aud_scores.append(aud_f1)
        weighted_aud_sum += aud_f1 * weight
        total_weight += weight

        afc = entry.get("audited_field_correct") or entry.get("field_correct") or {}
        aft = entry.get("audited_field_total") or entry.get("field_total") or {}
        for f in compare_fields:
            afc_sum[f] += float(afc.get(f, 0.0))
            aft_sum[f] += float(aft.get(f, 0.0))

    audited_macro_f1 = sum(aud_scores) / len(aud_scores)
    audited_micro_f1 = weighted_aud_sum / total_weight if total_weight > 0 else audited_macro_f1
    audited_per_field_f1 = {
        f: (
            round(min(1.0, max(0.0, afc_sum[f] / aft_sum[f])), 6)
            if aft_sum[f] > 0.0
            else 1.0
        )
        for f in compare_fields
    }
    return {
        "audited_micro_f1": audited_micro_f1,
        "audited_macro_f1": audited_macro_f1,
        "audited_per_field_f1": audited_per_field_f1,
    }


def apply_audit_verdicts(
    report: Dict[str, Any],
    verdicts: Union[Sequence[Dict[str, Any]], Dict[str, Any]],
    *,
    key_map: Optional[Dict[str, Dict[str, Any]]] = None,
    queue_stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply blinded human audit verdicts to a report and compute Audited F1 metrics."""
    updated = copy.deepcopy(report)

    resolved_key_map: Dict[str, Dict[str, Any]] = dict(key_map or {})
    resolved_stats: Dict[str, Any] = {}
    if isinstance(verdicts, dict):
        if not resolved_key_map:
            resolved_key_map = dict(
                verdicts.get("key_map") or verdicts.get("_audit_key_map") or {}
            )
        if isinstance(verdicts.get("stats"), dict):
            resolved_stats.update(verdicts["stats"])
        items_seq: Sequence[Dict[str, Any]] = list(verdicts.get("items") or [])
    else:
        items_seq = list(verdicts)
    if isinstance(queue_stats, dict):
        resolved_stats.update(queue_stats)

    variants = updated.get("variants") or {}
    # Seed baseline audited metrics from semantic metrics on every variant/doc
    for v_data in variants.values():
        per_doc = v_data.get("per_doc") or {}
        for doc_entry in per_doc.values():
            doc_entry["audited_tp"] = int(doc_entry.get("tp", 0))
            doc_entry["audited_fp"] = int(doc_entry.get("fp", 0))
            doc_entry["audited_fn"] = int(doc_entry.get("fn", 0))
            doc_entry["audited_f1"] = float(doc_entry.get("semantic_f1", 0.0))
            doc_entry["audited_precision"] = float(doc_entry.get("semantic_precision", 0.0))
            doc_entry["audited_recall"] = float(doc_entry.get("semantic_recall", 0.0))
            doc_entry["audited_field_correct"] = dict(doc_entry.get("field_correct") or {})
            doc_entry["audited_field_total"] = dict(doc_entry.get("field_total") or {})

    filled_verdict_items = [
        it
        for it in items_seq
        if isinstance(it, dict) and _normalize_verdict(it.get("verdict")) is not None
    ]
    if filled_verdict_items and not resolved_key_map:
        if not any(_has_inline_locator(it) for it in filled_verdict_items):
            raise ValueError(
                "Audit key_map is missing or empty and reviewed items lack inline locators; "
                "pass key_map or ensure the companion .key.json file is present."
            )

    total_reviewed = 0
    judge_no_reviewed = 0
    judge_no_flipped_to_yes = 0
    judge_yes_soft_reviewed = 0
    judge_yes_soft_flipped_to_no = 0
    unmatched_reviewed = 0
    unmatched_flipped_to_yes = 0
    judge_evaluated_reviewed = 0
    judge_evaluated_flips = 0
    deterministic_no_reviewed = 0
    deterministic_no_flipped_to_yes = 0
    unmatched_audit_ids = 0
    seen_audit_ids: set[str] = set()

    for raw_item in items_seq:
        if not isinstance(raw_item, dict):
            continue
        norm_verdict = _normalize_verdict(raw_item.get("verdict"))
        if norm_verdict is None:
            continue
        audit_id = str(raw_item.get("audit_id") or "").strip()
        if not audit_id:
            unmatched_audit_ids += 1
            continue
        if audit_id in seen_audit_ids:
            continue
        locator = resolved_key_map.get(audit_id) or {}
        variant_name = locator.get("variant") or raw_item.get("variant")
        doc_id = locator.get("doc_id") or raw_item.get("doc_id")
        field_name = locator.get("field") or raw_item.get("field")
        bucket = locator.get("bucket") or raw_item.get("bucket")
        reason = str(locator.get("reason") or raw_item.get("reason") or "value_mismatch")
        if not variant_name or not doc_id or not field_name or not bucket:
            unmatched_audit_ids += 1
            continue

        doc_entry = (variants.get(variant_name) or {}).get("per_doc", {}).get(doc_id)
        if doc_entry is None:
            unmatched_audit_ids += 1
            continue

        seen_audit_ids.add(audit_id)
        total_reviewed += 1

        tp = int(doc_entry["audited_tp"])
        fp = int(doc_entry["audited_fp"])
        fn = int(doc_entry["audited_fn"])
        fc = doc_entry["audited_field_correct"]
        ft = doc_entry["audited_field_total"]

        if bucket == "judge_no":
            judge_no_reviewed += 1
            is_judge_eval = bool(locator.get("judge_evaluated", True))
            if is_judge_eval:
                judge_evaluated_reviewed += 1
            else:
                deterministic_no_reviewed += 1
            if norm_verdict == "YES":
                judge_no_flipped_to_yes += 1
                if is_judge_eval:
                    judge_evaluated_flips += 1
                else:
                    deterministic_no_flipped_to_yes += 1
                tp += 1
                if reason == "missing_pred":
                    fn = max(0, fn - 1)
                elif reason == "spurious_pred":
                    fp = max(0, fp - 1)
                else:
                    fp = max(0, fp - 1)
                    fn = max(0, fn - 1)
                if field_name in fc:
                    fc[field_name] = int(fc[field_name]) + 1

        elif bucket == "judge_yes_soft":
            judge_yes_soft_reviewed += 1
            judge_evaluated_reviewed += 1
            if norm_verdict == "NO":
                judge_yes_soft_flipped_to_no += 1
                judge_evaluated_flips += 1
                tp = max(0, tp - 1)
                if reason == "missing_pred":
                    fn += 1
                elif reason == "spurious_pred":
                    fp += 1
                else:
                    fp += 1
                    fn += 1
                if field_name in fc:
                    fc[field_name] = max(0, int(fc[field_name]) - 1)

        elif bucket == "unmatched_row":
            unmatched_reviewed += 1
            if norm_verdict == "YES":
                unmatched_flipped_to_yes += 1
                has_locator_fields = "row_fields" in locator
                row_fields = list(locator.get("row_fields") or [])
                if not has_locator_fields and not row_fields:
                    fallback_row = (
                        raw_item.get("pred_value")
                        if reason == "unmatched_fp"
                        else raw_item.get("gold_value")
                    )
                    row_fields = _extract_non_empty_row_fields(
                        fallback_row,
                        compare_fields=list(ft.keys()) if ft else None,
                    )
                if has_locator_fields:
                    delta = len(row_fields)
                elif "field_count" in locator:
                    delta = max(0, int(locator["field_count"]))
                elif row_fields:
                    delta = len(row_fields)
                else:
                    delta = 1
                if reason == "unmatched_fp":
                    fp = max(0, fp - delta)
                elif reason == "unmatched_fn":
                    fn = max(0, fn - delta)
                if reason in ("unmatched_fp", "unmatched_fn"):
                    for rf in row_fields:
                        if rf in ft:
                            ft[rf] = max(int(fc.get(rf, 0)), int(ft[rf]) - 1)

        doc_entry["audited_tp"] = tp
        doc_entry["audited_fp"] = fp
        doc_entry["audited_fn"] = fn

    # Recompute per-doc, overall, and slice audited metrics
    doc_ids_all = list(updated.get("doc_ids") or [])
    normalized_slices = updated.get("slices") or {}
    for v_data in variants.values():
        per_doc = v_data.get("per_doc") or {}
        overall_prev = v_data.get("overall") or {}
        compare_fields = list((overall_prev.get("per_field_f1") or {}).keys())
        if not compare_fields and per_doc:
            first_doc = next(iter(per_doc.values()))
            compare_fields = list((first_doc.get("fields") or {}).keys())

        for doc_entry in per_doc.values():
            aud_f1, aud_prec, aud_rec = _f1_from_counts(
                float(doc_entry["audited_tp"]),
                float(doc_entry["audited_fp"]),
                float(doc_entry["audited_fn"]),
            )
            doc_entry["audited_f1"] = aud_f1
            doc_entry["audited_precision"] = aud_prec
            doc_entry["audited_recall"] = aud_rec
            afc = doc_entry.get("audited_field_correct") or {}
            aft = doc_entry.get("audited_field_total") or {}
            doc_entry["audited_fields"] = {
                f: (
                    round(min(1.0, max(0.0, float(afc.get(f, 0)) / float(aft[f]))), 6)
                    if float(aft.get(f, 0)) > 0.0
                    else 1.0
                )
                for f in compare_fields
            }

        overall_aud = _aggregate_audited_doc_metrics(
            overall_prev.get("doc_ids") or doc_ids_all or list(per_doc.keys()),
            per_doc,
            compare_fields,
        )
        overall_prev.update(overall_aud)
        v_data["overall"] = overall_prev

        slices_dict = v_data.get("slices") or {}
        for slice_name, slice_docs in normalized_slices.items():
            if slice_name in slices_dict:
                slice_aud = _aggregate_audited_doc_metrics(slice_docs, per_doc, compare_fields)
                slices_dict[slice_name].update(slice_aud)

    if unmatched_audit_ids > 0:
        logger.warning(
            "Skipped %d reviewed audit item(s) whose audit_id did not match the key map or report.",
            unmatched_audit_ids,
        )

    total_flips = judge_no_flipped_to_yes + judge_yes_soft_flipped_to_no + unmatched_flipped_to_yes
    judge_agreement_rate = (
        round((judge_evaluated_reviewed - judge_evaluated_flips) / judge_evaluated_reviewed, 6)
        if judge_evaluated_reviewed > 0
        else 1.0
    )
    overall_agreement_rate = (
        round((total_reviewed - total_flips) / total_reviewed, 6)
        if total_reviewed > 0
        else 1.0
    )
    total_queue_items = resolved_stats.get(
        "total_items",
        len(resolved_key_map) if resolved_key_map else len(items_seq),
    )
    updated["audit_summary"] = {
        "total_reviewed": total_reviewed,
        "total_queue_items": total_queue_items,
        "soft_sample_rate": resolved_stats.get("soft_sample_rate"),
        "judge_yes_soft_total": resolved_stats.get("judge_yes_soft_total"),
        "judge_yes_soft_sampled": resolved_stats.get("judge_yes_soft_sampled"),
        "judge_no_reviewed": judge_no_reviewed,
        "judge_no_flipped_to_yes": judge_no_flipped_to_yes,
        "judge_yes_soft_reviewed": judge_yes_soft_reviewed,
        "judge_yes_soft_flipped_to_no": judge_yes_soft_flipped_to_no,
        "unmatched_reviewed": unmatched_reviewed,
        "unmatched_flipped_to_yes": unmatched_flipped_to_yes,
        "judge_evaluated_reviewed": judge_evaluated_reviewed,
        "judge_evaluated_flips": judge_evaluated_flips,
        "deterministic_no_reviewed": deterministic_no_reviewed,
        "deterministic_no_flipped_to_yes": deterministic_no_flipped_to_yes,
        "unmatched_audit_ids": unmatched_audit_ids,
        "judge_agreement_rate": judge_agreement_rate,
        "overall_agreement_rate": overall_agreement_rate,
    }
    return updated


def load_audit_verdicts_and_keys(
    verdicts_path: Path,
    key_path: Optional[Path] = None,
) -> tuple[Any, Optional[Dict[str, Dict[str, Any]]]]:
    """Load audit verdicts JSON and resolve companion ``.key.json`` (or explicit ``key_path``)."""
    v_path = Path(verdicts_path)
    raw = json.loads(v_path.read_text(encoding="utf-8"))
    key_map: Optional[Dict[str, Dict[str, Any]]] = None

    if key_path is not None:
        kp = Path(key_path)
        if not kp.is_file():
            raise FileNotFoundError(f"Audit key map file not found: {kp}")
        key_data = json.loads(kp.read_text(encoding="utf-8"))
        if isinstance(key_data, dict):
            key_map = key_data.get("key_map")
            if isinstance(raw, dict) and isinstance(key_data.get("stats"), dict):
                raw.setdefault("stats", dict(key_data["stats"]))
        if not key_map:
            raise ValueError(f"Audit key map file contains no 'key_map': {kp}")
        return raw, key_map

    if isinstance(raw, dict):
        key_map = raw.get("key_map") or raw.get("_audit_key_map")
    if not key_map:
        sibling_key = v_path.with_suffix(".key.json")
        if sibling_key.is_file():
            key_data = json.loads(sibling_key.read_text(encoding="utf-8"))
            if isinstance(key_data, dict):
                key_map = key_data.get("key_map")
                if isinstance(raw, dict) and isinstance(key_data.get("stats"), dict):
                    raw.setdefault("stats", dict(key_data["stats"]))
        else:
            raw_items = raw.get("items") if isinstance(raw, dict) else raw
            items_list = [it for it in (raw_items or []) if isinstance(it, dict)]
            if items_list and not all(_has_inline_locator(it) for it in items_list):
                raise FileNotFoundError(
                    f"Companion audit key map not found at {sibling_key}. "
                    "Keep the .key.json file alongside the verdicts or pass --audit-key <path>."
                )
    elif isinstance(raw, dict) and "stats" not in raw:
        sibling_key = v_path.with_suffix(".key.json")
        if sibling_key.is_file():
            key_data = json.loads(sibling_key.read_text(encoding="utf-8"))
            if isinstance(key_data, dict) and isinstance(key_data.get("stats"), dict):
                raw.setdefault("stats", dict(key_data["stats"]))
    return raw, key_map
