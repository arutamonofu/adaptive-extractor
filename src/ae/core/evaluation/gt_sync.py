"""Domain-neutral ground-truth split synchronization helper."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from ae.core.storage.ground_truth import ID_COLUMNS
from ae.core.storage.splits import load_all_splits
from ae.core.utils import normalize_document_key


def _find_id_column(df: pd.DataFrame, csv_path: Path) -> str:
    """Identify the document ID column case-insensitively."""
    lower_to_orig = {str(col).strip().lower(): str(col) for col in df.columns}
    for candidate in ID_COLUMNS:
        if candidate in lower_to_orig:
            return lower_to_orig[candidate]
    raise ValueError(
        f"No valid document ID column found in {csv_path}. "
        f"Expected one of {ID_COLUMNS}, found {list(df.columns)}"
    )


def _hash_rows(rows: list[dict[str, str]], columns: Sequence[str]) -> str:
    """Compute a deterministic SHA256 digest over ordered rows."""
    canonical = [[row.get(col, "") for col in columns] for row in rows]
    payload = json.dumps(canonical, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def sync_interim_gt_splits(
    raw_gt_path: Path,
    interim_gt_path: Path,
    splits_path: Path,
    sync_splits: tuple[str, ...] = ("train", "val"),
) -> dict[str, Any]:
    """Synchronize selected splits in an interim GT CSV from a raw GT CSV.

    Updates rows belonging ONLY to ``sync_splits`` using ``raw_gt_path``, while
    preserving ``test`` and all other non-synced rows verbatim from
    ``interim_gt_path``.

    Args:
        raw_gt_path: Source ground truth CSV path.
        interim_gt_path: Target interim ground truth CSV path to update.
        splits_path: JSON file defining dataset splits.
        sync_splits: Split names whose documents should be synced from raw GT.

    Returns:
        Summary dictionary describing what changed and verifying non-synced
        (including ``test``) row invariance.
    """
    raw_gt_path = Path(raw_gt_path)
    interim_gt_path = Path(interim_gt_path)
    splits_path = Path(splits_path)

    for required_path in (raw_gt_path, interim_gt_path, splits_path):
        if not required_path.exists():
            raise FileNotFoundError(f"Required GT sync file not found: {required_path}")

    all_splits = load_all_splits(splits_path, normalize_keys=True)
    sync_doc_keys: set[str] = set()
    for split_name in sync_splits:
        if split_name in all_splits:
            sync_doc_keys.update(all_splits[split_name])
        elif split_name.strip().lower() in all_splits:
            sync_doc_keys.update(all_splits[split_name.strip().lower()])

    raw_bytes = interim_gt_path.read_bytes()
    lineterminator = "\r\n" if b"\r\n" in raw_bytes else "\n"

    raw_df = pd.read_csv(raw_gt_path, dtype=str, keep_default_na=False)
    interim_df = pd.read_csv(interim_gt_path, dtype=str, keep_default_na=False)

    raw_id_col = _find_id_column(raw_df, raw_gt_path)
    interim_id_col = _find_id_column(interim_df, interim_gt_path)

    target_columns = [str(col) for col in interim_df.columns]
    raw_col_by_lower = {str(col).strip().lower(): str(col) for col in raw_df.columns}

    def _align_raw_row(raw_row: dict[str, Any]) -> dict[str, str]:
        aligned: dict[str, str] = {}
        for col in target_columns:
            if col in raw_row:
                aligned[col] = str(raw_row[col])
            else:
                matched_raw = raw_col_by_lower.get(col.strip().lower())
                aligned[col] = str(raw_row[matched_raw]) if matched_raw is not None else ""
        return aligned

    raw_sync_rows: list[dict[str, str]] = []
    raw_sync_by_doc: dict[str, list[dict[str, str]]] = {}
    for raw_row in raw_df.to_dict(orient="records"):
        doc_key = normalize_document_key(str(raw_row.get(raw_id_col, "")))
        if doc_key in sync_doc_keys:
            aligned = _align_raw_row(raw_row)
            raw_sync_rows.append(aligned)
            raw_sync_by_doc.setdefault(doc_key, []).append(aligned)

    interim_records = [
        {str(k): str(v) for k, v in row.items()}
        for row in interim_df.to_dict(orient="records")
    ]
    interim_sync_rows: list[dict[str, str]] = []
    interim_sync_by_doc: dict[str, list[dict[str, str]]] = {}
    for row in interim_records:
        doc_key = normalize_document_key(row.get(interim_id_col, ""))
        if doc_key in sync_doc_keys:
            interim_sync_rows.append(row)
            interim_sync_by_doc.setdefault(doc_key, []).append(row)

    test_doc_keys = all_splits.get("test", set())
    test_rows_before = [
        row
        for row in interim_records
        if normalize_document_key(row.get(interim_id_col, "")) in test_doc_keys
    ]

    updated_doc_ids = sorted(
        doc_key
        for doc_key in sync_doc_keys
        if interim_sync_by_doc.get(doc_key, []) != raw_sync_by_doc.get(doc_key, [])
    )

    # Preserve non-synced rows verbatim in their original positions while
    # filling synced slots in raw_df order (appending any overflow synced rows).
    new_records: list[dict[str, str]] = []
    raw_idx = 0
    last_sync_out_idx: int | None = None
    for row in interim_records:
        doc_key = normalize_document_key(row.get(interim_id_col, ""))
        if doc_key in sync_doc_keys:
            if raw_idx < len(raw_sync_rows):
                new_records.append(raw_sync_rows[raw_idx])
                last_sync_out_idx = len(new_records)
                raw_idx += 1
        else:
            new_records.append(row)

    if raw_idx < len(raw_sync_rows):
        remaining = raw_sync_rows[raw_idx:]
        if last_sync_out_idx is not None:
            new_records[last_sync_out_idx:last_sync_out_idx] = remaining
        else:
            new_records.extend(remaining)

    test_rows_after = [
        row
        for row in new_records
        if normalize_document_key(row.get(interim_id_col, "")) in test_doc_keys
    ]
    if test_rows_before != test_rows_after:
        raise RuntimeError("GT sync invariant violated: test split rows changed!")

    new_df = pd.DataFrame(new_records, columns=target_columns)
    changed = not new_df.equals(interim_df)
    if changed:
        new_df.to_csv(interim_gt_path, index=False, lineterminator=lineterminator)

    preserved_rows_by_split: dict[str, int] = {}
    known_split_docs: set[str] = set()
    for split_name, split_keys in all_splits.items():
        known_split_docs.update(split_keys)
        if split_name not in sync_splits:
            preserved_rows_by_split[split_name] = sum(
                1
                for row in new_records
                if normalize_document_key(row.get(interim_id_col, "")) in split_keys
            )
    preserved_rows_by_split["other"] = sum(
        1
        for row in new_records
        if normalize_document_key(row.get(interim_id_col, "")) not in known_split_docs
    )

    return {
        "updated": changed,
        "sync_splits": list(sync_splits),
        "synced_doc_ids": sorted(sync_doc_keys),
        "updated_doc_ids": updated_doc_ids,
        "synced_rows_before": len(interim_sync_rows),
        "synced_rows_after": len(raw_sync_rows),
        "preserved_rows_by_split": preserved_rows_by_split,
        "total_rows_before": len(interim_records),
        "total_rows_after": len(new_records),
        "test_rows_count": len(test_rows_after),
        "test_rows_sha256": _hash_rows(test_rows_after, target_columns),
    }
