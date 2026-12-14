"""Domain-neutral ground-truth split synchronization helper."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from ae.core.storage.ground_truth import ID_COLUMNS
from ae.core.storage.splits import load_all_splits
from ae.core.utils import atomic_write_bytes, normalize_document_key


def _split_csv_raw_records(data: bytes) -> list[bytes]:
    """Split CSV bytes into exact raw record byte slices (header + rows)."""
    records: list[bytes] = []
    start = 0
    in_quotes = False
    i = 0
    n = len(data)
    while i < n:
        b = data[i]
        if b == 0x22:  # '"'
            if in_quotes and i + 1 < n and data[i + 1] == 0x22:
                i += 2
                continue
            in_quotes = not in_quotes
        elif not in_quotes and b == 0x0A:  # '\n'
            records.append(data[start : i + 1])
            start = i + 1
        i += 1
    if start < n:
        records.append(data[start:n])
    return records


def _serialize_csv_row(values: Sequence[str], lineterminator: str) -> bytes:
    """Serialize a single CSV row using standard quoting and target line terminator."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator=lineterminator)
    writer.writerow(values)
    return buf.getvalue().encode("utf-8")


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

    if any(s.strip().lower() == "test" for s in sync_splits):
        raise ValueError("Cannot include 'test' in sync_splits; test split must remain immutable.")

    all_splits = load_all_splits(splits_path, normalize_keys=True)
    sync_splits_lower = {s.strip().lower() for s in sync_splits}
    sync_doc_keys: set[str] = set()
    test_doc_keys: set[str] = set()
    for split_name, split_keys in all_splits.items():
        norm_split = split_name.strip().lower()
        if norm_split == "test":
            test_doc_keys.update(split_keys)
        if norm_split in sync_splits_lower:
            sync_doc_keys.update(split_keys)

    if not sync_doc_keys.isdisjoint(test_doc_keys):
        overlap = sorted(sync_doc_keys & test_doc_keys)
        raise RuntimeError(
            f"GT sync invariant violated: sync_splits overlap with test split for {overlap}"
        )

    raw_bytes = interim_gt_path.read_bytes()
    bom_bytes = b"\xef\xbb\xbf" if raw_bytes.startswith(b"\xef\xbb\xbf") else b""
    body_bytes = raw_bytes[len(bom_bytes) :]
    lineterminator = "\r\n" if b"\r\n" in body_bytes else "\n"

    raw_df = pd.read_csv(raw_gt_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    interim_df = pd.read_csv(
        interim_gt_path, dtype=str, keep_default_na=False, encoding="utf-8-sig"
    )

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
    raw_chunks = _split_csv_raw_records(body_bytes)
    header_chunk = (
        raw_chunks[0] if raw_chunks else _serialize_csv_row(target_columns, lineterminator)
    )
    non_blank_chunks = [c for c in raw_chunks[1:] if c.strip(b"\r\n") != b""]
    use_raw_chunks = len(non_blank_chunks) == len(interim_records)

    interim_sync_rows: list[dict[str, str]] = []
    interim_sync_by_doc: dict[str, list[dict[str, str]]] = {}
    for row in interim_records:
        doc_key = normalize_document_key(row.get(interim_id_col, ""))
        if doc_key in sync_doc_keys:
            interim_sync_rows.append(row)
            interim_sync_by_doc.setdefault(doc_key, []).append(row)

    test_rows_before = [
        row
        for row in interim_records
        if normalize_document_key(row.get(interim_id_col, "")) in test_doc_keys
    ]
    test_raw_before = (
        [
            non_blank_chunks[idx]
            for idx, row in enumerate(interim_records)
            if normalize_document_key(row.get(interim_id_col, "")) in test_doc_keys
        ]
        if use_raw_chunks
        else []
    )

    updated_doc_ids = sorted(
        doc_key
        for doc_key in sync_doc_keys
        if interim_sync_by_doc.get(doc_key, []) != raw_sync_by_doc.get(doc_key, [])
    )

    # Preserve non-synced rows byte-for-byte in their original positions while
    # filling synced slots in raw_df order (appending any overflow synced rows).
    new_records: list[dict[str, str]] = []
    new_chunks: list[bytes] = []
    raw_idx = 0
    last_sync_out_idx: int | None = None
    for idx, row in enumerate(interim_records):
        doc_key = normalize_document_key(row.get(interim_id_col, ""))
        if doc_key in sync_doc_keys:
            if raw_idx < len(raw_sync_rows):
                synced_row = raw_sync_rows[raw_idx]
                new_records.append(synced_row)
                new_chunks.append(
                    _serialize_csv_row([synced_row[col] for col in target_columns], lineterminator)
                )
                last_sync_out_idx = len(new_records)
                raw_idx += 1
        else:
            new_records.append(row)
            new_chunks.append(
                non_blank_chunks[idx]
                if use_raw_chunks
                else _serialize_csv_row([row[col] for col in target_columns], lineterminator)
            )

    if raw_idx < len(raw_sync_rows):
        remaining = raw_sync_rows[raw_idx:]
        remaining_chunks = [
            _serialize_csv_row([r[col] for col in target_columns], lineterminator)
            for r in remaining
        ]
        if last_sync_out_idx is not None:
            new_records[last_sync_out_idx:last_sync_out_idx] = remaining
            new_chunks[last_sync_out_idx:last_sync_out_idx] = remaining_chunks
        else:
            new_records.extend(remaining)
            new_chunks.extend(remaining_chunks)

    test_rows_after = [
        row
        for row in new_records
        if normalize_document_key(row.get(interim_id_col, "")) in test_doc_keys
    ]
    test_raw_after = (
        [
            new_chunks[idx]
            for idx, row in enumerate(new_records)
            if normalize_document_key(row.get(interim_id_col, "")) in test_doc_keys
        ]
        if use_raw_chunks
        else []
    )
    if test_rows_before != test_rows_after or (
        use_raw_chunks and test_raw_before != test_raw_after
    ):
        raise RuntimeError("GT sync invariant violated: test split rows changed!")

    new_df = pd.DataFrame(new_records, columns=target_columns)
    changed = not new_df.equals(interim_df)
    if changed:
        lt_bytes = lineterminator.encode("utf-8")
        assembled_parts: list[bytes] = [bom_bytes, header_chunk]
        if header_chunk and not header_chunk.endswith(b"\n") and new_chunks:
            assembled_parts.append(lt_bytes)
        for idx, chunk in enumerate(new_chunks):
            if idx > 0 and assembled_parts[-1] and not assembled_parts[-1].endswith(b"\n"):
                assembled_parts.append(lt_bytes)
            assembled_parts.append(chunk)
        atomic_write_bytes(interim_gt_path, b"".join(assembled_parts))

    preserved_rows_by_split: dict[str, int] = {}
    known_split_docs: set[str] = set()
    for split_name, split_keys in all_splits.items():
        known_split_docs.update(split_keys)
        if split_name.strip().lower() not in sync_splits_lower:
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
