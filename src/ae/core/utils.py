"""Utility functions for Adaptive Extractor."""

import json
import os
import tempfile
import threading
import weakref
from pathlib import Path
from typing import Any, Callable, Optional

DOC_FILE_LOCKS: "weakref.WeakValueDictionary[Path, threading.RLock]" = weakref.WeakValueDictionary()
_DOC_FILE_LOCKS_GUARD = threading.Lock()


def get_doc_file_lock(path: str | Path) -> threading.RLock:
    """Return a shared per-file reentrant lock for coordinating disk reads/writes."""
    resolved = Path(path).resolve()
    with _DOC_FILE_LOCKS_GUARD:
        lock = DOC_FILE_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            DOC_FILE_LOCKS[resolved] = lock
        return lock


def _write_temp_file(
    target: Path,
    content: str | bytes,
    *,
    mode: str,
    encoding: Optional[str] = None,
    fsync: bool = True,
) -> Path:
    """Create, populate, flush, and optionally fsync a sibling temp file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Optional[Path] = None
    try:
        kwargs: dict[str, Any] = {
            "mode": mode,
            "dir": str(target.parent),
            "prefix": f".{target.name}.",
            "suffix": ".tmp",
            "delete": False,
        }
        if encoding is not None:
            kwargs["encoding"] = encoding
        with tempfile.NamedTemporaryFile(**kwargs) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            if fsync:
                os.fsync(tmp_file.fileno())
        return tmp_path
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _write_temp_text(
    target: Path,
    content: str,
    *,
    encoding: str = "utf-8",
    fsync: bool = True,
) -> Path:
    """Create, populate, flush, and optionally fsync a sibling temp file."""
    return _write_temp_file(target, content, mode="w", encoding=encoding, fsync=fsync)


def _atomic_replace(tmp_path: Path, target: Path) -> Path:
    """Replace target with tmp_path, cleaning up tmp_path on failure."""
    try:
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def atomic_write_text(
    path: str | Path,
    content: str,
    *,
    encoding: str = "utf-8",
    fsync: bool = True,
) -> Path:
    """Atomically write text to disk via a sibling temp file + os.replace."""
    target = Path(path)
    tmp_path = _write_temp_text(target, content, encoding=encoding, fsync=fsync)
    return _atomic_replace(tmp_path, target)


def atomic_write_bytes(
    path: str | Path,
    content: bytes,
    *,
    fsync: bool = True,
) -> Path:
    """Atomically write raw bytes to disk via a sibling temp file + os.replace."""
    target = Path(path)
    tmp_path = _write_temp_file(target, content, mode="wb", fsync=fsync)
    return _atomic_replace(tmp_path, target)


def atomic_write_json(
    path: str | Path,
    data: Any,
    *,
    indent: Optional[int] = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    default: Optional[Callable[[Any], Any]] = None,
    encoding: str = "utf-8",
    fsync: bool = True,
) -> Path:
    """Serialize data to JSON first, then atomically write it to path."""
    serialized = json.dumps(
        data,
        indent=indent,
        ensure_ascii=ensure_ascii,
        sort_keys=sort_keys,
        default=default,
    )
    return atomic_write_text(path, serialized, encoding=encoding, fsync=fsync)


def atomic_write_text_with_sidecar(
    path: str | Path,
    content: str,
    sidecar_path: str | Path,
    sidecar_content: str,
    *,
    encoding: str = "utf-8",
    fsync: bool = True,
) -> tuple[Path, Path]:
    """Atomically write an artifact and its sidecar together, avoiding stale sidecars."""
    target = Path(path)
    side_target = Path(sidecar_path)
    art_tmp = _write_temp_text(target, content, encoding=encoding, fsync=fsync)
    side_tmp: Optional[Path] = None
    art_replaced = False
    try:
        side_tmp = _write_temp_text(side_target, sidecar_content, encoding=encoding, fsync=fsync)
        os.replace(art_tmp, target)
        art_replaced = True
        os.replace(side_tmp, side_target)
    except BaseException:
        for leftover in (art_tmp, side_tmp):
            if leftover is not None:
                try:
                    leftover.unlink(missing_ok=True)
                except OSError:
                    pass
        if art_replaced:
            try:
                side_target.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    return target, side_target


def json_safe_value(val: Any) -> Any:
    """Recursively convert BaseModel instances, collections, and Paths into JSON-safe values."""
    if val is None or isinstance(val, (str, int, float, bool)):
        return val
    if isinstance(val, Path):
        return str(val)
    dump = getattr(val, "model_dump", None)
    if callable(dump) and not isinstance(val, type):
        try:
            return json_safe_value(dump(mode="json"))
        except TypeError:
            return json_safe_value(dump())
    if isinstance(val, dict):
        return {str(k): json_safe_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [json_safe_value(v) for v in val]
    if isinstance(val, set):
        return [json_safe_value(v) for v in sorted(val, key=str)]
    return val


def normalize_document_key(doc_id: str) -> str:
    """Normalize a document key/ID by stripping, converting to lowercase,
    and removing common document extensions and suffixes.

    Args:
        doc_id: The document identifier or file path string.

    Returns:
        The normalized document key.
    """
    if not doc_id:
        return ""

    # If it is a path or has path-like separators, get the file name
    path = Path(doc_id)
    name = path.name

    # Just in case, lowercase and strip
    name = name.strip().lower()

    # Remove common extensions (just in case they are still in the stem)
    for ext in [".pdf", ".txt", ".doc", ".json", ".md"]:
        if name.endswith(ext):
            name = name[:-len(ext)]
            break

    # Remove common suffixes
    for suffix in [
        "_parsed",
        "_processed",
        "_result",
        "_extraction",
        "_extractions",
        "_ext",
    ]:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break

    return name.lower().strip()
