"""Thread-safe shared py2opsin execution and bounded LRU cache helpers."""

from __future__ import annotations

import inspect
import os
import shutil
import tempfile
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, MutableMapping, Optional, Sequence, Tuple

DEFAULT_OPSIN_TIMEOUT_S = 30.0
DEFAULT_OPSIN_SEMAPHORE = threading.Semaphore(2)
_PATH_LOCK = threading.Lock()


@dataclass
class OpsinBatchResult:
    """Outcome of resolving a batch of IUPAC names via py2opsin and LRU caches."""

    cached_hits: Dict[Any, Any] = field(default_factory=dict)
    cached_errors: Dict[Any, str] = field(default_factory=dict)
    fresh_results: Dict[Any, Any] = field(default_factory=dict)
    parse_errors: Dict[Any, str] = field(default_factory=dict)
    io_errors: Dict[Any, str] = field(default_factory=dict)
    unavailable_reason: Optional[str] = None


def ensure_java_in_path(
    *,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
    home_fn: Callable[[], Path] = Path.home,
) -> Optional[str]:
    """Ensure a Java runtime is discoverable in PATH before calling py2opsin."""
    java_exe = which_fn("java")
    if java_exe:
        return java_exe

    home_dir = home_fn()
    candidates = [
        home_dir / ".local" / "bin" / "java",
        home_dir / ".local" / "opt" / "temurin-jre" / "bin" / "java",
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            bin_dir = str(candidate.parent)
            with _PATH_LOCK:
                cur_path = os.environ.get("PATH", "")
                path_parts = cur_path.split(os.pathsep) if cur_path else []
                if bin_dir not in path_parts:
                    os.environ["PATH"] = (
                        f"{bin_dir}{os.pathsep}{cur_path}" if cur_path else bin_dir
                    )
            java_exe = which_fn("java")
            if java_exe:
                return java_exe
    return None


def invoke_py2opsin_with_timeout(
    py2opsin_fn: Any,
    names: Sequence[str],
    *,
    tmp_fpath: str,
    timeout_s: float,
    wildcard_radicals: Optional[bool] = None,
    semaphore: Optional[threading.Semaphore] = None,
) -> Any:
    """Run py2opsin in a daemon thread with timeout; worker owns tmp_fpath & semaphore cleanup."""
    result_box: Dict[str, Any] = {}
    exc_box: List[BaseException] = []
    name_list = list(names)

    def _worker() -> None:
        try:
            try:
                if wildcard_radicals is not None:
                    result_box["value"] = py2opsin_fn(
                        name_list,
                        allow_radicals=wildcard_radicals,
                        wildcard_radicals=wildcard_radicals,
                        tmp_fpath=tmp_fpath,
                    )
                else:
                    result_box["value"] = py2opsin_fn(name_list, tmp_fpath=tmp_fpath)
            except TypeError:
                try:
                    result_box["value"] = py2opsin_fn(name_list, tmp_fpath=tmp_fpath)
                except TypeError:
                    result_box["value"] = py2opsin_fn(name_list)
        except BaseException as exc:
            exc_box.append(exc)
        finally:
            # Only the worker owns unlinking tmp_fpath and releasing semaphore so TimeoutError never
            # races py2opsin.
            if tmp_fpath:
                try:
                    Path(tmp_fpath).unlink(missing_ok=True)
                except Exception:
                    pass
            if semaphore is not None:
                semaphore.release()

    t = threading.Thread(target=_worker, daemon=True)
    try:
        t.start()
    except Exception:
        if tmp_fpath:
            try:
                Path(tmp_fpath).unlink(missing_ok=True)
            except Exception:
                pass
        if semaphore is not None:
            semaphore.release()
        raise

    t.join(timeout=max(0.01, float(timeout_s)))
    if t.is_alive():
        raise TimeoutError(f"OPSIN conversion timed out after {timeout_s:.1f}s")
    if exc_box:
        raise exc_box[0]
    return result_box.get("value")


def lru_cache_get(cache: MutableMapping[Any, Any], key: Any) -> Tuple[bool, Any]:
    """Fetch ``key`` from an OrderedDict/dict cache, refreshing LRU order."""
    if key not in cache:
        return False, None
    if hasattr(cache, "move_to_end"):
        cache.move_to_end(key)
    return True, cache[key]


def lru_cache_put(
    cache: MutableMapping[Any, Any],
    key: Any,
    value: Any,
    *,
    max_size: int,
) -> None:
    """Insert/update ``key`` in an OrderedDict/dict cache with bounded eviction."""
    if max_size <= 0:
        cache.clear()
        return
    cache[key] = value
    if hasattr(cache, "move_to_end"):
        cache.move_to_end(key)
    while len(cache) > max_size:
        if isinstance(cache, OrderedDict):
            cache.popitem(last=False)
        else:
            cache.pop(next(iter(cache)))


def resolve_names_via_py2opsin(
    keys_and_names: Sequence[Tuple[Any, str]],
    *,
    cache: MutableMapping[Any, Any],
    cache_lock: threading.Lock,
    max_cache_size: int,
    negative_cache: Optional[MutableMapping[Any, str]] = None,
    max_negative_cache_size: int = 2048,
    cache_none_on_miss: bool = False,
    timeout_s: float = DEFAULT_OPSIN_TIMEOUT_S,
    semaphore: Optional[threading.Semaphore] = None,
    wildcard_radicals: Optional[bool] = None,
    which_fn: Callable[[str], Optional[str]] = shutil.which,
    home_fn: Callable[[], Path] = Path.home,
    tmp_prefix: str = "ae_py2opsin_",
    postprocess_smiles: Optional[Callable[[str], Tuple[Optional[str], Optional[str]]]] = None,
    ensure_java_fn: Optional[Callable[[], Optional[str]]] = None,
    invoke_fn: Optional[Callable[..., Any]] = None,
) -> OpsinBatchResult:
    """Resolve IUPAC names via py2opsin with bounded LRU caching and safe temp cleanup."""
    out = OpsinBatchResult()
    uncached: List[Tuple[Any, str]] = []
    seen_keys: set[Any] = set()

    with cache_lock:
        for cache_key, name in keys_and_names:
            hit, val = lru_cache_get(cache, cache_key)
            if hit:
                out.cached_hits[cache_key] = val
                continue
            if negative_cache is not None:
                neg_hit, err_msg = lru_cache_get(negative_cache, cache_key)
                if neg_hit:
                    out.cached_errors[cache_key] = err_msg
                    continue
            if cache_key not in seen_keys:
                seen_keys.add(cache_key)
                uncached.append((cache_key, name))

    if not uncached:
        return out

    uncached_names = [name for _, name in uncached]
    java_ok = (
        ensure_java_fn()
        if ensure_java_fn is not None
        else ensure_java_in_path(which_fn=which_fn, home_fn=home_fn)
    )
    if not java_ok:
        out.unavailable_reason = "java binary not found in PATH"
        msg = "Java runtime ('java') not found in PATH; py2opsin requires Java."
        for cache_key, _ in uncached:
            out.io_errors[cache_key] = msg
        return out

    try:
        from py2opsin import py2opsin as py2opsin_fn
    except ImportError as exc:
        out.unavailable_reason = "py2opsin package is not installed"
        msg = f"py2opsin is required for IUPAC resolution: {exc}"
        for cache_key, _ in uncached:
            out.io_errors[cache_key] = msg
        return out

    sem = semaphore or DEFAULT_OPSIN_SEMAPHORE
    raw_results: Any = None
    io_error_msg: Optional[str] = None
    tmp_fpath: Optional[str] = None
    worker_invoked = False
    worker_owns_sem = False

    sem.acquire()
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+",
            suffix=".txt",
            prefix=tmp_prefix,
            delete=False,
            encoding="utf-8",
        ) as tmp_file:
            tmp_fpath = tmp_file.name
        if invoke_fn is not None:
            try:
                accepts_sem = "semaphore" in inspect.signature(invoke_fn).parameters
            except (TypeError, ValueError):
                accepts_sem = False
            worker_invoked = True
            if accepts_sem:
                worker_owns_sem = True
                raw_results = invoke_fn(
                    py2opsin_fn, uncached_names, tmp_fpath, timeout_s, semaphore=sem
                )
            else:
                raw_results = invoke_fn(py2opsin_fn, uncached_names, tmp_fpath, timeout_s)
        else:
            worker_invoked = True
            worker_owns_sem = True
            raw_results = invoke_py2opsin_with_timeout(
                py2opsin_fn,
                uncached_names,
                tmp_fpath=tmp_fpath,
                timeout_s=timeout_s,
                wildcard_radicals=wildcard_radicals,
                semaphore=sem,
            )
    except Exception as exc:
        io_error_msg = f"OPSIN conversion failed: {exc}"
    finally:
        if tmp_fpath is not None and not worker_invoked:
            try:
                Path(tmp_fpath).unlink(missing_ok=True)
            except Exception:
                pass
        if not worker_owns_sem:
            sem.release()

    if io_error_msg is not None:
        for cache_key, _ in uncached:
            out.io_errors[cache_key] = io_error_msg
        return out

    if isinstance(raw_results, bool) or not isinstance(raw_results, (str, list, tuple)):
        for cache_key, _ in uncached:
            out.io_errors[cache_key] = "OPSIN conversion failed: subprocess/I/O error"
        return out

    if isinstance(raw_results, str):
        raw_list: List[Optional[str]] = [raw_results]
    else:
        raw_list = list(raw_results)

    if len(raw_list) != len(uncached):
        for cache_key, _ in uncached:
            out.io_errors[cache_key] = (
                f"OPSIN conversion failed: length mismatch "
                f"(expected {len(uncached)}, got {len(raw_list)})"
            )
        return out

    for idx, (cache_key, _name) in enumerate(uncached):
        raw_smi = raw_list[idx]
        smi = str(raw_smi).strip() if raw_smi else ""
        if not smi:
            out.parse_errors[cache_key] = "OPSIN could not parse IUPAC name"
            if cache_none_on_miss:
                out.fresh_results[cache_key] = None
            continue
        if postprocess_smiles is not None:
            processed, err = postprocess_smiles(smi)
            if processed is None:
                out.parse_errors[cache_key] = err or f"Invalid SMILES from OPSIN: {smi!r}"
                if cache_none_on_miss:
                    out.fresh_results[cache_key] = None
                continue
            smi = processed
        out.fresh_results[cache_key] = smi

    if out.fresh_results or out.parse_errors:
        with cache_lock:
            for cache_key, val in out.fresh_results.items():
                if val is not None and negative_cache is not None:
                    negative_cache.pop(cache_key, None)
                lru_cache_put(cache, cache_key, val, max_size=max_cache_size)
            if negative_cache is not None:
                for cache_key, err_msg in out.parse_errors.items():
                    lru_cache_put(
                        negative_cache,
                        cache_key,
                        err_msg,
                        max_size=max_negative_cache_size,
                    )

    return out
