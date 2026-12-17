"""Domain-independent artifact validation status contract.

The contract is intentionally free of any domain-specific semantics.  Ingestion
stages can describe validation problems (invalid values, verification
mismatches, overridden values, etc.) using generic machine-readable entries,
while extraction consumers only need to know how to format and carry them into
LLM prompts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

ARTIFACT_STATUS_FILENAME = "visual_entity_status.json"
ARTIFACT_STATUS_SCHEMA_VERSION = 1

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_WHITESPACE_RE = re.compile(r"\s+")


class ArtifactStatusEntry(BaseModel):
    """One problematic artifact/entity status entry."""

    model_config = ConfigDict(extra="ignore")

    visual_id: Optional[str] = Field(default=None, description="Artifact / visual identifier")
    element_id: Optional[str] = Field(default=None, description="Optional panel / element id")
    entity_id: str = Field(description="Entity identifier inside the artifact")
    valid: bool = Field(default=True, description="Whether the entity value passed validation")
    mismatch: bool = Field(default=False, description="Whether verification detected a mismatch")
    code: str = Field(
        default="validation_warning", description="Short machine-readable defect code"
    )
    detail: Optional[str] = Field(default=None, description="Concise diagnostic detail")

    @property
    def is_problematic(self) -> bool:
        """Return True when the entry represents a warning/failure worth surfacing."""
        if not self.valid or self.mismatch:
            return True
        code = (self.code or "").strip().lower()
        return bool(code) and code not in {"ok", "valid", "verified", "verified_exact"}


class ArtifactStatusRegistry(BaseModel):
    """Document-level registry of problematic artifact statuses."""

    model_config = ConfigDict(extra="ignore")

    schema_version: int = ARTIFACT_STATUS_SCHEMA_VERSION
    doc_id: Optional[str] = None
    entries: list[ArtifactStatusEntry] = Field(default_factory=list)

    def problematic_entries(self) -> list[ArtifactStatusEntry]:
        return [entry for entry in self.entries if entry.is_problematic]


def _clean_detail(detail: Optional[str], *, max_chars: int = 240) -> Optional[str]:
    if detail is None:
        return None
    text = _HTML_COMMENT_RE.sub("", str(detail))
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if not text:
        return None
    if len(text) > max_chars:
        text = text[: max(0, max_chars - 1)].rstrip() + "…"
    return text


def _entry_from_any(
    value: ArtifactStatusEntry | dict[str, Any] | Any,
) -> Optional[ArtifactStatusEntry]:
    if isinstance(value, ArtifactStatusEntry):
        return value
    if isinstance(value, dict):
        try:
            return ArtifactStatusEntry.model_validate(value)
        except Exception:
            return None
    if hasattr(value, "model_dump"):
        try:
            return ArtifactStatusEntry.model_validate(value.model_dump(mode="python"))
        except Exception:
            return None
    return None


def _merge_entry(old: ArtifactStatusEntry, new: ArtifactStatusEntry) -> ArtifactStatusEntry:
    valid = old.valid and new.valid
    mismatch = old.mismatch or new.mismatch
    code = old.code
    if new.code:
        if old.valid and not new.valid:
            code = new.code
        elif not old.mismatch and new.mismatch:
            code = new.code
        elif old.code in {"", "validation_warning"} and new.code:
            code = new.code
    detail = new.detail or old.detail
    if new.detail and old.detail and len(new.detail) > len(old.detail):
        detail = new.detail
    return ArtifactStatusEntry(
        visual_id=new.visual_id or old.visual_id,
        element_id=new.element_id or old.element_id,
        entity_id=(new.entity_id or old.entity_id or "").strip(),
        valid=valid,
        mismatch=mismatch,
        code=code or new.code or old.code or "validation_warning",
        detail=detail,
    )


def normalize_artifact_statuses(
    values: Iterable[ArtifactStatusEntry | dict[str, Any] | Any],
) -> list[ArtifactStatusEntry]:
    """Normalize, filter to problematic entries, deduplicate and merge flags.

    Order is preserved by first appearance. Later entries for the same
    ``(visual_id, element_id, entity_id)`` merge conservatively: ``valid=False``
    and ``mismatch=True`` dominate.
    """

    result: list[ArtifactStatusEntry] = []
    index_by_key: dict[tuple[str, str, str], int] = {}
    for raw in values or []:
        entry = _entry_from_any(raw)
        if entry is None:
            continue
        entity_id = str(entry.entity_id or "").strip()
        if not entity_id:
            continue
        entry = entry.model_copy(
            update={
                "entity_id": entity_id,
                "visual_id": (str(entry.visual_id).strip() if entry.visual_id else None),
                "element_id": (str(entry.element_id).strip() if entry.element_id else None),
                "code": str(entry.code or "validation_warning").strip() or "validation_warning",
                "detail": _clean_detail(entry.detail),
            }
        )
        if not entry.is_problematic:
            continue
        key = (
            entry.visual_id or "",
            entry.element_id or "",
            entity_id.casefold(),
        )
        if key in index_by_key:
            pos = index_by_key[key]
            result[pos] = _merge_entry(result[pos], entry)
        else:
            index_by_key[key] = len(result)
            result.append(entry)
    return result


def merge_artifact_status_entries(
    *groups: Iterable[ArtifactStatusEntry | dict[str, Any] | Any],
) -> list[ArtifactStatusEntry]:
    merged: list[Any] = []
    for group in groups:
        if group is None:
            continue
        merged.extend(group)
    return normalize_artifact_statuses(merged)


def filter_artifact_statuses_for_document(
    entries: Iterable[ArtifactStatusEntry | dict[str, Any]],
    document_text: str,
) -> list[ArtifactStatusEntry]:
    """Drop stale entries whose visual-scoped entity is absent from the document."""

    normalized = normalize_artifact_statuses(entries)
    if not document_text:
        return normalized
    stripped = _HTML_COMMENT_RE.sub("", document_text)
    haystack = stripped.casefold()
    filtered: list[ArtifactStatusEntry] = []
    for entry in normalized:
        if entry.visual_id:
            entity = entry.entity_id.casefold()
            if entity and entity not in haystack:
                continue
        filtered.append(entry)
    return filtered


def _format_bool(value: bool) -> str:
    return "true" if value else "false"


def format_artifact_status_block(
    entries: Iterable[ArtifactStatusEntry | dict[str, Any]],
    *,
    max_entries: int = 25,
    header: str = "ARTIFACT VALIDATION WARNINGS (structured):",
) -> str:
    """Format compact structured warnings for inclusion in an LLM prompt."""

    normalized = normalize_artifact_statuses(entries)
    if not normalized:
        return ""
    limit = max(1, int(max_entries))
    shown = normalized[:limit]
    lines = [header]
    for entry in shown:
        parts = ["artifact=" + (entry.visual_id or "document")]
        if entry.element_id:
            parts.append("element=" + entry.element_id)
        parts.append("entity=" + entry.entity_id)
        parts.append("valid=" + _format_bool(entry.valid))
        parts.append("mismatch=" + _format_bool(entry.mismatch))
        parts.append("code=" + entry.code)
        if entry.detail:
            parts.append("detail=" + entry.detail)
        lines.append("- " + " ".join(parts))
    hidden = len(normalized) - len(shown)
    if hidden > 0:
        lines.append(f"- ... (+{hidden} more warning(s) omitted)")
    return "\n".join(lines)


def load_artifact_status_registry(path: Path | str) -> Optional[ArtifactStatusRegistry]:
    """Load a status registry from JSON; return None when missing/invalid."""

    try:
        p = Path(path)
        if not p.exists() or p.stat().st_size == 0:
            return None
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            data = {"entries": data}
        if not isinstance(data, dict):
            return None
        registry = ArtifactStatusRegistry.model_validate(data)
        registry.entries = normalize_artifact_statuses(registry.entries)
        return registry
    except Exception:
        return None


def save_artifact_status_registry(
    path: Path | str,
    entries: Sequence[ArtifactStatusEntry | dict[str, Any] | Any],
    *,
    doc_id: Optional[str] = None,
) -> ArtifactStatusRegistry:
    """Atomically write a normalized registry JSON document."""

    from ae.core.utils import atomic_write_json

    registry = ArtifactStatusRegistry(
        doc_id=doc_id,
        entries=normalize_artifact_statuses(entries),
    )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(target, registry.model_dump(mode="json"), indent=2, ensure_ascii=False)
    return registry
