"""Domain-agnostic normalization helpers for missing values and scalar numeric text."""

from __future__ import annotations

import math
from typing import Any

# Canonical missing-value tokens accepted at schema/GT/LLM boundaries.
# The canonical representation inside the system remains ``None``.
_MISSING_VALUE_MARKERS = frozenset({"nan", "n/a", "null"})


def is_missing_value_marker(value: Any) -> bool:
    """Return True for ``None``, float NaN, empty/whitespace strings, or NA markers.

    Recognized string markers (case-insensitive, surrounding whitespace ignored):
    ``"NaN"``, ``"N/A"``, ``"null"`` and the empty string. ``None`` is the canonical
    representation for all of them.
    """
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str):
        stripped = value.strip()
        return stripped == "" or stripped.casefold() in _MISSING_VALUE_MARKERS
    return False


def normalize_missing_value(value: Any) -> Any:
    """Normalize missing-value sentinels to ``None`` while preserving all other values."""
    if isinstance(value, str):
        return None if is_missing_value_marker(value) else value
    if isinstance(value, float) and math.isnan(value):
        return None
    return value
