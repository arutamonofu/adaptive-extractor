"""Process-global lock serializing PyMuPDF (MuPDF) operations.

PyMuPDF is not thread-safe because MuPDF keeps global C state (``fz_context``,
font caches, etc.). This leaf module intentionally has no imports from
``ae.ingestion.parsers.gemini.stages`` or ``rdkit`` so every stage can import it
without creating cycles.
"""

from __future__ import annotations

import threading

FITZ_LOCK = threading.RLock()

__all__ = ["FITZ_LOCK"]
