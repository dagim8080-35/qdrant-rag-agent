"""Ensure qdrant_rag/ is importable whether pytest runs from the workspace root or qdrant_rag/."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
