"""Ensure project root is on sys.path for multipage scripts."""

from __future__ import annotations

import sys
from pathlib import Path


def ensure_project_root() -> Path:
    """Insert repository root onto sys.path and return it."""
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root
