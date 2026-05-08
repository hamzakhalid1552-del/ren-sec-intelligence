"""Pytest configuration: ensure src/ is importable when running tests directly."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `from ren_sec...` and `from tests.fixtures...` without an editable install.
_ROOT = Path(__file__).resolve().parent.parent
for path in (_ROOT, _ROOT / "src"):
    p = str(path)
    if p not in sys.path:
        sys.path.insert(0, p)
