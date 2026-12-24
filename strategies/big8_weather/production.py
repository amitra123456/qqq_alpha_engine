"""Daily signal & order ticket entry point — Big Eight Weather Plan (no leverage, max 1.0x)."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_production_big8 import drifted_weights, main, run_production  # noqa: E402,F401

if __name__ == "__main__":
    main()
