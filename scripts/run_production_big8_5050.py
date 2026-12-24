"""Backward-compatible entry point delegating to strategies/big8_5050/production.py."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from strategies.big8_5050.production import main, run_production  # noqa: E402,F401

if __name__ == "__main__":
    main()
