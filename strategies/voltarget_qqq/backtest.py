"""Backtest entry point — Volatility-Target QQQ (v6.0.0, max 1.5x via QLD)."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_voltarget_backtest import leg_returns, load_data, main, simulate, target_exposure  # noqa: E402,F401

if __name__ == "__main__":
    main()
