"""Backtest entry point — Big Eight Weather Plan (no leverage, max 1.0x)."""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_big8_backtest import (  # noqa: E402,F401
    CAL_START,
    COST_BPS,
    DEADBAND,
    LOOKBACK,
    START,
    TARGET_VOL,
    TOP_N,
    build_basket,
    main,
    qqq_vol,
    run,
    simulate_overlay,
)

if __name__ == "__main__":
    main()
