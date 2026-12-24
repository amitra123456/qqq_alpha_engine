"""Tests for Big Eight L1 Shield (Bear=0% + EMA 20/200 3-state recovery, no leverage)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from strategies.big8_5050.backtest import simulate_5050_overlay
from strategies.big8_l1.backtest import OUT, run
from strategies.big8_l1.production import run_production
from strategies.big8_l1.signals import compute_l1_signals, three_state_regime
from strategies.voltarget_qqq.backtest import load_data


@pytest.fixture(scope="module")
def result():
    return run()


def test_no_leverage_and_zero_in_bear(result) -> None:
    sig = result["signals"]
    assert sig["target_weight"].max() <= 1.0 + 1e-12
    assert sig["target_weight"].min() >= 0.0 - 1e-12
    bear_rows = sig[sig["state_code"] == -1]
    assert len(bear_rows) > 0
    assert (bear_rows["target_weight"] == 0.0).all()
    assert result["exposure"].max() <= 1.0 + 0.15


def test_three_state_transitions() -> None:
    # e_slow = e_rec_slow = 100
    # 0: BULL (ef=100, efr=100)
    # 1: enter BEAR (ef=97.4 < 97.5)
    # 2: stay BEAR (efr=99.5 <= 100)
    # 3: enter RECOVERY (efr=100.5 > 100, ef=98.5)
    # 4: fail RECOVERY -> BEAR (efr=98.4 < 98.5)
    # 5: re-enter RECOVERY (efr=101.0 > 100, ef=99.0)
    # 6: graduate RECOVERY -> BULL (ef=100.1 > 100)
    ef = np.array([100.0, 97.4, 98.0, 98.5, 98.5, 99.0, 100.1])
    es = np.full_like(ef, 100.0)
    efr = np.array([100.0, 96.0, 99.5, 100.5, 98.4, 101.0, 102.0])
    st = three_state_regime(ef, es, efr, es)
    expected = np.array([1, -1, -1, 2, -1, 2, 1], dtype=np.int8)
    assert np.array_equal(st, expected)


def test_zero_lookahead_truncation() -> None:
    df = load_data()
    base = compute_l1_signals(df["close"])
    for cut in ("2020-02-14", "2022-06-30"):
        shocked = df["close"].copy()
        mask = shocked.index > cut
        shocked.loc[mask] = shocked.loc[mask] * np.linspace(0.4, 2.2, int(mask.sum()))
        alt = compute_l1_signals(shocked)
        for col in ("ema_rec_fast", "ema_fast", "ema_slow", "state_code", "target_weight"):
            a = base.loc[:cut, col].to_numpy(dtype=np.float64)
            b = alt.loc[:cut, col].to_numpy(dtype=np.float64)
            assert np.array_equal(a, b), f"Lookahead mismatch in {col} at {cut}"


def test_costs_lower_returns(result) -> None:
    basket, sig, rf = result["basket"], result["signals"], result["df"]["rf"]
    n10 = simulate_5050_overlay(basket, sig, rf, cost_bps=10.0)[0]
    n30 = simulate_5050_overlay(basket, sig, rf, cost_bps=30.0)[0]
    assert n30.iloc[-1] < n10.iloc[-1]


def test_production_deadband_and_100pct_sum() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        hold = run_production(100000.0, current_fraction=0.80, prev_primary=1, as_of_override="2026-12-24", output_dir=out)
        assert hold["action"] == "HOLD_NO_TRADE"
        flip = run_production(100000.0, current_fraction=0.80, prev_primary=-1, as_of_override="2026-12-24", output_dir=out)
        assert flip["action"] == "REBALANCE_AT_NEXT_OPEN"
        assert flip["action_reason"] == "STATE_FLIP"
        assert len(flip["holdings"]) == 9
        assert abs(sum(h["target_weight_pct"] for h in flip["holdings"]) - 100.0) <= 0.05


def test_saved_outputs_and_headline_sanity(result) -> None:
    nav = result["nav"]
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / yrs) - 1.0
    max_dd = (nav / nav.cummax() - 1.0).min()
    assert 0.18 < cagr < 0.23
    assert -0.31 < max_dd < -0.23
    saved = pd.read_csv(OUT / "big8_l1_daily_nav.csv", index_col=0, parse_dates=True)
    assert len(saved) == len(nav)
    assert np.allclose(saved["big8_l1"].to_numpy(), nav.to_numpy(), rtol=1e-6)
