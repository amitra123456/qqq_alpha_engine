"""Tests for the Big Eight 50/50 Blend strategy (Weather 1.0x + F2_med EMA 50/200 +/-2.5%, no leverage)."""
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

from scripts.run_voltarget_backtest import load_data
from strategies.big8_5050.backtest import OUT, run, simulate_5050_overlay
from strategies.big8_5050.production import run_production
from strategies.big8_5050.signals import compute_f2_med_signals, schmitt_hysteresis


@pytest.fixture(scope="module")
def result():
    return run()


def test_no_leverage_cap(result) -> None:
    sig = result["signals"]
    assert sig["weather_target"].max() <= 1.0 + 1e-12
    assert sig["target_weight"].max() <= 1.0 + 1e-12
    assert sig["target_weight"].min() >= 0.0 - 1e-12
    assert result["exposure"].max() <= 1.0 + 0.15  # intraday/overnight drift only


def test_zero_lookahead_truncation() -> None:
    df = load_data()
    base = compute_f2_med_signals(df["close"])
    for cut in ("2020-02-14", "2022-06-30"):
        shocked = df["close"].copy()
        mask = shocked.index > cut
        shocked.loc[mask] = shocked.loc[mask] * np.linspace(0.4, 2.3, int(mask.sum()))
        alt = compute_f2_med_signals(shocked)
        for col in ("ema_fast", "ema_slow", "primary_state", "secondary_state", "target_weight"):
            a = base.loc[:cut, col].to_numpy(dtype=np.float64)
            b = alt.loc[:cut, col].to_numpy(dtype=np.float64)
            assert np.array_equal(a, b), f"Lookahead mismatch in {col} at cut {cut}"
        rv_a = base.loc[:cut, "realised_vol"].dropna().to_numpy(dtype=np.float64)
        rv_b = alt.loc[:cut, "realised_vol"].dropna().to_numpy(dtype=np.float64)
        assert np.array_equal(rv_a, rv_b), f"Lookahead mismatch in realised_vol at cut {cut}"


def test_schmitt_hysteresis_band() -> None:
    # ref constant at 100, band = +/-2.5% -> upper=102.5, lower=97.5 (avoid exact float64 100*(1+0.025) tie)
    val = np.array([101.0, 98.0, 97.51, 97.4, 99.0, 102.4, 102.49, 102.6, 100.0])
    ref = np.full_like(val, 100.0)
    st = schmitt_hysteresis(val, ref, band=0.025, initial_state=1)
    expected = np.array([1, 1, 1, -1, -1, -1, -1, 1, 1], dtype=np.int8)
    assert np.array_equal(st, expected)


def test_costs_lower_returns(result) -> None:
    basket, sig, rf = result["basket"], result["signals"], result["df"]["rf"]
    n10 = simulate_5050_overlay(basket, sig, rf, cost_bps=10.0)[0]
    n30 = simulate_5050_overlay(basket, sig, rf, cost_bps=30.0)[0]
    assert n30.iloc[-1] < n10.iloc[-1]


def test_rebalance_on_primary_flip_and_deadband() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        # Replay 2026-12-24 where primary_state = +1 and target ~= 0.8476
        hold = run_production(
            capital=100000.0,
            current_fraction=0.80,
            prev_primary=1,
            as_of_override="2026-12-24",
            output_dir=out,
        )
        assert hold["action"] == "HOLD_NO_TRADE"
        assert hold["action_reason"] == "WITHIN_DEADBAND"

        # Same small diff (< 0.08), but primary state flipped -> must trade
        flip = run_production(
            capital=100000.0,
            current_fraction=0.80,
            prev_primary=-1,
            as_of_override="2026-12-24",
            output_dir=out,
        )
        assert flip["action"] == "REBALANCE_AT_NEXT_OPEN"
        assert flip["action_reason"] == "PRIMARY_FLIP"

        # Same primary state, diff >= 0.08 -> must trade
        drift = run_production(
            capital=100000.0,
            current_fraction=0.70,
            prev_primary=1,
            as_of_override="2026-12-24",
            output_dir=out,
        )
        assert drift["action"] == "REBALANCE_AT_NEXT_OPEN"
        assert drift["action_reason"] == "DEADBAND"


def test_production_holdings_sum_to_100pct() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        res = run_production(
            capital=100000.0,
            current_fraction=None,
            as_of_override="2026-12-24",
            output_dir=out,
        )
        holdings = res["holdings"]
        stocks = [h for h in holdings if h["role"] == "STOCK"]
        tbills = [h for h in holdings if h["role"] == "TBILL"]
        assert len(stocks) == 8
        assert len(tbills) == 1
        assert tbills[0]["symbol"] in ("SGOV", "BIL")
        assert all(h["target_dollars"] >= 0.0 for h in holdings)
        assert abs(sum(h["target_weight_pct"] for h in holdings) - 100.0) <= 0.05
        assert abs(sum(h["target_dollars"] for h in holdings) - 100000.0) <= 1.0


def test_saved_outputs_and_headline_sanity(result) -> None:
    nav = result["nav"]
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1.0 / yrs) - 1.0
    max_dd = (nav / nav.cummax() - 1.0).min()
    assert 0.18 < cagr < 0.23
    assert -0.32 < max_dd < -0.24

    daily_path = OUT / "big8_5050_daily_nav.csv"
    assert daily_path.exists()
    saved = pd.read_csv(daily_path, index_col=0, parse_dates=True)
    assert len(saved) == len(nav)
    assert np.allclose(saved["big8_5050"].to_numpy(), nav.to_numpy(), rtol=1e-6)
