"""
Fixed-Amount & Periodic DCA Contribution Schedule Analysis
==========================================================
Evaluates all 4 strategies strictly causally (Close[t-1] -> Open[t], 10 bps cost,
prior-day DTB3 T-bill cash) over 2011-02-01 -> 2026-12-24:
  - Big Eight 50/50 (1.0x)  -> strategies/big8_5050/
  - Big Eight Weather (1.0x) -> strategies/big8_weather/
  - Vol-Target QQQ (1.5x)   -> strategies/voltarget_qqq/
  - QQQ Buy & Hold

Schedules tested (11 total):
  Lump Sum Only ($initial, $0/yr)
  + Fixed yearly ($annual/yr) distributed over:
    1w, 2w, 3w, 4w, 1m, 2m, 3m, 4m, 6m, 12m

Modes:
  1. Steady-Savings End-of-Period DCA (Primary): deposits pro-rated accrued dollars
     (`annual * elapsed_days / 365.25`) on each scheduled date.
  2. Accruing-in-T-Bills Waiting-Cost Check: investor earns `$annual/365.25` per day
     into a DTB3 T-bill sweep account and deploys every `1w..12m`; terminal wealth
     includes any uninvested sweep cash remaining at the end.
  3. Rolling 5-Year DCA Windows (monthly starts 2011-02..2021-12).

Outputs (data/outputs/):
  dca_schedule_comparison.csv
  dca_schedule_summary.json
  dca_schedule_comparison.png
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["text.parse_math"] = False
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.big8_data import load_lineups
from strategies.big8_5050.signals import compute_f2_med_signals
from strategies.big8_weather.backtest import (
    CAL_START,
    COST_BPS,
    DEADBAND as WEATHER_DEADBAND,
    LOOKBACK,
    START,
    TARGET_VOL,
    TOP_N,
    build_basket,
    qqq_vol,
)
from strategies.voltarget_qqq.backtest import leg_returns, load_data, target_exposure

OUT = PROJECT_ROOT / "data" / "outputs"
ARTIFACT_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\4280d598-e8cb-40ef-84c8-11460581ef80")

SCHEDULES: List[Tuple[str, Optional[str], int]] = [
    ("Lump Sum", None, 0),
    ("1w", "weeks", 1),
    ("2w", "weeks", 2),
    ("3w", "weeks", 3),
    ("4w", "weeks", 4),
    ("1m", "months", 1),
    ("2m", "months", 2),
    ("3m", "months", 3),
    ("4m", "months", 4),
    ("6m", "months", 6),
    ("12m", "months", 12),
]

STRAT_ORDER = [
    "Big Eight 50/50 (1.0x)",
    "Big Eight Weather (1.0x)",
    "Vol-Target QQQ (1.5x)",
    "QQQ Buy & Hold",
]
COLORS = {
    "Big Eight 50/50 (1.0x)": "#ea580c",
    "Big Eight Weather (1.0x)": "#2563eb",
    "Vol-Target QQQ (1.5x)": "#7c3aed",
    "QQQ Buy & Hold": "#475569",
}


def compute_xirr(yrs: np.ndarray, cfs: np.ndarray) -> float:
    """Exact money-weighted annual return (XIRR) via robust bracketed bisection."""
    if len(cfs) < 2:
        return 0.0
    if not (np.any(cfs < 0.0) and np.any(cfs > 0.0)):
        return 0.0

    def npv(rate: float) -> float:
        return float(np.sum(cfs / np.power(1.0 + rate, yrs)))

    lo, hi = -0.95, 0.50
    f_lo, f_hi = npv(lo), npv(hi)
    for _ in range(25):
        if f_lo * f_hi <= 0.0:
            break
        hi = hi * 2.0 + 0.5
        f_hi = npv(hi)
    if f_lo * f_hi > 0.0:
        return float("nan")

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        f_mid = npv(mid)
        if abs(f_mid) < 1e-6 or (hi - lo) < 1e-9:
            return mid * 100.0
        if f_lo * f_mid <= 0.0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi) * 100.0


def build_deposit_schedule(
    trading_dates: pd.DatetimeIndex,
    unit: Optional[str],
    step: int,
) -> np.ndarray:
    """Return integer indices into `trading_dates` (strictly after index 0) where deposits occur."""
    if unit is None or step <= 0 or len(trading_dates) < 2:
        return np.array([], dtype=np.int64)
    t_start = trading_dates[0]
    t_end = trading_dates[-1]
    targets: List[pd.Timestamp] = []
    k = 1
    while True:
        if unit == "weeks":
            dt = t_start + pd.Timedelta(days=7 * step * k)
        elif unit == "months":
            dt = t_start + pd.DateOffset(months=step * k)
        else:
            raise ValueError(f"Unknown schedule unit: {unit}")
        if dt > t_end:
            break
        targets.append(dt)
        k += 1
    if not targets:
        return np.array([], dtype=np.int64)
    idxs = np.searchsorted(trading_dates.to_numpy(dtype="datetime64[ns]"), np.array(targets, dtype="datetime64[ns]"))
    idxs = idxs[(idxs > 0) & (idxs < len(trading_dates))]
    return np.unique(idxs.astype(np.int64))


def simulate_cashflow_single_asset(
    on: np.ndarray,
    inn: np.ndarray,
    rf: np.ndarray,
    target: np.ndarray,
    primary: Optional[np.ndarray],
    dates: pd.DatetimeIndex,
    i0: int,
    i1: int,
    initial: float,
    annual: float,
    unit: Optional[str],
    step: int,
    deadband: float,
    cost_bps: float = COST_BPS,
    rebalance_on_flip: bool = False,
    accrue_in_tbills: bool = False,
) -> Dict[str, float]:
    """Simulate a single-risk-asset + T-bill strategy with fixed initial + periodic DCA."""
    cost_rate = cost_bps / 10000.0
    sub_dates = dates[i0:i1]
    dep_rel = set(build_deposit_schedule(sub_dates, unit, step).tolist())
    # Unit-agnostic day offsets (works across pandas datetime64[s/ms/us/ns])
    day_arr = ((sub_dates - sub_dates[0]) / pd.Timedelta(days=1)).to_numpy(dtype=np.float64)

    vq = 0.0
    cash = 0.0
    prev_pr: Optional[int] = None
    total_cost = 0.0
    total_contrib = initial
    cf_days: List[float] = [0.0]
    cf_amts: List[float] = [-initial]

    # Mode 2: uninvested sweep cash earning DTB3 while waiting for next deposit date
    sweep = 0.0
    last_dep_day = 0.0
    daily_accrual = annual / 365.25 if annual > 0.0 else 0.0

    # Peak equity tracker (adjusted for inflows) and unitized TWR NAV
    unit_nav = 1.0
    twr_peak = 1.0
    twr_max_dd = 0.0
    raw_peak = initial
    raw_max_dd = 0.0
    prev_close_nav = 1.0
    n_days = len(day_arr)

    for k in range(n_days):
        i = i0 + k
        d_now = float(day_arr[k])
        if k > 0 and daily_accrual > 0.0 and accrue_in_tbills:
            gap_days = d_now - float(day_arr[k - 1])
            sweep = sweep * ((1.0 + rf[i]) ** max(gap_days, 1.0)) + daily_accrual * gap_days

        # Overnight return on existing equity
        vq *= 1.0 + on[i]
        nav_before_dep = vq + cash
        if k > 0 and nav_before_dep > 0.0:
            unit_nav *= nav_before_dep / prev_close_nav

        # Deposit at open
        deposit = 0.0
        if k == 0:
            deposit = initial
        elif k in dep_rel and annual > 0.0:
            if accrue_in_tbills:
                deposit = sweep
                sweep = 0.0
            else:
                deposit = daily_accrual * (d_now - last_dep_day)
            last_dep_day = d_now
            if deposit > 0.0:
                total_contrib += deposit
                cf_days.append(d_now)
                cf_amts.append(-deposit)

        cash += deposit
        nav_open = vq + cash
        held = vq / nav_open if nav_open > 0.0 else 0.0
        w = float(target[i - 1])
        pr = int(primary[i - 1]) if primary is not None else 1
        flipped = rebalance_on_flip and prev_pr is not None and pr != prev_pr
        drift_hit = abs(w - held) >= deadband

        if k == 0 or flipped or drift_hit:
            traded = abs(nav_open * w - vq)
            fee = traded * cost_rate
            total_cost += fee
            net = nav_open - fee
            vq = net * w
            cash = net - vq
            prev_pr = pr
        elif deposit > 0.0:
            # Inside deadband: deploy only the new deposit at target weight w
            buy = deposit * w
            fee = buy * cost_rate
            total_cost += fee
            vq += buy - fee
            cash -= buy

        # Intraday return + cash interest
        vq *= 1.0 + inn[i]
        cash *= 1.0 + rf[i]
        end_nav = vq + cash
        if nav_open > 0.0:
            unit_nav *= end_nav / nav_open
        prev_close_nav = end_nav

        if unit_nav > twr_peak:
            twr_peak = unit_nav
        tdd = unit_nav / twr_peak - 1.0
        if tdd < twr_max_dd:
            twr_max_dd = tdd

        if deposit > 0.0 and k > 0:
            raw_peak += deposit
        if end_nav > raw_peak:
            raw_peak = end_nav
        rdd = end_nav / raw_peak - 1.0
        if rdd < raw_max_dd:
            raw_max_dd = rdd

    terminal = vq + cash + (sweep if accrue_in_tbills else 0.0)
    end_day = float(day_arr[-1])
    if accrue_in_tbills and sweep > 0.0:
        total_contrib_eff = total_contrib + sweep
        cf_days.append(end_day)
        cf_amts.append(-sweep)
    else:
        total_contrib_eff = total_contrib
    cf_days.append(end_day)
    cf_amts.append(terminal)
    xirr = compute_xirr(np.asarray(cf_days, dtype=np.float64) / 365.25, np.asarray(cf_amts, dtype=np.float64))
    return {
        "total_contributed": round(total_contrib_eff, 2),
        "ending_value": round(terminal, 2),
        "net_profit": round(terminal - total_contrib_eff, 2),
        "multiple": round(terminal / total_contrib_eff, 4) if total_contrib_eff > 0 else 0.0,
        "xirr_pct": round(xirr, 3),
        "twr_max_dd_pct": round(twr_max_dd * 100.0, 2),
        "dollar_peak_dd_pct": round(raw_max_dd * 100.0, 2),
        "fees_paid": round(total_cost, 2),
        "n_deposits": int(len(dep_rel)) if annual > 0.0 else 0,
    }


def simulate_cashflow_voltarget_qld(
    q_on: np.ndarray,
    q_in: np.ndarray,
    l_on: np.ndarray,
    l_in: np.ndarray,
    rf: np.ndarray,
    target: np.ndarray,
    dates: pd.DatetimeIndex,
    i0: int,
    i1: int,
    initial: float,
    annual: float,
    unit: Optional[str],
    step: int,
    deadband: float = 0.10,
    cost_bps: float = COST_BPS,
    accrue_in_tbills: bool = False,
) -> Dict[str, float]:
    """Simulate Vol-Target QQQ (max 1.5x via QLD, no margin) with fixed initial + periodic DCA."""
    cost_rate = cost_bps / 10000.0
    sub_dates = dates[i0:i1]
    dep_rel = set(build_deposit_schedule(sub_dates, unit, step).tolist())
    day_arr = ((sub_dates - sub_dates[0]) / pd.Timedelta(days=1)).to_numpy(dtype=np.float64)

    vq = 0.0
    vl = 0.0
    cash = 0.0
    total_cost = 0.0
    total_contrib = initial
    cf_days: List[float] = [0.0]
    cf_amts: List[float] = [-initial]

    sweep = 0.0
    last_dep_day = 0.0
    daily_accrual = annual / 365.25 if annual > 0.0 else 0.0

    unit_nav = 1.0
    twr_peak = 1.0
    twr_max_dd = 0.0
    raw_peak = initial
    raw_max_dd = 0.0
    prev_close_nav = 1.0
    n_days = len(day_arr)

    def split_dollars(equity: float, w: float) -> Tuple[float, float]:
        a = max(w - 1.0, 0.0)
        return equity * (min(w, 1.0) - a), equity * a

    for k in range(n_days):
        i = i0 + k
        d_now = float(day_arr[k])
        if k > 0 and daily_accrual > 0.0 and accrue_in_tbills:
            gap_days = d_now - float(day_arr[k - 1])
            sweep = sweep * ((1.0 + rf[i]) ** max(gap_days, 1.0)) + daily_accrual * gap_days

        vq *= 1.0 + q_on[i]
        vl *= 1.0 + l_on[i]
        nav_before_dep = vq + vl + cash
        if k > 0 and nav_before_dep > 0.0:
            unit_nav *= nav_before_dep / prev_close_nav

        deposit = 0.0
        if k == 0:
            deposit = initial
        elif k in dep_rel and annual > 0.0:
            if accrue_in_tbills:
                deposit = sweep
                sweep = 0.0
            else:
                deposit = daily_accrual * (d_now - last_dep_day)
            last_dep_day = d_now
            if deposit > 0.0:
                total_contrib += deposit
                cf_days.append(d_now)
                cf_amts.append(-deposit)

        cash += deposit
        nav_open = vq + vl + cash
        held = (vq + 2.0 * vl) / nav_open if nav_open > 0.0 else 0.0
        w = float(target[i - 1])
        crossed_one = (held <= 1.0 < w) or (w <= 1.0 < held)

        if k == 0 or abs(w - held) >= deadband or crossed_one:
            nq, nl = split_dollars(nav_open, w)
            traded = abs(nq - vq) + abs(nl - vl)
            fee = traded * cost_rate
            total_cost += fee
            net = nav_open - fee
            vq, vl = split_dollars(net, w)
            cash = net - vq - vl
        elif deposit > 0.0:
            dq, dl = split_dollars(deposit, w)
            fee = (dq + dl) * cost_rate
            total_cost += fee
            scale = (deposit - fee) / deposit if deposit > 0.0 else 1.0
            vq += dq * scale
            vl += dl * scale
            cash -= dq + dl

        vq *= 1.0 + q_in[i]
        vl *= 1.0 + l_in[i]
        cash *= 1.0 + rf[i]
        end_nav = vq + vl + cash
        if nav_open > 0.0:
            unit_nav *= end_nav / nav_open
        prev_close_nav = end_nav

        if unit_nav > twr_peak:
            twr_peak = unit_nav
        tdd = unit_nav / twr_peak - 1.0
        if tdd < twr_max_dd:
            twr_max_dd = tdd

        if deposit > 0.0 and k > 0:
            raw_peak += deposit
        if end_nav > raw_peak:
            raw_peak = end_nav
        rdd = end_nav / raw_peak - 1.0
        if rdd < raw_max_dd:
            raw_max_dd = rdd

    terminal = vq + vl + cash + (sweep if accrue_in_tbills else 0.0)
    end_day = float(day_arr[-1])
    if accrue_in_tbills and sweep > 0.0:
        total_contrib_eff = total_contrib + sweep
        cf_days.append(end_day)
        cf_amts.append(-sweep)
    else:
        total_contrib_eff = total_contrib
    cf_days.append(end_day)
    cf_amts.append(terminal)
    xirr = compute_xirr(np.asarray(cf_days, dtype=np.float64) / 365.25, np.asarray(cf_amts, dtype=np.float64))
    return {
        "total_contributed": round(total_contrib_eff, 2),
        "ending_value": round(terminal, 2),
        "net_profit": round(terminal - total_contrib_eff, 2),
        "multiple": round(terminal / total_contrib_eff, 4) if total_contrib_eff > 0 else 0.0,
        "xirr_pct": round(xirr, 3),
        "twr_max_dd_pct": round(twr_max_dd * 100.0, 2),
        "dollar_peak_dd_pct": round(raw_max_dd * 100.0, 2),
        "fees_paid": round(total_cost, 2),
        "n_deposits": int(len(dep_rel)) if annual > 0.0 else 0,
    }


def make_chart(df_mode1: pd.DataFrame, df_mode2: pd.DataFrame, roll_summary: Dict[str, dict], initial: float, annual: float) -> Path:
    sched_labels = [s[0] for s in SCHEDULES]
    dca_labels = [s[0] for s in SCHEDULES if s[1] is not None]
    x = np.arange(len(sched_labels))
    xd = np.arange(len(dca_labels))

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Ending Portfolio Value ($M) across all 11 schedules (Mode 1)
    ax = axes[0]
    for st in STRAT_ORDER:
        sub = df_mode1[df_mode1["strategy"] == st].set_index("schedule").reindex(sched_labels)
        ax.plot(x, sub["ending_value"].values / 1e6, marker="o", linewidth=2.2, markersize=5, label=st, color=COLORS[st])
    ax.set_xticks(x)
    ax.set_xticklabels(sched_labels, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("Ending Portfolio Value ($M)", fontsize=10, fontweight="bold")
    ax.set_title(f"Ending Wealth: ${initial/1e3:.0f}k + ${annual/1e3:.0f}k/yr DCA\n(2011-02 to 2026-12, 10 bps, T-bill cash)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right")

    # Panel 2: Mode 1 XIRR (%) + Mode 2 Waiting Cost ($k vs 1w)
    ax = axes[1]
    for st in STRAT_ORDER:
        sub = df_mode1[df_mode1["strategy"] == st].set_index("schedule").reindex(sched_labels)
        ax.plot(x, sub["xirr_pct"].values, marker="s", linewidth=2.0, markersize=4.5, label=st, color=COLORS[st])
    ax.set_xticks(x)
    ax.set_xticklabels(sched_labels, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("Money-Weighted Return / XIRR (%)", fontsize=10, fontweight="bold")
    ax.set_title("XIRR (%) by Contribution Cadence\n(Mode 1: Steady-Savings Pro-Rated Deposits)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)

    # Inset text showing Mode 2 waiting cost (1w vs 6m) for Big Eight 50/50
    m2_5050 = df_mode2[df_mode2["strategy"] == "Big Eight 50/50 (1.0x)"].set_index("schedule")
    w1_val = float(m2_5050.loc["1w", "ending_value"])
    m6_val = float(m2_5050.loc["6m", "ending_value"])
    m12_val = float(m2_5050.loc["12m", "ending_value"])
    ax.text(
        0.52,
        0.34,
        f"Mode 2 T-bill Sweep Wait Cost (50/50):\n1w: ${w1_val/1e6:.3f}M | 6m: ${m6_val/1e6:.3f}M ({(m6_val-w1_val)/1e3:+.0f}k)\n12m: ${m12_val/1e6:.3f}M ({(m12_val-w1_val)/1e3:+.0f}k)",
        transform=ax.transAxes,
        ha="center",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor="#fdba74"),
    )

    # Panel 3: Rolling 5-Year DCA Median XIRR (%) across cadences
    ax = axes[2]
    for st in STRAT_ORDER:
        meds = [roll_summary[st][lb]["med_xirr"] for lb in dca_labels]
        ax.plot(xd, meds, marker="^", linewidth=2.0, markersize=4.8, label=st, color=COLORS[st])
    # Also shade worst-to-median lightly for Big Eight 50/50
    lo_50 = [roll_summary["Big Eight 50/50 (1.0x)"][lb]["worst_xirr"] for lb in dca_labels]
    med_50 = [roll_summary["Big Eight 50/50 (1.0x)"][lb]["med_xirr"] for lb in dca_labels]
    ax.fill_between(xd, lo_50, med_50, color=COLORS["Big Eight 50/50 (1.0x)"], alpha=0.10, label="50/50 Worst–Median Range")
    ax.set_xticks(xd)
    ax.set_xticklabels(dca_labels, rotation=32, ha="right", fontsize=8.5)
    ax.set_ylabel("5-Year Rolling XIRR (%)", fontsize=10, fontweight="bold")
    ax.set_title("Rolling 5-Year DCA Consistency\n(131 Monthly Starts: 2011-02 to 2021-12)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left")

    fig.suptitle(
        f"Fixed Amount vs Fixed + Periodic Yearly Contributions Across All 4 Strategies (${initial:,.0f} + ${annual:,.0f}/yr)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = OUT / "dca_schedule_comparison.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    if ARTIFACT_DIR.exists():
        shutil.copyfile(out_png, ARTIFACT_DIR / "dca_schedule_comparison.png")
    return out_png


def main() -> None:
    p = argparse.ArgumentParser(description="Fixed + Periodic DCA schedule study across all strategies")
    p.add_argument("--initial", type=float, default=100000.0, help="Initial lump sum investment ($)")
    p.add_argument("--annual", type=float, default=24000.0, help="Fixed yearly contribution ($/yr)")
    args = p.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    df = load_data()
    cal = [d for d in df.index if d >= CAL_START]
    lineups = load_lineups(TOP_N)
    basket, _, _ = build_basket(lineups, cal, COST_BPS)

    # Align everything strictly to the Big-8 basket index (2010-12-31+ warmup, 2011-02-01 start)
    idx_str = basket.index
    dates = pd.to_datetime(idx_str)
    i0 = int(np.searchsorted(idx_str.values, START))
    i1 = len(idx_str)

    b_open = basket["open"].to_numpy(dtype=np.float64)
    b_close = basket["close"].to_numpy(dtype=np.float64)
    b_on = np.r_[0.0, b_open[1:] / b_close[:-1] - 1.0]
    b_in = b_close / b_open - 1.0

    df_al = df.reindex(idx_str)
    q_on_full, q_in_full, l_on_full, l_in_full, rf_full = leg_returns(df_al)
    # Use full 1999-present QQQ history for signals before aligning to basket index
    sig_5050 = compute_f2_med_signals(df["close"], fast_span=50, slow_span=200, band=0.025, vol_lookback=LOOKBACK, target_vol=TARGET_VOL, max_exposure=1.0).reindex(idx_str)
    w_5050 = sig_5050["target_weight"].to_numpy(dtype=np.float64)
    pr_5050 = sig_5050["primary_state"].to_numpy(dtype=np.int64)

    vol_all = qqq_vol(df["close"], LOOKBACK).reindex(idx_str)
    w_weather = (TARGET_VOL / vol_all).clip(upper=1.0).fillna(1.0).to_numpy(dtype=np.float64)
    w_vt15 = target_exposure(df["close"], TARGET_VOL, 1.5, LOOKBACK).reindex(idx_str).fillna(1.0).to_numpy(dtype=np.float64)
    w_ones = np.ones(len(idx_str), dtype=np.float64)

    def run_all_modes(init_amt: float, ann_amt: float, accrue_tbills: bool) -> pd.DataFrame:
        rows = []
        for label, unit, step in SCHEDULES:
            use_ann = 0.0 if unit is None else ann_amt
            r_5050 = simulate_cashflow_single_asset(
                b_on, b_in, rf_full, w_5050, pr_5050, dates, i0, i1, init_amt, use_ann, unit, step,
                deadband=0.08, cost_bps=COST_BPS, rebalance_on_flip=True, accrue_in_tbills=accrue_tbills,
            )
            r_wea = simulate_cashflow_single_asset(
                b_on, b_in, rf_full, w_weather, None, dates, i0, i1, init_amt, use_ann, unit, step,
                deadband=WEATHER_DEADBAND, cost_bps=COST_BPS, rebalance_on_flip=False, accrue_in_tbills=accrue_tbills,
            )
            r_vt = simulate_cashflow_voltarget_qld(
                q_on_full, q_in_full, l_on_full, l_in_full, rf_full, w_vt15, dates, i0, i1, init_amt, use_ann, unit, step,
                deadband=0.10, cost_bps=COST_BPS, accrue_in_tbills=accrue_tbills,
            )
            r_qqq = simulate_cashflow_single_asset(
                q_on_full, q_in_full, rf_full, w_ones, None, dates, i0, i1, init_amt, use_ann, unit, step,
                deadband=1.0, cost_bps=COST_BPS, rebalance_on_flip=False, accrue_in_tbills=accrue_tbills,
            )
            for st_name, res in (
                ("Big Eight 50/50 (1.0x)", r_5050),
                ("Big Eight Weather (1.0x)", r_wea),
                ("Vol-Target QQQ (1.5x)", r_vt),
                ("QQQ Buy & Hold", r_qqq),
            ):
                rows.append({"mode": "tbill_sweep" if accrue_tbills else "steady_savings", "initial": init_amt, "annual": use_ann, "schedule": label, "strategy": st_name, **res})
        return pd.DataFrame(rows)

    df_m1 = run_all_modes(args.initial, args.annual, accrue_tbills=False)
    df_m2 = run_all_modes(args.initial, args.annual, accrue_tbills=True)
    df_heavy = run_all_modes(25000.0, args.annual, accrue_tbills=False)

    # Mode 3: Rolling 5-year DCA windows (monthly starts from 2011-02 to 2021-12)
    win_starts = []
    cur = pd.Timestamp("2011-02-01")
    last_start = dates[-1] - pd.DateOffset(years=5)
    while cur <= last_start:
        s_idx = int(np.searchsorted(dates.values, cur.to_datetime64()))
        e_dt = dates[s_idx] + pd.DateOffset(years=5)
        e_idx = int(np.searchsorted(dates.values, e_dt.to_datetime64()))
        if s_idx >= i0 and e_idx <= i1 and (e_idx - s_idx) >= 1200:
            win_starts.append((s_idx, e_idx))
        cur += pd.DateOffset(months=1)

    roll_summary: Dict[str, dict] = {st: {} for st in STRAT_ORDER}
    for label, unit, step in SCHEDULES:
        if unit is None:
            continue
        vals: Dict[str, List[float]] = {st: [] for st in STRAT_ORDER}
        xirrs: Dict[str, List[float]] = {st: [] for st in STRAT_ORDER}
        for s_idx, e_idx in win_starts:
            r_5050 = simulate_cashflow_single_asset(b_on, b_in, rf_full, w_5050, pr_5050, dates, s_idx, e_idx, args.initial, args.annual, unit, step, 0.08, COST_BPS, True, False)
            r_wea = simulate_cashflow_single_asset(b_on, b_in, rf_full, w_weather, None, dates, s_idx, e_idx, args.initial, args.annual, unit, step, WEATHER_DEADBAND, COST_BPS, False, False)
            r_vt = simulate_cashflow_voltarget_qld(q_on_full, q_in_full, l_on_full, l_in_full, rf_full, w_vt15, dates, s_idx, e_idx, args.initial, args.annual, unit, step, 0.10, COST_BPS, False)
            r_qqq = simulate_cashflow_single_asset(q_on_full, q_in_full, rf_full, w_ones, None, dates, s_idx, e_idx, args.initial, args.annual, unit, step, 1.0, COST_BPS, False, False)
            for st_name, res in (
                ("Big Eight 50/50 (1.0x)", r_5050),
                ("Big Eight Weather (1.0x)", r_wea),
                ("Vol-Target QQQ (1.5x)", r_vt),
                ("QQQ Buy & Hold", r_qqq),
            ):
                vals[st_name].append(res["ending_value"])
                xirrs[st_name].append(res["xirr_pct"])
        for st in STRAT_ORDER:
            roll_summary[st][label] = {
                "n_windows": len(win_starts),
                "med_ending": round(float(np.median(vals[st])), 2),
                "worst_ending": round(float(np.min(vals[st])), 2),
                "med_xirr": round(float(np.median(xirrs[st])), 3),
                "worst_xirr": round(float(np.min(xirrs[st])), 3),
            }

    all_df = pd.concat([df_m1, df_m2, df_heavy], ignore_index=True)
    all_df.to_csv(OUT / "dca_schedule_comparison.csv", index=False)

    summary = {
        "window": f"{dates[i0].date()} to {dates[i1 - 1].date()}",
        "initial": args.initial,
        "annual": args.annual,
        "n_rolling_5y_windows": len(win_starts),
        "mode1_primary": df_m1.to_dict(orient="records"),
        "mode2_tbill_sweep": df_m2.to_dict(orient="records"),
        "heavy_dca_25k_24k": df_heavy.to_dict(orient="records"),
        "rolling_5y_dca": roll_summary,
    }
    (OUT / "dca_schedule_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    png_path = make_chart(df_m1, df_m2, roll_summary, args.initial, args.annual)

    # Print clean summary tables
    print("=" * 108)
    print(f"  FIXED + PERIODIC DCA STUDY  |  {summary['window']}  |  Initial ${args.initial:,.0f} + ${args.annual:,.0f}/yr  (10 bps, DTB3 cash)")
    print("=" * 108)
    piv_val = df_m1.pivot(index="schedule", columns="strategy", values="ending_value").reindex([s[0] for s in SCHEDULES])[STRAT_ORDER]
    piv_xirr = df_m1.pivot(index="schedule", columns="strategy", values="xirr_pct").reindex([s[0] for s in SCHEDULES])[STRAT_ORDER]
    print("\n[MODE 1] Ending Portfolio Value ($):")
    print(piv_val.round(0).to_string())
    print("\n[MODE 1] Exact Money-Weighted Return / XIRR (%):")
    print(piv_xirr.round(2).to_string())
    print("\n[MODE 1] Big Eight 50/50 (1.0x) Full Details:")
    print(df_m1[df_m1["strategy"] == "Big Eight 50/50 (1.0x)"][["schedule", "n_deposits", "total_contributed", "ending_value", "multiple", "xirr_pct", "twr_max_dd_pct", "fees_paid"]].to_string(index=False))
    print("\n[MODE 2] Accruing in T-Bills Sweep — Big Eight 50/50 (1.0x):")
    print(df_m2[df_m2["strategy"] == "Big Eight 50/50 (1.0x)"][["schedule", "total_contributed", "ending_value", "xirr_pct"]].to_string(index=False))
    print(f"\n[MODE 3] Rolling 5Y DCA ({len(win_starts)} monthly starts) — 50/50 vs Weather vs QQQ (1w / 1m / 3m / 6m):")
    for lb in ("1w", "1m", "3m", "6m"):
        a = roll_summary["Big Eight 50/50 (1.0x)"][lb]
        b = roll_summary["Big Eight Weather (1.0x)"][lb]
        c = roll_summary["QQQ Buy & Hold"][lb]
        print(f"  {lb:<3} | 50/50 med {a['med_xirr']:.2f}% (worst {a['worst_xirr']:.2f}%) | Weather med {b['med_xirr']:.2f}% (worst {b['worst_xirr']:.2f}%) | QQQ med {c['med_xirr']:.2f}% (worst {c['worst_xirr']:.2f}%)")
    print(f"\nOutputs saved: {OUT / 'dca_schedule_comparison.csv'}, {OUT / 'dca_schedule_summary.json'}, {png_path}")


if __name__ == "__main__":
    main()
