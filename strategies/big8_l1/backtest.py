"""
Backtest — Big Eight L1 Shield (Bear = 0% + EMA 20/200 3-state recovery, no leverage)
======================================================================================
Basket : quarterly point-in-time Top-8 Nasdaq-100 cap-weighted, drifting between quarters.
Overlay: 3-state decoupled machine on full 1999-present QQQ total-return closes:
           - BULL (1)     -> BEAR (-1)    : EMA(50) < EMA(200) * 0.975
           - BEAR (-1)    -> RECOVERY (2) : EMA(20) > EMA(200)  (or BULL if EMA(50) > EMA(200) * 1.025)
           - RECOVERY (2) -> BULL (1)     : EMA(50) > EMA(200)  |  -> BEAR (-1) if EMA(20) < EMA(200) * 0.985
         Allocation:
           - BULL / RECOVERY : 50% * min(1.0, 20% / QQQ_21d_vol) + 50%
           - BEAR            : 0% stocks (100% SGOV T-bills)

Outputs (data/outputs/):
  big8_l1_daily_nav.csv
  big8_l1_trade_log.csv
  big8_l1_period_stats.csv
  big8_l1_calendar_years.csv
  big8_l1_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.big8_data import load_lineups
from strategies.big8_5050.backtest import (
    _period_stats,
    compute_detailed_metrics,
    simulate_5050_overlay,
)
from strategies.big8_5050.signals import compute_f2_med_signals
from strategies.big8_l1.signals import compute_l1_signals
from strategies.big8_weather.backtest import (
    CAL_START,
    COST_BPS,
    LOOKBACK,
    START,
    TARGET_VOL,
    TOP_N,
    build_basket,
    simulate_overlay,
)
from scripts.run_big8_backtest import PERIODS
from strategies.voltarget_qqq.backtest import load_data

OUT = PROJECT_ROOT / "data" / "outputs"
WEATHER_WEIGHT = 0.50
TREND_WEIGHT = 0.50
BEAR_EXPOSURE = 0.0
MAX_EXPOSURE = 1.0
EMA_FAST = 50
EMA_SLOW = 200
EMA_REC_FAST = 20
EMA_REC_SLOW = 200
BEAR_ENTRY_BAND = 0.025
BULL_CONFIRM_BAND = 0.025
REC_ENTRY_BAND = 0.0
REC_FAIL_BAND = 0.015
DEADBAND = 0.08
REBALANCE_ON_STATE_FLIP = True


def run(
    top_n: int = TOP_N,
    cost_bps: float = COST_BPS,
    deadband: float = DEADBAND,
) -> Dict[str, object]:
    df = load_data()
    cal = [d for d in df.index if d >= CAL_START]
    lineups = load_lineups(top_n)
    basket, units, trc = build_basket(lineups, cal, cost_bps)

    signals_l1 = compute_l1_signals(
        close=df["close"],
        fast_span=EMA_FAST,
        slow_span=EMA_SLOW,
        rec_fast_span=EMA_REC_FAST,
        rec_slow_span=EMA_REC_SLOW,
        bear_entry_band=BEAR_ENTRY_BAND,
        bull_confirm_band=BULL_CONFIRM_BAND,
        rec_entry_band=REC_ENTRY_BAND,
        rec_fail_band=REC_FAIL_BAND,
        vol_lookback=LOOKBACK,
        target_vol=TARGET_VOL,
        max_exposure=MAX_EXPOSURE,
        weather_weight=WEATHER_WEIGHT,
        trend_weight=TREND_WEIGHT,
        bear_exposure=BEAR_EXPOSURE,
    )
    nav_l1, expo_l1, log_l1, turn_l1 = simulate_5050_overlay(
        basket,
        signals_l1,
        df["rf"],
        start=START,
        cost_bps=cost_bps,
        deadband=deadband,
        rebalance_on_primary_flip=REBALANCE_ON_STATE_FLIP,
    )

    # Reference baselines on exact same basket / dates
    signals_5050 = compute_f2_med_signals(close=df["close"])
    nav_5050, expo_5050, log_5050, turn_5050 = simulate_5050_overlay(
        basket, signals_5050, df["rf"], start=START, cost_bps=cost_bps, deadband=0.08, rebalance_on_primary_flip=True
    )
    q = df.loc[basket.index[0] :, ["open", "close"]]
    nav_qqq, expo_qqq, _ = simulate_overlay(q, pd.Series(1.0, q.index), df["rf"], START, cost_bps)

    return {
        "df": df,
        "calendar": cal,
        "lineups": lineups,
        "basket": basket,
        "units": units,
        "trc": trc,
        "signals": signals_l1,
        "nav": nav_l1,
        "exposure": expo_l1,
        "log": log_l1,
        "turnover_x_per_yr": turn_l1,
        "big8_5050": nav_5050,
        "b5050_exposure": expo_5050,
        "b5050_log": log_5050,
        "b5050_turnover": turn_5050,
        "qqq_bh": nav_qqq,
        "qqq_exposure": expo_qqq,
    }


def main() -> None:
    r = run()
    nav = r["nav"]
    b50 = r["big8_5050"]
    bh = r["qqq_bh"]
    sig = r["signals"]
    rf = r["df"]["rf"]
    log = r["log"]

    OUT.mkdir(parents=True, exist_ok=True)
    sig_aligned = sig.reindex(nav.index.strftime("%Y-%m-%d"))
    daily = pd.DataFrame(
        {
            "big8_l1": nav,
            "big8_5050": b50,
            "qqq_buy_and_hold": bh,
            "invested_fraction": r["exposure"],
            "target_weight": sig_aligned["target_weight"].to_numpy(),
            "weather_target": sig_aligned["weather_target"].to_numpy(),
            "state_code": sig_aligned["state_code"].to_numpy(),
            "state_label": sig_aligned["state_label"].to_numpy(),
            "primary_state": sig_aligned["primary_state"].to_numpy(),
            "qqq_vol_pct": (sig_aligned["realised_vol"].to_numpy() * 100.0).round(2),
        },
        index=nav.index,
    )
    daily.to_csv(OUT / "big8_l1_daily_nav.csv")
    pd.DataFrame(log).to_csv(OUT / "big8_l1_trade_log.csv", index=False)

    ps = []
    for lab, a, b in PERIODS:
        for name, s in (
            ("Big Eight L1 Shield (1.0x)", nav),
            ("Big Eight 50/50 (1.0x)", b50),
            ("QQQ buy & hold", bh),
        ):
            ps.append({"period": lab, "strategy": name, **_period_stats(s, a, b)})
    ps_df = pd.DataFrame(ps)
    ps_df.to_csv(OUT / "big8_l1_period_stats.csv", index=False)

    y = pd.DataFrame(
        {
            "Big Eight L1 Shield (1.0x)": nav,
            "Big Eight 50/50 (1.0x)": b50,
            "QQQ buy & hold": bh,
        }
    ).resample("YE").last()
    yr = y.pct_change()
    yr.iloc[0] = y.iloc[0] - 1.0
    yr.index = yr.index.year
    (yr * 100.0).round(2).to_csv(OUT / "big8_l1_calendar_years.csv")

    last_row = sig.iloc[-1]
    summary = {
        "strategy": "Big Eight L1 Shield (Bear=0% + EMA 20/200 3-state recovery, no leverage)",
        "start": str(nav.index[0].date()),
        "end": str(nav.index[-1].date()),
        "parameters": {
            "top_n": TOP_N,
            "weather_weight": WEATHER_WEIGHT,
            "trend_weight": TREND_WEIGHT,
            "bear_exposure": BEAR_EXPOSURE,
            "target_vol": TARGET_VOL,
            "vol_lookback_days": LOOKBACK,
            "ema_fast_span": EMA_FAST,
            "ema_slow_span": EMA_SLOW,
            "ema_rec_fast_span": EMA_REC_FAST,
            "ema_rec_slow_span": EMA_REC_SLOW,
            "bear_entry_band": BEAR_ENTRY_BAND,
            "bull_confirm_band": BULL_CONFIRM_BAND,
            "rec_entry_band": REC_ENTRY_BAND,
            "rec_fail_band": REC_FAIL_BAND,
            "rebalance_deadband": DEADBAND,
            "rebalance_on_state_flip": REBALANCE_ON_STATE_FLIP,
            "max_exposure": MAX_EXPOSURE,
            "cost_bps": COST_BPS,
        },
        "metrics": {
            "Big Eight L1 Shield (1.0x)": compute_detailed_metrics(
                nav, rf, r["exposure"], r["turnover_x_per_yr"], len(log)
            ),
            "Big Eight 50/50 (1.0x)": compute_detailed_metrics(
                b50, rf, r["b5050_exposure"], r["b5050_turnover"], len(r["b5050_log"])
            ),
            "QQQ buy & hold": compute_detailed_metrics(bh, rf, r["qqq_exposure"], 0.0, 1),
        },
        "calendar_years_beating_qqq": int((yr["Big Eight L1 Shield (1.0x)"] > yr["QQQ buy & hold"]).sum()),
        "calendar_years_beating_5050": int((yr["Big Eight L1 Shield (1.0x)"] > yr["Big Eight 50/50 (1.0x)"]).sum()),
        "n_calendar_years": int(len(yr)),
        "latest_signal": {
            "as_of": str(sig.index[-1]),
            "qqq_close": round(float(last_row["close"]), 2),
            "ema_rec_fast": round(float(last_row["ema_rec_fast"]), 2),
            "ema_fast": round(float(last_row["ema_fast"]), 2),
            "ema_slow": round(float(last_row["ema_slow"]), 2),
            "qqq_vol_pct": round(float(last_row["realised_vol"]) * 100.0, 2),
            "state_code": int(last_row["state_code"]),
            "state_label": str(last_row["state_label"]),
            "primary_state": int(last_row["primary_state"]),
            "weather_target": round(float(last_row["weather_target"]), 4),
            "trend_target": round(float(last_row["trend_target"]), 4),
            "target_weight": round(float(last_row["target_weight"]), 4),
        },
    }
    (OUT / "big8_l1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    ml = summary["metrics"]["Big Eight L1 Shield (1.0x)"]
    print("=" * 96)
    print(f"  BIG EIGHT L1 SHIELD (Bear=0% + EMA20/200 Rec) — {summary['start']} to {summary['end']}")
    print("=" * 96)
    print(ps_df.pivot(index="period", columns="strategy", values=["cagr_pct", "max_dd_pct"]).round(2).to_string())
    print(
        f"\n  L1 CAGR {ml['cagr_pct']:.2f}% | MaxDD {ml['max_dd_pct']:.2f}% | Sharpe {ml['sharpe']:.2f} | "
        f"Sortino {ml['sortino']:.2f} | Calmar {ml['calmar']:.2f} | Turnover {ml['turnover_x_per_yr']:.2f}x/yr | "
        f"Trades {ml['n_trades']} ({ml['trades_per_yr']:.1f}/yr)"
    )
    print(
        f"  Beats QQQ in {summary['calendar_years_beating_qqq']}/{summary['n_calendar_years']} yrs | "
        f"Beats 50/50 in {summary['calendar_years_beating_5050']}/{summary['n_calendar_years']} yrs"
    )
    print(f"  2022 Return: L1={yr.loc[2022, 'Big Eight L1 Shield (1.0x)']*100:.2f}% | 50/50={yr.loc[2022, 'Big Eight 50/50 (1.0x)']*100:.2f}% | QQQ={yr.loc[2022, 'QQQ buy & hold']*100:.2f}%")
    print(f"  Outputs written to {OUT}")


if __name__ == "__main__":
    main()
