"""
Backtest — Big Eight 50/50 Blend (no leverage, max 1.0x)
========================================================
Basket : the 8 largest true Nasdaq-100 members by point-in-time market cap at each quarter-end,
         cap-weighted, rebuilt at the first open after quarter-end, weights drifting in between.
         Total return (dividends reinvested), 10 bps on reconstitution turnover.
Overlay: invested fraction = 50% * min(1.0, 20% / QQQ 21-day realised volatility)
                           + 50% * (1.0 if F2_med_primary == +1 else 0.0)
         where F2_med_primary is QQQ EMA(50) vs EMA(200) with a +/-2.5% Schmitt-trigger band.
         Decided at completed close t-1, executed at open t whenever F2_med_primary flips OR
         |target - held| >= 0.08 (8-point deadband). Remainder earns lagged 1-day DTB3 T-bill rate.
         No margin, no 2x funds, never above 100%.

Outputs (data/outputs/):
  big8_5050_daily_nav.csv
  big8_5050_trade_log.csv
  big8_5050_period_stats.csv
  big8_5050_calendar_years.csv
  big8_5050_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.big8_data import load_lineups
from scripts.run_big8_backtest import (
    CAL_START,
    COST_BPS,
    DEADBAND as WEATHER_DEADBAND,
    LOOKBACK,
    PERIODS,
    START,
    TARGET_VOL,
    TOP_N,
    build_basket,
    qqq_vol,
    simulate_overlay,
)
from scripts.run_voltarget_backtest import load_data
from strategies.big8_5050.signals import compute_f2_med_signals

OUT = PROJECT_ROOT / "data" / "outputs"
WEATHER_WEIGHT = 0.50
TREND_WEIGHT = 0.50
MAX_EXPOSURE = 1.0
EMA_FAST = 50
EMA_SLOW = 200
HYSTERESIS_BAND = 0.025
DEADBAND = 0.08
REBALANCE_ON_PRIMARY_FLIP = True


def simulate_5050_overlay(
    asset: pd.DataFrame,
    signals: pd.DataFrame,
    rf: pd.Series,
    start: str = START,
    cost_bps: float = COST_BPS,
    deadband: float = DEADBAND,
    rebalance_on_primary_flip: bool = REBALANCE_ON_PRIMARY_FLIP,
) -> Tuple[pd.Series, pd.Series, List[dict], float]:
    """
    Strictly causal share-level overlay on the Big-8 basket.
    Signal evaluated at completed close i-1, traded at open i.
    Returns (nav_series, exposure_series, trade_log, annual_turnover_x).
    """
    idx = asset.index
    o = asset["open"].to_numpy(dtype=np.float64)
    c = asset["close"].to_numpy(dtype=np.float64)
    on = np.r_[0.0, o[1:] / c[:-1] - 1.0]
    inn = c / o - 1.0
    r_f = rf.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)

    sig = signals.reindex(idx)
    t_arr = sig["target_weight"].fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)
    pr_arr = sig["primary_state"].fillna(1).to_numpy(dtype=np.int64)
    rg_arr = sig["regime_4bucket"].fillna("BULL").to_numpy()
    vol_arr = sig["realised_vol"].to_numpy(dtype=np.float64)

    i0 = int(np.searchsorted(idx.values, start))
    vq, cash = 0.0, 1.0
    prev_pr: int | None = None
    navs: List[float] = []
    expo: List[float] = []
    log: List[dict] = []
    turnover_sum = 0.0
    cost_rate = cost_bps / 10000.0

    for i in range(i0, len(idx)):
        vq *= 1.0 + on[i]
        nav = vq + cash
        held = vq / nav if nav > 0 else 0.0
        w = float(t_arr[i - 1])
        pr = int(pr_arr[i - 1])
        flipped = prev_pr is not None and pr != prev_pr
        drift_hit = abs(w - held) >= deadband

        if i == i0 or (rebalance_on_primary_flip and flipped) or drift_hit:
            traded = abs(nav * w - vq)
            traded_frac = traded / nav if nav > 0 else 0.0
            net = nav - traded * cost_rate
            vq = net * w
            cash = net - vq
            if i == i0:
                reason = "INITIAL_ENTRY"
            elif flipped and drift_hit:
                reason = "PRIMARY_FLIP+DEADBAND"
            elif flipped:
                reason = "PRIMARY_FLIP"
            else:
                reason = "DEADBAND"
            if i > i0:
                turnover_sum += traded_frac
            v_prev = float(vol_arr[i - 1])
            log.append(
                {
                    "date": str(idx[i]),
                    "reason": reason,
                    "held_before": round(held, 4),
                    "target": round(w, 4),
                    "primary_state": pr,
                    "regime_4bucket": str(rg_arr[i - 1]),
                    "qqq_vol_pct": round(v_prev * 100.0, 2) if np.isfinite(v_prev) else None,
                    "traded_frac": round(traded_frac, 4),
                }
            )
            prev_pr = pr

        vq *= 1.0 + inn[i]
        cash *= 1.0 + r_f[i]
        end_nav = vq + cash
        navs.append(end_nav)
        expo.append(vq / end_nav if end_nav > 0 else 0.0)

    ix = pd.to_datetime(idx[i0:])
    yrs = max((ix[-1] - ix[0]).days / 365.25, 1e-6)
    return pd.Series(navs, ix), pd.Series(expo, ix), log, float(turnover_sum / yrs)


def compute_detailed_metrics(
    nav: pd.Series,
    rf_daily: pd.Series,
    expo: pd.Series,
    turn_yr: float,
    n_trades: int,
) -> Dict[str, float]:
    r = nav.pct_change().dropna()
    rf_al = rf_daily.reindex(r.index.strftime("%Y-%m-%d")).fillna(0.0).to_numpy()
    ex = r.to_numpy() - rf_al
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    tot = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (tot ** (1.0 / yrs) - 1.0) * 100.0
    vol = float(r.std(ddof=1) * np.sqrt(252.0) * 100.0)
    sharpe = float((ex.mean() / (ex.std(ddof=1) + 1e-12)) * np.sqrt(252.0))
    dn_dev = np.minimum(ex, 0.0)
    dn_std = float(np.sqrt(np.mean(dn_dev * dn_dev)))
    sortino = float((ex.mean() / (dn_std + 1e-12)) * np.sqrt(252.0))
    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min() * 100.0)
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0
    ulcer = float(np.sqrt(np.mean((dd.to_numpy() * 100.0) ** 2)))
    uw = (dd < 0.0).to_numpy()
    cur = mx = 0
    for u in uw:
        cur = cur + 1 if u else 0
        if cur > mx:
            mx = cur
    return {
        "end_100k": round(100000.0 * tot, 2),
        "cagr_pct": round(cagr, 2),
        "vol_pct": round(vol, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "max_dd_pct": round(max_dd, 2),
        "calmar": round(calmar, 2),
        "ulcer_idx": round(ulcer, 2),
        "max_uw_days": int(mx),
        "avg_exposure": round(float(expo.mean()), 4),
        "n_trades": int(n_trades),
        "trades_per_yr": round(float(max(n_trades - 1, 0) / yrs), 2),
        "turnover_x_per_yr": round(float(turn_yr), 2),
    }


def _period_stats(nav: pd.Series, a: str | None = None, b: str | None = None) -> Dict[str, float]:
    n = nav.loc[a:b]
    n = n / n.iloc[0]
    yrs = (n.index[-1] - n.index[0]).days / 365.25
    return {
        "cagr_pct": round(float((n.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0), 2),
        "max_dd_pct": round(float((n / n.cummax() - 1.0).min() * 100.0), 2),
    }


def run(
    top_n: int = TOP_N,
    cost_bps: float = COST_BPS,
    deadband: float = DEADBAND,
    band: float = HYSTERESIS_BAND,
    target_vol: float = TARGET_VOL,
    weather_weight: float = WEATHER_WEIGHT,
    trend_weight: float = TREND_WEIGHT,
) -> Dict[str, object]:
    df = load_data()
    cal = [d for d in df.index if d >= CAL_START]
    lineups = load_lineups(top_n)
    basket, units, trc = build_basket(lineups, cal, cost_bps)

    # Full 1999-present QQQ close history so EMA(50/200) and Schmitt state are fully warmed up before 2011-02-01
    signals = compute_f2_med_signals(
        close=df["close"],
        fast_span=EMA_FAST,
        slow_span=EMA_SLOW,
        band=band,
        vol_lookback=LOOKBACK,
        target_vol=target_vol,
        max_exposure=MAX_EXPOSURE,
        weather_weight=weather_weight,
        trend_weight=trend_weight,
    )
    nav_5050, expo_5050, log_5050, turn_5050 = simulate_5050_overlay(
        basket,
        signals,
        df["rf"],
        start=START,
        cost_bps=cost_bps,
        deadband=deadband,
        rebalance_on_primary_flip=REBALANCE_ON_PRIMARY_FLIP,
    )

    # Reference baselines on the exact same basket / dates
    w_vol = qqq_vol(df["close"], LOOKBACK)
    w_target = (target_vol / w_vol).clip(upper=MAX_EXPOSURE)
    nav_weather, expo_weather, log_weather = simulate_overlay(
        basket, w_target, df["rf"], START, cost_bps, deadband=WEATHER_DEADBAND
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
        "signals": signals,
        "nav": nav_5050,
        "exposure": expo_5050,
        "log": log_5050,
        "turnover_x_per_yr": turn_5050,
        "big8_weather": nav_weather,
        "weather_exposure": expo_weather,
        "weather_log": log_weather,
        "qqq_bh": nav_qqq,
        "qqq_exposure": expo_qqq,
    }


def main() -> None:
    r = run()
    nav = r["nav"]
    weather = r["big8_weather"]
    bh = r["qqq_bh"]
    sig = r["signals"]
    rf = r["df"]["rf"]
    log = r["log"]

    OUT.mkdir(parents=True, exist_ok=True)
    sig_aligned = sig.reindex(nav.index.strftime("%Y-%m-%d"))
    daily = pd.DataFrame(
        {
            "big8_5050": nav,
            "big8_weather_plan": weather,
            "qqq_buy_and_hold": bh,
            "invested_fraction": r["exposure"],
            "target_weight": sig_aligned["target_weight"].to_numpy(),
            "weather_target": sig_aligned["weather_target"].to_numpy(),
            "trend_target": sig_aligned["trend_target"].to_numpy(),
            "primary_state": sig_aligned["primary_state"].to_numpy(),
            "regime_4bucket": sig_aligned["regime_4bucket"].to_numpy(),
            "qqq_vol_pct": (sig_aligned["realised_vol"].to_numpy() * 100.0).round(2),
        },
        index=nav.index,
    )
    daily.to_csv(OUT / "big8_5050_daily_nav.csv")
    pd.DataFrame(log).to_csv(OUT / "big8_5050_trade_log.csv", index=False)

    ps = []
    for lab, a, b in PERIODS:
        for name, s in (
            ("Big Eight 50/50 (1.0x)", nav),
            ("Big Eight Weather Plan (1.0x)", weather),
            ("QQQ buy & hold", bh),
        ):
            ps.append({"period": lab, "strategy": name, **_period_stats(s, a, b)})
    ps_df = pd.DataFrame(ps)
    ps_df.to_csv(OUT / "big8_5050_period_stats.csv", index=False)

    y = pd.DataFrame(
        {
            "Big Eight 50/50 (1.0x)": nav,
            "Big Eight Weather Plan (1.0x)": weather,
            "QQQ buy & hold": bh,
        }
    ).resample("YE").last()
    yr = y.pct_change()
    yr.iloc[0] = y.iloc[0] - 1.0
    yr.index = yr.index.year
    (yr * 100.0).round(2).to_csv(OUT / "big8_5050_calendar_years.csv")

    yrs_full = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-6)
    weather_turn_yr = sum(abs(e["target"] - e["held_before"]) for e in r["weather_log"][1:]) / yrs_full
    last_row = sig.iloc[-1]
    summary = {
        "strategy": "Big Eight 50/50 Blend (no leverage: 50% Weather 20%/Vol21 + 50% F2_med EMA 50/200 +/-2.5%)",
        "start": str(nav.index[0].date()),
        "end": str(nav.index[-1].date()),
        "parameters": {
            "top_n": TOP_N,
            "weather_weight": WEATHER_WEIGHT,
            "trend_weight": TREND_WEIGHT,
            "target_vol": TARGET_VOL,
            "vol_lookback_days": LOOKBACK,
            "ema_fast_span": EMA_FAST,
            "ema_slow_span": EMA_SLOW,
            "hysteresis_band": HYSTERESIS_BAND,
            "rebalance_deadband": DEADBAND,
            "rebalance_on_primary_flip": REBALANCE_ON_PRIMARY_FLIP,
            "max_exposure": MAX_EXPOSURE,
            "cost_bps": COST_BPS,
        },
        "metrics": {
            "Big Eight 50/50 (1.0x)": compute_detailed_metrics(
                nav, rf, r["exposure"], r["turnover_x_per_yr"], len(log)
            ),
            "Big Eight Weather Plan (1.0x)": compute_detailed_metrics(
                weather, rf, r["weather_exposure"], weather_turn_yr, len(r["weather_log"])
            ),
            "QQQ buy & hold": compute_detailed_metrics(bh, rf, r["qqq_exposure"], 0.0, 1),
        },
        "calendar_years_beating_qqq": int((yr["Big Eight 50/50 (1.0x)"] > yr["QQQ buy & hold"]).sum()),
        "calendar_years_beating_weather": int(
            (yr["Big Eight 50/50 (1.0x)"] > yr["Big Eight Weather Plan (1.0x)"]).sum()
        ),
        "n_calendar_years": int(len(yr)),
        "latest_signal": {
            "as_of": str(sig.index[-1]),
            "qqq_close": round(float(last_row["close"]), 2),
            "ema_fast": round(float(last_row["ema_fast"]), 2),
            "ema_slow": round(float(last_row["ema_slow"]), 2),
            "qqq_vol_pct": round(float(last_row["realised_vol"]) * 100.0, 2),
            "primary_state": int(last_row["primary_state"]),
            "secondary_state": int(last_row["secondary_state"]),
            "regime_4bucket": str(last_row["regime_4bucket"]),
            "weather_target": round(float(last_row["weather_target"]), 4),
            "trend_target": round(float(last_row["trend_target"]), 4),
            "target_weight": round(float(last_row["target_weight"]), 4),
        },
    }
    (OUT / "big8_5050_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    m50 = summary["metrics"]["Big Eight 50/50 (1.0x)"]
    print("=" * 96)
    print(f"  BIG EIGHT 50/50 BLEND (no leverage) — {summary['start']} to {summary['end']}")
    print("=" * 96)
    print(ps_df.pivot(index="period", columns="strategy", values=["cagr_pct", "max_dd_pct"]).round(2).to_string())
    print(
        f"\n  50/50 CAGR {m50['cagr_pct']:.2f}% | MaxDD {m50['max_dd_pct']:.2f}% | Sharpe {m50['sharpe']:.2f} | "
        f"Calmar {m50['calmar']:.2f} | Turnover {m50['turnover_x_per_yr']:.2f}x/yr | "
        f"Trades {m50['n_trades']} ({m50['trades_per_yr']:.1f}/yr)"
    )
    print(
        f"  Beats QQQ in {summary['calendar_years_beating_qqq']}/{summary['n_calendar_years']} yrs | "
        f"Beats Weather in {summary['calendar_years_beating_weather']}/{summary['n_calendar_years']} yrs"
    )
    ls = summary["latest_signal"]
    print(
        f"  Latest ({ls['as_of']}): QQQ=${ls['qqq_close']:.2f} | Vol21={ls['qqq_vol_pct']:.1f}% | "
        f"EMA50=${ls['ema_fast']:.2f} EMA200=${ls['ema_slow']:.2f} | {ls['regime_4bucket']} (prim={ls['primary_state']:+d}) | "
        f"W={ls['target_weight']*100:.1f}%"
    )
    print(f"  Outputs written to {OUT}")


if __name__ == "__main__":
    main()
