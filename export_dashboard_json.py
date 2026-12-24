"""
Unified UI Dashboard State Exporter — QQQ Alpha Engine
======================================================
Publishes a compact, strictly valid (no NaN/Infinity) JSON feed at:
  data/dashboard_state.json

Mirrors the same data-decoupled GitHub raw JSON architecture used by trading_ui:
  https://raw.githubusercontent.com/amitra123456/qqq_alpha_engine/main/data/dashboard_state.json

Includes:
  - Market snapshot (QQQ close, Vol21, EMA50/EMA200, Schmitt thresholds, 4-bucket regime, SGOV)
  - All 3 active strategies in strategies/ (big8_5050, big8_weather, voltarget_qqq) with
    live signals, target holdings, sub-period stats, calendar-year returns, recent trades
  - Monte Carlo & rolling-window summary for big8_5050
  - Weekly common equity curves (2011-02 -> latest) and monthly 1999-present vol-target curve
  - Full fixed + periodic DCA contribution study (1w, 2w, 3w, 4w, 1m, 2m, 3m, 4m, 6m, 12m)
  - Quarterly historical Top-8 Nasdaq-100 lineups
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
OUT = REPO / "data" / "outputs"
TARGET = REPO / "data" / "dashboard_state.json"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _clean(obj: Any) -> Any:
    """Recursively convert NaN/Inf/numpy scalars into strict JSON-safe Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _period_rows(df: pd.DataFrame, strategy_name: str) -> List[Dict[str, Any]]:
    sub = df[df["strategy"] == strategy_name]
    rows: List[Dict[str, Any]] = []
    for r in sub.itertuples():
        item: Dict[str, Any] = {
            "period": str(r.period),
            "cagr_pct": round(float(r.cagr_pct), 2),
            "max_dd_pct": round(float(r.max_dd_pct), 2),
        }
        if hasattr(r, "sharpe"):
            item["sharpe"] = round(float(r.sharpe), 2)
        if hasattr(r, "avg_exposure"):
            item["avg_exposure"] = round(float(r.avg_exposure), 3)
        rows.append(item)
    return rows


def _drawdown_pct(series: pd.Series) -> pd.Series:
    return (series / series.cummax() - 1.0) * 100.0


def _sample_endpoints(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    res = df.resample(rule).last().dropna(how="all")
    first_dt = df.index[0]
    last_dt = df.index[-1]
    parts = []
    if first_dt not in res.index:
        parts.append(df.iloc[[0]])
    parts.append(res)
    if last_dt not in res.index:
        parts.append(df.iloc[[-1]])
    out = pd.concat(parts)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def build_state() -> Dict[str, Any]:
    s50 = _load_json(OUT / "big8_5050_summary.json")
    sl1 = _load_json(OUT / "big8_l1_summary.json")
    svt = _load_json(OUT / "voltarget_summary.json")
    mc50 = _load_json(OUT / "big8_5050_montecarlo_summary.json")
    mcl1 = _load_json(OUT / "ema20_recovery_stress_summary.json")
    dca = _load_json(OUT / "dca_schedule_summary.json")

    sig_5050 = _load_json(OUT / "production_big8_5050_signal.json")
    sig_l1 = _load_json(OUT / "production_big8_l1_signal.json")
    sig_weather = _load_json(OUT / "production_big8_signal.json")
    sig_vt = _load_json(OUT / "production_voltarget_signal.json")

    p50_df = pd.read_csv(OUT / "big8_5050_period_stats.csv")
    pl1_df = pd.read_csv(OUT / "big8_l1_period_stats.csv")
    pvt_df = pd.read_csv(OUT / "voltarget_period_stats.csv")

    cal50_df = pd.read_csv(OUT / "big8_5050_calendar_years.csv", index_col=0)
    call1_df = pd.read_csv(OUT / "big8_l1_calendar_years.csv", index_col=0)
    calvt_df = pd.read_csv(OUT / "voltarget_calendar_years.csv", index_col=0)

    log50_df = pd.read_csv(OUT / "big8_5050_trade_log.csv")
    logl1_df = pd.read_csv(OUT / "big8_l1_trade_log.csv")
    logw_df = pd.read_csv(OUT / "big8_trade_log.csv")

    lineups_df = pd.read_csv(OUT / "big8_lineups.csv")

    # Daily NAV series
    nav50_df = pd.read_csv(OUT / "big8_5050_daily_nav.csv", index_col=0, parse_dates=True).sort_index()
    navl1_df = pd.read_csv(OUT / "big8_l1_daily_nav.csv", index_col=0, parse_dates=True).sort_index()
    navvt_df = pd.read_csv(OUT / "voltarget_daily_nav.csv", index_col=0, parse_dates=True).sort_index()

    # Common 2011 -> latest weekly curve (always include start & end dates)
    vt15_col = "STRATEGY: Vol target 20%, max 1.5x"
    vt10_col = "Vol target 20%, max 1.0x"
    qqq_vt_col = "QQQ buy & hold (total return)"

    joined = pd.DataFrame(
        {
            "big8_5050": nav50_df["big8_5050"],
            "big8_l1": navl1_df["big8_l1"].reindex(nav50_df.index).ffill(),
            "big8_weather": nav50_df["big8_weather_plan"],
            "qqq": nav50_df["qqq_buy_and_hold"],
            "exposure_5050": nav50_df["invested_fraction"],
            "exposure_l1": navl1_df["invested_fraction"].reindex(nav50_df.index).ffill(),
            "regime_5050": nav50_df["regime_4bucket"],
            "state_l1": navl1_df["state_label"].reindex(nav50_df.index).ffill(),
            "qqq_vol_pct": nav50_df["qqq_vol_pct"],
        }
    ).join(navvt_df[[vt15_col]].rename(columns={vt15_col: "voltarget_qqq"}), how="left")
    joined["voltarget_qqq"] = joined["voltarget_qqq"].ffill().bfill()

    # Normalize to 1.0 at start
    for col in ("big8_5050", "big8_l1", "big8_weather", "voltarget_qqq", "qqq"):
        joined[col] = joined[col] / float(joined[col].iloc[0])
    joined["big8_5050_dd"] = _drawdown_pct(joined["big8_5050"])
    joined["big8_l1_dd"] = _drawdown_pct(joined["big8_l1"])
    joined["big8_weather_dd"] = _drawdown_pct(joined["big8_weather"])
    joined["qqq_dd"] = _drawdown_pct(joined["qqq"])

    # Exact rolling 10Y beat-QQQ % for L1 from daily curve
    l1_arr = joined["big8_l1"].to_numpy()
    qq_arr = joined["qqq"].to_numpy()
    win10 = 2520
    l1_roll10_beat = (
        round(float(np.mean((l1_arr[win10:] / l1_arr[:-win10]) > (qq_arr[win10:] / qq_arr[:-win10])) * 100.0), 1)
        if len(l1_arr) > win10
        else 100.0
    )

    wk = _sample_endpoints(joined, "W-FRI")
    common_2011_weekly = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "big8_5050": round(float(r.big8_5050), 4),
            "big8_l1": round(float(r.big8_l1), 4),
            "big8_weather": round(float(r.big8_weather), 4),
            "voltarget_qqq": round(float(r.voltarget_qqq), 4),
            "qqq": round(float(r.qqq), 4),
            "big8_5050_dd": round(float(r.big8_5050_dd), 2),
            "big8_l1_dd": round(float(r.big8_l1_dd), 2),
            "big8_weather_dd": round(float(r.big8_weather_dd), 2),
            "qqq_dd": round(float(r.qqq_dd), 2),
            "exposure_5050": round(float(r.exposure_5050), 3),
            "exposure_l1": round(float(r.exposure_l1), 3),
            "regime_5050": str(r.regime_5050),
            "state_l1": str(r.state_l1),
            "qqq_vol_pct": round(float(r.qqq_vol_pct), 1),
        }
        for d, r in wk.iterrows()
    ]

    # 1999 -> latest monthly curve for Vol-Target QQQ
    vt_curve = pd.DataFrame(
        {
            "voltarget_15x": navvt_df[vt15_col] / float(navvt_df[vt15_col].iloc[0]),
            "voltarget_10x": navvt_df[vt10_col] / float(navvt_df[vt10_col].iloc[0]),
            "qqq": navvt_df[qqq_vt_col] / float(navvt_df[qqq_vt_col].iloc[0]),
        }
    )
    vt_curve["voltarget_dd"] = _drawdown_pct(vt_curve["voltarget_15x"])
    vt_curve["qqq_dd"] = _drawdown_pct(vt_curve["qqq"])
    mo = _sample_endpoints(vt_curve, "ME")
    voltarget_1999_monthly = [
        {
            "date": d.strftime("%Y-%m-%d"),
            "voltarget_15x": round(float(r.voltarget_15x), 4),
            "voltarget_10x": round(float(r.voltarget_10x), 4),
            "qqq": round(float(r.qqq), 4),
            "voltarget_dd": round(float(r.voltarget_dd), 2),
            "qqq_dd": round(float(r.qqq_dd), 2),
        }
        for d, r in mo.iterrows()
    ]

    # Calendar year tables
    cal_5050 = [
        {
            "year": int(y),
            "strategy": round(float(r["Big Eight 50/50 (1.0x)"]), 2),
            "weather": round(float(r["Big Eight Weather Plan (1.0x)"]), 2),
            "qqq": round(float(r["QQQ buy & hold"]), 2),
            "diff_vs_qqq": round(float(r["Big Eight 50/50 (1.0x)"] - r["QQQ buy & hold"]), 2),
        }
        for y, r in cal50_df.iterrows()
    ]
    cal_l1 = [
        {
            "year": int(y),
            "strategy": round(float(r["Big Eight L1 Shield (1.0x)"]), 2),
            "b5050": round(float(r["Big Eight 50/50 (1.0x)"]), 2),
            "qqq": round(float(r["QQQ buy & hold"]), 2),
            "diff_vs_qqq": round(float(r["Big Eight L1 Shield (1.0x)"] - r["QQQ buy & hold"]), 2),
        }
        for y, r in call1_df.iterrows()
    ]
    cal_weather = [
        {
            "year": int(y),
            "strategy": round(float(r["Big Eight Weather Plan (1.0x)"]), 2),
            "qqq": round(float(r["QQQ buy & hold"]), 2),
            "diff_vs_qqq": round(float(r["Big Eight Weather Plan (1.0x)"] - r["QQQ buy & hold"]), 2),
        }
        for y, r in cal50_df.iterrows()
    ]
    cal_vt = [
        {
            "year": int(y),
            "strategy": round(float(r[vt15_col]), 2),
            "voltarget_10x": round(float(r[vt10_col]), 2),
            "qqq": round(float(r[qqq_vt_col]), 2),
            "diff_vs_qqq": round(float(r[vt15_col] - r[qqq_vt_col]), 2),
        }
        for y, r in calvt_df.iterrows()
    ]

    # Lineups history
    lineups_history = []
    for qd, g in lineups_df.groupby("quarter_date", sort=True):
        g_s = g.sort_values("rank")
        lineups_history.append(
            {
                "quarter_date": str(qd),
                "stocks": [
                    {
                        "symbol": str(x.symbol),
                        "weight_pct": round(float(x.weight_pct), 2),
                        "market_cap_bn": round(float(x.market_cap_bn), 2),
                    }
                    for x in g_s.itertuples()
                ],
            }
        )

    # SGOV price
    sgov_path = REPO / "data" / "cache" / "alpaca_sip_daily" / "SGOV.csv"
    sgov_px = None
    if sgov_path.exists():
        sg_df = pd.read_csv(sgov_path)
        sgov_px = round(float(sg_df["close"].iloc[-1]), 2)

    current_basket = [
        {
            "symbol": h["symbol"],
            "basket_weight_pct": h["basket_weight_pct"],
            "spot_price": h["spot_price"],
        }
        for h in sig_5050.get("holdings", [])
        if h.get("role") == "STOCK"
    ]

    # Compact Monte Carlo summary for big8_5050
    mc_compact = {
        "rolling_windows": {
            hz: {
                k: mc50["rolling_windows"][hz][k]
                for k in ("50/50 Big-8 1.0x", "Current Weather", "QQQ B&H")
            }
            for hz in ("3Y", "5Y", "10Y")
        },
        "bootstrap_5y_10k": {
            k: mc50["battery1_5y"]["stats"][k]
            for k in ("50/50 Big-8 1.0x", "Current Weather", "QQQ B&H")
        },
        "nightmare_dotcom_gfc": {
            k: mc50["battery3_nightmare_b_crash"][k]
            for k in ("50/50 Big-8 1.0x", "Current Weather", "QQQ B&H", "Passive Big-8")
        },
        "friction_ladder": mc50["friction_ladder"],
        "delay_ladder": mc50["delay_ladder"],
        "alpha_hac_5050": {
            "alpha_pct": mc50["detailed_stats"]["50/50 Big-8 1.0x"]["alpha_pct"],
            "beta": mc50["detailed_stats"]["50/50 Big-8 1.0x"]["beta"],
            "alpha_t": mc50["detailed_stats"]["50/50 Big-8 1.0x"]["alpha_t"],
            "alpha_p": mc50["detailed_stats"]["50/50 Big-8 1.0x"]["alpha_p"],
            "up_capture_pct": mc50["detailed_stats"]["50/50 Big-8 1.0x"]["up_capture_pct"],
            "dn_capture_pct": mc50["detailed_stats"]["50/50 Big-8 1.0x"]["dn_capture_pct"],
        },
    }

    payload: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "repo": "amitra123456/qqq_alpha_engine",
        "raw_url": "https://raw.githubusercontent.com/amitra123456/qqq_alpha_engine/main/data/dashboard_state.json",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "as_of_date": s50["end"],
        "market": {
            "qqq_close": s50["latest_signal"]["qqq_close"],
            "qqq_vol21_pct": s50["latest_signal"]["qqq_vol_pct"],
            "ema50": s50["latest_signal"]["ema_fast"],
            "ema200": s50["latest_signal"]["ema_slow"],
            "flip_to_bear_ema50": sig_5050.get("flip_to_bear_ema_fast"),
            "flip_to_bull_ema50": sig_5050.get("flip_to_bull_ema_fast"),
            "primary_state": s50["latest_signal"]["primary_state"],
            "secondary_state": s50["latest_signal"]["secondary_state"],
            "regime_4bucket": s50["latest_signal"]["regime_4bucket"],
            "sgov_price": sgov_px,
            "latest_lineup_quarter": sig_5050.get("lineup_quarter"),
            "current_big8_basket": current_basket,
        },
        "benchmarks": {
            "qqq_2011": s50["metrics"]["QQQ buy & hold"],
            "qqq_1999": svt["full_period"][qqq_vt_col],
        },
        "strategies": [
            {
                "id": "big8_5050",
                "folder": "strategies/big8_5050",
                "manual_path": "strategies/big8_5050/STRATEGY_MANUAL.md",
                "name": "Big Eight 50/50 Blend",
                "short_name": "Big-8 50/50",
                "badge": "NO LEVERAGE · 1.0x",
                "tagline": "Top-8 Nasdaq-100 cap-weighted + 50% Weather (20%/Vol21) + 50% F2_med (EMA 50/200 ±2.5%).",
                "max_exposure": 1.0,
                "window": f"{s50['start']} to {s50['end']}",
                "parameters": s50["parameters"],
                "metrics": s50["metrics"]["Big Eight 50/50 (1.0x)"],
                "calendar_years_beating_qqq": s50["calendar_years_beating_qqq"],
                "calendar_years_beating_weather": s50["calendar_years_beating_weather"],
                "n_calendar_years": s50["n_calendar_years"],
                "periods": _period_rows(p50_df, "Big Eight 50/50 (1.0x)"),
                "calendar_years": cal_5050,
                "live": sig_5050,
                "recent_trades": log50_df.tail(25).to_dict(orient="records"),
                "monte_carlo": mc_compact,
            },
            {
                "id": "big8_l1",
                "folder": "strategies/big8_l1",
                "manual_path": "strategies/big8_l1/STRATEGY_MANUAL.md",
                "name": "Big Eight L1 Shield",
                "short_name": "Big-8 L1",
                "badge": "CRASH SHIELD · 1.0x",
                "tagline": "0% stocks in confirmed bears (EMA50<EMA200×0.975) + fast EMA(20/200) recovery.",
                "max_exposure": 1.0,
                "window": f"{sl1['start']} to {sl1['end']}",
                "parameters": sl1["parameters"],
                "metrics": sl1["metrics"]["Big Eight L1 Shield (1.0x)"],
                "calendar_years_beating_qqq": sl1["calendar_years_beating_qqq"],
                "calendar_years_beating_5050": sl1["calendar_years_beating_5050"],
                "n_calendar_years": sl1["n_calendar_years"],
                "periods": _period_rows(pl1_df, "Big Eight L1 Shield (1.0x)"),
                "calendar_years": cal_l1,
                "live": sig_l1,
                "recent_trades": logl1_df.tail(25).to_dict(orient="records"),
                "l1_mc": {
                    **mcl1["b2_mc_5y_10k"]["L1 + EMA20/200 Rec"],
                    "crash_med_mdd": mcl1["b3_dotcom_gfc_crash"]["L1 + EMA20/200 Rec"]["med_mdd"],
                    "qqq_crash_med_mdd": mcl1["b3_dotcom_gfc_crash"]["QQQ B&H"]["med_mdd"],
                    "crash_beat_5050_pct": mcl1["b3_dotcom_gfc_crash"]["L1 + EMA20/200 Rec"]["p_gt_5050_cal"],
                    "rolling_10y_beat_qqq_pct": l1_roll10_beat,
                    "q27y": mcl1["q27y_baselines"]["L1 + EMA20/200 Rec"],
                    "grid_beat_5050": mcl1["b1_grid_summary"]["b8_l1_beat_5050_cagr_and_cal"],
                    "grid_total": mcl1["b1_grid_summary"]["n_combos"],
                },
            },
            {
                "id": "big8_weather",
                "folder": "strategies/big8_weather",
                "manual_path": "strategies/big8_weather/STRATEGY_MANUAL.md",
                "name": "Big Eight Weather Plan",
                "short_name": "Big-8 Weather",
                "badge": "NO LEVERAGE · 1.0x",
                "tagline": "Top-8 Nasdaq-100 cap-weighted scaled purely by min(1.0, 20% / QQQ 21-day vol).",
                "max_exposure": 1.0,
                "window": f"{s50['start']} to {s50['end']}",
                "metrics": s50["metrics"]["Big Eight Weather Plan (1.0x)"],
                "periods": _period_rows(p50_df, "Big Eight Weather Plan (1.0x)"),
                "calendar_years": cal_weather,
                "live": sig_weather,
                "recent_trades": logw_df.tail(25).to_dict(orient="records"),
            },
            {
                "id": "voltarget_qqq",
                "folder": "strategies/voltarget_qqq",
                "manual_path": "strategies/voltarget_qqq/STRATEGY_MANUAL.md",
                "name": "Volatility-Target QQQ (v6.0.0)",
                "short_name": "Vol-Target QQQ",
                "badge": "QLD · MAX 1.5x",
                "tagline": "QQQ volatility target 20% (up to 1.5x via QLD, zero margin) with T-bill cash.",
                "max_exposure": 1.5,
                "window": f"{svt['start']} to {svt['end']}",
                "metrics": {
                    **svt["full_period"][vt15_col],
                    "turnover_x_per_yr": round(float(svt["turnover_x_per_year"][vt15_col]), 2),
                    "years_beating_qqq": int(svt["years_beating_qqq"][vt15_col]),
                    "n_calendar_years": int(svt["n_years"]),
                },
                "periods": _period_rows(pvt_df, vt15_col),
                "calendar_years": cal_vt,
                "sensitivity": svt["sensitivity"],
                "parameter_grid_summary": svt["parameter_grid"],
                "live": sig_vt,
            },
        ],
        "curves": {
            "common_2011_weekly": common_2011_weekly,
            "voltarget_1999_monthly": voltarget_1999_monthly,
        },
        "dca_schedules": {
            "window": dca["window"],
            "default_initial": dca["initial"],
            "default_annual": dca["annual"],
            "n_rolling_5y_windows": dca["n_rolling_5y_windows"],
            "cadences": ["Lump Sum", "1w", "2w", "3w", "4w", "1m", "2m", "3m", "4m", "6m", "12m"],
            "mode1_steady_savings": dca["mode1_primary"],
            "mode2_tbill_sweep": dca["mode2_tbill_sweep"],
            "heavy_dca_25k_24k": dca["heavy_dca_25k_24k"],
            "rolling_5y_dca": dca["rolling_5y_dca"],
        },
        "lineups_history": lineups_history,
    }
    return _clean(payload)


def main() -> None:
    state = build_state()
    text = json.dumps(state, separators=(",", ":"), allow_nan=False)
    TARGET.write_text(text, encoding="utf-8")
    size_kb = TARGET.stat().st_size / 1024.0
    print(f"Wrote {TARGET} ({size_kb:.1f} KB)")
    print(
        f"  as_of={state['as_of_date']} | strategies={len(state['strategies'])} | "
        f"weekly_pts={len(state['curves']['common_2011_weekly'])} | "
        f"monthly_pts={len(state['curves']['voltarget_1999_monthly'])} | "
        f"lineups={len(state['lineups_history'])} | "
        f"dca_cadences={len(state['dca_schedules']['cadences'])}"
    )


if __name__ == "__main__":
    main()
