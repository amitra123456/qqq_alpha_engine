"""
Timing Overlay Comparison on Cleaned Big-8 Nasdaq-100 Basket (2011-02-01 -> latest)
===================================================================================
Strictly causal: signals computed from Close[t-1], executed at Open[t].
10 bps cost per traded dollar; idle cash earns 1-day-lagged DTB3 T-bill yield.
No margin: leverage >= 1.0x uses real QLD (2x Nasdaq-100 ETF).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
for p in (PROJECT_ROOT, REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.big8_data import load_lineups
from scripts.run_big8_backtest import CAL_START, COST_BPS, DEADBAND, LOOKBACK, MAX_EXPOSURE, START, TARGET_VOL, build_basket, qqq_vol
from scripts.run_voltarget_backtest import leg_returns, load_data, simulate, target_exposure

OUT = PROJECT_ROOT / "data" / "outputs"
PERIODS = [
    ("Full (2011-2026)", None, None),
    ("2011 to mid-2016", None, "2016-06-30"),
    ("Mid-2016 to 2019", "2016-07-01", "2019-12-31"),
    ("2020 to 2022", "2020-01-01", "2022-12-31"),
    ("2023 to 2026", "2023-01-01", None),
]


def simulate_basket_with_qld(
    basket: pd.DataFrame,
    qld_open: pd.Series,
    qld_close: pd.Series,
    w_basket: pd.Series,
    w_qld: pd.Series,
    rf: pd.Series,
    start: str = START,
    cost_bps: float = COST_BPS,
    deadband: float = 0.0,
) -> Tuple[pd.Series, pd.Series, int]:
    """Share-level simulation holding w_basket in Top-8 basket, w_qld in QLD, remainder in T-bills."""
    idx = basket.index
    bo, bc = basket["open"].values, basket["close"].values
    b_on = np.r_[0.0, bo[1:] / bc[:-1] - 1.0]
    b_in = bc / bo - 1.0

    qo = qld_open.reindex(idx).ffill().values
    qc = qld_close.reindex(idx).ffill().values
    q_on = np.r_[0.0, qo[1:] / qc[:-1] - 1.0]
    q_in = qc / qo - 1.0

    r_f = rf.reindex(idx).fillna(0.0).values
    tb = w_basket.reindex(idx).fillna(0.0).values
    tq = w_qld.reindex(idx).fillna(0.0).values
    cost = cost_bps / 10000.0

    i0 = int(np.searchsorted(idx.values, start))
    vb = vq = 0.0
    cash = 100000.0
    navs, expo = [], []
    trades = 0
    prev_tgt = None
    for i in range(i0, len(idx)):
        vb *= 1.0 + b_on[i]
        vq *= 1.0 + q_on[i]
        nav_open = vb + vq + cash
        wb_tgt, wq_tgt = float(tb[i - 1]), float(tq[i - 1])
        wb_held = vb / nav_open if nav_open > 0 else 0.0
        wq_held = vq / nav_open if nav_open > 0 else 0.0
        if i == i0:
            need_trade = True
        elif deadband > 0:
            need_trade = abs((wb_tgt + 2 * wq_tgt) - (wb_held + 2 * wq_held)) >= deadband
        else:
            # Regime-switching overlays trade only on an actual target signal change
            need_trade = prev_tgt is None or (abs(wb_tgt - prev_tgt[0]) > 1e-4 or abs(wq_tgt - prev_tgt[1]) > 1e-4)
        if need_trade:
            traded = abs(nav_open * wb_tgt - vb) + abs(nav_open * wq_tgt - vq)
            if traded / nav_open > 1e-4:
                net = nav_open - traded * cost
                vb, vq = net * wb_tgt, net * wq_tgt
                cash = net - vb - vq
                if i != i0:
                    trades += 1
            prev_tgt = (wb_tgt, wq_tgt)
        vb *= 1.0 + b_in[i]
        vq *= 1.0 + q_in[i]
        cash *= 1.0 + r_f[i]
        nav = vb + vq + cash
        navs.append(nav)
        expo.append((vb + 2.0 * vq) / nav)
    ix = pd.to_datetime(idx[i0:])
    return pd.Series(navs, ix), pd.Series(expo, ix), trades


def metrics(nav: pd.Series, rf_daily: pd.Series, bench: pd.Series, trades: int, avg_exp: float) -> Dict[str, float]:
    n = nav.dropna()
    r = n.pct_change().dropna()
    yrs = (n.index[-1] - n.index[0]).days / 365.25
    cagr = (n.iloc[-1] / n.iloc[0]) ** (1.0 / yrs) - 1.0
    vol = r.std() * math.sqrt(252.0)
    rf_ann = rf_daily.reindex(r.index.strftime("%Y-%m-%d")).fillna(0.0).mean() * 252.0
    sharpe = (r.mean() * 252.0 - rf_ann) / vol if vol > 0 else 0.0
    dd = (n / n.cummax() - 1.0).min()
    calmar = cagr / abs(dd) if dd < 0 else 0.0

    # Calendar years beating QQQ
    df_y = pd.DataFrame({"s": n, "b": bench.reindex(n.index).dropna()}).dropna().resample("YE").last()
    yr = df_y.pct_change()
    yr.iloc[0] = df_y.iloc[0] / pd.DataFrame({"s": [n.iloc[0]], "b": [bench.reindex(n.index).iloc[0]]}).iloc[0] - 1.0
    beats = int((yr["s"] > yr["b"]).sum())
    return {
        "end_100k": round(100000.0 * n.iloc[-1] / n.iloc[0], 0),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(dd * 100.0, 2),
        "calmar": round(calmar, 2),
        "trades_yr": round(trades / yrs, 1),
        "beats_qqq": f"{beats}/{len(yr)}",
        "avg_exp_pct": round(avg_exp * 100.0, 1),
    }


def sub_cagr_dd(nav: pd.Series, a, b) -> str:
    s = nav.loc[a:b]
    if len(s) < 20:
        return "n/a"
    s = s / s.iloc[0]
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] ** (1.0 / yrs) - 1.0) * 100.0
    dd = (s / s.cummax() - 1.0).min() * 100.0
    return f"{cagr:5.1f}% ({dd:5.1f}%)"


def load_h1_weight(idx_dates: List[str]) -> Tuple[pd.Series, str]:
    """Load exact audited causal H1_ProbBlend w_twostage weight series from drop7_bounce4."""
    from drop7_bounce4.scanner import compute_scanner_signals, load_market_data
    tgt_df, macro_df = load_market_data("QQQ", use_cached=True)
    sig = compute_scanner_signals(tgt_df, macro_df, "H1_ProbBlend")
    w = sig["w_twostage"].copy()
    w.index = w.index.strftime("%Y-%m-%d")
    last_dt = str(w.index[-1])
    return w.reindex(idx_dates).ffill().fillna(1.0), last_dt


def load_yield_curve_strong_bear(idx_dates: List[str], qqq_close: pd.Series) -> pd.Series:
    """Strictly causal Strong Bear: 10Y-3M (^TNX-^IRX) un-inverted after <0% inversion in prior 252d AND QQQ < SMA200."""
    import yfinance as yf
    tnx = yf.Ticker("^TNX").history(start="2009-01-01", auto_adjust=False)["Close"]
    irx = yf.Ticker("^IRX").history(start="2009-01-01", auto_adjust=False)["Close"]
    tnx.index = tnx.index.tz_localize(None).strftime("%Y-%m-%d")
    irx.index = irx.index.tz_localize(None).strftime("%Y-%m-%d")
    yc = (tnx - irx).reindex(idx_dates).ffill()
    inv_252 = (yc < 0.0).rolling(252, min_periods=1).max() > 0
    uninv = (yc >= 0.0) & inv_252
    sma200 = qqq_close.reindex(idx_dates).rolling(200, min_periods=200).mean()
    strong_bear = uninv & (qqq_close.reindex(idx_dates) < sma200)
    return (~strong_bear).astype(float)


def main() -> None:
    df = load_data()
    cal = [d for d in df.index if d >= CAL_START]
    lineups = load_lineups(8)
    basket, _, _ = build_basket(lineups, cal, COST_BPS)
    b_idx = list(basket.index)
    qc = df["close"].reindex(b_idx)
    rf = df["rf"]

    # Signals (all strictly causal using Close[t-1] inside simulate_basket_with_qld)
    vol = qqq_vol(df["close"], LOOKBACK).reindex(b_idx)
    w_weather = (TARGET_VOL / vol).clip(upper=MAX_EXPOSURE).fillna(1.0)

    sma10 = df["close"].rolling(10).mean().reindex(b_idx)
    sma20 = df["close"].rolling(20).mean().reindex(b_idx)
    sma50 = df["close"].rolling(50).mean().reindex(b_idx)
    sma200 = df["close"].rolling(200).mean().reindex(b_idx)
    rv20 = (df["close"].pct_change().rolling(20).std(ddof=1) * math.sqrt(252.0)).reindex(b_idx)

    w_sma200 = (qc > sma200).astype(float)
    u3_bull = (sma50 > sma200) | ((qc > sma50) & (sma10 > sma20))
    w_u3 = u3_bull.astype(float)
    w_u3_135_b = np.where(u3_bull & (rv20 <= 0.18), 0.65, np.where(u3_bull, 1.0, 0.0))
    w_u3_135_q = np.where(u3_bull & (rv20 <= 0.18), 0.35, 0.0)
    w_u3_135_b = pd.Series(w_u3_135_b, index=b_idx)
    w_u3_135_q = pd.Series(w_u3_135_q, index=b_idx)

    w_yc = load_yield_curve_strong_bear(b_idx, df["close"])

    # H1 Drop7 & Option 4 (50% U3 + 50% H1)
    h1_ok = True
    h1_last = ""
    try:
        w_h1, h1_last = load_h1_weight(b_idx)
        w_opt4 = 0.5 * w_u3 + 0.5 * w_h1
    except Exception as ex:
        print(f"[WARN] Could not load H1_ProbBlend signal: {ex}")
        h1_ok = False

    zeros = pd.Series(0.0, index=b_idx)
    ones = pd.Series(1.0, index=b_idx)

    # Benchmarks
    qqq_bar = df.loc[b_idx[0]:, ["open", "close"]]
    nav_qqq, exp_qqq, _ = simulate_basket_with_qld(qqq_bar, df["qld_open"], df["qld_close"], ones, zeros, rf, START, COST_BPS, 0.0)
    nav_v6, exp_v6, _ = simulate(df, target_exposure(df["close"], 0.20, 1.5, 21), COST_BPS, DEADBAND, "qld", start=START)

    configs = [
        ("Passive Clean Top-8 (No Timing)", ones, zeros, 0.0, None),
        ("Big-8 + Weather Vol20 (1.0x, active)", w_weather, zeros, DEADBAND, None),
        ("Big-8 + Simple 200d SMA (clean v5)", w_sma200, zeros, 0.0, None),
        ("Big-8 + U3 (1.0x unlevered)", w_u3, zeros, 0.0, None),
        ("Big-8 + U3 Calm-Bull (1.35x via QLD)", w_u3_135_b, w_u3_135_q, 0.0, None),
        ("Big-8 + Yield-Curve Strong Bear", w_yc, zeros, 0.0, None),
    ]
    if h1_ok:
        configs.append((f"Big-8 + Drop7 H1 (to {h1_last})", w_h1, zeros, 0.0, h1_last))
        configs.append((f"Big-8 + Opt4 50/50 U3+H1 (to {h1_last})", w_opt4, zeros, 0.0, h1_last))

    results: List[dict] = []
    nav_map: Dict[str, pd.Series] = {}

    for label, wb, wq, db, end_cap in configs:
        nav, expo, tr = simulate_basket_with_qld(basket, df["qld_open"], df["qld_close"], wb, wq, rf, START, COST_BPS, db)
        if end_cap:
            nav = nav.loc[:end_cap]
            expo = expo.loc[:end_cap]
        nav_map[label] = nav
        m = metrics(nav, rf, nav_qqq, tr, float(expo.mean()))
        row = {"strategy": label, "end_date": str(nav.index[-1].date()), **m}
        for plab, a, b in PERIODS:
            row[plab] = sub_cagr_dd(nav, a, b)
        results.append(row)

    for label, nav, expo, tr in [
        ("BENCH: QQQ Buy & Hold", nav_qqq, exp_qqq, 0),
        ("BENCH: v6 Vol-Target QQQ (1.5x QLD)", nav_v6, exp_v6, 0),
    ]:
        nav_map[label] = nav
        m = metrics(nav, rf, nav_qqq, tr, float(expo.mean()))
        row = {"strategy": label, "end_date": str(nav.index[-1].date()), **m}
        for plab, a, b in PERIODS:
            row[plab] = sub_cagr_dd(nav, a, b)
        results.append(row)

    res_df = pd.DataFrame(results)
    OUT.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(OUT / "big8_timing_overlay_comparison.csv", index=False)

    print("=" * 124)
    print(f"  CLEANED BIG-8 TIMING OVERLAY COMPARISON ({START} -> {nav_qqq.index[-1].date()}, 10 bps cost, DTB3 cash)")
    print("=" * 124)
    cols = ["strategy", "end_100k", "cagr_pct", "vol_pct", "sharpe", "max_dd_pct", "calmar", "trades_yr", "beats_qqq", "avg_exp_pct"]
    print(res_df[cols].to_string(index=False))

    print("\n" + "=" * 124)
    print("  SUB-PERIOD CAGR (MAX DD)")
    print("=" * 124)
    pcols = ["strategy"] + [p[0] for p in PERIODS[1:]]
    print(res_df[pcols].to_string(index=False))
    print(f"\nSaved -> {OUT / 'big8_timing_overlay_comparison.csv'}")


if __name__ == "__main__":
    main()
