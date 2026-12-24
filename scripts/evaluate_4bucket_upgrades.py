"""
Evaluate Upgrading QQQ Alpha Engine (Big-8 & v6 Vol-Target QQQ) with 4-Bucket Regimes
=====================================================================================
Strictly read-only with respect to existing production configs & outputs.
Strictly causal: Close[t-1] signal -> Open[t] next-open execution, share-level drift,
10 bps cost per traded dollar (plus 20/30 bps stress), prior-day DTB3 T-bill yield,
real QLD from 2006-06-21 (synthetic 2x from leg_returns prior), zero margin debt.
"""
from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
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
from scripts.run_big8_backtest import CAL_START, COST_BPS, DEADBAND, LOOKBACK, MAX_EXPOSURE, START as B8_START, TARGET_VOL, build_basket, qqq_vol
from scripts.run_voltarget_backtest import START as V6_START, leg_returns, load_data, target_exposure
from research.qqq_4bucket_lab.shared_eval import (
    BEAR,
    BEAR_PULLBACK,
    BUCKET_NAMES,
    BULL,
    BULL_PULLBACK,
    apply_hysteresis_state,
    apply_threshold_hysteresis,
)

OUT = PROJECT_ROOT / "data" / "outputs"
ARTIFACT_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\4280d598-e8cb-40ef-84c8-11460581ef80")


def compute_f2_med(close: pd.Series, band: float = 0.025) -> Tuple[pd.Series, Dict[str, pd.Series]]:
    """IS-frozen overall winner F2_med: EMA X(50/200) +/-2.5% x Close/EMA50 +/-2.5%, c=1."""
    c = close.astype(float)
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()
    prim = apply_hysteresis_state(ema50, ema200, band_pct=band, min_confirm_days=1, init_state=1)
    sec = apply_hysteresis_state(c, ema50, band_pct=band, min_confirm_days=1, init_state=1)
    b = np.where(prim == 1, np.where(sec == 1, BULL, BULL_PULLBACK), np.where(sec == 1, BEAR_PULLBACK, BEAR))
    return pd.Series(b, index=close.index, dtype="int8"), {"ema50": ema50, "ema200": ema200, "prim": prim, "sec": sec}


def compute_f7c_combined(close: pd.Series) -> pd.Series:
    """IS-frozen Vol/U3 runner-up F7c_combined: U3 +/-2% (c=2) x (Close/SMA50 OR RV20=26% +/-2%)."""
    c = close.astype(float)
    sma10 = c.rolling(10, min_periods=10).mean()
    sma20 = c.rolling(20, min_periods=20).mean()
    sma50 = c.rolling(50, min_periods=50).mean()
    sma200 = c.rolling(200, min_periods=200).mean()
    rv20 = c.pct_change().rolling(20, min_periods=20).std(ddof=1) * math.sqrt(252.0)

    cross_bull = apply_hysteresis_state(sma50, sma200, band_pct=0.02, min_confirm_days=2, init_state=1)
    px_sma50_fast = apply_hysteresis_state(c, sma50, band_pct=0.02, min_confirm_days=2, init_state=1)
    u3_bull = (cross_bull == 1) | ((px_sma50_fast == 1) & (sma10 > sma20))

    sec_ma = apply_hysteresis_state(c, sma50, band_pct=0.02, min_confirm_days=1, init_state=1)
    # calm=+1 when RV20 < 0.24, stressed=-1 when RV20 > 0.28
    rv_calm = apply_threshold_hysteresis(rv20, upper=0.28, lower=0.24, min_confirm_days=2, init_state=-1)
    # Note: apply_threshold_hysteresis returns +1 when > upper (stressed) and -1 when < lower (calm)
    # Invert so +1 = calm (healthy), -1 = high-vol stress!
    sec_rv = -rv_calm
    sec_healthy = (sec_ma == 1) | (sec_rv == 1)

    b = np.where(u3_bull, np.where(sec_healthy, BULL, BULL_PULLBACK), np.where(sec_healthy, BEAR_PULLBACK, BEAR))
    return pd.Series(b, index=close.index, dtype="int8")


def simulate_two_leg(
    asset_on: np.ndarray,
    asset_in: np.ndarray,
    lev_on: np.ndarray,
    lev_in: np.ndarray,
    rf: np.ndarray,
    idx: List[str],
    w_asset: pd.Series,
    w_lev: pd.Series,
    start: str,
    cost_bps: float = 10.0,
    deadband: float = 0.0,
    force_on_regime: pd.Series | None = None,
) -> Tuple[pd.Series, pd.Series, int, float]:
    """Share-level simulation: w_asset in core asset, w_lev in QLD (2x), rest in T-bills (no margin)."""
    wa = w_asset.reindex(idx).fillna(0.0).values
    wl = w_lev.reindex(idx).fillna(0.0).values
    reg = force_on_regime.reindex(idx).fillna(-1).values if force_on_regime is not None else None
    cost = cost_bps / 10000.0

    i0 = int(np.searchsorted(np.asarray(idx), start))
    va = vl = 0.0
    cash = 100000.0
    navs, expos = [], []
    trades = 0
    total_turn = 0.0
    prev_tgt = None
    prev_reg = None

    for i in range(i0, len(idx)):
        va *= 1.0 + asset_on[i]
        vl *= 1.0 + lev_on[i]
        nav_open = va + vl + cash
        wa_t, wl_t = float(wa[i - 1]), float(wl[i - 1])
        wa_h = va / nav_open if nav_open > 0 else 0.0
        wl_h = vl / nav_open if nav_open > 0 else 0.0
        exp_t = wa_t + 2.0 * wl_t
        exp_h = wa_h + 2.0 * wl_h
        cur_reg = int(reg[i - 1]) if reg is not None else -1

        if i == i0:
            need = True
        elif deadband > 0.0:
            crossed_one = (exp_h <= 1.0 < exp_t) or (exp_t <= 1.0 < exp_h)
            reg_flip = (reg is not None) and (cur_reg != prev_reg)
            hit_zero = (exp_t == 0.0 and exp_h > 1e-4)
            need = reg_flip or hit_zero or crossed_one or (abs(exp_t - exp_h) >= deadband)
        else:
            need = (prev_tgt is None) or (abs(wa_t - prev_tgt[0]) > 1e-4) or (abs(wl_t - prev_tgt[1]) > 1e-4)

        if need:
            traded = abs(nav_open * wa_t - va) + abs(nav_open * wl_t - vl)
            if traded / nav_open > 1e-4 or i == i0:
                net = nav_open - traded * cost
                va, vl = net * wa_t, net * wl_t
                cash = net - va - vl
                if i != i0:
                    trades += 1
                    total_turn += traded / nav_open
            prev_tgt = (wa_t, wl_t)
            prev_reg = cur_reg

        va *= 1.0 + asset_in[i]
        vl *= 1.0 + lev_in[i]
        cash *= 1.0 + rf[i]
        nav = va + vl + cash
        navs.append(nav)
        expos.append((va + 2.0 * vl) / nav)

    ix = pd.to_datetime(idx[i0:])
    yrs = (ix[-1] - ix[0]).days / 365.25
    return pd.Series(navs, ix), pd.Series(expos, ix), trades, total_turn / yrs


def calc_stats(nav: pd.Series, expo: pd.Series, rf_s: pd.Series, qqq_bh: pd.Series, trades: int, turn_yr: float, a=None, b=None) -> dict:
    s = nav.loc[a:b].dropna()
    e = expo.loc[a:b].dropna()
    qb = qqq_bh.loc[s.index[0]:s.index[-1]].dropna()
    r = s.pct_change().dropna()
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (s.iloc[-1] / s.iloc[0]) ** (1.0 / yrs) - 1.0
    vol = r.std() * math.sqrt(252.0)
    rf_ann = rf_s.reindex(r.index.strftime("%Y-%m-%d")).fillna(0.0).mean() * 252.0
    sharpe = (r.mean() * 252.0 - rf_ann) / vol if vol > 0 else 0.0
    dd = (s / s.cummax() - 1.0).min()
    calmar = cagr / abs(dd) if dd < 0 else 0.0
    # Calendar years beating QQQ
    df_y = pd.DataFrame({"s": s, "b": qb.reindex(s.index)}).dropna().resample("YE").last()
    yr = df_y.pct_change()
    yr.iloc[0] = df_y.iloc[0] / pd.Series({"s": s.iloc[0], "b": qb.iloc[0]}) - 1.0
    beats = int((yr["s"] > yr["b"]).sum())
    return {
        "end_100k": round(100000.0 * s.iloc[-1] / s.iloc[0], 0),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "max_dd_pct": round(dd * 100.0, 2),
        "calmar": round(calmar, 2),
        "avg_exp_pct": round(float(e.mean()) * 100.0, 1),
        "trades_yr": round(trades / yrs, 1) if (a is None and b is None) else None,
        "turn_yr": round(turn_yr, 2) if (a is None and b is None) else None,
        "beats_qqq": f"{beats}/{len(yr)}",
    }


def sub_str(nav: pd.Series, a, b) -> str:
    s = nav.loc[a:b].dropna()
    if len(s) < 20:
        return "n/a"
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    c = ((s.iloc[-1] / s.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0
    dd = (s / s.cummax() - 1.0).min() * 100.0
    return f"{c:5.1f}% ({dd:5.1f}%)"


def check_weights_truncation(close_full: pd.Series, cutoffs: List[str]) -> None:
    b2_full, _ = compute_f2_med(close_full)
    b7_full = compute_f7c_combined(close_full)
    for cut in cutoffs:
        c_sub = close_full.loc[:cut]
        b2_sub, _ = compute_f2_med(c_sub)
        b7_sub = compute_f7c_combined(c_sub)
        d2 = int((b2_full.loc[:cut] != b2_sub).sum())
        d7 = int((b7_full.loc[:cut] != b7_sub).sum())
        assert d2 == 0 and d7 == 0, f"LOOKAHEAD DETECTED at {cut}: F2_diffs={d2}, F7c_diffs={d7}"
    print(f"[PASS] Zero-lookahead truncation check passed (0 diffs at {cutoffs})")


def main() -> None:
    df = load_data()
    full_idx = list(df.index)
    q_on, q_in, l_on, l_in, rf_arr = leg_returns(df, synthetic_only=False)
    rf_s = df["rf"]

    # Inline zero-lookahead check
    check_weights_truncation(df["close"], ["2020-03-23", "2022-06-16", "2026-06-30"])

    # Compute causal signals on full QQQ close history
    f2, f2_det = compute_f2_med(df["close"], band=0.025)
    f7c = compute_f7c_combined(df["close"])
    vol21 = qqq_vol(df["close"], LOOKBACK)
    rv20 = df["close"].pct_change().rolling(20, min_periods=20).std(ddof=1) * math.sqrt(252.0)
    vt_10 = (TARGET_VOL / vol21).clip(upper=1.0).fillna(1.0)
    vt_15 = (TARGET_VOL / vol21).clip(upper=1.5).fillna(1.0)

    zeros = pd.Series(0.0, index=full_idx)
    ones = pd.Series(1.0, index=full_idx)

    # =========================================================================
    # PART A: CLEANED BIG-8 BASKET (2011-02-01 -> 2026-12-24)
    # =========================================================================
    cal = [d for d in df.index if d >= CAL_START]
    lineups = load_lineups(8)
    basket, _, _ = build_basket(lineups, cal, COST_BPS)
    b_idx = list(basket.index)
    bo, bc = basket["open"].values, basket["close"].values
    b_on = np.r_[0.0, bo[1:] / bc[:-1] - 1.0]
    b_in = bc / bo - 1.0
    pos_map = {d: i for i, d in enumerate(full_idx)}
    bl_on = np.array([l_on[pos_map[d]] for d in b_idx])
    bl_in = np.array([l_in[pos_map[d]] for d in b_idx])
    bq_on = np.array([q_on[pos_map[d]] for d in b_idx])
    bq_in = np.array([q_in[pos_map[d]] for d in b_idx])
    brf = np.array([rf_arr[pos_map[d]] for d in b_idx])

    f2_b = f2.reindex(b_idx)
    f7c_b = f7c.reindex(b_idx)
    vt10_b = vt_10.reindex(b_idx)
    rv20_b = rv20.reindex(b_idx)
    zb = pd.Series(0.0, index=b_idx)
    ob = pd.Series(1.0, index=b_idx)

    qqq_b8_nav, qqq_b8_exp, _, _ = simulate_two_leg(bq_on, bq_in, bl_on, bl_in, brf, b_idx, ob, zb, B8_START, 10.0, 0.0)

    def _split_calm(reg_s: pd.Series, rv_s: pd.Series, calm_lev=1.35, bpb_w=1.0, brpb_w=0.25):
        wa = np.where((reg_s == BULL) & (rv_s <= 0.18), 2.0 - calm_lev,
             np.where(reg_s == BULL, 1.0,
             np.where(reg_s == BULL_PULLBACK, bpb_w,
             np.where(reg_s == BEAR_PULLBACK, brpb_w, 0.0))))
        wl = np.where((reg_s == BULL) & (rv_s <= 0.18), calm_lev - 1.0, 0.0)
        return pd.Series(wa, index=reg_s.index), pd.Series(wl, index=reg_s.index)

    b4_wa = pd.Series(np.where(f2_b == BULL, 1.0, np.where(f2_b == BULL_PULLBACK, vt10_b, np.where(f2_b == BEAR_PULLBACK, np.minimum(0.25, vt10_b), 0.0))), index=b_idx)
    b5_wa, b5_wl = _split_calm(f2_b, rv20_b, calm_lev=1.35, bpb_w=1.0, brpb_w=0.25)

    part_a_specs = [
        ("QQQ Buy & Hold", bq_on, bq_in, ob, zb, 0.0, None),
        ("Passive Clean Big-8 (100%)", b_on, b_in, ob, zb, 0.0, None),
        ("Current: Big-8 Weather Vol20 (1.0x)", b_on, b_in, vt10_b, zb, DEADBAND, None),
        ("B1: Big-8 + F2_med (100/50/25/0)", b_on, b_in, f2_b.map({0: 1.0, 1: 0.5, 2: 0.25, 3: 0.0}), zb, 0.0, None),
        ("B2: Big-8 + F2_med (100/100/25/0)", b_on, b_in, f2_b.map({0: 1.0, 1: 1.0, 2: 0.25, 3: 0.0}), zb, 0.0, None),
        ("B3: Big-8 + F2_med (100/100/0/0)", b_on, b_in, f2_b.map({0: 1.0, 1: 1.0, 2: 0.0, 3: 0.0}), zb, 0.0, None),
        ("B4: Big-8 + F2_med Gated Weather", b_on, b_in, b4_wa, zb, DEADBAND, f2_b),
        ("B5: Big-8 + F2_med Calm 1.35x QLD", b_on, b_in, b5_wa, b5_wl, 0.0, None),
        ("B6: Big-8 + F7c U3 (100/100/25/0)", b_on, b_in, f7c_b.map({0: 1.0, 1: 1.0, 2: 0.25, 3: 0.0}), zb, 0.0, None),
    ]

    rows_a = []
    navs_a: Dict[str, pd.Series] = {}
    for name, a_on, a_in, wa, wl, db, reg_f in part_a_specs:
        nav, exp, tr, turn = simulate_two_leg(a_on, a_in, bl_on, bl_in, brf, b_idx, wa, wl, B8_START, 10.0, db, reg_f)
        nav20, _, _, _ = simulate_two_leg(a_on, a_in, bl_on, bl_in, brf, b_idx, wa, wl, B8_START, 20.0, db, reg_f)
        nav30, _, _, _ = simulate_two_leg(a_on, a_in, bl_on, bl_in, brf, b_idx, wa, wl, B8_START, 30.0, db, reg_f)
        navs_a[name] = nav
        st = calc_stats(nav, exp, rf_s, qqq_b8_nav, tr, turn)
        yrs = (nav.index[-1] - nav.index[0]).days / 365.25
        rows_a.append({
            "strategy": name, **st,
            "cagr_20bps": round(((nav20.iloc[-1] / nav20.iloc[0]) ** (1 / yrs) - 1) * 100, 2),
            "cagr_30bps": round(((nav30.iloc[-1] / nav30.iloc[0]) ** (1 / yrs) - 1) * 100, 2),
            "pre_oos_11_18": sub_str(nav, None, "2018-12-31"),
            "oos_19_26": sub_str(nav, "2019-01-01", None),
            "s11_16": sub_str(nav, None, "2016-06-30"),
            "s16_19": sub_str(nav, "2016-07-01", "2019-12-31"),
            "s20_22": sub_str(nav, "2020-01-01", "2022-12-31"),
            "s23_26": sub_str(nav, "2023-01-01", None),
        })
    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(OUT / "qqq_alpha_4bucket_upgrades_big8.csv", index=False)

    # =========================================================================
    # PART B: v6 VOL-TARGET QQQ (27.5 YEARS: 1999-04-12 -> 2026-12-24)
    # =========================================================================
    qqq_27_nav, _, _, _ = simulate_two_leg(q_on, q_in, l_on, l_in, rf_arr, full_idx, ones, zeros, V6_START, 10.0, 0.0)

    def _split_vt_gated(vt_s: pd.Series, reg_s: pd.Series, brpb_cap: float = 0.25, bpb_mode: str = "cap1"):
        w_eff = np.where(reg_s == BULL, vt_s,
                np.where(reg_s == BULL_PULLBACK, (1.0 if bpb_mode == "flat1" else np.minimum(1.0, vt_s)),
                np.where(reg_s == BEAR_PULLBACK, np.minimum(brpb_cap, vt_s) if brpb_cap > 0 else 0.0, 0.0)))
        wa = np.where(w_eff <= 1.0, w_eff, 2.0 - w_eff)
        wl = np.where(w_eff <= 1.0, 0.0, w_eff - 1.0)
        return pd.Series(wa, index=reg_s.index), pd.Series(wl, index=reg_s.index)

    v6_wa = pd.Series(np.where(vt_15 <= 1.0, vt_15, 2.0 - vt_15), index=full_idx)
    v6_wl = pd.Series(np.where(vt_15 <= 1.0, 0.0, vt_15 - 1.0), index=full_idx)
    q1_wa, q1_wl = _split_vt_gated(vt_15, f2, brpb_cap=0.25, bpb_mode="cap1")
    q2_wa, q2_wl = _split_vt_gated(vt_15, f2, brpb_cap=0.0, bpb_mode="flat1")
    q4_wa, q4_wl = _split_calm(f2, rv20, calm_lev=1.35, bpb_w=1.0, brpb_w=0.0)
    q5_wa, q5_wl = _split_vt_gated(vt_15, f7c, brpb_cap=0.25, bpb_mode="cap1")

    part_b_specs = [
        ("QQQ Buy & Hold", ones, zeros, 0.0, None),
        ("Current v6: Vol20 max 1.5x QLD", v6_wa, v6_wl, DEADBAND, None),
        ("Q1: v6 + F2_med (Br=0,BrPB<=25%)", q1_wa, q1_wl, DEADBAND, f2),
        ("Q2: v6 + F2_med (Br/BrPB=0,BPB=1)", q2_wa, q2_wl, DEADBAND, f2),
        ("Q3: F2_med Grad (100/50/25/0)", f2.map({0: 1.0, 1: 0.5, 2: 0.25, 3: 0.0}), zeros, 0.0, None),
        ("Q4: F2_med Calm 1.35x (Br/BrPB=0)", q4_wa, q4_wl, 0.0, None),
        ("Q5: v6 + F7c U3 (Br=0,BrPB<=25%)", q5_wa, q5_wl, DEADBAND, f7c),
    ]

    rows_b = []
    navs_b: Dict[str, pd.Series] = {}
    for name, wa, wl, db, reg_f in part_b_specs:
        nav, exp, tr, turn = simulate_two_leg(q_on, q_in, l_on, l_in, rf_arr, full_idx, wa, wl, V6_START, 10.0, db, reg_f)
        nav20, _, _, _ = simulate_two_leg(q_on, q_in, l_on, l_in, rf_arr, full_idx, wa, wl, V6_START, 20.0, db, reg_f)
        nav30, _, _, _ = simulate_two_leg(q_on, q_in, l_on, l_in, rf_arr, full_idx, wa, wl, V6_START, 30.0, db, reg_f)
        navs_b[name] = nav
        st = calc_stats(nav, exp, rf_s, qqq_27_nav, tr, turn)
        yrs = (nav.index[-1] - nav.index[0]).days / 365.25
        rows_b.append({
            "strategy": name, **st,
            "cagr_20bps": round(((nav20.iloc[-1] / nav20.iloc[0]) ** (1 / yrs) - 1) * 100, 2),
            "cagr_30bps": round(((nav30.iloc[-1] / nav30.iloc[0]) ** (1 / yrs) - 1) * 100, 2),
            "is_99_18": sub_str(nav, None, "2018-12-31"),
            "oos_19_26": sub_str(nav, "2019-01-01", None),
            "dotcom_99_02": sub_str(nav, None, "2002-12-31"),
            "gfc_08_09": sub_str(nav, "2008-01-01", "2009-12-31"),
            "covid_20_22": sub_str(nav, "2020-01-01", "2022-12-31"),
            "ai_23_26": sub_str(nav, "2023-01-01", None),
        })
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT / "qqq_alpha_4bucket_upgrades_qqq27y.csv", index=False)

    # Print formatted tables
    print("\n" + "=" * 124)
    print(f"  PART A — BIG-8 TOP-8 BASKET UPGRADES ({B8_START} -> {qqq_b8_nav.index[-1].date()}, 10 bps cost, DTB3 cash)")
    print("=" * 124)
    print(df_a[["strategy", "end_100k", "cagr_pct", "vol_pct", "sharpe", "max_dd_pct", "calmar", "trades_yr", "turn_yr", "beats_qqq", "cagr_20bps", "cagr_30bps"]].to_string(index=False))
    print("\n  Part A Sub-Periods CAGR (Max DD):")
    print(df_a[["strategy", "pre_oos_11_18", "oos_19_26", "s11_16", "s16_19", "s20_22", "s23_26"]].to_string(index=False))

    print("\n" + "=" * 124)
    print(f"  PART B — v6 VOL-TARGET QQQ 27.5-YEAR UPGRADES ({V6_START} -> {qqq_27_nav.index[-1].date()}, 10 bps cost, DTB3 cash)")
    print("=" * 124)
    print(df_b[["strategy", "end_100k", "cagr_pct", "vol_pct", "sharpe", "max_dd_pct", "calmar", "trades_yr", "turn_yr", "beats_qqq", "cagr_20bps", "cagr_30bps"]].to_string(index=False))
    print("\n  Part B Sub-Periods CAGR (Max DD):")
    print(df_b[["strategy", "is_99_18", "oos_19_26", "dotcom_99_02", "gfc_08_09", "covid_20_22", "ai_23_26"]].to_string(index=False))

    # Print today's live 2026-12-24 positioning comparison
    last_dt = full_idx[-1]
    print("\n" + "=" * 100)
    print(f"  TODAY'S LIVE SIGNAL COMPARISON ({last_dt})")
    print("=" * 100)
    print(f"  QQQ Vol21: {vol21.iloc[-1]*100:.2f}% | RV20: {rv20.iloc[-1]*100:.2f}% | F2_med: {BUCKET_NAMES[int(f2.iloc[-1])]} | F7c: {BUCKET_NAMES[int(f7c.iloc[-1])]}")
    print(f"  Big-8 Current Weather Vol20 : {vt_10.iloc[-1]*100:5.1f}% Big-8 / {(1-vt_10.iloc[-1])*100:4.1f}% SGOV")
    print(f"  Big-8 B1 (F2 Grad 100/50/25): {float(f2_b.map({0:1,1:0.5,2:0.25,3:0}).iloc[-1])*100:5.1f}% Big-8 / {(1-float(f2_b.map({0:1,1:0.5,2:0.25,3:0}).iloc[-1]))*100:4.1f}% SGOV")
    print(f"  Big-8 B2/B3/B5 (F2 Dip-Hold): {float(b5_wa.iloc[-1])*100:5.1f}% Big-8 + {float(b5_wl.iloc[-1])*100:4.1f}% QLD / {(1-float(b5_wa.iloc[-1]+b5_wl.iloc[-1]))*100:4.1f}% SGOV")
    print(f"  Big-8 B4 (F2 Gated Weather) : {float(b4_wa.iloc[-1])*100:5.1f}% Big-8 / {(1-float(b4_wa.iloc[-1]))*100:4.1f}% SGOV")
    print(f"  v6 Current (Vol20 max 1.5x) : {float(v6_wa.iloc[-1])*100:5.1f}% QQQ / {(1-float(v6_wa.iloc[-1]))*100:4.1f}% SGOV (eff exp {float(vt_15.iloc[-1]):.2f}x)")
    print(f"  v6 Q1 (F2 Gated, BPB<=1.0x) : {float(q1_wa.iloc[-1])*100:5.1f}% QQQ / {(1-float(q1_wa.iloc[-1]))*100:4.1f}% SGOV")
    print(f"  v6 Q2 (F2 Br=0, BPB=1.0x)   : {float(q2_wa.iloc[-1])*100:5.1f}% QQQ / {(1-float(q2_wa.iloc[-1]))*100:4.1f}% SGOV")
    print(f"  v6 Q4 (F2 Calm 1.35x)       : {float(q4_wa.iloc[-1])*100:5.1f}% QQQ + {float(q4_wl.iloc[-1])*100:4.1f}% QLD")

    # =========================================================================
    # COMPARISON CHART (2-Panel, 160 DPI)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.6), facecolor="white")
    fig.suptitle("Upgrading QQQ Alpha Engine with the Audited 4-Bucket Regime Filter (F2_med: EMA 50/200 ±2.5%)", fontsize=13.5, fontweight="bold", y=0.98)

    # Panel A: Big-8 (2011-2026)
    ax = axes[0]
    plot_a = [
        ("QQQ Buy & Hold", "#64748b", "--", 1.3),
        ("Passive Clean Big-8 (100%)", "#94a3b8", ":", 1.4),
        ("Current: Big-8 Weather Vol20 (1.0x)", "#2563eb", "-", 1.8),
        ("B2: Big-8 + F2_med (100/100/25/0)", "#16a34a", "-", 2.2),
        ("B5: Big-8 + F2_med Calm 1.35x QLD", "#7c3aed", "-", 2.0),
    ]
    for lbl, col, ls, lw in plot_a:
        s = navs_a[lbl] / 1000.0
        st = df_a[df_a["strategy"] == lbl].iloc[0]
        short = lbl.replace("Current: ", "").replace(" (100%)", "")
        ax.plot(s.index, s.values, color=col, linestyle=ls, linewidth=lw, label=f"{short}\n  {st.cagr_pct:.1f}% | DD {st.max_dd_pct:.1f}% | Cal {st.calmar:.2f}")
    ax.set_yscale("log")
    ax.set_title("Part A: Clean Big-8 Top-8 Basket (2011–2026)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_ylabel("Portfolio Value ($k, log scale, $100k start)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.93)
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # Panel B: v6 QQQ (1999-2026, 27.5 Years)
    ax = axes[1]
    plot_b = [
        ("QQQ Buy & Hold", "#64748b", "--", 1.3),
        ("Current v6: Vol20 max 1.5x QLD", "#2563eb", "-", 1.8),
        ("Q1: v6 + F2_med (Br=0,BrPB<=25%)", "#16a34a", "-", 2.2),
        ("Q2: v6 + F2_med (Br/BrPB=0,BPB=1)", "#059669", "-.", 1.9),
        ("Q4: F2_med Calm 1.35x (Br/BrPB=0)", "#7c3aed", "-", 2.0),
    ]
    for lbl, col, ls, lw in plot_b:
        s = navs_b[lbl] / 1000.0
        st = df_b[df_b["strategy"] == lbl].iloc[0]
        ax.plot(s.index, s.values, color=col, linestyle=ls, linewidth=lw, label=f"{lbl}\n  {st.cagr_pct:.1f}% | DD {st.max_dd_pct:.1f}% | Cal {st.calmar:.2f}")
    ax.set_yscale("log")
    ax.set_title("Part B: v6 QQQ Strategy — 27.5Y (Incl. Dot-Com & GFC)", fontsize=11.5, fontweight="bold", pad=8)
    ax.set_ylabel("Portfolio Value ($k, log scale, $100k start)")
    ax.grid(True, which="both", alpha=0.22)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.93)
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.text(0.01, 0.01, "Strictly causal Close[t-1] → Open[t] | 10 bps cost | DTB3 cash yield | Real QLD from 2006-06-21 (synthetic 2x prior) | Zero margin", fontsize=8.2, color="#475569")
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])

    chart_out = OUT / "qqq_alpha_4bucket_upgrade_comparison.png"
    art_out = ARTIFACT_DIR / "qqq_alpha_4bucket_upgrade_comparison.png"
    fig.savefig(chart_out, dpi=160)
    shutil.copy2(chart_out, art_out)
    plt.close(fig)
    print(f"\nSaved chart -> {chart_out}\nCopied chart -> {art_out}")


if __name__ == "__main__":
    main()
