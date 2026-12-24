"""
Stringent Stress-Test & Monte Carlo Audit: 3-State Decoupled EMA(20/200) Recovery
================================================================================
Strictly read-only with respect to production configs & strategies/.
Seeded (seed=42), zero look-ahead, Close[t-1] -> Open[t] next-open execution,
10 bps cost base (+ 20/30/50 bps & T+2/T+3 ladders), prior-day DTB3 cash.

3-State Decoupled Machine:
  - BULL (1)      -> BEAR (-1)     : EMA(50) < EMA(200) * (1 - dn_band)      [dn_band = 0.025]
  - BEAR (-1)     -> RECOVERY (2)  : EMA(fast_rec) > EMA(slow_rec) * (1 + up_rec_band) [20/200, +0.0%]
  - RECOVERY (2)  -> BULL (1)      : EMA(50) > EMA(200)                      [graduates cleanly]
  - RECOVERY (2)  -> BEAR (-1)     : EMA(fast_rec) < EMA(slow_rec) * (1 - fail_band)   [20/200, -1.5%]

Strategies compared (all ZERO leverage):
  1. QQQ B&H
  2. Current Weather (min(1.0, 20%/QQQ Vol21), 10% deadband)
  3. Current 50/50 (EMA50/200 +/-2.5%, Bear = 0.5*Weather)
  4. 50/50 + EMA20/200 Rec (3-state recovery, Bear = 0.5*Weather)
  5. L1 + EMA20/200 Rec (3-state recovery, Bear = 0%)
"""
from __future__ import annotations

import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
from strategies.big8_weather.backtest import CAL_START, COST_BPS, LOOKBACK, START as B8_START, TARGET_VOL, TOP_N, build_basket
from strategies.voltarget_qqq.backtest import leg_returns, load_data

OUT = PROJECT_ROOT / "data" / "outputs"
ARTIFACT_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\4280d598-e8cb-40ef-84c8-11460581ef80")

NAMES = [
    "QQQ B&H",
    "Current Weather",
    "Current 50/50",
    "50/50 + EMA20/200 Rec",
    "L1 + EMA20/200 Rec",
]
COLORS = {
    "QQQ B&H": "#64748b",
    "Current Weather": "#2563eb",
    "Current 50/50": "#ea580c",
    "50/50 + EMA20/200 Rec": "#16a34a",
    "L1 + EMA20/200 Rec": "#7c3aed",
}


def _ema_np(arr: np.ndarray, span: float) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    om = 1.0 - alpha
    out = np.empty_like(arr)
    cur = arr[0]
    out[0] = cur
    for i in range(1, len(arr)):
        cur = alpha * arr[i] + om * cur
        out[i] = cur
    return out


def _schmitt_np(val: np.ndarray, ref: np.ndarray, band: float) -> np.ndarray:
    n = len(val)
    out = np.empty(n, dtype=np.int8)
    st = 1
    up = 1.0 + band
    dn = 1.0 - band
    for i in range(n):
        v, r = val[i], ref[i]
        if v > r * up:
            st = 1
        elif v < r * dn:
            st = -1
        out[i] = st
    return out


def _3state_np(
    e_fast: np.ndarray,
    e_slow: np.ndarray,
    e_frec: np.ndarray,
    e_srec: np.ndarray,
    dn_band: float = 0.025,
    up_band: float = 0.025,
    up_rec_band: float = 0.0,
    fail_band: float = 0.015,
) -> np.ndarray:
    """Strictly causal 3-state machine returning +1 (BULL/RECOVERY) or -1 (BEAR)."""
    n = len(e_fast)
    out = np.empty(n, dtype=np.int8)
    cur = 1  # 1=BULL, -1=BEAR, 2=RECOVERY
    dn_m = 1.0 - dn_band
    up_m = 1.0 + up_band
    ur_m = 1.0 + up_rec_band
    fl_m = 1.0 - fail_band
    for i in range(n):
        if cur == 1:
            if e_fast[i] < e_slow[i] * dn_m:
                cur = -1
        elif cur == -1:
            if e_fast[i] > e_slow[i] * up_m:
                cur = 1
            elif e_frec[i] > e_srec[i] * ur_m:
                cur = 2
        else:  # RECOVERY
            if e_fast[i] > e_slow[i]:
                cur = 1
            elif e_frec[i] < e_srec[i] * fl_m:
                cur = -1
        out[i] = 1 if cur > 0 else -1
    return out


def _rolling_std_ann_np(ret: np.ndarray, win: int) -> np.ndarray:
    n = len(ret)
    out = np.full(n, 0.25, dtype=np.float64)
    cs = np.empty(n + 1, dtype=np.float64)
    cs2 = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    cs2[0] = 0.0
    np.cumsum(ret, out=cs[1:])
    np.cumsum(ret * ret, out=cs2[1:])
    inv_w = 1.0 / win
    norm = math.sqrt(252.0 / max(1, win - 1))
    var = np.maximum(0.0, (cs2[win:] - cs2[:-win]) - (cs[win:] - cs[:-win]) ** 2 * inv_w)
    out[win - 1 :] = np.sqrt(var) * norm
    return out


def _nav_stats(nav: np.ndarray, rf: np.ndarray, turn_yr: float = 0.0) -> Tuple[float, float, float, float, float]:
    """Return (cagr_pct, max_dd_pct, sharpe, calmar, max_uw_mo)."""
    m = len(nav)
    yrs = m / 252.0
    cagr = (float(nav[-1] / nav[0]) ** (1.0 / yrs) - 1.0) * 100.0
    pk = np.maximum.accumulate(nav)
    dd = nav / pk - 1.0
    mdd = float(dd.min() * 100.0)
    cal = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0
    ret = np.empty(m, dtype=np.float64)
    ret[0] = nav[0] - 1.0
    ret[1:] = nav[1:] / nav[:-1] - 1.0
    ex = ret - rf[:m]
    sh = float((ex.mean() / (ex.std(ddof=1) + 1e-12)) * math.sqrt(252.0))
    uw_cur = uw_mx = 0
    for u in (dd < 0.0):
        uw_cur = uw_cur + 1 if u else 0
        if uw_cur > uw_mx:
            uw_mx = uw_cur
    uw_mo = uw_mx / 21.0
    return cagr, mdd, sh, cal, uw_mo


def _hac_tstat(diff: np.ndarray, lags: int = 21) -> Tuple[float, float, float]:
    """Annualized mean difference (%), Newey-West HAC t-stat, two-sided p-value (normal approx)."""
    n = len(diff)
    mu = float(diff.mean())
    d = diff - mu
    gamma0 = float(np.dot(d, d) / n)
    var_lr = gamma0
    for k in range(1, min(lags, n - 1) + 1):
        gk = float(np.dot(d[k:], d[:-k]) / n)
        var_lr += 2.0 * (1.0 - k / (lags + 1.0)) * gk
    se = math.sqrt(max(var_lr, 1e-18) / n)
    t = mu / se
    p = math.erfc(abs(t) / math.sqrt(2.0))
    return mu * 252.0 * 100.0, t, p


def sim_all_5(
    b_on: np.ndarray,
    b_in: np.ndarray,
    q_on: np.ndarray,
    q_in: np.ndarray,
    rf: np.ndarray,
    i_start: int,
    fast_span: float = 50.0,
    slow_span: float = 200.0,
    fast_rec_span: float = 20.0,
    slow_rec_span: float = 200.0,
    band: float = 0.025,
    up_rec_band: float = 0.0,
    fail_band: float = 0.015,
    target_vol: float = 0.20,
    cost_bps: float = 10.0,
    delay_days: int = 1,
    return_navs: bool = False,
):
    n = len(q_on)
    qg = (1.0 + q_on) * (1.0 + q_in)
    q_px = np.cumprod(qg)
    q_ret = qg - 1.0

    ef = _ema_np(q_px, fast_span)
    es = _ema_np(q_px, slow_span)
    efr = _ema_np(q_px, fast_rec_span)
    esr = _ema_np(q_px, slow_rec_span)

    prim_base = _schmitt_np(ef, es, band)
    prim_rec = _3state_np(ef, es, efr, esr, dn_band=band, up_band=band, up_rec_band=up_rec_band, fail_band=fail_band)
    vol21 = _rolling_std_ann_np(q_ret, 21)
    vt10 = np.minimum(1.0, target_vol / np.maximum(vol21, 1e-6))

    cost = cost_bps / 10000.0
    m = n - i_start
    yrs = m / 252.0

    # States: (stock_val, cash_val, prev_pr, turnover)
    nq = 1.0
    vw, cw, tw = 0.0, 1.0, 0.0
    vb, cb, pb, tb = 0.0, 1.0, -9, 0.0
    vr, cr, pr_r, tr_r = 0.0, 1.0, -9, 0.0
    vl, cl, pr_l, tr_l = 0.0, 1.0, -9, 0.0

    nav_q = np.empty(m); nav_w = np.empty(m); nav_b = np.empty(m); nav_r = np.empty(m); nav_l = np.empty(m)

    for k in range(m):
        i = i_start + k
        si = i - delay_days
        bo, bi, qo, qi, rfi = b_on[i], b_in[i], q_on[i], q_in[i], rf[i]
        wv = vt10[si]
        p0 = int(prim_base[si])
        p3 = int(prim_rec[si])

        # 1) QQQ B&H
        nq *= (1.0 + qo) * (1.0 + qi)
        nav_q[k] = nq

        # 2) Current Weather (10% deadband)
        vw *= 1.0 + bo; nw = vw + cw
        if k == 0 or abs(wv - (vw / nw)) >= 0.10:
            trd = abs(nw * wv - vw); net = nw - trd * cost
            vw = net * wv; cw = net - vw
            if k > 0: tw += trd / nw
        vw *= 1.0 + bi; cw *= 1.0 + rfi
        nav_w[k] = vw + cw

        # 3) Current 50/50 (EMA50/200 +/-2.5%, Bear=0.5*W, 8% deadband)
        vb *= 1.0 + bo; nb = vb + cb
        wb = 0.5 * wv + (0.5 if p0 == 1 else 0.0)
        if k == 0 or p0 != pb or abs(wb - (vb / nb)) >= 0.08:
            trd = abs(nb * wb - vb); net = nb - trd * cost
            vb = net * wb; cb = net - vb; pb = p0
            if k > 0: tb += trd / nb
        vb *= 1.0 + bi; cb *= 1.0 + rfi
        nav_b[k] = vb + cb

        # 4) 50/50 + EMA20/200 Rec (Bear=0.5*W, 8% deadband)
        vr *= 1.0 + bo; nr = vr + cr
        wr = 0.5 * wv + (0.5 if p3 == 1 else 0.0)
        if k == 0 or p3 != pr_r or abs(wr - (vr / nr)) >= 0.08:
            trd = abs(nr * wr - vr); net = nr - trd * cost
            vr = net * wr; cr = net - vr; pr_r = p3
            if k > 0: tr_r += trd / nr
        vr *= 1.0 + bi; cr *= 1.0 + rfi
        nav_r[k] = vr + cr

        # 5) L1 + EMA20/200 Rec (Bear=0%, Bull/Recovery=50/50, 8% deadband)
        vl *= 1.0 + bo; nl = vl + cl
        wl = (0.5 * wv + 0.5) if p3 == 1 else 0.0
        if k == 0 or p3 != pr_l or abs(wl - (vl / nl)) >= 0.08:
            trd = abs(nl * wl - vl); net = nl - trd * cost
            vl = net * wl; cl = net - vl; pr_l = p3
            if k > 0: tr_l += trd / nl
        vl *= 1.0 + bi; cl *= 1.0 + rfi
        nav_l[k] = vl + cl

    rf_sl = rf[i_start:]
    stats = {
        "QQQ B&H": _nav_stats(nav_q, rf_sl, 0.0),
        "Current Weather": _nav_stats(nav_w, rf_sl, tw / yrs),
        "Current 50/50": _nav_stats(nav_b, rf_sl, tb / yrs),
        "50/50 + EMA20/200 Rec": _nav_stats(nav_r, rf_sl, tr_r / yrs),
        "L1 + EMA20/200 Rec": _nav_stats(nav_l, rf_sl, tr_l / yrs),
    }
    turns = {
        "QQQ B&H": 0.0,
        "Current Weather": tw / yrs,
        "Current 50/50": tb / yrs,
        "50/50 + EMA20/200 Rec": tr_r / yrs,
        "L1 + EMA20/200 Rec": tr_l / yrs,
    }
    if return_navs:
        return stats, turns, {
            "QQQ B&H": nav_q,
            "Current Weather": nav_w,
            "Current 50/50": nav_b,
            "50/50 + EMA20/200 Rec": nav_r,
            "L1 + EMA20/200 Rec": nav_l,
        }
    return stats, turns


def _sample_blocks(n_hist: int, n_out: int, mean_block: float, rng: np.random.Generator, pool: np.ndarray | None = None) -> np.ndarray:
    p_stop = 1.0 / mean_block
    idx = np.empty(n_out, dtype=np.int32)
    cur = int(rng.choice(pool) if pool is not None else rng.integers(0, n_hist))
    for t in range(n_out):
        if t > 0 and rng.random() < p_stop:
            cur = int(rng.choice(pool) if pool is not None else rng.integers(0, n_hist))
        else:
            cur = (cur + 1) % n_hist
        idx[t] = cur
    return idx


def _agg_paths(res_list: List[Dict[str, Tuple[float, float, float, float, float]]]) -> Dict[str, dict]:
    out = {}
    for nm in NAMES:
        arr = np.array([r[nm] for r in res_list], dtype=float)
        base_cal = np.array([r["Current 50/50"][3] for r in res_list], dtype=float)
        qqq_cal = np.array([r["QQQ B&H"][3] for r in res_list], dtype=float)
        out[nm] = {
            "med_cagr": round(float(np.median(arr[:, 0])), 2),
            "med_mdd": round(float(np.median(arr[:, 1])), 2),
            "med_sh": round(float(np.median(arr[:, 2])), 2),
            "med_cal": round(float(np.median(arr[:, 3])), 3),
            "med_uw_mo": round(float(np.median(arr[:, 4])), 1),
            "p_gt_5050_cal": round(float(np.mean(arr[:, 3] > base_cal) * 100.0), 1),
            "p_gt_qqq_cal": round(float(np.mean(arr[:, 3] > qqq_cal) * 100.0), 1),
        }
    return out


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(42)
    df = load_data()
    cal = [d for d in df.index if d >= CAL_START]
    lineups = load_lineups(TOP_N)
    basket, _, _ = build_basket(lineups, cal, COST_BPS)

    # Full 1999->present aligned arrays for synthetic crashes & full warmup
    df_q = df.copy()
    q_on_all, q_in_all, _, _, rf_all = leg_returns(df_q)
    idx_all = df_q.index

    # Align Big-8 basket onto basket window + prepend scaled QQQ pre-2011 warmup (2009+) so EMAs warm up cleanly
    pre_idx = idx_all[(idx_all >= "2008-01-01") & (idx_all < basket.index[0])]
    full_idx = pre_idx.append(basket.index)
    i_start = int(np.searchsorted(full_idx.values, B8_START))

    b_open_raw = basket["open"].to_numpy(dtype=float)
    b_close_raw = basket["close"].to_numpy(dtype=float)
    b_on_seg = np.r_[0.0, b_open_raw[1:] / b_close_raw[:-1] - 1.0]
    b_in_seg = b_close_raw / b_open_raw - 1.0

    q_sub = df_q.reindex(full_idx)
    q_on, q_in, _, _, rf = leg_returns(q_sub)

    n_pre = len(pre_idx)
    b_on = np.concatenate([q_on[:n_pre], b_on_seg])
    b_in = np.concatenate([q_in[:n_pre], b_in_seg])

    # Empirical beta & residual vol of Big-8 vs QQQ (for realistic Dot-Com/GFC crash injection)
    q_d_seg = (1.0 + q_on[n_pre:]) * (1.0 + q_in[n_pre:]) - 1.0
    b_d_seg = (1.0 + b_on_seg) * (1.0 + b_in_seg) - 1.0
    beta = float(np.cov(b_d_seg, q_d_seg)[0, 1] / np.var(q_d_seg))
    resid_std = float(np.std(b_d_seg - beta * q_d_seg, ddof=1))

    # --- BATTERY 0: REAL HISTORICAL DATA (15.9Y Big-8 + HAC vs Current 50/50) ---
    b0_stats, b0_turns, b0_navs = sim_all_5(b_on, b_in, q_on, q_in, rf, i_start, return_navs=True)
    ix_b8 = pd.to_datetime(full_idx[i_start:])
    r_5050 = np.r_[0.0, b0_navs["Current 50/50"][1:] / b0_navs["Current 50/50"][:-1] - 1.0]
    hac = {}
    for nm in ("50/50 + EMA20/200 Rec", "L1 + EMA20/200 Rec"):
        rr = np.r_[0.0, b0_navs[nm][1:] / b0_navs[nm][:-1] - 1.0]
        ann, tstat, pval = _hac_tstat(rr - r_5050)
        hac[nm] = {"ann_diff_pct": round(ann, 2), "t_stat": round(tstat, 2), "p_val": round(pval, 4)}

    # Key calendar years + 2011-mid-2016 pre-design
    b0_detail = {}
    for nm in NAMES:
        s = pd.Series(b0_navs[nm], ix_b8)
        yr_s = s.resample("YE").last()
        yr_r = yr_s.pct_change()
        yr_r.iloc[0] = yr_s.iloc[0] / s.iloc[0] - 1.0
        sub_oos = s.loc[:"2016-06-30"]
        ys = (sub_oos.index[-1] - sub_oos.index[0]).days / 365.25
        c, mdd, sh, cal_r, uw = b0_stats[nm]
        b0_detail[nm] = {
            "cagr_pct": round(c, 2),
            "max_dd_pct": round(mdd, 2),
            "sharpe": round(sh, 2),
            "calmar": round(cal_r, 3),
            "max_uw_mo": round(uw, 1),
            "turn_yr": round(b0_turns[nm], 2),
            "oos_11_16_cagr": round(((sub_oos.iloc[-1] / sub_oos.iloc[0]) ** (1.0 / ys) - 1.0) * 100.0, 2),
            "y2019": round(float(yr_r.loc["2019"].iloc[0]) * 100.0, 2),
            "y2022": round(float(yr_r.loc["2022"].iloc[0]) * 100.0, 2),
            "y2023": round(float(yr_r.loc["2023"].iloc[0]) * 100.0, 2),
        }

    # --- BATTERY 1: PARAMETER PLATEAU GRID (24 combos) ---
    base_cagr = b0_stats["Current 50/50"][0]
    base_cal = b0_stats["Current 50/50"][3]
    i0_q27 = int(np.searchsorted(idx_all.values, "1999-04-12"))
    q27_base_s, _ = sim_all_5(q_on_all, q_in_all, q_on_all, q_in_all, rf_all, i0_q27)
    q27_base_cagr = q27_base_s["Current 50/50"][0]

    grid = []
    for fr in (15, 20, 25, 30):
        for sr in (150, 200):
            for fb in (0.010, 0.015, 0.020):
                gs, _ = sim_all_5(b_on, b_in, q_on, q_in, rf, i_start, fast_rec_span=float(fr), slow_rec_span=float(sr), fail_band=fb)
                gq, _ = sim_all_5(q_on_all, q_in_all, q_on_all, q_in_all, rf_all, i0_q27, fast_rec_span=float(fr), slow_rec_span=float(sr), fail_band=fb)
                grid.append({
                    "fast_rec": fr,
                    "slow_rec": sr,
                    "fail_band": fb,
                    "b8_rec_cagr": round(gs["50/50 + EMA20/200 Rec"][0], 2),
                    "b8_rec_mdd": round(gs["50/50 + EMA20/200 Rec"][1], 2),
                    "b8_rec_cal": round(gs["50/50 + EMA20/200 Rec"][3], 3),
                    "b8_l1_cagr": round(gs["L1 + EMA20/200 Rec"][0], 2),
                    "b8_l1_mdd": round(gs["L1 + EMA20/200 Rec"][1], 2),
                    "b8_l1_cal": round(gs["L1 + EMA20/200 Rec"][3], 3),
                    "q27_rec_cagr": round(gq["50/50 + EMA20/200 Rec"][0], 2),
                    "q27_l1_cagr": round(gq["L1 + EMA20/200 Rec"][0], 2),
                    "q27_l1_mdd": round(gq["L1 + EMA20/200 Rec"][1], 2),
                })

    beat_5050_b8_rec = sum(1 for g in grid if g["b8_rec_cagr"] > base_cagr and g["b8_rec_cal"] >= base_cal)
    beat_5050_b8_l1 = sum(1 for g in grid if g["b8_l1_cagr"] > base_cagr and g["b8_l1_cal"] >= base_cal)
    beat_5050_q27_rec = sum(1 for g in grid if g["q27_rec_cagr"] > q27_base_cagr)

    # --- BATTERY 2: 10,000-PATH 5-YEAR PAIRED STATIONARY BOOTSTRAP ---
    ret_mat = {}
    for nm in NAMES:
        nv = b0_navs[nm]
        ret_mat[nm] = np.r_[nv[0] - 1.0, nv[1:] / nv[:-1] - 1.0]
    n_h = len(ret_mat["QQQ B&H"])
    n_paths_5y = 10000
    hor = 1260
    yrs5 = hor / 252.0
    p_stop = 1.0 / 21.0
    rf_seg = rf[i_start:]

    mc_end = {nm: np.empty(n_paths_5y) for nm in NAMES}
    mc_cagr = {nm: np.empty(n_paths_5y) for nm in NAMES}
    mc_mdd = {nm: np.empty(n_paths_5y) for nm in NAMES}
    mc_cal = {nm: np.empty(n_paths_5y) for nm in NAMES}

    done = 0
    batch = 500
    while done < n_paths_5y:
        bsz = min(batch, n_paths_5y - done)
        idx = np.empty((bsz, hor), dtype=np.int32)
        starts = rng.integers(0, n_h, size=(bsz, hor))
        sw = rng.random((bsz, hor)) < p_stop
        sw[:, 0] = True
        cur = starts[:, 0].copy()
        idx[:, 0] = cur
        for t in range(1, hor):
            cur = np.where(sw[:, t], starts[:, t], (cur + 1) % n_h)
            idx[:, t] = cur
        for nm in NAMES:
            rr = ret_mat[nm][idx]
            eq = np.cumprod(1.0 + rr, axis=1)
            endv = eq[:, -1]
            cagr = (endv ** (1.0 / yrs5) - 1.0) * 100.0
            pk = np.maximum.accumulate(np.concatenate([np.ones((bsz, 1)), eq], axis=1), axis=1)[:, 1:]
            mdd = (eq / pk - 1.0).min(axis=1) * 100.0
            mc_end[nm][done : done + bsz] = endv * 100000.0
            mc_cagr[nm][done : done + bsz] = cagr
            mc_mdd[nm][done : done + bsz] = mdd
            mc_cal[nm][done : done + bsz] = cagr / np.maximum(np.abs(mdd), 1e-6)
        done += bsz

    b2 = {}
    for nm in NAMES:
        b2[nm] = {
            "end_p5": round(float(np.percentile(mc_end[nm], 5)), 0),
            "end_p50": round(float(np.percentile(mc_end[nm], 50)), 0),
            "end_p90": round(float(np.percentile(mc_end[nm], 90)), 0),
            "med_cagr": round(float(np.median(mc_cagr[nm])), 2),
            "med_mdd": round(float(np.median(mc_mdd[nm])), 2),
            "med_cal": round(float(np.median(mc_cal[nm])), 3),
            "p_gt_5050_cagr": round(float(np.mean(mc_cagr[nm] > mc_cagr["Current 50/50"]) * 100.0), 1),
            "p_gt_5050_cal": round(float(np.mean(mc_cal[nm] > mc_cal["Current 50/50"]) * 100.0), 1),
            "p_gt_qqq_cal": round(float(np.mean(mc_cal[nm] > mc_cal["QQQ B&H"]) * 100.0), 1),
        }

    # --- BATTERY 3: SYNTHETIC FULL-RECOMPUTE STRESS (500 paths each) ---
    n_syn = 500
    n_len = len(b_on)
    # Build chop pool indices (relative to full_idx[i_start:])
    years_seg = pd.to_datetime(full_idx[i_start:]).year.to_numpy()
    chop_pool = np.where(np.isin(years_seg, [2011, 2015, 2016, 2018, 2022, 2025]))[0]
    b_on_h = b_on[i_start:]
    b_in_h = b_in[i_start:]
    q_on_h = q_on[i_start:]
    q_in_h = q_in[i_start:]
    rf_h = rf[i_start:]

    # Real Dot-Com (2000-03-01 -> 2003-06-30) and GFC (2007-10-01 -> 2009-12-31) slices from QQQ
    m_dc = (idx_all >= "2000-03-01") & (idx_all <= "2003-06-30")
    m_gf = (idx_all >= "2007-10-01") & (idx_all <= "2009-12-31")
    dc_q_on, dc_q_in, dc_rf = q_on_all[m_dc], q_in_all[m_dc], rf_all[m_dc]
    gf_q_on, gf_q_in, gf_rf = q_on_all[m_gf], q_in_all[m_gf], rf_all[m_gf]

    syn_base_res, syn_chop_res, syn_crash_res, syn_jit_res = [], [], [], []
    warm = i_start
    for _ in range(n_syn):
        # 3A: Standard 252d block bootstrap
        ix_s = _sample_blocks(n_h, n_len, 252.0, rng)
        s_res, _ = sim_all_5(b_on_h[ix_s], b_in_h[ix_s], q_on_h[ix_s], q_in_h[ix_s], rf_h[ix_s], warm)
        syn_base_res.append(s_res)

        # 3B: Chop/Whipsaw Nightmare (70% chop years, 30% normal)
        ix_c = _sample_blocks(n_h, n_len, 126.0, rng, pool=chop_pool)
        c_res, _ = sim_all_5(b_on_h[ix_c], b_in_h[ix_c], q_on_h[ix_c], q_in_h[ix_c], rf_h[ix_c], warm)
        syn_chop_res.append(c_res)

        # 3C: Injected Dot-Com + GFC Crash Nightmare
        ix_k = _sample_blocks(n_h, n_len, 252.0, rng)
        k_bon = b_on_h[ix_k].copy(); k_bin = b_in_h[ix_k].copy()
        k_qon = q_on_h[ix_k].copy(); k_qin = q_in_h[ix_k].copy()
        k_rf = rf_h[ix_k].copy()
        p1 = int(rng.integers(warm + 100, warm + 900))
        p2 = int(rng.integers(p1 + len(dc_q_on) + 150, n_len - len(gf_q_on) - 50))
        for pos, qo_c, qi_c, rf_c in ((p1, dc_q_on, dc_q_in, dc_rf), (p2, gf_q_on, gf_q_in, gf_rf)):
            L = len(qo_c)
            if pos + L <= n_len:
                k_qon[pos : pos + L] = qo_c
                k_qin[pos : pos + L] = qi_c
                k_bon[pos : pos + L] = beta * qo_c + rng.normal(0.0, resid_std * 0.5, L)
                k_bin[pos : pos + L] = beta * qi_c + rng.normal(0.0, resid_std * 0.5, L)
                k_rf[pos : pos + L] = rf_c
        cr_res, _ = sim_all_5(k_bon, k_bin, k_qon, k_qin, k_rf, warm)
        syn_crash_res.append(cr_res)

        # 3D: Random Parameter Jitter (+/-20%)
        fsp = 50.0 * rng.uniform(0.8, 1.2)
        ssp = 200.0 * rng.uniform(0.8, 1.2)
        frsp = 20.0 * rng.uniform(0.8, 1.2)
        bnd = 0.025 * rng.uniform(0.8, 1.2)
        flb = 0.015 * rng.uniform(0.8, 1.2)
        tvj = 0.20 * rng.uniform(0.8, 1.2)
        j_res, _ = sim_all_5(b_on_h[ix_s], b_in_h[ix_s], q_on_h[ix_s], q_in_h[ix_s], rf_h[ix_s], warm,
                             fast_span=fsp, slow_span=ssp, fast_rec_span=frsp, band=bnd, fail_band=flb, target_vol=tvj)
        syn_jit_res.append(j_res)

    b3_syn = _agg_paths(syn_base_res)
    b3_chop = _agg_paths(syn_chop_res)
    b3_crash = _agg_paths(syn_crash_res)
    b3_jit = _agg_paths(syn_jit_res)

    # --- BATTERY 4: FRICTION & DELAY LADDERS ---
    fric = {nm: {} for nm in NAMES}
    for bps in (10, 20, 30, 50):
        fs, _ = sim_all_5(b_on, b_in, q_on, q_in, rf, i_start, cost_bps=float(bps))
        for nm in NAMES:
            fric[nm][str(bps)] = round(fs[nm][0], 2)

    delay = {nm: {} for nm in NAMES}
    for dly in (1, 2, 3):
        ds, _ = sim_all_5(b_on, b_in, q_on, q_in, rf, i_start, delay_days=dly)
        for nm in NAMES:
            delay[nm][f"T+{dly}"] = round(ds[nm][0], 2)

    # --- SAVE SUMMARY JSON ---
    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "window_big8": f"{full_idx[i_start]} to {full_idx[-1]}",
        "window_qqq27y": f"{idx_all[i0_q27]} to {idx_all[-1]}",
        "q27y_baselines": {k: {"cagr": round(v[0], 2), "mdd": round(v[1], 2), "sh": round(v[2], 2), "cal": round(v[3], 3), "uw_mo": round(v[4], 1)} for k, v in q27_base_s.items()},
        "b0_historical": b0_detail,
        "hac_vs_current_5050": hac,
        "b1_grid_summary": {
            "n_combos": len(grid),
            "b8_rec_beat_5050_cagr_and_cal": beat_5050_b8_rec,
            "b8_l1_beat_5050_cagr_and_cal": beat_5050_b8_l1,
            "q27_rec_beat_5050_cagr": beat_5050_q27_rec,
            "b8_rec_cagr_range": [min(g["b8_rec_cagr"] for g in grid), round(float(np.median([g["b8_rec_cagr"] for g in grid])), 2), max(g["b8_rec_cagr"] for g in grid)],
            "b8_l1_cagr_range": [min(g["b8_l1_cagr"] for g in grid), round(float(np.median([g["b8_l1_cagr"] for g in grid])), 2), max(g["b8_l1_cagr"] for g in grid)],
            "b8_l1_cal_range": [min(g["b8_l1_cal"] for g in grid), round(float(np.median([g["b8_l1_cal"] for g in grid])), 3), max(g["b8_l1_cal"] for g in grid)],
            "q27_rec_cagr_range": [min(g["q27_rec_cagr"] for g in grid), round(float(np.median([g["q27_rec_cagr"] for g in grid])), 2), max(g["q27_rec_cagr"] for g in grid)],
            "rows": grid,
        },
        "b2_mc_5y_10k": b2,
        "b3_synthetic_252d": b3_syn,
        "b3_chop_nightmare": b3_chop,
        "b3_dotcom_gfc_crash": b3_crash,
        "b3_param_jitter": b3_jit,
        "b4_friction_bps": fric,
        "b4_delay": delay,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ema20_recovery_stress_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # --- 3-PANEL VISUALIZATION ---
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.2), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: Parameter Plateau (24 combos, fast_rec=15,20,25,30)
    ax = axes[0]
    fr_vals = [15, 20, 25, 30]
    for sr, ls, mk in ((200, "-", "o"), (150, "--", "s")):
        y_rec = [np.median([g["b8_rec_cagr"] for g in grid if g["fast_rec"] == f and g["slow_rec"] == sr]) for f in fr_vals]
        y_l1 = [np.median([g["b8_l1_cagr"] for g in grid if g["fast_rec"] == f and g["slow_rec"] == sr]) for f in fr_vals]
        ax.plot(fr_vals, y_rec, linestyle=ls, marker=mk, linewidth=2.1, color="#16a34a", label=f"50/50 + Rec (slow={sr})")
        ax.plot(fr_vals, y_l1, linestyle=ls, marker=mk, linewidth=2.1, color="#7c3aed", label=f"L1 + Rec (slow={sr})")
    ax.axhline(base_cagr, color="#ea580c", linestyle=":", linewidth=2.0, label=f"Current 50/50 ({base_cagr:.2f}%)")
    ax.set_xticks(fr_vals)
    ax.set_xlabel("Fast Recovery EMA Span (days)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Big-8 CAGR 2011–2026 (%)", fontsize=10, fontweight="bold")
    ax.set_title(f"Parameter Plateau (24 Combos)\n{beat_5050_b8_rec}/24 (50/50+Rec) & {beat_5050_b8_l1}/24 (L1+Rec) beat cur", fontsize=10.2, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left")

    # Panel 2: Stress-Test Calmar Scorecard across 5 regimes
    ax = axes[1]
    regimes = ["Historical", "5Y MC", "Chop", "Dot-Com+GFC", "Jitter"]
    x = np.arange(len(regimes))
    width = 0.20
    show = ["Current Weather", "Current 50/50", "50/50 + EMA20/200 Rec", "L1 + EMA20/200 Rec"]
    for idx_s, nm in enumerate(show):
        vals = [
            b0_detail[nm]["calmar"],
            b2[nm]["med_cal"],
            b3_chop[nm]["med_cal"],
            b3_crash[nm]["med_cal"],
            b3_jit[nm]["med_cal"],
        ]
        ax.bar(x + (idx_s - 1.5) * width, vals, width=width, color=COLORS[nm], label=nm, alpha=0.92)
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=9)
    ax.set_ylabel("Median Calmar Ratio (CAGR / |MaxDD|)", fontsize=10, fontweight="bold")
    ax.set_title("Stress-Test Calmar Scorecard\n(Higher = Stronger Return per Unit of Worst Drop)", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.4, loc="upper right")

    # Panel 3: 10k-Path 5Y Bootstrap Ending Wealth ($k) & Worst Drop
    ax = axes[2]
    y_pos = np.arange(len(NAMES))
    for i, nm in enumerate(NAMES):
        p5 = b2[nm]["end_p5"] / 1e3
        p50 = b2[nm]["end_p50"] / 1e3
        p90 = b2[nm]["end_p90"] / 1e3
        ax.plot([p5, p90], [i, i], linewidth=7, color=COLORS[nm], alpha=0.35, solid_capstyle="round")
        ax.scatter(p50, i, s=110, color=COLORS[nm], edgecolor="#0f172a", zorder=4)
        ax.text(p50, i + 0.24, f"${p50:.0f}k ({b2[nm]['med_mdd']:.1f}% DD)", ha="center", fontsize=7.6, fontweight="bold", color="#0f172a")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(NAMES, fontsize=8.5)
    ax.set_xlabel("5-Year Ending Value on $100k Start ($k, p5–p90)", fontsize=10, fontweight="bold")
    ax.set_title("10,000-Path 5Y Paired Bootstrap\n(Dot = Median, Bar = 5th to 90th Percentile)", fontsize=10.2, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.25)
    ax.set_ylim(-0.5, len(NAMES) - 0.3)

    fig.suptitle("Stress-Test & Monte Carlo Audit: 3-State Decoupled EMA(20/200) Recovery Engine (seed=42, 10 bps, Zero Leverage)", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = OUT / "ema20_recovery_stress.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    if ARTIFACT_DIR.exists():
        shutil.copyfile(out_png, ARTIFACT_DIR / "ema20_recovery_stress.png")

    # Print concise complete summary
    print(f"Runtime: {summary['runtime_sec']}s | Beta={beta:.2f} | ResidVol={resid_std*100:.2f}%")
    print("\n=== B0: HISTORICAL BIG-8 (2011-02 -> 2026-12, 10 bps) ===")
    print(pd.DataFrame(b0_detail).T.to_string())
    print("\n=== B0b: HISTORICAL QQQ 27.5Y (1999-04 -> 2026-12, 10 bps) ===")
    print(pd.DataFrame(summary["q27y_baselines"]).T.to_string())
    print("\n=== HAC SPREAD VS CURRENT 50/50 ===")
    print(json.dumps(hac, indent=2))
    print("\n=== B1: 24-COMBO PARAMETER PLATEAU ===")
    gs_p = summary["b1_grid_summary"]
    print(f"B8 50/50+Rec beat cur (CAGR & Cal): {gs_p['b8_rec_beat_5050_cagr_and_cal']}/24 | CAGR min/med/max: {gs_p['b8_rec_cagr_range']}")
    print(f"B8 L1+Rec    beat cur (CAGR & Cal): {gs_p['b8_l1_beat_5050_cagr_and_cal']}/24 | CAGR min/med/max: {gs_p['b8_l1_cagr_range']} | Cal: {gs_p['b8_l1_cal_range']}")
    print(f"Q27 50/50+Rec beat cur CAGR:        {gs_p['q27_rec_beat_5050_cagr']}/24 | CAGR min/med/max: {gs_p['q27_rec_cagr_range']}")
    print("\n=== B2: 10,000-PATH 5Y BOOTSTRAP ===")
    print(pd.DataFrame(b2).T.to_string())
    print("\n=== B3a: SYNTHETIC 252d (500 paths) ===")
    print(pd.DataFrame(b3_syn).T.to_string())
    print("\n=== B3b: CHOP NIGHTMARE (500 paths) ===")
    print(pd.DataFrame(b3_chop).T.to_string())
    print("\n=== B3c: DOT-COM + GFC CRASH (500 paths) ===")
    print(pd.DataFrame(b3_crash).T.to_string())
    print("\n=== B3d: PARAM JITTER +/-20% (500 paths) ===")
    print(pd.DataFrame(b3_jit).T.to_string())
    print("\n=== B4: FRICTION (bps) & DELAY ===")
    print(pd.DataFrame(fric).T.to_string())
    print(pd.DataFrame(delay).T.to_string())
    print(f"\nSaved: {out_png}")


if __name__ == "__main__":
    main()
