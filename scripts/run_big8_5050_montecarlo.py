"""
Stringent Monte Carlo & Detailed Statistical Audit: 50/50 Big-8 (1.0x & Boosted)
================================================================================
Strictly read-only with respect to existing production configs & scripts.
Seeded (seed=42), zero look-ahead, Close[t-1] -> Open[t] next-open execution,
10 bps friction base (+ 20/30/50 bps & T+2/T+3 ladders), prior-day DTB3 cash.

Strategies compared on Cleaned Big-8 Top-8 Basket (2011-02-01 -> 2026-12-24):
  1. QQQ B&H
  2. Passive Big-8 (100% always)
  3. Current Weather (min(1.0, 20%/QQQ Vol21), 10% deadband)
  4. 50/50 Big-8 1.0x (50% Weather 1.0x + 50% F2_med 100/100/0/0, zero leverage)
  5. Q1 Big-8 1.0x (Weather 1.0x gated by F2_med: Bear=0%, BearPB<=25%)
  6. 50/50 Boosted (50% Vol20 max 1.5x QLD + 50% Q4 Calm 1.35x QLD)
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
from scripts.run_big8_backtest import CAL_START, COST_BPS, DEADBAND, LOOKBACK, START as B8_START, TARGET_VOL, build_basket, qqq_vol
from scripts.run_voltarget_backtest import START as V6_START, leg_returns, load_data
from scripts.run_q4_montecarlo import _dist_stats, _ema_np, _rolling_std_ann_np, _sample_stationary_indices, _schmitt_np

OUT = PROJECT_ROOT / "data" / "outputs"
ARTIFACT_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\4280d598-e8cb-40ef-84c8-11460581ef80")

NAMES = [
    "QQQ B&H",
    "Passive Big-8",
    "Current Weather",
    "50/50 Big-8 1.0x",
    "Q1 Big-8 1.0x",
    "50/50 Boosted",
]
COLORS = {
    "QQQ B&H": "#475569",
    "Passive Big-8": "#94a3b8",
    "Current Weather": "#2563eb",
    "50/50 Big-8 1.0x": "#ea580c",
    "Q1 Big-8 1.0x": "#16a34a",
    "50/50 Boosted": "#7c3aed",
}


def sim_big8_family(
    b_on: np.ndarray,
    b_in: np.ndarray,
    q_on: np.ndarray,
    q_in: np.ndarray,
    l_on: np.ndarray,
    l_in: np.ndarray,
    rf: np.ndarray,
    i_start: int,
    fast_span: float = 50.0,
    slow_span: float = 200.0,
    band: float = 0.025,
    target_vol: float = 0.20,
    rv_calm: float = 0.18,
    cost_bps: float = 10.0,
    delay_days: int = 1,
    return_navs: bool = False,
) -> Tuple[Dict[str, Tuple[float, float, float, float, float]], Dict[str, np.ndarray] | None]:
    """Run all 6 strategies strictly causally from scratch on a paired Big-8 + QQQ + QLD path."""
    n = len(q_on)
    qg = (1.0 + q_on) * (1.0 + q_in)
    q_px = np.cumprod(qg)
    q_ret = qg - 1.0

    ef = _ema_np(q_px, fast_span)
    es = _ema_np(q_px, slow_span)
    prim = _schmitt_np(ef, es, band)
    sec = _schmitt_np(q_px, ef, band)
    vol21 = _rolling_std_ann_np(q_ret, 21)
    rv20 = _rolling_std_ann_np(q_ret, 20)
    vt10 = np.minimum(1.0, target_vol / np.maximum(vol21, 1e-6))
    vt15 = np.minimum(1.5, target_vol / np.maximum(vol21, 1e-6))

    cost = cost_bps / 10000.0
    m = n - i_start
    yrs = m / 252.0

    # Portfolio states: (stock, qld, cash)
    nq = 1.0; np_b = 1.0
    vw = 0.0; cw = 1.0; tw = 0.0
    vf = 0.0; cf = 1.0; tf = 0.0; pf = -1.0
    vq1 = 0.0; cq1 = 1.0; tq1 = 0.0; pq1r = -1
    # Boosted sleeves
    v15_a = 0.0; v15_l = 0.0; c15 = 1.0; t15 = 0.0
    q4_a = 0.0; q4_l = 0.0; cq4 = 1.0; tq4 = 0.0; pq4 = (-1.0, -1.0)
    # 50/50 Blend 1.0x (single net target W = 0.5*vt10 + 0.5*f2_bin!)
    vb10 = 0.0; cb10 = 1.0; tb10 = 0.0; pb10_reg = -1
    # 50/50 Boosted (two sleeves rebalanced quarterly)
    sb1 = 0.5; sb2 = 0.5; tbb = 0.0

    nav_q = np.empty(m); nav_p = np.empty(m); nav_w = np.empty(m)
    nav_b10 = np.empty(m); nav_q1 = np.empty(m); nav_bb = np.empty(m)
    prev_n15 = 1.0; prev_nq4 = 1.0

    for k in range(m):
        i = i_start + k
        si = i - delay_days
        bo, bi = b_on[i], b_in[i]
        qo, qi = q_on[i], q_in[i]
        lo, li = l_on[i], l_in[i]
        rfi = rf[i]

        pr = prim[si]; sc = sec[si]
        f2_on = 1.0 if pr == 1 else 0.0
        reg_i = (0 if sc == 1 else 1) if pr == 1 else (2 if sc == 1 else 3)
        w_vol10 = vt10[si]
        w_vol15 = vt15[si]

        # 1) QQQ B&H
        nq *= (1.0 + qo) * (1.0 + qi)
        nav_q[k] = nq

        # 2) Passive Big-8
        np_b *= (1.0 + bo) * (1.0 + bi)
        nav_p[k] = np_b

        # 3) Current Weather (1.0x, 10% deadband)
        vw *= 1.0 + bo; nw = vw + cw
        hw = vw / nw if nw > 0 else 0.0
        if k == 0 or abs(w_vol10 - hw) >= 0.10:
            tr = abs(nw * w_vol10 - vw)
            net = nw - tr * cost
            vw = net * w_vol10; cw = net - vw
            if k > 0:
                tw += tr / nw
        vw *= 1.0 + bi; cw *= 1.0 + rfi
        nav_w[k] = vw + cw

        # 4) 50/50 Big-8 1.0x (SINGLE COMBINED TARGET W = 0.5 * vt10 + 0.5 * F2_bin!)
        vb10 *= 1.0 + bo; nb10 = vb10 + cb10
        hb10 = vb10 / nb10 if nb10 > 0 else 0.0
        wb10 = 0.5 * w_vol10 + 0.5 * f2_on
        if k == 0 or pr != pb10_reg or abs(wb10 - hb10) >= 0.08:
            tr = abs(nb10 * wb10 - vb10)
            net = nb10 - tr * cost
            vb10 = net * wb10; cb10 = net - vb10
            pb10_reg = pr
            if k > 0:
                tb10 += tr / nb10
        vb10 *= 1.0 + bi; cb10 *= 1.0 + rfi
        nav_b10[k] = vb10 + cb10

        # 5) Q1 Big-8 1.0x (Weather gated by F2_med: Bear=0, BearPB<=25%)
        vq1 *= 1.0 + bo; nq1 = vq1 + cq1
        hq1 = vq1 / nq1 if nq1 > 0 else 0.0
        if reg_i in (0, 1):
            wq1 = w_vol10
        elif reg_i == 2:
            wq1 = min(0.25, w_vol10)
        else:
            wq1 = 0.0
        if k == 0 or reg_i != pq1r or (wq1 == 0.0 and hq1 > 1e-4) or abs(wq1 - hq1) >= 0.10:
            tr = abs(nq1 * wq1 - vq1)
            net = nq1 - tr * cost
            vq1 = net * wq1; cq1 = net - vq1
            pq1r = reg_i
            if k > 0:
                tq1 += tr / nq1
        vq1 *= 1.0 + bi; cq1 *= 1.0 + rfi
        nav_q1[k] = vq1 + cq1

        # 6) 50/50 Boosted (50% Big-8 Vol20 max 1.5x QLD + 50% Big-8 Q4 Calm 1.35x QLD)
        v15_a *= 1.0 + bo; v15_l *= 1.0 + lo; n15 = v15_a + v15_l + c15
        h15 = (v15_a + 2.0 * v15_l) / n15 if n15 > 0 else 0.0
        if k == 0 or abs(w_vol15 - h15) >= 0.10 or (h15 <= 1.0 < w_vol15) or (w_vol15 <= 1.0 < h15):
            wl = w_vol15 - 1.0 if w_vol15 > 1.0 else 0.0
            wa = 1.0 - wl if w_vol15 > 1.0 else w_vol15
            tr = abs(n15 * wa - v15_a) + abs(n15 * wl - v15_l)
            net = n15 - tr * cost
            v15_a, v15_l = net * wa, net * wl; c15 = net - v15_a - v15_l
            if k > 0:
                t15 += tr / n15
        v15_a *= 1.0 + bi; v15_l *= 1.0 + li; c15 *= 1.0 + rfi
        n15_end = v15_a + v15_l + c15
        r15 = n15_end / prev_n15 - 1.0; prev_n15 = n15_end

        q4_a *= 1.0 + bo; q4_l *= 1.0 + lo; nq4 = q4_a + q4_l + cq4
        if pr == 1:
            if sc == 1 and rv20[si] <= rv_calm:
                wa4, wl4 = 0.65, 0.35
            else:
                wa4, wl4 = 1.0, 0.0
        else:
            wa4, wl4 = 0.0, 0.0
        if k == 0 or (wa4, wl4) != pq4:
            tr = abs(nq4 * wa4 - q4_a) + abs(nq4 * wl4 - q4_l)
            net = nq4 - tr * cost
            q4_a, q4_l = net * wa4, net * wl4; cq4 = net - q4_a - q4_l
            pq4 = (wa4, wl4)
            if k > 0:
                tq4 += tr / nq4
        q4_a *= 1.0 + bi; q4_l *= 1.0 + li; cq4 *= 1.0 + rfi
        nq4_end = q4_a + q4_l + cq4
        rq4 = nq4_end / prev_nq4 - 1.0; prev_nq4 = nq4_end

        if k > 0 and k % 63 == 0:
            tot = sb1 + sb2; sh = abs(sb1 - 0.5 * tot)
            sb1 = sb2 = 0.5 * (tot - 2.0 * sh * cost)
            tbb += 2.0 * sh / tot
        sb1 *= 1.0 + r15; sb2 *= 1.0 + rq4
        nav_bb[k] = sb1 + sb2

    rf_mean = float(rf[i_start:].mean()) * 252.0

    def _m(nv: np.ndarray, turn: float) -> Tuple[float, float, float, float, float]:
        cagr = nv[-1] ** (1.0 / yrs) - 1.0
        pk = np.maximum.accumulate(nv)
        mdd = float((nv / pk - 1.0).min())
        rets = nv[1:] / nv[:-1] - 1.0
        vol = float(rets.std(ddof=1)) * math.sqrt(252.0)
        sh = (float(rets.mean()) * 252.0 - rf_mean) / vol if vol > 1e-9 else 0.0
        cal = cagr / abs(mdd) if mdd < -1e-9 else 0.0
        return (cagr * 100.0, mdd * 100.0, sh, cal, turn / yrs)

    metrics = {
        "QQQ B&H": _m(nav_q, 0.0),
        "Passive Big-8": _m(nav_p, 0.0),
        "Current Weather": _m(nav_w, tw),
        "50/50 Big-8 1.0x": _m(nav_b10, tb10),
        "Q1 Big-8 1.0x": _m(nav_q1, tq1),
        "50/50 Boosted": _m(nav_bb, 0.5 * (t15 + tq4) + tbb),
    }
    if return_navs:
        return metrics, {
            "QQQ B&H": nav_q, "Passive Big-8": nav_p, "Current Weather": nav_w,
            "50/50 Big-8 1.0x": nav_b10, "Q1 Big-8 1.0x": nav_q1, "50/50 Boosted": nav_bb,
        }
    return metrics, None


def hac_reg(r_s: np.ndarray, r_b: np.ndarray, r_f: np.ndarray, lags: int = 21) -> Tuple[float, float, float, float]:
    y = r_s - r_f; x = r_b - r_f
    X = np.column_stack([np.ones(len(x)), x])
    bh = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ bh; n = len(e)
    S = np.zeros((2, 2))
    for l in range(lags + 1):
        w = 1.0 if l == 0 else 1.0 - l / (lags + 1.0)
        G = (X[l:].T * e[l:]) @ (X[:n - l] * e[:n - l, None]) if l > 0 else (X.T * (e * e)) @ X
        S += w * (G if l == 0 else G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    se = math.sqrt((XtXi @ S @ XtXi)[0, 0])
    t = bh[0] / se
    p = math.erfc(abs(t) / math.sqrt(2.0))
    return bh[0] * 252.0 * 100.0, bh[1], t, p


def hac_mean_diff(diff: np.ndarray, lags: int = 21) -> Tuple[float, float, float]:
    n = len(diff); mu = diff.mean(); e = diff - mu
    s = float(np.dot(e, e))
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        s += 2.0 * w * float(np.dot(e[l:], e[:-l]))
    se = math.sqrt(max(s, 1e-18)) / n
    t = mu / se
    p = math.erfc(abs(t) / math.sqrt(2.0))
    return mu * 252.0 * 100.0, t, p


def detailed_stats(nav: np.ndarray, dates: np.ndarray, q_nav: np.ndarray, rf_d: np.ndarray, turn_yr: float) -> dict:
    r = nav[1:] / nav[:-1] - 1.0
    rq = q_nav[1:] / q_nav[:-1] - 1.0
    yrs = len(r) / 252.0
    cagr = (nav[-1] / nav[0]) ** (1.0 / yrs) - 1.0
    vol = float(r.std(ddof=1)) * math.sqrt(252.0)
    rf_ann = float(rf_d.mean()) * 252.0
    sharpe = (float(r.mean()) * 252.0 - rf_ann) / vol
    dn = np.minimum(r - rf_d, 0.0)
    dd_dev = math.sqrt(float((dn * dn).mean()) * 252.0)
    sortino = (float(r.mean()) * 252.0 - rf_ann) / dd_dev if dd_dev > 0 else 0.0

    pk = np.maximum.accumulate(nav)
    dd_arr = nav / pk - 1.0
    mdd = float(dd_arr.min())
    calmar = cagr / abs(mdd)
    ulcer = math.sqrt(float(np.mean((dd_arr * 100.0) ** 2)))

    # Longest underwater spell (trading days)
    uw = max_uw = 0
    for d in dd_arr:
        if d < -1e-9:
            uw += 1; max_uw = max(max_uw, uw)
        else:
            uw = 0

    # Daily CVaR 95% / 99%
    q5 = np.percentile(r, 5); q1 = np.percentile(r, 1)
    cvar95 = float(r[r <= q5].mean()) * 100.0
    cvar99 = float(r[r <= q1].mean()) * 100.0

    # Monthly & Quarterly stats + Up/Down capture
    dt_idx = pd.to_datetime(dates)
    ms = pd.Series(nav, index=dt_idx).resample("ME").last().pct_change().dropna()
    mq = pd.Series(q_nav, index=dt_idx).resample("ME").last().pct_change().dropna()
    qs = pd.Series(nav, index=dt_idx).resample("QE").last().pct_change().dropna()
    up = mq > 0; dnm = mq < 0
    up_cap = float(ms[up].mean() / mq[up].mean()) * 100.0
    dn_cap = float(ms[dnm].mean() / mq[dnm].mean()) * 100.0

    # IR & HAC alpha vs QQQ
    ex = r - rq
    te = float(ex.std(ddof=1)) * math.sqrt(252.0)
    ir = float(ex.mean()) * 252.0 / te if te > 1e-9 else 0.0
    alpha, beta, ta, pa = hac_reg(r, rq, rf_d)

    return {
        "end_100k": round(float(nav[-1]) * 100000.0, 0),
        "cagr_pct": round(cagr * 100.0, 2),
        "vol_pct": round(vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "max_dd_pct": round(mdd * 100.0, 2),
        "calmar": round(calmar, 2),
        "ulcer_idx": round(ulcer, 2),
        "max_uw_days": int(max_uw),
        "cvar95_pct": round(cvar95, 2),
        "cvar99_pct": round(cvar99, 2),
        "ir_vs_qqq": round(ir, 2),
        "alpha_pct": round(alpha, 2),
        "beta": round(beta, 2),
        "alpha_t": round(ta, 2),
        "alpha_p": round(pa, 4),
        "up_capture_pct": round(up_cap, 1),
        "dn_capture_pct": round(dn_cap, 1),
        "monthly_win_pct": round(float((ms > 0).mean()) * 100.0, 1),
        "worst_month_pct": round(float(ms.min()) * 100.0, 2),
        "worst_qtr_pct": round(float(qs.min()) * 100.0, 2),
        "turn_yr": round(turn_yr, 2),
    }


def _battery1_paired(rets_map: Dict[str, np.ndarray], rf_d: np.ndarray, n_paths: int, horizon: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_hist = len(rf_d); yrs = horizon / 252.0; p_stop = 1.0 / 21.0
    batch = 500
    cagr = {k: np.empty(n_paths) for k in NAMES}
    mdd = {k: np.empty(n_paths) for k in NAMES}
    cal = {k: np.empty(n_paths) for k in NAMES}
    sh = {k: np.empty(n_paths) for k in NAMES}
    endv = {k: np.empty(n_paths) for k in NAMES}
    tb_c = np.empty(n_paths)
    fan_grid = np.arange(0, horizon + 1, 21)
    fans = {k: [] for k in ("QQQ B&H", "Current Weather", "50/50 Big-8 1.0x", "50/50 Boosted")} if horizon == 2520 else None

    done = 0
    while done < n_paths:
        bsz = min(batch, n_paths - done)
        idx = np.empty((bsz, horizon), dtype=np.int32)
        starts = rng.integers(0, n_hist, size=(bsz, horizon))
        sw = rng.random((bsz, horizon)) < p_stop; sw[:, 0] = True
        cur = starts[:, 0].copy(); idx[:, 0] = cur
        for t in range(1, horizon):
            cur = np.where(sw[:, t], starts[:, t], (cur + 1) % n_hist)
            idx[:, t] = cur
        rf_m = rf_d[idx].mean(axis=1) * 252.0
        tb_c[done:done + bsz] = (np.prod(1.0 + rf_d[idx], axis=1) ** (1.0 / yrs) - 1.0) * 100.0
        for k in NAMES:
            rr = rets_map[k][idx]
            eq = np.cumprod(1.0 + rr, axis=1)
            e = eq[:, -1]
            endv[k][done:done + bsz] = e * 100000.0
            cg = e ** (1.0 / yrs) - 1.0
            cagr[k][done:done + bsz] = cg * 100.0
            pk = np.maximum.accumulate(np.concatenate([np.ones((bsz, 1)), eq], axis=1), axis=1)[:, 1:]
            dd = (eq / pk - 1.0).min(axis=1)
            mdd[k][done:done + bsz] = dd * 100.0
            vol = rr.std(axis=1, ddof=1) * math.sqrt(252.0)
            sh[k][done:done + bsz] = (rr.mean(axis=1) * 252.0 - rf_m) / np.maximum(vol, 1e-9)
            cal[k][done:done + bsz] = cg / np.maximum(np.abs(dd), 1e-9)
            if fans is not None and k in fans:
                eqf = np.concatenate([np.ones((bsz, 1)), eq], axis=1)
                fans[k].append(eqf[:, fan_grid] * 100.0)
        done += bsz

    t = "50/50 Big-8 1.0x"
    out = {
        "n_paths": n_paths, "horizon_yrs": round(yrs, 1),
        "stats": {k: {"end_100k": _dist_stats(endv[k]), "cagr": _dist_stats(cagr[k]), "mdd": _dist_stats(mdd[k]), "sharpe": _dist_stats(sh[k]), "calmar": _dist_stats(cal[k])} for k in NAMES},
        "probs_5050_1x": {
            "P_gt_QQQ_cagr": round(float((cagr[t] > cagr["QQQ B&H"]).mean()) * 100, 1),
            "P_gt_QQQ_calmar": round(float((cal[t] > cal["QQQ B&H"]).mean()) * 100, 1),
            "P_gt_QQQ_sharpe": round(float((sh[t] > sh["QQQ B&H"]).mean()) * 100, 1),
            "P_better_mdd_QQQ": round(float((mdd[t] > mdd["QQQ B&H"]).mean()) * 100, 1),
            "P_gt_Weather_cagr": round(float((cagr[t] > cagr["Current Weather"]).mean()) * 100, 1),
            "P_gt_Weather_calmar": round(float((cal[t] > cal["Current Weather"]).mean()) * 100, 1),
            "P_better_mdd_Weather": round(float((mdd[t] > mdd["Current Weather"]).mean()) * 100, 1),
            "P_gt_Passive_calmar": round(float((cal[t] > cal["Passive Big-8"]).mean()) * 100, 1),
            "P_mdd_le_25": {k: round(float((mdd[k] <= -25.0).mean()) * 100, 1) for k in NAMES},
            "P_mdd_le_30": {k: round(float((mdd[k] <= -30.0).mean()) * 100, 1) for k in NAMES},
            "P_mdd_le_40": {k: round(float((mdd[k] <= -40.0).mean()) * 100, 1) for k in NAMES},
            "P_loss": {k: round(float((cagr[k] < 0.0).mean()) * 100, 2) for k in NAMES},
            "P_lt_tbills": {k: round(float((cagr[k] < tb_c).mean()) * 100, 2) for k in NAMES},
        },
        "_arrays": {"cagr": cagr, "mdd": mdd, "cal": cal},
    }
    if fans is not None:
        out["_fan"] = {"x_yrs": fan_grid / 252.0, **{k: np.percentile(np.concatenate(v, axis=0), [10, 25, 50, 75, 90], axis=0) for k, v in fans.items()}}
    return out


def _run_synth(b_on, b_in, q_on, q_in, l_on, l_in, rf, pool, weights, n_paths, horizon, block, seed, jitter=False):
    rng = np.random.default_rng(seed)
    warmup = 260; tot = warmup + horizon
    mat = {k: np.empty((n_paths, 4)) for k in NAMES}
    for p in range(n_paths):
        ix = _sample_stationary_indices(rng, pool, tot, block, weights)
        if jitter:
            cbps = float(rng.uniform(10.0, 40.0))
            dly = int(rng.choice([1, 2]))
            fsp = float(rng.uniform(40.0, 60.0))
            ssp = float(rng.uniform(160.0, 240.0))
            bnd = float(rng.uniform(0.020, 0.030))
            tvol = float(rng.uniform(0.16, 0.24))
            rvc = float(rng.uniform(0.144, 0.216))
        else:
            cbps, dly, fsp, ssp, bnd, tvol, rvc = 10.0, 1, 50.0, 200.0, 0.025, 0.20, 0.18
        mt, _ = sim_big8_family(
            b_on[ix], b_in[ix], q_on[ix], q_in[ix], l_on[ix], l_in[ix], rf[ix],
            warmup, fsp, ssp, bnd, tvol, rvc, cbps, dly,
        )
        for k in NAMES:
            mat[k][p] = mt[k][:4]
    out = {}
    for k in NAMES:
        a = mat[k]
        out[k] = {
            "med_cagr": round(float(np.median(a[:, 0])), 2),
            "med_mdd": round(float(np.median(a[:, 1])), 2),
            "med_sh": round(float(np.median(a[:, 2])), 2),
            "med_cal": round(float(np.median(a[:, 3])), 3),
            "p_gt_weather_cal": round(float((a[:, 3] > mat["Current Weather"][:, 3]).mean()) * 100, 1),
            "p_gt_qqq_cal": round(float((a[:, 3] > mat["QQQ B&H"][:, 3]).mean()) * 100, 1),
            "p_gt_passive_cal": round(float((a[:, 3] > mat["Passive Big-8"][:, 3]).mean()) * 100, 1),
        }
    return out


def main() -> None:
    t0 = time.time()
    df = load_data()
    full_idx = list(df.index)
    q_on_f, q_in_f, l_on_f, l_in_f, rf_f = leg_returns(df, synthetic_only=False)

    # Load Cleaned Big-8 basket
    cal = [d for d in df.index if d >= CAL_START]
    lineups = load_lineups(8)
    basket, _, _ = build_basket(lineups, cal, COST_BPS)
    b_idx = list(basket.index)
    bo, bc = basket["open"].values, basket["close"].values
    b_on_a = np.r_[0.0, bo[1:] / bc[:-1] - 1.0]; b_in_a = bc / bo - 1.0
    pm = {d: i for i, d in enumerate(full_idx)}
    q_on_a = np.array([q_on_f[pm[d]] for d in b_idx])
    q_in_a = np.array([q_in_f[pm[d]] for d in b_idx])
    l_on_a = np.array([l_on_f[pm[d]] for d in b_idx])
    l_in_a = np.array([l_in_f[pm[d]] for d in b_idx])
    rf_a = np.array([rf_f[pm[d]] for d in b_idx])

    i0 = int(np.searchsorted(np.asarray(b_idx), B8_START))
    dates = np.asarray(b_idx[i0:])
    rf_d = rf_a[i0 + 1:]

    # 1. Detailed historical stats
    hist_m, navs = sim_big8_family(b_on_a, b_in_a, q_on_a, q_in_a, l_on_a, l_in_a, rf_a, i0, return_navs=True)
    dstats = {k: detailed_stats(navs[k], dates, navs["QQQ B&H"], rf_d, hist_m[k][4]) for k in NAMES}
    r_map = {k: navs[k][1:] / navs[k][:-1] - 1.0 for k in NAMES}
    pair_diff_ann, pair_t, pair_p = hac_mean_diff(r_map["50/50 Big-8 1.0x"] - r_map["Current Weather"])

    print("=" * 124)
    print(f"  DETAILED STATISTICAL AUDIT — CLEANED BIG-8 ({dates[0]} -> {dates[-1]}, 10 bps, DTB3 cash)")
    print("=" * 124)
    print(f"  {'Strategy':18s} | {'End $100k':>10s} | {'CAGR':>6s} | {'Vol':>5s} | {'Sh':>4s} | {'Sort':>4s} | {'MaxDD':>7s} | {'Cal':>4s} | {'Ulcer':>5s} | {'UWd':>4s} | {'Alpha(p)':>14s} | {'Beta':>4s} | {'Up/DnCap':>9s} | {'CVaR99':>6s} | {'Turn':>5s}")
    print("  " + "-" * 138)
    for k in NAMES:
        s = dstats[k]
        print(f"  {k:18s} | ${s['end_100k']:9,.0f} | {s['cagr_pct']:5.2f}% | {s['vol_pct']:4.1f}% | {s['sharpe']:.2f} | {s['sortino']:.2f} | {s['max_dd_pct']:6.2f}% | {s['calmar']:.2f} | {s['ulcer_idx']:5.2f} | {s['max_uw_days']:4d} | {s['alpha_pct']:+5.2f}% ({s['alpha_p']:.3f}) | {s['beta']:.2f} | {s['up_capture_pct']:4.0f}/{s['dn_capture_pct']:3.0f}% | {s['cvar99_pct']:6.2f}% | {s['turn_yr']:4.2f}x")
    print(f"\n  Paired HAC diff (50/50 1.0x - Current Weather): {pair_diff_ann:+.2f}%/yr (t={pair_t:+.2f}, p={pair_p:.3f})")

    # Calendar years table
    dt_i = pd.to_datetime(dates)
    cal_df = pd.DataFrame({k: navs[k] for k in NAMES}, index=dt_i).resample("YE").last()
    cy = cal_df.pct_change()
    cy.iloc[0] = cal_df.iloc[0] / pd.Series({k: navs[k][0] for k in NAMES}) - 1.0
    cy.index = cy.index.year
    cy_pct = (cy * 100.0).round(2)
    print("\n  Calendar Year Returns (%):")
    print(cy_pct.to_string())

    # Friction & delay ladders
    fric = {k: {} for k in NAMES}
    for bps in (10.0, 20.0, 30.0, 50.0):
        mt, _ = sim_big8_family(b_on_a, b_in_a, q_on_a, q_in_a, l_on_a, l_in_a, rf_a, i0, cost_bps=bps)
        for k in NAMES:
            fric[k][str(int(bps))] = round(mt[k][0], 2)
    delay = {k: {} for k in NAMES}
    for dly in (1, 2, 3):
        mt, _ = sim_big8_family(b_on_a, b_in_a, q_on_a, q_in_a, l_on_a, l_in_a, rf_a, i0, delay_days=dly)
        for k in NAMES:
            delay[k][f"T+{dly}"] = round(mt[k][0], 2)

    # 2. Battery 1: 10,000-path paired stationary block bootstrap (5Y & 10Y)
    print("\nRunning Battery 1 (10,000 paired paths: 5Y & 10Y, 21d blocks)...")
    b1_5y = _battery1_paired(r_map, rf_d, 10000, 1260, seed=42)
    b1_10y = _battery1_paired(r_map, rf_d, 10000, 2520, seed=43)
    print(f"  B1 5Y : 50/50 1.0x med={b1_5y['stats']['50/50 Big-8 1.0x']['cagr']['p50']}% (DD {b1_5y['stats']['50/50 Big-8 1.0x']['mdd']['p50']}%) | P(>Wth Cal)={b1_5y['probs_5050_1x']['P_gt_Weather_calmar']}% | P(>QQQ Cal)={b1_5y['probs_5050_1x']['P_gt_QQQ_calmar']}%")
    print(f"  B1 10Y: 50/50 1.0x med={b1_10y['stats']['50/50 Big-8 1.0x']['cagr']['p50']}% (DD {b1_10y['stats']['50/50 Big-8 1.0x']['mdd']['p50']}%) | P(>Wth Cal)={b1_10y['probs_5050_1x']['P_gt_Weather_calmar']}% | P(>QQQ Cal)={b1_10y['probs_5050_1x']['P_gt_QQQ_calmar']}%")

    # 3. Battery 2: Cycle-length synthetic unseen markets (63d, 126d, 252d, 504d)
    print("\nRunning Battery 2 (500 synthetic 10Y markets each at 63/126/252/504d blocks)...")
    pool_b8 = np.arange(i0, len(b_idx))
    b2 = {}
    for bl in (63.0, 126.0, 252.0, 504.0):
        r = _run_synth(b_on_a, b_in_a, q_on_a, q_in_a, l_on_a, l_in_a, rf_a, pool_b8, None, 500, 2520, bl, seed=int(200 + bl))
        b2[str(int(bl))] = r
        s5 = r["50/50 Big-8 1.0x"]; sw = r["Current Weather"]; sq = r["QQQ B&H"]
        print(f"  block={int(bl):3d}d | 50/50={s5['med_cagr']:5.2f}% (DD {s5['med_mdd']:5.1f}%, Cal {s5['med_cal']:.3f}) | Wth={sw['med_cagr']:5.2f}% (Cal {sw['med_cal']:.3f}) | QQQ={sq['med_cagr']:5.2f}% | P(>Wth)={s5['p_gt_weather_cal']:4.1f}% | P(>QQQ)={s5['p_gt_qqq_cal']:4.1f}%")

    # 4. Battery 3: 3 Adversarial Nightmares
    print("\nRunning Battery 3 (3 adversarial nightmare scenarios, 500 paths each)...")
    # A: Mega-cap stall / chop (2011-2016 + 2022 + 2026 weighted 3x)
    d_b8 = np.asarray(b_idx[i0:])
    chop_mask = (d_b8 <= "2016-06-30") | ((d_b8 >= "2022-01-01") & (d_b8 <= "2022-12-31")) | (d_b8 >= "2026-01-01")
    w_chop = np.where(chop_mask, 3.0, 1.0); w_chop /= w_chop.sum()
    nm_a = _run_synth(b_on_a, b_in_a, q_on_a, q_in_a, l_on_a, l_in_a, rf_a, pool_b8, w_chop, 500, 2520, 126.0, seed=801)

    # B: Injected 2000-2002 Dot-Com & 2008 GFC crash stress (full 27.5Y QQQ pool; empirical Big-8 beta + resid vol pre-2011)
    rng_res = np.random.default_rng(802)
    b8_beta = dstats["Passive Big-8"]["beta"]
    b_tot = (1.0 + b_on_a[i0 + 1:]) * (1.0 + b_in_a[i0 + 1:]) - 1.0
    q_tot = (1.0 + q_on_a[i0 + 1:]) * (1.0 + q_in_a[i0 + 1:]) - 1.0
    resid = b_tot - b8_beta * q_tot
    sig_res = float(resid.std(ddof=1))
    print(f"  [Crash Stress] Empirical Big-8 beta={b8_beta:.2f}, daily idio resid={sig_res*100:.2f}% (pre-2011 synthetic Big-8 injected from real 1999-2010 QQQ)")

    i_v6 = int(np.searchsorted(np.asarray(full_idx), V6_START))
    b_on_ext = np.empty(len(full_idx)); b_in_ext = np.empty(len(full_idx))
    b_map = {d: i for i, d in enumerate(b_idx)}
    for j, dt in enumerate(full_idx):
        if dt in b_map and b_map[dt] >= i0:
            k = b_map[dt]
            b_on_ext[j] = b_on_a[k]; b_in_ext[j] = b_in_a[k]
        else:
            b_on_ext[j] = b8_beta * q_on_f[j]
            b_in_ext[j] = np.clip(b8_beta * q_in_f[j] + rng_res.normal(0.0, sig_res), -0.5, 0.5)
    pool_27 = np.arange(i_v6, len(full_idx))
    nm_b = _run_synth(b_on_ext, b_in_ext, q_on_f, q_in_f, l_on_f, l_in_f, rf_f, pool_27, None, 500, 2520, 252.0, seed=803)

    # C: Simultaneous jitter + 10-40 bps + T+1/T+2 delay
    nm_c = _run_synth(b_on_a, b_in_a, q_on_a, q_in_a, l_on_a, l_in_a, rf_a, pool_b8, None, 500, 2520, 126.0, seed=804, jitter=True)

    for lbl, r in [("Nightmare A (Mega-Cap Stall/Chop)", nm_a), ("Nightmare B (Injected 2000-02 & 2008 Crashes)", nm_b), ("Nightmare C (Jitter+10-40bps+Lag)", nm_c)]:
        print(f"  {lbl}:")
        for k in ("QQQ B&H", "Passive Big-8", "Current Weather", "50/50 Big-8 1.0x", "Q1 Big-8 1.0x", "50/50 Boosted"):
            d = r[k]
            print(f"    {k:18s}: med={d['med_cagr']:5.2f}% | DD={d['med_mdd']:6.1f}% | Cal={d['med_cal']:.3f} | P(>Wth)={d['p_gt_weather_cal']:5.1f}% | P(>QQQ)={d['p_gt_qqq_cal']:5.1f}%")

    # 5. Battery 4: Real Rolling Windows (3Y, 5Y, 10Y)
    rolling = {}
    print("\n  Real Historical Rolling Windows (2011-2026):")
    for wlab, w in [("3Y", 756), ("5Y", 1260), ("10Y", 2520)]:
        yrs = w / 252.0
        cq = (navs["QQQ B&H"][w:] / navs["QQQ B&H"][:-w]) ** (1 / yrs) - 1
        cw = (navs["Current Weather"][w:] / navs["Current Weather"][:-w]) ** (1 / yrs) - 1
        rolling[wlab] = {}
        print(f"  --- Rolling {wlab} (n={len(cq)}) ---")
        for k in NAMES:
            ck = (navs[k][w:] / navs[k][:-w]) ** (1 / yrs) - 1
            rolling[wlab][k] = {
                "med_cagr": round(float(np.median(ck)) * 100, 2),
                "worst_cagr": round(float(ck.min()) * 100, 2),
                "pct_gt_qqq": round(float((ck > cq).mean()) * 100, 1),
                "pct_gt_weather": round(float((ck > cw).mean()) * 100, 1),
            }
            d = rolling[wlab][k]
            print(f"    {k:18s}: med={d['med_cagr']:5.2f}% | worst={d['worst_cagr']:+6.2f}% | >QQQ={d['pct_gt_qqq']:5.1f}% | >Wth={d['pct_gt_weather']:5.1f}%")

    # -----------------------------------------------------------------------
    # 3 PUBLICATION-GRADE CHARTS
    # -----------------------------------------------------------------------
    # Chart 1: 10,000-Path 10Y Fan + CAGR/MaxDD Dist
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), facecolor="white")
    fig.suptitle("Big-8 50/50 (1.0x): 10,000-Path Paired Block Bootstrap (10-Year Horizon, 21-Day Blocks)", fontsize=13.5, fontweight="bold", y=0.98)

    ax = axes[0]
    fan = b1_10y["_fan"]; xy = fan["x_yrs"]
    ax.fill_between(xy, fan["QQQ B&H"][0], fan["QQQ B&H"][4], color=COLORS["QQQ B&H"], alpha=0.10, label="QQQ p10–p90")
    ax.fill_between(xy, fan["50/50 Big-8 1.0x"][0], fan["50/50 Big-8 1.0x"][4], color=COLORS["50/50 Big-8 1.0x"], alpha=0.16, label="50/50 1.0x p10–p90")
    ax.plot(xy, fan["50/50 Boosted"][2], color=COLORS["50/50 Boosted"], lw=1.8, ls="-.", label=f"50/50 Boosted med (${b1_10y['stats']['50/50 Boosted']['end_100k']['p50']/1000:.0f}k)")
    ax.plot(xy, fan["50/50 Big-8 1.0x"][2], color=COLORS["50/50 Big-8 1.0x"], lw=2.4, label=f"50/50 1.0x med (${b1_10y['stats']['50/50 Big-8 1.0x']['end_100k']['p50']/1000:.0f}k)")
    ax.plot(xy, fan["Current Weather"][2], color=COLORS["Current Weather"], lw=1.8, label=f"Current Weather med (${b1_10y['stats']['Current Weather']['end_100k']['p50']/1000:.0f}k)")
    ax.plot(xy, fan["QQQ B&H"][2], color=COLORS["QQQ B&H"], lw=1.5, ls="--", label=f"QQQ med (${b1_10y['stats']['QQQ B&H']['end_100k']['p50']/1000:.0f}k)")
    ax.set_yscale("log"); ax.set_title("A. 10-Year Wealth Fan ($100k Start)", fontweight="bold")
    ax.set_xlabel("Years"); ax.set_ylabel("Portfolio Value ($k, log scale)")
    ax.grid(True, which="both", alpha=0.22); ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    ax = axes[1]; ar = b1_10y["_arrays"]["cagr"]; bc_bins = np.linspace(0, 38, 45)
    for k, al in [("QQQ B&H", 0.26), ("Current Weather", 0.34), ("50/50 Big-8 1.0x", 0.50)]:
        ax.hist(ar[k], bins=bc_bins, alpha=al, color=COLORS[k], density=True, label=f"{k} (med {b1_10y['stats'][k]['cagr']['p50']:.1f}%)")
    ax.set_title(f"B. 10Y CAGR Dist (P[50/50>QQQ]={b1_10y['probs_5050_1x']['P_gt_QQQ_cagr']:.0f}%)", fontweight="bold")
    ax.set_xlabel("Annualized Return (%)"); ax.set_ylabel("Density")
    ax.grid(True, alpha=0.22); ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    ax = axes[2]; md = b1_10y["_arrays"]["mdd"]; bd_bins = np.linspace(-65, -10, 45)
    for k, al in [("Passive Big-8", 0.22), ("Current Weather", 0.32), ("50/50 Big-8 1.0x", 0.52)]:
        ax.hist(md[k], bins=bd_bins, alpha=al, color=COLORS[k], density=True, label=f"{k} (med {b1_10y['stats'][k]['mdd']['p50']:.1f}%)")
    ax.axvline(-30.0, color="#dc2626", ls=":", lw=1.3, label="-30% line")
    ax.set_title(f"C. 10Y MaxDD Dist (P[50/50>Wth DD]={b1_10y['probs_5050_1x']['P_better_mdd_Weather']:.0f}%)", fontweight="bold")
    ax.set_xlabel("Worst Drawdown (%)"); ax.set_ylabel("Density")
    ax.grid(True, alpha=0.22); ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    fig.text(0.01, 0.01, "Cleaned Big-8 Top-8 Nasdaq-100 basket (2011–2026) | Paired stationary block bootstrap (21d blocks) | 10 bps cost | DTB3 cash | seed=42", fontsize=8.1, color="#475569")
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    p1 = OUT / "big8_5050_mc_fan_and_stats.png"
    fig.savefig(p1, dpi=160); shutil.copy2(p1, ARTIFACT_DIR / p1.name); plt.close(fig)

    # Chart 2: Synthetic Cycle Lengths + Injected Dot-Com/GFC + Nightmares
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), facecolor="white")
    fig.suptitle("Batteries 2 & 3: Brand-New Synthetic Markets & Adversarial Crash Stress (Rules Re-Run From Scratch)", fontsize=13.2, fontweight="bold", y=0.98)

    ax = axes[0]
    bls = [63, 126, 252, 504]; xl = ["63d\n(3m)", "126d\n(6m)", "252d\n(1y)", "504d\n(2y)"]; x = np.arange(len(bls))
    for k in ("QQQ B&H", "Current Weather", "50/50 Big-8 1.0x", "Q1 Big-8 1.0x", "50/50 Boosted"):
        ys = [b2[str(b)][k]["med_cal"] for b in bls]
        lw = 2.6 if k == "50/50 Big-8 1.0x" else 1.8
        ls = "--" if k == "QQQ B&H" else "-"
        ax.plot(x, ys, marker="o", lw=lw, ls=ls, color=COLORS[k], label=k)
    ax.set_xticks(x); ax.set_xticklabels(xl); ax.set_ylabel("Median Calmar (500 Unseen 10Y Paths)")
    ax.set_xlabel("Market Cycle Persistence (Mean Block Length)")
    ax.set_title("A. Cycle-Length Resilience (Calmar)", fontweight="bold")
    ax.set_ylim(0.45, 1.05); ax.grid(True, alpha=0.22); ax.legend(loc="upper left", fontsize=7.6, frameon=True)

    ax = axes[1]
    sc_names = ["Nightmare A:\nMega-Cap Stall", "Nightmare B:\nDot-Com+GFC*", "Nightmare C:\nJitter+Cost+Lag"]
    xs = np.arange(3); bw = 0.19
    for j, k in enumerate(("QQQ B&H", "Current Weather", "50/50 Big-8 1.0x", "Q1 Big-8 1.0x")):
        vals = [nm_a[k]["med_cal"], nm_b[k]["med_cal"], nm_c[k]["med_cal"]]
        ax.bar(xs + (j - 1.5) * bw, vals, bw, color=COLORS[k], label=k)
        for ii, vv in enumerate(vals):
            ax.text(xs[ii] + (j - 1.5) * bw, vv + 0.012, f"{vv:.2f}", ha="center", fontsize=6.6, color=COLORS[k], fontweight="bold")
    ax.set_xticks(xs); ax.set_xticklabels(sc_names, fontsize=8.4)
    ax.set_ylabel("Median Calmar Ratio (500 Paths Each)")
    ax.set_title("B. Adversarial Nightmare Scenarios (Calmar)", fontweight="bold")
    ax.set_ylim(0, 0.92); ax.grid(True, axis="y", alpha=0.22); ax.legend(loc="upper right", fontsize=7.6, frameon=True)

    ax = axes[2]
    mdd_b = [nm_b[k]["med_mdd"] for k in ("QQQ B&H", "Passive Big-8", "Current Weather", "50/50 Big-8 1.0x", "Q1 Big-8 1.0x")]
    mdd_lbls = ["QQQ\nB&H", "Passive\nBig-8", "Current\nWeather", "50/50\n1.0x", "Q1\n1.0x"]
    mdd_cols = [COLORS[k] for k in ("QQQ B&H", "Passive Big-8", "Current Weather", "50/50 Big-8 1.0x", "Q1 Big-8 1.0x")]
    xm = np.arange(5)
    ax.bar(xm, [abs(v) for v in mdd_b], color=mdd_cols, width=0.62)
    for ii, vv in enumerate(mdd_b):
        ax.text(xm[ii], abs(vv) + 1.1, f"{vv:.1f}%", ha="center", fontsize=8.4, fontweight="bold", color=mdd_cols[ii])
    ax.set_xticks(xm); ax.set_xticklabels(mdd_lbls, fontsize=8.5)
    ax.set_ylabel("Median 10Y Worst Drawdown (Magnitude %)")
    ax.set_title("C. Injected Dot-Com + GFC Crash* MaxDD", fontweight="bold")
    ax.set_ylim(0, 74); ax.grid(True, axis="y", alpha=0.22)

    fig.text(0.01, 0.01, "*Nightmare B injects synthetic pre-2011 Big-8 returns using empirical beta (1.08) + residual vol from real 1999–2010 QQQ to stress-test a 2000–02/2008-style crash.", fontsize=8.0, color="#475569")
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    p2 = OUT / "big8_5050_synthetic_and_crashes.png"
    fig.savefig(p2, dpi=160); shutil.copy2(p2, ARTIFACT_DIR / p2.name); plt.close(fig)

    # Chart 3: Calendar Years + Tail-Risk Cliffs + Friction Ladder
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), facecolor="white")
    fig.suptitle("Big-8 50/50 (1.0x): Year-by-Year Returns, Tail Drawdown Odds & Cost Sensitivity", fontsize=13.5, fontweight="bold", y=0.98)

    ax = axes[0]
    yrs_x = cy_pct.index.values; w = 0.27
    ax.bar(yrs_x - w, cy_pct["QQQ B&H"].values, w, color=COLORS["QQQ B&H"], label="QQQ B&H")
    ax.bar(yrs_x, cy_pct["Current Weather"].values, w, color=COLORS["Current Weather"], label="Current Weather")
    ax.bar(yrs_x + w, cy_pct["50/50 Big-8 1.0x"].values, w, color=COLORS["50/50 Big-8 1.0x"], label="50/50 1.0x")
    ax.axhline(0, color="#334155", lw=0.8)
    ax.set_xticks(yrs_x); ax.set_xticklabels([str(y)[-2:] for y in yrs_x], fontsize=8.0)
    ax.set_xlabel("Calendar Year (2011–2026)"); ax.set_ylabel("Annual Return (%)")
    ax.set_title("A. Calendar Years (2022: -25.6% vs -30.9% / -32.6%)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.22); ax.legend(loc="upper left", fontsize=7.6)

    ax = axes[1]
    cats = ["MDD ≤ -25%", "MDD ≤ -30%", "MDD ≤ -40%", "5Y Loss", "5Y < T-Bills"]
    xq = np.arange(len(cats)); bw3 = 0.25
    pb10 = b1_10y["probs_5050_1x"]; pb5 = b1_5y["probs_5050_1x"]
    vq = [pb10["P_mdd_le_25"]["QQQ B&H"], pb10["P_mdd_le_30"]["QQQ B&H"], pb10["P_mdd_le_40"]["QQQ B&H"], pb5["P_loss"]["QQQ B&H"], pb5["P_lt_tbills"]["QQQ B&H"]]
    vw = [pb10["P_mdd_le_25"]["Current Weather"], pb10["P_mdd_le_30"]["Current Weather"], pb10["P_mdd_le_40"]["Current Weather"], pb5["P_loss"]["Current Weather"], pb5["P_lt_tbills"]["Current Weather"]]
    v5 = [pb10["P_mdd_le_25"]["50/50 Big-8 1.0x"], pb10["P_mdd_le_30"]["50/50 Big-8 1.0x"], pb10["P_mdd_le_40"]["50/50 Big-8 1.0x"], pb5["P_loss"]["50/50 Big-8 1.0x"], pb5["P_lt_tbills"]["50/50 Big-8 1.0x"]]
    ax.bar(xq - bw3, vq, bw3, color=COLORS["QQQ B&H"], label="QQQ B&H")
    ax.bar(xq, vw, bw3, color=COLORS["Current Weather"], label="Current Weather")
    ax.bar(xq + bw3, v5, bw3, color=COLORS["50/50 Big-8 1.0x"], label="50/50 1.0x")
    for ii in range(len(cats)):
        ax.text(xq[ii] - bw3, vq[ii] + 1.2, f"{vq[ii]:.0f}%", ha="center", fontsize=6.6, color=COLORS["QQQ B&H"])
        ax.text(xq[ii], vw[ii] + 1.2, f"{vw[ii]:.0f}%", ha="center", fontsize=6.6, color=COLORS["Current Weather"])
        ax.text(xq[ii] + bw3, v5[ii] + 1.2, f"{v5[ii]:.0f}%", ha="center", fontsize=6.6, color=COLORS["50/50 Big-8 1.0x"], fontweight="bold")
    ax.set_xticks(xq); ax.set_xticklabels(cats, fontsize=8.0, rotation=10)
    ax.set_ylabel("Probability (% of 10,000 Paths)")
    ax.set_title("B. Tail-Risk Cliffs (Lower = Better)", fontweight="bold")
    ax.set_ylim(0, max(vq) * 1.18); ax.grid(True, axis="y", alpha=0.22); ax.legend(loc="upper right", fontsize=7.6)

    ax = axes[2]
    bps_x = [10, 20, 30, 50]
    for k in ("50/50 Boosted", "50/50 Big-8 1.0x", "Current Weather", "Q1 Big-8 1.0x"):
        ys = [fric[k][str(b)] for b in bps_x]
        ax.plot(bps_x, ys, marker="o", lw=2.3 if k == "50/50 Big-8 1.0x" else 1.8, color=COLORS[k], label=k)
    ax.axhline(dstats["QQQ B&H"]["cagr_pct"], color=COLORS["QQQ B&H"], ls="--", lw=1.3, label=f"QQQ B&H ({dstats['QQQ B&H']['cagr_pct']:.1f}%)")
    ax.set_xticks(bps_x); ax.set_xlabel("One-Way Trading Cost (bps per dollar traded)")
    ax.set_ylabel("2011–2026 Full CAGR (%)")
    ax.set_title("C. Friction Stress Ladder", fontweight="bold")
    ax.set_ylim(17.0, 21.4); ax.grid(True, alpha=0.22); ax.legend(loc="lower left", fontsize=7.6)

    fig.text(0.01, 0.01, "Cleaned Big-8 (2011-02-01 to 2026-12-24) | 10 bps base | Next-open execution | DTB3 cash yield | Zero margin on 1.0x versions", fontsize=8.1, color="#475569")
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    p3 = OUT / "big8_5050_calendar_and_risk_scorecard.png"
    fig.savefig(p3, dpi=160); shutil.copy2(p3, ARTIFACT_DIR / p3.name); plt.close(fig)

    def _strip(d): return {k: v for k, v in d.items() if not k.startswith("_")}
    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "detailed_stats": dstats,
        "paired_hac_5050_vs_weather": {"ann_diff_pct": round(pair_diff_ann, 2), "t_stat": round(pair_t, 2), "p_val": round(pair_p, 4)},
        "calendar_years": cy_pct.to_dict(orient="index"),
        "friction_ladder": fric,
        "delay_ladder": delay,
        "rolling_windows": rolling,
        "battery1_5y": _strip(b1_5y),
        "battery1_10y": _strip(b1_10y),
        "battery2_synthetic_10y": b2,
        "battery3_nightmare_a_chop": nm_a,
        "battery3_nightmare_b_crash": nm_b,
        "battery3_nightmare_c_jitter": nm_c,
        "injected_crash_beta": round(b8_beta, 3),
        "injected_crash_resid_vol_pct": round(sig_res * 100, 3),
    }
    (OUT / "big8_5050_montecarlo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL BATTERIES COMPLETE in {summary['runtime_sec']}s -> {OUT / 'big8_5050_montecarlo_summary.json'}")


if __name__ == "__main__":
    main()
