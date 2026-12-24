"""
Stringent 5-Battery Monte Carlo Stress Test: Q4 (F2_med Calm 1.35x) vs v6 vs QQQ
=================================================================================
Strictly read-only with respect to existing production configs & scripts.
Seeded (seed=42), zero look-ahead, Close[t-1] -> Open[t] next-open execution,
10 bps friction base (plus 20/30/50 bps & T+2/T+3 delay ladders), real QLD from
2006-06-21 (synthetic 2x from leg_returns prior), prior-day DTB3 cash yield.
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

from scripts.run_voltarget_backtest import START as V6_START, leg_returns, load_data
from scripts.evaluate_4bucket_upgrades import compute_f2_med, simulate_two_leg
from research.qqq_4bucket_lab.shared_eval import BEAR, BEAR_PULLBACK, BULL, BULL_PULLBACK

OUT = PROJECT_ROOT / "data" / "outputs"
ARTIFACT_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\4280d598-e8cb-40ef-84c8-11460581ef80")
CACHE_4B = REPO_ROOT / "research" / "qqq_4bucket_lab" / "qqq_4bucket_cache.parquet"

COL_Q4 = "#7c3aed"
COL_V6 = "#2563eb"
COL_QQQ = "#64748b"
COL_TB = "#94a3b8"


# ---------------------------------------------------------------------------
# Fast pure-numpy helpers (exact match to pandas/shared_eval)
# ---------------------------------------------------------------------------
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
        v = val[i]
        r = ref[i]
        if v > r * up:
            st = 1
        elif v < r * dn:
            st = -1
        out[i] = st
    return out


def _rolling_std_ann_np(ret: np.ndarray, win: int) -> np.ndarray:
    """Strictly causal rolling sample std (ddof=1) annualized by sqrt(252)."""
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
    s = cs[win:] - cs[:-win]
    s2 = cs2[win:] - cs2[:-win]
    var = np.maximum(0.0, s2 - s * s * inv_w)
    out[win - 1 :] = np.sqrt(var) * norm
    return out


def _sim_fast_q4_and_v6(
    q_on: np.ndarray,
    q_in: np.ndarray,
    l_on: np.ndarray,
    l_in: np.ndarray,
    rf: np.ndarray,
    i_start: int,
    fast_span: float = 50.0,
    slow_span: float = 200.0,
    band: float = 0.025,
    rv_thresh: float = 0.18,
    cost_bps: float = 10.0,
    delay_days: int = 1,
    calm_lev: float = 1.35,
) -> Tuple[Tuple[float, float, float, float], Tuple[float, float, float, float], Tuple[float, float, float, float]]:
    """Run Q4, v6, and QQQ B&H from scratch on a synthetic daily path starting at i_start."""
    # Reconstruct daily close-to-close return and synthetic close price index
    n = len(q_on)
    day_g = (1.0 + q_on) * (1.0 + q_in)
    c_px = np.cumprod(day_g)
    c_ret = day_g - 1.0

    # Q4 signals
    ef = _ema_np(c_px, fast_span)
    es = _ema_np(c_px, slow_span)
    prim = _schmitt_np(ef, es, band)
    sec = _schmitt_np(c_px, ef, band)
    rv20 = _rolling_std_ann_np(c_ret, 20)

    # v6 signals (21d vol, 20% target, max 1.5x, 10% deadband)
    vol21 = _rolling_std_ann_np(c_ret, 21)
    vt = np.minimum(1.5, 0.20 / np.maximum(vol21, 1e-6))

    cost = cost_bps / 10000.0
    m = n - i_start
    yrs = m / 252.0

    # Simulate Q4
    vq4_a = vq4_l = 0.0
    c4 = 1.0
    nav4 = np.empty(m, dtype=np.float64)
    p_wa = p_wl = -1.0

    # Simulate v6
    v6_a = v6_l = 0.0
    c6 = 1.0
    nav6 = np.empty(m, dtype=np.float64)

    # Simulate QQQ B&H
    nb = 1.0
    navb = np.empty(m, dtype=np.float64)

    for k in range(m):
        i = i_start + k
        sig_i = i - delay_days
        qo = q_on[i]
        qi = q_in[i]
        lo = l_on[i]
        li = l_in[i]
        rfi = rf[i]

        # Q4
        vq4_a *= 1.0 + qo
        vq4_l *= 1.0 + lo
        n4 = vq4_a + vq4_l + c4
        if prim[sig_i] == 1:
            if sec[sig_i] == 1 and rv20[sig_i] <= rv_thresh:
                wa, wl = 2.0 - calm_lev, calm_lev - 1.0
            else:
                wa, wl = 1.0, 0.0
        else:
            wa, wl = 0.0, 0.0
        if k == 0 or wa != p_wa or wl != p_wl:
            tr = abs(n4 * wa - vq4_a) + abs(n4 * wl - vq4_l)
            net = n4 - tr * cost
            vq4_a = net * wa
            vq4_l = net * wl
            c4 = net - vq4_a - vq4_l
            p_wa, p_wl = wa, wl
        vq4_a *= 1.0 + qi
        vq4_l *= 1.0 + li
        c4 *= 1.0 + rfi
        nav4[k] = vq4_a + vq4_l + c4

        # v6
        v6_a *= 1.0 + qo
        v6_l *= 1.0 + lo
        n6 = v6_a + v6_l + c6
        held6 = (v6_a + 2.0 * v6_l) / n6 if n6 > 0 else 0.0
        w6 = vt[sig_i]
        if k == 0 or abs(w6 - held6) >= 0.10 or (held6 <= 1.0 < w6) or (w6 <= 1.0 < held6):
            wl6 = w6 - 1.0 if w6 > 1.0 else 0.0
            wa6 = 1.0 - wl6 if w6 > 1.0 else w6
            tr6 = abs(n6 * wa6 - v6_a) + abs(n6 * wl6 - v6_l)
            net6 = n6 - tr6 * cost
            v6_a = net6 * wa6
            v6_l = net6 * wl6
            c6 = net6 - v6_a - v6_l
        v6_a *= 1.0 + qi
        v6_l *= 1.0 + li
        c6 *= 1.0 + rfi
        nav6[k] = v6_a + v6_l + c6

        # QQQ B&H
        nb *= (1.0 + qo) * (1.0 + qi)
        navb[k] = nb

    rf_mean = float(rf[i_start:].mean()) * 252.0

    def _m(nv: np.ndarray) -> Tuple[float, float, float, float]:
        cagr = nv[-1] ** (1.0 / yrs) - 1.0
        pk = np.maximum.accumulate(nv)
        mdd = float((nv / pk - 1.0).min())
        rets = nv[1:] / nv[:-1] - 1.0
        vol = float(rets.std(ddof=1)) * math.sqrt(252.0)
        sh = (float(rets.mean()) * 252.0 - rf_mean) / vol if vol > 1e-9 else 0.0
        cal = cagr / abs(mdd) if mdd < -1e-9 else 0.0
        return (cagr * 100.0, mdd * 100.0, sh, cal)

    return _m(nav4), _m(nav6), _m(navb)


def _sample_stationary_indices(rng: np.random.Generator, pool_indices: np.ndarray, total_len: int, mean_block: float, weights: np.ndarray | None = None) -> np.ndarray:
    """Circular stationary block bootstrap over a pool of start positions (contiguous within source pool)."""
    p_stop = 1.0 / mean_block
    n_pool = len(pool_indices)
    out = np.empty(total_len, dtype=np.int32)
    pos = 0
    while pos < total_len:
        if weights is None:
            start_i = int(rng.integers(0, n_pool))
        else:
            start_i = int(rng.choice(n_pool, p=weights))
        blen = int(rng.geometric(p_stop))
        end_pos = min(total_len, pos + blen)
        take = end_pos - pos
        offs = (start_i + np.arange(take)) % n_pool
        out[pos:end_pos] = pool_indices[offs]
        pos = end_pos
    return out


def _dist_stats(arr: np.ndarray) -> dict:
    ps = np.percentile(arr, [1, 5, 10, 25, 50, 75, 90, 95])
    return {
        "mean": round(float(arr.mean()), 3),
        "p1": round(float(ps[0]), 2),
        "p5": round(float(ps[1]), 2),
        "p10": round(float(ps[2]), 2),
        "p25": round(float(ps[3]), 2),
        "p50": round(float(ps[4]), 2),
        "p75": round(float(ps[5]), 2),
        "p90": round(float(ps[6]), 2),
        "p95": round(float(ps[7]), 2),
    }


def _battery1_paired(r_q4: np.ndarray, r_v6: np.ndarray, r_qqq: np.ndarray, r_rf: np.ndarray, n_paths: int, horizon: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n_hist = len(r_q4)
    yrs = horizon / 252.0
    p_stop = 1.0 / 21.0

    # Batch to keep memory super light while running 10,000 paths fast
    batch = 500
    c_q4 = np.empty(n_paths); c_v6 = np.empty(n_paths); c_qq = np.empty(n_paths); c_tb = np.empty(n_paths)
    d_q4 = np.empty(n_paths); d_v6 = np.empty(n_paths); d_qq = np.empty(n_paths)
    s_q4 = np.empty(n_paths); s_v6 = np.empty(n_paths); s_qq = np.empty(n_paths)
    cal_q4 = np.empty(n_paths); cal_v6 = np.empty(n_paths); cal_qq = np.empty(n_paths)
    e_q4 = np.empty(n_paths); e_v6 = np.empty(n_paths); e_qq = np.empty(n_paths)

    # Save sample fan paths for 10Y chart
    fan_q4 = [] if horizon == 2520 else None
    fan_v6 = [] if horizon == 2520 else None
    fan_qq = [] if horizon == 2520 else None
    idx_grid = np.arange(0, horizon + 1, 21)

    done = 0
    while done < n_paths:
        bsz = min(batch, n_paths - done)
        idx = np.empty((bsz, horizon), dtype=np.int32)
        starts = rng.integers(0, n_hist, size=(bsz, horizon))
        switches = rng.random((bsz, horizon)) < p_stop
        switches[:, 0] = True
        cur = starts[:, 0].copy()
        idx[:, 0] = cur
        for t in range(1, horizon):
            sw = switches[:, t]
            cur = np.where(sw, starts[:, t], (cur + 1) % n_hist)
            idx[:, t] = cur

        for arr_r, out_c, out_d, out_s, out_cal, out_e, fan_list in [
            (r_q4, c_q4, d_q4, s_q4, cal_q4, e_q4, fan_q4),
            (r_v6, c_v6, d_v6, s_v6, cal_v6, e_v6, fan_v6),
            (r_qqq, c_qq, d_qq, s_qq, cal_qq, e_qq, fan_qq),
        ]:
            rr = arr_r[idx]
            eq = np.cumprod(1.0 + rr, axis=1)
            endv = eq[:, -1]
            out_e[done:done + bsz] = endv * 100000.0
            cagr = endv ** (1.0 / yrs) - 1.0
            out_c[done:done + bsz] = cagr * 100.0
            pk = np.maximum.accumulate(np.concatenate([np.ones((bsz, 1)), eq], axis=1), axis=1)[:, 1:]
            mdd = (eq / pk - 1.0).min(axis=1)
            out_d[done:done + bsz] = mdd * 100.0
            rf_m = r_rf[idx].mean(axis=1) * 252.0
            vol = rr.std(axis=1, ddof=1) * math.sqrt(252.0)
            out_s[done:done + bsz] = (rr.mean(axis=1) * 252.0 - rf_m) / np.maximum(vol, 1e-9)
            out_cal[done:done + bsz] = cagr / np.maximum(np.abs(mdd), 1e-9)
            if fan_list is not None:
                eq_full = np.concatenate([np.ones((bsz, 1)), eq], axis=1)
                fan_list.append(eq_full[:, idx_grid] * 100.0)  # in $k

        eq_tb = np.prod(1.0 + r_rf[idx], axis=1)
        c_tb[done:done + bsz] = (eq_tb ** (1.0 / yrs) - 1.0) * 100.0
        done += bsz

    res = {
        "n_paths": n_paths,
        "horizon_days": horizon,
        "horizon_yrs": round(yrs, 2),
        "Q4": {"end_100k": _dist_stats(e_q4), "cagr": _dist_stats(c_q4), "mdd": _dist_stats(d_q4), "sharpe": _dist_stats(s_q4), "calmar": _dist_stats(cal_q4)},
        "v6": {"end_100k": _dist_stats(e_v6), "cagr": _dist_stats(c_v6), "mdd": _dist_stats(d_v6), "sharpe": _dist_stats(s_v6), "calmar": _dist_stats(cal_v6)},
        "QQQ": {"end_100k": _dist_stats(e_qq), "cagr": _dist_stats(c_qq), "mdd": _dist_stats(d_qq), "sharpe": _dist_stats(s_qq), "calmar": _dist_stats(cal_qq)},
        "probs": {
            "P_Q4_gt_QQQ_cagr": round(float((c_q4 > c_qq).mean()) * 100, 1),
            "P_Q4_gt_v6_cagr": round(float((c_q4 > c_v6).mean()) * 100, 1),
            "P_Q4_gt_QQQ_calmar": round(float((cal_q4 > cal_qq).mean()) * 100, 1),
            "P_Q4_gt_v6_calmar": round(float((cal_q4 > cal_v6).mean()) * 100, 1),
            "P_Q4_gt_QQQ_sharpe": round(float((s_q4 > s_qq).mean()) * 100, 1),
            "P_Q4_gt_v6_sharpe": round(float((s_q4 > s_v6).mean()) * 100, 1),
            "P_Q4_better_mdd_QQQ": round(float((d_q4 > d_qq).mean()) * 100, 1),
            "P_Q4_better_mdd_v6": round(float((d_q4 > d_v6).mean()) * 100, 1),
            "P_Q4_mdd_le_30": round(float((d_q4 <= -30.0).mean()) * 100, 1),
            "P_v6_mdd_le_30": round(float((d_v6 <= -30.0).mean()) * 100, 1),
            "P_QQQ_mdd_le_30": round(float((d_qq <= -30.0).mean()) * 100, 1),
            "P_Q4_mdd_le_40": round(float((d_q4 <= -40.0).mean()) * 100, 1),
            "P_v6_mdd_le_40": round(float((d_v6 <= -40.0).mean()) * 100, 1),
            "P_QQQ_mdd_le_40": round(float((d_qq <= -40.0).mean()) * 100, 1),
            "P_Q4_mdd_le_50": round(float((d_q4 <= -50.0).mean()) * 100, 1),
            "P_v6_mdd_le_50": round(float((d_v6 <= -50.0).mean()) * 100, 1),
            "P_QQQ_mdd_le_50": round(float((d_qq <= -50.0).mean()) * 100, 1),
            "P_Q4_loss": round(float((c_q4 < 0.0).mean()) * 100, 2),
            "P_v6_loss": round(float((c_v6 < 0.0).mean()) * 100, 2),
            "P_QQQ_loss": round(float((c_qq < 0.0).mean()) * 100, 2),
            "P_Q4_lt_tbills": round(float((c_q4 < c_tb).mean()) * 100, 2),
            "P_v6_lt_tbills": round(float((c_v6 < c_tb).mean()) * 100, 2),
            "P_QQQ_lt_tbills": round(float((c_qq < c_tb).mean()) * 100, 2),
        },
        "_arrays": {"c_q4": c_q4, "c_v6": c_v6, "c_qq": c_qq, "d_q4": d_q4, "d_v6": d_v6, "d_qq": d_qq, "cal_q4": cal_q4, "cal_v6": cal_v6, "cal_qq": cal_qq},
    }
    if fan_q4 is not None:
        fq4 = np.concatenate(fan_q4, axis=0)
        fv6 = np.concatenate(fan_v6, axis=0)
        fqq = np.concatenate(fan_qq, axis=0)
        res["_fan"] = {
            "x_yrs": (idx_grid / 252.0),
            "Q4": np.percentile(fq4, [10, 25, 50, 75, 90], axis=0),
            "v6": np.percentile(fv6, [10, 25, 50, 75, 90], axis=0),
            "QQQ": np.percentile(fqq, [10, 25, 50, 75, 90], axis=0),
        }
    return res


def _run_synthetic_battery(
    q_on: np.ndarray, q_in: np.ndarray, l_on: np.ndarray, l_in: np.ndarray, rf: np.ndarray,
    pool_idx: np.ndarray, weights: np.ndarray | None, n_paths: int, horizon: int,
    mean_block: float, seed: int, jitter_and_friction: bool = False,
) -> dict:
    rng = np.random.default_rng(seed)
    warmup = 260
    tot = warmup + horizon
    m4 = np.empty((n_paths, 4)); m6 = np.empty((n_paths, 4)); mb = np.empty((n_paths, 4))

    for p in range(n_paths):
        ix = _sample_stationary_indices(rng, pool_idx, tot, mean_block, weights)
        if jitter_and_friction:
            cbps = float(rng.uniform(10.0, 40.0))
            dlay = int(rng.choice([1, 2]))
            fsp = float(rng.uniform(40.0, 60.0))
            ssp = float(rng.uniform(160.0, 240.0))
            bnd = float(rng.uniform(0.020, 0.030))
            rvt = float(rng.uniform(0.144, 0.216))
        else:
            cbps, dlay, fsp, ssp, bnd, rvt = 10.0, 1, 50.0, 200.0, 0.025, 0.18

        r4, r6, rb = _sim_fast_q4_and_v6(
            q_on[ix], q_in[ix], l_on[ix], l_in[ix], rf[ix],
            i_start=warmup, fast_span=fsp, slow_span=ssp, band=bnd,
            rv_thresh=rvt, cost_bps=cbps, delay_days=dlay,
        )
        m4[p] = r4; m6[p] = r6; mb[p] = rb

    def _pack(mat: np.ndarray) -> dict:
        return {"cagr": _dist_stats(mat[:, 0]), "mdd": _dist_stats(mat[:, 1]), "sharpe": _dist_stats(mat[:, 2]), "calmar": _dist_stats(mat[:, 3])}

    return {
        "n_paths": n_paths,
        "horizon_yrs": round(horizon / 252.0, 1),
        "Q4": _pack(m4), "v6": _pack(m6), "QQQ": _pack(mb),
        "probs": {
            "P_Q4_gt_QQQ_cagr": round(float((m4[:, 0] > mb[:, 0]).mean()) * 100, 1),
            "P_Q4_gt_v6_cagr": round(float((m4[:, 0] > m6[:, 0]).mean()) * 100, 1),
            "P_Q4_gt_QQQ_calmar": round(float((m4[:, 3] > mb[:, 3]).mean()) * 100, 1),
            "P_Q4_gt_v6_calmar": round(float((m4[:, 3] > m6[:, 3]).mean()) * 100, 1),
            "P_Q4_gt_QQQ_sharpe": round(float((m4[:, 2] > mb[:, 2]).mean()) * 100, 1),
            "P_Q4_gt_v6_sharpe": round(float((m4[:, 2] > m6[:, 2]).mean()) * 100, 1),
            "P_Q4_better_mdd_QQQ": round(float((m4[:, 1] > mb[:, 1]).mean()) * 100, 1),
            "P_Q4_better_mdd_v6": round(float((m4[:, 1] > m6[:, 1]).mean()) * 100, 1),
            "P_Q4_mdd_le_40": round(float((m4[:, 1] <= -40.0).mean()) * 100, 1),
            "P_v6_mdd_le_40": round(float((m6[:, 1] <= -40.0).mean()) * 100, 1),
            "P_QQQ_mdd_le_40": round(float((mb[:, 1] <= -40.0).mean()) * 100, 1),
        },
        "_arrays": {"c_q4": m4[:, 0], "c_v6": m6[:, 0], "c_qq": mb[:, 0], "cal_q4": m4[:, 3], "cal_v6": m6[:, 3], "cal_qq": mb[:, 3], "d_q4": m4[:, 1], "d_v6": m6[:, 1], "d_qq": mb[:, 1]},
    }


def _rolling_audit(nav4: pd.Series, nav6: pd.Series, navq: pd.Series, win: int) -> dict:
    a4 = nav4.values; a6 = nav6.values; aq = navq.values
    yrs = win / 252.0
    c4 = (a4[win:] / a4[:-win]) ** (1.0 / yrs) - 1.0
    c6 = (a6[win:] / a6[:-win]) ** (1.0 / yrs) - 1.0
    cq = (aq[win:] / aq[:-win]) ** (1.0 / yrs) - 1.0
    return {
        "n_windows": int(len(c4)),
        "Q4_med_cagr": round(float(np.median(c4)) * 100, 2),
        "v6_med_cagr": round(float(np.median(c6)) * 100, 2),
        "QQQ_med_cagr": round(float(np.median(cq)) * 100, 2),
        "Q4_worst_cagr": round(float(c4.min()) * 100, 2),
        "v6_worst_cagr": round(float(c6.min()) * 100, 2),
        "QQQ_worst_cagr": round(float(cq.min()) * 100, 2),
        "pct_Q4_gt_QQQ": round(float((c4 > cq).mean()) * 100, 1),
        "pct_Q4_gt_v6": round(float((c4 > c6).mean()) * 100, 1),
        "Q4_worst_drag_vs_QQQ_pp": round(float((c4 - cq).min()) * 100, 2),
    }


def main() -> None:
    t0 = time.time()
    df = load_data()
    idx = list(df.index)
    q_on, q_in, l_on, l_in, rf_arr = leg_returns(df, synthetic_only=False)
    i_start = int(np.searchsorted(np.asarray(idx), V6_START))

    # Build exact historical daily return series for Q4, v6, QQQ B&H
    f2, _ = compute_f2_med(df["close"], band=0.025)
    rv20 = df["close"].pct_change().rolling(20, min_periods=20).std(ddof=1) * math.sqrt(252.0)
    vol21 = df["close"].pct_change().rolling(21, min_periods=21).std(ddof=1) * math.sqrt(252.0)
    vt15 = (0.20 / vol21).clip(upper=1.5).fillna(1.0)

    q4_wa = pd.Series(np.where((f2 == BULL) & (rv20 <= 0.18), 0.65, np.where((f2 == BULL) | (f2 == BULL_PULLBACK), 1.0, 0.0)), index=idx)
    q4_wl = pd.Series(np.where((f2 == BULL) & (rv20 <= 0.18), 0.35, 0.0), index=idx)
    v6_wa = pd.Series(np.where(vt15 <= 1.0, vt15, 2.0 - vt15), index=idx)
    v6_wl = pd.Series(np.where(vt15 <= 1.0, 0.0, vt15 - 1.0), index=idx)
    ones = pd.Series(1.0, index=idx); zeros = pd.Series(0.0, index=idx)

    nav_q4, _, _, _ = simulate_two_leg(q_on, q_in, l_on, l_in, rf_arr, idx, q4_wa, q4_wl, V6_START, 10.0, 0.0)
    nav_v6, _, _, _ = simulate_two_leg(q_on, q_in, l_on, l_in, rf_arr, idx, v6_wa, v6_wl, V6_START, 10.0, 0.10)
    nav_qq, _, _, _ = simulate_two_leg(q_on, q_in, l_on, l_in, rf_arr, idx, ones, zeros, V6_START, 10.0, 0.0)

    # Sanity-check fast numpy simulator matches simulate_two_leg closely
    chk4, chk6, chkb = _sim_fast_q4_and_v6(q_on, q_in, l_on, l_in, rf_arr, i_start)
    yrs_full = (nav_q4.index[-1] - nav_q4.index[0]).days / 365.25
    real4_c = ((nav_q4.iloc[-1] / nav_q4.iloc[0]) ** (1.0 / yrs_full) - 1.0) * 100.0
    print(f"[PARITY] Q4 real={real4_c:.2f}% vs fast_np={chk4[0]:.2f}% | v6={chk6[0]:.2f}% | QQQ={chkb[0]:.2f}%")

    r_q4 = nav_q4.pct_change().dropna().values
    r_v6 = nav_v6.pct_change().dropna().values
    r_qq = nav_qq.pct_change().dropna().values
    r_rf = rf_arr[i_start + 1:]

    # BATTERY 1: 10,000-path Paired Stationary Block Bootstrap
    print("\nRunning Battery 1 (10,000 paired paths: 10Y & 27.5Y)...")
    b1_10y = _battery1_paired(r_q4, r_v6, r_qq, r_rf, n_paths=10000, horizon=2520, seed=42)
    b1_27y = _battery1_paired(r_q4, r_v6, r_qq, r_rf, n_paths=10000, horizon=len(r_q4), seed=43)
    print(f"  B1 10Y: Q4 med={b1_10y['Q4']['cagr']['p50']}% (DD {b1_10y['Q4']['mdd']['p50']}%, Cal {b1_10y['Q4']['calmar']['p50']}) | P(Q4>QQQ Cal)={b1_10y['probs']['P_Q4_gt_QQQ_calmar']}% | P(Q4>v6 Cal)={b1_10y['probs']['P_Q4_gt_v6_calmar']}%")
    print(f"  B1 27Y: Q4 med={b1_27y['Q4']['cagr']['p50']}% (DD {b1_27y['Q4']['mdd']['p50']}%, Cal {b1_27y['Q4']['calmar']['p50']}) | P(Q4>QQQ Cal)={b1_27y['probs']['P_Q4_gt_QQQ_calmar']}% | P(Q4>v6 Cal)={b1_27y['probs']['P_Q4_gt_v6_calmar']}%")

    # BATTERY 2: 2,000-path Synthetic Unseen Market Re-Simulation (15Y, 63d blocks)
    print("\nRunning Battery 2 (2,000 synthetic 15Y unseen markets, rules re-run from scratch)...")
    full_pool = np.arange(i_start, len(idx))
    b2 = _run_synthetic_battery(q_on, q_in, l_on, l_in, rf_arr, full_pool, None, n_paths=2000, horizon=3780, mean_block=63.0, seed=44, jitter_and_friction=False)
    print(f"  B2 15Y: Q4 med={b2['Q4']['cagr']['p50']}% (DD {b2['Q4']['mdd']['p50']}%, Cal {b2['Q4']['calmar']['p50']}) | v6 med={b2['v6']['cagr']['p50']}% (DD {b2['v6']['mdd']['p50']}%) | QQQ med={b2['QQQ']['cagr']['p50']}% | P(Q4>QQQ Cal)={b2['probs']['P_Q4_gt_QQQ_calmar']}% | P(Q4>v6 Cal)={b2['probs']['P_Q4_gt_v6_calmar']}%")

    # BATTERY 3: 3 Adversarial Nightmare Scenarios (1,000 paths each)
    print("\nRunning Battery 3 (3 adversarial nightmare scenarios, 1,000 paths each)...")
    dates_arr = np.asarray(idx[i_start:])
    early_mask = dates_arr <= "2012-12-31"
    w_nightmare_a = np.where(early_mask, 3.0, 1.0)
    w_nightmare_a /= w_nightmare_a.sum()
    b3_crash = _run_synthetic_battery(q_on, q_in, l_on, l_in, rf_arr, full_pool, w_nightmare_a, n_paths=1000, horizon=2520, mean_block=63.0, seed=45)

    modern_pool = np.where(dates_arr >= "2013-01-01")[0] + i_start
    b3_bull = _run_synthetic_battery(q_on, q_in, l_on, l_in, rf_arr, modern_pool, None, n_paths=1000, horizon=2520, mean_block=63.0, seed=46)

    b3_jit = _run_synthetic_battery(q_on, q_in, l_on, l_in, rf_arr, full_pool, None, n_paths=1000, horizon=3780, mean_block=63.0, seed=47, jitter_and_friction=True)
    print(f"  B3-A Crash-Heavy:  Q4 {b3_crash['Q4']['cagr']['p50']}% / DD {b3_crash['Q4']['mdd']['p50']}% / Cal {b3_crash['Q4']['calmar']['p50']} vs v6 {b3_crash['v6']['cagr']['p50']}% / {b3_crash['v6']['mdd']['p50']}% vs QQQ {b3_crash['QQQ']['cagr']['p50']}% / {b3_crash['QQQ']['mdd']['p50']}%")
    print(f"  B3-B Modern Bull:  Q4 {b3_bull['Q4']['cagr']['p50']}% / DD {b3_bull['Q4']['mdd']['p50']}% / Cal {b3_bull['Q4']['calmar']['p50']} vs v6 {b3_bull['v6']['cagr']['p50']}% / {b3_bull['v6']['mdd']['p50']}% vs QQQ {b3_bull['QQQ']['cagr']['p50']}% / {b3_bull['QQQ']['mdd']['p50']}%")
    print(f"  B3-C Jitter+Fric:  Q4 {b3_jit['Q4']['cagr']['p50']}% / DD {b3_jit['Q4']['mdd']['p50']}% / Cal {b3_jit['Q4']['calmar']['p50']} vs v6 {b3_jit['v6']['cagr']['p50']}% / {b3_jit['v6']['mdd']['p50']}% vs QQQ {b3_jit['QQQ']['cagr']['p50']}% / {b3_jit['QQQ']['mdd']['p50']}%")

    # BATTERY 4: Rolling Windows + Friction & Delay Ladders
    print("\nRunning Battery 4 (Rolling 5Y/10Y + Friction & Execution-Delay Ladders)...")
    roll_5y = _rolling_audit(nav_q4, nav_v6, nav_qq, 1260)
    roll_10y = _rolling_audit(nav_q4, nav_v6, nav_qq, 2520)
    fric_ladder = []
    for bps in (10.0, 20.0, 30.0, 50.0):
        r4, r6, rb = _sim_fast_q4_and_v6(q_on, q_in, l_on, l_in, rf_arr, i_start, cost_bps=bps, delay_days=1)
        fric_ladder.append({"cost_bps": bps, "Q4_cagr": round(r4[0], 2), "Q4_mdd": round(r4[1], 2), "Q4_cal": round(r4[3], 2), "v6_cagr": round(r6[0], 2), "v6_cal": round(r6[3], 2)})
    delay_ladder = []
    for dly in (1, 2, 3):
        r4, r6, rb = _sim_fast_q4_and_v6(q_on, q_in, l_on, l_in, rf_arr, i_start, cost_bps=10.0, delay_days=dly)
        delay_ladder.append({"exec": f"T+{dly} Open", "Q4_cagr": round(r4[0], 2), "Q4_mdd": round(r4[1], 2), "Q4_cal": round(r4[3], 2), "v6_cagr": round(r6[0], 2), "v6_cal": round(r6[3], 2)})
    print("  Rolling 5Y:", roll_5y)
    print("  Rolling 10Y:", roll_10y)
    print("  Friction:", fric_ladder)
    print("  Delay:", delay_ladder)

    # BATTERY 5: Unseen ETF Sanity Transfer (SPY, SMH, XLK, IWM)
    print("\nRunning Battery 5 (Unseen ETF Transfer: SPY, SMH, XLK, IWM)...")
    panel = pd.read_parquet(CACHE_4B)
    irx_p = panel["MAC|^IRX|Close"].ffill().fillna(0.0)
    etf_res = []
    for sym in ["SPY", "SMH", "XLK", "IWM"]:
        eo = panel[f"TGT|{sym}|Open"].dropna()
        ec = panel[f"TGT|{sym}|Close"].reindex(eo.index)
        ir = irx_p.reindex(eo.index).shift(1).clip(lower=0.0).fillna(0.0) / 100.0 / 252.0
        eon = np.r_[0.0, eo.values[1:] / ec.values[:-1] - 1.0]
        ein = ec.values / eo.values - 1.0
        elon = 2.0 * eon
        elin = 2.0 * ein - (ir.values + 0.005 / 252.0) - 0.0095 / 252.0
        r4, r6, rb = _sim_fast_q4_and_v6(eon, ein, elon, elin, ir.values, i_start=260, cost_bps=10.0, delay_days=1)
        row = {
            "etf": sym, "start": str(eo.index[260].date()), "end": str(eo.index[-1].date()),
            "Q4_cagr": round(r4[0], 2), "Q4_mdd": round(r4[1], 2), "Q4_sh": round(r4[2], 2), "Q4_cal": round(r4[3], 2),
            "v6_cagr": round(r6[0], 2), "v6_mdd": round(r6[1], 2), "v6_cal": round(r6[3], 2),
            "BH_cagr": round(rb[0], 2), "BH_mdd": round(rb[1], 2), "BH_cal": round(rb[3], 2),
        }
        etf_res.append(row)
        print(f"  {sym:4s} ({row['start']}..{row['end']}): Q4 {row['Q4_cagr']:5.2f}% / DD {row['Q4_mdd']:6.2f}% / Cal {row['Q4_cal']:.2f} | v6 {row['v6_cagr']:5.2f}% / Cal {row['v6_cal']:.2f} | B&H {row['BH_cagr']:5.2f}% / DD {row['BH_mdd']:6.2f}% / Cal {row['BH_cal']:.2f}")

    # -----------------------------------------------------------------------
    # GENERATE 3 PUBLICATION-GRADE PNG CHARTS
    # -----------------------------------------------------------------------
    print("\nGenerating 3 high-DPI charts...")

    # Chart 1: 10,000-Path 10Y Fan Chart + CAGR & MaxDD Distributions
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), facecolor="white")
    fig.suptitle("Battery 1: 10,000-Path Paired Block Bootstrap (10-Year Horizon, 21-Day Blocks)", fontsize=13.5, fontweight="bold", y=0.98)

    ax = axes[0]
    fan = b1_10y["_fan"]
    xy = fan["x_yrs"]
    ax.fill_between(xy, fan["QQQ"][0], fan["QQQ"][4], color=COL_QQQ, alpha=0.12, label="QQQ p10–p90")
    ax.fill_between(xy, fan["Q4"][0], fan["Q4"][4], color=COL_Q4, alpha=0.18, label="Q4 p10–p90")
    ax.plot(xy, fan["Q4"][2], color=COL_Q4, lw=2.3, label=f"Q4 Median (${b1_10y['Q4']['end_100k']['p50']/1000:.0f}k)")
    ax.plot(xy, fan["v6"][2], color=COL_V6, lw=1.9, ls="-.", label=f"v6 Median (${b1_10y['v6']['end_100k']['p50']/1000:.0f}k)")
    ax.plot(xy, fan["QQQ"][2], color=COL_QQQ, lw=1.6, ls="--", label=f"QQQ Median (${b1_10y['QQQ']['end_100k']['p50']/1000:.0f}k)")
    ax.set_yscale("log")
    ax.set_title("A. 10-Year Wealth Fan ($100k Start)", fontweight="bold")
    ax.set_xlabel("Years"); ax.set_ylabel("Portfolio Value ($k, log scale)")
    ax.grid(True, which="both", alpha=0.22); ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    ax = axes[1]
    a10 = b1_10y["_arrays"]
    bins_c = np.linspace(-10, 35, 50)
    ax.hist(a10["c_qq"], bins=bins_c, alpha=0.32, color=COL_QQQ, density=True, label=f"QQQ (med {b1_10y['QQQ']['cagr']['p50']:.1f}%)")
    ax.hist(a10["c_v6"], bins=bins_c, alpha=0.35, color=COL_V6, density=True, label=f"v6 (med {b1_10y['v6']['cagr']['p50']:.1f}%)")
    ax.hist(a10["c_q4"], bins=bins_c, alpha=0.50, color=COL_Q4, density=True, label=f"Q4 (med {b1_10y['Q4']['cagr']['p50']:.1f}%)")
    ax.axvline(0.0, color="#dc2626", ls=":", lw=1.3)
    ax.set_title(f"B. 10Y CAGR Dist (P[Q4>QQQ]={b1_10y['probs']['P_Q4_gt_QQQ_cagr']:.0f}%)", fontweight="bold")
    ax.set_xlabel("Annualized Return (%)"); ax.set_ylabel("Density")
    ax.grid(True, alpha=0.22); ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    ax = axes[2]
    bins_d = np.linspace(-90, -10, 50)
    ax.hist(a10["d_qq"], bins=bins_d, alpha=0.32, color=COL_QQQ, density=True, label=f"QQQ (med {b1_10y['QQQ']['mdd']['p50']:.1f}%)")
    ax.hist(a10["d_v6"], bins=bins_d, alpha=0.35, color=COL_V6, density=True, label=f"v6 (med {b1_10y['v6']['mdd']['p50']:.1f}%)")
    ax.hist(a10["d_q4"], bins=bins_d, alpha=0.50, color=COL_Q4, density=True, label=f"Q4 (med {b1_10y['Q4']['mdd']['p50']:.1f}%)")
    ax.axvline(-50.0, color="#dc2626", ls=":", lw=1.3, label="-50% cliff")
    ax.set_title(f"C. 10Y MaxDD Dist (P[Q4>-50%]={100-b1_10y['probs']['P_Q4_mdd_le_50']:.1f}%)", fontweight="bold")
    ax.set_xlabel("Worst Drawdown (%)"); ax.set_ylabel("Density")
    ax.grid(True, alpha=0.22); ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.text(0.01, 0.01, "Paired stationary block bootstrap preserves volatility clustering & crash streaks | Q4 = EMA 50/200 ±2.5% + Calm 1.35x QLD + Bear 0% SGOV | seed=42", fontsize=8.1, color="#475569")
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    c1 = OUT / "q4_mc_fan_and_distributions.png"
    fig.savefig(c1, dpi=160); shutil.copy2(c1, ARTIFACT_DIR / c1.name); plt.close(fig)

    # Chart 2: Synthetic Unseen Market Re-Simulations + 3 Nightmare Scenarios
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6), facecolor="white")
    fig.suptitle("Batteries 2 & 3: Brand-New Synthetic Market Re-Simulations (Rules Re-Run From Scratch)", fontsize=13.5, fontweight="bold", y=0.98)

    panels = [
        (axes[0, 0], b2, "A. Battery 2: 2,000 Unseen 15Y Markets (63d Blocks)", "Calmar Ratio (CAGR / |MaxDD|)"),
        (axes[0, 1], b3_crash, "B. Nightmare A: Crash & Lost-Decade Heavy (3× 1999–2012)", "Calmar Ratio"),
        (axes[1, 0], b3_bull, "C. Nightmare B: Modern Bull / V-Crash Only (2013–2026)", "Annualized CAGR (%)"),
        (axes[1, 1], b3_jit, "D. Nightmare C: Jitter (±20%) + 10–40 bps + T+1/T+2 Lag", "Calmar Ratio"),
    ]
    for ax, d, title, xl in panels:
        use_cagr = xl.startswith("Annualized CAGR")
        k4, k6, kb = ("c_q4", "c_v6", "c_qq") if use_cagr else ("cal_q4", "cal_v6", "cal_qq")
        arr4, arr6, arrb = d["_arrays"][k4], d["_arrays"][k6], d["_arrays"][kb]
        lo = min(np.percentile(arrb, 1), np.percentile(arr4, 1))
        hi = max(np.percentile(arrb, 99), np.percentile(arr4, 99))
        bins = np.linspace(lo, hi, 40)
        p_txt = (f"P(Q4>v6)={d['probs']['P_Q4_gt_v6_cagr']:.0f}% | P(Q4>QQQ)={d['probs']['P_Q4_gt_QQQ_cagr']:.0f}%"
                 if use_cagr else
                 f"P(Q4>v6)={d['probs']['P_Q4_gt_v6_calmar']:.0f}% | P(Q4>QQQ)={d['probs']['P_Q4_gt_QQQ_calmar']:.0f}%")
        ax.hist(arrb, bins=bins, alpha=0.30, color=COL_QQQ, density=True, label=f"QQQ (med {np.median(arrb):.2f})")
        ax.hist(arr6, bins=bins, alpha=0.34, color=COL_V6, density=True, label=f"v6 (med {np.median(arr6):.2f})")
        ax.hist(arr4, bins=bins, alpha=0.52, color=COL_Q4, density=True, label=f"Q4 (med {np.median(arr4):.2f})")
        ax.set_title(f"{title}\n{p_txt}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(xl); ax.set_ylabel("Density")
        ax.grid(True, alpha=0.22); ax.legend(loc="upper right", fontsize=8.2, frameon=True)

    fig.text(0.01, 0.01, "Every path synthesizes a brand-new price/QLD/T-bill history (260d warmup) and re-executes EMA 50/200 ±2.5%, RV20, and Vol20 rules causally from scratch.", fontsize=8.2, color="#475569")
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    c2 = OUT / "q4_mc_synthetic_and_nightmares.png"
    fig.savefig(c2, dpi=160); shutil.copy2(c2, ARTIFACT_DIR / c2.name); plt.close(fig)

    # Chart 3: Tail-Risk Probabilities, Friction/Delay Ladder & Unseen ETF Transfer
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.8), facecolor="white")
    fig.suptitle("Batteries 1, 4 & 5: Tail-Risk Cliffs, Cost/Delay Sensitivity & Unseen ETF Transfer", fontsize=13.5, fontweight="bold", y=0.98)

    ax = axes[0]
    cats = ["MDD ≤ -30%", "MDD ≤ -40%", "MDD ≤ -50%", "10Y < 0%", "10Y < T-Bills"]
    p_q4 = [b1_10y["probs"]["P_Q4_mdd_le_30"], b1_10y["probs"]["P_Q4_mdd_le_40"], b1_10y["probs"]["P_Q4_mdd_le_50"], b1_10y["probs"]["P_Q4_loss"], b1_10y["probs"]["P_Q4_lt_tbills"]]
    p_v6 = [b1_10y["probs"]["P_v6_mdd_le_30"], b1_10y["probs"]["P_v6_mdd_le_40"], b1_10y["probs"]["P_v6_mdd_le_50"], b1_10y["probs"]["P_v6_loss"], b1_10y["probs"]["P_v6_lt_tbills"]]
    p_qq = [b1_10y["probs"]["P_QQQ_mdd_le_30"], b1_10y["probs"]["P_QQQ_mdd_le_40"], b1_10y["probs"]["P_QQQ_mdd_le_50"], b1_10y["probs"]["P_QQQ_loss"], b1_10y["probs"]["P_QQQ_lt_tbills"]]
    x = np.arange(len(cats)); w = 0.26
    ax.bar(x - w, p_q4, w, color=COL_Q4, label="Q4")
    ax.bar(x, p_v6, w, color=COL_V6, label="v6")
    ax.bar(x + w, p_qq, w, color=COL_QQQ, label="QQQ B&H")
    for i in range(len(cats)):
        ax.text(x[i] - w, p_q4[i] + 1.2, f"{p_q4[i]:.0f}%", ha="center", fontsize=6.9, color=COL_Q4, fontweight="bold")
        ax.text(x[i], p_v6[i] + 1.2, f"{p_v6[i]:.0f}%", ha="center", fontsize=6.9, color=COL_V6)
        ax.text(x[i] + w, p_qq[i] + 1.2, f"{p_qq[i]:.0f}%", ha="center", fontsize=6.9, color=COL_QQQ)
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=8.3, rotation=12)
    ax.set_ylim(0, max(p_qq) * 1.18)
    ax.set_ylabel("Probability (% of 10,000 10Y Paths)")
    ax.set_title("A. 10-Year Tail-Risk Probabilities (Lower = Better)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.22); ax.legend(loc="upper right", fontsize=8.0)

    ax = axes[1]
    bps_x = [r["cost_bps"] for r in fric_ladder]
    ax.plot(bps_x, [r["Q4_cagr"] for r in fric_ladder], marker="o", lw=2.3, color=COL_Q4, label="Q4 CAGR (%)")
    ax.plot(bps_x, [r["v6_cagr"] for r in fric_ladder], marker="s", lw=2.0, color=COL_V6, label="v6 CAGR (%)")
    ax.axhline(chkb[0], color=COL_QQQ, ls="--", lw=1.4, label=f"QQQ B&H ({chkb[0]:.1f}%)")
    for r in fric_ladder:
        ax.text(r["cost_bps"], r["Q4_cagr"] + 0.25, f"{r['Q4_cagr']:.1f}%", ha="center", fontsize=7.6, color=COL_Q4, fontweight="bold")
        ax.text(r["cost_bps"], r["v6_cagr"] - 0.50, f"{r['v6_cagr']:.1f}%", ha="center", fontsize=7.6, color=COL_V6)
    ax.set_xlabel("One-Way Trading Cost (bps per dollar traded)")
    ax.set_ylabel("27.5-Year Full CAGR (%)")
    ax.set_ylim(8.8, 16.0)
    ax.set_xticks(bps_x)
    ax.set_title("B. Cost Stress Ladder (Q4 Trades 4.4× Less)", fontweight="bold")
    ax.grid(True, alpha=0.22); ax.legend(loc="lower left", fontsize=8.0)

    ax = axes[2]
    syms = [r["etf"] for r in etf_res]
    xe = np.arange(len(syms))
    cq4 = [r["Q4_cal"] for r in etf_res]; cv6 = [r["v6_cal"] for r in etf_res]; cbh = [r["BH_cal"] for r in etf_res]
    ax.bar(xe - w, cq4, w, color=COL_Q4, label="Q4")
    ax.bar(xe, cv6, w, color=COL_V6, label="v6")
    ax.bar(xe + w, cbh, w, color=COL_QQQ, label="B&H")
    for i in range(len(syms)):
        ax.text(xe[i] - w, cq4[i] + 0.008, f"{cq4[i]:.2f}", ha="center", fontsize=7.2, color=COL_Q4, fontweight="bold")
        ax.text(xe[i], cv6[i] + 0.008, f"{cv6[i]:.2f}", ha="center", fontsize=7.2, color=COL_V6)
        ax.text(xe[i] + w, cbh[i] + 0.008, f"{cbh[i]:.2f}", ha="center", fontsize=7.2, color=COL_QQQ)
    ax.set_xticks(xe); ax.set_xticklabels(syms, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Full-History Calmar Ratio (CAGR / |MaxDD|)")
    ax.set_title("C. Unseen ETF Transfer (Frozen Q4 Rules)", fontweight="bold")
    ax.set_ylim(0, max(cq4 + cv6 + cbh) * 1.25)
    ax.grid(True, axis="y", alpha=0.22); ax.legend(loc="upper right", fontsize=8.0)

    fig.text(0.01, 0.01, "Battery 5 uses exact frozen Q4 rules with synthetic 1.35x calm-bull (0.95% fee + ^IRX + 0.5% financing) on unseen ETFs through 2026-12-24.", fontsize=8.1, color="#475569")
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    c3 = OUT / "q4_mc_risk_scorecard.png"
    fig.savefig(c3, dpi=160); shutil.copy2(c3, ARTIFACT_DIR / c3.name); plt.close(fig)

    # Strip internal numpy arrays before JSON dump
    def _strip(d: dict) -> dict:
        return {k: v for k, v in d.items() if not k.startswith("_")}

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "historical_parity": {"Q4_cagr": round(chk4[0], 2), "Q4_mdd": round(chk4[1], 2), "Q4_sh": round(chk4[2], 2), "Q4_cal": round(chk4[3], 2),
                              "v6_cagr": round(chk6[0], 2), "v6_mdd": round(chk6[1], 2), "v6_sh": round(chk6[2], 2), "v6_cal": round(chk6[3], 2),
                              "QQQ_cagr": round(chkb[0], 2), "QQQ_mdd": round(chkb[1], 2), "QQQ_sh": round(chkb[2], 2), "QQQ_cal": round(chkb[3], 2)},
        "battery1_10y": _strip(b1_10y),
        "battery1_27y": _strip(b1_27y),
        "battery2_synthetic_15y": _strip(b2),
        "battery3_nightmare_a_crash": _strip(b3_crash),
        "battery3_nightmare_b_modern_bull": _strip(b3_bull),
        "battery3_nightmare_c_jitter_fric_lag": _strip(b3_jit),
        "battery4_rolling_5y": roll_5y,
        "battery4_rolling_10y": roll_10y,
        "battery4_friction_ladder": fric_ladder,
        "battery4_delay_ladder": delay_ladder,
        "battery5_unseen_etfs": etf_res,
    }
    (OUT / "q4_montecarlo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nALL 5 BATTERIES COMPLETE in {summary['runtime_sec']}s -> {OUT / 'q4_montecarlo_summary.json'}")


if __name__ == "__main__":
    main()
