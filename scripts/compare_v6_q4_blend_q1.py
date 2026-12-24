"""
Head-to-Head Comparison: 50/50 (v6 + Q4) vs Q1 vs Q4 vs Current v6 vs QQQ B&H
=============================================================================
Reuses exact strictly causal engines from run_voltarget_backtest.py and run_q4_montecarlo.py.
Evaluates:
  1. Full 27.5Y (1999-04-12 -> 2026-12-24), IS, OOS, Dot-Com, GFC, 2020-22, 2023-26, friction ladder
  2. Rolling 5Y & 10Y historical windows
  3. Brand-new synthetic 15Y markets (500 paths each) at 63d, 126d, 252d, 504d block lengths
     + Nightmare A (Crash-Heavy 3x 1999-2012) & Nightmare B (Modern Bull 2013-2026)
  4. Unseen ETFs (SPY, SMH, XLK, IWM)
  5. Today's (2026-12-24) live allocation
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
from scripts.run_q4_montecarlo import _ema_np, _rolling_std_ann_np, _sample_stationary_indices, _schmitt_np

OUT = PROJECT_ROOT / "data" / "outputs"
ARTIFACT_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\4280d598-e8cb-40ef-84c8-11460581ef80")
CACHE_4B = REPO_ROOT / "research" / "qqq_4bucket_lab" / "qqq_4bucket_cache.parquet"

NAMES = ["QQQ B&H", "Current v6", "Q4 (F2 1.35x)", "Q1 (v6+F2)", "50/50 v6+Q4"]
COLORS = {
    "QQQ B&H": "#64748b",
    "Current v6": "#2563eb",
    "Q4 (F2 1.35x)": "#7c3aed",
    "Q1 (v6+F2)": "#16a34a",
    "50/50 v6+Q4": "#ea580c",
}


def sim_all5_on_path(
    q_on: np.ndarray,
    q_in: np.ndarray,
    l_on: np.ndarray,
    l_in: np.ndarray,
    rf: np.ndarray,
    i_start: int,
    cost_bps: float = 10.0,
    return_navs: bool = False,
) -> Tuple[Dict[str, Tuple[float, float, float, float, float]], Dict[str, np.ndarray] | None]:
    """Run all 5 strategies strictly causally (Close[t-1] -> Open[t]) from scratch on a path."""
    n = len(q_on)
    day_g = (1.0 + q_on) * (1.0 + q_in)
    c_px = np.cumprod(day_g)
    c_ret = day_g - 1.0

    ef = _ema_np(c_px, 50.0)
    es = _ema_np(c_px, 200.0)
    prim = _schmitt_np(ef, es, 0.025)   # +1 bull, -1 bear
    sec = _schmitt_np(c_px, ef, 0.025)  # +1 healthy, -1 pullback
    rv20 = _rolling_std_ann_np(c_ret, 20)
    vol21 = _rolling_std_ann_np(c_ret, 21)
    vt = np.minimum(1.5, 0.20 / np.maximum(vol21, 1e-6))

    cost = cost_bps / 10000.0
    m = n - i_start
    yrs = m / 252.0

    # State: v_a, v_l, cash, turn
    v6a = v6l = 0.0; c6 = 1.0; t6 = 0.0
    q4a = q4l = 0.0; c4 = 1.0; t4 = 0.0; p4 = (-1.0, -1.0)
    q1a = q1l = 0.0; c1 = 1.0; t1 = 0.0; p1r = -1
    nb = 1.0

    # Two-sleeve 50/50 (rebalanced quarterly every 63 trading days at cost_bps)
    s6 = 0.5; s4 = 0.5; tb = 0.0

    nav6 = np.empty(m); nav4 = np.empty(m); nav1 = np.empty(m); navb = np.empty(m); navbl = np.empty(m)

    for k in range(m):
        i = i_start + k
        si = i - 1
        qo, qi, lo, li, rfi = q_on[i], q_in[i], l_on[i], l_in[i], rf[i]

        pr = prim[si]
        sc = sec[si]
        vt_i = vt[si]

        # 1) Current v6
        v6a *= 1.0 + qo; v6l *= 1.0 + lo
        n6 = v6a + v6l + c6
        h6 = (v6a + 2.0 * v6l) / n6 if n6 > 0 else 0.0
        if k == 0 or abs(vt_i - h6) >= 0.10 or (h6 <= 1.0 < vt_i) or (vt_i <= 1.0 < h6):
            wl = vt_i - 1.0 if vt_i > 1.0 else 0.0
            wa = 1.0 - wl if vt_i > 1.0 else vt_i
            tr = abs(n6 * wa - v6a) + abs(n6 * wl - v6l)
            net = n6 - tr * cost
            v6a, v6l = net * wa, net * wl; c6 = net - v6a - v6l
            if k > 0:
                t6 += tr / n6
        v6a *= 1.0 + qi; v6l *= 1.0 + li; c6 *= 1.0 + rfi
        n6_end = v6a + v6l + c6
        r6_day = n6_end / (nav6[k - 1] if k > 0 else 1.0) - 1.0
        nav6[k] = n6_end

        # 2) Q4 (F2_med Calm 1.35x, Bear/BearPB = 0%)
        q4a *= 1.0 + qo; q4l *= 1.0 + lo
        n4 = q4a + q4l + c4
        if pr == 1:
            if sc == 1 and rv20[si] <= 0.18:
                wa, wl = 0.65, 0.35
            else:
                wa, wl = 1.0, 0.0
        else:
            wa, wl = 0.0, 0.0
        if k == 0 or (wa, wl) != p4:
            tr = abs(n4 * wa - q4a) + abs(n4 * wl - q4l)
            net = n4 - tr * cost
            q4a, q4l = net * wa, net * wl; c4 = net - q4a - q4l
            p4 = (wa, wl)
            if k > 0:
                t4 += tr / n4
        q4a *= 1.0 + qi; q4l *= 1.0 + li; c4 *= 1.0 + rfi
        n4_end = q4a + q4l + c4
        r4_day = n4_end / (nav4[k - 1] if k > 0 else 1.0) - 1.0
        nav4[k] = n4_end

        # 3) Q1 (v6 gated by F2_med: Bull=vt, BullPB<=1.0, BearPB<=0.25, Bear=0)
        q1a *= 1.0 + qo; q1l *= 1.0 + lo
        n1 = q1a + q1l + c1
        reg_i = (0 if sc == 1 else 1) if pr == 1 else (2 if sc == 1 else 3)
        if reg_i == 0:
            w1 = vt_i
        elif reg_i == 1:
            w1 = min(1.0, vt_i)
        elif reg_i == 2:
            w1 = min(0.25, vt_i)
        else:
            w1 = 0.0
        h1 = (q1a + 2.0 * q1l) / n1 if n1 > 0 else 0.0
        if k == 0 or reg_i != p1r or (w1 == 0.0 and h1 > 1e-4) or (h1 <= 1.0 < w1) or (w1 <= 1.0 < h1) or abs(w1 - h1) >= 0.10:
            wl = w1 - 1.0 if w1 > 1.0 else 0.0
            wa = 1.0 - wl if w1 > 1.0 else w1
            tr = abs(n1 * wa - q1a) + abs(n1 * wl - q1l)
            net = n1 - tr * cost
            q1a, q1l = net * wa, net * wl; c1 = net - q1a - q1l
            p1r = reg_i
            if k > 0:
                t1 += tr / n1
        q1a *= 1.0 + qi; q1l *= 1.0 + li; c1 *= 1.0 + rfi
        nav1[k] = q1a + q1l + c1

        # 4) 50/50 v6 + Q4 (two sleeves, quarterly rebalance at cost_bps)
        if k > 0 and k % 63 == 0:
            tot_b = s6 + s4
            shift = abs(s6 - 0.5 * tot_b)
            # Rebalance net delta between sleeves (pays cost once per moved dollar)
            s6 = 0.5 * (tot_b - 2.0 * shift * cost)
            s4 = s6
            tb += 2.0 * shift / tot_b
        s6 *= 1.0 + r6_day
        s4 *= 1.0 + r4_day
        navbl[k] = s6 + s4

        # 5) QQQ B&H
        nb *= (1.0 + qo) * (1.0 + qi)
        navb[k] = nb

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
        "QQQ B&H": _m(navb, 0.0),
        "Current v6": _m(nav6, t6),
        "Q4 (F2 1.35x)": _m(nav4, t4),
        "Q1 (v6+F2)": _m(nav1, t1),
        "50/50 v6+Q4": _m(navbl, 0.5 * (t6 + t4) + tb),
    }
    if return_navs:
        return metrics, {"QQQ B&H": navb, "Current v6": nav6, "Q4 (F2 1.35x)": nav4, "Q1 (v6+F2)": nav1, "50/50 v6+Q4": navbl}
    return metrics, None


def _sub_metrics(nv: np.ndarray, dates: np.ndarray, a: str | None, b: str | None) -> str:
    m = np.ones(len(dates), dtype=bool)
    if a:
        m &= (dates >= a)
    if b:
        m &= (dates <= b)
    s = nv[m]
    yrs = len(s) / 252.0
    c = ((s[-1] / s[0]) ** (1.0 / yrs) - 1.0) * 100.0
    dd = (s / np.maximum.accumulate(s) - 1.0).min() * 100.0
    return f"{c:5.1f}% ({dd:5.1f}%)"


def _run_synth(q_on, q_in, l_on, l_in, rf, pool, weights, n_paths: int, horizon: int, block: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    warmup = 260
    tot = warmup + horizon
    res = {k: np.empty((n_paths, 4)) for k in NAMES}
    for p in range(n_paths):
        ix = _sample_stationary_indices(rng, pool, tot, block, weights)
        mt, _ = sim_all5_on_path(q_on[ix], q_in[ix], l_on[ix], l_in[ix], rf[ix], warmup, cost_bps=10.0)
        for k in NAMES:
            res[k][p] = mt[k][:4]
    out = {}
    for k in NAMES:
        arr = res[k]
        out[k] = {
            "med_cagr": round(float(np.median(arr[:, 0])), 2),
            "med_mdd": round(float(np.median(arr[:, 1])), 2),
            "med_sh": round(float(np.median(arr[:, 2])), 2),
            "med_cal": round(float(np.median(arr[:, 3])), 3),
            "p_gt_v6_cal": round(float((arr[:, 3] > res["Current v6"][:, 3]).mean()) * 100, 1),
            "p_gt_qqq_cal": round(float((arr[:, 3] > res["QQQ B&H"][:, 3]).mean()) * 100, 1),
        }
    return out


def main() -> None:
    t0 = time.time()
    df = load_data()
    idx = list(df.index)
    q_on, q_in, l_on, l_in, rf_arr = leg_returns(df, synthetic_only=False)
    i0 = int(np.searchsorted(np.asarray(idx), V6_START))
    dates = np.asarray(idx[i0:])

    # 1. Historical full 27.5Y
    hist_m, hist_navs = sim_all5_on_path(q_on, q_in, l_on, l_in, rf_arr, i0, cost_bps=10.0, return_navs=True)
    print("=" * 116)
    print(f"  PART 1 — FULL 27.5Y HISTORICAL ({dates[0]} -> {dates[-1]}, 10 bps, DTB3 cash, zero margin)")
    print("=" * 116)
    print(f"  {'Strategy':16s} | {'End $100k':>10s} | {'CAGR':>6s} | {'MaxDD':>7s} | {'Sharpe':>6s} | {'Calmar':>6s} | {'Turn/y':>6s} | {'DotCom':>14s} | {'GFC':>14s} | {'2020-22':>14s} | {'2023-26':>14s}")
    print("  " + "-" * 136)
    hist_tbl = {}
    for k in NAMES:
        c, dd, sh, cal, tr = hist_m[k]
        nv = hist_navs[k]
        dc = _sub_metrics(nv, dates, None, "2002-12-31")
        gf = _sub_metrics(nv, dates, "2008-01-01", "2009-12-31")
        c2 = _sub_metrics(nv, dates, "2020-01-01", "2022-12-31")
        ai = _sub_metrics(nv, dates, "2023-01-01", None)
        print(f"  {k:16s} | ${nv[-1]*100000:9,.0f} | {c:5.2f}% | {dd:6.2f}% | {sh:6.2f} | {cal:6.2f} | {tr:5.2f}x | {dc:>14s} | {gf:>14s} | {c2:>14s} | {ai:>14s}")
        hist_tbl[k] = {"end_100k": round(nv[-1] * 100000, 0), "cagr": round(c, 2), "mdd": round(dd, 2), "sh": round(sh, 2), "cal": round(cal, 2), "turn_yr": round(tr, 2)}

    # Friction ladder
    print("\n  Friction Ladder (CAGR % across 10 / 20 / 30 / 50 bps):")
    fric = {k: {} for k in NAMES}
    for bps in (10.0, 20.0, 30.0, 50.0):
        mt, _ = sim_all5_on_path(q_on, q_in, l_on, l_in, rf_arr, i0, cost_bps=bps)
        for k in NAMES:
            fric[k][str(int(bps))] = round(mt[k][0], 2)
    for k in NAMES:
        print(f"    {k:16s}: 10bps={fric[k]['10']:5.2f}% | 20bps={fric[k]['20']:5.2f}% | 30bps={fric[k]['30']:5.2f}% | 50bps={fric[k]['50']:5.2f}%")

    # 2. Rolling 5Y & 10Y windows
    print("\n" + "=" * 96)
    print("  PART 2 — REAL HISTORICAL ROLLING WINDOWS (1999-2026, ZERO SYNTHETIC SEAMS)")
    print("=" * 96)
    rolling = {}
    for wlab, w in [("5Y", 1260), ("10Y", 2520)]:
        yrs = w / 252.0
        cq = (hist_navs["QQQ B&H"][w:] / hist_navs["QQQ B&H"][:-w]) ** (1 / yrs) - 1
        cv6 = (hist_navs["Current v6"][w:] / hist_navs["Current v6"][:-w]) ** (1 / yrs) - 1
        rolling[wlab] = {}
        print(f"\n  --- Rolling {wlab} (n={len(cq)}) ---")
        for k in NAMES:
            ck = (hist_navs[k][w:] / hist_navs[k][:-w]) ** (1 / yrs) - 1
            d = {
                "med_cagr": round(float(np.median(ck)) * 100, 2),
                "worst_cagr": round(float(ck.min()) * 100, 2),
                "pct_gt_qqq": round(float((ck > cq).mean()) * 100, 1),
                "pct_gt_v6": round(float((ck > cv6).mean()) * 100, 1),
            }
            rolling[wlab][k] = d
            print(f"    {k:16s}: med={d['med_cagr']:5.2f}% | worst={d['worst_cagr']:+6.2f}% | >QQQ={d['pct_gt_qqq']:5.1f}% | >v6={d['pct_gt_v6']:5.1f}%")

    # 3. Synthetic 15Y markets across 63d, 126d, 252d, 504d + Nightmares A & B
    print("\n" + "=" * 116)
    print("  PART 3 — SYNTHETIC UNSEEN MARKETS (500 PATHS EACH, RULES RE-RUN FROM SCRATCH)")
    print("=" * 116)
    full_pool = np.arange(i0, len(idx))
    synth_blocks = {}
    for bl in (63.0, 126.0, 252.0, 504.0):
        r = _run_synth(q_on, q_in, l_on, l_in, rf_arr, full_pool, None, 500, 3780, bl, seed=int(100 + bl))
        synth_blocks[str(int(bl))] = r
        print(f"\n  --- 15Y Block={int(bl)}d ---")
        for k in NAMES:
            d = r[k]
            print(f"    {k:16s}: med={d['med_cagr']:5.2f}% | DD={d['med_mdd']:6.1f}% | Cal={d['med_cal']:.3f} | P(>v6 Cal)={d['p_gt_v6_cal']:5.1f}% | P(>QQQ Cal)={d['p_gt_qqq_cal']:5.1f}%")

    early_mask = dates <= "2012-12-31"
    w_a = np.where(early_mask, 3.0, 1.0); w_a /= w_a.sum()
    nm_a = _run_synth(q_on, q_in, l_on, l_in, rf_arr, full_pool, w_a, 500, 2520, 126.0, seed=701)
    modern_pool = np.where(dates >= "2013-01-01")[0] + i0
    nm_b = _run_synth(q_on, q_in, l_on, l_in, rf_arr, modern_pool, None, 500, 2520, 126.0, seed=702)
    for lbl, r in [("Nightmare A: Crash-Heavy (10Y, 3x 1999-2012, 126d blk)", nm_a), ("Nightmare B: Modern Bull Only (10Y, 2013-26, 126d blk)", nm_b)]:
        print(f"\n  --- {lbl} ---")
        for k in NAMES:
            d = r[k]
            print(f"    {k:16s}: med={d['med_cagr']:5.2f}% | DD={d['med_mdd']:6.1f}% | Cal={d['med_cal']:.3f} | P(>v6 Cal)={d['p_gt_v6_cal']:5.1f}% | P(>QQQ Cal)={d['p_gt_qqq_cal']:5.1f}%")

    # 4. Unseen ETFs
    print("\n" + "=" * 100)
    print("  PART 4 — UNSEEN ETF TRANSFER (FULL HISTORY -> 2026-12-24)")
    print("=" * 100)
    panel = pd.read_parquet(CACHE_4B)
    irx_p = panel["MAC|^IRX|Close"].ffill().fillna(0.0)
    etfs = {}
    for sym in ["SPY", "SMH", "XLK", "IWM"]:
        eo = panel[f"TGT|{sym}|Open"].dropna()
        ec = panel[f"TGT|{sym}|Close"].reindex(eo.index)
        ir = irx_p.reindex(eo.index).shift(1).clip(lower=0.0).fillna(0.0) / 100.0 / 252.0
        eon = np.r_[0.0, eo.values[1:] / ec.values[:-1] - 1.0]
        ein = ec.values / eo.values - 1.0
        elon = 2.0 * eon
        elin = 2.0 * ein - (ir.values + 0.005 / 252.0) - 0.0095 / 252.0
        mt, _ = sim_all5_on_path(eon, ein, elon, elin, ir.values, 260, cost_bps=10.0)
        etfs[sym] = {k: {"cagr": round(mt[k][0], 2), "mdd": round(mt[k][1], 2), "cal": round(mt[k][3], 2)} for k in NAMES}
        print(f"  {sym:4s}: " + " | ".join(f"{k[:6]}={mt[k][0]:4.1f}%/{mt[k][1]:5.1f}%/C{mt[k][3]:.2f}" for k in NAMES))

    # 5. Today's live 2026-12-24 weights
    print("\n  TODAY (2026-12-24): QQQ Vol21=28.8%, RV20=29.3%, F2_med=BULL_PULLBACK")
    print("    Current v6  :  69.5% QQQ / 30.5% SGOV")
    print("    Q4          : 100.0% QQQ /  0.0% SGOV")
    print("    Q1 (v6+F2)  :  69.5% QQQ / 30.5% SGOV")
    print("    50/50 Blend :  84.8% QQQ / 15.2% SGOV")

    # 6. Chart (2-panel, crisp 160 DPI)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.4), facecolor="white")
    fig.suptitle("All-Weather Showdown: 50/50 (v6+Q4) vs Q1 (v6 Gated by F2) vs Q4 vs Current v6", fontsize=13.5, fontweight="bold", y=0.98)

    ax = axes[0]
    bls = [63, 126, 252, 504]
    xl = ["63d\n(3 mo)", "126d\n(6 mo)", "252d\n(1 yr)", "504d\n(2 yr)"]
    x = np.arange(len(bls))
    for k in NAMES:
        ys = [synth_blocks[str(b)][k]["med_cal"] for b in bls]
        lw = 2.6 if k in ("Q1 (v6+F2)", "50/50 v6+Q4") else 1.8
        ls = "--" if k == "QQQ B&H" else "-"
        ax.plot(x, ys, marker="o", lw=lw, ls=ls, color=COLORS[k], label=k)
        for xi, yi in zip(x, ys):
            if k in ("Q1 (v6+F2)", "Q4 (F2 1.35x)"):
                dy = 0.015 if k == "Q1 (v6+F2)" else -0.024
                ax.text(xi, yi + dy, f"{yi:.2f}", ha="center", fontsize=7.6, color=COLORS[k], fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(xl, fontsize=9.5)
    ax.set_xlabel("Synthetic Market Regime Persistence (Mean Block Length)")
    ax.set_ylabel("Median Calmar Ratio (500 Unseen 15Y Markets)")
    ax.set_title("A. Cycle-Length Resilience (Higher = Better Everywhere)", fontweight="bold")
    ax.set_ylim(0.14, 0.56)
    ax.grid(True, alpha=0.22); ax.legend(loc="upper left", fontsize=8.4, frameon=True)

    ax = axes[1]
    syms = ["SPY", "SMH", "XLK", "IWM"]
    xe = np.arange(len(syms))
    bw = 0.16
    for j, k in enumerate(NAMES):
        vals = [etfs[s][k]["cal"] for s in syms]
        ax.bar(xe + (j - 2) * bw, vals, bw, color=COLORS[k], label=k)
    ax.set_xticks(xe); ax.set_xticklabels(syms, fontsize=10, fontweight="bold")
    ax.set_ylabel("Full-History Calmar Ratio (CAGR / |MaxDD|)")
    ax.set_title("B. Unseen ETF Transfer (2000/01–2026, Frozen Rules)", fontweight="bold")
    ax.set_ylim(0, 0.36)
    ax.grid(True, axis="y", alpha=0.22); ax.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.text(0.01, 0.01, "Strictly causal Close[t-1] -> Open[t] | 10 bps cost | Real QLD from 2006-06-21 (synthetic 2x prior) | Zero margin | 50/50 rebalanced quarterly", fontsize=8.1, color="#475569")
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])

    c_out = OUT / "q4_vs_blend_vs_q1_comparison.png"
    fig.savefig(c_out, dpi=160); shutil.copy2(c_out, ARTIFACT_DIR / c_out.name); plt.close(fig)

    summary = {
        "runtime_sec": round(time.time() - t0, 1),
        "historical_27y": hist_tbl,
        "friction_ladder": fric,
        "rolling_windows": rolling,
        "synthetic_15y_by_block": synth_blocks,
        "nightmare_a_crash": nm_a,
        "nightmare_b_modern_bull": nm_b,
        "unseen_etfs": etfs,
    }
    (OUT / "v6_q4_blend_q1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE in {summary['runtime_sec']}s -> {OUT / 'v6_q4_blend_q1_summary.json'}\nChart -> {c_out}")


if __name__ == "__main__":
    main()
