"""
Underwater Recovery Reduction Study — Big Eight 50/50 (Zero Lookahead)
======================================================================
Strictly read-only evaluation (does NOT alter any production strategy or config).
Tests 4 causal levers to reduce Big Eight 50/50's 19-month (weekly) / 17.5-month (daily)
max underwater stretch over 2011-02-01 -> 2026-12-24 (10 bps base + 30 bps stress):

  - Lever 1 (L1): Pure signal tweak — BEAR -> 0%, BEAR_PULLBACK -> 0.5*W + 25%, BULL/PB -> 0.5*W + 50% (SGOV defense)
  - Lever 2 (L2): Uncorrelated trend-filtered defensive sleeves (Close > EMA100, else SGOV):
                  GLD, Trio {GLD, DBC, UUP}, Quad {GLD, DBC, IEF, UUP}, and Top-2 by 63d return
  - Lever 3 (L3): Portfolio blend with /ira All-Weather Plan (awm-9-rp / awc-7-rp, monthly 2011-02 -> 2026-12)
  - Lever 4 (L4): 2019-06 -> 2026-12 sub-period check adding DBMF (Managed Futures)

Outputs (data/outputs/):
  underwater_reduction_results.csv
  underwater_reduction_summary.json
  underwater_reduction_comparison.png
"""
from __future__ import annotations

import json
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

from strategies.big8_5050.backtest import run as run_5050

CACHE_Y = PROJECT_ROOT / "data" / "cache" / "yahoo_daily"
OUT = PROJECT_ROOT / "data" / "outputs"
ARTIFACT_DIR = Path(r"C:\Users\amitr\.gemini\antigravity\brain\4280d598-e8cb-40ef-84c8-11460581ef80")
AWM9_JSON = PROJECT_ROOT.parent / "awm_9" / "data" / "dashboard_state.json"

DEF_TICKERS = ["GLD", "DBC", "IEF", "TLT", "UUP", "DBMF"]
START = "2011-02-01"
START_DBMF = "2019-06-03"


def fetch_or_load_etf(symbol: str, start: str = "2009-01-01") -> pd.DataFrame:
    CACHE_Y.mkdir(parents=True, exist_ok=True)
    csv_path = CACHE_Y / f"{symbol}.csv"
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if "date_str" in df.columns and "open" in df.columns and "close" in df.columns and len(df) > 100:
            return df.set_index("date_str").sort_index()[["open", "close"]]

    import yfinance as yf
    raw = yf.download(symbol, start=start, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError(f"Failed to download {symbol} via yfinance")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]
    out = pd.DataFrame(
        {
            "date_str": pd.to_datetime(raw.index).strftime("%Y-%m-%d"),
            "open": raw["Open"].to_numpy(dtype=float),
            "close": raw["Close"].to_numpy(dtype=float),
        }
    ).dropna()
    out = out.drop_duplicates("date_str").sort_values("date_str").reset_index(drop=True)
    out.to_csv(csv_path, index=False)
    return out.set_index("date_str")[["open", "close"]]


def compute_metrics(
    nav: pd.Series,
    rf_daily: pd.Series,
    turn_yr: float = 0.0,
) -> Dict[str, object]:
    r = nav.pct_change().dropna()
    rf_al = rf_daily.reindex(r.index.strftime("%Y-%m-%d")).fillna(0.0).to_numpy(dtype=float)
    ex = r.to_numpy(dtype=float) - rf_al
    yrs = (nav.index[-1] - nav.index[0]).days / 365.25
    tot = float(nav.iloc[-1] / nav.iloc[0])
    cagr = (tot ** (1.0 / yrs) - 1.0) * 100.0
    vol = float(r.std(ddof=1) * np.sqrt(252.0) * 100.0)
    sharpe = float((ex.mean() / (ex.std(ddof=1) + 1e-12)) * np.sqrt(252.0))
    dn = np.minimum(ex, 0.0)
    sortino = float((ex.mean() / (np.sqrt(np.mean(dn * dn)) + 1e-12)) * np.sqrt(252.0))
    dd = nav / nav.cummax() - 1.0
    mdd = float(dd.min() * 100.0)
    calmar = float(cagr / abs(mdd)) if abs(mdd) > 1e-9 else 0.0

    # Daily longest underwater
    peak = -1.0
    p_dt = nav.index[0]
    best_d = 0
    bf = bt = None
    inside = False
    for dt, v in nav.items():
        if v >= peak:
            if inside and (dt - p_dt).days > best_d:
                best_d = (dt - p_dt).days
                bf, bt = p_dt, dt
            inside = False
            peak, p_dt = v, dt
        else:
            inside = True
    if inside and (nav.index[-1] - p_dt).days > best_d:
        best_d = (nav.index[-1] - p_dt).days
        bf, bt = p_dt, None

    # Weekly longest underwater (W-FRI)
    wk = nav.resample("W-FRI").last().dropna()
    wpeak = -1.0
    wp_dt = wk.index[0]
    wbest = 0
    winside = False
    for dt, v in wk.items():
        if v >= wpeak:
            if winside and (dt - wp_dt).days > wbest:
                wbest = (dt - wp_dt).days
            winside = False
            wpeak, wp_dt = v, dt
        else:
            winside = True
    if winside and (wk.index[-1] - wp_dt).days > wbest:
        wbest = (wk.index[-1] - wp_dt).days

    # Calendar returns for key years
    yr_s = nav.resample("YE").last()
    yr_r = yr_s.pct_change()
    yr_r.iloc[0] = yr_s.iloc[0] / nav.iloc[0] - 1.0
    yr_map = {int(d.year): round(float(v) * 100.0, 2) for d, v in yr_r.items()}

    # Pre-design 2011 -> mid-2016
    oos_cagr = oos_mdd = None
    if nav.index[0] <= pd.Timestamp("2012-01-01"):
        sub = nav.loc[:"2016-06-30"]
        ys = (sub.index[-1] - sub.index[0]).days / 365.25
        oos_cagr = round(((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / ys) - 1.0) * 100.0, 2)
        oos_mdd = round(((sub / sub.cummax() - 1.0).min()) * 100.0, 2)

    return {
        "cagr_pct": round(cagr, 2),
        "vol_pct": round(vol, 2),
        "max_dd_pct": round(mdd, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "max_uw_daily_mo": round(best_d / 30.4375, 1),
        "max_uw_weekly_mo": int(round(wbest / 30.4375)),
        "uw_from": str(bf.date()) if bf is not None else "",
        "uw_to": str(bt.date()) if bt is not None else "now",
        "ret_2020": yr_map.get(2020),
        "ret_2022": yr_map.get(2022),
        "ret_2023": yr_map.get(2023),
        "oos_11_16_cagr": oos_cagr,
        "oos_11_16_mdd": oos_mdd,
        "turn_yr": round(turn_yr, 2),
    }


def simulate_with_defense(
    basket: pd.DataFrame,
    eq_target: pd.Series,
    primary_state: pd.Series,
    rf: pd.Series,
    def_etfs: Dict[str, pd.DataFrame],
    def_universe: List[str],
    top_k: Optional[int],
    start: str = START,
    cost_bps: float = 10.0,
    eq_deadband: float = 0.08,
    def_deadband: float = 0.05,
    ema_span: int = 100,
    mom_lb: int = 63,
) -> Tuple[pd.Series, float, int]:
    """
    Strictly causal multi-asset simulator (equity basket + defensive ETFs + SGOV/DTB3 cash).
    Signal evaluated at Close[i-1], executed at Open[i], cost_bps charged on EVERY traded dollar.
    """
    idx = basket.index
    n = len(idx)
    b_o = basket["open"].to_numpy(dtype=float)
    b_c = basket["close"].to_numpy(dtype=float)
    b_on = np.r_[0.0, b_o[1:] / b_c[:-1] - 1.0]
    b_in = b_c / b_o - 1.0
    r_f = rf.reindex(idx).fillna(0.0).to_numpy(dtype=float)

    eq_t = eq_target.reindex(idx).fillna(1.0).clip(0.0, 1.0).to_numpy(dtype=float)
    pr_t = primary_state.reindex(idx).fillna(1).to_numpy(dtype=np.int64)

    # Precompute causal defensive signals on full ETF history before aligning to basket idx
    m = len(def_universe)
    d_on = np.zeros((n, m), dtype=float)
    d_in = np.zeros((n, m), dtype=float)
    d_pass = np.zeros((n, m), dtype=bool)
    d_mom = np.full((n, m), -999.0, dtype=float)

    for j, sym in enumerate(def_universe):
        full_df = def_etfs[sym]
        ema = full_df["close"].ewm(span=ema_span, adjust=False).mean()
        mom = full_df["close"].pct_change(mom_lb)
        al = full_df.reindex(idx).ffill()
        al_o = al["open"].to_numpy(dtype=float)
        al_c = al["close"].to_numpy(dtype=float)
        on_j = np.zeros(n, dtype=float)
        in_j = np.zeros(n, dtype=float)
        valid = np.isfinite(al_o) & np.isfinite(al_c) & (al_o > 0)
        for i in range(1, n):
            if valid[i] and valid[i - 1] and al_c[i - 1] > 0:
                on_j[i] = al_o[i] / al_c[i - 1] - 1.0
        in_j[valid] = al_c[valid] / al_o[valid] - 1.0
        d_on[:, j] = on_j
        d_in[:, j] = in_j
        d_pass[:, j] = (full_df["close"] > ema).reindex(idx).fillna(False).to_numpy(dtype=bool) & valid
        d_mom[:, j] = mom.reindex(idx).fillna(-999.0).to_numpy(dtype=float)

    def def_alloc_weights(si: int) -> np.ndarray:
        """Fractions of the defensive sleeve allocated to each defensive ETF (rest stays in cash)."""
        out = np.zeros(m, dtype=float)
        if m == 0:
            return out
        passing = [j for j in range(m) if d_pass[si, j]]
        if not passing:
            return out
        if top_k is not None and len(passing) > top_k:
            passing = sorted(passing, key=lambda j: d_mom[si, j], reverse=True)[:top_k]
            w_each = 1.0 / top_k
        elif top_k is not None:
            # Split across top_k slots; unfilled slots remain in SGOV cash
            w_each = 1.0 / top_k
        else:
            # Equal split across ALL passing assets in the defensive universe
            w_each = 1.0 / m
        for j in passing:
            out[j] = w_each
        return out

    cost_rate = cost_bps / 10000.0
    i0 = int(np.searchsorted(idx.values, start))
    v_eq = 0.0
    v_def = np.zeros(m, dtype=float)
    cash = 1.0
    prev_pr: Optional[int] = None
    navs = np.empty(n - i0, dtype=float)
    turnover_sum = 0.0
    n_trades = 0

    for k, i in enumerate(range(i0, n)):
        v_eq *= 1.0 + b_on[i]
        v_def *= 1.0 + d_on[i]
        nav = v_eq + float(np.sum(v_def)) + cash
        held_eq = v_eq / nav if nav > 0 else 0.0
        held_def = v_def / nav if nav > 0 else np.zeros(m, dtype=float)

        w_eq = float(eq_t[i - 1])
        pr = int(pr_t[i - 1])
        rem = 1.0 - w_eq
        w_def = rem * def_alloc_weights(i - 1) if rem > 1e-6 else np.zeros(m, dtype=float)

        flipped = prev_pr is not None and pr != prev_pr
        eq_hit = abs(w_eq - held_eq) >= eq_deadband
        def_hit = m > 0 and float(np.max(np.abs(w_def - held_def))) >= def_deadband

        if k == 0 or flipped or eq_hit or def_hit:
            traded = abs(nav * w_eq - v_eq) + float(np.sum(np.abs(nav * w_def - v_def)))
            net = nav - traded * cost_rate
            v_eq = net * w_eq
            v_def = net * w_def
            cash = net - v_eq - float(np.sum(v_def))
            prev_pr = pr
            if k > 0:
                turnover_sum += traded / nav
            n_trades += 1

        v_eq *= 1.0 + b_in[i]
        v_def *= 1.0 + d_in[i]
        cash *= 1.0 + r_f[i]
        navs[k] = v_eq + float(np.sum(v_def)) + cash

    ix = pd.to_datetime(idx[i0:])
    yrs = max((ix[-1] - ix[0]).days / 365.25, 1e-6)
    return pd.Series(navs, ix), float(turnover_sum / yrs), n_trades


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading/caching defensive ETFs via yfinance...")
    def_etfs: Dict[str, pd.DataFrame] = {}
    for sym in DEF_TICKERS:
        df_e = fetch_or_load_etf(sym)
        def_etfs[sym] = df_e
        print(f"  {sym:<5}: {df_e.index[0]} -> {df_e.index[-1]} ({len(df_e)} rows)")

    r = run_5050()
    basket = r["basket"]
    df = r["df"]
    rf = df["rf"]
    sig = r["signals"]
    nav_5050 = r["nav"]
    nav_weather = r["big8_weather"]
    nav_qqq = r["qqq_bh"]

    # Signal series
    eq_base = sig["target_weight"]
    pr_base = sig["primary_state"]
    reg_base = sig["regime_4bucket"]
    wt_base = sig["weather_target"]

    # Lever 1 target: BEAR -> 0%, BEAR_PB -> 0.5*W + 0.25, BULL/BULL_PB -> 0.5*W + 0.5
    eq_l1 = pd.Series(
        np.where(reg_base == "BEAR", 0.0, np.where(reg_base == "BEAR_PULLBACK", 0.5 * wt_base + 0.25, 0.5 * wt_base + 0.5)),
        index=sig.index,
    ).clip(0.0, 1.0)

    configs = [
        ("L1: Bear=0% BearPB+25% (SGOV)", eq_l1, pr_base, [], None),
        ("L2a: 50/50 + Trend GLD", eq_base, pr_base, ["GLD"], None),
        ("L2b: 50/50 + Trend Trio (GLD/DBC/UUP)", eq_base, pr_base, ["GLD", "DBC", "UUP"], None),
        ("L2c: 50/50 + Trend Quad (GLD/DBC/IEF/UUP)", eq_base, pr_base, ["GLD", "DBC", "IEF", "UUP"], None),
        ("L2d: L1 + Trend Quad", eq_l1, pr_base, ["GLD", "DBC", "IEF", "UUP"], None),
        ("L2e: L1 + Top-2 Quad (63d mom)", eq_l1, pr_base, ["GLD", "DBC", "IEF", "UUP"], 2),
        ("L2f: 50/50 + Top-2 Quad (63d mom)", eq_base, pr_base, ["GLD", "DBC", "IEF", "UUP"], 2),
    ]

    navs_10: Dict[str, pd.Series] = {
        "QQQ B&H": nav_qqq,
        "Big8 Weather (current)": nav_weather,
        "Big8 50/50 (current, SGOV)": nav_5050,
    }
    rows: List[Dict[str, object]] = []
    for name, s_nav, trn in (
        ("QQQ B&H", nav_qqq, 0.0),
        ("Big8 Weather (current)", nav_weather, 1.04),
        ("Big8 50/50 (current, SGOV)", nav_5050, r["turnover_x_per_yr"]),
    ):
        rows.append({"strategy": name, "cost_bps": 10, **compute_metrics(s_nav, rf, trn)})

    for name, eq_s, pr_s, univ, tk in configs:
        n10, t10, cnt10 = simulate_with_defense(basket, eq_s, pr_s, rf, def_etfs, univ, tk, cost_bps=10.0)
        n30, t30, _ = simulate_with_defense(basket, eq_s, pr_s, rf, def_etfs, univ, tk, cost_bps=30.0)
        navs_10[name] = n10
        m10 = compute_metrics(n10, rf, t10)
        m30 = compute_metrics(n30, rf, t30)
        m10["cagr_30bps"] = m30["cagr_pct"]
        m10["max_uw_30bps_mo"] = m30["max_uw_daily_mo"]
        m10["n_trades"] = cnt10
        rows.append({"strategy": name, "cost_bps": 10, **m10})

    # Lever 3: Monthly Portfolio Blend with /ira All-Weather Plan (awm-9-rp / awc-7-rp)
    ira_rows: List[Dict[str, object]] = []
    ira_blend_series: Dict[str, pd.Series] = {}
    if AWM9_JSON.exists():
        awm = json.loads(AWM9_JSON.read_text(encoding="utf-8"))
        b_mo = nav_5050.resample("ME").last().pct_change().dropna()
        b_mo.index = b_mo.index.strftime("%Y-%m")
        q_mo = nav_qqq.resample("ME").last().pct_change().dropna()
        q_mo.index = q_mo.index.strftime("%Y-%m")

        for sid, label in (("awm-9-rp", "IRA Growth Tilt"), ("awc-7-rp", "IRA Steady Core")):
            st = next((x for x in awm["strategies"] if x["id"] == sid), None)
            if st is None:
                continue
            pts = pd.Series({p["date"][:7]: p["strategy_mult"] for p in st["curve_2006"]}).sort_index()
            i_mo = pts.pct_change().dropna()
            common = b_mo.index.intersection(i_mo.index)
            if len(common) < 60:
                continue
            # Standalone baselines on exact same monthly grid
            for bw, iw, nm in (
                (1.0, 0.0, f"Big8 50/50 (monthly grid)") if sid == "awm-9-rp" else (0.0, 0.0, ""),
                (0.6, 0.4, f"L3: 60% 50/50 + 40% {label}"),
                (0.5, 0.5, f"L3: 50% 50/50 + 50% {label}"),
                (0.0, 1.0, f"{label} standalone"),
            ):
                if not nm:
                    continue
                ret_m = bw * b_mo.loc[common] + iw * i_mo.loc[common]
                nav_m = (1.0 + ret_m).cumprod()
                nav_m.index = pd.to_datetime([f"{ym}-28" for ym in common])
                ira_blend_series[nm] = nav_m
                yrs = (nav_m.index[-1] - nav_m.index[0]).days / 365.25
                cagr = ((nav_m.iloc[-1] / nav_m.iloc[0]) ** (1.0 / yrs) - 1.0) * 100.0
                mdd = (nav_m / nav_m.cummax() - 1.0).min() * 100.0
                vol = ret_m.std(ddof=1) * np.sqrt(12.0) * 100.0
                # Monthly max underwater
                pk = -1.0; p_i = 0; best_m = 0; ins = False
                for ii, vv in enumerate(nav_m.to_numpy()):
                    if vv >= pk:
                        if ins and (ii - p_i) > best_m:
                            best_m = ii - p_i
                        ins = False; pk = vv; p_i = ii
                    else:
                        ins = True
                if ins and (len(nav_m) - 1 - p_i) > best_m:
                    best_m = len(nav_m) - 1 - p_i
                y22 = float((nav_m.loc["2022"].iloc[-1] / nav_m.loc["2021"].iloc[-1] - 1.0) * 100.0)
                ira_rows.append(
                    {
                        "strategy": nm,
                        "window": f"{common[0]}->{common[-1]}",
                        "cagr_pct": round(cagr, 2),
                        "vol_pct": round(vol, 2),
                        "max_dd_pct": round(mdd, 2),
                        "calmar": round(cagr / abs(mdd), 2),
                        "max_uw_mo": int(best_m),
                        "ret_2022": round(y22, 2),
                    }
                )

    # Lever 4: 2019-06 -> 2026-12 check including DBMF (Managed Futures)
    dbmf_rows: List[Dict[str, object]] = []
    for name, eq_s, pr_s, univ, tk in (
        ("Current 50/50 (SGOV)", eq_base, pr_base, [], None),
        ("L1: Bear=0% PB+25% (SGOV)", eq_l1, pr_base, [], None),
        ("L2e: L1 + Top-2 Quad (no DBMF)", eq_l1, pr_base, ["GLD", "DBC", "IEF", "UUP"], 2),
        ("L4a: 50/50 + Top-2 w/ DBMF", eq_base, pr_base, ["GLD", "DBC", "IEF", "UUP", "DBMF"], 2),
        ("L4b: L1 + Top-2 w/ DBMF", eq_l1, pr_base, ["GLD", "DBC", "IEF", "UUP", "DBMF"], 2),
        ("L4c: L1 + 100% Trend DBMF", eq_l1, pr_base, ["DBMF"], None),
    ):
        nd, td, cd = simulate_with_defense(basket, eq_s, pr_s, rf, def_etfs, univ, tk, start=START_DBMF, cost_bps=10.0)
        dbmf_rows.append({"strategy": name, **compute_metrics(nd, rf, td), "n_trades": cd})

    # Save CSV + JSON
    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT / "underwater_reduction_results.csv", index=False)
    summary = {
        "window_main": f"{nav_5050.index[0].date()} to {nav_5050.index[-1].date()}",
        "window_dbmf": f"{START_DBMF} to {nav_5050.index[-1].date()}",
        "main_results": rows,
        "ira_blend_monthly": ira_rows,
        "dbmf_2019_check": dbmf_rows,
    }
    (OUT / "underwater_reduction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Pick best L2 by lowest daily UW among those with CAGR >= 19.5% (or highest Calmar)
    l2_candidates = [x for x in rows if str(x["strategy"]).startswith("L2")]
    best_l2 = max(l2_candidates, key=lambda x: (x["calmar"], -x["max_uw_daily_mo"]))
    best_l2_name = str(best_l2["strategy"])

    # Chart: 2 panels
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    # Panel 1: 2021-10 -> 2024-03 Underwater drawdown curve
    ax = axes[0]
    plot_specs = [
        ("QQQ B&H", "#64748b", "--", 1.8),
        ("Big8 50/50 (current, SGOV)", "#ea580c", "-", 2.3),
        ("L1: Bear=0% BearPB+25% (SGOV)", "#2563eb", "-", 2.0),
        (best_l2_name, "#16a34a", "-", 2.4),
    ]
    for nm, col, ls, lw in plot_specs:
        s = navs_10[nm]
        dd = (s / s.cummax() - 1.0) * 100.0
        sub = dd.loc["2021-10-01":"2024-03-31"]
        row_m = next(x for x in rows if x["strategy"] == nm)
        ax.plot(sub.index, sub.values, label=f"{nm} (UW {row_m['max_uw_daily_mo']:.1f}m)", color=col, linestyle=ls, linewidth=lw)
    if "L3: 60% 50/50 + 40% IRA Growth Tilt" in ira_blend_series:
        sm = ira_blend_series["L3: 60% 50/50 + 40% IRA Growth Tilt"]
        ddm = (sm / sm.cummax() - 1.0) * 100.0
        subm = ddm.loc["2021-10-01":"2024-03-31"]
        rm = next(x for x in ira_rows if x["strategy"] == "L3: 60% 50/50 + 40% IRA Growth Tilt")
        ax.plot(subm.index, subm.values, label=f"60/40 Big8+IRA (monthly, UW {rm['max_uw_mo']}m)", color="#7c3aed", linestyle="-.", linewidth=2.0)

    ax.axhline(0.0, color="#0f172a", linewidth=0.9, alpha=0.6)
    ax.set_ylabel("Drawdown From Prior Peak (%)", fontsize=10, fontweight="bold")
    ax.set_title("2022 Bear Market Underwater Recovery Path\n(2021-10 to 2024-03, 10 bps cost)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.7, loc="lower right")

    # Panel 2: Max Underwater (months) vs CAGR (%) scatter (full 2011-2026)
    ax = axes[1]
    offsets = {
        "L2d: L1 + Trend Quad": (8, 8),
        "L1: Bear=0% BearPB+25% (SGOV)": (8, -6),
        "L2e: L1 + Top-2 Quad (63d mom)": (8, -24),
        "L2c: 50/50 + Trend Quad (GLD/DBC/IEF/UUP)": (-4, 14),
        "L2a: 50/50 + Trend GLD": (8, 10),
        "L2b: 50/50 + Trend Trio (GLD/DBC/UUP)": (8, -8),
        "Big8 50/50 (current, SGOV)": (-18, -24),
        "L2f: 50/50 + Top-2 Quad (63d mom)": (8, -14),
        "Big8 Weather (current)": (8, -6),
        "QQQ B&H": (-46, 12),
    }
    for x in rows:
        nm = str(x["strategy"])
        col = "#64748b" if "QQQ" in nm else "#2563eb" if "Weather" in nm else "#ea580c" if "current" in nm else "#0284c7" if nm.startswith("L1") else "#16a34a"
        sz = 135 if ("current" in nm or nm == best_l2_name) else 80
        ax.scatter(x["max_uw_daily_mo"], x["cagr_pct"], s=sz, color=col, edgecolor="#0f172a", linewidth=0.8, zorder=4)
        short = (
            nm.replace("Big8 ", "")
            .replace(" (current, SGOV)", " (cur)")
            .replace(" (current)", "")
            .replace(" (GLD/DBC/IEF/UUP)", "")
            .replace(" (GLD/DBC/UUP)", "")
            .replace(" (63d mom)", "")
            .replace(" BearPB+25% (SGOV)", " + PB25")
        )
        dx, dy = offsets.get(nm, (6, 4))
        ax.annotate(
            f"{short} (Cal {x['calmar']:.2f})",
            (x["max_uw_daily_mo"], x["cagr_pct"]),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.3,
            color="#1e293b",
        )
    ax.set_xlim(16.6, 24.0)
    ax.set_ylim(17.6, 21.0)
    ax.set_xlabel("Longest Daily Underwater Stretch (Months)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Full-Period CAGR 2011–2026 (%)", fontsize=10, fontweight="bold")
    ax.set_title("Speed of Recovery vs. Return (Top-Left Is Better)\n(2011-02 to 2026-12, 10 bps cost, Zero Leverage)", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.25)

    fig.suptitle("How to Cut Big Eight 50/50's Underwater Recovery Time: Signal Tweaks vs. Uncorrelated Defense vs. IRA Blend", fontsize=12.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = OUT / "underwater_reduction_comparison.png"
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    if ARTIFACT_DIR.exists():
        shutil.copyfile(out_png, ARTIFACT_DIR / "underwater_reduction_comparison.png")

    # Print clean summary tables
    print("\n=== MAIN COMPARISON (2011-02-01 -> 2026-12-24, 10 bps) ===")
    cols = ["strategy", "cagr_pct", "max_dd_pct", "sharpe", "calmar", "max_uw_daily_mo", "max_uw_weekly_mo", "ret_2022", "oos_11_16_cagr", "turn_yr"]
    print(res_df[cols].to_string(index=False))

    print("\n=== 30 bps FRICTION STRESS CHECK ===")
    for x in rows:
        if "cagr_30bps" in x:
            print(f"  {x['strategy']:<42} 10bps={x['cagr_pct']:5.2f}% -> 30bps={x['cagr_30bps']:5.2f}%  | UW30={x['max_uw_30bps_mo']:4.1f}m")

    print("\n=== LEVER 3: MONTHLY PORTFOLIO BLEND WITH /ira PLAN ===")
    if ira_rows:
        print(pd.DataFrame(ira_rows).to_string(index=False))

    print(f"\n=== LEVER 4: DBMF MANAGED FUTURES CHECK ({START_DBMF} -> latest, 10 bps) ===")
    print(pd.DataFrame(dbmf_rows)[["strategy", "cagr_pct", "max_dd_pct", "sharpe", "calmar", "max_uw_daily_mo", "ret_2022", "turn_yr"]].to_string(index=False))
    print(f"\nSaved: {out_png}")


if __name__ == "__main__":
    main()
