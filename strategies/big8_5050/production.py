"""
Daily Signal & Order Ticket — Big Eight 50/50 Blend (no leverage, max 1.0x)
===========================================================================
Run after the 16:05 ET close. Uses the last COMPLETED daily close only.

  Weather sleeve (50%) = min(1.0, 20% / QQQ 21-day realised volatility)
  Trend sleeve   (50%) = 1.0 if F2_med_primary == +1 (BULL / BULL_PULLBACK) else 0.0
  Target invested      = 0.50 * Weather + 0.50 * Trend   (never above 100%, rest in SGOV)

Trade at next open if:
  - First run (no prior holding state), OR
  - F2_med_primary flipped (+1 <-> -1), OR
  - |Target invested - Current invested| >= 8 percentage points (deadband)

IMPORTANT: EMA(50/200) and Schmitt hysteresis require multi-year QQQ history.
This script ALWAYS loads the full offline QQQ history (1999-present) and only
appends strictly newer completed bars from Alpaca SIP if configured.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.big8_data import load_lineups, load_prices, refresh_prices
from scripts.run_production_big8 import drifted_weights, last_quarter_end
from scripts.run_production_voltarget import _date_str, _offline_bars
from strategies.big8_5050.signals import latest_5050_signal

SIGNAL_FILE = "production_big8_5050_signal.json"


def _load_qqq_full_history(as_of_override: Optional[str] = None) -> tuple[pd.DataFrame, str, Optional[str]]:
    """Load full 1999-present QQQ history and append strictly newer completed Alpaca bars if available."""
    base = _offline_bars("QQQ")
    if base is None or base.empty:
        raise RuntimeError("Offline QQQ history cache is missing (data/cache/qqq_total_return_1999_2026.csv).")
    mode = "OFFLINE_CACHE"
    intraday_note = None
    q = base[["date_str", "open", "close"]].copy()

    if not as_of_override:
        try:
            from src.clients.alpaca_client import AlpacaClient

            al = AlpacaClient()
            if al.is_configured():
                d = al.get_multi_bars(["QQQ"], lookback_calendar_days=90).get("QQQ")
                if d is not None and not d.empty:
                    live = _date_str(d)[["date_str", "open", "close"]]
                    max_base = str(q["date_str"].iloc[-1])
                    newer = live[live["date_str"] > max_base]
                    if not newer.empty:
                        q = pd.concat([q, newer], ignore_index=True)
                        mode = "OFFLINE_CACHE+ALPACA_SIP_APPEND"
                    else:
                        mode = "LIVE_ALPACA_SIP_VERIFIED"
        except Exception:
            pass

        now_et = datetime.now(ZoneInfo("America/New_York"))
        today = now_et.strftime("%Y-%m-%d")
        if str(q["date_str"].iloc[-1]) == today and now_et.time() < dtime(16, 5):
            intraday_note = f"Dropped incomplete {today} bar (run before 16:05 ET); signal uses previous completed close."
            q = q[q["date_str"] != today].reset_index(drop=True)
    else:
        q = q[q["date_str"] <= as_of_override].reset_index(drop=True)

    q = q.sort_values("date_str").drop_duplicates("date_str").reset_index(drop=True)
    return q, mode, intraday_note


def run_production(
    capital: float = 100000.0,
    current_fraction: Optional[float] = None,
    prev_primary: Optional[int] = None,
    as_of_override: Optional[str] = None,
    refresh: bool = False,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    output_dir = output_dir or (PROJECT_ROOT / "data" / "outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((PROJECT_ROOT / "config" / "strategy_config.yaml").read_text(encoding="utf-8"))
    s_cfg = cfg["big_eight_5050"]

    top_n = int(s_cfg["top_n"])
    weather_w = float(s_cfg["weather_weight"])
    trend_w = float(s_cfg["trend_weight"])
    tv = float(s_cfg["target_vol"])
    cap = float(s_cfg["max_exposure"])
    vol_lb = int(s_cfg["vol_lookback_days"])
    ema_fast = int(s_cfg["ema_fast_span"])
    ema_slow = int(s_cfg["ema_slow_span"])
    hyst_band = float(s_cfg["hysteresis_band"])
    deadband = float(s_cfg["rebalance_deadband"])
    rebal_on_flip = bool(s_cfg.get("rebalance_on_primary_flip", True))
    cash_etf = str(s_cfg.get("tbill_etf", "SGOV"))
    cash_fb = str(s_cfg.get("tbill_etf_fallback", "BIL"))

    lineups = load_lineups(top_n)
    qd = list(lineups)[-1]
    lineup = lineups[qd]
    if refresh:
        refresh_prices(list(lineup.symbol))
    prices = load_prices(lineup.symbol)

    q, mode, intraday_note = _load_qqq_full_history(as_of_override=as_of_override)
    as_of = str(q["date_str"].iloc[-1])
    stock_asof = min(str(p.index[-1]) for p in prices.values())

    sig = latest_5050_signal(
        close=q["close"].astype(float),
        fast_span=ema_fast,
        slow_span=ema_slow,
        band=hyst_band,
        vol_lookback=vol_lb,
        target_vol=tv,
        max_exposure=cap,
        weather_weight=weather_w,
        trend_weight=trend_w,
    )
    w = sig["target_weight"]
    pr = sig["primary_state"]

    trade_dates = [d for d in q["date_str"] if d > qd] or [as_of]
    weights = drifted_weights(lineup, prices, trade_dates[0], min(as_of, stock_asof))
    warnings = []
    if intraday_note:
        warnings.append(intraday_note)
    if last_quarter_end(as_of) > qd:
        warnings.append(
            f"Line-up is from {qd} but the quarter ended {last_quarter_end(as_of)}: run scripts/update_big8_lineup.py."
        )
    if stock_asof < as_of:
        warnings.append(
            f"Stock prices end {stock_asof}, QQQ ends {as_of}: run with --refresh-prices for current share counts."
        )

    prev_path = output_dir / SIGNAL_FILE
    prev_data: Dict[str, Any] = {}
    if prev_path.exists():
        try:
            prev_data = json.loads(prev_path.read_text(encoding="utf-8"))
        except Exception:
            prev_data = {}

    source = "argument"
    if current_fraction is None and prev_data.get("invested_after_orders") is not None:
        current_fraction = float(prev_data["invested_after_orders"])
        source = "previous saved signal"
    if current_fraction is None:
        source = "unknown (first run)"

    prev_pr_source = "argument"
    if prev_primary is None and prev_data.get("primary_state") is not None:
        prev_primary = int(prev_data["primary_state"])
        prev_pr_source = "previous saved signal"
    elif prev_primary is None:
        prev_pr_source = "unknown"

    flipped = prev_primary is not None and pr != prev_primary
    drift_hit = current_fraction is not None and abs(w - current_fraction) >= deadband
    if current_fraction is None:
        action, after, reason = "REBALANCE_AT_NEXT_OPEN", w, "FIRST_RUN"
    elif rebal_on_flip and flipped:
        action, after = "REBALANCE_AT_NEXT_OPEN", w
        reason = "PRIMARY_FLIP+DEADBAND" if drift_hit else "PRIMARY_FLIP"
    elif drift_hit:
        action, after, reason = "REBALANCE_AT_NEXT_OPEN", w, "DEADBAND"
    else:
        action, after, reason = "HOLD_NO_TRADE", float(current_fraction), "WITHIN_DEADBAND"

    holdings = []
    for s, wt in sorted(weights.items(), key=lambda kv: -kv[1]):
        px = float(prices[s].loc[:as_of, "close"].iloc[-1])
        dollars = capital * after * wt
        holdings.append(
            {
                "symbol": s,
                "role": "STOCK",
                "basket_weight_pct": round(wt * 100.0, 2),
                "target_weight_pct": round(after * wt * 100.0, 2),
                "target_dollars": round(dollars, 2),
                "target_shares": round(dollars / px, 4),
                "spot_price": round(px, 4),
            }
        )
    cb = _offline_bars(cash_etf)
    cash_sym = cash_etf if cb is not None else cash_fb
    cb = cb if cb is not None else _offline_bars(cash_fb)
    cpx = float(cb[cb["date_str"] <= as_of]["close"].iloc[-1]) if cb is not None else float("nan")
    holdings.append(
        {
            "symbol": cash_sym,
            "role": "TBILL",
            "basket_weight_pct": None,
            "target_weight_pct": round((1.0 - after) * 100.0, 2),
            "target_dollars": round(capital * (1.0 - after), 2),
            "target_shares": round(capital * (1.0 - after) / cpx, 4) if cpx == cpx else None,
            "spot_price": round(cpx, 4) if cpx == cpx else None,
        }
    )

    payload = {
        "timestamp": datetime.now().isoformat(),
        "strategy": "Big Eight 50/50 Blend (no leverage)",
        "data_source_mode": mode,
        "bar_as_of_date": as_of,
        "stock_prices_as_of": stock_asof,
        "lineup_quarter": qd,
        "parameters": {
            "top_n": top_n,
            "weather_weight": weather_w,
            "trend_weight": trend_w,
            "target_vol": tv,
            "max_exposure": cap,
            "vol_lookback_days": vol_lb,
            "ema_fast_span": ema_fast,
            "ema_slow_span": ema_slow,
            "hysteresis_band": hyst_band,
            "rebalance_deadband": deadband,
            "rebalance_on_primary_flip": rebal_on_flip,
        },
        "qqq_close": round(sig["close"], 2),
        "qqq_realised_vol_pct": round(sig["realised_vol"] * 100.0, 2),
        "ema_fast": round(sig["ema_fast"], 2),
        "ema_slow": round(sig["ema_slow"], 2),
        "flip_to_bull_ema_fast": round(sig["flip_to_bull_ema_fast"], 2),
        "flip_to_bear_ema_fast": round(sig["flip_to_bear_ema_fast"], 2),
        "primary_state": pr,
        "secondary_state": sig["secondary_state"],
        "regime_4bucket": sig["regime_4bucket"],
        "weather_target": round(sig["weather_target"], 4),
        "trend_target": round(sig["trend_target"], 4),
        "target_invested": round(w, 4),
        "current_invested": None if current_fraction is None else round(float(current_fraction), 4),
        "current_invested_source": source,
        "prev_primary_state": prev_primary,
        "prev_primary_source": prev_pr_source,
        "action": action,
        "action_reason": reason,
        "invested_after_orders": round(after, 4),
        "portfolio_equity": capital,
        "holdings": holdings,
        "warnings": warnings,
    }
    (output_dir / SIGNAL_FILE).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=" * 94)
    print(f"  BIG EIGHT 50/50 BLEND (no leverage) — signal from close {as_of} ({mode}); line-up {qd}")
    print("=" * 94)
    print(
        f"  QQQ ${payload['qqq_close']:.2f} | Vol21 {payload['qqq_realised_vol_pct']:.1f}% | "
        f"EMA50 ${payload['ema_fast']:.2f} vs EMA200 ${payload['ema_slow']:.2f} "
        f"(Bear < ${payload['flip_to_bear_ema_fast']:.2f}, Bull > ${payload['flip_to_bull_ema_fast']:.2f})"
    )
    print(
        f"  Regime {payload['regime_4bucket']} (primary={pr:+d}) | "
        f"Weather {sig['weather_target']*100:.1f}% (x{weather_w:.2f}) + "
        f"Trend {sig['trend_target']*100:.1f}% (x{trend_w:.2f}) = Target {w*100:.1f}%"
    )
    held_str = "?" if current_fraction is None else f"{float(current_fraction)*100:.1f}%"
    print(f"  Held {held_str} ({source}) | {action} ({reason}) -> {after*100:.1f}% stocks / {(1-after)*100:.1f}% {cash_sym}")
    print("-" * 94)
    for h in holdings:
        bwt = "-" if h["basket_weight_pct"] is None else f"{h['basket_weight_pct']:>5.1f}%"
        print(
            f"  {h['symbol']:<6} basket {bwt} | total {h['target_weight_pct']:>6.2f}%  "
            f"${h['target_dollars']:>12,.2f}  shares {h['target_shares']}  @ {h['spot_price']}"
        )
    for m in warnings:
        print(f"  ! {m}")
    print("=" * 94)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Big Eight 50/50 Blend daily signal & order ticket")
    p.add_argument("--capital", type=float, default=100000.0)
    p.add_argument("--current-invested", type=float, default=None, help="Fraction currently in stocks, e.g. 0.85")
    p.add_argument("--prev-primary", type=int, choices=[-1, 1], default=None, help="Prior primary trend state (+1 or -1)")
    p.add_argument("--as-of", type=str, default=None, help="Replay a historical close YYYY-MM-DD (offline cache)")
    p.add_argument("--refresh-prices", action="store_true", help="Download fresh prices for the 8 stocks first (yfinance)")
    a = p.parse_args()
    run_production(
        capital=a.capital,
        current_fraction=a.current_invested,
        prev_primary=a.prev_primary,
        as_of_override=a.as_of,
        refresh=a.refresh_prices,
    )


if __name__ == "__main__":
    main()
