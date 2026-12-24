"""
Daily Signal & Order Ticket — Big Eight L1 Shield (no leverage, max 1.0x)
=========================================================================
Run after the 16:05 ET close. Uses the last COMPLETED daily close only.

  3-State Decoupled Machine (on full 1999-present QQQ close history):
    - BULL (1)     -> BEAR (-1)    : EMA(50) < EMA(200) * 0.975
    - BEAR (-1)    -> RECOVERY (2) : EMA(20) > EMA(200)  (or BULL if EMA(50) > EMA(200) * 1.025)
    - RECOVERY (2) -> BULL (1)     : EMA(50) > EMA(200)  |  -> BEAR (-1) if EMA(20) < EMA(200) * 0.985

  Allocation:
    - BULL / RECOVERY : 0.50 * min(1.0, 20% / QQQ_21d_vol) + 0.50  (rest in SGOV)
    - BEAR            : 0.0% Big-8 stocks (100% SGOV T-bills)
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts.big8_data import load_lineups, load_prices, refresh_prices
from scripts.run_production_big8 import drifted_weights, last_quarter_end
from scripts.run_production_voltarget import _offline_bars
from strategies.big8_5050.production import _load_qqq_full_history
from strategies.big8_l1.signals import latest_l1_signal

SIGNAL_FILE = "production_big8_l1_signal.json"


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
    s_cfg = cfg["big_eight_l1"]

    top_n = int(s_cfg["top_n"])
    weather_w = float(s_cfg["weather_weight"])
    trend_w = float(s_cfg["trend_weight"])
    bear_exp = float(s_cfg["bear_exposure"])
    tv = float(s_cfg["target_vol"])
    cap = float(s_cfg["max_exposure"])
    vol_lb = int(s_cfg["vol_lookback_days"])
    ema_fast = int(s_cfg["ema_fast_span"])
    ema_slow = int(s_cfg["ema_slow_span"])
    ema_rec_fast = int(s_cfg["ema_rec_fast_span"])
    ema_rec_slow = int(s_cfg["ema_rec_slow_span"])
    bear_band = float(s_cfg["bear_entry_band"])
    bull_band = float(s_cfg["bull_confirm_band"])
    rec_up_band = float(s_cfg["rec_entry_band"])
    rec_fail_band = float(s_cfg["rec_fail_band"])
    deadband = float(s_cfg["rebalance_deadband"])
    rebal_on_flip = bool(s_cfg.get("rebalance_on_state_flip", True))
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

    sig = latest_l1_signal(
        close=q["close"].astype(float),
        fast_span=ema_fast,
        slow_span=ema_slow,
        rec_fast_span=ema_rec_fast,
        rec_slow_span=ema_rec_slow,
        bear_entry_band=bear_band,
        bull_confirm_band=bull_band,
        rec_entry_band=rec_up_band,
        rec_fail_band=rec_fail_band,
        vol_lookback=vol_lb,
        target_vol=tv,
        max_exposure=cap,
        weather_weight=weather_w,
        trend_weight=trend_w,
        bear_exposure=bear_exp,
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
        reason = "STATE_FLIP+DEADBAND" if drift_hit else "STATE_FLIP"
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
        "strategy": "Big Eight L1 Shield (Bear=0% + EMA 20/200 recovery, no leverage)",
        "data_source_mode": mode,
        "bar_as_of_date": as_of,
        "stock_prices_as_of": stock_asof,
        "lineup_quarter": qd,
        "parameters": {
            "top_n": top_n,
            "weather_weight": weather_w,
            "trend_weight": trend_w,
            "bear_exposure": bear_exp,
            "target_vol": tv,
            "max_exposure": cap,
            "vol_lookback_days": vol_lb,
            "ema_fast_span": ema_fast,
            "ema_slow_span": ema_slow,
            "ema_rec_fast_span": ema_rec_fast,
            "ema_rec_slow_span": ema_rec_slow,
            "bear_entry_band": bear_band,
            "bull_confirm_band": bull_band,
            "rec_entry_band": rec_up_band,
            "rec_fail_band": rec_fail_band,
            "rebalance_deadband": deadband,
            "rebalance_on_state_flip": rebal_on_flip,
        },
        "qqq_close": round(sig["close"], 2),
        "qqq_realised_vol_pct": round(sig["realised_vol"] * 100.0, 2),
        "ema_rec_fast": round(sig["ema_rec_fast"], 2),
        "ema_fast": round(sig["ema_fast"], 2),
        "ema_slow": round(sig["ema_slow"], 2),
        "flip_to_bear_ema50": round(sig["flip_to_bear_ema50"], 2),
        "rec_enter_ema20": round(sig["rec_enter_ema20"], 2),
        "rec_fail_ema20": round(sig["rec_fail_ema20"], 2),
        "graduate_ema50": round(sig["graduate_ema50"], 2),
        "state_code": sig["state_code"],
        "state_label": sig["state_label"],
        "primary_state": pr,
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
    print(f"  BIG EIGHT L1 SHIELD (no leverage) — signal from close {as_of} ({mode}); line-up {qd}")
    print("=" * 94)
    print(
        f"  QQQ ${payload['qqq_close']:.2f} | Vol21 {payload['qqq_realised_vol_pct']:.1f}% | "
        f"EMA20 ${payload['ema_rec_fast']:.2f} | EMA50 ${payload['ema_fast']:.2f} | EMA200 ${payload['ema_slow']:.2f}"
    )
    print(
        f"  State {payload['state_label']} (code={sig['state_code']:+d}) | "
        f"Bear < ${payload['flip_to_bear_ema50']:.2f} (EMA50) | Rec > ${payload['rec_enter_ema20']:.2f} (EMA20) | "
        f"Target {w*100:.1f}%"
    )
    held_str = "?" if current_fraction is None else f"{float(current_fraction)*100:.1f}%"
    print(f"  Held {held_str} ({source}) | {action} ({reason}) -> {after*100:.1f}% stocks / {(1-after)*100:.1f}% {cash_sym}")
    for h in holdings:
        bwt = "-" if h["basket_weight_pct"] is None else f"{h['basket_weight_pct']:>5.1f}%"
        print(f"  {h['symbol']:<6} basket {bwt} | total {h['target_weight_pct']:>6.2f}%  ${h['target_dollars']:>12,.2f}  shares {h['target_shares']}  @ {h['spot_price']}")
    for m in warnings:
        print(f"  ! {m}")
    print("=" * 94)
    return payload


def main() -> None:
    p = argparse.ArgumentParser(description="Big Eight L1 Shield daily signal & order ticket")
    p.add_argument("--capital", type=float, default=100000.0)
    p.add_argument("--current-invested", type=float, default=None)
    p.add_argument("--prev-primary", type=int, choices=[-1, 1], default=None)
    p.add_argument("--as-of", type=str, default=None)
    p.add_argument("--refresh-prices", action="store_true")
    a = p.parse_args()
    run_production(a.capital, a.current_invested, a.prev_primary, a.as_of, a.refresh_prices)


if __name__ == "__main__":
    main()
