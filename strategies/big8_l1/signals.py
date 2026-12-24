"""
Self-Contained Signal Engine — Big Eight L1 Shield (no leverage)
================================================================
Zero external imports outside numpy/pandas.

3-State Decoupled Regime Machine (evaluated at completed QQQ close, traded next open):
  - BULL (1)     -> BEAR (-1)    when EMA(50) < EMA(200) * (1 - bear_entry_band)       [-2.5%]
  - BEAR (-1)    -> BULL (1)     when EMA(50) > EMA(200) * (1 + bull_confirm_band)     [+2.5%]
                 -> RECOVERY (2) when EMA(20) > EMA(200) * (1 + rec_entry_band)        [+0.0%]
  - RECOVERY (2) -> BULL (1)     when EMA(50) > EMA(200)                               [graduates]
                 -> BEAR (-1)    when EMA(20) < EMA(200) * (1 - rec_fail_band)         [-1.5%]

Target Equity Allocation (never above 100%, remainder in SGOV T-bills):
  - BULL / RECOVERY : weather_weight * min(max_exposure, target_vol / QQQ_21d_vol) + trend_weight
  - BEAR            : bear_exposure  (default 0.0 -> 100% SGOV T-bills)
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


STATE_LABELS = {1: "BULL", 2: "RECOVERY", -1: "BEAR"}


def ema_series(close: pd.Series, span: int) -> pd.Series:
    return close.astype(float).ewm(span=span, adjust=False).mean()


def three_state_regime(
    ema_fast: np.ndarray,
    ema_slow: np.ndarray,
    ema_rec_fast: np.ndarray,
    ema_rec_slow: np.ndarray,
    bear_entry_band: float = 0.025,
    bull_confirm_band: float = 0.025,
    rec_entry_band: float = 0.0,
    rec_fail_band: float = 0.015,
    initial_state: int = 1,
) -> np.ndarray:
    """Strictly causal 3-state machine returning 1 (BULL), 2 (RECOVERY), or -1 (BEAR)."""
    ef = np.asarray(ema_fast, dtype=np.float64)
    es = np.asarray(ema_slow, dtype=np.float64)
    efr = np.asarray(ema_rec_fast, dtype=np.float64)
    esr = np.asarray(ema_rec_slow, dtype=np.float64)
    n = len(ef)
    out = np.empty(n, dtype=np.int8)
    state = int(initial_state)
    dn_m = 1.0 - float(bear_entry_band)
    up_m = 1.0 + float(bull_confirm_band)
    ur_m = 1.0 + float(rec_entry_band)
    fl_m = 1.0 - float(rec_fail_band)

    for i in range(n):
        if np.isfinite(ef[i]) and np.isfinite(es[i]) and np.isfinite(efr[i]) and np.isfinite(esr[i]):
            if state == 1:
                if ef[i] < es[i] * dn_m:
                    state = -1
            elif state == -1:
                if ef[i] > es[i] * up_m:
                    state = 1
                elif efr[i] > esr[i] * ur_m:
                    state = 2
            else:  # state == 2 (RECOVERY)
                if ef[i] > es[i]:
                    state = 1
                elif efr[i] < esr[i] * fl_m:
                    state = -1
        out[i] = state
    return out


def compute_l1_signals(
    close: pd.Series,
    fast_span: int = 50,
    slow_span: int = 200,
    rec_fast_span: int = 20,
    rec_slow_span: int = 200,
    bear_entry_band: float = 0.025,
    bull_confirm_band: float = 0.025,
    rec_entry_band: float = 0.0,
    rec_fail_band: float = 0.015,
    vol_lookback: int = 21,
    target_vol: float = 0.20,
    max_exposure: float = 1.0,
    weather_weight: float = 0.50,
    trend_weight: float = 0.50,
    bear_exposure: float = 0.0,
) -> pd.DataFrame:
    """Compute strictly causal 3-state L1 Shield signals and target equity weights."""
    px = close.astype(float)
    ef = ema_series(px, fast_span)
    es = ema_series(px, slow_span)
    efr = ema_series(px, rec_fast_span)
    esr = ema_series(px, rec_slow_span)

    codes = three_state_regime(
        ef.to_numpy(),
        es.to_numpy(),
        efr.to_numpy(),
        esr.to_numpy(),
        bear_entry_band=bear_entry_band,
        bull_confirm_band=bull_confirm_band,
        rec_entry_band=rec_entry_band,
        rec_fail_band=rec_fail_band,
        initial_state=1,
    )
    labels = [STATE_LABELS[int(c)] for c in codes]
    prim = np.where(codes > 0, 1, -1).astype(int)

    rets = px.pct_change()
    vol = rets.rolling(vol_lookback).std() * np.sqrt(252.0)
    weather = (target_vol / vol.clip(lower=1e-6)).clip(upper=max_exposure).fillna(max_exposure)
    trend = pd.Series(np.where(prim == 1, 1.0, 0.0), index=px.index, dtype=float)
    raw_bull = (weather_weight * weather + trend_weight).clip(lower=0.0, upper=max_exposure)
    target = pd.Series(np.where(prim == 1, raw_bull, bear_exposure), index=px.index, dtype=float).clip(0.0, max_exposure)

    return pd.DataFrame(
        {
            "close": px,
            "ema_rec_fast": efr,
            "ema_fast": ef,
            "ema_slow": es,
            "ema_rec_slow": esr,
            "state_code": codes.astype(int),
            "state_label": labels,
            "primary_state": prim,
            "regime_4bucket": labels,  # compatible with simulate_5050_overlay trade log
            "realised_vol": vol,
            "weather_target": weather,
            "trend_target": trend,
            "target_weight": target,
        },
        index=px.index,
    )


def latest_l1_signal(
    close: pd.Series,
    fast_span: int = 50,
    slow_span: int = 200,
    rec_fast_span: int = 20,
    rec_slow_span: int = 200,
    bear_entry_band: float = 0.025,
    bull_confirm_band: float = 0.025,
    rec_entry_band: float = 0.0,
    rec_fail_band: float = 0.015,
    vol_lookback: int = 21,
    target_vol: float = 0.20,
    max_exposure: float = 1.0,
    weather_weight: float = 0.50,
    trend_weight: float = 0.50,
    bear_exposure: float = 0.0,
) -> Dict[str, Any]:
    if len(close) < max(slow_span, rec_slow_span, vol_lookback) + 1:
        raise RuntimeError(
            f"Need at least {max(slow_span, rec_slow_span, vol_lookback) + 1} closes for EMA/Vol warmup, found {len(close)}"
        )
    sig_df = compute_l1_signals(
        close=close,
        fast_span=fast_span,
        slow_span=slow_span,
        rec_fast_span=rec_fast_span,
        rec_slow_span=rec_slow_span,
        bear_entry_band=bear_entry_band,
        bull_confirm_band=bull_confirm_band,
        rec_entry_band=rec_entry_band,
        rec_fail_band=rec_fail_band,
        vol_lookback=vol_lookback,
        target_vol=target_vol,
        max_exposure=max_exposure,
        weather_weight=weather_weight,
        trend_weight=trend_weight,
        bear_exposure=bear_exposure,
    )
    row = sig_df.iloc[-1]
    es = float(row["ema_slow"])
    esr = float(row["ema_rec_slow"])
    return {
        "close": float(row["close"]),
        "ema_rec_fast": float(row["ema_rec_fast"]),
        "ema_fast": float(row["ema_fast"]),
        "ema_slow": es,
        "flip_to_bear_ema50": es * (1.0 - bear_entry_band),
        "rec_enter_ema20": esr * (1.0 + rec_entry_band),
        "rec_fail_ema20": esr * (1.0 - rec_fail_band),
        "graduate_ema50": es,
        "realised_vol": float(row["realised_vol"]),
        "state_code": int(row["state_code"]),
        "state_label": str(row["state_label"]),
        "primary_state": int(row["primary_state"]),
        "weather_target": float(row["weather_target"]),
        "trend_target": float(row["trend_target"]),
        "target_weight": float(row["target_weight"]),
    }
