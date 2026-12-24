"""
Self-Contained Signal Engine — Big Eight 50/50 Blend (no leverage)
==================================================================
Zero external imports outside numpy/pandas (no dependency on ../research/).

Combined daily target invested fraction (evaluated at completed QQQ close, traded next open):
  W = weather_weight * min(max_exposure, target_vol / QQQ_21d_vol)
      + trend_weight * (1.0 if F2_med_primary == +1 else 0.0)

Where F2_med_primary is the strictly causal Schmitt-trigger hysteresis state of
QQQ EMA(50) vs EMA(200) with a +/-2.5% band:
  - Flip to +1 (BULL) when EMA(50) > EMA(200) * (1 + band)
  - Flip to -1 (BEAR) when EMA(50) < EMA(200) * (1 - band)
  - Hold previous state inside the +/-band dead-zone

The 4-bucket diagnostic regime (for display and logging) adds the secondary filter
Close vs EMA(50) with the same +/-2.5% Schmitt-trigger band:
  - (+1, +1) -> BULL
  - (+1, -1) -> BULL_PULLBACK
  - (-1, +1) -> BEAR_PULLBACK
  - (-1, -1) -> BEAR
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def ema_series(close: pd.Series, span: int) -> pd.Series:
    """Standard causal exponential moving average (adjust=False)."""
    return close.astype(float).ewm(span=span, adjust=False).mean()


def schmitt_hysteresis(
    value: np.ndarray,
    ref: np.ndarray,
    band: float = 0.025,
    initial_state: int = 1,
) -> np.ndarray:
    """Strictly causal Schmitt-trigger state machine returning +1 / -1."""
    val = np.asarray(value, dtype=np.float64)
    rf = np.asarray(ref, dtype=np.float64)
    n = len(val)
    out = np.empty(n, dtype=np.int8)
    state = int(initial_state)
    up = 1.0 + float(band)
    dn = 1.0 - float(band)
    for i in range(n):
        v = val[i]
        r = rf[i]
        if np.isfinite(v) and np.isfinite(r):
            if v > r * up:
                state = 1
            elif v < r * dn:
                state = -1
        out[i] = state
    return out


def _bucket_label(prim: int, sec: int) -> str:
    if prim == 1:
        return "BULL" if sec == 1 else "BULL_PULLBACK"
    return "BEAR_PULLBACK" if sec == 1 else "BEAR"


def compute_f2_med_signals(
    close: pd.Series,
    fast_span: int = 50,
    slow_span: int = 200,
    band: float = 0.025,
    vol_lookback: int = 21,
    target_vol: float = 0.20,
    max_exposure: float = 1.0,
    weather_weight: float = 0.50,
    trend_weight: float = 0.50,
) -> pd.DataFrame:
    """Compute strictly causal F2_med regime & 50/50 blended target weights for every close."""
    px = close.astype(float)
    ef = ema_series(px, fast_span)
    es = ema_series(px, slow_span)

    prim = schmitt_hysteresis(ef.to_numpy(), es.to_numpy(), band=band, initial_state=1)
    sec = schmitt_hysteresis(px.to_numpy(), ef.to_numpy(), band=band, initial_state=1)
    buckets = [_bucket_label(int(p), int(s)) for p, s in zip(prim, sec)]

    rets = px.pct_change()
    vol = rets.rolling(vol_lookback).std() * np.sqrt(252.0)
    # Match run_big8_5050_montecarlo.py warmup handling before lookback is full
    vol_safe = vol.clip(lower=1e-6)
    weather = (target_vol / vol_safe).clip(upper=max_exposure).fillna(max_exposure)
    trend = pd.Series(np.where(prim == 1, 1.0, 0.0), index=px.index, dtype=float)
    target = (weather_weight * weather + trend_weight * trend).clip(lower=0.0, upper=max_exposure)

    return pd.DataFrame(
        {
            "close": px,
            "ema_fast": ef,
            "ema_slow": es,
            "primary_state": prim.astype(int),
            "secondary_state": sec.astype(int),
            "regime_4bucket": buckets,
            "realised_vol": vol,
            "weather_target": weather,
            "trend_target": trend,
            "target_weight": target,
        },
        index=px.index,
    )


def latest_5050_signal(
    close: pd.Series,
    fast_span: int = 50,
    slow_span: int = 200,
    band: float = 0.025,
    vol_lookback: int = 21,
    target_vol: float = 0.20,
    max_exposure: float = 1.0,
    weather_weight: float = 0.50,
    trend_weight: float = 0.50,
) -> Dict[str, Any]:
    """Return latest completed-close signal and exact flip thresholds."""
    if len(close) < max(slow_span, vol_lookback) + 1:
        raise RuntimeError(
            f"Need at least {max(slow_span, vol_lookback) + 1} daily closes for EMA/Vol warmup, found {len(close)}"
        )
    sig_df = compute_f2_med_signals(
        close=close,
        fast_span=fast_span,
        slow_span=slow_span,
        band=band,
        vol_lookback=vol_lookback,
        target_vol=target_vol,
        max_exposure=max_exposure,
        weather_weight=weather_weight,
        trend_weight=trend_weight,
    )
    row = sig_df.iloc[-1]
    es = float(row["ema_slow"])
    ef = float(row["ema_fast"])
    rv = float(row["realised_vol"])
    return {
        "close": float(row["close"]),
        "ema_fast": ef,
        "ema_slow": es,
        "ema_ratio_minus_1_pct": (ef / es - 1.0) * 100.0 if es > 0 else 0.0,
        "flip_to_bull_ema_fast": es * (1.0 + band),
        "flip_to_bear_ema_fast": es * (1.0 - band),
        "realised_vol": rv,
        "primary_state": int(row["primary_state"]),
        "secondary_state": int(row["secondary_state"]),
        "regime_4bucket": str(row["regime_4bucket"]),
        "weather_target": float(row["weather_target"]),
        "trend_target": float(row["trend_target"]),
        "target_weight": float(row["target_weight"]),
    }
