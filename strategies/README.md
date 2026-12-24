# QQQ Alpha Engine — Strategies Index

Each active strategy lives in its own dedicated folder under `strategies/` with runnable `backtest.py` and `production.py` entry points plus a plain-English `STRATEGY_MANUAL.md`. All parameters live in [`../config/strategy_config.yaml`](../config/strategy_config.yaml).

## Active Strategies Comparison

| Folder | Strategy | Assets | Max Exposure | Window | CAGR | Max DD | Sharpe | Calmar | Turnover/yr | Manual |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| [`voltarget_qqq/`](voltarget_qqq/) | Volatility-Target QQQ (v6.0.0) | QQQ + QLD + SGOV | **1.5x** (no margin) | 1999-04 to 2026-12 | 12.71% | -54.89% | 0.58 | 0.23 | 5.72x | [STRATEGY_MANUAL.md](voltarget_qqq/STRATEGY_MANUAL.md) |
| [`big8_weather/`](big8_weather/) | Big Eight Weather Plan | Top-8 Nasdaq-100 + SGOV | **1.0x** (no leverage) | 2011-02 to 2026-12 | 19.34% | -34.22% | 0.93 | 0.57 | 1.04x | [STRATEGY_MANUAL.md](big8_weather/STRATEGY_MANUAL.md) |
| [`big8_5050/`](big8_5050/) | Big Eight 50/50 Blend | Top-8 Nasdaq-100 + SGOV | **1.0x** (no leverage) | 2011-02 to 2026-12 | 20.07% | -28.16% | 0.93 | 0.71 | 0.46x | [STRATEGY_MANUAL.md](big8_5050/STRATEGY_MANUAL.md) |
| [`big8_l1/`](big8_l1/) | **Big Eight L1 Shield (NEW)** | Top-8 Nasdaq-100 + SGOV | **1.0x** (no leverage) | 2011-02 to 2026-12 | **20.42%** | **-27.51%** | **0.94** | **0.74** | **0.52x** | [STRATEGY_MANUAL.md](big8_l1/STRATEGY_MANUAL.md) |

> **Benchmark (2011-02 to 2026-12):** QQQ Buy & Hold returned **17.91%** CAGR with **-35.12%** max drawdown (**0.81** Sharpe, **0.51** Calmar).

## Quick Commands

```bash
# Strategy 1: Volatility-Target QQQ (max 1.5x via QLD)
python strategies/voltarget_qqq/backtest.py
python strategies/voltarget_qqq/production.py --capital 100000 --current-exposure 1.0

# Strategy 2: Big Eight Weather Plan (no leverage)
python strategies/big8_weather/backtest.py
python strategies/big8_weather/production.py --capital 100000 --current-invested 0.65

# Strategy 3: Big Eight 50/50 Blend (no leverage, NEW)
python strategies/big8_5050/backtest.py
python strategies/big8_5050/production.py --capital 100000
```

> Backward-compatible entry points remain under `scripts/` (`run_voltarget_backtest.py`, `run_big8_backtest.py`, `run_big8_5050_backtest.py`, and corresponding `run_production_*.py`) so existing automation, website builders, and tests continue working unchanged.
