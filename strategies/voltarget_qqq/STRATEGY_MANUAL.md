# Strategy Manual — Volatility-Target QQQ (v6.0.0)

**Folder:** `strategies/voltarget_qqq/` · **Config key:** `volatility_target` in [`../../config/strategy_config.yaml`](../../config/strategy_config.yaml)

## 1. Plain-English Idea
Hold more QQQ when the market is calm, and less when the market is stormy. Volatility clusters, so elevated trailing volatility usually warns of choppy/falling weeks ahead without offering higher average returns.

## 2. Exact Rules
1. After each completed daily close (`16:05 ET` or later), compute QQQ's annualised 21-day realised volatility (`daily returns std * sqrt(252)`).
2. Target exposure: `w = min(1.5, 0.20 / realised_vol)`.
3. Implementation (no margin):
   - `w <= 1.0`: hold `w` in `QQQ` and `1 - w` in `SGOV` (fallback `BIL`).
   - `w > 1.0`: hold `2 - w` in `QQQ` and `w - 1` in `QLD` (2x daily Nasdaq-100 ETF).
4. Trade at the next open only if `|w - held| >= 0.10` (10-point deadband) **or** exposure crosses `1.0x`.

## 3. Refreshed Backtest Summary (`1999-04-12` → `2026-12-24`)
Next-open execution, `10 bps` per traded dollar, prior-day `DTB3` T-bill rate, real `QLD` from June 2006 (synthetic 2x before).

| Strategy | CAGR | Max Drawdown | Sharpe | Avg Exposure | Turnover/yr |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vol target 20%, max 1.5x (QLD)** | **12.71%** | **-54.89%** | **0.58** | 1.05x | 5.72x |
| Vol target 20%, max 1.0x | 11.42% | -54.89% | 0.58 | 0.83x | 1.17x |
| QQQ 200-day rule | 7.57% | -51.23% | 0.39 | 0.72x | 6.86x |
| QQQ buy & hold (total return) | 10.18% | -82.96% | 0.42 | 1.00x | 0.04x |

- Beat QQQ in **16 of 28** calendar years.
- Across all **48** parameter combinations (`vol` 15/20/25/30%, `cap` 1.0/1.25/1.5/2.0x, `lookback` 10/21/63d), CAGR ranged from **9.88%** to **16.57%** (median **12.56%**); **46 of 48** beat QQQ on both CAGR and max drawdown.
- Real vs synthetic `QLD` check (`2006-06-22` → `2026-12-24`): **23.81%** real vs **23.88%** synthetic (`24.8 bps` daily tracking error).

## 4. Weaknesses & Caveats
- Still suffered a `-54.9%` drawdown during 2000–2002 (at 60% vol it still holds ~1/3 QQQ).
- Lags sharp V-shaped recoveries (e.g., 1999, 2009, 2020) because trailing vol stays elevated after bottoms.
- High turnover (`5.72x/yr`) matters in taxable accounts.

## 5. Runbook
```bash
python strategies/voltarget_qqq/backtest.py
python strategies/voltarget_qqq/production.py --capital 100000 --current-exposure 1.0
```
Outputs: `data/outputs/voltarget_*.csv|json` and `data/outputs/production_voltarget_signal.json`.
