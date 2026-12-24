# Strategy Manual — Big Eight L1 Shield (no leverage)

**Folder:** `strategies/big8_l1/` · **Config key:** `big_eight_l1` in [`../../config/strategy_config.yaml`](../../config/strategy_config.yaml)  
**Backtest window:** `2011-02-01` → `2026-12-24` (15.9 years, `10 bps` cost, prior-day `DTB3` T-bill cash, zero leverage)

---

## 1. Plain-English Thesis

**Big Eight L1 Shield** keeps the exact same quarterly point-in-time **Top-8 Nasdaq-100 cap-weighted basket** as `Big Eight 50/50`, but adds two upgrades designed specifically for **major bear markets**:

1. **Full Bear Shield (`0%` stocks in confirmed `BEAR`):** Instead of holding `~25%–40%` stocks during a confirmed bear market via the Weather sleeve, **both halves step aside to `100%` `SGOV` T-bills**.
2. **Decoupled Fast Recovery (`EMA 20/200`):** Once inside a `BEAR`, a separate fast trigger (`EMA(20) > EMA(200)`) catches the new bull market ~2 months earlier than `EMA(50) > EMA(200) × 1.025` — with **0 failed recovery traps across 27.5 years of `QQQ` (`1999–2026`)**.

---

## 2. Exact Rules (3-State Decoupled Machine)

Evaluated after each completed `QQQ` close (`16:05 ET` or later) on the **full `1999–present` history**, executed at next trading open:

| Transition | Trigger | Meaning |
| :--- | :--- | :--- |
| **`BULL (1) → BEAR (-1)`** | `EMA(50) < EMA(200) × 0.975` | Slow, whipsaw-proof bear confirmation |
| **`BEAR (-1) → RECOVERY (2)`** | `EMA(20) > EMA(200)` *(or `BULL` if `EMA(50) > EMA(200) × 1.025`)* | Fast early bottom re-entry |
| **`RECOVERY (2) → BULL (1)`** | `EMA(50) > EMA(200)` | Graduates cleanly back to slow `BULL` |
| **`RECOVERY (2) → BEAR (-1)`** | `EMA(20) < EMA(200) × 0.985` | Fast stop-loss if recovery fails |

**Target Equity Weight (`max 100%`, remainder in `SGOV` / `BIL`):**
- In **`BULL` or `RECOVERY`:** `0.50 × min(1.0, 20% / QQQ_21d_vol) + 0.50`
- In **`BEAR`:** **`0.0%`** (`100%` `SGOV` T-bills)

**Rebalance Rule:** Trade at next open on any `BULL/RECOVERY ↔ BEAR` flip **OR** `|target - held| >= 0.08` (`8-point` deadband).

---

## 3. Backtest Results (`2011-02-01` → `2026-12-24`, `10 bps`)

| Metric | **Big Eight L1 Shield (1.0x)** | Big Eight 50/50 (1.0x) | QQQ Buy & Hold |
| :--- | :---: | :---: | :---: |
| **Ending Value (\$100k start)** | **\$1,917,974** | \$1,830,627 | \$1,371,507 |
| **CAGR** | **20.42%** | 20.07% | 17.91% |
| **Max Drawdown** | **-27.51%** | -28.16% | -35.12% |
| **Sharpe / Sortino** | **0.94 / 1.35** | 0.93 / 1.33 | 0.81 / 1.15 |
| **Calmar** | **0.74** | 0.71 | 0.51 |
| **Ulcer Index** | **8.11** | 8.60 | 8.78 |
| **Max Underwater Days** | **355** | 367 | 493 |
| **2022 Return** | **-17.02%** | -25.64% | -32.58% |
| **Trades / Turnover per yr** | **53 (`3.3/yr`) / `0.52x`** | 57 (`3.5/yr`) / `0.46x` | 1 / — |

### 27.5-Year QQQ Stress Check (`1999-04` → `2026-12`, Dot-Com + GFC + 2022)
- **`L1 Shield` on QQQ:** **`14.01%` CAGR**, **`-30.80%` MaxDD**, **`0.46` Calmar**, **`41.0 mo` Max UW**
- **`50/50` on QQQ:** `13.05%` CAGR, `-40.04%` MaxDD, `0.33` Calmar, `85.5 mo` Max UW
- **`QQQ` Buy & Hold:** `10.19%` CAGR, `-82.96%` MaxDD, `0.12` Calmar, `178.4 mo` Max UW

---

## 4. Monte Carlo & Stress Audit (`scripts/run_ema20_recovery_stress.py`, `seed=42`)

- **24-Combo Parameter Plateau (`fast_rec ∈ [15..30]`, `slow_rec ∈ [150, 200]`, `fail_band ∈ [1–2%]`):** **`23 / 24`** beat Current `50/50` on both CAGR and Calmar.
- **10,000-Path 5Y Bootstrap (`\$100k` start):** median **`\$256,508`** (`p5 = \$131,824`, `p90 = \$417,716`), median MaxDD **`-23.5%`**, median Calmar **`0.875`** (beats `50/50` in `55.7%` of paths).
- **500-Path Injected Dot-Com + GFC Crash Nightmare:** median CAGR **`11.32%`**, median MaxDD **`-37.21%`**, median UW **`53.5 mo`**, **`0.303` Calmar** — beat `50/50` in **`83.0%`** of crash paths!
- **Friction & Delay Proof:** **`20.21%` CAGR at `50 bps` cost** (`-0.25%/yr` vs `10 bps`) and **`20.55%` at `T+3` open delay**.

---

## 5. Honest Trade-Offs & Limitations

- **Sideways Chop Nightmare (`500` paths):** Underperforms `50/50` (`14.35%` vs `14.90%` CAGR; `0.420` vs `0.486` Calmar) because sitting at `0%` stocks during false-bear chops drags slightly.
- **Calendar-year rhythm:** Matches `50/50` in most normal bull years, crushes it in deep bears (**`2022: -17.0% vs -25.6%`**), and gives back a slice on violent early bounces (**`2023: +47.3% vs +54.8%`**). Beat `QQQ` in **8/16** years and `50/50` in **4/16** (mostly concentrated in major bear/recovery inflection years).
- **No 2000–2002 collapse inside the Big-8 stock sample itself** (starts `2011-02`); ADR/SpaceX share-count caveats apply.

---

## 6. Daily & Quarterly Commands
```bash
python strategies/big8_l1/backtest.py
python strategies/big8_l1/production.py --capital 100000 [--current-invested 0.85] [--prev-primary 1]
python -m pytest tests/test_big8_l1.py -v
```
