"""
Rebuild data/big8/quarterly_ranking.csv from point-in-time membership, share counts and prices.

  market cap at quarter-end = last close on/before the quarter-end x share count from SEC filings made on/before it
  rules: GOOG dropped (GOOGL carries all Alphabet shares); a stock needs 60+ trading days of history and a close
         within 7 days of the quarter-end to be ranked (keeps fresh IPOs out until they have a track record).

Prices for all ~180 historical members are not committed (about 80 MB). Point --prices-dir at a folder of Yahoo
CSVs (Date, Close, ...) or let --download fetch them into data/cache/yahoo_long/ (gitignored).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from scripts.big8_data import BIG8, PRICES, RANKING, members_at, sanitize_pit_shares

DEFAULT_PRICES = PROJECT_ROOT / "data" / "cache" / "yahoo_long"


def validate_ranking(r: pd.DataFrame, max_top8_weight: float = 0.45, max_qoq_ratio: float = 2.5) -> None:
    """Fail loudly if any SEC share-count or unit glitch leaks into the top ranks."""
    for qd, g in r.groupby("quarter_date"):
        top8 = g.nsmallest(8, "rank")
        if len(top8) < 8:
            raise ValueError(f"{qd}: fewer than 8 ranked stocks ({len(top8)})")
        w_max = float((top8["market_cap_bn"] / top8["market_cap_bn"].sum()).max())
        if w_max > max_top8_weight:
            sym = top8.loc[top8["market_cap_bn"].idxmax(), "symbol"]
            raise ValueError(f"{qd}: {sym} hijacks Top-8 with weight {w_max:.1%} (> {max_top8_weight:.0%})")
    rs = r.sort_values(["symbol", "quarter_date"]).copy()
    rs["prev_sh"] = rs.groupby("symbol")["shares_bn"].shift(1)
    rs["qoq"] = rs["shares_bn"] / rs["prev_sh"]
    bad = rs[(rs["rank"] <= 15) & rs["prev_sh"].notna() & ((rs["qoq"] > max_qoq_ratio) | (rs["qoq"] < 1.0 / max_qoq_ratio))]
    if not bad.empty:
        row = bad.iloc[0]
        raise ValueError(
            f"{row.quarter_date}: {row.symbol} (rank {int(row['rank'])}) QoQ shares ratio {row.qoq:.3f} "
            f"outside [{1.0/max_qoq_ratio:.2f}, {max_qoq_ratio:.2f}]"
        )


def build(prices_dir: Path, download: bool = False) -> pd.DataFrame:
    mem = json.loads((BIG8 / "nasdaq100_membership_2010_2026.json").read_text(encoding="utf-8"))
    sh_raw = pd.read_csv(BIG8 / "pit_shares_2010_2026.csv")
    sh_clean = sanitize_pit_shares(sh_raw)
    shs = sh_clean.set_index(["quarter_date", "symbol"])["shares_bn"]
    cache = {}

    def bars(s):
        p = prices_dir / f"{s}.csv"
        if not p.exists() and download:
            import yfinance as yf
            d = yf.Ticker(s).history(start="2009-06-01", auto_adjust=False, actions=True)
            if len(d) >= 50:
                d.index = d.index.tz_localize(None)
                prices_dir.mkdir(parents=True, exist_ok=True)
                d.to_csv(p)
        if not p.exists():
            return None
        x = pd.read_csv(p, index_col=0, parse_dates=True)
        x.index = x.index.strftime("%Y-%m-%d")
        return x

    rows = []
    for qd in sorted(mem):
        for s in mem[qd]:
            if s == "GOOG":
                continue
            if s not in cache:
                cache[s] = bars(s)
            b = cache[s]
            if b is None:
                continue
            bb = b[b.index <= qd]
            if len(bb) < 60 or bb.index[-1] < (pd.Timestamp(qd) - pd.Timedelta(days=7)).strftime("%Y-%m-%d"):
                continue
            n = shs.get((qd, s), np.nan)
            if np.isfinite(n):
                c = float(bb.Close.iloc[-1])
                rows.append((qd, s, round(c, 4), float(n), round(c * n, 3)))
    r = pd.DataFrame(rows, columns=["quarter_date", "symbol", "close", "shares_bn", "market_cap_bn"])
    r["rank"] = r.groupby("quarter_date")["market_cap_bn"].rank(ascending=False, method="first").astype(int)
    r = r.sort_values(["quarter_date", "rank"]).reset_index(drop=True)
    validate_ranking(r)
    return r


def patch_existing() -> pd.DataFrame:
    """Repair existing membership, pit_shares, and quarterly_ranking without requiring full 180-ticker yahoo_long."""
    rk_old = pd.read_csv(RANKING, dtype={"quarter_date": str})
    quarters = sorted(rk_old["quarter_date"].unique())

    # 1. Regenerate point-in-time membership JSON from corrected n100_changes.csv
    mem = {qd: members_at(qd) for qd in quarters}
    (BIG8 / "nasdaq100_membership_2010_2026.json").write_text(json.dumps(mem, indent=2), encoding="utf-8")

    # 2. Sanitize pit_shares_2010_2026.csv strictly causally
    sh_path = BIG8 / "pit_shares_2010_2026.csv"
    sh_raw = pd.read_csv(sh_path, dtype={"quarter_date": str})
    sh_clean = sanitize_pit_shares(sh_raw)
    sh_clean.to_csv(sh_path, index=False)
    sh_map = sh_clean.set_index(["quarter_date", "symbol"])["shares_bn"]

    # 3. Apply sanitized shares to existing ranking rows
    rk = rk_old.drop(columns=["rank"]).copy()
    rk["shares_bn"] = [
        float(sh_map.get((qd, sym), orig))
        for qd, sym, orig in zip(rk["quarter_date"], rk["symbol"], rk["shares_bn"])
    ]

    # 4. Insert restored historical members present in membership & prices/ & pit_shares (e.g. CMCSA 2010-2014)
    present = set(zip(rk["quarter_date"], rk["symbol"]))
    added = []
    px_cache: dict[str, pd.DataFrame] = {}
    for qd, syms in sorted(mem.items()):
        for sym in syms:
            if sym == "GOOG" or (qd, sym) in present:
                continue
            pfile = PRICES / f"{sym}.csv"
            if not pfile.exists() or (qd, sym) not in sh_map.index:
                continue
            if sym not in px_cache:
                px_cache[sym] = pd.read_csv(pfile, dtype={"date_str": str}).set_index("date_str").sort_index()
            px = px_cache[sym]
            bb = px[px.index <= qd]
            if len(bb) < 60 or bb.index[-1] < (pd.Timestamp(qd) - pd.Timedelta(days=7)).strftime("%Y-%m-%d"):
                continue
            c = float(bb["close"].iloc[-1])
            n = float(sh_map.loc[(qd, sym)])
            if np.isfinite(c) and np.isfinite(n) and c > 0 and n > 0:
                added.append({"quarter_date": qd, "symbol": sym, "close": round(c, 4), "shares_bn": n, "market_cap_bn": round(c * n, 3)})
    if added:
        rk = pd.concat([rk, pd.DataFrame(added)], ignore_index=True)

    # 5. Recompute market cap and ranks, then validate strictly
    rk["market_cap_bn"] = rk["close"].astype(float) * rk["shares_bn"].astype(float)
    rk["rank"] = rk.groupby("quarter_date")["market_cap_bn"].rank(ascending=False, method="first").astype(int)
    rk = rk.sort_values(["quarter_date", "rank"]).reset_index(drop=True)
    validate_ranking(rk)
    rk.to_csv(RANKING, index=False)
    print(f"patched {len(added)} restored rows; total {len(rk)} rows across {rk.quarter_date.nunique()} quarters -> {RANKING}")
    return rk


def main() -> None:
    p = argparse.ArgumentParser(description="Rebuild or patch the Big Eight quarterly ranking")
    p.add_argument("--prices-dir", type=Path, default=DEFAULT_PRICES)
    p.add_argument("--download", action="store_true", help="Download missing price files from Yahoo")
    p.add_argument("--patch-existing", action="store_true", help="Repair membership + sanitize shares on existing ranking")
    a = p.parse_args()
    if a.patch_existing:
        patch_existing()
        return
    r = build(a.prices_dir, a.download)
    r.to_csv(RANKING, index=False)
    print(f"{len(r)} rows, {r.quarter_date.nunique()} quarters -> {RANKING}")


if __name__ == "__main__":
    main()
