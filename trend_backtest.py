"""
trend_backtest.py - Donchian trend-following BASELINE.

RULES ARE FIXED IN ADVANCE (classic Turtle "system 1" numbers). DO NOT TUNE THEM
after seeing results - that is exactly how fake edges are created.

  Data        : Binance daily bars, BTC ETH BNB XRP ADA LTC (USDT), 2020-01-01 -> today
  Long entry  : close > highest HIGH of the previous 20 bars  -> buy at NEXT open
  Short entry : close < lowest LOW  of the previous 20 bars   -> sell at NEXT open
  Initial stop: 2 x ATR(20) from the fill price (this distance = 1R)
  Exit        : close breaks the opposite 10-bar channel -> exit at NEXT open,
                or the stop is hit (intrabar; gap opens fill at the open)
  Costs       : 0.06% per side (fee + slippage), same as the SMC test

  PASS CRITERIA (decided before seeing any result):
     1) at least 200 trades
     2) net expectancy >= +0.15 R per trade
     3) expectancy > 0 in BOTH 2020-2023 and 2024-onward

Usage:   python trend_backtest.py
         (first run downloads daily data and caches it as daily_<SYMBOL>.csv)
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "LTCUSDT"]


@dataclass
class Params:
    entry_n: int = 20
    exit_n: int = 10
    atr_n: int = 20
    stop_atr: float = 2.0
    cost: float = 0.0006
    allow_short: bool = True


# ------------------------------------------------------------------- data --- #
def get_daily(symbol: str, start: str, end: str = "") -> pd.DataFrame:
    cache = f"daily_{symbol}.csv" if start == "2020-01-01" else f"daily_{symbol}_{start}.csv"
    if os.path.exists(cache):
        from data_loader import load_csv
        df = load_csv(cache, rule=None)
    else:
        from data_loader import download_binance
        df = download_binance(symbol, "1d", start, None, cache)
    now = pd.Timestamp.now(tz="UTC")
    df = df[df.index + pd.Timedelta("1D") <= now]            # drop today's unfinished bar
    if end:
        df = df[df.index <= pd.Timestamp(end, tz="UTC")]
    return df


# --------------------------------------------------------------- strategy --- #
def donchian_trades(df: pd.DataFrame, symbol: str, p: Params, live: bool = False):
    """live=True: do not force-close the open trade on the last bar; return (trades, state) instead."""
    o, h, l, c = (df[k].values for k in ("open", "high", "low", "close"))
    n = len(df)
    pc = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - l, np.maximum(np.abs(h - pc), np.abs(l - pc)))
    atr = pd.Series(tr).rolling(p.atr_n).mean().values
    hh = pd.Series(h).rolling(p.entry_n).max().shift(1).values      # previous N highs (excludes today)
    ll = pd.Series(l).rolling(p.entry_n).min().shift(1).values
    xl = pd.Series(l).rolling(p.exit_n).min().shift(1).values
    xh = pd.Series(h).rolling(p.exit_n).max().shift(1).values

    trades: List[dict] = []
    pos = 0                     # +1 long, -1 short, 0 flat
    pending_entry = 0
    pending_exit = False
    sig_atr = fill = stop = 0.0
    entry_t = 0
    start = max(p.entry_n, p.atr_n) + 1

    def close_trade(t: int, px: float, reason: str) -> None:
        nonlocal pos
        exit_net = px * (1 - pos * p.cost)
        r = (exit_net - fill) * pos / (p.stop_atr * sig_atr)
        trades.append(dict(symbol=symbol, direction="buy" if pos > 0 else "sell",
                           entry_ts=df.index[entry_t], exit_ts=df.index[t], entry=fill, exit=exit_net,
                           r=float(r), reason=reason, bars=t - entry_t,
                           risk=p.stop_atr * sig_atr, stop=stop))
        pos = 0

    for t in range(start, n):
        if pending_exit and pos != 0:                       # exit at this bar's open
            close_trade(t, o[t], "CHANNEL")
            pending_exit = False
        if pending_entry != 0 and pos == 0:                 # entry at this bar's open
            pos = pending_entry
            fill = o[t] * (1 + pos * p.cost)
            stop = fill - pos * p.stop_atr * sig_atr
            entry_t = t
            pending_entry = 0
        if pos != 0:                                        # stop, intrabar
            if pos > 0 and l[t] <= stop:
                close_trade(t, stop if o[t] > stop else o[t], "STOP")
            elif pos < 0 and h[t] >= stop:
                close_trade(t, stop if o[t] < stop else o[t], "STOP")
        if t == n - 1 and not live:
            if pos != 0:
                close_trade(t, c[t], "END")                 # still open: mark-to-market
            break
        # decisions at this bar's CLOSE (executed next bar)
        if pos != 0:
            if (pos > 0 and c[t] < xl[t]) or (pos < 0 and c[t] > xh[t]):
                pending_exit = True
        elif pending_entry == 0 and not np.isnan(atr[t]):
            if c[t] > hh[t]:
                pending_entry, sig_atr = 1, atr[t]
            elif p.allow_short and c[t] < ll[t]:
                pending_entry, sig_atr = -1, atr[t]
    if live:
        return trades, dict(pos=pos, fill=fill, stop=stop, entry_t=entry_t, sig_atr=sig_atr,
                            pending_entry=pending_entry, pending_exit=pending_exit)
    return trades


# ---------------------------------------------------------------- reports --- #
def summarize(t: pd.DataFrame) -> dict:
    if len(t) == 0:
        return {"trades": 0}
    r = t["r"].values
    wins, losses = r[r > 0], r[r <= 0]
    se = r.std(ddof=1) / np.sqrt(len(r)) if len(r) > 1 else float("nan")
    return {
        "trades": len(r),
        "win_%": round(100 * len(wins) / len(r), 1),
        "avg_R": round(r.mean(), 3),
        "95%_range": f"{r.mean() - 1.96 * se:+.2f} .. {r.mean() + 1.96 * se:+.2f}",
        "avg_win_R": round(wins.mean(), 2) if len(wins) else 0,
        "avg_loss_R": round(losses.mean(), 2) if len(losses) else 0,
        "profit_factor": round(wins.sum() / abs(losses.sum()), 2) if len(losses) and losses.sum() != 0 else float("inf"),
        "total_R": round(r.sum(), 1),
    }


def show(title: str, t: pd.DataFrame) -> None:
    print(f"\n== {title} ==")
    for k, v in summarize(t).items():
        print(f"  {k:14s} {v}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="", help="optional last date, e.g. 2019-12-31")
    ap.add_argument("--split-year", type=int, default=2023, help="period A = entries up to this year")
    ap.add_argument("--min-trades", type=int, default=200)
    ap.add_argument("--min-exp", type=float, default=0.15)
    ap.add_argument("--no-short", action="store_true")
    ap.add_argument("--risk-pct", type=float, default=0.5, help="% risked per trade for the equity estimate")
    a = ap.parse_args()
    p = Params(allow_short=not a.no_short)

    rows: List[dict] = []
    print("Buy & hold reference (not a target, just context):")
    for sym in [s.strip() for s in a.symbols.split(",") if s.strip()]:
        df = get_daily(sym, a.start, a.end)
        if len(df) < 60:
            print(f"  {sym:8s} not enough data in this range, skipped")
            continue
        print(f"  {sym:8s} {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}  "
              f"{(df['close'].iloc[-1] / df['open'].iloc[0] - 1) * 100:+8.0f}%   ({len(df)} daily bars)")
        rows += donchian_trades(df, sym, p)

    t = pd.DataFrame(rows).sort_values("exit_ts").reset_index(drop=True)
    if t.empty:
        print("No trades.")
        return
    t["year"] = pd.to_datetime(t["entry_ts"]).dt.year
    t.to_csv(f"trend_trades_{a.start}.csv", index=False)

    show("ALL TRADES (long + short, all coins)", t)
    early, late = t[t["year"] <= a.split_year], t[t["year"] > a.split_year]
    show(f"PERIOD A: entries up to {a.split_year}", early)
    show(f"PERIOD B: entries after {a.split_year}", late)

    print("\n-- by direction --")
    print(t.groupby("direction")["r"].agg(["count", "mean", "sum"]).round(3).to_string())
    print("\n-- by coin --")
    print(t.groupby("symbol")["r"].agg(["count", "mean", "sum"]).round(3).to_string())
    print("\n-- by year --")
    print(t.groupby("year")["r"].agg(["count", "mean", "sum"]).round(3).to_string())

    eq = np.cumprod(1 + t["r"].values * a.risk_pct / 100)
    dd = (eq / np.maximum.accumulate(eq) - 1).min() * 100
    print(f"\nApprox. equity at {a.risk_pct}% risk/trade: {(eq[-1] - 1) * 100:+.1f}%, max drawdown {dd:.1f}% "
          f"(rough: ignores overlapping positions)")

    # pre-registered verdict
    m_all, m_a, m_b = t["r"].mean(), early["r"].mean() if len(early) else np.nan, late["r"].mean() if len(late) else np.nan
    c1, c2, c3 = len(t) >= a.min_trades, m_all >= a.min_exp, (m_a > 0 and m_b > 0)
    print("\n== PRE-REGISTERED CRITERIA ==")
    print(f"  1) enough trades            : {'PASS' if c1 else 'FAIL'}  ({len(t)}, need {a.min_trades})")
    print(f"  2) expectancy high enough   : {'PASS' if c2 else 'FAIL'}  ({m_all:+.3f}R, need {a.min_exp:+.2f}R)")
    print(f"  3) positive in both periods : {'PASS' if c3 else 'FAIL'}  (A {m_a:+.3f}R, B {m_b:+.3f}R)")
    print("  OVERALL:", "PASS (still only a backtest!)" if (c1 and c2 and c3) else "FAIL - do not trade; do not tune to make it pass")


if __name__ == "__main__":
    main()
