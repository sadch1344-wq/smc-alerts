"""
trend_alerts.py - DAILY Donchian trend alerts (PAPER TRADING / alerts only, no orders).

Same rules as the tested baseline (trend_backtest.py): 20-day breakout entry, 10-day channel exit,
2 ATR stop, BTC ETH BNB XRP ADA LTC. The state is REPLAYED from 2022-01-01 with the exact same code
as the backtest, so live signals cannot drift from what was tested.

One Telegram digest per new daily bar (UTC). Several cron runs per day are only a safety net:
trend_state.json remembers which bar was already sent.

Secrets (.env locally, GitHub Secrets in the cloud): TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

  python trend_alerts.py --dry-run          # prints the digest, sends nothing
  python trend_alerts.py                    # sends it
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from live_alerts import load_env, log, send_telegram
from trend_backtest import Params, donchian_trades

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "LTCUSDT"]
STATE = Path("trend_state.json")
REPLAY_START = "2022-01-01"


def fp(x: float) -> str:
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:,.2f}"
    return f"{x:.4f}"


def fetch_daily(symbol: str, csv_pattern: str = "") -> pd.DataFrame:
    if csv_pattern:                                   # offline testing
        from data_loader import load_csv
        df = load_csv(csv_pattern.format(symbol=symbol), rule=None)
        df = df[df.index >= pd.Timestamp(REPLAY_START, tz="UTC")]
    else:
        from data_loader import download_binance
        df = download_binance(symbol, "1d", REPLAY_START)
    now = pd.Timestamp.now(tz="UTC")
    return df[df.index + pd.Timedelta("1D") <= now]   # drop today's unfinished bar


def analyze(df: pd.DataFrame, symbol: str, p: Params) -> dict:
    trades, st = donchian_trades(df, symbol, p, live=True)
    last, close = df.index[-1], float(df["close"].iloc[-1])
    res = dict(symbol=symbol, date=last, close=close,
               long_trigger=float(df["high"].iloc[-p.entry_n:].max()),
               short_trigger=float(df["low"].iloc[-p.entry_n:].min()),
               stopped=[t for t in trades if t["exit_ts"] == last and t["reason"] == "STOP"],
               pos=None, enter=None, exit=bool(st["pending_exit"]))
    if st["pos"] != 0:
        d = st["pos"]
        lvl = (float(df["low"].iloc[-p.exit_n:].min()) if d > 0 else float(df["high"].iloc[-p.exit_n:].max()))
        res["pos"] = dict(dir="LONG" if d > 0 else "SHORT", since=df.index[st["entry_t"]], entry=float(st["fill"]),
                          stop=float(st["stop"]), exit_level=lvl,
                          now_r=float((close - st["fill"]) * d / (p.stop_atr * st["sig_atr"])))
    if st["pending_entry"] != 0:
        d = st["pending_entry"]
        risk = p.stop_atr * st["sig_atr"]
        res["enter"] = dict(dir="LONG" if d > 0 else "SHORT", risk=float(risk),
                            risk_pct=float(risk / close * 100), stop=float(close - d * risk))
    return res


def build_digest(results: list, errors: list) -> str:
    day = max(r["date"] for r in results)
    actions, info, openpos, waiting = [], [], [], []
    for r in results:
        s = r["symbol"]
        if r["enter"]:
            e = r["enter"]
            actions.append(f"ENTER {e['dir']} {s}: ref close {fp(r['close'])} | stop distance {fp(e['risk'])} "
                           f"({e['risk_pct']:.1f}%) | indicative stop {fp(e['stop'])}")
        if r["exit"] and r["pos"]:
            q = r["pos"]
            actions.append(f"EXIT {s} ({q['dir']} since {q['since']:%Y-%m-%d}, now {q['now_r']:+.1f}R)")
        for t in r["stopped"]:
            info.append(f"STOP HIT {s} {t['direction'].upper()} -> closed near {fp(t['exit'])} ({t['r']:+.2f}R)")
        if r["date"] != day:
            info.append(f"{s}: stale data (last bar {r['date']:%Y-%m-%d})")
        if r["pos"] and not r["exit"]:
            q = r["pos"]
            openpos.append(f"{s} {q['dir']} since {q['since']:%Y-%m-%d} | entry ~{fp(q['entry'])} | stop {fp(q['stop'])} | "
                           f"exit if close {'<' if q['dir'] == 'LONG' else '>'} {fp(q['exit_level'])} | now {q['now_r']:+.1f}R")
        if not r["pos"] and not r["enter"]:
            waiting.append(f"{s} {fp(r['close'])} | buy if close > {fp(r['long_trigger'])} | sell if close < {fp(r['short_trigger'])}")

    out = [f"TREND DAILY - bar close {day:%Y-%m-%d} UTC (paper trading, alerts only)", ""]
    out.append("ACTIONS at today's open:" if actions else "No new entries or exits today.")
    out += [f" - {a}" for a in actions]
    if info:
        out += ["", "INFO:"] + [f" - {i}" for i in info]
    if openpos:
        out += ["", "OPEN (model) POSITIONS:"] + [f" - {o}" for o in openpos]
    if waiting:
        out += ["", "WAITING (levels for tomorrow's close):"] + [f" - {w}" for w in waiting]
    if errors:
        out += ["", "DATA PROBLEMS: " + ", ".join(errors)]
    out += ["", "Model positions may have started before you did: only act on ENTER/EXIT lines.",
            "Alert only - not financial advice."]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="send even if this bar was already sent")
    ap.add_argument("--csv-pattern", default="", help="offline test, e.g. daily_{symbol}.csv")
    a = ap.parse_args()
    load_env()

    p = Params()
    results, errors = [], []
    for sym in [s.strip() for s in a.symbols.split(",") if s.strip()]:
        try:
            df = fetch_daily(sym, a.csv_pattern)
            if len(df) < 100:
                raise ValueError("not enough data")
            results.append(analyze(df, sym, p))
        except Exception as e:
            log(f"{sym}: failed: {e}")
            errors.append(sym)
    if not results:
        log("No data for any symbol - nothing sent.")
        raise SystemExit(1)

    key = f"{max(r['date'] for r in results):%Y-%m-%d}"
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if state.get("last_bar") == key and not a.force:
        log(f"Digest for bar {key} was already sent - skipping.")
        return
    ok = send_telegram(build_digest(results, errors), a.dry_run)
    if ok and not a.dry_run:
        STATE.write_text(json.dumps({"last_bar": key}))
        log(f"Digest for bar {key} sent.")
    elif not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
