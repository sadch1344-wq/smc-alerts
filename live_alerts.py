"""
live_alerts.py - SIGNAL ALERTS ONLY. This script never places orders.

Every 15m bar close it:
  1) fetches the latest closed 15m bars (Binance public API, or MT5 terminal for forex),
  2) runs the SMC strategy (smc_agent_skeleton.run),
  3) if a NEW signal appeared on the latest bar(s), sends it to Telegram once (de-duplicated).

Secrets go in a file named ".env" next to this script (never share it):
    TELEGRAM_BOT_TOKEN=123456:ABC...
    TELEGRAM_CHAT_ID=123456789

Examples:
    python live_alerts.py --test                                   # sends a test message
    python live_alerts.py --once --dry-run --symbols BTCUSDT       # one scan, prints instead of sending
    python live_alerts.py --symbols BTCUSDT,ETHUSDT                # run forever (Binance)
    python live_alerts.py --source mt5 --symbols EURUSD,XAUUSD     # forex via MT5 terminal
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests

from smc_agent_skeleton import Config, Signal, run

STATE_FILE = Path("sent_signals.json")
TF = pd.Timedelta("15min")


# ------------------------------------------------------------------ utils --- #
def log(msg: str) -> None:
    print(f"[{pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M:%S')} UTC] {msg}", flush=True)


def load_env(path: str = ".env") -> None:
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def send_telegram(text: str, dry_run: bool = False, photo: Optional[bytes] = None) -> bool:
    """Sends text, or a chart photo with the text as caption (falls back to text-only)."""
    if dry_run:
        print("----- DRY RUN (not sent) -----\n" + text)
        if photo:
            Path("dry_run_chart.png").write_bytes(photo)
            print("(chart image saved to dry_run_chart.png)")
        print("------------------------------")
        return True
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        log("ERROR: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing (.env file?)")
        return False
    base = f"https://api.telegram.org/bot{token}"
    try:
        if photo:
            caption_ok = len(text) <= 1000          # Telegram caption limit is 1024
            r = requests.post(f"{base}/sendPhoto",
                              data={"chat_id": chat, **({"caption": text} if caption_ok else {})},
                              files={"photo": ("chart.png", photo, "image/png")}, timeout=40)
            if r.ok:
                if caption_ok:
                    return True
                return requests.post(f"{base}/sendMessage", data={"chat_id": chat, "text": text}, timeout=20).ok
            log(f"sendPhoto failed ({r.status_code}), sending text only")
        r = requests.post(f"{base}/sendMessage", data={"chat_id": chat, "text": text}, timeout=20)
        if not r.ok:
            log(f"Telegram error {r.status_code}: {r.text[:200]}")
        return r.ok
    except Exception as e:  # network problem etc.
        log(f"Telegram send failed: {e}")
        return False


def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:
        return {}


def save_state(state: dict) -> None:
    keys = list(state)[-500:]
    STATE_FILE.write_text(json.dumps({k: state[k] for k in keys}))


# ------------------------------------------------------------------- data --- #
def fetch(source: str, symbol: str, lookback_days: int) -> pd.DataFrame:
    """Latest 15m bars, CLOSED bars only (the forming bar is dropped)."""
    if source == "binance":
        from data_loader import download_binance
        now = pd.Timestamp.now(tz="UTC")
        start = (now - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d %H:%M")
        df = download_binance(symbol, "15m", start)
        return df[df.index + TF <= now]
    from data_loader import load_mt5
    df = load_mt5(symbol, "M15", n_bars=lookback_days * 96 + 50)
    return df.iloc[:-1]          # last MT5 bar is still forming


# --------------------------------------------------------------- scanning --- #
def format_signal(sig: Signal, symbol: str, cfg: Config) -> str:
    risk_pct = abs(sig.entry - sig.stop) / sig.entry * 100
    z = sig.zone
    return (
        f"SMC SIGNAL (alert only)\n"
        f"{symbol}  {sig.direction.upper()}  |  15m\n"
        f"Signal bar close: {sig.ts + TF:%Y-%m-%d %H:%M} UTC\n"
        f"Entry ref: {sig.entry:.5g}  (market, next bar open)\n"
        f"Stop: {sig.stop:.5g}  (risk {risk_pct:.2f}%)\n"
        f"Target: {sig.target:.5g}  ({cfg.rr:g}R)\n"
        f"Swept level: {sig.swept_level:.5g}\n"
        f"Zone: {z.bottom:.5g} - {z.top:.5g}  | score {z.score:g}\n"
        f"Notes: {', '.join(z.notes) or '-'}\n\n"
        f"Alert only - check the chart before acting. Not financial advice."
    )


def scan(df: pd.DataFrame, symbol: str, directions: List[str], state: dict,
         dry_run: bool, max_age_bars: int = 2, rr: float = 2.0, with_chart: bool = True) -> int:
    """Run strategy on df; send alerts for fresh, not-yet-sent signals. Returns number sent."""
    sent = 0
    newest_allowed = df.index[-1] - (max_age_bars - 1) * TF
    for d in directions:
        cfg = Config(direction=d, rr=rr)
        for sig in run(df, cfg):
            if sig.ts < newest_allowed:
                continue
            key = f"{symbol}|{sig.direction}|{sig.ts.isoformat()}"
            if key in state:
                continue
            photo = None
            if with_chart:
                try:
                    from chart_image import make_chart
                    photo = make_chart(df, sig, symbol)
                except Exception as e:      # chart problems must never block the alert
                    log(f"chart skipped: {e}")
            if send_telegram(format_signal(sig, symbol, cfg), dry_run, photo):
                state[key] = 1
                sent += 1
                log(f"ALERT sent: {key}")
    return sent


def seconds_until_next_bar(delay: int = 20) -> float:
    now = pd.Timestamp.now(tz="UTC")
    nxt = now.ceil("15min")
    if nxt == now:
        nxt += TF
    return (nxt - now).total_seconds() + delay   # small delay so the exchange has closed the bar


# ------------------------------------------------------------------- main --- #
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["binance", "mt5"], default="binance")
    p.add_argument("--symbols", default="BTCUSDT")
    p.add_argument("--direction", choices=["buy", "sell", "both"], default="buy")
    p.add_argument("--rr", type=float, default=2.0)
    p.add_argument("--lookback-days", type=int, default=50)
    p.add_argument("--max-age-bars", type=int, default=2, help="accept signals up to N bars old (use 3 on cloud cron)")
    p.add_argument("--no-chart", action="store_true", help="send text only (no chart image)")
    p.add_argument("--once", action="store_true", help="scan one time and exit")
    p.add_argument("--dry-run", action="store_true", help="print alerts instead of sending")
    p.add_argument("--test", action="store_true", help="send a Telegram test message and exit")
    a = p.parse_args()

    load_env()
    if a.test:
        ok = send_telegram("Test: SMC alert bot is connected. (alert only, no trading)", a.dry_run)
        log("Test message sent." if ok else "Test FAILED - check token / chat id.")
        return

    symbols = [s.strip() for s in a.symbols.split(",") if s.strip()]
    dirs = ["buy", "sell"] if a.direction == "both" else [a.direction]
    state, fails = load_state(), {s: 0 for s in symbols}
    log(f"Started: {a.source} {symbols} {dirs} (ALERTS ONLY, no execution)")
    if not a.once:
        send_telegram(f"SMC scanner started: {', '.join(symbols)} ({a.source}). Alerts only.", a.dry_run)

    first = True
    while True:
        if not first:
            time.sleep(seconds_until_next_bar())
        first = False
        for sym in symbols:
            try:
                df = fetch(a.source, sym, a.lookback_days)
                n = scan(df, sym, dirs, state, a.dry_run, max_age_bars=a.max_age_bars, rr=a.rr,
                          with_chart=not a.no_chart)
                save_state(state)
                fails[sym] = 0
                log(f"{sym}: scanned {len(df)} bars, last closed {df.index[-1]:%Y-%m-%d %H:%M}, new alerts: {n}")
            except Exception as e:
                fails[sym] += 1
                log(f"{sym}: scan error ({fails[sym]}): {e}")
                if fails[sym] == 3:   # tell the user once, not every cycle
                    send_telegram(f"SMC scanner: {sym} failing repeatedly: {e}", a.dry_run)
        if a.once:
            break


if __name__ == "__main__":
    main()
