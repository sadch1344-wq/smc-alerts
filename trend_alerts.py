"""
trend_alerts.py - DAILY Donchian trend alerts (PAPER TRADING / alerts only, no orders).

Same rules as the tested baseline (trend_backtest.py): 20-day breakout entry, 10-day channel exit,
2 ATR stop, BTC ETH BNB XRP ADA LTC. The state is REPLAYED from 2022-01-01 with the exact same code
as the backtest, so live signals cannot drift from what was tested.

Telegram output (one run per new daily bar):
  1) a formatted digest (HTML) - every day
  2) ONLY on days with a new signal (ENTER / EXIT / STOP HIT): an overview picture of all coins
     and a big chart (dark) for every coin that has the signal. Quiet days = text only.

TP note: the tested strategy has no fixed take-profit. The real exit is the "Exit line"
(10-day low for longs / 10-day high for shorts). TP 2R / 3R are reference levels only.

Secrets (.env locally, GitHub Secrets in the cloud): TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

  python trend_alerts.py --dry-run     # prints the digest, saves preview_*.png, sends nothing
  python trend_alerts.py               # sends it
  options: --charts signals|all|actions|none   --theme dark|light   --force
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from trend_backtest import Params, donchian_trades

SYMBOLS = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "LTCUSDT"]
STATE = Path("trend_state.json")
REPLAY_START = "2022-01-01"
BIAS_DAYS = 100        # trend bias = close vs this many days average
BIAS_BAND = 0.03       # within +-3% of the average = neutral
BIAS_ICON = {"BULL": "🟢", "BEAR": "🔴", "NEUTRAL": "🟠"}
BIAS_WORD = {"BULL": "bullish", "BEAR": "bearish", "NEUTRAL": "neutral"}


# ------------------------------------------------------------------ utils --- #
def log(msg: str) -> None:
    print(f"[{pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d %H:%M:%S')} UTC] {msg}", flush=True)


def load_env(path: str = ".env") -> None:
    p = Path(path)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def fp(x: float) -> str:
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:,.2f}"
    return f"{x:.4f}"


def esc(x) -> str:
    return html.escape(str(x), quote=False)


def code(x) -> str:
    return f"<code>{esc(x)}</code>"


def plain(text: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", text))


# --------------------------------------------------------------- telegram --- #
def _post(method: str, data: dict, files: dict | None = None) -> bool:
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        log("ERROR: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID missing")
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/{method}", data={"chat_id": chat, **data},
                          files=files, timeout=45)
    except Exception as e:
        log(f"Telegram request failed: {e}")
        return False
    if not r.ok:
        log(f"Telegram error {r.status_code}: {r.text[:200]}")
    return r.ok


def send_text(text: str, dry_run: bool, silent: bool = False) -> bool:
    if dry_run:
        tag = "silent notification" if silent else "normal notification"
        print(f"----- DRY RUN (not sent, would be a {tag}) -----\n" + plain(text) + "\n------------------------------")
        return True
    extra = {"disable_notification": "true"} if silent else {}
    if _post("sendMessage", {"text": text, "parse_mode": "HTML", "disable_web_page_preview": "true", **extra}):
        return True
    log("HTML message failed - retrying as plain text")
    return _post("sendMessage", {"text": plain(text), **extra})


def send_photo(png: bytes, caption: str, name: str, dry_run: bool) -> bool:
    if dry_run:
        Path(f"preview_{name}.png").write_bytes(png)
        print(f"(chart saved: preview_{name}.png)")
        return True
    ok = _post("sendPhoto", {"caption": caption[:1000], "parse_mode": "HTML"}, {"photo": ("chart.png", png, "image/png")})
    return ok or _post("sendPhoto", {"caption": plain(caption)[:1000]}, {"photo": ("chart.png", png, "image/png")})


# ------------------------------------------------------------------- data --- #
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
    h_, l_, c_ = (df[k].values for k in ("high", "low", "close"))
    pc_ = np.r_[c_[0], c_[:-1]]
    tr_ = np.maximum(h_ - l_, np.maximum(np.abs(h_ - pc_), np.abs(l_ - pc_)))
    res = dict(symbol=symbol, date=last, close=close, atr=float(tr_[-p.atr_n:].mean()), stop_atr=p.stop_atr,
               long_trigger=float(df["high"].iloc[-p.entry_n:].max()),
               short_trigger=float(df["low"].iloc[-p.entry_n:].min()),
               stopped=[t for t in trades if t["exit_ts"] == last and t["reason"] == "STOP"],
               pos=None, enter=None, exit=bool(st["pending_exit"]))
    if len(df) >= BIAS_DAYS:
        sma = float(df["close"].iloc[-BIAS_DAYS:].mean())
        pct = close / sma - 1
        res["bias"] = dict(label="BULL" if pct > BIAS_BAND else "BEAR" if pct < -BIAS_BAND else "NEUTRAL",
                           pct=float(pct * 100), sma=sma)
    else:
        res["bias"] = None
    if st["pos"] != 0:
        d = st["pos"]
        lvl = float(df["low"].iloc[-p.exit_n:].min()) if d > 0 else float(df["high"].iloc[-p.exit_n:].max())
        res["pos"] = dict(dir="LONG" if d > 0 else "SHORT", since=df.index[st["entry_t"]], entry=float(st["fill"]),
                          stop=float(st["stop"]), exit_level=lvl,
                          now_r=float((close - st["fill"]) * d / (p.stop_atr * st["sig_atr"])))
    if st["pending_entry"] != 0:
        d = st["pending_entry"]
        risk = p.stop_atr * st["sig_atr"]
        res["enter"] = dict(dir="LONG" if d > 0 else "SHORT", risk=float(risk), risk_pct=float(risk / close * 100),
                            stop=float(close - d * risk), tp2=float(close + d * 2 * risk), tp3=float(close + d * 3 * risk),
                            exit_line=float(df["low"].iloc[-p.exit_n:].min() if d > 0 else df["high"].iloc[-p.exit_n:].max()))
    return res


# --------------------------------------------------------------- messages --- #
def _pct(a: float, b: float) -> str:
    return f"{(a - b) / b * 100:+.1f}%"


def is_mine(q, follow) -> bool:
    return bool(q) and q["since"] >= follow


def actionable(r: dict, follow) -> bool:
    """True when this coin has a NEW signal that concerns a position of yours."""
    return bool(r["enter"]) or bool(r["exit"] and is_mine(r["pos"], follow)) or \
        any(t["entry_ts"] >= follow for t in r["stopped"])


def bias_str(r: dict) -> str:
    b = r.get("bias")
    return "" if not b else f"{BIAS_ICON[b['label']]} {BIAS_WORD[b['label']]} ({b['pct']:+.0f}% vs 100d avg)"


def market_line(results: list) -> str:
    labels = [r["bias"]["label"] for r in results if r.get("bias")]
    n = len(labels)
    if not n:
        return ""
    bull, bear, neu = labels.count("BULL"), labels.count("BEAR"), labels.count("NEUTRAL")
    need = -(-2 * n // 3)                              # two thirds, rounded up (4 of 6)
    if bear >= need:
        icon, word, detail = "🔴", "Bearish", f"{bear} of {n} coins below the 100-day average"
    elif bull >= need:
        icon, word, detail = "🟢", "Bullish", f"{bull} of {n} coins above the 100-day average"
    else:
        icon, word, detail = "🟠", "Mixed", f"{bull} bullish • {bear} bearish • {neu} neutral"
    return f"🧭 <b>Market bias:</b> {icon} {word} ({detail})"


def headline(results: list, follow, day) -> str:
    n_sig = sum(bool(r["enter"]) for r in results)
    n_exit = sum(bool(r["exit"] and is_mine(r["pos"], follow)) for r in results)
    n_stop = sum(sum(1 for t in r["stopped"] if t["entry_ts"] >= follow) for r in results)
    items = []
    if n_sig:
        items.append(("✅", f"{n_sig} NEW SIGNAL{'S' if n_sig > 1 else ''}"))
    if n_exit:
        items.append(("🚪", f"{n_exit} EXIT{'S' if n_exit > 1 else ''}"))
    if n_stop:
        items.append(("🛑", f"{n_stop} STOP HIT{'S' if n_stop > 1 else ''}"))
    if not items:
        return f"😴 <b>TREND DAILY</b> • {day:%d %b} • nothing to do"
    text = " • ".join((f"{ic} " if i else "") + t for i, (ic, t) in enumerate(items))
    suffix = "action needed" if (n_sig or n_exit) else "log it in Excel"
    return f"{items[0][0]} <b>TREND DAILY</b> • {day:%d %b} • {text} - {suffix}"


def build_digest(results: list, errors: list, follow) -> str:
    day = max(r["date"] for r in results)
    acts, openpos, old, waiting, stale = [], [], [], [], []
    for r in results:
        s = r["symbol"]
        q = r["pos"]
        if r["enter"]:
            e = r["enter"]
            buy = e["dir"] == "LONG"
            b = r.get("bias")
            counter = bool(b) and ((buy and b["label"] == "BEAR") or (not buy and b["label"] == "BULL"))
            acts.append(
                f"{'🟢' if buy else '🔴'} <b>NEW {'BUY' if buy else 'SELL'}</b>  {code(s)}\n"
                f"   Entry: next open (ref {code(fp(r['close']))})\n"
                f"   SL: {code(fp(e['stop']))} ({_pct(e['stop'], r['close'])})\n"
                f"   TP ref: 2R {code(fp(e['tp2']))} • 3R {code(fp(e['tp3']))}\n"
                f"   Exit line: {code(fp(e['exit_line']))} (close {'below' if buy else 'above'} it = exit)"
                + (f"\n   Bias: {bias_str(r)}" if b else "")
                + ("\n   ⚠️ <b>Against bias</b> (counter-trend)" if counter else ""))
        if r["exit"] and q:
            if is_mine(q, follow):
                acts.append(
                    f"🚪 <b>EXIT</b>  {code(s)}\n"
                    f"   {q['dir']} since {q['since']:%d %b} • now <b>{q['now_r']:+.1f}R</b>\n"
                    f"   Close the position at next open")
            else:
                old.append(f"🚪 {code(s)} {q['dir']} (since {q['since']:%d %b}) closes at next open, {q['now_r']:+.1f}R")
        for t in r["stopped"]:
            if t["entry_ts"] >= follow:
                acts.append(f"🛑 <b>STOP HIT</b>  {code(s)}  {t['direction'].upper()} closed near {code(fp(t['exit']))} "
                            f"(<b>{t['r']:+.2f}R</b>)")
            else:
                old.append(f"🛑 {code(s)} {t['direction'].upper()} was stopped ({t['r']:+.2f}R)")
        if r["date"] != day:
            stale.append(f"{s} (last bar {r['date']:%d %b})")
        if q and not r["exit"]:
            long_ = q["dir"] == "LONG"
            if is_mine(q, follow):
                d_ = 1 if long_ else -1
                risk_ = abs(q["entry"] - q["stop"])
                openpos.append(f"{'🟢' if long_ else '🔴'} {code(s)} {q['dir']} <b>{q['now_r']:+.1f}R</b> | entry {code(fp(q['entry']))}\n"
                               f"   SL {code(fp(q['stop']))} • TP ref 2R {code(fp(q['entry'] + d_ * 2 * risk_))} • "
                               f"3R {code(fp(q['entry'] + d_ * 3 * risk_))}\n"
                               f"   Exit if close {'below' if long_ else 'above'} {code(fp(q['exit_level']))}"
                               + (f"\n   Bias: {bias_str(r)}" if r.get("bias") else ""))
            else:
                old.append(f"{'🟢' if long_ else '🔴'} {code(s)} {q['dir']} {q['now_r']:+.1f}R (since {q['since']:%d %b})")
        if not q and not r["enter"]:
            risk_ = r["stop_atr"] * r["atr"]
            up, dn = r["long_trigger"], r["short_trigger"]
            bs = bias_str(r)
            waiting.append(f"{code(s)} {fp(r['close'])}" + (f" • {bs}" if bs else "") + "\n"
                           f"   🟢 buy above {code(fp(up))} → SL ≈ {code(fp(up - risk_))} • TP 2R ≈ {code(fp(up + 2 * risk_))}\n"
                           f"   🔴 sell below {code(fp(dn))} → SL ≈ {code(fp(dn + risk_))} • TP 2R ≈ {code(fp(dn - 2 * risk_))}")

    out = [headline(results, follow, day), "<i>Daily candle closed • paper trading • alerts only</i>"]
    ml = market_line(results)
    if ml:
        out += ["", ml]
    if acts:
        out += ["", "\n\n".join(acts)]
    if openpos:
        out += ["", "📌 <b>Your open positions</b>"] + openpos
    if waiting:
        out += ["", "⏳ <b>Waiting</b>  (a daily close beyond a level = signal)",
                "<i>SL / TP shown are estimates if the level breaks (SL = 2 ATR, TP = reference only)</i>"] + waiting
    if old:
        out += ["", f"📎 <b>Model only</b> (opened before {follow:%d %b %Y}, not yours - ignore)"] + old
    if stale:
        out += ["", "⚠️ Old data for: " + esc(", ".join(stale))]
    if errors:
        out += ["", "⚠️ Data problem: " + esc(", ".join(errors))]
    out += ["", f"<i>Following since {follow:%d %b %Y}. Act only on NEW and EXIT lines at the top. "
                f"Bias = close vs 100-day average (±3% = neutral): information only, it does not filter signals. "
                f"Not financial advice.</i>"]
    return "\n".join(out)


def chart_caption(r: dict) -> str:
    s = r["symbol"]
    if r["enter"]:
        e = r["enter"]
        buy = e["dir"] == "LONG"
        return (f"{'🟢' if buy else '🔴'} <b>NEW {'BUY' if buy else 'SELL'} {esc(s)}</b>\n"
                f"Entry ref {code(fp(r['close']))} • SL {code(fp(e['stop']))} ({_pct(e['stop'], r['close'])})\n"
                f"TP ref 2R {code(fp(e['tp2']))} • 3R {code(fp(e['tp3']))}\nExit line {code(fp(e['exit_line']))}"
                + (f"\nBias: {bias_str(r)}" if r.get("bias") else ""))
    if r["exit"] and r["pos"]:
        q = r["pos"]
        return f"🚪 <b>EXIT {esc(s)}</b> ({q['dir']}) • now <b>{q['now_r']:+.1f}R</b>\nEntry {code(fp(q['entry']))} • close at next open"
    if r["stopped"]:
        t = r["stopped"][0]
        return f"🛑 <b>STOP HIT {esc(s)}</b> {t['direction'].upper()} • <b>{t['r']:+.2f}R</b>\nEntry {code(fp(t['entry']))} • SL {code(fp(t['stop']))}"
    return f"<b>{esc(s)}</b>"


# ------------------------------------------------------------------- main --- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="send even if this bar was already sent")
    ap.add_argument("--charts", choices=["signals", "all", "actions", "none"], default="signals",
                    help="signals (default) = charts only on days with a new signal (overview + one chart per signal) | "
                         "all = overview every day + signal charts | actions = signal charts only | none")
    ap.add_argument("--follow-from", default="2026-12-21",
                    help="date you started following the bot; positions opened earlier are shown as model-only")
    ap.add_argument("--quiet-notify", choices=["silent", "normal"], default="silent",
                    help="notification on days with nothing to do: silent (no sound) or normal")
    ap.add_argument("--theme", choices=["dark", "light"], default="dark")
    ap.add_argument("--csv-pattern", default="", help="offline test, e.g. daily_{symbol}.csv")
    a = ap.parse_args()
    load_env()

    p = Params()
    follow = pd.Timestamp(a.follow_from, tz="UTC")
    results, errors, frames = [], [], {}
    for sym in [s.strip() for s in a.symbols.split(",") if s.strip()]:
        try:
            df = fetch_daily(sym, a.csv_pattern)
            if len(df) < 100:
                raise ValueError("not enough data")
            frames[sym] = df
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

    has_signal = any(actionable(r, follow) for r in results)
    silent = (not has_signal) and a.quiet_notify == "silent"
    if not send_text(build_digest(results, errors, follow), a.dry_run, silent):
        raise SystemExit(1)
    if not a.dry_run:
        STATE.write_text(json.dumps({"last_bar": key}))      # text is out: never send this bar twice
        log(f"Digest for bar {key} sent.")

    want_charts = a.charts == "all" or (a.charts in ("signals", "actions") and has_signal)
    if want_charts:
        try:
            from trend_chart import coin_chart, overview_chart
            if a.charts in ("all", "signals"):
                try:
                    png = overview_chart([(r["symbol"], frames[r["symbol"]], r) for r in results], p, theme=a.theme)
                    send_photo(png, f"📈 <b>Overview</b> • {len(results)} coins • candle of {max(r['date'] for r in results):%d %b %Y}",
                               "overview", a.dry_run)
                except Exception as e:
                    log(f"overview chart skipped: {e}")
            for r in results:
                if actionable(r, follow):
                    try:
                        png = coin_chart(frames[r["symbol"]], r["symbol"], p, r, theme=a.theme)
                        send_photo(png, chart_caption(r), r["symbol"], a.dry_run)
                    except Exception as e:
                        log(f"{r['symbol']} chart skipped: {e}")
        except Exception as e:                         # matplotlib missing etc.: the text alert is already sent
            log(f"charts skipped: {e}")


if __name__ == "__main__":
    main()
