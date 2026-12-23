"""
trend_chart.py - candle charts for the daily trend alerts (Telegram images).
  coin_chart(...)     one coin, big: channel, entry / SL / TP / exit-line with NUMBERS and an info box
  overview_chart(...) all coins as small panels in one image (numbers in every panel)
Needs: pip install matplotlib

About "TP": the tested strategy has NO fixed take-profit. The real exit is when a daily close
breaks the 10-day exit line (it trails the price). TP 2R / TP 3R are reference levels only.
"""
from __future__ import annotations

import io

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

THEMES = {
    "dark": dict(BG="#131722", FG="#d1d4dc", GRID="#2a2e39", MUTED="#787b86",
                 UP="#26a69a", DOWN="#ef5350", BLUE="#4c8bf5", ORANGE="#ff9800", GREY="#9aa0a6"),
    "light": dict(BG="#ffffff", FG="#1f2937", GRID="#e5e7eb", MUTED="#6b7280",
                  UP="#16a34a", DOWN="#dc2626", BLUE="#2563eb", ORANGE="#ea580c", GREY="#9ca3af"),
}
BG = FG = GRID = MUTED = UP = DOWN = BLUE = ORANGE = GREY = ""
BOX: dict = {}


def set_theme(name: str = "dark") -> None:
    globals().update(THEMES[name])
    globals()["BOX"] = dict(facecolor=THEMES[name]["BG"], edgecolor="none", alpha=0.88, pad=1.5)


set_theme("dark")


def _fp(x: float) -> str:
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    if abs(x) >= 10:
        return f"{x:,.2f}"
    return f"{x:.4f}"


def _channels(df, p):
    return {
        "hh": df["high"].rolling(p.entry_n).max().shift(1),
        "ll": df["low"].rolling(p.entry_n).min().shift(1),
        "xl": df["low"].rolling(p.exit_n).min().shift(1),
        "xh": df["high"].rolling(p.exit_n).max().shift(1),
    }


def _candles(ax, w, width=0.62, lw=1.0):
    x = np.arange(len(w))
    o, h, l, c = (w[k].values for k in ("open", "high", "low", "close"))
    col = np.where(c >= o, UP, DOWN)
    ax.vlines(x, l, h, colors=col, linewidth=lw, zorder=3)
    tiny = (h.max() - l.min()) * 0.002
    ax.bar(x, np.maximum(np.abs(c - o), tiny), bottom=np.minimum(o, c), width=width, color=col, zorder=4)


def _style(ax, w, xr, ylo, yhi, small=False):
    ax.set_facecolor(BG)
    ax.set_xlim(-1, xr + 0.6)
    ax.set_ylim(ylo, yhi)
    n = len(w)
    ticks = np.linspace(0, n - 1, 4 if small else 6).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([w.index[t].strftime("%d %b") for t in ticks], color=MUTED, fontsize=7 if small else 8)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", colors=MUTED, labelsize=7 if small else 8)
    ax.tick_params(axis="x", colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(GRID)
    if not small:
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: _fp(v)))


def _status(res):
    """(label, colour, kind) used for the badge."""
    if res["enter"]:
        d = res["enter"]["dir"]
        return (f"{'BUY' if d == 'LONG' else 'SELL'} SIGNAL", UP if d == "LONG" else DOWN, "ENTER")
    if res["exit"]:
        return ("EXIT SIGNAL", ORANGE, "EXIT")
    if res["stopped"]:
        return ("STOP HIT", DOWN, "STOP")
    if res["pos"]:
        q = res["pos"]
        return (f"{q['dir']} {q['now_r']:+.1f}R", UP if q["dir"] == "LONG" else DOWN, "POS")
    return ("WAITING", GREY, "WAIT")


def _idx(w, ts):
    return max(w.index.get_indexer([ts])[0], 0)


def trade_levels(res, df, p):
    """All numbers of the trade in one dict (or None when there is no trade to show)."""
    close = float(df["close"].iloc[-1])
    if res["enter"]:
        e = res["enter"]
        d = 1 if e["dir"] == "LONG" else -1
        ex = float(df["low"].iloc[-p.exit_n:].min() if d > 0 else df["high"].iloc[-p.exit_n:].max())
        return dict(kind="ENTER", d=d, name="Entry (ref)", entry=close, sl=e["stop"], risk=e["risk"], ex=ex, close=close)
    if res["pos"]:
        q = res["pos"]
        d = 1 if q["dir"] == "LONG" else -1
        return dict(kind="EXIT" if res["exit"] else "POS", d=d, name="Entry", entry=q["entry"], sl=q["stop"],
                    risk=abs(q["entry"] - q["stop"]), ex=q["exit_level"], close=close, now_r=q["now_r"], since=q["since"])
    if res["stopped"]:
        t = res["stopped"][0]
        d = 1 if t["direction"] == "buy" else -1
        return dict(kind="STOP", d=d, name="Entry", entry=t["entry"], sl=t["stop"], risk=t["risk"], ex=None, close=close, r=t["r"])
    return None


def level_rows(lv):
    """[(name, price, extra text)] - the numeric table shown on the chart."""
    d, e, risk = lv["d"], lv["entry"], lv["risk"]
    pct = lambda v: f"{(v - e) / e * 100:+.1f}%"          # noqa: E731
    rows = [(lv["name"], e, ""), ("SL", lv["sl"], pct(lv["sl"]))]
    if lv["kind"] != "STOP":
        rows += [("TP 2R (ref)", e + d * 2 * risk, pct(e + d * 2 * risk)),
                 ("TP 3R (ref)", e + d * 3 * risk, pct(e + d * 3 * risk))]
    if lv["ex"] is not None:
        rows.append(("Exit line", lv["ex"], f"{'10d low' if d > 0 else '10d high'}"))
    return rows


def coin_chart(df, symbol: str, p, res: dict, bars: int = 100, theme: str = "dark", watermark: str = "") -> bytes:
    set_theme(theme)
    ch = _channels(df, p)
    w = df.iloc[-bars:]
    c = {k: v.iloc[-bars:].values for k, v in ch.items()}
    n = len(w)
    x = np.arange(n)
    xr = n - 1 + 11
    label, colour, kind = _status(res)
    close = float(w["close"].iloc[-1])
    lv = trade_levels(res, df, p)

    levels = [w["low"].min(), w["high"].max()]
    if lv:
        levels += [lv["entry"], lv["sl"]]
        if lv["kind"] != "STOP":
            levels += [lv["entry"] + lv["d"] * 3 * lv["risk"]]
    lo, hi = min(levels), max(levels)
    pad = (hi - lo) * 0.07
    ylo, yhi = lo - pad, hi + pad

    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=110)
    fig.patch.set_facecolor(BG)
    ax.fill_between(x, c["ll"], c["hh"], color=BLUE, alpha=0.06, linewidth=0, zorder=1)
    ax.plot(x, c["hh"], color=BLUE, linewidth=1, alpha=0.85, zorder=2)
    ax.plot(x, c["ll"], color=BLUE, linewidth=1, alpha=0.85, zorder=2)
    _candles(ax, w)

    def right_label(y, text, col):
        ax.text(xr, y, text, color=col, fontsize=8.5, fontweight="bold", ha="right", va="bottom", bbox=BOX, zorder=7)

    def corner_note(text, price, col):
        top = price <= (ylo + yhi) / 2
        ax.text(0.985, 0.95 if top else 0.05, text, transform=ax.transAxes, ha="right", va="top" if top else "bottom",
                color=col, fontsize=9.5, fontweight="bold", bbox=BOX, zorder=9)

    handles = [Line2D([0], [0], color=BLUE, lw=1.2, label="20-day high / low (entry channel)"),
               Line2D([0], [0], color=DOWN, lw=1.4, linestyle="--", label="SL"),
               Line2D([0], [0], color=UP, lw=1.2, linestyle=":", label="TP reference (2R / 3R)")]

    if lv:
        d, e, risk = lv["d"], lv["entry"], lv["risk"]
        start = _idx(w, lv["since"]) if lv["kind"] in ("POS", "EXIT") else (
            _idx(w, res["stopped"][0]["entry_ts"]) if lv["kind"] == "STOP" else n - 1)
        end = n - 1 if lv["kind"] == "STOP" else xr
        ax.hlines(e, start, end, colors=FG, linestyles=":", linewidth=1, zorder=2)
        ax.hlines(lv["sl"], start, end, colors=DOWN, linestyles="--", linewidth=1.4, zorder=2)
        right_label(e, f"{lv['name']} {_fp(e)}", FG)
        right_label(lv["sl"], f"SL {_fp(lv['sl'])}", DOWN)
        if lv["kind"] != "STOP":
            for k in (2, 3):
                y = e + d * k * risk
                ax.hlines(y, start, xr, colors=UP, linestyles=":", linewidth=1, alpha=0.9, zorder=2)
                right_label(y, f"TP {k}R {_fp(y)}", UP)
            exit_line = c["xl"] if d > 0 else c["xh"]
            ax.plot(x, exit_line, color=ORANGE, linewidth=1.2, linestyle=":", zorder=2)
            handles.append(Line2D([0], [0], color=ORANGE, lw=1.4, linestyle=":", label=f"Exit line (10-day {'low' if d > 0 else 'high'})"))
        if lv["kind"] != "ENTER":
            ax.scatter([start], [e], marker="^" if d > 0 else "v", s=110, color=UP if d > 0 else DOWN,
                       edgecolors="white", linewidths=0.8, zorder=8)
        if lv["kind"] == "ENTER":
            ax.axvspan(n - 1.5, n - 0.5, color=UP if d > 0 else DOWN, alpha=0.18, zorder=1)
            corner_note(f"{'BUY' if d > 0 else 'SELL'} SIGNAL: close broke the 20-day {'high' if d > 0 else 'low'}",
                        close, UP if d > 0 else DOWN)
        elif lv["kind"] == "EXIT":
            ax.axvspan(n - 1.5, n - 0.5, color=ORANGE, alpha=0.2, zorder=1)
            corner_note(f"EXIT SIGNAL: close broke the 10-day {'low' if d > 0 else 'high'} - close at next open", close, ORANGE)
        elif lv["kind"] == "STOP":
            ax.scatter([n - 1], [lv["sl"]], marker="X", s=160, color=DOWN, edgecolors="white", linewidths=0.8, zorder=9)
            ax.axvspan(n - 1.5, n - 0.5, color=DOWN, alpha=0.18, zorder=1)
            corner_note(f"STOP HIT ({lv['r']:+.2f}R) - position closed", lv["sl"], DOWN)

        # numeric table (top-left)
        head = {"ENTER": f"{'BUY' if d > 0 else 'SELL'} {symbol}", "EXIT": f"EXIT {symbol} ({'LONG' if d > 0 else 'SHORT'})",
                "POS": f"{'LONG' if d > 0 else 'SHORT'} {symbol}", "STOP": f"STOP HIT {symbol}"}[lv["kind"]]
        lines = [head]
        for name, price, extra in level_rows(lv):
            lines.append(f"{name:<12}{_fp(price):>11}  {extra}")
        if lv["kind"] in ("POS", "EXIT"):
            lines.append(f"{'Now':<12}{_fp(close):>11}  {lv['now_r']:+.1f}R")
        ax.text(0.012, 0.975, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", family="monospace",
                fontsize=8.6, color=FG, zorder=10,
                bbox=dict(facecolor=BG, edgecolor=GRID, alpha=0.93, boxstyle="round,pad=0.5"))

    ax.legend(handles=handles, loc="lower left", fontsize=7.5, facecolor=BG, edgecolor=GRID, labelcolor=MUTED, framealpha=0.9)
    _style(ax, w, xr, ylo, yhi)

    fig.text(0.015, 0.955, symbol, color=FG, fontsize=15, fontweight="bold", ha="left", va="center")
    fig.text(0.015, 0.917, f"Daily  |  candle of {w.index[-1]:%d %b %Y}  |  alert only", color=MUTED, fontsize=8.5, ha="left", va="center")
    fig.text(0.985, 0.94, f" {label} ", color="white", fontsize=11, fontweight="bold", ha="right", va="center",
             bbox=dict(facecolor=colour, edgecolor="none", boxstyle="round,pad=0.45"))
    fig.subplots_adjust(left=0.02, right=0.93, top=0.88, bottom=0.07)
    if watermark:
        fig.text(0.5, 0.5, watermark, color=MUTED, alpha=0.13, fontsize=70, fontweight="bold", ha="center", va="center", rotation=20)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()


def overview_chart(items: list, p, bars: int = 70, theme: str = "dark", watermark: str = "") -> bytes:
    """items = [(symbol, df, res), ...]  ->  3-column panel picture, numbers in every panel."""
    set_theme(theme)
    cols = 3
    rows = int(np.ceil(len(items) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(12.5, 3.7 * rows), dpi=100)
    fig.patch.set_facecolor(BG)
    axs = np.atleast_1d(axs).ravel()
    for ax in axs[len(items):]:
        ax.axis("off")
    for ax, (symbol, df, res) in zip(axs, items):
        ch = _channels(df, p)
        w = df.iloc[-bars:]
        c = {k: v.iloc[-bars:].values for k, v in ch.items()}
        n = len(w)
        x = np.arange(n)
        label, colour, kind = _status(res)
        xr = n - 1 + 3
        lv = trade_levels(res, df, p)
        levels = [w["low"].min(), w["high"].max()]
        if lv:
            levels += [lv["sl"], lv["entry"]]
        lo, hi = min(levels), max(levels)
        pad = (hi - lo) * 0.06
        ax.fill_between(x, c["ll"], c["hh"], color=BLUE, alpha=0.06, linewidth=0)
        ax.plot(x, c["hh"], color=BLUE, linewidth=0.8, alpha=0.8)
        ax.plot(x, c["ll"], color=BLUE, linewidth=0.8, alpha=0.8)
        _candles(ax, w, width=0.7, lw=0.8)
        if lv:
            d = lv["d"]
            start = _idx(w, lv["since"]) if lv["kind"] in ("POS", "EXIT") else (n - 1 if lv["kind"] == "ENTER" else n - 6)
            ax.hlines(lv["sl"], start, xr, colors=DOWN, linestyles="--", linewidth=1.1)
            ax.hlines(lv["entry"], start, xr, colors=FG, linestyles=":", linewidth=0.9)
            if lv["kind"] in ("POS", "EXIT"):
                ax.scatter([start], [lv["entry"]], marker="^" if d > 0 else "v", s=45, color=UP if d > 0 else DOWN,
                           edgecolors="white", linewidths=0.6, zorder=8)
        if kind in ("ENTER", "EXIT", "STOP"):
            ax.axvspan(n - 1.5, n - 0.5, color=colour, alpha=0.25)
        _style(ax, w, xr, lo - pad, hi + pad, small=True)
        ax.set_title(symbol, loc="left", color=FG, fontsize=11, fontweight="bold", pad=6)
        ax.text(1.0, 1.03, f" {label} ", transform=ax.transAxes, color="white", fontsize=9, fontweight="bold",
                ha="right", va="bottom", bbox=dict(facecolor=colour, edgecolor="none", boxstyle="round,pad=0.3"))

        # numbers line (top-left of every panel)
        if lv and lv["kind"] == "ENTER":
            txt = f"Ref {_fp(lv['entry'])}  SL {_fp(lv['sl'])}  TP2R {_fp(lv['entry'] + lv['d'] * 2 * lv['risk'])}"
        elif lv and lv["kind"] in ("POS", "EXIT"):
            txt = f"Entry {_fp(lv['entry'])}  SL {_fp(lv['sl'])}  Exit {'<' if lv['d'] > 0 else '>'} {_fp(lv['ex'])}"
        elif lv and lv["kind"] == "STOP":
            txt = f"Entry {_fp(lv['entry'])}  SL hit {_fp(lv['sl'])}  {lv['r']:+.2f}R"
        else:
            txt = f"Buy > {_fp(res['long_trigger'])}   Sell < {_fp(res['short_trigger'])}"
        ax.text(0.012, 0.975, txt, transform=ax.transAxes, ha="left", va="top", color=FG, fontsize=7.8,
                fontweight="bold", zorder=10, bbox=dict(facecolor=BG, edgecolor="none", alpha=0.9, pad=2))
    last = max(r[1].index[-1] for r in items)
    fig.suptitle(f"TREND OVERVIEW  |  daily candles up to {last:%d %b %Y}  |  blue = 20-day channel, dashed red = SL",
                 color=MUTED, fontsize=9.5, x=0.01, ha="left", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    if watermark:
        fig.text(0.5, 0.5, watermark, color=MUTED, alpha=0.13, fontsize=80, fontweight="bold", ha="center", va="center", rotation=20)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()
