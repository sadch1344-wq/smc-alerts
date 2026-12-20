"""
chart_image.py - draws a PNG chart for one Signal (candles, zone, liquidity, sweep,
market shift, entry / stop / target). Returns PNG bytes. Needs: pip install matplotlib
"""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

BG, FG, GRID, MUTED = "#131722", "#d1d4dc", "#2a2e39", "#787b86"
LABEL_BOX = dict(facecolor="#131722", edgecolor="none", alpha=0.85, pad=1.5)
UP, DOWN, BLUE, AMBER, GREEN, RED = "#26a69a", "#ef5350", "#2962ff", "#f5a623", "#26a69a", "#ef5350"


def _fmt(p: float) -> str:
    if abs(p) >= 1000:
        return f"{p:,.0f}"
    if abs(p) >= 10:
        return f"{p:,.2f}"
    return f"{p:.5f}"


def make_chart(df, sig, symbol: str, tf_label: str = "15m", n_bars: int = 70, right_pad: int = 11) -> bytes:
    end = df.index.get_loc(sig.ts)
    w = df.iloc[max(0, end - n_bars + 1): end + 1]
    n = len(w)
    buy = sig.direction == "buy"

    def pos(ts):
        if ts is None:
            return None
        return int(min(max(w.index.searchsorted(ts), 0), n - 1))

    o, h, l, c = (w[k].values for k in ("open", "high", "low", "close"))
    z = sig.zone
    xr = n - 1 + right_pad

    lo = min(l.min(), sig.stop, z.bottom, sig.sweep_low if sig.sweep_low is not None else np.inf)
    hi = max(h.max(), sig.target, z.top)
    pad = (hi - lo) * 0.09
    ylo, yhi = lo - pad, hi + pad
    span = yhi - ylo

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=110)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    # zone (from the bar where price first touched it)
    x0 = pos(getattr(sig, "touch_ts", None)) or 0
    ax.add_patch(Rectangle((x0 - 0.5, z.bottom), xr - x0 + 0.5, z.top - z.bottom,
                           facecolor=BLUE, alpha=0.15, edgecolor=BLUE, linestyle="--", linewidth=0.8))
    zlabel = f"{'Demand' if buy else 'Supply'} zone {_fmt(z.bottom)} - {_fmt(z.top)}"
    if buy:
        ax.text(x0, z.bottom + span * 0.006, zlabel, color="#7aa2ff", fontsize=8, va="bottom", bbox=LABEL_BOX, zorder=7)
    else:
        ax.text(x0, z.top - span * 0.006, zlabel, color="#7aa2ff", fontsize=8, va="top", bbox=LABEL_BOX, zorder=7)

    # candles
    for i in range(n):
        col = UP if c[i] >= o[i] else DOWN
        ax.plot([i, i], [l[i], h[i]], color=col, linewidth=1, zorder=3)
        ax.add_patch(Rectangle((i - 0.32, min(o[i], c[i])), 0.64, max(abs(c[i] - o[i]), span * 0.0015),
                               facecolor=col, edgecolor=col, zorder=4))

    # liquidity level
    ax.hlines(sig.swept_level, x0, n - 1, colors=AMBER, linestyles=":", linewidth=1.2, zorder=2)
    liq_name = "equal lows" if buy else "equal highs"
    ax.text(x0 + 0.3, sig.swept_level + (span * 0.006 if buy else -span * 0.006),
            f"liquidity ({liq_name}) {_fmt(sig.swept_level)}", color=AMBER, fontsize=8,
            va="bottom" if buy else "top", bbox=LABEL_BOX, zorder=7)

    # sweep + market shift
    sx = pos(getattr(sig, "sweep_ts", None))
    ref = getattr(sig, "shift_ref", None)
    if ref is not None and sx is not None:
        ax.hlines(ref, max(sx - 6, 0), n - 1, colors="#9598a1", linestyles="--", linewidth=1, zorder=2)
        ax.text(max(sx - 6, 0), ref + (span * 0.006 if buy else -span * 0.006),
                f"last swing {'high' if buy else 'low'} {_fmt(ref)}", color="#9598a1", fontsize=8,
                va="bottom" if buy else "top", bbox=LABEL_BOX, zorder=7)
    if sx is not None and sig.sweep_low is not None:
        off = span * 0.07 * (-1 if buy else 1)
        ax.annotate("Sweep", xy=(sx, sig.sweep_low), xytext=(sx, sig.sweep_low + off), color=FG, fontsize=8,
                    ha="center", arrowprops=dict(arrowstyle="->", color=FG, lw=0.8), zorder=6)
    off = span * 0.07 * (1 if buy else -1)
    ytip = h[-1] if buy else l[-1]
    ax.annotate("Market shift", xy=(n - 1, ytip), xytext=(n - 4, ytip + off), color=FG, fontsize=8, ha="right",
                arrowprops=dict(arrowstyle="->", color=FG, lw=0.8), zorder=6)

    # entry / stop / target with R shading
    xs = n - 0.5
    ax.add_patch(Rectangle((xs, min(sig.entry, sig.target)), xr - xs, abs(sig.target - sig.entry),
                           facecolor=GREEN, alpha=0.13, zorder=1))
    ax.add_patch(Rectangle((xs, min(sig.entry, sig.stop)), xr - xs, abs(sig.entry - sig.stop),
                           facecolor=RED, alpha=0.13, zorder=1))
    for price, col, ls in ((sig.target, GREEN, "--"), (sig.entry, FG, "-"), (sig.stop, RED, "--")):
        ax.hlines(price, n - 1, xr, colors=col, linestyles=ls, linewidth=1.3, zorder=5)
    up_side = sig.target > sig.entry
    rr = abs(sig.target - sig.entry) / abs(sig.entry - sig.stop)
    ax.text(xr - 0.2, sig.target, f"Target {_fmt(sig.target)} (+{rr:g}R)", color=GREEN, fontsize=8.5,
            ha="right", va="bottom" if up_side else "top", fontweight="bold")
    ax.text(xr - 0.2, sig.entry, f"Entry ref {_fmt(sig.entry)}", color=FG, fontsize=8.5, ha="right",
            va="bottom" if up_side else "top", fontweight="bold")
    ax.text(xr - 0.2, sig.stop, f"Stop {_fmt(sig.stop)} (-1R)", color=RED, fontsize=8.5, ha="right",
            va="top" if up_side else "bottom", fontweight="bold")

    # axes styling
    ax.set_xlim(-1, xr + 0.5)
    ax.set_ylim(ylo, yhi)
    ticks = np.linspace(0, n - 1, 6).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([w.index[t].strftime("%d %b %H:%M") for t in ticks], color=MUTED, fontsize=8)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", colors=MUTED, labelsize=8)
    ax.tick_params(axis="x", colors=MUTED, length=0)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(GRID)

    step = df.index[1] - df.index[0] if len(df) > 1 else 0 * df.index[0]
    fig.suptitle(f"{symbol}  {tf_label}  {sig.direction.upper()}   |   signal bar close {(sig.ts + step):%Y-%m-%d %H:%M} UTC",
                 color=FG, fontsize=11, x=0.01, ha="left", y=0.975)
    fig.text(0.01, 0.012, "Alert only - not financial advice", color=MUTED, fontsize=7)
    fig.subplots_adjust(left=0.02, right=0.93, top=0.92, bottom=0.08)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()
