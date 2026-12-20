"""
SMC (Smart Money Concepts) trading-agent skeleton.

Workflow (buys; sells are handled by mirroring prices):
  HTF  -> bias via market structure (HH/HL = bullish)
  MTF  -> demand zones, ranked (extreme zone = highest score)
  LTF  -> only after a zone is touched: wait for a cluster of lows (liquidity),
          then a liquidity sweep, then a market shift (close above last lower high).

EDUCATIONAL SKELETON. Every rule here is one possible objective definition of a
discretionary concept. Backtest rigorously (with costs/slippage) before trusting it.

Input: a LOWER-timeframe OHLC DataFrame with a DatetimeIndex (bar OPEN time) and
columns open, high, low, close. HTF/MTF are built by resampling it, and only
COMPLETED higher-timeframe bars are used at each step (no lookahead).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import List, Optional

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    direction: str = "buy"          # "buy" or "sell" (sell = mirrored buy logic)
    htf: str = "4h"                 # bias timeframe
    mtf: str = "1h"                 # zone timeframe
    # swing detection (fractal): bar is a swing if it's the extreme of n bars each side
    htf_swing_n: int = 2
    mtf_swing_n: int = 3
    ltf_swing_n: int = 2
    # zones
    max_zones: int = 3              # transcript's zone 1/2/3
    zone_use_body: bool = False     # False = full candle range, True = candle body
    origin_lookback: int = 5        # bars back from swing low to find last bearish candle
    min_zone_score: float = 2.0     # skip weak zones
    # liquidity (equal lows)
    eq_tol_atr: float = 0.15        # lows within this * ATR count as "equal"
    min_lows: int = 2               # configurable; transcript says 2-5, no fixed number
    require_reclaim: bool = True    # sweep bar must close back above the swept level
    max_bars_sweep_to_shift: int = 40
    max_bars_after_touch: int = 96   # give up if no setup within ~24h of 15m bars
    ltf_history: int = 60           # LTF bars before the touch to include
    # risk
    stop_buffer_atr: float = 0.25
    rr: float = 2.0
    atr_period: int = 14
    # only the most recent HTF/MTF bars are analysed (keeps runtime linear, avoids stale structure)
    htf_window: int = 300
    mtf_window: int = 500


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class Swing:
    pos: int            # positional index in the DataFrame it was found in
    price: float
    kind: str           # "high" | "low"


@dataclass
class Zone:
    bottom: float
    top: float
    origin_pos: int         # candle that formed the zone
    valid_from_pos: int     # bar where the structure break confirmed it
    score: float = 0.0
    is_extreme: bool = False
    notes: List[str] = field(default_factory=list)

    @property
    def invalidation(self) -> float:
        return self.bottom   # a CLOSE below this kills the zone


@dataclass
class Signal:
    ts: pd.Timestamp
    direction: str
    entry: float
    stop: float
    target: float
    zone: Zone
    swept_level: float
    touch_ts: Optional[pd.Timestamp] = None
    sweep_ts: Optional[pd.Timestamp] = None
    sweep_low: Optional[float] = None
    shift_ref: Optional[float] = None


class Bias(Enum):
    BULLISH = auto()
    BEARISH = auto()
    RANGE = auto()


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Flip prices so SELL logic can reuse BUY logic (supply -> demand, etc.)."""
    out = df.copy()
    out["open"], out["close"] = -df["open"], -df["close"]
    out["high"], out["low"] = -df["low"], -df["high"]
    return out


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    return df.resample(rule).agg(agg).dropna()


def atr(df: pd.DataFrame, period: int = 14) -> float:
    d = df.iloc[-(period + 1):]
    h, l, c = d["high"].values, d["low"].values, d["close"].values
    if len(d) < 2:
        return float((h - l).mean()) if len(d) else 0.0
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    return float(tr.mean())


# --------------------------------------------------------------------------- #
# 1) Swing detection + market structure
# --------------------------------------------------------------------------- #
def detect_swings(df: pd.DataFrame, n: int) -> List[Swing]:
    """
    Fractal swings. A swing at bar i is only KNOWN at bar i+n (needs n bars to the
    right), so this only returns swings with n bars of confirmation. Using it
    on a window that ends at "now" is therefore lookahead-safe.
    """
    h, l = df["high"].values, df["low"].values
    swings: List[Swing] = []
    for i in range(n, len(df) - n):
        if h[i] == h[i - n:i + n + 1].max() and h[i] > h[i - n:i].max():
            swings.append(Swing(i, float(h[i]), "high"))
        if l[i] == l[i - n:i + n + 1].min() and l[i] < l[i - n:i].min():
            swings.append(Swing(i, float(l[i]), "low"))
    return swings


def get_bias(swings: List[Swing]) -> Bias:
    highs = [s for s in swings if s.kind == "high"][-2:]
    lows = [s for s in swings if s.kind == "low"][-2:]
    if len(highs) < 2 or len(lows) < 2:
        return Bias.RANGE
    hh, hl = highs[1].price > highs[0].price, lows[1].price > lows[0].price
    lh, ll = highs[1].price < highs[0].price, lows[1].price < lows[0].price
    if hh and hl:
        return Bias.BULLISH
    if lh and ll:
        return Bias.BEARISH
    return Bias.RANGE


# --------------------------------------------------------------------------- #
# 2) Zone marking + ranking
# --------------------------------------------------------------------------- #
def find_equal_lows(lows: List[Swing], tol: float, min_count: int) -> Optional[List[Swing]]:
    """Return the largest cluster of swing lows within `tol` of each other."""
    best: List[Swing] = []
    for anchor in lows:
        cluster = [s for s in lows if abs(s.price - anchor.price) <= tol]
        if len(cluster) > len(best):
            best = cluster
    return best if len(best) >= min_count else None


def find_demand_zones(mtf: pd.DataFrame, cfg: Config) -> List[Zone]:
    """
    Demand zone = last bearish candle at/before a swing low that was followed by
    a break of structure (close above the next swing high) without the low being
    broken first. Zones are dropped once price CLOSES below them.
    """
    swings = detect_swings(mtf, cfg.mtf_swing_n)
    lows = [s for s in swings if s.kind == "low"]
    highs = [s for s in swings if s.kind == "high"]
    closes = mtf["close"].values
    zones: List[Zone] = []

    for sl in lows:
        nxt = next((h for h in highs if h.pos > sl.pos), None)
        if nxt is None:
            continue
        # first bar after that swing high that closes above it = break of structure
        k = next((j for j in range(nxt.pos + 1, len(mtf)) if closes[j] > nxt.price), None)
        if k is None:
            continue
        if (mtf["low"].values[sl.pos + 1:k + 1] < sl.price).any():
            continue  # swing low was undercut before BOS -> not a clean origin

        # origin candle: last bearish candle at or before the swing low
        o = sl.pos
        for j in range(sl.pos, max(sl.pos - cfg.origin_lookback, -1), -1):
            if mtf["close"].iloc[j] < mtf["open"].iloc[j]:
                o = j
                break
        c = mtf.iloc[o]
        bottom = min(c["open"], c["close"]) if cfg.zone_use_body else c["low"]
        top = max(c["open"], c["close"]) if cfg.zone_use_body else c["high"]

        if (closes[k + 1:] < bottom).any():
            continue  # mitigated / broken
        zones.append(Zone(float(bottom), float(top), o, k))

    return rank_zones(zones[-cfg.max_zones:], mtf, swings, cfg)


def rank_zones(zones: List[Zone], mtf: pd.DataFrame, swings: List[Swing], cfg: Config) -> List[Zone]:
    """Extreme (lowest) zone gets the biggest score; add points for confluences."""
    if not zones:
        return zones
    a = atr(mtf, cfg.atr_period)
    zones = sorted(zones, key=lambda z: z.bottom)
    zones[0].is_extreme = True
    zones[0].score += 3
    zones[0].notes.append("extreme zone (last line of defence)")
    for z in zones[1:]:
        z.score += 1
        z.notes.append("intermediate zone")

    lows = [s for s in swings if s.kind == "low"]
    for z in zones:
        # confluence: equal lows just BELOW the zone = resting liquidity to sweep
        below = [s for s in lows if z.bottom - 1.0 * a <= s.price <= z.bottom + cfg.eq_tol_atr * a]
        if find_equal_lows(below, cfg.eq_tol_atr * a, 2):
            z.score += 1
            z.notes.append("equal lows below zone")
    return sorted(zones, key=lambda z: -z.score)


def zone_touched(bar: pd.Series, zone: Zone) -> bool:
    return bar["low"] <= zone.top and bar["high"] >= zone.bottom


# --------------------------------------------------------------------------- #
# 3) Entry model: liquidity forming -> sweep -> market shift
# --------------------------------------------------------------------------- #
class State(Enum):
    WAIT_LIQUIDITY = auto()
    WAIT_SWEEP = auto()
    WAIT_SHIFT = auto()
    INVALID = auto()
    DONE = auto()


class SweepShiftDetector:
    """
    Feed it LTF bars one at a time (works for backtest and live). Order matters:
    cluster of lows -> sweep of that cluster -> close above last lower high.
    """

    def __init__(self, zone: Zone, start_pos: int, cfg: Config):
        self.zone, self.start, self.cfg = zone, start_pos, cfg
        self.state = State.WAIT_LIQUIDITY
        self.level: Optional[float] = None       # liquidity level (cluster low)
        self.sweep_pos: Optional[int] = None
        self.sweep_low: Optional[float] = None

    def update(self, ltf: pd.DataFrame, i: int) -> Optional[Signal]:
        cfg, z = self.cfg, self.zone
        bar = ltf.iloc[i]

        if self.state in (State.INVALID, State.DONE):
            return None
        if bar["close"] < z.invalidation or i - self.start > cfg.max_bars_after_touch:
            self.state = State.INVALID
            return None

        base = max(0, self.start - cfg.ltf_history)
        win = ltf.iloc[base:i + 1]
        a = atr(win, cfg.atr_period)
        swings = [Swing(s.pos + base, s.price, s.kind) for s in detect_swings(win, cfg.ltf_swing_n)]

        # (a) liquidity forming: clustered swing lows at/near the zone, after touch
        if self.state is State.WAIT_LIQUIDITY:
            lows = [s for s in swings if s.kind == "low"
                    and s.pos >= self.start and s.price <= z.top + a]
            cluster = find_equal_lows(lows, cfg.eq_tol_atr * a, cfg.min_lows)
            if cluster:
                self.level = min(s.price for s in cluster)
                self.state = State.WAIT_SWEEP

        # (b) liquidity sweep: wick (or close) takes out the cluster low
        if self.state is State.WAIT_SWEEP and bar["low"] < self.level:
            reclaimed = bar["close"] > self.level
            if reclaimed or not cfg.require_reclaim:
                self.sweep_pos, self.sweep_low = i, float(bar["low"])
                self.state = State.WAIT_SHIFT
                return None  # shift can't happen on the same bar in this skeleton
            # closed below without reclaim: treat as breakdown, keep watching

        # (c) market shift: close above the last lower high that existed before the sweep
        if self.state is State.WAIT_SHIFT:
            self.sweep_low = min(self.sweep_low, float(bar["low"]))
            if i - self.sweep_pos > cfg.max_bars_sweep_to_shift:
                self.state = State.INVALID
                return None
            ref = [s for s in swings if s.kind == "high" and s.pos < self.sweep_pos]
            if ref and bar["close"] > ref[-1].price:
                entry = float(bar["close"])      # TODO: model next-bar-open fill instead
                stop = self.sweep_low - cfg.stop_buffer_atr * a
                risk = entry - stop
                if risk <= 0:
                    return None
                self.state = State.DONE
                return Signal(ltf.index[i], "buy", entry, stop, entry + cfg.rr * risk, z, self.level,
                              touch_ts=ltf.index[self.start], sweep_ts=ltf.index[self.sweep_pos],
                              sweep_low=self.sweep_low, shift_ref=ref[-1].price)
        return None


# --------------------------------------------------------------------------- #
# 4) Orchestration (multi-timeframe, no lookahead)
# --------------------------------------------------------------------------- #
def n_completed(tf_df: pd.DataFrame, delta: pd.Timedelta, now_close: pd.Timestamp) -> int:
    """Number of higher-timeframe bars fully closed by `now_close` (fast, no lookahead)."""
    return int(np.searchsorted((tf_df.index + delta).values, np.datetime64(now_close.tz_localize(None) if now_close.tzinfo else now_close), side="right")) \
        if tf_df.index.tz is None else int(np.searchsorted((tf_df.index + delta).tz_convert("UTC").tz_localize(None).values,
                                                            np.datetime64(now_close.tz_convert("UTC").tz_localize(None)), side="right"))


def run(ltf: pd.DataFrame, cfg: Config) -> List[Signal]:
    mirrored = cfg.direction == "sell"
    if mirrored:
        ltf = mirror(ltf)

    ltf_delta = ltf.index[1] - ltf.index[0]
    htf_df, mtf_df = resample_ohlc(ltf, cfg.htf), resample_ohlc(ltf, cfg.mtf)
    htf_delta, mtf_delta = pd.Timedelta(cfg.htf), pd.Timedelta(cfg.mtf)

    signals: List[Signal] = []
    zones: List[Zone] = []
    bias = Bias.RANGE
    last_counts = (-1, -1)
    detector: Optional[SweepShiftDetector] = None

    for i in range(len(ltf)):
        now_close = ltf.index[i] + ltf_delta
        counts = (n_completed(htf_df, htf_delta, now_close), n_completed(mtf_df, mtf_delta, now_close))

        # recompute HTF bias / MTF zones only when a new higher-TF bar closes
        if counts != last_counts:
            last_counts = counts
            h_done = htf_df.iloc[max(0, counts[0] - cfg.htf_window):counts[0]]
            m_done = mtf_df.iloc[max(0, counts[1] - cfg.mtf_window):counts[1]]
            bias = get_bias(detect_swings(h_done, cfg.htf_swing_n))
            zones = find_demand_zones(m_done, cfg) if bias is Bias.BULLISH else []

        bar = ltf.iloc[i]

        if detector is None:
            if bias is not Bias.BULLISH:
                continue
            # idle until a good-enough zone is touched
            for z in zones:
                if z.score >= cfg.min_zone_score and zone_touched(bar, z):
                    detector = SweepShiftDetector(z, i, cfg)
                    break
        else:
            sig = detector.update(ltf, i)
            if sig:
                signals.append(sig)
            if detector.state in (State.DONE, State.INVALID):
                detector = None

    if mirrored:
        for s in signals:
            s.direction = "sell"
            s.entry, s.stop, s.target = -s.entry, -s.stop, -s.target
            s.swept_level = -s.swept_level
            if s.sweep_low is not None:
                s.sweep_low = -s.sweep_low
            if s.shift_ref is not None:
                s.shift_ref = -s.shift_ref
            z = s.zone
            s.zone = replace(z, bottom=-z.top, top=-z.bottom,
                             notes=[n.replace("equal lows below zone", "equal highs above zone") for n in z.notes])
    return signals


# --------------------------------------------------------------------------- #
# Demo on synthetic data (replace with real OHLC)
# --------------------------------------------------------------------------- #
def synthetic_ohlc(n: int = 6000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n, freq="15min")
    close = 100 + np.cumsum(rng.normal(0.01, 0.25, n))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 0.15, n)
    low = np.minimum(open_, close) - rng.uniform(0, 0.15, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


if __name__ == "__main__":
    data = synthetic_ohlc()
    for d in ("buy", "sell"):
        sigs = run(data, Config(direction=d))
        print(f"{d}: {len(sigs)} signals")
        for s in sigs[:3]:
            print(f"  {s.ts}  entry={s.entry:.2f} stop={s.stop:.2f} target={s.target:.2f}"
                  f"  zone_score={s.zone.score} {s.zone.notes}")
