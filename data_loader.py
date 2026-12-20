"""
Data loaders -> always return a DataFrame with DatetimeIndex (UTC, bar OPEN time)
and columns: open, high, low, close (volume optional).

1) load_csv()          your existing CSV (any timeframe finer than/equal to 15m; resampled)
2) download_binance()  public klines API, no API key needed
3) load_mt5()          MetaTrader5 terminal (Windows only, terminal must be running/logged in)
"""
from __future__ import annotations

import time
from typing import Optional

import pandas as pd

OHLC = {"open": "first", "high": "max", "low": "min", "close": "last"}


def _finalize(df: pd.DataFrame, rule: Optional[str]) -> pd.DataFrame:
    df = df[~df.index.duplicated(keep="first")].sort_index()
    if rule:
        agg = dict(OHLC)
        if "volume" in df.columns:
            agg["volume"] = "sum"
        df = df.resample(rule).agg(agg).dropna()
    return df


# ------------------------------------------------------------------ CSV ----- #
def load_csv(path: str, rule: Optional[str] = "15min") -> pd.DataFrame:
    """
    Accepts common layouts: columns like time/timestamp/open_time/datetime/date,
    open, high, low, close[, volume]. Epoch ms/s or date strings both work.
    If your CSV is 1m or 5m, it is resampled to `rule` (default 15min).
    If it is HIGHER than 15m (e.g. 1h) you cannot build 15m from it: download 15m instead.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    tcol = next((c for c in ("open_time", "timestamp", "time", "datetime", "date") if c in df.columns), None)
    if tcol is None:
        raise ValueError(f"No time column found in {list(df.columns)}")

    t = df[tcol]
    if pd.api.types.is_numeric_dtype(t):
        unit = "ms" if t.iloc[0] > 1e11 else "s"
        idx = pd.to_datetime(t, unit=unit, utc=True)
    else:
        idx = pd.to_datetime(t, utc=True)
    df.index = idx
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    df = df[cols].astype(float)

    step = df.index.to_series().diff().median()
    if rule and step > pd.Timedelta(rule):
        raise ValueError(f"CSV bars are {step} apart: coarser than {rule}. Download finer data instead.")
    return _finalize(df, rule)


# -------------------------------------------------------------- Binance ----- #
def download_binance(symbol: str = "BTCUSDT", interval: str = "15m",
                     start: str = "2023-01-01", end: Optional[str] = None,
                     save_csv: Optional[str] = None) -> pd.DataFrame:
    """
    Public market-data endpoint (no API key). Paginates 1000 bars per request.
    Uses the public data mirror first (api.binance.com answers HTTP 451 to US cloud IPs), then api.binance.com.
    """
    import requests

    bases = ["https://data-api.binance.vision", "https://api.binance.com"]
    start_ms = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    end_ms = int(pd.Timestamp(end, tz="UTC").timestamp() * 1000) if end else int(time.time() * 1000)

    rows, cur = [], start_ms
    while cur < end_ms:
        params = {"symbol": symbol, "interval": interval, "startTime": cur, "endTime": end_ms, "limit": 1000}
        data = None
        for base in bases:
            try:
                r = requests.get(f"{base}/api/v3/klines", params=params, timeout=20)
                r.raise_for_status()
                data = r.json()
                break
            except Exception as e:  # try next mirror
                err = e
        if data is None:
            raise RuntimeError(f"Binance download failed: {err}")
        if not data:
            break
        rows += data
        cur = data[-1][0] + 1
        time.sleep(0.15)  # be polite to rate limits

    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume",
                                     "close_time", "qav", "trades", "tb_base", "tb_quote", "ignore"])
    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = _finalize(df, None)
    if save_csv:
        df.to_csv(save_csv)
    return df


# ------------------------------------------------------------------ MT5 ----- #
def load_mt5(symbol: str = "EURUSD", timeframe: str = "M15", n_bars: int = 50000) -> pd.DataFrame:
    """
    Needs: pip install MetaTrader5  (Windows) and a running, logged-in MT5 terminal (demo account).
    MT5 times are broker server time; check your broker's UTC offset before using session filters.
    """
    import MetaTrader5 as mt5

    if not mt5.initialize():
        raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")
    try:
        tf = getattr(mt5, f"TIMEFRAME_{timeframe}")
        mt5.symbol_select(symbol, True)
        rates = mt5.copy_rates_from_pos(symbol, tf, 0, n_bars)
        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No data for {symbol}: {mt5.last_error()}")
        df = pd.DataFrame(rates)
        df.index = pd.to_datetime(df["time"], unit="s", utc=True)
        cols = ["open", "high", "low", "close"] + (["tick_volume"] if "tick_volume" in df else [])
        df = df[cols].rename(columns={"tick_volume": "volume"}).astype(float)
        return _finalize(df, None)
    finally:
        mt5.shutdown()
