"""5-minute bars + RSI(14) for the oversold scanner (yfinance, live).

Reuses the Wilder RSI from `ifvg._wilder_rsi` and the wide-frame
normalizer from `prices._normalize` so the 5m path stays in lockstep with
the daily IFVG engine. There is deliberately no file cache here: 5-minute
bars are only meaningful live, so the Streamlit cache wraps `download_5m`
with a short TTL instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from ifvg import _wilder_rsi
from prices import _normalize as _normalize_wide

RSI_LEN = 14


def download_5m(tickers: list[str], period: str = "5d") -> dict[str, pd.DataFrame]:
    """Latest 5m OHLCV bars per ticker (tz-aware index). No file cache."""
    tickers = sorted({str(t).upper() for t in tickers})
    chunks: list[pd.DataFrame] = []
    size = 80
    for i in range(0, len(tickers), size):
        batch = tickers[i : i + size]
        try:
            raw = yf.download(
                tickers=batch,
                period=period,
                interval="5m",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception:
            continue
        part = _normalize_wide(raw, batch)
        if part is not None and not part.empty:
            chunks.append(part)
    if not chunks:
        return {}
    wide = pd.concat(chunks, axis=1)
    return _split(wide)


def _split(wide: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if wide is None or wide.empty:
        return out
    for t in wide.columns.get_level_values(0).unique():
        try:
            sub = wide[t].copy()
        except KeyError:
            continue
        sub.columns = [str(c).title() for c in sub.columns]
        if "Close" not in sub.columns:
            continue
        sub = sub.dropna(subset=["Close"])
        if len(sub) >= RSI_LEN + 1:
            out[str(t)] = sub
    return out


def last_rsi(df: pd.DataFrame, length: int = RSI_LEN) -> float | None:
    """Latest Wilder RSI(length) from a frame with a 'Close' column."""
    if df is None or df.empty or "Close" not in df.columns:
        return None
    close = pd.to_numeric(df["Close"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(close) < length + 1:
        return None
    arr = _wilder_rsi(close, length)
    last = arr[-1]
    return None if last is None or np.isnan(last) else float(last)


def last_bar(df: pd.DataFrame) -> tuple[str | None, float | None]:
    """(ET label, close) of the most recent 5m bar."""
    if df is None or df.empty or "Close" not in df.columns:
        return None, None
    try:
        t = pd.Timestamp(df.index[-1])
        if t.tz is not None:
            t = t.tz_convert("America/New_York")
        label = t.strftime("%Y-%m-%d %H:%M")
    except Exception:
        label = str(df.index[-1])
    close = df["Close"].iloc[-1]
    return label, (None if close is None or pd.isna(close) else float(close))
