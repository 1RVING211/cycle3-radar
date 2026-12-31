#!/usr/bin/env python3
"""
data_loader.py — Chunked, resume-safe Dukascopy historical data loader for Cycle 3-Q (v1.1).

Features:
- Uses `dukascopy-python` (v7.x `fetch_candles` + `OfferSide` + `TimeUnit`).
- Pulls BOTH BID and ASK M15 candles for EURUSD, GBPUSD, XAUUSD, and BID H1 candles for DXY.
- Downloads in quarterly chunks cached under `./data/cache/` with retry & backoff.
- Normalizes all timestamps to `Asia/Hong_Kong` (HKT, GMT+8), drops duplicates & weekend ghost bars.
- Saves merged cleaned CSVs to `./data/{SYMBOL}_M15.csv` and `./data/DXY_H1.csv`.
- Provides strictly closed-bar `M15 -> H1` resampling aligned to HKT integer hours.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import dukascopy_python as dp
import dukascopy_python.instruments as dp_inst

DATA_DIR = Path("./data")
CACHE_DIR = DATA_DIR / "cache"
HKT_TZ = "Asia/Hong_Kong"

INSTRUMENT_MAP: Dict[str, str] = {
    "EURUSD": dp_inst.I_EUR_USD,
    "GBPUSD": dp_inst.I_GBP_USD,
    "XAUUSD": dp_inst.I_XAU_USD,
    "DXY": dp_inst.I_DOLLAR_IDX_USD,
}

DEFAULT_START = "2022-01-01"
DEFAULT_END = "2026-04-01"


def configure_console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def iter_quarterly_chunks(start_utc: datetime, end_utc: datetime) -> List[Tuple[str, datetime, datetime]]:
    """Split [start_utc, end_utc) into calendar quarter chunks for resume-safe caching."""
    chunks: List[Tuple[str, datetime, datetime]] = []
    cur = datetime(start_utc.year, ((start_utc.month - 1) // 3) * 3 + 1, 1, tzinfo=timezone.utc)
    while cur < end_utc:
        q = (cur.month - 1) // 3 + 1
        next_month = cur.month + 3
        next_year = cur.year
        if next_month > 12:
            next_month -= 12
            next_year += 1
        nxt = datetime(next_year, next_month, 1, tzinfo=timezone.utc)
        c_start = max(cur, start_utc)
        c_end = min(nxt, end_utc)
        if c_start < c_end:
            label = f"{cur.year}Q{q}"
            chunks.append((label, c_start, c_end))
        cur = nxt
    return chunks


def fetch_chunk_with_retry(
    instrument: str,
    interval: int,
    time_unit: dp.TimeUnit,
    offer_side: dp.OfferSide,
    start_utc: datetime,
    end_utc: datetime,
    max_retries: int = 4,
) -> pd.DataFrame:
    """Download one chunk from Dukascopy with exponential backoff."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            candles = dp.fetch_candles(
                instrument,
                interval,
                time_unit,
                offer_side,
                start_utc,
                end_utc,
            )
            df = dp.to_dataframe(candles)
            if df is None or len(df) == 0:
                return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
            df = df[["open", "high", "low", "close", "volume"]].copy()
            df.index = pd.to_datetime(df.index, utc=True)
            df.index.name = "timestamp"
            return df
        except Exception as exc:
            last_exc = exc
            wait_s = 2 ** attempt
            print(f"    [Retry {attempt}/{max_retries}] {instrument} ({offer_side.value}) failed: {exc}; waiting {wait_s}s...")
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {instrument} [{start_utc}..{end_utc}] after {max_retries} retries: {last_exc}")


def clean_ohlcv_df(df: pd.DataFrame, is_h1: bool = False, keep_weekends: bool = False) -> pd.DataFrame:
    """
    Remove duplicates, weekend ghost bars (unless keep_weekends=True for 24/7 Crypto),
    and flat zero-volume artifacts. Convert UTC index to Asia/Hong_Kong (HKT, GMT+8).
    """
    if df.empty:
        return df

    df = df.copy()
    df.index = pd.to_datetime(df.index, utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()

    if not keep_weekends:
        # Drop weekend closure window in UTC:
        # Friday >= 22:00 UTC (Sat 06:00 HKT), all Saturday UTC, Sunday < 21:00 UTC (Mon 05:00 HKT)
        wd = df.index.weekday
        hr = df.index.hour
        is_weekend = (
            (wd == 5)
            | ((wd == 4) & (hr >= 22))
            | ((wd == 6) & (hr < 21))
        )
        df = df[~is_weekend]

    # Drop ghost zero-volume completely flat bars
    if "volume" in df.columns:
        is_ghost = (df["high"] == df["low"]) & (df["open"] == df["close"]) & (df["volume"] <= 0)
        df = df[~is_ghost]

    # Drop NaNs in core OHLC
    df = df.dropna(subset=["open", "high", "low", "close"])

    # Convert to Asia/Hong_Kong (GMT+8)
    df.index = df.index.tz_convert(HKT_TZ)
    df.index.name = "timestamp"
    return df


def download_symbol(
    symbol: str,
    start_str: str = DEFAULT_START,
    end_str: str = DEFAULT_END,
    refresh: bool = False,
    timeframe: str = "M15",
    include_ask: bool = True,
) -> pd.DataFrame:
    """
    Load merged CSV if present and covering [start_str, end_str], else download chunk-by-chunk
    into ./data/cache/ and merge into ./data/{SYMBOL}_{timeframe}.csv.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    out_csv = DATA_DIR / f"{symbol}_{timeframe}.csv"
    start_utc = datetime.fromisoformat(start_str).replace(tzinfo=timezone.utc)
    end_utc = datetime.fromisoformat(end_str).replace(tzinfo=timezone.utc)

    if out_csv.exists() and not refresh:
        existing = load_local_csv(out_csv)
        if len(existing) > 0:
            ex_start = existing.index.min().tz_convert("UTC")
            ex_end = existing.index.max().tz_convert("UTC")
            # Allow 7-day holiday/weekend tolerance on start and end
            if ex_start <= start_utc + timedelta(days=7) and ex_end >= end_utc - timedelta(days=7):
                print(f"[Cache Hit] Loaded {out_csv} ({len(existing):,} rows: {existing.index.min()} -> {existing.index.max()})")
                return existing

    instrument = INSTRUMENT_MAP[symbol]
    if timeframe == "M15":
        interval, unit = 15, dp.TimeUnit.MINUTE
    elif timeframe == "H1":
        interval, unit = 1, dp.TimeUnit.HOUR
    else:
        raise ValueError(f"Unsupported timeframe: {timeframe}")

    chunks = iter_quarterly_chunks(start_utc, end_utc)
    sides = [dp.OfferSide.BID, dp.OfferSide.ASK] if include_ask else [dp.OfferSide.BID]

    side_frames: Dict[str, pd.DataFrame] = {}
    for side in sides:
        parts: List[pd.DataFrame] = []
        print(f"[Download] {symbol} ({instrument}) {timeframe} {side.value.upper()} | {len(chunks)} chunks ({start_str} -> {end_str})")
        for idx, (label, c_start, c_end) in enumerate(chunks, start=1):
            cache_file = CACHE_DIR / f"{symbol}_{timeframe}_{side.value.upper()}_{label}.csv"
            if cache_file.exists() and not refresh:
                part = pd.read_csv(cache_file, index_col="timestamp", parse_dates=True)
                if len(part) > 0:
                    part.index = pd.to_datetime(part.index, utc=True)
                parts.append(part)
                continue

            part = fetch_chunk_with_retry(instrument, interval, unit, side, c_start, c_end)
            part.to_csv(cache_file)
            parts.append(part)
            print(f"  [{idx:02d}/{len(chunks):02d}] {symbol} {side.value.upper()} {label}: {len(part):,} bars")

        combined = pd.concat(parts) if parts else pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        side_frames[side.value] = combined

    bid_df = side_frames["bid"]
    if include_ask and "ask" in side_frames and len(side_frames["ask"]) > 0:
        ask_df = side_frames["ask"][["open", "high", "low", "close"]].rename(
            columns={
                "open": "ask_open",
                "high": "ask_high",
                "low": "ask_low",
                "close": "ask_close",
            }
        )
        merged = bid_df.join(ask_df, how="left")
        # Fill any rare missing ask bars with median spread
        med_spread = float((merged["ask_close"] - merged["close"]).dropna().median())
        if np.isnan(med_spread) or med_spread < 0:
            med_spread = 0.0
        for col in ["open", "high", "low", "close"]:
            merged[f"ask_{col}"] = merged[f"ask_{col}"].fillna(merged[col] + med_spread)
        merged["spread"] = (merged["ask_close"] - merged["close"]).clip(lower=0.0)
    else:
        merged = bid_df.copy()

    cleaned = clean_ohlcv_df(merged, is_h1=(timeframe == "H1"))
    # Restrict strictly to requested UTC window
    cleaned = cleaned[
        (cleaned.index.tz_convert("UTC") >= start_utc)
        & (cleaned.index.tz_convert("UTC") < end_utc)
    ]
    cleaned.to_csv(out_csv)
    print(
        f"[Saved] {out_csv} ({len(cleaned):,} rows | {cleaned.index.min()} -> {cleaned.index.max()}"
        + (f" | avg_spread={cleaned['spread'].mean():.5f}" if "spread" in cleaned.columns else "")
        + ")"
    )
    return cleaned


def load_local_csv(path: Path) -> pd.DataFrame:
    """Load an HKT-normalized CSV cleanly with timezone-aware DatetimeIndex."""
    df = pd.read_csv(path, index_col="timestamp")
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(HKT_TZ)
    df.index.name = "timestamp"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def resample_m15_to_h1(df_m15: pd.DataFrame) -> pd.DataFrame:
    """
    Resample closed M15 bars into aligned H1 bars (label='left', closed='left' in Asia/Hong_Kong).
    Note: An H1 bar indexed at HH:00 aggregates M15 bars at HH:00, HH:15, HH:30, HH:45
    and ONLY becomes closed/complete at (HH+1):00.
    Downstream consumers MUST shift H1 features by +1 H1 bar before forward-filling to M15!
    """
    agg_map = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }
    if "ask_open" in df_m15.columns:
        agg_map.update(
            {
                "ask_open": "first",
                "ask_high": "max",
                "ask_low": "min",
                "ask_close": "last",
                "spread": "mean",
            }
        )
    h1 = df_m15.resample("1h", label="left", closed="left").agg(agg_map)
    h1 = h1.dropna(subset=["open", "high", "low", "close"])
    return h1


def load_all_datasets(
    symbols: Tuple[str, ...] = ("EURUSD", "GBPUSD", "XAUUSD"),
    start_str: str = DEFAULT_START,
    end_str: str = DEFAULT_END,
    refresh: bool = False,
    load_dxy: bool = True,
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, pd.DataFrame], Optional[pd.DataFrame]]:
    """Load or download M15 data + resampled H1 data for all symbols, plus optional DXY H1."""
    m15_data: Dict[str, pd.DataFrame] = {}
    h1_data: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df_m15 = download_symbol(sym, start_str=start_str, end_str=end_str, refresh=refresh, timeframe="M15", include_ask=True)
        m15_data[sym] = df_m15
        h1_data[sym] = resample_m15_to_h1(df_m15)

    dxy_h1: Optional[pd.DataFrame] = None
    if load_dxy:
        try:
            dxy_h1 = download_symbol("DXY", start_str=start_str, end_str=end_str, refresh=refresh, timeframe="H1", include_ask=False)
        except Exception as exc:
            print(f"[Warning] Could not load DXY_H1: {exc}")
            dxy_h1 = None
    return m15_data, h1_data, dxy_h1


def run_smoke_test() -> None:
    """1-week smoke test verifying EURUSD, GBPUSD, XAUUSD, and DXY instrument naming & BID/ASK."""
    print("=== Running 1-week Dukascopy Smoke Test (2025-01-06 -> 2025-01-13 UTC) ===")
    start = datetime(2025, 1, 6, 0, 0, tzinfo=timezone.utc)
    end = datetime(2025, 1, 13, 0, 0, tzinfo=timezone.utc)
    for sym, code in INSTRUMENT_MAP.items():
        is_dxy = sym == "DXY"
        unit = dp.TimeUnit.HOUR if is_dxy else dp.TimeUnit.MINUTE
        interval = 1 if is_dxy else 15
        bid = fetch_chunk_with_retry(code, interval, unit, dp.OfferSide.BID, start, end)
        msg = f"  {sym} ({code}): BID={len(bid)} bars"
        if not is_dxy:
            ask = fetch_chunk_with_retry(code, interval, unit, dp.OfferSide.ASK, start, end)
            common = bid.index.intersection(ask.index)
            sp = (ask.loc[common, "close"] - bid.loc[common, "close"]).mean() if len(common) else float("nan")
            msg += f", ASK={len(ask)} bars, avg_spread={sp:.5f}"
        print(msg)
    print("=== Smoke Test PASSED ===")


def main() -> None:
    configure_console_utf8()
    parser = argparse.ArgumentParser(description="Dukascopy M15/H1 historical data loader for Cycle 3-Q (v1.1).")
    parser.add_argument("--smoke-test", action="store_true", help="Run 1-week smoke test only.")
    parser.add_argument("--start", type=str, default=DEFAULT_START, help=f"Start date YYYY-MM-DD (default {DEFAULT_START}).")
    parser.add_argument("--end", type=str, default=DEFAULT_END, help=f"End date YYYY-MM-DD (default {DEFAULT_END}).")
    parser.add_argument("--refresh", action="store_true", help="Force re-download / refresh cached chunks.")
    parser.add_argument("--no-dxy", action="store_true", help="Skip downloading DXY H1.")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    load_all_datasets(
        start_str=args.start,
        end_str=args.end,
        refresh=args.refresh,
        load_dxy=not args.no_dxy,
    )


if __name__ == "__main__":
    main()
