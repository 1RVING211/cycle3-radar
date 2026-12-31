#!/usr/bin/env python3
"""
route_a_loader.py — 10-Year (2016-01-01 -> 2026-04-01) Chunked H1 BID+ASK Dukascopy Downloader
for Route A (D1/H4 Structure + H1 Swing Execution) across 10 diversified liquid markets.

Completely separate from v1.1/v1.2/v2.0/v2.1 M15 datasets:
- Yearly raw chunks cached in ./data/h1_cache/
- Cleaned HKT (Asia/Hong_Kong) merged H1 CSVs saved in ./data/h1/{SYMBOL}_H1.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import dukascopy_python as dp
import dukascopy_python.instruments as dp_inst
import numpy as np
import pandas as pd

from data_loader import HKT_TZ, clean_ohlcv_df, fetch_chunk_with_retry, load_local_csv

H1_DATA_DIR = Path("./data/h1")
H1_CACHE_DIR = Path("./data/h1_cache")

ROUTE_A_START = "2016-01-01"
ROUTE_A_END = "2026-04-01"

ROUTE_A_INSTRUMENTS: Dict[str, str] = {
    "EURUSD": dp_inst.I_EUR_USD,
    "GBPUSD": dp_inst.I_GBP_USD,
    "USDJPY": dp_inst.I_USD_JPY,
    "AUDUSD": dp_inst.I_AUD_USD,
    "USDCAD": dp_inst.I_USD_CAD,
    "EURJPY": dp_inst.I_EUR_JPY,
    "XAUUSD": dp_inst.I_XAU_USD,
    "WTI":    dp_inst.I_LIGHT_CMD_USD,
    "SPX500": dp_inst.I_USA500_IDX_USD,
    "DAX":    dp_inst.I_DEU_IDX_EUR,
}

# Institutional ECN / CFD spread floors + round-trip $7/lot-equivalent commission in price units
ROUTE_A_COSTS: Dict[str, Dict[str, float]] = {
    "EURUSD": {"spread_floor": 0.00008, "commission_price": 0.00007},
    "GBPUSD": {"spread_floor": 0.00010, "commission_price": 0.00007},
    "USDJPY": {"spread_floor": 0.00900, "commission_price": 0.01000},
    "AUDUSD": {"spread_floor": 0.00010, "commission_price": 0.00007},
    "USDCAD": {"spread_floor": 0.00012, "commission_price": 0.00009},
    "EURJPY": {"spread_floor": 0.01200, "commission_price": 0.01000},
    "XAUUSD": {"spread_floor": 0.30000, "commission_price": 0.07000},
    "WTI":    {"spread_floor": 0.04500, "commission_price": 0.01000},
    "SPX500": {"spread_floor": 0.55000, "commission_price": 0.15000},
    "DAX":    {"spread_floor": 2.50000, "commission_price": 0.50000},
}

ROUTE_A_CLUSTERS: Dict[str, str] = {
    "EURUSD": "FX_EUR_GBP",
    "GBPUSD": "FX_EUR_GBP",
    "AUDUSD": "FX_COMMOD",
    "USDCAD": "FX_COMMOD",
    "USDJPY": "FX_JPY",
    "EURJPY": "FX_JPY",
    "XAUUSD": "COMMODITIES",
    "WTI":    "COMMODITIES",
    "SPX500": "INDICES",
    "DAX":    "INDICES",
}

ROUTE_A_ASSET_CLASS: Dict[str, str] = {
    "EURUSD": "FX_Majors",
    "GBPUSD": "FX_Majors",
    "USDJPY": "FX_Majors",
    "AUDUSD": "FX_Majors",
    "USDCAD": "FX_Majors",
    "EURJPY": "FX_Cross",
    "XAUUSD": "Commodities",
    "WTI":    "Commodities",
    "SPX500": "Indices",
    "DAX":    "Indices",
}


def configure_console_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def iter_yearly_chunks(start_utc: datetime, end_utc: datetime) -> List[Tuple[str, datetime, datetime]]:
    chunks: List[Tuple[str, datetime, datetime]] = []
    cur = datetime(start_utc.year, 1, 1, tzinfo=timezone.utc)
    while cur < end_utc:
        nxt = datetime(cur.year + 1, 1, 1, tzinfo=timezone.utc)
        c_start = max(cur, start_utc)
        c_end = min(nxt, end_utc)
        if c_start < c_end:
            chunks.append((f"{cur.year}", c_start, c_end))
        cur = nxt
    return chunks


def download_h1_symbol(
    symbol: str,
    start_str: str = ROUTE_A_START,
    end_str: str = ROUTE_A_END,
    refresh: bool = False,
) -> pd.DataFrame:
    H1_DATA_DIR.mkdir(parents=True, exist_ok=True)
    H1_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    out_csv = H1_DATA_DIR / f"{symbol}_H1.csv"
    start_utc = datetime.fromisoformat(start_str).replace(tzinfo=timezone.utc)
    end_utc = datetime.fromisoformat(end_str).replace(tzinfo=timezone.utc)

    if out_csv.exists() and not refresh:
        existing = load_local_csv(out_csv)
        if len(existing) > 0:
            ex_start = existing.index.min().tz_convert("UTC")
            ex_end = existing.index.max().tz_convert("UTC")
            if ex_start <= start_utc + timedelta(days=30) and ex_end >= end_utc - timedelta(days=14):
                print(f"[Cache Hit] {out_csv} ({len(existing):,} H1 bars: {existing.index.min()} -> {existing.index.max()})")
                return existing

    code = ROUTE_A_INSTRUMENTS[symbol]
    chunks = iter_yearly_chunks(start_utc, end_utc)
    sides = [dp.OfferSide.BID, dp.OfferSide.ASK]
    side_frames: Dict[str, pd.DataFrame] = {}

    for side in sides:
        parts: List[pd.DataFrame] = []
        print(f"[Download H1] {symbol} ({code}) {side.value.upper()} | {len(chunks)} yearly chunks ({start_str} -> {end_str})")
        for idx, (label, c_start, c_end) in enumerate(chunks, start=1):
            c_file = H1_CACHE_DIR / f"{symbol}_H1_{side.value.upper()}_{label}.csv"
            if c_file.exists() and not refresh:
                part = pd.read_csv(c_file, index_col="timestamp", parse_dates=True)
                if len(part) > 0:
                    part.index = pd.to_datetime(part.index, utc=True)
                parts.append(part)
                continue
            part = fetch_chunk_with_retry(code, 1, dp.TimeUnit.HOUR, side, c_start, c_end)
            part.to_csv(c_file)
            parts.append(part)
            print(f"  [{idx:02d}/{len(chunks):02d}] {symbol} {side.value.upper()} {label}: {len(part):,} bars")

        comb = pd.concat(parts) if parts else pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        comb = comb[~comb.index.duplicated(keep="last")].sort_index()
        side_frames[side.value] = comb

    bid_df = side_frames["bid"]
    ask_df = side_frames["ask"][["open", "high", "low", "close"]].rename(
        columns={"open": "ask_open", "high": "ask_high", "low": "ask_low", "close": "ask_close"}
    )
    merged = bid_df.join(ask_df, how="left")
    med_sp = float((merged["ask_close"] - merged["close"]).dropna().median())
    if not np.isfinite(med_sp) or med_sp < 0:
        med_sp = 0.0
    for col in ("open", "high", "low", "close"):
        merged[f"ask_{col}"] = merged[f"ask_{col}"].fillna(merged[col] + med_sp)
    merged["spread"] = (merged["ask_close"] - merged["close"]).clip(lower=0.0)

    cleaned = clean_ohlcv_df(merged, is_h1=True)
    cleaned = cleaned[
        (cleaned.index.tz_convert("UTC") >= start_utc)
        & (cleaned.index.tz_convert("UTC") < end_utc)
    ]
    cleaned.to_csv(out_csv)
    print(
        f"[Saved] {out_csv} ({len(cleaned):,} H1 bars | {cleaned.index.min()} -> {cleaned.index.max()} | "
        f"med_spread={cleaned['spread'].median():.5f}, avg_spread={cleaned['spread'].mean():.5f})"
    )
    return cleaned


def load_route_a_universe(
    symbols: Optional[Tuple[str, ...]] = None,
    start_str: str = ROUTE_A_START,
    end_str: str = ROUTE_A_END,
    refresh: bool = False,
) -> Dict[str, pd.DataFrame]:
    syms = symbols if symbols is not None else tuple(ROUTE_A_INSTRUMENTS.keys())
    out: Dict[str, pd.DataFrame] = {}
    for sym in syms:
        out[sym] = download_h1_symbol(sym, start_str=start_str, end_str=end_str, refresh=refresh)
    return out


def main() -> None:
    configure_console_utf8()
    parser = argparse.ArgumentParser(description="Download 10-year H1 BID+ASK datasets for Route A.")
    parser.add_argument("--start", type=str, default=ROUTE_A_START)
    parser.add_argument("--end", type=str, default=ROUTE_A_END)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    load_route_a_universe(start_str=args.start, end_str=args.end, refresh=args.refresh)


if __name__ == "__main__":
    main()
