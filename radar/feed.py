#!/usr/bin/env python3
"""
radar/feed.py — Fast Incremental Dukascopy BID+ASK Data Sync + ForexFactory Weekly Red-Star Calendar.
Strictly converts all timestamps to Asia/Hong_Kong (HKT, GMT+8) and reports exact data freshness lag.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import dukascopy_python as dp
import numpy as np
import pandas as pd

# Allow importing workspace utilities cleanly when run from root or ./radar
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from data_loader import HKT_TZ, clean_ohlcv_df
from radar.config import (
    DXY_SPEC,
    FF_CACHE_JSON,
    FF_CALENDAR_URL,
    FF_RELEVANT_CURRENCIES,
    H1_BOOTSTRAP_DAYS,
    InstrumentSpec,
    M15_BOOTSTRAP_DAYS,
    RADAR_CACHE_DIR,
    WATCHLIST,
    ensure_radar_dirs,
)

# Quiet down verbose dukascopy info logs during radar refresh
logging.getLogger("dukascopy").setLevel(logging.WARNING)


def _fetch_dp_candles_retry(
    dp_code: str,
    interval: int,
    unit: dp.TimeUnit,
    side: dp.OfferSide,
    start_utc: datetime,
    end_utc: datetime,
    max_retries: int = 3,
) -> pd.DataFrame:
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            candles = dp.fetch_candles(dp_code, interval, unit, side, start_utc, end_utc)
            df = dp.to_dataframe(candles)
            if df is None or len(df) == 0:
                return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
            cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
            df = df[cols].copy()
            df.index = pd.to_datetime(df.index, utc=True)
            df.index.name = "timestamp"
            return df
        except Exception as e:
            last_err = e
            time.sleep(1.5 * attempt)
    raise RuntimeError(f"Dukascopy fetch failed for {dp_code} ({interval} {unit}): {last_err}")


def _load_cached_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    if len(df) == 0:
        return df
    idx = pd.to_datetime(df.index, utc=True)
    df.index = idx.tz_convert(HKT_TZ)
    df.index.name = "timestamp"
    return df.sort_index()


def sync_symbol_tf(
    spec: InstrumentSpec,
    tf: str,
    offline: bool = False,
) -> Tuple[pd.DataFrame, float]:
    """
    Incrementally sync BID+ASK candles for one symbol & timeframe ("H1" or "M15").
    Returns (df_hkt, data_lag_minutes).
    """
    ensure_radar_dirs()
    tf_u = tf.upper()
    assert tf_u in ("H1", "M15")
    cache_csv = RADAR_CACHE_DIR / f"{spec.symbol}_{tf_u}.csv"
    existing = _load_cached_csv(cache_csv)

    now_utc = datetime.now(timezone.utc)
    if offline:
        if len(existing) > 0:
            last_utc = existing.index.max().tz_convert("UTC").to_pydatetime()
            lag_m = max(0.0, (now_utc - last_utc).total_seconds() / 60.0)
            return existing, lag_m
        return pd.DataFrame(), float("nan")

    interval, unit = (1, dp.TimeUnit.HOUR) if tf_u == "H1" else (15, dp.TimeUnit.MINUTE)
    boot_days = H1_BOOTSTRAP_DAYS if tf_u == "H1" else M15_BOOTSTRAP_DAYS

    if len(existing) > 0:
        last_utc = existing.index.max().tz_convert("UTC").to_pydatetime()
        overlap_h = 8 if tf_u == "H1" else 4
        start_utc = max(now_utc - timedelta(days=boot_days), last_utc - timedelta(hours=overlap_h))
    else:
        start_utc = now_utc - timedelta(days=boot_days)

    # Fetch BID and ASK (gracefully fall back to cache if Dukascopy transiently fails on 1 symbol)
    try:
        bid_new = _fetch_dp_candles_retry(spec.dp_code, interval, unit, dp.OfferSide.BID, start_utc, now_utc)
    except Exception as e:
        print(f"      [Warn] {spec.symbol} {tf_u} BID sync skipped ({e}); using cache.")
        if len(existing) > 0:
            last_utc = existing.index.max().tz_convert("UTC").to_pydatetime()
            return existing, max(0.0, (now_utc - last_utc).total_seconds() / 60.0)
        return pd.DataFrame(), float("nan")

    if len(bid_new) == 0 and len(existing) > 0:
        last_utc = existing.index.max().tz_convert("UTC").to_pydatetime()
        return existing, max(0.0, (now_utc - last_utc).total_seconds() / 60.0)

    if len(bid_new) == 0:
        return pd.DataFrame(), float("nan")

    try:
        ask_new = _fetch_dp_candles_retry(spec.dp_code, interval, unit, dp.OfferSide.ASK, start_utc, now_utc)
    except Exception:
        ask_new = pd.DataFrame()
    if len(ask_new) > 0:
        ask_ren = ask_new[["open", "high", "low", "close"]].rename(
            columns={"open": "ask_open", "high": "ask_high", "low": "ask_low", "close": "ask_close"}
        )
        merged = bid_new.join(ask_ren, how="left")
        med_sp = float((merged["ask_close"] - merged["close"]).dropna().median())
        if not np.isfinite(med_sp) or med_sp < 0:
            med_sp = spec.spread_floor
        for col in ("open", "high", "low", "close"):
            merged[f"ask_{col}"] = merged[f"ask_{col}"].fillna(merged[col] + med_sp)
        merged["spread"] = (merged["ask_close"] - merged["close"]).clip(lower=0.0)
    else:
        merged = bid_new.copy()
        for col in ("open", "high", "low", "close"):
            merged[f"ask_{col}"] = merged[col] + spec.spread_floor
        merged["spread"] = spec.spread_floor

    cleaned_new = clean_ohlcv_df(merged, is_h1=(tf_u == "H1"), keep_weekends=spec.keep_weekends)

    if len(existing) > 0:
        combined = pd.concat([existing, cleaned_new])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    else:
        combined = cleaned_new

    # Trim local radar cache to rolling window so it stays super lean & fast
    keep_since = pd.Timestamp(now_utc - timedelta(days=boot_days + 10)).tz_convert(HKT_TZ)
    combined = combined[combined.index >= keep_since]
    combined.to_csv(cache_csv)

    bar_min = 60 if tf_u == "H1" else 15
    last_bar_close_utc = combined.index.max().tz_convert("UTC").to_pydatetime() + timedelta(minutes=bar_min)
    lag_min = max(0.0, (now_utc - last_bar_close_utc).total_seconds() / 60.0)
    return combined, lag_min


def sync_all_market_data(
    symbols: List[str],
    tfs: Tuple[str, ...] = ("H1", "M15"),
    offline: bool = False,
) -> Tuple[Dict[str, Dict[str, pd.DataFrame]], Dict[str, Dict[str, float]], pd.DataFrame]:
    """
    Sync H1 & M15 for all requested tradeable symbols plus DXY H1 for SMT divergence.
    Returns (data_map[sym][tf], lag_map[sym][tf], dxy_h1).
    """
    data_map: Dict[str, Dict[str, pd.DataFrame]] = {}
    lag_map: Dict[str, Dict[str, float]] = {}

    need_tfs = set(tf.upper() for tf in tfs)
    need_tfs.add("H1")  # Always need H1 to build D1 + H4 Layer 1 context!

    for sym in symbols:
        spec = WATCHLIST[sym]
        data_map[sym] = {}
        lag_map[sym] = {}
        for tf_u in sorted(need_tfs):
            df, lag = sync_symbol_tf(spec, tf_u, offline=offline)
            data_map[sym][tf_u] = df
            lag_map[sym][tf_u] = lag

    dxy_h1, _ = sync_symbol_tf(DXY_SPEC, "H1", offline=offline)
    return data_map, lag_map, dxy_h1


def fetch_high_impact_news(force_refresh: bool = False, offline: bool = False) -> Tuple[List[dict], str]:
    """
    Fetch ForexFactory free weekly calendar JSON, cache locally for 4 hours,
    filter High-Impact events for USD/EUR/GBP/JPY/CNY/HKD, and convert timestamps to HKT.
    Returns (events_list, source_status_str).
    """
    ensure_radar_dirs()
    raw_events: List[dict] = []
    status = "Cached"

    use_cache = False
    if FF_CACHE_JSON.exists() and not force_refresh:
        age_sec = time.time() - FF_CACHE_JSON.stat().st_mtime
        if offline or age_sec < 4 * 3600:
            try:
                raw_events = json.loads(FF_CACHE_JSON.read_text(encoding="utf-8"))
                use_cache = True
                status = f"ForexFactory（{int(age_sec // 60)} 分鐘前快取）"
            except Exception:
                use_cache = False

    if not use_cache and not offline:
        try:
            req = urllib.request.Request(
                FF_CALENDAR_URL,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Cycle3Radar/1.0"},
            )
            with urllib.request.urlopen(req, timeout=12) as resp:
                raw_events = json.loads(resp.read().decode("utf-8"))
            FF_CACHE_JSON.write_text(json.dumps(raw_events, ensure_ascii=False, indent=2), encoding="utf-8")
            status = "ForexFactory 實時連線正常"
        except Exception as e:
            if FF_CACHE_JSON.exists():
                try:
                    raw_events = json.loads(FF_CACHE_JSON.read_text(encoding="utf-8"))
                    status = f"ForexFactory 備用快取（{type(e).__name__}）"
                except Exception:
                    status = f"無法連線（{type(e).__name__}）"
            else:
                status = f"無法連線（{type(e).__name__}）"

    now_hkt = pd.Timestamp.now(tz=HKT_TZ)
    parsed: List[dict] = []
    for ev in raw_events:
        if str(ev.get("impact", "")).strip().lower() != "high":
            continue
        ccy = str(ev.get("country", "")).strip().upper()
        if ccy not in FF_RELEVANT_CURRENCIES:
            continue
        d_str = ev.get("date")
        if not d_str:
            continue
        try:
            ts_hkt = pd.Timestamp(d_str).tz_convert(HKT_TZ)
        except Exception:
            continue
        mins_from_now = float((ts_hkt - now_hkt).total_seconds() / 60.0)
        parsed.append(
            {
                "time_hkt": ts_hkt,
                "time_str": ts_hkt.strftime("%Y-%m-%d %H:%M HKT"),
                "weekday": ts_hkt.strftime("%a"),
                "currency": ccy,
                "title": str(ev.get("title", "")).strip(),
                "forecast": str(ev.get("forecast", "") or "—"),
                "previous": str(ev.get("previous", "") or "—"),
                "mins_from_now": mins_from_now,
            }
        )

    # Also merge optional manual ./data/news_calendar.csv if user added custom events
    manual_csv = ROOT_DIR / "data" / "news_calendar.csv"
    if manual_csv.exists():
        try:
            mdf = pd.read_csv(manual_csv)
            for _, row in mdf.iterrows():
                ts_raw = row.get("timestamp") or row.get("time") or row.get("date")
                if pd.isna(ts_raw):
                    continue
                ts_hkt = pd.Timestamp(ts_raw)
                ts_hkt = ts_hkt.tz_localize(HKT_TZ) if ts_hkt.tz is None else ts_hkt.tz_convert(HKT_TZ)
                parsed.append(
                    {
                        "time_hkt": ts_hkt,
                        "time_str": ts_hkt.strftime("%Y-%m-%d %H:%M HKT"),
                        "weekday": ts_hkt.strftime("%a"),
                        "currency": str(row.get("currency", "USD")).upper(),
                        "title": str(row.get("title", row.get("event", "Manual High-Impact"))),
                        "forecast": "—",
                        "previous": "—",
                        "mins_from_now": float((ts_hkt - now_hkt).total_seconds() / 60.0),
                    }
                )
        except Exception:
            pass

    parsed.sort(key=lambda x: x["time_hkt"])
    return parsed, status


def evaluate_news_guard(events: List[dict]) -> Dict[str, object]:
    """
    Evaluate live News Blackout Gate:
      - DANGER  : High-impact event within [-30m, +10m] (CANCEL tight limit orders!)
      - CAUTION : High-impact event within [10m, 120m] ahead
      - CLEAR   : No imminent red-star event
    """
    imminent = [e for e in events if -10.0 <= e["mins_from_now"] <= 30.0]
    soon = [e for e in events if 30.0 < e["mins_from_now"] <= 120.0]
    upcoming_48h = [e for e in events if -60.0 <= e["mins_from_now"] <= 48 * 60.0]

    if imminent:
        level = "DANGER"
        headline = f"🔴 紅星數據黑窗（嚴禁掛緊貼限價單！）：[{imminent[0]['currency']}] {imminent[0]['title']}（{imminent[0]['mins_from_now']:+.0f} 分鐘）"
    elif soon:
        level = "CAUTION"
        headline = f"🟡 紅星數據臨近（留意點差擴張）：[{soon[0]['currency']}] {soon[0]['title']}（{soon[0]['mins_from_now']:.0f} 分鐘後公佈）"
    else:
        level = "CLEAR"
        nxt = [e for e in events if e["mins_from_now"] > 0]
        if nxt:
            hrs = nxt[0]["mins_from_now"] / 60.0
            headline = f"🟢 數據安全窗 — 下一個紅星事件：[{nxt[0]['currency']}] {nxt[0]['title']}（{nxt[0]['time_str']}，約 {hrs:.1f} 小時後）"
        else:
            headline = "🟢 數據安全窗 — 本週已無剩餘 USD/EUR/GBP/JPY/CNY 高衝擊紅星事件"

    return {
        "level": level,
        "headline": headline,
        "imminent": imminent,
        "soon": soon,
        "upcoming_48h": upcoming_48h,
        "all_week": events,
    }
