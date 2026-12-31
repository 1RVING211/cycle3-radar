#!/usr/bin/env python3
"""
radar/analyzer.py — 雙週期（H1 + M15）Cycle 3 市況、共鳴與雙引擎雷達分析核心（繁體中文・課程原裝用語版）
包含完整幾何點位（假突破洗倉針腳、原生段破結構、訂單禁區／窄幅旗面方框、黃金比率刻度、對家藍線錢），供圖表直接繪製故事。
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from radar.config import (
    CLUSTER_LABEL_ZH,
    COST_GREEN_MAX,
    COST_YELLOW_MAX,
    InstrumentSpec,
    TIER_RISK_SUGGESTION,
    TIER_SHORT_ZH,
    WATCHLIST,
    fmt_px,
    get_cost_in_price,
)
from route_a_engine import (
    _check_h1_strong_origin_leg,
    compute_d1_structure,
    compute_h1_htf_pools,
    compute_h4_context,
    resample_h1_to_d1_hkt06,
    resample_h1_to_h4,
)
from route_b_engine import (
    _compute_h4_range_bounds,
    _compute_monday_open_hkt,
    _has_opposing_mountain,
    _overlap,
)
from strategy import fib_price
from structure import (
    OrderBlock,
    Pivot,
    STATE_BEAR,
    STATE_BULL,
    STATE_MEGAPHONE,
    STATE_RANGE,
    _find_preceding_ob,
    compute_atr,
    detect_confirmed_pivots,
)

POOL_NAME_ZH = {
    "PWH": "上週前頂",
    "PWL": "上週前底",
    "PDH": "前日頂",
    "PDL": "前日底",
    "ASIA_H": "亞盤頂",
    "ASIA_L": "亞盤底",
    "LDN_H": "歐盤頂",
    "LDN_L": "歐盤底",
    "NARROW_FLAG": "窄幅旗面邊界",
    "FLAG_COMPRESS": "窄幅旗面邊緣",
}

ENGINE_NAME_ZH = {
    "S_SNIPER_SWEEP": "維度二・洗 M/W 洗倉撞盤（掛兩槍）",
    "M_FLAG": "維度一・入市四式 3（窄幅旗形突破）",
    "PRE_SWEEP": "把脈預警・已完成洗倉收回（等原生段破結構）",
    "PRE_FLAG": "把脈預警・窄幅旗面壓縮中（留意突破 Bar）",
    "PRE_HTF_ZONE": "把脈預警・已抵 H4 橫行頂底邊界",
}

ENGINE_SHORT_ZH = {
    "S_SNIPER_SWEEP": "洗 M/W 撞盤",
    "M_FLAG": "窄幅旗形突破",
    "PRE_SWEEP": "已洗倉・等原生段",
    "PRE_FLAG": "窄幅旗面壓縮",
    "PRE_HTF_ZONE": "抵 H4 橫行邊界",
}


@dataclass
class SymbolContext:
    symbol: str
    display_name: str
    short_zh: str
    asset_class: str
    asset_group: str
    cluster: str
    cluster_zh: str
    digits: int
    last_price: float
    last_bar_h1: pd.Timestamp
    last_bar_m15: Optional[pd.Timestamp]
    lag_h1_min: float
    lag_m15_min: float
    live_spread: float
    d1_bias: int
    d1_ph: float
    d1_pl: float
    mountain_long_warn: bool
    mountain_short_warn: bool
    h4_state: int
    h4_state_label: str
    h4_range_hi: float
    h4_range_lo: float
    h4_range_pos_pct: float
    h4_zone_tag: str              # "BOTTOM_25" / "MID_BAN" / "TOP_25" / "TREND" / "MEGA_LOCK"
    mon_open: float
    mon_zone_label: str
    is_tue_wed: bool
    dxy_smt_h4: int
    dxy_smt_h1: int
    dxy_smt_note: str
    poc_price: float
    poc_valid_single_peak: bool
    h1_eq_targets: List[Tuple[str, float]]
    pdh: float = np.nan
    pdl: float = np.nan
    h1_status: str = "觀望中"
    m15_status: str = "觀望中"
    context_chart_path: Optional[str] = None


@dataclass
class RadarSignal:
    signal_uid: str
    symbol: str
    timeframe: str                # "H1" / "M15" / "H4/H1"
    alert_level: str              # "LEVEL_2_ACTIONABLE" / "LEVEL_1_WATCHING"
    engine: str                   # 引擎代碼
    engine_zh: str                # 繁體中文引擎名
    direction: int                # +1 做多, -1 做空
    bar_time: pd.Timestamp
    bars_ago: int
    ref_time: pd.Timestamp
    ref_label: str
    ref_label_zh: str
    ref_level: float
    anchor_lo: float
    anchor_hi: float
    entry1_price: float
    entry2_price: Optional[float]
    sl_price: float
    tp1_price: float
    tp2_price: float
    tp3_price: float
    planned_rr_tp1: float
    cost_in_r: float
    cost_status: str              # "GREEN", "YELLOW", "RED"
    score: float
    tier: str
    score_breakdown: Dict[str, float]
    risk_suggestion: str
    summary: str
    sweep_price: float = np.nan
    bos_time: Optional[pd.Timestamp] = None
    bos_price: float = np.nan
    fib_levels: Dict[str, float] = field(default_factory=dict)
    blue_money_target: Optional[float] = None
    chart_path: Optional[str] = None
    cluster: str = ""
    cluster_zh: str = ""
    cluster_rank: int = 1
    cluster_best_sym: str = ""
    cluster_peer_note: str = ""


def _state_label_zh(st: int) -> str:
    if st == STATE_BULL:
        return "上升趨勢 (+1)"
    if st == STATE_BEAR:
        return "下跌趨勢 (-1)"
    if st == STATE_MEGAPHONE:
        return "擴散喇叭形（遠離唔做）"
    return "橫行 (0)"


def compute_session_poc_single_peak(df_h1: pd.DataFrame) -> Tuple[float, bool]:
    if df_h1.empty or "volume" not in df_h1.columns:
        return np.nan, False
    shifted = df_h1.index - pd.Timedelta(hours=6)
    days = shifted.date
    uniq_days = pd.unique(days)
    if len(uniq_days) < 2:
        return np.nan, False
    prev_day = uniq_days[-2]
    sub = df_h1[days == prev_day]
    if len(sub) < 6:
        return np.nan, False

    lo_p, hi_p = float(sub["low"].min()), float(sub["high"].max())
    if not np.isfinite(lo_p) or not np.isfinite(hi_p) or hi_p <= lo_p:
        return np.nan, False

    n_bins = 20
    edges = np.linspace(lo_p, hi_p, n_bins + 1)
    bins_vol = np.zeros(n_bins, dtype=np.float64)
    typ = ((sub["high"] + sub["low"] + sub["close"]) / 3.0).to_numpy(dtype=np.float64)
    vols = sub["volume"].fillna(0.0).to_numpy(dtype=np.float64)
    b_idx = np.clip(np.digitize(typ, edges) - 1, 0, n_bins - 1)
    for k, v in zip(b_idx, vols):
        bins_vol[k] += v

    nz = bins_vol[bins_vol > 0]
    if len(nz) < 4:
        return np.nan, False
    peak_i = int(np.argmax(bins_vol))
    peak_v = float(bins_vol[peak_i])
    med_v = float(np.median(nz))
    poc_px = float(0.5 * (edges[peak_i] + edges[peak_i + 1]))

    has_rival = False
    for j in range(n_bins):
        if abs(j - peak_i) >= 3 and bins_vol[j] >= 0.85 * peak_v:
            has_rival = True
            break
    is_valid = (med_v > 0) and (peak_v >= 1.50 * med_v) and (not has_rival)
    return poc_px, is_valid


def detect_pair_smt(
    sym_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    ref_label: str,
    tf_label: str,
    invert_ref: bool = False,
    max_pivot_age_bars: int = 18,
) -> Tuple[int, str]:
    """偵測任意孖公仔／對照基準（如 DXY、黃金vs白銀、納指vs標普、美日vs美瑞、BTCvsETH）強弱背馳（SMT）。"""
    if sym_df.empty or ref_df.empty or len(sym_df) < 30 or len(ref_df) < 30:
        return 0, ""

    s_atr = compute_atr(sym_df, 14).to_numpy(dtype=np.float64)
    d_atr = compute_atr(ref_df, 14).to_numpy(dtype=np.float64)
    s_pivs, _, _, _, _ = detect_confirmed_pivots(sym_df, s_atr, window_l=3, min_atr_mult=1.0)
    d_pivs, _, _, _, _ = detect_confirmed_pivots(ref_df, d_atr, window_l=3, min_atr_mult=1.0)

    n_s = len(sym_df)
    tol_td = pd.Timedelta(hours=8) if tf_label == "H4" else pd.Timedelta(hours=3)
    s_atr_last = float(s_atr[-1]) if np.isfinite(s_atr[-1]) else 0.0
    d_atr_last = float(d_atr[-1]) if np.isfinite(d_atr[-1]) else 0.0

    s_pls = [p for p in s_pivs if p.kind == -1]
    s_phs = [p for p in s_pivs if p.kind == +1]
    d_pls = [p for p in d_pivs if p.kind == -1]
    d_phs = [p for p in d_pivs if p.kind == +1]

    def _nearest(pivs: List[Pivot], ts: pd.Timestamp) -> Optional[Pivot]:
        best = None
        best_dt = tol_td + pd.Timedelta(seconds=1)
        for p in pivs:
            dt = abs(p.timestamp - ts)
            if dt <= tol_td and dt < best_dt:
                best_dt = dt
                best = p
        return best

    if len(s_pls) >= 2 and (n_s - 1 - s_pls[-1].confirm_idx) <= max_pivot_age_bars:
        p1, p2 = s_pls[-2], s_pls[-1]
        d_target = d_phs if invert_ref else d_pls
        q1, q2 = _nearest(d_target, p1.timestamp), _nearest(d_target, p2.timestamp)
        if q1 is not None and q2 is not None and q1.bar_idx != q2.bar_idx:
            s_lower = p2.price < p1.price - 0.05 * s_atr_last
            s_higher = p2.price > p1.price + 0.05 * s_atr_last
            if invert_ref:
                d_higher = q2.price > q1.price + 0.05 * d_atr_last
                d_fail_hi = q2.price <= q1.price + 0.05 * d_atr_last
                if (s_lower and d_fail_hi) or ((not s_lower) and d_higher):
                    return +1, f"{tf_label} 買升背馳 (對比 {ref_label})"
            else:
                d_lower = q2.price < q1.price - 0.05 * d_atr_last
                if (s_lower and not d_lower) or (s_higher and d_lower):
                    return +1, f"{tf_label} 買升背馳 (對比 {ref_label})"

    if len(s_phs) >= 2 and (n_s - 1 - s_phs[-1].confirm_idx) <= max_pivot_age_bars:
        p1, p2 = s_phs[-2], s_phs[-1]
        d_target = d_pls if invert_ref else d_phs
        q1, q2 = _nearest(d_target, p1.timestamp), _nearest(d_target, p2.timestamp)
        if q1 is not None and q2 is not None and q1.bar_idx != q2.bar_idx:
            s_higher = p2.price > p1.price + 0.05 * s_atr_last
            s_lower = p2.price < p1.price - 0.05 * s_atr_last
            if invert_ref:
                d_lower = q2.price < q1.price - 0.05 * d_atr_last
                d_fail_lo = q2.price >= q1.price - 0.05 * d_atr_last
                if (s_higher and d_fail_lo) or ((not s_higher) and d_lower):
                    return -1, f"{tf_label} 買跌背馳 (對比 {ref_label})"
            else:
                d_higher = q2.price > q1.price + 0.05 * d_atr_last
                if (s_higher and not d_higher) or (s_lower and d_higher):
                    return -1, f"{tf_label} 買跌背馳 (對比 {ref_label})"

    return 0, ""


# 孖公仔同向對照表（用於跨品種 SMT 強弱背馳）
TWIN_SMT_PEER: Dict[str, Tuple[str, str]] = {
    "BTCUSD": ("ETHUSD", "以太幣"),
    "ETHUSD": ("BTCUSD", "比特幣"),
    "XAUUSD": ("XAGUSD", "白銀"),
    "XAGUSD": ("XAUUSD", "黃金"),
    "NAS100": ("SPX500", "標普"),
    "SPX500": ("NAS100", "納指"),
    "USDJPY": ("USDCHF", "美瑞"),
    "USDCHF": ("USDJPY", "美日"),
    "GBPJPY": ("EURJPY", "歐日"),
    "EURJPY": ("GBPJPY", "鎊日"),
}


def detect_symbol_smt(
    symbol: str,
    df_h4: pd.DataFrame,
    df_h1: pd.DataFrame,
    dxy_h4: pd.DataFrame,
    dxy_h1: pd.DataFrame,
    peer_h4_map: Dict[str, pd.DataFrame],
    peer_h1_map: Dict[str, pd.DataFrame],
) -> Tuple[int, int, str]:
    """整合 DXY 貨幣背馳 ＋ 孖公仔強弱背馳（優先保留 H4，其次 H1）。"""
    notes: List[str] = []
    smt_h4, smt_h1 = 0, 0

    # 1. DXY 貨幣背馳（所有美元直盤：歐/鎊/澳反相關，美日/美瑞正相關）
    if symbol in ("EURUSD", "GBPUSD", "AUDUSD", "USDJPY", "USDCHF"):
        inv = symbol in ("EURUSD", "GBPUSD", "AUDUSD")
        d4, n4 = detect_pair_smt(df_h4, dxy_h4, "DXY", "H4", invert_ref=inv)
        d1, n1 = detect_pair_smt(df_h1.tail(250), dxy_h1.tail(250), "DXY", "H1", invert_ref=inv)
        if d4 != 0:
            smt_h4 = d4
            notes.append(n4)
        if d1 != 0:
            smt_h1 = d1
            notes.append(n1)

    # 2. 孖公仔強弱背馳（BTC/ETH、金/銀、納/標、美日/美瑞、鎊日/歐日）
    peer_info = TWIN_SMT_PEER.get(symbol)
    if peer_info is not None:
        p_sym, p_lbl = peer_info
        p_h4 = peer_h4_map.get(p_sym, pd.DataFrame())
        p_h1 = peer_h1_map.get(p_sym, pd.DataFrame())
        if not p_h4.empty:
            t4, tn4 = detect_pair_smt(df_h4, p_h4, p_lbl, "H4", invert_ref=False)
            if t4 != 0:
                if smt_h4 == 0:
                    smt_h4 = t4
                if tn4 not in notes:
                    notes.append(tn4)
        if not p_h1.empty and len(notes) < 2:
            t1, tn1 = detect_pair_smt(df_h1.tail(250), p_h1.tail(250), p_lbl, "H1", invert_ref=False)
            if t1 != 0:
                if smt_h1 == 0:
                    smt_h1 = t1
                if tn1 not in notes:
                    notes.append(tn1)

    return smt_h4, smt_h1, ("｜".join(notes[:2]) or "—")


def _find_h1_eq_blue_money(h1: pd.DataFrame, h1_pivots: List[Pivot], atr_last: float) -> List[Tuple[str, float]]:
    out: List[Tuple[str, float]] = []
    if not np.isfinite(atr_last) or atr_last <= 0 or len(h1) == 0:
        return out
    last_px = float(h1["close"].iloc[-1])
    phs = [p for p in h1_pivots if p.kind == +1][-10:]
    pls = [p for p in h1_pivots if p.kind == -1][-10:]
    for a, b in zip(phs[:-1], phs[1:]):
        if abs(a.price - b.price) <= 0.30 * atr_last:
            lvl = max(a.price, b.price)
            if lvl > last_px:
                out.append(("EQH_MONEY", lvl))
    for a, b in zip(pls[:-1], pls[1:]):
        if abs(a.price - b.price) <= 0.30 * atr_last:
            lvl = min(a.price, b.price)
            if lvl < last_px:
                out.append(("EQL_MONEY", lvl))
    above = sorted([x for x in out if x[0] == "EQH_MONEY"], key=lambda x: x[1] - last_px)[:1]
    below = sorted([x for x in out if x[0] == "EQL_MONEY"], key=lambda x: last_px - x[1])[:1]
    return above + below


def _compute_intraday_pools_m15(df_m15: pd.DataFrame) -> pd.DataFrame:
    idx = df_m15.index
    shifted = idx - pd.Timedelta(hours=6)
    tday = shifted.date
    hrs = idx.hour

    tmp = pd.DataFrame(
        {"high": df_m15["high"].to_numpy(dtype=np.float64), "low": df_m15["low"].to_numpy(dtype=np.float64), "tday": tday, "hr": hrs},
        index=idx,
    )
    d_hl = tmp.groupby("tday", sort=True).agg(dh=("high", "max"), dl=("low", "min"))
    d_hl["pdh"] = d_hl["dh"].shift(1)
    d_hl["pdl"] = d_hl["dl"].shift(1)

    asia_sub = tmp[(tmp["hr"] >= 5) & (tmp["hr"] < 14)]
    a_hl = asia_sub.groupby("tday", sort=True).agg(ah=("high", "max"), al=("low", "min")) if len(asia_sub) else pd.DataFrame(columns=["ah", "al"])

    ldn_sub = tmp[(tmp["hr"] >= 14) & (tmp["hr"] < 19)]
    l_hl = ldn_sub.groupby("tday", sort=True).agg(lh=("high", "max"), ll=("low", "min")) if len(ldn_sub) else pd.DataFrame(columns=["lh", "ll"])

    tday_s = pd.Series(tday, index=idx)
    out = pd.DataFrame(index=idx)
    out["pdh"] = tday_s.map(d_hl["pdh"]).to_numpy(dtype=np.float64)
    out["pdl"] = tday_s.map(d_hl["pdl"]).to_numpy(dtype=np.float64)

    ah_raw = tday_s.map(a_hl["ah"]).to_numpy(dtype=np.float64) if len(a_hl) else np.full(len(idx), np.nan)
    al_raw = tday_s.map(a_hl["al"]).to_numpy(dtype=np.float64) if len(a_hl) else np.full(len(idx), np.nan)
    out["asia_h"] = np.where(hrs >= 14, ah_raw, np.nan)
    out["asia_l"] = np.where(hrs >= 14, al_raw, np.nan)

    lh_raw = tday_s.map(l_hl["lh"]).to_numpy(dtype=np.float64) if len(l_hl) else np.full(len(idx), np.nan)
    ll_raw = tday_s.map(l_hl["ll"]).to_numpy(dtype=np.float64) if len(l_hl) else np.full(len(idx), np.nan)
    out["ldn_h"] = np.where(hrs >= 19, lh_raw, np.nan)
    out["ldn_l"] = np.where(hrs >= 19, ll_raw, np.nan)
    return out


def _score_radar_signal(
    spec: InstrumentSpec,
    ctx: SymbolContext,
    engine: str,
    direction: int,
    bar_ts: pd.Timestamp,
    entry_px: float,
    at_range_edge: bool,
    horiz_cnt: int,
    has_h4_ob_support: bool,
) -> Tuple[float, str, Dict[str, float]]:
    p1 = 1 if ctx.d1_bias == direction else 0
    p2 = 1 if (ctx.h4_state == direction or (ctx.h4_state == STATE_RANGE and at_range_edge)) else 0
    p3 = 1 if engine in ("S_SNIPER_SWEEP", "M_FLAG") else 0
    pw = p1 + p2 + p3
    s_path = 3.0 if pw >= 3 else (1.5 if pw == 2 else 0.0)

    if ctx.d1_bias == direction and ctx.h4_state == direction:
        s_htf = 2.5
    elif ctx.h4_state == direction or (ctx.d1_bias == direction and at_range_edge):
        s_htf = 1.5
    elif ctx.h4_state == STATE_RANGE and at_range_edge:
        s_htf = 0.5
    else:
        s_htf = 0.0

    s_qual = 2.0 if engine in ("S_SNIPER_SWEEP", "M_FLAG") else 1.0
    s_horiz = min(2.0, 0.5 * max(0, horiz_cnt))

    hr = bar_ts.hour
    if spec.session_profile == "HK_INDEX":
        in_sess = (9 <= hr <= 11) or (13 <= hr <= 16)
        s_time = 1.0 if (9 <= hr <= 11) else (0.5 if in_sess else 0.0)
    elif spec.session_profile == "CRYPTO_24_7":
        # 加密貨幣 24/7 運作，歐美重疊流動性最佳；配合星期一開市價有利區再加分
        s_time = 1.0 if (14 <= hr <= 23) else 0.5
        fav_mon = np.isfinite(ctx.mon_open) and ((direction == +1 and entry_px < ctx.mon_open) or (direction == -1 and entry_px > ctx.mon_open))
        if fav_mon:
            s_time += 0.5
    else:
        in_sess = (14 <= hr <= 17) or (19 <= hr <= 23)
        s_time = 0.5 if in_sess else 0.0
        if spec.asset_class_en in ("FX_Majors", "FX_Crosses") or spec.symbol in ("XAUUSD", "XAGUSD"):
            fav_mon = np.isfinite(ctx.mon_open) and ((direction == +1 and entry_px < ctx.mon_open) or (direction == -1 and entry_px > ctx.mon_open))
            if ctx.is_tue_wed and fav_mon:
                s_time += 1.0
            elif ctx.is_tue_wed or fav_mon:
                s_time += 0.5
        else:
            if 20 <= hr <= 23:
                s_time += 0.5

    smt_match = (ctx.dxy_smt_h4 == direction) or (ctx.dxy_smt_h1 == direction)
    poc_match = ctx.poc_valid_single_peak and np.isfinite(ctx.poc_price) and (abs(entry_px - ctx.poc_price) <= 1.2 * max(spec.spread_floor * 50, abs(entry_px) * 0.002))
    s_aux = 1.0 if (smt_match or poc_match or has_h4_ob_support) else 0.0

    total = round(s_path + s_htf + s_qual + s_horiz + s_time + s_aux, 2)
    tier = "S" if total >= 9.0 else ("A" if total >= 7.0 else ("B" if total >= 5.5 else "F"))
    breakdown = {
        "三線博弈覆蓋": s_path,
        "大包細對齊位置": s_htf,
        "原生段動能質量": s_qual,
        "水平共鳴層數": s_horiz,
        "交易所時窗／週節奏": s_time,
        "DXY背馳／POC／H4禁區": s_aux,
    }
    return total, tier, breakdown


def _scan_execution_tf(
    spec: InstrumentSpec,
    ctx: SymbolContext,
    df_exec: pd.DataFrame,
    tf_label: str,
    active_h4_obs: List[OrderBlock],
    h4_atr_last: float,
    recent_bars_window: int = 6,
) -> Tuple[List[RadarSignal], List[RadarSignal]]:
    l2_sigs: List[RadarSignal] = []
    l1_sigs: List[RadarSignal] = []
    if df_exec.empty or len(df_exec) < 80:
        return l2_sigs, l1_sigs
    if ctx.h4_state == STATE_MEGAPHONE:
        return l2_sigs, l1_sigs

    df = df_exec.tail(450).copy()
    atr_s = compute_atr(df, 14)
    atr = atr_s.to_numpy(dtype=np.float64)
    opens = df["open"].to_numpy(dtype=np.float64)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    closes = df["close"].to_numpy(dtype=np.float64)
    spreads = df["spread"].to_numpy(dtype=np.float64) if "spread" in df.columns else np.full(len(df), np.nan)
    times = df.index
    n = len(df)

    _, ph_arr, pl_arr, ph_bar_arr, pl_bar_arr = detect_confirmed_pivots(df, atr, window_l=3, min_atr_mult=1.2)
    pools_df = compute_h1_htf_pools(df) if tf_label == "H1" else _compute_intraday_pools_m15(df)

    origin_legs: Dict[int, dict] = {}
    obs_by_bar: Dict[int, List[OrderBlock]] = {}
    ob_seq = 1
    broken_ph, broken_pl = -1, -1

    for i in range(n):
        if not np.isfinite(atr[i]) or atr[i] <= 0:
            continue
        cph, cpl = ph_arr[i], pl_arr[i]
        cph_b, cpl_b = int(ph_bar_arr[i]), int(pl_bar_arr[i])
        if np.isfinite(cph) and cph_b != broken_ph and closes[i] > cph + 0.15 * atr[i]:
            broken_ph = cph_b
            qual, leg_s = _check_h1_strong_origin_leg(opens, highs, lows, closes, atr[i], i, +1)
            if qual:
                ob = _find_preceding_ob(opens, highs, lows, closes, atr, times, i, leg_s, +1, tf_label, ob_seq, cph)
                if ob is not None:
                    ob.available_at = times[i]
                    obs_by_bar.setdefault(i, []).append(ob)
                    ob_seq += 1
                origin_legs[i] = {"dir": +1, "bos_px": float(cph), "leg_s": leg_s, "leg_start": float(np.min(lows[max(0, leg_s - 2) : i + 1])), "p_ext": float(highs[i]), "ob": ob}
        if np.isfinite(cpl) and cpl_b != broken_pl and closes[i] < cpl - 0.15 * atr[i]:
            broken_pl = cpl_b
            qual, leg_s = _check_h1_strong_origin_leg(opens, highs, lows, closes, atr[i], i, -1)
            if qual:
                ob = _find_preceding_ob(opens, highs, lows, closes, atr, times, i, leg_s, -1, tf_label, ob_seq, cpl)
                if ob is not None:
                    ob.available_at = times[i]
                    obs_by_bar.setdefault(i, []).append(ob)
                    ob_seq += 1
                origin_legs[i] = {"dir": -1, "bos_px": float(cpl), "leg_s": leg_s, "leg_start": float(np.max(highs[max(0, leg_s - 2) : i + 1])), "p_ext": float(lows[i]), "ob": ob}

    active_obs: List[OrderBlock] = []
    pending_sw: List[dict] = []
    conf_sw: List[dict] = []
    track_imp: List[dict] = []
    recent_origs: List[dict] = []

    ob_age_max = 48 if tf_label == "H1" else 64
    bos_win = 10 if tf_label == "H1" else 12
    eval_start = max(20, n - recent_bars_window)

    valid_box = np.isfinite(ctx.h4_range_hi) and np.isfinite(ctx.h4_range_lo) and ctx.h4_range_hi > ctx.h4_range_lo
    box_h = (ctx.h4_range_hi - ctx.h4_range_lo) if valid_box else np.nan

    def _h4_ob_supports(d_dir: int, px: float) -> bool:
        for hob in active_h4_obs:
            if hob.direction == d_dir and not hob.mitigated:
                lo_b, hi_b = min(hob.proximal, hob.distal) - 0.5 * h4_atr_last, max(hob.proximal, hob.distal) + 0.5 * h4_atr_last
                if lo_b <= px <= hi_b:
                    return True
        return False

    def _blue_target(d_dir: int) -> Optional[float]:
        for k, lvl in ctx.h1_eq_targets:
            if d_dir == +1 and k == "EQH_MONEY":
                return lvl
            if d_dir == -1 and k == "EQL_MONEY":
                return lvl
        return None

    for i in range(n):
        atr_i = atr[i]
        if not np.isfinite(atr_i) or atr_i <= 0:
            continue

        kept_obs: List[OrderBlock] = []
        for ob in active_obs:
            if (i - ob.created_bar) > ob_age_max:
                continue
            if ob.direction == +1 and closes[i] < ob.distal:
                ob.mitigated = True
                continue
            if ob.direction == -1 and closes[i] > ob.distal:
                ob.mitigated = True
                continue
            if ob.direction == +1 and lows[i] <= ob.proximal:
                ob.prior_touches += 1
            elif ob.direction == -1 and highs[i] >= ob.proximal:
                ob.prior_touches += 1
            kept_obs.append(ob)
        active_obs = kept_obs
        for nob in obs_by_bar.get(i, []):
            active_obs.append(nob)

        pools_now: List[Tuple[str, int, float]] = []
        if tf_label == "H1":
            for pk, side in (("PWL", -1), ("PWH", +1), ("PDL", -1), ("PDH", +1)):
                val = float(pools_df[pk.lower()].iloc[i])
                if np.isfinite(val):
                    pools_now.append((pk, side, val))
        else:
            for pk, col, side in (("PDL", "pdl", -1), ("PDH", "pdh", +1), ("ASIA_L", "asia_l", -1), ("ASIA_H", "asia_h", +1), ("LDN_L", "ldn_l", -1), ("LDN_H", "ldn_h", +1)):
                val = float(pools_df[col].iloc[i])
                if np.isfinite(val):
                    pools_now.append((pk, side, val))

        p_min, p_max = 0.10 * atr_i, 1.50 * atr_i
        for pk, ps, pp in pools_now:
            if ps == -1 and (pp - lows[i]) >= p_min:
                if not any(sw["side"] == -1 and abs(sw["pool_price"] - pp) <= 0.15 * atr_i and (i - sw["start_bar"]) <= 2 for sw in pending_sw):
                    pending_sw.append({"side": -1, "dir": +1, "pool_kind": pk, "pool_price": pp, "start_bar": i, "ext_px": float(lows[i]), "ext_bar": i})
            elif ps == +1 and (highs[i] - pp) >= p_min:
                if not any(sw["side"] == +1 and abs(sw["pool_price"] - pp) <= 0.15 * atr_i and (i - sw["start_bar"]) <= 2 for sw in pending_sw):
                    pending_sw.append({"side": +1, "dir": -1, "pool_kind": pk, "pool_price": pp, "start_bar": i, "ext_px": float(highs[i]), "ext_bar": i})

        next_p: List[dict] = []
        for sw in pending_sw:
            if sw["dir"] == +1:
                if lows[i] < sw["ext_px"]:
                    sw["ext_px"] = float(lows[i])
                    sw["ext_bar"] = i
                if (sw["pool_price"] - sw["ext_px"]) > p_max:
                    continue
                if closes[i] > sw["pool_price"]:
                    sw["conf_bar"] = i
                    sw["matched"] = False
                    conf_sw.append(sw)
                    continue
            else:
                if highs[i] > sw["ext_px"]:
                    sw["ext_px"] = float(highs[i])
                    sw["ext_bar"] = i
                if (sw["ext_px"] - sw["pool_price"]) > p_max:
                    continue
                if closes[i] < sw["pool_price"]:
                    sw["conf_bar"] = i
                    sw["matched"] = False
                    conf_sw.append(sw)
                    continue
            if (i - sw["start_bar"]) < 2:
                next_p.append(sw)
        pending_sw = next_p
        conf_sw = [sw for sw in conf_sw if (i - sw["conf_bar"]) <= bos_win]

        orig = origin_legs.get(i)
        if orig is not None:
            recent_origs.append({"bos_bar": i, "dir": orig["dir"], "bos_px": orig["bos_px"], "leg_start": orig["leg_start"], "p_ext": orig["p_ext"], "ob": orig["ob"], "used_m": False})
            for sw in reversed(conf_sw):
                if sw["dir"] == orig["dir"] and (i - sw["conf_bar"]) <= bos_win and not sw["matched"]:
                    sw["matched"] = True
                    track_imp.append({"dir": orig["dir"], "sw_bar": sw["ext_bar"], "pool_kind": sw["pool_kind"], "pool_price": sw["pool_price"], "p_sw": sw["ext_px"], "bos_bar": i, "bos_px": orig["bos_px"], "p_ext": orig["p_ext"], "armed": False})
                    break

        recent_origs = [ro for ro in recent_origs if (i - ro["bos_bar"]) <= 12]
        for ro in recent_origs:
            if i > ro["bos_bar"]:
                ro["p_ext"] = max(ro["p_ext"], float(highs[i])) if ro["dir"] == +1 else min(ro["p_ext"], float(lows[i]))

        cost_px, _ = get_cost_in_price(spec, spreads[i] if np.isfinite(spreads[i]) else None)

        # Engine S: 洗 M/W 掃盤 + 強原生段 BOS + OB + 0.50-0.70 Fib
        next_ti: List[dict] = []
        for tr in track_imp:
            if tr["armed"] or (i - tr["bos_bar"]) > 10:
                continue
            d = tr["dir"]
            if i > tr["bos_bar"]:
                tr["p_ext"] = max(tr["p_ext"], float(highs[i])) if d == +1 else min(tr["p_ext"], float(lows[i]))

            at_edge = valid_box and ctx.h4_state == STATE_RANGE and (
                (d == +1 and tr["p_sw"] <= ctx.h4_range_lo + 0.25 * box_h) or (d == -1 and tr["p_sw"] >= ctx.h4_range_hi - 0.25 * box_h)
            )
            ctx_ok = (ctx.d1_bias != -d) and (ctx.h4_state == d or at_edge)
            if not ctx_ok:
                next_ti.append(tr)
                continue

            p_sw, p_ex = tr["p_sw"], tr["p_ext"]
            if (d == +1 and p_ex <= p_sw) or (d == -1 and p_ex >= p_sw):
                next_ti.append(tr)
                continue

            f50, f618, f70 = fib_price(d, p_sw, p_ex, 0.50), fib_price(d, p_sw, p_ex, 0.618), fib_price(d, p_sw, p_ex, 0.70)
            elig_obs = [
                ob for ob in active_obs
                if ob.direction == d and not ob.mitigated and ob.prior_touches == 0
                and ob.created_bar >= tr["sw_bar"] - 2 and _overlap(ob.proximal, ob.distal, f50, f70)
            ]
            if not elig_obs:
                next_ti.append(tr)
                continue
            ch_ob = sorted(elig_obs, key=lambda o: o.created_bar, reverse=True)[0]
            lim1 = min(ch_ob.proximal, f50) if d == +1 else max(ch_ob.proximal, f50)
            lim2 = f618
            eff_en = 0.40 * lim1 + 0.60 * lim2
            sl_px = (p_sw - 0.30 * atr_i) if d == +1 else (p_sw + 0.30 * atr_i)
            sl_dist = (eff_en - sl_px) if d == +1 else (sl_px - eff_en)
            if not (0.55 * atr_i <= sl_dist <= 3.80 * atr_i):
                next_ti.append(tr)
                continue

            tp1_px = p_ex
            tp2_px = fib_price(d, p_sw, p_ex, -0.618)
            tp3_px = fib_price(d, p_sw, p_ex, -1.272)
            r_denom = sl_dist + cost_px
            rr1 = (d * (tp1_px - eff_en) - cost_px) / r_denom
            cost_r = cost_px / r_denom

            if rr1 >= 0.85 and not _has_opposing_mountain(d, eff_en, tp1_px, active_h4_obs, ctx.d1_ph, ctx.d1_pl, h4_atr_last):
                tr["armed"] = True
                if i >= eval_start:
                    c_stat = "GREEN" if cost_r <= COST_GREEN_MAX else ("YELLOW" if cost_r <= COST_YELLOW_MAX else "RED")
                    sc, tier, bkd = _score_radar_signal(spec, ctx, "S_SNIPER_SWEEP", d, times[i], eff_en, at_edge, 3 + int(at_edge), _h4_ob_supports(d, eff_en))
                    if sc >= 5.5:
                        uid = f"{spec.symbol}_{tf_label}_S_{'L' if d==1 else 'S'}_{times[i].strftime('%Y%m%d%H%M')}"
                        pk_zh = POOL_NAME_ZH.get(tr["pool_kind"], tr["pool_kind"])
                        l2_sigs.append(
                            RadarSignal(
                                signal_uid=uid, symbol=spec.symbol, timeframe=tf_label,
                                alert_level="LEVEL_2_ACTIONABLE", engine="S_SNIPER_SWEEP",
                                engine_zh=ENGINE_NAME_ZH["S_SNIPER_SWEEP"], direction=d,
                                bar_time=times[i], bars_ago=(n - 1 - i),
                                ref_time=times[tr["sw_bar"]], ref_label=tr["pool_kind"], ref_label_zh=pk_zh,
                                ref_level=tr["pool_price"],
                                anchor_lo=min(ch_ob.proximal, ch_ob.distal), anchor_hi=max(ch_ob.proximal, ch_ob.distal),
                                entry1_price=lim1, entry2_price=lim2, sl_price=sl_px,
                                tp1_price=tp1_px, tp2_price=tp2_px, tp3_price=tp3_px,
                                planned_rr_tp1=rr1, cost_in_r=cost_r, cost_status=c_stat,
                                score=sc, tier=tier, score_breakdown=bkd,
                                risk_suggestion=TIER_RISK_SUGGESTION[tier],
                                summary=f"已完成「{pk_zh}」假突破洗倉並爆出 {tf_label} 強原生段破結構，新鮮訂單禁區重疊黃金比率 0.50–0.618；建議「掛兩槍」分注（40% 禁區邊皮／60% 0.618）撞盤，止蝕守洗倉針腳外。",
                                sweep_price=p_sw,
                                bos_time=times[tr["bos_bar"]],
                                bos_price=tr["bos_px"],
                                fib_levels={"0.0": p_ex, "0.50": f50, "0.618": f618, "1.0": p_sw},
                                blue_money_target=_blue_target(d),
                            )
                        )
                continue
            next_ti.append(tr)
        track_imp = next_ti

        # Engine M: Setup 3 窄幅旗形突破（無需 Sweep！）
        if i >= eval_start and ctx.h4_state in (STATE_BULL, STATE_BEAR):
            d = ctx.h4_state
            if ctx.d1_bias != -d:
                for ro in reversed(recent_origs):
                    if ro["used_m"] or ro["dir"] != d:
                        continue
                    flen = i - ro["bos_bar"]
                    if not (3 <= flen <= 8):
                        continue
                    fb_hi = float(np.max(highs[ro["bos_bar"] + 1 : i]))
                    fb_lo = float(np.min(lows[ro["bos_bar"] + 1 : i]))
                    fh = fb_hi - fb_lo
                    pspan = abs(ro["p_ext"] - ro["leg_start"])
                    if fh <= 0 or fh > 1.65 * atr_i or pspan <= 0:
                        continue
                    pb_ok = ((ro["p_ext"] - fb_lo) / pspan <= 0.45) if d == +1 else ((fb_hi - ro["p_ext"]) / pspan <= 0.45)
                    if not pb_ok:
                        continue

                    rng = highs[i] - lows[i]
                    body = (closes[i] - opens[i]) if d == +1 else (opens[i] - closes[i])
                    brk = (closes[i] > fb_hi + 0.08 * atr_i and ((closes[i] - lows[i]) / rng) >= 0.70) if d == +1 else (closes[i] < fb_lo - 0.08 * atr_i and ((highs[i] - closes[i]) / rng) >= 0.70)
                    if rng > 0 and body >= 0.45 * atr_i and (body / rng) >= 0.48 and brk:
                        en_px = float(closes[i])
                        sl_px = (fb_lo - 0.25 * atr_i) if d == +1 else (fb_hi + 0.25 * atr_i)
                        sl_dist = abs(en_px - sl_px)
                        if 0.60 * atr_i <= sl_dist <= 2.60 * atr_i:
                            r_denom = sl_dist + cost_px
                            cost_r = cost_px / r_denom
                            tp1_px = en_px + d * 1.50 * r_denom
                            tp2_px = en_px + d * 2.50 * r_denom
                            tp3_px = en_px + d * 4.50 * r_denom
                            if not _has_opposing_mountain(d, en_px, tp1_px, active_h4_obs, ctx.d1_ph, ctx.d1_pl, h4_atr_last):
                                ro["used_m"] = True
                                c_stat = "GREEN" if cost_r <= COST_GREEN_MAX else ("YELLOW" if cost_r <= COST_YELLOW_MAX else "RED")
                                sc, tier, bkd = _score_radar_signal(spec, ctx, "M_FLAG", d, times[i], en_px, False, 2 + int(ro["ob"] is not None), _h4_ob_supports(d, en_px))
                                if sc >= 5.5:
                                    uid = f"{spec.symbol}_{tf_label}_M_{'L' if d==1 else 'S'}_{times[i].strftime('%Y%m%d%H%M')}"
                                    l2_sigs.append(
                                        RadarSignal(
                                            signal_uid=uid, symbol=spec.symbol, timeframe=tf_label,
                                            alert_level="LEVEL_2_ACTIONABLE", engine="M_FLAG",
                                            engine_zh=ENGINE_NAME_ZH["M_FLAG"], direction=d,
                                            bar_time=times[i], bars_ago=(n - 1 - i),
                                            ref_time=times[ro["bos_bar"]], ref_label="NARROW_FLAG",
                                            ref_label_zh="窄幅旗面邊界", ref_level=fb_hi if d == +1 else fb_lo,
                                            anchor_lo=fb_lo, anchor_hi=fb_hi,
                                            entry1_price=en_px, entry2_price=None, sl_price=sl_px,
                                            tp1_price=tp1_px, tp2_price=tp2_px, tp3_price=tp3_px,
                                            planned_rr_tp1=1.50, cost_in_r=cost_r, cost_status=c_stat,
                                            score=sc, tier=tier, score_breakdown=bkd,
                                            risk_suggestion=TIER_RISK_SUGGESTION[tier],
                                            summary=f"順應 H4 趨勢走出強旗桿＋ {flen} 根緊湊窄幅旗面（高度 {fh/atr_i:.2f}×ATR），已見大燭身突破 Bar 乾脆收穿；前方無大圖撞山，止蝕守旗底、餘倉跟結構留尾。",
                                            bos_time=times[ro["bos_bar"]],
                                            bos_price=ro["bos_px"],
                                            blue_money_target=_blue_target(d),
                                        )
                                    )
                                break

    # Level 1 準備起手預警（僅檢查最新一根收盤 K 線）
    last_i = n - 1
    atr_last = atr[last_i]
    if np.isfinite(atr_last) and atr_last > 0:
        # 1) PRE_SWEEP（嚴格排除已被暴力跌破／衝穿失效的假訊號！）
        for sw in reversed(conf_sw):
            if (not sw["matched"]) and (last_i - sw["conf_bar"]) <= 4:
                d = sw["dir"]
                after_start = min(last_i, sw["conf_bar"] + 1)
                if d == +1:
                    if closes[last_i] <= sw["ext_px"] or float(np.min(lows[after_start : last_i + 1])) < sw["ext_px"] - 0.15 * atr_last:
                        continue
                else:
                    if closes[last_i] >= sw["ext_px"] or float(np.max(highs[after_start : last_i + 1])) > sw["ext_px"] + 0.15 * atr_last:
                        continue
                if ctx.d1_bias != -d:
                    pk_zh = POOL_NAME_ZH.get(sw["pool_kind"], sw["pool_kind"])
                    ago = last_i - sw["conf_bar"]
                    sw_dir_zh = "向下" if d == +1 else "向上"
                    wait_dir_zh = "向上買升" if d == +1 else "向下買跌"
                    candle_zh = "飽滿陽燭" if d == +1 else "飽滿陰燭"
                    ob_zh = "上升訂單禁區" if d == +1 else "下跌訂單禁區"
                    brk_zh = "前頂結構" if d == +1 else "前底結構"
                    ext_s = fmt_px(sw["ext_px"], spec.digits)
                    l1_sigs.append(
                        RadarSignal(
                            signal_uid=f"{spec.symbol}_{tf_label}_PRESW_{times[sw['conf_bar']].strftime('%Y%m%d%H%M')}",
                            symbol=spec.symbol, timeframe=tf_label, alert_level="LEVEL_1_WATCHING",
                            engine="PRE_SWEEP", engine_zh=ENGINE_NAME_ZH["PRE_SWEEP"], direction=d,
                            bar_time=times[sw["conf_bar"]], bars_ago=ago,
                            ref_time=times[sw["ext_bar"]], ref_label=sw["pool_kind"], ref_label_zh=pk_zh,
                            ref_level=sw["pool_price"],
                            anchor_lo=min(sw["ext_px"], sw["pool_price"]), anchor_hi=max(sw["ext_px"], sw["pool_price"]),
                            entry1_price=np.nan, entry2_price=None, sl_price=sw["ext_px"] - d * 0.30 * atr_last,
                            tp1_price=np.nan, tp2_price=np.nan, tp3_price=np.nan,
                            planned_rr_tp1=0.0, cost_in_r=0.0, cost_status="GREEN",
                            score=0.0, tier="W", score_breakdown={},
                            risk_suggestion=f"等 {tf_label} 爆出「{wait_dir_zh}」強原生段（3支或以上{candle_zh}）破{brk_zh}",
                            summary=(
                                f"【觀察中｜{tf_label} 等{wait_dir_zh}動能】剛於 {ago} 根 {tf_label} K 線前{sw_dir_zh}假突破洗倉「{pk_zh}」（針腳 {ext_s}）並乾脆收回。"
                                f"現正等待：{tf_label} 爆出「{wait_dir_zh}」強原生段（3 支或以上{candle_zh}）打破近期{brk_zh}，形成新鮮{ob_zh}後，"
                                f"再等回踩「禁區邊皮／黃金比率 0.618」掛兩槍{('買升' if d==1 else '買跌')}（止蝕守針腳 {ext_s} 外）。"
                            ),
                            sweep_price=sw["ext_px"],
                            blue_money_target=_blue_target(d),
                        )
                    )
                    break

        # 2) PRE_FLAG（窄幅旗面壓縮中）
        if ctx.h4_state in (STATE_BULL, STATE_BEAR):
            d = ctx.h4_state
            for ro in reversed(recent_origs):
                flen = last_i - ro["bos_bar"]
                if (not ro["used_m"]) and ro["dir"] == d and (2 <= flen <= 6):
                    fb_hi = float(np.max(highs[ro["bos_bar"] + 1 : last_i + 1]))
                    fb_lo = float(np.min(lows[ro["bos_bar"] + 1 : last_i + 1]))
                    pspan = abs(ro["p_ext"] - ro["leg_start"])
                    pb_ok = pspan > 0 and (((ro["p_ext"] - fb_lo) / pspan <= 0.45) if d == +1 else ((fb_hi - ro["p_ext"]) / pspan <= 0.45))
                    if (fb_hi - fb_lo) <= 1.60 * atr_last and pb_ok:
                        edge_zh = "旗頂" if d == +1 else "旗底"
                        edge_px = fb_hi if d == +1 else fb_lo
                        edge_s = fmt_px(edge_px, spec.digits)
                        wait_dir_zh = "向上買升" if d == +1 else "向下買跌"
                        bar_zh = "大陽燭" if d == +1 else "大陰燭"
                        l1_sigs.append(
                            RadarSignal(
                                signal_uid=f"{spec.symbol}_{tf_label}_PREFL_{times[ro['bos_bar']].strftime('%Y%m%d%H%M')}",
                                symbol=spec.symbol, timeframe=tf_label, alert_level="LEVEL_1_WATCHING",
                                engine="PRE_FLAG", engine_zh=ENGINE_NAME_ZH["PRE_FLAG"], direction=d,
                                bar_time=times[last_i], bars_ago=0,
                                ref_time=times[ro["bos_bar"]], ref_label="FLAG_COMPRESS", ref_label_zh="窄幅旗面邊緣",
                                ref_level=edge_px,
                                anchor_lo=fb_lo, anchor_hi=fb_hi,
                                entry1_price=edge_px, entry2_price=None,
                                sl_price=(fb_lo - 0.25 * atr_last) if d == +1 else (fb_hi + 0.25 * atr_last),
                                tp1_price=np.nan, tp2_price=np.nan, tp3_price=np.nan,
                                planned_rr_tp1=0.0, cost_in_r=0.0, cost_status="GREEN",
                                score=0.0, tier="W", score_breakdown={},
                                risk_suggestion=f"等 {tf_label} 出現「{wait_dir_zh}」{bar_zh}突破 Bar 收穿{edge_zh} {edge_s}",
                                summary=(
                                    f"【觀察中｜{tf_label} 順勢等{wait_dir_zh}突破】順應 H4 {'上升' if d==1 else '下跌'}趨勢走出強旗桿後，"
                                    f"{tf_label} 現正壓縮第 {flen} 根窄幅旗面（高度 {(fb_hi-fb_lo)/atr_last:.2f}×ATR）。"
                                    f"現正等待：{tf_label} 出現「{wait_dir_zh}」大燭身{bar_zh}突破 Bar 乾脆收穿{edge_zh}（{edge_s}），觸發入市四式 3（止蝕守旗{'底' if d==1 else '頂'}外）。"
                                ),
                                bos_time=times[ro["bos_bar"]],
                                bos_price=ro["bos_px"],
                                blue_money_target=_blue_target(d),
                            )
                        )
                        break

        # 3) PRE_HTF_ZONE（抵達 H4 橫行頂底 25% 邊界）
        if tf_label == "H1" and (ctx.h4_zone_tag in ("BOTTOM_25", "TOP_25")):
            d_z = +1 if ctx.h4_zone_tag == "BOTTOM_25" else -1
            side_zh = "橫行底（底諗揸）" if d_z == +1 else "橫行頂（頂諗沽）"
            wait_dir_zh = "向上買升" if d_z == +1 else "向下買跌"
            dbl_zh = "雙底" if d_z == +1 else "雙頂"
            l1_sigs.append(
                RadarSignal(
                    signal_uid=f"{spec.symbol}_H1_PREZONE_{times[last_i].strftime('%Y%m%d%H')}",
                    symbol=spec.symbol, timeframe="H4/H1", alert_level="LEVEL_1_WATCHING",
                    engine="PRE_HTF_ZONE", engine_zh=ENGINE_NAME_ZH["PRE_HTF_ZONE"], direction=d_z,
                    bar_time=times[last_i], bars_ago=0,
                    ref_time=times[last_i], ref_label=f"H4_{ctx.h4_zone_tag}",
                    ref_label_zh=f"H4 {side_zh}",
                    ref_level=ctx.h4_range_lo if d_z == +1 else ctx.h4_range_hi,
                    anchor_lo=ctx.h4_range_lo, anchor_hi=ctx.h4_range_hi,
                    entry1_price=np.nan, entry2_price=None, sl_price=np.nan,
                    tp1_price=np.nan, tp2_price=np.nan, tp3_price=np.nan,
                    planned_rr_tp1=0.0, cost_in_r=0.0, cost_status="GREEN",
                    score=0.0, tier="W", score_breakdown={},
                    risk_suggestion=f"核對 W1/D1 大位後，等 H1/M15 出現「{wait_dir_zh}」2B 洗倉或{dbl_zh}逆停動",
                    summary=(
                        f"【觀察中｜H4 橫行邊界・等 H1/M15 {wait_dir_zh}動能】現價已抵 H4 橫行區「{side_zh}」（區間位置 {ctx.h4_range_pos_pct:.0f}%）。"
                        f"現正等待：先核對 W1/D1 大圖支持阻力，再等 H1 或 M15 出現「{wait_dir_zh}」動能（2B 假突破洗倉收回，或{dbl_zh}逆停動收穿逆勢燭）先切入！"
                    ),
                    blue_money_target=_blue_target(d_z),
                )
            )

    dedup_l2: Dict[Tuple[str, int], RadarSignal] = {}
    for s in l2_sigs:
        dedup_l2[(s.engine, s.direction)] = s
    return list(dedup_l2.values()), l1_sigs


def _rank_correlated_signals(
    signals: List[RadarSignal],
    ctx_by_sym: Dict[str, SymbolContext],
    is_l2: bool,
) -> List[RadarSignal]:
    """
    針對同一相關性單倉鎖分組（如 美日/美瑞、歐/鎊/澳、金/銀、納/標/德、BTC/ETH）且同方向的訊號：
      - 自動評選出「👑 同組首選 (cluster_rank=1)」：高共鳴分 → 低點差成本 → 有背馳印證 → 較新鮮
      - 其他同組品種保留作「📎 同組參考 (cluster_rank>=2)」，方便對照印證而唔重複疊倉！
    """
    for s in signals:
        c = ctx_by_sym[s.symbol]
        s.cluster = c.cluster
        s.cluster_zh = c.cluster_zh
        s.cluster_rank = 1
        s.cluster_best_sym = s.symbol
        s.cluster_peer_note = ""

    groups: Dict[Tuple[str, int], List[RadarSignal]] = {}
    for s in signals:
        groups.setdefault((s.cluster, s.direction), []).append(s)

    for (_, d_dir), grp in groups.items():
        if len(grp) <= 1:
            continue

        def _sort_key(sig: RadarSignal) -> tuple:
            c = ctx_by_sym[sig.symbol]
            smt_hit = int(c.dxy_smt_h4 == d_dir or c.dxy_smt_h1 == d_dir)
            if is_l2:
                return (-sig.score, sig.cost_in_r, -smt_hit, sig.bars_ago, sig.symbol)
            tf_pri = 0 if sig.timeframe == "H1" else (1 if sig.timeframe == "H4/H1" else 2)
            return (tf_pri, -smt_hit, sig.bars_ago, sig.symbol)

        ranked = sorted(grp, key=_sort_key)
        best = ranked[0]
        best_c = ctx_by_sym[best.symbol]
        # 只列出不同品種的同組兄弟作為板塊共振參考（避免同一品種 H1 + M15 自己印證自己）
        peer_names = []
        for other in ranked[1:]:
            if other.symbol != best.symbol:
                oc = ctx_by_sym[other.symbol]
                lbl = f"{oc.short_zh}({other.symbol} {other.timeframe})"
                if lbl not in peer_names:
                    peer_names.append(lbl)

        best.cluster_rank = 1
        best.cluster_best_sym = best.symbol
        if peer_names:
            best.cluster_peer_note = (
                f"🔗 同組板塊印證：{'、'.join(peer_names)} 同步出同向訊號（確認聯動共振，嚴守單倉鎖只開呢隻！）"
            )

        for idx, other in enumerate(ranked[1:], start=2):
            other.cluster_rank = idx
            other.cluster_best_sym = best.symbol
            if other.symbol == best.symbol:
                other.cluster_peer_note = f"📎 同品種多週期呼應（主參考：{best.timeframe}）"
            else:
                other.cluster_peer_note = (
                    f"📎 同組次選參考（{best_c.cluster_zh} 更靚首選：{best_c.display_name} [{best.timeframe}]，嚴守單倉鎖勿疊倉）"
                )

    if is_l2:
        signals.sort(key=lambda s: (0 if s.cluster_rank == 1 else 1, -s.score, s.bars_ago))
    else:
        signals.sort(key=lambda s: (0 if s.cluster_rank == 1 else 1, s.bars_ago, s.symbol))
    return signals


def analyze_watchlist(
    data_map: Dict[str, Dict[str, pd.DataFrame]],
    lag_map: Dict[str, Dict[str, float]],
    dxy_h1: pd.DataFrame,
    tfs: Tuple[str, ...] = ("H1", "M15"),
) -> Tuple[List[SymbolContext], List[RadarSignal], List[RadarSignal]]:
    dxy_h4 = resample_h1_to_h4(dxy_h1) if not dxy_h1.empty else pd.DataFrame()

    # 預先準備所有品種 H4 與 H1 DataFrame，供孖公仔跨品種 SMT 強弱背馳比對
    peer_h1_map: Dict[str, pd.DataFrame] = {}
    peer_h4_map: Dict[str, pd.DataFrame] = {}
    for sym in WATCHLIST:
        df_h1_raw = data_map.get(sym, {}).get("H1", pd.DataFrame())
        if not df_h1_raw.empty and len(df_h1_raw) >= 120:
            peer_h1_map[sym] = df_h1_raw
            peer_h4_map[sym] = resample_h1_to_h4(df_h1_raw)

    contexts: List[SymbolContext] = []
    all_l2: List[RadarSignal] = []
    all_l1: List[RadarSignal] = []

    for sym, spec in WATCHLIST.items():
        if sym not in peer_h1_map:
            continue
        df_h1 = peer_h1_map[sym]
        df_h4 = peer_h4_map[sym]
        df_m15 = data_map[sym].get("M15", pd.DataFrame())

        df_d1 = resample_h1_to_d1_hkt06(df_h1)
        d1_st, _ = compute_d1_structure(df_d1)
        h4_st, h4_pivs, h4_obs = compute_h4_context(df_h4)
        h4_rhi, h4_rlo = _compute_h4_range_bounds(h4_st, h4_pivs)

        d1_last = d1_st.iloc[-2] if len(d1_st) >= 2 else d1_st.iloc[-1]
        h4_last_i = len(h4_st) - 2 if len(h4_st) >= 2 else len(h4_st) - 1
        h4_last = h4_st.iloc[h4_last_i]

        d1_b = int(d1_last["d1_bias"])
        d1_ph = float(d1_last["ph"]) if np.isfinite(d1_last["ph"]) else np.nan
        d1_pl = float(d1_last["pl"]) if np.isfinite(d1_last["pl"]) else np.nan
        st_h4 = int(h4_last["state"])
        h4_atr_last = float(h4_last["atr"]) if np.isfinite(h4_last["atr"]) else float(compute_atr(df_h1, 14).iloc[-1] * 2.0)

        rhi = float(h4_rhi[h4_last_i]) if np.isfinite(h4_rhi[h4_last_i]) else np.nan
        rlo = float(h4_rlo[h4_last_i]) if np.isfinite(h4_rlo[h4_last_i]) else np.nan

        last_px = float(df_m15["close"].iloc[-1]) if not df_m15.empty else float(df_h1["close"].iloc[-1])
        last_sp = float(df_m15["spread"].iloc[-1]) if (not df_m15.empty and "spread" in df_m15.columns) else (float(df_h1["spread"].iloc[-1]) if "spread" in df_h1.columns else spec.spread_floor)
        _, eff_sp = get_cost_in_price(spec, last_sp)

        m_long_warn = bool(np.isfinite(d1_ph) and np.isfinite(h4_atr_last) and last_px < d1_ph < (last_px + 1.0 * h4_atr_last))
        m_short_warn = bool(np.isfinite(d1_pl) and np.isfinite(h4_atr_last) and (last_px - 1.0 * h4_atr_last) < d1_pl < last_px)

        if st_h4 == STATE_MEGAPHONE:
            pos_pct, z_tag = np.nan, "MEGA_LOCK"
        elif st_h4 == STATE_RANGE and np.isfinite(rhi) and np.isfinite(rlo) and rhi > rlo:
            pos_pct = float(np.clip((last_px - rlo) / (rhi - rlo) * 100.0, 0.0, 100.0))
            z_tag = "BOTTOM_25" if pos_pct <= 25.0 else ("TOP_25" if pos_pct >= 75.0 else "MID_BAN")
        else:
            pos_pct, z_tag = np.nan, "TREND"

        mon_arr = _compute_monday_open_hkt(df_h1)
        mon_op = float(mon_arr[-1]) if len(mon_arr) else np.nan
        mon_lbl = "星期一線下（買升有利區）" if (np.isfinite(mon_op) and last_px < mon_op) else "星期一線上（買跌有利區）"
        last_h1_ts = df_h1.index[-1]
        is_tw = last_h1_ts.weekday() in (1, 2)

        smt_h4, smt_h1, smt_note = detect_symbol_smt(sym, df_h4, df_h1, dxy_h4, dxy_h1, peer_h4_map, peer_h1_map)

        poc_px, poc_ok = compute_session_poc_single_peak(df_h1)
        h1_atr_s = compute_atr(df_h1, 14)
        h1_pivs, _, _, _, _ = detect_confirmed_pivots(df_h1.tail(350), h1_atr_s.tail(350).to_numpy(dtype=np.float64), window_l=3, min_atr_mult=1.2)
        eq_money = _find_h1_eq_blue_money(df_h1.tail(350), h1_pivs, float(h1_atr_s.iloc[-1]))

        h1_pools = compute_h1_htf_pools(df_h1.tail(120))
        pdh_val = float(h1_pools["pdh"].iloc[-1]) if len(h1_pools) and np.isfinite(h1_pools["pdh"].iloc[-1]) else np.nan
        pdl_val = float(h1_pools["pdl"].iloc[-1]) if len(h1_pools) and np.isfinite(h1_pools["pdl"].iloc[-1]) else np.nan

        now_ts = df_h1.index[-1]
        act_h4_obs = [ob for ob in h4_obs if (not ob.mitigated) and ob.available_at <= now_ts and (now_ts - ob.available_at) <= pd.Timedelta(days=12)]

        ctx = SymbolContext(
            symbol=sym, display_name=spec.display_name, short_zh=spec.short_zh,
            asset_class=spec.asset_class, asset_group=spec.asset_group,
            cluster=spec.cluster, cluster_zh=CLUSTER_LABEL_ZH.get(spec.cluster, spec.cluster),
            digits=spec.digits, last_price=last_px,
            last_bar_h1=last_h1_ts, last_bar_m15=(df_m15.index[-1] if not df_m15.empty else None),
            lag_h1_min=lag_map[sym].get("H1", float("nan")),
            lag_m15_min=lag_map[sym].get("M15", float("nan")),
            live_spread=eff_sp, d1_bias=d1_b, d1_ph=d1_ph, d1_pl=d1_pl,
            mountain_long_warn=m_long_warn, mountain_short_warn=m_short_warn,
            h4_state=st_h4, h4_state_label=_state_label_zh(st_h4),
            h4_range_hi=rhi, h4_range_lo=rlo, h4_range_pos_pct=pos_pct, h4_zone_tag=z_tag,
            mon_open=mon_op, mon_zone_label=mon_lbl, is_tue_wed=is_tw,
            dxy_smt_h4=smt_h4, dxy_smt_h1=smt_h1, dxy_smt_note=smt_note,
            poc_price=poc_px, poc_valid_single_peak=poc_ok, h1_eq_targets=eq_money,
            pdh=pdh_val, pdl=pdl_val,
        )

        if "H1" in tfs:
            l2_h1, l1_h1 = _scan_execution_tf(spec, ctx, df_h1, "H1", act_h4_obs, h4_atr_last, recent_bars_window=5)
            all_l2.extend(l2_h1)
            all_l1.extend(l1_h1)
            ctx.h1_status = (
                f"可執行：{TIER_SHORT_ZH.get(l2_h1[0].tier, l2_h1[0].tier)} {ENGINE_SHORT_ZH.get(l2_h1[0].engine, '')}"
                if l2_h1
                else (f"預警：{ENGINE_SHORT_ZH.get(l1_h1[0].engine, '')}" if l1_h1 else "觀望中")
            )

        if "M15" in tfs and not df_m15.empty:
            l2_m15, l1_m15 = _scan_execution_tf(spec, ctx, df_m15, "M15", act_h4_obs, h4_atr_last, recent_bars_window=8)
            all_l2.extend(l2_m15)
            all_l1.extend(l1_m15)
            ctx.m15_status = (
                f"可執行：{TIER_SHORT_ZH.get(l2_m15[0].tier, l2_m15[0].tier)} {ENGINE_SHORT_ZH.get(l2_m15[0].engine, '')}"
                if l2_m15
                else (f"預警：{ENGINE_SHORT_ZH.get(l1_m15[0].engine, '')}" if l1_m15 else "觀望中")
            )

        contexts.append(ctx)

    ctx_by_sym = {c.symbol: c for c in contexts}
    all_l2 = _rank_correlated_signals(all_l2, ctx_by_sym, is_l2=True)
    all_l1 = _rank_correlated_signals(all_l1, ctx_by_sym, is_l2=False)
    return contexts, all_l2, all_l1
