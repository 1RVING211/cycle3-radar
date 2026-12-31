#!/usr/bin/env python3
"""
route_a_engine.py — Route A (Cycle 3-A: D1/H4 Structure + H1 Swing Execution)
Strict Zero-Lookahead Multi-Timeframe Structure, Signal Engine, and Event-Driven Simulator.

Anti-Lookahead Guarantees:
- D1 pivots confirmed strictly at i+3; D1 features aligned at d1_open + 1 day (06:00 HKT next trading day).
- H4 pivots confirmed strictly at i+3; H4 features & H4 OBs aligned strictly at h4_open + 4 hours.
- H1 pivots confirmed strictly at i+3.
- Conservative intrabar SL-First resolution on same-bar fill+SL or SL+TP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from route_a_loader import ROUTE_A_CLUSTERS, ROUTE_A_COSTS
from strategy import fib_price
from structure import (
    OrderBlock,
    OriginLegEvent,
    Pivot,
    STATE_BEAR,
    STATE_BULL,
    STATE_MEGAPHONE,
    STATE_RANGE,
    _check_origin_leg_criteria,
    _find_preceding_ob,
    compute_atr,
    detect_confirmed_pivots,
)


@dataclass
class RouteAStructure:
    symbol: str
    h1: pd.DataFrame
    h4: pd.DataFrame
    d1: pd.DataFrame
    d1_pivots: List[Pivot]
    h4_pivots: List[Pivot]
    h1_pivots: List[Pivot]
    h4_obs: List[OrderBlock]
    h1_obs: List[OrderBlock]
    origin_legs: Dict[int, OriginLegEvent]
    stats: Dict[str, int] = field(default_factory=dict)


@dataclass
class RouteAConfig:
    name: str = "RA_Core"
    signal_mode: str = "sweep_bos_ob"          # "sweep_bos_ob" or "trend_bos_ob"
    strict_d1_align: bool = False              # False: D1_Bias != -d; True: D1_Bias == d
    entry_mode: str = "split_40_60"            # "split_40_60" or "single_ob_clamped"
    exit_mode: str = "skew_3stage"             # "skew_3stage" or "clean_2stage"
    ob_max_age: int = 48                       # H1 bars (~2 trading days)
    sweep_return_bars: int = 2                 # H1 bars
    sweep_max_depth_atr: float = 1.50
    bos_max_bars: int = 10                     # H1 bars after sweep
    min_net_rr_tp1: float = 0.90               # Soft enough so 1.5x spread doesn't cliff
    max_cost_in_r: float = 0.10
    max_sl_atr: float = 3.50
    sl_atr_buffer: float = 0.30
    trail_atr_mult: float = 0.75
    limit_expiry_bars: int = 24                # 24 H1 bars (~1 trading day)
    split_b2_max_bars_after_b1: int = 12       # 12 H1 bars
    base_risk_pct: float = 0.0050              # 0.50% per setup across 5 independent clusters (max 2.5% simultaneous)
    use_risk_governor: bool = True
    use_bid_ask_spread: bool = True
    spread_multiplier: float = 1.0
    use_spike_guard: bool = True


@dataclass
class RAArmedSetup:
    setup_id: int
    symbol: str
    direction: int
    armed_bar: int
    armed_time: pd.Timestamp
    sweep_bar: int
    sweep_time: pd.Timestamp
    bos_bar: int
    bos_time: pd.Timestamp
    pool_kind: str
    pool_price: float
    p_sweep: float
    p_extreme: float
    ob_id: int
    ob_proximal: float
    ob_distal: float
    limit1_price: float
    limit2_price: Optional[float]
    w1: float
    w2: float
    sl_price: float
    tp1_price: float
    tp2_price: float
    tp3_price: float
    cost_in_price: float
    net_rr_tp1: float
    d1_bias: int
    h4_state: int
    atr_at_arm: float


@dataclass
class RABullet:
    bullet_no: int
    limit_price: float
    risk_dollars: float
    filled: bool = False
    cancelled: bool = False
    closed: bool = False
    entry_bar: Optional[int] = None
    entry_time: Optional[pd.Timestamp] = None
    entry_price: float = 0.0
    cost_in_price: float = 0.0
    r_denom: float = 0.0
    cost_in_r: float = 0.0
    breakeven_price: float = 0.0
    current_sl: float = 0.0
    rem_weight: float = 1.0
    tp1_hit: bool = False
    tp2_hit: bool = False
    tp3_hit: bool = False
    realized_r: float = 0.0
    realized_dollars: float = 0.0
    exit_bar: Optional[int] = None
    exit_time: Optional[pd.Timestamp] = None
    exit_price: float = 0.0
    exit_reason: str = ""


@dataclass
class RAActiveSetup:
    setup: RAArmedSetup
    bullets: List[RABullet]
    bars_armed: int = 0
    bars_since_b1_fill: int = 0
    has_pulled_back: bool = False
    risk_dollars_total: float = 0.0
    equity_at_arm: float = 0.0
    risk_pct_effective: float = 0.0

    def is_any_filled(self) -> bool:
        return any(b.filled for b in self.bullets)

    def is_any_open_or_pending(self) -> bool:
        return any((not b.closed and not b.cancelled) for b in self.bullets)


@dataclass
class RABacktestResult:
    config: RouteAConfig
    trades: pd.DataFrame
    equity_curve: pd.DataFrame
    metrics: Dict[str, object]
    funnel_by_symbol: Dict[str, Dict[str, int]]
    halt_count: int
    setups_armed_total: int
    setups_filled_total: int
    setups_blocked_cluster: int
    setups_blocked_halt: int


def get_ra_cost_in_price(symbol: str, bar_spread: Optional[float], use_bid_ask: bool = True, spread_mult: float = 1.0) -> float:
    spec = ROUTE_A_COSTS[symbol]
    sp = spec["spread_floor"]
    if use_bid_ask and bar_spread is not None and np.isfinite(bar_spread) and bar_spread > 0:
        sp = max(sp, float(bar_spread))
    return (sp * float(spread_mult)) + spec["commission_price"]


def resample_h1_to_h4(df_h1: pd.DataFrame) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    h4 = df_h1.resample("4h", label="left", closed="left").agg(agg)
    return h4.dropna(subset=["open", "high", "low", "close"])


def resample_h1_to_d1_hkt06(df_h1: pd.DataFrame) -> pd.DataFrame:
    """
    Resample closed H1 bars into 06:00 HKT -> 06:00 HKT trading days.
    Each D1 bar is indexed at `Date 06:00 HKT` and closes strictly at `(Date + 1d) 06:00 HKT`.
    """
    shifted = df_h1.copy()
    shifted.index = shifted.index - pd.Timedelta(hours=6)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    d1 = shifted.resample("1D", label="left", closed="left").agg(agg)
    d1 = d1.dropna(subset=["open", "high", "low", "close"])
    d1.index = d1.index + pd.Timedelta(hours=6)
    d1.index.name = "timestamp"
    return d1


def compute_d1_structure(df_d1: pd.DataFrame) -> Tuple[pd.DataFrame, List[Pivot]]:
    """Strictly causal D1 macro bias (L=3, 1.0*ATR, EMA50, 75% retracement invalidation)."""
    d1 = df_d1.copy()
    atr_s = compute_atr(d1, 14)
    d1["atr"] = atr_s
    d1["ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
    atr = atr_s.to_numpy(dtype=np.float64)
    ema50 = d1["ema50"].to_numpy(dtype=np.float64)

    pivots, ph_arr, pl_arr, ph_bar_arr, pl_bar_arr = detect_confirmed_pivots(d1, atr, window_l=3, min_atr_mult=1.0)
    d1["ph"] = ph_arr
    d1["pl"] = pl_arr

    n = len(d1)
    highs = d1["high"].to_numpy(dtype=np.float64)
    lows = d1["low"].to_numpy(dtype=np.float64)
    closes = d1["close"].to_numpy(dtype=np.float64)

    struct_state = np.full(n, STATE_RANGE, dtype=np.int64)
    d1_bias = np.full(n, 0, dtype=np.int64)

    cur_state = STATE_RANGE
    imp_start = np.nan
    imp_end = np.nan
    broken_ph = -1
    broken_pl = -1

    for i in range(n):
        cph, cpl = ph_arr[i], pl_arr[i]
        cph_b, cpl_b = int(ph_bar_arr[i]), int(pl_bar_arr[i])

        bull_bos = np.isfinite(cph) and cph_b != broken_ph and closes[i] > cph
        bear_bos = np.isfinite(cpl) and cpl_b != broken_pl and closes[i] < cpl

        if bull_bos:
            broken_ph = cph_b
            cur_state = STATE_BULL
            imp_start = cpl if np.isfinite(cpl) else float(np.min(lows[max(0, i - 8) : i + 1]))
            imp_end = float(highs[i])
        elif bear_bos:
            broken_pl = cpl_b
            cur_state = STATE_BEAR
            imp_start = cph if np.isfinite(cph) else float(np.max(highs[max(0, i - 8) : i + 1]))
            imp_end = float(lows[i])
        else:
            if cur_state == STATE_BULL:
                if highs[i] > imp_end:
                    imp_end = float(highs[i])
                if np.isfinite(imp_start) and np.isfinite(imp_end) and imp_end > imp_start:
                    if lows[i] <= imp_start + 0.25 * (imp_end - imp_start):
                        cur_state = STATE_RANGE
            elif cur_state == STATE_BEAR:
                if lows[i] < imp_end:
                    imp_end = float(lows[i])
                if np.isfinite(imp_start) and np.isfinite(imp_end) and imp_start > imp_end:
                    if highs[i] >= imp_start - 0.25 * (imp_start - imp_end):
                        cur_state = STATE_RANGE

        struct_state[i] = cur_state
        if cur_state == STATE_BULL and np.isfinite(ema50[i]) and closes[i] > ema50[i]:
            d1_bias[i] = +1
        elif cur_state == STATE_BEAR and np.isfinite(ema50[i]) and closes[i] < ema50[i]:
            d1_bias[i] = -1
        else:
            d1_bias[i] = 0

    d1["struct_state"] = struct_state
    d1["d1_bias"] = d1_bias
    return d1, pivots


def compute_h4_context(df_h4: pd.DataFrame) -> Tuple[pd.DataFrame, List[Pivot], List[OrderBlock]]:
    """Strictly causal H4 state (+1, -1, 0, MEGAPHONE_LOCK), confirmed pivots (L=3), and H4 OBs (+4h)."""
    h4 = df_h4.copy()
    atr_s = compute_atr(h4, 14)
    h4["atr"] = atr_s
    atr = atr_s.to_numpy(dtype=np.float64)

    pivots, ph_arr, pl_arr, ph_bar_arr, pl_bar_arr = detect_confirmed_pivots(h4, atr, window_l=3, min_atr_mult=1.2)
    h4["ph"] = ph_arr
    h4["pl"] = pl_arr

    n = len(h4)
    opens = h4["open"].to_numpy(dtype=np.float64)
    highs = h4["high"].to_numpy(dtype=np.float64)
    lows = h4["low"].to_numpy(dtype=np.float64)
    closes = h4["close"].to_numpy(dtype=np.float64)
    times = h4.index

    states = np.full(n, STATE_RANGE, dtype=np.int64)
    cur_state = STATE_RANGE
    imp_start = np.nan
    imp_end = np.nan
    broken_ph = -1
    broken_pl = -1
    last_bos_dir = 0
    guard_pl, guard_pl_b = np.nan, -1
    guard_ph, guard_ph_b = np.nan, -1
    mega_wait_ph, mega_wait_pl = -1, -1

    h4_obs: List[OrderBlock] = []
    ob_seq = 1

    def _add_h4_ob(bar_i: int, leg_s: int, d_dir: int, bos_px: float) -> None:
        nonlocal ob_seq
        ob = _find_preceding_ob(opens, highs, lows, closes, atr, times, bar_i, leg_s, d_dir, "H4", ob_seq, bos_px)
        if ob is not None:
            ob.available_at = times[bar_i] + pd.Timedelta(hours=4)
            h4_obs.append(ob)
            ob_seq += 1

    for i in range(n):
        cph, cpl = ph_arr[i], pl_arr[i]
        cph_b, cpl_b = int(ph_bar_arr[i]), int(pl_bar_arr[i])

        for ob in h4_obs:
            if ob.mitigated:
                continue
            if ob.direction == +1 and closes[i] < ob.distal:
                ob.mitigated = True
            elif ob.direction == -1 and closes[i] > ob.distal:
                ob.mitigated = True

        bull_bos = np.isfinite(cph) and cph_b != broken_ph and closes[i] > cph
        bear_bos = np.isfinite(cpl) and cpl_b != broken_pl and closes[i] < cpl

        if cur_state == STATE_MEGAPHONE:
            if bull_bos and cph_b > mega_wait_ph:
                qual, leg_s = _check_origin_leg_criteria(opens, highs, lows, closes, atr[i], i, +1)
                if qual:
                    cur_state = STATE_BULL
                    broken_ph = cph_b
                    imp_start = cpl if np.isfinite(cpl) else float(lows[leg_s])
                    imp_end = float(highs[i])
                    last_bos_dir = +1
                    guard_pl, guard_pl_b = cpl, cpl_b
                    _add_h4_ob(i, leg_s, +1, cph)
            elif bear_bos and cpl_b > mega_wait_pl:
                qual, leg_s = _check_origin_leg_criteria(opens, highs, lows, closes, atr[i], i, -1)
                if qual:
                    cur_state = STATE_BEAR
                    broken_pl = cpl_b
                    imp_start = cph if np.isfinite(cph) else float(highs[leg_s])
                    imp_end = float(lows[i])
                    last_bos_dir = -1
                    guard_ph, guard_ph_b = cph, cph_b
                    _add_h4_ob(i, leg_s, -1, cpl)
        else:
            if last_bos_dir == +1 and np.isfinite(guard_pl) and cpl_b == guard_pl_b and closes[i] < guard_pl:
                cur_state = STATE_MEGAPHONE
                broken_pl = cpl_b
                mega_wait_ph, mega_wait_pl = cph_b, cpl_b
            elif last_bos_dir == -1 and np.isfinite(guard_ph) and cph_b == guard_ph_b and closes[i] > guard_ph:
                cur_state = STATE_MEGAPHONE
                broken_ph = cph_b
                mega_wait_ph, mega_wait_pl = cph_b, cpl_b
            elif bull_bos:
                broken_ph = cph_b
                cur_state = STATE_BULL
                imp_start = cpl if np.isfinite(cpl) else float(np.min(lows[max(0, i - 10) : i + 1]))
                imp_end = float(highs[i])
                last_bos_dir = +1
                guard_pl, guard_pl_b = cpl, cpl_b
                qual, leg_s = _check_origin_leg_criteria(opens, highs, lows, closes, atr[i], i, +1)
                if qual:
                    _add_h4_ob(i, leg_s, +1, cph)
            elif bear_bos:
                broken_pl = cpl_b
                cur_state = STATE_BEAR
                imp_start = cph if np.isfinite(cph) else float(np.max(highs[max(0, i - 10) : i + 1]))
                imp_end = float(lows[i])
                last_bos_dir = -1
                guard_ph, guard_ph_b = cph, cph_b
                qual, leg_s = _check_origin_leg_criteria(opens, highs, lows, closes, atr[i], i, -1)
                if qual:
                    _add_h4_ob(i, leg_s, -1, cpl)
            else:
                if cur_state == STATE_BULL:
                    if highs[i] > imp_end:
                        imp_end = float(highs[i])
                    if np.isfinite(imp_start) and np.isfinite(imp_end) and imp_end > imp_start:
                        if lows[i] <= imp_start + 0.25 * (imp_end - imp_start):
                            cur_state = STATE_RANGE
                elif cur_state == STATE_BEAR:
                    if lows[i] < imp_end:
                        imp_end = float(lows[i])
                    if np.isfinite(imp_start) and np.isfinite(imp_end) and imp_start > imp_end:
                        if highs[i] >= imp_start - 0.25 * (imp_start - imp_end):
                            cur_state = STATE_RANGE

        states[i] = cur_state

    h4["state"] = states
    return h4, pivots, h4_obs


def _check_h1_strong_origin_leg(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, atr_val: float, i: int, direction: int
) -> Tuple[bool, int]:
    """
    H1 Qualified Strong Origin Leg:
      (A) >= 2 consecutive same-dir bars with Body/Range >= 0.50 closing in top/bottom 30%, OR
      (B) <= 4 bars displacement >= 2.0 * ATR_H1 AND breakout bar Body >= 0.70 * ATR_H1.
    """
    crit_a = False
    if i >= 1:
        strong = 0
        for k in (i, i - 1):
            rng = highs[k] - lows[k]
            if rng <= 0:
                break
            if (abs(closes[k] - opens[k]) / rng) < 0.50:
                break
            if direction == +1:
                if closes[k] > opens[k] and ((closes[k] - lows[k]) / rng) >= 0.70:
                    strong += 1
            else:
                if closes[k] < opens[k] and ((highs[k] - closes[k]) / rng) >= 0.70:
                    strong += 1
        crit_a = strong >= 2

    lookback = min(4, i + 1)
    start_w = i - lookback + 1
    body_i = abs(closes[i] - opens[i])
    if direction == +1:
        min_idx = start_w + int(np.argmin(lows[start_w : i + 1]))
        disp = closes[i] - lows[min_idx]
        crit_b = (disp >= 2.0 * atr_val) and (closes[i] > opens[i]) and (body_i >= 0.70 * atr_val)
        leg_s = min_idx
    else:
        max_idx = start_w + int(np.argmax(highs[start_w : i + 1]))
        disp = highs[max_idx] - closes[i]
        crit_b = (disp >= 2.0 * atr_val) and (closes[i] < opens[i]) and (body_i >= 0.70 * atr_val)
        leg_s = max_idx

    return (crit_a or crit_b), leg_s


def compute_h1_htf_pools(df_h1: pd.DataFrame) -> pd.DataFrame:
    """Strictly causal Previous Week High/Low (PWH/PWL) and Previous Day High/Low (PDH/PDL) on 06:00 HKT boundary."""
    idx = df_h1.index
    shifted_ts = idx - pd.Timedelta(hours=6)
    tday = shifted_ts.date
    iso = shifted_ts.isocalendar()
    tweek = (iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)).to_numpy()

    tmp = pd.DataFrame(
        {"high": df_h1["high"].to_numpy(dtype=np.float64), "low": df_h1["low"].to_numpy(dtype=np.float64), "tday": tday, "tweek": tweek},
        index=idx,
    )
    d_hl = tmp.groupby("tday", sort=True).agg(dh=("high", "max"), dl=("low", "min"))
    d_hl["pdh"] = d_hl["dh"].shift(1)
    d_hl["pdl"] = d_hl["dl"].shift(1)

    w_hl = tmp.groupby("tweek", sort=True).agg(wh=("high", "max"), wl=("low", "min"))
    w_hl["pwh"] = w_hl["wh"].shift(1)
    w_hl["pwl"] = w_hl["wl"].shift(1)

    out = pd.DataFrame(index=idx)
    out["pdh"] = pd.Series(tday, index=idx).map(d_hl["pdh"]).to_numpy(dtype=np.float64)
    out["pdl"] = pd.Series(tday, index=idx).map(d_hl["pdl"]).to_numpy(dtype=np.float64)
    out["pwh"] = pd.Series(tweek, index=idx).map(w_hl["pwh"]).to_numpy(dtype=np.float64)
    out["pwl"] = pd.Series(tweek, index=idx).map(w_hl["pwl"]).to_numpy(dtype=np.float64)
    return out


def build_route_a_structure(symbol: str, df_h1: pd.DataFrame) -> RouteAStructure:
    """Build complete zero-lookahead D1 + H4 + H1 structure for Route A."""
    df_h4 = resample_h1_to_h4(df_h1)
    df_d1 = resample_h1_to_d1_hkt06(df_h1)

    d1_struct, d1_pivots = compute_d1_structure(df_d1)
    h4_struct, h4_pivots, h4_obs = compute_h4_context(df_h4)

    h1 = df_h1.copy()
    h1["atr"] = compute_atr(h1, 14)

    # Causal rolling spread/range spike guard on H1
    if "spread" in h1.columns:
        med_sp = h1["spread"].rolling(96, min_periods=12).median()
        sp_spike = (h1["spread"] > 3.0 * med_sp).fillna(False).to_numpy(dtype=bool)
    else:
        sp_spike = np.zeros(len(h1), dtype=bool)
    rng_spike = ((h1["high"] - h1["low"]) > 4.0 * h1["atr"]).fillna(False).to_numpy(dtype=bool)
    raw_spike = sp_spike | rng_spike
    prev_spike = np.roll(raw_spike, 1)
    prev_spike[0] = False
    h1["is_spike_guard"] = raw_spike | prev_spike

    h1_left = pd.DataFrame({"timestamp": h1.index})

    # Align D1 strictly at d1_open + 1 day (06:00 HKT next trading day close!)
    d1_merge = d1_struct[["d1_bias", "struct_state", "atr"]].rename(
        columns={"struct_state": "d1_struct_state", "atr": "d1_atr"}
    ).copy()
    d1_merge["available_at"] = d1_merge.index + pd.Timedelta(days=1)
    d1_merge = d1_merge.sort_values("available_at")
    al_d1 = pd.merge_asof(h1_left, d1_merge, left_on="timestamp", right_on="available_at", direction="backward")
    h1["d1_bias"] = al_d1["d1_bias"].fillna(0).astype(np.int64).to_numpy()
    h1["d1_atr"] = al_d1["d1_atr"].to_numpy(dtype=np.float64)

    # Align H4 strictly at h4_open + 4 hours!
    h4_merge = h4_struct[["state", "ph", "pl", "atr"]].rename(
        columns={"state": "h4_state", "ph": "h4_ph", "pl": "h4_pl", "atr": "h4_atr"}
    ).copy()
    h4_merge["available_at"] = h4_merge.index + pd.Timedelta(hours=4)
    h4_merge = h4_merge.sort_values("available_at")
    al_h4 = pd.merge_asof(h1_left, h4_merge, left_on="timestamp", right_on="available_at", direction="backward")
    h1["h4_state"] = al_h4["h4_state"].fillna(STATE_RANGE).astype(np.int64).to_numpy()
    h1["h4_ph"] = al_h4["h4_ph"].to_numpy(dtype=np.float64)
    h1["h4_pl"] = al_h4["h4_pl"].to_numpy(dtype=np.float64)
    h1["h4_atr"] = al_h4["h4_atr"].to_numpy(dtype=np.float64)

    # HTF Liquidity Pools (PWH/PWL, PDH/PDL)
    pools_df = compute_h1_htf_pools(h1)
    for col in pools_df.columns:
        h1[col] = pools_df[col].to_numpy()

    # H1 confirmed pivots (L=3, 1.2*ATR)
    atr_h1 = h1["atr"].to_numpy(dtype=np.float64)
    h1_pivots, ph_arr, pl_arr, ph_bar_arr, pl_bar_arr = detect_confirmed_pivots(h1, atr_h1, window_l=3, min_atr_mult=1.2)
    h1["ph"] = ph_arr
    h1["pl"] = pl_arr
    h1["ph_bar"] = ph_bar_arr
    h1["pl_bar"] = pl_bar_arr

    # Detect Qualified H1 Strong Origin Legs & H1 OBs
    n = len(h1)
    opens = h1["open"].to_numpy(dtype=np.float64)
    highs = h1["high"].to_numpy(dtype=np.float64)
    lows = h1["low"].to_numpy(dtype=np.float64)
    closes = h1["close"].to_numpy(dtype=np.float64)
    times = h1.index

    origin_legs: Dict[int, OriginLegEvent] = {}
    h1_obs: List[OrderBlock] = []
    ob_seq = 1
    broken_ph = -1
    broken_pl = -1

    for i in range(n):
        if not np.isfinite(atr_h1[i]) or atr_h1[i] <= 0:
            continue
        cph, cpl = ph_arr[i], pl_arr[i]
        cph_b, cpl_b = int(ph_bar_arr[i]), int(pl_bar_arr[i])

        if np.isfinite(cph) and cph_b != broken_ph and closes[i] > cph + 0.15 * atr_h1[i]:
            broken_ph = cph_b
            qual, leg_s = _check_h1_strong_origin_leg(opens, highs, lows, closes, atr_h1[i], i, +1)
            if qual:
                ob = _find_preceding_ob(opens, highs, lows, closes, atr_h1, times, i, leg_s, +1, "H1_EXEC", ob_seq, cph)
                if ob is not None:
                    ob.available_at = times[i]  # Execution TF bar close
                    h1_obs.append(ob)
                    ob_seq += 1
                leg_low = float(np.min(lows[max(0, leg_s - 2) : i + 1]))
                origin_legs[i] = OriginLegEvent(i, times[i], +1, float(cph), leg_s, leg_low, ob=ob)

        if np.isfinite(cpl) and cpl_b != broken_pl and closes[i] < cpl - 0.15 * atr_h1[i]:
            broken_pl = cpl_b
            qual, leg_s = _check_h1_strong_origin_leg(opens, highs, lows, closes, atr_h1[i], i, -1)
            if qual:
                ob = _find_preceding_ob(opens, highs, lows, closes, atr_h1, times, i, leg_s, -1, "H1_EXEC", ob_seq, cpl)
                if ob is not None:
                    ob.available_at = times[i]
                    h1_obs.append(ob)
                    ob_seq += 1
                leg_high = float(np.max(highs[max(0, leg_s - 2) : i + 1]))
                origin_legs[i] = OriginLegEvent(i, times[i], -1, float(cpl), leg_s, leg_high, ob=ob)

    stats = {
        "h1_bars": len(h1),
        "h4_bars": len(h4_struct),
        "d1_bars": len(d1_struct),
        "d1_pivots": len(d1_pivots),
        "h4_pivots": len(h4_pivots),
        "h1_pivots": len(h1_pivots),
        "h4_obs": len(h4_obs),
        "h1_obs": len(h1_obs),
        "h1_origin_legs": len(origin_legs),
    }
    return RouteAStructure(
        symbol=symbol, h1=h1, h4=h4_struct, d1=d1_struct,
        d1_pivots=d1_pivots, h4_pivots=h4_pivots, h1_pivots=h1_pivots,
        h4_obs=h4_obs, h1_obs=h1_obs, origin_legs=origin_legs, stats=stats,
    )


def _overlap(a1: float, a2: float, b1: float, b2: float) -> bool:
    lo_a, hi_a = (a1, a2) if a1 <= a2 else (a2, a1)
    lo_b, hi_b = (b1, b2) if b1 <= b2 else (b2, b1)
    return max(lo_a, lo_b) <= min(hi_a, hi_b)


def generate_route_a_signals(struct: RouteAStructure, cfg: RouteAConfig) -> Tuple[Dict[int, RAArmedSetup], Dict[str, int]]:
    """Strictly causal H1 signal generator for Route A (supports both sweep_bos_ob and trend_bos_ob)."""
    h1 = struct.h1
    n = len(h1)
    times = h1.index
    highs = h1["high"].to_numpy(dtype=np.float64)
    lows = h1["low"].to_numpy(dtype=np.float64)
    closes = h1["close"].to_numpy(dtype=np.float64)
    atrs = h1["atr"].to_numpy(dtype=np.float64)
    spreads = h1["spread"].to_numpy(dtype=np.float64) if "spread" in h1.columns else np.full(n, np.nan)
    spike_guard = h1["is_spike_guard"].to_numpy(dtype=bool)

    d1_bias = h1["d1_bias"].to_numpy(dtype=np.int64)
    h4_states = h1["h4_state"].to_numpy(dtype=np.int64)
    h4_ph = h1["h4_ph"].to_numpy(dtype=np.float64)
    h4_pl = h1["h4_pl"].to_numpy(dtype=np.float64)
    pdh = h1["pdh"].to_numpy(dtype=np.float64)
    pdl = h1["pdl"].to_numpy(dtype=np.float64)
    pwh = h1["pwh"].to_numpy(dtype=np.float64)
    pwl = h1["pwl"].to_numpy(dtype=np.float64)

    h1_obs_by_bar: Dict[int, List[OrderBlock]] = {}
    for o in struct.h1_obs:
        h1_obs_by_bar.setdefault(o.created_bar, []).append(
            OrderBlock(
                o.ob_id, "H1_EXEC", o.direction, o.created_bar, o.created_time,
                o.available_at, o.proximal, o.distal, o.bos_price,
            )
        )

    h4_obs_sorted = sorted(
        [
            OrderBlock(
                o.ob_id, "H4", o.direction, o.created_bar, o.created_time,
                o.available_at, o.proximal, o.distal, o.bos_price,
            )
            for o in struct.h4_obs
        ],
        key=lambda o: o.available_at,
    )
    h4_ptr = 0
    active_h4_obs: List[OrderBlock] = []
    active_h1_obs: List[OrderBlock] = []

    pending_sweeps: List[dict] = []
    confirmed_sweeps: List[dict] = []
    tracking_impulses: List[dict] = []

    armed_by_bar: Dict[int, RAArmedSetup] = {}
    setup_seq = 1

    funnel = {
        "sweeps_confirmed": 0,
        "bos_matched": 0,
        "context_passed": 0,
        "ob_fib_passed": 0,
        "sl_valid_passed": 0,
        "no_mountain_passed": 0,
        "rr_cost_passed": 0,
        "spike_passed": 0,
        "armed_setups": 0,
    }

    for i in range(n):
        ts = times[i]
        atr_i = atrs[i]
        if not np.isfinite(atr_i) or atr_i <= 0:
            continue

        while h4_ptr < len(h4_obs_sorted) and h4_obs_sorted[h4_ptr].available_at <= ts:
            active_h4_obs.append(h4_obs_sorted[h4_ptr])
            h4_ptr += 1

        kept_h1: List[OrderBlock] = []
        for ob in active_h1_obs:
            if (i - ob.created_bar) > cfg.ob_max_age:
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
            kept_h1.append(ob)
        active_h1_obs = kept_h1

        kept_h4: List[OrderBlock] = []
        for hob in active_h4_obs:
            if (ts - hob.available_at) > pd.Timedelta(days=10):
                continue
            if hob.direction == +1 and closes[i] < hob.distal:
                hob.mitigated = True
                continue
            if hob.direction == -1 and closes[i] > hob.distal:
                hob.mitigated = True
                continue
            kept_h4.append(hob)
        active_h4_obs = kept_h4

        for new_ob in h1_obs_by_bar.get(i, []):
            active_h1_obs.append(new_ob)

        # Sweep detection (for sweep_bos_ob mode)
        if cfg.signal_mode == "sweep_bos_ob":
            pools_now: List[Tuple[str, int, float]] = []
            if np.isfinite(pwl[i]):
                pools_now.append(("PWL", -1, float(pwl[i])))
            if np.isfinite(pwh[i]):
                pools_now.append(("PWH", +1, float(pwh[i])))
            if np.isfinite(pdl[i]):
                pools_now.append(("PDL", -1, float(pdl[i])))
            if np.isfinite(pdh[i]):
                pools_now.append(("PDH", +1, float(pdh[i])))
            if np.isfinite(h4_pl[i]):
                pools_now.append(("H4_PL", -1, float(h4_pl[i])))
            if np.isfinite(h4_ph[i]):
                pools_now.append(("H4_PH", +1, float(h4_ph[i])))

            p_min = 0.10 * atr_i
            p_max = cfg.sweep_max_depth_atr * atr_i
            for pk, ps, pp in pools_now:
                if ps == -1 and (pp - lows[i]) >= p_min:
                    if not any(sw["side"] == -1 and abs(sw["pool_price"] - pp) <= 0.15 * atr_i and (i - sw["start_bar"]) <= cfg.sweep_return_bars for sw in pending_sweeps):
                        pending_sweeps.append({"side": -1, "direction": +1, "pool_kind": pk, "pool_price": pp, "start_bar": i, "extreme_price": float(lows[i]), "extreme_bar": i})
                elif ps == +1 and (highs[i] - pp) >= p_min:
                    if not any(sw["side"] == +1 and abs(sw["pool_price"] - pp) <= 0.15 * atr_i and (i - sw["start_bar"]) <= cfg.sweep_return_bars for sw in pending_sweeps):
                        pending_sweeps.append({"side": +1, "direction": -1, "pool_kind": pk, "pool_price": pp, "start_bar": i, "extreme_price": float(highs[i]), "extreme_bar": i})

            next_pend: List[dict] = []
            for sw in pending_sweeps:
                if sw["direction"] == +1:
                    if lows[i] < sw["extreme_price"]:
                        sw["extreme_price"] = float(lows[i])
                        sw["extreme_bar"] = i
                    if (sw["pool_price"] - sw["extreme_price"]) > p_max:
                        continue
                    if closes[i] > sw["pool_price"]:
                        sw["confirm_bar"] = i
                        confirmed_sweeps.append(sw)
                        funnel["sweeps_confirmed"] += 1
                        continue
                else:
                    if highs[i] > sw["extreme_price"]:
                        sw["extreme_price"] = float(highs[i])
                        sw["extreme_bar"] = i
                    if (sw["extreme_price"] - sw["pool_price"]) > p_max:
                        continue
                    if closes[i] < sw["pool_price"]:
                        sw["confirm_bar"] = i
                        confirmed_sweeps.append(sw)
                        funnel["sweeps_confirmed"] += 1
                        continue
                if (i - sw["start_bar"]) < cfg.sweep_return_bars:
                    next_pend.append(sw)
            pending_sweeps = next_pend
            confirmed_sweeps = [sw for sw in confirmed_sweeps if (i - sw["confirm_bar"]) <= cfg.bos_max_bars]

        # Match H1 Origin Leg BOS
        ol = struct.origin_legs.get(i)
        if ol is not None:
            if cfg.signal_mode == "sweep_bos_ob":
                matches = [sw for sw in confirmed_sweeps if sw["direction"] == ol.direction and 0 <= (i - sw["confirm_bar"]) <= cfg.bos_max_bars]
                if matches:
                    sw = sorted(matches, key=lambda s: (s["confirm_bar"], -s["extreme_price"] if ol.direction == +1 else s["extreme_price"]))[-1]
                    funnel["bos_matched"] += 1
                    p_ext = float(highs[i]) if ol.direction == +1 else float(lows[i])
                    tracking_impulses.append({
                        "direction": ol.direction, "bos_bar": i, "bos_time": ts,
                        "sweep_bar": sw["extreme_bar"], "sweep_time": times[sw["extreme_bar"]],
                        "pool_kind": sw["pool_kind"], "pool_price": sw["pool_price"],
                        "p_sweep": sw["extreme_price"], "p_extreme": p_ext,
                        "bos_ob_id": ol.ob.ob_id if ol.ob is not None else -1,
                    })
                    confirmed_sweeps = [s for s in confirmed_sweeps if s is not sw]
            elif cfg.signal_mode == "trend_bos_ob":
                funnel["bos_matched"] += 1
                p_ext = float(highs[i]) if ol.direction == +1 else float(lows[i])
                tracking_impulses.append({
                    "direction": ol.direction, "bos_bar": i, "bos_time": ts,
                    "sweep_bar": ol.leg_start_bar, "sweep_time": times[ol.leg_start_bar],
                    "pool_kind": "TREND_BOS", "pool_price": ol.broken_pivot_price,
                    "p_sweep": ol.leg_start_price, "p_extreme": p_ext,
                    "bos_ob_id": ol.ob.ob_id if ol.ob is not None else -1,
                })

        # Evaluate tracked impulses (BOS bar i up to +3 H1 bars)
        still_track: List[dict] = []
        for imp in tracking_impulses:
            d = imp["direction"]
            bsb = i - imp["bos_bar"]
            if bsb > 0:
                if (d == +1 and lows[i] <= imp["p_sweep"]) or (d == -1 and highs[i] >= imp["p_sweep"]):
                    continue
                if d == +1 and highs[i] > imp["p_extreme"]:
                    imp["p_extreme"] = float(highs[i])
                elif d == -1 and lows[i] < imp["p_extreme"]:
                    imp["p_extreme"] = float(lows[i])

            def _keep() -> None:
                if bsb < 3:
                    still_track.append(imp)

            p_sw, p_ex = imp["p_sweep"], imp["p_extreme"]
            if (d == +1 and p_ex <= p_sw) or (d == -1 and p_ex >= p_sw):
                _keep()
                continue

            # Pillar 1: D1 + H4 Context
            st_h4 = int(h4_states[i])
            b_d1 = int(d1_bias[i])
            if st_h4 == STATE_MEGAPHONE or st_h4 != d:
                _keep()
                continue
            if cfg.strict_d1_align or cfg.signal_mode == "trend_bos_ob":
                if b_d1 != d:
                    _keep()
                    continue
            else:
                if b_d1 == -d:
                    _keep()
                    continue
            if not imp.get("c_ctx"):
                funnel["context_passed"] += 1
                imp["c_ctx"] = True

            # Pillar 2/3: H1 OB + Fib [0.382, 0.75]
            f382 = fib_price(d, p_sw, p_ex, 0.382)
            f50 = fib_price(d, p_sw, p_ex, 0.50)
            f618 = fib_price(d, p_sw, p_ex, 0.618)
            f65 = fib_price(d, p_sw, p_ex, 0.65)
            f75 = fib_price(d, p_sw, p_ex, 0.75)

            cand_obs = [
                ob for ob in active_h1_obs
                if ob.direction == d and not ob.mitigated and ob.prior_touches == 0
                and (i - ob.created_bar) <= cfg.ob_max_age
                and _overlap(ob.proximal, ob.distal, f382, f75)
            ]
            if not cand_obs:
                _keep()
                continue
            chosen_ob = next((o for o in cand_obs if o.ob_id == imp["bos_ob_id"]), cand_obs[-1])
            if not imp.get("c_ob"):
                funnel["ob_fib_passed"] += 1
                imp["c_ob"] = True

            # Entry prices
            if cfg.entry_mode == "split_40_60":
                if d == +1:
                    r1, r2 = min(chosen_ob.proximal, f50), f618
                    limit1, limit2 = max(r1, r2), min(r1, r2)
                else:
                    r1, r2 = max(chosen_ob.proximal, f50), f618
                    limit1, limit2 = min(r1, r2), max(r1, r2)
                if abs(limit1 - limit2) < 0.05 * atr_i:
                    limit2, w1, w2 = None, 1.0, 0.0
                else:
                    w1, w2 = 0.40, 0.60
            elif cfg.entry_mode == "single_ob_clamped":
                if d == +1:
                    limit1 = f50 if chosen_ob.proximal > f50 else (f618 if chosen_ob.proximal < f65 else chosen_ob.proximal)
                else:
                    limit1 = f50 if chosen_ob.proximal < f50 else (f618 if chosen_ob.proximal > f65 else chosen_ob.proximal)
                limit2, w1, w2 = None, 1.0, 0.0
            else:
                raise ValueError(f"Unknown entry_mode: {cfg.entry_mode}")

            # SL_Sweep
            sl_px = (p_sw - cfg.sl_atr_buffer * atr_i) if d == +1 else (p_sw + cfg.sl_atr_buffer * atr_i)
            if (d == +1 and not (sl_px < limit1 < p_ex)) or (d == -1 and not (p_ex < limit1 < sl_px)):
                continue
            if limit2 is not None:
                if (d == +1 and not (sl_px < limit2 < p_ex)) or (d == -1 and not (p_ex < limit2 < sl_px)):
                    limit2, w1, w2 = None, 1.0, 0.0

            ref_en = limit1 if limit2 is None else (w1 * limit1 + w2 * limit2)
            if abs(ref_en - sl_px) > cfg.max_sl_atr * atr_i:
                continue
            if not imp.get("c_sl"):
                funnel["sl_valid_passed"] += 1
                imp["c_sl"] = True

            # No-Mountain: no opposing unmitigated H4 OB between entry and TP1 (0.0)
            lo_p, hi_p = (limit1, p_ex) if d == +1 else (p_ex, limit1)
            if any(hob.direction == -d and not hob.mitigated and _overlap(hob.proximal, hob.distal, lo_p, hi_p) for hob in active_h4_obs):
                continue
            if not imp.get("c_nm"):
                funnel["no_mountain_passed"] += 1
                imp["c_nm"] = True

            # Cost & Net R:R Gate
            bar_sp = float(spreads[i]) if np.isfinite(spreads[i]) else None
            cost_px = get_ra_cost_in_price(struct.symbol, bar_sp, use_bid_ask=cfg.use_bid_ask_spread, spread_mult=cfg.spread_multiplier)

            def _rr(epx: float) -> Tuple[float, float]:
                den = abs(epx - sl_px) + cost_px
                return ((abs(p_ex - epx) - cost_px) / den if den > 0 else 0.0), (cost_px / den if den > 0 else 1.0)

            if limit2 is not None:
                r1, c1 = _rr(limit1)
                r2, c2 = _rr(limit2)
                net_rr1 = w1 * r1 + w2 * r2
                cost_r = w1 * c1 + w2 * c2
            else:
                net_rr1, cost_r = _rr(limit1)

            if cost_r > cfg.max_cost_in_r or net_rr1 < cfg.min_net_rr_tp1:
                _keep()
                continue
            if not imp.get("c_rr"):
                funnel["rr_cost_passed"] += 1
                imp["c_rr"] = True

            if cfg.use_spike_guard and spike_guard[i]:
                continue
            funnel["spike_passed"] += 1

            # Target levels
            if cfg.exit_mode == "skew_3stage":
                tp1_px = p_ex
                tp2_px = fib_price(d, p_sw, p_ex, -0.618)
                tp3_px = fib_price(d, p_sw, p_ex, -1.272)
            elif cfg.exit_mode == "clean_2stage":
                tp1_px = fib_price(d, p_sw, p_ex, -0.272)
                tp2_px = tp1_px
                tp3_px = fib_price(d, p_sw, p_ex, -1.0)
            else:
                raise ValueError(f"Unknown exit_mode: {cfg.exit_mode}")

            armed_by_bar[i] = RAArmedSetup(
                setup_id=setup_seq, symbol=struct.symbol, direction=d,
                armed_bar=i, armed_time=ts, sweep_bar=imp["sweep_bar"], sweep_time=imp["sweep_time"],
                bos_bar=imp["bos_bar"], bos_time=imp["bos_time"],
                pool_kind=imp["pool_kind"], pool_price=imp["pool_price"],
                p_sweep=p_sw, p_extreme=p_ex, ob_id=chosen_ob.ob_id,
                ob_proximal=chosen_ob.proximal, ob_distal=chosen_ob.distal,
                limit1_price=limit1, limit2_price=limit2, w1=w1, w2=w2,
                sl_price=sl_px, tp1_price=tp1_px, tp2_price=tp2_px, tp3_price=tp3_px,
                cost_in_price=cost_px, net_rr_tp1=net_rr1,
                d1_bias=b_d1, h4_state=st_h4, atr_at_arm=atr_i,
            )
            setup_seq += 1
            funnel["armed_setups"] += 1

        tracking_impulses = still_track

    return armed_by_bar, funnel


def _calc_r(d: int, en: float, ex: float, cost: float, r_den: float) -> float:
    if r_den <= 0:
        return 0.0
    return (((ex - en) - cost) / r_den) if d == +1 else (((en - ex) - cost) / r_den)


def _tighten(d: int, cur: float, new: float) -> float:
    return max(cur, new) if d == +1 else min(cur, new)


def _add_tdays(start_date, n_days: int):
    d = pd.Timestamp(start_date)
    added = 0
    while added < n_days:
        d += pd.Timedelta(days=1)
        if d.weekday() < 5:
            added += 1
    return d.date()


def compute_ra_metrics(
    trades_df: pd.DataFrame, eq_df: pd.DataFrame, initial_equity: float, armed: int, filled: int, halt_cnt: int
) -> Dict[str, object]:
    n_tr = len(trades_df)
    fill_rate = (filled / armed * 100.0) if armed > 0 else 0.0
    fin_eq = float(eq_df["equity"].iloc[-1]) if len(eq_df) else initial_equity
    ret_pct = (fin_eq / initial_equity - 1.0) * 100.0
    max_dd = float(eq_df["drawdown_pct"].min()) if len(eq_df) else 0.0

    if len(eq_df) >= 2:
        days = max(1.0, (eq_df.index[-1] - eq_df.index[0]).total_seconds() / 86400.0)
        yrs = days / 365.25
        cagr = ((fin_eq / initial_equity) ** (1.0 / yrs) - 1.0) * 100.0 if fin_eq > 0 else -100.0
        dret = eq_df["equity"].pct_change().dropna()
        std = float(dret.std(ddof=1)) if len(dret) > 1 else 0.0
        sharpe = (float(dret.mean()) / std * np.sqrt(252.0)) if std > 1e-12 else 0.0
    else:
        cagr, sharpe = 0.0, 0.0
    calmar = (cagr / abs(max_dd)) if max_dd < -1e-6 else 0.0

    if n_tr > 0:
        rs = trades_df["net_r_setup"].to_numpy(dtype=np.float64)
        rf = trades_df["net_r_filled"].to_numpy(dtype=np.float64)
        pnl = trades_df["pnl_dollars"].to_numpy(dtype=np.float64)
        wr = float((pnl > 0).mean() * 100.0)
        exp_s, exp_f = float(rs.mean()), float(rf.mean())
        wr_arr, lr_arr = rf[rf > 0], rf[rf < 0]
        avg_w = float(wr_arr.mean()) if len(wr_arr) else 0.0
        avg_l = float(lr_arr.mean()) if len(lr_arr) else 0.0
        cost_r = float(trades_df["cost_in_r"].mean())
        gw = float(pnl[pnl > 0].sum())
        gl = float(abs(pnl[pnl < 0].sum()))
        pf = (gw / gl) if gl > 0 else (float("inf") if gw > 0 else 0.0)
        tp1_r = float(trades_df["tp1_hit"].mean() * 100.0)
        tp2_r = float(trades_df["tp2_hit"].mean() * 100.0)
        tp3_r = float(trades_df["tp3_hit"].mean() * 100.0)
    else:
        wr = exp_s = exp_f = avg_w = avg_l = cost_r = pf = tp1_r = tp2_r = tp3_r = 0.0

    return {
        "trades": n_tr, "armed": armed, "fill_rate_pct": fill_rate, "win_rate_pct": wr,
        "avg_expectancy_r": exp_s, "avg_expectancy_r_filled": exp_f,
        "avg_win_r": avg_w, "avg_loss_r": avg_l, "avg_cost_r": cost_r,
        "profit_factor": pf, "total_return_pct": ret_pct, "cagr_pct": cagr,
        "max_dd_pct": max_dd, "calmar": calmar, "sharpe": sharpe,
        "tp1_rate_pct": tp1_r, "tp2_rate_pct": tp2_r, "tp3_rate_pct": tp3_r, "halt_count": halt_cnt,
    }


def run_route_a_backtest(
    structures: Dict[str, RouteAStructure],
    cfg: RouteAConfig,
    initial_equity: float = 100_000.0,
    start_ts: Optional[pd.Timestamp] = None,
    end_ts: Optional[pd.Timestamp] = None,
    precomputed_signals: Optional[Tuple[Dict[str, Dict[int, RAArmedSetup]], Dict[str, Dict[str, int]]]] = None,
    symbols_subset: Optional[Tuple[str, ...]] = None,
) -> RABacktestResult:
    symbols = list(symbols_subset) if symbols_subset is not None else list(structures.keys())

    if precomputed_signals is not None:
        all_am, all_fn = precomputed_signals
        armed_maps = {s: all_am[s] for s in symbols}
        funnel_by_symbol = {s: all_fn[s] for s in symbols}
    else:
        armed_maps, funnel_by_symbol = {}, {}
        for s in symbols:
            am, fn = generate_route_a_signals(structures[s], cfg)
            armed_maps[s] = am
            funnel_by_symbol[s] = fn

    arrays: Dict[str, dict] = {}
    all_ts: List[pd.DatetimeIndex] = []
    for sym in symbols:
        df = structures[sym].h1
        idx = df.index
        mask = np.ones(len(df), dtype=bool)
        if start_ts is not None:
            mask &= idx >= start_ts
        if end_ts is not None:
            mask &= idx < end_ts
        all_ts.append(idx[mask])
        arrays[sym] = {
            "ts_to_pos": {t: p for p, t in enumerate(idx)},
            "high": df["high"].to_numpy(dtype=np.float64),
            "low": df["low"].to_numpy(dtype=np.float64),
            "close": df["close"].to_numpy(dtype=np.float64),
            "atr": df["atr"].to_numpy(dtype=np.float64),
            "ph": df["ph"].to_numpy(dtype=np.float64),
            "pl": df["pl"].to_numpy(dtype=np.float64),
            "ph_bar": df["ph_bar"].to_numpy(dtype=np.int64),
            "pl_bar": df["pl_bar"].to_numpy(dtype=np.int64),
            "spread": df["spread"].to_numpy(dtype=np.float64) if "spread" in df.columns else np.full(len(df), np.nan),
        }

    master_timeline = pd.DatetimeIndex(sorted(set().union(*[set(x) for x in all_ts])))

    equity = float(initial_equity)
    peak_equity = float(initial_equity)
    week_start_eq = float(initial_equity)
    last_wk = None
    halt_until = None
    halt_count = 0

    active: Dict[str, Optional[RAActiveSetup]] = {s: None for s in symbols}
    completed: List[dict] = []
    armed_tot = filled_tot = blk_cluster = blk_halt = 0
    eq_dates: List[pd.Timestamp] = []
    eq_vals: List[float] = []
    last_snap = None

    def _finalize(sym: str, st: RAActiveSetup) -> None:
        nonlocal filled_tot
        fil = [b for b in st.bullets if b.filled]
        if not fil:
            return
        filled_tot += 1
        r_tot = st.risk_dollars_total
        r_fil = sum(b.risk_dollars for b in fil)
        pnl = sum(b.realized_dollars for b in fil)
        avg_en = float(np.average([b.entry_price for b in fil], weights=[b.risk_dollars for b in fil]))
        avg_cr = float(np.average([b.cost_in_r for b in fil], weights=[b.risk_dollars for b in fil]))
        en_t = min(b.entry_time for b in fil if b.entry_time is not None)
        ex_t = max(b.exit_time for b in fil if b.exit_time is not None)
        reasons = "+".join(sorted({b.exit_reason for b in fil}))
        s = st.setup
        completed.append({
            "setup_id": s.setup_id, "symbol": sym, "direction": "LONG" if s.direction == +1 else "SHORT",
            "d1_bias": s.d1_bias, "h4_state": s.h4_state, "pool_kind": s.pool_kind, "pool_price": s.pool_price,
            "sweep_time": s.sweep_time, "bos_time": s.bos_time, "armed_time": s.armed_time,
            "entry_time": en_t, "exit_time": ex_t, "bullets_filled": len(fil), "bullets_total": len(st.bullets),
            "p_sweep": s.p_sweep, "p_extreme": s.p_extreme, "ob_proximal": s.ob_proximal, "ob_distal": s.ob_distal,
            "entry_price": avg_en, "sl_price": s.sl_price, "tp1_price": s.tp1_price, "tp2_price": s.tp2_price, "tp3_price": s.tp3_price,
            "cost_in_price": s.cost_in_price, "cost_in_r": avg_cr, "planned_net_rr_tp1": s.net_rr_tp1,
            "risk_pct_eff": st.risk_pct_effective, "risk_dollars_setup": r_tot, "risk_dollars_filled": r_fil,
            "pnl_dollars": pnl, "net_r_setup": (pnl / r_tot) if r_tot > 0 else 0.0,
            "net_r_filled": (pnl / r_fil) if r_fil > 0 else 0.0,
            "tp1_hit": any(b.tp1_hit for b in fil), "tp2_hit": any(b.tp2_hit for b in fil), "tp3_hit": any(b.tp3_hit for b in fil),
            "exit_reason": reasons, "equity_after": equity,
        })

    for ts in master_timeline:
        shifted = ts - pd.Timedelta(hours=6)
        iso = shifted.isocalendar()
        wk_k = f"{iso.year}-{iso.week}"
        if wk_k != last_wk:
            week_start_eq = equity
            last_wk = wk_k
        tday = shifted.date()

        # PHASE 1: Existing positions & limits
        for sym in symbols:
            st = active[sym]
            if st is None:
                continue
            pos = arrays[sym]["ts_to_pos"].get(ts)
            if pos is None:
                continue
            arr = arrays[sym]
            h_px, l_px, c_px, atr_px = arr["high"][pos], arr["low"][pos], arr["close"][pos], arr["atr"][pos]
            s = st.setup
            d = s.direction
            st.bars_armed += 1
            if st.is_any_filled():
                st.bars_since_b1_fill += 1

            any_fil = st.is_any_filled()
            for b in st.bullets:
                if not b.filled and not b.cancelled and not b.closed:
                    if not any_fil and st.bars_armed > cfg.limit_expiry_bars:
                        b.cancelled = True
                        b.exit_reason = "EXPIRE_24H"
                    elif any_fil and b.bullet_no == 2:
                        if st.bullets[0].closed:
                            b.cancelled = True
                            b.exit_reason = "CANCEL_L1_CLOSED"
                        elif st.bars_since_b1_fill > cfg.split_b2_max_bars_after_b1:
                            b.cancelled = True
                            b.exit_reason = "EXPIRE_B2_12H"

            # 0.0 touch before fill after >=25% pullback
            span = abs(s.p_extreme - s.p_sweep)
            pb_th = (s.p_extreme - 0.25 * span) if d == +1 else (s.p_extreme + 0.25 * span)
            if not st.has_pulled_back:
                if (d == +1 and l_px <= pb_th) or (d == -1 and h_px >= pb_th):
                    st.has_pulled_back = True
            t_zero = (d == +1 and h_px >= s.p_extreme) or (d == -1 and l_px <= s.p_extreme)
            if st.has_pulled_back and t_zero and not any_fil:
                for b in st.bullets:
                    if not b.filled and not b.cancelled and not b.closed:
                        wf = (d == +1 and l_px <= b.limit_price) or (d == -1 and h_px >= b.limit_price)
                        if not wf:
                            b.cancelled = True
                            b.exit_reason = "EXPIRE_TP1_TOUCH"

            # Limit fills (conservative SL-First on same bar)
            for b in st.bullets:
                if b.filled or b.cancelled or b.closed:
                    continue
                if (d == +1 and l_px <= b.limit_price) or (d == -1 and h_px >= b.limit_price):
                    b.filled = True
                    b.entry_bar = pos
                    b.entry_time = ts
                    b.entry_price = b.limit_price
                    bar_sp = float(arr["spread"][pos]) if np.isfinite(arr["spread"][pos]) else None
                    b.cost_in_price = get_ra_cost_in_price(sym, bar_sp, use_bid_ask=cfg.use_bid_ask_spread, spread_mult=cfg.spread_multiplier)
                    b.r_denom = abs(b.entry_price - s.sl_price) + b.cost_in_price
                    b.cost_in_r = (b.cost_in_price / b.r_denom) if b.r_denom > 0 else 0.0
                    b.breakeven_price = (b.entry_price + b.cost_in_price) if d == +1 else (b.entry_price - b.cost_in_price)
                    b.current_sl = s.sl_price

                    if (d == +1 and l_px <= b.current_sl) or (d == -1 and h_px >= b.current_sl):
                        pr = _calc_r(d, b.entry_price, b.current_sl, b.cost_in_price, b.r_denom)
                        dd_amt = b.rem_weight * pr * b.risk_dollars
                        b.realized_r += b.rem_weight * pr
                        b.realized_dollars += dd_amt
                        equity += dd_amt
                        b.rem_weight = 0.0
                        b.closed = True
                        b.exit_bar = pos
                        b.exit_time = ts
                        b.exit_price = b.current_sl
                        b.exit_reason = "SL_SAME_BAR"

            # Open management (SL checked FIRST)
            for b in st.bullets:
                if not b.filled or b.closed:
                    continue
                if b.entry_bar != pos:
                    if (d == +1 and l_px <= b.current_sl) or (d == -1 and h_px >= b.current_sl):
                        pr = _calc_r(d, b.entry_price, b.current_sl, b.cost_in_price, b.r_denom)
                        dd_amt = b.rem_weight * pr * b.risk_dollars
                        b.realized_r += b.rem_weight * pr
                        b.realized_dollars += dd_amt
                        equity += dd_amt
                        b.rem_weight = 0.0
                        b.closed = True
                        b.exit_bar = pos
                        b.exit_time = ts
                        b.exit_price = b.current_sl
                        b.exit_reason = "TRAIL_OR_BE_AFTER_TP2" if b.tp2_hit else ("SL_OR_BE_AFTER_TP1" if b.tp1_hit else "SL")
                        continue

                if b.bullet_no == 1 and len(st.bullets) > 1:
                    b2 = st.bullets[1]
                    if not b2.filled and not b2.cancelled and not b2.closed:
                        fav = h_px if d == +1 else l_px
                        if _calc_r(d, b.entry_price, fav, b.cost_in_price, b.r_denom) >= 1.0:
                            b2.cancelled = True
                            b2.exit_reason = "CANCEL_L1_1R"

                if cfg.exit_mode == "skew_3stage":
                    if not b.tp1_hit:
                        if (d == +1 and h_px >= s.tp1_price) or (d == -1 and l_px <= s.tp1_price):
                            b.tp1_hit = True
                            w = min(0.25, b.rem_weight)
                            pr = _calc_r(d, b.entry_price, s.tp1_price, b.cost_in_price, b.r_denom)
                            dd_amt = w * pr * b.risk_dollars
                            b.realized_r += w * pr
                            b.realized_dollars += dd_amt
                            equity += dd_amt
                            b.rem_weight -= w
                            sl_h = (b.entry_price - 0.5 * b.r_denom + b.cost_in_price) if d == +1 else (b.entry_price + 0.5 * b.r_denom - b.cost_in_price)
                            b.current_sl = _tighten(d, b.current_sl, sl_h)

                    if b.tp1_hit and not b.tp2_hit and b.rem_weight > 1e-9:
                        if (d == +1 and h_px >= s.tp2_price) or (d == -1 and l_px <= s.tp2_price):
                            b.tp2_hit = True
                            w = min(0.40, b.rem_weight)
                            pr = _calc_r(d, b.entry_price, s.tp2_price, b.cost_in_price, b.r_denom)
                            dd_amt = w * pr * b.risk_dollars
                            b.realized_r += w * pr
                            b.realized_dollars += dd_amt
                            equity += dd_amt
                            b.rem_weight -= w
                            b.current_sl = _tighten(d, b.current_sl, b.breakeven_price)

                    if b.tp2_hit and b.rem_weight > 1e-9:
                        if (d == +1 and h_px >= s.tp3_price) or (d == -1 and l_px <= s.tp3_price):
                            b.tp3_hit = True
                            w = b.rem_weight
                            pr = _calc_r(d, b.entry_price, s.tp3_price, b.cost_in_price, b.r_denom)
                            dd_amt = w * pr * b.risk_dollars
                            b.realized_r += w * pr
                            b.realized_dollars += dd_amt
                            equity += dd_amt
                            b.rem_weight = 0.0
                            b.closed = True
                            b.exit_bar = pos
                            b.exit_time = ts
                            b.exit_price = s.tp3_price
                            b.exit_reason = "TP3_RUNNER"
                            continue

                        if d == +1:
                            pl_b, pl_p = int(arr["pl_bar"][pos]), arr["pl"][pos]
                            if b.entry_bar is not None and pl_b > b.entry_bar and np.isfinite(pl_p) and np.isfinite(atr_px):
                                tr = float(pl_p) - cfg.trail_atr_mult * float(atr_px)
                                if tr < c_px:
                                    b.current_sl = _tighten(d, b.current_sl, tr)
                        else:
                            ph_b, ph_p = int(arr["ph_bar"][pos]), arr["ph"][pos]
                            if b.entry_bar is not None and ph_b > b.entry_bar and np.isfinite(ph_p) and np.isfinite(atr_px):
                                tr = float(ph_p) + cfg.trail_atr_mult * float(atr_px)
                                if tr > c_px:
                                    b.current_sl = _tighten(d, b.current_sl, tr)

                elif cfg.exit_mode == "clean_2stage":
                    if not b.tp1_hit:
                        if (d == +1 and h_px >= s.tp1_price) or (d == -1 and l_px <= s.tp1_price):
                            b.tp1_hit = True
                            b.tp2_hit = True
                            w = min(0.50, b.rem_weight)
                            pr = _calc_r(d, b.entry_price, s.tp1_price, b.cost_in_price, b.r_denom)
                            dd_amt = w * pr * b.risk_dollars
                            b.realized_r += w * pr
                            b.realized_dollars += dd_amt
                            equity += dd_amt
                            b.rem_weight -= w
                            b.current_sl = _tighten(d, b.current_sl, b.breakeven_price)

                    if b.tp1_hit and b.rem_weight > 1e-9:
                        if (d == +1 and h_px >= s.tp3_price) or (d == -1 and l_px <= s.tp3_price):
                            b.tp3_hit = True
                            w = b.rem_weight
                            pr = _calc_r(d, b.entry_price, s.tp3_price, b.cost_in_price, b.r_denom)
                            dd_amt = w * pr * b.risk_dollars
                            b.realized_r += w * pr
                            b.realized_dollars += dd_amt
                            equity += dd_amt
                            b.rem_weight = 0.0
                            b.closed = True
                            b.exit_bar = pos
                            b.exit_time = ts
                            b.exit_price = s.tp3_price
                            b.exit_reason = "TP3_RUNNER"
                            continue

                        if d == +1:
                            pl_b, pl_p = int(arr["pl_bar"][pos]), arr["pl"][pos]
                            if b.entry_bar is not None and pl_b > b.entry_bar and np.isfinite(pl_p) and np.isfinite(atr_px):
                                tr = float(pl_p) - cfg.trail_atr_mult * float(atr_px)
                                if tr < c_px:
                                    b.current_sl = _tighten(d, b.current_sl, tr)
                        else:
                            ph_b, ph_p = int(arr["ph_bar"][pos]), arr["ph"][pos]
                            if b.entry_bar is not None and ph_b > b.entry_bar and np.isfinite(ph_p) and np.isfinite(atr_px):
                                tr = float(ph_p) + cfg.trail_atr_mult * float(atr_px)
                                if tr > c_px:
                                    b.current_sl = _tighten(d, b.current_sl, tr)

            if not st.is_any_open_or_pending():
                _finalize(sym, st)
                active[sym] = None

        if equity > peak_equity:
            peak_equity = equity
        eq_dd = (equity - peak_equity) / peak_equity if peak_equity > 0 else 0.0
        wk_dd = (equity - week_start_eq) / week_start_eq if week_start_eq > 0 else 0.0

        if cfg.use_risk_governor:
            paused = (halt_until is not None) and (tday < halt_until)
            if not paused and (eq_dd <= -0.12 or wk_dd <= -0.04):
                halt_until = _add_tdays(tday, 3)
                halt_count += 1
                if wk_dd <= -0.04:
                    week_start_eq = equity

        # PHASE 2: Arm new setups (Cluster Correlation Lock + Risk Governor)
        for sym in symbols:
            pos = arrays[sym]["ts_to_pos"].get(ts)
            if pos is None:
                continue
            cand = armed_maps[sym].get(pos)
            if cand is None or active[sym] is not None:
                continue
            if cfg.use_risk_governor and halt_until is not None and tday < halt_until:
                blk_halt += 1
                continue
            my_cluster = ROUTE_A_CLUSTERS.get(sym, sym)
            if any(active[o] is not None and ROUTE_A_CLUSTERS.get(o, o) == my_cluster for o in symbols if o != sym):
                blk_cluster += 1
                continue

            dd_scale = 0.5 if (cfg.use_risk_governor and eq_dd <= -0.06) else 1.0
            eff_r = cfg.base_risk_pct * dd_scale
            r_tot = equity * eff_r

            bullets: List[RABullet] = []
            if cand.limit2_price is not None and cand.w2 > 0:
                bullets.append(RABullet(1, cand.limit1_price, cand.w1 * r_tot))
                bullets.append(RABullet(2, cand.limit2_price, cand.w2 * r_tot))
            else:
                bullets.append(RABullet(1, cand.limit1_price, r_tot))

            active[sym] = RAActiveSetup(cand, bullets, risk_dollars_total=r_tot, equity_at_arm=equity, risk_pct_effective=eff_r)
            armed_tot += 1

        if tday != last_snap:
            eq_dates.append(ts)
            eq_vals.append(equity)
            last_snap = tday

    # Force-close open trades at end of period
    for sym in symbols:
        st = active[sym]
        if st is None:
            continue
        last_ts = master_timeline[-1] if len(master_timeline) else None
        last_pos = len(arrays[sym]["close"]) - 1
        c_px = arrays[sym]["close"][last_pos]
        for b in st.bullets:
            if b.filled and not b.closed:
                pr = _calc_r(st.setup.direction, b.entry_price, c_px, b.cost_in_price, b.r_denom)
                dd_amt = b.rem_weight * pr * b.risk_dollars
                b.realized_r += b.rem_weight * pr
                b.realized_dollars += dd_amt
                equity += dd_amt
                b.rem_weight = 0.0
                b.closed = True
                b.exit_bar = last_pos
                b.exit_time = last_ts
                b.exit_price = c_px
                b.exit_reason = "EOD_CLOSE"
            elif not b.filled and not b.cancelled:
                b.cancelled = True
                b.exit_reason = "EOD_CANCEL"
        _finalize(sym, st)
        active[sym] = None

    if len(master_timeline):
        eq_dates.append(master_timeline[-1])
        eq_vals.append(equity)

    trades_df = pd.DataFrame(completed)
    eq_df = pd.DataFrame({"equity": eq_vals}, index=pd.DatetimeIndex(eq_dates, name="timestamp"))
    eq_df = eq_df[~eq_df.index.duplicated(keep="last")]
    eq_df["peak"] = eq_df["equity"].cummax()
    eq_df["drawdown_pct"] = (eq_df["equity"] - eq_df["peak"]) / eq_df["peak"] * 100.0

    metrics = compute_ra_metrics(trades_df, eq_df, initial_equity, armed_tot, filled_tot, halt_count)
    return RABacktestResult(
        config=cfg, trades=trades_df, equity_curve=eq_df, metrics=metrics,
        funnel_by_symbol=funnel_by_symbol, halt_count=halt_count,
        setups_armed_total=armed_tot, setups_filled_total=filled_tot,
        setups_blocked_cluster=blk_cluster, setups_blocked_halt=blk_halt,
    )
