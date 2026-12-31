#!/usr/bin/env python3
"""
route_b_engine.py — Cycle 3-B (Route B: Regime-Routed 4-Engine Unified Framework)
Strictly Zero-Lookahead Multi-Timeframe Structure, 4 Complementary Engines (M / B / R / S),
Additive 0-12 Confluence Scorer, and Event-Driven Portfolio Simulator.

Zero Overwrites: Completely separate from v1.1 / v1.2 / v2.0 / v2.1 / Route A.
Reuses cached 10.25-year (2016-2026) H1 BID+ASK datasets in ./data/h1/.

Anti-Lookahead Guarantees:
- D1 pivots strictly at i+3; D1 features aligned at d1_open + 1 day (06:00 HKT next trading day).
- H4 pivots strictly at i+3; H4 state, H4 range bounds, and H4 OBs aligned strictly at h4_open + 4 hours.
- H1 pivots strictly at i+3; all signals evaluated at H1 bar i close and executed strictly at bar >= i+1.
- Conservative intrabar SL-First resolution on same-bar fill+SL or SL+TP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from route_a_engine import (
    _check_h1_strong_origin_leg,
    compute_d1_structure,
    compute_h1_htf_pools,
    compute_h4_context,
    get_ra_cost_in_price,
    resample_h1_to_d1_hkt06,
    resample_h1_to_h4,
)
from route_a_loader import ROUTE_A_ASSET_CLASS, ROUTE_A_CLUSTERS
from strategy import fib_price
from structure import (
    OrderBlock,
    OriginLegEvent,
    Pivot,
    STATE_BEAR,
    STATE_BULL,
    STATE_MEGAPHONE,
    STATE_RANGE,
    _find_preceding_ob,
    compute_atr,
    detect_confirmed_pivots,
)

ENGINE_M = "M_FLAG"
ENGINE_B = "B_BREAK_RETEST"
ENGINE_R = "R_RANGE_FADE"
ENGINE_S = "S_SNIPER_SWEEP"
ALL_ENGINES = (ENGINE_M, ENGINE_B, ENGINE_R, ENGINE_S)


@dataclass
class RouteBStructure:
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
class RouteBConfig:
    name: str = "RB_Unified_All4"
    enabled_engines: Tuple[str, ...] = ALL_ENGINES
    min_score: float = 5.5                 # Tier B floor (5.5); HighScore variant uses 7.5
    use_tiered_sizing: bool = True         # Tier S: 1.25x, Tier A: 1.0x, Tier B: 0.6x
    base_risk_pct: float = 0.0050          # 0.50% base risk per setup (5 independent clusters)
    max_cost_in_r: float = 0.10
    sl_atr_buffer: float = 0.25
    sweep_sl_atr_buffer: float = 0.30
    trail_atr_mult: float = 0.75
    ob_max_age: int = 48
    limit_expiry_bars: int = 24
    split_b2_max_bars_after_b1: int = 12
    use_risk_governor: bool = True
    use_bid_ask_spread: bool = True
    spread_multiplier: float = 1.0
    use_spike_guard: bool = True


@dataclass
class RBArmedSetup:
    setup_id: int
    symbol: str
    engine: str                            # M_FLAG / B_BREAK_RETEST / R_RANGE_FADE / S_SNIPER_SWEEP
    order_kind: str                        # "MARKET_NEXT_OPEN" or "LIMIT_SPLIT"
    direction: int                         # +1 or -1
    armed_bar: int
    armed_time: pd.Timestamp
    ref_bar: int                           # Flagpole BOS / Breakout bar / Sweep bar / Range touch bar
    ref_time: pd.Timestamp
    ref_level: float                       # Flag top/bot, BOS level, Range boundary, or Pool price
    ref_label: str
    p_anchor_lo: float                     # Visual anchor (OB/flag/range low)
    p_anchor_hi: float                     # Visual anchor (OB/flag/range high)
    entry1_price: float                    # Market planned price or Limit 1 price
    entry2_price: Optional[float]          # Limit 2 price (Engine S only)
    w1: float
    w2: float
    sl_price: float
    tp1_price: float
    tp2_price: float
    tp3_price: float
    exit_style: str                        # "AGGRESSIVE_3STAGE", "BALANCED_3STAGE", "CONSERVATIVE_RANGE"
    score: float                           # 0.0 - 12.0
    tier: str                              # "S", "A", "B"
    pathways_count: int                    # 1, 2, or 3 (Triple-Overlap proxy)
    d1_bias: int
    h4_state: int
    atr_at_arm: float
    cost_in_price: float
    planned_rr_tp1: float


@dataclass
class RBBullet:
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
class RBActiveSetup:
    setup: RBArmedSetup
    bullets: List[RBBullet]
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
class RBBacktestResult:
    config: RouteBConfig
    trades: pd.DataFrame
    equity_curve: pd.DataFrame
    metrics: Dict[str, object]
    engine_counts: Dict[str, int]
    halt_count: int
    setups_armed_total: int
    setups_filled_total: int
    setups_blocked_cluster: int
    setups_blocked_halt: int


def _overlap(a1: float, a2: float, b1: float, b2: float) -> bool:
    lo_a, hi_a = (a1, a2) if a1 <= a2 else (a2, a1)
    lo_b, hi_b = (b1, b2) if b1 <= b2 else (b2, b1)
    return max(lo_a, lo_b) <= min(hi_a, hi_b)


def _compute_h4_range_bounds(h4_struct: pd.DataFrame, h4_pivots: List[Pivot]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Strictly causal H4 Range Box upper/lower bounds from last 2 confirmed H4 PH and last 2 confirmed H4 PL.
    Each pivot is ONLY visible starting at pv.confirm_idx (= pv.bar_idx + 3).
    """
    n = len(h4_struct)
    r_hi = np.full(n, np.nan, dtype=np.float64)
    r_lo = np.full(n, np.nan, dtype=np.float64)
    piv_by_conf: Dict[int, List[Pivot]] = {}
    for pv in h4_pivots:
        if 0 <= pv.confirm_idx < n:
            piv_by_conf.setdefault(pv.confirm_idx, []).append(pv)

    recent_phs: List[float] = []
    recent_pls: List[float] = []
    for i in range(n):
        for pv in piv_by_conf.get(i, []):
            if pv.kind == +1:
                recent_phs.append(pv.price)
                if len(recent_phs) > 2:
                    recent_phs.pop(0)
            else:
                recent_pls.append(pv.price)
                if len(recent_pls) > 2:
                    recent_pls.pop(0)
        if len(recent_phs) >= 2 and len(recent_pls) >= 2:
            hi = max(recent_phs)
            lo = min(recent_pls)
            if hi > lo:
                r_hi[i] = hi
                r_lo[i] = lo
    return r_hi, r_lo


def _compute_monday_open_hkt(df_h1: pd.DataFrame) -> np.ndarray:
    """Strictly causal weekly open price (first H1 bar open at/after Monday 06:00 HKT)."""
    idx = df_h1.index
    shifted = idx - pd.Timedelta(hours=6)
    iso = shifted.isocalendar()
    tweek = (iso.year.astype(str) + "-" + iso.week.astype(str).str.zfill(2)).to_numpy()
    opens = df_h1["open"].to_numpy(dtype=np.float64)
    mon_open = np.full(len(df_h1), np.nan, dtype=np.float64)
    cur_wk = None
    cur_op = np.nan
    for i in range(len(df_h1)):
        if tweek[i] != cur_wk:
            cur_wk = tweek[i]
            cur_op = opens[i]
        mon_open[i] = cur_op
    return mon_open


def build_route_b_structure(symbol: str, df_h1: pd.DataFrame) -> RouteBStructure:
    """Build complete zero-lookahead D1 + H4 + H1 structure with Range Box & Reverse-Stop-Move features."""
    df_h4 = resample_h1_to_h4(df_h1)
    df_d1 = resample_h1_to_d1_hkt06(df_h1)

    d1_struct, d1_pivots = compute_d1_structure(df_d1)
    h4_struct, h4_pivots, h4_obs = compute_h4_context(df_h4)
    h4_rhi, h4_rlo = _compute_h4_range_bounds(h4_struct, h4_pivots)
    h4_struct["range_hi"] = h4_rhi
    h4_struct["range_lo"] = h4_rlo

    h1 = df_h1.copy()
    h1["atr"] = compute_atr(h1, 14)

    # Causal rolling volume median (for Volume confirmation score)
    if "volume" in h1.columns:
        h1["vol_med48"] = h1["volume"].rolling(48, min_periods=12).median()
    else:
        h1["vol_med48"] = np.nan

    # Causal spread & range spike guard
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
    d1_merge = d1_struct[["d1_bias", "struct_state", "ph", "pl", "atr"]].rename(
        columns={"struct_state": "d1_struct_state", "ph": "d1_ph", "pl": "d1_pl", "atr": "d1_atr"}
    ).copy()
    d1_merge["available_at"] = d1_merge.index + pd.Timedelta(days=1)
    d1_merge = d1_merge.sort_values("available_at")
    al_d1 = pd.merge_asof(h1_left, d1_merge, left_on="timestamp", right_on="available_at", direction="backward")
    h1["d1_bias"] = al_d1["d1_bias"].fillna(0).astype(np.int64).to_numpy()
    h1["d1_ph"] = al_d1["d1_ph"].to_numpy(dtype=np.float64)
    h1["d1_pl"] = al_d1["d1_pl"].to_numpy(dtype=np.float64)
    h1["d1_atr"] = al_d1["d1_atr"].to_numpy(dtype=np.float64)

    # Align H4 strictly at h4_open + 4 hours!
    h4_merge = h4_struct[["state", "ph", "pl", "atr", "range_hi", "range_lo"]].rename(
        columns={
            "state": "h4_state",
            "ph": "h4_ph",
            "pl": "h4_pl",
            "atr": "h4_atr",
            "range_hi": "h4_range_hi",
            "range_lo": "h4_range_lo",
        }
    ).copy()
    h4_merge["available_at"] = h4_merge.index + pd.Timedelta(hours=4)
    h4_merge = h4_merge.sort_values("available_at")
    al_h4 = pd.merge_asof(h1_left, h4_merge, left_on="timestamp", right_on="available_at", direction="backward")
    h1["h4_state"] = al_h4["h4_state"].fillna(STATE_RANGE).astype(np.int64).to_numpy()
    h1["h4_ph"] = al_h4["h4_ph"].to_numpy(dtype=np.float64)
    h1["h4_pl"] = al_h4["h4_pl"].to_numpy(dtype=np.float64)
    h1["h4_atr"] = al_h4["h4_atr"].to_numpy(dtype=np.float64)
    h1["h4_range_hi"] = al_h4["h4_range_hi"].to_numpy(dtype=np.float64)
    h1["h4_range_lo"] = al_h4["h4_range_lo"].to_numpy(dtype=np.float64)

    # HTF Liquidity Pools (PWH/PWL, PDH/PDL) + Monday 06:00 HKT Open
    pools_df = compute_h1_htf_pools(h1)
    for col in pools_df.columns:
        h1[col] = pools_df[col].to_numpy()
    h1["mon_open"] = _compute_monday_open_hkt(h1)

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
                    ob.available_at = times[i]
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
    return RouteBStructure(
        symbol=symbol,
        h1=h1,
        h4=h4_struct,
        d1=d1_struct,
        d1_pivots=d1_pivots,
        h4_pivots=h4_pivots,
        h1_pivots=h1_pivots,
        h4_obs=h4_obs,
        h1_obs=h1_obs,
        origin_legs=origin_legs,
        stats=stats,
    )


def _is_reverse_stop_move(
    opens: np.ndarray, highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, atr_i: float, i: int, direction: int
) -> bool:
    """
    Objective causal H1 '逆、停、動 / 吞沒' signal candle check at bar i:
    - Strong directional move bar: body/range >= 0.48, close in top/bottom 30%, body >= 0.45 * ATR.
    - Engulfs / closes beyond at least one opposing candle within [i-2, i-1].
    """
    if i < 2 or not np.isfinite(atr_i) or atr_i <= 0:
        return False
    rng = highs[i] - lows[i]
    if rng <= 0:
        return False
    body = abs(closes[i] - opens[i])
    if (body / rng) < 0.48 or body < 0.45 * atr_i:
        return False

    if direction == +1:
        if closes[i] <= opens[i]:
            return False
        if ((closes[i] - lows[i]) / rng) < 0.70:
            return False
        opp_opens = [opens[k] for k in (i - 1, i - 2) if closes[k] < opens[k]]
        if not opp_opens:
            # Allow engulfing a small pause doji if bar i-2 was bearish
            return (closes[i - 1] <= opens[i - 1] or abs(closes[i - 1] - opens[i - 1]) < 0.25 * atr_i) and closes[i] > highs[i - 1]
        return closes[i] > max(opp_opens)
    else:
        if closes[i] >= opens[i]:
            return False
        if ((highs[i] - closes[i]) / rng) < 0.70:
            return False
        opp_opens = [opens[k] for k in (i - 1, i - 2) if closes[k] > opens[k]]
        if not opp_opens:
            return (closes[i - 1] >= opens[i - 1] or abs(closes[i - 1] - opens[i - 1]) < 0.25 * atr_i) and closes[i] < lows[i - 1]
        return closes[i] < min(opp_opens)


def _has_opposing_mountain(
    direction: int,
    entry_px: float,
    target_px: float,
    active_h4_obs: List[OrderBlock],
    d1_ph: float,
    d1_pl: float,
    h4_atr: float,
) -> bool:
    """Layer 1 'No Mountain / 唔撞山' check: opposing unmitigated H4 OB or D1 major pivot blocking space."""
    if direction == +1:
        lo_z, hi_z = entry_px, target_px
        for hob in active_h4_obs:
            if hob.direction == -1 and not hob.mitigated:
                if _overlap(lo_z, hi_z, hob.proximal, hob.distal):
                    return True
        if np.isfinite(d1_ph) and np.isfinite(h4_atr) and entry_px < d1_ph < (entry_px + 0.85 * h4_atr):
            return True
    else:
        lo_z, hi_z = target_px, entry_px
        for hob in active_h4_obs:
            if hob.direction == +1 and not hob.mitigated:
                if _overlap(lo_z, hi_z, hob.proximal, hob.distal):
                    return True
        if np.isfinite(d1_pl) and np.isfinite(h4_atr) and (entry_px - 0.85 * h4_atr) < d1_pl < entry_px:
            return True
    return False


def _score_candidate(
    symbol: str,
    engine: str,
    direction: int,
    hr: int,
    wd: int,
    price_ref: float,
    d1_bias: int,
    h4_state: int,
    at_range_edge: bool,
    has_double_struct: bool,
    strong_quality: bool,
    horiz_confluences: int,
    mon_open: float,
    has_support_h4_ob: bool,
    vol_boost: bool,
) -> Tuple[float, str, int]:
    """
    Layer 3 Additive 0-12 Confluence & Multi-Outcome Scorer (directly from CYCLE3_UNIFIED_FRAMEWORK.md).
    """
    # 1. Multi-Outcome / Triple-Overlap Pathways (0 - 3.0)
    p1 = 1 if (d1_bias == direction) else 0
    p2 = 1 if (h4_state == direction or (h4_state == STATE_RANGE and at_range_edge)) else 0
    p3 = 1 if (engine in (ENGINE_S, ENGINE_M) or has_double_struct or (engine == ENGINE_B and strong_quality)) else 0
    pathways = p1 + p2 + p3
    s_path = 3.0 if pathways >= 3 else (1.5 if pathways == 2 else 0.0)

    # 2. HTF Alignment & Location (0 - 2.5)
    if d1_bias == direction and h4_state == direction:
        s_htf = 2.5
    elif h4_state == direction or (d1_bias == direction and at_range_edge):
        s_htf = 1.5
    elif h4_state == STATE_RANGE and at_range_edge:
        s_htf = 0.5
    else:
        s_htf = 0.0

    # 3. Structure / Origin Momentum Quality (0 - 2.0)
    if engine == ENGINE_S or (engine == ENGINE_M and strong_quality):
        s_qual = 2.0
    elif (engine == ENGINE_B and strong_quality) or (engine == ENGINE_R and has_double_struct):
        s_qual = 1.5
    else:
        s_qual = 0.5

    # 4. Horizontal Confluence Count (0 - 2.0)
    s_horiz = min(2.0, 0.5 * max(0, horiz_confluences))

    # 5. Institutional Time & Weekly Cycle (0 - 1.5)
    in_session = (14 <= hr <= 17) or (19 <= hr <= 23)
    s_time = 0.5 if in_session else 0.0
    is_fx_or_gold = (ROUTE_A_ASSET_CLASS.get(symbol, "") in ("FX_Majors", "FX_Cross")) or (symbol == "XAUUSD")
    if is_fx_or_gold:
        is_tue_wed = wd in (1, 2)
        fav_mon = np.isfinite(mon_open) and ((direction == +1 and price_ref < mon_open) or (direction == -1 and price_ref > mon_open))
        if is_tue_wed and fav_mon:
            s_time += 1.0
        elif is_tue_wed or fav_mon:
            s_time += 0.5
    else:
        # Indices/WTI get +0.5 in peak US cash/overlap 20:00-23:00 HKT
        if 20 <= hr <= 23:
            s_time += 0.5

    # 6. Supporting H4 OB / Volume Boost (0 - 1.0)
    s_aux = 1.0 if (has_support_h4_ob or vol_boost) else 0.0

    total = round(s_path + s_htf + s_qual + s_horiz + s_time + s_aux, 2)
    if total >= 9.0:
        tier = "S"
    elif total >= 7.0:
        tier = "A"
    elif total >= 5.5:
        tier = "B"
    else:
        tier = "F"
    return total, tier, pathways


def generate_route_b_signals(struct: RouteBStructure, cfg: RouteBConfig) -> Tuple[Dict[int, RBArmedSetup], Dict[str, int]]:
    """
    Strictly causal Regime-Routed 4-Engine H1 Signal Generator.
    Evaluates M (Flag), B (Breakout-Retest), R (Range Fade), and S (Sniper Sweep) cleanly at bar i close.
    If multiple engines fire on the exact same bar, selects the highest-score candidate (tie-break: S > M > B > R).
    """
    h1 = struct.h1
    n = len(h1)
    times = h1.index
    times_ns = times.asi8
    hours_arr = times.hour.to_numpy(dtype=np.int64)
    wds_arr = times.weekday.to_numpy(dtype=np.int64)
    ten_days_ns = np.int64(10 * 24 * 3600 * 1_000_000_000)
    opens = h1["open"].to_numpy(dtype=np.float64)
    highs = h1["high"].to_numpy(dtype=np.float64)
    lows = h1["low"].to_numpy(dtype=np.float64)
    closes = h1["close"].to_numpy(dtype=np.float64)
    vols = h1["volume"].to_numpy(dtype=np.float64) if "volume" in h1.columns else np.full(n, np.nan)
    vol_med = h1["vol_med48"].to_numpy(dtype=np.float64)
    atrs = h1["atr"].to_numpy(dtype=np.float64)
    spreads = h1["spread"].to_numpy(dtype=np.float64) if "spread" in h1.columns else np.full(n, np.nan)
    spike_guard = h1["is_spike_guard"].to_numpy(dtype=bool)

    d1_bias = h1["d1_bias"].to_numpy(dtype=np.int64)
    d1_ph = h1["d1_ph"].to_numpy(dtype=np.float64)
    d1_pl = h1["d1_pl"].to_numpy(dtype=np.float64)
    h4_states = h1["h4_state"].to_numpy(dtype=np.int64)
    h4_ph = h1["h4_ph"].to_numpy(dtype=np.float64)
    h4_pl = h1["h4_pl"].to_numpy(dtype=np.float64)
    h4_atr = h1["h4_atr"].to_numpy(dtype=np.float64)
    h4_rhi = h1["h4_range_hi"].to_numpy(dtype=np.float64)
    h4_rlo = h1["h4_range_lo"].to_numpy(dtype=np.float64)

    pdh = h1["pdh"].to_numpy(dtype=np.float64)
    pdl = h1["pdl"].to_numpy(dtype=np.float64)
    pwh = h1["pwh"].to_numpy(dtype=np.float64)
    pwl = h1["pwl"].to_numpy(dtype=np.float64)
    mon_open = h1["mon_open"].to_numpy(dtype=np.float64)
    h1_ph = h1["ph"].to_numpy(dtype=np.float64)
    h1_pl = h1["pl"].to_numpy(dtype=np.float64)

    enabled = set(cfg.enabled_engines)

    h1_obs_by_bar: Dict[int, List[OrderBlock]] = {}
    for o in struct.h1_obs:
        h1_obs_by_bar.setdefault(o.created_bar, []).append(
            OrderBlock(o.ob_id, "H1_EXEC", o.direction, o.created_bar, o.created_time, o.available_at, o.proximal, o.distal, o.bos_price)
        )
    h4_obs_sorted = sorted(
        [
            (int(o.available_at.value), OrderBlock(o.ob_id, "H4", o.direction, o.created_bar, o.created_time, o.available_at, o.proximal, o.distal, o.bos_price))
            for o in struct.h4_obs
        ],
        key=lambda x: x[0],
    )
    h4_ptr = 0
    active_h4_obs: List[Tuple[int, OrderBlock]] = []
    active_h1_obs: List[OrderBlock] = []

    # State trackers for engines
    # Engine M & B track recent H1 Strong Origin Legs
    recent_origins: List[dict] = []
    # Engine S tracks sweeps + matched impulses
    pending_sweeps: List[dict] = []
    confirmed_sweeps: List[dict] = []
    tracking_sweep_impulses: List[dict] = []
    # Cooldown for Engine R to avoid spamming same range touch
    last_r_bar_by_dir: Dict[int, int] = {+1: -100, -1: -100}

    armed_by_bar: Dict[int, RBArmedSetup] = {}
    setup_seq = 1
    engine_counts = {e: 0 for e in ALL_ENGINES}

    for i in range(n):
        t_ns = times_ns[i]
        atr_i = atrs[i]
        if not np.isfinite(atr_i) or atr_i <= 0:
            continue

        # Update active H4 OBs (strictly causal)
        while h4_ptr < len(h4_obs_sorted) and h4_obs_sorted[h4_ptr][0] <= t_ns:
            active_h4_obs.append(h4_obs_sorted[h4_ptr])
            h4_ptr += 1
        kept_h4: List[Tuple[int, OrderBlock]] = []
        for av_ns, hob in active_h4_obs:
            if (t_ns - av_ns) > ten_days_ns:
                continue
            if hob.direction == +1 and closes[i] < hob.distal:
                hob.mitigated = True
                continue
            if hob.direction == -1 and closes[i] > hob.distal:
                hob.mitigated = True
                continue
            kept_h4.append((av_ns, hob))
        active_h4_obs = kept_h4
        h4_ob_objs = [x[1] for x in active_h4_obs]

        # Update active H1 OBs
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
        for new_ob in h1_obs_by_bar.get(i, []):
            active_h1_obs.append(new_ob)

        # Register new H1 Strong Origin Leg for Engines M, B, S
        orig = struct.origin_legs.get(i)
        if orig is not None:
            body_i = abs(closes[i] - opens[i])
            p_ext = float(highs[i]) if orig.direction == +1 else float(lows[i])
            recent_origins.append(
                {
                    "bos_bar": i,
                    "direction": orig.direction,
                    "bos_price": orig.broken_pivot_price,
                    "leg_start_price": orig.leg_start_price,
                    "p_extreme": p_ext,
                    "breakout_body_atr": body_i / atr_i,
                    "used_m": False,
                    "used_b": False,
                    "invalidated": False,
                    "ob": orig.ob,
                }
            )

        # Update recent origins' extremes & 75% invalidation
        next_origins: List[dict] = []
        for ro in recent_origins:
            age = i - ro["bos_bar"]
            if age > 20 or ro["invalidated"]:
                continue
            if age > 0:
                if ro["direction"] == +1:
                    if highs[i] > ro["p_extreme"]:
                        ro["p_extreme"] = float(highs[i])
                    span = ro["p_extreme"] - ro["leg_start_price"]
                    if span > 0 and lows[i] <= ro["leg_start_price"] + 0.25 * span:
                        ro["invalidated"] = True
                        continue
                else:
                    if lows[i] < ro["p_extreme"]:
                        ro["p_extreme"] = float(lows[i])
                    span = ro["leg_start_price"] - ro["p_extreme"]
                    if span > 0 and highs[i] >= ro["leg_start_price"] - 0.25 * span:
                        ro["invalidated"] = True
                        continue
            next_origins.append(ro)
        recent_origins = next_origins

        # Engine S sweep tracking (always maintain state if ENGINE_S enabled)
        if ENGINE_S in enabled:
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

            p_min, p_max = 0.10 * atr_i, 1.50 * atr_i
            for pk, ps, pp in pools_now:
                if ps == -1 and (pp - lows[i]) >= p_min:
                    if not any(sw["side"] == -1 and abs(sw["pool_price"] - pp) <= 0.15 * atr_i and (i - sw["start_bar"]) <= 2 for sw in pending_sweeps):
                        pending_sweeps.append({"side": -1, "direction": +1, "pool_kind": pk, "pool_price": pp, "start_bar": i, "extreme_price": float(lows[i]), "extreme_bar": i})
                elif ps == +1 and (highs[i] - pp) >= p_min:
                    if not any(sw["side"] == +1 and abs(sw["pool_price"] - pp) <= 0.15 * atr_i and (i - sw["start_bar"]) <= 2 for sw in pending_sweeps):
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
                        continue
                if (i - sw["start_bar"]) < 2:
                    next_pend.append(sw)
            pending_sweeps = next_pend
            confirmed_sweeps = [sw for sw in confirmed_sweeps if (i - sw["confirm_bar"]) <= 10]

            if orig is not None:
                matched_sw = None
                for sw in reversed(confirmed_sweeps):
                    if sw["direction"] == orig.direction and (i - sw["confirm_bar"]) <= 10:
                        matched_sw = sw
                        break
                if matched_sw is not None:
                    tracking_sweep_impulses.append(
                        {
                            "direction": orig.direction,
                            "sweep_bar": matched_sw["extreme_bar"],
                            "pool_kind": matched_sw["pool_kind"],
                            "pool_price": matched_sw["pool_price"],
                            "p_sweep": matched_sw["extreme_price"],
                            "bos_bar": i,
                            "p_extreme": float(highs[i]) if orig.direction == +1 else float(lows[i]),
                            "ob": orig.ob,
                        }
                    )

        # Global Layer 1 safety gates: Megaphone lock or spike guard
        st_h4 = int(h4_states[i])
        if st_h4 == STATE_MEGAPHONE:
            continue
        if cfg.use_spike_guard and spike_guard[i]:
            continue

        d1_b = int(d1_bias[i])
        h4_a = float(h4_atr[i]) if np.isfinite(h4_atr[i]) else atr_i * 2.0
        cost_px = get_ra_cost_in_price(
            struct.symbol,
            spreads[i] if np.isfinite(spreads[i]) else None,
            use_bid_ask=cfg.use_bid_ask_spread,
            spread_mult=cfg.spread_multiplier,
        )
        vol_boost = bool(np.isfinite(vols[i]) and np.isfinite(vol_med[i]) and vol_med[i] > 0 and vols[i] >= 1.3 * vol_med[i])

        # Valid H4 Range Box stats
        rhi, rlo = float(h4_rhi[i]), float(h4_rlo[i])
        valid_h4_box = (
            np.isfinite(rhi)
            and np.isfinite(rlo)
            and rhi > rlo
            and (2.0 * h4_a <= (rhi - rlo) <= 10.0 * h4_a)
        )
        range_h = (rhi - rlo) if valid_h4_box else np.nan
        range_mid = 0.5 * (rhi + rlo) if valid_h4_box else np.nan

        candidates: List[RBArmedSetup] = []

        def _supporting_h4_ob(d_dir: int, px: float) -> bool:
            for hob in h4_ob_objs:
                if hob.direction == d_dir and not hob.mitigated:
                    lo_b, hi_b = min(hob.proximal, hob.distal) - 0.5 * h4_a, max(hob.proximal, hob.distal) + 0.5 * h4_a
                    if lo_b <= px <= hi_b:
                        return True
            return False

        def _count_horiz_confluences(d_dir: int, px: float, has_sr_flip: bool, has_ob: bool, has_fib: bool, at_box_edge: bool) -> int:
            cnt = int(has_sr_flip) + int(has_ob) + int(has_fib) + int(at_box_edge)
            for lvl in (pdh[i], pdl[i], pwh[i], pwl[i], h4_ph[i], h4_pl[i]):
                if np.isfinite(lvl) and abs(px - lvl) <= 0.45 * atr_i:
                    cnt += 1
                    break
            return cnt

        # ------------------------------------------------------------------
        # ENGINE M: Setup 3 Narrow Flag Breakout (NO Sweep! Pure Trend Momentum)
        # ------------------------------------------------------------------
        if ENGINE_M in enabled and st_h4 in (STATE_BULL, STATE_BEAR):
            d = st_h4
            if d1_b != -d:
                for ro in reversed(recent_origins):
                    if ro["used_m"] or ro["direction"] != d:
                        continue
                    flag_len = i - ro["bos_bar"]
                    if not (3 <= flag_len <= 8):
                        continue
                    # Flag consolidation bars = [bos_bar+1 .. i-1]
                    fb_hi = float(np.max(highs[ro["bos_bar"] + 1 : i]))
                    fb_lo = float(np.min(lows[ro["bos_bar"] + 1 : i]))
                    flag_h = fb_hi - fb_lo
                    if flag_h <= 0 or flag_h > 1.65 * atr_i:
                        continue
                    # Check shallow pullback (< 45% of flagpole)
                    pole_span = abs(ro["p_extreme"] - ro["leg_start_price"])
                    if pole_span <= 0:
                        continue
                    if d == +1:
                        if (ro["p_extreme"] - fb_lo) / pole_span > 0.45:
                            continue
                        # Decisive bullish breakout bar above narrow flag
                        rng = highs[i] - lows[i]
                        body = closes[i] - opens[i]
                        if not (
                            closes[i] > fb_hi + 0.08 * atr_i
                            and body > 0
                            and rng > 0
                            and (body / rng) >= 0.48
                            and ((closes[i] - lows[i]) / rng) >= 0.70
                            and body >= 0.45 * atr_i
                        ):
                            continue
                        entry_px = float(closes[i])
                        sl_px = fb_lo - cfg.sl_atr_buffer * atr_i
                        sl_dist = entry_px - sl_px
                    else:
                        if (fb_hi - ro["p_extreme"]) / pole_span > 0.45:
                            continue
                        rng = highs[i] - lows[i]
                        body = opens[i] - closes[i]
                        if not (
                            closes[i] < fb_lo - 0.08 * atr_i
                            and body > 0
                            and rng > 0
                            and (body / rng) >= 0.48
                            and ((highs[i] - closes[i]) / rng) >= 0.70
                            and body >= 0.45 * atr_i
                        ):
                            continue
                        entry_px = float(closes[i])
                        sl_px = fb_hi + cfg.sl_atr_buffer * atr_i
                        sl_dist = sl_px - entry_px

                    if not (0.60 * atr_i <= sl_dist <= 2.60 * atr_i):
                        continue
                    r_denom = sl_dist + cost_px
                    if (cost_px / r_denom) > cfg.max_cost_in_r:
                        continue

                    tp1_px = entry_px + d * 1.50 * r_denom
                    tp2_px = entry_px + d * 2.50 * r_denom
                    tp3_px = entry_px + d * 4.50 * r_denom
                    if _has_opposing_mountain(d, entry_px, tp1_px, h4_ob_objs, d1_ph[i], d1_pl[i], h4_a):
                        continue

                    h_cnt = _count_horiz_confluences(d, fb_lo if d == +1 else fb_hi, True, ro["ob"] is not None, False, False)
                    sc, tier, pw = _score_candidate(
                        struct.symbol, ENGINE_M, d, int(hours_arr[i]), int(wds_arr[i]), entry_px, d1_b, st_h4,
                        False, False, ro["breakout_body_atr"] >= 0.85, h_cnt, mon_open[i],
                        _supporting_h4_ob(d, entry_px), vol_boost,
                    )
                    if sc >= cfg.min_score:
                        ro["used_m"] = True
                        candidates.append(
                            RBArmedSetup(
                                setup_id=setup_seq, symbol=struct.symbol, engine=ENGINE_M,
                                order_kind="MARKET_NEXT_OPEN", direction=d, armed_bar=i, armed_time=times[i],
                                ref_bar=ro["bos_bar"], ref_time=times[ro["bos_bar"]],
                                ref_level=fb_hi if d == +1 else fb_lo, ref_label="FLAG_EDGE",
                                p_anchor_lo=fb_lo, p_anchor_hi=fb_hi,
                                entry1_price=entry_px, entry2_price=None, w1=1.0, w2=0.0,
                                sl_price=sl_px, tp1_price=tp1_px, tp2_price=tp2_px, tp3_price=tp3_px,
                                exit_style="AGGRESSIVE_3STAGE", score=sc, tier=tier, pathways_count=pw,
                                d1_bias=d1_b, h4_state=st_h4, atr_at_arm=atr_i, cost_in_price=cost_px,
                                planned_rr_tp1=1.50,
                            )
                        )
                        setup_seq += 1
                        break

        # ------------------------------------------------------------------
        # ENGINE B: Setup 1A Breakout & Retest (NO Sweep! Horizontal S/R Flip + 逆停動)
        # ------------------------------------------------------------------
        if ENGINE_B in enabled:
            for ro in reversed(recent_origins):
                if ro["used_b"]:
                    continue
                d = ro["direction"]
                if d1_b == -d:
                    continue
                if st_h4 == -d:
                    continue
                age = i - ro["bos_bar"]
                if not (2 <= age <= 18):
                    continue
                # Must be clean Breakout Bar (>= 0.80 * ATR)
                if ro["breakout_body_atr"] < 0.80:
                    continue
                # Must print Reverse-Stop-Move / Engulfing at bar i
                if not _is_reverse_stop_move(opens, highs, lows, closes, atr_i, i, d):
                    continue

                bos_px = ro["bos_price"]
                p_start, p_ext = ro["leg_start_price"], ro["p_extreme"]
                fib38 = fib_price(d, p_start, p_ext, 0.382)
                fib70 = fib_price(d, p_start, p_ext, 0.70)
                fib_lo, fib_hi = min(fib38, fib70), max(fib38, fib70)

                # Retest touch within last 3 bars [i-2 .. i] hitting S/R flip OR Fib+OB zone
                win_lo = float(np.min(lows[max(ro["bos_bar"] + 1, i - 2) : i + 1]))
                win_hi = float(np.max(highs[max(ro["bos_bar"] + 1, i - 2) : i + 1]))
                touch_sr = _overlap(win_lo, win_hi, bos_px - 0.40 * atr_i, bos_px + 0.40 * atr_i)
                touch_fib = _overlap(win_lo, win_hi, fib_lo, fib_hi)
                touch_ob = (ro["ob"] is not None) and _overlap(win_lo, win_hi, ro["ob"].proximal, ro["ob"].distal)
                if not (touch_sr or (touch_fib and touch_ob)):
                    continue
                # Confirm close back on right side of S/R flip
                if d == +1 and closes[i] <= bos_px:
                    continue
                if d == -1 and closes[i] >= bos_px:
                    continue

                entry_px = float(closes[i])
                if d == +1:
                    ret_foot = float(np.min(lows[ro["bos_bar"] + 1 : i + 1]))
                    sl_px = ret_foot - cfg.sl_atr_buffer * atr_i
                    sl_dist = entry_px - sl_px
                else:
                    ret_foot = float(np.max(highs[ro["bos_bar"] + 1 : i + 1]))
                    sl_px = ret_foot + cfg.sl_atr_buffer * atr_i
                    sl_dist = sl_px - entry_px

                if not (0.70 * atr_i <= sl_dist <= 3.50 * atr_i):
                    continue
                r_denom = sl_dist + cost_px
                if (cost_px / r_denom) > cfg.max_cost_in_r:
                    continue

                # Space to TP1 (prior impulse extreme or min 1.2R)
                tp1_struct = p_ext
                if d == +1:
                    rr_struct = (tp1_struct - entry_px - cost_px) / r_denom
                    if rr_struct < 0.70:
                        continue
                    tp1_px = max(tp1_struct, entry_px + 1.20 * r_denom)
                    tp2_px = entry_px + 2.20 * r_denom
                    tp3_px = entry_px + 4.00 * r_denom
                else:
                    rr_struct = (entry_px - tp1_struct - cost_px) / r_denom
                    if rr_struct < 0.70:
                        continue
                    tp1_px = min(tp1_struct, entry_px - 1.20 * r_denom)
                    tp2_px = entry_px - 2.20 * r_denom
                    tp3_px = entry_px - 4.00 * r_denom

                if _has_opposing_mountain(d, entry_px, tp1_px, h4_ob_objs, d1_ph[i], d1_pl[i], h4_a):
                    continue

                h_cnt = _count_horiz_confluences(d, bos_px, touch_sr, touch_ob, touch_fib, False)
                sc, tier, pw = _score_candidate(
                    struct.symbol, ENGINE_B, d, int(hours_arr[i]), int(wds_arr[i]), entry_px, d1_b, st_h4,
                    False, False, ro["breakout_body_atr"] >= 1.10, h_cnt, mon_open[i],
                    _supporting_h4_ob(d, entry_px), vol_boost,
                )
                if sc >= cfg.min_score:
                    ro["used_b"] = True
                    candidates.append(
                        RBArmedSetup(
                            setup_id=setup_seq, symbol=struct.symbol, engine=ENGINE_B,
                            order_kind="MARKET_NEXT_OPEN", direction=d, armed_bar=i, armed_time=times[i],
                            ref_bar=ro["bos_bar"], ref_time=times[ro["bos_bar"]],
                            ref_level=bos_px, ref_label="SR_FLIP_1A",
                            p_anchor_lo=min(bos_px, ret_foot), p_anchor_hi=max(bos_px, ret_foot),
                            entry1_price=entry_px, entry2_price=None, w1=1.0, w2=0.0,
                            sl_price=sl_px, tp1_price=tp1_px, tp2_price=tp2_px, tp3_price=tp3_px,
                            exit_style="BALANCED_3STAGE", score=sc, tier=tier, pathways_count=pw,
                            d1_bias=d1_b, h4_state=st_h4, atr_at_arm=atr_i, cost_in_price=cost_px,
                            planned_rr_tp1=max(rr_struct, 1.20),
                        )
                    )
                    setup_seq += 1
                    break

        # ------------------------------------------------------------------
        # ENGINE R: 70% Range Core (頂沽底揸 + Setup 2 Double Top/Bottom — NO Sweep!)
        # ------------------------------------------------------------------
        if ENGINE_R in enabled and st_h4 == STATE_RANGE and valid_h4_box:
            for d in (+1, -1):
                if (i - last_r_bar_by_dir[d]) < 12:
                    continue
                if d1_b == -d:
                    # Don't fade blindly against strong opposing D1 trend unless extreme double structure
                    pass
                if not _is_reverse_stop_move(opens, highs, lows, closes, atr_i, i, d):
                    continue

                # Hard check: MUST be in extreme 25% of H4 Range Box (strictly ban [25%, 75%] mid-range!)
                if d == +1:
                    recent_lo = float(np.min(lows[max(0, i - 2) : i + 1]))
                    in_bottom_25 = recent_lo <= (rlo + 0.25 * range_h)
                    not_broken_out = closes[i] >= (rlo - 0.35 * atr_i)
                    # Anti-falling-knife check (no violent 3-bar crash > 3.2 ATR right into touch)
                    crash = (float(np.max(highs[max(0, i - 4) : i])) - recent_lo) > 3.2 * atr_i
                    if not (in_bottom_25 and not_broken_out) or crash:
                        continue
                    has_dbl = np.isfinite(h1_pl[i]) and abs(recent_lo - h1_pl[i]) <= 0.50 * atr_i
                    if d1_b == -1 and not has_dbl:
                        continue
                    entry_px = float(closes[i])
                    sl_px = min(recent_lo, rlo) - cfg.sweep_sl_atr_buffer * atr_i
                    sl_dist = entry_px - sl_px
                    tp1_raw = range_mid
                    tp2_raw = rhi - 0.15 * range_h
                    tp3_raw = rhi + 0.45 * range_h
                else:
                    recent_hi = float(np.max(highs[max(0, i - 2) : i + 1]))
                    in_top_25 = recent_hi >= (rhi - 0.25 * range_h)
                    not_broken_out = closes[i] <= (rhi + 0.35 * atr_i)
                    crash = (recent_hi - float(np.min(lows[max(0, i - 4) : i]))) > 3.2 * atr_i
                    if not (in_top_25 and not_broken_out) or crash:
                        continue
                    has_dbl = np.isfinite(h1_ph[i]) and abs(recent_hi - h1_ph[i]) <= 0.50 * atr_i
                    if d1_b == +1 and not has_dbl:
                        continue
                    entry_px = float(closes[i])
                    sl_px = max(recent_hi, rhi) + cfg.sweep_sl_atr_buffer * atr_i
                    sl_dist = sl_px - entry_px
                    tp1_raw = range_mid
                    tp2_raw = rlo + 0.15 * range_h
                    tp3_raw = rlo - 0.45 * range_h

                if not (0.70 * atr_i <= sl_dist <= 3.00 * atr_i):
                    continue
                r_denom = sl_dist + cost_px
                if (cost_px / r_denom) > cfg.max_cost_in_r:
                    continue

                # Space check: must have >= 1.2R to opposite range zone (tp2)
                rr_opp = (d * (tp2_raw - entry_px) - cost_px) / r_denom
                if rr_opp < 1.20:
                    continue
                if d == +1:
                    tp1_px = max(tp1_raw, entry_px + 1.00 * r_denom)
                    tp2_px = max(tp2_raw, tp1_px + 0.50 * r_denom)
                    tp3_px = max(tp3_raw, tp2_px + 0.80 * r_denom)
                else:
                    tp1_px = min(tp1_raw, entry_px - 1.00 * r_denom)
                    tp2_px = min(tp2_raw, tp1_px - 0.50 * r_denom)
                    tp3_px = min(tp3_raw, tp2_px - 0.80 * r_denom)

                if _has_opposing_mountain(d, entry_px, tp1_px, h4_ob_objs, d1_ph[i], d1_pl[i], h4_a):
                    continue

                h_cnt = _count_horiz_confluences(d, rlo if d == +1 else rhi, has_dbl, False, False, True)
                sc, tier, pw = _score_candidate(
                    struct.symbol, ENGINE_R, d, int(hours_arr[i]), int(wds_arr[i]), entry_px, d1_b, st_h4,
                    True, has_dbl, has_dbl, h_cnt, mon_open[i],
                    _supporting_h4_ob(d, entry_px), vol_boost,
                )
                if sc >= cfg.min_score:
                    last_r_bar_by_dir[d] = i
                    candidates.append(
                        RBArmedSetup(
                            setup_id=setup_seq, symbol=struct.symbol, engine=ENGINE_R,
                            order_kind="MARKET_NEXT_OPEN", direction=d, armed_bar=i, armed_time=times[i],
                            ref_bar=i, ref_time=times[i],
                            ref_level=rlo if d == +1 else rhi, ref_label="H4_RANGE_EDGE",
                            p_anchor_lo=rlo, p_anchor_hi=rhi,
                            entry1_price=entry_px, entry2_price=None, w1=1.0, w2=0.0,
                            sl_price=sl_px, tp1_price=tp1_px, tp2_price=tp2_px, tp3_price=tp3_px,
                            exit_style="CONSERVATIVE_RANGE", score=sc, tier=tier, pathways_count=pw,
                            d1_bias=d1_b, h4_state=st_h4, atr_at_arm=atr_i, cost_in_price=cost_px,
                            planned_rr_tp1=max(1.00, (d * (tp1_px - entry_px) - cost_px) / r_denom),
                        )
                    )
                    setup_seq += 1

        # ------------------------------------------------------------------
        # ENGINE S: High-EV Sniper (Wash M/W Sweep + OB + 40/60 Split Limit)
        # ------------------------------------------------------------------
        if ENGINE_S in enabled:
            next_tr: List[dict] = []
            for tr in tracking_sweep_impulses:
                d = tr["direction"]
                if (i - tr["bos_bar"]) > 10:
                    continue
                if i > tr["bos_bar"]:
                    if d == +1 and highs[i] > tr["p_extreme"]:
                        tr["p_extreme"] = float(highs[i])
                    elif d == -1 and lows[i] < tr["p_extreme"]:
                        tr["p_extreme"] = float(lows[i])

                # Context: H4 aligned OR H4 Range extreme 25% boundary; D1 != -d
                at_edge = False
                if st_h4 == STATE_RANGE and valid_h4_box:
                    at_edge = (d == +1 and tr["p_sweep"] <= rlo + 0.25 * range_h) or (d == -1 and tr["p_sweep"] >= rhi - 0.25 * range_h)
                ctx_ok = (d1_b != -d) and (st_h4 == d or at_edge)
                if not ctx_ok:
                    next_tr.append(tr)
                    continue

                p_sw, p_ex = tr["p_sweep"], tr["p_extreme"]
                if (d == +1 and p_ex <= p_sw) or (d == -1 and p_ex >= p_sw):
                    next_tr.append(tr)
                    continue

                f50 = fib_price(d, p_sw, p_ex, 0.50)
                f618 = fib_price(d, p_sw, p_ex, 0.618)
                f70 = fib_price(d, p_sw, p_ex, 0.70)

                elig_obs: List[OrderBlock] = []
                for ob in active_h1_obs:
                    if ob.direction != d or ob.mitigated or ob.prior_touches > 0:
                        continue
                    if (i - ob.created_bar) > cfg.ob_max_age:
                        continue
                    if ob.created_bar < tr["sweep_bar"] - 2:
                        continue
                    if _overlap(ob.proximal, ob.distal, f50, f70):
                        elig_obs.append(ob)
                if not elig_obs:
                    next_tr.append(tr)
                    continue
                chosen_ob = sorted(elig_obs, key=lambda o: o.created_bar, reverse=True)[0]

                lim1 = min(chosen_ob.proximal, f50) if d == +1 else max(chosen_ob.proximal, f50)
                lim2 = f618
                w1, w2 = 0.40, 0.60
                eff_entry = w1 * lim1 + w2 * lim2

                sl_px = (p_sw - cfg.sweep_sl_atr_buffer * atr_i) if d == +1 else (p_sw + cfg.sweep_sl_atr_buffer * atr_i)
                sl_dist = (eff_entry - sl_px) if d == +1 else (sl_px - eff_entry)
                if not (0.60 * atr_i <= sl_dist <= 3.50 * atr_i):
                    continue
                if (d == +1 and (lim1 <= sl_px or lim2 <= sl_px)) or (d == -1 and (lim1 >= sl_px or lim2 >= sl_px)):
                    continue

                tp1_px = p_ex
                tp2_px = fib_price(d, p_sw, p_ex, -0.618)
                tp3_px = fib_price(d, p_sw, p_ex, -1.272)

                r_denom = sl_dist + cost_px
                net_rr1 = (d * (tp1_px - eff_entry) - cost_px) / r_denom
                if net_rr1 < 0.90 or (cost_px / r_denom) > cfg.max_cost_in_r:
                    continue
                if _has_opposing_mountain(d, eff_entry, tp1_px, h4_ob_objs, d1_ph[i], d1_pl[i], h4_a):
                    continue

                h_cnt = _count_horiz_confluences(d, f618, True, True, True, at_edge)
                sc, tier, pw = _score_candidate(
                    struct.symbol, ENGINE_S, d, int(hours_arr[i]), int(wds_arr[i]), eff_entry, d1_b, st_h4,
                    at_edge, True, True, h_cnt, mon_open[i],
                    _supporting_h4_ob(d, eff_entry), vol_boost,
                )
                if sc >= cfg.min_score:
                    candidates.append(
                        RBArmedSetup(
                            setup_id=setup_seq, symbol=struct.symbol, engine=ENGINE_S,
                            order_kind="LIMIT_SPLIT", direction=d, armed_bar=i, armed_time=times[i],
                            ref_bar=tr["sweep_bar"], ref_time=times[tr["sweep_bar"]],
                            ref_level=tr["pool_price"], ref_label=tr["pool_kind"],
                            p_anchor_lo=min(chosen_ob.proximal, chosen_ob.distal),
                            p_anchor_hi=max(chosen_ob.proximal, chosen_ob.distal),
                            entry1_price=lim1, entry2_price=lim2, w1=w1, w2=w2,
                            sl_price=sl_px, tp1_price=tp1_px, tp2_price=tp2_px, tp3_price=tp3_px,
                            exit_style="AGGRESSIVE_3STAGE", score=sc, tier=tier, pathways_count=pw,
                            d1_bias=d1_b, h4_state=st_h4, atr_at_arm=atr_i, cost_in_price=cost_px,
                            planned_rr_tp1=net_rr1,
                        )
                    )
                    setup_seq += 1
                    continue  # Consumed impulse
                next_tr.append(tr)
            tracking_sweep_impulses = next_tr

        # Pick best candidate on bar i (highest score; tie-break priority S > M > B > R)
        if candidates:
            prio = {ENGINE_S: 4, ENGINE_M: 3, ENGINE_B: 2, ENGINE_R: 1}
            best = max(candidates, key=lambda s: (s.score, prio.get(s.engine, 0)))
            armed_by_bar[i] = best
            engine_counts[best.engine] += 1

    return armed_by_bar, engine_counts


def _close_rb_bullet_slice(b: RBBullet, d: int, exit_px: float, frac: float, reason: str, bar_i: int, ts: pd.Timestamp) -> None:
    close_w = min(frac, b.rem_weight)
    if close_w <= 0:
        return
    gross_r = (exit_px - b.entry_price) / b.r_denom if d == +1 else (b.entry_price - exit_px) / b.r_denom
    net_r = gross_r - b.cost_in_r
    b.realized_r += close_w * net_r
    b.realized_dollars += close_w * net_r * b.risk_dollars
    b.rem_weight = max(0.0, b.rem_weight - close_w)
    if b.rem_weight <= 1e-9:
        b.rem_weight = 0.0
        b.closed = True
        b.exit_bar = bar_i
        b.exit_time = ts
        b.exit_price = exit_px
        b.exit_reason = reason


def _manage_rb_bullet_bar(
    b: RBBullet,
    st: RBArmedSetup,
    cfg: RouteBConfig,
    bar_i: int,
    ts: pd.Timestamp,
    hi: float,
    lo: float,
    atr_i: float,
    c_ph: float,
    c_pl: float,
) -> None:
    if not b.filled or b.closed:
        return
    d = st.direction
    sl_hit = (lo <= b.current_sl) if d == +1 else (hi >= b.current_sl)
    if sl_hit:
        reason = "TRAIL_OR_BE_AFTER_TP2" if b.tp2_hit else ("SL_AFTER_TP1" if b.tp1_hit else "SL")
        _close_rb_bullet_slice(b, d, b.current_sl, b.rem_weight, reason, bar_i, ts)
        return

    if st.exit_style == "CONSERVATIVE_RANGE":
        # 50% @ TP1 (mid) + BE | 35% @ TP2 (opp edge) | 15% @ TP3 (breakout bonus)
        if (not b.tp1_hit) and ((hi >= st.tp1_price) if d == +1 else (lo <= st.tp1_price)):
            b.tp1_hit = True
            _close_rb_bullet_slice(b, d, st.tp1_price, 0.50, "TP1_PARTIAL", bar_i, ts)
            b.current_sl = max(b.current_sl, b.breakeven_price) if d == +1 else min(b.current_sl, b.breakeven_price)
        if (not b.closed) and (not b.tp2_hit) and ((hi >= st.tp2_price) if d == +1 else (lo <= st.tp2_price)):
            b.tp2_hit = True
            _close_rb_bullet_slice(b, d, st.tp2_price, 0.35, "TP2_PARTIAL", bar_i, ts)
        if (not b.closed) and b.tp2_hit:
            if (hi >= st.tp3_price) if d == +1 else (lo <= st.tp3_price):
                b.tp3_hit = True
                _close_rb_bullet_slice(b, d, st.tp3_price, b.rem_weight, "TP3_RUNNER", bar_i, ts)
                return
            if d == +1 and np.isfinite(c_pl):
                b.current_sl = max(b.current_sl, c_pl - cfg.trail_atr_mult * atr_i)
            elif d == -1 and np.isfinite(c_ph):
                b.current_sl = min(b.current_sl, c_ph + cfg.trail_atr_mult * atr_i)
    elif st.exit_style == "BALANCED_3STAGE":
        # 30% @ TP1 (SL -> -0.5R) | 40% @ TP2 (SL -> true BE) | 30% runner trailed -> TP3
        if (not b.tp1_hit) and ((hi >= st.tp1_price) if d == +1 else (lo <= st.tp1_price)):
            b.tp1_hit = True
            _close_rb_bullet_slice(b, d, st.tp1_price, 0.30, "TP1_PARTIAL", bar_i, ts)
            half_sl = (b.entry_price - 0.50 * b.r_denom + b.cost_in_price) if d == +1 else (b.entry_price + 0.50 * b.r_denom - b.cost_in_price)
            b.current_sl = max(b.current_sl, half_sl) if d == +1 else min(b.current_sl, half_sl)
        if (not b.closed) and (not b.tp2_hit) and ((hi >= st.tp2_price) if d == +1 else (lo <= st.tp2_price)):
            b.tp2_hit = True
            _close_rb_bullet_slice(b, d, st.tp2_price, 0.40, "TP2_PARTIAL", bar_i, ts)
            b.current_sl = max(b.current_sl, b.breakeven_price) if d == +1 else min(b.current_sl, b.breakeven_price)
        if (not b.closed) and b.tp2_hit:
            if (hi >= st.tp3_price) if d == +1 else (lo <= st.tp3_price):
                b.tp3_hit = True
                _close_rb_bullet_slice(b, d, st.tp3_price, b.rem_weight, "TP3_RUNNER", bar_i, ts)
                return
            if d == +1 and np.isfinite(c_pl):
                b.current_sl = max(b.current_sl, c_pl - cfg.trail_atr_mult * atr_i)
            elif d == -1 and np.isfinite(c_ph):
                b.current_sl = min(b.current_sl, c_ph + cfg.trail_atr_mult * atr_i)
    else:
        # AGGRESSIVE_3STAGE: 25% @ TP1 (SL -> -0.5R) | 40% @ TP2 (SL -> true BE) | 35% runner trailed -> TP3
        if (not b.tp1_hit) and ((hi >= st.tp1_price) if d == +1 else (lo <= st.tp1_price)):
            b.tp1_hit = True
            _close_rb_bullet_slice(b, d, st.tp1_price, 0.25, "TP1_PARTIAL", bar_i, ts)
            half_sl = (b.entry_price - 0.50 * b.r_denom + b.cost_in_price) if d == +1 else (b.entry_price + 0.50 * b.r_denom - b.cost_in_price)
            b.current_sl = max(b.current_sl, half_sl) if d == +1 else min(b.current_sl, half_sl)
        if (not b.closed) and (not b.tp2_hit) and ((hi >= st.tp2_price) if d == +1 else (lo <= st.tp2_price)):
            b.tp2_hit = True
            _close_rb_bullet_slice(b, d, st.tp2_price, 0.40, "TP2_PARTIAL", bar_i, ts)
            b.current_sl = max(b.current_sl, b.breakeven_price) if d == +1 else min(b.current_sl, b.breakeven_price)
        if (not b.closed) and b.tp2_hit:
            if (hi >= st.tp3_price) if d == +1 else (lo <= st.tp3_price):
                b.tp3_hit = True
                _close_rb_bullet_slice(b, d, st.tp3_price, b.rem_weight, "TP3_RUNNER", bar_i, ts)
                return
            if d == +1 and np.isfinite(c_pl):
                b.current_sl = max(b.current_sl, c_pl - cfg.trail_atr_mult * atr_i)
            elif d == -1 and np.isfinite(c_ph):
                b.current_sl = min(b.current_sl, c_ph + cfg.trail_atr_mult * atr_i)


def run_route_b_backtest(
    structures: Dict[str, RouteBStructure],
    signals_by_symbol: Dict[str, Dict[int, RBArmedSetup]],
    engine_counts_by_symbol: Dict[str, Dict[str, int]],
    cfg: RouteBConfig,
    start_ts: Optional[pd.Timestamp] = None,
    end_ts: Optional[pd.Timestamp] = None,
    initial_equity: float = 100_000.0,
) -> RBBacktestResult:
    symbols = list(structures.keys())
    arrays: Dict[str, dict] = {}
    ts_to_pos: Dict[str, Dict[pd.Timestamp, int]] = {}
    all_ts = set()

    for sym in symbols:
        df = structures[sym].h1
        idx = df.index
        mask = np.ones(len(df), dtype=bool)
        if start_ts is not None:
            mask &= idx >= start_ts
        if end_ts is not None:
            mask &= idx < end_ts
        pos_list = np.where(mask)[0]
        ts_to_pos[sym] = {idx[p]: int(p) for p in pos_list}
        all_ts.update(idx[p] for p in pos_list)
        arrays[sym] = {
            "open": df["open"].to_numpy(dtype=np.float64),
            "high": df["high"].to_numpy(dtype=np.float64),
            "low": df["low"].to_numpy(dtype=np.float64),
            "close": df["close"].to_numpy(dtype=np.float64),
            "atr": df["atr"].to_numpy(dtype=np.float64),
            "ph": df["ph"].to_numpy(dtype=np.float64),
            "pl": df["pl"].to_numpy(dtype=np.float64),
            "spread": df["spread"].to_numpy(dtype=np.float64) if "spread" in df.columns else np.full(len(df), np.nan),
        }

    timeline = sorted(all_ts)
    tl_idx = pd.DatetimeIndex(timeline)
    tl_iso = tl_idx.isocalendar()
    tl_week_keys = (tl_iso.year.to_numpy(dtype=np.int64) * 100 + tl_iso.week.to_numpy(dtype=np.int64))
    equity = float(initial_equity)
    peak_equity = equity
    halt_until_date: Optional[pd.Timestamp] = None
    halt_count = 0
    cur_week_key: int = -1
    week_start_eq = equity

    active: Dict[str, RBActiveSetup] = {}
    trade_rows: List[dict] = []
    eq_rows: List[Tuple[pd.Timestamp, float, float]] = []

    armed_total = 0
    filled_total = 0
    blocked_cluster = 0
    blocked_halt = 0

    def _finalize(act: RBActiveSetup) -> None:
        nonlocal equity, peak_equity, halt_until_date, halt_count, filled_total
        filled_b = [b for b in act.bullets if b.filled]
        if not filled_b:
            return
        filled_total += 1
        st = act.setup
        pnl_d = sum(b.realized_dollars for b in filled_b)
        equity += pnl_d
        if equity > peak_equity:
            peak_equity = equity

        risk_filled = sum(b.risk_dollars for b in filled_b)
        net_r_setup = pnl_d / act.risk_dollars_total if act.risk_dollars_total > 0 else 0.0
        net_r_filled = pnl_d / risk_filled if risk_filled > 0 else 0.0
        w_sum = sum(b.risk_dollars for b in filled_b)
        avg_cost_r = sum(b.cost_in_r * b.risk_dollars for b in filled_b) / w_sum if w_sum > 0 else 0.0
        avg_entry = sum(b.entry_price * b.risk_dollars for b in filled_b) / w_sum if w_sum > 0 else filled_b[0].entry_price
        ent_t = min(b.entry_time for b in filled_b if b.entry_time is not None)
        ex_t = max(b.exit_time for b in filled_b if b.exit_time is not None)
        reasons = "+".join(b.exit_reason for b in filled_b)

        trade_rows.append(
            {
                "symbol": st.symbol,
                "engine": st.engine,
                "order_kind": st.order_kind,
                "exit_style": st.exit_style,
                "tier": st.tier,
                "score": st.score,
                "pathways_count": st.pathways_count,
                "direction": "LONG" if st.direction == +1 else "SHORT",
                "armed_time": st.armed_time,
                "ref_time": st.ref_time,
                "ref_label": st.ref_label,
                "ref_level": st.ref_level,
                "p_anchor_lo": st.p_anchor_lo,
                "p_anchor_hi": st.p_anchor_hi,
                "entry_time": ent_t,
                "exit_time": ex_t,
                "d1_bias": st.d1_bias,
                "h4_state": st.h4_state,
                "bullets_total": len(act.bullets),
                "bullets_filled": len(filled_b),
                "entry_price": avg_entry,
                "sl_price": st.sl_price,
                "tp1_price": st.tp1_price,
                "tp2_price": st.tp2_price,
                "tp3_price": st.tp3_price,
                "planned_rr_tp1": st.planned_rr_tp1,
                "cost_in_r": avg_cost_r,
                "risk_pct_effective": act.risk_pct_effective * 100.0,
                "risk_dollars_total": act.risk_dollars_total,
                "risk_dollars_filled": risk_filled,
                "net_r_setup": net_r_setup,
                "net_r_filled": net_r_filled,
                "pnl_dollars": pnl_d,
                "equity_after": equity,
                "tp1_hit": any(b.tp1_hit for b in filled_b),
                "tp2_hit": any(b.tp2_hit for b in filled_b),
                "tp3_hit": any(b.tp3_hit for b in filled_b),
                "exit_reason": reasons,
            }
        )

        if cfg.use_risk_governor:
            eq_dd = (equity - peak_equity) / peak_equity * 100.0 if peak_equity > 0 else 0.0
            wk_dd = (equity - week_start_eq) / week_start_eq * 100.0 if week_start_eq > 0 else 0.0
            if eq_dd <= -10.0 or wk_dd <= -4.0:
                halt_until_date = ex_t.normalize() + pd.Timedelta(days=4)
                halt_count += 1

    for t_idx, ts in enumerate(timeline):
        wk_key = int(tl_week_keys[t_idx])
        if wk_key != cur_week_key:
            cur_week_key = wk_key
            week_start_eq = equity

        # Step 1: Process fills & active position management on bar ts
        for sym in list(active.keys()):
            pos = ts_to_pos[sym].get(ts)
            if pos is None:
                continue
            act = active[sym]
            st = act.setup
            d = st.direction
            arr = arrays[sym]
            op, hi, lo, cl = arr["open"][pos], arr["high"][pos], arr["low"][pos], arr["close"][pos]
            atr_i = arr["atr"][pos]
            c_ph, c_pl = arr["ph"][pos], arr["pl"][pos]
            sp_i = arr["spread"][pos]

            act.bars_armed += 1
            if act.bullets[0].filled:
                act.bars_since_b1_fill += 1

            # Handle MARKET_NEXT_OPEN (Engines M, B, R) vs LIMIT_SPLIT (Engine S)
            if st.order_kind == "MARKET_NEXT_OPEN":
                b = act.bullets[0]
                if not b.filled and not b.cancelled:
                    # Fill strictly at next bar open! Reject extreme weekend gap > 0.75 * ATR
                    fill_px = float(op)
                    c_px = get_ra_cost_in_price(sym, sp_i if np.isfinite(sp_i) else None, cfg.use_bid_ask_spread, cfg.spread_multiplier)
                    sl_dist = (fill_px - st.sl_price) if d == +1 else (st.sl_price - fill_px)
                    gap_too_big = abs(fill_px - st.entry1_price) > 0.75 * st.atr_at_arm
                    if sl_dist <= 0 or gap_too_big:
                        b.cancelled = True
                    else:
                        b.filled = True
                        b.entry_bar = pos
                        b.entry_time = ts
                        b.entry_price = fill_px
                        b.cost_in_price = c_px
                        b.r_denom = sl_dist + c_px
                        b.cost_in_r = c_px / b.r_denom
                        b.breakeven_price = fill_px + c_px if d == +1 else fill_px - c_px
                        b.current_sl = st.sl_price
                        # Conservative SL-first intrabar management starting on fill bar (entered at Open)
                        if (lo <= b.current_sl) if d == +1 else (hi >= b.current_sl):
                            _close_rb_bullet_slice(b, d, b.current_sl, b.rem_weight, "SL_SAME_BAR", pos, ts)
                        else:
                            _manage_rb_bullet_bar(b, st, cfg, pos, ts, hi, lo, atr_i, c_ph, c_pl)
                elif b.filled and not b.closed:
                    _manage_rb_bullet_bar(b, st, cfg, pos, ts, hi, lo, atr_i, c_ph, c_pl)
            else:
                # LIMIT_SPLIT (Engine S)
                for b in act.bullets:
                    if b.filled and not b.closed:
                        _manage_rb_bullet_bar(b, st, cfg, pos, ts, hi, lo, atr_i, c_ph, c_pl)

                if act.bullets[0].filled and not act.bullets[0].closed:
                    b0 = act.bullets[0]
                    fav = (hi - b0.entry_price) if d == +1 else (b0.entry_price - lo)
                    if fav >= b0.r_denom:
                        for ub in act.bullets[1:]:
                            if not ub.filled:
                                ub.cancelled = True

                for ub in act.bullets[1:]:
                    if not ub.filled and not ub.cancelled and act.bullets[0].filled and act.bars_since_b1_fill > cfg.split_b2_max_bars_after_b1:
                        ub.cancelled = True

                if (not act.is_any_filled()) and act.bars_armed > cfg.limit_expiry_bars:
                    for b in act.bullets:
                        if not b.filled:
                            b.cancelled = True

                if not act.is_any_filled():
                    if not act.has_pulled_back:
                        pb_lvl = st.tp1_price - 0.20 * (st.tp1_price - st.sl_price) if d == +1 else st.tp1_price + 0.20 * (st.sl_price - st.tp1_price)
                        if (d == +1 and lo <= pb_lvl) or (d == -1 and hi >= pb_lvl):
                            act.has_pulled_back = True
                    if act.has_pulled_back and ((d == +1 and hi >= st.tp1_price) or (d == -1 and lo <= st.tp1_price)):
                        for b in act.bullets:
                            if not b.filled:
                                b.cancelled = True

                for b in act.bullets:
                    if b.filled or b.cancelled:
                        continue
                    touched = (lo <= b.limit_price) if d == +1 else (hi >= b.limit_price)
                    if not touched:
                        continue
                    fill_px = min(op, b.limit_price) if d == +1 else max(op, b.limit_price)
                    c_px = get_ra_cost_in_price(sym, sp_i if np.isfinite(sp_i) else None, cfg.use_bid_ask_spread, cfg.spread_multiplier)
                    sl_dist = (fill_px - st.sl_price) if d == +1 else (st.sl_price - fill_px)
                    if sl_dist <= 0:
                        b.cancelled = True
                        continue
                    b.filled = True
                    b.entry_bar = pos
                    b.entry_time = ts
                    b.entry_price = fill_px
                    b.cost_in_price = c_px
                    b.r_denom = sl_dist + c_px
                    b.cost_in_r = c_px / b.r_denom
                    b.breakeven_price = fill_px + c_px if d == +1 else fill_px - c_px
                    b.current_sl = st.sl_price
                    if (lo <= b.current_sl) if d == +1 else (hi >= b.current_sl):
                        _close_rb_bullet_slice(b, d, b.current_sl, b.rem_weight, "SL_SAME_BAR", pos, ts)

            if not act.is_any_open_or_pending():
                _finalize(act)
                del active[sym]

        # Step 2: Arm new setups at bar close ts (strictly filled on bar >= pos+1)
        for sym in symbols:
            pos = ts_to_pos[sym].get(ts)
            if pos is None:
                continue
            cand = signals_by_symbol[sym].get(pos)
            if cand is None:
                continue
            if sym in active:
                continue

            # Correlation cluster lock: max 1 open/pending per cluster
            cl_sym = ROUTE_A_CLUSTERS.get(sym, sym)
            if any(ROUTE_A_CLUSTERS.get(a_sym, a_sym) == cl_sym for a_sym in active.keys()):
                blocked_cluster += 1
                continue

            if cfg.use_risk_governor and halt_until_date is not None and ts < halt_until_date:
                blocked_halt += 1
                continue

            eq_dd = (equity - peak_equity) / peak_equity * 100.0 if peak_equity > 0 else 0.0
            tier_mult = 1.0
            if cfg.use_tiered_sizing:
                tier_mult = 1.25 if cand.tier == "S" else (1.00 if cand.tier == "A" else 0.60)
            dd_mult = 0.50 if (cfg.use_risk_governor and eq_dd <= -4.0) else 1.00
            r_pct = cfg.base_risk_pct * tier_mult * dd_mult
            r_tot = equity * r_pct

            bullets = [RBBullet(bullet_no=1, limit_price=cand.entry1_price, risk_dollars=r_tot * cand.w1)]
            if cand.entry2_price is not None and cand.w2 > 0:
                bullets.append(RBBullet(bullet_no=2, limit_price=cand.entry2_price, risk_dollars=r_tot * cand.w2))

            active[sym] = RBActiveSetup(
                setup=cand, bullets=bullets, risk_dollars_total=r_tot,
                equity_at_arm=equity, risk_pct_effective=r_pct,
            )
            armed_total += 1

        if (t_idx % 24 == 0) or (t_idx == len(timeline) - 1):
            dd_now = (equity - peak_equity) / peak_equity * 100.0 if peak_equity > 0 else 0.0
            eq_rows.append((ts, equity, dd_now))

    # Close remaining open positions at end of data window
    if timeline:
        last_ts = timeline[-1]
        for sym, act in list(active.items()):
            for b in act.bullets:
                if b.filled and not b.closed:
                    last_cl = float(structures[sym].h1["close"].iloc[-1])
                    _close_rb_bullet_slice(b, act.setup.direction, last_cl, b.rem_weight, "EOD_CLOSE", len(structures[sym].h1) - 1, last_ts)
                elif not b.filled:
                    b.cancelled = True
            _finalize(act)
            del active[sym]

    trades_df = pd.DataFrame(trade_rows)
    eq_df = pd.DataFrame(eq_rows, columns=["timestamp", "equity", "drawdown_pct"]).set_index("timestamp") if eq_rows else pd.DataFrame(columns=["equity", "drawdown_pct"])

    n_tr = len(trades_df)
    if n_tr > 0:
        wr = float((trades_df["pnl_dollars"] > 0).mean() * 100.0)
        exp_s = float(trades_df["net_r_setup"].mean())
        exp_f = float(trades_df["net_r_filled"].mean())
        w_s = trades_df.loc[trades_df["net_r_filled"] > 0, "net_r_filled"]
        l_s = trades_df.loc[trades_df["net_r_filled"] < 0, "net_r_filled"]
        aw = float(w_s.mean()) if len(w_s) else 0.0
        al = float(l_s.mean()) if len(l_s) else 0.0
        tp1_p = float(trades_df["tp1_hit"].mean() * 100.0)
        tp2_p = float(trades_df["tp2_hit"].mean() * 100.0)
        tp3_p = float(trades_df["tp3_hit"].mean() * 100.0)
        avg_cost = float(trades_df["cost_in_r"].mean())
        gw = float(trades_df.loc[trades_df["pnl_dollars"] > 0, "pnl_dollars"].sum())
        gl = float(abs(trades_df.loc[trades_df["pnl_dollars"] < 0, "pnl_dollars"].sum()))
        pf = (gw / gl) if gl > 0 else (float("inf") if gw > 0 else 0.0)
    else:
        wr = exp_s = exp_f = aw = al = tp1_p = tp2_p = tp3_p = avg_cost = pf = 0.0

    tot_ret = (equity / initial_equity - 1.0) * 100.0
    max_dd = float(eq_df["drawdown_pct"].min()) if not eq_df.empty else 0.0
    if not eq_df.empty and len(eq_df) > 2:
        daily_eq = eq_df["equity"].resample("1D").last().dropna()
        dret = daily_eq.pct_change().dropna()
        sharpe = float((dret.mean() / dret.std(ddof=1)) * np.sqrt(252.0)) if (len(dret) > 2 and dret.std(ddof=1) > 0) else 0.0
    else:
        sharpe = 0.0

    agg_eng_counts = {e: sum(d.get(e, 0) for d in engine_counts_by_symbol.values()) for e in ALL_ENGINES}
    metrics = {
        "trades": n_tr,
        "fill_rate_pct": (filled_total / armed_total * 100.0) if armed_total > 0 else 0.0,
        "win_rate_pct": wr,
        "avg_expectancy_r_setup": exp_s,
        "avg_expectancy_r_filled": exp_f,
        "avg_win_r": aw,
        "avg_loss_r": al,
        "tp1_pct": tp1_p,
        "tp2_pct": tp2_p,
        "tp3_pct": tp3_p,
        "avg_cost_r": avg_cost,
        "profit_factor": pf,
        "total_return_pct": tot_ret,
        "max_dd_pct": max_dd,
        "sharpe": sharpe,
        "final_equity": equity,
    }
    return RBBacktestResult(
        config=cfg,
        trades=trades_df,
        equity_curve=eq_df,
        metrics=metrics,
        engine_counts=agg_eng_counts,
        halt_count=halt_count,
        setups_armed_total=armed_total,
        setups_filled_total=filled_total,
        setups_blocked_cluster=blocked_cluster,
        setups_blocked_halt=blocked_halt,
    )
