#!/usr/bin/env python3
"""
structure.py — Strict ZERO-LOOKAHEAD market structure, liquidity pool, origin-leg,
order-block, Session VP-POC, and DXY SMT engine for Cycle 3-Q (v1.1).

Anti-Lookahead Guarantees:
1. Symmetric fractal pivots with window L at bar `p` are ONLY confirmed and visible at bar `c = p + L`.
2. H1 state, H1 pivots, H1 Order Blocks, H1 liquidity pools, and DXY H1 SMT are indexed by
   `available_at = h1_bar_open + 1 hour` and aligned to M15 via backward `merge_asof`,
   guaranteeing an H1 bar is NEVER visible to M15 until AFTER that H1 bar completely closes.
3. Consistent break definition: `Close` beyond prior PH/PL for BOS and state breaks;
   wicks (`High`/`Low`) strictly for 75% retracement invalidation and liquidity sweeps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# H1 Market State Constants
STATE_BULL = 1
STATE_BEAR = -1
STATE_RANGE = 0
STATE_MEGAPHONE = 99


@dataclass
class Pivot:
    bar_idx: int          # Original bar index where extremum occurred
    confirm_idx: int      # Bar index where pivot became known (bar_idx + L)
    timestamp: pd.Timestamp
    confirm_time: pd.Timestamp
    kind: int             # +1 for PH, -1 for PL
    price: float


@dataclass
class LiquidityPool:
    pool_id: int
    kind: str             # "EQH", "EQL", "PDH", "PDL", "ASIA_H", "ASIA_L"
    side: int             # +1 = Buy-side liquidity (above highs -> short sweep target)
                          # -1 = Sell-side liquidity (below lows -> long sweep target)
    price: float
    available_at: pd.Timestamp
    expires_at: Optional[pd.Timestamp] = None
    swept: bool = False


@dataclass
class OrderBlock:
    ob_id: int
    timeframe: str        # "M15" or "H1"
    direction: int        # +1 bullish OB, -1 bearish OB
    created_bar: int      # Bar index where BOS confirmed OB creation
    created_time: pd.Timestamp
    available_at: pd.Timestamp  # For M15: created_time; For H1: created_time + 1h
    proximal: float       # Entry-facing edge (high for bull OB, low for bear OB)
    distal: float         # Invalidation edge (low for bull OB, high for bear OB)
    bos_price: float      # Broken pivot level
    mitigated: bool = False
    prior_touches: int = 0
    touched_bar: Optional[int] = None


@dataclass
class OriginLegEvent:
    bar_idx: int
    timestamp: pd.Timestamp
    direction: int        # +1 bullish BOS, -1 bearish BOS
    broken_pivot_price: float
    leg_start_bar: int
    leg_start_price: float
    ob: Optional[OrderBlock] = None


@dataclass
class StructureOutput:
    symbol: str
    m15: pd.DataFrame
    h1: pd.DataFrame
    h1_pivots: List[Pivot]
    m15_pivots: List[Pivot]
    h1_obs: List[OrderBlock]
    m15_obs: List[OrderBlock]
    origin_legs: Dict[int, OriginLegEvent]
    h1_eq_pools: List[LiquidityPool]
    stats: Dict[str, int] = field(default_factory=dict)


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder's ATR(14) — strictly causal."""
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum.reduce([
        high - low,
        np.abs(high - prev_close),
        np.abs(low - prev_close),
    ])
    tr_s = pd.Series(tr, index=df.index)
    atr = tr_s.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    # Backfill initial warmup strictly with expanding mean (still causal!)
    expanding_tr = tr_s.expanding(min_periods=1).mean()
    return atr.fillna(expanding_tr)


def detect_confirmed_pivots(
    df: pd.DataFrame,
    atr: np.ndarray,
    window_l: int,
    min_atr_mult: float = 1.5,
) -> Tuple[List[Pivot], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly zero-lookahead symmetric fractal pivot detection.
    A pivot at bar `p` is ONLY confirmed at bar `c = p + window_l`.
    Noise filter: distance from last confirmed opposite pivot >= min_atr_mult * atr[c].
    Returns:
      - pivots: list of alternating confirmed Pivot objects in confirmation order
      - last_ph_price[c], last_pl_price[c]: most recent confirmed PH/PL price known at bar c
      - last_ph_bar[c], last_pl_bar[c]: bar index of that confirmed pivot (-1 if none)
    """
    n = len(df)
    highs = df["high"].to_numpy(dtype=np.float64)
    lows = df["low"].to_numpy(dtype=np.float64)
    times = df.index

    pivots: List[Pivot] = []
    last_ph_price = np.full(n, np.nan, dtype=np.float64)
    last_pl_price = np.full(n, np.nan, dtype=np.float64)
    last_ph_bar = np.full(n, -1, dtype=np.int64)
    last_pl_bar = np.full(n, -1, dtype=np.int64)

    cur_ph: Optional[Pivot] = None
    cur_pl: Optional[Pivot] = None
    last_kind: int = 0  # +1 if latest confirmed pivot is PH, -1 if PL

    for c in range(n):
        p = c - window_l
        if p >= window_l:
            left = p - window_l
            right = c + 1  # inclusive of c == p + window_l
            w_high = highs[left:right]
            w_low = lows[left:right]

            is_ph = (highs[p] == np.max(w_high)) and (highs[p] > np.max(highs[left:p]))
            is_pl = (lows[p] == np.min(w_low)) and (lows[p] < np.min(lows[left:p]))

            cur_atr = atr[c]
            min_dist = min_atr_mult * cur_atr if np.isfinite(cur_atr) else 0.0

            if is_ph and not is_pl:
                if last_kind == 0:
                    piv = Pivot(p, c, times[p], times[c], +1, float(highs[p]))
                    pivots.append(piv)
                    cur_ph = piv
                    last_kind = +1
                elif last_kind == -1:
                    if cur_pl is not None and (highs[p] - cur_pl.price) >= min_dist:
                        piv = Pivot(p, c, times[p], times[c], +1, float(highs[p]))
                        pivots.append(piv)
                        cur_ph = piv
                        last_kind = +1
                elif last_kind == +1:
                    # More extreme high before opposite low forms -> update swing high
                    if cur_ph is not None and highs[p] > cur_ph.price:
                        piv = Pivot(p, c, times[p], times[c], +1, float(highs[p]))
                        pivots[-1] = piv
                        cur_ph = piv

            elif is_pl and not is_ph:
                if last_kind == 0:
                    piv = Pivot(p, c, times[p], times[c], -1, float(lows[p]))
                    pivots.append(piv)
                    cur_pl = piv
                    last_kind = -1
                elif last_kind == +1:
                    if cur_ph is not None and (cur_ph.price - lows[p]) >= min_dist:
                        piv = Pivot(p, c, times[p], times[c], -1, float(lows[p]))
                        pivots.append(piv)
                        cur_pl = piv
                        last_kind = -1
                elif last_kind == -1:
                    if cur_pl is not None and lows[p] < cur_pl.price:
                        piv = Pivot(p, c, times[p], times[c], -1, float(lows[p]))
                        pivots[-1] = piv
                        cur_pl = piv

        if cur_ph is not None:
            last_ph_price[c] = cur_ph.price
            last_ph_bar[c] = cur_ph.bar_idx
        if cur_pl is not None:
            last_pl_price[c] = cur_pl.price
            last_pl_bar[c] = cur_pl.bar_idx

    return pivots, last_ph_price, last_pl_price, last_ph_bar, last_pl_bar


def _find_preceding_ob(
    df_open: np.ndarray,
    df_high: np.ndarray,
    df_low: np.ndarray,
    df_close: np.ndarray,
    atr: np.ndarray,
    times: pd.DatetimeIndex,
    bos_bar: int,
    leg_start_bar: int,
    direction: int,
    timeframe: str,
    ob_id: int,
    bos_price: float,
) -> Optional[OrderBlock]:
    """
    Detect the Order Block immediately preceding an Origin Leg:
    Last opposite-colored candle OR tight <= 3-bar consolidation (total height <= 1.0 * ATR)
    immediately before the Origin Leg.
    """
    search_lo = max(0, leg_start_bar - 4)
    search_hi = max(search_lo, min(bos_bar, leg_start_bar + 1))

    # 1. Look for the last opposite-colored candle right before/at leg start
    opp_idx: Optional[int] = None
    for k in range(bos_bar - 1, search_lo - 1, -1):
        if direction == +1 and df_close[k] < df_open[k]:
            opp_idx = k
            break
        if direction == -1 and df_close[k] > df_open[k]:
            opp_idx = k
            break

    proximal: Optional[float] = None
    distal: Optional[float] = None

    if opp_idx is not None:
        # Check if a tight <=3-bar consolidation wraps opp_idx with height <= 1.0 * ATR
        c_start = max(0, opp_idx - 2)
        c_end = opp_idx + 1
        c_hi = float(np.max(df_high[c_start:c_end]))
        c_lo = float(np.min(df_low[c_start:c_end]))
        if (c_hi - c_lo) <= 1.0 * atr[bos_bar]:
            proximal = c_hi if direction == +1 else c_lo
            distal = c_lo if direction == +1 else c_hi
        else:
            proximal = float(df_high[opp_idx]) if direction == +1 else float(df_low[opp_idx])
            distal = float(df_low[opp_idx]) if direction == +1 else float(df_high[opp_idx])
    else:
        # Fallback: tight <=3-bar consolidation immediately preceding leg_start_bar
        c_start = max(0, leg_start_bar - 2)
        c_end = max(c_start + 1, leg_start_bar + 1)
        c_hi = float(np.max(df_high[c_start:c_end]))
        c_lo = float(np.min(df_low[c_start:c_end]))
        if (c_hi - c_lo) <= 1.0 * atr[bos_bar]:
            proximal = c_hi if direction == +1 else c_lo
            distal = c_lo if direction == +1 else c_hi
        else:
            idx = max(0, leg_start_bar)
            proximal = float(df_high[idx]) if direction == +1 else float(df_low[idx])
            distal = float(df_low[idx]) if direction == +1 else float(df_high[idx])

    if proximal is None or distal is None or proximal == distal:
        return None

    created_time = times[bos_bar]
    avail_time = created_time + pd.Timedelta(hours=1) if timeframe == "H1" else created_time
    return OrderBlock(
        ob_id=ob_id,
        timeframe=timeframe,
        direction=direction,
        created_bar=bos_bar,
        created_time=created_time,
        available_at=avail_time,
        proximal=proximal,
        distal=distal,
        bos_price=bos_price,
    )


def _check_origin_leg_criteria(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    atr_val: float,
    i: int,
    direction: int,
) -> Tuple[bool, int]:
    """
    Check Origin Leg criteria ending at bar `i`:
      (A) >= 2 consecutive same-direction bars closing in top/bottom 25% of their own candle range, OR
      (B) Total displacement >= 2.5 * ATR(14) within <= 5 bars.
    Returns (qualified, estimated_leg_start_bar).
    """
    # Check criterion A: >= 2 consecutive strong bars ending at i (or i-1, i)
    crit_a = False
    if i >= 1:
        strong_count = 0
        for k in (i, i - 1):
            rng = highs[k] - lows[k]
            if rng <= 0:
                break
            if direction == +1:
                if closes[k] > opens[k] and ((closes[k] - lows[k]) / rng) >= 0.75:
                    strong_count += 1
            else:
                if closes[k] < opens[k] and ((highs[k] - closes[k]) / rng) >= 0.75:
                    strong_count += 1
        crit_a = strong_count >= 2

    # Check criterion B: displacement >= 2.5 * ATR within <= 5 bars
    crit_b = False
    lookback = min(5, i + 1)
    start_window = i - lookback + 1
    if direction == +1:
        min_idx = start_window + int(np.argmin(lows[start_window : i + 1]))
        disp = closes[i] - lows[min_idx]
        crit_b = disp >= 2.5 * atr_val
        leg_start = min_idx
    else:
        max_idx = start_window + int(np.argmax(highs[start_window : i + 1]))
        disp = highs[max_idx] - closes[i]
        crit_b = disp >= 2.5 * atr_val
        leg_start = max_idx

    return (crit_a or crit_b), leg_start


def compute_h1_structure(df_h1: pd.DataFrame) -> Tuple[pd.DataFrame, List[Pivot], List[OrderBlock], List[LiquidityPool]]:
    """
    Compute strictly causal H1 market state (+1, -1, 0, MEGAPHONE_LOCK), H1 range bounds,
    H1 confirmed pivots (L=5), H1 Equal Highs/Lows liquidity pools, and H1 Order Blocks.
    """
    h1 = df_h1.copy()
    atr_s = compute_atr(h1, 14)
    h1["atr"] = atr_s
    atr = atr_s.to_numpy(dtype=np.float64)

    pivots, ph_arr, pl_arr, ph_bar_arr, pl_bar_arr = detect_confirmed_pivots(h1, atr, window_l=5, min_atr_mult=1.5)
    h1["ph"] = ph_arr
    h1["pl"] = pl_arr

    n = len(h1)
    opens = h1["open"].to_numpy(dtype=np.float64)
    highs = h1["high"].to_numpy(dtype=np.float64)
    lows = h1["low"].to_numpy(dtype=np.float64)
    closes = h1["close"].to_numpy(dtype=np.float64)
    times = h1.index

    states = np.full(n, STATE_RANGE, dtype=np.int64)
    range_high = np.full(n, np.nan, dtype=np.float64)
    range_low = np.full(n, np.nan, dtype=np.float64)
    impulse_start_arr = np.full(n, np.nan, dtype=np.float64)
    impulse_end_arr = np.full(n, np.nan, dtype=np.float64)

    # Index pivots by confirm_idx for strictly causal arrival
    pivots_by_confirm: Dict[int, List[Pivot]] = {}
    for pv in pivots:
        pivots_by_confirm.setdefault(pv.confirm_idx, []).append(pv)

    cur_state = STATE_RANGE
    imp_start = np.nan
    imp_end = np.nan
    cur_rh = np.nan
    cur_rl = np.nan

    # Active swing boundaries for break & megaphone tracking
    broken_ph_bar = -1
    broken_pl_bar = -1
    last_bos_dir = 0
    bos_guard_pl = np.nan  # PL active when bullish BOS occurred (breaking it -> megaphone)
    bos_guard_ph = np.nan  # PH active when bearish BOS occurred (breaking it -> megaphone)
    bos_guard_pl_bar = -1
    bos_guard_ph_bar = -1
    mega_wait_new_ph_bar = -1
    mega_wait_new_pl_bar = -1

    # Equal Highs / Equal Lows tracking
    prev_ph: Optional[Pivot] = None
    prev_pl: Optional[Pivot] = None
    eq_pools: List[LiquidityPool] = []
    pool_seq = 1

    # H1 Order Blocks
    h1_obs: List[OrderBlock] = []
    ob_seq = 1

    for i in range(n):
        # 1. Receive any pivots confirmed at bar i (zero-lookahead)
        for pv in pivots_by_confirm.get(i, []):
            if pv.kind == +1:
                if prev_ph is not None and abs(pv.price - prev_ph.price) <= 0.25 * atr[i]:
                    eq_pools.append(
                        LiquidityPool(
                            pool_id=pool_seq,
                            kind="EQH",
                            side=+1,
                            price=float(max(pv.price, prev_ph.price)),
                            available_at=times[i] + pd.Timedelta(hours=1),
                            expires_at=times[i] + pd.Timedelta(days=10),
                        )
                    )
                    pool_seq += 1
                prev_ph = pv
            else:
                if prev_pl is not None and abs(pv.price - prev_pl.price) <= 0.25 * atr[i]:
                    eq_pools.append(
                        LiquidityPool(
                            pool_id=pool_seq,
                            kind="EQL",
                            side=-1,
                            price=float(min(pv.price, prev_pl.price)),
                            available_at=times[i] + pd.Timedelta(hours=1),
                            expires_at=times[i] + pd.Timedelta(days=10),
                        )
                    )
                    pool_seq += 1
                prev_pl = pv

        cur_ph_p = ph_arr[i]
        cur_pl_p = pl_arr[i]
        cur_ph_b = int(ph_bar_arr[i])
        cur_pl_b = int(pl_bar_arr[i])

        # Update H1 OB mitigation status causally (body close through distal edge)
        for ob in h1_obs:
            if ob.mitigated:
                continue
            if ob.direction == +1 and closes[i] < ob.distal:
                ob.mitigated = True
            elif ob.direction == -1 and closes[i] > ob.distal:
                ob.mitigated = True

        # Check breaks using Close consistently
        bull_bos = (
            np.isfinite(cur_ph_p)
            and cur_ph_b != broken_ph_bar
            and closes[i] > cur_ph_p
        )
        bear_bos = (
            np.isfinite(cur_pl_p)
            and cur_pl_b != broken_pl_bar
            and closes[i] < cur_pl_p
        )

        # Megaphone exit check: requires a NEW pivot confirmed after lock + clean impulse BOS
        if cur_state == STATE_MEGAPHONE:
            if bull_bos and cur_ph_b > mega_wait_new_ph_bar:
                qual, leg_s = _check_origin_leg_criteria(opens, highs, lows, closes, atr[i], i, +1)
                if qual:
                    cur_state = STATE_BULL
                    broken_ph_bar = cur_ph_b
                    imp_start = cur_pl_p if np.isfinite(cur_pl_p) else float(lows[leg_s])
                    imp_end = float(highs[i])
                    cur_rh, cur_rl = imp_end, imp_start
                    last_bos_dir = +1
                    bos_guard_pl = cur_pl_p
                    bos_guard_pl_bar = cur_pl_b
                    ob = _find_preceding_ob(opens, highs, lows, closes, atr, times, i, leg_s, +1, "H1", ob_seq, cur_ph_p)
                    if ob is not None:
                        h1_obs.append(ob)
                        ob_seq += 1
            elif bear_bos and cur_pl_b > mega_wait_new_pl_bar:
                qual, leg_s = _check_origin_leg_criteria(opens, highs, lows, closes, atr[i], i, -1)
                if qual:
                    cur_state = STATE_BEAR
                    broken_pl_bar = cur_pl_b
                    imp_start = cur_ph_p if np.isfinite(cur_ph_p) else float(highs[leg_s])
                    imp_end = float(lows[i])
                    cur_rh, cur_rl = imp_start, imp_end
                    last_bos_dir = -1
                    bos_guard_ph = cur_ph_p
                    bos_guard_ph_bar = cur_ph_b
                    ob = _find_preceding_ob(opens, highs, lows, closes, atr, times, i, leg_s, -1, "H1", ob_seq, cur_pl_p)
                    if ob is not None:
                        h1_obs.append(ob)
                        ob_seq += 1
        else:
            # Check Megaphone Auto-Kill:
            # Close broke prior H1 PH, and next swing Close breaks prior H1 PL (still same guard PL)
            if (
                last_bos_dir == +1
                and np.isfinite(bos_guard_pl)
                and cur_pl_b == bos_guard_pl_bar
                and closes[i] < bos_guard_pl
            ):
                cur_state = STATE_MEGAPHONE
                broken_pl_bar = cur_pl_b
                mega_wait_new_ph_bar = cur_ph_b
                mega_wait_new_pl_bar = cur_pl_b
                cur_rh = max(cur_rh, highs[i]) if np.isfinite(cur_rh) else float(highs[i])
                cur_rl = min(cur_rl, lows[i]) if np.isfinite(cur_rl) else float(lows[i])
            elif (
                last_bos_dir == -1
                and np.isfinite(bos_guard_ph)
                and cur_ph_b == bos_guard_ph_bar
                and closes[i] > bos_guard_ph
            ):
                cur_state = STATE_MEGAPHONE
                broken_ph_bar = cur_ph_b
                mega_wait_new_ph_bar = cur_ph_b
                mega_wait_new_pl_bar = cur_pl_b
                cur_rh = max(cur_rh, highs[i]) if np.isfinite(cur_rh) else float(highs[i])
                cur_rl = min(cur_rl, lows[i]) if np.isfinite(cur_rl) else float(lows[i])
            elif bull_bos:
                broken_ph_bar = cur_ph_b
                cur_state = STATE_BULL
                imp_start = cur_pl_p if np.isfinite(cur_pl_p) else float(np.min(lows[max(0, i - 10) : i + 1]))
                imp_end = float(highs[i])
                cur_rh, cur_rl = imp_end, imp_start
                last_bos_dir = +1
                bos_guard_pl = cur_pl_p
                bos_guard_pl_bar = cur_pl_b
                qual, leg_s = _check_origin_leg_criteria(opens, highs, lows, closes, atr[i], i, +1)
                if qual:
                    ob = _find_preceding_ob(opens, highs, lows, closes, atr, times, i, leg_s, +1, "H1", ob_seq, cur_ph_p)
                    if ob is not None:
                        h1_obs.append(ob)
                        ob_seq += 1
            elif bear_bos:
                broken_pl_bar = cur_pl_b
                cur_state = STATE_BEAR
                imp_start = cur_ph_p if np.isfinite(cur_ph_p) else float(np.max(highs[max(0, i - 10) : i + 1]))
                imp_end = float(lows[i])
                cur_rh, cur_rl = imp_start, imp_end
                last_bos_dir = -1
                bos_guard_ph = cur_ph_p
                bos_guard_ph_bar = cur_ph_b
                qual, leg_s = _check_origin_leg_criteria(opens, highs, lows, closes, atr[i], i, -1)
                if qual:
                    ob = _find_preceding_ob(opens, highs, lows, closes, atr, times, i, leg_s, -1, "H1", ob_seq, cur_pl_p)
                    if ob is not None:
                        h1_obs.append(ob)
                        ob_seq += 1
            else:
                # Extend impulse leg & check 75% retracement wick invalidation
                if cur_state == STATE_BULL:
                    if highs[i] > imp_end:
                        imp_end = float(highs[i])
                        cur_rh = imp_end
                    if np.isfinite(imp_start) and np.isfinite(imp_end) and imp_end > imp_start:
                        # 75% retracement check: L_pullback <= P_start + 0.25 * (P_end - P_start)
                        if lows[i] <= imp_start + 0.25 * (imp_end - imp_start):
                            cur_state = STATE_RANGE
                            cur_rh = imp_end
                            cur_rl = min(imp_start, float(lows[i]))
                elif cur_state == STATE_BEAR:
                    if lows[i] < imp_end:
                        imp_end = float(lows[i])
                        cur_rl = imp_end
                    if np.isfinite(imp_start) and np.isfinite(imp_end) and imp_start > imp_end:
                        # Mirror: H_pullback >= P_start - 0.25 * (P_start - P_end)
                        if highs[i] >= imp_start - 0.25 * (imp_start - imp_end):
                            cur_state = STATE_RANGE
                            cur_rh = max(imp_start, float(highs[i]))
                            cur_rl = imp_end
                else:
                    # Neutral/Range: maintain range bounds from confirmed H1 PH/PL if available
                    if np.isfinite(cur_ph_p) and np.isfinite(cur_pl_p) and cur_ph_p > cur_pl_p:
                        cur_rh = cur_ph_p
                        cur_rl = cur_pl_p

        states[i] = cur_state
        range_high[i] = cur_rh
        range_low[i] = cur_rl
        impulse_start_arr[i] = imp_start
        impulse_end_arr[i] = imp_end

    h1["state"] = states
    h1["range_high"] = range_high
    h1["range_low"] = range_low
    h1["impulse_start"] = impulse_start_arr
    h1["impulse_end"] = impulse_end_arr
    return h1, pivots, h1_obs, eq_pools


def compute_session_liquidity_and_weekly_open(df_m15: pd.DataFrame) -> pd.DataFrame:
    """
    Strictly causal daily PDH/PDL, Asian Session High/Low (05:00-14:00 HKT),
    Monday 06:00 HKT Weekly Open, and Prior-Session OHLCV Volume Profile POC.
    All values for bar `t` depend ONLY on bars strictly completed BEFORE `t`.
    """
    idx = df_m15.index
    # Define trading day boundary at 06:00 HKT (matching Forex daily rollover & Monday 06:00 open)
    shifted_day = (idx - pd.Timedelta(hours=6)).date
    tmp = pd.DataFrame(
        {
            "high": df_m15["high"].to_numpy(dtype=np.float64),
            "low": df_m15["low"].to_numpy(dtype=np.float64),
            "close": df_m15["close"].to_numpy(dtype=np.float64),
            "open": df_m15["open"].to_numpy(dtype=np.float64),
            "volume": df_m15["volume"].to_numpy(dtype=np.float64),
            "tday": shifted_day,
            "hour": idx.hour,
            "weekday": idx.weekday,
        },
        index=idx,
    )

    # 1. Previous Day High / Low (PDH / PDL): strictly prior completed trading day
    daily_hl = tmp.groupby("tday").agg(day_high=("high", "max"), day_low=("low", "min"))
    daily_hl["pdh"] = daily_hl["day_high"].shift(1)
    daily_hl["pdl"] = daily_hl["day_low"].shift(1)

    # 2. Asian Session High / Low: 05:00 <= hour < 14:00 HKT on same calendar date (HKT)
    # Visible ONLY when hour >= 14 (i.e. strictly after 13:45 bar closes at 14:00 HKT!)
    cal_date = idx.date
    tmp["cal_date"] = cal_date
    asia_mask = (tmp["hour"] >= 5) & (tmp["hour"] < 14)
    asia_hl = tmp.loc[asia_mask].groupby("cal_date").agg(asia_h=("high", "max"), asia_l=("low", "min"))

    out = pd.DataFrame(index=idx)
    out["pdh"] = pd.Series(shifted_day, index=idx).map(daily_hl["pdh"]).to_numpy(dtype=np.float64)
    out["pdl"] = pd.Series(shifted_day, index=idx).map(daily_hl["pdl"]).to_numpy(dtype=np.float64)

    asia_h_mapped = pd.Series(cal_date, index=idx).map(asia_hl["asia_h"]).to_numpy(dtype=np.float64)
    asia_l_mapped = pd.Series(cal_date, index=idx).map(asia_hl["asia_l"]).to_numpy(dtype=np.float64)
    # Mask out before 14:00 HKT so zero lookahead inside Asian session!
    after_asia = (idx.hour >= 14).astype(bool)
    out["asia_high"] = np.where(after_asia, asia_h_mapped, np.nan)
    out["asia_low"] = np.where(after_asia, asia_l_mapped, np.nan)

    # 3. Monday 06:00 HKT Weekly Open (strictly causal: forward-filled from first bar >= Mon 06:00)
    # ISO week key based on shifted_day (so Sun night / Mon <06:00 belongs to previous week until Mon 06:00)
    shifted_ts = idx - pd.Timedelta(hours=6)
    iso = shifted_ts.isocalendar()
    week_key = (iso.year.astype(str) + "-" + iso.week.astype(str)).to_numpy()
    week_open = np.full(len(df_m15), np.nan, dtype=np.float64)
    last_wk = None
    cur_wo = np.nan
    opens_arr = df_m15["open"].to_numpy(dtype=np.float64)
    for k in range(len(df_m15)):
        wk = week_key[k]
        if wk != last_wk:
            cur_wo = opens_arr[k]
            last_wk = wk
        week_open[k] = cur_wo
    out["weekly_open"] = week_open

    # 4. Prior Session OHLCV Volume Profile POC (proxy on M15 OHLCV binned by ~0.25*ATR_daily/24)
    # Strictly computed from PRIOR completed trading day `tday - 1`, never current day!
    day_poc_low: Dict[object, float] = {}
    day_poc_high: Dict[object, float] = {}
    day_poc_valid: Dict[object, bool] = {}

    unique_days = list(daily_hl.index)
    grouped = {d: g for d, g in tmp.groupby("tday")}
    for d in unique_days:
        g = grouped[d]
        d_hi = float(g["high"].max())
        d_lo = float(g["low"].min())
        rng = d_hi - d_lo
        if rng <= 0 or len(g) < 8:
            day_poc_low[d] = np.nan
            day_poc_high[d] = np.nan
            day_poc_valid[d] = False
            continue
        # Bin width ~ range / 20 (roughly 0.25 * H1 ATR scale)
        n_bins = 20
        edges = np.linspace(d_lo, d_hi, n_bins + 1)
        tp = (g["high"].to_numpy() + g["low"].to_numpy() + g["close"].to_numpy()) / 3.0
        vol = g["volume"].to_numpy()
        hist, _ = np.histogram(tp, bins=edges, weights=vol)
        nonzero = hist[hist > 0]
        if len(nonzero) == 0:
            day_poc_low[d] = np.nan
            day_poc_high[d] = np.nan
            day_poc_valid[d] = False
            continue
        max_idx = int(np.argmax(hist))
        max_vol = float(hist[max_idx])
        med_vol = float(np.median(nonzero))
        valid = (med_vol > 0) and (max_vol >= 1.5 * med_vol)
        day_poc_low[d] = float(edges[max_idx])
        day_poc_high[d] = float(edges[max_idx + 1])
        day_poc_valid[d] = valid

    # Shift by +1 trading day so day `d` ONLY sees day `d-1`'s completed session POC!
    prev_day_map = {unique_days[i]: unique_days[i - 1] for i in range(1, len(unique_days))}
    prev_tday_s = pd.Series(shifted_day, index=idx).map(prev_day_map)
    out["prev_poc_low"] = prev_tday_s.map(day_poc_low).to_numpy(dtype=np.float64)
    out["prev_poc_high"] = prev_tday_s.map(day_poc_high).to_numpy(dtype=np.float64)
    out["prev_poc_valid"] = prev_tday_s.map(day_poc_valid).astype("boolean").fillna(False).to_numpy(dtype=bool)

    return out


def compute_dxy_smt_flags(
    asset_h1: pd.DataFrame,
    asset_h1_pivots: List[Pivot],
    dxy_h1: Optional[pd.DataFrame],
) -> pd.DataFrame:
    """
    Strictly zero-lookahead H1 DXY SMT Divergence flags (for USD-quoted pairs: EURUSD, GBPUSD, XAUUSD).
    - Bullish SMT (+1): Asset confirms a lower H1 PL (`PL_curr < PL_prev`) while DXY fails to confirm
      a higher H1 PH (`DXY_PH_curr <= DXY_PH_prev`) with pivot bars within ±2 H1 bars.
    - Bearish SMT (-1): Asset confirms a higher H1 PH (`PH_curr > PH_prev`) while DXY fails to confirm
      a lower H1 PL (`DXY_PL_curr >= DXY_PL_prev`) within ±2 H1 bars.
    Each flag only becomes active AFTER BOTH pivots are confirmed and remains active for 24 H1 bars.
    """
    out = pd.DataFrame(
        {
            "smt_bull": np.zeros(len(asset_h1), dtype=bool),
            "smt_bear": np.zeros(len(asset_h1), dtype=bool),
        },
        index=asset_h1.index,
    )
    if dxy_h1 is None or dxy_h1.empty:
        return out

    dxy_atr = compute_atr(dxy_h1, 14).to_numpy(dtype=np.float64)
    dxy_pivots, _, _, _, _ = detect_confirmed_pivots(dxy_h1, dxy_atr, window_l=5, min_atr_mult=1.5)

    asset_phs = [p for p in asset_h1_pivots if p.kind == +1]
    asset_pls = [p for p in asset_h1_pivots if p.kind == -1]
    dxy_phs = [p for p in dxy_pivots if p.kind == +1]
    dxy_pls = [p for p in dxy_pivots if p.kind == -1]

    # Map timestamps to integer H1 positions for ±2h check
    idx_ns = asset_h1.index.view("int64")
    two_hours = pd.Timedelta(hours=2)

    def mark_active(confirm_ts: pd.Timestamp, col: str, duration_bars: int = 24) -> None:
        pos = int(np.searchsorted(idx_ns, confirm_ts.value, side="left"))
        if pos < len(out):
            out.iloc[pos : min(len(out), pos + duration_bars), out.columns.get_loc(col)] = True

    # Bullish SMT: Asset Lower Low vs DXY Equal/Lower High
    for k in range(1, len(asset_pls)):
        p_prev, p_curr = asset_pls[k - 1], asset_pls[k]
        if p_curr.price >= p_prev.price:
            continue
        # Match DXY PH near p_prev and p_curr (±2 hours)
        m_prev = [d for d in dxy_phs if abs(d.timestamp - p_prev.timestamp) <= two_hours]
        m_curr = [d for d in dxy_phs if abs(d.timestamp - p_curr.timestamp) <= two_hours]
        if m_prev and m_curr:
            d_prev, d_curr = m_prev[-1], m_curr[-1]
            if d_curr.price <= d_prev.price:
                known_at = max(p_curr.confirm_time, d_curr.confirm_time)
                mark_active(known_at, "smt_bull", duration_bars=24)

    # Bearish SMT: Asset Higher High vs DXY Equal/Higher Low
    for k in range(1, len(asset_phs)):
        p_prev, p_curr = asset_phs[k - 1], asset_phs[k]
        if p_curr.price <= p_prev.price:
            continue
        m_prev = [d for d in dxy_pls if abs(d.timestamp - p_prev.timestamp) <= two_hours]
        m_curr = [d for d in dxy_pls if abs(d.timestamp - p_curr.timestamp) <= two_hours]
        if m_prev and m_curr:
            d_prev, d_curr = m_prev[-1], m_curr[-1]
            if d_curr.price >= d_prev.price:
                known_at = max(p_curr.confirm_time, d_curr.confirm_time)
                mark_active(known_at, "smt_bear", duration_bars=24)

    return out


def build_symbol_structure(
    symbol: str,
    df_m15: pd.DataFrame,
    df_h1: pd.DataFrame,
    dxy_h1: Optional[pd.DataFrame] = None,
) -> StructureOutput:
    """
    Build the complete strictly zero-lookahead M15 + aligned H1 structure dataset for one symbol.
    """
    # 1. H1 structure
    h1_struct, h1_pivots, h1_obs, h1_eq_pools = compute_h1_structure(df_h1)
    smt_h1 = compute_dxy_smt_flags(h1_struct, h1_pivots, dxy_h1)
    h1_struct["smt_bull"] = smt_h1["smt_bull"]
    h1_struct["smt_bear"] = smt_h1["smt_bear"]

    # 2. Strictly align closed H1 features to M15:
    # An H1 bar opened at T closes at T + 1h -> available_at = T + 1h!
    h1_for_merge = h1_struct[
        ["state", "range_high", "range_low", "atr", "ph", "pl", "smt_bull", "smt_bear"]
    ].rename(
        columns={
            "state": "h1_state",
            "range_high": "h1_range_high",
            "range_low": "h1_range_low",
            "atr": "h1_atr",
            "ph": "h1_ph",
            "pl": "h1_pl",
            "smt_bull": "h1_smt_bull",
            "smt_bear": "h1_smt_bear",
        }
    ).copy()
    h1_for_merge["available_at"] = h1_for_merge.index + pd.Timedelta(hours=1)
    h1_for_merge = h1_for_merge.sort_values("available_at")

    m15 = df_m15.copy()
    m15["atr"] = compute_atr(m15, 14)

    m15_left = pd.DataFrame({"timestamp": m15.index})
    aligned_h1 = pd.merge_asof(
        m15_left,
        h1_for_merge,
        left_on="timestamp",
        right_on="available_at",
        direction="backward",
    ).set_index("timestamp")

    for col in ["h1_state", "h1_range_high", "h1_range_low", "h1_atr", "h1_ph", "h1_pl", "h1_smt_bull", "h1_smt_bear"]:
        m15[col] = aligned_h1[col]
    m15["h1_state"] = m15["h1_state"].fillna(STATE_RANGE).astype(np.int64)
    m15["h1_smt_bull"] = m15["h1_smt_bull"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    m15["h1_smt_bear"] = m15["h1_smt_bear"].astype("boolean").fillna(False).to_numpy(dtype=bool)

    # 3. Causal Session liquidity (PDH/PDL, Asia H/L), Weekly Open, Prior Session VP POC
    sess_df = compute_session_liquidity_and_weekly_open(m15)
    for col in sess_df.columns:
        m15[col] = sess_df[col]

    # 4. M15 confirmed pivots (L=3, noise filter 1.5*ATR)
    m15_atr = m15["atr"].to_numpy(dtype=np.float64)
    m15_pivots, m15_ph, m15_pl, m15_ph_bar, m15_pl_bar = detect_confirmed_pivots(
        m15, m15_atr, window_l=3, min_atr_mult=1.5
    )
    m15["ph"] = m15_ph
    m15["pl"] = m15_pl
    m15["ph_bar"] = m15_ph_bar
    m15["pl_bar"] = m15_pl_bar

    # 5. M15 Origin Legs & M15 Order Blocks (strictly causal bar-by-bar)
    n = len(m15)
    opens = m15["open"].to_numpy(dtype=np.float64)
    highs = m15["high"].to_numpy(dtype=np.float64)
    lows = m15["low"].to_numpy(dtype=np.float64)
    closes = m15["close"].to_numpy(dtype=np.float64)
    times = m15.index

    origin_legs: Dict[int, OriginLegEvent] = {}
    m15_obs: List[OrderBlock] = []
    ob_seq = 1
    broken_ph_bar = -1
    broken_pl_bar = -1

    for i in range(n):
        cur_ph_p = m15_ph[i]
        cur_pl_p = m15_pl[i]
        cur_ph_b = int(m15_ph_bar[i])
        cur_pl_b = int(m15_pl_bar[i])

        # Bullish BOS on M15 (Close > most recent confirmed M15 PH)
        if np.isfinite(cur_ph_p) and cur_ph_b != broken_ph_bar and closes[i] > cur_ph_p:
            broken_ph_bar = cur_ph_b
            qual, leg_s = _check_origin_leg_criteria(opens, highs, lows, closes, m15_atr[i], i, +1)
            if qual:
                ob = _find_preceding_ob(opens, highs, lows, closes, m15_atr, times, i, leg_s, +1, "M15", ob_seq, cur_ph_p)
                if ob is not None:
                    m15_obs.append(ob)
                    ob_seq += 1
                origin_legs[i] = OriginLegEvent(
                    bar_idx=i,
                    timestamp=times[i],
                    direction=+1,
                    broken_pivot_price=float(cur_ph_p),
                    leg_start_bar=leg_s,
                    leg_start_price=float(lows[leg_s]),
                    ob=ob,
                )

        # Bearish BOS on M15 (Close < most recent confirmed M15 PL)
        elif np.isfinite(cur_pl_p) and cur_pl_b != broken_pl_bar and closes[i] < cur_pl_p:
            broken_pl_bar = cur_pl_b
            qual, leg_s = _check_origin_leg_criteria(opens, highs, lows, closes, m15_atr[i], i, -1)
            if qual:
                ob = _find_preceding_ob(opens, highs, lows, closes, m15_atr, times, i, leg_s, -1, "M15", ob_seq, cur_pl_p)
                if ob is not None:
                    m15_obs.append(ob)
                    ob_seq += 1
                origin_legs[i] = OriginLegEvent(
                    bar_idx=i,
                    timestamp=times[i],
                    direction=-1,
                    broken_pivot_price=float(cur_pl_p),
                    leg_start_bar=leg_s,
                    leg_start_price=float(highs[leg_s]),
                    ob=ob,
                )

    stats = {
        "m15_bars": n,
        "h1_bars": len(h1_struct),
        "h1_pivots": len(h1_pivots),
        "h1_eq_pools": len(h1_eq_pools),
        "h1_obs": len(h1_obs),
        "m15_pivots": len(m15_pivots),
        "m15_origin_legs": len(origin_legs),
        "m15_obs": len(m15_obs),
        "h1_megaphone_bars": int((h1_struct["state"] == STATE_MEGAPHONE).sum()),
    }
    return StructureOutput(
        symbol=symbol,
        m15=m15,
        h1=h1_struct,
        h1_pivots=h1_pivots,
        m15_pivots=m15_pivots,
        h1_obs=h1_obs,
        m15_obs=m15_obs,
        origin_legs=origin_legs,
        h1_eq_pools=h1_eq_pools,
        stats=stats,
    )
