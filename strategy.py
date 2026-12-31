#!/usr/bin/env python3
"""
strategy.py — Cycle 3-Q (v1.1) causal signal generator, confluence checks,
net R:R cost filter, and modular feature flags.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from structure import (
    LiquidityPool,
    OrderBlock,
    STATE_BEAR,
    STATE_BULL,
    STATE_MEGAPHONE,
    STATE_RANGE,
    StructureOutput,
)

# Round-trip transaction cost floor assumptions:
# Spread floor in price + Commission ($7/standard lot round-trip converted to price units):
#   EURUSD: 0.8 pips (0.00008) + $7/100k (0.00007) = 0.00015 (1.5 pips)
#   GBPUSD: 1.0 pip  (0.00010) + $7/100k (0.00007) = 0.00017 (1.7 pips)
#   XAUUSD: $0.30              + $7/100oz ($0.07)  = $0.37
COST_SPECS: Dict[str, Dict[str, float]] = {
    "EURUSD": {"spread_floor": 0.00008, "commission_price": 0.00007, "pip_size": 0.0001},
    "GBPUSD": {"spread_floor": 0.00010, "commission_price": 0.00007, "pip_size": 0.0001},
    "XAUUSD": {"spread_floor": 0.30,    "commission_price": 0.07,    "pip_size": 0.10},
}


@dataclass
class StrategyConfig:
    name: str = "Baseline_v1.1"
    entry_mode: str = "split_2_bullet"   # "split_2_bullet" or "single_618"
    sl_mode: str = "sl_088"              # "sl_088" or "sl_sweep"
    mgmt_mode: str = "mgmt_gradual"      # "mgmt_gradual" or "mgmt_early_be"
    ob_max_age: int = 64                 # M15 bars (~16h); test 96 in ablation
    sweep_return_bars: int = 2           # <=2 bars (test 3 in ablation)
    bos_max_bars: int = 12               # <=12 bars after sweep (test 16 in ablation)
    min_net_rr: float = 1.5              # Net R:R to TP1 after exact spread+commission
    limit_expiry_bars: int = 32          # 8 hours on M15
    base_risk_pct: float = 0.0075        # 0.75% base risk per setup
    use_risk_governor: bool = True
    use_bid_ask_spread: bool = True      # Use max(fixed_floor, real_bar_spread) + commission
    spread_multiplier: float = 1.0       # Stress-test multiplier applied to spread (e.g. 1.5x)
    # Modular Feature Flags (ALL False in Baseline)
    flag_weekly_open: bool = False
    flag_tue_wed_boost: bool = False
    flag_dxy_smt: bool = False
    flag_vp_poc: bool = False
    use_news_filter: bool = False        # Auto-enabled only if ./data/news_calendar.csv exists


@dataclass
class ArmedSetup:
    setup_id: int
    symbol: str
    direction: int                # +1 Long, -1 Short
    armed_bar: int
    armed_time: pd.Timestamp
    sweep_bar: int
    sweep_time: pd.Timestamp
    bos_bar: int
    bos_time: pd.Timestamp
    pool_kind: str
    pool_price: float
    p_sweep: float                # Fib 1.0
    p_extreme: float              # Fib 0.0 (P_high for long, P_low for short)
    ob_id: int
    ob_proximal: float
    ob_distal: float
    ob_created_bar: int
    limit1_price: float
    limit2_price: Optional[float]  # None if single_618
    sl_price: float
    sl_used_fallback: bool
    tp1_price: float              # Fib 0.0
    tp2_price: float              # Fib -0.272
    tp_runner_price: float        # Fib -1.0
    cost_in_price: float
    net_rr_tp1: float
    h1_state: int
    risk_multiplier: float        # 1.25 on Tue/Wed if flag_tue_wed_boost else 1.0
    atr_at_arm: float


def get_round_trip_cost_in_price(
    symbol: str,
    bar_spread: Optional[float],
    use_bid_ask: bool = True,
    spread_multiplier: float = 1.0,
) -> float:
    """
    Compute exact round-trip transaction cost in price units:
      max(fixed_spread_floor, actual_bar_spread) * spread_multiplier + commission_in_price.
    """
    spec = COST_SPECS[symbol]
    spread = spec["spread_floor"]
    if use_bid_ask and bar_spread is not None and np.isfinite(bar_spread) and bar_spread > 0:
        spread = max(spread, float(bar_spread))
    return (spread * float(spread_multiplier)) + spec["commission_price"]


def fib_price(direction: int, p_sweep: float, p_extreme: float, level: float) -> float:
    """
    Fib anchor strictly 1.0 = P_sweep to 0.0 = P_extreme (P_high for long, P_low for short).
      Long : P_high - level * (P_high - P_sweep)
      Short: P_low  + level * (P_sweep - P_low)
    """
    span = abs(p_extreme - p_sweep)
    if direction == +1:
        return p_extreme - level * span
    return p_extreme + level * span


def in_session_gate_hkt(ts: pd.Timestamp) -> bool:
    """Arm new limit orders ONLY during 14:00-17:00 (London) and 19:00-23:00 (NY) HKT."""
    h = ts.hour
    return (14 <= h < 17) or (19 <= h < 23)


def load_news_calendar(path: Path = Path("./data/news_calendar.csv")) -> Optional[pd.DatetimeIndex]:
    """Load optional high-impact USD/EUR/GBP news timestamps normalized to HKT."""
    if not path.is_file():
        return None
    try:
        df = pd.read_csv(path)
        ts_col = next((c for c in df.columns if "time" in c.lower() or "date" in c.lower()), df.columns[0])
        if "currency" in df.columns:
            df = df[df["currency"].astype(str).str.upper().isin(["USD", "EUR", "GBP"])]
        if "impact" in df.columns:
            df = df[df["impact"].astype(str).str.lower().isin(["high", "red", "3"])]
        ts = pd.to_datetime(df[ts_col], utc=True).dt.tz_convert("Asia/Hong_Kong")
        return pd.DatetimeIndex(ts.sort_values().unique())
    except Exception:
        return None


def is_in_news_blackout(ts: pd.Timestamp, news_times: Optional[pd.DatetimeIndex]) -> bool:
    """True if ts falls within [-5 min, +10 min] of any high-impact event."""
    if news_times is None or len(news_times) == 0:
        return False
    # Event E blocks if E - 5min <= ts <= E + 10min  <=>  ts - 10min <= E <= ts + 5min
    lo = ts - pd.Timedelta(minutes=10)
    hi = ts + pd.Timedelta(minutes=5)
    pos = int(news_times.searchsorted(lo, side="left"))
    return pos < len(news_times) and news_times[pos] <= hi


def _intervals_overlap(a1: float, a2: float, b1: float, b2: float) -> bool:
    lo_a, hi_a = (a1, a2) if a1 <= a2 else (a2, a1)
    lo_b, hi_b = (b1, b2) if b1 <= b2 else (b2, b1)
    return max(lo_a, lo_b) <= min(hi_a, hi_b)


def generate_symbol_signals(
    struct: StructureOutput,
    cfg: StrategyConfig,
    news_times: Optional[pd.DatetimeIndex] = None,
) -> Tuple[Dict[int, ArmedSetup], Dict[str, int]]:
    """
    Strictly causal M15 signal generator for one symbol.
    Returns:
      - armed_by_bar: Dict[m15_bar_idx, ArmedSetup] (armed at close of bar `i`, active from `i + 1`)
      - funnel_stats: Diagnostic counts at every gate (sweeps, BOS, OB confluence, R:R, No-Mountain, armed)
    """
    m15 = struct.m15
    n = len(m15)
    times = m15.index
    opens = m15["open"].to_numpy(dtype=np.float64)
    highs = m15["high"].to_numpy(dtype=np.float64)
    lows = m15["low"].to_numpy(dtype=np.float64)
    closes = m15["close"].to_numpy(dtype=np.float64)
    atrs = m15["atr"].to_numpy(dtype=np.float64)
    spreads = m15["spread"].to_numpy(dtype=np.float64) if "spread" in m15.columns else np.full(n, np.nan)

    h1_states = m15["h1_state"].to_numpy(dtype=np.int64)
    h1_rh = m15["h1_range_high"].to_numpy(dtype=np.float64)
    h1_rl = m15["h1_range_low"].to_numpy(dtype=np.float64)
    h1_smt_bull = m15["h1_smt_bull"].to_numpy(dtype=bool)
    h1_smt_bear = m15["h1_smt_bear"].to_numpy(dtype=bool)

    pdh = m15["pdh"].to_numpy(dtype=np.float64)
    pdl = m15["pdl"].to_numpy(dtype=np.float64)
    asia_h = m15["asia_high"].to_numpy(dtype=np.float64)
    asia_l = m15["asia_low"].to_numpy(dtype=np.float64)
    weekly_open = m15["weekly_open"].to_numpy(dtype=np.float64)
    poc_lo = m15["prev_poc_low"].to_numpy(dtype=np.float64)
    poc_hi = m15["prev_poc_high"].to_numpy(dtype=np.float64)
    poc_valid = m15["prev_poc_valid"].to_numpy(dtype=bool)

    # Index M15 OBs by created_bar for causal arrival & live touch/mitigation updates
    m15_obs_by_bar: Dict[int, List[OrderBlock]] = {}
    for ob in struct.m15_obs:
        # Fresh copy per run so ablation runs don't mutate shared structure state!
        copy_ob = OrderBlock(
            ob_id=ob.ob_id,
            timeframe=ob.timeframe,
            direction=ob.direction,
            created_bar=ob.created_bar,
            created_time=ob.created_time,
            available_at=ob.available_at,
            proximal=ob.proximal,
            distal=ob.distal,
            bos_price=ob.bos_price,
        )
        m15_obs_by_bar.setdefault(copy_ob.created_bar, []).append(copy_ob)

    # Fresh copy of H1 OBs sorted by available_at (strictly after H1 close!)
    h1_obs_sorted = sorted(
        [
            OrderBlock(
                ob_id=o.ob_id,
                timeframe="H1",
                direction=o.direction,
                created_bar=o.created_bar,
                created_time=o.created_time,
                available_at=o.available_at,
                proximal=o.proximal,
                distal=o.distal,
                bos_price=o.bos_price,
            )
            for o in struct.h1_obs
        ],
        key=lambda o: o.available_at,
    )
    h1_ob_ptr = 0
    active_h1_obs: List[OrderBlock] = []

    # H1 EQH/EQL pools sorted by available_at
    eq_pools_sorted = sorted(struct.h1_eq_pools, key=lambda p: p.available_at)
    eq_ptr = 0
    active_eq_pools: List[LiquidityPool] = []

    # Active M15 OBs tracked causally
    active_m15_obs: List[OrderBlock] = []

    # Pending sweep trackers: list of dicts {side, pool_kind, pool_price, start_bar, extreme_price, confirmed, confirm_bar}
    pending_sweeps: List[dict] = []
    confirmed_sweeps: List[dict] = []

    # Post-BOS impulse trackers waiting for pullback start (<= 3 bars) to lock P_high / P_low without lookahead
    tracking_impulses: List[dict] = []

    armed_by_bar: Dict[int, ArmedSetup] = {}
    setup_seq = 1

    funnel = {
        "sweeps_confirmed": 0,
        "bos_matched": 0,
        "context_passed": 0,
        "ob_fib_passed": 0,
        "no_mountain_passed": 0,
        "net_rr_passed": 0,
        "session_passed": 0,
        "flags_passed": 0,
        "armed_setups": 0,
    }

    for i in range(n):
        ts = times[i]
        atr_i = atrs[i]
        if not np.isfinite(atr_i) or atr_i <= 0:
            continue

        # 1. Admit newly available H1 OBs and H1 EQH/EQL pools (strictly available_at <= ts)
        while h1_ob_ptr < len(h1_obs_sorted) and h1_obs_sorted[h1_ob_ptr].available_at <= ts:
            active_h1_obs.append(h1_obs_sorted[h1_ob_ptr])
            h1_ob_ptr += 1

        while eq_ptr < len(eq_pools_sorted) and eq_pools_sorted[eq_ptr].available_at <= ts:
            active_eq_pools.append(eq_pools_sorted[eq_ptr])
            eq_ptr += 1
        # Prune expired EQ pools
        active_eq_pools = [p for p in active_eq_pools if p.expires_at is None or p.expires_at >= ts]

        # 2. Update mitigation / touch state on ALREADY-EXISTING active M15 & H1 OBs
        # (Done BEFORE admitting new OB created on bar i, and note: an OB created at bar i
        #  has prior_touches == 0 while waiting for its 1st retracement touch!)
        kept_m15_obs: List[OrderBlock] = []
        for ob in active_m15_obs:
            age = i - ob.created_bar
            if age > cfg.ob_max_age:
                continue
            # Body close through distal -> mitigated
            if ob.direction == +1 and closes[i] < ob.distal:
                ob.mitigated = True
                continue
            if ob.direction == -1 and closes[i] > ob.distal:
                ob.mitigated = True
                continue
            # Touch detection (1st retracement touch)
            if ob.direction == +1 and lows[i] <= ob.proximal:
                ob.prior_touches += 1
                if ob.touched_bar is None:
                    ob.touched_bar = i
            elif ob.direction == -1 and highs[i] >= ob.proximal:
                ob.prior_touches += 1
                if ob.touched_bar is None:
                    ob.touched_bar = i
            kept_m15_obs.append(ob)
        active_m15_obs = kept_m15_obs

        # Update active H1 OBs (mitigated if M15 close cleanly breaks H1 OB distal or age > 48 H1 bars = 48h)
        kept_h1_obs: List[OrderBlock] = []
        for hob in active_h1_obs:
            if (ts - hob.available_at) > pd.Timedelta(hours=48):
                continue
            if hob.direction == +1 and closes[i] < hob.distal:
                hob.mitigated = True
                continue
            if hob.direction == -1 and closes[i] > hob.distal:
                hob.mitigated = True
                continue
            kept_h1_obs.append(hob)
        active_h1_obs = kept_h1_obs

        # Admit any new M15 OB created on this BOS bar `i`
        for new_ob in m15_obs_by_bar.get(i, []):
            active_m15_obs.append(new_ob)

        # 3. Collect all currently active liquidity pools at bar i
        pools_now: List[Tuple[str, int, float]] = []
        if np.isfinite(pdl[i]):
            pools_now.append(("PDL", -1, float(pdl[i])))
        if np.isfinite(pdh[i]):
            pools_now.append(("PDH", +1, float(pdh[i])))
        if np.isfinite(asia_l[i]):
            pools_now.append(("ASIA_L", -1, float(asia_l[i])))
        if np.isfinite(asia_h[i]):
            pools_now.append(("ASIA_H", +1, float(asia_h[i])))
        for eqp in active_eq_pools:
            pools_now.append((eqp.kind, eqp.side, eqp.price))

        # 4. Detect new sweep piercings & check return close within <= sweep_return_bars
        pierce_thresh = 0.10 * atr_i
        for p_kind, p_side, p_price in pools_now:
            if p_side == -1 and lows[i] <= p_price - pierce_thresh:
                # Sell-side sweep candidate (potential LONG)
                if not any(
                    sw["side"] == -1 and abs(sw["pool_price"] - p_price) <= 0.15 * atr_i and (i - sw["start_bar"]) <= cfg.sweep_return_bars
                    for sw in pending_sweeps
                ):
                    pending_sweeps.append(
                        {
                            "side": -1,
                            "direction": +1,
                            "pool_kind": p_kind,
                            "pool_price": p_price,
                            "start_bar": i,
                            "extreme_price": float(lows[i]),
                            "extreme_bar": i,
                        }
                    )
            elif p_side == +1 and highs[i] >= p_price + pierce_thresh:
                # Buy-side sweep candidate (potential SHORT)
                if not any(
                    sw["side"] == +1 and abs(sw["pool_price"] - p_price) <= 0.15 * atr_i and (i - sw["start_bar"]) <= cfg.sweep_return_bars
                    for sw in pending_sweeps
                ):
                    pending_sweeps.append(
                        {
                            "side": +1,
                            "direction": -1,
                            "pool_kind": p_kind,
                            "pool_price": p_price,
                            "start_bar": i,
                            "extreme_price": float(highs[i]),
                            "extreme_bar": i,
                        }
                    )

        next_pending_sweeps: List[dict] = []
        for sw in pending_sweeps:
            if sw["direction"] == +1:
                if lows[i] < sw["extreme_price"]:
                    sw["extreme_price"] = float(lows[i])
                    sw["extreme_bar"] = i
                if closes[i] > sw["pool_price"]:
                    # Sweep confirmed!
                    sw["confirm_bar"] = i
                    sw["confirm_time"] = ts
                    confirmed_sweeps.append(sw)
                    funnel["sweeps_confirmed"] += 1
                    continue
            else:
                if highs[i] > sw["extreme_price"]:
                    sw["extreme_price"] = float(highs[i])
                    sw["extreme_bar"] = i
                if closes[i] < sw["pool_price"]:
                    sw["confirm_bar"] = i
                    sw["confirm_time"] = ts
                    confirmed_sweeps.append(sw)
                    funnel["sweeps_confirmed"] += 1
                    continue

            if (i - sw["start_bar"]) < cfg.sweep_return_bars:
                next_pending_sweeps.append(sw)
        pending_sweeps = next_pending_sweeps

        # Prune stale confirmed sweeps older than bos_max_bars
        confirmed_sweeps = [sw for sw in confirmed_sweeps if (i - sw["confirm_bar"]) <= cfg.bos_max_bars]

        # 5. Match Origin Leg / BOS at bar `i` with recent confirmed sweep
        ol = struct.origin_legs.get(i)
        if ol is not None:
            matching_sweeps = [
                sw
                for sw in confirmed_sweeps
                if sw["direction"] == ol.direction and 0 <= (i - sw["confirm_bar"]) <= cfg.bos_max_bars
            ]
            if matching_sweeps:
                # Pick most recent matching sweep (deepest sweep if multiple on same bar)
                sw = sorted(
                    matching_sweeps,
                    key=lambda s: (s["confirm_bar"], -s["extreme_price"] if ol.direction == +1 else s["extreme_price"]),
                )[-1]
                funnel["bos_matched"] += 1
                p_ext = float(highs[i]) if ol.direction == +1 else float(lows[i])
                tracking_impulses.append(
                    {
                        "direction": ol.direction,
                        "bos_bar": i,
                        "bos_time": ts,
                        "sweep_bar": sw["extreme_bar"],
                        "sweep_time": times[sw["extreme_bar"]],
                        "pool_kind": sw["pool_kind"],
                        "pool_price": sw["pool_price"],
                        "p_sweep": sw["extreme_price"],
                        "p_extreme": p_ext,
                        "bos_ob_id": ol.ob.ob_id if ol.ob is not None else -1,
                    }
                )
                # Consume used sweep so we don't re-fire duplicates on same sweep
                confirmed_sweeps = [s for s in confirmed_sweeps if s is not sw]

        # 6. Evaluate tracked impulses causally:
        # On BOS bar `i` (and up to 4 bars afterward if not yet armed and impulse extends
        # without invalidating P_sweep), update P_extreme causally and test all entry gates.
        still_tracking: List[dict] = []
        for imp in tracking_impulses:
            d = imp["direction"]
            bars_since_bos = i - imp["bos_bar"]

            if bars_since_bos > 0:
                # Abort if price broke P_sweep before arming
                if (d == +1 and lows[i] <= imp["p_sweep"]) or (d == -1 and highs[i] >= imp["p_sweep"]):
                    continue
                if d == +1 and highs[i] > imp["p_extreme"]:
                    imp["p_extreme"] = float(highs[i])
                elif d == -1 and lows[i] < imp["p_extreme"]:
                    imp["p_extreme"] = float(lows[i])

            def _maybe_keep_tracking() -> None:
                if bars_since_bos < 4:
                    still_tracking.append(imp)

            p_sweep = imp["p_sweep"]
            p_ext = imp["p_extreme"]
            if (d == +1 and p_ext <= p_sweep) or (d == -1 and p_ext >= p_sweep):
                _maybe_keep_tracking()
                continue

            # Gate A: H1 Context & Megaphone Lock
            st = int(h1_states[i])
            if st == STATE_MEGAPHONE:
                continue
            context_ok = False
            if d == +1:
                if st == STATE_BULL:
                    context_ok = True
                elif st == STATE_RANGE and np.isfinite(h1_rh[i]) and np.isfinite(h1_rl[i]) and h1_rh[i] > h1_rl[i]:
                    pos_in_range = (closes[i] - h1_rl[i]) / (h1_rh[i] - h1_rl[i])
                    context_ok = pos_in_range <= 0.25
            else:
                if st == STATE_BEAR:
                    context_ok = True
                elif st == STATE_RANGE and np.isfinite(h1_rh[i]) and np.isfinite(h1_rl[i]) and h1_rh[i] > h1_rl[i]:
                    pos_in_range = (closes[i] - h1_rl[i]) / (h1_rh[i] - h1_rl[i])
                    context_ok = pos_in_range >= 0.75
            if not context_ok:
                _maybe_keep_tracking()
                continue
            if not imp.get("counted_ctx"):
                funnel["context_passed"] += 1
                imp["counted_ctx"] = True

            # Gate B: Fib [0.50, 0.70] + Eligible M15 OB Confluence
            f50 = fib_price(d, p_sweep, p_ext, 0.50)
            f618 = fib_price(d, p_sweep, p_ext, 0.618)
            f70 = fib_price(d, p_sweep, p_ext, 0.70)
            f88 = fib_price(d, p_sweep, p_ext, 0.88)

            # Eligible M15 OBs: same direction, unmitigated, prior_touches == 0, age <= ob_max_age, overlaps [0.50, 0.70]
            cand_obs = [
                ob
                for ob in active_m15_obs
                if ob.direction == d
                and not ob.mitigated
                and ob.prior_touches == 0
                and (i - ob.created_bar) <= cfg.ob_max_age
                and _intervals_overlap(ob.proximal, ob.distal, f50, f70)
            ]
            if not cand_obs:
                _maybe_keep_tracking()
                continue
            chosen_ob = next((o for o in cand_obs if o.ob_id == imp["bos_ob_id"]), cand_obs[-1])
            if not imp.get("counted_ob"):
                funnel["ob_fib_passed"] += 1
                imp["counted_ob"] = True

            # Entry prices (Bullet 1 always proximal/first-to-fill, Bullet 2 deeper)
            if cfg.entry_mode == "split_2_bullet":
                if d == +1:
                    raw_l1 = min(chosen_ob.proximal, f50)
                    raw_l2 = f618
                    limit1 = max(raw_l1, raw_l2)
                    limit2: Optional[float] = min(raw_l1, raw_l2)
                else:
                    raw_l1 = max(chosen_ob.proximal, f50)
                    raw_l2 = f618
                    limit1 = min(raw_l1, raw_l2)
                    limit2 = max(raw_l1, raw_l2)
                if limit2 is not None and abs(limit1 - limit2) < 0.05 * atr_i:
                    limit2 = None
            elif cfg.entry_mode == "single_618":
                limit1 = f618
                limit2 = None
            else:
                raise ValueError(f"Unknown entry_mode: {cfg.entry_mode}")

            # Stop Loss calculation
            sl_used_fallback = False
            if cfg.sl_mode == "sl_088":
                if d == +1:
                    sl_base = min(f88, chosen_ob.distal) - 0.25 * atr_i
                    # Auto-fallback to sl_sweep if an eligible outer M15 OB sits between 0.88 and P_sweep
                    has_outer_ob = any(
                        o.ob_id != chosen_ob.ob_id
                        and o.direction == +1
                        and not o.mitigated
                        and o.prior_touches == 0
                        and (i - o.created_bar) <= cfg.ob_max_age
                        and _intervals_overlap(o.proximal, o.distal, p_sweep, f88)
                        for o in active_m15_obs
                    )
                    if has_outer_ob:
                        sl_price = p_sweep - 0.30 * atr_i
                        sl_used_fallback = True
                    else:
                        sl_price = sl_base
                else:
                    sl_base = max(f88, chosen_ob.distal) + 0.25 * atr_i
                    has_outer_ob = any(
                        o.ob_id != chosen_ob.ob_id
                        and o.direction == -1
                        and not o.mitigated
                        and o.prior_touches == 0
                        and (i - o.created_bar) <= cfg.ob_max_age
                        and _intervals_overlap(o.proximal, o.distal, f88, p_sweep)
                        for o in active_m15_obs
                    )
                    if has_outer_ob:
                        sl_price = p_sweep + 0.30 * atr_i
                        sl_used_fallback = True
                    else:
                        sl_price = sl_base
            elif cfg.sl_mode == "sl_sweep":
                sl_price = (p_sweep - 0.30 * atr_i) if d == +1 else (p_sweep + 0.30 * atr_i)
            else:
                raise ValueError(f"Unknown sl_mode: {cfg.sl_mode}")

            # Sanity check entry vs SL vs TP1 ordering
            if d == +1 and not (sl_price < limit1 < p_ext):
                continue
            if d == -1 and not (p_ext < limit1 < sl_price):
                continue
            if limit2 is not None:
                if d == +1 and not (sl_price < limit2 < p_ext):
                    limit2 = None
                elif d == -1 and not (p_ext < limit2 < sl_price):
                    limit2 = None

            # Gate C: No-Mountain Filter — hard-veto if eligible opposing H1 OB lies between P_entry and P_extreme
            veto_mountain = False
            for hob in active_h1_obs:
                if hob.direction == -d and not hob.mitigated:
                    # Does opposing H1 OB lie between entry and TP1 (p_ext)?
                    lo_path, hi_path = (limit1, p_ext) if d == +1 else (p_ext, limit1)
                    if _intervals_overlap(hob.proximal, hob.distal, lo_path, hi_path):
                        veto_mountain = True
                        break
            if veto_mountain:
                continue
            if not imp.get("counted_nm"):
                funnel["no_mountain_passed"] += 1
                imp["counted_nm"] = True

            # Gate D: Net R:R to TP1 (P_extreme) after exact round-trip spread+commission >= min_net_rr
            bar_sp = float(spreads[i]) if np.isfinite(spreads[i]) else None
            cost_px = get_round_trip_cost_in_price(
                struct.symbol,
                bar_sp,
                use_bid_ask=cfg.use_bid_ask_spread,
                spread_multiplier=cfg.spread_multiplier,
            )

            def _net_rr_for(entry_px: float) -> float:
                r_risk = abs(entry_px - sl_price)
                r_rew = abs(p_ext - entry_px)
                denom = r_risk + cost_px
                return ((r_rew - cost_px) / denom) if denom > 0 else 0.0

            if cfg.entry_mode == "split_2_bullet" and limit2 is not None:
                # Expected blended Net R:R across 50/50 split bullets
                net_rr = 0.5 * _net_rr_for(limit1) + 0.5 * _net_rr_for(limit2)
            else:
                net_rr = _net_rr_for(limit1)
            if net_rr < cfg.min_net_rr:
                _maybe_keep_tracking()
                continue
            if not imp.get("counted_rr"):
                funnel["net_rr_passed"] += 1
                imp["counted_rr"] = True

            # Gate E: Session Gate (HKT 14:00-17:00 London, 19:00-23:00 NY) & News Blackout
            if not in_session_gate_hkt(ts):
                _maybe_keep_tracking()
                continue
            if cfg.use_news_filter and is_in_news_blackout(ts, news_times):
                continue
            funnel["session_passed"] += 1

            # Gate F: Modular Feature Flags
            if cfg.flag_weekly_open:
                wo = weekly_open[i]
                if not np.isfinite(wo):
                    continue
                if d == +1 and not (closes[i] < wo):
                    continue
                if d == -1 and not (closes[i] > wo):
                    continue

            if cfg.flag_dxy_smt:
                if d == +1 and not h1_smt_bull[i]:
                    continue
                if d == -1 and not h1_smt_bear[i]:
                    continue

            if cfg.flag_vp_poc:
                if not poc_valid[i]:
                    continue
                if not _intervals_overlap(chosen_ob.proximal, chosen_ob.distal, poc_lo[i], poc_hi[i]):
                    continue

            risk_mult = 1.0
            if cfg.flag_tue_wed_boost:
                # Trading day weekday (shifted -6h so HKT early morning belongs to previous trading day)
                tday_wd = (ts - pd.Timedelta(hours=6)).weekday()
                if tday_wd in (1, 2):  # Tuesday or Wednesday
                    risk_mult = 1.25

            funnel["flags_passed"] += 1

            # Arm setup at bar `i` (only executable from bar `i + 1` onward!)
            tp1 = p_ext
            tp2 = fib_price(d, p_sweep, p_ext, -0.272)
            tp_runner = fib_price(d, p_sweep, p_ext, -1.0)

            armed_by_bar[i] = ArmedSetup(
                setup_id=setup_seq,
                symbol=struct.symbol,
                direction=d,
                armed_bar=i,
                armed_time=ts,
                sweep_bar=imp["sweep_bar"],
                sweep_time=imp["sweep_time"],
                bos_bar=imp["bos_bar"],
                bos_time=imp["bos_time"],
                pool_kind=imp["pool_kind"],
                pool_price=imp["pool_price"],
                p_sweep=p_sweep,
                p_extreme=p_ext,
                ob_id=chosen_ob.ob_id,
                ob_proximal=chosen_ob.proximal,
                ob_distal=chosen_ob.distal,
                ob_created_bar=chosen_ob.created_bar,
                limit1_price=limit1,
                limit2_price=limit2,
                sl_price=sl_price,
                sl_used_fallback=sl_used_fallback,
                tp1_price=tp1,
                tp2_price=tp2,
                tp_runner_price=tp_runner,
                cost_in_price=cost_px,
                net_rr_tp1=net_rr,
                h1_state=st,
                risk_multiplier=risk_mult,
                atr_at_arm=atr_i,
            )
            setup_seq += 1
            funnel["armed_setups"] += 1

        tracking_impulses = still_tracking

    return armed_by_bar, funnel
