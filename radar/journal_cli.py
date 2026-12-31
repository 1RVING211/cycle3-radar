#!/usr/bin/env python3
"""
radar/journal_cli.py — Pre-Registered Forward Journal (TAKE vs SKIP Empirical Audit).
Auto-records every Level 2 radar setup into ./radar/output/forward_journal.csv so you can
prove quantitatively whether your human W1/D1 & momentum vetting creates real positive Alpha!

Usage:
  python radar/journal_cli.py list
  python radar/journal_cli.py log <signal_uid> TAKE "W1 support + fast bounce" [realized_r]
  python radar/journal_cli.py log <signal_uid> SKIP "D1 resistance mountain / fake range"
  python radar/journal_cli.py audit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from radar.analyzer import RadarSignal, SymbolContext
from radar.config import FORWARD_JOURNAL_CSV, HKT_TZ, ensure_radar_dirs

JOURNAL_COLS = [
    "signal_uid", "logged_at_hkt", "bar_time_hkt", "symbol", "timeframe", "engine",
    "direction", "tier", "score", "d1_bias", "h4_state", "dxy_smt",
    "entry1_price", "entry2_price", "sl_price", "tp1_price", "tp2_price", "tp3_price",
    "cost_in_r", "news_level",
    "human_decision", "human_reason", "realized_r",
]


def load_journal_df() -> pd.DataFrame:
    ensure_radar_dirs()
    if not FORWARD_JOURNAL_CSV.exists():
        return pd.DataFrame(columns=JOURNAL_COLS)
    df = pd.read_csv(FORWARD_JOURNAL_CSV, dtype={"signal_uid": str, "human_decision": str, "human_reason": str})
    for col in JOURNAL_COLS:
        if col not in df.columns:
            df[col] = np.nan
    return df[JOURNAL_COLS]


def append_new_l2_signals(
    l2_signals: List[RadarSignal],
    ctx_by_sym: Dict[str, SymbolContext],
    news_level: str,
) -> int:
    df = load_journal_df()
    existing_uids = set(df["signal_uid"].dropna().astype(str))
    new_rows = []
    now_str = pd.Timestamp.now(tz=HKT_TZ).strftime("%Y-%m-%d %H:%M:%S")
    for s in l2_signals:
        if s.signal_uid in existing_uids:
            continue
        c = ctx_by_sym[s.symbol]
        new_rows.append(
            {
                "signal_uid": s.signal_uid,
                "logged_at_hkt": now_str,
                "bar_time_hkt": s.bar_time.strftime("%Y-%m-%d %H:%M"),
                "symbol": s.symbol,
                "timeframe": s.timeframe,
                "engine": s.engine,
                "direction": "LONG" if s.direction == +1 else "SHORT",
                "tier": s.tier,
                "score": s.score,
                "d1_bias": c.d1_bias,
                "h4_state": c.h4_state_label,
                "dxy_smt": c.dxy_smt_note,
                "entry1_price": s.entry1_price,
                "entry2_price": s.entry2_price if s.entry2_price is not None else np.nan,
                "sl_price": s.sl_price,
                "tp1_price": s.tp1_price,
                "tp2_price": s.tp2_price,
                "tp3_price": s.tp3_price,
                "cost_in_r": round(s.cost_in_r, 4),
                "news_level": news_level,
                "human_decision": "PENDING",
                "human_reason": "",
                "realized_r": np.nan,
            }
        )
    if new_rows:
        out = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        out.to_csv(FORWARD_JOURNAL_CSV, index=False)
    elif not FORWARD_JOURNAL_CSV.exists():
        df.to_csv(FORWARD_JOURNAL_CSV, index=False)
    return len(new_rows)


def get_journal_summary() -> Dict[str, int]:
    df = load_journal_df()
    if df.empty:
        return {"total": 0, "take": 0, "skip": 0, "pending": 0}
    dec = df["human_decision"].fillna("PENDING").str.upper()
    return {
        "total": int(len(df)),
        "take": int((dec == "TAKE").sum()),
        "skip": int((dec == "SKIP").sum()),
        "pending": int((dec == "PENDING").sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cycle 3 Forward Journal CLI (TAKE vs SKIP Empirical Audit).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List recent logged radar signals.")
    p_list.add_argument("--all", action="store_true", help="Show all entries (default shows PENDING & latest 20).")

    p_log = sub.add_parser("log", help="Record your pre-trade decision (TAKE or SKIP) and optional realized R.")
    p_log.add_argument("uid", type=str, help="signal_uid (exact or unique prefix)")
    p_log.add_argument("decision", choices=["TAKE", "SKIP", "take", "skip"])
    p_log.add_argument("reason", type=str, help="Brief objective reason (e.g. 'W1 support + fast bounce')")
    p_log.add_argument("realized_r", nargs="?", type=float, default=None, help="Optional realized net R once trade closes")

    sub.add_parser("audit", help="Compare TAKE vs SKIP performance once outcomes are recorded.")
    args = parser.parse_args()

    df = load_journal_df()
    if args.cmd == "list":
        if df.empty:
            print("Forward journal is empty. Run `python radar/run_radar.py --once` first.")
            return
        view = df if args.all else df.tail(20)
        cols = ["signal_uid", "bar_time_hkt", "symbol", "timeframe", "engine", "direction", "tier", "score", "cost_in_r", "human_decision", "realized_r"]
        print(view[cols].to_string(index=False))
    elif args.cmd == "log":
        matches = df.index[df["signal_uid"].astype(str).str.startswith(args.uid)].tolist()
        if not matches:
            print(f"[Error] No signal_uid matching '{args.uid}'")
            return
        if len(matches) > 1:
            print(f"[Error] Ambiguous prefix '{args.uid}', matched {len(matches)} rows.")
            return
        idx = matches[0]
        df.loc[idx, "human_decision"] = args.decision.upper()
        df.loc[idx, "human_reason"] = args.reason
        if args.realized_r is not None:
            df.loc[idx, "realized_r"] = float(args.realized_r)
        df.to_csv(FORWARD_JOURNAL_CSV, index=False)
        print(f"[Updated] {df.loc[idx, 'signal_uid']} -> {args.decision.upper()} | reason='{args.reason}' | realized_r={args.realized_r}")
    elif args.cmd == "audit":
        if df.empty:
            print("Forward journal is empty.")
            return
        print("=== Forward Journal Audit (TAKE vs SKIP) ===")
        for grp in ("TAKE", "SKIP", "PENDING"):
            sub_df = df[df["human_decision"].fillna("PENDING").str.upper() == grp]
            r_valid = sub_df["realized_r"].dropna()
            if len(r_valid) > 0:
                wr = float((r_valid > 0).mean() * 100.0)
                exp = float(r_valid.mean())
                tot = float(r_valid.sum())
                print(f"  {grp:7s}: total={len(sub_df):3d} | closed_with_R={len(r_valid):3d} | WR={wr:5.1f}% | Avg R={exp:+.3f}R | Sum R={tot:+.2f}R")
            else:
                print(f"  {grp:7s}: total={len(sub_df):3d} | closed_with_R=  0")


if __name__ == "__main__":
    main()
