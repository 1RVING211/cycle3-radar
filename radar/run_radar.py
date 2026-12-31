#!/usr/bin/env python3
"""
radar/run_radar.py — Route C: Cycle 3 Dual-Timeframe (H1 + M15) Pre-Trade Radar & Cockpit.

Usage:
  Single snapshot (Gold + Oil + SPX/DAX/HK33 + EUR/GBP/JPY + DXY SMT + ForexFactory News):
    .\\venv\\Scripts\\python.exe radar\\run_radar.py --once --open

  Continuous HKT session watch (09:00-16:30 HK33; 14:00-17:30 London; 19:00-23:30 NY):
    .\\venv\\Scripts\\python.exe radar\\run_radar.py --watch --open

  Test Telegram Bot connection:
    .\\venv\\Scripts\\python.exe radar\\run_radar.py --test-telegram
"""

from __future__ import annotations

import argparse
import sys
import time
import webbrowser
from pathlib import Path
from typing import List, Tuple

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from radar.analyzer import analyze_watchlist
from radar.chart_card import render_context_chart, render_signal_chart
from radar.config import (
    CRYPTO_SYMBOLS,
    DASHBOARD_HTML,
    HKT_TZ,
    SESSION_WINDOWS_HKT,
    TRADEABLE_SYMBOLS,
    WATCHLIST,
    ensure_radar_dirs,
    fmt_px,
    load_telegram_config,
)
from radar.dashboard import render_dashboard_html
from radar.feed import evaluate_news_guard, fetch_high_impact_news, sync_all_market_data
from radar.journal_cli import append_new_l2_signals, get_journal_summary
from radar.notifier import dispatch_alerts, send_telegram_message


def configure_utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def is_in_active_hkt_window(now_hkt: pd.Timestamp) -> bool:
    if now_hkt.weekday() >= 5:
        return False
    hr = now_hkt.hour
    for wins in SESSION_WINDOWS_HKT.values():
        for lo_h, hi_h in wins:
            if lo_h <= hr <= hi_h:
                return True
    return False


def run_one_cycle(
    symbols: List[str],
    tfs: Tuple[str, ...],
    offline: bool = False,
    watch_mode: bool = False,
    cloud_mode: bool = False,
    no_beep: bool = False,
    send_summary: bool = False,
) -> Path:
    t0 = time.perf_counter()
    now_hkt = pd.Timestamp.now(tz=HKT_TZ)
    print(f"\n==================== Cycle 3 Radar Scan @ {now_hkt.strftime('%Y-%m-%d %H:%M:%S HKT')} ====================")

    print(f"[1/5] Syncing Dukascopy BID+ASK ({','.join(tfs)}) for {len(symbols)} markets + DXY...")
    data_map, lag_map, dxy_h1 = sync_all_market_data(symbols, tfs=tfs, offline=offline)

    print("[2/5] Fetching ForexFactory High-Impact Red-Star Calendar...")
    events, news_src = fetch_high_impact_news(offline=offline)
    news_guard = evaluate_news_guard(events)
    print(f"      News Guard [{news_guard['level']}]: {news_guard['headline']} ({news_src})")

    print("[3/5] Running Dual-TF Regime + Engine S/M + DXY SMT + Single-Peak POC Analysis...")
    contexts, l2_sigs, l1_sigs = analyze_watchlist(data_map, lag_map, dxy_h1, tfs=tfs)
    ctx_by_sym = {c.symbol: c for c in contexts}

    print("[4/5] 繪製全品種 H1 市況結構圖 ＋ 標註 Setup 戰術圖 ＋ 寫入前向驗證日誌...")
    for c in contexts:
        c_png = render_context_chart(c, data_map[c.symbol].get("H1", pd.DataFrame()))
        if c_png is not None:
            c.context_chart_path = str(c_png)

    for s in l2_sigs + l1_sigs:
        tf_key = "H1" if s.timeframe in ("H1", "H4/H1") else "M15"
        df_tf = data_map[s.symbol].get(tf_key, pd.DataFrame())
        png = render_signal_chart(s, ctx_by_sym[s.symbol], df_tf)
        if png is not None:
            s.chart_path = str(png)

    new_logged = append_new_l2_signals(l2_sigs, ctx_by_sym, str(news_guard["level"]))
    j_sum = get_journal_summary()

    print("[5/5] Building HTML Cockpit & Dispatching Alerts...")
    html_path = render_dashboard_html(
        contexts=contexts,
        l2_signals=l2_sigs,
        l1_signals=l1_sigs,
        news_guard=news_guard,
        news_source=news_src,
        journal_summary=j_sum,
        watch_mode=watch_mode,
        cloud_mode=cloud_mode,
    )
    alert_stats = dispatch_alerts(l2_sigs, l1_sigs, ctx_by_sym, news_guard, beep=(not no_beep and not cloud_mode))

    if send_summary:
        tg = load_telegram_config()
        tok, cid = str(tg.get("bot_token", "")), str(tg.get("chat_id", ""))
        dash_url = str(tg.get("dashboard_url", "")).strip()
        if tok and cid and "PASTE_YOUR" not in tok:
            link_line = f'\n📱 <a href="{dash_url}">打開手機雷達戰情室</a>' if dash_url else ""
            msg = (
                f"📡 <b>Cycle 3 雲端雷達掃描完成</b>（{now_hkt.strftime('%m-%d %H:%M HKT')}）\n"
                f"🔴 可執行靚位：<b>{len(l2_sigs)}</b> 筆｜🟡 把脈預警：<b>{len(l1_sigs)}</b> 筆\n"
                f"{news_guard.get('headline', '')}{link_line}"
            )
            ok, desc = send_telegram_message(tok, cid, msg)
            print(f"[Telegram Summary] ok={ok} | {desc}")

    # Concise terminal summary table
    print("\n--- Top-Down Regime Matrix ---")
    print(f"{'Symbol':7s} | {'Last':>9s} | {'D1':>4s} | {'H4 Regime':16s} | {'DXY SMT':22s} | {'H1':16s} | {'M15':16s} | {'Lag(H1/M15)'}")
    for c in contexts:
        print(
            f"{c.symbol:7s} | {fmt_px(c.last_price, c.digits):>9s} | {c.d1_bias:+4d} | {c.h4_state_label:16s} | "
            f"{c.dxy_smt_note[:22]:22s} | {c.h1_status[:16]:16s} | {c.m15_status[:16]:16s} | "
            f"{c.lag_h1_min:.0f}m / {c.lag_m15_min:.0f}m"
        )

    print(
        f"\n[Scan Complete in {time.perf_counter()-t0:.1f}s] L2 Actionable={len(l2_sigs)} (new journaled={new_logged}) | "
        f"L1 Watching={len(l1_sigs)} | Telegram sent={alert_stats['tg_sent']} | Dashboard: {html_path}"
    )
    return html_path


def main() -> None:
    configure_utf8()
    ensure_radar_dirs()

    parser = argparse.ArgumentParser(description="Cycle 3 Route C Dual-TF Discretionary Radar & Cockpit.")
    parser.add_argument("--once", action="store_true", help="Run a single scan snapshot and exit (default if --watch not set).")
    parser.add_argument("--watch", action="store_true", help="Continuous HKT session watch (scans every 15 min during active sessions).")
    parser.add_argument("--interval-min", type=int, default=15, help="Scan interval in minutes for --watch mode (default 15).")
    parser.add_argument("--ignore-session-gate", action="store_true", help="In --watch mode, scan even outside HKT active hours.")
    parser.add_argument("--tf", type=str, default="H1,M15", help="Comma-separated timeframes to scan (default: H1,M15).")
    parser.add_argument("--symbols", type=str, default=",".join(TRADEABLE_SYMBOLS), help="Comma-separated symbols.")
    parser.add_argument("--crypto-only", action="store_true", help="Scan 24/7 crypto symbols only (BTCUSD,ETHUSD), ideal for weekends.")
    parser.add_argument("--open", action="store_true", help="Open radar_dashboard.html in default browser after first scan.")
    parser.add_argument("--offline", action="store_true", help="Use local cached data only without network calls.")
    parser.add_argument("--cloud", action="store_true", help="Cloud auto-run mode (GitHub Actions + GitHub Pages mobile dashboard).")
    parser.add_argument("--send-summary", action="store_true", help="Also push a scan summary message to Telegram even if no new signal.")
    parser.add_argument("--no-beep", action="store_true", help="Disable Windows beep sound on new alerts.")
    parser.add_argument("--test-telegram", action="store_true", help="Send a test ping to your configured Telegram Bot and exit.")
    args = parser.parse_args()

    if args.test_telegram:
        tg = load_telegram_config()
        tok, cid = str(tg.get("bot_token", "")), str(tg.get("chat_id", ""))
        if not tok or not cid or "PASTE_YOUR" in tok:
            print("[Telegram] Not configured yet. Copy radar/telegram_config.example.json -> radar/telegram_config.json and fill bot_token & chat_id (or set RADAR_TG_TOKEN & RADAR_TG_CHAT_ID).")
            return
        dash_url = str(tg.get("dashboard_url", "")).strip()
        link_line = f'\n📱 <a href="{dash_url}">打開手機雷達戰情室</a>' if dash_url else ""
        ok, desc = send_telegram_message(tok, cid, f"✅ <b>Cycle 3 雷達</b> Telegram 連線測試成功！{link_line}")
        print(f"[Telegram Test] ok={ok} | response={desc}")
        return

    if args.crypto_only:
        symbols = list(CRYPTO_SYMBOLS)
    else:
        symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip().upper() in WATCHLIST]
    tfs = tuple(t.strip().upper() for t in args.tf.split(",") if t.strip().upper() in ("H1", "M15")) or ("H1", "M15")

    if not args.watch:
        html_path = run_one_cycle(
            symbols,
            tfs,
            offline=args.offline,
            watch_mode=False,
            cloud_mode=args.cloud,
            no_beep=args.no_beep,
            send_summary=args.send_summary,
        )
        if args.open:
            webbrowser.open(html_path.resolve().as_uri())
        return

    print(f"[Watch Mode Started] Interval={args.interval_min}m | TFs={','.join(tfs)} | Symbols={','.join(symbols)} | Ctrl+C to stop.")
    opened = False
    try:
        while True:
            now_hkt = pd.Timestamp.now(tz=HKT_TZ)
            if args.ignore_session_gate or is_in_active_hkt_window(now_hkt):
                html_path = run_one_cycle(symbols, tfs, offline=args.offline, watch_mode=True, no_beep=args.no_beep)
                if args.open and not opened:
                    webbrowser.open(html_path.resolve().as_uri())
                    opened = True
            else:
                print(f"[{now_hkt.strftime('%H:%M HKT')}] Outside active HKT windows (HK 09-16 / LDN 14-17 / NY 19-23). Sleeping...")
            time.sleep(max(60, args.interval_min * 60))
    except KeyboardInterrupt:
        print("\n[Watch Mode Stopped by User]")


if __name__ == "__main__":
    main()
