#!/usr/bin/env python3
"""
radar/notifier.py — Deduplicated Windows Sound Alert + Telegram Bot API Push (Text + Chart Photo).
Uses only Python standard library (urllib.request / winsound) — zero external dependencies.
"""

from __future__ import annotations

import json
import mimetypes
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from radar.analyzer import RadarSignal, SymbolContext
from radar.config import (
    NOTIFIED_STATE_JSON,
    TIER_LABEL_ZH,
    ensure_radar_dirs,
    fmt_px,
    load_telegram_config,
)


def _load_notified_uids() -> Set[str]:
    if not NOTIFIED_STATE_JSON.exists():
        return set()
    try:
        data = json.loads(NOTIFIED_STATE_JSON.read_text(encoding="utf-8"))
        return set(data[-500:]) if isinstance(data, list) else set()
    except Exception:
        return set()


def _save_notified_uids(uids: Set[str]) -> None:
    ensure_radar_dirs()
    lst = sorted(uids)[-500:]
    NOTIFIED_STATE_JSON.write_text(json.dumps(lst, indent=2), encoding="utf-8")


def play_windows_beep(level: str = "L2") -> None:
    try:
        import winsound
        if level == "L2":
            winsound.Beep(1100, 180)
            winsound.Beep(1480, 240)
        else:
            winsound.Beep(880, 150)
    except Exception:
        pass


def send_telegram_message(bot_token: str, chat_id: str, text: str) -> Tuple[bool, str]:
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload = urllib.parse.urlencode({"chat_id": chat_id, "text": text, "parse_mode": "HTML"}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return bool(body.get("ok")), str(body.get("description", "OK"))
    except Exception as e:
        return False, str(e)


def send_telegram_photo(bot_token: str, chat_id: str, photo_path: Path, caption: str) -> Tuple[bool, str]:
    url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
    boundary = f"----Cycle3Radar{uuid.uuid4().hex}"
    ctype = mimetypes.guess_type(str(photo_path))[0] or "image/png"
    img_bytes = photo_path.read_bytes()

    parts = []
    for field_name, val in (("chat_id", chat_id), ("caption", caption[:1000]), ("parse_mode", "HTML")):
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{field_name}\"\r\n\r\n{val}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; filename=\"{photo_path.name}\"\r\n"
        f"Content-Type: {ctype}\r\n\r\n".encode("utf-8")
        + img_bytes
        + f"\r\n--{boundary}--\r\n".encode("utf-8")
    )
    body_bytes = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body_bytes,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            res = json.loads(resp.read().decode("utf-8"))
            return bool(res.get("ok")), str(res.get("description", "OK"))
    except Exception as e:
        return False, str(e)


def format_telegram_caption(
    sig: RadarSignal,
    ctx: SymbolContext,
    news_guard: Dict[str, object],
    dashboard_url: str = "",
) -> str:
    dig = ctx.digits
    d_str = "🟢 買升" if sig.direction == +1 else "🔴 買跌"
    c_zh = {"GREEN": "健康", "YELLOW": "偏高", "RED": "過高紅燈"}.get(sig.cost_status, "")
    tier_zh = TIER_LABEL_ZH.get(sig.tier, sig.tier)
    link_line = f'\n\n📱 <a href="{dashboard_url}">打開手機雷達戰情室</a>' if dashboard_url else ""
    peer_line = f"\n{sig.cluster_peer_note}" if sig.cluster_peer_note else ""
    crown = "👑 " if (sig.cluster_rank == 1 and sig.cluster_peer_note) else ""
    if sig.alert_level == "LEVEL_2_ACTIONABLE":
        en_line = (
            f"第一槍掛盤（40% 禁區邊皮）：<code>{fmt_px(sig.entry1_price, dig)}</code>\n"
            f"第二槍掛盤（60% 黃金比率 0.618）：<code>{fmt_px(sig.entry2_price, dig)}</code>"
            if sig.entry2_price is not None
            else f"突破切入位：<code>{fmt_px(sig.entry1_price, dig)}</code>"
        )
        news_tag = f"\n⚠️ <b>{news_guard.get('headline')}</b>" if news_guard.get("level") != "CLEAR" else ""
        return (
            f"🚨 {crown}<b>[Cycle 3 可執行靚位] {ctx.display_name} [{sig.timeframe}] {d_str}</b>\n"
            f"戰術：<b>{sig.engine_zh}</b>｜評級 <b>{tier_zh}</b>（{sig.score:.1f}/12 分）\n"
            f"大包細：D1={ctx.d1_bias:+d}｜H4={ctx.h4_state_label}｜背馳={ctx.dxy_smt_note}\n"
            f"{en_line}\n"
            f"止蝕位：<code>{fmt_px(sig.sl_price, dig)}</code>｜點差成本：<code>{sig.cost_in_r:.3f}R</code>（{c_zh}）\n"
            f"第一／二／三關：<code>{fmt_px(sig.tp1_price, dig)}</code> / <code>{fmt_px(sig.tp2_price, dig)}</code> / <code>{fmt_px(sig.tp3_price, dig)}</code>\n"
            f"建議注碼：{sig.risk_suggestion}{peer_line}{news_tag}{link_line}"
        )
    return (
        f"👀 {crown}<b>[Cycle 3 把脈起手預警] {ctx.display_name} [{sig.timeframe}] {d_str}</b>\n"
        f"{sig.engine_zh}｜{sig.ref_label_zh} @ <code>{fmt_px(sig.ref_level, dig)}</code>\n"
        f"{sig.summary}{peer_line}{link_line}"
    )


def dispatch_alerts(
    l2_signals: List[RadarSignal],
    l1_signals: List[RadarSignal],
    ctx_by_sym: Dict[str, SymbolContext],
    news_guard: Dict[str, object],
    beep: bool = True,
) -> Dict[str, int]:
    """Send deduplicated alerts (Windows beep + Telegram if enabled)."""
    tg_cfg = load_telegram_config()
    notified = _load_notified_uids()
    stats = {"new_l2": 0, "new_l1": 0, "tg_sent": 0, "tg_failed": 0}

    tg_on = bool(tg_cfg.get("enabled")) and bool(tg_cfg.get("bot_token")) and bool(tg_cfg.get("chat_id"))
    tok = str(tg_cfg.get("bot_token", ""))
    cid = str(tg_cfg.get("chat_id", ""))
    min_sc = float(tg_cfg.get("min_score_to_push", 6.5))
    send_photo = bool(tg_cfg.get("send_chart_photo", True))
    dash_url = str(tg_cfg.get("dashboard_url", "")).strip()

    for s in l2_signals:
        if s.signal_uid in notified:
            continue
        notified.add(s.signal_uid)
        stats["new_l2"] += 1
        # 同組只推播「👑 同組首選 (cluster_rank == 1)」，避免關聯品種同時洗版
        if s.cluster_rank > 1:
            continue
        if beep:
            play_windows_beep("L2")
        if tg_on and bool(tg_cfg.get("notify_level2_actionable", True)) and s.score >= min_sc:
            cap = format_telegram_caption(s, ctx_by_sym[s.symbol], news_guard, dashboard_url=dash_url)
            if send_photo and s.chart_path and Path(s.chart_path).exists():
                ok, _ = send_telegram_photo(tok, cid, Path(s.chart_path), cap)
            else:
                ok, _ = send_telegram_message(tok, cid, cap)
            stats["tg_sent" if ok else "tg_failed"] += 1

    for s in l1_signals:
        if s.signal_uid in notified:
            continue
        notified.add(s.signal_uid)
        stats["new_l1"] += 1
        if s.cluster_rank > 1:
            continue
        if tg_on and bool(tg_cfg.get("notify_level1_pre_alerts", False)):
            cap = format_telegram_caption(s, ctx_by_sym[s.symbol], news_guard, dashboard_url=dash_url)
            if send_photo and s.chart_path and Path(s.chart_path).exists():
                ok, _ = send_telegram_photo(tok, cid, Path(s.chart_path), cap)
            else:
                ok, _ = send_telegram_message(tok, cid, cap)
            stats["tg_sent" if ok else "tg_failed"] += 1

    _save_notified_uids(notified)
    return stats
