#!/usr/bin/env python3
"""
radar/dashboard.py — Cycle 3 盤口＋市況共鳴雷達戰情室（參考 aimenzone.com 視覺設計系統 ＋ 內置 Cycle 3 AI 教練）
特色：
  - 深黑／暖炭啡質感底色（#0a0a0a / #1a1311 / #241b18）＋ 招牌暖橙（#f59332）＋ 粉紅圓形序號（#e94b8a）
  - 動態 Hero 輪播語錄＋手繪墨圈動態徽章、編號式模組卡片（01–04）、捲動漸顯、橙色懸浮返頂掣
  - 每個 Setup 與每個市場均設有「💬 問 Cycle 3 教練」按鈕：自動帶入最新報價／大包細／POC／星期一價＋雷達圖表，
    支援手機直接上傳 TradingView 截圖把脈問答（BYOK 本機 localStorage 存 Gemini API Key，100% 私密）＋一鍵複製盤面資料
  - 所有圖表以 Base64 內嵌，100% 手機友善＋點圖全螢幕放大＋PWA 安裝支援
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from radar.analyzer import RadarSignal, SymbolContext
from radar.config import DASHBOARD_HTML, HKT_TZ, TIER_LABEL_ZH, ensure_radar_dirs, fmt_px

WEEKDAY_ZH = {"Mon": "週一", "Tue": "週二", "Wed": "週三", "Thu": "週四", "Fri": "週五", "Sat": "週六", "Sun": "週日"}

LOGO_SVG_SM = """<svg class="brand-svg" viewBox="0 0 64 48" width="38" height="28" aria-hidden="true">
  <path d="M8 10 L24 38 M24 10 L8 38 M40 10 L56 38 M56 10 L40 38" stroke="#ffffff" stroke-width="5.2" stroke-linecap="round"/>
  <path d="M18 10 L32 34 L46 10" fill="none" stroke="#ffffff" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>
  <polygon points="32,12 41,24 32,36 23,24" fill="#f59332"/>
</svg>"""

# 統一 Aimenzone 暖橙／純白線條風格輕量 SVG 圖示（取代雜亂系統 Emoji）
ICO_CHAT = '<svg class="ui-ico" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a8.5 8.5 0 0 1-12.3 7.6L3 21l1.4-5.2A8.5 8.5 0 1 1 21 12Z"/></svg>'
ICO_KEY = '<svg class="ui-ico" viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="#f59332" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="8" cy="15" r="4"/><path d="M10.9 12.1 20 3m-3 3 2 2m-4.5 0.5 2 2"/></svg>'
ICO_COPY = '<svg class="ui-ico" viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="12" height="12" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>'
ICO_TRASH = '<svg class="ui-ico" viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18M8 6V4h8v2m-9 0 1 14h8l1-14"/></svg>'
ICO_IMG = '<svg class="ui-ico" viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="#f59332" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2.5"/><circle cx="8.5" cy="9.5" r="1.6" fill="#f59332" stroke="none"/><path d="m21 16-5-5-5 5-2.5-2.5L3 19"/></svg>'
ICO_REFRESH = '<svg class="ui-ico" viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="#f59332" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-2.6-6.4L21 8"/><path d="M21 3v5h-5"/></svg>'
ICO_SEND = '<svg class="ui-ico" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14m-6-6 6 6-6 6"/></svg>'

HERO_EMBLEM_SVG = """<svg class="hero-svg" viewBox="0 0 240 240" width="210" height="210" aria-hidden="true">
  <rect class="emblem-square" x="42" y="42" width="156" height="156" rx="4" fill="none" stroke="rgba(255,255,255,0.28)" stroke-width="4.5" transform="rotate(-11 120 120)"/>
  <circle class="emblem-brush-outer" cx="120" cy="120" r="90" fill="none" stroke="#ffffff" stroke-width="9" stroke-linecap="round" stroke-dasharray="565" stroke-dashoffset="565" opacity="0.92"/>
  <circle class="emblem-brush-inner" cx="120" cy="120" r="82" fill="none" stroke="rgba(255,255,255,0.45)" stroke-width="3.5" stroke-linecap="round" stroke-dasharray="480 35" stroke-dashoffset="515"/>
  <circle cx="120" cy="120" r="66" fill="#14100e" stroke="rgba(245,147,50,0.22)" stroke-width="1.5"/>
  <g transform="translate(66,78) scale(1.7)">
    <path d="M8 10 L24 38 M24 10 L8 38 M40 10 L56 38 M56 10 L40 38" stroke="#ffffff" stroke-width="4.8" stroke-linecap="round"/>
    <path d="M18 10 L32 34 L46 10" fill="none" stroke="#ffffff" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round" opacity="0.92"/>
    <polygon class="emblem-diamond" points="32,11 41.5,24 32,37 22.5,24" fill="#f59332"/>
  </g>
</svg>"""


def _badge(text: str, cls: str) -> str:
    return f'<span class="badge {cls}">{html.escape(text)}</span>'


def _d1_text(b: int) -> str:
    if b > 0:
        return "上升 (+1)"
    if b < 0:
        return "下跌 (-1)"
    return "中性 (0)"


def _d1_badge(b: int) -> str:
    if b > 0:
        return _badge("上升 (+1)", "b-green")
    if b < 0:
        return _badge("下跌 (-1)", "b-red")
    return _badge("中性 (0)", "b-gray")


def _h4_badge(ctx: SymbolContext) -> str:
    if ctx.h4_zone_tag == "MEGA_LOCK":
        return _badge("擴散喇叭形（遠離唔做）", "b-danger")
    if ctx.h4_state > 0:
        return _badge("上升趨勢 (+1)", "b-green")
    if ctx.h4_state < 0:
        return _badge("下跌趨勢 (-1)", "b-red")
    pct_str = f"{ctx.h4_range_pos_pct:.0f}%" if np.isfinite(ctx.h4_range_pos_pct) else "—"
    if ctx.h4_zone_tag == "BOTTOM_25":
        return _badge(f"橫行底 {pct_str}（底諗揸）", "b-orange")
    if ctx.h4_zone_tag == "TOP_25":
        return _badge(f"橫行頂 {pct_str}（頂諗沽）", "b-pink")
    return _badge(f"橫行中間 {pct_str}（嚴禁出手）", "b-muted")


def _watch_hint(c: SymbolContext) -> str:
    """在市況總表清楚標明目前正在等待哪個週期、哪個方向的動能。"""
    if c.h4_zone_tag == "MEGA_LOCK":
        return "擴散喇叭形：嚴禁出手・等新原生段重構秩序"
    if c.h4_state > 0:
        if c.d1_bias < 0:
            return "D1跌 vs H4升（分歧）：等 H1/M15 明確洗倉破結構"
        return "順勢偏升：等 H1/M15 向下洗倉後出向上原生段，或窄幅旗形向上突破"
    if c.h4_state < 0:
        if c.d1_bias > 0:
            return "D1升 vs H4跌（分歧）：等 H1/M15 明確洗倉破結構"
        return "順勢偏跌：等 H1/M15 向上洗倉後出向下原生段，或窄幅旗形向下突破"
    if c.h4_zone_tag == "BOTTOM_25":
        return "H4 橫行底：等 H1/M15 向上買升動能（2B 洗倉／逆停動）"
    if c.h4_zone_tag == "TOP_25":
        return "H4 橫行頂：等 H1/M15 向下買跌動能（2B 洗倉／逆停動）"
    return "H4 橫行中間唔做：等價落入橫行頂／底 25% 邊界"


def _status_badge(st: str) -> str:
    if st.startswith("可執行") or st.startswith("執行"):
        return _badge(st, "b-danger")
    if st.startswith("預警"):
        return _badge(st, "b-orange")
    return _badge("觀望中", "b-muted")


def _embed_img_tag(img_path: Optional[str], alt_text: str, img_id: str = "") -> str:
    """將 PNG 直接轉為 Base64 Data URI 內嵌，確保任何瀏覽器／手機 App 100% 正常顯示。"""
    if not img_path:
        return '<div class="img-miss">（暫無圖表數據）</div>'
    p = Path(img_path)
    if not p.exists():
        return f'<div class="img-miss">（找不到圖檔：{html.escape(p.name)}）</div>'
    try:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        id_attr = f' id="{html.escape(img_id)}"' if img_id else ""
        return (
            f'<img{id_attr} class="chart-img" src="data:image/png;base64,{b64}" '
            f'alt="{html.escape(alt_text)}" title="點擊放大檢視圖表" onclick="openLightbox(this.src, this.alt)">'
        )
    except Exception as e:
        return f'<div class="img-miss">（圖表載入失敗：{html.escape(str(e))}）</div>'


def _safe_dom_id(raw: str) -> str:
    return "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in raw)


def _build_symbol_facts(c: SymbolContext, scan_time_hkt: str, news_headline: str) -> Dict[str, object]:
    blue_list = [
        f"{'對家平頂藍線錢' if mk == 'EQH_MONEY' else '對家平底藍線錢'} {fmt_px(mlvl, c.digits)}"
        for mk, mlvl in c.h1_eq_targets
    ]
    mtn_notes = []
    if c.mountain_long_warn:
        mtn_notes.append("前方撞山（D1 阻力區）")
    if c.mountain_short_warn:
        mtn_notes.append("前方撞山（D1 支持區）")

    h4_range_str = (
        f"底 {fmt_px(c.h4_range_lo, c.digits)} ～ 頂 {fmt_px(c.h4_range_hi, c.digits)}（現價處於 {c.h4_range_pos_pct:.0f}%）"
        if (np.isfinite(c.h4_range_lo) and np.isfinite(c.h4_range_hi) and np.isfinite(c.h4_range_pos_pct))
        else "無活躍橫行區"
    )
    poc_str = (
        f"{fmt_px(c.poc_price, c.digits)}（兜形單峰有效）"
        if (c.poc_valid_single_peak and np.isfinite(c.poc_price))
        else "平緩/多峰無效"
    )
    return {
        "kind": "MARKET",
        "title": f"{c.display_name}｜H1 市況把脈",
        "subtitle": f"現價 {fmt_px(c.last_price, c.digits)}｜D1 {_d1_text(c.d1_bias)}｜H4 {c.h4_state_label}",
        "chart_img_id": f"img_ctx_{c.symbol}",
        "summary_text": (
            f"【雷達掃描時間】{scan_time_hkt}\n"
            f"【品種】{c.display_name}（{c.asset_class}｜所屬單倉鎖分組：{c.cluster_zh}）\n"
            f"【最新報價】{fmt_px(c.last_price, c.digits)}（實時點差：{fmt_px(c.live_spread, c.digits)}）\n"
            f"【D1 市場狀態】{_d1_text(c.d1_bias)}｜D1 前頂：{fmt_px(c.d1_ph, c.digits)}｜D1 前底：{fmt_px(c.d1_pl, c.digits)}｜撞山警示：{'、'.join(mtn_notes) if mtn_notes else '空間暢通'}\n"
            f"【H4 市況】{c.h4_state_label}｜H4 橫行區間：{h4_range_str}\n"
            f"【星期一 06:00 開市價】{fmt_px(c.mon_open, c.digits)}（{c.mon_zone_label}｜是否週二三：{'是' if c.is_tue_wed else '否'}）\n"
            f"【前日頂／前日底】前日頂 {fmt_px(c.pdh, c.digits)} ／ 前日底 {fmt_px(c.pdl, c.digits)}\n"
            f"【前日兜形單峰 POC】{poc_str}\n"
            f"【DXY／孖公仔強弱背馳】{c.dxy_smt_note}\n"
            f"【前方對家藍線錢】{'；'.join(blue_list) if blue_list else '暫無明顯近距平頂底'}\n"
            f"【H1 雷達狀態】{c.h1_status}｜【M15 雷達狀態】{c.m15_status}\n"
            f"【紅星新聞窗】{news_headline}"
        ),
    }


def _build_signal_facts(s: RadarSignal, c: SymbolContext, scan_time_hkt: str, news_headline: str) -> Dict[str, object]:
    base = _build_symbol_facts(c, scan_time_hkt, news_headline)
    d_zh = "買升" if s.direction == +1 else "買跌"
    tier_zh = TIER_LABEL_ZH.get(s.tier, s.tier)
    is_l2 = s.alert_level == "LEVEL_2_ACTIONABLE"
    lvl_txt = f"可執行高共鳴靚位（{tier_zh}・{s.score:.1f}/12 分）" if is_l2 else "把脈起手預警（未落單）"

    sig_lines = [
        f"【訊號類型】{lvl_txt}",
        f"【戰術與方向】{s.engine_zh}｜週期 {s.timeframe}｜方向：{d_zh}",
        f"【觸發 K 線】{s.bar_time.strftime('%Y-%m-%d %H:%M HKT')}（{s.bars_ago} 根前）",
        f"【參考關鍵位】{s.ref_label_zh}：{fmt_px(s.ref_level, c.digits)}",
    ]
    if is_l2:
        if s.entry2_price is not None:
            sig_lines.append(f"【掛兩槍參考】第一槍(40%禁區邊皮) {fmt_px(s.entry1_price, c.digits)} ｜ 第二槍(60% 0.618) {fmt_px(s.entry2_price, c.digits)}")
        else:
            sig_lines.append(f"【突破切入位】{fmt_px(s.entry1_price, c.digits)}")
        sig_lines.append(
            f"【止蝕與逐關目標】止蝕 {fmt_px(s.sl_price, c.digits)} ｜ 第一關 {fmt_px(s.tp1_price, c.digits)} ({s.planned_rr_tp1:.2f}R) ｜ 第二關 {fmt_px(s.tp2_price, c.digits)} ｜ 第三關 {fmt_px(s.tp3_price, c.digits)}"
        )
        sig_lines.append(f"【點差成本與注碼】{s.cost_in_r:.3f}R（{s.cost_status}）｜建議：{s.risk_suggestion}")
        if s.score_breakdown:
            bkd_txt = "、".join(f"{k}+{v:.1f}" for k, v in s.score_breakdown.items())
            sig_lines.append(f"【共鳴評分明細】{bkd_txt}")
    else:
        if np.isfinite(s.sl_price):
            sig_lines.append(f"【洗倉防守極值】{fmt_px(s.sl_price, c.digits)}")
    if s.cluster_peer_note:
        sig_lines.append(f"【相關性同組排序】第 {s.cluster_rank} 名｜{s.cluster_peer_note}")
    sig_lines.append(f"【雷達摘要】{s.summary}")

    return {
        "kind": "L2" if is_l2 else "L1",
        "title": f"{c.display_name} [{s.timeframe}] {d_zh}",
        "subtitle": f"{s.engine_zh}｜關鍵位 {s.ref_label_zh} {fmt_px(s.ref_level, c.digits)}",
        "chart_img_id": f"img_sig_{_safe_dom_id(s.signal_uid)}",
        "summary_text": "\n".join(sig_lines) + "\n---\n" + str(base["summary_text"]),
    }


def render_dashboard_html(
    contexts: List[SymbolContext],
    l2_signals: List[RadarSignal],
    l1_signals: List[RadarSignal],
    news_guard: Dict[str, object],
    news_source: str,
    journal_summary: Dict[str, int],
    watch_mode: bool = False,
    cloud_mode: bool = False,
    out_path: Path = DASHBOARD_HTML,
) -> Path:
    ensure_radar_dirs()
    now_hkt = pd.Timestamp.now(tz=HKT_TZ).strftime("%Y-%m-%d %H:%M:%S HKT")
    ctx_by_sym = {c.symbol: c for c in contexts}

    n_lvl = str(news_guard.get("level", "CLEAR"))
    n_cls = "news-danger" if n_lvl == "DANGER" else ("news-caution" if n_lvl == "CAUTION" else "news-clear")
    n_head_raw = str(news_guard.get("headline", ""))
    n_head = html.escape(n_head_raw)

    coach_map: Dict[str, Dict[str, object]] = {}

    # 1. 全品種大包細（Top-Down）市況總表
    matrix_rows: List[str] = []
    for c in contexts:
        ctx_key = f"sym_{c.symbol}"
        coach_map[ctx_key] = _build_symbol_facts(c, now_hkt, n_head_raw)

        mtn_flags = []
        if c.mountain_long_warn:
            mtn_flags.append(_badge("前方撞山（D1 阻力區）", "b-orange"))
        if c.mountain_short_warn:
            mtn_flags.append(_badge("前方撞山（D1 支持區）", "b-orange"))
        mtn_html = " ".join(mtn_flags) if mtn_flags else '<span class="muted">空間暢通</span>'

        poc_html = f'{fmt_px(c.poc_price, c.digits)} {_badge("兜形單峰有效", "b-orange")}' if c.poc_valid_single_peak else '<span class="muted">平緩/多峰無效</span>'
        smt_html = _badge(c.dxy_smt_note, "b-pink") if c.dxy_smt_note != "—" else '<span class="muted">—</span>'
        lag_h1 = f"{c.lag_h1_min:.0f}分" if np.isfinite(c.lag_h1_min) else "—"
        lag_m15 = f"{c.lag_m15_min:.0f}分" if np.isfinite(c.lag_m15_min) else "—"

        btn_chart = f'<button class="mini-btn" id="btn_ctx_{c.symbol}" onclick="toggleCtx(\'ctx_{c.symbol}\', this)">展開結構圖</button>' if c.context_chart_path else "—"
        btn_ask = f'<button class="ask-btn ask-btn-sm" onclick="openCoach(\'{ctx_key}\')">{ICO_CHAT}<span>問教練</span></button>'
        btn_cpy = f'<button class="icon-btn icon-btn-xs" title="一鍵複製盤面問 Antigravity" onclick="quickCopyForAntigravity(\'{ctx_key}\')">{ICO_COPY}</button>'
        ctx_img = _embed_img_tag(c.context_chart_path, f"{c.display_name} H1 市況結構圖", img_id=f"img_ctx_{c.symbol}")

        matrix_rows.append(
            f"""
            <tr class="sym-row" data-grp="{html.escape(c.asset_group)}">
              <td><strong>{html.escape(c.display_name)}</strong><br><span class="sub">{html.escape(c.cluster_zh)}</span></td>
              <td class="mono"><strong>{fmt_px(c.last_price, c.digits)}</strong><br><span class="sub">實時點差: {fmt_px(c.live_spread, c.digits)}</span></td>
              <td>{_d1_badge(c.d1_bias)}<br>{mtn_html}</td>
              <td>{_h4_badge(c)}<br><span class="sub">{html.escape(_watch_hint(c))}</span></td>
              <td class="sub">{html.escape(c.mon_zone_label)}<br>星期一開市價: <span class="mono">{fmt_px(c.mon_open, c.digits)}</span></td>
              <td>{smt_html}</td>
              <td class="mono">{poc_html}</td>
              <td>{_status_badge(c.h1_status)}</td>
              <td>{_status_badge(c.m15_status)}</td>
              <td class="mono sub">H1: {lag_h1}<br>M15: {lag_m15}</td>
              <td class="act-cell">{btn_chart} {btn_ask} {btn_cpy}</td>
            </tr>
            <tr id="ctx_{c.symbol}" class="ctx-drawer" data-grp="{html.escape(c.asset_group)}" style="display:none;">
              <td colspan="11" style="padding:14px 16px; background:#140e0c;">{ctx_img}</td>
            </tr>
            """
        )

    # 2. 可執行高共鳴靚位卡片
    l2_cards: List[str] = []
    for s in l2_signals:
        c = ctx_by_sym[s.symbol]
        sig_key = f"sig_{_safe_dom_id(s.signal_uid)}"
        coach_map[sig_key] = _build_signal_facts(s, c, now_hkt, n_head_raw)

        d_cls = "b-green" if s.direction == +1 else "b-red"
        d_txt = "買升" if s.direction == +1 else "買跌"
        t_cls = "b-pink" if s.tier == "S" else ("b-orange" if s.tier == "A" else "b-gray")
        tier_zh = TIER_LABEL_ZH.get(s.tier, s.tier)
        c_cls = "b-green" if s.cost_status == "GREEN" else ("b-orange" if s.cost_status == "YELLOW" else "b-danger")
        c_zh = {"GREEN": "健康", "YELLOW": "偏高注意滑價", "RED": "過高建議放棄"}.get(s.cost_status, "")

        chart_img = _embed_img_tag(s.chart_path, f"{c.display_name} [{s.timeframe}] {s.engine_zh}", img_id=f"img_sig_{_safe_dom_id(s.signal_uid)}")
        bkd_items = "".join(
            f'<div class="bkd-pill"><span>{html.escape(k)}</span><strong>+{v:.1f}</strong></div>'
            for k, v in s.score_breakdown.items()
        )
        en2_row = f"<tr><td>第二槍掛盤（60% 黃金比率 0.618）</td><td class='mono'><strong>{fmt_px(s.entry2_price, c.digits)}</strong></td></tr>" if s.entry2_price is not None else ""
        bm_row = f"<tr><td>前方對家的錢（藍線目標）</td><td class='mono' style='color:#60a5fa;font-weight:700'>{fmt_px(s.blue_money_target, c.digits)}</td></tr>" if s.blue_money_target is not None else ""

        rank_badge = (
            _badge("👑 同組首選", "b-crown")
            if (s.cluster_rank == 1 and s.cluster_peer_note)
            else (_badge("📎 同組參考（勿疊倉）", "b-peer") if s.cluster_rank > 1 else _badge(c.cluster_zh, "b-muted"))
        )
        peer_ribbon = (
            f'<div class="peer-ribbon {"peer-best" if s.cluster_rank == 1 else "peer-sub"}">{html.escape(s.cluster_peer_note)}</div>'
            if s.cluster_peer_note
            else ""
        )
        card_peer_cls = " subcard-peer" if s.cluster_rank > 1 else ""

        l2_cards.append(
            f"""
            <div class="subcard subcard-l2{card_peer_cls} reveal" data-tf="{s.timeframe}" data-rank="{s.cluster_rank}">
              <div class="card-head">
                <div>
                  <span class="sym-title">{html.escape(c.display_name)}</span>
                  {rank_badge}
                  {_badge(f"週期 {s.timeframe}", "b-gray")}
                  {_badge(s.engine_zh, "b-orange")}
                  {_badge(d_txt, d_cls)}
                  {_badge(f"{tier_zh}・{s.score:.1f} / 12 分", t_cls)}
                  {_badge(f"點差成本 {s.cost_in_r:.3f}R ({c_zh})", c_cls)}
                </div>
                <div class="card-head-right">
                  <span class="sub mono">{s.bar_time.strftime('%m-%d %H:%M HKT')}（{s.bars_ago}根前）</span>
                  <button class="icon-btn" onclick="quickCopyForAntigravity('{sig_key}')" title="一鍵複製問 Antigravity">{ICO_COPY}<span>複製問你</span></button>
                  <button class="ask-btn" onclick="openCoach('{sig_key}')">{ICO_CHAT}<span>問 Cycle 3 教練</span></button>
                </div>
              </div>
              {peer_ribbon}
              <div class="orange-callout">{html.escape(s.summary)}</div>
              <div class="bkd-row">{bkd_items}</div>
              <div class="card-grid">
                <div class="chart-wrap">{chart_img}</div>
                <div class="plan-box">
                  <h4>實戰部署參考（僅供人工落單參考）</h4>
                  <table class="mini-tbl">
                    <tr><td>{'第一槍掛盤（40% 禁區邊皮／0.50）' if s.entry2_price is not None else '突破切入參考位'}</td><td class="mono"><strong>{fmt_px(s.entry1_price, c.digits)}</strong></td></tr>
                    {en2_row}
                    <tr><td>止蝕防守位（否定睇法位）</td><td class="mono red">{fmt_px(s.sl_price, c.digits)}</td></tr>
                    <tr><td>第一關（前頂底／先減倉推保本）</td><td class="mono green">{fmt_px(s.tp1_price, c.digits)}（{s.planned_rr_tp1:.2f}R）</td></tr>
                    <tr><td>第二關（延伸 -0.618 核心目標）</td><td class="mono green">{fmt_px(s.tp2_price, c.digits)}</td></tr>
                    <tr><td>第三關（延伸 -1.272 留尾大浪）</td><td class="mono green">{fmt_px(s.tp3_price, c.digits)}</td></tr>
                    {bm_row}
                    <tr><td>建議風險注碼</td><td>{html.escape(s.risk_suggestion)}</td></tr>
                  </table>
                  <div class="checklist">
                    <h4>落單前 30 秒人工把關核對清單</h4>
                    <label class="chk-row"><input type="checkbox"><span class="pink-num">1</span><span>核對 W1/D1 大包細屬真正關鍵大位（避開橫行中間、不撞山）</span></label>
                    <label class="chk-row"><input type="checkbox"><span class="pink-num">2</span><span>確認非宏觀突發新聞永久重定價（CPI/議息/戰事單邊急殺）</span></label>
                    <label class="chk-row"><input type="checkbox"><span class="pink-num">3</span><span>觀察細圖觸碰訂單禁區夠乾脆（一掂即彈，非呆滯磨穿）</span></label>
                    <label class="chk-row"><input type="checkbox"><span class="pink-num">4</span><span>遵守孖公仔單倉鎖（EURUSD／GBPUSD 最多開 1 倉）＋ 保持平靜裁判狀態</span></label>
                  </div>
                </div>
              </div>
            </div>
            """
        )

    l2_html = "\n".join(l2_cards) if l2_cards else '<div class="empty-box">目前 H1 / M15 暫無剛觸發的可執行高共鳴靚位（請耐心等待歐美盤／恒指核心流動性時窗，寧缺毋濫；下方 <strong>02 把脈起手預警</strong> 或 <strong>03 市況總表</strong> 任何品種都可以按「💬 問教練」直接把脈發問）。</div>'

    # 3. 把脈起手預警圖卡
    l1_cards: List[str] = []
    for s in l1_signals:
        c = ctx_by_sym[s.symbol]
        sig_key = f"sig_{_safe_dom_id(s.signal_uid)}"
        coach_map[sig_key] = _build_signal_facts(s, c, now_hkt, n_head_raw)

        d_cls = "b-green" if s.direction == +1 else "b-red"
        d_txt = "傾向買升" if s.direction == +1 else "傾向買跌"
        chart_img = _embed_img_tag(s.chart_path, f"{c.display_name} [{s.timeframe}] {s.engine_zh}", img_id=f"img_sig_{_safe_dom_id(s.signal_uid)}")
        rank_badge = (
            _badge("👑 同組首選", "b-crown")
            if (s.cluster_rank == 1 and s.cluster_peer_note)
            else (_badge("📎 同組參考", "b-peer") if s.cluster_rank > 1 else _badge(c.cluster_zh, "b-muted"))
        )
        peer_ribbon = (
            f'<div class="peer-ribbon {"peer-best" if s.cluster_rank == 1 else "peer-sub"}">{html.escape(s.cluster_peer_note)}</div>'
            if s.cluster_peer_note
            else ""
        )
        card_peer_cls = " subcard-peer" if s.cluster_rank > 1 else ""
        l1_cards.append(
            f"""
            <div class="subcard subcard-l1{card_peer_cls} reveal" data-rank="{s.cluster_rank}">
              <div class="card-head">
                <div>
                  <span class="sym-title">{html.escape(c.display_name)}</span>
                  {rank_badge}
                  {_badge(f"週期 {s.timeframe}", "b-gray")}
                  {_badge(s.engine_zh, "b-orange")}
                  {_badge(d_txt, d_cls)}
                </div>
                <div class="card-head-right">
                  <span class="sub mono">{s.bar_time.strftime('%m-%d %H:%M HKT')} ｜ {html.escape(s.ref_label_zh)} {fmt_px(s.ref_level, c.digits)}</span>
                  <button class="icon-btn" onclick="quickCopyForAntigravity('{sig_key}')" title="一鍵複製問 Antigravity">{ICO_COPY}<span>複製問你</span></button>
                  <button class="ask-btn" onclick="openCoach('{sig_key}')">{ICO_CHAT}<span>問 Cycle 3 教練</span></button>
                </div>
              </div>
              {peer_ribbon}
              <div class="orange-callout orange-callout-sm">{html.escape(s.summary)}</div>
              {chart_img}
            </div>
            """
        )
    l1_html = "\n".join(l1_cards) if l1_cards else '<div class="empty-box">暫無把脈起手預警。你可以喺下方 <strong>03 市況總表</strong> 點擊任何品種嘅「展開結構圖」或「💬 問教練」直接把脈問答。</div>'

    # 4. 本週高衝擊紅星財經日曆
    ev_list = news_guard.get("all_week", [])
    news_rows = []
    for ev in ev_list:
        m = ev["mins_from_now"]
        rel_str = f"{m/60:.1f} 小時後" if m >= 60 else (f"{m:.0f} 分鐘後" if m >= 0 else f"{abs(m)/60:.1f} 小時前已公佈")
        row_cls = "row-hot" if (-10 <= m <= 120) else ""
        wd_zh = WEEKDAY_ZH.get(ev["weekday"], ev["weekday"])
        news_rows.append(
            f"<tr class='{row_cls}'><td class='mono'>{html.escape(ev['time_str'])}（{wd_zh}）</td>"
            f"<td>{_badge(ev['currency'], 'b-pink')}</td><td><strong>{html.escape(ev['title'])}</strong></td>"
            f"<td class='mono'>{html.escape(ev['forecast'])} / {html.escape(ev['previous'])}</td><td class='mono'>{rel_str}</td></tr>"
        )
    news_tbl_html = "\n".join(news_rows) if news_rows else '<tr><td colspan="5" class="muted">本週已無剩餘 USD/EUR/GBP/JPY/CNY 高衝擊紅星數據。</td></tr>'

    # 避免 HTML 內嵌 JSON 遇到 `</` 截斷 script tag
    coach_json = json.dumps(coach_map, ensure_ascii=False).replace("</", "<\\/")

    refresh_meta = '<meta http-equiv="refresh" content="60">' if watch_mode else ('<meta http-equiv="refresh" content="300">' if cloud_mode else "")
    mode_label = "雲端自動巡航（GitHub Actions 每15分更新）" if cloud_mode else ("自動巡航（60秒自動更新）" if watch_mode else "單次即時快照")

    doc = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
  <meta name="apple-mobile-web-app-capable" content="yes">
  <meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
  <meta name="apple-mobile-web-app-title" content="Cycle 3 雷達">
  <meta name="theme-color" content="#0a0a0a">
  <link rel="manifest" href="manifest.webmanifest?v=3">
  <link rel="apple-touch-icon" href="icon-aimen-192.png">
  <link rel="icon" type="image/png" href="icon-aimen-192.png">
  {refresh_meta}
  <title>Cycle 3 盤口＋市況共鳴雷達（H1 + M15 戰情室）</title>
  <style>
    :root {{
      --nav-bg: #0a0a0a;
      --hero-bg: #141313;
      --bg: #1a1311;
      --card: #241b18;
      --subcard: #1c1512;
      --surface: #140f0d;
      --border: rgba(255, 255, 255, 0.085);
      --border-warm: rgba(245, 147, 50, 0.30);
      --orange: #f59332;
      --orange-deep: #e07b1a;
      --pink: #e94b8a;
      --text: #f5f2f0;
      --text-soft: #d5ccc7;
      --muted: #9e918a;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      font-family: "Noto Sans TC", "Microsoft JhengHei", -apple-system, BlinkMacSystemFont, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }}

    /* === Sticky Pure-Black Top Navbar === */
    .navbar {{
      position: sticky;
      top: 0;
      z-index: 200;
      background: rgba(10, 10, 10, 0.94);
      backdrop-filter: blur(10px);
      -webkit-backdrop-filter: blur(10px);
      border-bottom: 1px solid rgba(255, 255, 255, 0.08);
      padding: 10px 20px;
    }}
    .nav-inner {{
      max-width: 1380px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      text-decoration: none;
      color: #fff;
    }}
    .brand-txt {{ display: flex; flex-direction: column; line-height: 1.15; }}
    .brand-txt strong {{ font-size: 14.5px; letter-spacing: 0.04em; color: #fff; }}
    .brand-txt span {{ font-size: 11px; color: var(--muted); }}
    .nav-actions {{ display: flex; align-items: center; gap: 8px; }}
    .pill-cta {{
      display: inline-flex;
      align-items: center;
      gap: 9px;
      padding: 5px 6px 5px 14px;
      border-radius: 999px;
      border: 1px solid rgba(255, 255, 255, 0.72);
      background: #0a0a0a;
      color: #ffffff;
      font-size: 12.5px;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
      transition: border-color 0.25s ease, transform 0.2s ease, background 0.25s ease;
    }}
    .pill-cta:hover {{ border-color: var(--orange); background: #1a1311; transform: translateY(-1px); }}
    .pill-arrow {{
      width: 24px;
      height: 24px;
      border-radius: 50%;
      background: var(--orange);
      color: #ffffff;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      font-size: 13px;
      font-weight: 800;
      transition: transform 0.25s ease;
    }}
    .pill-cta:hover .pill-arrow {{ transform: translateX(2px); }}
    .nav-cfg-btn {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: #1c1512;
      color: var(--text-soft);
      border: 1px solid rgba(255,255,255,0.22);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.2s ease;
    }}
    .nav-cfg-btn:hover {{ border-color: var(--orange); color: #fff; }}
    .ui-ico {{ display: inline-block; vertical-align: -2px; flex-shrink: 0; }}

    /* === Animated Hero === */
    .hero {{
      position: relative;
      background-color: var(--hero-bg);
      background-image:
        radial-gradient(rgba(255,255,255,0.06) 1px, transparent 1px),
        radial-gradient(circle at 78% 45%, rgba(245, 147, 50, 0.12), transparent 55%);
      background-size: 22px 22px, 100% 100%;
      border-bottom: 1px solid rgba(255,255,255,0.06);
      overflow: hidden;
    }}
    .hero-inner {{
      max-width: 1380px;
      margin: 0 auto;
      padding: 36px 22px 28px;
      display: grid;
      grid-template-columns: 1.35fr 0.65fr;
      gap: 24px;
      align-items: center;
    }}
    .motto-stage {{ position: relative; min-height: 78px; margin-bottom: 12px; }}
    .motto-slide {{
      position: absolute;
      inset: 0;
      display: flex;
      align-items: center;
      margin: 0;
      font-size: clamp(24px, 3.6vw, 40px);
      font-weight: 800;
      line-height: 1.2;
      letter-spacing: -0.01em;
      color: #ffffff;
      opacity: 0;
      transform: translateY(16px);
      transition: opacity 0.65s cubic-bezier(.22,.61,.36,1), transform 0.65s cubic-bezier(.22,.61,.36,1);
      pointer-events: none;
    }}
    .motto-slide.active {{ opacity: 1; transform: translateY(0); pointer-events: auto; }}
    .hero-sub {{ margin: 0 0 18px; font-size: 13.5px; color: var(--text-soft); max-width: 680px; }}
    .hero-meta {{ display: flex; flex-wrap: wrap; gap: 8px 14px; align-items: center; font-size: 12px; color: var(--muted); }}
    .hero-meta strong {{ color: #ffffff; }}
    .live-dot {{
      display: inline-block;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: #22c55e;
      margin-right: 6px;
      box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7);
      animation: pulseDot 2.2s infinite;
    }}
    @keyframes pulseDot {{
      0% {{ box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.7); }}
      70% {{ box-shadow: 0 0 0 9px rgba(34, 197, 94, 0); }}
      100% {{ box-shadow: 0 0 0 0 rgba(34, 197, 94, 0); }}
    }}
    .hero-emblem {{ display: flex; justify-content: center; align-items: center; }}
    .emblem-brush-outer {{ transform-origin: 120px 120px; animation: brushDraw 2.2s cubic-bezier(.25,.8,.25,1) forwards, slowSpin 26s linear 2.2s infinite; }}
    .emblem-brush-inner {{ transform-origin: 120px 120px; animation: brushDrawInner 2.5s ease-out forwards, slowSpinRev 34s linear 2.5s infinite; }}
    .emblem-square {{ transform-origin: 120px 120px; animation: floatSquare 7s ease-in-out infinite; }}
    .emblem-diamond {{ animation: glowDiamond 3.6s ease-in-out infinite; }}
    @keyframes brushDraw {{ 0% {{ stroke-dashoffset: 565; }} 100% {{ stroke-dashoffset: 48; }} }}
    @keyframes brushDrawInner {{ 0% {{ stroke-dashoffset: 515; }} 100% {{ stroke-dashoffset: 0; }} }}
    @keyframes slowSpin {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
    @keyframes slowSpinRev {{ from {{ transform: rotate(360deg); }} to {{ transform: rotate(0deg); }} }}
    @keyframes floatSquare {{ 0%, 100% {{ transform: rotate(-11deg) scale(1); }} 50% {{ transform: rotate(-6deg) scale(1.03); }} }}
    @keyframes glowDiamond {{ 0%, 100% {{ filter: drop-shadow(0 0 3px rgba(245,147,50,0.4)); }} 50% {{ filter: drop-shadow(0 0 11px rgba(245,147,50,0.95)); }} }}
    .hero-chevron {{ text-align: center; padding-bottom: 10px; color: rgba(255,255,255,0.45); font-size: 18px; animation: bounceDown 2.2s ease-in-out infinite; }}
    @keyframes bounceDown {{ 0%, 100% {{ transform: translateY(0); opacity: 0.45; }} 50% {{ transform: translateY(5px); opacity: 0.9; }} }}

    /* === Main Content === */
    .wrap {{ max-width: 1380px; margin: 0 auto; padding: 20px 22px 68px; }}
    .sub {{ font-size: 12px; color: var(--muted); }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}

    .news-banner {{ padding: 13px 18px; border-radius: 14px; margin-bottom: 16px; font-weight: 600; font-size: 13.5px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
    .news-clear {{ background: #162a20; border: 1px solid #22c55e; color: #dcfce7; }}
    .news-caution {{ background: #38230c; border: 1px solid var(--orange); color: #ffedd5; }}
    .news-danger {{ background: #451212; border: 1px solid #ef4444; color: #fee2e2; }}

    .kpi-strip {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }}
    .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 14px 16px; transition: border-color 0.25s ease, transform 0.25s ease; }}
    .kpi:hover {{ border-color: var(--border-warm); transform: translateY(-2px); }}
    .kpi .k-lbl {{ font-size: 12px; color: var(--muted); }}
    .kpi .k-val {{ font-size: 22px; font-weight: 800; margin-top: 5px; color: #fff; }}

    .sec-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 20px; padding: 22px 22px 24px; margin-bottom: 24px; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28); }}
    .sec-top {{ display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 12px; padding-bottom: 14px; margin-bottom: 16px; border-bottom: 1px solid rgba(255,255,255,0.07); }}
    .sec-id-wrap {{ display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; }}
    .sec-num {{ font-size: 38px; font-weight: 900; line-height: 1; color: #ffffff; letter-spacing: -0.03em; }}
    .sec-titles h2 {{ margin: 0; font-size: 18px; font-weight: 800; color: #ffffff; }}
    .sec-titles p {{ margin: 3px 0 0; font-size: 12.5px; color: var(--muted); }}

    .orange-callout {{ background: var(--orange); color: #140f0d; font-weight: 700; font-size: 13.5px; line-height: 1.55; padding: 12px 15px; border-radius: 12px; margin: 10px 0 12px; box-shadow: 0 4px 16px rgba(245, 147, 50, 0.22); }}
    .orange-callout-sm {{ font-size: 13px; padding: 10px 13px; }}

    .subcard {{ background: var(--subcard); border: 1px solid var(--border); border-radius: 16px; padding: 15px 16px; margin-bottom: 14px; transition: border-color 0.25s ease; }}
    .subcard:hover {{ border-color: var(--border-warm); }}
    .subcard-l2 {{ border-left: 4px solid var(--pink); }}
    .subcard-l1 {{ border-left: 4px solid var(--orange); }}
    .card-head {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 6px; }}
    .card-head-right {{ display: flex; align-items: center; flex-wrap: wrap; gap: 8px; }}
    .sym-title {{ font-size: 17px; font-weight: 800; margin-right: 6px; color: #fff; }}
    .bkd-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
    .bkd-pill {{ background: var(--surface); border: 1px solid rgba(255,255,255,0.1); border-radius: 8px; padding: 3px 9px; font-size: 12px; display: flex; gap: 6px; }}
    .bkd-pill span {{ color: var(--muted); }}
    .bkd-pill strong {{ color: var(--orange); }}
    .card-grid {{ display: grid; grid-template-columns: 1.7fr 1fr; gap: 14px; align-items: start; }}
    @media (max-width: 1050px) {{ .card-grid {{ grid-template-columns: 1fr; }} }}
    .chart-img {{ width: 100%; border-radius: 10px; border: 1px solid rgba(255,255,255,0.10); display: block; margin-top: 6px; cursor: zoom-in; transition: border-color 0.2s ease; }}
    .chart-img:hover {{ border-color: var(--orange); }}
    .img-miss {{ padding: 14px; background: var(--surface); border: 1px dashed rgba(255,255,255,0.18); border-radius: 10px; color: var(--muted); font-size: 12.5px; text-align: center; margin-top: 6px; }}

    .plan-box {{ background: var(--surface); border: 1px solid rgba(255,255,255,0.08); border-radius: 14px; padding: 13px 15px; }}
    .plan-box h4 {{ margin: 0 0 8px; font-size: 13.5px; color: var(--orange); }}
    .mini-tbl {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-bottom: 14px; }}
    .mini-tbl td {{ padding: 6px 4px; border-bottom: 1px solid rgba(255,255,255,0.06); }}
    .mini-tbl td:last-child {{ text-align: right; }}
    .green {{ color: #4ade80; font-weight: 700; }}
    .red {{ color: #f87171; font-weight: 700; }}
    .chk-row {{ display: flex; align-items: flex-start; gap: 8px; font-size: 12.5px; color: var(--text-soft); margin: 8px 0; cursor: pointer; }}
    .chk-row input {{ margin-top: 3px; accent-color: var(--pink); }}
    .pink-num {{ flex-shrink: 0; width: 20px; height: 20px; border-radius: 50%; background: var(--pink); color: #ffffff; font-size: 11px; font-weight: 800; display: inline-flex; align-items: center; justify-content: center; }}

    .badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; margin-right: 4px; white-space: nowrap; }}
    .b-green {{ background: rgba(34, 197, 94, 0.18); color: #86efac; border: 1px solid rgba(34, 197, 94, 0.35); }}
    .b-red {{ background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.35); }}
    .b-danger {{ background: #dc2626; color: #ffffff; }}
    .b-orange {{ background: rgba(245, 147, 50, 0.20); color: #fdba74; border: 1px solid rgba(245, 147, 50, 0.45); }}
    .b-pink {{ background: rgba(233, 75, 138, 0.22); color: #f9a8d4; border: 1px solid rgba(233, 75, 138, 0.45); }}
    .b-gray {{ background: rgba(255, 255, 255, 0.09); color: #e7e1de; }}
    .b-muted {{ background: rgba(255, 255, 255, 0.05); color: var(--muted); }}
    .b-crown {{ background: linear-gradient(135deg, #f59332, #eab308); color: #140f0d; font-weight: 900; }}
    .b-peer {{ background: rgba(148, 163, 184, 0.16); color: #cbd5e1; border: 1px dashed rgba(148, 163, 184, 0.45); }}
    .subcard-peer {{ opacity: 0.84; border-left-style: dashed; }}
    .peer-ribbon {{ font-size: 12px; font-weight: 700; padding: 7px 11px; border-radius: 10px; margin: 6px 0 8px; }}
    .peer-best {{ background: rgba(34, 197, 94, 0.14); border: 1px solid rgba(34, 197, 94, 0.40); color: #bbf7d0; }}
    .peer-sub {{ background: rgba(255, 255, 255, 0.05); border: 1px dashed rgba(255, 255, 255, 0.22); color: #cbd5e1; }}
    .muted {{ color: var(--muted); font-size: 12px; }}

    .mini-btn {{ background: #140f0d; color: #ffffff; border: 1px solid rgba(245, 147, 50, 0.65); padding: 5px 10px; border-radius: 999px; cursor: pointer; font-size: 11.5px; font-weight: 700; transition: all 0.2s ease; white-space: nowrap; }}
    .mini-btn:hover {{ background: var(--orange); color: #140f0d; border-color: var(--orange); }}

    .ask-btn {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      background: linear-gradient(135deg, #f59332, #e94b8a);
      color: #ffffff;
      border: none;
      padding: 6px 13px;
      border-radius: 999px;
      cursor: pointer;
      font-size: 12px;
      font-weight: 800;
      white-space: nowrap;
      box-shadow: 0 4px 14px rgba(245, 147, 50, 0.28);
      transition: transform 0.18s ease, box-shadow 0.2s ease;
    }}
    .ask-btn:hover {{ transform: translateY(-1px); box-shadow: 0 6px 18px rgba(233, 75, 138, 0.36); }}
    .ask-btn-sm {{ padding: 5px 10px; font-size: 11.5px; }}
    .act-cell {{ white-space: nowrap; display: flex; gap: 6px; align-items: center; }}

    .filter-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
    .filter-btn {{ background: var(--surface); color: var(--text-soft); border: 1px solid rgba(255,255,255,0.14); padding: 6px 14px; border-radius: 999px; cursor: pointer; font-size: 12.5px; font-weight: 600; transition: all 0.2s ease; }}
    .filter-btn.active {{ background: var(--orange); border-color: var(--orange); color: #140f0d; font-weight: 800; }}

    .tbl-scroll {{ width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; border-radius: 14px; border: 1px solid var(--border); background: var(--subcard); }}
    table.matrix {{ width: 100%; min-width: 920px; border-collapse: collapse; font-size: 13px; }}
    table.matrix th, table.matrix td {{ padding: 11px 10px; border-bottom: 1px solid rgba(255,255,255,0.06); text-align: left; vertical-align: middle; }}
    table.matrix th {{ background: #140f0d; color: var(--orange); font-size: 12px; font-weight: 700; letter-spacing: 0.02em; }}
    table.matrix tr:hover {{ background: rgba(245, 147, 50, 0.05); }}
    .row-hot {{ background: rgba(220, 38, 38, 0.20) !important; }}

    .l1-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 520px), 1fr)); gap: 14px; }}
    .empty-box {{ background: var(--surface); border: 1px dashed rgba(245, 147, 50, 0.30); border-radius: 14px; padding: 20px; color: var(--muted); text-align: center; font-size: 13.5px; }}

    .reveal {{ opacity: 0; transform: translateY(18px); transition: opacity 0.55s cubic-bezier(.22,.61,.36,1), transform 0.55s cubic-bezier(.22,.61,.36,1); }}
    .reveal.visible {{ opacity: 1; transform: translateY(0); }}

    .fab-top {{
      position: fixed;
      right: 18px;
      bottom: 22px;
      width: 46px;
      height: 46px;
      border-radius: 50%;
      background: var(--orange);
      color: #ffffff;
      border: none;
      font-size: 20px;
      font-weight: 900;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      box-shadow: 0 8px 24px rgba(245, 147, 50, 0.42);
      opacity: 0;
      pointer-events: none;
      transform: translateY(10px);
      transition: opacity 0.28s ease, transform 0.28s ease, background 0.2s ease;
      z-index: 300;
    }}
    .fab-top.show {{ opacity: 1; pointer-events: auto; transform: translateY(0); }}
    .fab-top:hover {{ background: var(--orange-deep); transform: translateY(-2px); }}

    .lightbox {{ position: fixed; inset: 0; background: rgba(10, 8, 7, 0.95); display: none; align-items: center; justify-content: center; z-index: 9999; padding: 14px; cursor: zoom-out; }}
    .lightbox.open {{ display: flex; flex-direction: column; gap: 10px; }}
    .lightbox img {{ max-width: 98vw; max-height: 86vh; border-radius: 12px; border: 1px solid rgba(245,147,50,0.45); box-shadow: 0 20px 60px rgba(0,0,0,0.75); }}
    .lightbox-cap {{ color: var(--text-soft); font-size: 12.5px; text-align: center; }}

    /* === Cycle 3 AI Coach Slide-Up Drawer === */
    .coach-backdrop {{
      position: fixed;
      inset: 0;
      background: rgba(8, 6, 5, 0.78);
      backdrop-filter: blur(4px);
      z-index: 900;
      display: none;
      align-items: flex-end;
      justify-content: center;
    }}
    .coach-backdrop.open {{ display: flex; }}
    .coach-sheet {{
      width: 100%;
      max-width: 720px;
      height: min(88vh, 760px);
      background: #1a1311;
      border: 1px solid rgba(245, 147, 50, 0.35);
      border-bottom: none;
      border-radius: 22px 22px 0 0;
      display: flex;
      flex-direction: column;
      overflow: hidden;
      box-shadow: 0 -16px 50px rgba(0,0,0,0.65);
      animation: sheetUp 0.25s cubic-bezier(.22,.61,.36,1);
    }}
    @keyframes sheetUp {{ from {{ transform: translateY(40px); opacity: 0.7; }} to {{ transform: translateY(0); opacity: 1; }} }}
    .coach-head {{
      background: #0a0a0a;
      padding: 13px 16px;
      border-bottom: 1px solid rgba(255,255,255,0.08);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }}
    .coach-head-title {{ font-size: 15px; font-weight: 800; color: #fff; }}
    .coach-head-sub {{ font-size: 11.5px; color: var(--orange); margin-top: 2px; }}
    .coach-head-btns {{ display: flex; align-items: center; gap: 6px; flex-shrink: 0; }}
    .icon-btn {{
      display: inline-flex;
      align-items: center;
      gap: 5px;
      background: #241b18;
      color: var(--text-soft);
      border: 1px solid rgba(255,255,255,0.14);
      border-radius: 999px;
      padding: 5px 10px;
      font-size: 11.5px;
      font-weight: 600;
      cursor: pointer;
    }}
    .icon-btn:hover {{ border-color: var(--orange); color: #fff; }}
    .icon-btn-xs {{ padding: 5px 8px; }}
    .toast-bar {{
      position: fixed;
      left: 50%;
      bottom: 26px;
      transform: translateX(-50%) translateY(20px);
      background: #140f0d;
      color: #ffffff;
      border: 1px solid var(--orange);
      border-radius: 999px;
      padding: 9px 18px;
      font-size: 12.5px;
      font-weight: 700;
      box-shadow: 0 10px 30px rgba(0,0,0,0.65);
      opacity: 0;
      pointer-events: none;
      transition: opacity 0.25s ease, transform 0.25s ease;
      z-index: 10000;
      white-space: nowrap;
      max-width: 92vw;
      overflow: hidden;
      text-overflow: ellipsis;
    }}
    .toast-bar.show {{ opacity: 1; transform: translateX(-50%) translateY(0); }}
    .coach-toolbar {{
      background: #211815;
      padding: 8px 14px;
      border-bottom: 1px solid rgba(255,255,255,0.06);
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: var(--text-soft);
    }}
    .coach-toolbar label {{ display: inline-flex; align-items: center; gap: 6px; cursor: pointer; }}
    .coach-toolbar input[type="checkbox"] {{ accent-color: var(--orange); }}
    .quick-chips {{
      padding: 8px 14px 4px;
      display: flex;
      gap: 6px;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      flex-shrink: 0;
    }}
    .chip {{
      flex-shrink: 0;
      background: #241b18;
      color: #fdba74;
      border: 1px solid rgba(245, 147, 50, 0.35);
      border-radius: 999px;
      padding: 5px 11px;
      font-size: 11.5px;
      font-weight: 600;
      cursor: pointer;
    }}
    .chip:hover {{ background: var(--orange); color: #140f0d; }}
    .coach-msgs {{
      flex: 1;
      overflow-y: auto;
      padding: 12px 14px;
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .msg {{
      max-width: 92%;
      padding: 10px 13px;
      border-radius: 14px;
      font-size: 13.5px;
      line-height: 1.58;
      word-break: break-word;
    }}
    .msg-user {{
      align-self: flex-end;
      background: var(--orange);
      color: #140f0d;
      font-weight: 600;
      border-bottom-right-radius: 4px;
    }}
    .msg-ai {{
      align-self: flex-start;
      background: #241b18;
      color: var(--text);
      border: 1px solid rgba(255,255,255,0.08);
      border-bottom-left-radius: 4px;
    }}
    .msg-ai strong {{ color: #fdba74; }}
    .msg-ai code {{ background: #140f0d; color: #f9a8d4; padding: 1px 5px; border-radius: 5px; font-family: ui-monospace, Consolas, monospace; font-size: 12px; }}
    .msg-ai ul {{ margin: 6px 0; padding-left: 18px; }}
    .msg-ai li {{ margin: 3px 0; }}
    .msg-sys {{
      align-self: center;
      background: #140f0d;
      color: var(--muted);
      border: 1px dashed rgba(245, 147, 50, 0.30);
      font-size: 12px;
      text-align: center;
      max-width: 100%;
    }}
    .msg-imgs {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }}
    .msg-imgs img {{ max-height: 92px; border-radius: 8px; border: 1px solid rgba(0,0,0,0.25); }}
    .attach-preview {{
      display: none;
      padding: 6px 14px;
      background: #140f0d;
      border-top: 1px solid rgba(255,255,255,0.06);
      gap: 8px;
      align-items: center;
      overflow-x: auto;
    }}
    .attach-preview.has-items {{ display: flex; }}
    .att-thumb {{ position: relative; flex-shrink: 0; }}
    .att-thumb img {{ height: 52px; border-radius: 8px; border: 1px solid var(--orange); display: block; }}
    .att-del {{
      position: absolute;
      top: -6px;
      right: -6px;
      width: 19px;
      height: 19px;
      border-radius: 50%;
      background: #dc2626;
      color: #fff;
      border: none;
      font-size: 12px;
      font-weight: 900;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
    }}
    .coach-input-bar {{
      background: #0a0a0a;
      padding: 10px 12px calc(10px + env(safe-area-inset-bottom));
      border-top: 1px solid rgba(255,255,255,0.09);
      display: flex;
      align-items: flex-end;
      gap: 8px;
    }}
    .coach-input-bar textarea {{
      flex: 1;
      background: #1c1512;
      color: #fff;
      border: 1px solid rgba(255,255,255,0.16);
      border-radius: 14px;
      padding: 9px 12px;
      font-family: inherit;
      font-size: 13.5px;
      resize: none;
      min-height: 40px;
      max-height: 110px;
      outline: none;
    }}
    .coach-input-bar textarea:focus {{ border-color: var(--orange); }}
    .att-btn {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      background: #241b18;
      color: var(--orange);
      border: 1px solid rgba(245,147,50,0.45);
      border-radius: 12px;
      width: 42px;
      height: 40px;
      cursor: pointer;
      flex-shrink: 0;
    }}
    .send-btn {{
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 5px;
      background: var(--orange);
      color: #140f0d;
      border: none;
      border-radius: 12px;
      padding: 9px 14px;
      height: 40px;
      font-size: 13px;
      font-weight: 800;
      cursor: pointer;
      flex-shrink: 0;
    }}
    .send-btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}

    /* API Key Settings Panel inside Drawer */
    .key-panel {{
      display: none;
      background: #241b18;
      border-bottom: 1px solid rgba(245,147,50,0.35);
      padding: 12px 14px;
      font-size: 12.5px;
      color: var(--text-soft);
    }}
    .key-panel.open {{ display: block; }}
    .key-panel input, .key-panel select {{
      width: 100%;
      background: #140f0d;
      color: #fff;
      border: 1px solid rgba(255,255,255,0.18);
      border-radius: 10px;
      padding: 8px 10px;
      font-size: 13px;
      margin: 6px 0 8px;
    }}
    .key-row {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .key-panel a {{ color: var(--orange); font-weight: 700; }}

    .mobile-hint {{ display: none; font-size: 11.5px; color: var(--muted); margin-bottom: 8px; }}
    @media (max-width: 780px) {{
      .hero-inner {{ grid-template-columns: 1fr; padding: 22px 14px 14px; gap: 14px; }}
      .hero-emblem {{ order: -1; }}
      .hero-svg {{ width: 140px; height: 140px; }}
      .motto-stage {{ min-height: 66px; }}
      .kpi-strip {{ grid-template-columns: repeat(2, 1fr); gap: 8px; }}
      .wrap {{ padding: 14px 12px 64px; }}
      .sec-card {{ padding: 16px 13px 18px; border-radius: 16px; }}
      .sec-num {{ font-size: 30px; }}
      .sec-titles h2 {{ font-size: 16px; }}
      .subcard {{ padding: 12px; }}
      .sym-title {{ font-size: 15.5px; }}
      .mini-btn, .filter-btn {{ padding: 7px 11px; font-size: 12px; }}
      .mobile-hint {{ display: block; }}
      .navbar {{ padding: 8px 12px; }}
      .pill-cta {{ font-size: 11.5px; padding: 4px 5px 4px 11px; gap: 6px; }}
      .nav-cfg-btn {{ padding: 5px 9px; font-size: 11.5px; }}
      .coach-sheet {{ height: 92vh; border-radius: 18px 18px 0 0; }}
    }}
  </style>
</head>
<body>
<header class="navbar">
  <div class="nav-inner">
    <a class="brand" href="#top">
      {LOGO_SVG_SM}
      <div class="brand-txt">
        <strong>CYCLE 3 RADAR</strong>
        <span>H1 + M15 盤口共鳴戰情室</span>
      </div>
    </a>
    <div class="nav-actions">
      <button class="nav-cfg-btn" onclick="openCoachSettingsOnly()">{ICO_KEY}<span>AI 教練設定</span></button>
      <a class="pill-cta" href="#sec-matrix">
        <span>市況總表</span>
        <span class="pill-arrow">→</span>
      </a>
    </div>
  </div>
</header>

<section id="top" class="hero">
  <div class="hero-inner">
    <div>
      <div class="motto-stage" aria-live="polite">
        <h1 class="motto-slide active">Read the Story, Read the Price;<br>Don't be a pattern trader</h1>
        <h1 class="motto-slide">散戶求預測，<br>頂尖談順應。</h1>
        <h1 class="motto-slide">務實地浪漫。<br><span style="font-size:0.55em;color:#f59332;font-weight:700;">維度一把脈 × 維度二撞盤</span></h1>
      </div>
      <p class="hero-sub">
        維度二洗 M/W 洗倉撞盤（訂單禁區＋掛兩槍）＋ 維度一入市四式 3（窄幅旗形突破）｜DXY 貨幣背馳｜兜形單峰 POC｜每個品種可隨時「💬 問 Cycle 3 教練」＋上傳 TradingView 截圖把脈。
      </p>
      <div class="hero-meta">
        <span><span class="live-dot"></span><strong>{now_hkt}</strong></span>
        <span>｜模式：{mode_label}</span>
        <span>｜同組單倉鎖：同板塊自動選出「👑 同組首選」、其餘留作「📎 同組參考」</span>
      </div>
    </div>
    <div class="hero-emblem">
      {HERO_EMBLEM_SVG}
    </div>
  </div>
  <div class="hero-chevron">⌄</div>
</section>

<div class="wrap">
  <div class="news-banner {n_cls} reveal">
    <div>{n_head}</div>
    <div class="sub" style="color:inherit;opacity:0.9">資料來源：{html.escape(news_source)}</div>
  </div>

  <div class="kpi-strip reveal">
    <div class="kpi"><div class="k-lbl">監控品種數量</div><div class="k-val">{len(contexts)} <span class="sub">個市場＋DXY</span></div></div>
    <div class="kpi"><div class="k-lbl">🔴 可執行高共鳴靚位</div><div class="k-val" style="color:#e94b8a">{len(l2_signals)} 筆</div></div>
    <div class="kpi"><div class="k-lbl">🟡 把脈起手預警</div><div class="k-val" style="color:#f59332">{len(l1_signals)} 筆</div></div>
    <div class="kpi"><div class="k-lbl">實戰記錄（事前 執行 vs 放棄）</div><div class="k-val" style="font-size:15px;line-height:1.4">總計 {journal_summary['total']}｜做 {journal_summary['take']}｜棄 {journal_summary['skip']}｜待記 {journal_summary['pending']}</div></div>
  </div>

  <!-- 01 -->
  <section id="sec-l2" class="sec-card reveal">
    <div class="sec-top">
      <div class="sec-id-wrap">
        <div class="sec-num">01</div>
        <div class="sec-titles">
          <h2>可執行高共鳴靚位</h2>
          <p>附完整標註戰術圖＋掛兩槍分注（禁區邊皮／0.618）、止蝕與逐關目標</p>
        </div>
      </div>
      <div class="filter-bar" style="margin:0;">
        <button class="filter-btn active" onclick="filterL2('ALL', this)">全部 ({len(l2_signals)})</button>
        <button class="filter-btn" onclick="filterL2('BEST', this)">只看各組首選 ({sum(1 for x in l2_signals if x.cluster_rank==1)})</button>
        <button class="filter-btn" onclick="filterL2('H1', this)">H1 長刀 ({sum(1 for x in l2_signals if x.timeframe=='H1')})</button>
        <button class="filter-btn" onclick="filterL2('M15', this)">M15 日內 ({sum(1 for x in l2_signals if x.timeframe=='M15')})</button>
      </div>
    </div>
    {l2_html}
  </section>

  <!-- 02 -->
  <section id="sec-l1" class="sec-card reveal">
    <div class="sec-top">
      <div class="sec-id-wrap">
        <div class="sec-num">02</div>
        <div class="sec-titles">
          <h2>把脈起手預警</h2>
          <p>已於圖表標出假突破洗倉針腳／窄幅旗面／對家藍線錢，同組多隻同步觸發時自動標出「👑 同組首選」與「📎 同組參考」</p>
        </div>
      </div>
      <div class="filter-bar" style="margin:0;">
        <button class="filter-btn l1-fbtn active" onclick="filterL1('ALL', this)">全部 ({len(l1_signals)})</button>
        <button class="filter-btn l1-fbtn" onclick="filterL1('BEST', this)">只看各組首選 ({sum(1 for x in l1_signals if x.cluster_rank==1)})</button>
      </div>
    </div>
    <div class="l1-grid">
      {l1_html}
    </div>
  </section>

  <!-- 03 -->
  <section id="sec-matrix" class="sec-card reveal">
    <div class="sec-top">
      <div class="sec-id-wrap">
        <div class="sec-num">03</div>
        <div class="sec-titles">
          <h2>全品種大包細（Top-Down）市況總表</h2>
          <p>按相關性分組監控全 {len(contexts)} 個市場；每個品種均可展開 H1 結構圖，或按「💬 問教練」把脈</p>
        </div>
      </div>
      <button class="pill-cta" id="btn_toggle_all" onclick="toggleAllCtx(this)">
        <span>全部展開結構圖</span>
        <span class="pill-arrow">↓</span>
      </button>
    </div>
    <div class="filter-bar">
      <button class="filter-btn grp-fbtn active" onclick="filterAssetGroup('ALL', this)">全部 ({len(contexts)})</button>
      <button class="filter-btn grp-fbtn" onclick="filterAssetGroup('CRYPTO', this)">加密貨幣 ({sum(1 for c in contexts if c.asset_group=='CRYPTO')})</button>
      <button class="filter-btn grp-fbtn" onclick="filterAssetGroup('COMMODITIES', this)">商品 ({sum(1 for c in contexts if c.asset_group=='COMMODITIES')})</button>
      <button class="filter-btn grp-fbtn" onclick="filterAssetGroup('INDICES', this)">指數 ({sum(1 for c in contexts if c.asset_group=='INDICES')})</button>
      <button class="filter-btn grp-fbtn" onclick="filterAssetGroup('FX', this)">外匯 ({sum(1 for c in contexts if c.asset_group=='FX')})</button>
    </div>
    <div class="mobile-hint">👈 手機提示：表格可左右滑動；最右邊可「展開結構圖」或「💬 問教練」</div>
    <div class="tbl-scroll">
    <table class="matrix">
      <thead>
        <tr>
          <th>品種／單倉鎖分組</th><th>最新報價／實時點差</th><th>D1 市場狀態與撞山</th><th>H4 市況與待等動能</th>
          <th>星期一 06:00 有利區</th><th>DXY／孖公仔背馳</th><th>前日兜形單峰 POC</th><th>H1 雷達狀態</th><th>M15 雷達狀態</th><th>數據延遲</th><th>操作</th>
        </tr>
      </thead>
      <tbody>
        {"".join(matrix_rows)}
      </tbody>
    </table>
    </div>
  </section>

  <!-- 04 -->
  <section id="sec-news" class="sec-card reveal">
    <div class="sec-top">
      <div class="sec-id-wrap">
        <div class="sec-num">04</div>
        <div class="sec-titles">
          <h2>本週高衝擊紅星財經日曆（香港時間 HKT）</h2>
          <p>數據前 5 分鐘至後 10 分鐘嚴禁掛緊貼限價單，避開點差擴張與負滑價</p>
        </div>
      </div>
    </div>
    <div class="tbl-scroll">
    <table class="matrix">
      <thead>
        <tr><th>公佈時間（HKT）</th><th>貨幣</th><th>紅星數據事件</th><th>預測值／前值</th><th>倒數狀態</th></tr>
      </thead>
      <tbody>
        {news_tbl_html}
      </tbody>
    </table>
    </div>
  </section>
</div>

<button id="fab_top" class="fab-top" aria-label="返回頂部" onclick="window.scrollTo({{top:0,behavior:'smooth'}})">↑</button>

<div id="lightbox" class="lightbox" onclick="closeLightbox()">
  <img id="lightbox_img" src="" alt="">
  <div id="lightbox_cap" class="lightbox-cap"></div>
</div>

<!-- Cycle 3 AI Coach Drawer -->
<div id="coach_backdrop" class="coach-backdrop" onclick="if(event.target===this) closeCoach()">
  <div class="coach-sheet" role="dialog" aria-label="Cycle 3 AI 教練把脈">
    <div class="coach-head">
      <div>
        <div class="coach-head-title" id="coach_title" style="display:flex;align-items:center;gap:7px;">{LOGO_SVG_SM}<span>Cycle 3 AI 把脈教練</span></div>
        <div class="coach-head-sub" id="coach_sub">已自動載入即時盤面數據</div>
      </div>
      <div class="coach-head-btns">
        <button class="icon-btn" onclick="copyCoachContext()" title="一鍵複製盤面＋問題貼去 Antigravity">{ICO_COPY}<span>複製問 Antigravity</span></button>
        <button class="icon-btn" onclick="toggleKeyPanel()">{ICO_KEY}<span>設定</span></button>
        <button class="icon-btn" onclick="clearCoachChat()">{ICO_TRASH}</button>
        <button class="icon-btn" onclick="closeCoach()">✕</button>
      </div>
    </div>

    <div id="key_panel" class="key-panel">
      <div style="display:flex;align-items:center;gap:6px;">{ICO_KEY}<strong>AI 教練介面設定（香港免阻擋・Key 只存於本機手機）</strong></div>
      <div class="sub" style="margin-top:3px;">
        推薦香港直接用 <a href="https://openrouter.ai/keys" target="_blank" rel="noopener">OpenRouter</a>（支援香港 4G 直連睇圖＋提供免費／低價模型），或任何 OpenAI 相容介面（如 Qwen / SiliconFlow / DeepSeek）。
        Key <strong>只儲存在你呢部手機 localStorage</strong>，絕唔會上傳 GitHub。
      </div>
      <select id="provider_select" onchange="onProviderChange()">
        <option value="openrouter">OpenRouter（推薦・香港 4G 免阻擋＋支援睇圖）</option>
        <option value="openai_compat">自訂 OpenAI 相容介面（Qwen / SiliconFlow / DeepSeek 等）</option>
        <option value="gemini">Google AI Studio Gemini API（支援地區用）</option>
      </select>
      <div id="base_url_wrap" style="display:none;">
        <input type="text" id="custom_base_url_input" placeholder="Base URL（例如 https://dashscope-intl.aliyuncs.com/compatible-mode/v1）" autocomplete="off">
      </div>
      <input type="password" id="api_key_input" placeholder="貼上 API Key（OpenRouter 為 sk-or-v1-...）" autocomplete="off">
      <select id="model_select"></select>
      <input type="text" id="custom_model_input" placeholder="或手動輸入自訂模型 ID（留空則用上方下拉選擇）" autocomplete="off">
      <div class="key-row">
        <button class="send-btn" onclick="saveCoachConfig()">儲存設定</button>
        <button class="icon-btn" onclick="fetchAvailableModels(true)">{ICO_REFRESH}<span>刷新睇圖模型</span></button>
        <button class="icon-btn" onclick="clearCoachConfig()">清除 Key</button>
        <button class="icon-btn" onclick="toggleKeyPanel(false)">收起</button>
      </div>
    </div>

    <div class="coach-toolbar">
      <label><input type="checkbox" id="chk_include_radar_img" checked> 自動附帶最新雷達圖表畀 AI 睇圖</label>
      <span id="key_status_badge" class="sub"></span>
    </div>

    <div class="quick-chips">
      <button class="chip" onclick="sendQuickPrompt('呢個位追唔追得？有冇撞山或犯 Cycle 3 紅線？')">有冇撞山／紅線？</button>
      <button class="chip" onclick="sendQuickPrompt('幫我按 Cycle 3 大包細，擬定歐盤／美盤兩個後手劇本同關鍵價位')">擬定歐美盤後手劇本</button>
      <button class="chip" onclick="sendQuickPrompt('點解雷達而家係呢個狀態？要等咩條件先值得出手？')">點解雷達係呢個狀態？</button>
      <button class="chip" onclick="sendQuickPrompt('如果入場，止蝕同第一二三關減倉推保本應該點擺？')">止蝕同逐關點擺？</button>
    </div>

    <div id="coach_msgs" class="coach-msgs"></div>

    <div id="attach_preview" class="attach-preview"></div>

    <div class="coach-input-bar">
      <input type="file" id="coach_file_input" accept="image/*" multiple style="display:none" onchange="handleCoachFiles(this.files)">
      <button class="att-btn" title="上傳 TradingView 截圖" onclick="document.getElementById('coach_file_input').click()">{ICO_IMG}</button>
      <textarea id="coach_input" rows="1" placeholder="問教練（可按左邊圖示上傳 TradingView 截圖）..." onkeydown="if(event.key==='Enter' && !event.shiftKey){{event.preventDefault();sendCoachMessage();}}"></textarea>
      <button id="coach_send_btn" class="send-btn" onclick="sendCoachMessage()"><span>發送</span>{ICO_SEND}</button>
    </div>
  </div>
</div>

<div id="toast_bar" class="toast-bar"></div>

<script>
const RADAR_COACH_MAP = {coach_json};

const CYCLE3_SYSTEM_PROMPT = `你係「Alvin Money Tab Cycle 3」專業實戰把脈教練，熟讀全套 L1–L12 課程心法，負責用嚴謹客觀嘅 Cycle 3 框架幫用戶即時審核潛在交易機會（結合雷達即時數據＋用戶上傳嘅 TradingView 截圖）。

【一、核心哲學與大包細結構（L1–L6）】
- 核心理念：「Read the Story, Read the Price; Don't be a pattern trader」、由左至右讀故事、大包細（四倍時空：W1/D1 宏觀防撞山 → H4 市場狀態 → H1/M15 執行切入，大格局最低 1H 起步）。
- 三粒波波：① 順勢而為（權重最大）＋ ② 擇地而渡（支持阻力互換區／突破區／黃金比率 0.618 共鳴／訂單禁區）＋ ③ 擇時後動（動能＋交易所時間）。維度一把脈、維度二撞盤；重守不重攻。
- 二元市場狀態（70/30 定律）：只有趨勢（30%）與橫行（70%）。水平長方形（橫行阿媽）、上行／下行震盪（通道）、收窄三角形、擴散喇叭形全部屬橫行！
- 慣性轉換鐵律：狀態必為 +1 → 0 → -1，破慣性後第一秒必先歸中性（停做原方向，唔盲目反手）。
- 兩條即時否定趨勢紅線：① 回調連影線（Wick）超出原推進段 75% → 即時否定單邊趨勢轉中性；② 動能抵銷（同級或更猛反向推進吞噬前勢）→ 轉中性嚴禁接飛刀。
- 原生段強弱兩型：必須由支持／阻力起點爆發並打破重要結構；強勢型（3 支或以上飽滿高低位收盤）易啟新趨勢；弱勢型（10 支以上窒下窒下磨穿）多演變成橫行震盪。突破 Bar 必須整支大燭身乾脆收穿，4–5 支細燭磨穿唔算突破。
- 六款回調二腳（1-2 裡的 C）：第 #4 款（B 破前高＋C 跌穿 A）＝潛在擴散喇叭形，堅決遠離唔做；當 C 高於 A（#3、#6）止蝕必守較低 A 腳外。
- 橫行中軸回歸：只適用於水平長方形／水平三角形中繼段（斜向通道嚴禁套用中軸禁區！）。

【二、入市四式與維度二撞盤（L3、L7–L10）】
- 維度一入市四式：① 1A 突破回測（大突破 Bar＋水平共鳴＋逆停動，嚴禁斜線回測）；② 1B 假突破 2B（須先有橫行次序；直接追值搏率唔夠即轉等假突破踩腳）；③ 2 雙頂底（第一腳大力加分）；④ 3 窄幅旗形突破（全系統唯一可追突破，只限純趨勢早中段 1-2/AB、旗面窄幅且前方不撞山）；⑤ 4 楔形（大位三推耗盡反轉／把脈）。
- 維度二訂單禁區：停動或逆動，關鍵在「動」嗰支大動能燭；6 大優質特徵（爆發力、短停留 2-3K、連續動能、飛得遠、具意圖破位、時空與元素共鳴）；2 大扣分陷阱（X 軸太遠、第 3 次觸碰耗盡）。分清禁區互換 vs 禁區換手。
- 造市商獲利四步：吸貨／派貨 → 洗倉禁區（2B 假突破掃止蝕）＋原生段破結構 → 回本（折返洗倉禁區或假突破水平位）→ 拉升／下殺獵殺對家平頂底「藍線錢」。
- 掛兩槍分注：同時見禁區邊皮／0.50 與 0.618 時，40%/60% 或 50%/50% 分掛兩張 Limit Order，中近槍起飛即取消遠槍。
- 止蝕鐵律：守否定睇法位（黃金比率 0.88／結構極值 Swing／外層禁區守禁區＋Buffer），嚴禁用入市禁區自身邊緣守！
- M/W 三分形與三線博弈（一注贏三局：趨勢＋橫行＋正常回調保本）：洗 M/W 趨勢爆發率最高（食三留七／積極留尾）；平 M/W 首選第二點位；高低 M/W 易走震盪至 1.272（保守短打食七留三早推保本）。

【三、最後 5% 輔助驗證、時間窗與 12 條紅線（L4、L11–L12）】
- 兜形單峰 Session POC（M30/H1/H4，平緩／多峰無效）、DXY 及孖公仔強弱背馳（H4/H1）、星期一 06:00 開市價有利區（週二三 Double Tap 僅限外匯與黃金）。
- 時間紀律：外匯／黃金／原油亞盤（05:00–14:00 HKT）只把脈唔郁手，等歐盤（14:00–17:00）或美盤（19:00–23:00）；恒指睇 09:30–11:30／14:30；加密貨幣 24/7。
- 紅星數據黑窗（前 5 分鐘至後 10 分鐘）嚴禁掛緊貼限價單；橫行中間 [25%, 75%] 嚴禁出手；大圖阻力／大禁區／POC 前絕不撞山買升（大支持前不買跌）；嚴守同組相關性單倉鎖（同板塊只開 1 倉）。

【四、強制原裝用語與回覆風格】
- 一律用課程原裝用語：「訂單禁區／禁區／禁區邊皮」（勿寫 OB）、「原生段破結構／破慣性」（勿寫 BOS）、「假突破洗倉／洗 M/W」（勿寫 Sweep）、「黃金比率 0.50/0.618/0.88」（勿寫 Fib）、「買升／買跌／上升／下跌」（勿寫做多／做空／多頭／空頭）、「掛兩槍」、「第一／二／三關」、「推保本 (Risk-Free)」、「對家藍線錢」、「兜形單峰 POC」。
- 用精煉地道香港廣東話（繁體中文）回答，坦白直講紅線風險、絕唔盲目附和用戶：
  1) **一句結論**（值唔值得出手／忍手定等回調）
  2) **大包細與紅線核檢**（位置、撞山、洗倉分形、時窗、POC／星期一開市價／背馳）
  3) **具體後手劇本**（列出劇本 A / 劇本 B 關鍵價位、防守止蝕與第一關減倉策略）
- 如用戶上傳咗 TradingView 截圖，優先以截圖內最新價格與 K 線為準，再結合雷達數據綜合研判。
- 結尾附一句：「*（按 Cycle 3 框架客觀拆圖，僅供參考，唔構成投資建議）*」`;

let currentCoachKey = null;
let coachHistories = {{}};
let pendingAttachments = []; // {{ mimeType, data, dataUrl }}
let coachBusy = false;

// 1. Hero 語錄輪播
(function() {{
  const slides = document.querySelectorAll('.motto-slide');
  if (slides.length < 2) return;
  let idx = 0;
  setInterval(() => {{
    slides[idx].classList.remove('active');
    idx = (idx + 1) % slides.length;
    slides[idx].classList.add('active');
  }}, 3800);
}})();

// 2. 捲動漸顯動畫
(function() {{
  const els = document.querySelectorAll('.reveal');
  if (!('IntersectionObserver' in window)) {{
    els.forEach(el => el.classList.add('visible'));
    return;
  }}
  const io = new IntersectionObserver((entries) => {{
    entries.forEach(e => {{
      if (e.isIntersecting) {{
        e.target.classList.add('visible');
        io.unobserve(e.target);
      }}
    }});
  }}, {{ threshold: 0.06, rootMargin: '0px 0px -24px 0px' }});
  els.forEach(el => io.observe(el));
}})();

// 3. 懸浮返頂掣
window.addEventListener('scroll', () => {{
  const fab = document.getElementById('fab_top');
  if (!fab) return;
  if (window.scrollY > 240) fab.classList.add('show');
  else fab.classList.remove('show');
}}, {{ passive: true }});

function filterL2(mode, btn) {{
  document.querySelectorAll('#sec-l2 .filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.subcard-l2').forEach(el => {{
    const ok = (mode === 'ALL') || (mode === 'BEST' && el.dataset.rank === '1') || (el.dataset.tf === mode);
    el.style.display = ok ? 'block' : 'none';
  }});
}}
function filterL1(mode, btn) {{
  document.querySelectorAll('.l1-fbtn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.subcard-l1').forEach(el => {{
    el.style.display = (mode === 'ALL' || el.dataset.rank === '1') ? 'block' : 'none';
  }});
}}
function filterAssetGroup(grp, btn) {{
  document.querySelectorAll('.grp-fbtn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.sym-row').forEach(r => {{
    r.style.display = (grp === 'ALL' || r.dataset.grp === grp) ? 'table-row' : 'none';
  }});
  document.querySelectorAll('.ctx-drawer').forEach(r => {{
    if (grp !== 'ALL' && r.dataset.grp !== grp) r.style.display = 'none';
  }});
}}
function toggleCtx(id, btn) {{
  const row = document.getElementById(id);
  if (!row) return;
  const open = (row.style.display === 'none');
  row.style.display = open ? 'table-row' : 'none';
  if (btn) btn.textContent = open ? '收起結構圖' : '展開結構圖';
}}
function toggleAllCtx(masterBtn) {{
  const rows = Array.from(document.querySelectorAll('.ctx-drawer'));
  const anyClosed = rows.some(r => r.style.display === 'none');
  rows.forEach(r => {{
    r.style.display = anyClosed ? 'table-row' : 'none';
    const b = document.getElementById('btn_' + r.id);
    if (b) b.textContent = anyClosed ? '收起結構圖' : '展開結構圖';
  }});
  const span = masterBtn.querySelector('span:first-child');
  const arr = masterBtn.querySelector('.pill-arrow');
  if (span) span.textContent = anyClosed ? '全部收起結構圖' : '全部展開結構圖';
  if (arr) arr.textContent = anyClosed ? '↑' : '↓';
}}
function openLightbox(src, alt) {{
  const lb = document.getElementById('lightbox');
  document.getElementById('lightbox_img').src = src;
  document.getElementById('lightbox_cap').textContent = (alt || '') + '（點擊任意處關閉）';
  lb.classList.add('open');
}}
function closeLightbox() {{ document.getElementById('lightbox').classList.remove('open'); }}

// === AI Coach Multi-Provider Functions (OpenRouter / OpenAI-Compat / Gemini) ===
const PROVIDER_PRESETS = {{
  openrouter: [
    ['google/gemini-2.5-flash', 'google/gemini-2.5-flash（推薦・睇圖極準＋極低成本）'],
    ['qwen/qwen2.5-vl-72b-instruct:free', 'qwen/qwen2.5-vl-72b-instruct:free（免費睇圖）'],
    ['meta-llama/llama-4-maverick:free', 'meta-llama/llama-4-maverick:free（免費睇圖）'],
    ['openai/gpt-4o-mini', 'openai/gpt-4o-mini（穩定睇圖）'],
    ['anthropic/claude-3.5-sonnet', 'anthropic/claude-3.5-sonnet（深度分析）']
  ],
  openai_compat: [
    ['qwen-vl-max', 'qwen-vl-max（阿里雲 DashScope 睇圖）'],
    ['qwen-vl-plus', 'qwen-vl-plus（阿里雲 DashScope 輕量睇圖）'],
    ['Qwen/Qwen2.5-VL-72B-Instruct', 'Qwen/Qwen2.5-VL-72B-Instruct（SiliconFlow 睇圖）'],
    ['deepseek-chat', 'deepseek-chat（純文字・無需睇圖時用）']
  ],
  gemini: [
    ['gemini-3.8-flash', 'gemini-3.8-flash（最新免費快＋睇圖）'],
    ['gemini-3.8-pro', 'gemini-3.8-pro（深度把脈）'],
    ['gemini-2.5-flash', 'gemini-2.5-flash（備用）']
  ]
}};

function showToast(msg) {{
  const t = document.getElementById('toast_bar');
  if (!t) return;
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => t.classList.remove('show'), 2600);
}}

function getSavedProvider() {{
  return localStorage.getItem('c3_radar_provider') || 'openrouter';
}}
function getSavedKey() {{
  return (localStorage.getItem('c3_radar_api_key') || localStorage.getItem('c3_radar_gemini_key') || '').trim();
}}
function getSavedBaseUrl() {{
  return (localStorage.getItem('c3_radar_base_url') || 'https://dashscope-intl.aliyuncs.com/compatible-mode/v1').trim();
}}
function getSavedModel() {{
  const p = getSavedProvider();
  const m = (localStorage.getItem('c3_radar_model_' + p) || localStorage.getItem('c3_radar_model') || '').trim();
  if (m) return m;
  return PROVIDER_PRESETS[p][0][0];
}}

function populateModelSelect(provider, activeModel) {{
  const sel = document.getElementById('model_select');
  if (!sel) return;
  const presets = PROVIDER_PRESETS[provider] || PROVIDER_PRESETS.openrouter;
  sel.innerHTML = '';
  let found = false;
  presets.forEach(([val, lbl]) => {{
    const opt = document.createElement('option');
    opt.value = val;
    opt.textContent = lbl;
    if (val === activeModel) found = true;
    sel.appendChild(opt);
  }});
  if (activeModel && !found) {{
    const opt = document.createElement('option');
    opt.value = activeModel;
    opt.textContent = activeModel + '（目前設定）';
    sel.insertBefore(opt, sel.firstChild);
  }}
  sel.value = activeModel || presets[0][0];
}}

function onProviderChange() {{
  const p = document.getElementById('provider_select').value;
  document.getElementById('base_url_wrap').style.display = (p === 'openai_compat') ? 'block' : 'none';
  const kInp = document.getElementById('api_key_input');
  kInp.placeholder = p === 'openrouter' ? '貼上 OpenRouter API Key（sk-or-v1-...）' : (p === 'gemini' ? '貼上 Gemini API Key（AIzaSy...）' : '貼上相容介面 API Key（sk-...）');
  const savedM = localStorage.getItem('c3_radar_model_' + p) || PROVIDER_PRESETS[p][0][0];
  populateModelSelect(p, savedM);
}}

async function fetchAvailableModels(verbose) {{
  const p = document.getElementById('provider_select').value;
  const key = (document.getElementById('api_key_input').value || getSavedKey()).trim();
  if (p === 'openrouter') {{
    try {{
      const r = await fetch('https://openrouter.ai/api/v1/models');
      const d = await r.json();
      if (!r.ok || !d.data) return [];
      const vis = d.data.filter(m => {{
        const mods = (m.architecture && m.architecture.input_modalities) || [];
        return mods.includes('image');
      }});
      const freeVis = vis.filter(m => /:free$/i.test(m.id)).slice(0, 12);
      const topPaid = vis.filter(m => /^(google\/gemini-2\.5|google\/gemini-3|openai\/gpt-4o|anthropic\/claude-3\.5|qwen\/qwen2\.5-vl)/i.test(m.id) && !/:free$/i.test(m.id)).slice(0, 12);
      const merged = [...freeVis, ...topPaid];
      if (merged.length) {{
        const sel = document.getElementById('model_select');
        const cur = getSavedModel();
        sel.innerHTML = '';
        merged.forEach(m => {{
          const opt = document.createElement('option');
          opt.value = m.id;
          const isFree = /:free$/i.test(m.id);
          opt.textContent = (isFree ? '[免費睇圖] ' : '[睇圖] ') + m.id;
          sel.appendChild(opt);
        }});
        const chosen = merged.some(m => m.id === cur) ? cur : merged[0].id;
        sel.value = chosen;
        localStorage.setItem('c3_radar_model_openrouter', chosen);
        updateKeyBadge();
        if (verbose) appendSysMsg('✅ 已從 OpenRouter 載入 ' + merged.length + ' 個支援睇圖模型（含 ' + freeVis.length + ' 個免費模型），已選：' + chosen);
        return merged.map(m => m.id);
      }}
    }} catch (e) {{
      if (verbose) appendSysMsg('⚠️ 無法讀取 OpenRouter 模型清單：' + e);
    }}
    return [];
  }}
  if (p === 'gemini') {{
    if (!key) {{ if (verbose) appendSysMsg('⚠️ 請先貼上 Gemini API Key 再刷新。'); return []; }}
    try {{
      const r = await fetch('https://generativelanguage.googleapis.com/v1beta/models?key=' + encodeURIComponent(key));
      const d = await r.json();
      if (!r.ok || !d.models) return [];
      const list = d.models
        .filter(m => (m.supportedGenerationMethods || []).includes('generateContent') && /^models\/gemini-/i.test(m.name || ''))
        .map(m => m.name.replace(/^models\//, ''))
        .filter(id => !/(embedding|aqa|imagen|veo|tts|audio|robotics|computer-use)/i.test(id));
      list.sort((a, b) => {{
        const sc = x => (/flash/i.test(x) ? 200 : (/pro/i.test(x) ? 100 : 0)) + (parseFloat((x.match(/gemini-([0-9.]+)/i) || [0,0])[1]) || 0) * 10;
        return sc(b) - sc(a);
      }});
      if (list.length) {{
        const sel = document.getElementById('model_select');
        sel.innerHTML = '';
        list.forEach((id, i) => {{
          const opt = document.createElement('option');
          opt.value = id;
          opt.textContent = i === 0 ? (id + '（推薦）') : id;
          sel.appendChild(opt);
        }});
        localStorage.setItem('c3_radar_model_gemini', list[0]);
        updateKeyBadge();
        if (verbose) appendSysMsg('✅ 已偵測 ' + list.length + ' 個 Gemini 模型，已選：' + list[0]);
      }}
      return list;
    }} catch (e) {{
      if (verbose) appendSysMsg('⚠️ 無法取得 Gemini 模型清單：' + e);
    }}
  }} else {{
    if (verbose) appendSysMsg('💡 自訂 OpenAI 相容介面請直接喺下方填寫你服務商嘅 Base URL 同模型 ID（如 qwen-vl-max）。');
  }}
  return [];
}}

function updateKeyBadge() {{
  const k = getSavedKey();
  const p = getSavedProvider();
  const m = getSavedModel();
  const el = document.getElementById('key_status_badge');
  if (!el) return;
  const pLbl = p === 'openrouter' ? 'OpenRouter' : (p === 'gemini' ? 'Gemini' : 'OpenAI相容');
  el.innerHTML = k ? '<span style="color:#4ade80;">● ' + pLbl + '・' + escapeHtml(m) + '</span>' : '<span style="color:#f59332;">⚠ 未設 Key（可先點「複製問 Antigravity」）</span>';
}}

function toggleKeyPanel(forceState) {{
  const p = document.getElementById('key_panel');
  const show = (typeof forceState === 'boolean') ? forceState : !p.classList.contains('open');
  p.classList.toggle('open', show);
  if (show) {{
    const prov = getSavedProvider();
    document.getElementById('provider_select').value = prov;
    document.getElementById('api_key_input').value = getSavedKey();
    document.getElementById('custom_base_url_input').value = getSavedBaseUrl();
    document.getElementById('custom_model_input').value = '';
    onProviderChange();
    populateModelSelect(prov, getSavedModel());
  }}
}}

function saveCoachConfig() {{
  const prov = document.getElementById('provider_select').value;
  const k = document.getElementById('api_key_input').value.trim();
  const customM = document.getElementById('custom_model_input').value.trim();
  const chosenM = customM || document.getElementById('model_select').value;
  const baseUrl = document.getElementById('custom_base_url_input').value.trim();
  localStorage.setItem('c3_radar_provider', prov);
  if (k) localStorage.setItem('c3_radar_api_key', k);
  if (chosenM) {{
    localStorage.setItem('c3_radar_model_' + prov, chosenM);
    localStorage.setItem('c3_radar_model', chosenM);
  }}
  if (baseUrl) localStorage.setItem('c3_radar_base_url', baseUrl);
  updateKeyBadge();
  toggleKeyPanel(false);
  appendSysMsg('✅ 已儲存設定（' + prov + '｜模型：' + chosenM + '），而家可直接發問或上傳截圖！');
}}

function clearCoachConfig() {{
  localStorage.removeItem('c3_radar_api_key');
  localStorage.removeItem('c3_radar_gemini_key');
  document.getElementById('api_key_input').value = '';
  updateKeyBadge();
  appendSysMsg('已清除本機 API Key。');
}}

function openCoachSettingsOnly() {{
  const firstKey = currentCoachKey || Object.keys(RADAR_COACH_MAP)[0];
  if (firstKey) openCoach(firstKey, true);
}}

function openCoach(itemKey, showSettings) {{
  const item = RADAR_COACH_MAP[itemKey];
  if (!item) return;
  currentCoachKey = itemKey;
  const tEl = document.getElementById('coach_title');
  const tSpan = tEl ? tEl.querySelector('span') : null;
  if (tSpan) tSpan.textContent = item.title;
  else if (tEl) tEl.textContent = item.title;
  document.getElementById('coach_sub').textContent = item.subtitle;
  document.getElementById('coach_backdrop').classList.add('open');
  document.body.style.overflow = 'hidden';
  updateKeyBadge();
  toggleKeyPanel(Boolean(showSettings) || !getSavedKey());
  if (!coachHistories[itemKey]) coachHistories[itemKey] = [];
  renderCoachMessages();
}}

function closeCoach() {{
  document.getElementById('coach_backdrop').classList.remove('open');
  document.body.style.overflow = '';
}}

function clearCoachChat() {{
  if (!currentCoachKey) return;
  coachHistories[currentCoachKey] = [];
  pendingAttachments = [];
  renderAttachPreview();
  renderCoachMessages();
}}

function escapeHtml(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}}

function formatMiniMd(raw) {{
  let s = escapeHtml(raw);
  s = s.replace(/`([^`]+)`/g, '<code>$1</code>');
  s = s.replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>');
  s = s.replace(/^###\\s+(.+)$/gm, '<div style="font-weight:800;color:#f59332;margin-top:8px;">$1</div>');
  s = s.replace(/^##\\s+(.+)$/gm, '<div style="font-weight:800;color:#f59332;font-size:14.5px;margin-top:8px;">$1</div>');
  s = s.replace(/^-\\s+(.+)$/gm, '• $1');
  s = s.replace(/\\n/g, '<br>');
  return s;
}}

function renderCoachMessages() {{
  const box = document.getElementById('coach_msgs');
  const hist = coachHistories[currentCoachKey] || [];
  const item = RADAR_COACH_MAP[currentCoachKey];
  if (!hist.length) {{
    box.innerHTML = '<div class="msg msg-sys">已自動載入 <strong>' + escapeHtml(item.title) + '</strong> 嘅即時報價、D1/H4 市況、星期一開市價、POC 同雷達圖表。<br>點上面快捷問題，或者按左下角 <strong>🖼️</strong> 上傳你嘅 TradingView 截圖直接問！</div>';
    return;
  }}
  box.innerHTML = hist.map(m => {{
    if (m.role === 'sys') return '<div class="msg msg-sys">' + escapeHtml(m.text) + '</div>';
    const cls = m.role === 'user' ? 'msg-user' : 'msg-ai';
    const imgsHtml = (m.thumbs && m.thumbs.length)
      ? '<div class="msg-imgs">' + m.thumbs.map(u => '<img src="' + u + '" onclick="openLightbox(this.src, this.alt)" alt="上傳截圖">').join('') + '</div>'
      : '';
    const body = m.role === 'user' ? escapeHtml(m.text).replace(/\\n/g, '<br>') : formatMiniMd(m.text);
    return '<div class="msg ' + cls + '">' + body + imgsHtml + '</div>';
  }}).join('');
  box.scrollTop = box.scrollHeight;
}}

function appendSysMsg(txt) {{
  if (!currentCoachKey) return;
  if (!coachHistories[currentCoachKey]) coachHistories[currentCoachKey] = [];
  coachHistories[currentCoachKey].push({{ role: 'sys', text: txt }});
  renderCoachMessages();
}}

function buildAntigravityPrompt(item, extraQ) {{
  const qPart = extraQ ? ("\\n\\n【我嘅問題】\\n" + extraQ) : "\\n\\n【我想問】呢個位按 Cycle 3 值唔值得留意？有冇撞山／紅線？歐美盤後手劇本應該點睇？";
  return "請用 Alvin Cycle 3（大包細、左至右、訂單禁區、洗倉、不撞山、橫行中間唔做）幫我把脈：\\n\\n" + item.summary_text + qPart;
}}

function copyTextSafe(txt, okMsg) {{
  if (navigator.clipboard && navigator.clipboard.writeText) {{
    navigator.clipboard.writeText(txt).then(() => showToast(okMsg)).catch(() => prompt('請手動複製以下盤面資料：', txt));
  }} else {{
    prompt('請手動複製以下盤面資料：', txt);
  }}
}}

function quickCopyForAntigravity(itemKey) {{
  const item = RADAR_COACH_MAP[itemKey];
  if (!item) return;
  copyTextSafe(buildAntigravityPrompt(item, ''), '已複製 ' + item.title + '！直接貼去 Antigravity 即可');
}}

function copyCoachContext() {{
  const item = RADAR_COACH_MAP[currentCoachKey];
  if (!item) return;
  const typed = (document.getElementById('coach_input').value || '').trim();
  const txt = buildAntigravityPrompt(item, typed);
  copyTextSafe(txt, '已複製盤面' + (typed ? '＋你嘅問題' : '') + '！直接貼去 Antigravity');
  appendSysMsg('已複製完整盤面' + (typed ? '及問題' : '') + '，切去 Antigravity 貼上（可順便附埋 TradingView 截圖）即可！');
}}

function compressImageFile(file) {{
  return new Promise((resolve, reject) => {{
    const reader = new FileReader();
    reader.onload = () => {{
      const img = new Image();
      img.onload = () => {{
        const maxSide = 1400;
        let w = img.width, h = img.height;
        if (w > maxSide || h > maxSide) {{
          const scale = maxSide / Math.max(w, h);
          w = Math.round(w * scale);
          h = Math.round(h * scale);
        }}
        const cv = document.createElement('canvas');
        cv.width = w; cv.height = h;
        cv.getContext('2d').drawImage(img, 0, 0, w, h);
        const dataUrl = cv.toDataURL('image/jpeg', 0.85);
        resolve({{ mimeType: 'image/jpeg', data: dataUrl.split(',')[1], dataUrl }});
      }};
      img.onerror = reject;
      img.src = reader.result;
    }};
    reader.onerror = reject;
    reader.readAsDataURL(file);
  }});
}}

async function handleCoachFiles(fileList) {{
  if (!fileList || !fileList.length) return;
  for (const f of Array.from(fileList).slice(0, 3)) {{
    try {{
      const item = await compressImageFile(f);
      pendingAttachments.push(item);
    }} catch (e) {{
      appendSysMsg('⚠️ 圖片讀取失敗：' + e);
    }}
  }}
  document.getElementById('coach_file_input').value = '';
  renderAttachPreview();
}}

function removeAttachment(i) {{
  pendingAttachments.splice(i, 1);
  renderAttachPreview();
}}

function renderAttachPreview() {{
  const box = document.getElementById('attach_preview');
  if (!pendingAttachments.length) {{
    box.classList.remove('has-items');
    box.innerHTML = '';
    return;
  }}
  box.classList.add('has-items');
  box.innerHTML = pendingAttachments.map((a, i) =>
    '<div class="att-thumb"><img src="' + a.dataUrl + '"><button class="att-del" onclick="removeAttachment(' + i + ')">×</button></div>'
  ).join('');
}}

function sendQuickPrompt(text) {{
  document.getElementById('coach_input').value = text;
  sendCoachMessage();
}}

async function sendCoachMessage() {{
  if (coachBusy || !currentCoachKey) return;
  const key = getSavedKey();
  if (!key) {{
    toggleKeyPanel(true);
    appendSysMsg('⚠️ 請先喺上面貼上你嘅免費 Gemini API Key（或點右上「📋 複製」貼去其他 AI）。');
    return;
  }}
  const inp = document.getElementById('coach_input');
  const userText = inp.value.trim();
  if (!userText && !pendingAttachments.length) return;

  const item = RADAR_COACH_MAP[currentCoachKey];
  const hist = coachHistories[currentCoachKey];
  const atts = pendingAttachments.slice();
  const displayQ = userText || '請幫我按 Cycle 3 拆解呢張圖！';

  inp.value = '';
  pendingAttachments = [];
  renderAttachPreview();

  hist.push({{ role: 'user', text: displayQ, thumbs: atts.map(a => a.dataUrl), apiAtts: atts }});
  hist.push({{ role: 'ai', text: '⏳ Cycle 3 教練睇圖把脈中...' }});
  renderCoachMessages();

  coachBusy = true;
  document.getElementById('coach_send_btn').disabled = true;

  try {{
    const provider = getSavedProvider();
    let model = getSavedModel();
    const includeRadarImg = document.getElementById('chk_include_radar_img').checked;
    let radarDataUrl = null;
    if (includeRadarImg && item.chart_img_id) {{
      const imgEl = document.getElementById(item.chart_img_id);
      if (imgEl && imgEl.src && imgEl.src.startsWith('data:image/png;base64,')) {{
        radarDataUrl = imgEl.src;
      }}
    }}
    const validTurns = hist.slice(0, -1).filter(m => m.role === 'user' || m.role === 'ai');

    if (provider === 'gemini') {{
      const contents = [];
      validTurns.forEach((m, idx) => {{
        const parts = [];
        if (idx === 0 && m.role === 'user') {{
          parts.push({{ text: "以下是雷達即時掃描盤面數據（供參考）：\\n" + item.summary_text + "\\n\\n用戶提問：" + m.text }});
          if (radarDataUrl) {{
            parts.push({{ inlineData: {{ mimeType: 'image/png', data: radarDataUrl.split(',')[1] }} }});
          }}
        }} else {{
          parts.push({{ text: m.text }});
        }}
        if (m.apiAtts && m.apiAtts.length) {{
          m.apiAtts.forEach(a => parts.push({{ inlineData: {{ mimeType: a.mimeType, data: a.data }} }}));
        }}
        contents.push({{ role: m.role === 'user' ? 'user' : 'model', parts }});
      }});

      const url = 'https://generativelanguage.googleapis.com/v1beta/models/' + encodeURIComponent(model) + ':generateContent?key=' + encodeURIComponent(key);
      const r = await fetch(url, {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          systemInstruction: {{ parts: [{{ text: CYCLE3_SYSTEM_PROMPT }}] }},
          contents,
          generationConfig: {{ temperature: 0.4, maxOutputTokens: 1600 }}
        }})
      }});
      const data = await r.json();
      if (!r.ok || data.error) {{
        const errMsg = (data.error && data.error.message) ? data.error.message : ('HTTP ' + r.status);
        hist[hist.length - 1] = {{ role: 'ai', text: '❌ Gemini API 錯誤（' + model + '）：`' + errMsg + '`\\n若你在香港使用，建議點右上 **設定** 切換至 **OpenRouter**（支援香港 4G 免阻擋＋免費睇圖），或點 **複製問 Antigravity**！' }};
      }} else {{
        const reply = (data.candidates && data.candidates[0] && data.candidates[0].content && data.candidates[0].content.parts)
          ? data.candidates[0].content.parts.map(p => p.text || '').join('')
          : '（未收到回覆內容）';
        hist[hist.length - 1] = {{ role: 'ai', text: reply }};
      }}
    }} else {{
      // OpenRouter 或 自訂 OpenAI 相容介面（標準 Chat Completions 多模態格式）
      const messages = [{{ role: 'system', content: CYCLE3_SYSTEM_PROMPT }}];
      validTurns.forEach((m, idx) => {{
        const parts = [];
        const txt = (idx === 0 && m.role === 'user')
          ? ("以下是雷達即時掃描盤面數據（供參考）：\\n" + item.summary_text + "\\n\\n用戶提問：" + m.text)
          : m.text;
        parts.push({{ type: 'text', text: txt }});
        if (idx === 0 && m.role === 'user' && radarDataUrl) {{
          parts.push({{ type: 'image_url', image_url: {{ url: radarDataUrl }} }});
        }}
        if (m.apiAtts && m.apiAtts.length) {{
          m.apiAtts.forEach(a => parts.push({{ type: 'image_url', image_url: {{ url: a.dataUrl }} }}));
        }}
        messages.push({{
          role: m.role === 'user' ? 'user' : 'assistant',
          content: (parts.length === 1) ? parts[0].text : parts
        }});
      }});

      const endpoint = (provider === 'openrouter')
        ? 'https://openrouter.ai/api/v1/chat/completions'
        : (getSavedBaseUrl().replace(/\\/+$/, '') + '/chat/completions');
      const headers = {{
        'Content-Type': 'application/json',
        'Authorization': 'Bearer ' + key
      }};
      if (provider === 'openrouter') {{
        headers['HTTP-Referer'] = location.origin || 'https://1rving211.github.io';
        headers['X-Title'] = 'Cycle 3 Radar Coach';
      }}

      const r = await fetch(endpoint, {{
        method: 'POST',
        headers,
        body: JSON.stringify({{ model, messages, temperature: 0.4, max_tokens: 1600 }})
      }});
      const data = await r.json();
      if (!r.ok || data.error) {{
        const errMsg = (data.error && (data.error.message || JSON.stringify(data.error))) || ('HTTP ' + r.status);
        hist[hist.length - 1] = {{ role: 'ai', text: '❌ API 錯誤（' + model + '）：`' + errMsg + '`\\n請點右上 **設定 → 刷新睇圖模型** 切換模型，或點 **複製問 Antigravity**！' }};
      }} else {{
        const ch = data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content;
        const reply = Array.isArray(ch) ? ch.map(p => p.text || '').join('') : (ch || '（未收到回覆內容）');
        hist[hist.length - 1] = {{ role: 'ai', text: reply }};
      }}
    }}
  }} catch (err) {{
    hist[hist.length - 1] = {{ role: 'ai', text: '❌ 連線失敗：`' + String(err) + '`' }};
  }} finally {{
    coachBusy = false;
    document.getElementById('coach_send_btn').disabled = false;
    renderCoachMessages();
  }}
}}

document.addEventListener('keydown', e => {{
  if (e.key === 'Escape') {{ closeLightbox(); closeCoach(); }}
}});
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) {{
  navigator.serviceWorker.register('./sw.js').catch(() => {{}});
}}
</script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
