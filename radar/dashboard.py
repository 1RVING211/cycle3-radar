#!/usr/bin/env python3
"""
radar/dashboard.py — Cycle 3 盤口＋市況共鳴雷達戰情室（參考 aimenzone.com 視覺設計系統）
特色：
  - 深黑／暖炭啡質感底色（#0a0a0a / #1a1311 / #241b18）＋ 招牌暖橙強調色（#f59332）＋ 粉紅圓形序號（#e94b8a）
  - 動態 Hero 輪播語錄（Read the Story / 散戶求預測，頂尖談順應 / 務實地浪漫）＋ 手繪墨圈動態徽章
  - 編號式模組卡片（01–04）、橙色核心摘要橫幅、捲動漸顯動畫、右下角橙色懸浮返頂掣
  - 所有圖表以 Base64 內嵌，100% 手機友善＋點圖全螢幕放大＋PWA 安裝支援
"""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from radar.analyzer import RadarSignal, SymbolContext
from radar.config import DASHBOARD_HTML, HKT_TZ, TIER_LABEL_ZH, ensure_radar_dirs, fmt_px

WEEKDAY_ZH = {"Mon": "週一", "Tue": "週二", "Wed": "週三", "Thu": "週四", "Fri": "週五", "Sat": "週六", "Sun": "週日"}

# 簡約幾何雙峰＋暖橙菱心徽章（呼應課程風格，純原創輕量向量 SVG）
LOGO_SVG_SM = """<svg class="brand-svg" viewBox="0 0 64 48" width="38" height="28" aria-hidden="true">
  <path d="M8 10 L24 38 M24 10 L8 38 M40 10 L56 38 M56 10 L40 38" stroke="#ffffff" stroke-width="5.2" stroke-linecap="round"/>
  <path d="M18 10 L32 34 L46 10" fill="none" stroke="#ffffff" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round" opacity="0.9"/>
  <polygon points="32,12 41,24 32,36 23,24" fill="#f59332"/>
</svg>"""

HERO_EMBLEM_SVG = """<svg class="hero-svg" viewBox="0 0 240 240" width="210" height="210" aria-hidden="true">
  <!-- 旋轉幾何方框 -->
  <rect class="emblem-square" x="42" y="42" width="156" height="156" rx="4" fill="none" stroke="rgba(255,255,255,0.28)" stroke-width="4.5" transform="rotate(-11 120 120)"/>
  <!-- 動態手繪白墨圓環（進場與循環描繪動畫） -->
  <circle class="emblem-brush-outer" cx="120" cy="120" r="90" fill="none" stroke="#ffffff" stroke-width="9" stroke-linecap="round" stroke-dasharray="565" stroke-dashoffset="565" opacity="0.92"/>
  <circle class="emblem-brush-inner" cx="120" cy="120" r="82" fill="none" stroke="rgba(255,255,255,0.45)" stroke-width="3.5" stroke-linecap="round" stroke-dasharray="480 35" stroke-dashoffset="515"/>
  <!-- 中央深色底圓 -->
  <circle cx="120" cy="120" r="66" fill="#14100e" stroke="rgba(245,147,50,0.22)" stroke-width="1.5"/>
  <!-- 幾何主徽章 + 橙色菱心 -->
  <g transform="translate(66,78) scale(1.7)">
    <path d="M8 10 L24 38 M24 10 L8 38 M40 10 L56 38 M56 10 L40 38" stroke="#ffffff" stroke-width="4.8" stroke-linecap="round"/>
    <path d="M18 10 L32 34 L46 10" fill="none" stroke="#ffffff" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round" opacity="0.92"/>
    <polygon class="emblem-diamond" points="32,11 41.5,24 32,37 22.5,24" fill="#f59332"/>
  </g>
</svg>"""


def _badge(text: str, cls: str) -> str:
    return f'<span class="badge {cls}">{html.escape(text)}</span>'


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


def _status_badge(st: str) -> str:
    if st.startswith("可執行") or st.startswith("執行"):
        return _badge(st, "b-danger")
    if st.startswith("預警"):
        return _badge(st, "b-orange")
    return _badge("觀望中", "b-muted")


def _embed_img_tag(img_path: Optional[str], alt_text: str) -> str:
    """將 PNG 直接轉為 Base64 Data URI 內嵌，確保任何瀏覽器／手機 App 100% 正常顯示。"""
    if not img_path:
        return '<div class="img-miss">（暫無圖表數據）</div>'
    p = Path(img_path)
    if not p.exists():
        return f'<div class="img-miss">（找不到圖檔：{html.escape(p.name)}）</div>'
    try:
        b64 = base64.b64encode(p.read_bytes()).decode("ascii")
        return (
            f'<img class="chart-img" src="data:image/png;base64,{b64}" '
            f'alt="{html.escape(alt_text)}" title="點擊放大檢視圖表" onclick="openLightbox(this.src, this.alt)">'
        )
    except Exception as e:
        return f'<div class="img-miss">（圖表載入失敗：{html.escape(str(e))}）</div>'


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
    n_head = html.escape(str(news_guard.get("headline", "")))

    # 1. 全品種大包細（Top-Down）市況總表
    matrix_rows: List[str] = []
    for c in contexts:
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
        ctx_img = _embed_img_tag(c.context_chart_path, f"{c.display_name} H1 市況結構圖")

        matrix_rows.append(
            f"""
            <tr>
              <td><strong>{html.escape(c.display_name)}</strong><br><span class="sub">{html.escape(c.asset_class)}</span></td>
              <td class="mono"><strong>{fmt_px(c.last_price, c.digits)}</strong><br><span class="sub">實時點差: {fmt_px(c.live_spread, c.digits)}</span></td>
              <td>{_d1_badge(c.d1_bias)}<br>{mtn_html}</td>
              <td>{_h4_badge(c)}</td>
              <td class="sub">{html.escape(c.mon_zone_label)}<br>星期一開市價: <span class="mono">{fmt_px(c.mon_open, c.digits)}</span></td>
              <td>{smt_html}</td>
              <td class="mono">{poc_html}</td>
              <td>{_status_badge(c.h1_status)}</td>
              <td>{_status_badge(c.m15_status)}</td>
              <td class="mono sub">H1: {lag_h1}<br>M15: {lag_m15}</td>
              <td>{btn_chart}</td>
            </tr>
            <tr id="ctx_{c.symbol}" class="ctx-drawer" style="display:none;">
              <td colspan="11" style="padding:14px 16px; background:#140e0c;">{ctx_img}</td>
            </tr>
            """
        )

    # 2. 可執行高共鳴靚位卡片（附 Aimenzone 招牌橙色摘要盒 + 粉紅圓形序號核對清單）
    l2_cards: List[str] = []
    for s in l2_signals:
        c = ctx_by_sym[s.symbol]
        d_cls = "b-green" if s.direction == +1 else "b-red"
        d_txt = "買升" if s.direction == +1 else "買跌"
        t_cls = "b-pink" if s.tier == "S" else ("b-orange" if s.tier == "A" else "b-gray")
        tier_zh = TIER_LABEL_ZH.get(s.tier, s.tier)
        c_cls = "b-green" if s.cost_status == "GREEN" else ("b-orange" if s.cost_status == "YELLOW" else "b-danger")
        c_zh = {"GREEN": "健康", "YELLOW": "偏高注意滑價", "RED": "過高建議放棄"}.get(s.cost_status, "")

        chart_img = _embed_img_tag(s.chart_path, f"{c.display_name} [{s.timeframe}] {s.engine_zh}")
        bkd_items = "".join(
            f'<div class="bkd-pill"><span>{html.escape(k)}</span><strong>+{v:.1f}</strong></div>'
            for k, v in s.score_breakdown.items()
        )
        en2_row = f"<tr><td>第二槍掛盤（60% 黃金比率 0.618）</td><td class='mono'><strong>{fmt_px(s.entry2_price, c.digits)}</strong></td></tr>" if s.entry2_price is not None else ""
        bm_row = f"<tr><td>前方對家的錢（藍線目標）</td><td class='mono' style='color:#60a5fa;font-weight:700'>{fmt_px(s.blue_money_target, c.digits)}</td></tr>" if s.blue_money_target is not None else ""

        l2_cards.append(
            f"""
            <div class="subcard subcard-l2 reveal" data-tf="{s.timeframe}">
              <div class="card-head">
                <div>
                  <span class="sym-title">{html.escape(c.display_name)}</span>
                  {_badge(f"週期 {s.timeframe}", "b-gray")}
                  {_badge(s.engine_zh, "b-orange")}
                  {_badge(d_txt, d_cls)}
                  {_badge(f"{tier_zh}・{s.score:.1f} / 12 分", t_cls)}
                  {_badge(f"點差成本 {s.cost_in_r:.3f}R ({c_zh})", c_cls)}
                </div>
                <div class="sub mono">觸發 K 線：{s.bar_time.strftime('%Y-%m-%d %H:%M HKT')}（{s.bars_ago} 根前）｜編號：{html.escape(s.signal_uid)}</div>
              </div>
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

    l2_html = "\n".join(l2_cards) if l2_cards else '<div class="empty-box">目前 H1 / M15 暫無剛觸發的可執行高共鳴靚位（請耐心等待歐美盤／恒指核心流動性時窗，寧缺毋濫；下方 <strong>02 把脈起手預警</strong> 可先開圖留意）。</div>'

    # 3. 把脈起手預警圖卡
    l1_cards: List[str] = []
    for s in l1_signals:
        c = ctx_by_sym[s.symbol]
        d_cls = "b-green" if s.direction == +1 else "b-red"
        d_txt = "傾向買升" if s.direction == +1 else "傾向買跌"
        chart_img = _embed_img_tag(s.chart_path, f"{c.display_name} [{s.timeframe}] {s.engine_zh}")
        l1_cards.append(
            f"""
            <div class="subcard subcard-l1 reveal">
              <div class="card-head">
                <div>
                  <span class="sym-title">{html.escape(c.display_name)}</span>
                  {_badge(f"週期 {s.timeframe}", "b-gray")}
                  {_badge(s.engine_zh, "b-orange")}
                  {_badge(d_txt, d_cls)}
                </div>
                <div class="sub mono">{s.bar_time.strftime('%m-%d %H:%M HKT')} ｜ 關鍵位 {html.escape(s.ref_label_zh)}：{fmt_px(s.ref_level, c.digits)}</div>
              </div>
              <div class="orange-callout orange-callout-sm">{html.escape(s.summary)}</div>
              {chart_img}
            </div>
            """
        )
    l1_html = "\n".join(l1_cards) if l1_cards else '<div class="empty-box">暫無把脈起手預警。你可以喺下方 <strong>03 市況總表</strong> 點擊任何品種嘅「展開結構圖」查看現時盤面。</div>'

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
  <link rel="manifest" href="manifest.webmanifest">
  <link rel="apple-touch-icon" href="icon-192.png">
  <link rel="icon" type="image/png" href="icon-192.png">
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

    /* === Sticky Pure-Black Top Navbar (aimenzone style) === */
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
      gap: 12px;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      text-decoration: none;
      color: #fff;
    }}
    .brand-txt {{
      display: flex;
      flex-direction: column;
      line-height: 1.15;
    }}
    .brand-txt strong {{ font-size: 14.5px; letter-spacing: 0.04em; color: #fff; }}
    .brand-txt span {{ font-size: 11px; color: var(--muted); }}
    .nav-actions {{ display: flex; align-items: center; gap: 10px; }}
    .pill-cta {{
      display: inline-flex;
      align-items: center;
      gap: 10px;
      padding: 5px 6px 5px 15px;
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
    .pill-cta:hover {{
      border-color: var(--orange);
      background: #1a1311;
      transform: translateY(-1px);
    }}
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

    /* === Animated Hero Section (aimenzone dot-canvas + rotating motto + brush ring) === */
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
    .motto-stage {{
      position: relative;
      min-height: 78px;
      margin-bottom: 12px;
    }}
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
    .motto-slide.active {{
      opacity: 1;
      transform: translateY(0);
      pointer-events: auto;
    }}
    .hero-sub {{
      margin: 0 0 18px;
      font-size: 13.5px;
      color: var(--text-soft);
      max-width: 680px;
    }}
    .hero-meta {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px 14px;
      align-items: center;
      font-size: 12px;
      color: var(--muted);
    }}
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

    /* Animated Brush-Stroke Emblem */
    .hero-emblem {{
      display: flex;
      justify-content: center;
      align-items: center;
    }}
    .emblem-brush-outer {{
      transform-origin: 120px 120px;
      animation: brushDraw 2.2s cubic-bezier(.25,.8,.25,1) forwards, slowSpin 26s linear 2.2s infinite;
    }}
    .emblem-brush-inner {{
      transform-origin: 120px 120px;
      animation: brushDrawInner 2.5s ease-out forwards, slowSpinRev 34s linear 2.5s infinite;
    }}
    .emblem-square {{
      transform-origin: 120px 120px;
      animation: floatSquare 7s ease-in-out infinite;
    }}
    .emblem-diamond {{
      animation: glowDiamond 3.6s ease-in-out infinite;
    }}
    @keyframes brushDraw {{
      0% {{ stroke-dashoffset: 565; }}
      100% {{ stroke-dashoffset: 48; }}
    }}
    @keyframes brushDrawInner {{
      0% {{ stroke-dashoffset: 515; }}
      100% {{ stroke-dashoffset: 0; }}
    }}
    @keyframes slowSpin {{
      from {{ transform: rotate(0deg); }}
      to {{ transform: rotate(360deg); }}
    }}
    @keyframes slowSpinRev {{
      from {{ transform: rotate(360deg); }}
      to {{ transform: rotate(0deg); }}
    }}
    @keyframes floatSquare {{
      0%, 100% {{ transform: rotate(-11deg) scale(1); }}
      50% {{ transform: rotate(-6deg) scale(1.03); }}
    }}
    @keyframes glowDiamond {{
      0%, 100% {{ filter: drop-shadow(0 0 3px rgba(245,147,50,0.4)); }}
      50% {{ filter: drop-shadow(0 0 11px rgba(245,147,50,0.95)); }}
    }}
    .hero-chevron {{
      text-align: center;
      padding-bottom: 10px;
      color: rgba(255,255,255,0.45);
      font-size: 18px;
      animation: bounceDown 2.2s ease-in-out infinite;
    }}
    @keyframes bounceDown {{
      0%, 100% {{ transform: translateY(0); opacity: 0.45; }}
      50% {{ transform: translateY(5px); opacity: 0.9; }}
    }}

    /* === Main Content Container === */
    .wrap {{
      max-width: 1380px;
      margin: 0 auto;
      padding: 20px 22px 68px;
    }}
    .sub {{ font-size: 12px; color: var(--muted); }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}

    /* News Banner */
    .news-banner {{
      padding: 13px 18px;
      border-radius: 14px;
      margin-bottom: 16px;
      font-weight: 600;
      font-size: 13.5px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
    }}
    .news-clear {{ background: #162a20; border: 1px solid #22c55e; color: #dcfce7; }}
    .news-caution {{ background: #38230c; border: 1px solid var(--orange); color: #ffedd5; }}
    .news-danger {{ background: #451212; border: 1px solid #ef4444; color: #fee2e2; }}

    /* KPI Strip */
    .kpi-strip {{
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      gap: 12px;
      margin-bottom: 24px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 14px 16px;
      transition: border-color 0.25s ease, transform 0.25s ease;
    }}
    .kpi:hover {{ border-color: var(--border-warm); transform: translateY(-2px); }}
    .kpi .k-lbl {{ font-size: 12px; color: var(--muted); }}
    .kpi .k-val {{ font-size: 22px; font-weight: 800; margin-top: 5px; color: #fff; }}

    /* === Aimenzone Signature Numbered Section Card (01 / 02 / 03 / 04) === */
    .sec-card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 20px;
      padding: 22px 22px 24px;
      margin-bottom: 24px;
      box-shadow: 0 10px 30px rgba(0, 0, 0, 0.28);
    }}
    .sec-top {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      flex-wrap: wrap;
      gap: 12px;
      padding-bottom: 14px;
      margin-bottom: 16px;
      border-bottom: 1px solid rgba(255,255,255,0.07);
    }}
    .sec-id-wrap {{
      display: flex;
      align-items: baseline;
      gap: 14px;
      flex-wrap: wrap;
    }}
    .sec-num {{
      font-size: 38px;
      font-weight: 900;
      line-height: 1;
      color: #ffffff;
      letter-spacing: -0.03em;
    }}
    .sec-titles h2 {{
      margin: 0;
      font-size: 18px;
      font-weight: 800;
      color: #ffffff;
    }}
    .sec-titles p {{
      margin: 3px 0 0;
      font-size: 12.5px;
      color: var(--muted);
    }}

    /* Signature Aimenzone Orange Summary Callout */
    .orange-callout {{
      background: var(--orange);
      color: #140f0d;
      font-weight: 700;
      font-size: 13.5px;
      line-height: 1.55;
      padding: 12px 15px;
      border-radius: 12px;
      margin: 10px 0 12px;
      box-shadow: 0 4px 16px rgba(245, 147, 50, 0.22);
    }}
    .orange-callout-sm {{
      font-size: 13px;
      padding: 10px 13px;
    }}

    /* Subcards (Signals) */
    .subcard {{
      background: var(--subcard);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 15px 16px;
      margin-bottom: 14px;
      transition: border-color 0.25s ease;
    }}
    .subcard:hover {{ border-color: var(--border-warm); }}
    .subcard-l2 {{ border-left: 4px solid var(--pink); }}
    .subcard-l1 {{ border-left: 4px solid var(--orange); }}
    .card-head {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 6px;
    }}
    .sym-title {{ font-size: 17px; font-weight: 800; margin-right: 6px; color: #fff; }}
    .bkd-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }}
    .bkd-pill {{
      background: var(--surface);
      border: 1px solid rgba(255,255,255,0.1);
      border-radius: 8px;
      padding: 3px 9px;
      font-size: 12px;
      display: flex;
      gap: 6px;
    }}
    .bkd-pill span {{ color: var(--muted); }}
    .bkd-pill strong {{ color: var(--orange); }}
    .card-grid {{ display: grid; grid-template-columns: 1.7fr 1fr; gap: 14px; align-items: start; }}
    @media (max-width: 1050px) {{ .card-grid {{ grid-template-columns: 1fr; }} }}
    .chart-img {{
      width: 100%;
      border-radius: 10px;
      border: 1px solid rgba(255,255,255,0.10);
      display: block;
      margin-top: 6px;
      cursor: zoom-in;
      transition: border-color 0.2s ease;
    }}
    .chart-img:hover {{ border-color: var(--orange); }}
    .img-miss {{ padding: 14px; background: var(--surface); border: 1px dashed rgba(255,255,255,0.18); border-radius: 10px; color: var(--muted); font-size: 12.5px; text-align: center; margin-top: 6px; }}

    /* Plan Box + Aimenzone Pink Numbered Checklist */
    .plan-box {{
      background: var(--surface);
      border: 1px solid rgba(255,255,255,0.08);
      border-radius: 14px;
      padding: 13px 15px;
    }}
    .plan-box h4 {{ margin: 0 0 8px; font-size: 13.5px; color: var(--orange); }}
    .mini-tbl {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-bottom: 14px; }}
    .mini-tbl td {{ padding: 6px 4px; border-bottom: 1px solid rgba(255,255,255,0.06); }}
    .mini-tbl td:last-child {{ text-align: right; }}
    .green {{ color: #4ade80; font-weight: 700; }}
    .red {{ color: #f87171; font-weight: 700; }}
    .chk-row {{
      display: flex;
      align-items: flex-start;
      gap: 8px;
      font-size: 12.5px;
      color: var(--text-soft);
      margin: 8px 0;
      cursor: pointer;
    }}
    .chk-row input {{ margin-top: 3px; accent-color: var(--pink); }}
    .pink-num {{
      flex-shrink: 0;
      width: 20px;
      height: 20px;
      border-radius: 50%;
      background: var(--pink);
      color: #ffffff;
      font-size: 11px;
      font-weight: 800;
      display: inline-flex;
      align-items: center;
      justify-content: center;
    }}

    /* Badges & Buttons */
    .badge {{ display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 11.5px; font-weight: 700; margin-right: 4px; white-space: nowrap; }}
    .b-green {{ background: rgba(34, 197, 94, 0.18); color: #86efac; border: 1px solid rgba(34, 197, 94, 0.35); }}
    .b-red {{ background: rgba(239, 68, 68, 0.18); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.35); }}
    .b-danger {{ background: #dc2626; color: #ffffff; }}
    .b-orange {{ background: rgba(245, 147, 50, 0.20); color: #fdba74; border: 1px solid rgba(245, 147, 50, 0.45); }}
    .b-pink {{ background: rgba(233, 75, 138, 0.22); color: #f9a8d4; border: 1px solid rgba(233, 75, 138, 0.45); }}
    .b-gray {{ background: rgba(255, 255, 255, 0.09); color: #e7e1de; }}
    .b-muted {{ background: rgba(255, 255, 255, 0.05); color: var(--muted); }}
    .muted {{ color: var(--muted); font-size: 12px; }}

    .mini-btn {{
      background: #140f0d;
      color: #ffffff;
      border: 1px solid rgba(245, 147, 50, 0.65);
      padding: 5px 11px;
      border-radius: 999px;
      cursor: pointer;
      font-size: 11.5px;
      font-weight: 700;
      transition: all 0.2s ease;
    }}
    .mini-btn:hover {{ background: var(--orange); color: #140f0d; border-color: var(--orange); }}

    .filter-bar {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
    .filter-btn {{
      background: var(--surface);
      color: var(--text-soft);
      border: 1px solid rgba(255,255,255,0.14);
      padding: 6px 14px;
      border-radius: 999px;
      cursor: pointer;
      font-size: 12.5px;
      font-weight: 600;
      transition: all 0.2s ease;
    }}
    .filter-btn.active {{ background: var(--orange); border-color: var(--orange); color: #140f0d; font-weight: 800; }}

    /* Tables */
    .tbl-scroll {{
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
      border-radius: 14px;
      border: 1px solid var(--border);
      background: var(--subcard);
    }}
    table.matrix {{ width: 100%; min-width: 860px; border-collapse: collapse; font-size: 13px; }}
    table.matrix th, table.matrix td {{ padding: 11px 10px; border-bottom: 1px solid rgba(255,255,255,0.06); text-align: left; vertical-align: middle; }}
    table.matrix th {{ background: #140f0d; color: var(--orange); font-size: 12px; font-weight: 700; letter-spacing: 0.02em; }}
    table.matrix tr:hover {{ background: rgba(245, 147, 50, 0.05); }}
    .row-hot {{ background: rgba(220, 38, 38, 0.20) !important; }}

    .l1-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 520px), 1fr)); gap: 14px; }}
    .empty-box {{
      background: var(--surface);
      border: 1px dashed rgba(245, 147, 50, 0.30);
      border-radius: 14px;
      padding: 20px;
      color: var(--muted);
      text-align: center;
      font-size: 13.5px;
    }}

    /* Scroll Reveal Animation */
    .reveal {{
      opacity: 0;
      transform: translateY(18px);
      transition: opacity 0.55s cubic-bezier(.22,.61,.36,1), transform 0.55s cubic-bezier(.22,.61,.36,1);
    }}
    .reveal.visible {{
      opacity: 1;
      transform: translateY(0);
    }}

    /* Floating Aimenzone Orange Back-to-Top Button */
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

    /* Lightbox */
    .lightbox {{ position: fixed; inset: 0; background: rgba(10, 8, 7, 0.95); display: none; align-items: center; justify-content: center; z-index: 9999; padding: 14px; cursor: zoom-out; }}
    .lightbox.open {{ display: flex; flex-direction: column; gap: 10px; }}
    .lightbox img {{ max-width: 98vw; max-height: 86vh; border-radius: 12px; border: 1px solid rgba(245,147,50,0.45); box-shadow: 0 20px 60px rgba(0,0,0,0.75); }}
    .lightbox-cap {{ color: var(--text-soft); font-size: 12.5px; text-align: center; }}

    .mobile-hint {{ display: none; font-size: 11.5px; color: var(--muted); margin-bottom: 8px; }}
    @media (max-width: 780px) {{
      .hero-inner {{ grid-template-columns: 1fr; padding: 24px 14px 14px; gap: 14px; text-align: left; }}
      .hero-emblem {{ order: -1; }}
      .hero-svg {{ width: 148px; height: 148px; }}
      .motto-stage {{ min-height: 66px; }}
      .kpi-strip {{ grid-template-columns: repeat(2, 1fr); gap: 8px; }}
      .wrap {{ padding: 14px 12px 64px; }}
      .sec-card {{ padding: 16px 13px 18px; border-radius: 16px; }}
      .sec-num {{ font-size: 30px; }}
      .sec-titles h2 {{ font-size: 16px; }}
      .subcard {{ padding: 12px; }}
      .sym-title {{ font-size: 15.5px; }}
      .mini-btn, .filter-btn {{ padding: 7px 12px; font-size: 12px; }}
      .mobile-hint {{ display: block; }}
      .navbar {{ padding: 8px 12px; }}
      .pill-cta {{ font-size: 11.5px; padding: 4px 5px 4px 12px; gap: 7px; }}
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
        維度二洗 M/W 洗倉撞盤（訂單禁區＋掛兩槍）＋ 維度一入市四式 3（窄幅旗形突破）｜DXY 貨幣背馳｜兜形單峰 POC｜紅星數據黑窗。
      </p>
      <div class="hero-meta">
        <span><span class="live-dot"></span><strong>{now_hkt}</strong></span>
        <span>｜模式：{mode_label}</span>
        <span>｜孖公仔單倉鎖：{{EURUSD, GBPUSD}} 最多 1 倉</span>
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
        <button class="filter-btn active" onclick="filterTF('ALL', this)">全部 ({len(l2_signals)})</button>
        <button class="filter-btn" onclick="filterTF('H1', this)">H1 長刀 ({sum(1 for x in l2_signals if x.timeframe=='H1')})</button>
        <button class="filter-btn" onclick="filterTF('M15', this)">M15 日內 ({sum(1 for x in l2_signals if x.timeframe=='M15')})</button>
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
          <p>已於圖表標出假突破洗倉針腳／窄幅旗面／對家藍線錢，提前開圖把脈等原生段破結構</p>
        </div>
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
          <p>點擊「展開結構圖」可直接查看任何品種 H1 圖表，點圖可全螢幕放大</p>
        </div>
      </div>
      <button class="pill-cta" id="btn_toggle_all" onclick="toggleAllCtx(this)">
        <span>全部展開結構圖</span>
        <span class="pill-arrow">↓</span>
      </button>
    </div>
    <div class="mobile-hint">👈 手機提示：表格可左右滑動；點擊任何圖表可全螢幕放大</div>
    <div class="tbl-scroll">
    <table class="matrix">
      <thead>
        <tr>
          <th>品種</th><th>最新報價／實時點差</th><th>D1 市場狀態與撞山</th><th>H4 市況與橫行位置</th>
          <th>星期一 06:00 有利區</th><th>DXY 貨幣背馳</th><th>前日兜形單峰 POC</th><th>H1 雷達狀態</th><th>M15 雷達狀態</th><th>數據延遲</th><th>結構圖</th>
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

<script>
// 1. Hero 語錄輪播動畫（仿 aimenzone.com）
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

// 2. 捲動漸顯動畫（IntersectionObserver）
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

// 3. 右下角橙色懸浮返頂掣
window.addEventListener('scroll', () => {{
  const fab = document.getElementById('fab_top');
  if (!fab) return;
  if (window.scrollY > 240) fab.classList.add('show');
  else fab.classList.remove('show');
}}, {{ passive: true }});

function filterTF(tf, btn) {{
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.subcard-l2').forEach(el => {{
    el.style.display = (tf === 'ALL' || el.dataset.tf === tf) ? 'block' : 'none';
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
function closeLightbox() {{
  document.getElementById('lightbox').classList.remove('open');
}}
document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeLightbox(); }});
if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost')) {{
  navigator.serviceWorker.register('./sw.js').catch(() => {{}});
}}
</script>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")
    return out_path
