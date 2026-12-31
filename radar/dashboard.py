#!/usr/bin/env python3
"""
radar/dashboard.py — 生成全繁體中文暗黑專業版單頁戰情室（./radar/output/radar_dashboard.html）
所有圖表以 Base64 內嵌至單一 HTML（杜絕 file:// 或預覽器無法顯示相對路徑圖片／瀏覽器快取舊圖問題），
並全程採用 Alvin Cycle 3 課程原裝用語（訂單禁區、原生段破結構、假突破洗倉、掛兩槍、黃金比率、對家藍線錢、兜形單峰 POC 等）。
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
        return _badge(f"橫行底 {pct_str}（底諗揸）", "b-cyan")
    if ctx.h4_zone_tag == "TOP_25":
        return _badge(f"橫行頂 {pct_str}（頂諗沽）", "b-amber")
    return _badge(f"橫行中間 {pct_str}（嚴禁出手）", "b-muted")


def _status_badge(st: str) -> str:
    if st.startswith("可執行") or st.startswith("執行"):
        return _badge(st, "b-danger")
    if st.startswith("預警"):
        return _badge(st, "b-amber")
    return _badge("觀望中", "b-muted")


def _embed_img_tag(img_path: Optional[str], alt_text: str) -> str:
    """將 PNG 直接轉為 Base64 Data URI 內嵌，確保任何瀏覽器／預覽視窗 100% 正常顯示。"""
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

    # 1. 全品種大包細（Top-Down）市況總表（內建點擊展開現時 H1 結構圖！）
    matrix_rows: List[str] = []
    for c in contexts:
        mtn_flags = []
        if c.mountain_long_warn:
            mtn_flags.append(_badge("前方撞山（D1 阻力區）", "b-amber"))
        if c.mountain_short_warn:
            mtn_flags.append(_badge("前方撞山（D1 支持區）", "b-amber"))
        mtn_html = " ".join(mtn_flags) if mtn_flags else '<span class="muted">空間暢通</span>'

        poc_html = f'{fmt_px(c.poc_price, c.digits)} {_badge("兜形單峰有效", "b-cyan")}' if c.poc_valid_single_peak else '<span class="muted">平緩/多峰無效</span>'
        smt_html = _badge(c.dxy_smt_note, "b-purple") if c.dxy_smt_note != "—" else '<span class="muted">—</span>'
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
              <td colspan="11" style="padding:12px 16px; background:#0d1526;">{ctx_img}</td>
            </tr>
            """
        )

    # 2. 可執行高共鳴部署卡片
    l2_cards: List[str] = []
    for s in l2_signals:
        c = ctx_by_sym[s.symbol]
        d_cls = "b-green" if s.direction == +1 else "b-red"
        d_txt = "買升" if s.direction == +1 else "買跌"
        t_cls = "b-purple" if s.tier == "S" else ("b-cyan" if s.tier == "A" else "b-amber")
        tier_zh = TIER_LABEL_ZH.get(s.tier, s.tier)
        c_cls = "b-green" if s.cost_status == "GREEN" else ("b-amber" if s.cost_status == "YELLOW" else "b-danger")
        c_zh = {"GREEN": "健康", "YELLOW": "偏高注意滑價", "RED": "過高建議放棄"}.get(s.cost_status, "")

        chart_img = _embed_img_tag(s.chart_path, f"{c.display_name} [{s.timeframe}] {s.engine_zh}")
        bkd_items = "".join(
            f'<div class="bkd-pill"><span>{html.escape(k)}</span><strong>+{v:.1f}</strong></div>'
            for k, v in s.score_breakdown.items()
        )
        en2_row = f"<tr><td>第二槍掛盤（60% 黃金比率 0.618）</td><td class='mono'><strong>{fmt_px(s.entry2_price, c.digits)}</strong></td></tr>" if s.entry2_price is not None else ""
        bm_row = f"<tr><td>前方對家的錢（藍線目標）</td><td class='mono' style='color:#60a5fa;font-weight:600'>{fmt_px(s.blue_money_target, c.digits)}</td></tr>" if s.blue_money_target is not None else ""

        l2_cards.append(
            f"""
            <div class="card card-l2" data-tf="{s.timeframe}">
              <div class="card-head">
                <div>
                  <span class="sym-title">{html.escape(c.display_name)}</span>
                  {_badge(f"週期 {s.timeframe}", "b-gray")}
                  {_badge(s.engine_zh, "b-cyan")}
                  {_badge(d_txt, d_cls)}
                  {_badge(f"{tier_zh}・{s.score:.1f} / 12 分", t_cls)}
                  {_badge(f"點差成本 {s.cost_in_r:.3f}R ({c_zh})", c_cls)}
                </div>
                <div class="sub mono">觸發 K 線：{s.bar_time.strftime('%Y-%m-%d %H:%M HKT')}（{s.bars_ago} 根前）｜編號：{html.escape(s.signal_uid)}</div>
              </div>
              <p class="summary">{html.escape(s.summary)}</p>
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
                    <label><input type="checkbox"> 1. 核對 W1/D1 大包細屬真正關鍵大位（避開橫行中間、不撞山）</label>
                    <label><input type="checkbox"> 2. 確認非宏觀突發新聞永久重定價（CPI/議息/戰事單邊急殺）</label>
                    <label><input type="checkbox"> 3. 觀察細圖觸碰訂單禁區夠乾脆（一掂即彈，非呆滯磨穿）</label>
                    <label><input type="checkbox"> 4. 遵守孖公仔單倉鎖（EURUSD／GBPUSD 最多開 1 倉）＋ 保持平靜裁判狀態</label>
                  </div>
                </div>
              </div>
            </div>
            """
        )

    l2_html = "\n".join(l2_cards) if l2_cards else '<div class="empty-box">目前 H1 / M15 暫無剛觸發的可執行高共鳴靚位（請耐心等待歐美盤／恒指核心流動性時窗，寧缺毋濫；下方可先留意把脈起手預警圖表）。</div>'

    # 3. 把脈起手預警圖卡（完整顯示標註圖表！）
    l1_cards: List[str] = []
    for s in l1_signals:
        c = ctx_by_sym[s.symbol]
        d_cls = "b-green" if s.direction == +1 else "b-red"
        d_txt = "傾向買升" if s.direction == +1 else "傾向買跌"
        chart_img = _embed_img_tag(s.chart_path, f"{c.display_name} [{s.timeframe}] {s.engine_zh}")
        l1_cards.append(
            f"""
            <div class="card card-l1">
              <div class="card-head">
                <div>
                  <span class="sym-title">{html.escape(c.display_name)}</span>
                  {_badge(f"週期 {s.timeframe}", "b-gray")}
                  {_badge(s.engine_zh, "b-amber")}
                  {_badge(d_txt, d_cls)}
                </div>
                <div class="sub mono">{s.bar_time.strftime('%m-%d %H:%M HKT')} ｜ 關鍵位 {html.escape(s.ref_label_zh)}：{fmt_px(s.ref_level, c.digits)}</div>
              </div>
              <p class="summary">{html.escape(s.summary)}</p>
              {chart_img}
            </div>
            """
        )
    l1_html = "\n".join(l1_cards) if l1_cards else '<div class="empty-box">暫無把脈起手預警。你可以喺下面市況總表點擊任何品種嘅「展開結構圖」查看現時盤面。</div>'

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
            f"<td>{_badge(ev['currency'], 'b-red')}</td><td><strong>{html.escape(ev['title'])}</strong></td>"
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
  <meta name="theme-color" content="#0b1120">
  <link rel="manifest" href="manifest.webmanifest">
  <link rel="apple-touch-icon" href="icon-192.png">
  <link rel="icon" type="image/png" href="icon-192.png">
  {refresh_meta}
  <title>Cycle 3 盤口＋市況共鳴雷達（H1 + M15 戰情室）</title>
  <style>
    :root {{ --bg:#0b1120; --panel:#111827; --card:#162032; --border:#1f2937; --text:#e5e7eb; --muted:#94a3b8; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; font-family: "Microsoft JhengHei", "Noto Sans TC", -apple-system, BlinkMacSystemFont, sans-serif; background:var(--bg); color:var(--text); line-height:1.5; }}
    .wrap {{ max-width: 1480px; margin: 0 auto; padding: 18px 22px 52px; }}
    .topbar {{ display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:14px; }}
    .topbar h1 {{ margin:0; font-size:21px; color:#f8fafc; }}
    .sub {{ font-size:12px; color:var(--muted); }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
    .news-banner {{ padding:12px 16px; border-radius:10px; margin-bottom:16px; font-weight:600; font-size:14px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; }}
    .news-clear {{ background:#064e3b; border:1px solid #10b981; color:#d1fae5; }}
    .news-caution {{ background:#78350f; border:1px solid #f59e0b; color:#fef3c7; }}
    .news-danger {{ background:#7f1d1d; border:1px solid #ef4444; color:#fee2e2; }}
    .kpi-strip {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap:10px; margin-bottom:18px; }}
    .kpi {{ background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }}
    .kpi .k-lbl {{ font-size:12px; color:var(--muted); }}
    .kpi .k-val {{ font-size:20px; font-weight:700; margin-top:4px; color:#f8fafc; }}
    .sec-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin:24px 0 10px; }}
    h2 {{ font-size:16.5px; margin:24px 0 10px; color:#f1f5f9; border-left:4px solid #38bdf8; padding-left:10px; }}
    .sec-head h2 {{ margin:0; }}
    table.matrix {{ width:100%; border-collapse:collapse; background:var(--panel); border-radius:10px; overflow:hidden; border:1px solid var(--border); font-size:13px; }}
    table.matrix th, table.matrix td {{ padding:10px 9px; border-bottom:1px solid var(--border); text-align:left; vertical-align:middle; }}
    table.matrix th {{ background:#1e293b; color:#cbd5e1; font-size:12px; }}
    table.matrix tr:hover {{ background:#182338; }}
    .row-hot {{ background:#3b1d1d !important; }}
    .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11.5px; font-weight:600; margin-right:4px; white-space:nowrap; }}
    .b-green {{ background:#065f46; color:#a7f3d0; }}
    .b-red {{ background:#7f1d1d; color:#fecaca; }}
    .b-danger {{ background:#dc2626; color:#ffffff; }}
    .b-amber {{ background:#78350f; color:#fde68a; }}
    .b-cyan {{ background:#155e75; color:#a5f3fc; }}
    .b-purple {{ background:#4c1d95; color:#ddd6fe; }}
    .b-gray {{ background:#334155; color:#e2e8f0; }}
    .b-muted {{ background:#1f2937; color:#94a3b8; }}
    .muted {{ color:var(--muted); font-size:12px; }}
    .mini-btn {{ background:#1e3a5f; color:#bae6fd; border:1px solid #0284c7; padding:4px 10px; border-radius:6px; cursor:pointer; font-size:11.5px; font-weight:600; }}
    .mini-btn:hover {{ background:#0284c7; color:#fff; }}
    .filter-bar {{ display:flex; gap:8px; margin-bottom:10px; }}
    .filter-btn {{ background:#1e293b; color:#e2e8f0; border:1px solid #334155; padding:5px 12px; border-radius:8px; cursor:pointer; font-size:12.5px; }}
    .filter-btn.active {{ background:#0284c7; border-color:#38bdf8; color:#fff; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px 16px; margin-bottom:16px; }}
    .card-l2 {{ border-left:4px solid #ef4444; }}
    .card-l1 {{ border-left:4px solid #f59e0b; }}
    .card-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:6px; }}
    .sym-title {{ font-size:17px; font-weight:700; margin-right:6px; color:#fff; }}
    .summary {{ margin:6px 0 10px; font-size:13.5px; color:#cbd5e1; }}
    .bkd-row {{ display:flex; flex-wrap:wrap; gap:6px; margin-bottom:12px; }}
    .bkd-pill {{ background:#0f172a; border:1px solid #334155; border-radius:8px; padding:3px 9px; font-size:12px; display:flex; gap:6px; }}
    .bkd-pill span {{ color:#94a3b8; }}
    .bkd-pill strong {{ color:#38bdf8; }}
    .card-grid {{ display:grid; grid-template-columns: 1.7fr 1fr; gap:14px; align-items:start; }}
    @media (max-width: 1050px) {{ .card-grid {{ grid-template-columns: 1fr; }} }}
    .chart-img {{ width:100%; border-radius:8px; border:1px solid #334155; display:block; margin-top:6px; cursor:zoom-in; }}
    .img-miss {{ padding:14px; background:#0f172a; border:1px dashed #475569; border-radius:8px; color:#94a3b8; font-size:12.5px; text-align:center; margin-top:6px; }}
    .plan-box {{ background:#0f172a; border:1px solid #1e293b; border-radius:10px; padding:12px 14px; }}
    .plan-box h4 {{ margin:0 0 8px; font-size:13.5px; color:#93c5fd; }}
    .mini-tbl {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-bottom:12px; }}
    .mini-tbl td {{ padding:5px 4px; border-bottom:1px solid #1e293b; }}
    .mini-tbl td:last-child {{ text-align:right; }}
    .green {{ color:#4ade80; font-weight:600; }}
    .red {{ color:#f87171; font-weight:600; }}
    .checklist label {{ display:block; font-size:12.5px; color:#cbd5e1; margin:7px 0; cursor:pointer; }}
    .l1-grid {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 540px), 1fr)); gap:14px; }}
    .tbl-scroll {{ width:100%; overflow-x:auto; -webkit-overflow-scrolling:touch; border-radius:10px; border:1px solid var(--border); background:var(--panel); }}
    .tbl-scroll table.matrix {{ border:none; border-radius:0; min-width:860px; }}
    .empty-box {{ background:var(--panel); border:1px dashed #334155; border-radius:10px; padding:18px; color:var(--muted); text-align:center; font-size:13.5px; }}
    .lightbox {{ position:fixed; inset:0; background:rgba(2,6,23,0.94); display:none; align-items:center; justify-content:center; z-index:9999; padding:14px; cursor:zoom-out; }}
    .lightbox.open {{ display:flex; flex-direction:column; gap:10px; }}
    .lightbox img {{ max-width:98vw; max-height:86vh; border-radius:10px; border:1px solid #475569; box-shadow:0 20px 50px rgba(0,0,0,0.6); }}
    .lightbox-cap {{ color:#cbd5e1; font-size:12.5px; text-align:center; }}
    .mobile-hint {{ display:none; font-size:11.5px; color:#64748b; margin-bottom:6px; }}
    @media (max-width: 680px) {{
      .wrap {{ padding: 12px 12px 44px; }}
      .topbar h1 {{ font-size:17.5px; }}
      .kpi-strip {{ grid-template-columns: repeat(2, 1fr); gap:8px; }}
      .kpi {{ padding:10px 11px; }}
      .kpi .k-val {{ font-size:17px; }}
      h2 {{ font-size:15px; margin:18px 0 8px; }}
      .card {{ padding:12px 12px; }}
      .sym-title {{ font-size:15.5px; }}
      .summary {{ font-size:13px; }}
      .mini-btn, .filter-btn {{ padding:7px 11px; font-size:12px; }}
      .mobile-hint {{ display:block; }}
    }}
  </style>
</head>
<body>
<div class="wrap">
  <div class="topbar">
    <div>
      <h1>Cycle 3 盤口＋市況共鳴雷達戰情室（H1 + M15 雙週期）</h1>
      <div class="sub">維度二洗 M/W 洗倉撞盤（訂單禁區＋掛兩槍）＋ 維度一入市四式 3（窄幅旗形突破）｜DXY 貨幣背馳｜兜形單峰 POC｜紅星數據黑窗</div>
    </div>
    <div style="text-align:right">
      <div class="mono" style="font-size:14px;font-weight:600">{now_hkt}</div>
      <div class="sub">孖公仔單倉鎖：{{EURUSD, GBPUSD}} 最多 1 倉｜模式：{mode_label}</div>
    </div>
  </div>

  <div class="news-banner {n_cls}">
    <div>{n_head}</div>
    <div class="sub" style="color:inherit;opacity:0.9">資料來源：{html.escape(news_source)}</div>
  </div>

  <div class="kpi-strip">
    <div class="kpi"><div class="k-lbl">監控品種數量</div><div class="k-val">{len(contexts)} 個市場 <span class="sub">＋ DXY 參考</span></div></div>
    <div class="kpi"><div class="k-lbl">🔴 可執行高共鳴靚位</div><div class="k-val" style="color:#f87171">{len(l2_signals)} 筆</div></div>
    <div class="kpi"><div class="k-lbl">🟡 把脈起手預警</div><div class="k-val" style="color:#fbbf24">{len(l1_signals)} 筆</div></div>
    <div class="kpi"><div class="k-lbl">實戰記錄（事前 執行 vs 放棄）</div><div class="k-val" style="font-size:15px">總計 {journal_summary['total']}｜執行 {journal_summary['take']}｜放棄 {journal_summary['skip']}｜待記 {journal_summary['pending']}</div></div>
  </div>

  <h2>1. 🔴 可執行高共鳴靚位（附完整標註戰術圖＋掛兩槍分注、止蝕與逐關目標）</h2>
  <div class="filter-bar">
    <button class="filter-btn active" onclick="filterTF('ALL', this)">全部顯示 ({len(l2_signals)})</button>
    <button class="filter-btn" onclick="filterTF('H1', this)">只看 H1 長刀 ({sum(1 for x in l2_signals if x.timeframe=='H1')})</button>
    <button class="filter-btn" onclick="filterTF('M15', this)">只看 M15 日內 ({sum(1 for x in l2_signals if x.timeframe=='M15')})</button>
  </div>
  {l2_html}

  <h2>2. 🟡 把脈起手預警（已於圖表標出假突破洗倉針腳／窄幅旗面／對家藍線錢，提前開圖把脈）</h2>
  <div class="l1-grid">
    {l1_html}
  </div>

  <div class="sec-head">
    <h2>3. 📊 全品種大包細（Top-Down）市況總表（點擊「展開結構圖」可直接查看任何品種 H1 圖表，點圖可放大）</h2>
    <button class="mini-btn" id="btn_toggle_all" onclick="toggleAllCtx(this)">全部展開結構圖</button>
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

  <h2>4. 📅 本週高衝擊紅星財經日曆（香港時間 HKT）</h2>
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
</div>

<div id="lightbox" class="lightbox" onclick="closeLightbox()">
  <img id="lightbox_img" src="" alt="">
  <div id="lightbox_cap" class="lightbox-cap"></div>
</div>

<script>
function filterTF(tf, btn) {{
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('.card-l2').forEach(el => {{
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
  masterBtn.textContent = anyClosed ? '全部收起結構圖' : '全部展開結構圖';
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
