#!/usr/bin/env python3
"""
radar/chart_card.py — 繁體中文暗黑專業版 Setup 戰術標註圖表繪製器（課程原裝用語版）
直接在 K 線圖上完整標出 Cycle 3 故事線：
  ① 假突破洗倉針腳箭頭（洗 M/W）
  ② 原生段破結構標記＋黃金比率 0.50 / 0.618 刻度
  ③ 訂單禁區／窄幅旗面方框
  ④ 右側防重疊彩色價位標籤（掛兩槍第一/二槍、止蝕位、第一/二/三關、對家藍線錢、兜形單峰 POC）
  ⑤ 同時為 8 個監控品種生成「現時 H1 市況結構圖」（星期一開市價、前日頂底、H4 橫行區、對家藍線錢、單峰 POC）
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from radar.analyzer import RadarSignal, SymbolContext
from radar.config import RADAR_CHARTS_DIR, TIER_LABEL_ZH, ensure_radar_dirs, fmt_px
from structure import STATE_RANGE


def _configure_cjk_font() -> None:
    """跨平台（Windows / Linux 雲端）自動揀選繁體中文字體，杜絕亂碼方格。"""
    preferred = [
        "Microsoft JhengHei",
        "Noto Sans CJK TC",
        "Noto Sans CJK HK",
        "Noto Sans CJK JP",
        "Noto Sans TC",
        "Noto Sans HK",
        "WenQuanYi Zen Hei",
        "PingFang TC",
        "SimHei",
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    chosen = [name for name in preferred if name in installed]
    # 若 Linux 裝咗 NotoSansCJK .ttc 但只報通用族名，補底掃描任何含 CJK / Noto / JhengHei 的字體
    if not chosen:
        for f in fm.fontManager.ttflist:
            low = f.name.lower()
            if any(k in low for k in ("cjk", "jhenghei", "noto sans tc", "noto sans hk", "wenquanyi", "heiti")):
                chosen.append(f.name)
                break
    plt.rcParams["font.sans-serif"] = chosen + preferred + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


_configure_cjk_font()


def _draw_candles(ax: plt.Axes, sub: pd.DataFrame) -> tuple:
    o = sub["open"].to_numpy(dtype=np.float64)
    h = sub["high"].to_numpy(dtype=np.float64)
    l = sub["low"].to_numpy(dtype=np.float64)
    c = sub["close"].to_numpy(dtype=np.float64)
    for k in range(len(sub)):
        col = "#22c55e" if c[k] >= o[k] else "#ef4444"
        ax.plot([k, k], [l[k], h[k]], color=col, linewidth=1.05, zorder=2)
        body_h = max(abs(c[k] - o[k]), (h[k] - l[k]) * 0.02 + 1e-9)
        ax.add_patch(
            patches.Rectangle(
                (k - 0.32, min(o[k], c[k])),
                0.64,
                body_h,
                facecolor=col,
                edgecolor=col,
                zorder=3,
            )
        )
    return o, h, l, c


def _draw_right_tags(
    ax: plt.Axes,
    x_pos: float,
    tags: List[Tuple[float, str, str, str]],
    y_span: float,
) -> None:
    """在圖表右側繪製彩色價位標籤，並自動垂直錯開避免彼此重疊。"""
    if not tags:
        return
    # 依價格由低至高排序，強制最小間距
    sorted_tags = sorted(tags, key=lambda t: t[0])
    min_gap = max(y_span * 0.055, 1e-9)
    placed_y: List[float] = []
    for y_val, text, bg, fg in sorted_tags:
        y_draw = y_val
        if placed_y and (y_draw - placed_y[-1]) < min_gap:
            y_draw = placed_y[-1] + min_gap
        placed_y.append(y_draw)
        ax.text(
            x_pos,
            y_draw,
            f" {text} ",
            color=fg,
            fontsize=8.0,
            fontweight="bold",
            va="center",
            ha="left",
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=bg, edgecolor="none", alpha=0.92),
        )


def render_signal_chart(
    sig: RadarSignal,
    ctx: SymbolContext,
    df_tf: pd.DataFrame,
    out_dir: Path = RADAR_CHARTS_DIR,
) -> Optional[Path]:
    """繪製可執行部署／把脈預警完整戰術標註圖（繁體中文・課程原裝用語）。"""
    ensure_radar_dirs()
    if df_tf.empty or len(df_tf) < 15:
        return None

    sub = df_tf.tail(78).copy()
    n = len(sub)
    dig = ctx.digits

    fig, ax = plt.subplots(figsize=(13.2, 6.2), facecolor="#140f0d")
    ax.set_facecolor("#140f0d")
    o, h, l, c = _draw_candles(ax, sub)

    def _x(ts: Optional[pd.Timestamp]) -> int:
        if ts is None:
            return n - 1
        return int(np.clip(sub.index.searchsorted(ts), 0, n - 1))

    x_ref = _x(sig.ref_time)
    x_bar = _x(sig.bar_time)
    x_right = n + 1.2
    y_min_c, y_max_c = float(np.min(l)), float(np.max(h))
    y_span = max(y_max_c - y_min_c, 1e-6)
    right_tags: List[Tuple[float, str, str, str]] = []

    # 0. H4 橫行區背景（僅當 H4 現處橫行且與畫面重疊）
    if (
        ctx.h4_state == STATE_RANGE
        and np.isfinite(ctx.h4_range_lo)
        and np.isfinite(ctx.h4_range_hi)
        and ctx.h4_range_hi > ctx.h4_range_lo
    ):
        if ctx.h4_range_lo <= y_max_c + 0.5 * y_span and ctx.h4_range_hi >= y_min_c - 0.5 * y_span:
            ax.axhspan(ctx.h4_range_lo, ctx.h4_range_hi, color="#38bdf8", alpha=0.05, zorder=0)

    # 1. 訂單禁區 / 窄幅旗面 / 洗倉區方框
    if np.isfinite(sig.anchor_lo) and np.isfinite(sig.anchor_hi) and sig.anchor_hi > sig.anchor_lo:
        is_ob = sig.engine == "S_SNIPER_SWEEP"
        is_flag = sig.engine in ("M_FLAG", "PRE_FLAG")
        z_col = "#f59e0b" if (is_ob or is_flag) else "#38bdf8"
        box_x0 = max(0, x_ref - 1) if not is_ob else max(0, _x(sig.bos_time) - 2)
        ax.add_patch(
            patches.Rectangle(
                (box_x0, sig.anchor_lo),
                (n + 0.5) - box_x0,
                sig.anchor_hi - sig.anchor_lo,
                facecolor=z_col,
                alpha=0.18,
                edgecolor=z_col,
                linewidth=1.2,
                zorder=1,
            )
        )
        zone_lbl = (
            "③ 訂單禁區"
            if is_ob
            else ("窄幅旗面" if is_flag else ("假突破洗倉區" if sig.engine == "PRE_SWEEP" else "H4 橫行區"))
        )
        # 標註放喺方框左上方，避免同右側價格標籤相撞
        lbl_x = min(box_x0, max(1, n - 14))
        ax.text(
            lbl_x,
            sig.anchor_hi + 0.015 * y_span,
            f" {zone_lbl}",
            color="#fde68a" if z_col == "#f59e0b" else "#bae6fd",
            fontsize=8.3,
            fontweight="bold",
            va="bottom",
            ha="left",
            zorder=7,
        )

    # 2. 參考關鍵位 / 突破邊界虛線
    if np.isfinite(sig.ref_level):
        ax.axhline(sig.ref_level, color="#38bdf8", linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)
        right_tags.append((sig.ref_level, f"{sig.ref_label_zh} {fmt_px(sig.ref_level, dig)}", "#0369a1", "#ffffff"))

    # 3. ① 假突破洗倉針腳箭頭標註
    if np.isfinite(sig.sweep_price):
        dy = -0.11 * y_span if sig.direction == +1 else +0.11 * y_span
        ax.annotate(
            f"① 假突破洗倉\n{fmt_px(sig.sweep_price, dig)}",
            xy=(x_ref, sig.sweep_price),
            xytext=(max(3, x_ref - 11), sig.sweep_price + dy),
            color="#fbbf24",
            fontsize=8.4,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=9,
            arrowprops=dict(arrowstyle="->", color="#fbbf24", lw=1.6),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#451a03", edgecolor="#f59e0b", alpha=0.92),
        )

    # 4. ② 原生段破結構標記 ＋ 黃金比率 0.50 / 0.618 線
    if sig.bos_time is not None and np.isfinite(sig.bos_price):
        xb = _x(sig.bos_time)
        ax.scatter([xb], [c[xb]], color="#c084fc", s=65, marker="D", zorder=6)
        dy_b = +0.09 * y_span if sig.direction == +1 else -0.09 * y_span
        ax.annotate(
            "② 原生段破結構",
            xy=(xb, c[xb]),
            xytext=(min(n - 8, xb + 3), c[xb] + dy_b),
            color="#e9d5ff",
            fontsize=8.2,
            fontweight="bold",
            zorder=9,
            arrowprops=dict(arrowstyle="->", color="#c084fc", lw=1.3),
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#3b0764", edgecolor="#a855f7", alpha=0.9),
        )

    for flbl in ("0.50", "0.618"):
        fpx = sig.fib_levels.get(flbl)
        if fpx is not None and np.isfinite(fpx):
            ax.plot([max(0, x_ref), n + 0.5], [fpx, fpx], color="#eab308", linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)
            ax.text(max(0, x_ref) + 0.5, fpx, f" 黃金比率 {flbl}", color="#fde047", fontsize=7.6, va="bottom", zorder=7)

    # 5. 前日兜形單峰 POC 與 對家的錢（藍線）
    if ctx.poc_valid_single_peak and np.isfinite(ctx.poc_price):
        if y_min_c - 0.3 * y_span <= ctx.poc_price <= y_max_c + 0.3 * y_span:
            ax.axhline(ctx.poc_price, color="#e879f9", linestyle="-.", linewidth=1.0, alpha=0.65, zorder=2)
            right_tags.append((ctx.poc_price, f"兜形單峰 POC {fmt_px(ctx.poc_price, dig)}", "#86198f", "#ffffff"))

    if sig.blue_money_target is not None and np.isfinite(sig.blue_money_target):
        if y_min_c - 1.2 * y_span <= sig.blue_money_target <= y_max_c + 1.2 * y_span:
            ax.axhline(sig.blue_money_target, color="#60a5fa", linestyle=":", linewidth=1.6, alpha=0.92, zorder=2)
            right_tags.append((sig.blue_money_target, f"對家藍線錢 {fmt_px(sig.blue_money_target, dig)}", "#1d4ed8", "#ffffff"))

    # 6. 掛盤／止蝕／第一至三關戰術線＋右側價格標籤
    xs = max(0, x_bar - 1)
    xe = n + 0.8
    if np.isfinite(sig.entry1_price):
        ax.plot([xs, xe], [sig.entry1_price, sig.entry1_price], color="#60a5fa", linewidth=2.0, zorder=5)
        e1_lbl = (
            f"第一槍(40% 禁區邊皮) {fmt_px(sig.entry1_price, dig)}"
            if sig.entry2_price is not None
            else f"突破切入位 {fmt_px(sig.entry1_price, dig)}"
        )
        right_tags.append((sig.entry1_price, e1_lbl, "#1e40af", "#ffffff"))

    if sig.entry2_price is not None and np.isfinite(sig.entry2_price):
        ax.plot([xs, xe], [sig.entry2_price, sig.entry2_price], color="#3b82f6", linewidth=2.0, linestyle="-.", zorder=5)
        right_tags.append((sig.entry2_price, f"第二槍(60% 0.618) {fmt_px(sig.entry2_price, dig)}", "#1d4ed8", "#ffffff"))

    if np.isfinite(sig.sl_price):
        ax.plot([xs, xe], [sig.sl_price, sig.sl_price], color="#f87171", linewidth=2.0, linestyle="--", zorder=5)
        sl_lbl = "止蝕位" if sig.alert_level == "LEVEL_2_ACTIONABLE" else "洗倉防守極值"
        right_tags.append((sig.sl_price, f"{sl_lbl} {fmt_px(sig.sl_price, dig)}", "#b91c1c", "#ffffff"))

    if np.isfinite(sig.tp1_price):
        ax.plot([xs, xe], [sig.tp1_price, sig.tp1_price], color="#4ade80", linewidth=1.5, linestyle="--", zorder=5)
        right_tags.append((sig.tp1_price, f"第一關 ({sig.planned_rr_tp1:.1f}R) {fmt_px(sig.tp1_price, dig)}", "#15803d", "#ffffff"))

    if np.isfinite(sig.tp2_price):
        ax.plot([xs, xe], [sig.tp2_price, sig.tp2_price], color="#2dd4bf", linewidth=1.3, linestyle="-.", zorder=5)
        right_tags.append((sig.tp2_price, f"第二關 {fmt_px(sig.tp2_price, dig)}", "#0f766e", "#ffffff"))

    if np.isfinite(sig.tp3_price):
        ax.plot([xs, xe], [sig.tp3_price, sig.tp3_price], color="#34d399", linewidth=1.1, linestyle=":", zorder=5)
        right_tags.append((sig.tp3_price, f"第三關留尾 {fmt_px(sig.tp3_price, dig)}", "#065f46", "#ffffff"))

    _draw_right_tags(ax, x_right, right_tags, y_span)

    # 訊號觸發 K 線箭頭
    ax.scatter([x_bar], [c[x_bar]], color="#fbbf24", s=65, zorder=7, marker="^" if sig.direction == +1 else "v")

    # 左上角繁體中文故事盒
    d_zh = "買升" if sig.direction == +1 else "買跌"
    d1_zh = "上升 (+1)" if ctx.d1_bias > 0 else ("下跌 (-1)" if ctx.d1_bias < 0 else "中性 (0)")
    c_zh = {"GREEN": "健康", "YELLOW": "偏高", "RED": "過高紅燈"}.get(sig.cost_status, "")
    tier_zh = TIER_LABEL_ZH.get(sig.tier, sig.tier)
    if sig.alert_level == "LEVEL_2_ACTIONABLE":
        story_txt = (
            f"【{sig.engine_zh}】\n"
            f"方向：{d_zh} ｜ 評級：{tier_zh}（{sig.score:.1f} / 12 分）\n"
            f"大包細：D1 {d1_zh} ｜ H4 {ctx.h4_state_label}\n"
            f"點差成本：{sig.cost_in_r:.3f}R（{c_zh}）｜ 建議注碼：{sig.risk_suggestion.split('（')[0]}"
        )
    else:
        story_txt = (
            f"【{sig.engine_zh}】\n"
            f"傾向：{d_zh} ｜ 狀態：把脈預警（未落單）\n"
            f"大包細：D1 {d1_zh} ｜ H4 {ctx.h4_state_label}\n"
            f"下一步：{sig.risk_suggestion}"
        )
    ax.text(
        0.015,
        0.965,
        story_txt,
        transform=ax.transAxes,
        fontsize=8.6,
        color="#f5f2f0",
        va="top",
        ha="left",
        zorder=10,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#1c1512", edgecolor="#f59332", alpha=0.92),
    )

    step = max(1, n // 9)
    tpos = list(range(0, n, step))
    ax.set_xticks(tpos)
    ax.set_xticklabels([sub.index[p].strftime("%m-%d %H:%M") for p in tpos], rotation=18, fontsize=8.2, color="#d5ccc7")
    ax.tick_params(axis="y", colors="#d5ccc7", labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color("#3a2c26")
    ax.grid(True, color="#261d19", linestyle="-", linewidth=0.7)
    ax.set_xlim(-1, n + 18)  # 右側預留寬裕空間放彩色價格標籤
    ax.margins(y=0.15)  # 上下預留空間避免標註方框貼邊

    lvl_zh = "【可執行靚位】" if sig.alert_level == "LEVEL_2_ACTIONABLE" else "【把脈起手預警】"
    ax.set_title(
        f"{lvl_zh}｜{ctx.display_name} [{sig.timeframe}] {d_zh} — {sig.bar_time.strftime('%Y-%m-%d %H:%M HKT')}",
        fontsize=11.5,
        fontweight="bold",
        color="#ffffff",
        pad=10,
    )

    fig.tight_layout()
    safe_uid = sig.signal_uid.replace("/", "_").replace(":", "")
    out_png = out_dir / f"{safe_uid}.png"
    fig.savefig(out_png, dpi=130, facecolor="#140f0d")
    plt.close(fig)
    return out_png


def render_context_chart(
    ctx: SymbolContext,
    df_h1: pd.DataFrame,
    out_dir: Path = RADAR_CHARTS_DIR,
) -> Optional[Path]:
    """為 8 個監控品種各自繪製一張「現時 H1 市況結構圖」（星期一開市價、前日頂底、H4 橫行區、兜形單峰 POC、對家藍線錢）。"""
    ensure_radar_dirs()
    if df_h1.empty or len(df_h1) < 20:
        return None

    sub = df_h1.tail(84).copy()
    n = len(sub)
    dig = ctx.digits

    fig, ax = plt.subplots(figsize=(12.4, 5.2), facecolor="#140f0d")
    ax.set_facecolor("#140f0d")
    o, h, l, c = _draw_candles(ax, sub)

    x_right = n + 1.0
    y_min_c, y_max_c = float(np.min(l)), float(np.max(h))
    y_span = max(y_max_c - y_min_c, 1e-6)
    right_tags: List[Tuple[float, str, str, str]] = []

    # 僅當 H4 現處橫行狀態時，繪製 H4 橫行頂／橫行底陰影
    if (
        ctx.h4_state == STATE_RANGE
        and np.isfinite(ctx.h4_range_lo)
        and np.isfinite(ctx.h4_range_hi)
        and ctx.h4_range_hi > ctx.h4_range_lo
    ):
        if ctx.h4_range_lo <= y_max_c + 0.5 * y_span and ctx.h4_range_hi >= y_min_c - 0.5 * y_span:
            ax.axhspan(ctx.h4_range_lo, ctx.h4_range_hi, color="#38bdf8", alpha=0.07, zorder=0)
            ax.axhline(ctx.h4_range_hi, color="#38bdf8", linestyle="--", linewidth=1.1, alpha=0.6)
            ax.axhline(ctx.h4_range_lo, color="#38bdf8", linestyle="--", linewidth=1.1, alpha=0.6)
            right_tags.append((ctx.h4_range_hi, f"H4 橫行頂 {fmt_px(ctx.h4_range_hi, dig)}", "#0369a1", "#ffffff"))
            right_tags.append((ctx.h4_range_lo, f"H4 橫行底 {fmt_px(ctx.h4_range_lo, dig)}", "#0369a1", "#ffffff"))

    # 星期一 06:00 HKT 開市價紅線
    if np.isfinite(ctx.mon_open) and (y_min_c - 0.4 * y_span <= ctx.mon_open <= y_max_c + 0.4 * y_span):
        ax.axhline(ctx.mon_open, color="#f43f5e", linestyle="-", linewidth=1.3, alpha=0.8)
        right_tags.append((ctx.mon_open, f"星期一開市價 {fmt_px(ctx.mon_open, dig)}", "#be123c", "#ffffff"))

    # 前日頂 / 前日底
    if np.isfinite(ctx.pdh) and (y_min_c - 0.4 * y_span <= ctx.pdh <= y_max_c + 0.4 * y_span):
        ax.axhline(ctx.pdh, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.75)
        right_tags.append((ctx.pdh, f"前日頂 {fmt_px(ctx.pdh, dig)}", "#475569", "#ffffff"))
    if np.isfinite(ctx.pdl) and (y_min_c - 0.4 * y_span <= ctx.pdl <= y_max_c + 0.4 * y_span):
        ax.axhline(ctx.pdl, color="#94a3b8", linestyle="--", linewidth=1.0, alpha=0.75)
        right_tags.append((ctx.pdl, f"前日底 {fmt_px(ctx.pdl, dig)}", "#475569", "#ffffff"))

    # 前日兜形單峰 POC
    if ctx.poc_valid_single_peak and np.isfinite(ctx.poc_price):
        if y_min_c - 0.3 * y_span <= ctx.poc_price <= y_max_c + 0.3 * y_span:
            ax.axhline(ctx.poc_price, color="#e879f9", linestyle="-.", linewidth=1.1, alpha=0.8)
            right_tags.append((ctx.poc_price, f"兜形單峰 POC {fmt_px(ctx.poc_price, dig)}", "#86198f", "#ffffff"))

    # 對家的錢（平頂／平底藍線）
    for mk, mlvl in ctx.h1_eq_targets:
        if y_min_c - 0.5 * y_span <= mlvl <= y_max_c + 0.5 * y_span:
            lbl = "對家平頂藍線錢" if mk == "EQH_MONEY" else "對家平底藍線錢"
            ax.axhline(mlvl, color="#60a5fa", linestyle=":", linewidth=1.6, alpha=0.9)
            right_tags.append((mlvl, f"{lbl} {fmt_px(mlvl, dig)}", "#1d4ed8", "#ffffff"))

    _draw_right_tags(ax, x_right, right_tags, y_span)

    d1_zh = "上升 (+1)" if ctx.d1_bias > 0 else ("下跌 (-1)" if ctx.d1_bias < 0 else "中性 (0)")
    info = (
        f"D1 市場狀態：{d1_zh} ｜ H4 市況：{ctx.h4_state_label}\n"
        f"週部署位置：{ctx.mon_zone_label} ｜ DXY 貨幣背馳：{ctx.dxy_smt_note}\n"
        f"H1 雷達：{ctx.h1_status} ｜ M15 雷達：{ctx.m15_status}"
    )
    ax.text(
        0.015,
        0.96,
        info,
        transform=ax.transAxes,
        fontsize=8.4,
        color="#f5f2f0",
        va="top",
        ha="left",
        zorder=10,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#1c1512", edgecolor="#f59332", alpha=0.90),
    )

    step = max(1, n // 9)
    tpos = list(range(0, n, step))
    ax.set_xticks(tpos)
    ax.set_xticklabels([sub.index[p].strftime("%m-%d %H:%M") for p in tpos], rotation=18, fontsize=8.0, color="#d5ccc7")
    ax.tick_params(axis="y", colors="#d5ccc7", labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color("#3a2c26")
    ax.grid(True, color="#261d19", linestyle="-", linewidth=0.7)
    ax.set_xlim(-1, n + 17)
    ax.set_title(
        f"現時 H1 市況結構圖｜{ctx.display_name}（最新報價：{fmt_px(ctx.last_price, dig)}｜點差：{fmt_px(ctx.live_spread, dig)}）",
        fontsize=11.0,
        fontweight="bold",
        color="#ffffff",
        pad=8,
    )

    fig.tight_layout()
    out_png = out_dir / f"CTX_{ctx.symbol}_H1.png"
    fig.savefig(out_png, dpi=125, facecolor="#140f0d")
    plt.close(fig)
    return out_png
