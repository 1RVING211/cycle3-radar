#!/usr/bin/env python3
"""
radar/config.py — 路線 C：Cycle 3 盤口＋市況共鳴雷達核心設定檔（繁體中文版）
覆蓋：黃金、原油、三大指數（標普／德指／恒指 HK33）、精選直盤（EUR/GBP/JPY）＋ DXY 貨幣背馳濾網。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import dukascopy_python.instruments as dp_inst

RADAR_DIR = Path(__file__).resolve().parent
RADAR_CACHE_DIR = RADAR_DIR / "cache"
RADAR_OUTPUT_DIR = RADAR_DIR / "output"
RADAR_CHARTS_DIR = RADAR_OUTPUT_DIR / "charts"
DASHBOARD_HTML = RADAR_OUTPUT_DIR / "radar_dashboard.html"
FORWARD_JOURNAL_CSV = RADAR_OUTPUT_DIR / "forward_journal.csv"
NOTIFIED_STATE_JSON = RADAR_CACHE_DIR / "notified_signals.json"
FF_CACHE_JSON = RADAR_CACHE_DIR / "ff_calendar_cache.json"
TG_CONFIG_JSON = RADAR_DIR / "telegram_config.json"
TG_EXAMPLE_JSON = RADAR_DIR / "telegram_config.example.json"

HKT_TZ = "Asia/Hong_Kong"


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    display_name: str
    asset_class: str          # 商品 / 指數 / 外匯直盤 / 參考指標
    asset_class_en: str       # Commodities / Indices / FX_Majors / Reference
    cluster: str              # 相關性單倉鎖分組
    dp_code: str              # dukascopy-python 代碼
    digits: int               # 報價小數位
    spread_floor: float       # 機構 ECN 點差下限（價格單位）
    commission_price: float   # 雙邊佣金折算價格
    session_profile: str      # "HK_INDEX" 或 "EU_US"
    tradeable: bool = True


WATCHLIST: Dict[str, InstrumentSpec] = {
    "XAUUSD": InstrumentSpec(
        symbol="XAUUSD", display_name="黃金 (XAUUSD)", asset_class="商品", asset_class_en="Commodities",
        cluster="COMMODITIES", dp_code=dp_inst.I_XAU_USD, digits=2,
        spread_floor=0.30, commission_price=0.07, session_profile="EU_US",
    ),
    "WTI": InstrumentSpec(
        symbol="WTI", display_name="紐約原油 (WTI)", asset_class="商品", asset_class_en="Commodities",
        cluster="COMMODITIES", dp_code=dp_inst.I_LIGHT_CMD_USD, digits=2,
        spread_floor=0.045, commission_price=0.010, session_profile="EU_US",
    ),
    "SPX500": InstrumentSpec(
        symbol="SPX500", display_name="標普500 (SPX500)", asset_class="指數", asset_class_en="Indices",
        cluster="US_EU_INDICES", dp_code=dp_inst.I_USA500_IDX_USD, digits=1,
        spread_floor=0.55, commission_price=0.15, session_profile="EU_US",
    ),
    "DAX": InstrumentSpec(
        symbol="DAX", display_name="德國40 (DAX)", asset_class="指數", asset_class_en="Indices",
        cluster="US_EU_INDICES", dp_code=dp_inst.I_DEU_IDX_EUR, digits=1,
        spread_floor=2.50, commission_price=0.50, session_profile="EU_US",
    ),
    "HK33": InstrumentSpec(
        symbol="HK33", display_name="恒生指數 (HK33/HSI)", asset_class="指數", asset_class_en="Indices",
        cluster="HK_INDEX", dp_code=dp_inst.I_HKG_IDX_HKD, digits=1,
        spread_floor=6.00, commission_price=2.00, session_profile="HK_INDEX",
    ),
    "EURUSD": InstrumentSpec(
        symbol="EURUSD", display_name="歐元/美元 (EURUSD)", asset_class="外匯直盤", asset_class_en="FX_Majors",
        cluster="FX_EUR_GBP_TWIN", dp_code=dp_inst.I_EUR_USD, digits=5,
        spread_floor=0.00008, commission_price=0.00007, session_profile="EU_US",
    ),
    "GBPUSD": InstrumentSpec(
        symbol="GBPUSD", display_name="英鎊/美元 (GBPUSD)", asset_class="外匯直盤", asset_class_en="FX_Majors",
        cluster="FX_EUR_GBP_TWIN", dp_code=dp_inst.I_GBP_USD, digits=5,
        spread_floor=0.00010, commission_price=0.00007, session_profile="EU_US",
    ),
    "USDJPY": InstrumentSpec(
        symbol="USDJPY", display_name="美元/日圓 (USDJPY)", asset_class="外匯直盤", asset_class_en="FX_Majors",
        cluster="FX_JPY", dp_code=dp_inst.I_USD_JPY, digits=3,
        spread_floor=0.009, commission_price=0.010, session_profile="EU_US",
    ),
}

DXY_SPEC = InstrumentSpec(
    symbol="DXY", display_name="美元指數 (DXY)", asset_class="參考指標", asset_class_en="Reference",
    cluster="REFERENCE", dp_code=dp_inst.I_DOLLAR_IDX_USD, digits=3,
    spread_floor=0.02, commission_price=0.0, session_profile="EU_US", tradeable=False,
)

TRADEABLE_SYMBOLS: Tuple[str, ...] = tuple(WATCHLIST.keys())

H1_BOOTSTRAP_DAYS = 150
M15_BOOTSTRAP_DAYS = 32

SESSION_WINDOWS_HKT: Dict[str, List[Tuple[int, int]]] = {
    "EU_US": [(14, 17), (19, 23)],
    "HK_INDEX": [(9, 12), (13, 16)],
}

COST_GREEN_MAX = 0.08
COST_YELLOW_MAX = 0.12

TIER_LABEL_ZH: Dict[str, str] = {
    "S": "A+ 級（必試靚中靚）",
    "A": "A 級（標準主力位）",
    "B": "B 級（保守短打）",
    "F": "放棄（Skip）",
    "W": "把脈預警",
}

TIER_SHORT_ZH: Dict[str, str] = {
    "S": "A+級",
    "A": "A級",
    "B": "B級",
    "F": "放棄",
    "W": "預警",
}

TIER_RISK_SUGGESTION: Dict[str, str] = {
    "S": "1.5% – 2.0%（滿標準注・適合食三留七／掛兩槍）",
    "A": "1.0% – 1.5%（標準注碼・食半留半推保本）",
    "B": "0.5% – 0.75%（減半注碼・保守短打食七留三）",
    "F": "0%（建議放棄觀望）",
}

FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
FF_RELEVANT_CURRENCIES = {"USD", "EUR", "GBP", "JPY", "CNY", "HKD"}


def ensure_radar_dirs() -> None:
    RADAR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RADAR_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RADAR_CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    if not TG_EXAMPLE_JSON.exists():
        example = {
            "enabled": False,
            "bot_token": "PASTE_YOUR_TELEGRAM_BOT_TOKEN_HERE",
            "chat_id": "PASTE_YOUR_TELEGRAM_CHAT_ID_HERE",
            "notify_level1_pre_alerts": False,
            "notify_level2_actionable": True,
            "send_chart_photo": True,
            "min_score_to_push": 6.5,
        }
        TG_EXAMPLE_JSON.write_text(json.dumps(example, indent=2, ensure_ascii=False), encoding="utf-8")


def load_telegram_config() -> Dict[str, object]:
    ensure_radar_dirs()
    cfg: Dict[str, object] = {
        "enabled": False,
        "bot_token": "",
        "chat_id": "",
        "notify_level1_pre_alerts": False,
        "notify_level2_actionable": True,
        "send_chart_photo": True,
        "min_score_to_push": 6.5,
        "dashboard_url": "",
    }
    if TG_CONFIG_JSON.exists():
        try:
            loaded = json.loads(TG_CONFIG_JSON.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                cfg.update(loaded)
        except Exception:
            pass
    env_tok = os.environ.get("RADAR_TG_TOKEN", "").strip()
    env_cid = os.environ.get("RADAR_TG_CHAT_ID", "").strip()
    env_l1 = os.environ.get("RADAR_TG_NOTIFY_L1", "").strip().lower()
    env_url = os.environ.get("RADAR_DASHBOARD_URL", "").strip()
    env_min_sc = os.environ.get("RADAR_TG_MIN_SCORE", "").strip()
    if env_tok:
        cfg["bot_token"] = env_tok
    if env_cid:
        cfg["chat_id"] = env_cid
    if env_tok and env_cid:
        cfg["enabled"] = True
    if env_l1 in ("1", "true", "yes", "on"):
        cfg["notify_level1_pre_alerts"] = True
    elif env_l1 in ("0", "false", "no", "off"):
        cfg["notify_level1_pre_alerts"] = False
    if env_url:
        cfg["dashboard_url"] = env_url
    if env_min_sc:
        try:
            cfg["min_score_to_push"] = float(env_min_sc)
        except ValueError:
            pass
    return cfg


def get_cost_in_price(spec: InstrumentSpec, bar_spread: float | None = None) -> Tuple[float, float]:
    sp = spec.spread_floor
    if bar_spread is not None and bar_spread == bar_spread and bar_spread > 0:
        sp = max(sp, float(bar_spread))
    return sp + spec.commission_price, sp


def fmt_px(px: float, digits: int) -> str:
    if px != px:
        return "—"
    return f"{px:.{digits}f}"
