#!/usr/bin/env python3
"""
radar/config.py — Cycle 3 盤口＋市況共鳴雷達核心設定檔（16 市場全覆蓋・相關性單倉鎖分組版）
覆蓋：
  - 加密貨幣 (24/7)：BTCUSD、ETHUSD
  - 貴金屬／能源商品：XAUUSD、XAGUSD、WTI
  - 全球指數：NAS100、SPX500、DAX、HK33
  - 歐系／商品直盤：EURUSD、GBPUSD、AUDUSD
  - 美元／避險直盤：USDJPY、USDCHF（Risk-Off + USD 雙重聯動）
  - 日圓交叉盤：GBPJPY、EURJPY
  ＋ DXY 美元指數參考濾網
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
    short_zh: str             # 短稱（用於同組印證／背馳提示）
    asset_class: str          # 加密貨幣 / 商品 / 指數 / 外匯直盤 / 外匯交叉盤 / 參考指標
    asset_group: str          # 前端分類篩選鍵: CRYPTO / COMMODITIES / INDICES / FX
    asset_class_en: str       # Crypto / Commodities / Indices / FX_Majors / FX_Crosses / Reference
    cluster: str              # 相關性單倉鎖分組（同組自動評選「👑 同組首選」vs「📎 同組參考」）
    dp_code: str              # dukascopy-python 代碼
    digits: int               # 報價小數位
    spread_floor: float       # 機構 ECN 點差下限（價格單位）
    commission_price: float   # 雙邊佣金折算價格
    session_profile: str      # "CRYPTO_24_7" / "HK_INDEX" / "EU_US"
    keep_weekends: bool = False
    tradeable: bool = True


CLUSTER_LABEL_ZH: Dict[str, str] = {
    "CRYPTO_TWIN": "加密貨幣組（BTC／ETH）",
    "METALS_TWIN": "貴金屬組（黃金／白銀）",
    "ENERGY": "能源組（原油）",
    "US_EU_INDICES": "歐美指數組（納指／標普／德指）",
    "HK_INDEX": "亞太指數組（恒指）",
    "FX_USD_QUOTE": "歐系／商品直盤組（歐／鎊／澳）",
    "FX_USD_RISKOFF": "避險直盤組（美日／美瑞・Risk-Off）",
    "FX_JPY_CROSS": "日圓交叉盤組（鎊日／歐日）",
}

WATCHLIST: Dict[str, InstrumentSpec] = {
    # 1. 加密貨幣 (24/7)
    "BTCUSD": InstrumentSpec(
        symbol="BTCUSD", display_name="比特幣 (BTCUSD)", short_zh="比特幣",
        asset_class="加密貨幣", asset_group="CRYPTO", asset_class_en="Crypto",
        cluster="CRYPTO_TWIN", dp_code=dp_inst.I_BTC_USD, digits=1,
        spread_floor=25.0, commission_price=8.0, session_profile="CRYPTO_24_7",
        keep_weekends=True,
    ),
    "ETHUSD": InstrumentSpec(
        symbol="ETHUSD", display_name="以太幣 (ETHUSD)", short_zh="以太幣",
        asset_class="加密貨幣", asset_group="CRYPTO", asset_class_en="Crypto",
        cluster="CRYPTO_TWIN", dp_code=dp_inst.I_ETH_USD, digits=2,
        spread_floor=1.80, commission_price=0.50, session_profile="CRYPTO_24_7",
        keep_weekends=True,
    ),
    # 2. 商品（貴金屬＋能源）
    "XAUUSD": InstrumentSpec(
        symbol="XAUUSD", display_name="黃金 (XAUUSD)", short_zh="黃金",
        asset_class="商品", asset_group="COMMODITIES", asset_class_en="Commodities",
        cluster="METALS_TWIN", dp_code=dp_inst.I_XAU_USD, digits=2,
        spread_floor=0.30, commission_price=0.07, session_profile="EU_US",
    ),
    "XAGUSD": InstrumentSpec(
        symbol="XAGUSD", display_name="白銀 (XAGUSD)", short_zh="白銀",
        asset_class="商品", asset_group="COMMODITIES", asset_class_en="Commodities",
        cluster="METALS_TWIN", dp_code=dp_inst.I_XAG_USD, digits=3,
        spread_floor=0.025, commission_price=0.005, session_profile="EU_US",
    ),
    "WTI": InstrumentSpec(
        symbol="WTI", display_name="紐約原油 (WTI)", short_zh="原油",
        asset_class="商品", asset_group="COMMODITIES", asset_class_en="Commodities",
        cluster="ENERGY", dp_code=dp_inst.I_LIGHT_CMD_USD, digits=2,
        spread_floor=0.045, commission_price=0.010, session_profile="EU_US",
    ),
    # 3. 全球指數
    "NAS100": InstrumentSpec(
        symbol="NAS100", display_name="納斯達克100 (NAS100)", short_zh="納指",
        asset_class="指數", asset_group="INDICES", asset_class_en="Indices",
        cluster="US_EU_INDICES", dp_code=dp_inst.I_USATECH_IDX_USD, digits=1,
        spread_floor=1.50, commission_price=0.40, session_profile="EU_US",
    ),
    "SPX500": InstrumentSpec(
        symbol="SPX500", display_name="標普500 (SPX500)", short_zh="標普",
        asset_class="指數", asset_group="INDICES", asset_class_en="Indices",
        cluster="US_EU_INDICES", dp_code=dp_inst.I_USA500_IDX_USD, digits=1,
        spread_floor=0.55, commission_price=0.15, session_profile="EU_US",
    ),
    "DAX": InstrumentSpec(
        symbol="DAX", display_name="德國40 (DAX)", short_zh="德指",
        asset_class="指數", asset_group="INDICES", asset_class_en="Indices",
        cluster="US_EU_INDICES", dp_code=dp_inst.I_DEU_IDX_EUR, digits=1,
        spread_floor=2.50, commission_price=0.50, session_profile="EU_US",
    ),
    "HK33": InstrumentSpec(
        symbol="HK33", display_name="恒生指數 (HK33/HSI)", short_zh="恒指",
        asset_class="指數", asset_group="INDICES", asset_class_en="Indices",
        cluster="HK_INDEX", dp_code=dp_inst.I_HKG_IDX_HKD, digits=1,
        spread_floor=6.00, commission_price=2.00, session_profile="HK_INDEX",
    ),
    # 4. 外匯（歐系／商品直盤組）
    "EURUSD": InstrumentSpec(
        symbol="EURUSD", display_name="歐元/美元 (EURUSD)", short_zh="歐美",
        asset_class="外匯直盤", asset_group="FX", asset_class_en="FX_Majors",
        cluster="FX_USD_QUOTE", dp_code=dp_inst.I_EUR_USD, digits=5,
        spread_floor=0.00008, commission_price=0.00007, session_profile="EU_US",
    ),
    "GBPUSD": InstrumentSpec(
        symbol="GBPUSD", display_name="英鎊/美元 (GBPUSD)", short_zh="鎊美",
        asset_class="外匯直盤", asset_group="FX", asset_class_en="FX_Majors",
        cluster="FX_USD_QUOTE", dp_code=dp_inst.I_GBP_USD, digits=5,
        spread_floor=0.00010, commission_price=0.00007, session_profile="EU_US",
    ),
    "AUDUSD": InstrumentSpec(
        symbol="AUDUSD", display_name="澳元/美元 (AUDUSD)", short_zh="澳美",
        asset_class="外匯直盤", asset_group="FX", asset_class_en="FX_Majors",
        cluster="FX_USD_QUOTE", dp_code=dp_inst.I_AUD_USD, digits=5,
        spread_floor=0.00009, commission_price=0.00007, session_profile="EU_US",
    ),
    # 5. 外匯（美元／避險貨幣直盤組：Risk-Off + USD）
    "USDJPY": InstrumentSpec(
        symbol="USDJPY", display_name="美元/日圓 (USDJPY)", short_zh="美日",
        asset_class="外匯直盤", asset_group="FX", asset_class_en="FX_Majors",
        cluster="FX_USD_RISKOFF", dp_code=dp_inst.I_USD_JPY, digits=3,
        spread_floor=0.009, commission_price=0.010, session_profile="EU_US",
    ),
    "USDCHF": InstrumentSpec(
        symbol="USDCHF", display_name="美元/瑞郎 (USDCHF)", short_zh="美瑞",
        asset_class="外匯直盤", asset_group="FX", asset_class_en="FX_Majors",
        cluster="FX_USD_RISKOFF", dp_code=dp_inst.I_USD_CHF, digits=5,
        spread_floor=0.00011, commission_price=0.00007, session_profile="EU_US",
    ),
    # 6. 外匯（日圓交叉盤組）
    "GBPJPY": InstrumentSpec(
        symbol="GBPJPY", display_name="英鎊/日圓 (GBPJPY)", short_zh="鎊日",
        asset_class="外匯交叉盤", asset_group="FX", asset_class_en="FX_Crosses",
        cluster="FX_JPY_CROSS", dp_code=dp_inst.I_GBP_JPY, digits=3,
        spread_floor=0.018, commission_price=0.012, session_profile="EU_US",
    ),
    "EURJPY": InstrumentSpec(
        symbol="EURJPY", display_name="歐元/日圓 (EURJPY)", short_zh="歐日",
        asset_class="外匯交叉盤", asset_group="FX", asset_class_en="FX_Crosses",
        cluster="FX_JPY_CROSS", dp_code=dp_inst.I_EUR_JPY, digits=3,
        spread_floor=0.014, commission_price=0.010, session_profile="EU_US",
    ),
}

DXY_SPEC = InstrumentSpec(
    symbol="DXY", display_name="美元指數 (DXY)", short_zh="DXY",
    asset_class="參考指標", asset_group="REF", asset_class_en="Reference",
    cluster="REFERENCE", dp_code=dp_inst.I_DOLLAR_IDX_USD, digits=3,
    spread_floor=0.02, commission_price=0.0, session_profile="EU_US", tradeable=False,
)

TRADEABLE_SYMBOLS: Tuple[str, ...] = tuple(WATCHLIST.keys())
CRYPTO_SYMBOLS: Tuple[str, ...] = ("BTCUSD", "ETHUSD")

H1_BOOTSTRAP_DAYS = 150
M15_BOOTSTRAP_DAYS = 32

SESSION_WINDOWS_HKT: Dict[str, List[Tuple[int, int]]] = {
    "EU_US": [(14, 17), (19, 23)],
    "HK_INDEX": [(9, 12), (13, 16)],
    "CRYPTO_24_7": [(0, 23)],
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
FF_RELEVANT_CURRENCIES = {"USD", "EUR", "GBP", "JPY", "AUD", "CHF", "CNY", "HKD"}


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
