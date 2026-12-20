"""全專案共用的設定：資料庫路徑、即時快照 CSV 資料夾、臺灣時間。

只用 Python 標準庫，GitHub Actions 的收集器不用安裝 pandas 也能 import。

資料庫讀取順序（resolve_db_path）
--------------------------------
1. 環境變數 YOUBIKE_DB 有設定 → 用它指定的檔案（驗證雲端版本時用，不必改名 ntu_youbike.db）。
2. 專案裡有 ntu_youbike.db（本機完整資料庫，約 200 MB）→ 用它。
3. 否則用 web_data.db（tools/build_web_db.py 產生的精簡版，雲端用）。

時間
----
雲端主機（Streamlit Community Cloud、GitHub Actions）的系統時區是 UTC，
所以「現在幾點」「今天星期幾」一律用 taipei_now()／taipei_today()，不要用 datetime.now()。
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

ROOT = Path(__file__).resolve().parent
LOCAL_DB_PATH = ROOT / "ntu_youbike.db"
WEB_DB_PATH = ROOT / "web_data.db"
LIVE_CSV_DIR = ROOT / "data" / "live"
DB_ENV_VAR = "YOUBIKE_DB"

# Windows 沒有系統時區資料庫，由 tzdata 套件提供（requirements.txt 有列）。
# 萬一兩者都沒有，改用固定 UTC+8：臺灣沒有日光節約時間，結果相同。
try:
    TAIPEI_TZ = ZoneInfo("Asia/Taipei")
except ZoneInfoNotFoundError:
    TAIPEI_TZ = dt.timezone(dt.timedelta(hours=8), "Asia/Taipei")


def resolve_db_path() -> Path:
    """依上面的順序決定要讀哪個資料庫。"""
    override = os.environ.get(DB_ENV_VAR, "").strip()
    if override:
        path = Path(override)
        return path if path.is_absolute() else (ROOT / path)
    if LOCAL_DB_PATH.exists():
        return LOCAL_DB_PATH
    return WEB_DB_PATH


def _utc_now() -> dt.datetime:
    """現在的 UTC 時間（含時區）。測試用 mock 換掉這個函式，模擬在 UTC 主機上的任何時刻。"""
    return dt.datetime.now(dt.timezone.utc)


def taipei_now() -> dt.datetime:
    """現在的臺灣時間（不含時區資訊，跟資料庫裡的時間字串同一種格式）。

    從 UTC 換算，不看主機的系統時區，所以在 UTC 主機上也一樣是臺灣時間。
    """
    return _utc_now().astimezone(TAIPEI_TZ).replace(tzinfo=None)


def taipei_today() -> dt.date:
    """今天的日期（臺灣時間）。"""
    return taipei_now().date()
