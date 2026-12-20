"""臺大生活圈 YouBike 晴雨雙曲線 Streamlit 儀表板。"""

from __future__ import annotations

import datetime as dt
import http.client
import json
import math
import sqlite3
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import closing
from pathlib import Path

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

import academic_calendar
import app_config
import restock_need
import step5_prediction_model as prediction_model
import step6_live_collector as live_collector
from step3_prediction_engine import RESTOCK_SLOTS, get_station_weather_comparison


ROOT = Path(__file__).resolve().parent
# 本機有 ntu_youbike.db 就用它；雲端（Streamlit Community Cloud）沒有，改用精簡版 web_data.db。
# 環境變數 YOUBIKE_DB 可以指定別的檔案（見 app_config.resolve_db_path）。
DB_PATH = app_config.resolve_db_path()
# web_data.db 裡由 tools/build_web_db.py 先算好的表（本機完整資料庫沒有這些表）
WEB_META_TABLE = "web_meta"
WEB_SLOT_TABLE = "web_slot_summary"
WEB_STATIONS_TABLE = "web_stations"
WEEKDAYS = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
TIME_SLOTS = [f"{hour:02d}:{minute:02d}" for hour in range(24) for minute in (0, 30)]
WALK_SPEED_M_PER_MIN = 75
ALT_MAX_DISTANCE_M = 600  # 約步行 8 分鐘
ALT_MIN_COUNT = 3
RISK_ORDER = {"🟢 充裕": 0, "🟡 注意": 1, "🔴 高風險": 2}
DEFAULT_STATION_NAME = "YouBike2.0_捷運公館站(2號出口)"

# ---------------------------------------------------------------- 介面：分頁、資料標籤、說明文字
TAB_OVERVIEW = "📌 總覽"
TAB_NOW = "🚲 現在去借還得到嗎"
TAB_FORECAST = "📈 未來兩天好借好還嗎"
TAB_HISTORY = "☀️ 歷史晴雨比較"
TAB_NEARBY = "🗺️ 替代站與地圖"
TAB_RAIN = "🌧️ 下雨影響"
TAB_RESTOCK = "🚛 調度統計"
TAB_ABOUT = "📚 資料與模型說明"
# 依一般使用者需要的程度排序：先回答「現在／等一下借還得到嗎」，再看未來兩天、替代站、下雨，
# 歷史比較、調度統計、資料說明這些比較進階或給開發者看的內容放後面。
TAB_NAMES = [TAB_OVERVIEW, TAB_NOW, TAB_FORECAST, TAB_NEARBY, TAB_RAIN, TAB_HISTORY, TAB_RESTOCK, TAB_ABOUT]

# 四種資料性質 -> (徽章顏色, 白話說明)；每個區塊標題旁邊用同一組小標籤。
DATA_KINDS = {
    "推算資料": ("orange", "程式依站點目前車況、座標、時段與歷史天氣「推算」出來的 56 天歷史車況，不是官方紀錄。"),
    "真實紀錄": ("green", "臺北市政府公開的 YouBike 租借紀錄（每一筆借車、還車），整理成每站每小時的借還次數。"),
    "模型預測": ("violet", "用真實租借紀錄訓練的預測模型算出來的「平均會借／還幾次」，不是實際發生的數字。"),
    "即時資料": ("blue", "臺北市 YouBike 2.0 即時資料 API 現在回傳的車數（或收集器定時存下來的即時車數）。"),
}


def data_tag(kind: str) -> str:
    """區塊標題旁的資料標籤（Streamlit 彩色徽章語法）。"""
    return f":{DATA_KINDS[kind][0]}-badge[{kind}]"


def section(title: str, kind: str | None, what: str) -> None:
    """區塊標題（含資料標籤）；「這裡在看什麼」收進標題旁的 ⓘ 提示，畫面上不另外佔一段。"""
    st.subheader(f"{title} {data_tag(kind)}" if kind else title, help=what)


def page_intro(text: str) -> None:
    """每頁開頭的一句說明。"""
    st.markdown(f"👀 {text}")


# 時間軸圖一律明確指定 x 軸型別為日期：不要讓 plotly.js 依「第一條有資料的線」自動猜型別
# （例如只放圖例用、x = [None] 的線排在第一條時，會被猜成數字軸，日期長條就全部畫不出來）。
DATE_AXIS = {"type": "date"}


def see_tab(tab: str) -> str:
    return f"詳細請看「{tab}」頁"


# SQLite 的 strftime('%w') 以星期日 = 0；換算成 pandas 慣例的星期一 = 0。
WEEKDAY_SQL = "((CAST(strftime('%w', scraped_at) AS INTEGER) + 6) % 7)"
# 與 hour * 2 + (minute >= 30) 相同的 30 分鐘時間槽。
SLOT_SQL = (
    "(CAST(strftime('%H', scraped_at) AS INTEGER) * 2"
    " + CASE WHEN CAST(strftime('%M', scraped_at) AS INTEGER) >= 30 THEN 1 ELSE 0 END)"
)
# 對應原本 pd.to_datetime(errors="coerce") 後 dropna：無法解析的時間不納入。
VALID_TIME_SQL = "strftime('%s', scraped_at) IS NOT NULL"


def table_names(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def read_web_meta(conn: sqlite3.Connection) -> dict | None:
    """web_data.db 的 web_meta（key → JSON 值）；不是 web_data.db（沒有這張表）時回傳 None。"""
    if WEB_META_TABLE not in table_names(conn):
        return None
    return {key: json.loads(value) for key, value in conn.execute(f"SELECT key, value FROM {WEB_META_TABLE}")}


# 每站最新一筆（同站 scraped_at 唯一）；依最新時間、再依寫入順序排列。
STATIONS_LATEST_SQL = f"""
    SELECT s.*,
           {WEEKDAY_SQL.replace("scraped_at", "s.scraped_at")} AS weekday,
           CAST(strftime('%H', s.scraped_at) AS INTEGER) AS hour,
           {SLOT_SQL.replace("scraped_at", "s.scraped_at")} AS slot_idx
    FROM station_status AS s
    JOIN (
        SELECT station_id, MAX(scraped_at) AS latest
        FROM station_status
        WHERE {VALID_TIME_SQL}
        GROUP BY station_id
    ) AS latest ON latest.station_id = s.station_id AND latest.latest = s.scraped_at
    ORDER BY s.scraped_at, s.id
"""


def query_station_status_summary(conn: sqlite3.Connection) -> dict:
    """從 station_status 原始資料算 load_data() 要的東西（不依賴 Streamlit，build_web_db.py 也用這個函式）。

    回傳 slot_summary（DataFrame）、stations_raw（每站最新一筆，還沒整理型別）、
    column_types（station_status 欄位宣告型別）、total_rows、batch_count。
    """
    column_types = {row[1]: row[2].upper() for row in conn.execute("PRAGMA table_info(station_status)")}
    rainy_sql = "is_rainy" if "is_rainy" in column_types else "CASE WHEN COALESCE(rain_prob, 0) >= 60 THEN 1 ELSE 0 END"
    # NOT INDEXED：整表循序掃描比經由 (station_id, is_rainy, scraped_at) 索引逐列回表快得多。
    slot_summary = pd.read_sql_query(
        f"""
        SELECT station_id,
               {WEEKDAY_SQL} AS weekday,
               {SLOT_SQL} AS slot_idx,
               {rainy_sql} AS is_rainy,
               AVG(available_bikes) AS available_bikes,
               AVG(available_slots) AS available_slots,
               COUNT(*) AS sample_count
        FROM station_status NOT INDEXED
        WHERE {VALID_TIME_SQL}
        GROUP BY station_id, weekday, slot_idx, is_rainy
        ORDER BY station_id, weekday, slot_idx, is_rainy
        """,
        conn,
    )
    stations_raw = pd.read_sql_query(STATIONS_LATEST_SQL, conn)
    # 資料規模：先按 scraped_at 分組（走覆蓋索引），只對少量不重複時間做日期運算。
    total_rows, batch_count = conn.execute(
        f"""
        SELECT COALESCE(SUM(row_count), 0),
               COUNT(DISTINCT CASE WHEN strftime('%S', scraped_at) = '00'
                   THEN strftime('%Y-%m-%d %H', scraped_at)
                        || CASE WHEN CAST(strftime('%M', scraped_at) AS INTEGER) >= 30 THEN ':30' ELSE ':00' END
               END)
        FROM (SELECT scraped_at, COUNT(*) AS row_count FROM station_status GROUP BY scraped_at)
        WHERE {VALID_TIME_SQL}
        """
    ).fetchone()
    return {
        "slot_summary": slot_summary,
        "stations_raw": stations_raw,
        "column_types": column_types,
        "total_rows": int(total_rows),
        "batch_count": int(batch_count),
    }


def finish_stations(stations: pd.DataFrame, column_types: dict[str, str]) -> pd.DataFrame:
    """每站最新一筆 → 站點清單（本機與 web_data.db 共用同一段整理）。"""
    # 站點清單只有最新一筆，全為 NULL 的數值欄位要與原本全表載入時一樣是 float（NaN）。
    for name, declared_type in column_types.items():
        if declared_type in ("INTEGER", "REAL") and stations[name].dtype == object:
            stations[name] = pd.to_numeric(stations[name])
    if "is_rainy" not in stations:
        stations["is_rainy"] = (stations["rain_prob"].fillna(0) >= 60).astype(int)
    stations["scraped_at"] = pd.to_datetime(stations["scraped_at"], errors="coerce")
    return stations.reset_index(drop=True)


@st.cache_data
def load_data() -> tuple[pd.DataFrame, pd.DataFrame, int, int]:
    """以 SQL 彙整後載入：(時段彙整表, 站點清單, 總筆數, 半小時批次數)。

    時段彙整表：每個「站點 × 星期 × 30 分鐘時間槽 × 晴雨」一列，
    含平均可借車數 available_bikes、平均可還空位 available_slots 與筆數 sample_count。
    web_data.db 沒有 station_status 原始資料，直接讀 build_web_db.py 用同一個函式先算好的結果。
    """
    with closing(sqlite3.connect(DB_PATH)) as conn:
        meta = read_web_meta(conn)
        if meta is None:
            data = query_station_status_summary(conn)
        else:
            # 這兩張表的欄位沒有宣告型別，存進去的值跟原本查詢結果的值完全一樣。
            data = {
                "slot_summary": pd.read_sql_query(f"SELECT * FROM {WEB_SLOT_TABLE} ORDER BY rowid", conn),
                "stations_raw": pd.read_sql_query(f"SELECT * FROM {WEB_STATIONS_TABLE} ORDER BY rowid", conn),
                "column_types": meta["station_column_types"],
                "total_rows": int(meta["total_rows"]),
                "batch_count": int(meta["batch_count"]),
            }
    stations = finish_stations(data["stations_raw"], data["column_types"])
    return data["slot_summary"], stations, data["total_rows"], data["batch_count"]


@st.cache_data
def load_source_counts() -> dict[str, int] | None:
    """依 data_source 統計歷史車況筆數；資料表沒有 data_source 欄位時回傳 None。

    Step 1 爬蟲寫入的即時快照不帶 data_source（NULL），與 live_or_legacy 一併視為即時快照。
    """
    with closing(sqlite3.connect(DB_PATH)) as conn:
        meta = read_web_meta(conn)
        if meta is not None:
            return meta["source_counts"]
        return query_source_counts(conn)


def query_source_counts(conn: sqlite3.Connection) -> dict[str, int] | None:
    """load_source_counts() 的 SQL（build_web_db.py 也用這個函式）。"""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(station_status)")}
    if "data_source" not in columns:
        return None
    reconstructed, live, other = conn.execute(
        """
        SELECT COALESCE(SUM(data_source = 'spatial_temporal_reconstruction'), 0),
               COALESCE(SUM(data_source = 'live_or_legacy' OR data_source IS NULL), 0),
               COALESCE(SUM(data_source NOT IN ('spatial_temporal_reconstruction', 'live_or_legacy')), 0)
        FROM station_status
        """
    ).fetchone()
    return {"reconstructed": int(reconstructed), "live": int(live), "other": int(other)}


def render_source_note() -> None:
    try:
        counts = load_source_counts()
    except (OSError, sqlite3.Error):
        return
    if counts is None:
        return
    text = (
        f"資料來源：歷史車況 {counts['reconstructed']:,} 筆為推算資料（spatial_temporal_reconstruction），"
        f"{counts['live']:,} 筆為爬蟲抓到的即時快照"
    )
    if counts["other"]:
        text += f"，另有 {counts['other']:,} 筆為其他來源"
    text += "；推算資料的天氣（氣溫、雨量）來自 Open-Meteo 歷史天氣資料。"
    st.caption(text)


def risk_label(value: float, capacity: float, mode: str) -> str:
    ratio = value / max(capacity, 1)
    if ratio >= 0.30:
        return "🟢 充裕"
    if ratio >= 0.12:
        return "🟡 注意"
    return "🔴 高風險"


def next_restock_slot(slot_idx: int) -> int | None:
    """從選定時間槽（含）往後，找當天下一個調度時段；沒有則回傳 None。"""
    upcoming = sorted(slot for slot in RESTOCK_SLOTS if slot >= slot_idx)
    return upcoming[0] if upcoming else None


def restock_note(slot_idx: int) -> str | None:
    if slot_idx in RESTOCK_SLOTS:
        return f"🚛 這是假設的調度時段：車位可能在 15～30 分鐘內回補（假設，不是官方公告；{see_tab(TAB_RESTOCK)}）。"
    return None


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    radius = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    value = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return radius * 2 * math.asin(math.sqrt(value))


def slot_predictions(slot_summary: pd.DataFrame, weekday: int, slot_idx: int, is_rainy: int) -> pd.DataFrame:
    """各站在指定星期、時間槽、晴雨下的平均可借車數與空位數（取自 SQL 彙整表，平均定義不變）。"""
    data = slot_summary[
        (slot_summary["weekday"] == weekday)
        & (slot_summary["slot_idx"] == slot_idx)
        & (slot_summary["is_rainy"] == is_rainy)
    ]
    return data.set_index("station_id")[["available_bikes", "available_slots"]].sort_index()


def station_slot_predictions(slot_summary: pd.DataFrame, weekday: int, slot_idx: int) -> pd.DataFrame:
    """回傳以 station_id 為索引、含 sunny_/rainy_ 前綴的晴雨兩組預測值。"""
    sunny = slot_predictions(slot_summary, weekday, slot_idx, 0).add_prefix("sunny_")
    rainy = slot_predictions(slot_summary, weekday, slot_idx, 1).add_prefix("rainy_")
    return sunny.join(rainy, how="outer")


def find_nearby_alternatives(
    stations: pd.DataFrame,
    slot_summary: pd.DataFrame,
    target: pd.Series,
    weekday: int,
    slot_idx: int,
    mode: str,
    weather_mode: str,
) -> pd.DataFrame:
    """600 公尺內、預計數量 >= 3 且燈號為 🟢/🟡 的替代站，依燈號（🟢→🟡）再依距離排序取前 3。

    燈號沿用 risk_label() 判斷；🔴 高風險的站直接排除，不列入推薦。

    weather_mode 為 "sunny"／"rainy" 時以該天氣篩選排序；"compare" 以晴天為準。
    回傳欄位含 sunny_*/rainy_* 預測值、predicted（排序依據天氣的數量）、status、distance_m、walk_minutes。
    """
    rank_weather = "rainy" if weather_mode == "rainy" else "sunny"
    metric = "available_bikes" if mode == "Borrow" else "available_slots"
    options = stations[stations["station_id"] != target["station_id"]].dropna(subset=["lat", "lng"]).copy()
    options["distance_m"] = options.apply(
        lambda row: haversine_m(float(target["lat"]), float(target["lng"]), float(row["lat"]), float(row["lng"])),
        axis=1,
    )
    options = options[options["distance_m"] <= ALT_MAX_DISTANCE_M]
    options = options.merge(
        station_slot_predictions(slot_summary, weekday, slot_idx), left_on="station_id", right_index=True, how="left"
    )
    options["predicted"] = options[f"{rank_weather}_{metric}"]
    options = options[options["predicted"].notna() & (options["predicted"] >= ALT_MIN_COUNT)].copy()
    options["status"] = [
        risk_label(float(value), float(capacity or 1), mode)
        for value, capacity in zip(options["predicted"], options["total_capacity"].fillna(1))
    ]
    options = options[options["status"] != "🔴 高風險"].copy()
    options["status_rank"] = options["status"].map(RISK_ORDER)
    options = options.sort_values(["status_rank", "distance_m"], ascending=[True, True]).head(3)
    return options.assign(
        walk_minutes=lambda frame: (frame["distance_m"] / WALK_SPEED_M_PER_MIN).round().astype(int).clip(lower=1)
    )


TRIP_TABLES = ("trip_flow", "weather_hourly")
TRIP_MIN_SAMPLE = 3
TRIP_LINE_STYLES = {
    # (天氣, 指標) -> (圖例名稱, 顏色, 線型, 標記)；晴天綠色系實線、雨天藍色系虛線，與「歷史晴雨比較」頁的 24 小時曲線一致。
    ("sunny", "rent"): ("☀️ 晴天平均借車", "#10B981", "solid", "circle"),
    ("sunny", "return"): ("☀️ 晴天平均還車", "#065F46", "solid", "square"),
    ("rainy", "rent"): ("🌧️ 雨天平均借車", "#2563EB", "dash", "circle"),
    ("rainy", "return"): ("🌧️ 雨天平均還車", "#1E3A8A", "dash", "square"),
}


@st.cache_data
def trip_tables_ready() -> bool:
    """資料庫是否同時有 trip_flow 與 weather_hourly 兩張表。"""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    return all(name in names for name in TRIP_TABLES)


# 「歷史晴雨比較」頁真實借還次數的「資料期間」選項 -> academic_calendar 的期間名稱；None = 不篩選
TRIP_PERIOD_OPTIONS = {
    "上課期間": (academic_calendar.SCHOOL,),
    "寒暑假": (academic_calendar.WINTER, academic_calendar.SUMMER),
    "全部": None,
}
TRIP_PERIOD_DEFAULT = "上課期間"


def trip_period_spans(period: str) -> list[tuple[dt.date, dt.date]] | None:
    """「資料期間」選項對應的日期區間（臺大行事曆的每一段，含頭尾）；「全部」回傳 None。"""
    names = TRIP_PERIOD_OPTIONS[period]
    if names is None:
        return None
    return [(start, end) for start, end, name, _ in academic_calendar.PERIODS if name in names]


@st.cache_data
def load_trip_flow_summary(station_id: str, period: str = "全部") -> pd.DataFrame:
    """單一站點的「星期 × 小時 × 晴雨」平均借車、平均還車與樣本小時數。

    trip_flow 與 weather_hourly 以同日期、同小時 JOIN；星期換算成星期一 = 0。
    只查選定的站（走 trip_flow 主鍵索引），避免整表 113 萬列彙整拖慢首次載入。
    period 是 TRIP_PERIOD_OPTIONS 的選項：「上課期間」「寒暑假」只取臺大行事曆上
    該期間的日期（academic_calendar.PERIODS），「全部」不篩選日期。
    """
    spans = trip_period_spans(period)
    where = "t.station_id = ?"
    params: list[str] = [str(station_id)]
    if spans is not None:
        where += " AND (" + " OR ".join("t.obs_date BETWEEN ? AND ?" for _ in spans) + ")"
        params += [day.isoformat() for span in spans for day in span]
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return pd.read_sql_query(
            f"""
            WITH w AS (
                SELECT obs_date, hour, is_rainy,
                       (CAST(strftime('%w', obs_date) AS INTEGER) + 6) % 7 AS weekday
                FROM weather_hourly
                WHERE is_rainy IS NOT NULL
            )
            SELECT t.station_id,
                   w.weekday,
                   t.hour,
                   w.is_rainy,
                   AVG(t.rent_count) AS avg_rent,
                   AVG(t.return_count) AS avg_return,
                   COUNT(*) AS sample_hours
            FROM trip_flow AS t
            JOIN w ON w.obs_date = t.obs_date AND w.hour = t.hour
            WHERE {where}
            GROUP BY t.station_id, w.weekday, t.hour, w.is_rainy
            ORDER BY w.weekday, t.hour, w.is_rainy
            """,
            conn,
            params=params,
        )


@st.cache_data
def load_station_trip_dates(station_id: str) -> list[str]:
    """單一站點在 trip_flow 有資料的日期（遞增，走主鍵索引）。"""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return [
            row[0]
            for row in conn.execute(
                "SELECT DISTINCT obs_date FROM trip_flow WHERE station_id = ? ORDER BY obs_date",
                (str(station_id),),
            )
        ]


def describe_trip_period(period: str, dates: list[str]) -> str:
    """真實借還次數區塊的 caption：目前用的資料期間、實際涵蓋的日期範圍與天數。"""
    if not dates:
        return f"資料期間：{period}（本站沒有資料）"
    first, last = dt.date.fromisoformat(dates[0]), dt.date.fromisoformat(dates[-1])
    spans = trip_period_spans(period)
    if spans is None:
        return f"資料期間：全部（{first}～{last}，本站有資料 {len(dates)} 天，上課期間與寒暑假都算）"
    names = TRIP_PERIOD_OPTIONS[period]
    used = sum(academic_calendar.period_of(day) in names for day in dates)
    parts = []
    for start, end in spans:
        lo, hi = max(start, first), min(end, last)
        if lo <= hi:
            label = academic_calendar.period_of(lo)
            parts.append(f"{lo}～{hi}" + ("" if len(names) == 1 else f" {label}"))
    ranges = "、".join(parts) if parts else "租借紀錄範圍內沒有這個期間"
    return f"資料期間：{period}（{ranges}；本站有資料 {used} 天）。"


@st.cache_data
def load_trip_coverage() -> dict[str, object]:
    """租借紀錄整體涵蓋範圍：起訖日期、月份數、有資料天數與缺資料天數。

    以索引逐站跳躍取得不重複日期，不必掃描整張表。web_data.db 的 trip_flow 沒有 source_month 欄位，
    直接讀 build_web_db.py 用同一個函式先算好的結果。
    """
    with closing(sqlite3.connect(DB_PATH)) as conn:
        meta = read_web_meta(conn)
        if meta is not None:
            return meta["trip_coverage"]
        return query_trip_coverage(conn)


def query_trip_coverage(conn: sqlite3.Connection) -> dict[str, object]:
    """load_trip_coverage() 的 SQL（build_web_db.py 也用這個函式）。"""
    months = [
        row[0]
        for row in conn.execute(
            """
            WITH RECURSIVE m(v) AS (
                SELECT MIN(source_month) FROM trip_flow
                UNION ALL
                SELECT (SELECT MIN(source_month) FROM trip_flow WHERE source_month > m.v) FROM m WHERE m.v IS NOT NULL
            )
            SELECT v FROM m WHERE v IS NOT NULL
            """
        )
    ]
    first_date, last_date, date_count = conn.execute(
        """
        WITH RECURSIVE s(v) AS (
            SELECT MIN(station_id) FROM trip_flow
            UNION ALL
            SELECT (SELECT MIN(station_id) FROM trip_flow WHERE station_id > s.v) FROM s WHERE s.v IS NOT NULL
        ),
        d(sid, dt) AS (
            SELECT v, (SELECT MIN(obs_date) FROM trip_flow WHERE station_id = v) FROM s WHERE v IS NOT NULL
            UNION ALL
            SELECT sid, (SELECT MIN(obs_date) FROM trip_flow WHERE station_id = sid AND obs_date > dt)
            FROM d WHERE dt IS NOT NULL
        )
        SELECT MIN(dt), MAX(dt), COUNT(DISTINCT dt) FROM d WHERE dt IS NOT NULL
        """
    ).fetchone()
    if first_date is None:
        return {"first_date": None, "last_date": None, "month_count": 0, "date_count": 0, "missing_days": 0}
    total_days = (pd.Timestamp(last_date) - pd.Timestamp(first_date)).days + 1
    return {
        "first_date": first_date,
        "last_date": last_date,
        "month_count": len(months),
        "date_count": int(date_count),
        "missing_days": total_days - int(date_count),
    }


def render_trip_flow(target: pd.Series, weekday: int, hour: int, weather_mode: str) -> None:
    """「歷史晴雨比較」頁的真實借還次數：臺北市租借紀錄的真實借還流量（時間單位為小時）。"""
    period = st.radio(
        "資料期間",
        list(TRIP_PERIOD_OPTIONS),
        index=list(TRIP_PERIOD_OPTIONS).index(TRIP_PERIOD_DEFAULT),
        horizontal=True,
        key="trip_period",
        help="依臺大教務處行事曆區分。上課期間 = 學期中（含考試週）；寒暑假 = 寒假＋暑假；全部 = 不區分。"
        "寒暑假借車量明顯比上課期間少，混在一起平均會失真。",
    )
    try:
        if not trip_tables_ready():
            st.info("資料庫裡沒有 trip_flow 或 weather_hourly 資料表，暫時無法顯示真實借還流量。")
            return
        station_id = str(target["station_id"])
        summary = load_trip_flow_summary(station_id, period)
        station_dates = load_station_trip_dates(station_id)
        coverage = load_trip_coverage()
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.info(f"真實借還流量資料讀取失敗，暫時無法顯示：{exc}")
        return
    if not station_dates:
        st.info(f"{target['station_name']} 在臺北市租借紀錄中沒有借還資料，無法顯示真實借還流量。")
        return
    st.caption(describe_trip_period(period, station_dates))
    if summary.empty:
        st.info(f"{target['station_name']} 在「{period}」沒有借還資料，請換一個資料期間。")
        return

    day = summary[summary["weekday"] == weekday]
    weather_keys = {"sunny": 0, "rainy": 1}
    curves = {
        name: day[day["is_rainy"] == flag].set_index("hour").reindex(range(24))
        for name, flag in weather_keys.items()
    }

    def sample_note(count: float) -> str:
        if pd.isna(count) or count == 0:
            return "樣本：無資料"
        note = f"樣本 {int(count)} 小時"
        if count < TRIP_MIN_SAMPLE:
            note += "｜⚠️ 樣本少，僅供參考"
        return note

    def fmt(value: float, signed: bool = False) -> str:
        if pd.isna(value):
            return "無資料"
        return f"{value:+.2f} 次" if signed else f"{value:.2f} 次"

    st.caption(f"{target['station_name']}｜{period}｜{WEEKDAYS[weekday]} {hour:02d}:00～{hour:02d}:59 每小時平均借還次數")
    for name, label in (("sunny", "☀️ 晴天"), ("rainy", "🌧️ 雨天")):
        row = curves[name].loc[hour]
        count = row["sample_hours"]
        has_data = not pd.isna(count) and count > 0
        rent = row["avg_rent"] if has_data else float("nan")
        ret = row["avg_return"] if has_data else float("nan")
        net = ret - rent if has_data else float("nan")
        note = sample_note(count)
        cols = st.columns(3)
        cols[0].metric(f"{label}平均借車", fmt(rent))
        cols[0].caption(note)
        cols[1].metric(f"{label}平均還車", fmt(ret))
        cols[1].caption(note)
        cols[2].metric(f"{label}淨流量（還車 − 借車）", fmt(net, signed=True))
        cols[2].caption(f"{note}｜正數代表車子變多" if has_data else note)

    chart = go.Figure()
    shown = ("sunny", "rainy") if weather_mode == "compare" else (weather_mode,)
    for name in shown:
        curve = curves[name]
        for metric, column in (("rent", "avg_rent"), ("return", "avg_return")):
            legend, color, dash, symbol = TRIP_LINE_STYLES[(name, metric)]
            chart.add_trace(
                go.Scatter(
                    x=list(range(24)),
                    y=curve[column],
                    customdata=curve["sample_hours"].fillna(0).astype(int),
                    mode="lines+markers",
                    name=legend,
                    line=dict(color=color, width=3, dash=dash),
                    marker=dict(symbol=symbol, size=7),
                    hovertemplate="%{y:.2f} 次（樣本 %{customdata} 小時）",
                )
            )
    chart.add_vline(x=hour, line_dash="dash", line_color="#7C3AED", annotation_text=f"選定 {hour:02d} 點", annotation_position="bottom right")
    chart.update_layout(
        title="每小時平均借還次數（圓點 = 借、方塊 = 還；還 > 借 代表車變多）",
        height=430,
        xaxis=dict(
            title="時間（小時）",
            tickmode="array",
            tickvals=list(range(24)),
            ticktext=[f"{value:02d}:00" for value in range(24)],
            tickangle=-45,
        ),
        yaxis_title="每小時平均次數",
        hovermode="x unified",
    )
    st.plotly_chart(chart, width="stretch")

    if coverage["first_date"] is None:
        st.caption("時間單位為小時；租借紀錄沒有可用的日期。")
    else:
        st.caption(
            f"資料：臺北市 YouBike 公開租借紀錄 {coverage['first_date']}～{coverage['last_date']}"
            f"（{coverage['month_count']} 個月，有資料 {coverage['date_count']} 天，缺資料 {coverage['missing_days']} 天）；"
            "雨量 > 0.1 mm 算雨天，時間單位為小時。"
        )


FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_LAT = 25.0174  # 與 step4_trip_importer.py 歷史天氣同一個座標（臺大附近）
FORECAST_LNG = 121.5405
FORECAST_TIMEOUT_S = 10
FORECAST_HOURS = 48
FORECAST_RETRY_AFTER_S = 60  # 抓預報失敗後，這段時間內不重抓，避免每次互動都等逾時
RAIN_THRESHOLD_MM = 0.1  # 與資料庫 is_rainy 定義一致：> 0.1 mm 算下雨
TAIPEI_TZ = app_config.TAIPEI_TZ  # Asia/Taipei；「現在時間」一律用 app_config.taipei_now()
FORECAST_LINE_STYLES = {
    # 指標 -> (圖例名稱, 顏色, 標記)；沿用真實借還次數晴天借車／還車的配色。
    "rent": ("預測借車", "#10B981", "circle"),
    "return": ("預測還車", "#065F46", "square"),
}
FORECAST_ERRORS = (OSError, ValueError, KeyError, TypeError, http.client.HTTPException)


class ForecastError(Exception):
    """天氣預報抓不到或格式不對。"""


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_weather_forecast() -> pd.DataFrame:
    """Open-Meteo 逐時預報（今天 00:00 起 3 天，臺北時間），欄位：time、temperature、precipitation。

    只送座標、欄位與時區，不帶任何使用者資訊。失敗時丟出 ForecastError（不會被快取）。
    """
    query = urllib.parse.urlencode(
        {
            "latitude": FORECAST_LAT,
            "longitude": FORECAST_LNG,
            "hourly": "temperature_2m,precipitation",
            "timezone": "Asia/Taipei",
            "forecast_days": 3,
        }
    )
    try:
        with urllib.request.urlopen(f"{FORECAST_URL}?{query}", timeout=FORECAST_TIMEOUT_S) as response:
            payload = json.loads(response.read().decode("utf-8"))
        hourly = payload["hourly"]
        frame = pd.DataFrame(
            {
                "time": pd.to_datetime(hourly["time"]),
                "temperature": pd.to_numeric(pd.Series(hourly["temperature_2m"], dtype="object")),
                "precipitation": pd.to_numeric(pd.Series(hourly["precipitation"], dtype="object")),
            }
        )
    except FORECAST_ERRORS as exc:
        raise ForecastError(f"{type(exc).__name__}: {exc}") from exc
    result = frame.dropna().reset_index(drop=True)
    # 記下這份預報是什麼時候抓的（臺北時間），子區塊「現在車數 × 預測借還」的說明會用到。
    result.attrs["fetched_at"] = app_config.taipei_now()
    return result


@st.cache_data
def load_model_evaluation() -> dict | None:
    """讀 models/evaluation.json 的測試月份指標；檔案不存在或格式不對時回傳 None。"""
    try:
        evaluation = json.loads(prediction_model.EVAL_PATH.read_text(encoding="utf-8"))
        metrics = evaluation["test"]["metrics"]
        return {
            "month": evaluation["test"]["month"],
            **{
                f"{target}_{method}": float(metrics[target][method]["MAE"])
                for target in ("rent", "return")
                for method in ("model", "baseline")
            },
        }
    except (OSError, ValueError, KeyError, TypeError):
        return None


def weekday_short(day: dt.date) -> str:
    return WEEKDAYS[day.weekday()][-1]


def describe_periods(days: list[dt.date]) -> str:
    """說明一串日期分別屬於臺大行事曆的哪個期間，例如「12/20～12/27 上課期間、12/28 起寒假」。"""
    days = sorted(set(days))
    if not days:
        return ""
    groups: list[list] = []
    for day in days:
        name = academic_calendar.period_of(day)
        if groups and groups[-1][0] == name and (day - groups[-1][2]).days == 1:
            groups[-1][2] = day
        else:
            groups.append([name, day, day])
    shown = []
    for i, (name, start, end) in enumerate(groups):
        label = "不在行事曆範圍內（無法判斷期間）" if name == academic_calendar.UNKNOWN else name
        if i > 0:
            shown.append(f"{start:%m/%d} 起{label}")
        elif start == end:
            shown.append(f"{start:%m/%d} {label}")
        else:
            shown.append(f"{start:%m/%d}～{end:%m/%d} {label}")
    text = "、".join(shown)
    span = academic_calendar.period_span(days[-1])
    if span is not None:
        text += f"（這段{academic_calendar.period_of(days[-1])}到 {span[1]:%Y-%m-%d}）"
    return text


def period_note(days: list[dt.date]) -> str:
    """「未來兩天好借好還嗎」「下雨影響」頁的期間說明：日期屬於哪個期間，以及模型怎麼處理寒暑假。"""
    try:
        uses_period = prediction_model.load_model().get("period_mode", "none") != "none"
    except (OSError, ValueError):
        uses_period = False
    text = f"臺大行事曆：{describe_periods(days)}"
    text += "（模型已分開處理寒暑假）。" if uses_period else "（目前的模型沒有區分寒暑假）。"
    nxt = academic_calendar.next_change(max(days))
    if nxt is not None and academic_calendar.period_of(max(days)) == academic_calendar.SCHOOL:
        text += f"下一次換期間：{nxt[0]:%Y-%m-%d} 起{nxt[1]}。"
    return text


def get_forecast_or_error() -> tuple[pd.DataFrame | None, str | None]:
    """回傳 (預報, None) 或 (None, 錯誤說明)；失敗後短時間內直接回傳上次的錯誤，不重抓。"""
    failure = st.session_state.get("_forecast_failure")
    if failure and time.monotonic() < failure[0]:
        return None, failure[1]
    try:
        forecast = fetch_weather_forecast()
    except ForecastError as exc:
        message = str(exc)
        st.session_state["_forecast_failure"] = (time.monotonic() + FORECAST_RETRY_AFTER_S, message)
        return None, message
    st.session_state.pop("_forecast_failure", None)
    return forecast, None


# ---------------------------------------------------------------- 「未來兩天好借好還嗎」頁：淨流量白話化
# 淨流量 = 預測還車 − 預測借車（同一小時）。正的：還車的人多、車會變多；負的：借車的人多、車會變少。
NET_UP_LABEL = "車變多：比較好借、比較難還"
NET_DOWN_LABEL = "車變少：比較難借、比較好還"
NET_FLOW_COLORS = {"up": "#0D9488", "down": "#E11D48", "rain": "#93C5FD"}
# 白話重點的時段選取規則（pick_flow_highlights）：
# 1. 每小時淨流量的絕對值至少 NET_FLOW_MIN_ABS 次，而且至少是這 48 小時裡「同方向」最大絕對值的 NET_FLOW_MIN_SHARE 倍，
#    才算「明顯」（車變少跟最負的小時比、車變多跟最正的小時比）；
# 2. 相鄰、同方向（都是車變少或都是車變多）的明顯小時合併成一段；
# 3. 車變少、車變多各挑「整段淨流量加總」絕對值最大的前 NET_FLOW_TOP_N 段，每組再依時間先後排列。
NET_FLOW_MIN_ABS = 1.0
NET_FLOW_MIN_SHARE = 0.5
NET_FLOW_TOP_N = 2
FLOW_RULE_TEXT = (
    f"挑重點的規則：每小時淨流量（預測還車 − 預測借車）的絕對值至少 {NET_FLOW_MIN_ABS:g} 次、"
    f"而且至少是這 48 小時同方向最大值（車變少看最負、車變多看最正的那一小時）的 {NET_FLOW_MIN_SHARE:.0%}，"
    "才算明顯；相鄰而且同方向的明顯小時合併成一段，"
    f"「車變少」「車變多」各挑整段加總最多的前 {NET_FLOW_TOP_N} 段。"
)
FLOW_DETAIL_EXPANDER = "📊 看詳細的預測借車、還車次數"
FLOW_TEXT_EXPANDER = "📝 重點時段的文字說明與挑選規則"
# 圖上重點時段的短標籤與底色（車變少 = 難借、車變多 = 難還）
FLOW_SPAN_LABELS = {"down": "難借", "up": "難還"}


def net_flow_verdict(net: float) -> str:
    """一個小時（或一個情境）的淨流量（還車 − 借車）換成白話結論。"""
    if net > 0:
        return "車會變多：還車的人比借車的人多，比較好借車、比較難找到空位還車"
    if net < 0:
        return "車會變少：借車的人比還車的人多，比較難借到車、比較好還車"
    return "車數大致不變：預測借車和還車一樣多"


def pick_flow_highlights(window: pd.DataFrame) -> list[dict]:
    """依上面的規則從逐小時預測挑出白話重點的時段（不依賴 Streamlit）。

    window：需要 time、rent、return 欄位（precipitation 欄位可有可無）。
    回傳每段一個 dict：kind（"down" 車變少／"up" 車變多）、start、end（最後一小時的結束時間）、
    hours、total（整段淨流量加總）、peak（整段絕對值最大的一小時淨流量）、rainy（整段有沒有預報下雨的小時）。
    先列車變少、再列車變多，各自依時間先後排列。
    """
    if window.empty:
        return []
    times = [pd.Timestamp(moment) for moment in window["time"]]
    net = [float(ret) - float(rent) for rent, ret in zip(window["rent"], window["return"])]
    rain = (
        [float(value) > RAIN_THRESHOLD_MM for value in window["precipitation"]]
        if "precipitation" in window.columns
        else [False] * len(net)
    )
    # 門檻分方向算：車變少看最負的那一小時、車變多看最正的那一小時，避免一邊特別大時另一邊完全不列。
    cutoff_up = max(NET_FLOW_MIN_ABS, NET_FLOW_MIN_SHARE * max(max(net), 0.0))
    cutoff_down = max(NET_FLOW_MIN_ABS, NET_FLOW_MIN_SHARE * max(-min(net), 0.0))
    spans: list[dict] = []
    current = None
    for moment, value, rainy in zip(times, net, rain):
        kind = "up" if value >= cutoff_up else "down" if value <= -cutoff_down else None
        if kind is None:
            current = None
            continue
        if current is not None and current["kind"] == kind and current["end"] == moment:
            current["end"] = moment + pd.Timedelta(hours=1)
            current["hours"] += 1
            current["total"] += value
            current["rainy"] = current["rainy"] or rainy
            if abs(value) > abs(current["peak"]):
                current["peak"] = value
        else:
            current = {
                "kind": kind,
                "start": moment,
                "end": moment + pd.Timedelta(hours=1),
                "hours": 1,
                "total": value,
                "peak": value,
                "rainy": rainy,
            }
            spans.append(current)
    picked = []
    for kind in ("down", "up"):
        group = [span for span in spans if span["kind"] == kind]
        top = sorted(group, key=lambda span: abs(span["total"]), reverse=True)[:NET_FLOW_TOP_N]
        picked.extend(sorted(top, key=lambda span: span["start"]))
    return picked


def describe_span_time(start, end, today: dt.date) -> str:
    """例如「明天 12/21（一）08:00～10:00」；跨日時結束寫「24:00」或「隔天 HH:00」。"""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    relative = {0: "今天 ", 1: "明天 ", 2: "後天 "}.get((start.date() - today).days, "")
    if end.date() == start.date():
        end_text = f"{end:%H}:00"
    elif end.hour == 0 and (end.date() - start.date()).days == 1:
        end_text = "24:00"
    else:
        end_text = f"隔天 {end:%H}:00"
    return f"{relative}{start:%m/%d}（{weekday_short(start.date())}）{start:%H}:00～{end_text}"


def flow_highlight_text(span: dict, today: dt.date) -> str:
    """一段白話重點，例如「明天 08:00～10:00 借車的人比還車的人多……要借車請早點到」。"""
    when = describe_span_time(span["start"], span["end"], today)
    rain = "，這段時間預報會下雨" if span["rainy"] else ""
    amount = "預測" if span["hours"] == 1 else f"{span['hours']} 小時預測合計"
    if span["kind"] == "down":
        return (
            f"**{when}** 借車的人比還車的人多（{amount}少 {abs(span['total']):.1f} 台{rain}），"
            "車會變少、越來越難借到車，要借車請早點到。"
        )
    return (
        f"**{when}** 還車的人比借車的人多（{amount}多 {span['total']:.1f} 台{rain}），"
        "車會變多、空位可能不夠，要還車可以考慮旁邊的站。"
    )


def render_scenario(station_id: str, station_name: str) -> None:
    """情境試算：自選日期、小時、雨量、氣溫，不需要網路。"""
    now = app_config.taipei_now()
    with st.expander("🧮 情境試算：自己設定日期、小時、雨量、氣溫"):
        cols = st.columns(4)
        day = cols[0].date_input("日期", value=now.date(), key="scenario_date")
        hour = cols[1].selectbox("小時", list(range(24)), index=now.hour, format_func=lambda h: f"{h:02d}:00", key="scenario_hour")
        rain = cols[2].slider("雨量（mm／小時）", 0.0, 20.0, 0.0, 0.5, key="scenario_rain")
        temp = cols[3].slider("氣溫（°C）", 5.0, 38.0, 25.0, 0.5, key="scenario_temp")
        try:
            rent, ret = prediction_model.predict(station_id, day.isoformat(), hour, rain, temp)
        except (KeyError, ValueError) as exc:
            st.info(f"這個情境無法預測：{exc}")
            return
        st.caption(
            f"{station_name}｜{day:%Y-%m-%d}（{weekday_short(day)}）{hour:02d}:00～{hour:02d}:59，雨量 {rain:g} mm、氣溫 {temp:g} °C"
            f"｜{period_note([day])}"
        )
        net = ret - rent
        result = st.columns(3)
        result[0].metric("情境預測借車", f"{rent:.2f} 次")
        result[1].metric("情境預測還車", f"{ret:.2f} 次")
        result[2].metric("情境淨流量（還車 − 借車）", f"{net:+.2f} 次")
        st.markdown(f"➡️ **這個情境下：** {net_flow_verdict(net)}。")


def prepare_forecast(target: pd.Series) -> dict:
    """天氣預報 × 預測模型，算好未來 48 小時逐小時借車、還車預測（不畫任何東西）。

    回傳 dict：now、stop（模型讀不到或沒有這個站：情境試算也不顯示）、notice（(st 函式名稱, 文字) 或 None）、
    forecast_reason、window（48 小時預測，失敗時 None）、projection_window（前 12 小時）、projection_reason。
    「未來兩天好借好還嗎」頁用 window，「現在去借還得到嗎」頁用 projection_window。
    """
    station_id = str(target["station_id"])
    station_name = str(target["station_name"])
    now = app_config.taipei_now()
    prep = {
        "now": now,
        "stop": False,
        "notice": None,
        "forecast_reason": None,
        "window": None,
        "projection_window": None,
        "projection_reason": None,
    }
    try:
        prediction_model.load_model()
    except (OSError, ValueError) as exc:
        prep.update(
            stop=True,
            notice=("info", f"找不到可用的預測模型參數（models/prediction_model.json），暫時無法顯示借還預測：{exc}"),
            forecast_reason="預測模型讀不到",
            projection_reason="預測模型讀不到，無法推估未來 12 小時車數。",
        )
        return prep
    try:
        prediction_model.resolve_station(station_id)
    except KeyError:
        prep.update(
            stop=True,
            notice=("info", f"{station_name} 在預測模型的訓練資料裡沒有借還紀錄，無法預測這個站。"),
            forecast_reason="預測模型沒有這個站的借還紀錄",
            projection_reason=f"預測模型沒有 {station_name} 的借還資料，無法推估未來 12 小時車數。",
        )
        return prep

    forecast, error = get_forecast_or_error()
    if forecast is None:
        prep.update(
            notice=("warning", f"目前抓不到 Open-Meteo 天氣預報（{error}），先不顯示未來 48 小時預測；可以用下面的情境試算自己設定天氣。"),
            forecast_reason="抓不到天氣預報",
            projection_reason="抓不到天氣預報，沒有預測借還量可以累加，先不推估未來 12 小時車數（也先不抓即時車數）。",
        )
        return prep
    start = pd.Timestamp(now.replace(minute=0, second=0, microsecond=0))
    window = forecast[forecast["time"] >= start].head(FORECAST_HOURS).copy()
    if len(window) < FORECAST_HOURS:
        prep.update(
            notice=("warning", f"天氣預報只有 {len(window)} 個小時的資料（需要 {FORECAST_HOURS} 小時），先不顯示未來 48 小時預測。"),
            forecast_reason="天氣預報的小時數不夠",
            projection_reason="天氣預報的小時數不夠，先不推估未來 12 小時車數（也先不抓即時車數）。",
        )
        return prep
    try:
        predicted = [
            prediction_model.predict(station_id, moment.date().isoformat(), moment.hour, rain, temp)
            for moment, rain, temp in zip(window["time"], window["precipitation"], window["temperature"])
        ]
    except (KeyError, ValueError) as exc:
        prep.update(
            notice=("info", f"{station_name} 的預測模型資料不完整，無法預測未來 48 小時：{exc}"),
            forecast_reason="預測模型資料不完整",
            projection_reason="預測模型資料不完整，無法推估未來 12 小時車數。",
        )
        return prep
    window["rent"] = [value[0] for value in predicted]
    window["return"] = [value[1] for value in predicted]
    projection_window = window.head(PROJECTION_HOURS).reset_index(drop=True)
    projection_window.attrs["fetched_at"] = forecast.attrs.get("fetched_at")
    prep.update(window=window, projection_window=projection_window)
    return prep


def render_forecast_prediction(target: pd.Series, prep: dict, facts: dict | None = None) -> None:
    """「未來兩天好借好還嗎」頁：48 小時淨流量（車變多／變少）的白話重點與圖，詳細借還次數收在 expander 裡。

    facts：給「總覽」頁用的字典，這裡只把已經算好的結果（或抓不到的原因）放進去，不另外計算。
    """
    facts = {} if facts is None else facts
    station_id = str(target["station_id"])
    station_name = str(target["station_name"])
    if prep["notice"] is not None:
        level, text = prep["notice"]
        getattr(st, level)(text)
    if prep["forecast_reason"] is not None:
        facts["forecast_reason"] = prep["forecast_reason"]
    if prep["stop"]:
        return
    window = prep["window"]
    if window is not None:
        render_forecast_chart(window, station_name, prep["now"])
        facts["forecast_window"] = window
        facts["forecast_now"] = prep["now"]
    render_scenario(station_id, station_name)

    evaluation = load_model_evaluation()
    if evaluation is None:
        st.caption("找不到 models/evaluation.json，無法顯示模型準確度。")
    else:
        st.caption(
            f"模型準確度（測試月份 {evaluation['month']}，MAE）："
            f"借車 模型 {evaluation['rent_model']:.2f} 次 vs. 基準 {evaluation['rent_baseline']:.2f} 次；"
            f"還車 模型 {evaluation['return_model']:.2f} 次 vs. 基準 {evaluation['return_baseline']:.2f} 次"
            f"｜{see_tab(TAB_ABOUT)}"
        )


def rain_spans(window: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """預報會下雨（> RAIN_THRESHOLD_MM）的連續小時合併成 (開始, 結束)。"""
    spans: list[list] = []
    for moment, rain in zip(window["time"], window["precipitation"]):
        if float(rain) <= RAIN_THRESHOLD_MM:
            continue
        moment = pd.Timestamp(moment)
        if spans and spans[-1][1] == moment:
            spans[-1][1] = moment + pd.Timedelta(hours=1)
        else:
            spans.append([moment, moment + pd.Timedelta(hours=1)])
    return [(start, end) for start, end in spans]


def flow_summary_line(highlights: list[dict], today: dt.date) -> str:
    """圖上方唯一的一行總結：幾段難借、幾段難還，以及最明顯的那一段。"""
    if not highlights:
        return "🔎 接下來 48 小時沒有明顯「借比還多」或「還比借多」的時段，車數大致持平。"
    downs = sum(span["kind"] == "down" for span in highlights)
    ups = len(highlights) - downs
    top = max(highlights, key=lambda span: abs(span["total"]))
    amount = f"{'少' if top['kind'] == 'down' else '多'} {abs(top['total']):.1f} 台"
    return (
        f"🔎 **重點時段已標在圖上：** 🔻難借 {downs} 段、🔺難還 {ups} 段；最明顯是 "
        f"**{describe_span_time(top['start'], top['end'], today)} {FLOW_SPAN_LABELS[top['kind']]}**（預測{amount}）。"
    )


def render_forecast_chart(window: pd.DataFrame, station_name: str, now: dt.datetime | None = None) -> None:
    def label(moment: pd.Timestamp) -> str:
        return f"{moment:%m/%d}（{weekday_short(moment.date())}）{moment:%H}:00"

    today = (now or app_config.taipei_now()).date()
    net = window["return"] - window["rent"]
    highlights = pick_flow_highlights(window)
    st.markdown(flow_summary_line(highlights, today))

    chart = go.Figure()
    for start, end in rain_spans(window):
        chart.add_vrect(x0=start, x1=end, fillcolor=NET_FLOW_COLORS["rain"], opacity=0.3, layer="below", line_width=0)
    custom = list(zip(window["rent"], window["return"], window["precipitation"]))
    for kind, mask, legend in (("up", net > 0, f"🔺 {NET_UP_LABEL}"), ("down", net < 0, f"🔻 {NET_DOWN_LABEL}")):
        chart.add_trace(
            go.Bar(
                x=window["time"][mask],
                y=net[mask],
                # 每根長條畫滿它代表的那一小時（07:00 的長條畫在 07:00～08:00），跟下雨、重點時段的底色對齊。
                xperiod=3_600_000,
                xperiodalignment="middle",
                customdata=[row for row, keep in zip(custom, mask) if keep],
                name=legend,
                marker_color=NET_FLOW_COLORS[kind],
                hovertemplate="淨流量 %{y:+.2f} 次（還 %{customdata[1]:.2f} − 借 %{customdata[0]:.2f}），雨量 %{customdata[2]:.1f} mm",
            )
        )
    # 只放圖例用的「下雨」方塊：x 給第一個小時（y 為空，不畫點），而且排在長條後面，不會影響 x 軸判斷。
    chart.add_trace(
        go.Scatter(
            x=[window["time"].iloc[0]],
            y=[None],
            mode="markers",
            marker=dict(symbol="square", size=12, color=NET_FLOW_COLORS["rain"]),
            name="🌧️ 預報會下雨的時段",
            hoverinfo="skip",
        )
    )
    # 重點時段直接標在圖上：底色區塊 + 長條末端的短標籤（難借／難還、整段合計、時段）。
    for span in highlights:
        kind = span["kind"]
        chart.add_vrect(
            x0=span["start"], x1=span["end"], fillcolor=NET_FLOW_COLORS[kind], opacity=0.12, layer="below", line_width=0
        )
        chart.add_annotation(
            x=span["start"] + (span["end"] - span["start"]) / 2,
            y=span["peak"],
            text=(
                f"{'🔻' if kind == 'down' else '🔺'}<b>{FLOW_SPAN_LABELS[kind]}</b> {span['total']:+.1f}"
                f"<br>{span['start']:%m/%d %H}:00～{span['end']:%H}:00"
            ),
            showarrow=True,
            arrowhead=0,
            ax=0,
            ay=36 if kind == "down" else -36,
            font=dict(size=11, color=NET_FLOW_COLORS[kind]),
            bgcolor="rgba(255,255,255,0.85)",
        )
    lo, hi = min(float(net.min()), 0.0), max(float(net.max()), 0.0)
    pad = max((hi - lo) * 0.35, 1.0)  # 上下留空間給標籤
    chart.add_hline(y=0, line_color="#6B7280", line_width=1)
    chart.update_layout(
        title="每小時淨流量（還 − 借）：往上車變多、往下車變少",
        height=460,
        xaxis=dict(DATE_AXIS, title="日期時間", tickformat="%m/%d %H:00", tickangle=-45),
        yaxis=dict(title="淨流量（次）", zeroline=True, range=[lo - pad, hi + pad]),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        barmode="relative",
        margin=dict(t=120),
        title_y=0.98,
        title_yanchor="top",
    )
    st.plotly_chart(chart, width="stretch")
    first, last = window["time"].iloc[0], window["time"].iloc[-1]
    st.caption(
        f"{station_name}｜{label(first)}～{label(last)} 逐小時預測｜天氣：Open-Meteo 預報"
        f"（臺大附近 {FORECAST_LAT}, {FORECAST_LNG}，快取 30 分鐘，雨量 > {RAIN_THRESHOLD_MM} mm 算下雨）｜"
        f"{period_note([moment.date() for moment in window['time']])}"
    )

    with st.expander(FLOW_TEXT_EXPANDER):
        if highlights:
            st.markdown("\n".join(f"- {'🔻' if span['kind'] == 'down' else '🔺'} {flow_highlight_text(span, today)}" for span in highlights))
        else:
            st.markdown("- 接下來 48 小時沒有明顯「借比還多」或「還比借多」的時段，車數大致持平。")
        st.caption(FLOW_RULE_TEXT)

    with st.expander(FLOW_DETAIL_EXPANDER):
        render_flow_detail(window, label)


def render_flow_detail(window: pd.DataFrame, label) -> None:
    """原本的「預測借車次數、預測還車次數」指標與圖（放在 expander 裡）。"""
    peak_rent = window.loc[window["rent"].idxmax()]
    peak_return = window.loc[window["return"].idxmax()]
    rainy_hours = int((window["precipitation"] > RAIN_THRESHOLD_MM).sum())
    cols = st.columns(3)
    cols[0].metric("預測借車最多的小時", f"{label(peak_rent['time'])}｜{peak_rent['rent']:.1f} 次")
    cols[1].metric("預測還車最多的小時", f"{label(peak_return['time'])}｜{peak_return['return']:.1f} 次")
    cols[2].metric("48 小時內預報會下雨的小時數", f"{rainy_hours} 小時")

    chart = go.Figure()
    chart.add_trace(
        go.Bar(
            x=window["time"],
            y=window["precipitation"],
            name="🌧️ 預報雨量",
            marker_color="#2563EB",
            opacity=0.35,
            yaxis="y2",
            hovertemplate="%{y:.1f} mm",
        )
    )
    for metric in ("rent", "return"):
        legend, color, symbol = FORECAST_LINE_STYLES[metric]
        chart.add_trace(
            go.Scatter(
                x=window["time"],
                y=window[metric],
                mode="lines+markers",
                name=legend,
                line=dict(color=color, width=3),
                marker=dict(symbol=symbol, size=6),
                hovertemplate="%{y:.2f} 次",
            )
        )
    rain_max = float(window["precipitation"].max())
    chart.update_layout(
        title="預測每小時借車（圓點）、還車（方塊）；淡藍長條 = 雨量（右軸）",
        height=430,
        xaxis=dict(DATE_AXIS, title="日期時間", tickformat="%m/%d %H:00", tickangle=-45),
        yaxis=dict(title="預測每小時次數", rangemode="tozero"),
        yaxis2=dict(
            title="預報雨量（mm）",
            overlaying="y",
            side="right",
            range=[0, max(rain_max * 1.2, 5)],
            showgrid=False,
        ),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(t=120),
        title_y=0.98,
        title_yanchor="top",
    )
    st.plotly_chart(chart, width="stretch")


# ---------------------------------------------------------------- 「現在去借還得到嗎」頁：現在車數 × 預測借還
LIVE_URL = "https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json"
LIVE_TIMEOUT_S = 10
LIVE_RETRY_AFTER_S = 60  # 抓即時資料失敗後，這段時間內不重抓
PROJECTION_HOURS = 12
PROJECTION_TITLE = "現在車數 × 預測借還：未來 12 小時車數推估"
PROJECTION_WHAT = "從現在的車數出發，逐小時加上預測還車、減掉預測借車，估計 12 小時內會不會沒車或滿站。"
EMPTY_BELOW = 1.0  # 估計車數不到 1 台算「可能沒車」
FULL_WITHIN = 1.0  # 估計空位不到 1 格算「可能滿站」
PROJECTION_COLORS = {"level": "#7C3AED", "rent": "#10B981", "return": "#065F46", "empty": "#DC2626", "full": "#F97316"}


class LiveDataError(Exception):
    """YouBike 即時資料抓不到或格式不對。"""


def parse_live_record(record: dict) -> dict:
    """把即時資料的一筆站點資料整理成固定欄位；缺必要欄位時丟出 KeyError／ValueError／TypeError。"""
    return {
        "station_id": str(record["sno"]),
        "station_name": str(record.get("sna") or ""),
        "bikes": int(float(record["available_rent_bikes"])),
        "slots": int(float(record["available_return_bikes"])),
        "capacity": int(float(record["Quantity"])) if record.get("Quantity") not in (None, "") else None,
        "updated": str(record.get("infoTime") or record.get("mday") or record.get("updateTime") or "未提供"),
        "active": str(record.get("act", "1")) == "1",
    }


@st.cache_data(ttl=120, show_spinner=False)
def fetch_live_station(station_id: str) -> dict | None:
    """臺北市 YouBike 2.0 即時資料裡主站點那一筆；即時資料裡沒有這站時回傳 None。

    只對固定網址發 GET，不加任何自訂標頭、不帶使用者資訊。失敗時丟出 LiveDataError（不會被快取）。
    """
    try:
        with urllib.request.urlopen(LIVE_URL, timeout=LIVE_TIMEOUT_S) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("retVal") or payload.get("data") or []
        if not isinstance(payload, list):
            raise ValueError("回應不是站點清單")
        record = next(
            (item for item in payload if isinstance(item, dict) and str(item.get("sno")) == str(station_id)), None
        )
        if record is None:
            return None
        live = parse_live_record(record)
    except FORECAST_ERRORS as exc:
        raise LiveDataError(f"{type(exc).__name__}: {exc}") from exc
    live["fetched_at"] = app_config.taipei_now()
    return live


def get_live_or_error(station_id: str) -> tuple[dict | None, str | None]:
    """回傳 (即時資料或 None, 錯誤說明或 None)；失敗後短時間內直接回傳上次的錯誤，不重抓。"""
    failure = st.session_state.get("_live_failure")
    if failure and time.monotonic() < failure[0]:
        return None, failure[1]
    try:
        live = fetch_live_station(str(station_id))
    except LiveDataError as exc:
        message = str(exc)
        st.session_state["_live_failure"] = (time.monotonic() + LIVE_RETRY_AFTER_S, message)
        return None, message
    st.session_state.pop("_live_failure", None)
    return live, None


def project_bike_counts(
    current_bikes: float,
    capacity: float,
    now: dt.datetime,
    hour_starts,
    rent,
    ret,
) -> pd.DataFrame:
    """從現在車數出發，逐小時加上「預測還車 − 預測借車」，推估每小時結束時的車數（不依賴 Streamlit）。

    hour_starts：每個小時的開始時間（臺北時間、不含時區）；rent／ret：該小時的預測借車、還車次數（一整個小時的量）。
    已經過去的部分不算：例如現在 14:20，14:00～15:00 這一小時只算剩下的 40/60。
    estimate：限制在 0～capacity 之間的估計車數（借不到車時借車不再發生、滿站時還車被擋）。
    unclamped：不設上下限時的累加結果；shortage／overflow 是它低於 0 或高於 capacity 的量，
    代表借車／還車需求可能有多少沒被滿足。
    """
    capacity = float(capacity)
    level = min(max(float(current_bikes), 0.0), capacity)
    raw = level
    rows = []
    for start, rent_count, return_count in zip(hour_starts, rent, ret):
        start = pd.Timestamp(start)
        end = start + pd.Timedelta(hours=1)
        effective = max(start, pd.Timestamp(now))
        fraction = min(max((end - effective) / pd.Timedelta(hours=1), 0.0), 1.0)
        rent_part = float(rent_count) * fraction
        return_part = float(return_count) * fraction
        net = return_part - rent_part
        raw += net
        level = min(max(level + net, 0.0), capacity)
        rows.append(
            {
                "hour_start": effective,
                "hour_end": end,
                "fraction": fraction,
                "rent": rent_part,
                "return": return_part,
                "estimate": level,
                "unclamped": raw,
                "shortage": max(0.0, -raw),
                "overflow": max(0.0, raw - capacity),
            }
        )
    return pd.DataFrame(rows)


def summarize_projection(frame: pd.DataFrame, current_bikes: float, capacity: float) -> dict:
    """最早沒車／滿站的那一小時（開始, 結束），現在就沒車／滿站時為 "now"；沒有時為 None。"""
    capacity = float(capacity)
    current = min(max(float(current_bikes), 0.0), capacity)

    def first_hit(condition) -> tuple | str | None:
        if condition(current):
            return "now"
        for row in frame.itertuples():
            if condition(row.estimate):
                return (row.hour_start, row.hour_end)
        return None

    return {
        "empty": first_hit(lambda value: value < EMPTY_BELOW),
        "full": first_hit(lambda value: value > capacity - FULL_WITHIN),
        "final": float(frame["estimate"].iloc[-1]) if not frame.empty else current,
        "final_time": frame["hour_end"].iloc[-1] if not frame.empty else None,
        "max_shortage": float(frame["shortage"].max()) if not frame.empty else 0.0,
        "max_overflow": float(frame["overflow"].max()) if not frame.empty else 0.0,
    }


def format_moment(moment) -> str:
    moment = pd.Timestamp(moment)
    return f"{moment:%m/%d}（{weekday_short(moment.date())}）{moment:%H:%M}"


def format_hit(hit) -> str:
    if hit is None:
        return "12 小時內不會"
    if hit == "now":
        return "現在"
    start, end = hit
    return f"{format_moment(start)}～{pd.Timestamp(end):%H:%M} 之間"


def render_projection_section() -> None:
    section(PROJECTION_TITLE, "即時資料", PROJECTION_WHAT)


def render_live_projection_unavailable(reason: str, facts: dict | None = None) -> None:
    render_projection_section()
    st.info(reason)
    if facts is not None:
        facts["live_reason"] = reason


def nearby_options(
    kind: str,
    hit,
    now: dt.datetime,
    window: pd.DataFrame,
    target: pd.Series,
    stations: pd.DataFrame | None,
    slot_summary: pd.DataFrame | None,
) -> tuple[pd.DataFrame | None, str]:
    """沒車／滿站那一小時的替代站：沿用「替代站與地圖」頁的 find_nearby_alternatives()，
    以出事那一小時的星期、時段、預報晴雨查詢。回傳 (替代站或 None, 查詢條件說明)。"""
    if stations is None or slot_summary is None:
        return None, ""
    moment = pd.Timestamp(now) if hit == "now" else pd.Timestamp(hit[0])
    mode = "Borrow" if kind == "empty" else "Return"
    hour_row = window[window["time"] == moment.floor("h")]
    rainy = bool(not hour_row.empty and float(hour_row["precipitation"].iloc[0]) > RAIN_THRESHOLD_MM)
    slot_idx = moment.hour * 2 + (1 if moment.minute >= 30 else 0)
    try:
        options = find_nearby_alternatives(
            stations, slot_summary, target, moment.weekday(), slot_idx, mode, "rainy" if rainy else "sunny"
        )
    except (KeyError, ValueError, TypeError):
        return None, ""
    condition = (
        f"（條件：{WEEKDAYS[moment.weekday()]} {TIME_SLOTS[slot_idx]}、"
        f"{'雨天' if rainy else '晴天'}、{'借車' if mode == 'Borrow' else '還車'}"
    )
    return options, condition


def alternative_hint(kind: str, hit, options: pd.DataFrame | None, condition: str) -> str:
    """沒車／滿站時的提示文字（替代站由 nearby_options() 查好）。"""
    when = "現在" if hit == "now" else f" {format_hit(hit)} "
    text = (
        f"估計{when}可能{'沒車可借' if kind == 'empty' else '滿站、沒有空位可還'}，"
        f"替代站見「{TAB_NEARBY}」頁"
    )
    if options is None:
        return text + "。"
    if options.empty:
        return text + condition + f"：600 公尺內沒有車況足夠的替代站）。"
    names = "、".join(
        f"{short_station_name(str(row.station_name))}（{row.status}，步行約 {int(row.walk_minutes)} 分鐘）"
        for row in options.itertuples()
    )
    return text + condition + f"：{names}）。"


def first_alternative_name(options: pd.DataFrame | None) -> str | None:
    if options is None or options.empty:
        return None
    return short_station_name(str(options["station_name"].iloc[0]))


def projection_conclusion(bikes: int, summary: dict, empty_alt: str | None = None, full_alt: str | None = None) -> str:
    """12 小時推估的一句白話結論（不依賴 Streamlit）。

    bikes：即時資料的可借車數；summary：summarize_projection() 的結果；
    empty_alt／full_alt：會沒車／會滿站時推薦的附近替代站名稱（沒有就寫「附近的站」）。
    """
    empty, full = summary["empty"], summary["full"]
    borrow_alt = f"附近的 {empty_alt} 站" if empty_alt else "附近的站"
    return_alt = f"附近的 {full_alt} 站" if full_alt else "附近的站"
    if empty == "now":
        text = f"現在只有 {bikes} 台車，已經借不到車，建議直接改去{borrow_alt}借。"
    elif empty is not None:
        text = f"現在有 {bikes} 台車，預估 {format_hit(empty)}會被借光，要借車請提早出發，或改去{borrow_alt}。"
    else:
        text = (
            f"現在有 {bikes} 台車，預估接下來 12 小時都不會被借光（12 小時後約 {summary['final']:.1f} 台），"
            "現在或等一下去借應該都借得到。"
        )
    if full == "now":
        text += f"另外現在已經停滿、沒有空位，要還車請改還到{return_alt}。"
    elif full is not None:
        text += f"另外預估 {format_hit(full)}可能停滿，要還車請提早，或改還到{return_alt}。"
    elif empty is None:
        text += "還車也不會遇到滿站。"
    return text


def show_conclusion(text: str, summary: dict) -> None:
    """白話結論：現在就沒車／滿站（🔴）或 12 小時內會沒車／滿站（🟡）用黃色提醒框，都不會用綠色（🟢）。

    不用 st.error：紅色錯誤框留給「程式出錯」，測試也以畫面上沒有 st.error 當作沒出錯的條件。
    """
    message = f"**結論：** {text}（預估，不含調度）"
    if summary["empty"] == "now" or summary["full"] == "now":
        st.warning(message, icon="🔴")
    elif summary["empty"] is not None or summary["full"] is not None:
        st.warning(message, icon="🟡")
    else:
        st.success(message, icon="🟢")


def render_live_projection(
    target: pd.Series,
    window: pd.DataFrame,
    now: dt.datetime,
    stations: pd.DataFrame | None,
    slot_summary: pd.DataFrame | None,
    facts: dict | None = None,
) -> None:
    """「現在去借還得到嗎」頁：即時可借車數 + 未來 12 小時逐小時（預測還車 − 預測借車），推估車數變化。

    最上面先放一句白話結論，再放區塊標題、指標、圖與說明。
    """
    facts = {} if facts is None else facts
    station_id = str(target["station_id"])
    station_name = str(target["station_name"])
    live, error = get_live_or_error(station_id)
    if error is not None:
        render_projection_section()
        st.warning(f"目前抓不到臺北市 YouBike 即時資料（{error}），無法推估未來 12 小時車數；頁面其他區塊不受影響。")
        facts["live_reason"] = "目前抓不到臺北市 YouBike 即時資料"
        return
    if live is None:
        render_projection_section()
        st.info(f"{station_name}（站號 {station_id}）不在臺北市 YouBike 2.0 即時資料裡，無法推估未來 12 小時車數。")
        facts["live_reason"] = "這個站不在臺北市 YouBike 2.0 即時資料裡"
        return
    facts["live"] = live

    capacity = live["capacity"]
    capacity_note = ""
    if not capacity or capacity <= 0:
        db_capacity = target.get("total_capacity")
        if pd.isna(db_capacity) or not db_capacity:
            render_projection_section()
            st.info(f"{station_name} 的即時資料和資料庫都沒有總車位，無法推估未來 12 小時車數。")
            facts["projection_reason"] = "即時資料和資料庫都沒有總車位"
            return
        capacity = int(db_capacity)
        capacity_note = "（即時資料沒有總車位，改用資料庫 station_status 的 total_capacity）"
    facts["capacity"] = capacity

    frame = project_bike_counts(live["bikes"], capacity, now, window["time"], window["rent"], window["return"])
    summary = summarize_projection(frame, live["bikes"], capacity)
    facts["projection"] = summary
    hints = {}
    for kind in ("empty", "full"):
        if summary[kind] is not None:
            hints[kind] = nearby_options(kind, summary[kind], now, window, target, stations, slot_summary)
    conclusion = projection_conclusion(
        live["bikes"],
        summary,
        first_alternative_name(hints["empty"][0]) if "empty" in hints else None,
        first_alternative_name(hints["full"][0]) if "full" in hints else None,
    )
    facts["conclusion"] = conclusion
    show_conclusion(conclusion, summary)

    render_projection_section()
    cols = st.columns(4)
    cols[0].metric("目前可借車數", f"{live['bikes']} 台")
    cols[1].metric("目前可還空位", f"{live['slots']} 格")
    cols[2].metric("總車位", f"{capacity} 格")
    cols[3].metric("即時資料更新時間", live["updated"])
    if not live["active"]:
        st.info(f"即時資料顯示 {station_name} 目前暫停營運，下面的推估僅供參考。")

    result = st.columns(3)
    result[0].metric("預估最早沒車的時間", format_hit(summary["empty"]))
    result[1].metric("預估最早滿站的時間", format_hit(summary["full"]))
    result[2].metric("12 小時後的估計車數", f"{summary['final']:.1f} 台")
    result[2].caption(f"推估到 {format_moment(summary['final_time'])}")

    render_projection_chart(frame, live["bikes"], capacity, now)

    for kind, (options, condition) in hints.items():
        st.warning(alternative_hint(kind, summary[kind], options, condition))

    first_minutes = round(float(frame["fraction"].iloc[0]) * 60)
    unmet = []
    if summary["max_shortage"] > 0:
        unmet.append(f"最多缺 {summary['max_shortage']:.1f} 台車（借車需求可能有這麼多借不到）")
    if summary["max_overflow"] > 0:
        unmet.append(f"最多超出 {summary['max_overflow']:.1f} 台（還車需求可能有這麼多還不進去）")
    unmet_text = (
        "如果不設 0 和總車位的上下限，累加結果" + "、".join(unmet) + "。"
        if unmet
        else "12 小時內累加結果沒有低於 0 或超過總車位。"
    )
    forecast_time = window.attrs.get("fetched_at")
    forecast_text = format_moment(forecast_time) if forecast_time is not None else "不明"
    st.caption(
        f"資料時間：即時資料站點更新 {live['updated']}（本頁抓取 {format_moment(live['fetched_at'])}，快取 2 分鐘）｜"
        f"Open-Meteo 天氣預報抓取時間 {forecast_text}（快取 30 分鐘）"
    )
    with st.expander("📐 推估方法與限制"):
        st.caption(
            f"從即時可借車數 {live['bikes']} 台出發，逐小時加上「預測還車 − 預測借車」，第一個小時只算剩下的 {first_minutes} 分鐘；"
            f"車數限制在 0 到總車位 {capacity} 格之間{capacity_note}。"
            f"不到 {EMPTY_BELOW:g} 台算「可能沒車」，空位不到 {FULL_WITHIN:g} 格算「可能滿站」。{unmet_text}"
            f"即時可借 {live['bikes']} + 可還 {live['slots']} = {live['bikes'] + live['slots']}，"
            f"跟總車位 {capacity} 不一定相同（差額可能是故障或暫停的車柱）。"
        )
        st.caption(f"限制：沒有考慮調度車補車或移車，也沒有用歷史即時車數驗證過準確度，只能看趨勢（{see_tab(TAB_ABOUT)}）。")


def render_projection_chart(frame: pd.DataFrame, current_bikes: float, capacity: float, now: dt.datetime) -> None:
    current = min(max(float(current_bikes), 0.0), float(capacity))
    times = [pd.Timestamp(now)] + list(frame["hour_end"])
    levels = [current] + list(frame["estimate"])
    unclamped = [current] + list(frame["unclamped"])
    centers = [start + (end - start) / 2 for start, end in zip(frame["hour_start"], frame["hour_end"])]
    widths = [(end - start).total_seconds() * 1000 * 0.8 for start, end in zip(frame["hour_start"], frame["hour_end"])]

    chart = go.Figure()
    for metric in ("rent", "return"):
        legend = "預測借車（該小時）" if metric == "rent" else "預測還車（該小時）"
        chart.add_trace(
            go.Bar(
                x=centers,
                y=frame[metric],
                width=widths,
                name=legend,
                marker_color=PROJECTION_COLORS[metric],
                opacity=0.3,
                yaxis="y2",
                hovertemplate="%{y:.2f} 次",
            )
        )
    chart.add_trace(
        go.Scatter(
            x=times,
            y=levels,
            customdata=unclamped,
            mode="lines+markers",
            name="估計車數",
            line=dict(color=PROJECTION_COLORS["level"], width=3),
            marker=dict(size=7),
            hovertemplate="%{y:.1f} 台（不設上下限：%{customdata:.1f}）",
        )
    )
    chart.add_hline(y=0, line_dash="dot", line_color=PROJECTION_COLORS["empty"], annotation_text="0 台（沒車）", annotation_position="bottom left")
    chart.add_hline(
        y=capacity,
        line_dash="dot",
        line_color=PROJECTION_COLORS["full"],
        annotation_text=f"總車位 {capacity} 格（滿站）",
        annotation_position="top left",
    )
    flow_max = float(max(frame["rent"].max(), frame["return"].max(), 1.0))
    chart.update_layout(
        title="估計車數（紫線）：碰紅線 = 沒車、碰橘線 = 滿站",
        height=460,
        barmode="group",
        margin=dict(t=120),
        title_y=0.98,
        title_yanchor="top",
        xaxis=dict(DATE_AXIS, title="日期時間", tickformat="%m/%d %H:%M", tickangle=-45),
        yaxis=dict(title="估計車數（台）", range=[-0.06 * capacity, capacity * 1.1]),
        yaxis2=dict(
            title="預測借還次數（該小時）",
            overlaying="y",
            side="right",
            range=[0, flow_max * 3],
            showgrid=False,
        ),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(chart, width="stretch")


RAIN_RANK_TEMP_C = 25.0
RAIN_RANK_RAIN_MM = 5.0
RAIN_RANK_MIN_SUNNY = 1.0  # 晴天預測少於 1 次時，比例沒有意義
RAIN_RANK_MIN_RAINY_HOURS = 500  # 訓練集下雨小時數少於這個值標註「樣本少」
RAIN_RANK_TOP_N = 10
RAIN_RANK_COLORS = {"most": "#2563EB", "least": "#10B981", "target": "#7C3AED"}  # 雨天藍、晴天綠、選定站紫


def nearest_date_for_weekday(weekday: int, today: dt.date | None = None) -> dt.date:
    """離今天（臺北時間）最近、而且是指定星期幾（星期一 = 0）的日期；今天就是該星期幾時回傳今天。"""
    today = today or app_config.taipei_today()
    offset = (weekday - today.weekday()) % 7
    if offset > 3:
        offset -= 7
    return today + dt.timedelta(days=offset)


@st.cache_data(show_spinner=False)
def load_rain_impact(weekday: int, hour: int, date_str: str) -> pd.DataFrame:
    """預測模型裡每一站在 date_str（星期 weekday）hour 點、氣溫 25 °C 下，雨量 0 mm 與 5 mm 的預測借車、還車與剩下比例。

    date_str 由 weekday 與今天的日期決定，跟著放進快取 key，日期變了才不會用到舊結果。
    晴天預測少於 1 次的站，比例設為 NaN。模型檔讀不到時丟出例外（不會被快取）。
    """
    model = prediction_model.load_model()
    rain_info = model.get("station_rain_multiplier") or {}
    names = model.get("station_names") or {}
    rows = []
    for station_id in model["baseline"]:
        try:
            dry_rent, dry_return = prediction_model.predict(station_id, date_str, hour, 0.0, RAIN_RANK_TEMP_C)
            wet_rent, wet_return = prediction_model.predict(station_id, date_str, hour, RAIN_RANK_RAIN_MM, RAIN_RANK_TEMP_C)
        except (KeyError, ValueError):
            dry_rent = dry_return = wet_rent = wet_return = float("nan")
        rainy_hours = (rain_info.get(station_id) or {}).get("train_rainy_hours")
        rows.append(
            {
                "station_id": str(station_id),
                "station_name": names.get(station_id) or str(station_id),
                "dry_rent": dry_rent,
                "wet_rent": wet_rent,
                "dry_return": dry_return,
                "wet_return": wet_return,
                "train_rainy_hours": float("nan") if rainy_hours is None else int(rainy_hours),
            }
        )
    frame = pd.DataFrame(rows)
    frame["rent_ratio"] = (frame["wet_rent"] / frame["dry_rent"]).where(frame["dry_rent"] >= RAIN_RANK_MIN_SUNNY)
    frame["return_ratio"] = (frame["wet_return"] / frame["dry_return"]).where(frame["dry_return"] >= RAIN_RANK_MIN_SUNNY)
    # 名次：借車剩下比例由小到大，第 1 名 = 下雨借車掉最多；比例為 NaN 的站不排名。
    frame["rent_rank"] = frame["rent_ratio"].rank(method="min", ascending=True)
    return frame


def short_station_name(name: str) -> str:
    return name.replace("YouBike2.0_", "")


def render_rain_rank_chart(data: pd.DataFrame, title: str, color: str, target_id: str) -> None:
    chart = go.Figure(
        go.Bar(
            x=data["rent_ratio"],
            y=[short_station_name(name) for name in data["station_name"]],
            orientation="h",
            marker_color=[RAIN_RANK_COLORS["target"] if sid == target_id else color for sid in data["station_id"]],
            text=[f"{value:.1%}" for value in data["rent_ratio"]],
            textposition="outside",
            customdata=data[["dry_rent", "wet_rent"]].to_numpy(),
            hovertemplate="%{y}<br>剩下 %{x:.1%}（晴天 %{customdata[0]:.2f} 次 → 雨天 %{customdata[1]:.2f} 次）<extra></extra>",
        )
    )
    chart.add_vline(x=1, line_dash="dot", line_color="#6B7280")
    x_max = max(float(data["rent_ratio"].max()), 1.0) * 1.18
    chart.update_layout(
        title=title,
        height=420,
        xaxis=dict(
            title="借車剩下比例（5 mm ÷ 0 mm；越短 = 下雨越少人借，虛線 = 100%，紫色 = 主站點）",
            tickformat=".0%",
            range=[0, x_max],
        ),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=10, r=10, t=50, b=40),
        showlegend=False,
    )
    st.plotly_chart(chart, width="stretch")


def render_rain_impact_rank(target: pd.Series, weekday: int, hour: int, facts: dict | None = None) -> None:
    """「下雨影響」頁：用預測模型比較各站雨量 5 mm 與 0 mm 的預測借車、還車，列出下雨影響排行。

    facts：給「總覽」頁用的字典，只放這裡已經算好的主站點比例（或算不出來的原因）。
    """
    facts = {} if facts is None else facts
    day = nearest_date_for_weekday(weekday)
    facts["rain_day"] = day
    try:
        impact = load_rain_impact(weekday, hour, day.isoformat())
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.info(f"找不到可用的預測模型參數（models/prediction_model.json），暫時無法顯示下雨影響排行：{exc}")
        facts["rain_reason"] = "預測模型讀不到"
        return
    if impact.empty:
        st.info("預測模型裡沒有任何站點，暫時無法顯示下雨影響排行。")
        facts["rain_reason"] = "預測模型裡沒有任何站點"
        return

    target_id = str(target["station_id"])
    ranked = impact.dropna(subset=["rent_ratio"])
    total = len(ranked)
    target_rows = impact[impact["station_id"] == target_id]
    target_name = str(target["station_name"])

    cols = st.columns(2)
    if target_rows.empty:
        cols[0].metric("主站點借車剩下比例", "—")
        cols[1].metric("主站點下雨借車影響名次", "—")
        cols[0].caption(f"{target_name} 不在預測模型的訓練資料裡，無法計算。")
        facts["rain_reason"] = "這個站不在預測模型的訓練資料裡"
    else:
        row = target_rows.iloc[0]
        if pd.isna(row["rent_ratio"]):
            cols[0].metric("主站點借車剩下比例", "—")
            cols[1].metric("主站點下雨借車影響名次", "—")
            cols[0].caption(f"{target_name} 晴天預測借車 {row['dry_rent']:.2f} 次（少於 1 次），比例沒有意義，不排名。")
            facts["rain_reason"] = "這個時段晴天預測借車少於 1 次，比例沒有意義"
        else:
            facts["rain_row"] = row
            cols[0].metric("主站點借車剩下比例", f"{row['rent_ratio']:.1%}")
            cols[0].caption(f"{target_name}｜晴天 {row['dry_rent']:.2f} 次 → 雨天 {row['wet_rent']:.2f} 次")
            cols[1].metric("主站點下雨借車影響名次", f"第 {int(row['rent_rank'])} 名／共 {total} 站")
            cols[1].caption("第 1 名 = 下雨借車掉最多（剩下比例最小）")

    if total == 0:
        st.info(f"{WEEKDAYS[weekday]} {hour:02d}:00 所有站的晴天預測借車都少於 1 次，沒有可以排行的站。")
    else:
        top_n = min(RAIN_RANK_TOP_N, total)
        order = ranked.sort_values(["rent_ratio", "station_id"])
        chart_cols = st.columns(2)
        with chart_cols[0]:
            render_rain_rank_chart(order.head(top_n), f"🌧️ 下雨借車掉最多的 {top_n} 站", RAIN_RANK_COLORS["most"], target_id)
        with chart_cols[1]:
            least = order.sort_values(["rent_ratio", "station_id"], ascending=[False, True]).head(top_n)
            render_rain_rank_chart(least, f"☀️ 下雨借車掉最少的 {top_n} 站", RAIN_RANK_COLORS["least"], target_id)

    # 表格預設收起：展開後列出模型裡全部站點，可點欄位名稱排序。
    if st.toggle("顯示全部站點表格（可點欄位名稱排序）", value=False, key="rain_rank_table"):
        table = impact.sort_values(["rent_ratio", "station_id"], na_position="last")
        display = pd.DataFrame(
            {
                "★": ["★" if sid == target_id else "" for sid in table["station_id"]],
                "站名": table["station_name"].to_numpy(),
                "晴天預測借車": table["dry_rent"].to_numpy(),
                "雨天預測借車": table["wet_rent"].to_numpy(),
                "借車剩下比例": table["rent_ratio"].to_numpy(),
                "還車剩下比例": table["return_ratio"].to_numpy(),
                "訓練集下雨小時數": table["train_rainy_hours"].to_numpy(),
                "樣本": [
                    "樣本少" if pd.notna(hours) and hours < RAIN_RANK_MIN_RAINY_HOURS else ""
                    for hours in table["train_rainy_hours"]
                ],
            }
        )
        styled = display.style.format(
            {
                "晴天預測借車": "{:.2f}",
                "雨天預測借車": "{:.2f}",
                "借車剩下比例": "{:.1%}",
                "還車剩下比例": "{:.1%}",
                "訓練集下雨小時數": "{:,.0f}",
            },
            na_rep="—",
        )
        st.dataframe(styled, hide_index=True, width="stretch")

    small = int((impact["train_rainy_hours"] < RAIN_RANK_MIN_RAINY_HOURS).sum())
    st.caption(
        f"剩下比例 = 雨量 {RAIN_RANK_RAIN_MM:g} mm ÷ 0 mm 的預測借車（還車）；"
        f"條件：{day:%Y-%m-%d}（{weekday_short(day)}，離今天最近的{WEEKDAYS[weekday]}）{hour:02d}:00～{hour:02d}:59、"
        f"氣溫 {RAIN_RANK_TEMP_C:g} °C｜晴天預測少於 {RAIN_RANK_MIN_SUNNY:g} 次顯示「—」、不排名｜"
        f"訓練集下雨小時數 < {RAIN_RANK_MIN_RAINY_HOURS} 標「樣本少」（目前 {small} 站）｜{period_note([day])}"
    )


def render_map(
    stations: pd.DataFrame,
    slot_summary: pd.DataFrame,
    curve: pd.DataFrame,
    target: pd.Series,
    weekday: int,
    slot_idx: int,
    mode: str,
    weather_mode: str,
) -> None:
    center = [float(target["lat"]), float(target["lng"])]
    map_view = folium.Map(location=center, zoom_start=15, control_scale=True)
    selected = curve[curve["slot_idx"] == slot_idx].iloc[0]
    target_marker = folium.Marker(
        center,
        tooltip=f"目前選定：{target['station_name']}",
        icon=folium.Icon(color="blue", icon="star"),
    )
    target_marker.add_to(map_view)
    color_weather = "rainy" if weather_mode == "rainy" else "sunny"  # 比對模式以晴天上色
    weather_text = "雨天" if color_weather == "rainy" else "晴天"
    metric_key = "available_bikes" if mode == "Borrow" else "available_slots"
    metric_text = "預測可借" if mode == "Borrow" else "預測可還空位"
    unit = "台" if mode == "Borrow" else "格"
    predictions = station_slot_predictions(slot_summary, weekday, slot_idx)

    def fmt(value: float) -> str:
        return "無資料" if pd.isna(value) else f"{value:.0f}"

    for _, station in stations.dropna(subset=["lat", "lng"]).iterrows():
        if station["station_id"] not in predictions.index:
            continue
        row = predictions.loc[station["station_id"]]
        metric = row.get(f"{color_weather}_{metric_key}")
        if pd.isna(metric):
            color = "gray"
        else:
            ratio = float(metric) / max(float(station["total_capacity"] or 1), 1)
            color = "green" if ratio >= 0.30 else "orange" if ratio >= 0.12 else "red"
        folium.Marker(
            [station["lat"], station["lng"]],
            tooltip=f"{station['station_name']}｜{weather_text}{metric_text}: {fmt(metric)}",
            popup=folium.Popup(
                f"{station['station_name']}<br>{selected['time_label']} 預測"
                f"<br>☀️ 晴天：可借 {fmt(row.get('sunny_available_bikes'))}／可還 {fmt(row.get('sunny_available_slots'))}"
                f"<br>🌧️ 雨天：可借 {fmt(row.get('rainy_available_bikes'))}／可還 {fmt(row.get('rainy_available_slots'))}",
                max_width=300,
            ),
            icon=folium.Icon(color=color, icon="bicycle", prefix="fa"),
        ).add_to(map_view)
    caption_value = selected[f"{color_weather}_{'bikes' if mode == 'Borrow' else 'slots'}"]
    st.caption(
        f"地圖中心高亮：{target['station_name']}｜{selected['time_label']} {weather_text}{metric_text} {caption_value:.0f} {unit}"
        f"｜各站顏色依 {WEEKDAYS[weekday]} {selected['time_label']} {weather_text}{metric_text}比例（🟢≥30%、🟠≥12%、🔴<12%、⚪ 無資料）"
        "｜⭐ = 主站點，點圖示看晴雨數字"
    )
    st_folium(map_view, use_container_width=True, height=560, returned_objects=[])



# ---------------------------------------------------------------- 「調度統計」頁：step6 收集器的資料
RESTOCK_CACHE_TTL_S = 300  # 收集器在背景一直寫入，這一頁的資料每 5 分鐘重新讀一次
RESTOCK_EVENT_COLUMNS = ["station_id", "start_time", "end_time", "bike_change", "event_type", "threshold", "basis"]
RESTOCK_RANK_TOP_N = 10


def db_has_live_snapshot(db_path: str) -> bool:
    """資料庫存在而且有 live_snapshot 資料表（本機收集器的資料庫）；否則要改讀 data/live/*.csv。"""
    path = Path(db_path).resolve()
    if not path.exists():
        return False
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=5)) as conn:
        return "live_snapshot" in table_names(conn)


def _collection_hours(first, last) -> float:
    if not (first and last):
        return 0.0
    parse = lambda text: dt.datetime.strptime(str(text)[:19], live_collector.TIME_FMT)  # noqa: E731
    return (parse(last) - parse(first)).total_seconds() / 3600


def csv_live_events(db_path: str, snapshots: list[tuple]) -> list[tuple]:
    """從 CSV 讀到的快照算疑似調度事件（跟 step6 detect 同一套方法）。

    門檻用資料庫的 trip_flow（web_data.db 也有完整的 trip_flow）；資料庫不存在時全部用最低門檻。
    """
    rows = live_collector.snapshot_rows_for_events(snapshots)
    path = Path(db_path).resolve()
    if path.exists():
        with closing(live_collector.connect_readonly(path)) as conn:
            baseline = live_collector.FlowBaseline(conn, {row[0] for row in rows})
    else:
        baseline = live_collector.FlowBaseline(None)
    return live_collector.find_events_in_rows(rows, baseline)


def load_live_collection_csv(db_path: str, csv_dir: str) -> dict:
    """沒有 live_snapshot 資料表時（雲端）：從 csv_dir/*.csv 算出跟 load_live_collection 一樣的內容。"""
    snapshots = live_collector.read_live_csv(csv_dir)
    info = {
        "rows": len(snapshots), "stations": len({row[0] for row in snapshots}),
        "first": min((row[3] for row in snapshots), default=None),
        "last": max((row[3] for row in snapshots), default=None),
        "dates": sorted({row[1][:10] for row in snapshots}),
        "source": "csv",
    }
    info["hours"] = _collection_hours(info["first"], info["last"])
    events = pd.DataFrame(
        [event[:6] + (event[8],) for event in csv_live_events(db_path, snapshots)],
        columns=RESTOCK_EVENT_COLUMNS,
    )
    # 跟 load_live_collection 的 SQL 一樣：開始時間新的在前，同時間依站號。
    info["events"] = events.sort_values(["start_time", "station_id"], ascending=[False, True]).reset_index(drop=True)
    return info


@st.cache_data(ttl=RESTOCK_CACHE_TTL_S, show_spinner=False)
def load_live_collection(db_path: str, csv_dir: str | None = None) -> dict:
    """收集器存的即時快照概況（筆數、站數、第一次／最後一次抓取時間、涵蓋日期）與疑似調度事件。

    以唯讀模式（mode=ro）開啟、查完立刻關閉，不會鎖住正在寫入的收集器；
    收集時間與日期的算法與 step6_live_collector.collection_summary() 相同（那個函式會建表，這裡不能呼叫）。
    資料庫沒有 live_snapshot 資料表（例如雲端的 web_data.db）而且有給 csv_dir 時，改讀 csv_dir/*.csv，
    疑似調度事件也從 CSV 現算（雲端沒有 restock_events 資料表）。
    """
    info = {
        "rows": 0, "stations": 0, "first": None, "last": None, "hours": 0.0, "dates": [],
        "events": pd.DataFrame(columns=RESTOCK_EVENT_COLUMNS), "source": "db",
    }
    if not db_has_live_snapshot(db_path):
        return info if csv_dir is None else load_live_collection_csv(db_path, csv_dir)
    path = Path(db_path).resolve()
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, timeout=5)) as conn:
        tables = table_names(conn)
        rows, stations, first, last = conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT station_id), MIN(fetched_at), MAX(fetched_at) FROM live_snapshot"
        ).fetchone()
        dates = sorted(row[0] for row in conn.execute("SELECT DISTINCT substr(info_time, 1, 10) FROM live_snapshot"))
        if "restock_events" in tables:
            info["events"] = pd.read_sql_query(
                f"SELECT {', '.join(RESTOCK_EVENT_COLUMNS)} FROM restock_events ORDER BY start_time DESC, station_id",
                conn,
            )
    hours = _collection_hours(first, last)
    info.update(rows=int(rows), stations=int(stations), first=first, last=last, hours=hours, dates=dates)
    return info


@st.cache_data(ttl=RESTOCK_CACHE_TTL_S, show_spinner=False)
def load_restock_pattern(db_path: str, csv_dir: str | None = None) -> pd.DataFrame:
    """step6_live_collector.load_restock_stats()：每站 × 星期 × 30 分鐘時段的疑似調度次數（唯讀）。

    沒有 live_snapshot 資料表而且有給 csv_dir 時，改用 CSV 快照現算的事件（restock_stats_frame）。
    """
    if csv_dir is None or db_has_live_snapshot(db_path):
        return live_collector.load_restock_stats(db_path)
    info = load_live_collection(db_path, csv_dir)
    names: dict[str, str] = {}
    path = Path(db_path).resolve()
    if path.exists():
        with closing(live_collector.connect_readonly(path)) as conn:
            names = live_collector.load_station_ids(conn)
    events = info["events"][["station_id", "start_time", "event_type"]].itertuples(index=False, name=None)
    return live_collector.restock_stats_frame(events, info["dates"], names)


def restock_grid(stats: pd.DataFrame, per_day: bool) -> list[list[float]]:
    """把調度統計整理成 7（星期）× 48（30 分鐘時段）的表；per_day=True 時除以收集到的該星期天數。"""
    grid = [[0.0] * len(TIME_SLOTS) for _ in WEEKDAYS]
    for row in stats.itertuples():
        value = float(row.event_count)
        if per_day:
            value /= max(int(row.weekday_days), 1)
        grid[int(row.weekday)][TIME_SLOTS.index(str(row.slot))] += value
    return grid


def render_restock_heatmap(grid: list[list[float]], title: str, unit: str) -> None:
    chart = go.Figure(
        go.Heatmap(
            z=grid,
            x=TIME_SLOTS,
            y=WEEKDAYS,
            colorscale="Oranges",
            zmin=0,
            colorbar=dict(title=unit),
            hovertemplate="%{y} %{x}：%{z:.2f} " + unit + "<extra></extra>",
        )
    )
    chart.update_layout(
        title=title,
        height=360,
        xaxis=dict(title="時段（每格 30 分鐘）", tickangle=-45),
        yaxis=dict(autorange="reversed"),
        margin=dict(l=10, r=10, t=50, b=60),
    )
    st.plotly_chart(chart, width="stretch")


# 「調度統計」頁上半：用租借紀錄推估「需要調度」（計算在 restock_need.py，這裡只負責快取與畫面）
NEED_RANK_TOP_N = 10
NEED_TEXT = "用借還紀錄推估的「需要調度」，不是官方調度紀錄"


@st.cache_data(show_spinner=False)
def load_need_daily() -> pd.DataFrame:
    """全部站點每天的借車、還車總數（restock_need.load_daily_flow，唯讀、查完即關）。"""
    with closing(restock_need.connect_readonly(DB_PATH)) as conn:
        return restock_need.load_daily_flow(conn)


@st.cache_data(show_spinner=False)
def load_need_hourly(station_id: str) -> pd.DataFrame:
    """單一站點每天每小時的借車、還車（restock_need.load_hourly_flow，唯讀、查完即關）。"""
    with closing(restock_need.connect_readonly(DB_PATH)) as conn:
        return restock_need.load_hourly_flow(conn, station_id)


def render_need_curve(summary: dict, title: str) -> None:
    """一天內累積淨流曲線，標出最低點（最需要補車）與最高點（最需要移車）。"""
    curve = summary["curve"]
    labels = [restock_need.time_label(point) for point in curve.index]
    chart = go.Figure(
        go.Scatter(
            x=labels,
            y=curve.to_numpy(),
            mode="lines+markers",
            name="累積「還車 − 借車」",
            line=dict(color="#2563EB", width=3),
            marker=dict(size=5),
            hovertemplate="%{x}：%{y:+.1f} 台<extra></extra>",
        )
    )
    chart.add_hline(y=0, line_color="#9CA3AF", line_width=1)
    for point, text, color, shift in (
        (summary["low_point"], "🔻車最少，最需要補車", "#DC2626", 40),
        (summary["high_point"], "🔺車最多，最需要移車", "#F97316", -40),
    ):
        value = float(curve.loc[point])
        label = restock_need.time_label(point)
        chart.add_trace(
            go.Scatter(x=[label], y=[value], mode="markers", marker=dict(size=14, color=color), showlegend=False,
                       hoverinfo="skip")
        )
        chart.add_annotation(x=label, y=value, text=f"{text}<br>{label}（{value:+.0f} 台）", showarrow=True,
                             arrowcolor=color, ay=shift, font=dict(color=color))
    chart.update_layout(
        title=title,
        height=380,
        showlegend=False,
        xaxis=dict(type="category", title="時間（從 00:00 起累積）", tickangle=-45),
        yaxis=dict(title="比 00:00 多幾台（＋車變多、－車變少）"),
        margin=dict(l=10, r=10, t=60, b=60),
    )
    st.plotly_chart(chart, width="stretch")


def render_need_rank_chart(rank: pd.DataFrame, names: dict, title: str, color: str, target_id: str) -> None:
    """排行長條圖：長度 = 佔總車位比例，長條上直接標「每天幾台｜幾 %」。"""
    rank = rank.iloc[::-1]  # 第 1 名畫在最上面
    labels = [
        ("⭐ " if sid == target_id else "") + short_station_name(str(names.get(sid, sid))) for sid in rank.index
    ]
    texts = [
        f"{abs(row.mean_net):.0f} 台／天｜{abs(row.ratio):.0%}" + ("｜⚠️樣本少" if row.few_days else "")
        for row in rank.itertuples()
    ]
    chart = go.Figure(
        go.Bar(
            x=rank["ratio"].abs().to_numpy() * 100,
            y=labels,
            orientation="h",
            marker_color=color,
            text=texts,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}：%{text}<extra></extra>",
        )
    )
    longest = float(rank["ratio"].abs().max() * 100) if len(rank) else 1.0
    chart.update_layout(
        title=title,
        height=60 + 34 * max(len(rank), 1),
        xaxis=dict(title="每天平均淨流佔總車位（%）", range=[0, longest * 1.35]),
        margin=dict(l=10, r=10, t=50, b=40),
    )
    st.plotly_chart(chart, width="stretch")


def render_restock_need(target: pd.Series, stations: pd.DataFrame) -> None:
    """「調度統計」頁上半：主站點每天要補車或移車多少、什麼時候最需要，以及全部站點排行。"""
    section(
        "主站點：每天要補車還是移車",
        "真實紀錄",
        "每天「借車 − 還車」：借得比還得多就要靠調度車補車，還得比借得多就要移車；"
        "曲線是從 00:00 起累積的「還車 − 借車」，最低點車最少、最高點車最多。",
    )
    cols = st.columns(2)
    which = cols[0].radio(
        "平日或週末",
        list(restock_need.DAY_TYPES),
        index=0,
        horizontal=True,
        key="restock_day_type",
        help="平日 = 星期一～五，週末 = 星期六、日，分開計算（週末不混進平日的平均）。國定假日不另外區分。",
    )
    period = cols[1].radio(
        "資料期間",
        list(TRIP_PERIOD_OPTIONS),
        index=list(TRIP_PERIOD_OPTIONS).index(TRIP_PERIOD_DEFAULT),
        horizontal=True,
        key="restock_period",
        help="依臺大教務處行事曆區分。寒暑假借車量明顯比上課期間少，預設只看上課期間。",
    )
    names = dict(zip(stations["station_id"].astype(str), stations["station_name"]))
    capacity = dict(zip(stations["station_id"].astype(str), pd.to_numeric(stations["total_capacity"], errors="coerce")))
    target_id = str(target["station_id"])
    short = short_station_name(str(target["station_name"]))
    period_names = TRIP_PERIOD_OPTIONS[period]
    try:
        if not trip_tables_ready():
            st.info("資料庫裡沒有租借紀錄（trip_flow），無法推估需要調度的程度。")
            return
        hourly = restock_need.select_days(load_need_hourly(target_id), which, period_names)
        daily = restock_need.select_days(load_need_daily(), which, period_names)
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.info(f"讀不到租借紀錄，暫時無法推估需要調度的程度：{exc}")
        return

    summary = restock_need.station_need(hourly, capacity.get(target_id))
    if summary is None:
        st.info(f"{target['station_name']} 在{which}、{period}的租借紀錄中沒有借還資料，無法推估。")
    else:
        mean = summary["mean_net"]
        cols = st.columns(4)
        cols[0].metric(
            "每天平均要補車" if mean >= 0 else "每天平均要移走",
            f"{abs(mean):.1f} 台",
            help=f"每天「借車 − 還車」平均 {mean:+.1f} 台、中位數 {summary['median_net']:+.1f} 台。",
        )
        cols[1].metric("最需要補車的時間", restock_need.time_label(summary["low_point"]))
        cols[2].metric("最需要移車的時間", restock_need.time_label(summary["high_point"]))
        cols[3].metric("樣本天數", f"{summary['days']} 天" + ("（樣本少）" if summary["few_days"] else ""))
        ratio = "" if summary["ratio"] is None else f"，約總車位的 {abs(summary['ratio']):.0%}"
        st.caption(
            f"{which}、{period}：每天借還差 {abs(mean):.1f} 台{ratio}；一天內車數起伏約 {summary['swing']:.0f} 台。{NEED_TEXT}。"
        )
        if summary["few_days"]:
            st.warning(f"只有 {summary['days']} 天資料（少於 {restock_need.MIN_DAYS} 天），數字只能參考。")
        render_need_curve(summary, f"{short}：{which}一天內車數變化（{period}，{summary['days']} 天平均）")

    section(
        "全部站點：哪裡最需要調度",
        "真實紀錄",
        "依「每天平均借還差 ÷ 總車位」排序：比例越高，每天越需要調度車。條件跟上面選的平日／週末、資料期間相同。",
    )
    need = restock_need.daily_need(daily, capacity)
    restock_rank, remove_rank = restock_need.need_ranking(need, NEED_RANK_TOP_N)
    # 上下排列、整頁寬：長條上的數字才不會被切掉。
    for rank, title, color, empty in (
        (restock_rank, f"🔻 最需要補車（借 > 還）前 {len(restock_rank)} 站", "#DC2626", "沒有借比還多的站。"),
        (remove_rank, f"🔺 最需要移車（還 > 借）前 {len(remove_rank)} 站", "#F97316", "沒有還比借多的站。"),
    ):
        if rank.empty:
            st.info(empty)
        else:
            render_need_rank_chart(rank, names, title, color, target_id)
    st.caption(f"{which}、{period}｜長條上：每天平均差幾台｜佔總車位幾 %｜⭐ = 主站點｜{NEED_TEXT}。")


def render_restock_tab(target: pd.Series, stations: pd.DataFrame, db_path, csv_dir=None) -> None:
    """「調度統計」頁：上半用租借紀錄推估需要調度；下半是 step6_live_collector.py 收集的即時車數與推測出來的調度事件。"""
    page_intro("用過去的真實借還紀錄，推估每站每天要補車還是移車、什麼時候最需要（下面另有收集器的即時偵測）。")
    render_restock_need(target, stations)
    st.divider()
    names = dict(zip(stations["station_id"].astype(str), stations["station_name"]))
    min_hours = live_collector.MIN_HOURS_FOR_STATS
    min_days = live_collector.MIN_DAYS_FOR_PATTERN

    section(
        "即時車數收集狀況",
        "即時資料",
        "收集器 step6_live_collector.py 定時把各站即時車數存進 live_snapshot，這裡看它收集了多久、多少筆。",
    )
    try:
        info = load_live_collection(str(db_path), None if csv_dir is None else str(csv_dir))
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.info(f"讀不到收集器的資料，暫時無法顯示調度統計：{exc}")
        info = None
    hours = info["hours"] if info else 0.0
    days = len(info["dates"]) if info else 0
    if info is not None and info["rows"] == 0:
        st.info("資料庫裡還沒有任何即時快照，請照下面「怎麼啟動收集器」先開始收集。")
    elif info is not None:
        cols = st.columns(4)
        cols[0].metric("已收集時間", f"約 {hours:.1f} 小時")
        cols[1].metric("快照筆數", f"{info['rows']:,} 筆")
        cols[2].metric("收集站數", f"{info['stations']} 站")
        cols[3].metric("涵蓋日期", f"{days} 天")
        source = (
            "資料：data/live/*.csv（GitHub Actions 每 5 分鐘收集，疑似調度事件由網頁現算）"
            if info.get("source") == "csv"
            else "資料：資料庫的 live_snapshot"
        )
        st.caption(
            f"第一次抓取 {info['first']}，最後一次 {info['last']}（臺北時間）｜每 {RESTOCK_CACHE_TTL_S // 60} 分鐘重讀｜{source}"
        )
    enough_hours = hours >= min_hours
    enough_days = days >= min_days
    if info is not None and info["rows"] > 0:
        if not enough_hours:
            st.warning(
                f"資料不夠：目前只收集約 {hours:.1f} 小時，至少要收集 {min_hours} 小時才做統計；"
                f"要看出每站常見的調度時段，建議至少收集 {min_days} 天。下面「每站常見調度時段」先不計算。"
            )
        elif not enough_days:
            st.warning(
                f"已收集超過 {min_hours} 小時，但只涵蓋 {days} 天（不足 {min_days} 天）："
                "下面只列出目前看到的次數，還不能當成每天的規律，也不換算成每天平均。"
            )
    with st.expander("怎麼啟動收集器"):
        st.caption(
            "本機：第一行每 5 分鐘抓一次（Ctrl+C 停止）；第二行重算疑似調度事件；第三行印出統計。"
            "放上網路時改由 GitHub Actions 每 5 分鐘執行 `collect --once --csv data/live`（見 README「放上網路」）。"
        )
        st.code(
            "python step6_live_collector.py collect --interval 5\n"
            "python step6_live_collector.py detect\n"
            "python step6_live_collector.py stats",
            language="bash",
        )

    section(
        "疑似調度事件",
        "即時資料",
        "同一站相隔不到 15 分鐘的車數變化大到正常借還幾乎不可能造成，就記一次疑似調度（變多 = 補車、變少 = 移車）。",
    )
    events = info["events"] if info else pd.DataFrame(columns=RESTOCK_EVENT_COLUMNS)
    if events.empty:
        st.info(
            "目前沒有偵測到疑似調度事件。收集器只存快照，要執行 `python step6_live_collector.py detect` "
            "才會從快照找出事件；剛開始收集時本來就可能還沒有。"
        )
    else:
        target_id = str(target["station_id"])
        cols = st.columns(3)
        cols[0].metric("疑似補車", f"{int((events['event_type'] == live_collector.EVENT_RESTOCK).sum())} 次")
        cols[1].metric("疑似移車", f"{int((events['event_type'] == live_collector.EVENT_REMOVE).sum())} 次")
        cols[2].metric("主站點的疑似調度", f"{int((events['station_id'].astype(str) == target_id).sum())} 次")
        if not enough_hours:
            st.caption(f"收集還不到 {min_hours} 小時，下面的事件只能當參考。")
        if st.toggle(f"顯示疑似調度事件列表（共 {len(events)} 筆，新的在前）", value=False, key="restock_event_table"):
            table = pd.DataFrame(
                {
                    "站名": [short_station_name(str(names.get(str(sid), sid))) for sid in events["station_id"]],
                    "開始": events["start_time"].to_numpy(),
                    "結束": events["end_time"].to_numpy(),
                    "車數變化（台）": events["bike_change"].to_numpy(),
                    "類型": events["event_type"].to_numpy(),
                    "門檻（台）": events["threshold"].to_numpy(),
                    "判斷依據": events["basis"].to_numpy(),
                }
            )
            st.dataframe(table, hide_index=True, width="stretch")
    with st.expander("📐 判斷方法與限制"):
        st.caption(
            f"只比較同一站相鄰、間隔不超過 {live_collector.MAX_GAP_MINUTES} 分鐘的兩筆快照；"
            "門檻 = 該站該小時忙碌日借還量下「正常借還造成這麼大變化的機率小於 0.1%」的台數 + 2，"
            f"至少 {live_collector.MIN_EVENT_BIKES} 台。散場、下課人潮可能誤判；分次搬的調度可能漏掉；同時借還會互相抵銷。"
        )

    section(
        "每站常見調度時段",
        "即時資料",
        "把疑似調度事件依「星期幾 × 30 分鐘時段」統計，看主站點（或全部站）通常什麼時候有調度。",
    )
    if not enough_hours:
        st.info(f"資料不夠（收集不到 {min_hours} 小時），先不統計常見調度時段。")
    else:
        try:
            stats = load_restock_pattern(str(db_path), None if csv_dir is None else str(csv_dir))
        except (OSError, sqlite3.Error, ValueError) as exc:
            st.info(f"讀不到調度統計：{exc}")
            stats = None
        if stats is not None and stats.empty:
            st.info("目前沒有疑似調度事件可以統計（記得先執行 detect）。")
        elif stats is not None:
            own = stats[stats["station_id"].astype(str) == str(target["station_id"])]
            scope = own if not own.empty else stats
            who = short_station_name(str(target["station_name"])) if not own.empty else f"全部 {stats['station_id'].nunique()} 站合計"
            if own.empty:
                st.caption(f"{target['station_name']} 目前沒有疑似調度事件，下面改看全部站合計。")
            unit = "次／天" if enough_days else "次"
            what = "平均每天幾次" if enough_days else "目前看到的次數（不到 7 天，不算平均）"
            render_restock_heatmap(restock_grid(scope, enough_days), f"{who}：疑似調度{what}（顏色越深越常出現）", unit)
            ranking = (
                stats.groupby("station_id")
                .agg(restock=("restock_count", "sum"), remove=("remove_count", "sum"), total=("event_count", "sum"))
                .sort_values(["total", "restock"], ascending=False)
                .head(RESTOCK_RANK_TOP_N)
            )
            top_slots = {
                sid: "、".join(
                    f"週{row.weekday_name} {row.slot}（{int(row.event_count)} 次）"
                    for row in group.sort_values(["event_count", "weekday", "slot"], ascending=[False, True, True]).head(3).itertuples()
                )
                for sid, group in stats.groupby("station_id")
            }
            st.markdown(f"**疑似調度最多的 {len(ranking)} 站**")
            st.table(
                pd.DataFrame(
                    {
                        "站名": [short_station_name(str(names.get(str(sid), sid))) for sid in ranking.index],
                        "補車（次）": ranking["restock"].astype(int).to_numpy(),
                        "移車（次）": ranking["remove"].astype(int).to_numpy(),
                        "合計（次）": ranking["total"].astype(int).to_numpy(),
                        "最常見的時段": [top_slots[sid] for sid in ranking.index],
                    }
                )
            )

    section(
        "原本假設的調度時段",
        "推算資料",
        "還沒有收集器之前，程式先假設調度車每天固定幾個時段來，用在推算資料上。",
    )
    assumed = [TIME_SLOTS[slot] for slot in sorted(RESTOCK_SLOTS)]
    st.markdown("假設的時段：" + "、".join(f"**{label}**" for label in assumed))
    in_assumed = 0
    if not events.empty:
        starts = pd.to_datetime(events["start_time"], errors="coerce").dropna()
        in_assumed = int(sum((moment.hour * 2 + moment.minute // 30) in RESTOCK_SLOTS for moment in starts))
    st.caption(
        f"來自 step3_prediction_engine.py 的 RESTOCK_SLOTS，未經真實資料驗證；用在「{TAB_HISTORY}」頁的 🚛 虛線。"
        + (
            f"目前 {len(events)} 筆疑似調度事件中，有 {in_assumed} 筆的開始時間落在這四個時段。"
            if not events.empty
            else ""
        )
        + f"收集滿 {min_days} 天後可拿上面的統計對照。"
    )


# ---------------------------------------------------------------- 「資料與模型說明」頁
def render_about_tab() -> None:
    page_intro("數字從哪裡來、模型有多準、各功能的限制（其他頁的說明都以這裡為準）。")
    section("四種資料標籤", None, "每個區塊標題旁邊都有一個彩色小標籤，告訴你那裡的數字是怎麼來的。")
    for kind, (_, text) in DATA_KINDS.items():
        st.markdown(f"- {data_tag(kind)} {text}")
    st.markdown(
        "簡單記：**真實紀錄**、**即時資料**是實際發生過的數字；**推算資料**、**模型預測**是算出來的估計，會有誤差。"
    )

    section("資料來源", None, "儀表板用到的五種資料，以及它們在哪幾頁出現。")
    render_source_note()
    try:
        coverage = load_trip_coverage() if trip_tables_ready() else None
    except (OSError, sqlite3.Error, ValueError):
        coverage = None
    coverage_text = (
        f"目前涵蓋 {coverage['first_date']}～{coverage['last_date']}（{coverage['month_count']} 個月，"
        f"有資料 {coverage['date_count']} 天、缺 {coverage['missing_days']} 天）。"
        if coverage and coverage["first_date"]
        else "目前資料庫裡讀不到租借紀錄。"
    )
    calendar_text = "；".join(f"{start}～{end} {name}" for start, end, name, _ in academic_calendar.PERIODS)
    st.markdown(
        f"""
- {data_tag("推算資料")} **推算的歷史車況**（`station_status`）：56 天、每 30 分鐘一筆，依站點目前車況、座標、時段與歷史天氣推算。
  用在「{TAB_HISTORY}」頁上面兩個區塊、「{TAB_NEARBY}」頁。
- {data_tag("真實紀錄")} **臺北市 YouBike 租借紀錄**（`trip_flow`）：每站每小時真的被借走、還回幾次。{coverage_text}
  用在「{TAB_HISTORY}」頁的真實借還次數、「{TAB_RESTOCK}」頁的需要調度推估，也是預測模型的訓練資料。
- **天氣**：歷史天氣來自 Open-Meteo 歷史天氣資料（每小時雨量 > 0.1 mm 算雨天），用來把過去的資料分成晴天、雨天；
  「{TAB_NOW}」「{TAB_FORECAST}」頁用 Open-Meteo 天氣預報（每 30 分鐘重抓一次）。
- {data_tag("即時資料")} **YouBike 2.0 即時資料**：「{TAB_NOW}」頁直接抓主站點現在的車數（每 2 分鐘重抓一次，不存檔）；
  收集器 `step6_live_collector.py` 另外定時把各站車數存進 `live_snapshot`，給「{TAB_RESTOCK}」頁用。
- **臺大行事曆**（教務處 114、115 學年度行事曆）：用來分上課期間和寒暑假，因為寒暑假借車的人明顯比較少。{calendar_text}。
"""
    )

    section("模型準確度", "模型預測", "拿模型沒看過的一整個月（測試月份）來考試，看預測的每小時借還次數平均差多少。")
    evaluation = load_model_evaluation()
    if evaluation is None:
        st.info("找不到 models/evaluation.json，無法顯示模型準確度。")
    else:
        cols = st.columns(4)
        cols[0].metric("借車平均誤差（模型）", f"{evaluation['rent_model']:.2f} 次")
        cols[1].metric("借車平均誤差（只用歷史平均）", f"{evaluation['rent_baseline']:.2f} 次")
        cols[2].metric("還車平均誤差（模型）", f"{evaluation['return_model']:.2f} 次")
        cols[3].metric("還車平均誤差（只用歷史平均）", f"{evaluation['return_baseline']:.2f} 次")
        st.caption(
            f"測試月份 {evaluation['month']}。「平均誤差」（MAE）是每個站、每個小時「預測次數」和「實際次數」差了幾次，再全部平均；"
            "越小越準。「只用歷史平均」是比較用的簡單方法：同一站、平日或週末、同一個小時過去的平均。"
            "模型的誤差比它小，代表模型比直接看歷史平均準。單一小時的誤差可能比這個平均大，天氣預報本身也會不準。"
        )

    section("各功能的限制", None, "每一頁的數字能怎麼用、不能怎麼用。")
    st.markdown(
        f"""
- **{TAB_OVERVIEW}**：只是把其他頁的數字搬過來，限制跟各頁相同；抓不到即時資料或天氣預報時顯示「—」。
- **{TAB_NOW}**：未來 12 小時車數推估是「現在車數 + 預測還車 − 預測借車」逐小時累加（預測值是同樣星期、時段、天氣下的平均），
  沒有考慮調度車補車或移車，也沒有用歷史即時車數驗證過準確度；實際車數可能因為調度和隨機波動跟估計差很多，只能看趨勢。
  借不到車時借車不再發生、滿站時還車被擋；最上面的結論和替代站都是根據這個推估。
- **{TAB_FORECAST}**：預測值是「同樣條件下平均會借還幾次」，實際每小時會上下波動，單一小時的誤差可能比 MAE 大，天氣預報本身也有誤差；
  「車變多／變少」是預測還車減預測借車，只說明趨勢，不代表站上實際有幾台車，也不含調度。重點時段依固定規則挑選（{FLOW_RULE_TEXT.removeprefix('挑重點的規則：')}）。
  模型的近期水準取自 2026 年 9 月下旬（上課期間），寒假的修正沒有被驗證過。
- **{TAB_NEARBY}**：用推算資料的平均車況和直線距離挑站，實際走路時間會比較長。
- **{TAB_RAIN}**：比較的是模型在雨量 5 mm 和 0 mm 下的預測；比例 = 全站共用的下雨修正 × 該站的下雨乘數，
  寒暑假修正對晴天、雨天乘同一個倍數，不改變比例；下雨小時樣本少的站乘數會接近 1，排名只能參考。
- **{TAB_HISTORY}**：上面兩個區塊是推算資料，不是官方歷史紀錄；裡面的調度時段（🚛）也是假設。真實借還次數只記到整點，樣本少時會標「樣本少」。
- **{TAB_RESTOCK}**：上半「需要調度」是用租借紀錄的「借車 − 還車」推估，不是官方調度紀錄；平日和週末分開算，
  國定假日不另外區分，樣本少於 {restock_need.MIN_DAYS} 天會標「樣本少」，只列有總車位的站。
  下半的調度事件是從收集器的車數變化推測的，也不是官方紀錄；收集不到 24 小時不做統計、不到 7 天不算平均。
"""
    )


# ---------------------------------------------------------------- 「總覽」頁
def render_overview(target: pd.Series, facts: dict, weekday: int, hour: int) -> None:
    """把各分頁已經算好的數字（facts）整理成一頁；這裡不另外計算預測。"""
    station_name = str(target["station_name"])
    page_intro(f"{short_station_name(station_name)} 最重要的六個數字，每張卡片下方寫了詳細內容在哪一頁。")
    st.subheader(f"{short_station_name(station_name)} 重點一覽")
    if facts.get("conclusion") and facts.get("projection") is not None:
        show_conclusion(facts["conclusion"], facts["projection"])

    def card(column, question: str, kind: str | None, note: str = ""):
        box = column.container(border=True)
        box.markdown(f"**{question}** {data_tag(kind) if kind else note}")
        return box

    row1 = st.columns(3)
    box = card(row1[0], "① 現在借得到嗎？", "即時資料")
    live = facts.get("live")
    if live is not None:
        box.metric("現在可借車數（即時）", f"{live['bikes']} 台")
        box.caption(f"可還空位 {live['slots']} 格｜站點更新時間 {live['updated']}｜{see_tab(TAB_NOW)}")
    else:
        box.metric("現在可借車數（即時）", "—")
        box.caption(f"{facts.get('live_reason', '沒有即時資料')}｜{see_tab(TAB_NOW)}")

    projection = facts.get("projection")
    for column, key, question, label in (
        (row1[1], "empty", "② 等一下還借得到嗎？", "未來 12 小時會沒車嗎"),
        (row1[2], "full", "③ 等一下還得進去嗎？", "未來 12 小時會滿站嗎"),
    ):
        box = card(column, question, "即時資料")
        if projection is not None:
            box.metric(label, format_hit(projection[key]))
            box.caption(f"現在車數 + 預測借還，不含調度｜{see_tab(TAB_NOW)}")
        else:
            box.metric(label, "—")
            reason = facts.get("projection_reason") or facts.get("live_reason") or "無法推估"
            box.caption(f"{reason}｜{see_tab(TAB_NOW)}")

    row2 = st.columns(3)
    box = card(row2[0], "④ 今天什麼時候最多人借車？", "模型預測")
    window = facts.get("forecast_window")
    today_rows = None
    if window is not None:
        today = facts["forecast_now"].date()
        today_rows = window[window["time"].dt.date == today]
    if today_rows is not None and not today_rows.empty:
        peak = today_rows.loc[today_rows["rent"].idxmax()]
        box.metric("今天預測借車最多的時段", f"{peak['time']:%H}:00～{peak['time']:%H}:59")
        box.caption(
            f"預測借車 {peak['rent']:.1f} 次（今天剩下的 {len(today_rows)} 個小時裡最多）｜{see_tab(TAB_FORECAST)}"
        )
    else:
        box.metric("今天預測借車最多的時段", "—")
        box.caption(f"{facts.get('forecast_reason', '今天沒有剩下的預報時段')}｜{see_tab(TAB_FORECAST)}")

    box = card(row2[1], "⑤ 下雨時借車的人少多少？", "模型預測")
    rain_row = facts.get("rain_row")
    day = facts.get("rain_day")
    if rain_row is not None:
        ratio = float(rain_row["rent_ratio"])
        box.metric("下雨時借車剩下", f"{ratio:.1%}")
        box.caption(
            f"約剩 {ratio * 10:.1f} 成（側邊欄選的{WEEKDAYS[weekday]} {hour:02d}:00，雨量 5 mm 比 0 mm）｜{see_tab(TAB_RAIN)}"
        )
    else:
        box.metric("下雨時借車剩下", "—")
        box.caption(f"{facts.get('rain_reason', '無法計算')}｜{see_tab(TAB_RAIN)}")

    box = card(row2[2], "⑥ 今天是上課期間還是寒暑假？", None, "📅 臺大行事曆（固定日期，不是預測）")
    today = app_config.taipei_today()
    period = academic_calendar.period_of(today)
    if period == academic_calendar.UNKNOWN:
        box.metric("今天是哪個期間", "行事曆範圍外")
        box.caption(f"{today} 不在已輸入的行事曆範圍內｜{see_tab(TAB_ABOUT)}")
    else:
        box.metric("今天是哪個期間", period)
        nxt = academic_calendar.next_change(today)
        nxt_text = f"{nxt[0]:%Y-%m-%d} 起{nxt[1]}；" if nxt else ""
        box.caption(f"{nxt_text}模型會分開處理寒暑假｜{see_tab(TAB_ABOUT)}")


# ---------------------------------------------------------------- 各分頁
def render_history_tab(
    target: pd.Series,
    comparison: dict,
    curve: pd.DataFrame,
    weekday: int,
    weekday_name: str,
    time_str: str,
    slot_idx: int,
    hour: int,
    mode: str,
    weather_mode: str,
    total_rows: int,
    batch_count: int,
) -> None:
    page_intro("用過去的資料比較側邊欄選的星期幾、時間，晴天和雨天差多少。")
    section(
        f"晴雨車況對比｜{weekday_name} {time_str}",
        "推算資料",
        "過去 56 天同星期、同時段，晴天和雨天平均可借車數與空位；🟢 充裕、🟡 注意、🔴 很可能借不到／還不了。",
    )
    st.caption(f"資料規模：{total_rows:,} 筆歷史資料｜{batch_count:,} 個半小時批次｜本時段樣本：晴天 {comparison['sunny_sample_count']}、雨天 {comparison['rainy_sample_count']}")
    sunny_bikes, sunny_slots = comparison["sunny_bikes"], comparison["sunny_slots"]
    rainy_bikes, rainy_slots = comparison["rainy_bikes"], comparison["rainy_slots"]
    sunny_value = sunny_bikes if mode == "Borrow" else sunny_slots
    rainy_value = rainy_bikes if mode == "Borrow" else rainy_slots
    col1, col2, col3 = st.columns(3)
    col1.metric("☀️ 無下雨預計車況", f"可借 {sunny_bikes:.1f} 台 / 空位 {sunny_slots:.1f} 格")
    col1.caption(risk_label(sunny_value, float(target["total_capacity"] or 1), mode))
    col2.metric("🌧️ 有下雨預計車況", f"可借 {rainy_bikes:.1f} 台 / 空位 {rainy_slots:.1f} 格")
    col2.caption(risk_label(rainy_value, float(target["total_capacity"] or 1), mode))
    delta = comparison["delta_bikes"]
    summary = f"下雨天在 {time_str} 預計比晴天{'多' if delta >= 0 else '少'}滯留 {abs(delta):.1f} 台車。"
    if mode == "Borrow" and sunny_bikes < float(target["total_capacity"] or 1) * 0.12:
        restock_slot = next_restock_slot(slot_idx)
        if restock_slot is None:
            summary += " 晴天可能借光見底，今天之後沒有假設的調度時段。"
        else:
            summary += f" 晴天可能借光見底，可以留意 {TIME_SLOTS[restock_slot]} 可能的調度補車（假設的時段）。"
    col3.metric("📊 晴雨車輛差異", f"{delta:+.1f} 台")
    col3.info(summary)
    if note := restock_note(slot_idx):
        st.warning(note)

    section(
        "一天 24 小時晴雨車況曲線",
        "推算資料",
        "同一個星期幾每 30 分鐘的平均可借車數（或可還空位），晴天、雨天各一條線。",
    )
    chart = go.Figure()
    if weather_mode in ("compare", "sunny"):
        chart.add_trace(go.Scatter(x=curve["slot_idx"], y=curve["sunny_bikes" if mode == "Borrow" else "sunny_slots"], mode="lines+markers", name="☀️ 無下雨", line=dict(color="#10B981", width=3)))
    if weather_mode in ("compare", "rainy"):
        chart.add_trace(go.Scatter(x=curve["slot_idx"], y=curve["rainy_bikes" if mode == "Borrow" else "rainy_slots"], mode="lines+markers", name="🌧️ 有下雨", line=dict(color="#2563EB", width=3, dash="dash")))
    for restock_slot in sorted(RESTOCK_SLOTS):
        chart.add_vline(x=restock_slot, line_dash="dot", line_color="#F97316", annotation_text="🚛 調度", annotation_position="top")
    chart.add_vline(x=slot_idx, line_dash="dash", line_color="#7C3AED", annotation_text=f"選定 {time_str}", annotation_position="bottom right")
    chart.update_layout(
        title=(
            f"平均{'可借車數' if mode == 'Borrow' else '可還空位'}：綠實線 = 晴天、藍虛線 = 雨天"
            "（差越多 = 下雨影響越大；🚛 = 假設的調度時段）"
        ),
        height=470,
        xaxis=dict(
            title="時間",
            tickmode="array",
            tickvals=list(range(48)),
            ticktext=TIME_SLOTS,
            tickangle=-45,
        ),
        yaxis_title="可借車輛數" if mode == "Borrow" else "可還空位數",
        hovermode="x unified",
    )
    st.plotly_chart(chart, width="stretch")

    section(
        "真實借還次數（臺北市租借紀錄）",
        "真實紀錄",
        "臺北市真實租借紀錄中，這個站在選定星期幾、那個小時平均被借走、還回幾次；預設只算上課期間。",
    )
    render_trip_flow(target, weekday, hour, weather_mode)


def render_nearby_tab(
    stations: pd.DataFrame,
    slot_summary: pd.DataFrame,
    curve: pd.DataFrame,
    target: pd.Series,
    weekday: int,
    slot_idx: int,
    mode: str,
    weather_mode: str,
) -> None:
    page_intro("主站點借不到（還不了）時可以改去哪一站，以及周邊各站在選定時間的預計車況。")
    section(
        "附近替代站推薦",
        "推算資料",
        f"{ALT_MAX_DISTANCE_M} 公尺內（走路約 8 分鐘）、預計數量 ≥ {ALT_MIN_COUNT}、不是 🔴 的站，先比燈號再比距離，最多 3 個。",
    )
    alternatives = find_nearby_alternatives(stations, slot_summary, target, weekday, slot_idx, mode, weather_mode)
    if alternatives.empty:
        st.info("600 公尺內沒有車況足夠的替代站")
    else:
        if len(alternatives) < 3:
            st.caption(f"600 公尺內符合條件（預計數量 ≥ {ALT_MIN_COUNT}）的替代站只有 {len(alternatives)} 站。")
        display = alternatives[["station_name", "status", "distance_m", "walk_minutes"]].copy()
        display["distance_m"] = display["distance_m"].round().astype(int)
        display.columns = ["站點", "狀態", "直線距離（公尺）", "步行（分鐘）"]
        if weather_mode == "compare":
            metric = "available_bikes" if mode == "Borrow" else "available_slots"
            label = "可借" if mode == "Borrow" else "可還空位"
            display[f"晴天預計{label}"] = alternatives[f"sunny_{metric}"].round(1).to_numpy()
            display[f"雨天預計{label}"] = alternatives[f"rainy_{metric}"].round(1).to_numpy()
            st.caption("篩選與排序以晴天預測為準。")
        else:
            display["預計可借"] = alternatives[f"{weather_mode}_available_bikes"].round(1).to_numpy()
            display["預計可還空位"] = alternatives[f"{weather_mode}_available_slots"].round(1).to_numpy()
        st.dataframe(display, hide_index=True, width="stretch")

    section(
        "臺大生活圈站點地圖",
        "推算資料",
        "顏色 = 選定星期、時間、天氣下的預計車況（借車看可借車數，還車看空位）。",
    )
    render_map(stations, slot_summary, curve, target, weekday, slot_idx, mode, weather_mode)


def render_sidebar(stations: pd.DataFrame) -> tuple[pd.Series, str, str, str, str]:
    """側邊欄：① 選站點 → ② 選時間 → ③ 顯示選項；回傳 (主站點, 星期, 時間, 使用模式, 天氣檢視模式)。"""
    with st.sidebar:
        st.header("查詢控制")
        st.caption("① 選站 → ② 選時間 → ③ 選借／還與天氣，再點右邊分頁；第一次用先看「📌 總覽」。")

        st.markdown("##### ① 選站點")
        st.caption("影響：所有分頁。")
        search = st.text_input(
            "搜尋站點關鍵字",
            placeholder="總圖、公館、生機",
            help="輸入站名的一部分，下面的站點清單只留下名字有這幾個字的站；清空就恢復全部站。",
        ).strip()
        filtered = (
            stations
            if not search
            else stations[stations["station_name"].str.contains(search, regex=False, na=False)]
        )
        if filtered.empty:
            st.warning("找不到站點，請換一個關鍵字。")
            filtered = stations
        station_names = filtered["station_name"].tolist()
        default_index = station_names.index(DEFAULT_STATION_NAME) if DEFAULT_STATION_NAME in station_names else 0
        station_name = st.selectbox(
            "主站點",
            station_names,
            index=default_index,
            help="你想借車或還車的站。所有分頁都會以這個站為主；地圖上是藍色星星。",
        )
        target = stations[stations["station_name"] == station_name].iloc[0]

        st.markdown("##### ② 選時間")
        st.caption(f"影響：{TAB_HISTORY}、{TAB_NEARBY}、{TAB_RAIN}與總覽的下雨卡片（其他頁用現在時間）。")
        weekday_name = st.selectbox(
            "預測星期",
            WEEKDAYS,
            help="要看星期幾的情況。歷史資料會只取這個星期幾的日子來平均。",
        )
        time_str = st.select_slider(
            "預計時間",
            options=TIME_SLOTS,
            value="08:00",
            help="要看幾點的情況（每 30 分鐘一格）。真實租借紀錄和下雨影響只到小時，會用這個時間所在的整點。",
        )

        st.markdown("##### ③ 顯示選項")
        st.caption(f"影響：{TAB_HISTORY}、{TAB_NEARBY}。")
        mode = st.radio(
            "使用模式",
            ["Borrow", "Return"],
            format_func=lambda value: "我要借車 (Borrow)" if value == "Borrow" else "我要還車 (Return)",
            help="借車看「可借車數」，還車看「可還空位」；燈號、曲線、替代站和地圖顏色都會跟著換。",
        )
        weather_mode = st.radio(
            "天氣檢視模式",
            ["compare", "sunny", "rainy"],
            format_func=lambda value: {
                "compare": "⚖️ 晴雨雙曲線比對（預設）",
                "sunny": "☀️ 僅顯示「無下雨」預測",
                "rainy": "🌧️ 僅顯示「有下雨」預測",
            }[value],
            help="圖表要同時畫晴天和雨天，還是只畫一種。替代站和地圖顏色在「比對」時以晴天為準。",
        )
    return target, weekday_name, time_str, mode, weather_mode


def main() -> None:
    st.set_page_config(page_title="臺大 YouBike 晴雨決策系統", page_icon="🚲", layout="wide")
    st.title("🚲 臺大生活圈 YouBike 2.0｜晴雨通勤 AI")
    st.caption("選一個站：看現在有沒有車、等一下會不會沒車或滿站、下雨差多少、附近可以改去哪。")
    try:
        slot_summary, stations, total_rows, batch_count = load_data()
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.error(f"資料載入失敗：{exc}")
        st.stop()

    target, weekday_name, time_str, mode, weather_mode = render_sidebar(stations)
    weekday = WEEKDAYS.index(weekday_name)
    slot_idx = TIME_SLOTS.index(time_str)
    hour = slot_idx // 2
    try:
        comparison, curve = get_station_weather_comparison(
            target["station_id"], weekday, time_str, db_path=DB_PATH
        )
    except (OSError, sqlite3.Error, ValueError) as exc:
        st.error(f"目前站點的預測資料無法取得：{exc}")
        st.stop()

    tabs = dict(zip(TAB_NAMES, st.tabs(TAB_NAMES)))
    facts: dict = {}  # 各分頁算好的數字，最後交給「總覽」頁顯示
    # 未來 48 小時預測只算一次，「現在去借還得到嗎」（前 12 小時）和「未來兩天好借好還嗎」兩頁共用。
    prep = prepare_forecast(target)
    with tabs[TAB_FORECAST]:
        page_intro("接下來 48 小時這個站什麼時候難借、什麼時候難還（不受側邊欄星期、時間影響）。")
        section(
            "未來 48 小時：車會變多還是變少",
            "模型預測",
            "天氣預報 × 預測模型，算出每小時「預測還車 − 預測借車」：正 = 車變多（難還）、負 = 車變少（難借）。",
        )
        render_forecast_prediction(target, prep, facts)
    with tabs[TAB_NOW]:
        page_intro("這個站現在有幾台車，接下來 12 小時會不會被借光或停滿（不受側邊欄星期、時間影響）。")
        if prep["projection_window"] is None:
            render_live_projection_unavailable(prep["projection_reason"] or "無法推估未來 12 小時車數。", facts)
        else:
            render_live_projection(target, prep["projection_window"], prep["now"], stations, slot_summary, facts)
    with tabs[TAB_NEARBY]:
        render_nearby_tab(stations, slot_summary, curve, target, weekday, slot_idx, mode, weather_mode)
    with tabs[TAB_HISTORY]:
        render_history_tab(
            target, comparison, curve, weekday, weekday_name, time_str, slot_idx, hour,
            mode, weather_mode, total_rows, batch_count,
        )
    with tabs[TAB_RAIN]:
        page_intro("下雨時哪些站借車量掉最多、哪些幾乎不受影響（用側邊欄的星期與整點）。")
        section(
            "下雨影響排行",
            "模型預測",
            "同一站、同一時間，模型分別算 0 mm 和每小時 5 mm 的雨，看下雨時借車量剩下晴天的幾 %。",
        )
        render_rain_impact_rank(target, weekday, hour, facts)
    with tabs[TAB_RESTOCK]:
        render_restock_tab(target, stations, live_collector.DB_PATH, live_collector.LIVE_CSV_DIR)
    with tabs[TAB_ABOUT]:
        render_about_tab()
    with tabs[TAB_OVERVIEW]:
        render_overview(target, facts, weekday, hour)


if __name__ == "__main__":
    main()
