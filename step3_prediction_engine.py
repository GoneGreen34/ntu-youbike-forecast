"""SQLite-backed 30-minute sunny/rainy prediction engine."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd


DB_PATH = Path(__file__).resolve().parent / "ntu_youbike.db"
# 官方調度補車/清車常見時段（slot_idx）：06:00, 09:00, 09:30, 16:00。
# 全專案唯一定義；app.py 由此 import。
RESTOCK_SLOTS = frozenset({12, 18, 19, 32})


def parse_time_slot(time_str: str) -> int:
    hour_text, minute_text = time_str.split(":", 1)
    hour, minute = int(hour_text), int(minute_text)
    if not 0 <= hour <= 23 or minute not in (0, 30):
        raise ValueError("time_str 必須是 HH:00 或 HH:30")
    return hour * 2 + minute // 30


def slot_label(slot_idx: int) -> str:
    if not 0 <= slot_idx < 48:
        raise ValueError("slot_idx 必須介於 0 和 47")
    return f"{slot_idx // 2:02d}:{'30' if slot_idx % 2 else '00'}"


# 雲端用的 web_data.db 沒有 station_status 原始資料，只有 tools/build_web_db.py 用下面同一個查詢
# 先算好的結果（WEB_CURVE_TABLE：每站 × 星期 × 晴雨 × 30 分鐘時間槽一列）。
WEB_CURVE_TABLE = "web_curve"


def _has_web_curve(conn: sqlite3.Connection) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (WEB_CURVE_TABLE,)
    ).fetchone() is not None


def _query(conn: sqlite3.Connection, station_id: str, weekday: int, is_rainy: int) -> pd.DataFrame:
    if _has_web_curve(conn):
        return pd.read_sql_query(
            f"""
            SELECT slot_idx, bikes, slots, sample_count
            FROM {WEB_CURVE_TABLE}
            WHERE station_id = ? AND weekday = ? AND is_rainy = ?
            ORDER BY slot_idx
            """,
            conn,
            params=(station_id, weekday, is_rainy),
        )
    return query_station_status_curve(conn, station_id, weekday, is_rainy)


def query_station_status_curve(conn: sqlite3.Connection, station_id: str, weekday: int, is_rainy: int) -> pd.DataFrame:
    """從 station_status 原始資料算單一站、星期（星期一 = 0）、晴雨的 30 分鐘平均車況。"""
    sqlite_weekday = (weekday + 1) % 7
    return pd.read_sql_query(
        """
        SELECT
            CAST(strftime('%H', scraped_at) AS INTEGER) * 2
              + CASE WHEN CAST(strftime('%M', scraped_at) AS INTEGER) >= 30 THEN 1 ELSE 0 END AS slot_idx,
            AVG(available_bikes) AS bikes,
            AVG(available_slots) AS slots,
            COUNT(*) AS sample_count
        FROM station_status
        WHERE station_id = ?
          AND CAST(strftime('%w', scraped_at) AS INTEGER) = ?
          AND is_rainy = ?
          AND strftime('%S', scraped_at) = '00'
        GROUP BY slot_idx
        ORDER BY slot_idx
        """,
        conn,
        params=(station_id, sqlite_weekday, is_rainy),
    )


def _complete_curve(data: pd.DataFrame, prefix: str) -> pd.DataFrame:
    if data.empty:
        raise ValueError(f"{prefix} 歷史資料不存在，無法建立 48 個半小時預測槽。")
    curve = data.set_index("slot_idx").reindex(range(48))
    for column in ("bikes", "slots"):
        curve[column] = curve[column].interpolate().ffill().bfill()
    curve["sample_count"] = curve["sample_count"].fillna(0).astype(int)
    return curve.rename(
        columns={
            "bikes": f"{prefix}_bikes",
            "slots": f"{prefix}_slots",
            "sample_count": f"{prefix}_sample_count",
        }
    ).reset_index()


def get_station_24h_curve(
    station_id: str,
    weekday: int,
    db_path: Path = DB_PATH,
) -> pd.DataFrame:
    with closing(sqlite3.connect(db_path)) as conn:
        sunny = _complete_curve(_query(conn, station_id, weekday, 0), "sunny")
        rainy = _complete_curve(_query(conn, station_id, weekday, 1), "rainy")
    curve = sunny.merge(rainy, on="slot_idx", how="outer").sort_values("slot_idx").ffill().bfill()
    curve["hour"] = curve["slot_idx"] // 2
    curve["minute"] = (curve["slot_idx"] % 2) * 30
    curve["time_label"] = curve["slot_idx"].map(slot_label)
    curve["restock_note"] = curve["slot_idx"].isin(RESTOCK_SLOTS).map(
        lambda active: "官方調度補車/清車活躍時段" if active else ""
    )
    return curve


def get_station_weather_comparison(
    station_id: str,
    weekday: int,
    time_str: str | None = None,
    *,
    hour: int | None = None,
    minute: int = 0,
    db_path: Path = DB_PATH,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    if time_str is not None:
        slot_idx = parse_time_slot(time_str)
    elif hour is not None:
        slot_idx = parse_time_slot(f"{hour:02d}:{minute:02d}")
    else:
        raise ValueError("請提供 time_str 或 hour")
    if not 0 <= slot_idx < 48:
        raise ValueError(f"無效的時間槽：{slot_idx}")
    curve = get_station_24h_curve(station_id, weekday, db_path)
    selected_rows = curve.loc[curve["slot_idx"].astype(int) == slot_idx]
    if selected_rows.empty:
        raise ValueError(
            f"站點 {station_id} 在星期 {weekday} 的 {slot_label(slot_idx)} 沒有可用預測資料。"
        )
    selected = selected_rows.iloc[0]
    comparison: dict[str, float | int] = {
        "sunny_bikes": float(selected["sunny_bikes"]),
        "sunny_slots": float(selected["sunny_slots"]),
        "rainy_bikes": float(selected["rainy_bikes"]),
        "rainy_slots": float(selected["rainy_slots"]),
        "delta_bikes": float(selected["rainy_bikes"] - selected["sunny_bikes"]),
        "delta_slots": float(selected["rainy_slots"] - selected["sunny_slots"]),
        "sunny_sample_count": int(selected["sunny_sample_count"]),
        "rainy_sample_count": int(selected["rainy_sample_count"]),
    }
    return comparison, curve


if __name__ == "__main__":
    print("請由 app.py 或其他程式呼叫 get_station_weather_comparison()。")
