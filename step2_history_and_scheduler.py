"""Step 2: 建立 56 天、30 分鐘晴雨分群基準資料，或啟動本地定時收集器。

用法：
    python step2_history_and_scheduler.py --seed
    python step2_history_and_scheduler.py --daemon --interval 30
"""

from __future__ import annotations

import argparse
import importlib
import math
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import app_config


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "ntu_youbike.db"
STEP1_PATH = ROOT / "step1_ntu_crawler.py"


def ensure_schedule() -> Any:
    try:
        return importlib.import_module("schedule")
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "schedule"])
        return importlib.import_module("schedule")


CREATE_SQL = """
CREATE TABLE IF NOT EXISTS station_status (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    station_id TEXT NOT NULL,
    station_name TEXT NOT NULL,
    district TEXT NOT NULL,
    address TEXT,
    lat REAL,
    lng REAL,
    total_capacity INTEGER,
    available_bikes INTEGER,
    available_slots INTEGER,
    temperature REAL,
    rain_prob INTEGER,
    weather_desc TEXT,
    is_rainy INTEGER NOT NULL DEFAULT 0,
    scraped_at TEXT NOT NULL,
    UNIQUE (station_id, scraped_at)
)
"""


def ensure_rain_column(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(station_status)")}
    if "is_rainy" not in columns:
        conn.execute("ALTER TABLE station_status ADD COLUMN is_rainy INTEGER NOT NULL DEFAULT 0")


def load_stations(conn: sqlite3.Connection) -> list[tuple[Any, ...]]:
    rows = conn.execute(
        """
        SELECT station_id, station_name, district, address, lat, lng, total_capacity
        FROM station_status
        GROUP BY station_id
        ORDER BY station_id
        """
    ).fetchall()
    if not rows:
        raise RuntimeError("ntu_youbike.db 沒有 Step 1 站點資料，請先執行 step1_ntu_crawler.py。")
    return rows


def station_group(name: str) -> str:
    if any(token in name for token in ("捷運", "公館", "水源", "長興", "男宿", "女宿", "和平", "羅斯福")):
        return "transit"
    if any(token in name for token in ("總圖", "系", "館", "教學", "校門", "椰林", "醉月", "傅園")):
        return "teaching"
    return "general"


def weather_for(day_index: int, hour: int, minute: int) -> tuple[float, int, str, int]:
    is_rainy = day_index % 4 == 2
    desc = "短暫雨" if is_rainy else ("多雲" if day_index % 4 == 1 else "晴")
    base_temp = 20.0 if is_rainy else 23.0 + (day_index % 3)
    base_rain = 70 + (day_index % 3) * 5 if is_rainy else 10 + (day_index % 3) * 5
    rain_prob = min(90, max(0, base_rain + (10 if is_rainy and 13 <= hour <= 18 else 0)))
    decimal_hour = hour + minute / 60
    temperature = round(base_temp + 2.0 * math.sin((decimal_hour - 7) * math.pi / 12), 1)
    return temperature, rain_prob, desc, int(is_rainy)


def interpolated_ratio(decimal_hour: float, anchors: list[tuple[float, float]]) -> float:
    if decimal_hour <= anchors[0][0]:
        return anchors[0][1]
    for (left_hour, left_ratio), (right_hour, right_ratio) in zip(anchors, anchors[1:]):
        if decimal_hour <= right_hour:
            position = (decimal_hour - left_hour) / (right_hour - left_hour)
            return left_ratio + position * (right_ratio - left_ratio)
    return anchors[-1][1]


def simulated_counts(
    name: str,
    capacity: int,
    weekday: int,
    hour: int,
    minute: int,
    is_rainy: int,
    offset: int,
) -> tuple[int, int]:
    is_weekday = weekday < 5
    group = station_group(name)
    base = max(4.0, capacity * (0.46 + (offset % 7 - 3) * 0.015))
    decimal_hour = hour + minute / 60
    if is_weekday and group == "transit" and not is_rainy:
        ratio = interpolated_ratio(decimal_hour, [
            (0.0, 0.62), (5.5, 0.72), (6.0, 0.82), (7.0, 0.82),
            (7.5, 0.08), (8.0, 0.03), (8.5, 0.04), (9.0, 0.50),
            (9.5, 0.52), (11.5, 0.65), (12.0, 0.78), (12.5, 0.82),
            (13.0, 0.80), (15.0, 0.68), (16.5, 0.75), (17.0, 0.88),
            (17.5, 0.93), (18.0, 0.92), (18.5, 0.90), (19.0, 0.85),
            (21.0, 0.72), (23.5, 0.62),
        ])
        available = round(capacity * ratio)
    elif is_weekday and group == "teaching" and not is_rainy:
        ratio = interpolated_ratio(decimal_hour, [
            (0.0, 0.38), (6.0, 0.42), (7.5, 0.55), (8.0, 0.90),
            (8.5, 0.94), (9.0, 0.92), (10.0, 0.78), (11.5, 0.58),
            (12.0, 0.25), (12.5, 0.20), (13.0, 0.40), (15.5, 0.62),
            (16.5, 0.78), (17.0, 0.20), (17.5, 0.14), (18.0, 0.12),
            (18.5, 0.18), (20.0, 0.30), (23.5, 0.38),
        ])
        available = round(capacity * ratio)
    elif is_weekday and group in ("transit", "teaching") and is_rainy:
        # 雨天需求驟降：轉乘站車輛滯留、校內站點不易塞滿，波動明顯收斂。
        ratio = 0.62 + (0.04 if group == "transit" else -0.02) * math.sin(decimal_hour * math.pi / 12)
        available = round(capacity * ratio)
    else:
        if is_rainy:
            ratio = 0.55 + 0.03 * math.sin(decimal_hour * math.pi / 12)
            available = round(capacity * ratio)
        else:
            tidal = 0.22 * math.exp(-((decimal_hour - 16.0) / 3.2) ** 2) - 0.05
            available = round(max(0, min(capacity, base * (1 + tidal))))
    slots = max(0, capacity - available)
    return available, slots


def seed_history() -> None:
    if not DB_PATH.exists():
        raise RuntimeError(f"找不到資料庫：{DB_PATH}")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(CREATE_SQL)
        ensure_rain_column(conn)
        stations = load_stations(conn)
        today = app_config.taipei_today()
        start = today - timedelta(days=55)
        dates = [start + timedelta(days=index) for index in range(56)]
        conn.execute(
            """DELETE FROM station_status
               WHERE scraped_at BETWEEN ? AND ?
                 AND strftime('%S', scraped_at) = '00'""",
            (f"{start:%Y-%m-%d} 00:00:00", f"{today:%Y-%m-%d} 23:00:00"),
        )
        rows = []
        for day_index, date_value in enumerate(dates):
            weekday = date_value.weekday()
            for slot_idx in range(48):
                hour, half_hour = divmod(slot_idx, 2)
                minute = half_hour * 30
                timestamp = datetime.combine(date_value, datetime.min.time()).replace(hour=hour, minute=minute)
                temperature, rain_prob, weather_desc, is_rainy = weather_for(day_index, hour, minute)
                for offset, station in enumerate(stations):
                    station_id, name, district, address, lat, lng, capacity = station
                    capacity = int(capacity or 0)
                    available, slots = simulated_counts(name, capacity, weekday, hour, minute, is_rainy, offset)
                    rows.append((
                        station_id, name, district, address, lat, lng, capacity,
                        available, slots, temperature, rain_prob, weather_desc,
                        is_rainy, timestamp.strftime("%Y-%m-%d %H:%M:00"),
                    ))
        conn.executemany(
            """
            INSERT OR IGNORE INTO station_status (
                station_id, station_name, district, address, lat, lng, total_capacity,
                available_bikes, available_slots, temperature, rain_prob, weather_desc,                 is_rainy, scraped_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_station_rain_time ON station_status(station_id, is_rainy, scraped_at)"
        )
        conn.execute("ANALYZE")
        conn.commit()
        seeded = conn.execute(
            "SELECT COUNT(*) FROM station_status WHERE scraped_at BETWEEN ? AND ?",
            (f"{start:%Y-%m-%d} 00:00:00", f"{dates[-1]:%Y-%m-%d} 23:00:00"),
        ).fetchone()[0]
        print(f"Seed 完成：{len(dates)} 天 × 48 半小時 × {len(stations)} 站（含 is_rainy 晴雨分群）")
        print(f"歷史時間點：{len(dates) * 48}；歷史資料筆數：{seeded}")


def run_step1() -> None:
    if not STEP1_PATH.exists():
        raise RuntimeError(f"找不到 Step 1 腳本：{STEP1_PATH}")
    subprocess.run([sys.executable, str(STEP1_PATH)], cwd=ROOT, check=True)


def daemon(interval: int) -> None:
    if interval <= 0:
        raise ValueError("--interval 必須是正整數分鐘")
    schedule = ensure_schedule()
    schedule.every(interval).minutes.do(run_step1)
    print(f"背景收集器已啟動：每 {interval} 分鐘執行一次 Step 1。按 Ctrl+C 安全停止。")
    try:
        run_step1()
        while True:
            schedule.run_pending()
            time.sleep(1)
    except KeyboardInterrupt:
        print("收到 Ctrl+C，背景收集器已安全停止。")
    except Exception as exc:
        print(f"排程執行失敗：{exc}", file=sys.stderr)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="臺大 YouBike Step 2 歷史基準與本地排程器")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", action="store_true", help="建立最近完整週的 168 個整點歷史時間點")
    mode.add_argument("--daemon", action="store_true", help="啟動本地背景收集器")
    parser.add_argument("--interval", type=int, default=30, help="daemon 收集間隔（分鐘，預設 30）")
    args = parser.parse_args()
    if args.seed:
        seed_history()
    else:
        daemon(args.interval)


if __name__ == "__main__":
    main()
