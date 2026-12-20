"""Import real weather and reconstruct station-level 30-minute history.

The official YouBike feed supplies current station observations.  Public
historical station-level trip data was probed but was not available from the
tested data.taipei/data.gov.tw endpoints, so generated history is explicitly
marked as ``spatial_temporal_reconstruction`` rather than official history.
Weather values come from Open-Meteo Archive and are real observations/model
reanalysis returned by that public API.
"""

from __future__ import annotations

import json
import math
import sqlite3
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import requests

import app_config


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "ntu_youbike.db"
HEADERS = {"User-Agent": "NTU-YouBike-open-data-importer/1.0", "Accept": "application/json"}
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DATA_TAIPEI_URLS = (
    "https://data.taipei/api/v1/dataset",
    "https://data.gov.tw/api/front/datasets",
)
WEATHER_LAT = 25.0174
WEATHER_LNG = 121.5405


def fetch_json(url: str, params: dict[str, Any] | None = None) -> tuple[int, Any]:
    response = requests.get(url, params=params, headers=HEADERS, timeout=15)
    response.raise_for_status()
    return response.status_code, response.json()


def probe_catalogs() -> list[str]:
    results = []
    for url in DATA_TAIPEI_URLS:
        try:
            status, payload = fetch_json(url, {"q": "YouBike 自行車"})
            results.append(f"{url} -> HTTP {status}, JSON keys={list(payload)[:8] if isinstance(payload, dict) else type(payload).__name__}")
        except Exception as exc:
            results.append(f"{url} -> unavailable: {type(exc).__name__}: {exc}")
    return results


def fetch_weather(start: date, end: date) -> dict[str, Any]:
    params = {
        "latitude": WEATHER_LAT,
        "longitude": WEATHER_LNG,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": "temperature_2m,precipitation",
        "timezone": "Asia/Taipei",
    }
    _, payload = fetch_json(ARCHIVE_URL, params)
    hourly = payload.get("hourly")
    if not hourly or not hourly.get("time"):
        raise RuntimeError("Open-Meteo 回應缺少 hourly 時間序列。")
    return payload


def weather_slots(payload: dict[str, Any], start: date) -> dict[str, tuple[float, float, int]]:
    hourly = payload["hourly"]
    result: dict[str, tuple[float, float, int]] = {}
    for stamp, temp, rain in zip(hourly["time"], hourly["temperature_2m"], hourly["precipitation"]):
        parsed = datetime.fromisoformat(stamp)
        temperature = float(temp) if temp is not None else 0.0
        precipitation = float(rain or 0.0)
        rainy = int(precipitation > 0.1)
        for minute in (0, 30):
            slot = parsed.replace(minute=minute).strftime("%Y-%m-%d %H:%M:00")
            result[slot] = (temperature, precipitation, rainy)
    return result


def load_current_stations(conn: sqlite3.Connection) -> list[tuple[Any, ...]]:
    latest = conn.execute("SELECT MAX(scraped_at) FROM station_status WHERE substr(scraped_at, -2) != '00'").fetchone()[0]
    query = """
        SELECT station_id, station_name, district, address, lat, lng, total_capacity,
               available_bikes, available_slots
        FROM station_status
        WHERE scraped_at = ?
        ORDER BY station_id
    """
    rows = conn.execute(query, (latest,)).fetchall() if latest else []
    if not rows:
        rows = conn.execute(
            """
            SELECT station_id, station_name, district, address, lat, lng, total_capacity,
                   available_bikes, available_slots
            FROM station_status
            GROUP BY station_id
            ORDER BY station_id
            """
        ).fetchall()
    if not rows:
        raise RuntimeError("資料庫找不到可用的官方即時站點快照。")
    return rows


def distance_m(lat: float, lng: float, anchor: tuple[float, float]) -> float:
    dy = (lat - anchor[0]) * 111_000
    dx = (lng - anchor[1]) * 111_000 * math.cos(math.radians(lat))
    return math.hypot(dx, dy)


def spatial_profile(lat: float, lng: float) -> tuple[float, float]:
    """Derive two station-specific factors from coordinates only."""
    transit = min(distance_m(lat, lng, (25.015, 121.535)) / 1800, 1.0)
    campus = min(distance_m(lat, lng, (25.0174, 121.5405)) / 1600, 1.0)
    return transit, campus


def reconstructed_counts(
    station: tuple[Any, ...],
    current_ratio: float,
    timestamp: datetime,
    temperature: float,
    precipitation: float,
) -> tuple[int, int]:
    _, _, _, _, lat, lng, capacity, _, _ = station
    capacity = max(int(capacity or 0), 1)
    transit, campus = spatial_profile(float(lat), float(lng))
    hour = timestamp.hour + timestamp.minute / 60
    weekday = timestamp.weekday() < 5
    commute = math.exp(-((hour - 8.0) / 1.2) ** 2) - math.exp(-((hour - 17.5) / 1.6) ** 2)
    lunch = math.exp(-((hour - 12.5) / 1.0) ** 2)
    leisure = math.exp(-((hour - 16.0) / 3.2) ** 2)
    spatial_flow = (0.32 * (transit - campus) * commute) + (0.18 * (campus - transit) * lunch)
    if weekday:
        spatial_flow += 0.36 * (campus - transit) * commute
    else:
        spatial_flow += 0.12 * (0.5 - transit) * leisure
    rain_damping = max(0.0, min(0.35, precipitation / 12))
    temperature_effect = (temperature - 22.0) * 0.004
    ratio = max(0.04, min(0.96, current_ratio + spatial_flow * (1 - rain_damping) + temperature_effect))
    bikes = round(capacity * ratio)
    return bikes, capacity - bikes


def ensure_schema(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(station_status)")}
    if "rain_mm" not in columns:
        conn.execute("ALTER TABLE station_status ADD COLUMN rain_mm REAL")
    if "data_source" not in columns:
        conn.execute("ALTER TABLE station_status ADD COLUMN data_source TEXT")
    if "is_rainy" not in columns:
        conn.execute("ALTER TABLE station_status ADD COLUMN is_rainy INTEGER NOT NULL DEFAULT 0")


def import_history() -> None:
    # Archive data is only complete through yesterday; exclude today's partial day.
    today = app_config.taipei_today() - timedelta(days=1)
    start = today - timedelta(days=55)
    print("公開資料探測：")
    for line in probe_catalogs():
        print(f"- {line}")
    payload = fetch_weather(start, today)
    slots = weather_slots(payload, start)
    if len(slots) < 56 * 24 * 2:
        raise RuntimeError(f"Open-Meteo 歷史資料不足：取得 {len(slots)} 個半小時槽。")
    with sqlite3.connect(DB_PATH) as conn:
        ensure_schema(conn)
        stations = load_current_stations(conn)
        start_text = f"{start:%Y-%m-%d} 00:00:00"
        end_text = f"{today:%Y-%m-%d} 23:30:00"
        # Remove aligned historical batches from previous seed/import runs.
        # Step 1 live snapshots have non-zero seconds and are preserved.
        conn.execute(
            """DELETE FROM station_status
               WHERE scraped_at BETWEEN ? AND ?
                 AND strftime('%S', scraped_at) = '00'""",
            (start_text, end_text),
        )
        conn.execute(
            """DELETE FROM station_status
               WHERE scraped_at > ?
                 AND data_source IS NULL
                 AND strftime('%S', scraped_at) = '00'""",
            (end_text,),
        )
        rows = []
        for timestamp_text, (temperature, precipitation, rainy) in sorted(slots.items()):
            timestamp = datetime.strptime(timestamp_text, "%Y-%m-%d %H:%M:%S")
            for station in stations:
                capacity = max(int(station[6] or 0), 1)
                current_ratio = max(0.02, min(0.98, int(station[7] or 0) / capacity))
                bikes, empty = reconstructed_counts(station, current_ratio, timestamp, temperature, precipitation)
                rows.append((
                    station[0], station[1], station[2], station[3], station[4], station[5],
                    station[6], bikes, empty, temperature, None, "Open-Meteo historical weather",
                    rainy, precipitation, "spatial_temporal_reconstruction", timestamp_text,
                ))
        conn.executemany(
            """
            INSERT OR IGNORE INTO station_status (
                station_id, station_name, district, address, lat, lng, total_capacity,
                available_bikes, available_slots, temperature, rain_prob, weather_desc,
                is_rainy, rain_mm, data_source, scraped_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_station_rain_time ON station_status(station_id, is_rainy, scraped_at)")
        conn.execute("ANALYZE")
        conn.commit()
        rainy_slots = sum(value[2] for value in slots.values())
        temps = [value[0] for value in slots.values()]
        print(f"\nOpen-Meteo 座標：{payload.get('latitude')}, {payload.get('longitude')}（請注意 API 實際回傳網格座標）")
        print(f"真實天氣半小時槽：有雨 {rainy_slots}、無雨 {len(slots) - rainy_slots}")
        print(f"真實氣溫範圍：{min(temps):.1f}°C ~ {max(temps):.1f}°C")
        print(f"站點數：{len(stations)}；重建資料列：{len(rows)}；資料庫總筆數：{conn.execute('SELECT COUNT(*) FROM station_status').fetchone()[0]}")


if __name__ == "__main__":
    import_history()
