"""Step 1: 建立臺大生活圈 YouBike 即時快照 SQLite 資料庫。

執行方式：python step1_ntu_crawler.py
腳本會自動安裝缺少的 requests / beautifulsoup4，抓取官方即時資料與
Open-Meteo 天氣，建立 ntu_youbike.db 並以同一批次時間驗證 INSERT OR IGNORE。
"""

from __future__ import annotations

import importlib
import json
import sqlite3
import subprocess
import sys
from datetime import datetime
from math import hypot
from pathlib import Path
from typing import Any

import app_config


def ensure_dependencies() -> None:
    packages = {"requests": "requests", "bs4": "beautifulsoup4"}
    missing = []
    for module, package in packages.items():
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(package)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", *missing])


ensure_dependencies()

import requests
from bs4 import BeautifulSoup


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "ntu_youbike.db"
HEADERS = {
    "User-Agent": "NTU-YouBike-Midterm/1.0 (educational project; contact unavailable)",
    "Accept": "application/json,text/html;q=0.9,*/*;q=0.8",
}
YOUBIKE_URLS = (
    "https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json",
    "https://tcgbusfs.blob.core.windows.net/blobyoubike/YouBikeTP.json",
)
WEATHER_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude=25.017&longitude=121.539"
    "&current=temperature_2m,weather_code"
    "&hourly=precipitation_probability"
    "&forecast_days=1&timezone=Asia%2FTaipei"
)
WEATHER_PAGE_URL = "https://www.cwa.gov.tw/V8/C/W/County/臺北市.html"
AREAS = {"大安區", "中正區", "臺大公館校區"}
KEYWORDS = (
    "臺大", "台大", "公館", "水源", "羅斯福", "新生南", "辛亥", "基隆路",
    "溫州", "汀州", "和平東", "科技大樓",
)


def as_int(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def as_float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def first(record: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in record and record[key] not in ("", None):
            return record[key]
    return None


def fetch_youbike() -> list[dict[str, Any]]:
    errors = []
    for url in YOUBIKE_URLS:
        try:
            response = requests.get(url, headers=HEADERS, timeout=10)
            response.raise_for_status()
            payload = response.json()
            if isinstance(payload, dict):
                payload = payload.get("retVal") or payload.get("data") or []
            if not isinstance(payload, list) or not payload:
                raise ValueError("回應不是非空站點清單")
            return payload
        except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError("YouBike 官方即時資料端點皆失敗：\n" + "\n".join(errors))


def normalize_station(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "station_id": str(first(record, "sno", "station_id") or ""),
        "station_name": str(first(record, "sna", "station_name") or ""),
        "district": str(first(record, "sarea", "district") or ""),
        "address": first(record, "ar", "address"),
        "lat": as_float(first(record, "lat", "latitude")),
        "lng": as_float(first(record, "lng", "longitude")),
        "total_capacity": as_int(first(record, "tot", "Quantity", "total_capacity")),
        "available_bikes": as_int(first(record, "sbi", "available_rent_bikes")),
        "available_slots": as_int(first(record, "bemp", "available_return_bikes")),
    }


def in_ntu_life_circle(station: dict[str, Any]) -> bool:
    area_match = station["district"] in AREAS
    text = f'{station["station_name"]} {station["address"] or ""}'
    keyword_match = any(keyword in text for keyword in KEYWORDS)
    coordinate_match = (
        station["lat"] is not None
        and station["lng"] is not None
        and 25.008 <= station["lat"] <= 25.028
        and 121.525 <= station["lng"] <= 121.550
    )
    return area_match and (keyword_match or coordinate_match)


def station_priority(station: dict[str, Any]) -> tuple[int, float, str]:
    """讓寬鬆行政區條件下的結果穩定收斂到臺大核心生活圈。"""
    text = f'{station["station_name"]} {station["address"] or ""}'
    keyword_match = any(keyword in text for keyword in KEYWORDS)
    distance = hypot((station["lat"] or 25.017) - 25.017, (station["lng"] or 121.539) - 121.539)
    return (0 if keyword_match else 1, distance, station["station_id"])


def weather_description(code: int | None) -> str:
    descriptions = {
        0: "晴", 1: "大致晴", 2: "局部多雲", 3: "多雲",
        45: "霧", 48: "霧", 51: "毛毛雨", 53: "毛毛雨",
        55: "毛毛雨", 61: "小雨", 63: "中雨", 65: "大雨",
        80: "短暫雨", 81: "短暫雨", 82: "強陣雨",
        95: "雷雨", 96: "雷雨伴冰雹", 99: "雷雨伴冰雹",
    }
    return descriptions.get(code, "天氣資料未分類")


def fetch_weather() -> dict[str, Any]:
    errors = []
    try:
        response = requests.get(WEATHER_URL, headers=HEADERS, timeout=10)
        response.raise_for_status()
        payload = response.json()
        current = payload["current"]
        hourly = payload["hourly"]
        now = datetime.now(app_config.TAIPEI_TZ)  # 預報的時間是臺北時間
        index = min(range(len(hourly["time"])), key=lambda i: abs(
            datetime.fromisoformat(hourly["time"][i]).replace(tzinfo=now.tzinfo) - now
        ))
        code = as_int(current.get("weather_code"))
        return {
            "temperature": as_float(current.get("temperature_2m")),
            "rain_prob": as_int(hourly["precipitation_probability"][index]),
            "weather_desc": weather_description(code),
        }
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError) as exc:
        errors.append(f"Open-Meteo: {exc}")

    try:
        response = requests.get(WEATHER_PAGE_URL, headers=HEADERS, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        text = soup.get_text(" ", strip=True)
        temperature = next(
            (as_float(token.replace("°C", "")) for token in text.split() if token.endswith("°C")),
            None,
        )
        if temperature is None:
            raise ValueError("氣象署頁面找不到氣溫")
        rain_prob = next(
            (as_int(token.rstrip("%")) for token in text.split() if token.rstrip("%").isdigit() and token.endswith("%")),
            0,
        )
        return {"temperature": temperature, "rain_prob": rain_prob, "weather_desc": "氣象署即時天氣"}
    except (requests.RequestException, ValueError, TypeError, AttributeError) as exc:
        errors.append(f"氣象署頁面: {exc}")
    raise RuntimeError("即時天氣主備援皆失敗：\n" + "\n".join(errors))


def create_database(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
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
            scraped_at TEXT NOT NULL,
            UNIQUE (station_id, scraped_at)
        )
        """
    )


def save_snapshot(conn: sqlite3.Connection, stations: list[dict[str, Any]], weather: dict[str, Any], scraped_at: str) -> int:
    sql = """
        INSERT OR IGNORE INTO station_status (
            station_id, station_name, district, address, lat, lng, total_capacity,
            available_bikes, available_slots, temperature, rain_prob, weather_desc, scraped_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    rows = [
        (
            station["station_id"], station["station_name"], station["district"], station["address"],
            station["lat"], station["lng"], station["total_capacity"], station["available_bikes"],
            station["available_slots"], weather["temperature"], weather["rain_prob"],
            weather["weather_desc"], scraped_at,
        )
        for station in stations
    ]
    conn.executemany(sql, rows)
    conn.commit()
    return conn.execute("SELECT COUNT(*) FROM station_status WHERE scraped_at = ?", (scraped_at,)).fetchone()[0]


def main() -> None:
    raw = fetch_youbike()
    stations = [station for station in map(normalize_station, raw) if in_ntu_life_circle(station)]
    if len(stations) > 120:
        stations = sorted(stations, key=station_priority)[:120]
    if not 60 <= len(stations) <= 120:
        raise RuntimeError(f"臺大生活圈篩選結果為 {len(stations)} 站，未落在規格要求的 60～120 站。")
    weather = fetch_weather()
    scraped_at = app_config.taipei_now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        create_database(conn)
        before = conn.execute("SELECT COUNT(*) FROM station_status").fetchone()[0]
        first_count = save_snapshot(conn, stations, weather, scraped_at)
        after_first = conn.execute("SELECT COUNT(*) FROM station_status").fetchone()[0]
        second_count = save_snapshot(conn, stations, weather, scraped_at)
        after_second = conn.execute("SELECT COUNT(*) FROM station_status").fetchone()[0]

    print(f"臺大生活圈站點總數：{len(stations)}")
    print(f"即時天氣：{weather['temperature']:.1f}°C｜降雨機率 {weather['rain_prob']}%｜{weather['weather_desc']}")
    print("前 10 個站點：")
    for station in stations[:10]:
        print(
            f"- {station['station_name']} | 可借 {station['available_bikes']} | "
            f"可還 {station['available_slots']} | ({station['lat']}, {station['lng']}) | "
            f"{weather['temperature']:.1f}°C / {weather['rain_prob']}% / {weather['weather_desc']}"
        )
    print(f"資料庫：{DB_PATH}")
    print(f"首次寫入批次 {scraped_at}：{first_count} 筆（執行前 {before}，執行後 {after_first}）")
    print(f"重複寫入測試：{second_count} 筆，筆數維持不變：{after_second == after_first}")


if __name__ == "__main__":
    main()
