"""Step 4：匯入 YouBike 2.0 真實租借紀錄與同期間的真實逐時天氣。

用途
----
1. ``trips``：讀取臺北市政府公開的「YouBike 2.0 租借紀錄」每月 zip 檔，
   直接從 zip 串流讀取 CSV（不解壓到硬碟、不整份載入記憶體），
   只保留 ``station_status`` 中臺大周邊的站點，彙整成每站、每日、每小時的
   借車次數與還車次數，寫入資料表 ``trip_flow``。
   - 站名對應：``station_status.station_name`` 去掉 ``YouBike2.0_`` 前綴後，
     與 CSV 站名完全相同才算同一站。
   - 借車依 ``rent_time`` 計入 ``rent_station``；還車依 ``return_time`` 計入
     ``return_station``。月份由 zip 內 ``infodate`` 出現最多的年月決定，
     日期不在該月份內的事件略過。
   - 零值補齊：該月份中 ``rent_time`` 實際出現過的日期，每個對應到的站、
     每個小時都寫一列，沒有借還的小時存 0；資料中沒有出現的日期視為缺資料，
     不補列（落在這些日期的還車事件也不寫入）。
   - 重複匯入同一月份時，先刪除該 ``source_month`` 的舊資料再寫入。
   - 支援兩種 CSV 格式：第一列是標題列（2026 年 3 月以後），以及沒有標題列、
     第一列直接是資料（2025 年 9 月到 2026 年 2 月）；後者使用預設欄位順序
     rent_time,rent_station,return_time,return_station,rent,bike_type,infodate，
     並把第一列當成資料計入。
2. ``weather``：依 ``trip_flow`` 涵蓋的最早到最晚日期，呼叫 Open-Meteo
   Historical Weather API 取得逐時氣溫與降雨量，寫入資料表 ``weather_hourly``；
   ``is_rainy`` 定義為 ``precipitation_mm > 0.1``，同一小時重複執行時覆蓋。

資料來源
--------
- 臺北市政府資料開放平臺「YouBike 2.0 租借紀錄」（每月一個 zip，內含 UTF-8 CSV，
  欄位 rent_time,rent_station,return_time,return_station,rent,bike_type,infodate）。
- Open-Meteo Historical Weather API：https://archive-api.open-meteo.com/v1/archive
  （latitude=25.0174, longitude=121.5405, hourly=temperature_2m,precipitation,
  timezone=Asia/Taipei）。

用法
----
    python step4_trip_importer.py trips <zip 檔路徑> [<zip 檔路徑> ...]
    python step4_trip_importer.py weather
"""

from __future__ import annotations

import argparse
import calendar
import csv
import io
import itertools
import json
import re
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "ntu_youbike.db"
STATION_PREFIX = "YouBike2.0_"

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_LAT = 25.0174
WEATHER_LNG = 121.5405
USER_AGENT = "NTU-YouBike-trip-importer/1.0"
HTTP_TIMEOUT = 30
WEATHER_CHUNK_DAYS = 90
RAIN_THRESHOLD_MM = 0.1


# ---------------------------------------------------------------------------
# 資料表
# ---------------------------------------------------------------------------

def ensure_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trip_flow (
            station_id TEXT NOT NULL,
            obs_date TEXT NOT NULL,
            hour INTEGER NOT NULL,
            rent_count INTEGER NOT NULL,
            return_count INTEGER NOT NULL,
            source_month TEXT NOT NULL,
            PRIMARY KEY (station_id, obs_date, hour)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_trip_flow_month ON trip_flow(source_month)")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS weather_hourly (
            obs_date TEXT NOT NULL,
            hour INTEGER NOT NULL,
            temperature REAL,
            precipitation_mm REAL,
            is_rainy INTEGER,
            PRIMARY KEY (obs_date, hour)
        )
        """
    )
    conn.commit()


def load_station_map(conn: sqlite3.Connection) -> dict[str, str]:
    """回傳 {CSV 站名（去掉前綴）: station_id}。"""
    rows = conn.execute(
        """
        SELECT s.station_id, s.station_name
        FROM station_status AS s
        JOIN (
            SELECT station_id, MAX(scraped_at) AS latest
            FROM station_status GROUP BY station_id
        ) AS t ON s.station_id = t.station_id AND s.scraped_at = t.latest
        """
    ).fetchall()
    mapping: dict[str, str] = {}
    for station_id, station_name in rows:
        name = station_name
        if name.startswith(STATION_PREFIX):
            name = name[len(STATION_PREFIX):]
        if name in mapping and mapping[name] != station_id:
            print(f"警告：站名「{name}」對應到多個 station_id（{mapping[name]}、{station_id}），保留前者")
            continue
        mapping[name] = station_id
    return mapping


# ---------------------------------------------------------------------------
# 租借紀錄
# ---------------------------------------------------------------------------

REQUIRED_COLUMNS = ("rent_time", "rent_station", "return_time", "return_station", "infodate")
DEFAULT_COLUMNS = ("rent_time", "rent_station", "return_time", "return_station", "rent", "bike_type", "infodate")
_DATETIME_RE = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def looks_like_headerless_row(row: list[str]) -> bool:
    """判斷第一列是不是沒有標題列時的資料列（7 欄、第 1、3 欄是時間、第 7 欄是日期）。"""
    if len(row) != len(DEFAULT_COLUMNS):
        return False
    cells = [c.strip() for c in row]
    return bool(
        _DATETIME_RE.fullmatch(cells[0])
        and _DATETIME_RE.fullmatch(cells[2])
        and _DATE_RE.fullmatch(cells[6])
    )


_FALLBACK_FORMATS = ("%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M")


def parse_date_hour(value: str) -> tuple[str, int] | None:
    """把 'YYYY-MM-DD HH:MM:SS' 轉成 ('YYYY-MM-DD', HH)；無法解析時回傳 None。"""
    value = value.strip()
    if len(value) >= 13 and value[4] == "-" and value[7] == "-" and value[10] == " ":
        hour_text = value[11:13]
        if hour_text.isdigit():
            hour = int(hour_text)
            if 0 <= hour <= 23:
                return value[:10], hour
    for fmt in _FALLBACK_FORMATS:
        try:
            dt = datetime.strptime(value, fmt)
        except ValueError:
            continue
        return dt.strftime("%Y-%m-%d"), dt.hour
    return None


def open_csv_in_zip(zip_path: Path) -> tuple[zipfile.ZipFile, str]:
    zf = zipfile.ZipFile(zip_path)
    members = [info.filename for info in zf.infolist() if info.filename.lower().endswith(".csv")]
    if not members:
        zf.close()
        raise SystemExit(f"錯誤：{zip_path} 裡沒有 CSV 檔")
    if len(members) > 1:
        print(f"注意：{zip_path} 有 {len(members)} 個 CSV，只讀取 {members[0]}")
    return zf, members[0]


def import_trips(conn: sqlite3.Connection, zip_path: Path, station_map: dict[str, str]) -> None:
    started = time.perf_counter()
    print(f"=== 匯入 {zip_path} ===")
    if not zip_path.is_file():
        raise SystemExit(f"錯誤：找不到檔案 {zip_path}")

    rent_counter: Counter[tuple[str, str, int]] = Counter()
    return_counter: Counter[tuple[str, str, int]] = Counter()
    rent_dates: Counter[str] = Counter()
    infodate_months: Counter[str] = Counter()
    seen_names: set[str] = set()
    total_rows = 0
    bad_rows = 0

    zf, member = open_csv_in_zip(zip_path)
    try:
        with zf.open(member) as raw:
            text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
            reader = csv.reader(text)
            first_row = next(reader, None)
            if first_row is None:
                raise SystemExit("錯誤：CSV 是空的")
            header = [h.strip() for h in first_row]
            if all(col in header for col in REQUIRED_COLUMNS):
                print("CSV 格式：有標題列，依標題列對應欄位")
            elif looks_like_headerless_row(first_row):
                print("CSV 格式：無標題列，使用預設欄位順序（" + ",".join(DEFAULT_COLUMNS) + "），第一列當成資料計入")
                header = list(DEFAULT_COLUMNS)
                reader = itertools.chain([first_row], reader)
            else:
                raise SystemExit(f"錯誤：CSV 欄位不符：{header}")
            i_rent_time = header.index("rent_time")
            i_rent_station = header.index("rent_station")
            i_return_time = header.index("return_time")
            i_return_station = header.index("return_station")
            i_infodate = header.index("infodate")
            min_len = max(i_rent_time, i_rent_station, i_return_time, i_return_station, i_infodate) + 1

            for row in reader:
                total_rows += 1
                if len(row) < min_len:
                    bad_rows += 1
                    continue
                infodate = row[i_infodate].strip()
                if len(infodate) >= 7:
                    infodate_months[infodate[:7].replace("/", "-")] += 1

                rent = parse_date_hour(row[i_rent_time])
                if rent is None:
                    bad_rows += 1
                else:
                    rent_dates[rent[0]] += 1
                    station_id = station_map.get(row[i_rent_station].strip())
                    if station_id is not None:
                        rent_counter[(station_id, rent[0], rent[1])] += 1
                        seen_names.add(row[i_rent_station].strip())

                return_name = row[i_return_station].strip()
                station_id = station_map.get(return_name)
                if station_id is not None:
                    ret = parse_date_hour(row[i_return_time])
                    if ret is not None:
                        return_counter[(station_id, ret[0], ret[1])] += 1
                        seen_names.add(return_name)
    finally:
        zf.close()

    if not infodate_months:
        raise SystemExit("錯誤：資料裡沒有可辨識的 infodate，無法判斷月份")
    month = infodate_months.most_common(1)[0][0]
    year, mon = int(month[:4]), int(month[5:7])
    days_in_month = calendar.monthrange(year, mon)[1]
    all_month_dates = [date(year, mon, d).isoformat() for d in range(1, days_in_month + 1)]
    observed_dates = sorted(d for d in rent_dates if d.startswith(month + "-"))
    observed_set = set(observed_dates)
    missing_dates = [d for d in all_month_dates if d not in observed_set]

    # 只在月份內、且資料中出現過的日期才寫入。
    dropped_rent = sum(c for (s, d, h), c in rent_counter.items() if d not in observed_set)
    dropped_return = sum(c for (s, d, h), c in return_counter.items() if d not in observed_set)

    station_ids = sorted(set(station_map.values()))
    matched_ids = sorted({station_map[n] for n in seen_names})
    unmatched_names = sorted(n for n, sid in station_map.items() if n not in seen_names)

    rows = []
    for station_id in matched_ids:
        for obs_date in observed_dates:
            for hour in range(24):
                key = (station_id, obs_date, hour)
                rows.append((station_id, obs_date, hour, rent_counter.get(key, 0), return_counter.get(key, 0), month))

    with conn:
        deleted = conn.execute("DELETE FROM trip_flow WHERE source_month = ?", (month,)).rowcount
        conn.executemany(
            "INSERT INTO trip_flow (station_id, obs_date, hour, rent_count, return_count, source_month) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )

    total_rent = sum(r[3] for r in rows)
    total_return = sum(r[4] for r in rows)
    elapsed = time.perf_counter() - started

    print(f"月份（infodate 最多的年月）：{month}（{infodate_months[month]:,} 列；其他年月 {sum(infodate_months.values()) - infodate_months[month]:,} 列）")
    print(f"CSV 總列數（不含標題）：{total_rows:,}（無法解析的列：{bad_rows:,}）")
    print(f"臺大周邊站數：{len(station_ids)}；有對應到的站數：{len(matched_ids)}")
    if unmatched_names:
        print(f"沒有對應到的臺大周邊站名（{len(unmatched_names)}）：")
        for name in unmatched_names:
            print(f"  - {STATION_PREFIX}{name}")
    else:
        print("沒有對應到的臺大周邊站名：無")
    print(f"刪除舊資料列數：{deleted:,}；寫入列數：{len(rows):,}")
    print(f"寫入借車總次數：{total_rent:,}；還車總次數：{total_return:,}")
    print(f"略過的對應站事件（日期不在本月或該日缺資料）：借車 {dropped_rent:,}、還車 {dropped_return:,}")
    print(f"資料裡出現的日期數：{len(observed_dates)} / {days_in_month}")
    print(f"缺少的日期：{', '.join(missing_dates) if missing_dates else '無'}")
    print(f"耗時：{elapsed:.1f} 秒")
    print()


def cmd_trips(args: argparse.Namespace) -> None:
    conn = sqlite3.connect(DB_PATH)
    try:
        ensure_tables(conn)
        station_map = load_station_map(conn)
        if not station_map:
            raise SystemExit("錯誤：station_status 沒有任何站點")
        for path in args.zip_paths:
            import_trips(conn, Path(path), station_map)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# 天氣
# ---------------------------------------------------------------------------

def fetch_weather_chunk(start: date, end: date) -> dict:
    params = {
        "latitude": WEATHER_LAT,
        "longitude": WEATHER_LNG,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": "temperature_2m,precipitation",
        "timezone": "Asia/Taipei",
    }
    url = f"{ARCHIVE_URL}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT) as response:
            status = response.status
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:300].decode("utf-8", "replace")
        raise SystemExit(f"錯誤：Open-Meteo 回應 HTTP {exc.code}：{detail}") from exc
    except urllib.error.URLError as exc:
        raise SystemExit(f"錯誤：無法連線 Open-Meteo：{exc.reason}") from exc
    if status != 200:
        raise SystemExit(f"錯誤：Open-Meteo 回應 HTTP {status}")
    payload = json.loads(body.decode("utf-8"))
    if payload.get("error"):
        raise SystemExit(f"錯誤：Open-Meteo 回傳錯誤：{payload.get('reason')}")
    return payload


def cmd_weather(args: argparse.Namespace) -> None:
    conn = sqlite3.connect(DB_PATH)
    try:
        ensure_tables(conn)
        first, last = conn.execute("SELECT MIN(obs_date), MAX(obs_date) FROM trip_flow").fetchone()
        if first is None:
            raise SystemExit("錯誤：trip_flow 沒有資料，請先執行 trips")
        start_all = date.fromisoformat(first)
        end_all = date.fromisoformat(last)
        print(f"=== 抓取天氣 {start_all} ～ {end_all} ===")

        rows = []
        chunk_start = start_all
        while chunk_start <= end_all:
            chunk_end = min(chunk_start + timedelta(days=WEATHER_CHUNK_DAYS - 1), end_all)
            payload = fetch_weather_chunk(chunk_start, chunk_end)
            hourly = payload.get("hourly") or {}
            times = hourly.get("time") or []
            temps = hourly.get("temperature_2m") or []
            precs = hourly.get("precipitation") or []
            print(f"  {chunk_start} ～ {chunk_end}：{len(times)} 小時")
            for i, stamp in enumerate(times):
                obs_date, hour_text = stamp[:10], stamp[11:13]
                temp = temps[i] if i < len(temps) else None
                prec = precs[i] if i < len(precs) else None
                is_rainy = None if prec is None else int(prec > RAIN_THRESHOLD_MM)
                rows.append((obs_date, int(hour_text), temp, prec, is_rainy))
            chunk_start = chunk_end + timedelta(days=1)

        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO weather_hourly (obs_date, hour, temperature, precipitation_mm, is_rainy) "
                "VALUES (?, ?, ?, ?, ?)",
                rows,
            )
    finally:
        conn.close()

    temps_valid = [r[2] for r in rows if r[2] is not None]
    rainy = sum(1 for r in rows if r[4] == 1)
    missing_precip = sum(1 for r in rows if r[3] is None)
    print(f"抓到的小時數：{len(rows)}")
    print(f"下雨的小時數（降雨量 > {RAIN_THRESHOLD_MM} mm）：{rainy}")
    if missing_precip:
        print(f"降雨量缺值的小時數：{missing_precip}")
    if temps_valid:
        print(f"最高溫：{max(temps_valid):.1f} °C；最低溫：{min(temps_valid):.1f} °C")
    else:
        print("沒有氣溫資料")


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="匯入 YouBike 2.0 租借紀錄與 Open-Meteo 逐時天氣")
    sub = parser.add_subparsers(dest="command", required=True)
    p_trips = sub.add_parser("trips", help="從每月 zip 串流匯入租借紀錄到 trip_flow")
    p_trips.add_argument("zip_paths", nargs="+", help="租借紀錄 zip 檔路徑")
    p_trips.set_defaults(func=cmd_trips)
    p_weather = sub.add_parser("weather", help="依 trip_flow 日期範圍抓取逐時天氣到 weather_hourly")
    p_weather.set_defaults(func=cmd_weather)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
