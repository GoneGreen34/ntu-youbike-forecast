"""step4_trip_importer：trips 子指令（暫存 zip + 暫存資料庫）與 weather 子指令中不需要網路的部分。"""

from __future__ import annotations

import json
import sqlite3
import urllib.error
import zipfile
from contextlib import closing
from datetime import date, timedelta
from unittest import mock

import pytest

import step4_trip_importer as step4

HEADER = "rent_time,rent_station,return_time,return_station,rent,bike_type,infodate"
# 第一列是 S1（甲站）在 2026-03-02 07 點唯一的一筆借車，用來確認無標題 CSV 的第一列有計入。
DATA_ROWS = [
    "2026-03-02 07:15:00,甲站,2026-03-02 07:40:00,乙站,00:25:00,2.0,2026-03-02",
    "2026-03-02 08:05:00,乙站,2026-03-02 08:30:00,甲站,00:25:00,2.0,2026-03-02",
    "2026-03-03 17:00:00,丙站,2026-03-03 17:20:00,甲站,00:20:00,2.0,2026-03-03",
    "2026-03-03 17:10:00,甲站,2026-03-03 18:05:00,丙站,00:55:00,2.0,2026-03-03",
    "2026-03-31 23:50:00,乙站,2026-04-01 00:10:00,甲站,00:20:00,2.0,2026-03-31",
]
OBSERVED_DATES = ["2026-03-02", "2026-03-03", "2026-03-31"]


def make_zip(path, lines, bom=False):
    text = "\n".join(lines) + "\n"
    data = text.encode("utf-8-sig" if bom else "utf-8")
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("202603.csv", data)
    return path


def make_db(path):
    """暫存資料庫：只放 load_station_map 需要的 station_status 欄位。丙站不在臺大周邊。"""
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("CREATE TABLE station_status (station_id TEXT, station_name TEXT, scraped_at TEXT)")
        conn.executemany(
            "INSERT INTO station_status VALUES (?, ?, ?)",
            [
                ("S1", "YouBike2.0_甲站", "2026-03-01 00:00:00"),
                ("S2", "YouBike2.0_乙站", "2026-03-01 00:00:00"),
            ],
        )
        conn.commit()
    return path


def read_trip_flow(db_path):
    with closing(sqlite3.connect(db_path)) as conn:
        return conn.execute(
            "SELECT station_id, obs_date, hour, rent_count, return_count, source_month "
            "FROM trip_flow ORDER BY station_id, obs_date, hour"
        ).fetchall()


def run_trips(monkeypatch, db_path, zip_path):
    monkeypatch.setattr(step4, "DB_PATH", db_path)
    step4.main(["trips", str(zip_path)])


@pytest.fixture
def zips(scratch_dir):
    return {
        "header": make_zip(scratch_dir / "header.zip", [HEADER, *DATA_ROWS], bom=True),
        "headerless": make_zip(scratch_dir / "headerless.zip", DATA_ROWS),
        "garbage": make_zip(scratch_dir / "garbage.zip", ["亂碼@@,###,???", *DATA_ROWS]),
    }


def test_header_and_headerless_give_same_result(monkeypatch, scratch_dir, zips):
    db_a = make_db(scratch_dir / "a.db")
    db_b = make_db(scratch_dir / "b.db")
    run_trips(monkeypatch, db_a, zips["header"])
    run_trips(monkeypatch, db_b, zips["headerless"])
    rows_a, rows_b = read_trip_flow(db_a), read_trip_flow(db_b)
    assert rows_a == rows_b
    # 2 個對應到的站 × 3 個出現過的日期 × 24 小時，沒有借還的小時補 0。
    assert len(rows_a) == 2 * len(OBSERVED_DATES) * 24
    assert sorted({row[1] for row in rows_a}) == OBSERVED_DATES
    assert {row[5] for row in rows_a} == {"2026-03"}
    counts = {(s, d, h): (rent, ret) for s, d, h, rent, ret, _ in rows_a if rent or ret}
    assert counts == {
        ("S1", "2026-03-02", 7): (1, 0),
        ("S2", "2026-03-02", 7): (0, 1),
        ("S2", "2026-03-02", 8): (1, 0),
        ("S1", "2026-03-02", 8): (0, 1),
        ("S1", "2026-03-03", 17): (1, 1),
        ("S2", "2026-03-31", 23): (1, 0),
        # 最後一列還車在 2026-04-01，不在該月份，不寫入。
    }


def test_headerless_first_row_is_counted(monkeypatch, scratch_dir, zips, capsys):
    db_path = make_db(scratch_dir / "headerless.db")
    run_trips(monkeypatch, db_path, zips["headerless"])
    out = capsys.readouterr().out
    assert "無標題列" in out
    assert f"CSV 總列數（不含標題）：{len(DATA_ROWS)}" in out
    with closing(sqlite3.connect(db_path)) as conn:
        first = conn.execute(
            "SELECT rent_count, return_count FROM trip_flow WHERE station_id = 'S1' AND obs_date = '2026-03-02' AND hour = 7"
        ).fetchone()
        s2_return = conn.execute(
            "SELECT return_count FROM trip_flow WHERE station_id = 'S2' AND obs_date = '2026-03-02' AND hour = 7"
        ).fetchone()
    assert first == (1, 0)
    assert s2_return == (1,)


def test_garbage_first_row_stops_with_error(monkeypatch, scratch_dir, zips):
    db_path = make_db(scratch_dir / "garbage.db")
    with pytest.raises(SystemExit) as excinfo:
        run_trips(monkeypatch, db_path, zips["garbage"])
    assert "CSV 欄位不符" in str(excinfo.value.code)
    assert read_trip_flow(db_path) == []


def test_reimport_same_month_keeps_row_count(monkeypatch, scratch_dir, zips):
    db_path = make_db(scratch_dir / "repeat.db")
    run_trips(monkeypatch, db_path, zips["header"])
    first = read_trip_flow(db_path)
    run_trips(monkeypatch, db_path, zips["header"])
    run_trips(monkeypatch, db_path, zips["headerless"])
    assert read_trip_flow(db_path) == first
    assert len(first) == 2 * len(OBSERVED_DATES) * 24


def test_parse_date_hour_and_headerless_detection():
    assert step4.parse_date_hour("2026-03-02 07:15:00") == ("2026-03-02", 7)
    assert step4.parse_date_hour("2026/03/02 07:15") == ("2026-03-02", 7)
    assert step4.parse_date_hour("亂碼") is None
    assert step4.looks_like_headerless_row(DATA_ROWS[0].split(","))
    assert not step4.looks_like_headerless_row(HEADER.split(","))


# ---------------------------------------------------------------- weather（不連網）

@pytest.fixture
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("測試不可以連網")

    monkeypatch.setattr(step4.urllib.request, "urlopen", blocked)


def make_weather_db(path, dates):
    with closing(sqlite3.connect(path)) as conn:
        step4.ensure_tables(conn)
        conn.executemany(
            "INSERT INTO trip_flow VALUES ('S1', ?, 0, 0, 0, ?)", [(d, d[:7]) for d in dates]
        )
        conn.commit()
    return path


def test_weather_without_trip_flow_stops_before_fetch(monkeypatch, scratch_dir, no_network):
    db_path = scratch_dir / "empty.db"
    with closing(sqlite3.connect(db_path)) as conn:
        step4.ensure_tables(conn)
    monkeypatch.setattr(step4, "DB_PATH", db_path)
    fetch = mock.Mock(side_effect=AssertionError("不應該抓天氣"))
    monkeypatch.setattr(step4, "fetch_weather_chunk", fetch)
    with pytest.raises(SystemExit) as excinfo:
        step4.main(["weather"])
    assert "trip_flow 沒有資料" in str(excinfo.value.code)
    fetch.assert_not_called()


def fake_payload(start, end):
    """每天 24 小時；0 點雨量 0.1（不算雨）、1 點 0.2（算雨）、2 點缺值，其餘 0。"""
    times, temps, precs = [], [], []
    day = start
    while day <= end:
        for hour in range(24):
            times.append(f"{day.isoformat()}T{hour:02d}:00")
            temps.append(20.0 + hour / 10)
            precs.append({0: 0.1, 1: 0.2, 2: None}.get(hour, 0.0))
        day += timedelta(days=1)
    return {"hourly": {"time": times, "temperature_2m": temps, "precipitation": precs}}


def test_weather_chunks_and_writes_rows_with_mocked_fetch(monkeypatch, scratch_dir, no_network):
    first, last = date(2025, 1, 1), date(2025, 4, 15)
    db_path = make_weather_db(scratch_dir / "weather.db", [first.isoformat(), last.isoformat()])
    monkeypatch.setattr(step4, "DB_PATH", db_path)
    fetch = mock.Mock(side_effect=fake_payload)
    monkeypatch.setattr(step4, "fetch_weather_chunk", fetch)

    step4.main(["weather"])
    step4.main(["weather"])  # 重複執行覆蓋同一小時，不會多出列

    days = (last - first).days + 1
    calls = [c.args for c in fetch.call_args_list]
    assert calls[:2] == [(date(2025, 1, 1), date(2025, 3, 31)), (date(2025, 4, 1), date(2025, 4, 15))]
    assert len(calls) == 4
    with closing(sqlite3.connect(db_path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM weather_hourly").fetchone()[0] == days * 24
        rows = dict(
            ((hour), (prec, rainy))
            for hour, prec, rainy in conn.execute(
                "SELECT hour, precipitation_mm, is_rainy FROM weather_hourly WHERE obs_date = '2025-02-10' AND hour < 4"
            )
        )
    assert rows == {0: (0.1, 0), 1: (0.2, 1), 2: (None, None), 3: (0.0, 0)}


class FakeResponse:
    def __init__(self, payload, status=200):
        self.status = status
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_weather_chunk_query_and_error_handling(monkeypatch):
    seen = []

    def fake_urlopen(request, timeout):
        seen.append(request)
        return FakeResponse({"error": True, "reason": "測試錯誤"})

    monkeypatch.setattr(step4.urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(SystemExit) as excinfo:
        step4.fetch_weather_chunk(date(2025, 1, 1), date(2025, 1, 2))
    assert "測試錯誤" in str(excinfo.value.code)
    url = seen[0].full_url
    assert url.startswith(step4.ARCHIVE_URL + "?")
    for part in ("latitude=25.0174", "longitude=121.5405", "start_date=2025-01-01", "end_date=2025-01-02",
                 "timezone=Asia%2FTaipei"):
        assert part in url

    def unreachable(request, timeout):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(step4.urllib.request, "urlopen", unreachable)
    with pytest.raises(SystemExit) as excinfo:
        step4.fetch_weather_chunk(date(2025, 1, 1), date(2025, 1, 2))
    assert "無法連線 Open-Meteo" in str(excinfo.value.code)
