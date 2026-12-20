"""區塊五「資料期間」選項：平均與樣本數跟獨立 SQL 一致。預報、即時資料一律不連網。"""

from __future__ import annotations

import datetime as dt
import urllib.error
import urllib.request

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app
from conftest import APP_PATH, DEFAULT_STATION_NAME

# 獨立寫一份臺大行事曆的上課期間（不使用 academic_calendar），涵蓋 trip_flow 的日期範圍。
SCHOOL_RANGES = [
    (dt.date(2025, 9, 1), dt.date(2025, 12, 21)),
    (dt.date(2026, 2, 23), dt.date(2026, 6, 14)),
    (dt.date(2026, 9, 7), dt.date(2026, 12, 27)),
]
BREAK_RANGES = [
    (dt.date(2025, 12, 22), dt.date(2026, 2, 22)),
    (dt.date(2026, 6, 15), dt.date(2026, 9, 6)),
]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise urllib.error.URLError("測試中禁止連網")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def in_ranges(day: dt.date, ranges) -> bool:
    return any(start <= day <= end for start, end in ranges)


def independent_avg(ro_db, station_id, weekday, hour, ranges, is_rainy=0):
    """晴天（或雨天）同小時的列全部取出，在 Python 依星期與日期範圍篩選後平均；ranges=None 代表全部。"""
    rows = ro_db.execute(
        """
        SELECT t.obs_date, t.rent_count, t.return_count
        FROM trip_flow AS t, weather_hourly AS w
        WHERE w.obs_date = t.obs_date AND w.hour = t.hour
          AND t.station_id = ? AND t.hour = ? AND w.is_rainy = ?
        """,
        (station_id, hour, is_rainy),
    ).fetchall()
    picked = [
        (rent, ret)
        for day, rent, ret in rows
        if dt.date.fromisoformat(day).weekday() == weekday
        and (ranges is None or in_ranges(dt.date.fromisoformat(day), ranges))
    ]
    assert picked, "獨立計算沒有樣本"
    n = len(picked)
    return sum(r for r, _ in picked) / n, sum(t for _, t in picked) / n, n


def station_id_of(ro_db, name):
    return ro_db.execute(
        "SELECT DISTINCT station_id FROM station_status WHERE station_name = ?", (name,)
    ).fetchone()[0]


PERIOD_RANGES = {"上課期間": SCHOOL_RANGES, "寒暑假": BREAK_RANGES, "全部": None}


@pytest.mark.parametrize("period", list(PERIOD_RANGES))
@pytest.mark.parametrize(("weekday", "hour", "is_rainy"), [(0, 8, 0), (2, 18, 0), (5, 13, 0), (3, 8, 1)])
def test_summary_matches_independent_sql(ro_db, period, weekday, hour, is_rainy):
    station_id = station_id_of(ro_db, DEFAULT_STATION_NAME)
    rent, ret, n = independent_avg(ro_db, station_id, weekday, hour, PERIOD_RANGES[period], is_rainy)
    summary = app.load_trip_flow_summary(station_id, period)
    row = summary[(summary["weekday"] == weekday) & (summary["hour"] == hour) & (summary["is_rainy"] == is_rainy)]
    assert len(row) == 1
    assert row["avg_rent"].iloc[0] == pytest.approx(rent, rel=1e-12)
    assert row["avg_return"].iloc[0] == pytest.approx(ret, rel=1e-12)
    assert int(row["sample_hours"].iloc[0]) == n


def test_school_and_break_samples_add_up_to_all(ro_db):
    station_id = station_id_of(ro_db, DEFAULT_STATION_NAME)
    parts = [app.load_trip_flow_summary(station_id, p)["sample_hours"].sum() for p in ("上課期間", "寒暑假")]
    assert sum(parts) == app.load_trip_flow_summary(station_id, "全部")["sample_hours"].sum()


def test_block_five_default_is_school_period_and_matches_sql(ro_db):
    station_id = station_id_of(ro_db, DEFAULT_STATION_NAME)
    at = AppTest.from_file(str(APP_PATH), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    radio = at.radio(key="trip_period")
    assert radio.value == "上課期間"
    for period in ("上課期間", "寒暑假", "全部"):
        if radio.value != period:
            radio.set_value(period).run()
            radio = at.radio(key="trip_period")
        assert not at.exception, [e.value for e in at.exception]
        assert not at.error, [e.value for e in at.error]
        rent, _, n = independent_avg(ro_db, station_id, 0, 8, PERIOD_RANGES[period])  # 預設：星期一 08:00
        shown = next(m.value for m in at.metric if m.label == "☀️ 晴天平均借車")
        assert shown == f"{rent:.2f} 次", period
        assert any(f"樣本 {n} 小時" in c.value for c in at.caption), period
        assert any(f"資料期間：{period}" in c.value for c in at.caption), period
