"""restock_need.py：用假的借還資料驗證淨流出、累積曲線最低／最高點、平日週末分開與期間篩選（不連網、不碰專案資料庫）。"""

from __future__ import annotations

import datetime as dt
import sqlite3

import pandas as pd
import pytest

import academic_calendar as cal
import restock_need as rn

# 假資料用的日期：星期與期間在測試裡自己寫死，再跟 datetime 核對一次。
MON_SCHOOL = "2025-12-15"   # 星期一，上課期間
SAT_SCHOOL = "2025-12-20"   # 星期六，上課期間
MON_WINTER = "2025-12-22"   # 星期一，寒假
SAT_SUMMER = "2026-07-04"   # 星期六，暑假
WED_SCHOOL = "2026-03-04"   # 星期三，上課期間


def test_fake_dates_are_what_the_tests_assume():
    assert [dt.date.fromisoformat(d).weekday() for d in (MON_SCHOOL, SAT_SCHOOL, MON_WINTER, SAT_SUMMER, WED_SCHOOL)] == [0, 5, 0, 5, 2]


def test_day_type_splits_weekend_from_weekday():
    assert rn.day_type(MON_SCHOOL) == rn.WEEKDAY
    assert rn.day_type(WED_SCHOOL) == rn.WEEKDAY
    assert rn.day_type(SAT_SCHOOL) == rn.WEEKEND
    assert rn.day_type(dt.date(2026, 12, 20)) == rn.WEEKEND  # 星期日
    assert rn.day_type("2026-12-18") == rn.WEEKDAY  # 星期五


def daily_frame(rows):
    return pd.DataFrame(rows, columns=["station_id", "obs_date", "rent", "ret"])


def hourly_frame(rows):
    return pd.DataFrame(rows, columns=["station_id", "obs_date", "hour", "rent", "ret"])


def test_select_days_by_day_type_and_period():
    frame = daily_frame(
        [("A", d, 1, 0) for d in (MON_SCHOOL, SAT_SCHOOL, MON_WINTER, SAT_SUMMER, WED_SCHOOL)]
    )
    pick = lambda which, names: sorted(rn.select_days(frame, which, names)["obs_date"])  # noqa: E731
    assert pick(rn.WEEKDAY, (cal.SCHOOL,)) == [MON_SCHOOL, WED_SCHOOL]
    assert pick(rn.WEEKEND, (cal.SCHOOL,)) == [SAT_SCHOOL]
    assert pick(rn.WEEKDAY, (cal.WINTER, cal.SUMMER)) == [MON_WINTER]
    assert pick(rn.WEEKEND, (cal.WINTER, cal.SUMMER)) == [SAT_SUMMER]
    assert pick(rn.WEEKDAY, None) == [MON_SCHOOL, MON_WINTER, WED_SCHOOL]
    assert pick(rn.WEEKEND, None) == [SAT_SCHOOL, SAT_SUMMER]
    assert rn.select_days(frame.iloc[0:0], rn.WEEKDAY, None).empty
    with pytest.raises(ValueError):
        rn.select_days(frame, "星期一", None)


def test_daily_need_mean_median_ratio_and_weekend_not_mixed_in():
    frame = daily_frame(
        [
            # A 站：平日三天淨流出 10、20、60（平均 30、中位數 20）；週末一天 -100，不可混進平日。
            ("A", MON_SCHOOL, 50, 40),
            ("A", WED_SCHOOL, 25, 5),
            ("A", "2026-03-05", 70, 10),
            ("A", SAT_SCHOOL, 0, 100),
            # B 站：平日一天還比借多 8 台；沒有總車位。
            ("B", MON_SCHOOL, 2, 10),
        ]
    )
    weekday = rn.daily_need(rn.select_days(frame, rn.WEEKDAY, (cal.SCHOOL,)), {"A": 40})
    a = weekday.loc["A"]
    assert a["days"] == 3
    assert a["mean_net"] == pytest.approx(30.0)
    assert a["median_net"] == pytest.approx(20.0)
    assert a["capacity"] == 40
    assert a["ratio"] == pytest.approx(0.75)
    assert bool(a["few_days"]) is True  # 3 < MIN_DAYS
    b = weekday.loc["B"]
    assert b["mean_net"] == pytest.approx(-8.0)
    assert pd.isna(b["ratio"])  # 沒有總車位：不算比例

    weekend = rn.daily_need(rn.select_days(frame, rn.WEEKEND, (cal.SCHOOL,)), {"A": 40})
    assert list(weekend.index) == ["A"]
    assert weekend.loc["A", "mean_net"] == pytest.approx(-100.0)
    assert weekend.loc["A", "ratio"] == pytest.approx(-2.5)

    mixed = rn.daily_need(frame[frame["station_id"] == "A"], {"A": 40})
    assert mixed.loc["A", "mean_net"] == pytest.approx((10 + 20 + 60 - 100) / 4)  # 不分平日週末時才會被拉低


def test_daily_need_few_days_threshold():
    days = pd.bdate_range("2025-10-01", periods=rn.MIN_DAYS).strftime("%Y-%m-%d")
    frame = daily_frame([("A", d, 3, 1) for d in days])
    assert bool(rn.daily_need(frame, {"A": 10}).loc["A", "few_days"]) is False
    assert bool(rn.daily_need(frame.iloc[1:], {"A": 10}).loc["A", "few_days"]) is True
    assert rn.daily_need(frame.iloc[0:0]).empty


def test_cumulative_curve_low_and_high_points():
    # 兩天：沒有紀錄的小時算 0。
    # 第一天：08 點借 10（累積到 09:00 = -10），18 點還 16（到 19:00 = +6）
    # 第二天：08 點借 6、還 0，09 點借 4（到 10:00 = -10），17 點還 20（到 18:00 = +10）
    hourly = hourly_frame(
        [
            ("A", MON_SCHOOL, 8, 10, 0),
            ("A", MON_SCHOOL, 18, 0, 16),
            ("A", WED_SCHOOL, 8, 6, 0),
            ("A", WED_SCHOOL, 9, 4, 0),
            ("A", WED_SCHOOL, 17, 0, 20),
        ]
    )
    curve = rn.cumulative_curve(hourly)
    assert list(curve.index) == list(range(25))
    expected = [0.0] * 9 + [-8.0] + [-10.0] * 8 + [0.0] + [8.0] * 6
    # 09:00 = (-10 + -6) / 2 = -8；10:00～17:00 = -10；18:00 = (-10 + 10) / 2 = 0；19:00 起 = (6 + 10) / 2 = 8
    assert curve.tolist() == pytest.approx(expected)
    assert rn.curve_extremes(curve) == (10, 19)  # 同樣的值取最早的
    assert rn.time_label(10) == "10:00" and rn.time_label(24) == "24:00"

    summary = rn.station_need(hourly, 20)
    assert summary["days"] == 2
    assert summary["mean_net"] == pytest.approx(((10 - 16) + (10 - 20)) / 2)  # 每天借 − 還
    assert summary["median_net"] == pytest.approx(-8.0)
    assert summary["ratio"] == pytest.approx(-8.0 / 20)
    assert (summary["low_point"], summary["high_point"]) == (10, 19)
    assert summary["swing"] == pytest.approx(18.0)
    assert summary["few_days"] is True
    # 曲線最後一點 = 每天平均「還 − 借」= −（平均淨流出）
    assert summary["curve"].iloc[-1] == pytest.approx(-summary["mean_net"])
    assert rn.station_need(hourly.iloc[0:0]) is None
    assert rn.station_need(hourly)["ratio"] is None  # 沒給總車位


def test_need_ranking_order_and_excludes_missing_capacity():
    need = pd.DataFrame(
        {
            "days": [20, 20, 20, 20, 20],
            "mean_net": [5.0, 20.0, -30.0, -2.0, 50.0],
            "median_net": [5.0, 20.0, -30.0, -2.0, 50.0],
            "capacity": [10.0, 20.0, 30.0, 40.0, float("nan")],
            "few_days": [False] * 5,
        },
        index=pd.Index(["A", "B", "C", "D", "E"], name="station_id"),
    )
    need["ratio"] = need["mean_net"] / need["capacity"]
    restock, remove = rn.need_ranking(need, top_n=10)
    assert list(restock.index) == ["B", "A"]  # 1.0、0.5；E 沒有總車位不排
    assert list(remove.index) == ["C", "D"]   # -1.0、-0.05
    restock1, remove1 = rn.need_ranking(need, top_n=1)
    assert list(restock1.index) == ["B"] and list(remove1.index) == ["C"]


def test_load_functions_on_fake_database(scratch_dir):
    path = scratch_dir / "fake.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE trip_flow (station_id TEXT, obs_date TEXT, hour INTEGER, rent_count INTEGER,"
            " return_count INTEGER, source_month TEXT, PRIMARY KEY (station_id, obs_date, hour))"
        )
        conn.executemany(
            "INSERT INTO trip_flow VALUES (?, ?, ?, ?, ?, '2025-12')",
            [("A", MON_SCHOOL, 7, 3, 1), ("A", MON_SCHOOL, 8, 5, 0), ("A", SAT_SCHOOL, 9, 0, 4), ("B", MON_SCHOOL, 7, 1, 1)],
        )
    conn.close()
    with rn.connect_readonly(path) as conn:
        daily = rn.load_daily_flow(conn).sort_values(["station_id", "obs_date"]).reset_index(drop=True)
        hourly = rn.load_hourly_flow(conn, "A")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM trip_flow")  # 唯讀
    conn.close()
    assert daily.values.tolist() == [["A", MON_SCHOOL, 8, 1], ["A", SAT_SCHOOL, 0, 4], ["B", MON_SCHOOL, 1, 1]]
    assert hourly[["obs_date", "hour", "rent", "ret"]].values.tolist() == [
        [MON_SCHOOL, 7, 3, 1], [MON_SCHOOL, 8, 5, 0], [SAT_SCHOOL, 9, 0, 4]
    ]
    assert rn.station_need(rn.select_days(hourly, rn.WEEKDAY, None), 10)["mean_net"] == pytest.approx(7.0)
