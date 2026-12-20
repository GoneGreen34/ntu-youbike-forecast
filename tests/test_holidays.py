"""國定假日／補班日判斷（academic_calendar）、平日放假的預測方式、異常日排除規則。不連網。"""

import csv
import datetime as dt
import json
import math

import numpy as np
import pytest

import academic_calendar as cal
import step5_prediction_model as model

STATION_ID = "500101022"  # YouBike2.0_捷運公館站(2號出口)


# ---------------------------------------------------------------- 假日判斷
@pytest.mark.parametrize(
    ("day", "kind", "off", "name"),
    [
        # 國慶
        ("2025-10-10", cal.WEEKDAY_HOLIDAY, True, "國慶日"),   # 星期五
        ("2026-10-10", cal.WEEKEND, True, "國慶日"),           # 星期六，本來就放假
        ("2026-10-09", cal.WEEKDAY_HOLIDAY, True, "補假"),      # 國慶落在週六的補假（星期五）
        # 春節
        ("2026-02-16", cal.WEEKDAY_HOLIDAY, True, "農曆除夕"),
        ("2026-02-17", cal.WEEKDAY_HOLIDAY, True, "春節"),
        ("2027-02-08", cal.WEEKDAY_HOLIDAY, True, "春節"),
        ("2027-02-06", cal.WEEKEND, True, "春節"),
        # 補班日（週六上班）
        ("2025-02-08", cal.MAKEUP_WORKDAY, False, "補行上班"),
        # 一般週末、一般平日
        ("2026-10-17", cal.WEEKEND, True, ""),
        ("2026-10-18", cal.WEEKEND, True, ""),
        ("2026-10-19", cal.WORKDAY, False, ""),
        ("2026-10-23", cal.WORKDAY, False, ""),
    ],
)
def test_day_kind(day, kind, off, name):
    assert cal.day_kind(day) == kind
    assert cal.is_holiday(day) is off
    assert cal.holiday_name(day) == name
    assert cal.is_weekday_holiday(day) == (kind == cal.WEEKDAY_HOLIDAY)
    assert cal.is_makeup_workday(day) == (kind == cal.MAKEUP_WORKDAY)


@pytest.mark.parametrize("day", ["2024-12-31", "2028-01-01"])
def test_outside_holiday_table_is_unknown(day):
    assert cal.day_kind(day) == cal.UNKNOWN
    assert cal.is_holiday(day) is None
    assert cal.holiday_name(day) is None
    assert model.holiday_code(day) == model.HOL_NONE


def test_day_kind_accepts_date_like_values():
    for value in (dt.date(2026, 10, 9), dt.datetime(2026, 10, 9, 8), "2026-10-09"):
        assert cal.day_kind(value) == cal.WEEKDAY_HOLIDAY


def test_holiday_csv_covers_2025_to_2027_every_day():
    with open(cal.HOLIDAY_CSV, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == ["date", "is_holiday", "name"]
    days = [dt.date.fromisoformat(r["date"]) for r in rows]
    assert days[0] == dt.date(2025, 1, 1) and days[-1] == dt.date(2027, 12, 31)
    assert all(b - a == dt.timedelta(days=1) for a, b in zip(days, days[1:]))
    assert {r["is_holiday"] for r in rows} == {"0", "1"}
    assert cal.holiday_range() == (dt.date(2025, 1, 1), dt.date(2027, 12, 31))
    assert "data.gov.tw" in cal.HOLIDAY_SOURCE


def test_holiday_code_and_effective_dow():
    assert model.holiday_code("2026-10-09") == model.HOL_WEEKDAY_HOLIDAY
    assert model.holiday_code("2025-02-08") == model.HOL_MAKEUP
    assert model.holiday_code("2026-10-17") == model.HOL_NONE
    assert model.holiday_code("2026-10-19") == model.HOL_NONE
    dow = [4, 5, 5, 0]
    hol = [model.HOL_WEEKDAY_HOLIDAY, model.HOL_MAKEUP, model.HOL_NONE, model.HOL_NONE]
    assert list(model.effective_dow(dow, hol, None)) == dow           # 不處理假日
    assert list(model.effective_dow(dow, hol, 6)) == [6, model.MAKEUP_DOW, 5, 0]
    assert list(model.effective_dow(dow, hol, 5)) == [5, model.MAKEUP_DOW, 5, 0]
    assert model.MAKEUP_DOW < 5   # 補班日當成平日


def test_holiday_feature_only_on_weekday_holidays():
    names = model.feature_names(False, True, True)
    cols = [i for i, n in enumerate(names) if n.startswith("平日放假×")]
    assert len(cols) == 5
    X = model.build_features([6, 6, 4], [8, 8, 8], [10] * 3, [0.0] * 3, [25.0] * 3, False,
                             [0] * 3, True, [model.HOL_WEEKDAY_HOLIDAY, model.HOL_NONE, model.HOL_NONE], True)
    assert X[0, cols].sum() == 1 and X[0, cols[1]] == 1   # 早上 6-9
    assert X[1, cols].sum() == 0 and X[2, cols].sum() == 0


# ---------------------------------------------------------------- 平日放假用週末型預測
def test_weekday_holiday_uses_weekend_type_prediction():
    m = model.load_model()
    hd = (m.get("holiday") or {}).get("holiday_dow")
    if hd is None:
        pytest.skip("存檔的模型沒有把平日放假當成週末型（驗證集沒有選它）")
    # 2026-10-09（五）補假 vs. 同一週的 2026-10-10（六）／10-11（日）：同期間、同月份
    same_type_day = {5: "2026-10-10", 6: "2026-10-11"}[hd]
    names = m["feature_names"]
    for hour in (3, 8, 13, 17, 21):
        hol_rent, hol_ret = model.predict(STATION_ID, "2026-10-09", hour, 0.0, 25.0)
        ref_rent, ref_ret = model.predict(STATION_ID, same_type_day, hour, 0.0, 25.0)
        band = model.BAND_NAMES[int(model._band(hour))]
        for t, h, r in (("rent", hol_rent, ref_rent), ("return", hol_ret, ref_ret)):
            factor = 1.0
            if m["holiday"]["use_holiday_feature"]:
                factor = math.exp(m["coefficients"][t]["coef"][names.index(f"平日放假×{band}")])
            assert h == pytest.approx(r * factor, rel=1e-9), (hour, t)
    # 一般星期五（2026-10-16）的早上 8 點跟補假不一樣
    assert model.predict(STATION_ID, "2026-10-16", 8, 0.0, 25.0) != model.predict(
        STATION_ID, "2026-10-09", 8, 0.0, 25.0)


def test_predict_on_saturday_and_sunday_unchanged_by_holiday_table():
    # 一般週末不是平日放假：holiday_code 是 0，模型用日曆上的星期幾
    for day in ("2026-10-17", "2026-10-18"):
        assert model.holiday_code(day) == model.HOL_NONE
        assert model.effective_dow([dt.date.fromisoformat(day).weekday()], [0], 6)[0] == \
            dt.date.fromisoformat(day).weekday()


# ---------------------------------------------------------------- 異常日排除規則
def _school_workdays(n, start="2026-10-12"):
    out, day = [], dt.date.fromisoformat(start)
    while len(out) < n:
        if cal.day_kind(day) == cal.WORKDAY:
            out.append(day.isoformat())
        day += dt.timedelta(days=1)
    return out


def test_anomaly_rule_flags_day_far_below_same_type_median():
    days = _school_workdays(9)
    totals = {d: 35000.0 for d in days}
    totals["2026-10-23"] = 89.0                     # 平日，全區只有 89 次
    totals["2026-10-09"] = 18000.0                  # 平日放假：跟放假日比，不是異常
    totals["2026-10-17"] = 20000.0                  # 週末
    flagged = model.find_anomaly_days(totals)
    assert [a["date"] for a in flagged] == ["2026-10-23"]
    a = flagged[0]
    assert a["type"] == "上課期間｜上班日"
    assert a["type_median"] == 35000.0 and a["threshold"] == pytest.approx(35000.0 * model.ANOMALY_RATIO)
    assert model.day_type("2026-10-09") == "上課期間｜放假日"
    assert model.day_type("2026-10-17") == "上課期間｜放假日"


def test_anomaly_rule_threshold_is_strict_and_uses_reference():
    days = _school_workdays(5)
    reference = {d: 10000.0 for d in days}
    ratio = model.ANOMALY_RATIO
    check = {"2026-10-27": 10000.0 * ratio, "2026-10-28": 10000.0 * ratio - 1}
    flagged = [a["date"] for a in model.find_anomaly_days(check, reference)]
    assert flagged == ["2026-10-28"]  # 剛好等於門檻不算異常
    # reference 沒有這種類型的日子時不判斷
    assert model.find_anomaly_days({"2026-10-17": 1.0}, reference) == []


def test_evaluation_lists_excluded_anomaly_days_and_both_metrics():
    evaluation = json.loads(model.EVAL_PATH.read_text(encoding="utf-8"))
    anomalies = evaluation["anomaly_days"]
    assert "中位數" in anomalies["rule"] and str(model.ANOMALY_RATIO) in anomalies["rule"]
    test = evaluation["test"]
    excluded = {a["date"] for a in test["excluded_anomaly_days"]}
    assert "2026-10-23" in excluded
    for a in test["excluded_anomaly_days"]:
        assert a["rent_total"] < a["threshold"] == pytest.approx(a["type_median"] * model.ANOMALY_RATIO, abs=0.1)
    assert "2026-10-24" in anomalies["missing_days"]
    for key in ("metrics_by_version", "metrics_by_version_including_anomaly_days"):
        for t in ("rent", "return"):
            assert set(test[key][t]) == {"baseline", "old_model", "new_model", "final_model"}
    for key in ("MAE_by_day_kind", "MAE_by_day_kind_including_anomaly_days"):
        assert set(test[key]) == {"全部", "平日", "週末", "平日假日"}
    daily = {r["date"]: r for r in test["daily_totals"]}
    assert daily["2026-10-23"]["anomaly"] and not daily["2026-10-22"]["anomaly"]
    assert daily["2026-10-09"]["day_kind"] == cal.WEEKDAY_HOLIDAY
    # 排除異常日後評估的列數 = 不排除的列數 − 異常日的列數
    assert test["MAE_by_day_kind"]["全部"]["rows"] < test["MAE_by_day_kind_including_anomaly_days"]["全部"]["rows"]
    assert test["metrics"]["rent"]["model"] == test["metrics_by_version"]["rent"]["final_model"]


def test_improvement_steps_only_keep_validation_improvements():
    steps = json.loads(model.EVAL_PATH.read_text(encoding="utf-8"))["validation"]["improvement_steps"]
    assert steps
    for s in steps:
        if s["adopted"]:
            assert s["best_candidate"]["val_MAE_mean"] < s["before"]["val_MAE_mean"], s["step"]
        elif s["best_candidate"] is not None:
            assert s["best_candidate"]["val_MAE_mean"] >= s["before"]["val_MAE_mean"], s["step"]
    assert np.isfinite([s["before"]["val_MAE_mean"] for s in steps]).all()
