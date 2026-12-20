"""academic_calendar.period_of()：臺大行事曆的邊界日期。不連網。"""

import datetime as dt
import json

import pandas as pd
import pytest

import academic_calendar as cal
import step5_prediction_model as model

SCHOOL, WINTER, SUMMER, UNKNOWN = "上課期間", "寒假", "暑假", "未知"


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        # 範圍外：不推測
        ("2025-08-31", UNKNOWN),
        ("2027-09-04", UNKNOWN),
        ("2030-01-01", UNKNOWN),
        # 114 學年度第一學期
        ("2025-09-01", SCHOOL),  # 上課開始（行事曆第一天）
        ("2025-12-21", SCHOOL),  # 寒假前一天
        # 114 學年度寒假
        ("2025-12-22", WINTER),  # 寒假第一天
        ("2026-02-20", WINTER),  # 行事曆上的寒假最後一天
        ("2026-02-21", WINTER),  # 開學前的週末，併入寒假
        ("2026-02-22", WINTER),
        # 114 學年度第二學期
        ("2026-02-23", SCHOOL),  # 開學第一天
        ("2026-06-14", SCHOOL),
        # 暑假
        ("2026-06-15", SUMMER),  # 暑假第一天
        ("2026-09-01", SUMMER),
        ("2026-09-06", SUMMER),  # 115 學年度開學前一天
        # 115 學年度第一學期
        ("2026-09-07", SCHOOL),  # 開學第一天
        ("2026-12-27", SCHOOL),
        # 115 學年度寒假
        ("2026-12-28", WINTER),
        ("2027-02-19", WINTER),
        ("2027-02-21", WINTER),
        ("2027-02-22", SCHOOL),  # 115 學年度第二學期上課開始
        ("2027-06-13", SCHOOL),
        ("2027-06-14", SUMMER),
        ("2027-09-03", SUMMER),  # 行事曆範圍最後一天
    ],
)
def test_period_of_boundaries(day, expected):
    assert cal.period_of(day) == expected


@pytest.mark.parametrize(
    "value",
    [dt.date(2025, 12, 22), dt.datetime(2025, 12, 22, 23, 59), pd.Timestamp("2025-12-22 08:00"), "2025-12-22"],
)
def test_period_of_accepts_date_like_values(value):
    assert cal.period_of(value) == WINTER


def test_period_of_rejects_non_dates():
    with pytest.raises(TypeError):
        cal.period_of(20251222)


def test_periods_are_contiguous_and_ordered():
    periods = cal.PERIODS
    assert periods[0][0] == dt.date(2025, 9, 1) == cal.FIRST_DATE
    assert periods[-1][1] == dt.date(2027, 9, 3) == cal.LAST_DATE
    for (_, end, _, _), (start, _, _, _) in zip(periods, periods[1:]):
        assert start == end + dt.timedelta(days=1)
    for start, end, name, source in periods:
        assert start <= end
        assert name in (SCHOOL, WINTER, SUMMER)
        assert "教務處" in source and "學年度行事曆" in source


def test_every_day_in_range_has_a_known_period():
    day = cal.FIRST_DATE
    while day <= cal.LAST_DATE:
        assert cal.period_of(day) != UNKNOWN, day
        day += dt.timedelta(days=1)


def test_period_span_and_next_change():
    assert cal.period_span("2026-01-15") == (dt.date(2025, 12, 22), dt.date(2026, 2, 22))
    assert cal.period_span("2025-08-01") is None
    assert cal.next_change("2026-12-20") == (dt.date(2026, 12, 28), WINTER)
    assert cal.next_change("2027-07-01") is None  # 已是最後一段
    assert cal.next_change("2024-01-01") is None


def test_step5_period_code_and_unknown_date():
    assert model.period_code("2026-10-19") == 0
    assert model.period_code("2026-12-29") == 1
    assert model.period_code("2026-07-01") == 2
    with pytest.raises(ValueError, match="不在臺大行事曆範圍內"):
        model.period_code("2027-09-06")


def test_predict_outside_calendar_raises_when_model_uses_periods():
    if model.load_model().get("period_mode", "none") == "none":
        pytest.skip("存檔的模型沒有區分寒暑假")
    with pytest.raises(ValueError, match="不在臺大行事曆範圍內"):
        model.predict("500101022", "2027-09-06", 8, 0.0, 25.0)


def test_evaluation_reports_mae_by_period():
    evaluation = json.loads(model.EVAL_PATH.read_text(encoding="utf-8"))
    val = evaluation["validation"]["MAE_by_period"]
    assert val[SUMMER]["days"] == 6  # 2026-09-01～06
    assert val[SCHOOL]["days"] == 24
    for entry in val.values():
        for method in ("baseline", "old_model", "new_model"):
            assert set(entry[method]) == {"rent", "return"}
    assert set(evaluation["test"]["MAE_by_period"]) == {SCHOOL}  # 2026-10 全部是上課期間
