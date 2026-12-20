"""平日放假的處理方式：春節連假與民俗節日連假的判斷、假日指標的各種分法、
存檔模型的假日設定、evaluation.json 第 5 步（只用驗證集比較各種分法）。不連網。"""

import copy
import datetime as dt
import json

import numpy as np
import pytest

import academic_calendar as cal
import step5_prediction_model as model

STATION_ID = "500101022"  # YouBike2.0_捷運公館站(2號出口)


def _days(start, end):
    a, b = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    return {a + dt.timedelta(days=i) for i in range((b - a).days + 1)}


# ---------------------------------------------------------------- 春節連假、民俗節日連假
def test_lunar_new_year_runs_include_weekends_and_makeup_days():
    cny = model.lunar_new_year_days()
    # 2026：2/14（六）～2/22（日），含小年夜（週日）、除夕到春節、2/20 補假與前後週末
    assert _days("2026-02-14", "2026-02-22") <= cny
    assert _days("2027-02-04", "2027-02-10") <= cny
    assert _days("2025-01-25", "2025-02-02") <= cny
    for day in ("2026-02-13", "2026-02-23", "2026-02-27", "2026-10-09", "2026-10-26", "2026-09-25"):
        assert not model.is_lunar_new_year(day), day
    assert model.festival_code("2026-02-17") == model.FEST_CNY
    assert model.festival_code("2026-02-21") == model.FEST_CNY   # 連假中的週末


def test_festival_runs_cover_traditional_festivals_only():
    # 中秋（2026-09-25～28 整段連假，含 9/28 教師節）、清明、端午算民俗節日連假
    for day in ("2026-09-25", "2026-09-28", "2026-04-03", "2026-04-06", "2026-06-19", "2025-10-06"):
        assert model.festival_code(day) == model.FEST_OTHER, day
    # 國慶、光復節的補假、勞動節、和平紀念日的補假不是
    for day in ("2026-10-09", "2026-10-26", "2025-10-10", "2026-05-01", "2026-02-27", "2026-10-19"):
        assert model.festival_code(day) == model.FEST_NONE, day
    # 範圍外的日期不推測
    assert model.festival_code("2030-02-05") == model.FEST_NONE


# ---------------------------------------------------------------- 假日指標的分法
@pytest.mark.parametrize("mode", [None, True] + list(model.HOLIDAY_MODES))
def test_feature_names_match_matrix_width(mode):
    names = model.feature_names(False, True, mode)
    groups = () if not mode else model.HOLIDAY_GROUPS[model.holiday_mode(mode)]
    assert sum(1 for n in names if "放假×" in n or "連假×" in n) == 5 * len(groups)
    X = model.build_features([6], [8], [2], [0.0], [20.0], False, [1], True,
                             [model.HOL_WEEKDAY_HOLIDAY], mode, [model.FEST_CNY])
    assert X.shape == (1, len(names))


def test_holiday_mode_true_is_single_and_unknown_raises():
    assert model.holiday_mode(True) == "single"
    assert model.holiday_mode(False) is None and model.holiday_mode(None) is None
    with pytest.raises(ValueError):
        model.holiday_mode("不存在的分法")


def _hol_cols(mode, rows):
    """rows：[(星期幾, 假日代碼, 期間代碼, festival_code)] → 每列打開的假日指標名稱。"""
    names = model.feature_names(False, True, mode)
    X = model.build_features([r[0] for r in rows], [8] * len(rows), [10] * len(rows),
                             [0.0] * len(rows), [25.0] * len(rows), False, [r[2] for r in rows],
                             True, [r[1] for r in rows], mode, [r[3] for r in rows])
    return [[names[j] for j in np.flatnonzero(X[i]) if "放假×" in names[j] or "連假×" in names[j]]
            for i in range(len(rows))]


H, N = model.HOL_WEEKDAY_HOLIDAY, model.HOL_NONE
ROWS = [
    (6, H, 0, model.FEST_NONE),    # 上課期間的補假（例如 10/09）
    (6, H, 1, model.FEST_CNY),     # 春節（寒假）
    (6, N, 1, model.FEST_CNY),     # 春節連假中的週末
    (6, H, 1, model.FEST_NONE),    # 寒假的一般平日放假（例如元旦）
    (6, H, 0, model.FEST_OTHER),   # 上課期間的中秋節
    (2, N, 0, model.FEST_NONE),    # 一般平日
]


def test_cny_mode_uses_separate_indicator_for_lunar_new_year():
    got = _hol_cols("cny", ROWS)
    assert got[0] == ["平日放假×早上6-9"]
    assert got[1] == ["春節連假×早上6-9"] and got[2] == ["春節連假×早上6-9"]
    assert got[3] == ["平日放假×早上6-9"] and got[4] == ["平日放假×早上6-9"]
    assert got[5] == []
    assert _hol_cols("cny_only", ROWS) == [[], ["春節連假×早上6-9"], ["春節連假×早上6-9"], [], [], []]


def test_period_and_single_modes():
    assert _hol_cols("period", ROWS) == [
        ["上課期間平日放假×早上6-9"], ["寒暑假平日放假×早上6-9"], [], ["寒暑假平日放假×早上6-9"],
        ["上課期間平日放假×早上6-9"], []]
    assert _hol_cols(True, ROWS) == [["平日放假×早上6-9"]] * 2 + [[]] + [["平日放假×早上6-9"]] * 2 + [[]]


def test_festival_modes():
    assert _hol_cols("festival", ROWS) == [
        ["平日放假×早上6-9"], ["民俗節日連假×早上6-9"], [], ["平日放假×早上6-9"], ["民俗節日連假×早上6-9"], []]
    assert _hol_cols("festival_cny", ROWS) == [
        ["平日放假×早上6-9"], ["春節連假×早上6-9"], ["春節連假×早上6-9"], ["平日放假×早上6-9"],
        ["民俗節日連假×早上6-9"], []]


# ---------------------------------------------------------------- 存檔模型
def test_saved_model_holiday_settings_match_selected_config():
    m = model.load_model()
    ev = json.loads(model.EVAL_PATH.read_text(encoding="utf-8"))
    cfg = ev["validation"]["selected_config"]
    mode = model.holiday_mode(cfg["holiday_feature"])
    assert m["holiday"]["holiday_dow"] == cfg["holiday_dow"]
    assert m["holiday"]["holiday_feature_mode"] == mode
    assert m["holiday"]["use_holiday_feature"] == (mode is not None)
    groups = list(model.HOLIDAY_GROUPS[mode]) if mode else []
    assert m["holiday"]["holiday_feature_groups"] == groups
    assert m["feature_names"] == model.feature_names(m["use_month"], m["period_mode"] != "none", mode)


def test_predict_reads_old_format_holiday_flag(monkeypatch):
    """只有 use_holiday_feature（舊格式）的模型檔仍可預測：True 當成 single。"""
    m = model.load_model()
    if m["holiday"]["holiday_feature_mode"] not in (None, "single"):
        pytest.skip("存檔的模型不是 single 分法，舊格式無法表示")
    expected = [model.predict(STATION_ID, d, 8, 0.0, 25.0) for d in ("2026-10-09", "2026-10-19")]
    old = copy.deepcopy(m)
    del old["holiday"]["holiday_feature_mode"]
    monkeypatch.setattr(model, "_MODEL_CACHE", old)
    assert [model.predict(STATION_ID, d, 8, 0.0, 25.0) for d in ("2026-10-09", "2026-10-19")] == expected


# ---------------------------------------------------------------- evaluation.json 第 5 步
def test_step5_compares_holiday_modes_on_validation_only():
    ev = json.loads(model.EVAL_PATH.read_text(encoding="utf-8"))
    steps = {s["step"]: s for s in ev["validation"]["improvement_steps"]}
    step = steps["5 平日放假的處理方式"]
    tried = {(c["holiday_dow"], c["holiday_feature"]) for c in step["candidates"]}
    before = (step["before_config"]["holiday_dow"], step["before_config"]["holiday_feature"])
    expected = {(h, f) for h in model.HOLIDAY_DOW_OPTIONS
                for f in (False, True) + model.HOLIDAY_MODES[1:]} - {before}
    assert tried == expected
    best = min(step["candidates"], key=lambda c: c["val_MAE_mean"])
    assert step["best_candidate"]["val_MAE_mean"] == best["val_MAE_mean"]
    assert step["adopted"] == (best["val_MAE_mean"] < step["before"]["val_MAE_mean"])
    # 每個候選都列出驗證月份兩天平日放假的全區預測與實際
    assert [d["date"] for d in step["before_extra"]] == ["2026-09-25", "2026-09-28"]
    for c in step["candidates"]:
        days = c["extra"]
        assert [d["date"] for d in days] == ["2026-09-25", "2026-09-28"]
        assert days == sorted(days, key=lambda d: d["date"])
        for d in days:
            assert d["rent_actual"] == step["before_extra"][[x["date"] for x in step["before_extra"]].index(d["date"])]["rent_actual"]
            assert d["rent_pred"] > 0 and d["return_pred"] > 0
    # 選出的設定 = 第 5 步之後的設定
    sel = ev["validation"]["selected_config"]
    final = best if step["adopted"] else step["before_config"]
    assert (sel["holiday_dow"], sel["holiday_feature"]) == (final["holiday_dow"], final["holiday_feature"])
    # 驗證月份的平日放假與辦公日曆表一致
    assert all(cal.day_kind(d["date"]) == cal.WEEKDAY_HOLIDAY for d in step["before_extra"])
