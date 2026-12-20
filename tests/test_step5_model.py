"""step5_prediction_model.predict() 與 models/evaluation.json。"""

import json
import math

import pytest

import step5_prediction_model as model
from conftest import DEFAULT_STATION_NAME

STATION_ID = "500101022"  # YouBike2.0_捷運公館站(2號出口)
CASES = [
    # (日期, 小時)：平日、週末各幾個時段
    ("2026-10-19", 3),
    ("2026-10-19", 8),
    ("2026-10-19", 17),
    ("2026-10-24", 12),
    ("2026-10-24", 21),
]


def test_default_station_id_matches_model():
    assert model.load_model()["station_names"][STATION_ID] == DEFAULT_STATION_NAME


@pytest.mark.parametrize(("date_str", "hour"), CASES)
def test_predict_returns_two_non_negative_numbers(date_str, hour):
    result = model.predict(STATION_ID, date_str, hour, 0.0, 25.0)
    assert isinstance(result, tuple) and len(result) == 2
    for value in result:
        assert isinstance(value, float)
        assert math.isfinite(value) and value >= 0


@pytest.mark.parametrize(("date_str", "hour"), CASES)
def test_rain_5mm_predicts_fewer_rentals_than_dry(date_str, hour):
    dry_rent, _ = model.predict(STATION_ID, date_str, hour, 0.0, 25.0)
    wet_rent, _ = model.predict(STATION_ID, date_str, hour, 5.0, 25.0)
    assert wet_rent < dry_rent


@pytest.mark.parametrize("name", [DEFAULT_STATION_NAME, DEFAULT_STATION_NAME.replace("YouBike2.0_", "")])
def test_predict_by_name_equals_by_id(name):
    by_id = model.predict(STATION_ID, "2026-10-19", 8, 1.5, 22.0)
    assert model.predict(name, "2026-10-19", 8, 1.5, 22.0) == by_id
    assert model.resolve_station(name) == STATION_ID


@pytest.mark.parametrize(
    "station",
    [
        "999999999",  # 不存在的站號
        "不存在的站",
        "500101020",  # 溫州停車場：在 station_status 有，但租借紀錄沒有同名站，模型裡沒有
    ],
)
def test_unknown_station_raises_key_error(station):
    with pytest.raises(KeyError, match="模型中沒有這個站"):
        model.predict(station, "2026-10-19", 8, 0.0, 25.0)


@pytest.mark.parametrize("hour", [-1, 24])
def test_invalid_hour_raises_value_error(hour):
    with pytest.raises(ValueError):
        model.predict(STATION_ID, "2026-10-19", hour, 0.0, 25.0)


def test_evaluation_model_mae_beats_baseline():
    evaluation = json.loads(model.EVAL_PATH.read_text(encoding="utf-8"))
    metrics = evaluation["test"]["metrics"]
    for target in ("rent", "return"):
        assert metrics[target]["model"]["MAE"] < metrics[target]["baseline"]["MAE"], target
