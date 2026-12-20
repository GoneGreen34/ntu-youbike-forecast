"""step3_prediction_engine.RESTOCK_SLOTS 與 app.next_restock_slot()。"""

import pytest

import app
from step3_prediction_engine import RESTOCK_SLOTS, slot_label


def test_restock_slots_content():
    assert isinstance(RESTOCK_SLOTS, frozenset)
    assert RESTOCK_SLOTS == frozenset({12, 18, 19, 32})
    assert sorted(slot_label(slot) for slot in RESTOCK_SLOTS) == ["06:00", "09:00", "09:30", "16:00"]


def test_app_uses_same_restock_slots():
    assert app.RESTOCK_SLOTS is RESTOCK_SLOTS


@pytest.mark.parametrize("slot", sorted(RESTOCK_SLOTS))
def test_next_restock_slot_on_restock_slot_returns_itself(slot):
    assert app.next_restock_slot(slot) == slot


@pytest.mark.parametrize(
    ("slot", "expected"),
    [
        (0, 12),   # 00:00，第一個調度時段之前
        (11, 12),  # 05:30
        (13, 18),  # 06:30
        (16, 18),  # 08:00（預設時間）
        (20, 32),  # 10:00
        (31, 32),  # 15:30
    ],
)
def test_next_restock_slot_before_or_between(slot, expected):
    assert app.next_restock_slot(slot) == expected


@pytest.mark.parametrize("slot", [33, 40, 47])
def test_next_restock_slot_after_last_slot_is_none(slot):
    assert app.next_restock_slot(slot) is None


def test_next_restock_slot_matches_time_labels():
    assert app.TIME_SLOTS[app.next_restock_slot(app.TIME_SLOTS.index("08:00"))] == "09:00"
    assert app.TIME_SLOTS[app.next_restock_slot(app.TIME_SLOTS.index("09:30"))] == "09:30"
    assert app.next_restock_slot(app.TIME_SLOTS.index("16:30")) is None
