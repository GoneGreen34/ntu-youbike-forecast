"""「未來兩天好借好還嗎」的淨流量白話重點、「現在去借還得到嗎」的白話結論：純函式測試，不連網、不讀資料庫。"""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

import app

MONDAY = dt.datetime(2026, 12, 21)  # 2026-12-21 是星期一


def fake_window(changes: dict[int, tuple[float, float]], rain_hours=(), base=(10.0, 10.0), hours=48) -> pd.DataFrame:
    """從 12/21 00:00 起逐小時的假預測；changes：第幾小時 -> (預測借車, 預測還車)，其餘小時用 base。"""
    rows = []
    for i in range(hours):
        rent, ret = changes.get(i, base)
        rows.append(
            {
                "time": pd.Timestamp(MONDAY + dt.timedelta(hours=i)),
                "rent": rent,
                "return": ret,
                "precipitation": 2.0 if i in rain_hours else 0.0,
                "temperature": 20.0,
            }
        )
    return pd.DataFrame(rows)


# 淨流量（還 − 借）：08、09 點 −20（08 點下雨）；12 點 −10；33 點（隔天 09 點）−11；30 點 −5；
# 17、18 點 +15；40、41 點 +12、+10；44 點 +11。最大絕對值 20 → 門檻 max(1, 0.5 × 20) = 10。
CHANGES = {
    8: (30.0, 10.0),
    9: (30.0, 10.0),
    12: (20.0, 10.0),
    30: (15.0, 10.0),
    33: (21.0, 10.0),
    17: (10.0, 25.0),
    18: (10.0, 25.0),
    40: (10.0, 22.0),
    41: (10.0, 20.0),
    44: (10.0, 21.0),
}


def test_net_flow_sign_and_verdict():
    window = fake_window(CHANGES)
    net = window["return"] - window["rent"]
    assert net[8] == -20 and net[17] == 15 and net[0] == 0
    assert app.net_flow_verdict(-20).startswith("車會變少")
    assert "比較難借到車" in app.net_flow_verdict(-0.01)
    assert app.net_flow_verdict(15).startswith("車會變多")
    assert "比較難找到空位還車" in app.net_flow_verdict(0.01)
    assert app.net_flow_verdict(0.0).startswith("車數大致不變")


def test_pick_flow_highlights_rule():
    spans = app.pick_flow_highlights(fake_window(CHANGES, rain_hours=(8,)))
    summary = [(s["kind"], s["start"], s["end"], s["hours"], s["total"], s["peak"], s["rainy"]) for s in spans]
    t = lambda h: pd.Timestamp(MONDAY + dt.timedelta(hours=h))  # noqa: E731
    assert summary == [
        # 車變少：08～10 點（合計 −40）與 33 點（−11）；12 點（−10）排第三、不列；30 點（−5）沒過門檻。
        ("down", t(8), t(10), 2, -40.0, -20.0, True),
        ("down", t(33), t(34), 1, -11.0, -11.0, False),
        # 車變多：17～19 點（+30）與 40～42 點（+22）；44 點（+11）排第三、不列。
        ("up", t(17), t(19), 2, 30.0, 15.0, False),
        ("up", t(40), t(42), 2, 22.0, 12.0, False),
    ]


def test_pick_flow_highlights_threshold_edges():
    # 剛好等於門檻（|−10| = 0.5 × 20）算明顯：只留 08 點與 12 點兩段車變少。
    spans = app.pick_flow_highlights(fake_window({8: (30.0, 10.0), 12: (20.0, 10.0), 13: (19.0, 10.0)}))
    assert [(s["kind"], s["start"].hour, s["total"]) for s in spans] == [("down", 8, -20.0), ("down", 12, -10.0)]
    # 不同方向的相鄰小時不合併。
    spans = app.pick_flow_highlights(fake_window({5: (30.0, 10.0), 6: (10.0, 30.0)}))
    assert [(s["kind"], s["hours"]) for s in spans] == [("down", 1), ("up", 1)]
    # 每小時變化都不到 1 次：沒有重點。
    assert app.pick_flow_highlights(fake_window({3: (0.5, 0.9)}, base=(0.5, 0.5))) == []
    # 完全持平、或沒有資料：沒有重點。
    assert app.pick_flow_highlights(fake_window({})) == []
    assert app.pick_flow_highlights(fake_window({}).head(0)) == []


def test_pick_flow_highlights_each_direction_has_own_cutoff():
    # 車變少最大 −40（門檻 20）；車變多最大只有 +4（門檻 max(1, 2) = 2）：+4 與 +3 都要列，+1.5 不列。
    window = fake_window({8: (50.0, 10.0), 9: (25.0, 10.0), 17: (10.0, 14.0), 20: (10.0, 13.0), 22: (10.0, 11.5)})
    spans = app.pick_flow_highlights(window)
    assert [(s["kind"], s["start"].hour, s["total"]) for s in spans] == [
        ("down", 8, -40.0),
        ("up", 17, 4.0),
        ("up", 20, 3.0),
    ]
    # 同方向最大值不到 1 次：這個方向不列（只剩車變少）。
    spans = app.pick_flow_highlights(fake_window({8: (50.0, 10.0), 17: (10.0, 10.8)}))
    assert [s["kind"] for s in spans] == ["down"]


def test_flow_highlight_text():
    spans = app.pick_flow_highlights(fake_window(CHANGES, rain_hours=(8,)))
    today = MONDAY.date()
    texts = [app.flow_highlight_text(span, today) for span in spans]
    assert texts[0] == (
        "**今天 12/21（一）08:00～10:00** 借車的人比還車的人多（2 小時預測合計少 40.0 台，這段時間預報會下雨），"
        "車會變少、越來越難借到車，要借車請早點到。"
    )
    assert texts[1] == (
        "**明天 12/22（二）09:00～10:00** 借車的人比還車的人多（預測少 11.0 台），車會變少、越來越難借到車，要借車請早點到。"
    )
    assert texts[2] == (
        "**今天 12/21（一）17:00～19:00** 還車的人比借車的人多（2 小時預測合計多 30.0 台），"
        "車會變多、空位可能不夠，要還車可以考慮旁邊的站。"
    )
    assert texts[3].startswith("**明天 12/22（二）16:00～18:00** 還車的人比借車的人多（2 小時預測合計多 22.0 台）")


def test_describe_span_time_crossing_midnight():
    today = MONDAY.date()
    t = lambda h: MONDAY + dt.timedelta(hours=h)  # noqa: E731
    assert app.describe_span_time(t(23), t(24), today) == "今天 12/21（一）23:00～24:00"
    assert app.describe_span_time(t(23), t(26), today) == "今天 12/21（一）23:00～隔天 02:00"
    assert app.describe_span_time(t(48), t(49), today) == "後天 12/23（三）00:00～01:00"
    assert app.describe_span_time(t(72), t(73), today) == "12/24（四）00:00～01:00"


# ---------------------------------------------------------------- 12 小時推估的白話結論


def projection(bikes, rent, ret, now=dt.datetime(2026, 12, 21, 14, 20)):
    hours = [dt.datetime(2026, 12, 21, 14) + dt.timedelta(hours=i) for i in range(12)]
    frame = app.project_bike_counts(bikes, 10, now, hours, [rent] * 12, [ret] * 12)
    return app.summarize_projection(frame, bikes, 10)


def test_conclusion_will_run_out():
    summary = projection(5, 3, 1)  # 每小時少 2 台：16:00～17:00 之間借光
    assert app.projection_conclusion(5, summary, "捷運公館站(1號出口)") == (
        "現在有 5 台車，預估 12/21（一）16:00～17:00 之間會被借光，要借車請提早出發，或改去附近的 捷運公館站(1號出口) 站。"
    )
    assert app.projection_conclusion(5, summary) == (
        "現在有 5 台車，預估 12/21（一）16:00～17:00 之間會被借光，要借車請提早出發，或改去附近的站。"
    )


def test_conclusion_empty_now():
    summary = projection(0, 1, 1)
    assert summary["empty"] == "now"
    assert app.projection_conclusion(0, summary, "臺大總圖") == "現在只有 0 台車，已經借不到車，建議直接改去附近的 臺大總圖 站借。"


def test_conclusion_will_not_run_out():
    summary = projection(5, 1, 1)  # 借還一樣多：一直 5 台
    assert summary["empty"] is None and summary["full"] is None
    assert app.projection_conclusion(5, summary) == (
        "現在有 5 台車，預估接下來 12 小時都不會被借光（12 小時後約 5.0 台），現在或等一下去借應該都借得到。"
        "還車也不會遇到滿站。"
    )


def test_conclusion_not_empty_but_full_later():
    summary = projection(5, 1, 3)  # 每小時多 2 台：16:00～17:00 之間停滿
    assert summary["empty"] is None
    assert app.projection_conclusion(5, summary, None, "公館國小") == (
        "現在有 5 台車，預估接下來 12 小時都不會被借光（12 小時後約 10.0 台），現在或等一下去借應該都借得到。"
        "另外預估 12/21（一）16:00～17:00 之間可能停滿，要還車請提早，或改還到附近的 公館國小 站。"
    )
