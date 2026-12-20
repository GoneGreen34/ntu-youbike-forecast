"""app.py：用 streamlit.testing.v1.AppTest 執行整個儀表板。預報 API 一律用 unittest.mock 擋掉。"""

from __future__ import annotations

import datetime as dt
import json
import urllib.error
import urllib.request
from contextlib import closing
from unittest import mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app
from conftest import APP_PATH, DEFAULT_STATION_NAME

APP_TIMEOUT_S = 120
TAB_OVERVIEW = "📌 總覽"
TAB_NOW = "🚲 現在去借還得到嗎"
TAB_FORECAST = "📈 未來兩天好借好還嗎"
TAB_HISTORY = "☀️ 歷史晴雨比較"
TAB_NEARBY = "🗺️ 替代站與地圖"
TAB_RAIN = "🌧️ 下雨影響"
TAB_RESTOCK = "🚛 調度統計"
TAB_ABOUT = "📚 資料與模型說明"
TAB_LABELS = [TAB_OVERVIEW, TAB_NOW, TAB_FORECAST, TAB_NEARBY, TAB_RAIN, TAB_HISTORY, TAB_RESTOCK, TAB_ABOUT]
TAG_RECON = ":orange-badge[推算資料]"
TAG_REAL = ":green-badge[真實紀錄]"
TAG_MODEL = ":violet-badge[模型預測]"
TAG_LIVE = ":blue-badge[即時資料]"


def expected_blocks(station_name=DEFAULT_STATION_NAME, weekday="星期一", time="08:00"):
    """每個分頁裡依序應該出現的區塊標題（st.subheader，含資料標籤）。"""
    return {
        TAB_OVERVIEW: [f"{station_name.replace('YouBike2.0_', '')} 重點一覽"],
        TAB_NOW: [f"現在車數 × 預測借還：未來 12 小時車數推估 {TAG_LIVE}"],
        TAB_FORECAST: [f"未來 48 小時：車會變多還是變少 {TAG_MODEL}"],
        TAB_HISTORY: [
            f"晴雨車況對比｜{weekday} {time} {TAG_RECON}",
            f"一天 24 小時晴雨車況曲線 {TAG_RECON}",
            f"真實借還次數（臺北市租借紀錄） {TAG_REAL}",
        ],
        TAB_NEARBY: [f"附近替代站推薦 {TAG_RECON}", f"臺大生活圈站點地圖 {TAG_RECON}"],
        TAB_RAIN: [f"下雨影響排行 {TAG_MODEL}"],
        TAB_RESTOCK: [
            f"主站點：每天要補車還是移車 {TAG_REAL}",
            f"全部站點：哪裡最需要調度 {TAG_REAL}",
            f"即時車數收集狀況 {TAG_LIVE}",
            f"疑似調度事件 {TAG_LIVE}",
            f"每站常見調度時段 {TAG_LIVE}",
            f"原本假設的調度時段 {TAG_RECON}",
        ],
        TAB_ABOUT: ["四種資料標籤", "資料來源", f"模型準確度 {TAG_MODEL}", "各功能的限制"],
    }


def tab(at: AppTest, label: str):
    return next(t for t in at.tabs if t.label == label)
FORECAST_METRICS = {"預測借車最多的小時", "預測還車最多的小時", "48 小時內預報會下雨的小時數"}
FORECAST_FAIL_TEXT = "目前抓不到 Open-Meteo 天氣預報"
WENZHOU = "YouBike2.0_溫州停車場"


class FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fake_forecast_payload():
    """臺北時間今天 00:00 起 72 小時；每 6 小時有一小時雨量 2 mm，任何連續 48 小時都剛好 8 小時下雨。"""
    start = dt.datetime.now(app.TAIPEI_TZ).replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=None)
    times = [(start + dt.timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(72)]
    return {
        "hourly": {
            "time": times,
            "temperature_2m": [22.0 + (i % 24) / 4 for i in range(72)],
            "precipitation": [2.0 if i % 6 == 0 else 0.0 for i in range(72)],
        }
    }


@pytest.fixture(autouse=True)
def network(monkeypatch):
    """預設讓所有連網都失敗；需要成功回傳的測試改 network.payload。也清掉 st.cache_data，避免上一個測試的預報被快取。"""

    class Network:
        payload = None
        urls: list[str] = []

        def urlopen(self, url, *args, **kwargs):
            target = url if isinstance(url, str) else url.full_url
            self.urls.append(target)
            if self.payload is not None and target.startswith(app.FORECAST_URL + "?"):
                return FakeResponse(self.payload)
            raise urllib.error.URLError("測試中禁止連網")

    net = Network()
    net.urls = []
    monkeypatch.setattr(urllib.request, "urlopen", net.urlopen)
    st.cache_data.clear()
    yield net
    st.cache_data.clear()


def run_app(station_name: str | None = None) -> AppTest:
    at = AppTest.from_file(str(APP_PATH), default_timeout=APP_TIMEOUT_S)
    at.run()
    if station_name is not None:
        select = next(box for box in at.sidebar.selectbox if box.label == "主站點")
        select.select(station_name).run()
    return at


def assert_runs_cleanly(at: AppTest, station_name: str = DEFAULT_STATION_NAME) -> None:
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert [t.label for t in at.tabs] == TAB_LABELS
    headers = [s.value for s in at.subheader]
    expected = expected_blocks(station_name)
    for label, titles in expected.items():
        # 每個分頁的區塊標題完全一致、順序一致；每個標題在整頁也只出現一次。
        assert [s.value for s in tab(at, label).subheader] == titles, (label, headers)
        for title in titles:
            assert headers.count(title) == 1, (title, headers)
    assert len(headers) == sum(len(titles) for titles in expected.values()), headers


def metric_labels(at: AppTest) -> list[str]:
    return [m.label for m in at.metric]


def test_default_station_runs_without_errors(network):
    at = run_app()
    assert_runs_cleanly(at)
    station_box = next(box for box in at.sidebar.selectbox if box.label == "主站點")
    assert station_box.value == DEFAULT_STATION_NAME
    assert tab(at, TAB_HISTORY).subheader[0].value == f"晴雨車況對比｜星期一 08:00 {TAG_RECON}"
    # 只有預報 API 被呼叫，而且被擋下（沒有真的連網）。
    assert network.urls and all(url.startswith(app.FORECAST_URL + "?") for url in network.urls)


def test_forecast_success_shows_three_metrics(network):
    network.payload = fake_forecast_payload()
    at = run_app()
    assert_runs_cleanly(at)
    forecast = {m.label: m.value for m in at.metric if m.label in FORECAST_METRICS}
    assert len([label for label in metric_labels(at) if label in FORECAST_METRICS]) == 3
    assert forecast["48 小時內預報會下雨的小時數"] == "8 小時"
    assert not any(FORECAST_FAIL_TEXT in w.value for w in at.warning)
    # 預報只請求一次（快取有效）；成功後只會再多抓 YouBike 即時資料，沒有其他網址。
    forecast_urls = [url for url in network.urls if url.startswith(app.FORECAST_URL + "?")]
    assert len(forecast_urls) == 1, network.urls
    assert all(url in forecast_urls or url == app.LIVE_URL for url in network.urls), network.urls


def test_forecast_failure_shows_warning_and_other_blocks_work(network):
    at = run_app()
    assert_runs_cleanly(at)
    assert any(FORECAST_FAIL_TEXT in w.value for w in at.warning)
    labels = metric_labels(at)
    assert not FORECAST_METRICS & set(labels)
    # 區塊一、區塊五與區塊六的情境試算仍然顯示。
    for label in ("☀️ 無下雨預計車況", "🌧️ 有下雨預計車況", "📊 晴雨車輛差異",
                  "☀️ 晴天平均借車", "🌧️ 雨天平均還車", "情境預測借車", "情境預測還車"):
        assert label in labels
    assert len(at.dataframe) == 1  # 區塊三替代站表格


def test_wenzhou_parking_station_runs_without_errors(network):
    at = run_app(WENZHOU)
    assert_runs_cleanly(at, WENZHOU)
    station_box = next(box for box in at.sidebar.selectbox if box.label == "主站點")
    assert station_box.value == WENZHOU
    infos = [i.value for i in at.info]
    # 溫州停車場在租借紀錄與預測模型裡都沒有資料，app 以 st.info 說明。
    assert any("在臺北市租借紀錄中沒有借還資料" in text for text in infos), infos
    assert any("在預測模型的訓練資料裡沒有借還紀錄" in text for text in infos), infos


# ---------------------------------------------------------------- 區塊五數字

def station_id_of(ro_db, name):
    return ro_db.execute(
        "SELECT DISTINCT station_id FROM station_status WHERE station_name = ?", (name,)
    ).fetchone()[0]


# 獨立寫一份臺大行事曆的上課期間（不呼叫 academic_calendar），涵蓋 trip_flow 的日期範圍。
SCHOOL_RANGES = [
    (dt.date(2025, 9, 1), dt.date(2025, 12, 21)),
    (dt.date(2026, 2, 23), dt.date(2026, 6, 14)),
    (dt.date(2026, 9, 7), dt.date(2026, 12, 27)),
]


def independent_sunny_avg_rent(ro_db, station_id, weekday, hour, ranges=None):
    """不用 strftime：把晴天同小時的列全部取出，在 Python 依 date.weekday()（與日期範圍）篩選後平均。

    ranges=None 代表全部日期；否則只取落在 ranges 任一段（含頭尾）的日期。
    """
    rows = ro_db.execute(
        """
        SELECT t.obs_date, t.rent_count
        FROM trip_flow AS t, weather_hourly AS w
        WHERE w.obs_date = t.obs_date AND w.hour = t.hour
          AND t.station_id = ? AND t.hour = ? AND w.is_rainy = 0
        """,
        (station_id, hour),
    ).fetchall()
    values = [
        count
        for day, count in rows
        if dt.date.fromisoformat(day).weekday() == weekday
        and (ranges is None or any(start <= dt.date.fromisoformat(day) <= end for start, end in ranges))
    ]
    assert values, "獨立計算沒有樣本"
    return sum(values) / len(values), len(values)


@pytest.mark.parametrize(("weekday", "hour"), [(0, 8), (2, 0), (4, 18), (5, 17), (6, 12)])
def test_trip_flow_sunny_avg_rent_matches_independent_sql(ro_db, weekday, hour):
    station_id = station_id_of(ro_db, DEFAULT_STATION_NAME)
    expected, samples = independent_sunny_avg_rent(ro_db, station_id, weekday, hour)
    summary = app.load_trip_flow_summary(station_id)
    row = summary[(summary["weekday"] == weekday) & (summary["hour"] == hour) & (summary["is_rainy"] == 0)]
    assert len(row) == 1
    assert row["avg_rent"].iloc[0] == pytest.approx(expected, rel=1e-12)
    assert int(row["sample_hours"].iloc[0]) == samples


def test_trip_flow_metric_shown_in_app_matches_independent_sql(ro_db, network):
    station_id = station_id_of(ro_db, DEFAULT_STATION_NAME)
    # 預設：星期一 08:00，資料期間預設「上課期間」
    expected, _ = independent_sunny_avg_rent(ro_db, station_id, 0, 8, SCHOOL_RANGES)
    at = run_app()
    shown = next(m.value for m in at.metric if m.label == "☀️ 晴天平均借車")
    assert shown == f"{expected:.2f} 次"


# ---------------------------------------------------------------- 區塊七：下雨影響排行

RAIN_RANK_HEADER = f"下雨影響排行 {TAG_MODEL}"
RAIN_RANK_INFO_TEXT = "暫時無法顯示下雨影響排行"


def nearest_weekday_date(weekday):
    """獨立計算：離臺北時間今天最近、星期幾為 weekday 的日期（相差不超過 3 天）。"""
    today = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).date()
    return next(
        day
        for day in (today + dt.timedelta(days=offset) for offset in range(-3, 4))
        if day.weekday() == weekday
    )


def test_rain_rank_block_shown_for_default_station(network):
    at = run_app()
    assert_runs_cleanly(at)
    headers = [s.value for s in at.subheader]
    assert headers.count(RAIN_RANK_HEADER) == 1
    assert [s.value for s in tab(at, TAB_RAIN).subheader] == [RAIN_RANK_HEADER]
    labels = metric_labels(at)
    assert "主站點借車剩下比例" in labels and "主站點下雨借車影響名次" in labels
    assert not any(RAIN_RANK_INFO_TEXT in i.value for i in at.info)
    assert any("剩下比例 =" in c.value and "樣本少" in c.value for c in at.caption)


def test_rain_rank_target_ratio_matches_direct_predict(network):
    import step5_prediction_model as model

    at = run_app()
    day = nearest_weekday_date(0).isoformat()  # 預設：星期一 08:00
    station_id = model.resolve_station(DEFAULT_STATION_NAME)
    dry = model.predict(station_id, day, 8, 0.0, 25.0)[0]
    wet = model.predict(station_id, day, 8, 5.0, 25.0)[0]
    shown = next(m.value for m in at.metric if m.label == "主站點借車剩下比例")
    assert shown == f"{wet / dry:.1%}"
    assert any(day in c.value for c in at.caption if "剩下比例 =" in c.value)

    at.toggle(key="rain_rank_table").set_value(True).run()
    assert not at.exception
    table = at.dataframe[-1].value
    assert len(table) == len(model.load_model()["baseline"])
    starred = table[table["★"] == "★"]
    assert len(starred) == 1
    assert starred["借車剩下比例"].iloc[0] == pytest.approx(wet / dry, rel=1e-12)


def test_rain_rank_model_unreadable_shows_info(network, monkeypatch):
    import step5_prediction_model as model

    def unreadable(*args, **kwargs):
        raise FileNotFoundError("測試：模型檔讀不到")

    monkeypatch.setattr(model, "_MODEL_CACHE", None)
    monkeypatch.setattr(model, "load_model", unreadable)
    at = run_app()
    assert_runs_cleanly(at)
    assert [s.value for s in at.subheader].count(RAIN_RANK_HEADER) == 1
    assert any(RAIN_RANK_INFO_TEXT in i.value for i in at.info), [i.value for i in at.info]
    labels = metric_labels(at)
    assert "主站點借車剩下比例" not in labels
    for label in ("☀️ 無下雨預計車況", "🌧️ 有下雨預計車況", "📊 晴雨車輛差異", "☀️ 晴天平均借車"):
        assert label in labels


# ---------------------------------------------------------------- 區塊六子區塊：現在車數 × 預測借還

PROJECTION_HEADING = "現在車數 × 預測借還：未來 12 小時車數推估"
LIVE_METRICS = {"目前可借車數", "目前可還空位", "總車位", "即時資料更新時間"}
PROJECTION_METRICS = {"預估最早沒車的時間", "預估最早滿站的時間", "12 小時後的估計車數"}
LIVE_FAIL_TEXT = "目前抓不到臺北市 YouBike 即時資料"
DEFAULT_STATION_ID = "500101022"


def fake_live_payload(bikes=8, slots=83, total=99, station_id=DEFAULT_STATION_ID):
    """假的臺北市 YouBike 2.0 即時資料：主站點一筆加上另一個站。"""
    return [
        {"sno": "500101001", "sna": "YouBike2.0_捷運科技大樓站", "infoTime": "2026-12-20 05:19:02",
         "Quantity": 28, "available_rent_bikes": 12, "available_return_bikes": 16, "act": "1"},
        {"sno": station_id, "sna": DEFAULT_STATION_NAME, "infoTime": "2026-12-20 05:19:02",
         "mday": "2026-12-20 05:19:02", "Quantity": total, "available_rent_bikes": bikes,
         "available_return_bikes": slots, "act": "1"},
    ]


def use_fake_network(monkeypatch, network, live_payload):
    """在 network fixture 之上再包一層：即時資料網址回傳 live_payload（None 代表失敗），其餘照 network 的規則。"""

    def urlopen(url, *args, **kwargs):
        target = url if isinstance(url, str) else url.full_url
        network.urls.append(target)
        if target == app.LIVE_URL and live_payload is not None:
            return FakeResponse(live_payload)
        if network.payload is not None and target.startswith(app.FORECAST_URL + "?"):
            return FakeResponse(network.payload)
        raise urllib.error.URLError("測試中禁止連網")

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


def test_live_projection_shows_metrics_with_fake_data(network, monkeypatch):
    network.payload = fake_forecast_payload()
    use_fake_network(monkeypatch, network, fake_live_payload())
    at = run_app()
    assert_runs_cleanly(at)
    assert [s.value for s in tab(at, TAB_NOW).subheader] == [f"{PROJECTION_HEADING} {TAG_LIVE}"]
    metrics = {m.label: m.value for m in at.metric}
    assert LIVE_METRICS | PROJECTION_METRICS <= set(metrics)
    assert metrics["目前可借車數"] == "8 台"
    assert metrics["目前可還空位"] == "83 格"
    assert metrics["總車位"] == "99 格"
    assert metrics["即時資料更新時間"] == "2026-12-20 05:19:02"
    assert metrics["12 小時後的估計車數"].endswith(" 台")
    captions = [c.value for c in at.caption]
    assert any("沒有考慮調度車補車或移車" in text and "沒有用歷史即時車數驗證過準確度" in text for text in captions)
    assert any("2026-12-20 05:19:02" in text and "Open-Meteo 天氣預報抓取時間" in text for text in captions)
    assert not any(LIVE_FAIL_TEXT in w.value for w in at.warning)
    assert len(at.dataframe) == 1  # 新增內容沒有多出 st.dataframe
    # 即時資料只抓一次，而且是固定網址（沒有任何查詢參數）。
    assert [url for url in network.urls if "youbike" in url] == [app.LIVE_URL]


def test_live_projection_empty_now_points_to_block_three(network, monkeypatch):
    network.payload = fake_forecast_payload()
    use_fake_network(monkeypatch, network, fake_live_payload(bikes=0, slots=99))
    at = run_app()
    assert_runs_cleanly(at)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["預估最早沒車的時間"] == "現在"
    assert any(f"「{TAB_NEARBY}」頁" in w.value and "沒車可借" in w.value for w in at.warning)
    # 白話結論：現在就沒車，用 🔴 的 st.warning 放在「現在去借還得到嗎」頁說明之後的第一個元素。
    first = list(tab(at, TAB_NOW).children.values())[1]
    assert first.value.startswith("**結論：** 現在只有 0 台車，已經借不到車") and first.icon == "🔴"


def test_live_data_failure_shows_warning_and_other_blocks_work(network, monkeypatch):
    network.payload = fake_forecast_payload()
    use_fake_network(monkeypatch, network, None)
    at = run_app()
    assert_runs_cleanly(at)
    assert any(LIVE_FAIL_TEXT in w.value for w in at.warning)
    labels = set(metric_labels(at))
    assert not (LIVE_METRICS | PROJECTION_METRICS) & labels
    # 區塊一、區塊五、區塊六的 48 小時預測與情境試算、區塊七照常顯示。
    assert FORECAST_METRICS <= labels
    for label in ("☀️ 無下雨預計車況", "📊 晴雨車輛差異", "☀️ 晴天平均借車", "情境預測借車", "主站點借車剩下比例"):
        assert label in labels
    assert len(at.dataframe) == 1


def test_live_data_without_station_shows_info(network, monkeypatch):
    network.payload = fake_forecast_payload()
    use_fake_network(monkeypatch, network, fake_live_payload(station_id="599999999"))
    at = run_app()
    assert_runs_cleanly(at)
    assert any("不在臺北市 YouBike 2.0 即時資料裡" in i.value for i in at.info)
    assert "目前可借車數" not in metric_labels(at)


def test_forecast_failure_skips_live_data(network, monkeypatch):
    use_fake_network(monkeypatch, network, fake_live_payload())
    at = run_app()
    assert_runs_cleanly(at)
    assert any("抓不到天氣預報" in i.value and "未來 12 小時車數" in i.value for i in at.info)
    assert not any("youbike" in url for url in network.urls)


def test_project_bike_counts_simple_numbers():
    """現在 14:20、5 台、總車位 10、每小時借 3 還 1：第一個小時只算 40/60。"""
    now = dt.datetime(2026, 12, 21, 14, 20)
    hours = [dt.datetime(2026, 12, 21, 14) + dt.timedelta(hours=i) for i in range(12)]
    frame = app.project_bike_counts(5, 10, now, hours, [3] * 12, [1] * 12)
    assert len(frame) == 12
    assert frame["fraction"].iloc[0] == pytest.approx(40 / 60)
    assert (frame["fraction"].iloc[1:] == 1).all()
    assert frame["rent"].iloc[0] == pytest.approx(2.0)
    assert frame["return"].iloc[0] == pytest.approx(2 / 3)
    expected = [5 - 4 / 3, 5 - 4 / 3 - 2] + [0.0] * 10
    assert list(frame["estimate"]) == pytest.approx(expected)
    # 不設上下限的累加：最後 = 5 − 2 × (40/60 + 11)
    assert frame["unclamped"].iloc[-1] == pytest.approx(5 - 2 * (2 / 3 + 11))
    assert frame["shortage"].iloc[2] == pytest.approx(1 / 3)
    assert frame["shortage"].iloc[-1] == pytest.approx(2 * (2 / 3 + 11) - 5)
    assert (frame["overflow"] == 0).all()
    assert frame["hour_start"].iloc[0] == pd_timestamp(now)
    assert frame["hour_end"].iloc[-1] == pd_timestamp(dt.datetime(2026, 12, 22, 2))

    summary = app.summarize_projection(frame, 5, 10)
    assert summary["empty"] == (pd_timestamp(dt.datetime(2026, 12, 21, 16)), pd_timestamp(dt.datetime(2026, 12, 21, 17)))
    assert summary["full"] is None
    assert summary["final"] == 0.0
    assert app.format_hit(summary["full"]) == "12 小時內不會"
    assert app.format_hit(summary["empty"]) == "12/21（一）16:00～17:00 之間"


def test_project_bike_counts_upper_bound_and_now():
    now = dt.datetime(2026, 12, 21, 14, 0)
    hours = [now + dt.timedelta(hours=i) for i in range(12)]
    frame = app.project_bike_counts(5, 10, now, hours, [1] * 12, [3] * 12)
    assert frame["fraction"].iloc[0] == 1.0  # 整點時第一個小時算滿
    assert list(frame["estimate"][:4]) == pytest.approx([7, 9, 10, 10])
    assert frame["estimate"].max() == 10
    assert frame["overflow"].iloc[-1] == pytest.approx(5 + 24 - 10)
    summary = app.summarize_projection(frame, 5, 10)
    assert summary["full"][0] == pd_timestamp(dt.datetime(2026, 12, 21, 16))  # 16:00 時 9 台、空位 1 格還不算滿；16:00～17:00 才滿
    assert summary["empty"] is None

    empty_now = app.summarize_projection(app.project_bike_counts(0, 10, now, hours, [1] * 12, [1] * 12), 0, 10)
    assert empty_now["empty"] == "now"
    assert app.format_hit("now") == "現在"


# ---------------------------------------------------------------- 分頁、總覽、調度統計


def test_every_tab_has_plain_language_intro(network, monkeypatch):
    network.payload = fake_forecast_payload()
    use_fake_network(monkeypatch, network, fake_live_payload())
    at = run_app()
    assert_runs_cleanly(at)
    for t in at.tabs:
        # 每頁開頭剛好一句說明（👀 開頭、只有一個句號而且在句尾）。
        intros = [m.value for m in t.markdown if m.value.startswith("👀 ")]
        assert len(intros) == 1, (t.label, intros)
        assert intros[0].count("。") == 1 and intros[0].endswith("。"), (t.label, intros)
        # 除了「總覽」，每個區塊標題都有「這裡在看什麼」：收在標題旁的 help 提示裡，不能是空的。
        if t.label != TAB_OVERVIEW:
            for header in t.subheader:
                assert header.proto.help.strip(), (t.label, header.value)
    # 每張圖都用圖表標題說明怎麼讀：歷史 2 張、現在去借還得到嗎 1 張、未來兩天 2 張、下雨影響 2 張。
    charts = [json.loads(el.proto.spec) for el in at.get("plotly_chart")]
    assert len(charts) >= 7, len(charts)
    for chart in charts:
        title = chart["layout"].get("title", {})
        assert (title.get("text") if isinstance(title, dict) else title).strip(), chart["layout"]
    # 地圖：顏色代表什麼寫在地圖上方的說明列（含沒資料的灰色）。
    assert any("🟢≥30%" in c.value and "🔴<12%" in c.value and "無資料" in c.value for c in tab(at, TAB_NEARBY).caption)
    # 側邊欄：三個步驟、每個選項都有 help。
    sidebar_md = [m.value for m in at.sidebar.markdown]
    for step in ("① 選站點", "② 選時間", "③ 顯示選項"):
        assert any(step in text for text in sidebar_md), sidebar_md
    widgets = list(at.sidebar.text_input) + list(at.sidebar.selectbox) + list(at.sidebar.select_slider) + list(at.sidebar.radio)
    assert len(widgets) == 6
    assert all(w.help for w in widgets), [w.label for w in widgets if not w.help]


def test_overview_numbers_match_detail_tabs(network, monkeypatch):
    import step5_prediction_model as model

    network.payload = fake_forecast_payload()
    use_fake_network(monkeypatch, network, fake_live_payload(bikes=8, slots=83, total=99))
    before = dt.datetime.now(app.TAIPEI_TZ).replace(tzinfo=None)
    at = run_app()
    after = dt.datetime.now(app.TAIPEI_TZ).replace(tzinfo=None)
    assert_runs_cleanly(at)
    overview = {m.label: m.value for m in tab(at, TAB_OVERVIEW).metric}
    forecast = {m.label: m.value for m in tab(at, TAB_NOW).metric}
    rain = {m.label: m.value for m in tab(at, TAB_RAIN).metric}
    assert set(overview) == {
        "現在可借車數（即時）", "未來 12 小時會沒車嗎", "未來 12 小時會滿站嗎",
        "今天預測借車最多的時段", "下雨時借車剩下", "今天是哪個期間",
    }
    assert overview["現在可借車數（即時）"] == forecast["目前可借車數"] == "8 台"
    assert overview["未來 12 小時會沒車嗎"] == forecast["預估最早沒車的時間"]
    assert overview["未來 12 小時會滿站嗎"] == forecast["預估最早滿站的時間"]
    assert overview["下雨時借車剩下"] == rain["主站點借車剩下比例"]
    # 每個數字旁邊都寫了「詳細請看哪一頁」，而且指到的分頁真的存在。
    captions = [c.value for c in tab(at, TAB_OVERVIEW).caption]
    assert len(captions) == 6
    for text in captions:
        assert any(f"詳細請看「{label}」頁" in text for label in TAB_LABELS[1:]), text

    # 下雨比例再跟模型直接算一次（預設星期一 08:00）。
    day = nearest_weekday_date(0).isoformat()
    station_id = model.resolve_station(DEFAULT_STATION_NAME)
    ratio = model.predict(station_id, day, 8, 5.0, 25.0)[0] / model.predict(station_id, day, 8, 0.0, 25.0)[0]
    assert overview["下雨時借車剩下"] == f"{ratio:.1%}"

    # 今天預測借車最多的時段：在假的預報上，從現在這個小時到 23 點逐小時用模型算一次（執行中跨小時就不比）。
    if before.date() == after.date() and before.hour == after.hour:
        payload = network.payload["hourly"]
        hours = []
        for text, rain_mm, temp in zip(payload["time"], payload["precipitation"], payload["temperature_2m"]):
            moment = dt.datetime.fromisoformat(text)
            if moment.date() == before.date() and moment.hour >= before.hour:
                hours.append((model.predict(station_id, moment.date().isoformat(), moment.hour, rain_mm, temp)[0], moment))
        best = max(hours, key=lambda item: item[0])  # 同分時 max 取第一個，與 idxmax 相同
        assert overview["今天預測借車最多的時段"] == f"{best[1]:%H}:00～{best[1]:%H}:59"

    # 今天是哪個期間：測試裡自己寫死上課期間的日期範圍。
    today = after.date()
    if any(start <= today <= end for start, end in SCHOOL_RANGES):
        assert overview["今天是哪個期間"] == "上課期間"


def test_overview_shows_dash_when_forecast_and_live_unavailable(network):
    at = run_app()
    assert_runs_cleanly(at)
    overview = {m.label: m.value for m in tab(at, TAB_OVERVIEW).metric}
    for label in ("現在可借車數（即時）", "未來 12 小時會沒車嗎", "未來 12 小時會滿站嗎", "今天預測借車最多的時段"):
        assert overview[label] == "—", label
    captions = [c.value for c in tab(at, TAB_OVERVIEW).caption]
    assert any("抓不到天氣預報" in text for text in captions), captions
    # 下雨影響不需要網路，總覽照樣顯示數字。
    assert overview["下雨時借車剩下"] == {m.label: m.value for m in tab(at, TAB_RAIN).metric}["主站點借車剩下比例"]
    assert not any("youbike" in url for url in network.urls)


def make_live_db(path, hours_span, with_events):
    """假的收集器資料庫：兩站、每小時一筆快照；with_events 時寫入 3 筆疑似調度。"""
    import sqlite3

    import step6_live_collector as lc

    conn = sqlite3.connect(path)
    lc.ensure_tables(conn)
    start = dt.datetime(2026, 12, 1, 0, 0)  # 2026-12-01 是星期二
    rows = []
    for i in range(hours_span + 1):
        moment = (start + dt.timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S")
        for sid in (DEFAULT_STATION_ID, "500101001"):
            rows.append((sid, moment, moment, moment, 5, 20, 25, 1))
    conn.executemany("INSERT INTO live_snapshot VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    if with_events:
        conn.executemany(
            "INSERT INTO restock_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (DEFAULT_STATION_ID, "2026-12-01 06:05:00", "2026-12-01 06:10:00", 8, lc.EVENT_RESTOCK, 5, 0.5, 5, "測試"),
                (DEFAULT_STATION_ID, "2026-12-08 06:10:00", "2026-12-08 06:15:00", 7, lc.EVENT_RESTOCK, 5, 0.5, 5, "測試"),
                ("500101001", "2026-12-02 16:00:00", "2026-12-02 16:05:00", -6, lc.EVENT_REMOVE, 5, 0.5, 5, "測試"),
            ],
        )
    conn.commit()
    conn.close()
    return path


def test_restock_tab_without_any_data(network, monkeypatch, scratch_dir):
    import step6_live_collector as lc

    monkeypatch.setattr(lc, "DB_PATH", scratch_dir / "missing.db")  # 檔案不存在
    monkeypatch.setattr(lc, "LIVE_CSV_DIR", scratch_dir / "no_live_csv")  # 也不讀專案的 data/live/*.csv
    at = run_app()
    assert_runs_cleanly(at)
    restock = tab(at, TAB_RESTOCK)
    infos = [i.value for i in restock.info]
    assert any("還沒有任何即時快照" in text for text in infos), infos
    assert any("目前沒有偵測到疑似調度事件" in text for text in infos), infos
    assert any("資料不夠" in text and "先不統計" in text for text in infos), infos
    assert not (scratch_dir / "missing.db").exists()  # 唯讀：不會建立資料庫
    assert any("06:00" in m.value and "16:00" in m.value for m in restock.markdown)
    assert len(at.dataframe) == 1 and len(at.table) == 0


def test_restock_tab_with_less_than_24_hours(network, monkeypatch, scratch_dir):
    import step6_live_collector as lc

    monkeypatch.setattr(lc, "DB_PATH", make_live_db(scratch_dir / "short.db", 5, with_events=True))
    monkeypatch.setattr(lc, "LIVE_CSV_DIR", scratch_dir / "no_live_csv")  # 也不讀專案的 data/live/*.csv
    at = run_app()
    assert_runs_cleanly(at)
    restock = tab(at, TAB_RESTOCK)
    metrics = {m.label: m.value for m in restock.metric}
    assert metrics["已收集時間"] == "約 5.0 小時"
    assert metrics["快照筆數"] == "12 筆"
    assert any("資料不夠" in w.value and "24 小時" in w.value for w in restock.warning)
    assert any("先不統計" in i.value for i in restock.info)
    assert len(at.table) == 0  # 不到 24 小時不算每站常見時段


def test_restock_tab_with_fake_data(network, monkeypatch, scratch_dir):
    import step6_live_collector as lc

    path = make_live_db(scratch_dir / "live.db", 8 * 24 - 1, with_events=True)  # 12/01 00:00～12/08 23:00，8 天
    monkeypatch.setattr(lc, "DB_PATH", path)
    monkeypatch.setattr(lc, "LIVE_CSV_DIR", scratch_dir / "no_live_csv")  # 也不讀專案的 data/live/*.csv
    at = run_app()
    assert_runs_cleanly(at)
    restock = tab(at, TAB_RESTOCK)
    metrics = {m.label: m.value for m in restock.metric}
    assert metrics["已收集時間"] == "約 191.0 小時"
    assert metrics["快照筆數"] == f"{8 * 24 * 2:,} 筆"
    assert metrics["收集站數"] == "2 站"
    assert metrics["涵蓋日期"] == "8 天"
    assert metrics["疑似補車"] == "2 次"
    assert metrics["疑似移車"] == "1 次"
    assert metrics["主站點的疑似調度"] == "2 次"
    assert not restock.warning  # 超過 24 小時、7 天：不顯示資料不夠
    ranking = at.table[0].value
    assert list(ranking["合計（次）"]) == [2, 1]
    assert ranking["站名"].iloc[0] == DEFAULT_STATION_NAME.replace("YouBike2.0_", "")
    assert any("有 3 筆的開始時間落在這四個時段" in c.value for c in restock.caption)
    # 每天平均：主站點星期二 06:00 有 2 次，收集到 2 個星期二 → 1.0 次／天。
    grid = app.restock_grid(lc.load_restock_stats(path), per_day=True)
    assert grid[1][app.TIME_SLOTS.index("06:00")] == pytest.approx(1.0)
    assert sum(map(sum, grid)) == pytest.approx(1.0 + 1.0)  # 星期三 16:00：1 次 ÷ 1 個星期三

    assert len(at.dataframe) == 1  # 事件列表預設收起
    at.toggle(key="restock_event_table").set_value(True).run()
    assert not at.exception, [e.value for e in at.exception]
    events = at.dataframe[-1].value
    assert len(events) == 3
    assert list(events["開始"]) == ["2026-12-08 06:10:00", "2026-12-02 16:00:00", "2026-12-01 06:05:00"]


def plot_values(value):
    """plotly 圖的資料：可能是一般 list，也可能是 {"dtype", "bdata"}（base64 編碼的陣列）。"""
    import base64

    import numpy as np

    if isinstance(value, dict) and "bdata" in value:
        return np.frombuffer(base64.b64decode(value["bdata"]), dtype=value["dtype"]).tolist()
    return list(value)


def test_now_and_forecast_tabs_plain_language(network, monkeypatch):
    import pandas as pd

    network.payload = fake_forecast_payload()
    use_fake_network(monkeypatch, network, fake_live_payload())
    at = run_app()
    assert_runs_cleanly(at)

    # 「現在去借還得到嗎」：頁面說明之後第一個元素就是白話結論，總覽頁也顯示同一句。
    now_tab = tab(at, TAB_NOW)
    children = list(now_tab.children.values())
    assert children[0].value.startswith("👀 ")  # 頁面開頭的一句說明
    assert children[1].value.startswith("**結論：** 現在有 8 台車，")
    overview = tab(at, TAB_OVERVIEW)
    alerts = [a.value for a in list(overview.success) + list(overview.warning) + list(overview.error)]
    assert alerts == [children[1].value]

    # 「未來兩天好借好還嗎」：原本的三個指標都在 expander 裡。
    forecast = tab(at, TAB_FORECAST)
    detail = next(e for e in forecast.expander if e.label == app.FLOW_DETAIL_EXPANDER)
    assert {m.label for m in detail.metric} == FORECAST_METRICS
    # 主圖每根長條 = 詳細圖同一小時的「預測還車 − 預測借車」，48 小時都有。
    charts = [json.loads(el.proto.spec) for el in forecast.get("plotly_chart")]
    assert len(charts) == 2
    bars = {}
    for trace in charts[0]["data"]:
        if trace.get("type") == "bar":
            bars.update({pd.Timestamp(x): y for x, y in zip(plot_values(trace["x"]), plot_values(trace["y"]))})
    lines = {
        trace["name"]: {pd.Timestamp(x): y for x, y in zip(plot_values(trace["x"]), plot_values(trace["y"]))}
        for trace in charts[1]["data"]
        if trace.get("type") == "scatter"
    }
    rent, ret = lines["預測借車"], lines["預測還車"]
    assert len(rent) == 48
    for moment in rent:
        assert bars.get(moment, 0.0) == pytest.approx(ret[moment] - rent[moment], abs=1e-9), moment
    # 白話重點：用畫面上的數字照同一個規則重挑一次，每一段文字都出現在頁面上，而且段數一樣。
    hourly = network.payload["hourly"]
    window = pd.DataFrame(
        {
            "time": list(rent),
            "rent": list(rent.values()),
            "return": [ret[m] for m in rent],
            "precipitation": [hourly["precipitation"][hourly["time"].index(f"{m:%Y-%m-%dT%H:%M}")] for m in rent],
        }
    )
    today = dt.datetime.now(app.TAIPEI_TZ).date()
    expected = [app.flow_highlight_text(span, today) for span in app.pick_flow_highlights(window)]
    shown = [m.value for m in forecast.markdown if m.value.startswith("- 🔻") or m.value.startswith("- 🔺")]
    assert len(shown) == 1
    # 長的文字版收在 expander 裡；圖上方只留一行總結。
    text_box = next(e for e in forecast.expander if e.label == app.FLOW_TEXT_EXPANDER)
    assert [m.value for m in text_box.markdown if m.value.startswith("- ")] == shown
    assert any(m.value == app.flow_summary_line(app.pick_flow_highlights(window), today) for m in forecast.markdown)
    assert shown[0].count("\n") + 1 == len(expected) >= 1
    for text in expected:
        assert text in shown[0]
    assert any(c.value == app.FLOW_RULE_TEXT for c in forecast.caption)


def pd_timestamp(value):
    import pandas as pd

    return pd.Timestamp(value)


# ---------------------------------------------------------------- 時間軸圖傳給前端的格式


def first_trace_with_x(spec):
    """模仿 plotly.js 決定 x 軸型別的方式：拿 x 軸上第一條 x 不是空陣列的線。"""
    return next(trace for trace in spec["data"] if len(plot_values(trace.get("x") or [])) > 0)


def date_values(values):
    """x 值必須全部是日期時間字串（不能是數字、不能是 None），回傳 pd.Timestamp 清單。"""
    import pandas as pd

    assert values, "x 是空的"
    assert all(isinstance(v, str) for v in values), values[:5]
    return [pd.Timestamp(v) for v in values]


def assert_date_axis(spec):
    """時間軸圖：x 軸明確指定為 date，而且 plotly.js 判斷型別時看到的第一條線，x 也全部是日期時間。

    只檢查 x 值本身抓不到「圖例用的 x = [None] 線排第一條、整張圖被當成數字軸」的問題，所以兩件事都要檢查。
    """
    assert spec["layout"].get("xaxis", {}).get("type") == "date", spec["layout"].get("xaxis")
    date_values(plot_values(first_trace_with_x(spec)["x"]))


def test_time_axis_charts_send_dates_to_frontend(network, monkeypatch):
    import math

    import pandas as pd

    network.payload = fake_forecast_payload()
    use_fake_network(monkeypatch, network, fake_live_payload())
    at = run_app()
    assert_runs_cleanly(at)

    # 「未來兩天好借好還嗎」：淨流量圖（第一張）與詳細借還圖（第二張）
    net_spec, detail_spec = [json.loads(el.proto.spec) for el in tab(at, TAB_FORECAST).get("plotly_chart")]
    assert_date_axis(net_spec)
    bars = [trace for trace in net_spec["data"] if trace.get("type") == "bar"]
    xs = [x for trace in bars for x in date_values(plot_values(trace["x"]))]
    ys = [y for trace in bars for y in plot_values(trace["y"])]
    assert len(xs) == len(ys) == 48
    assert all(y is not None and math.isfinite(y) for y in ys)
    assert any(y != 0 for y in ys)
    hours = sorted(xs)
    assert len(set(hours)) == 48
    assert all(b - a == pd.Timedelta(hours=1) for a, b in zip(hours, hours[1:]))
    # 每條有 x 的線都是日期時間（包含圖例用的「下雨」方塊）。
    for trace in net_spec["data"]:
        date_values(plot_values(trace.get("x") or []))

    assert_date_axis(detail_spec)
    for trace in detail_spec["data"]:
        assert len(date_values(plot_values(trace["x"]))) == len(plot_values(trace["y"])) == 48
    assert [x for x in date_values(plot_values(detail_spec["data"][0]["x"]))] == hours

    # 重點時段標在淨流量圖上：每一段一個「難借／難還」標籤 + 一塊底色，數字與規則挑出來的一致。
    lines = {
        trace["name"]: dict(zip(date_values(plot_values(trace["x"])), plot_values(trace["y"])))
        for trace in detail_spec["data"]
        if trace.get("type") == "scatter"
    }
    rent, ret = lines["預測借車"], lines["預測還車"]
    hourly = network.payload["hourly"]
    window = pd.DataFrame(
        {
            "time": hours,
            "rent": [rent[m] for m in hours],
            "return": [ret[m] for m in hours],
            "precipitation": [hourly["precipitation"][hourly["time"].index(f"{m:%Y-%m-%dT%H:%M}")] for m in hours],
        }
    )
    spans = app.pick_flow_highlights(window)
    assert spans
    notes = [a["text"] for a in net_spec["layout"].get("annotations", []) if "難借" in a["text"] or "難還" in a["text"]]
    assert len(notes) == len(spans)
    for span, text in zip(spans, notes):
        assert app.FLOW_SPAN_LABELS[span["kind"]] in text
        assert f"{span['total']:+.1f}" in text
        assert f"{span['start']:%m/%d %H}:00" in text
    shaded = {
        (pd.Timestamp(s["x0"]), pd.Timestamp(s["x1"]))
        for s in net_spec["layout"].get("shapes", [])
        if s.get("type") == "rect"
    }
    assert {(span["start"], span["end"]) for span in spans} <= shaded

    # 「現在去借還得到嗎」：12 小時推估圖
    (projection_spec,) = [json.loads(el.proto.spec) for el in tab(at, TAB_NOW).get("plotly_chart")]
    assert_date_axis(projection_spec)
    counts = {trace["name"]: len(date_values(plot_values(trace["x"]))) for trace in projection_spec["data"]}
    assert counts == {"預測借車（該小時）": 12, "預測還車（該小時）": 12, "估計車數": 13}
    for trace in projection_spec["data"]:
        assert len(plot_values(trace["y"])) == len(plot_values(trace["x"]))


# ---------------------------------------------------------------- 調度統計：用租借紀錄推估需要調度


def independent_daily_net(ro_db, station_id, weekend, ranges):
    """不用 strftime、不呼叫 restock_need：每天加總「借車 − 還車」，在 Python 依 date.weekday() 與日期範圍篩選。"""
    rows = ro_db.execute(
        "SELECT obs_date, SUM(rent_count) - SUM(return_count) FROM trip_flow WHERE station_id = ? GROUP BY obs_date",
        (station_id,),
    ).fetchall()
    values = [
        net
        for day, net in rows
        if (dt.date.fromisoformat(day).weekday() >= 5) == weekend
        and any(start <= dt.date.fromisoformat(day) <= end for start, end in ranges)
    ]
    assert values, "獨立計算沒有樣本"
    return sum(values) / len(values), len(values)


def independent_curve_extremes(ro_db, station_id, weekend, ranges):
    """獨立算一天內累積「還車 − 借車」平均曲線的最低、最高點（0～24，同值取最早）。"""
    rows = ro_db.execute(
        "SELECT obs_date, hour, return_count - rent_count FROM trip_flow WHERE station_id = ?", (station_id,)
    ).fetchall()
    per_day: dict[str, list[float]] = {}
    for day, hour, flow in rows:
        date = dt.date.fromisoformat(day)
        if (date.weekday() >= 5) == weekend and any(start <= date <= end for start, end in ranges):
            per_day.setdefault(day, [0.0] * 24)[hour] += flow
    curve = [0.0] * 25
    for flows in per_day.values():
        total = 0.0
        for hour, flow in enumerate(flows):
            total += flow
            curve[hour + 1] += total / len(per_day)
    low = min(range(25), key=lambda i: (curve[i], i))
    high = min(range(25), key=lambda i: (-curve[i], i))
    return low, high


def restock_metrics(at):
    return {m.label: m.value for m in tab(at, TAB_RESTOCK).metric}


def check_need_metrics(metrics, ro_db, station_id, weekend):
    mean, days = independent_daily_net(ro_db, station_id, weekend, SCHOOL_RANGES)
    label = "每天平均要補車" if mean >= 0 else "每天平均要移走"
    assert metrics[label] == f"{abs(mean):.1f} 台"
    assert metrics["樣本天數"] == f"{days} 天"
    low, high = independent_curve_extremes(ro_db, station_id, weekend, SCHOOL_RANGES)
    assert metrics["最需要補車的時間"] == f"{low:02d}:00"
    assert metrics["最需要移車的時間"] == f"{high:02d}:00"


def test_restock_need_default_station_matches_independent_sql(ro_db, network):
    station_id = station_id_of(ro_db, DEFAULT_STATION_NAME)
    at = run_app()
    assert_runs_cleanly(at)
    restock = tab(at, TAB_RESTOCK)
    # 預設：平日、上課期間
    assert at.radio(key="restock_day_type").value == "平日"
    assert at.radio(key="restock_period").value == "上課期間"
    check_need_metrics(restock_metrics(at), ro_db, station_id, weekend=False)
    # 主站點曲線 1 張 + 排行 2 張；每張圖都有標題，排行長條上直接標數字。
    charts = [json.loads(el.proto.spec) for el in restock.get("plotly_chart")]
    assert len(charts) == 3
    curve_notes = [a["text"] for a in charts[0]["layout"].get("annotations", [])]
    assert any("最需要補車" in text for text in curve_notes) and any("最需要移車" in text for text in curve_notes)
    for chart in charts[1:]:
        bars = chart["data"][0]
        assert bars["type"] == "bar" and len(bars["text"]) == len(plot_values(bars["y"])) == 10
        assert all("台／天" in text and "%" in text for text in bars["text"])
    assert any("不是官方調度紀錄" in c.value for c in restock.caption)

    # 切到週末：數字改用週末的天數重算，不混平日。
    at.radio(key="restock_day_type").set_value("週末").run()
    assert not at.exception, [e.value for e in at.exception]
    check_need_metrics(restock_metrics(at), ro_db, station_id, weekend=True)


def test_restock_need_wenzhou_without_trip_records(network):
    at = run_app(WENZHOU)
    assert_runs_cleanly(at, WENZHOU)
    restock = tab(at, TAB_RESTOCK)
    infos = [i.value for i in restock.info]
    assert any("沒有借還資料，無法推估" in text for text in infos), infos
    labels = {m.label for m in restock.metric}
    assert not labels & {"每天平均要補車", "每天平均要移走", "最需要補車的時間", "樣本天數"}
    assert len(restock.get("plotly_chart")) == 2  # 主站點沒有曲線，全部站點排行照常顯示


def test_restock_need_works_without_live_snapshots(ro_db, network, monkeypatch, scratch_dir):
    import step6_live_collector as lc

    monkeypatch.setattr(lc, "DB_PATH", scratch_dir / "missing.db")  # 沒有收集器的資料庫
    monkeypatch.setattr(lc, "LIVE_CSV_DIR", scratch_dir / "no_live_csv")  # 也不讀專案的 data/live/*.csv
    at = run_app()
    assert_runs_cleanly(at)
    restock = tab(at, TAB_RESTOCK)
    assert any("還沒有任何即時快照" in i.value for i in restock.info)
    check_need_metrics(restock_metrics(at), ro_db, station_id_of(ro_db, DEFAULT_STATION_NAME), weekend=False)
    assert not (scratch_dir / "missing.db").exists()
