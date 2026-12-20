"""放上網路用的版本：web_data.db、CSV 收集模式、從 CSV 讀即時快照、臺灣時間。全部不連網。"""

from __future__ import annotations

import csv
import datetime as dt
import re
import sqlite3
from pathlib import Path
from unittest import mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app
import app_config
import step6_live_collector as lc
from conftest import APP_PATH, DB_PATH, ROOT
from test_app import TAB_LABELS, TAB_OVERVIEW, TAB_RESTOCK, assert_runs_cleanly, fake_forecast_payload, tab

WEB_DB = ROOT / "web_data.db"
STATION_A = "900000001"   # 安靜小站
STATION_B = "900000002"   # 熱門站
OUTSIDE = "999999999"

needs_web_db = pytest.mark.skipif(
    not WEB_DB.exists(), reason="還沒有 web_data.db：先執行 python tools/build_web_db.py"
)


def utc(*args) -> mock._patch:
    """把 app_config 的「現在 UTC 時間」固定成指定時刻（模擬系統時區是 UTC 的雲端主機）。"""
    moment = dt.datetime(*args, tzinfo=dt.timezone.utc)
    return mock.patch.object(app_config, "_utc_now", lambda: moment)


# ---------------------------------------------------------------- 時區

def test_taipei_time_on_utc_host():
    # UTC 2026-12-20 16:30 = 臺灣 2026-12-21 00:30（星期一）；UTC 主機的日期還是 12/20（星期日）。
    with utc(2026, 12, 20, 16, 30):
        assert app_config.taipei_now() == dt.datetime(2026, 12, 21, 0, 30)
        assert app_config.taipei_today() == dt.date(2026, 12, 21)
        assert app_config.taipei_today().weekday() == 0
        # 依今天找最近的星期日：臺灣是星期一，最近的星期日是前一天 12/20。
        assert app.nearest_date_for_weekday(6) == dt.date(2026, 12, 20)
        assert app.nearest_date_for_weekday(0) == dt.date(2026, 12, 21)
    assert str(app_config.TAIPEI_TZ) == "Asia/Taipei"
    assert app.TAIPEI_TZ is app_config.TAIPEI_TZ


def test_no_naive_now_left_in_project():
    """專案裡不再有不帶時區的 datetime.now()／date.today()（只能經過 app_config）。"""
    pattern = re.compile(r"datetime\.now\(\s*\)|date\.today\(\s*\)|\.now\(\)\.astimezone\(\)")
    offenders = []
    for path in [*ROOT.glob("*.py"), *ROOT.glob("tools/*.py")]:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line) and "不要用" not in line:
                offenders.append(f"{path.name}:{number}: {line.strip()}")
    assert not offenders, offenders


def test_app_uses_taipei_date_on_utc_host(monkeypatch):
    """UTC 12/27 16:30 在臺灣已經是 12/28（寒假第一天）；總覽的「今天是哪個期間」要看臺灣日期。"""
    monkeypatch.setattr(lc, "LIVE_CSV_DIR", ROOT / "tests" / "no_such_dir")
    st.cache_data.clear()
    with utc(2026, 12, 27, 16, 30), mock.patch("urllib.request.urlopen", side_effect=OSError("測試中禁止連網")):
        at = AppTest.from_file(str(APP_PATH), default_timeout=120)
        at.run()
    st.cache_data.clear()
    assert not at.exception, [e.value for e in at.exception]
    overview = {m.label: m.value for m in tab(at, TAB_OVERVIEW).metric}
    assert overview["今天是哪個期間"] == "寒假"


def test_collect_once_db_mode_uses_taipei_time(scratch_dir):
    path = make_station_db(scratch_dir / "s.db")
    payload = [record(STATION_A, "2026-12-21 00:29:00", 3, 27)]
    with utc(2026, 12, 20, 16, 30):
        lc.collect_once(path, fetcher=lambda: payload)
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT fetched_at FROM live_snapshot").fetchone()[0] == "2026-12-21 00:30:00"


# ---------------------------------------------------------------- 讀取順序

def test_resolve_db_path_order(monkeypatch, scratch_dir):
    monkeypatch.delenv(app_config.DB_ENV_VAR, raising=False)
    assert app_config.resolve_db_path() == (DB_PATH if DB_PATH.exists() else WEB_DB)
    monkeypatch.setattr(app_config, "LOCAL_DB_PATH", scratch_dir / "ntu_youbike.db")  # 雲端：沒有完整資料庫
    assert app_config.resolve_db_path() == app_config.WEB_DB_PATH
    monkeypatch.setenv(app_config.DB_ENV_VAR, str(scratch_dir / "other.db"))
    assert app_config.resolve_db_path() == scratch_dir / "other.db"
    monkeypatch.setenv(app_config.DB_ENV_VAR, "web_data.db")  # 相對路徑以專案資料夾為準
    assert app_config.resolve_db_path() == ROOT / "web_data.db"


# ---------------------------------------------------------------- web_data.db

@needs_web_db
def test_web_db_is_small_and_has_no_raw_station_status():
    assert WEB_DB.stat().st_size < 50_000_000
    with sqlite3.connect(f"{WEB_DB.as_uri()}?mode=ro", uri=True) as conn:
        tables = app.table_names(conn)
    assert {"web_meta", "web_slot_summary", "web_stations", "web_curve", "web_station_names",
            "trip_flow", "weather_hourly"} <= tables
    assert not tables & {"station_status", "live_snapshot", "restock_events"}


@needs_web_db
def test_web_db_trip_flow_is_complete(ro_db):
    """trip_flow 每一列都保留：筆數與借還總數和完整資料庫一樣。"""
    query = "SELECT COUNT(*), SUM(rent_count), SUM(return_count), COUNT(DISTINCT station_id) FROM trip_flow"
    with sqlite3.connect(f"{WEB_DB.as_uri()}?mode=ro", uri=True) as web:
        assert web.execute(query).fetchone() == ro_db.execute(query).fetchone()
        assert web.execute("SELECT COUNT(*) FROM weather_hourly").fetchone() == ro_db.execute(
            "SELECT COUNT(*) FROM weather_hourly").fetchone()


def screen(at: AppTest) -> dict:
    """畫面上看得到的數字與文字（各分頁的 metric、caption、markdown、info、warning、表格）。"""
    out = {}
    for label in TAB_LABELS:
        part = tab(at, label)
        out[label] = {
            "metric": [(m.label, m.value) for m in part.metric],
            "caption": [c.value for c in part.caption],
            "markdown": [m.value for m in part.markdown],
            "info": [i.value for i in part.info],
            "warning": [w.value for w in part.warning],
        }
    # to_json：NaN 也能比較（NaN != NaN）
    out["dataframe"] = [d.value.to_json(force_ascii=False) for d in at.dataframe]
    out["table"] = [t.value.to_json(force_ascii=False) for t in at.table]
    return out


@needs_web_db
def test_app_with_only_web_db_matches_full_db(monkeypatch, scratch_dir):
    """只有 web_data.db 時 app 正常，而且畫面上的數字跟用 ntu_youbike.db 時一樣。

    兩次都不給即時快照（完整資料庫的 live_snapshot 會一直變多），即時快照另外測。
    """
    empty_csv = scratch_dir / "no_csv"
    missing = scratch_dir / "missing.db"
    moment = app_config._utc_now()  # 兩次執行用同一個「現在」，畫面上的時間才會一樣
    with mock.patch.object(app_config, "_utc_now", lambda: moment):
        full = run_with_db(monkeypatch, DB_PATH, missing, empty_csv)
        web = run_with_db(monkeypatch, WEB_DB, missing, empty_csv)
    assert_runs_cleanly(full)
    assert_runs_cleanly(web)
    full_screen, web_screen = screen(full), screen(web)
    for key in full_screen:
        assert web_screen[key] == full_screen[key], key
    # 真的有用到資料：歷史晴雨、真實借還、調度推估、模型準確度的數字都在畫面上。
    labels = {label for label, _ in web_screen["☀️ 歷史晴雨比較"]["metric"]}
    assert {"☀️ 無下雨預計車況", "☀️ 晴天平均借車"} <= labels
    restock_labels = {label for label, _ in web_screen[TAB_RESTOCK]["metric"]}
    assert {"最需要補車的時間", "樣本天數"} <= restock_labels
    assert any("322,680" in text for text in web_screen["☀️ 歷史晴雨比較"]["caption"])


def run_with_db(monkeypatch, db_path: Path, live_db: Path, csv_dir: Path) -> AppTest:
    monkeypatch.setenv(app_config.DB_ENV_VAR, str(db_path))
    monkeypatch.setattr(lc, "DB_PATH", live_db)
    monkeypatch.setattr(lc, "LIVE_CSV_DIR", csv_dir)
    st.cache_data.clear()
    payload = fake_forecast_payload()
    from test_app import FakeResponse

    def urlopen(url, *args, **kwargs):
        target = url if isinstance(url, str) else url.full_url
        if target.startswith(app.FORECAST_URL + "?"):
            return FakeResponse(payload)
        raise OSError("測試中禁止連網")

    with mock.patch("urllib.request.urlopen", urlopen):
        at = AppTest.from_file(str(APP_PATH), default_timeout=120)
        at.run()
    st.cache_data.clear()
    return at


# ---------------------------------------------------------------- CSV 收集模式

def make_station_db(path: Path, web: bool = False) -> Path:
    """站點清單 + 正常借還量的小資料庫；web=True 時做成 web_data.db 的樣子（沒有 station_status）。"""
    conn = sqlite3.connect(path)
    if web:
        conn.execute("CREATE TABLE web_station_names (station_id TEXT PRIMARY KEY, station_name TEXT)")
        conn.executemany("INSERT INTO web_station_names VALUES (?, ?)", [(STATION_A, "測試小站"), (STATION_B, "測試熱門站")])
        conn.execute("CREATE TABLE trip_flow (station_id TEXT, obs_date TEXT, hour INTEGER, rent_count INTEGER, return_count INTEGER)")
        flows = [(sid, f"2026-02-{d:02d}", h, n, n) for d in range(1, 29) for h in range(24)
                 for sid, n in ((STATION_A, 1), (STATION_B, 60))]
        conn.executemany("INSERT INTO trip_flow VALUES (?, ?, ?, ?, ?)", flows)
    else:
        conn.execute("CREATE TABLE station_status (station_id TEXT, station_name TEXT, scraped_at TEXT)")
        conn.executemany("INSERT INTO station_status VALUES (?, ?, '2026-01-01 00:00:00')",
                         [(STATION_A, "測試小站"), (STATION_B, "測試熱門站")])
    conn.commit()
    conn.close()
    return path


def record(sno, info_time, bikes, slots, total=30, act="1"):
    return {
        "sno": sno, "sna": "x", "infoTime": info_time, "mday": info_time,
        "srcUpdateTime": "2026-12-21 00:29:30", "available_rent_bikes": bikes,
        "available_return_bikes": slots, "Quantity": total, "act": act,
    }


def read_csv_rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


@pytest.mark.parametrize("web", [False, True])
def test_collect_csv_format_and_dedupe(scratch_dir, web):
    db = make_station_db(scratch_dir / "stations.db", web=web)
    before = db.read_bytes()
    out = scratch_dir / "live"
    payload = [
        record(STATION_A, "2026-12-21 00:29:00", 3, 27),
        record(STATION_B, "2026-12-21 00:28:00", 10, 20),
        record(OUTSIDE, "2026-12-21 00:29:00", 5, 5),
    ]
    with utc(2026, 12, 20, 16, 30):  # 臺灣 12/21 00:30 → 檔名用臺灣日期
        assert lc.collect_once_csv(out, db, fetcher=lambda: payload) == (2, 2, out / "2026-12-21.csv")
        assert lc.collect_once_csv(out, db, fetcher=lambda: payload)[:2] == (2, 0)  # 同資料時間不重複
    payload[0] = record(STATION_A, "2026-12-21 00:34:00", 4, 26)
    with utc(2026, 12, 20, 16, 35):
        assert lc.collect_once_csv(out, db, fetcher=lambda: payload)[:2] == (2, 1)
    assert [p.name for p in out.iterdir()] == ["2026-12-21.csv"]
    rows = read_csv_rows(out / "2026-12-21.csv")
    assert rows[0] == lc.LIVE_COLUMNS
    assert rows[0] == ["station_id", "info_time", "src_update_time", "fetched_at",
                       "available_bikes", "available_slots", "total_capacity", "active"]
    assert rows[1:] == [
        [STATION_A, "2026-12-21 00:29:00", "2026-12-21 00:29:30", "2026-12-21 00:30:00", "3", "27", "30", "1"],
        [STATION_B, "2026-12-21 00:28:00", "2026-12-21 00:29:30", "2026-12-21 00:30:00", "10", "20", "30", "1"],
        [STATION_A, "2026-12-21 00:34:00", "2026-12-21 00:29:30", "2026-12-21 00:35:00", "4", "26", "30", "1"],
    ]
    assert db.read_bytes() == before  # 資料庫只讀不寫
    # 讀回來的型別跟 live_snapshot 一樣
    assert lc.read_live_csv(out)[0] == (STATION_A, "2026-12-21 00:29:00", "2026-12-21 00:29:30",
                                        "2026-12-21 00:30:00", 3, 27, 30, 1)


def test_collect_csv_skips_rows_already_in_yesterday_file(scratch_dir):
    db = make_station_db(scratch_dir / "stations.db")
    out = scratch_dir / "live"
    payload = [record(STATION_A, "2026-12-20 23:59:00", 3, 27)]
    with utc(2026, 12, 20, 15, 58):  # 臺灣 12/20 23:58
        lc.collect_once_csv(out, db, fetcher=lambda: payload)
    with utc(2026, 12, 20, 16, 3):   # 臺灣 12/21 00:03，站點資料時間沒變
        assert lc.collect_once_csv(out, db, fetcher=lambda: payload)[:2] == (1, 0)
    assert [p.name for p in out.iterdir()] == ["2026-12-20.csv"]


def test_collect_csv_cli(scratch_dir, capsys):
    db = make_station_db(scratch_dir / "stations.db", web=True)
    out = scratch_dir / "live"
    payload = [record(STATION_A, "2026-12-21 00:29:00", 3, 27)]
    from test_app import FakeResponse

    with utc(2026, 12, 20, 16, 30), mock.patch("urllib.request.urlopen", lambda *a, **k: FakeResponse(payload)):
        lc.main(["--db", str(db), "collect", "--once", "--csv", str(out)])
    assert "新增 1 筆" in capsys.readouterr().out
    assert len(read_csv_rows(out / "2026-12-21.csv")) == 2


def test_collect_csv_fetch_failure_writes_nothing(scratch_dir, capsys):
    db = make_station_db(scratch_dir / "stations.db")
    out = scratch_dir / "live"
    fetcher = mock.Mock(side_effect=OSError("no network"))
    assert lc.run_collector(db, once=True, fetcher=fetcher, csv_dir=out) == 0
    assert "抓取失敗" in capsys.readouterr().out
    assert not out.exists()


# ---------------------------------------------------------------- 從 CSV 讀即時快照、算調度事件

def write_csv(path: Path, rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(lc.LIVE_COLUMNS)
        writer.writerows([["" if v is None else v for v in row] for row in rows])


def series(station_id, day, start_hour, bikes, total=30):
    """每 5 分鐘一筆快照：(station_id, info_time, src, fetched_at, bikes, slots, total, act)。"""
    rows = []
    for i, b in enumerate(bikes):
        t = f"{day} {start_hour + (i * 5) // 60:02d}:{(i * 5) % 60:02d}:00"
        rows.append((station_id, t, t, t, b, total - b, total, 1))
    return rows


def test_csv_events_match_database_detect(scratch_dir):
    """同一批快照放在 CSV 和放在 live_snapshot：疑似調度事件、統計表完全一樣。"""
    snaps_day1 = (
        series(STATION_A, "2026-03-02", 8, [2, 15, 15, 3, 3])       # +13 補車、-12 移車
        + series(STATION_B, "2026-03-02", 8, [10, 12, 11, 30])      # 熱門站：+19 在 5 分鐘內
    )
    snaps_day2 = series(STATION_A, "2026-03-03", 16, [20, 20, 5])   # -15 移車
    csv_dir = scratch_dir / "live"
    write_csv(csv_dir / "2026-03-02.csv", snaps_day1 + [snaps_day1[0]])  # 重複的一筆只算一次
    write_csv(csv_dir / "2026-03-03.csv", snaps_day2)

    web_db = make_station_db(scratch_dir / "web.db", web=True)       # 雲端：沒有 live_snapshot
    full_db = make_station_db(scratch_dir / "full.db", web=True)
    conn = sqlite3.connect(full_db)
    lc.ensure_tables(conn)
    conn.executemany("INSERT OR IGNORE INTO live_snapshot VALUES (?, ?, ?, ?, ?, ?, ?, ?)", snaps_day1 + snaps_day2)
    conn.commit()
    conn.close()
    lc.detect(full_db)

    with sqlite3.connect(full_db) as conn:
        expected = conn.execute(
            "SELECT station_id, start_time, end_time, bike_change, event_type, threshold, basis "
            "FROM restock_events ORDER BY start_time DESC, station_id"
        ).fetchall()
    assert len(expected) == 4  # 確認測試資料真的有事件

    st.cache_data.clear()
    info = app.load_live_collection(str(web_db), str(csv_dir))
    db_info = app.load_live_collection(str(full_db), str(csv_dir))  # 有 live_snapshot：讀資料庫
    st.cache_data.clear()
    assert info["source"] == "csv" and db_info["source"] == "db"
    for key in ("rows", "stations", "first", "last", "hours", "dates"):
        assert info[key] == db_info[key], key
    assert info["rows"] == len(snaps_day1) + len(snaps_day2)
    assert info["dates"] == ["2026-03-02", "2026-03-03"]
    assert [tuple(row) for row in info["events"].itertuples(index=False)] == expected

    csv_stats = app.load_restock_pattern(str(web_db), str(csv_dir))
    db_stats = lc.load_restock_stats(full_db)
    st.cache_data.clear()
    assert csv_stats.drop(columns="station_name").equals(db_stats.drop(columns="station_name"))
    assert set(csv_stats["station_name"]) <= {"測試小站", "測試熱門站"}


def test_restock_tab_reads_csv_when_no_live_snapshot(monkeypatch, scratch_dir):
    """雲端情況：收集器資料庫沒有 live_snapshot，調度統計頁改讀 data/live/*.csv。"""
    csv_dir = scratch_dir / "live"
    sid = "500101022"  # 預設站（捷運公館站 2 號出口）
    rows = series(sid, "2026-12-01", 6, [2, 2, 15, 15])  # +13 → 一筆補車
    write_csv(csv_dir / "2026-12-01.csv", rows)
    monkeypatch.setattr(lc, "DB_PATH", scratch_dir / "missing.db")
    monkeypatch.setattr(lc, "LIVE_CSV_DIR", csv_dir)
    st.cache_data.clear()
    with mock.patch("urllib.request.urlopen", side_effect=OSError("測試中禁止連網")):
        at = AppTest.from_file(str(APP_PATH), default_timeout=120)
        at.run()
    st.cache_data.clear()
    assert_runs_cleanly(at)
    restock = tab(at, TAB_RESTOCK)
    metrics = {m.label: m.value for m in restock.metric}
    assert metrics["快照筆數"] == "4 筆"
    assert metrics["收集站數"] == "1 站"
    assert metrics["疑似補車"] == "1 次"
    assert metrics["主站點的疑似調度"] == "1 次"
    assert any("data/live/*.csv" in c.value for c in restock.caption)
    assert not (scratch_dir / "missing.db").exists()
