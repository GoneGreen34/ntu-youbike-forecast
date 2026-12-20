"""step6_live_collector 的測試：只用暫存資料庫與假的即時資料，不連網。"""

from __future__ import annotations

import sqlite3
import urllib.error
from unittest import mock

import pytest

import step6_live_collector as lc

STATION_A = "900000001"   # 安靜小站：每小時借還都很少
STATION_B = "900000002"   # 熱門站：每小時借還很多
OUTSIDE = "999999999"     # 不在臺大周邊名單內


def make_db(path):
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE station_status (station_id TEXT, station_name TEXT, scraped_at TEXT);
        CREATE TABLE trip_flow (
            station_id TEXT, obs_date TEXT, hour INTEGER,
            rent_count INTEGER, return_count INTEGER, source_month TEXT
        );
        """
    )
    conn.executemany(
        "INSERT INTO station_status VALUES (?, ?, '2026-01-01 00:00:00')",
        [(STATION_A, "測試小站"), (STATION_B, "測試熱門站")],
    )
    flows = []
    for day in range(1, 29):
        for hour in range(24):
            flows.append((STATION_A, f"2026-02-{day:02d}", hour, 1, 1, "2026-02"))
            flows.append((STATION_B, f"2026-02-{day:02d}", hour, 60, 60, "2026-02"))
    conn.executemany("INSERT INTO trip_flow VALUES (?, ?, ?, ?, ?, ?)", flows)
    conn.commit()
    conn.close()
    return path


@pytest.fixture
def db(scratch_dir):
    return make_db(scratch_dir / "test.db")


def record(sno, info_time, bikes, slots, total=30, act="1"):
    return {
        "sno": sno, "sna": "x", "infoTime": info_time, "mday": info_time,
        "srcUpdateTime": info_time, "available_rent_bikes": bikes,
        "available_return_bikes": slots, "Quantity": total, "act": act,
    }


def insert_series(db, station_id, series, total=30):
    """series: [(資料時間, 可借車數), ...] 直接寫入 live_snapshot。"""
    conn = sqlite3.connect(db)
    lc.ensure_tables(conn)
    conn.executemany(
        "INSERT INTO live_snapshot VALUES (?, ?, ?, ?, ?, ?, ?, 1)",
        [(station_id, t, t, t, b, total - b, total) for t, b in series],
    )
    conn.commit()
    conn.close()


def events(db):
    conn = sqlite3.connect(db)
    try:
        return conn.execute("SELECT * FROM restock_events ORDER BY station_id, start_time").fetchall()
    finally:
        conn.close()


def every_5_min(start_hour, bikes):
    return [(f"2026-03-02 {start_hour + (i * 5) // 60:02d}:{(i * 5) % 60:02d}:00", b) for i, b in enumerate(bikes)]


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------

def test_collect_saves_only_target_stations_without_duplicates(db):
    payload = [
        record(STATION_A, "2026-03-02 08:00:00", 3, 27),
        record(STATION_B, "2026-03-02 08:00:00", 10, 20),
        record(OUTSIDE, "2026-03-02 08:00:00", 5, 5),
    ]
    matched, new = lc.collect_once(db, fetcher=lambda: payload)
    assert (matched, new) == (2, 2)
    # 同一資料時間再抓一次：不重複存
    matched, new = lc.collect_once(db, fetcher=lambda: payload)
    assert (matched, new) == (2, 0)
    # 只有 A 更新了資料時間：只新增 A 一筆
    payload[0] = record(STATION_A, "2026-03-02 08:05:00", 4, 26)
    assert lc.collect_once(db, fetcher=lambda: payload) == (2, 1)

    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT station_id, available_bikes, available_slots, total_capacity FROM live_snapshot").fetchall()
    conn.close()
    assert len(rows) == 3
    assert OUTSIDE not in {r[0] for r in rows}
    assert (STATION_B, 10, 20, 30) in rows


@pytest.mark.parametrize("error", [
    urllib.error.URLError("no network"),
    TimeoutError("timed out"),
    ValueError("bad json"),
])
def test_collector_keeps_running_after_fetch_failure(db, error, capsys):
    good = [record(STATION_A, "2026-03-02 09:00:00", 3, 27)]
    fetcher = mock.Mock(side_effect=[error, good, error])
    sleeper = mock.Mock()
    total = lc.run_collector(db, interval_minutes=5, fetcher=fetcher, sleep=sleeper, max_rounds=3)
    assert fetcher.call_count == 3
    assert sleeper.call_count == 2
    assert total == 1
    out = capsys.readouterr().out
    assert out.count("抓取失敗") == 2


def test_collector_stops_cleanly_on_ctrl_c(db, capsys):
    good = [record(STATION_A, "2026-03-02 09:00:00", 3, 27)]
    sleeper = mock.Mock(side_effect=KeyboardInterrupt)
    total = lc.run_collector(db, fetcher=lambda: good, sleep=sleeper)
    assert total == 1
    assert "安全停止" in capsys.readouterr().out


def test_fetch_live_rejects_bad_format():
    fake = mock.MagicMock()
    fake.__enter__.return_value.read.return_value = b'{"retVal": []}'
    with mock.patch.object(lc.urllib.request, "urlopen", return_value=fake) as urlopen:
        with pytest.raises(ValueError):
            lc.fetch_live()
    request = urlopen.call_args[0][0]
    assert request.get_header("User-agent") == lc.REQUEST_HEADERS["User-Agent"]


# ---------------------------------------------------------------------------
# 門檻與 detect
# ---------------------------------------------------------------------------

def test_threshold_depends_on_normal_flow(db):
    conn = sqlite3.connect(db)
    baseline = lc.FlowBaseline(conn)
    conn.close()
    quiet, _ = baseline.threshold(STATION_A, 8, 5, increase=True)
    busy, lam = baseline.threshold(STATION_B, 8, 5, increase=True)
    assert quiet == lc.MIN_EVENT_BIKES            # 小站：用最低 5 台
    assert lam == pytest.approx(5.0)              # 60 次/時 × 5/60
    assert busy == lc.poisson_quantile(5.0) + lc.SAFETY_MARGIN
    assert busy > quiet


def test_detect_finds_clear_restock_and_removal(db):
    insert_series(db, STATION_A, every_5_min(8, [2, 3, 15, 15, 14, 3, 3]))
    assert lc.detect(db) == 2
    rows = events(db)
    restock = [r for r in rows if r[4] == lc.EVENT_RESTOCK]
    remove = [r for r in rows if r[4] == lc.EVENT_REMOVE]
    assert len(restock) == 1 and restock[0][1:4] == ("2026-03-02 08:05:00", "2026-03-02 08:10:00", 12)
    assert len(remove) == 1 and remove[0][3] == -11
    assert restock[0][5] == lc.MIN_EVENT_BIKES


def test_detect_ignores_normal_small_changes(db):
    # 小站正常 ±1～2 台；熱門站 5 分鐘內 ±8 台仍在正常借還範圍內
    insert_series(db, STATION_A, every_5_min(8, [5, 6, 4, 5, 7, 6, 4, 5]))
    insert_series(db, STATION_B, every_5_min(8, [20, 28, 21, 26, 18, 20]), total=60)
    assert lc.detect(db) == 0
    assert events(db) == []


def test_detect_skips_long_gaps_and_merges_consecutive_parts(db):
    insert_series(db, STATION_A, [
        ("2026-03-02 08:00:00", 2),
        ("2026-03-02 09:00:00", 20),   # 間隔 60 分鐘：不判斷
        ("2026-03-02 09:05:00", 26),   # +6
        ("2026-03-02 09:10:00", 32),   # +6，與上一段首尾相接 → 合併
    ])
    assert lc.detect(db) == 1
    (row,) = events(db)
    assert row[1:5] == ("2026-03-02 09:00:00", "2026-03-02 09:10:00", 12, lc.EVENT_RESTOCK)


def test_detect_is_idempotent(db):
    insert_series(db, STATION_A, every_5_min(8, [2, 15, 15, 3]))
    first = (lc.detect(db), events(db))
    second = (lc.detect(db), events(db))
    assert first == second
    assert first[0] == 2


def test_load_restock_stats(db):
    insert_series(db, STATION_A, every_5_min(8, [2, 15, 15, 3]))
    lc.detect(db)
    df = lc.load_restock_stats(db)
    assert list(df.columns) == lc.STATS_COLUMNS
    assert df["event_count"].sum() == 2
    assert set(df["slot"]) == {"08:00"}
    assert (df["weekday_name"] == "一").all()      # 2026-03-02 是週一
    assert (df["days_collected"] == 1).all()


def test_stats_says_data_insufficient(db, capsys):
    insert_series(db, STATION_A, every_5_min(8, [2, 15]))
    lc.detect(db)
    lc.print_stats(db)
    assert "資料不夠" in capsys.readouterr().out
