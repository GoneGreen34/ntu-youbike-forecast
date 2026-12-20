"""Step 6: 臺大生活圈 YouBike 即時車數收集器與調度（補車／移車）偵測。

用途
----
長時間、定時記錄臺大周邊 120 站的「真實」即時車數，再從車數的突然變化推測
調度車什麼時候來補車或移車，最後統計每站每天大概哪些時段會有調度。

資料來源
--------
* 即時車數：臺北市 YouBike 2.0 官方即時資料
  https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json
  使用欄位：sno（站號）、infoTime／mday（該站資料時間）、srcUpdateTime（整份
  資料更新時間）、available_rent_bikes（可借車數）、available_return_bikes（可還空位）、
  Quantity（總車位）、act（是否營運）。
* 站點清單：ntu_youbike.db 的 station_status（只讀取站號、站名，不寫入）。
* 正常借還量：ntu_youbike.db 的 trip_flow（每站每小時真實借車、還車次數，只讀取）。

本程式只會新增／寫入兩張表：live_snapshot（即時快照）與 restock_events（疑似調度）。

調度判斷方法
------------
官方沒有公開調度紀錄，只能從相鄰兩筆快照的車數差推測：

1. 只比較同一站「相鄰」兩筆快照，而且兩筆的資料時間相差不超過 MAX_GAP_MINUTES
   （15 分鐘）；間隔更長（例如收集器停過）就不判斷，因為那段時間的正常借還量
   可能本來就很大。總車位改變或任一筆停止營運（act≠1）時也不判斷。
2. 門檻（每站、每小時、依實際間隔分別計算）：
   * 車數增加只可能來自「還車」或「補車」，所以補車的對照組用還車次數；
     車數減少只可能來自「借車」或「移車」，所以移車的對照組用借車次數。
   * 從 trip_flow 取該站、該小時（0–23 時）所有日期的每小時還車（或借車）次數，
     取第 95 百分位 p95，換算成這次快照間隔內的期望量 λ = p95 × 間隔分鐘 / 60。
     p95 是「很忙的那種日子」的量，已經偏保守。
   * 借還在短時間內近似卜瓦松分布，取 λ 的卜瓦松 99.9% 分位數 q，意思是正常借還
     在這段時間內造成這麼大變化的機率小於 0.1%。
   * 門檻 = max(MIN_EVENT_BIKES, q + SAFETY_MARGIN) = max(5, q + 2)。
     至少 5 台：調度車一次通常搬好幾台，1–4 台的變化太容易是正常借還或資料抖動。
     +2：再多留一點餘裕，避免把熱門時段的尖峰當成調度。
   * 這個門檻只拿「單一方向」的借或還來比，實際淨變化（還−借）通常更小，
     所以超過門檻時，正常借還幾乎不可能造成。
3. 車數增加 ≥ 門檻記為「補車」，減少 ≥ 門檻記為「移車」。同一站連續幾段都被判為
   同一類型時合併成一個事件（調度車可能跨兩次快照才搬完）。
4. detect 每次都整張重算 restock_events（在同一個交易裡先清空再寫入），
   所以重複執行結果一樣。

限制
----
* 這是「推測」，不是官方調度紀錄。大型活動散場、下課人潮等極端借還也可能被誤判，
  而分兩段、每段都不到門檻的慢速調度則可能漏掉。
* 即時資料本身約每分鐘更新一次，收集間隔 5 分鐘時看到的是 5 分鐘內的淨變化，
  同一段時間又借又還會互相抵銷。
* 收集天數少時，每站每時段的統計非常不可靠；stats 在資料不夠時會直接說明。
* 門檻用的 trip_flow 是歷史資料（包含寒暑假），只是用來界定「正常變化有多大」。

執行方式
--------
    python step6_live_collector.py collect --once          # 抓一次就結束
    python step6_live_collector.py collect --interval 5    # 每 5 分鐘抓一次，Ctrl+C 停止
    python step6_live_collector.py collect --once --csv data/live   # 抓一次，附加到 data/live/日期.csv（雲端用）
    python step6_live_collector.py detect                  # 重新偵測疑似調度
    python step6_live_collector.py stats                   # 收集狀況與每站調度時段
    python step6_live_collector.py thresholds --station 500101022   # 查某站各時段門檻

介面可呼叫 load_restock_stats(db_path) 取得每站 × 星期 × 30 分鐘時段的調度次數。

CSV 模式（放上網路用）
---------------------
GitHub Actions 每 5 分鐘執行一次 ``collect --once --csv data/live``：不寫 SQLite，
把這次抓到的快照附加到 ``data/live/YYYY-MM-DD.csv``（日期 = 抓取時的臺灣日期），
欄位跟 live_snapshot 資料表一樣（LIVE_COLUMNS）。站點清單從資料庫唯讀取得
（本機 ntu_youbike.db 的 station_status，雲端 web_data.db 的 web_station_names）。
同一站同一個資料時間（station_id, info_time）只存一次，跟資料表的主鍵一樣。
介面沒有 live_snapshot 資料表時，用 read_live_csv() 讀這些檔案、用 find_events_in_rows() 算疑似調度。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

import app_config

ROOT = Path(__file__).resolve().parent
# 本機有 ntu_youbike.db 就用它，雲端改用 web_data.db（見 app_config.resolve_db_path）。
DB_PATH = app_config.resolve_db_path()
LIVE_CSV_DIR = app_config.LIVE_CSV_DIR
LIVE_COLUMNS = [
    "station_id", "info_time", "src_update_time", "fetched_at",
    "available_bikes", "available_slots", "total_capacity", "active",
]
LIVE_URL = "https://tcgbusfs.blob.core.windows.net/dotapp/youbike/v2/youbike_immediate.json"
# 只放通用的程式名稱，不帶任何使用者資訊。
REQUEST_HEADERS = {"User-Agent": "youbike-live-collector/1.0", "Accept": "application/json"}
REQUEST_TIMEOUT = 20
TAIPEI = app_config.TAIPEI_TZ
TIME_FMT = "%Y-%m-%d %H:%M:%S"

MAX_GAP_MINUTES = 15
MIN_EVENT_BIKES = 5
SAFETY_MARGIN = 2
FLOW_PERCENTILE = 0.95
POISSON_QUANTILE = 0.999
SLOT_MINUTES = 30
MIN_HOURS_FOR_STATS = 24
MIN_DAYS_FOR_PATTERN = 7
WEEKDAY_NAMES = ("一", "二", "三", "四", "五", "六", "日")

EVENT_RESTOCK = "補車"
EVENT_REMOVE = "移車"


# ---------------------------------------------------------------------------
# 資料表
# ---------------------------------------------------------------------------

def connect(db_path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30)
    return conn


def ensure_tables(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS live_snapshot (
            station_id TEXT NOT NULL,
            info_time TEXT NOT NULL,          -- 該站資料時間（infoTime／mday）
            src_update_time TEXT,             -- 整份資料更新時間（srcUpdateTime）
            fetched_at TEXT NOT NULL,         -- 本程式抓取時間（臺北時間）
            available_bikes INTEGER,
            available_slots INTEGER,
            total_capacity INTEGER,
            active INTEGER,
            PRIMARY KEY (station_id, info_time)
        );
        CREATE INDEX IF NOT EXISTS idx_live_snapshot_fetched ON live_snapshot(fetched_at);
        CREATE TABLE IF NOT EXISTS restock_events (
            station_id TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT NOT NULL,
            bike_change INTEGER NOT NULL,     -- 正數＝補車，負數＝移車
            event_type TEXT NOT NULL,         -- 補車／移車
            threshold INTEGER NOT NULL,       -- 判斷用的門檻（台）
            normal_change REAL NOT NULL,      -- 正常借還期望量 λ（台）
            gap_minutes REAL NOT NULL,        -- 事件涵蓋的快照間隔（分）
            basis TEXT NOT NULL,              -- 判斷依據文字
            PRIMARY KEY (station_id, start_time)
        );
        """
    )


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def load_station_ids(conn: sqlite3.Connection) -> dict[str, str]:
    """站號 → 站名（只讀）。

    本機資料庫取自 station_status；雲端的 web_data.db 沒有 station_status，
    改讀 build_web_db.py 用同一個查詢先存好的 web_station_names。兩者都沒有時回傳空字典。
    """
    tables = _table_names(conn)
    if "station_status" in tables:
        query = "SELECT station_id, MAX(station_name) FROM station_status GROUP BY station_id"
    elif "web_station_names" in tables:
        query = "SELECT station_id, station_name FROM web_station_names"
    else:
        return {}
    return {str(sid): name for sid, name in conn.execute(query).fetchall()}


def connect_readonly(db_path: Path | str) -> sqlite3.Connection:
    """唯讀開啟資料庫（檔案不存在時丟出 sqlite3.OperationalError，不會建立新檔）。"""
    return sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True, timeout=30)


# ---------------------------------------------------------------------------
# collect
# ---------------------------------------------------------------------------

def fetch_live(url: str = LIVE_URL, timeout: float = REQUEST_TIMEOUT) -> list[dict[str, Any]]:
    request = urllib.request.Request(url, headers=REQUEST_HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("retVal") or payload.get("data") or []
    if not isinstance(payload, list) or not payload:
        raise ValueError("即時資料不是非空的站點清單")
    return payload


def _as_int(value: Any) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def parse_records(records: Iterable[dict[str, Any]], station_ids: Iterable[str], fetched_at: str) -> list[tuple]:
    wanted = set(station_ids)
    rows = []
    for record in records:
        if not isinstance(record, dict):
            continue
        sid = str(record.get("sno") or "")
        if sid not in wanted:
            continue
        info_time = record.get("infoTime") or record.get("mday")
        if not info_time:
            continue
        rows.append((
            sid,
            str(info_time),
            record.get("srcUpdateTime") or record.get("updateTime"),
            fetched_at,
            _as_int(record.get("available_rent_bikes", record.get("sbi"))),
            _as_int(record.get("available_return_bikes", record.get("bemp"))),
            _as_int(record.get("Quantity", record.get("tot"))),
            _as_int(record.get("act")),
        ))
    return rows


def collect_once(db_path: Path | str = DB_PATH, fetcher: Callable[[], list] = fetch_live) -> tuple[int, int]:
    """抓一次並存檔，回傳（符合的站數, 新增筆數）。抓取失敗時丟出例外。"""
    records = fetcher()
    fetched_at = app_config.taipei_now().strftime(TIME_FMT)
    conn = connect(db_path)
    try:
        ensure_tables(conn)
        rows = parse_records(records, load_station_ids(conn), fetched_at)
        if not rows:
            raise ValueError("即時資料裡找不到任何臺大周邊站點")
        before = conn.total_changes
        with conn:
            conn.executemany(
                "INSERT OR IGNORE INTO live_snapshot VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows
            )
        return len(rows), conn.total_changes - before
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# collect --csv（雲端：GitHub Actions）
# ---------------------------------------------------------------------------

def csv_path_for(csv_dir: Path | str, moment: datetime) -> Path:
    """這個臺灣時間抓到的快照要寫進哪個檔案：csv_dir/YYYY-MM-DD.csv。"""
    return Path(csv_dir) / f"{moment:%Y-%m-%d}.csv"


def _csv_keys(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8", newline="") as handle:
        return {(row["station_id"], row["info_time"]) for row in csv.DictReader(handle)}


def _csv_cell(value: Any) -> str:
    return "" if value is None else str(value)


def collect_once_csv(
    csv_dir: Path | str = LIVE_CSV_DIR,
    db_path: Path | str = DB_PATH,
    fetcher: Callable[[], list] = fetch_live,
) -> tuple[int, int, Path]:
    """抓一次，附加到 csv_dir/今天（臺灣時間）.csv，回傳（符合的站數, 新增筆數, 檔案路徑）。

    不寫入任何資料庫：站點清單以唯讀模式讀取。今天和昨天的檔案裡已經有的
    (station_id, info_time) 不再重複寫入（跟 live_snapshot 的主鍵一樣）。抓取失敗時丟出例外。
    """
    records = fetcher()
    now = app_config.taipei_now()
    fetched_at = now.strftime(TIME_FMT)
    conn = connect_readonly(db_path)
    try:
        station_ids = load_station_ids(conn)
    finally:
        conn.close()
    if not station_ids:
        raise ValueError(f"{db_path} 裡找不到站點清單（station_status 或 web_station_names）")
    rows = parse_records(records, station_ids, fetched_at)
    if not rows:
        raise ValueError("即時資料裡找不到任何臺大周邊站點")
    path = csv_path_for(csv_dir, now)
    seen = _csv_keys(path) | _csv_keys(csv_path_for(csv_dir, now - timedelta(days=1)))
    new_rows = []
    for row in rows:
        key = (row[0], row[1])
        if key not in seen:
            seen.add(key)
            new_rows.append(row)
    if new_rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        is_new_file = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            if is_new_file:
                writer.writerow(LIVE_COLUMNS)
            writer.writerows([[_csv_cell(value) for value in row] for row in new_rows])
    return len(rows), len(new_rows), path


def _csv_int(text: str | None) -> int | None:
    return None if text in (None, "") else int(text)


def read_live_csv(csv_dir: Path | str = LIVE_CSV_DIR) -> list[tuple]:
    """讀 csv_dir/*.csv（依檔名＝日期排序），回傳跟 live_snapshot 一樣欄位順序的 tuple 清單。

    同一個 (station_id, info_time) 只留第一次出現的那一筆（跟 INSERT OR IGNORE 一樣）。
    資料夾不存在時回傳空清單。
    """
    folder = Path(csv_dir)
    if not folder.is_dir():
        return []
    rows: list[tuple] = []
    seen: set[tuple[str, str]] = set()
    for path in sorted(folder.glob("*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            for item in csv.DictReader(handle):
                key = (item["station_id"], item["info_time"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append((
                    item["station_id"], item["info_time"], item["src_update_time"] or None, item["fetched_at"],
                    _csv_int(item["available_bikes"]), _csv_int(item["available_slots"]),
                    _csv_int(item["total_capacity"]), _csv_int(item["active"]),
                ))
    return rows


def run_collector(
    db_path: Path | str = DB_PATH,
    interval_minutes: float = 5,
    once: bool = False,
    fetcher: Callable[[], list] = fetch_live,
    sleep: Callable[[float], None] = time.sleep,
    max_rounds: int | None = None,
    csv_dir: Path | str | None = None,
) -> int:
    """反覆抓取；單次失敗只印錯誤並等下一輪。回傳本次新增的總筆數。

    csv_dir 有值時改用 CSV 模式（collect_once_csv），不寫資料庫。
    """
    total_new = 0
    rounds = 0
    try:
        while True:
            rounds += 1
            now = app_config.taipei_now().strftime(TIME_FMT)
            try:
                if csv_dir is not None:
                    matched, new, path = collect_once_csv(csv_dir, db_path, fetcher)
                    print(f"[{now}] 寫入 {path.name}", flush=True)
                else:
                    matched, new = collect_once(db_path, fetcher)
                total_new += new
                print(f"[{now}] 符合 {matched} 站，新增 {new} 筆（重複 {matched - new} 筆略過）", flush=True)
            except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
                print(f"[{now}] 抓取失敗：{type(exc).__name__}: {exc}，下一輪再試", flush=True)
            except sqlite3.Error as exc:
                print(f"[{now}] 資料庫錯誤：{exc}，下一輪再試", flush=True)
            if once or (max_rounds is not None and rounds >= max_rounds):
                break
            sleep(interval_minutes * 60)
    except KeyboardInterrupt:
        print("\n收到 Ctrl+C，安全停止。", flush=True)
    print(f"本次共新增 {total_new} 筆快照。", flush=True)
    return total_new


# ---------------------------------------------------------------------------
# 門檻
# ---------------------------------------------------------------------------

def poisson_quantile(lam: float, q: float = POISSON_QUANTILE) -> int:
    """卜瓦松分布的 q 分位數：最小的 k 使 P(X ≤ k) ≥ q。"""
    if lam <= 0:
        return 0
    k = 0
    term = math.exp(-lam)
    cdf = term
    while cdf < q and k < 10_000:
        k += 1
        term *= lam / k
        cdf += term
    return k


def _percentile(sorted_values: list[int], p: float) -> float:
    if not sorted_values:
        return 0.0
    index = max(0, math.ceil(p * len(sorted_values)) - 1)
    return float(sorted_values[index])


class FlowBaseline:
    """每站每小時借車、還車次數的高百分位（取自 trip_flow）。

    conn 為 None 或資料庫沒有 trip_flow 時，所有站都只用最低門檻（MIN_EVENT_BIKES）。
    """

    def __init__(self, conn: sqlite3.Connection | None, station_ids: Iterable[str] | None = None):
        values: dict[tuple[str, int], tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        self.p_rent: dict[tuple[str, int], float] = {}
        self.p_return: dict[tuple[str, int], float] = {}
        self.days: dict[tuple[str, int], int] = {}
        if conn is None or "trip_flow" not in _table_names(conn):
            return
        query = "SELECT station_id, hour, rent_count, return_count FROM trip_flow"
        params: tuple = ()
        ids = sorted(set(station_ids)) if station_ids is not None else None
        if ids:
            query += f" WHERE station_id IN ({','.join('?' * len(ids))})"
            params = tuple(ids)
        for sid, hour, rent, ret in conn.execute(query, params):
            rents, returns = values[(str(sid), int(hour))]
            rents.append(int(rent))
            returns.append(int(ret))
        for key, (rents, returns) in values.items():
            self.p_rent[key] = _percentile(sorted(rents), FLOW_PERCENTILE)
            self.p_return[key] = _percentile(sorted(returns), FLOW_PERCENTILE)
            self.days[key] = len(rents)

    def threshold(self, station_id: str, hour: int, gap_minutes: float, increase: bool) -> tuple[int, float]:
        """回傳（門檻台數, 正常借還期望量 λ）。沒有 trip_flow 的站只用最低門檻。"""
        table = self.p_return if increase else self.p_rent
        hourly = table.get((station_id, hour), 0.0)
        lam = hourly * gap_minutes / 60.0
        return max(MIN_EVENT_BIKES, poisson_quantile(lam) + SAFETY_MARGIN), lam


# ---------------------------------------------------------------------------
# detect
# ---------------------------------------------------------------------------

def _parse_time(text: str) -> datetime:
    return datetime.strptime(text[:19], TIME_FMT)


def find_events(conn: sqlite3.Connection, baseline: FlowBaseline | None = None) -> list[tuple]:
    rows = conn.execute(
        """
        SELECT station_id, info_time, available_bikes, total_capacity, active
        FROM live_snapshot
        WHERE available_bikes IS NOT NULL
        ORDER BY station_id, info_time
        """
    ).fetchall()
    if baseline is None:
        baseline = FlowBaseline(conn, {r[0] for r in rows})
    return find_events_in_rows(rows, baseline)


def snapshot_rows_for_events(snapshots: Iterable[tuple]) -> list[tuple]:
    """live_snapshot 欄位順序的快照（例如 read_live_csv 的結果）→ find_events_in_rows 要的
    (station_id, info_time, available_bikes, total_capacity, active)，排序與篩選跟 find_events 的 SQL 一樣。"""
    rows = [(r[0], r[1], r[4], r[6], r[7]) for r in snapshots if r[4] is not None]
    return sorted(rows, key=lambda r: (r[0], r[1]))


def find_events_in_rows(rows: list[tuple], baseline: FlowBaseline) -> list[tuple]:
    """rows：依 (station_id, info_time) 排序的 (station_id, info_time, available_bikes, total_capacity, active)。"""
    flagged: list[dict] = []
    for prev, cur in zip(rows, rows[1:]):
        sid, t0, b0, cap0, act0 = prev
        sid1, t1, b1, cap1, act1 = cur
        if sid != sid1:
            continue
        gap = (_parse_time(t1) - _parse_time(t0)).total_seconds() / 60.0
        if gap <= 0 or gap > MAX_GAP_MINUTES:
            continue
        if cap0 != cap1 or act0 not in (None, 1) or act1 not in (None, 1):
            continue
        delta = b1 - b0
        if delta == 0:
            continue
        hour = _parse_time(t0).hour
        threshold, lam = baseline.threshold(sid, hour, max(gap, 1.0), increase=delta > 0)
        if abs(delta) >= threshold:
            flagged.append({
                "sid": sid, "start": t0, "end": t1, "delta": delta, "threshold": threshold,
                "lam": lam, "gap": gap,
                "type": EVENT_RESTOCK if delta > 0 else EVENT_REMOVE,
            })

    # 同一站、首尾相接、同類型的段落合併為一個事件。
    merged: list[dict] = []
    for item in flagged:
        last = merged[-1] if merged else None
        if last and last["sid"] == item["sid"] and last["end"] == item["start"] and last["type"] == item["type"]:
            last["end"] = item["end"]
            last["delta"] += item["delta"]
            last["gap"] += item["gap"]
            last["lam"] += item["lam"]
            last["threshold"] = max(last["threshold"], item["threshold"])
            last["parts"] += 1
        else:
            merged.append({**item, "parts": 1})

    events = []
    for e in merged:
        basis = (
            f"{e['gap']:.0f} 分鐘內車數 {e['delta']:+d}，門檻 {e['threshold']} 台"
            f"（正常{'還車' if e['delta'] > 0 else '借車'}期望 λ={e['lam']:.2f}，"
            f"p{int(FLOW_PERCENTILE * 100)} 換算 + 卜瓦松 {POISSON_QUANTILE:.1%} + {SAFETY_MARGIN}，至少 {MIN_EVENT_BIKES}）"
            + (f"，合併 {e['parts']} 段" if e["parts"] > 1 else "")
        )
        events.append((e["sid"], e["start"], e["end"], e["delta"], e["type"], e["threshold"],
                       round(e["lam"], 4), round(e["gap"], 2), basis))
    return events


def detect(db_path: Path | str = DB_PATH) -> int:
    conn = connect(db_path)
    try:
        ensure_tables(conn)
        events = find_events(conn)
        with conn:
            conn.execute("DELETE FROM restock_events")
            conn.executemany("INSERT INTO restock_events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", events)
        return len(events)
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# stats / 給介面用
# ---------------------------------------------------------------------------

def _slot_label(dt: datetime) -> str:
    minute = (dt.minute // SLOT_MINUTES) * SLOT_MINUTES
    return f"{dt.hour:02d}:{minute:02d}"


def collection_summary(conn: sqlite3.Connection) -> dict[str, Any]:
    ensure_tables(conn)
    count, stations, first, last = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT station_id), MIN(fetched_at), MAX(fetched_at) FROM live_snapshot"
    ).fetchone()
    dates = [r[0] for r in conn.execute("SELECT DISTINCT substr(info_time, 1, 10) FROM live_snapshot")]
    hours = 0.0
    if first and last:
        hours = (_parse_time(last) - _parse_time(first)).total_seconds() / 3600
    return {"rows": count, "stations": stations, "first": first, "last": last,
            "hours": hours, "dates": sorted(dates)}


def print_stats(db_path: Path | str = DB_PATH) -> None:
    conn = connect(db_path)
    try:
        summary = collection_summary(conn)
        names = load_station_ids(conn)
        print("=== 即時快照收集狀況 ===")
        if not summary["rows"]:
            print("live_snapshot 沒有任何資料：請先執行 collect。")
            return
        print(f"期間：{summary['first']} ～ {summary['last']}（約 {summary['hours']:.1f} 小時）")
        print(f"快照：{summary['rows']} 筆，{summary['stations']} 站，涵蓋 {len(summary['dates'])} 個日期")

        events = conn.execute(
            "SELECT station_id, start_time, event_type FROM restock_events ORDER BY station_id, start_time"
        ).fetchall()
        print(f"\n=== 疑似調度事件（restock_events，共 {len(events)} 筆）===")
        if summary["hours"] < MIN_HOURS_FOR_STATS:
            print(f"資料不夠：目前只收集約 {summary['hours']:.1f} 小時，"
                  f"至少要連續收集 {MIN_HOURS_FOR_STATS} 小時才有意義的統計，"
                  f"要看出每站常見調度時段建議至少 {MIN_DAYS_FOR_PATTERN} 天。")
            if events:
                print("（已偵測到的事件如下，僅供參考）")
                for sid, start, kind in events[:20]:
                    print(f"  {names.get(sid, sid)}  {start}  {kind}")
            return
        if not events:
            print("目前沒有偵測到疑似調度（若剛收集完，請先執行 detect）。")
            return

        per_station: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for sid, start, kind in events:
            per_station[sid].append((start, kind))
        enough_days = len(summary["dates"]) >= MIN_DAYS_FOR_PATTERN
        if not enough_days:
            print(f"收集只涵蓋 {len(summary['dates'])} 天，不足 {MIN_DAYS_FOR_PATTERN} 天，"
                  "下面的「常見時段」只是目前看到的次數，還不能當成規律。")
        ranking = sorted(per_station.items(), key=lambda kv: -len(kv[1]))
        for sid, items in ranking:
            kinds = Counter(kind for _, kind in items)
            slots = Counter(_slot_label(_parse_time(start)) for start, _ in items)
            top = "、".join(f"{slot}（{n} 次）" for slot, n in slots.most_common(3))
            print(f"- {names.get(sid, sid)}：{len(items)} 次"
                  f"（補車 {kinds[EVENT_RESTOCK]}、移車 {kinds[EVENT_REMOVE]}）；常見時段 {top}")
    finally:
        conn.close()


STATS_COLUMNS = [
    "station_id", "station_name", "weekday", "weekday_name", "slot",
    "restock_count", "remove_count", "event_count", "weekday_days", "days_collected",
]


def restock_stats_frame(events: Iterable[tuple[str, str, str]], dates: Iterable[str], names: dict[str, str]):
    """(station_id, start_time, event_type) 事件與收集涵蓋的日期 → load_restock_stats 的表格。"""
    import pandas as pd

    dates = list(dates)
    weekday_days = Counter(datetime.strptime(d, "%Y-%m-%d").weekday() for d in dates)
    counts: dict[tuple[str, int, str], list[int]] = defaultdict(lambda: [0, 0])
    for sid, start, kind in events:
        dt = _parse_time(start)
        counts[(sid, dt.weekday(), _slot_label(dt))][0 if kind == EVENT_RESTOCK else 1] += 1
    rows = [
        (sid, names.get(sid, sid), wd, WEEKDAY_NAMES[wd], slot, r, m, r + m, weekday_days[wd], len(dates))
        for (sid, wd, slot), (r, m) in sorted(counts.items())
    ]
    return pd.DataFrame(rows, columns=STATS_COLUMNS)


def load_restock_stats(db_path: Path | str = DB_PATH):
    """給介面用：每站 × 星期 × 30 分鐘時段的疑似調度次數。

    回傳 pandas DataFrame，欄位：
      station_id, station_name, weekday（0=週一）, weekday_name（一～日）,
      slot（"HH:MM"，30 分鐘時段起點）, restock_count（補車）, remove_count（移車）,
      event_count（合計）, weekday_days（收集資料涵蓋了幾個該星期幾）,
      days_collected（收集資料涵蓋的總天數）。
    只列出有事件的組合，沒列出的組合代表 0 次。沒有資料時回傳空表（欄位相同）。
    把 event_count / weekday_days 就是「該星期幾、該時段平均每天幾次」。
    """
    import pandas as pd  # 只有介面需要 pandas，收集器本身只用標準庫

    path = Path(db_path).resolve()
    if not path.exists():
        return pd.DataFrame(columns=STATS_COLUMNS)
    conn = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    try:
        tables = _table_names(conn)
        if not {"live_snapshot", "restock_events"} <= tables:
            return pd.DataFrame(columns=STATS_COLUMNS)
        names = load_station_ids(conn) if "station_status" in tables else {}
        dates = [r[0] for r in conn.execute("SELECT DISTINCT substr(info_time, 1, 10) FROM live_snapshot")]
        events = conn.execute("SELECT station_id, start_time, event_type FROM restock_events").fetchall()
    finally:
        conn.close()
    return restock_stats_frame(events, dates, names)


def print_thresholds(db_path: Path | str, station_ids: list[str], gap_minutes: float) -> None:
    conn = connect(db_path)
    try:
        names = load_station_ids(conn)
        baseline = FlowBaseline(conn, station_ids)
        for sid in station_ids:
            print(f"\n=== {names.get(sid, sid)}（{sid}），快照間隔 {gap_minutes:g} 分鐘 ===")
            if not any(key[0] == sid for key in baseline.days):
                print(f"trip_flow 沒有這站的資料，所有時段都用最低門檻 {MIN_EVENT_BIKES} 台。")
                continue
            print("時 | 還車p95/時 λ還 → 補車門檻 | 借車p95/時 λ借 → 移車門檻 | 天數")
            for hour in range(24):
                up, lam_up = baseline.threshold(sid, hour, gap_minutes, increase=True)
                down, lam_down = baseline.threshold(sid, hour, gap_minutes, increase=False)
                print(f"{hour:02d} | {baseline.p_return.get((sid, hour), 0):5.0f} {lam_up:5.2f} → {up:3d} | "
                      f"{baseline.p_rent.get((sid, hour), 0):5.0f} {lam_down:5.2f} → {down:3d} | "
                      f"{baseline.days.get((sid, hour), 0)}")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="臺大生活圈 YouBike 即時車數收集與調度偵測")
    parser.add_argument("--db", default=str(DB_PATH),
                        help="SQLite 資料庫路徑（預設：有 ntu_youbike.db 就用它，沒有就用 web_data.db）")
    sub = parser.add_subparsers(dest="command", required=True)
    p_collect = sub.add_parser("collect", help="定時抓即時車數寫入 live_snapshot")
    p_collect.add_argument("--interval", type=float, default=5, help="抓取間隔（分鐘，預設 5）")
    p_collect.add_argument("--once", action="store_true", help="只抓一次就結束")
    p_collect.add_argument("--csv", metavar="DIR", default=None,
                           help="不寫資料庫，改把快照附加到 DIR/YYYY-MM-DD.csv（臺灣日期），例如 data/live")
    sub.add_parser("detect", help="從 live_snapshot 偵測疑似調度，重建 restock_events")
    sub.add_parser("stats", help="印出收集狀況與每站調度次數、常見時段")
    p_thr = sub.add_parser("thresholds", help="印出指定站各小時的調度判斷門檻")
    p_thr.add_argument("--station", action="append", required=True, help="站號，可重複指定")
    p_thr.add_argument("--gap", type=float, default=5, help="快照間隔分鐘（預設 5）")
    return parser


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    if args.command == "collect":
        if args.interval <= 0:
            raise SystemExit("--interval 必須大於 0")
        csv_dir = None
        if args.csv:
            csv_dir = Path(args.csv)
            if not csv_dir.is_absolute():
                csv_dir = ROOT / csv_dir
        run_collector(args.db, args.interval, once=args.once, csv_dir=csv_dir)
    elif args.command == "detect":
        n = detect(args.db)
        print(f"偵測完成：restock_events 共 {n} 筆疑似調度事件。")
    elif args.command == "stats":
        print_stats(args.db)
    elif args.command == "thresholds":
        print_thresholds(args.db, args.station, args.gap)


if __name__ == "__main__":
    main()
