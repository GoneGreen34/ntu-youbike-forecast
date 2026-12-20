"""從本機的 ntu_youbike.db（約 200 MB）產生放上網路用的 web_data.db（< 50 MB）。

為什麼放在 tools/：這是開發者在本機執行的工具，網頁和收集器執行時都不需要它
（跟 tools/ 裡其他診斷腳本放在一起，專案根目錄只留網頁與 step 腳本）。

用法（在專案資料夾執行）::

    python tools/build_web_db.py                     # 產生 web_data.db
    python tools/build_web_db.py --export-live-csv   # 另外把 live_snapshot 匯出成 data/live/日期.csv

ntu_youbike.db 只用唯讀模式（mode=ro）開啟，不會寫入；背景收集器可以繼續執行。

web_data.db 的內容與彙總方式
----------------------------
網頁（app.py、step3、restock_need、step6 的偵測）實際會讀的資料表和欄位：

* station_status（推算的歷史車況，32 萬列）→ 不放原始資料，改放網頁用到的查詢結果，
  而且直接呼叫 app.py／step3 裡「同一個查詢函式」算出來，數字完全一樣：
  - web_slot_summary：app.load_data() 的時段彙整表（站 × 星期 × 30 分鐘 × 晴雨的平均車數）。
  - web_stations：每站最新一筆（app.load_data() 的站點清單）。
  - web_curve：step3 get_station_24h_curve() 用的每站 × 星期 × 晴雨 × 30 分鐘平均（只算整分秒 = 00 的資料）。
  - web_station_names：step6 load_station_ids() 的站號 → 站名。
  - web_meta：總筆數、半小時批次數、data_source 筆數、欄位型別等單一數字。
* trip_flow（真實租借紀錄，113 萬列）→ 每一列都保留（站、日期、小時、借車、還車），
  只拿掉 source_month 欄位、改成 WITHOUT ROWID 表；只有「租借紀錄涵蓋幾個月」要用 source_month，
  這個結果先算好放在 web_meta.trip_coverage。
* weather_hourly（逐時天氣，1 萬列）→ 原封不動複製。
* live_snapshot、restock_events → 不放。雲端的即時快照放在 data/live/*.csv（GitHub Actions 收集），
  疑似調度事件由網頁從 CSV 現算。
* 預測模型只讀 models/*.json，不用資料庫。
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

import app  # noqa: E402  （只用裡面不依賴 Streamlit 畫面的查詢函式）
import app_config  # noqa: E402
import step3_prediction_engine as step3  # noqa: E402
import step6_live_collector as live_collector  # noqa: E402

SOURCE_DB = app_config.LOCAL_DB_PATH
OUTPUT_DB = app_config.WEB_DB_PATH
SIZE_LIMIT_MB = 50


def _plain(value):
    """numpy 數字 → Python 數字（sqlite3 才存得進去，值不變）。"""
    return value.item() if hasattr(value, "item") else value


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _create_untyped(conn: sqlite3.Connection, table: str, columns: list[str], key: list[str] | None = None) -> None:
    """欄位不宣告型別：存進去的值（整數、浮點數、文字、NULL）讀出來完全一樣，不會被型別轉換。"""
    cols = ", ".join(_quote(c) for c in columns)
    if key:
        cols += f", PRIMARY KEY ({', '.join(_quote(c) for c in key)})"
    conn.execute(f"CREATE TABLE {table} ({cols})" + (" WITHOUT ROWID" if key else ""))


def _insert(conn: sqlite3.Connection, table: str, rows: list[tuple]) -> None:
    if rows:
        conn.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(rows[0]))})", rows)


def build(source: Path = SOURCE_DB, output: Path = OUTPUT_DB) -> dict[str, int]:
    tmp = output.with_name(output.name + ".tmp")
    tmp.unlink(missing_ok=True)
    counts: dict[str, int] = {}
    with closing(live_collector.connect_readonly(source)) as src, closing(sqlite3.connect(tmp)) as out:
        # ---- station_status → 網頁用的查詢結果（跟 app.load_data() 同一個函式）
        summary = app.query_station_status_summary(src)
        slot = summary["slot_summary"]
        _create_untyped(out, app.WEB_SLOT_TABLE, list(slot.columns))
        _insert(out, app.WEB_SLOT_TABLE, [tuple(_plain(v) for v in row) for row in slot.itertuples(index=False)])
        counts[app.WEB_SLOT_TABLE] = len(slot)

        cursor = src.execute(app.STATIONS_LATEST_SQL)
        station_cols = [item[0] for item in cursor.description]
        station_rows = cursor.fetchall()
        _create_untyped(out, app.WEB_STATIONS_TABLE, station_cols)
        _insert(out, app.WEB_STATIONS_TABLE, station_rows)
        counts[app.WEB_STATIONS_TABLE] = len(station_rows)

        # ---- step3 的 24 小時晴雨曲線：每站 × 星期 × 晴雨各查一次（跟網頁查單一站時同一個函式）
        curve_cols = ["station_id", "weekday", "is_rainy", "slot_idx", "bikes", "slots", "sample_count"]
        _create_untyped(out, step3.WEB_CURVE_TABLE, curve_cols, key=["station_id", "weekday", "is_rainy", "slot_idx"])
        sid_index = station_cols.index("station_id")
        station_ids = sorted({row[sid_index] for row in station_rows})
        curve_rows = []
        for sid in station_ids:
            for weekday in range(7):
                for rainy in (0, 1):
                    part = step3.query_station_status_curve(src, sid, weekday, rainy)
                    curve_rows += [
                        (sid, weekday, rainy, *(_plain(v) for v in row))
                        for row in part[["slot_idx", "bikes", "slots", "sample_count"]].itertuples(index=False)
                    ]
        _insert(out, step3.WEB_CURVE_TABLE, curve_rows)
        counts[step3.WEB_CURVE_TABLE] = len(curve_rows)

        names = live_collector.load_station_ids(src)
        out.execute("CREATE TABLE web_station_names (station_id TEXT PRIMARY KEY, station_name TEXT)")
        _insert(out, "web_station_names", sorted(names.items()))
        counts["web_station_names"] = len(names)

        # ---- trip_flow：每一列都保留，只拿掉 source_month
        out.execute(
            """
            CREATE TABLE trip_flow (
                station_id TEXT NOT NULL,
                obs_date TEXT NOT NULL,
                hour INTEGER NOT NULL,
                rent_count INTEGER NOT NULL,
                return_count INTEGER NOT NULL,
                PRIMARY KEY (station_id, obs_date, hour)
            ) WITHOUT ROWID
            """
        )
        out.executemany(
            "INSERT INTO trip_flow VALUES (?, ?, ?, ?, ?)",
            src.execute(
                "SELECT station_id, obs_date, hour, rent_count, return_count FROM trip_flow "
                "ORDER BY station_id, obs_date, hour"
            ),
        )
        counts["trip_flow"] = out.execute("SELECT COUNT(*) FROM trip_flow").fetchone()[0]

        # ---- weather_hourly：原封不動
        create_sql = src.execute("SELECT sql FROM sqlite_master WHERE name = 'weather_hourly'").fetchone()[0]
        out.execute(create_sql)
        out.executemany("INSERT INTO weather_hourly VALUES (?, ?, ?, ?, ?)",
                        src.execute("SELECT obs_date, hour, temperature, precipitation_mm, is_rainy FROM weather_hourly"))
        counts["weather_hourly"] = out.execute("SELECT COUNT(*) FROM weather_hourly").fetchone()[0]

        # ---- 單一數字
        meta = {
            "total_rows": summary["total_rows"],
            "batch_count": summary["batch_count"],
            "station_column_types": summary["column_types"],
            "source_counts": app.query_source_counts(src),
            "trip_coverage": app.query_trip_coverage(src),
            "built_at": app_config.taipei_now().strftime("%Y-%m-%d %H:%M:%S"),
            "built_from": SOURCE_DB.name,
        }
        out.execute(f"CREATE TABLE {app.WEB_META_TABLE} (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        _insert(out, app.WEB_META_TABLE, [(k, json.dumps(v, ensure_ascii=False)) for k, v in meta.items()])
        counts[app.WEB_META_TABLE] = len(meta)
        out.commit()
        out.execute("VACUUM")
    tmp.replace(output)
    return counts


def export_live_csv(source: Path = SOURCE_DB, csv_dir: Path = app_config.LIVE_CSV_DIR) -> int:
    """把 live_snapshot 依抓取日期（fetched_at，臺灣時間）附加到 csv_dir/YYYY-MM-DD.csv。

    已經在任何一個 CSV 裡的 (station_id, info_time) 不重複寫入；依寫入順序（rowid）匯出，
    跟資料表 INSERT OR IGNORE 一樣保留第一次的那一筆。回傳新寫入的筆數。
    """
    seen = {(row[0], row[1]) for row in live_collector.read_live_csv(csv_dir)}
    by_date: dict[str, list[tuple]] = {}
    with closing(live_collector.connect_readonly(source)) as src:
        if "live_snapshot" not in app.table_names(src):
            return 0
        columns = ", ".join(live_collector.LIVE_COLUMNS)
        for row in src.execute(f"SELECT {columns} FROM live_snapshot ORDER BY rowid"):
            if (row[0], row[1]) in seen:
                continue
            seen.add((row[0], row[1]))
            by_date.setdefault(str(row[3])[:10], []).append(row)
    written = 0
    csv_dir.mkdir(parents=True, exist_ok=True)
    for day, rows in sorted(by_date.items()):
        path = csv_dir / f"{day}.csv"
        is_new = not path.exists()
        with path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            if is_new:
                writer.writerow(live_collector.LIVE_COLUMNS)
            writer.writerows([["" if v is None else str(v) for v in row] for row in rows])
        written += len(rows)
    return written


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="從 ntu_youbike.db 產生放上網路用的 web_data.db")
    parser.add_argument("--export-live-csv", action="store_true",
                        help="另外把 live_snapshot 匯出到 data/live/YYYY-MM-DD.csv（雲端從這些檔案接著收集）")
    args = parser.parse_args()
    if not SOURCE_DB.exists():
        raise SystemExit(f"找不到 {SOURCE_DB.name}，這個工具要在有完整資料庫的電腦上執行。")
    counts = build()
    size_mb = OUTPUT_DB.stat().st_size / 1_000_000
    print(f"已產生 {OUTPUT_DB.name}：{size_mb:.1f} MB")
    for table, count in counts.items():
        print(f"  {table}: {count:,} 列")
    if size_mb >= SIZE_LIMIT_MB:
        raise SystemExit(f"{OUTPUT_DB.name} 有 {size_mb:.1f} MB，超過 {SIZE_LIMIT_MB} MB")
    if args.export_live_csv:
        print(f"live_snapshot 匯出到 data/live/：新增 {export_live_csv():,} 筆")


if __name__ == "__main__":
    main()
