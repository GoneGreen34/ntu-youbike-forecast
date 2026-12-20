"""輸出捷運公館站 2 號出口修正後的星期一晴雨半小時驗證表。"""

import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "ntu_youbike.db"
TARGET = "%捷運公館站(2號出口)%"


def status(bikes: float, capacity: int) -> str:
    ratio = bikes / max(capacity, 1)
    if ratio < 0.12:
        return "🔴 缺車"
    if ratio < 0.30:
        return "🟡 注意"
    return "🟢 充裕"


with sqlite3.connect(DB_PATH) as conn:
    name_row = conn.execute(
        "SELECT station_name FROM station_status WHERE station_name LIKE ? LIMIT 1",
        (TARGET,),
    ).fetchone()
    if name_row is None:
        raise SystemExit("找不到捷運公館站(2號出口)。")
    station_name = name_row[0]
    capacity = conn.execute(
        "SELECT MAX(total_capacity) FROM station_status WHERE station_name = ?",
        (station_name,),
    ).fetchone()[0]
    print(f"站點：{station_name}｜總容量：{capacity}")
    print("星期一（平日）06:00~22:00 每 30 分鐘")
    print("時間 | ☀️ 無雨可借/空位 | 🌧️ 有雨可借/空位 | 晴天狀態 | 雨天狀態")
    for hour in range(6, 23):
        for minute in (0, 30):
            label = f"{hour:02d}:{minute:02d}"
            values = []
            for is_rainy in (0, 1):
                values.append(conn.execute(
                    """
                    SELECT AVG(available_bikes), AVG(available_slots)
                    FROM station_status
                    WHERE station_name = ?
                      AND is_rainy = ?
                      AND CAST(strftime('%w', scraped_at) AS INTEGER) = 1
                      AND substr(scraped_at, 12, 5) = ?
                    """,
                    (station_name, is_rainy, label),
                ).fetchone())
            print(
                f"{label} | {values[0][0]:.1f}/{values[0][1]:.1f} | "
                f"{values[1][0]:.1f}/{values[1][1]:.1f} | "
                f"{status(values[0][0], capacity)} | {status(values[1][0], capacity)}"
            )
