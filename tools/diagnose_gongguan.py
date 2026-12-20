"""診斷捷運公館站平日晴天半小時歷史基準。"""

import sqlite3
from pathlib import Path


DB_PATH = Path(__file__).resolve().parent.parent / "ntu_youbike.db"
TIMES = ("06:30", "07:30", "08:00", "08:30", "09:00", "12:00",
         "12:30", "17:00", "17:30", "18:00", "22:00")

with sqlite3.connect(DB_PATH) as conn:
    rows = conn.execute(
        """
        SELECT station_name, substr(scraped_at, 12, 5) AS time_label,
               ROUND(AVG(available_bikes), 2) AS avg_bikes,
               ROUND(AVG(available_slots), 2) AS avg_slots
        FROM station_status
        WHERE station_name LIKE '%捷運公館%'
          AND is_rainy = 0
          AND CAST(strftime('%w', scraped_at) AS INTEGER) BETWEEN 1 AND 5
          AND substr(scraped_at, 12, 5) IN
              ('06:30', '07:30', '08:00', '08:30', '09:00', '12:00',
               '12:30', '17:00', '17:30', '18:00', '22:00')
        GROUP BY station_name, substr(scraped_at, 12, 5)
        ORDER BY station_name, time_label
        """,
    ).fetchall()

print("目前捷運公館站平日無雨診斷")
for row in rows:
    print(f"{row[0]} | {row[1]} | 平均可借 {row[2]} | 平均空位 {row[3]}")
if not rows:
    raise SystemExit("找不到符合 station_name LIKE '%捷運公館%' 的資料。")
