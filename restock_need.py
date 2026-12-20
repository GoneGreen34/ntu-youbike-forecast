"""用臺北市租借紀錄（trip_flow）推估每站「需要調度」的程度與時段。

借還紀錄裡看不到調度車，但看得出「需要調度」：
- 每天的淨流出 = 借車 − 還車（整天加總）。一站每天借走的比還回來的多，
  就得靠調度車補車才能一直有車借；反過來（淨流出為負）就得靠調度車把車移走，不然會滿站。
- 一天內的累積淨流：從 00:00 起逐小時累加「還車 − 借車」，取所有天的平均曲線。
  曲線最低點 = 一天中車最少、最需要補車的時間；最高點 = 車最多、最需要移車的時間。
- 平均淨流出 ÷ 總車位：比例越大，越需要調度。

平日（星期一～五）和週末（星期六、日）分開算；國定假日不另外區分（落在平日就算平日）。
期間（上課期間／寒假／暑假）依 academic_calendar.period_of() 判斷。

這個檔案不依賴 Streamlit，讀資料庫和計算都是一般函式，方便單獨測試；
app.py 只負責快取與畫面。
"""

from __future__ import annotations

import datetime as dt
import sqlite3
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

import academic_calendar

WEEKDAY = "平日"
WEEKEND = "週末"
DAY_TYPES = (WEEKDAY, WEEKEND)
MIN_DAYS = 10  # 樣本天數少於這個值時標註「樣本少」
HOURS = 24


def day_type(value) -> str:
    """星期一～五 =「平日」，星期六、日 =「週末」。value 可以是日期、datetime 或 'YYYY-MM-DD'。"""
    day = dt.date.fromisoformat(value[:10]) if isinstance(value, str) else value
    return WEEKEND if day.weekday() >= 5 else WEEKDAY


def time_label(point: int) -> str:
    """累積曲線上第 point 個點（0～24）的時間：0 = 00:00（一天開始），24 = 24:00（一天結束）。"""
    return f"{int(point):02d}:00"


# ---------------------------------------------------------------- 讀資料（唯讀、查完即關）
def connect_readonly(db_path) -> sqlite3.Connection:
    """以唯讀模式開資料庫；背景收集器正在寫入時最多等 5 秒，不會鎖住它。"""
    return sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True, timeout=5)


def load_daily_flow(conn: sqlite3.Connection) -> pd.DataFrame:
    """全部站點每天的借車、還車總數：station_id, obs_date, rent, ret。

    trip_flow 只記有借還的小時，沒有紀錄的小時視為 0；站點整天都沒有紀錄的日期不算進樣本天數。
    """
    return pd.read_sql_query(
        """
        SELECT station_id, obs_date, SUM(rent_count) AS rent, SUM(return_count) AS ret
        FROM trip_flow
        GROUP BY station_id, obs_date
        """,
        conn,
    )


def load_hourly_flow(conn: sqlite3.Connection, station_id: str) -> pd.DataFrame:
    """單一站點每天每小時的借車、還車：station_id, obs_date, hour, rent, ret（走主鍵索引）。"""
    return pd.read_sql_query(
        """
        SELECT station_id, obs_date, hour, rent_count AS rent, return_count AS ret
        FROM trip_flow
        WHERE station_id = ?
        ORDER BY obs_date, hour
        """,
        conn,
        params=[str(station_id)],
    )


# ---------------------------------------------------------------- 篩選日期
def select_days(frame: pd.DataFrame, which_day_type: str, period_names: Iterable[str] | None) -> pd.DataFrame:
    """只留 obs_date 屬於指定「平日／週末」、且期間在 period_names 裡的列；period_names=None 不篩期間。"""
    if which_day_type not in DAY_TYPES:
        raise ValueError(f"which_day_type 必須是 {DAY_TYPES}，收到 {which_day_type!r}")
    if frame.empty:
        return frame.copy()
    names = None if period_names is None else set(period_names)
    keep = {}
    for day in frame["obs_date"].unique():
        ok = day_type(str(day)) == which_day_type
        if ok and names is not None:
            ok = academic_calendar.period_of(str(day)) in names
        keep[day] = ok
    return frame[frame["obs_date"].map(keep).astype(bool)].copy()


# ---------------------------------------------------------------- 計算
def daily_need(daily: pd.DataFrame, capacity: Mapping[str, float] | None = None) -> pd.DataFrame:
    """每站的樣本天數、每天平均／中位數淨流出（借 − 還）與佔總車位比例。

    daily：load_daily_flow() 的格式（已用 select_days 篩好日期），每站每天一列。
    回傳以 station_id 為索引：days, mean_net, median_net, capacity, ratio, few_days。
    ratio = mean_net ÷ 總車位（沒有總車位或為 0 時是 NaN）；few_days = 樣本天數 < MIN_DAYS。
    """
    columns = ["days", "mean_net", "median_net", "capacity", "ratio", "few_days"]
    if daily.empty:
        return pd.DataFrame(columns=columns).rename_axis("station_id")
    frame = daily.assign(net=daily["rent"] - daily["ret"], station_id=daily["station_id"].astype(str))
    out = frame.groupby("station_id")["net"].agg(days="count", mean_net="mean", median_net="median")
    caps = pd.Series(dict(capacity or {}), dtype=float)
    caps.index = caps.index.astype(str)
    out["capacity"] = caps.reindex(out.index)
    out["ratio"] = out["mean_net"] / out["capacity"].where(out["capacity"] > 0)
    out["few_days"] = out["days"] < MIN_DAYS
    return out[columns]


def cumulative_curve(hourly: pd.DataFrame) -> pd.Series:
    """一天內累積淨流（還車 − 借車）的平均曲線，索引 0～24（0 = 00:00 起點，恆為 0）。

    第 h 點 = 00:00 到 h:00 之間「還車 − 借車」的累積；先每天各自累加（沒有紀錄的小時算 0），
    再對所有樣本天取平均。沒有資料時回傳空的 Series。
    """
    if hourly.empty:
        return pd.Series(dtype=float)
    frame = hourly.assign(flow=hourly["ret"] - hourly["rent"])
    table = frame.pivot_table(index="obs_date", columns="hour", values="flow", aggfunc="sum", fill_value=0)
    table = table.reindex(columns=range(HOURS), fill_value=0)
    cumulative = table.cumsum(axis=1).mean(axis=0)
    curve = pd.concat([pd.Series([0.0], index=[0]), pd.Series(cumulative.to_numpy(float), index=range(1, HOURS + 1))])
    return curve.astype(float)


def curve_extremes(curve: pd.Series) -> tuple[int, int]:
    """(最低點, 最高點) 的位置（0～24）；同樣的值取最早出現的。"""
    return int(curve.idxmin()), int(curve.idxmax())


def station_need(hourly: pd.DataFrame, capacity: float | None = None) -> dict | None:
    """單一站點（hourly 已用 select_days 篩好日期）的摘要；沒有資料時回傳 None。

    回傳 days, mean_net, median_net, capacity, ratio, few_days, curve,
    low_point, high_point（曲線最低／最高點的位置 0～24）, swing（最高 − 最低，一天內車數起伏）。
    """
    if hourly.empty:
        return None
    daily = hourly.groupby(["station_id", "obs_date"], as_index=False)[["rent", "ret"]].sum()
    sid = str(hourly["station_id"].iloc[0])
    row = daily_need(daily, None if capacity is None else {sid: capacity}).iloc[0]
    curve = cumulative_curve(hourly)
    low, high = curve_extremes(curve)
    return {
        "days": int(row["days"]),
        "mean_net": float(row["mean_net"]),
        "median_net": float(row["median_net"]),
        "capacity": None if pd.isna(row["capacity"]) else float(row["capacity"]),
        "ratio": None if pd.isna(row["ratio"]) else float(row["ratio"]),
        "few_days": bool(row["few_days"]),
        "curve": curve,
        "low_point": low,
        "high_point": high,
        "swing": float(curve.max() - curve.min()),
    }


def need_ranking(need: pd.DataFrame, top_n: int = 10) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(最需要補車, 最需要移車) 前 top_n 站：只排有總車位的站。

    補車：ratio > 0，由大到小；移車：ratio < 0，由小到大（負得越多越前面）。
    """
    valid = need[need["ratio"].notna()]
    restock = valid[valid["ratio"] > 0].sort_values(["ratio", "mean_net"], ascending=False).head(top_n)
    remove = valid[valid["ratio"] < 0].sort_values(["ratio", "mean_net"], ascending=True).head(top_n)
    return restock, remove
