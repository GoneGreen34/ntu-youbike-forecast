"""臺大學年行事曆：判斷某一天屬於「上課期間」「寒假」「暑假」。

資料來源
--------
臺大教務處行事曆頁面 https://www.aca.ntu.edu.tw/w/aca/calendar 提供的 Excel 檔：
- 「114 學年度行事曆（115/03/24 修正）」
- 「115 學年度行事曆（115/09/08 修正）」

下面 PERIODS 的每一段都註明出自哪一份行事曆。兩個地方不是逐字照抄：
- 行事曆上的暑假寫「約至 8 月底」，這裡把暑假算到下一學年第一學期上課開始的前一天
  （例如 2026-06-15～2026-09-06），因為 9/1～9/6 還沒開學，借車量跟暑假相近
  （租借紀錄抽查：2026-09-02 全區約 1.5 萬次、2026-09-08 約 2.5 萬次）。
- 寒假最後一天（週五）到下學期上課開始（週一）之間的週末沒有上課，也算寒假
  （2026-02-21～22、2027-02-20～21）。

「上課期間」包含學期中的連假、期中考週與期末考週；行事曆上的單日放假（例如春假、
國定假日）不改變期間。國定假日與補班日另外用檔案後半的 `day_kind()`、`is_holiday()` 判斷
（資料：政府行政機關辦公日曆表，`data/holidays.csv`）。

表格範圍以外的日期
------------------
PERIODS 只涵蓋 2025-09-01（114 學年度第一學期上課開始）到 2027-09-03（115 學年度暑假
最後一天）。範圍以外的日期無法從行事曆判斷，`period_of()` 回傳 UNKNOWN（「未知」），
不會用往年日期推測；呼叫的程式要自己決定怎麼處理（例如 step5 的 `predict()` 會丟出
ValueError）。新學年度的行事曆公布後，在 PERIODS 後面加上新的幾段即可。
"""

from __future__ import annotations

import datetime as dt

SCHOOL = "上課期間"
WINTER = "寒假"
SUMMER = "暑假"
UNKNOWN = "未知"
PERIOD_NAMES = (SCHOOL, WINTER, SUMMER)

SOURCE_114 = "臺大教務處 114 學年度行事曆（115/03/24 修正）"
SOURCE_115 = "臺大教務處 115 學年度行事曆（115/09/08 修正）"

# (開始日, 結束日（含）, 期間, 說明與來源)；依日期排序、首尾相接、不重疊。
PERIODS: tuple[tuple[dt.date, dt.date, str, str], ...] = (
    (dt.date(2025, 9, 1), dt.date(2025, 12, 21), SCHOOL,
     f"114 學年度第一學期（2025-09-01 上課開始）｜{SOURCE_114}"),
    (dt.date(2025, 12, 22), dt.date(2026, 2, 22), WINTER,
     f"114 學年度寒假（行事曆至 2026-02-20，2/21～22 是開學前的週末，一併算寒假）｜{SOURCE_114}"),
    (dt.date(2026, 2, 23), dt.date(2026, 6, 14), SCHOOL,
     f"114 學年度第二學期（2026-02-23 上課開始）｜{SOURCE_114}"),
    (dt.date(2026, 6, 15), dt.date(2026, 9, 6), SUMMER,
     f"114 學年度暑假（行事曆寫約至 8 月底，算到 115 學年度開學前一天）｜{SOURCE_114}、{SOURCE_115}"),
    (dt.date(2026, 9, 7), dt.date(2026, 12, 27), SCHOOL,
     f"115 學年度第一學期（2026-09-07 上課開始）｜{SOURCE_115}"),
    (dt.date(2026, 12, 28), dt.date(2027, 2, 21), WINTER,
     f"115 學年度寒假（行事曆至 2027-02-19，2/20～21 是開學前的週末，一併算寒假）｜{SOURCE_115}"),
    (dt.date(2027, 2, 22), dt.date(2027, 6, 13), SCHOOL,
     f"115 學年度第二學期（2027-02-22 上課開始）｜{SOURCE_115}"),
    (dt.date(2027, 6, 14), dt.date(2027, 9, 3), SUMMER,
     f"115 學年度暑假｜{SOURCE_115}"),
)

FIRST_DATE = PERIODS[0][0]
LAST_DATE = PERIODS[-1][1]


def _to_date(value) -> dt.date:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        return dt.date.fromisoformat(value[:10])
    if hasattr(value, "date"):  # pandas.Timestamp
        return value.date()
    raise TypeError(f"無法把 {value!r} 當成日期")


def period_of(value) -> str:
    """回傳「上課期間」「寒假」「暑假」其中之一；不在行事曆範圍內時回傳「未知」（UNKNOWN）。

    value 可以是 datetime.date、datetime.datetime、pandas.Timestamp 或 'YYYY-MM-DD' 字串。
    行事曆範圍：FIRST_DATE（2025-09-01）～ LAST_DATE（2027-09-03），兩端都包含；
    範圍外不推測，一律回傳「未知」。
    """
    day = _to_date(value)
    for start, end, name, _ in PERIODS:
        if start <= day <= end:
            return name
    return UNKNOWN


def period_span(value) -> tuple[dt.date, dt.date] | None:
    """包含 value 這一天的那一段的 (開始日, 結束日)；不在行事曆範圍內時回傳 None。"""
    day = _to_date(value)
    for start, end, _, _ in PERIODS:
        if start <= day <= end:
            return start, end
    return None


def next_change(value) -> tuple[dt.date, str] | None:
    """value 之後第一次換期間的 (日期, 新期間)；value 在範圍外或已是最後一段時回傳 None。"""
    span = period_span(value)
    if span is None or span[1] >= LAST_DATE:
        return None
    first = span[1] + dt.timedelta(days=1)
    return first, period_of(first)


# ================================================================ 國定假日與補班日
# 政府行政機關辦公日曆表：判斷某一天是不是「落在平日的放假日」或「週六補班日」。
#
# 資料來源
# --------
# 政府資料開放平臺 data.gov.tw「中華民國政府行政機關辦公日曆表」（資料集 14718，
# 提供機關：行政院人事行政總處），2026-12-20 下載以下三個 CSV，合併成 `data/holidays.csv`：
# - 114年中華民國政府行政機關辦公日曆表(1141020更新).csv（2025 年）
# - 115年中華民國政府行政機關辦公日曆表.csv（2026 年）
# - 116年中華民國政府行政機關辦公日曆表_utf8bom.csv（2027 年）
# 原始欄位「西元日期、星期、是否放假（0 上班、2 放假）、備註」；`data/holidays.csv` 只保留
# date（YYYY-MM-DD）、is_holiday（1 放假、0 上班）、name（原始備註，例如「國慶日」「補假」
# 「補行上班」；一般週末沒有備註）。涵蓋 2025-01-01～2027-12-31，範圍外的日期回傳 None，
# 不推測。
#
# 週末本來就放假，所以要另外區分的是：
# - 平日放假（WEEKDAY_HOLIDAY）：星期一～五，但日曆表寫放假（例如國慶日、補假、春節）。
# - 補班日（MAKEUP_WORKDAY）：星期六、日，但日曆表寫上班（「補行上班」）。
#

import csv as _csv
from pathlib import Path as _Path

HOLIDAY_CSV = _Path(__file__).resolve().parent / "data" / "holidays.csv"
HOLIDAY_SOURCE = ("政府資料開放平臺 data.gov.tw「中華民國政府行政機關辦公日曆表」"
                  "（資料集 14718，行政院人事行政總處；2025～2027 年，2026-12-20 下載）")

WORKDAY = "平日"
WEEKEND = "週末"
WEEKDAY_HOLIDAY = "平日放假"
MAKEUP_WORKDAY = "補班日"

_HOLIDAYS: dict[dt.date, tuple[bool, str]] | None = None


def load_holidays(path=HOLIDAY_CSV) -> dict[dt.date, tuple[bool, str]]:
    """讀 data/holidays.csv → {日期: (是否放假, 名稱)}；第一次讀完後快取。"""
    global _HOLIDAYS
    if _HOLIDAYS is None or path != HOLIDAY_CSV:
        table = {}
        with open(path, encoding="utf-8", newline="") as fh:
            for row in _csv.DictReader(fh):
                table[dt.date.fromisoformat(row["date"])] = (row["is_holiday"] == "1", row["name"])
        if path != HOLIDAY_CSV:
            return table
        _HOLIDAYS = table
    return _HOLIDAYS


def holiday_range() -> tuple[dt.date, dt.date]:
    table = load_holidays()
    return min(table), max(table)


def is_holiday(value) -> bool | None:
    """日曆表上這天放不放假（週末通常也是 True）；不在 2025～2027 範圍內時回傳 None。"""
    entry = load_holidays().get(_to_date(value))
    return None if entry is None else entry[0]


def holiday_name(value) -> str | None:
    """日曆表備註（例如「國慶日」「補假」「補行上班」）；沒有備註時回傳空字串，範圍外回傳 None。"""
    entry = load_holidays().get(_to_date(value))
    return None if entry is None else entry[1]


def day_kind(value) -> str:
    """回傳 WORKDAY（平日）、WEEKEND（週末）、WEEKDAY_HOLIDAY（平日放假）、
    MAKEUP_WORKDAY（補班日）其中之一；不在日曆表範圍內時回傳 UNKNOWN。"""
    day = _to_date(value)
    off = is_holiday(day)
    if off is None:
        return UNKNOWN
    weekend = day.weekday() >= 5
    if weekend:
        return WEEKEND if off else MAKEUP_WORKDAY
    return WEEKDAY_HOLIDAY if off else WORKDAY


def is_weekday_holiday(value) -> bool:
    return day_kind(value) == WEEKDAY_HOLIDAY


def is_makeup_workday(value) -> bool:
    return day_kind(value) == MAKEUP_WORKDAY
