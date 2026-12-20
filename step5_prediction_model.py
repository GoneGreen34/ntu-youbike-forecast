"""Step 5：每站每小時借車／還車次數預測模型（真實租借紀錄 + 真實逐時天氣 + 臺大行事曆）。

用途
----
以 `trip_flow`（每站每天每小時的借車、還車次數）與 `weather_hourly`（逐時氣溫、雨量）
訓練一個可以解釋的預測模型，預測某站某天某小時的借車次數與還車次數，並在測試月份上
和「歷史平均」基準方法、以及舊版模型比較準確度。模型參數存在 `models/`，`predict()`
只讀參數檔，不需要重新訓練。

方法
----
1. 基準方法：訓練集中「站點 × 是否週末 × 小時」的平均借車數、平均還車數（全部期間）。
2. 模型（借車、還車各一組）：

       預測值 = 底(站, 模型用的星期幾, 小時)
                × exp(b0 + Σ 全站共用係數 × 特徵)
                × 該站的寒暑假乘數（只在寒暑假，可選）
                × 該站的下雨乘數（只在下雨小時，可選）
                × 該站的近期水準乘數（可選）

   - 國定假日與補班日：`academic_calendar.day_kind()`（政府行政機關辦公日曆表，
     `data/holidays.csv`）把每天分成平日、週末、平日放假、補班日。holiday_dow 不是 None 時，
     平日放假改用星期 holiday_dow（5 星期六、6 星期日）的底與特徵（週末型），補班日改用
     星期五（MAKEUP_DOW）；holiday_feature 不是 False 時再加假日指標（× 時段），分法有
     single（True，全部平日放假共用）、period（上課期間／寒暑假分開）、cny（春節連假／其他分開）、
     cny_only（只有春節連假）、festival（民俗節日連假／其他分開）、festival_cny（三組）。
     春節連假、民俗節日連假依 data/holidays.csv 的連續放假與備註判斷（lunar_new_year_days()、
     festival_days()）。兩者都由驗證集決定（第 1 步與第 5 步）。
   - 期間：每一天用 `academic_calendar.period_of()`（臺大教務處 114、115 學年度行事曆）
     分成「上課期間」「寒假」「暑假」。寒暑假沒有上課，借車量跟上課期間差很多
     （全區每日平均借車：上課期間約 2.6 萬、寒假約 1.3 萬、暑假約 1.9 萬次），
     混在一起算會把上課期間的平均拉低。寒暑假的處理方式有三種，由驗證集決定：
     · none（舊版）：不分期間。
     · features：底仍用全部資料，全站共用修正多加「寒暑假 × 時段 × 是否週末」指標
       （寒假、暑假各 5 × 2 = 10 個）。
     · split：底只用上課期間的資料計算（上課期間完全沒有資料的格子才用全部資料補），
       寒暑假改由上面那 20 個指標修正；exp(係數) 就是「寒假平日早上的借車是上課期間的幾倍」
       這類全站共用的乘數。
   - 各站寒暑假乘數（period_mode 不是 none 時可選）：全站共用修正之後，每站在
     「寒假平日、寒假週末、暑假平日、暑假週末」4 格分別算 (實際 + k) ÷ (預測 + k)，
     k 由驗證集選。大於 1 代表這站寒暑假掉得比全站平均少（例如校外的捷運站），
     小於 1 代表掉得更多（例如校內宿舍、系館附近的站）。
   - 底：有三種細緻度可選，由驗證集決定。
     「站 × 是否週末 × 小時」、「站 × 平日／週六／週日 × 小時」、
     「站 × 星期幾 × 小時」。後兩種的格子平均會往同站「是否週末 × 小時」的平均收縮：
     底 = (格子內總和 + k × 較粗平均) ÷ (格子內樣本數 + k)，k 由驗證集選。
     另外可選擇用指數衰減加權（半衰期以月計，由驗證集選），讓較近的資料權重較大；
     加權時樣本數改用權重總和。
   - 全站共用修正：帶 offset（log 底）的 Poisson 對數線性迴歸，加 ridge（L2）正則化，
     用 numpy 寫的牛頓法（IRLS）求解。修正特徵只跟「日期、小時、天氣、期間」有關，
     可以先把同一個日期小時的所有站加總（實際次數總和、底的總和），
     在約一萬列的彙總資料上擬合，結果和逐列擬合的 Poisson 概似相同。
     exp(係數) 就是一個乘數，例如 0.8 代表比底少 20%。
   - 各站下雨乘數：全站共用修正（與寒暑假乘數）之後，每站分別計算下雨小時的「實際 ÷ 預測」，
     並除以同站沒下雨小時的「實際 ÷ 預測」（去掉該站整體偏高或偏低的部分），
     再往 1 收縮：乘數 = (下雨實際 + k) ÷ (c × 下雨預測 + k)，
     c = 沒下雨實際 ÷ 沒下雨預測，k 由驗證集選。乘數小於 1 代表這站下雨時
     掉得比全站共用的下雨修正更多（比較怕雨），大於 1 代表比較不受雨影響。
     借車、還車分開算。
   - 近期水準乘數：每站用擬合資料最後 W 週的「實際 ÷ 預測」，往 1 收縮：
     (實際 + k) ÷ (預測 + k)，W 與 k 由驗證集選。可選擇平日型、週末型分開
     （各自計算再往共用值收縮，強度 level_split_k），由驗證集決定。
   - 異常日：全區當天借車 < 同類型日子（期間 × 上班日／放假日）中位數 × ANOMALY_RATIO（0.2）。
     驗證集與測試集評估時一律排除（測試集另外列出不排除的結果）；擬合時是否排除由驗證集決定。
3. 選模型：上面每一種組合都在驗證集上算 MAE（借車、還車平均）。
   「舊版」= 寒暑假處理前存檔的設定（PREVIOUS_CFG），在同一份擬合／驗證資料上重算；
   「新版」= 有處理寒暑假（period_mode 不是 none）的組合中驗證 MAE 最低者；
   但如果「有各站下雨乘數」的最佳組合跟它差不到 RAIN_TIE_TOL（0.001），改用有各站
   下雨乘數的那個（介面區塊七的下雨影響排行要靠它區分各站）。
   新版驗證 MAE 比舊版低才用新版，否則用舊版，稱為「改良前」。
4. 逐步改良：從「改良前」開始依序嘗試 1 國定假日、2 近期水準平日／週末分開、3 擬合時排除異常日、
   4a 近期水準的週數與 k、4b 半衰期、4c 底的收縮 k、4d 再調一次平日／週末分開、
   5 平日放假的處理方式（假日指標分法 × 當星期幾）；每一步只在
   驗證集比較加之前／加之後，有變低才保留（`evaluation.json` 的 `validation.improvement_steps`）。
   最後的設定（改良後）用整個訓練集重新擬合後存檔。

目前結果（2026-12-20 訓練，數字與 `models/evaluation.json` 相同）
----------------------------------------------------------------
- 改良前（上一版存檔）：底 = 站 × 星期幾 × 小時（k = 20）、半衰期 6 個月、split、各站寒暑假
  乘數 k = 200、各站下雨乘數 k = 2000、近期水準（最後 2 週、k = 50）、ridge λ = 1；
  驗證 MAE 借車 4.2082、還車 3.8537。
- 改良後（存檔）：平日放假當星期日＋「平日放假 × 時段」指標、近期水準 k = 20（平日週末共用）、
  半衰期 3 個月、底的收縮 k = 10，其餘相同；擬合時不排除異常日（排除會讓驗證變差）。
  驗證 MAE 借車 3.8910、還車 3.5185。
- 測試集（2026-10）MAE，排除異常日 2026-10-23：借車 基準 4.6189、改良前 3.8961、改良後 3.5241；
  還車 基準 4.2816、改良前 3.5401、改良後 3.1518。不排除：借車 基準 4.7711、改良前 3.9274、
  改良後 3.5920；還車 基準 4.4407、改良前 3.5814、改良後 3.2309。
- 第 5 步（平日放假的處理方式，21 種候選）在驗證集上都沒有比「當星期日＋全部共用的假日指標」好
  （最佳候選平均 MAE 3.70809 > 3.70471），所以存檔的設定不變；測試月份 10/09、10/26 兩天補假仍然
  預測偏低（約少 29%、30%）。

近期水準修正的意義與風險
------------------------
這個乘數描述的是「訓練資料最後幾週」這站比模型平常預測高或低多少，並假設這個偏差會
延續到預測的日期。存檔的模型用的是訓練集最後 2 週（2026-09-17～2026-09-30，上課期間），
在介面上預測未來時（例如寒假），這個乘數反映的是當時的狀況：站點施工或車柱數變動等
原因造成的偏差，不一定還存在。沒有處理寒暑假時，它在驗證集上讓 MAE 變差；底只用
上課期間並加上寒暑假修正之後，它在驗證集上讓 MAE 變好，所以被選進新版。
是否採用完全依驗證集決定，結果見 `models/evaluation.json` 的
`validation.selected_config.level_weeks`（null 代表沒有採用）。

特徵（只用資料中算得出來的資訊與臺大行事曆）
--------------------------------------------
- 站點、星期幾或是否週末、小時：放在底裡。
- 星期幾 × 時段：7 × 5 個指標（時段：0–5 深夜、6–9 早上、10–15 白天、16–19 傍晚、20–23 晚上）。
- 降雨強度 × 時段 × 是否週末：雨量分 4 級（≤0.1 mm 無雨、0.1–1、1–3、>3 mm；
  ≤0.1 mm 與 `is_rainy = 0` 的定義一致），無雨為參考組，共 3 × 5 × 2 個指標。
- 氣溫 × 是否週末：氣溫分 5 級（<15、15–20、20–25、25–30、≥30 °C）。
- 月份（可選）：12 個指標，是否使用由驗證集決定。
- 寒暑假 × 時段 × 是否週末（period_mode 不是 none 時）：上課期間為參考組，共 2 × 5 × 2 個指標。
- 假日指標 × 時段（holiday_feature 不是 False 時）：每組 5 個指標，組別見上面的分法。
期中期末考週、春假等行事曆上的單日放假都算「上課期間」；國定假日與補假由辦公日曆表判斷。

資料切分
--------
- 測試集：`trip_flow` 最後一個已經結束的月份（目前為 2026-10）。完全不用於訓練或調參數。
- 訓練集：其餘月份。
- 調參數：從訓練集中再拿最後一個月當驗證集，在其餘訓練月份上擬合，
  依驗證集的 MAE 選所有設定；選定後用整個訓練集重新擬合（舊版與新版都是），
  最後才在測試集上評估。
- 只出現在測試集、訓練集沒有資料的站，所有方法都無法預測，評估時排除並記錄站數。
- `trip_flow` 有日期不在 academic_calendar.py 範圍內時，train 會停下來，請先補行事曆。

執行方式
--------
    python step5_prediction_model.py train
    python step5_prediction_model.py predict --station 500101022 --date 2026-10-19 \
        --hour 7 --rain 0 --temp 25

`--station` 可以填站點代號或完整站名。輸出檔：
- `models/prediction_model.json`：基準平均表、各站各星期幾各小時的底、站名、
  特徵定義與係數、寒暑假處理方式（`period_mode`）、各站寒暑假乘數
  （`station_break_multiplier`）、各站下雨乘數（`station_rain_multiplier`）、近期水準乘數。
- `models/evaluation.json`：資料切分、驗證結果（各種組合、依期間分開的 MAE）與
  測試集評估指標（基準／舊版／新版）。

在其他程式中使用：
    from step5_prediction_model import predict
    rent, ret = predict("500101022", "2026-10-19", 7, 0.0, 25.0)
日期由 `academic_calendar.period_of()` 自動判斷期間；模型有處理寒暑假而日期不在
行事曆範圍內（2025-09-01～2027-09-03）時，`predict()` 丟出 ValueError。
"""

import argparse
import calendar
import datetime as dt
import itertools
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

import academic_calendar as cal
import app_config

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "ntu_youbike.db"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "prediction_model.json"
EVAL_PATH = MODEL_DIR / "evaluation.json"

TARGETS = ("rent", "return")
# 時段：0–5、6–9、10–15、16–19、20–23
BAND_EDGES = [6, 10, 16, 20]
BAND_NAMES = ["深夜0-5", "早上6-9", "白天10-15", "傍晚16-19", "晚上20-23"]
# 降雨強度：<=0.1 為無雨（與 is_rainy 定義一致）
RAIN_EDGES = [0.1, 1.0, 3.0]
RAIN_NAMES = ["無雨", "0.1-1mm", "1-3mm", ">3mm"]
# 氣溫分級
TEMP_EDGES = [15.0, 20.0, 25.0, 30.0]
TEMP_NAMES = ["<15", "15-20", "20-25", "25-30", ">=30"]
DOW_NAMES = ["一", "二", "三", "四", "五", "六", "日"]

# 全站共用修正的選項（與舊版相同）
RIDGE_GRID = [1.0, 10.0, 100.0, 1000.0]
MONTH_OPTIONS = [False, True]
# 底的細緻度：weekend = 是否週末（舊版）、daytype3 = 平日／週六／週日、dow = 星期幾
BASELINE_KINDS = ["weekend", "daytype3", "dow"]
SHRINK_GRID = [5.0, 20.0, 100.0]          # 往「是否週末」平均收縮的強度 k（樣本數單位）
DECAY_GRID = [None, 6.0, 12.0]            # 指數衰減半衰期（月）；None = 不加權
RAIN_K_GRID = [None, 20.0, 100.0, 500.0, 2000.0]   # 各站下雨乘數的收縮強度；None = 不用
LEVEL_WEEKS_GRID = [1, 2, 4]              # 近期水準：取最後幾週
LEVEL_K_GRID = [50.0, 200.0, 1000.0]      # 近期水準的收縮強度
DAYS_PER_MONTH = 30.4375
DAYTYPE3 = np.array([0, 0, 0, 0, 0, 1, 2])
WEEKEND_OF_DOW = np.array([0, 0, 0, 0, 0, 1, 1])

# 學期／寒暑假（academic_calendar.py，臺大教務處行事曆）
PERIOD_CODE = {cal.SCHOOL: 0, cal.WINTER: 1, cal.SUMMER: 2}
PERIOD_OF_CODE = {v: k for k, v in PERIOD_CODE.items()}
BREAKS = (1, 2)                               # 寒假、暑假的代碼
# 寒暑假的處理方式：
#   none     = 不分期間（舊版）
#   features = 底仍用全部資料，全站共用修正加「寒暑假 × 時段 × 是否週末」指標
#   split    = 底只用上課期間的資料，寒暑假改由「寒暑假 × 時段 × 是否週末」指標修正
PERIOD_MODES = ["none", "features", "split"]
BREAK_K_GRID = [None, 50.0, 200.0, 1000.0]    # 各站寒暑假乘數的收縮強度；None = 不用
RAIN_TIE_TOL = 0.001  # 驗證 MAE（借車、還車平均）差距小於這個值時，偏好有各站下雨乘數的組合

# 國定假日與補班日（academic_calendar.day_kind()，政府行政機關辦公日曆表）
HOL_NONE, HOL_WEEKDAY_HOLIDAY, HOL_MAKEUP = 0, 1, 2   # 每天的「假日代碼」
HOL_OF_KIND = {cal.WORKDAY: HOL_NONE, cal.WEEKEND: HOL_NONE,
               cal.WEEKDAY_HOLIDAY: HOL_WEEKDAY_HOLIDAY, cal.MAKEUP_WORKDAY: HOL_MAKEUP}
MAKEUP_DOW = 4            # 補班日（週六、日要上班）當成星期五（資料期間內沒有補班日，無法驗證）
HOLIDAY_DOW_OPTIONS = [None, 5, 6]   # 平日放假當成星期幾：None = 不處理、5 = 星期六、6 = 星期日
HOLIDAY_FEATURE_OPTIONS = [False, True]   # 是否加「平日放假 × 時段」5 個指標
# 假日指標的分法（holiday_feature 的值；True 等同 "single"，舊設定用 True）：
#   single   = 所有平日放假共用一組「平日放假 × 時段」（5 個）
#   period   = 上課期間的平日放假、寒暑假的平日放假各一組（10 個）
#   cny      = 春節連假一組、其他平日放假一組（10 個）
#   cny_only = 只有春節連假一組（5 個），其他平日放假只當成 holiday_dow 那天、不另外修正
#   festival     = 民俗節日連假（春節、清明、端午、中秋）的平日放假一組、其他平日放假一組（10 個）
#   festival_cny = 春節連假、其他民俗節日連假的平日放假、其他平日放假各一組（15 個）
HOLIDAY_MODES = ("single", "period", "cny", "cny_only", "festival", "festival_cny")
HOLIDAY_GROUPS = {
    "single": ("平日放假",),
    "period": ("上課期間平日放假", "寒暑假平日放假"),
    "cny": ("平日放假", "春節連假"),
    "cny_only": ("春節連假",),
    "festival": ("平日放假", "民俗節日連假"),
    "festival_cny": ("平日放假", "民俗節日連假", "春節連假"),
}
# 春節連假：辦公日曆表上連續放假（含週末）而且其中有這些備註的整段日子
CNY_NAMES = ("小年夜", "農曆除夕", "春節")
# 民俗節日連假：連續放假的一段日子裡有備註包含這些字（春節、清明、端午、中秋）
FESTIVAL_KEYWORDS = ("小年夜", "除夕", "春節", "清明", "掃墓", "端午", "中秋")
LEVEL_SPLIT_K_GRID = [20.0, 100.0, 500.0, 2000.0]   # 近期水準平日／週末分開時往共用值收縮的強度
# 第 4 步重新調整的候選值（只用驗證集決定）
RETUNE_LEVEL_WEEKS = [1, 2, 3, 4, 6]
RETUNE_LEVEL_K = [20.0, 50.0, 100.0, 200.0, 1000.0]
RETUNE_HALF_LIFE = [None, 3.0, 6.0, 9.0, 12.0]
RETUNE_SHRINK_K = [5.0, 10.0, 20.0, 50.0, 100.0]

# 異常日：全區當天借車總數低於「同類型日子」（同期間 × 上班日／放假日）中位數的 ANOMALY_RATIO 倍。
# 同類型的中位數只用訓練集的日子計算。
ANOMALY_RATIO = 0.2

# 寒暑假處理前存檔的版本（2026-12-20 上午訓練、驗證集選出），比較時稱為「舊版」
PREVIOUS_CFG = {"baseline": "dow", "shrink_k": 20.0, "half_life_months": None,
                "use_month": False, "ridge_lambda": 1.0, "rain_k": 500.0,
                "level_weeks": None, "level_k": None, "period_mode": "none", "break_k": None,
                "holiday_dow": None, "holiday_feature": False, "level_split_k": None,
                "exclude_anomalies": False}
CFG_KEYS = tuple(PREVIOUS_CFG)
# 這一輪（假日、近期水準分開、異常日）之前的設定沒有這些鍵，缺少時用這裡的值
EXTRA_DEFAULTS = {"holiday_dow": None, "holiday_feature": False, "level_split_k": None,
                  "exclude_anomalies": False}


def full_cfg(c):
    """補齊設定缺少的鍵（舊的組合表沒有假日等鍵）。"""
    return {k: c.get(k, EXTRA_DEFAULTS.get(k)) for k in CFG_KEYS}


# ---------------------------------------------------------------- 特徵
def _band(hour):
    return np.searchsorted(BAND_EDGES, np.asarray(hour), side="right")


def _rain_level(precip):
    # 右閉區間：0.1 → 0、1.0 → 1、3.0 → 2、>3 → 3
    return np.searchsorted(RAIN_EDGES, np.asarray(precip, dtype=float), side="left")


def _temp_level(temp):
    return np.searchsorted(TEMP_EDGES, np.asarray(temp, dtype=float), side="right")


def period_code(value):
    """日期 → 期間代碼（0 上課期間、1 寒假、2 暑假）；不在行事曆範圍內時丟出 ValueError。"""
    name = cal.period_of(value)
    if name == cal.UNKNOWN:
        raise ValueError(f"{value} 不在臺大行事曆範圍內（{cal.FIRST_DATE}～{cal.LAST_DATE}），"
                         "無法判斷是上課期間還是寒暑假；請先在 academic_calendar.py 補上行事曆")
    return PERIOD_CODE[name]


def holiday_code(value):
    """日期 → 假日代碼：0 一般（平日或週末）、1 平日放假、2 補班日。
    不在辦公日曆表範圍內（2025～2027 以外）時當成一般日子（0）。"""
    return HOL_OF_KIND.get(cal.day_kind(value), HOL_NONE)


_RUN_DAYS = {}


def _holiday_runs_with(match):
    """辦公日曆表（data/holidays.csv）中連續放假的每一段日子（含週末與補假），
    只要其中有一天的備註符合 match，整段日期都放進回傳的集合。"""
    table = cal.load_holidays()
    days, run = set(), []
    for d in sorted(table) + [None]:
        if d is not None and table[d][0] and (not run or (d - run[-1]).days == 1):
            run.append(d)
            continue
        if any(match(table[x][1]) for x in run):
            days.update(run)
        run = [d] if d is not None and table[d][0] else []
    return frozenset(days)


def lunar_new_year_days():
    """所有「春節連假」的日期：連續放假的一段日子裡只要有一天的備註是小年夜、農曆除夕或春節，整段都算。"""
    if "cny" not in _RUN_DAYS:
        _RUN_DAYS["cny"] = _holiday_runs_with(lambda name: name in CNY_NAMES)
    return _RUN_DAYS["cny"]


def festival_days():
    """所有「民俗節日連假」的日期（含春節連假）：連續放假的一段日子裡只要有一天的備註包含
    FESTIVAL_KEYWORDS 其中之一，整段都算。"""
    if "festival" not in _RUN_DAYS:
        _RUN_DAYS["festival"] = _holiday_runs_with(
            lambda name: any(k in name for k in FESTIVAL_KEYWORDS))
    return _RUN_DAYS["festival"]


def is_lunar_new_year(value):
    """這天是不是春節連假（範圍外的日期回傳 False）。"""
    return cal._to_date(value) in lunar_new_year_days()


def is_festival(value):
    """這天是不是民俗節日連假（含春節連假；範圍外的日期回傳 False）。"""
    return cal._to_date(value) in festival_days()


FEST_NONE, FEST_OTHER, FEST_CNY = 0, 1, 2


def festival_code(value):
    """日期 → 0 一般、1 民俗節日連假（不含春節）、2 春節連假。"""
    if is_lunar_new_year(value):
        return FEST_CNY
    return FEST_OTHER if is_festival(value) else FEST_NONE


def holiday_mode(value):
    """設定裡的 holiday_feature → 假日指標分法（None 代表沒有假日指標）。"""
    if not value:
        return None
    if value is True:
        return "single"
    if value not in HOLIDAY_MODES:
        raise ValueError(f"未知的假日指標分法：{value}")
    return value


def holiday_group(hol, period, fest, mode):
    """每列的假日指標組別（HOLIDAY_GROUPS[mode] 的索引），不屬於任何一組時為 -1。

    fest 是每列的 festival_code()。春節連假那一組包含連假中的週末；
    「民俗節日連假」「平日放假」只包含平日放假。"""
    hol = np.asarray(hol, dtype=int)
    wh = hol == HOL_WEEKDAY_HOLIDAY
    g = np.full(hol.shape[0], -1)
    if mode is None:
        return g
    if mode == "single":
        g[wh] = 0
    elif mode == "period":
        brk = np.asarray(period, dtype=int) > 0
        g[wh & ~brk] = 0
        g[wh & brk] = 1
    else:
        fest = np.asarray(fest, dtype=int)
        c = fest == FEST_CNY
        fo = fest == FEST_OTHER
        if mode == "cny":
            g[wh & ~c] = 0
            g[c] = 1
        elif mode == "cny_only":
            g[c] = 0
        elif mode == "festival":
            g[wh & (fest == FEST_NONE)] = 0
            g[wh & (fest > 0)] = 1
        else:  # festival_cny
            g[wh & (fest == FEST_NONE)] = 0
            g[wh & fo] = 1
            g[c] = 2
    return g


def effective_dow(dow, hol, holiday_dow):
    """模型用的星期幾：holiday_dow 不是 None 時，平日放假改成 holiday_dow（週末型），
    補班日改成 MAKEUP_DOW（平日型）；holiday_dow 是 None 時不改。"""
    dow = np.asarray(dow, dtype=int)
    if holiday_dow is None:
        return dow
    hol = np.asarray(hol, dtype=int)
    out = dow.copy()
    out[hol == HOL_WEEKDAY_HOLIDAY] = holiday_dow
    out[hol == HOL_MAKEUP] = MAKEUP_DOW
    return out


def feature_names(use_month, use_period=False, use_holiday=False):
    names = []
    for d in range(7):
        for b in range(5):
            names.append(f"星期{DOW_NAMES[d]}×{BAND_NAMES[b]}")
    for r in range(1, 4):
        for b in range(5):
            for w in ("平日", "週末"):
                names.append(f"雨{RAIN_NAMES[r]}×{BAND_NAMES[b]}×{w}")
    for t in range(5):
        for w in ("平日", "週末"):
            names.append(f"氣溫{TEMP_NAMES[t]}×{w}")
    if use_month:
        for m in range(1, 13):
            names.append(f"月份{m}")
    if use_period:
        for p in BREAKS:
            for b in range(5):
                for w in ("平日", "週末"):
                    names.append(f"{PERIOD_OF_CODE[p]}×{BAND_NAMES[b]}×{w}")
    mode = holiday_mode(use_holiday)
    if mode is not None:
        for g in HOLIDAY_GROUPS[mode]:
            for b in range(5):
                names.append(f"{g}×{BAND_NAMES[b]}")
    return names


def build_features(dow, hour, month, precip, temp, use_month, period=None, use_period=False,
                   hol=None, use_holiday=False, fest=None):
    """回傳 (n, p) 的 0/1 指標矩陣，欄位順序與 feature_names() 相同。

    dow 是模型用的星期幾（effective_dow() 之後）；是否週末也由它決定。
    use_period 為 True 時 period 必填（每列的期間代碼：0 上課期間、1 寒假、2 暑假）。
    use_holiday 是假日指標分法（False、True = "single"、或 HOLIDAY_MODES 之一），不是 False 時
    hol 必填（每列的假日代碼）；分法是 period 時 period 必填，其他分法需要 fest
    （每列的 festival_code()）。屬於某一組的列打開「該組 × 時段」。"""
    dow = np.asarray(dow, dtype=int)
    n = dow.shape[0]
    band = _band(hour)
    weekend = (dow >= 5).astype(int)
    rain = _rain_level(precip)
    tlev = _temp_level(temp)
    p = len(feature_names(use_month, use_period, use_holiday))
    X = np.zeros((n, p))
    rows = np.arange(n)
    X[rows, dow * 5 + band] = 1.0
    off = 35
    has_rain = rain > 0
    X[rows[has_rain], off + ((rain[has_rain] - 1) * 5 + band[has_rain]) * 2 + weekend[has_rain]] = 1.0
    off += 30
    X[rows, off + tlev * 2 + weekend] = 1.0
    off += 10
    if use_month:
        X[rows, off + np.asarray(month, dtype=int) - 1] = 1.0
        off += 12
    if use_period:
        period = np.asarray(period, dtype=int)
        brk = period > 0
        X[rows[brk], off + ((period[brk] - 1) * 5 + band[brk]) * 2 + weekend[brk]] = 1.0
        off += 20
    mode = holiday_mode(use_holiday)
    if mode is not None:
        g = holiday_group(hol, np.zeros(n, int) if period is None else period,
                          np.zeros(n, int) if fest is None else fest, mode)
        h = g >= 0
        X[rows[h], off + g[h] * 5 + band[h]] = 1.0
    return X


# ---------------------------------------------------------------- 資料
def load_data(db_path=DB_PATH):
    with sqlite3.connect(db_path) as conn:
        df = pd.read_sql_query(
            """
            SELECT t.station_id, t.obs_date, t.hour, t.rent_count, t.return_count,
                   t.source_month, w.temperature, w.precipitation_mm, w.is_rainy
            FROM trip_flow t
            JOIN weather_hourly w ON w.obs_date = t.obs_date AND w.hour = t.hour
            """,
            conn,
        )
        names = pd.read_sql_query(
            "SELECT station_id, station_name FROM station_status GROUP BY station_id", conn
        )
    dates = pd.to_datetime(df["obs_date"])
    df["dow"] = dates.dt.day_of_week.astype(int)
    df["weekend"] = (df["dow"] >= 5).astype(int)
    df["month"] = dates.dt.month.astype(int)
    df["day"] = (dates - pd.Timestamp("2000-01-01")).dt.days.astype(int)
    period_by_date = {d: cal.period_of(d) for d in df["obs_date"].unique()}
    unknown = sorted(d for d, p in period_by_date.items() if p == cal.UNKNOWN)
    if unknown:
        raise SystemExit(f"trip_flow 有 {len(unknown)} 天不在 academic_calendar.py 的行事曆範圍內"
                         f"（{unknown[0]}～{unknown[-1]}），請先補上行事曆再訓練")
    df["period_name"] = df["obs_date"].map(period_by_date)
    df["period"] = df["period_name"].map(PERIOD_CODE).astype(int)
    hol_by_date = {d: holiday_code(d) for d in df["obs_date"].unique()}
    df["hol"] = df["obs_date"].map(hol_by_date).astype(int)
    df["fest"] = df["obs_date"].map({d: festival_code(d) for d in hol_by_date}).astype(int)
    return df, dict(zip(names["station_id"], names["station_name"]))


# ---------------------------------------------------------------- 異常日
def day_type(value):
    """異常日比較用的「同類型日子」：期間 × 上班日／放假日。
    放假日 = 週末或平日放假（補班日算上班日），依 academic_calendar 的行事曆與辦公日曆表。"""
    kind = cal.day_kind(value)
    if kind == cal.UNKNOWN:
        off = _to_dow(value) >= 5
    else:
        off = kind in (cal.WEEKEND, cal.WEEKDAY_HOLIDAY)
    return f"{cal.period_of(value)}｜{'放假日' if off else '上班日'}"


def _to_dow(value):
    return cal._to_date(value).weekday()


def find_anomaly_days(totals, reference=None, ratio=ANOMALY_RATIO):
    """找出「全區當天借車總數 < 同類型日子中位數 × ratio」的日子。

    totals：{日期字串: 全區當天借車總數}，要檢查的日子。
    reference：{日期字串: 全區當天借車總數}，用來算各類型中位數的日子（訓練集）；
    None 時用 totals 本身。某類型在 reference 沒有任何日子時，那類型的日子不判斷。
    回傳依日期排序的 [{"date", "type", "rent_total", "type_median", "threshold"}]。"""
    reference = totals if reference is None else reference
    by_type = {}
    for d, v in reference.items():
        by_type.setdefault(day_type(d), []).append(float(v))
    medians = {k: float(np.median(v)) for k, v in by_type.items()}
    out = []
    for d in sorted(totals):
        kind = day_type(d)
        if kind not in medians:
            continue
        threshold = medians[kind] * ratio
        if float(totals[d]) < threshold:
            out.append({"date": d, "type": kind, "rent_total": int(totals[d]),
                        "type_median": round(medians[kind], 1), "threshold": round(threshold, 1)})
    return out


def pick_test_month(months, today=None):
    """最後一個已經結束的月份（月底早於今天）。"""
    today = today or app_config.taipei_today()
    done = []
    for m in months:
        y, mo = map(int, m.split("-"))
        if dt.date(y, mo, calendar.monthrange(y, mo)[1]) < today:
            done.append(m)
    if not done:
        raise SystemExit("沒有已經結束的月份可以當測試集")
    return max(done)


class Part:
    """一段資料（擬合、驗證、測試）轉成 numpy 陣列，並依日期小時編號。"""

    def __init__(self, frame, station_index, holiday_dow=None):
        """holiday_dow 不是 None 時，平日放假當成星期 holiday_dow、補班日當成星期五
        （self.dow 是模型用的星期幾，self.raw_dow 是日曆上的星期幾）。"""
        self.n = len(frame)
        self.sidx = frame["station_id"].map(station_index).to_numpy(int)
        self.raw_dow = frame["dow"].to_numpy(int)
        self.hol = frame["hol"].to_numpy(int)
        self.fest = (frame["fest"].to_numpy(int) if "fest" in frame
                     else frame["obs_date"].map(festival_code).to_numpy(int))
        self.holiday_dow = holiday_dow
        self.dow = effective_dow(self.raw_dow, self.hol, holiday_dow)
        self.hour = frame["hour"].to_numpy(int)
        self.day = frame["day"].to_numpy(int)
        self.period = frame["period"].to_numpy(int)
        self.precip = frame["precipitation_mm"].to_numpy(float)
        self.rainy = _rain_level(self.precip) > 0
        self.is_rainy = frame["is_rainy"].to_numpy(int) == 1
        self.y = {t: frame[f"{t}_count"].to_numpy(float) for t in TARGETS}
        codes, uniq = pd.factorize(self.day * 24 + self.hour)
        self.dh = codes
        self.n_dh = len(uniq)
        first = pd.Series(np.arange(self.n)).groupby(codes).first().to_numpy()
        self.dh_cols = {
            "dow": self.dow[first], "hour": self.hour[first],
            "month": frame["month"].to_numpy(int)[first],
            "precip": self.precip[first],
            "temp": frame["temperature"].to_numpy(float)[first],
            "period": self.period[first],
            "hol": self.hol[first],
            "fest": self.fest[first],
        }
        self._X = {}

    def subset(self, mask):
        """回傳只含 mask 列的淺層副本（日期小時編號重新計算）。"""
        new = object.__new__(Part)
        new.n = int(mask.sum())
        new.holiday_dow = self.holiday_dow
        for k in ("sidx", "dow", "raw_dow", "hol", "fest", "hour", "day", "period", "precip", "rainy",
                  "is_rainy"):
            setattr(new, k, getattr(self, k)[mask])
        new.y = {t: self.y[t][mask] for t in TARGETS}
        old_dh = self.dh[mask]
        uniq, codes = np.unique(old_dh, return_inverse=True)
        new.dh = codes
        new.n_dh = len(uniq)
        new.dh_cols = {k: v[uniq] for k, v in self.dh_cols.items()}
        new._X = {}
        return new

    def X(self, use_month, use_period=False, use_holiday=False):
        key = (use_month, use_period, use_holiday)
        if key not in self._X:
            c = self.dh_cols
            self._X[key] = build_features(c["dow"], c["hour"], c["month"], c["precip"],
                                          c["temp"], use_month, c["period"], use_period,
                                          c["hol"], use_holiday, c["fest"])
        return self._X[key]


# ---------------------------------------------------------------- 底（基準平均）
def fit_base(P, n_st, kind="weekend", shrink_k=0.0, half_life=None, school_only=False):
    """回傳 {target: (站數, 7, 24) 陣列}，訓練資料沒有這站時為 NaN。

    kind = weekend 時就是基準方法（站 × 是否週末 × 小時 的平均）。
    school_only = True 時只用上課期間的列計算；某站某格在上課期間完全沒有資料
    （例如只在寒暑假出現的站）時，改用全部資料的平均補上。"""
    full = _fit_base(P, n_st, kind, shrink_k, half_life, None)
    if not school_only:
        return full
    school = _fit_base(P, n_st, kind, shrink_k, half_life, P.period == 0)
    return {t: np.where(np.isnan(school[t]), full[t], school[t]) for t in TARGETS}


def _fit_base(P, n_st, kind, shrink_k, half_life, row_mask):
    if half_life is None:
        w = np.ones(P.n)
    else:
        age = P.day.max() - P.day
        w = 0.5 ** (age / (half_life * DAYS_PER_MONTH))
    if row_mask is not None:
        w = w * row_mask
    wk = WEEKEND_OF_DOW[P.dow]
    cidx = (P.sidx * 2 + wk) * 24 + P.hour
    cw = np.bincount(cidx, w, n_st * 48).reshape(n_st, 2, 24)
    out = {}
    for t in TARGETS:
        cs = np.bincount(cidx, w * P.y[t], n_st * 48).reshape(n_st, 2, 24)
        with np.errstate(invalid="ignore", divide="ignore"):
            coarse = np.where(cw > 0, cs / cw, np.nan)
        coarse_dow = coarse[:, WEEKEND_OF_DOW, :]              # (S, 7, 24)
        if kind == "weekend":
            out[t] = coarse_dow
            continue
        if kind == "dow":
            key_of_dow, nk = np.arange(7), 7
        else:
            key_of_dow, nk = DAYTYPE3, 3
        fidx = (P.sidx * nk + key_of_dow[P.dow]) * 24 + P.hour
        fw = np.bincount(fidx, w, n_st * nk * 24).reshape(n_st, nk, 24)[:, key_of_dow, :]
        fs = np.bincount(fidx, w * P.y[t], n_st * nk * 24).reshape(n_st, nk, 24)[:, key_of_dow, :]
        with np.errstate(invalid="ignore"):
            out[t] = (fs + shrink_k * coarse_dow) / (fw + shrink_k)
        out[t] = np.where(np.isnan(coarse_dow), np.nan, np.where(fw > 0, out[t], coarse_dow))
    return out


def base_rows(P, base):
    return {t: base[t][P.sidx, P.dow, P.hour] for t in TARGETS}


# ---------------------------------------------------------------- 全站共用修正
def fit_poisson_ridge(X, y, offset_sum, lam, max_iter=100, tol=1e-9):
    """彙總後的 Poisson 對數線性迴歸：mu = offset_sum × exp(b0 + Xβ)，β 加 L2 懲罰。"""
    n, p = X.shape
    Xa = np.hstack([np.ones((n, 1)), X])
    beta = np.zeros(p + 1)
    beta[0] = np.log(y.sum() / offset_sum.sum())
    pen = np.full(p + 1, lam)
    pen[0] = 0.0  # 截距不懲罰

    def objective(b):
        eta = Xa @ b
        mu = offset_sum * np.exp(eta)
        return -(y * eta - mu).sum() + 0.5 * (pen * b * b).sum()

    obj = objective(beta)
    for _ in range(max_iter):
        mu = offset_sum * np.exp(Xa @ beta)
        grad = Xa.T @ (y - mu) - pen * beta
        H = (Xa * mu[:, None]).T @ Xa + np.diag(pen) + 1e-9 * np.eye(p + 1)
        step = np.linalg.solve(H, grad)
        t = 1.0
        while True:
            new = beta + t * step
            new_obj = objective(new)
            if new_obj <= obj + 1e-12 or t < 1e-6:
                break
            t *= 0.5
        if abs(obj - new_obj) < tol * max(1.0, abs(obj)):
            beta, obj = new, new_obj
            break
        beta, obj = new, new_obj
    return beta


def fit_global(P, brow, lam, use_month, use_period=False, use_holiday=False):
    """依日期小時加總各站實際次數與底，擬合全站共用修正係數。"""
    X = P.X(use_month, use_period, use_holiday)
    coefs = {}
    for t in TARGETS:
        y = np.bincount(P.dh, P.y[t], P.n_dh)
        off = np.bincount(P.dh, brow[t], P.n_dh)
        keep = off > 0
        coefs[t] = fit_poisson_ridge(X[keep], y[keep], off[keep], lam)
    return coefs


def global_rows(P, brow, coefs, use_month, use_period=False, use_holiday=False):
    X = P.X(use_month, use_period, use_holiday)
    return {t: brow[t] * np.exp(coefs[t][0] + X @ coefs[t][1:])[P.dh] for t in TARGETS}


# ---------------------------------------------------------------- 各站寒暑假乘數
def _break_cell(P):
    """每列的「期間 × 是否週末」格子：0..3 = 寒假平日、寒假週末、暑假平日、暑假週末；上課期間為 -1。"""
    return np.where(P.period > 0, (P.period - 1) * 2 + WEEKEND_OF_DOW[P.dow], -1)


def fit_break_multiplier(P, pred, n_st, k):
    """各站在「寒假／暑假 × 平日／週末」的「實際 ÷ 預測」，往 1 收縮：(實際 + k) ÷ (預測 + k)。

    pred 已經包含全站共用的寒暑假修正，所以這個乘數只描述「這站寒暑假比全站平均掉得多或少」。
    k 為 None 時全部是 1。回傳 {target: (站數, 4) 陣列}。"""
    if k is None:
        return {t: np.ones((n_st, 4)) for t in TARGETS}
    cell = _break_cell(P)
    m = cell >= 0
    idx = P.sidx[m] * 4 + cell[m]
    out = {}
    for t in TARGETS:
        o = np.bincount(idx, P.y[t][m], n_st * 4).reshape(n_st, 4)
        e = np.bincount(idx, pred[t][m], n_st * 4).reshape(n_st, 4)
        out[t] = (o + k) / (e + k)
    return out


def apply_break(P, pred, mult):
    cell = _break_cell(P)
    m = cell >= 0
    out = {}
    for t in TARGETS:
        v = pred[t].copy()
        v[m] = v[m] * mult[t][P.sidx[m], cell[m]]
        out[t] = v
    return out


# ---------------------------------------------------------------- 各站乘數
def fit_rain_multiplier(P, pred, n_st, k):
    """各站下雨乘數（往 1 收縮）與各站下雨小時數；k 為 None 時全部是 1。"""
    rainy_hours = np.bincount(P.sidx[P.rainy], minlength=n_st)
    out = {}
    for t in TARGETS:
        if k is None:
            out[t] = np.ones(n_st)
            continue
        r, d = P.rainy, ~P.rainy
        o_r = np.bincount(P.sidx[r], P.y[t][r], n_st)
        e_r = np.bincount(P.sidx[r], pred[t][r], n_st)
        o_d = np.bincount(P.sidx[d], P.y[t][d], n_st)
        e_d = np.bincount(P.sidx[d], pred[t][d], n_st)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = np.where(e_d > 0, o_d / e_d, 1.0)
        out[t] = (o_r + k) / (c * e_r + k)
    return out, rainy_hours


def apply_rain(P, pred, mult):
    return {t: np.where(P.rainy, pred[t] * mult[t][P.sidx], pred[t]) for t in TARGETS}


def fit_level(P, pred, n_st, weeks, k, split_k=None):
    """各站最後 weeks 週的「實際 ÷ 預測」，往 1 收縮；weeks 為 None 時全部是 1。

    回傳 {target: (站數, 2) 陣列}，第 2 維是 [平日型, 週末型]（依模型用的星期幾，
    平日放假在 holiday_dow 不是 None 時算週末型）。
    split_k 為 None 時兩欄相同（共用值 = (實際 + k) ÷ (預測 + k)）；
    否則平日型、週末型各自計算並往共用值收縮：(該型實際 + split_k × 共用值) ÷ (該型預測 + split_k)，
    週末樣本少時會接近共用值。"""
    if weeks is None:
        return {t: np.ones((n_st, 2)) for t in TARGETS}
    m = P.day > P.day.max() - 7 * weeks
    wk = WEEKEND_OF_DOW[P.dow]
    out = {}
    for t in TARGETS:
        o = np.bincount(P.sidx[m], P.y[t][m], n_st)
        e = np.bincount(P.sidx[m], pred[t][m], n_st)
        shared = (o + k) / (e + k)
        if split_k is None:
            out[t] = np.repeat(shared[:, None], 2, axis=1)
            continue
        idx = P.sidx[m] * 2 + wk[m]
        o2 = np.bincount(idx, P.y[t][m], n_st * 2).reshape(n_st, 2)
        e2 = np.bincount(idx, pred[t][m], n_st * 2).reshape(n_st, 2)
        out[t] = (o2 + split_k * shared[:, None]) / (e2 + split_k)
    return out


def apply_level(P, pred, level):
    wk = WEEKEND_OF_DOW[P.dow]
    return {t: pred[t] * level[t][P.sidx, wk] for t in TARGETS}


def metrics(y, pred):
    err = np.asarray(pred, float) - np.asarray(y, float)
    return {"MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err ** 2)))}


def mae(y, pred):
    return float(np.mean(np.abs(pred - y)))


# ---------------------------------------------------------------- 整個流程
def uses_period(cfg):
    return cfg.get("period_mode", "none") != "none"


def _check_part(P, cfg):
    if P.holiday_dow != cfg.get("holiday_dow"):
        raise ValueError(f"資料的 holiday_dow={P.holiday_dow} 與設定 {cfg.get('holiday_dow')} 不同")


def fit_full(P, n_st, cfg):
    """依設定在 P 上擬合所有部分，回傳參數。P 必須用同一個 holiday_dow 建立。"""
    _check_part(P, cfg)
    up, uh = uses_period(cfg), holiday_mode(cfg.get("holiday_feature"))
    base = fit_base(P, n_st, cfg["baseline"], cfg["shrink_k"] or 0.0, cfg["half_life_months"],
                    school_only=cfg.get("period_mode") == "split")
    brow = base_rows(P, base)
    coefs = fit_global(P, brow, cfg["ridge_lambda"], cfg["use_month"], up, uh)
    pred = global_rows(P, brow, coefs, cfg["use_month"], up, uh)
    brk = fit_break_multiplier(P, pred, n_st, cfg.get("break_k"))
    pred = apply_break(P, pred, brk)
    rain, rainy_hours = fit_rain_multiplier(P, pred, n_st, cfg["rain_k"])
    pred = apply_rain(P, pred, rain)
    level = fit_level(P, pred, n_st, cfg["level_weeks"], cfg["level_k"], cfg.get("level_split_k"))
    return {"base": base, "coefs": coefs, "break": brk, "rain": rain,
            "rainy_hours": rainy_hours, "level": level}


def predict_part(Q, params, cfg):
    _check_part(Q, cfg)
    up, uh = uses_period(cfg), holiday_mode(cfg.get("holiday_feature"))
    brow = base_rows(Q, params["base"])
    pred = global_rows(Q, brow, params["coefs"], cfg["use_month"], up, uh)
    pred = apply_break(Q, pred, params["break"])
    pred = apply_rain(Q, pred, params["rain"])
    return apply_level(Q, pred, params["level"])


def cfg_label(cfg):
    parts = [{"weekend": "週末", "daytype3": "平/六/日", "dow": "星期幾"}[cfg["baseline"]]]
    if cfg["baseline"] != "weekend":
        parts[0] += f"(k={cfg['shrink_k']:g})"
    parts.append("不衰減" if cfg["half_life_months"] is None else f"半衰期{cfg['half_life_months']:g}月")
    parts.append("無站雨" if cfg["rain_k"] is None else f"站雨k={cfg['rain_k']:g}")
    parts.append("無水準" if cfg["level_weeks"] is None
                 else f"水準{cfg['level_weeks']}週k={cfg['level_k']:g}")
    parts.append(f"λ={cfg['ridge_lambda']:g}{'+月份' if cfg['use_month'] else ''}")
    mode = cfg.get("period_mode", "none")
    parts.append({"none": "不分寒暑假", "features": "寒暑假指標(底用全部資料)",
                  "split": "底只用上課期間+寒暑假指標"}[mode])
    if mode != "none":
        parts.append("無站寒暑假乘數" if cfg.get("break_k") is None
                     else f"站寒暑假k={cfg['break_k']:g}")
    hd = cfg.get("holiday_dow")
    if hd is not None or cfg.get("holiday_feature"):
        hm = holiday_mode(cfg.get("holiday_feature"))
        parts.append(("平日放假當" + ("星期六" if hd == 5 else "星期日") if hd is not None else "平日放假不換星期")
                     + ("" if hm is None else
                        "+假日指標(" + {"single": "全部共用", "period": "上課期間／寒暑假分開",
                                        "cny": "春節連假／其他分開", "cny_only": "只有春節連假",
                                        "festival": "民俗節日連假／其他分開",
                                        "festival_cny": "春節／其他民俗節日／其他分開"}[hm] + ")"))
    if cfg.get("level_split_k") is not None and cfg.get("level_weeks") is not None:
        parts.append(f"水準平日週末分開k={cfg['level_split_k']:g}")
    if cfg.get("exclude_anomalies"):
        parts.append("排除異常日")
    return "、".join(parts)


def validate(fit_P, val_P, n_st):
    """在 fit_P 擬合、val_P 驗證所有組合；回傳 (底的比較表, 全部組合表)。"""
    yv = val_P.y
    base_options = [("weekend", None)]
    base_options += [(k, s) for k in ("daytype3", "dow") for s in SHRINK_GRID]
    base_grid, combos = [], []
    for (kind, shrink), hl, mode in itertools.product(base_options, DECAY_GRID, PERIOD_MODES):
        up = mode != "none"
        base = fit_base(fit_P, n_st, kind, shrink or 0.0, hl, school_only=mode == "split")
        brow_f, brow_v = base_rows(fit_P, base), base_rows(val_P, base)
        best = None
        for use_month, lam in itertools.product(MONTH_OPTIONS, RIDGE_GRID):
            coefs = fit_global(fit_P, brow_f, lam, use_month, up)
            pv = global_rows(val_P, brow_v, coefs, use_month, up)
            r = {t: mae(yv[t], pv[t]) for t in TARGETS}
            row = {"baseline": kind, "shrink_k": shrink, "half_life_months": hl,
                   "use_month": use_month, "ridge_lambda": lam, "period_mode": mode,
                   "val_MAE_rent": r["rent"], "val_MAE_return": r["return"],
                   "val_MAE_mean": (r["rent"] + r["return"]) / 2}
            base_grid.append(row)
            if best is None or row["val_MAE_mean"] < best[0]["val_MAE_mean"]:
                best = (row, coefs)
        row, coefs = best
        use_month, lam = row["use_month"], row["ridge_lambda"]
        pf0 = global_rows(fit_P, brow_f, coefs, use_month, up)
        pv00 = global_rows(val_P, brow_v, coefs, use_month, up)
        for bk in (BREAK_K_GRID if up else [None]):
            brk = fit_break_multiplier(fit_P, pf0, n_st, bk)
            pf, pv0 = apply_break(fit_P, pf0, brk), apply_break(val_P, pv00, brk)
            for rk in RAIN_K_GRID:
                rain, _ = fit_rain_multiplier(fit_P, pf, n_st, rk)
                pf_r, pv_r = apply_rain(fit_P, pf, rain), apply_rain(val_P, pv0, rain)
                levels = [(None, None)] + list(itertools.product(LEVEL_WEEKS_GRID, LEVEL_K_GRID))
                for lw, lk in levels:
                    level = fit_level(fit_P, pf_r, n_st, lw, lk)
                    pv = apply_level(val_P, pv_r, level)
                    r = {t: mae(yv[t], pv[t]) for t in TARGETS}
                    combos.append({"baseline": kind, "shrink_k": shrink, "half_life_months": hl,
                                   "use_month": use_month, "ridge_lambda": lam,
                                   "rain_k": rk, "level_weeks": lw, "level_k": lk,
                                   "period_mode": mode, "break_k": bk,
                                   "val_MAE_rent": r["rent"], "val_MAE_return": r["return"],
                                   "val_MAE_mean": (r["rent"] + r["return"]) / 2})
    return base_grid, combos


def ablation(combos):
    """每一種「用了哪些改良」的組合中，驗證 MAE 最低的設定。"""
    def flags(c):
        return (c["baseline"] != "weekend", c["half_life_months"] is not None,
                c["rain_k"] is not None, c["level_weeks"] is not None)
    rows = []
    for f in itertools.product([False, True], repeat=4):
        for mode in PERIOD_MODES:
            cand = [c for c in combos if flags(c) == f and c["period_mode"] == mode]
            if cand:
                best = min(cand, key=lambda c: c["val_MAE_mean"])
                rows.append({"finer_baseline": f[0], "time_decay": f[1], "station_rain": f[2],
                             "recent_level": f[3], "period_mode": mode, "best": best})
    return rows


def period_breakdown(P, preds):
    """依期間分開算 MAE：{期間名稱: {"days", "rows", 方法: {"rent", "return"}}}；沒有資料的期間不列。"""
    out = {}
    for code, name in PERIOD_OF_CODE.items():
        m = P.period == code
        if not m.any():
            continue
        entry = {"days": int(len(np.unique(P.day[m]))), "rows": int(m.sum())}
        for method, p in preds.items():
            entry[method] = {t: mae(P.y[t][m], p[t][m]) for t in TARGETS}
        out[name] = entry
    return out


def evaluate_test(y, pred, rainy):
    m = metrics(y, pred)
    m["MAE_rainy_hours"] = metrics(y[rainy], pred[rainy])["MAE"]
    m["MAE_dry_hours"] = metrics(y[~rainy], pred[~rainy])["MAE"]
    return m


def compare(a, b, a_name, b_name):
    return {k: (a_name if a[k] < b[k] else b_name if a[k] > b[k] else "tie")
            for k in ("MAE", "RMSE", "MAE_rainy_hours", "MAE_dry_hours")}


def _r(v, nd=5):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


# ---------------------------------------------------------------- 訓練
def train(db_path=DB_PATH):
    t0 = time.perf_counter()
    df, names = load_data(db_path)
    stations = sorted(df["station_id"].unique())
    station_index = {s: i for i, s in enumerate(stations)}
    n_st = len(stations)
    months = sorted(df["source_month"].unique())
    test_month = pick_test_month(months)
    train_months = [m for m in months if m != test_month]
    tr = df[df["source_month"].isin(train_months)]
    te = df[df["source_month"] == test_month]

    def describe(part):
        hours = part.drop_duplicates(["obs_date", "hour"])
        return {
            "rows": int(len(part)),
            "days": int(part["obs_date"].nunique()),
            "stations": int(part["station_id"].nunique()),
            "date_hours": int(len(hours)),
            "rainy_date_hours": int(hours["is_rainy"].sum()),
            "rainy_rows": int(part["is_rainy"].sum()),
        }

    print("== 資料切分 ==")
    print(f"訓練月份：{', '.join(train_months)}")
    print(f"測試月份：{test_month}")
    split = {"train_months": train_months, "test_month": test_month,
             "train": describe(tr), "test": describe(te)}
    for k in ("train", "test"):
        s = split[k]
        print(f"{'訓練' if k == 'train' else '測試'}集：{s['rows']:,} 列、{s['days']} 天、"
              f"{s['stations']} 站、{s['date_hours']:,} 個日期小時，其中下雨 {s['rainy_date_hours']:,} 小時"
              f"（{s['rainy_rows']:,} 列）")

    # ---- 國定假日、異常日、缺資料的日子
    val_month = train_months[-1]
    fit_df = tr[tr["source_month"] != val_month]
    val_df = tr[tr["source_month"] == val_month]
    daily = df.groupby("obs_date")["rent_count"].sum()

    def totals(frame):
        return {d: float(daily[d]) for d in sorted(frame["obs_date"].unique())}

    anom = {
        # 驗證階段：中位數只用擬合月份；最後訓練：中位數用整個訓練集；測試月份用訓練集的中位數
        "fit": find_anomaly_days(totals(fit_df)),
        "val": find_anomaly_days(totals(val_df), totals(fit_df)),
        "train": find_anomaly_days(totals(tr)),
        "test": find_anomaly_days(totals(te), totals(tr)),
    }
    anom_dates = {k: {a["date"] for a in v} for k, v in anom.items()}
    all_days = pd.date_range(df["obs_date"].min(), df["obs_date"].max()).strftime("%Y-%m-%d")
    missing_days = sorted(set(all_days) - set(df["obs_date"].unique()))
    day_hol = df.drop_duplicates("obs_date")
    hol_days = sorted((d, cal.holiday_name(d)) for d, h in zip(day_hol["obs_date"], day_hol["hol"])
                      if h != HOL_NONE)
    print(f"\n資料中的平日放假／補班日：" + "、".join(
        f"{d}（{n or '—'}）" for d, n in hol_days))
    print(f"異常日規則：全區當天借車 < 同類型日子（期間 × 上班日／放假日）中位數 × {ANOMALY_RATIO:g}")
    for k, name in (("train", "訓練集"), ("test", "測試集")):
        print(f"  {name}異常日：" + ("、".join(
            f"{a['date']}（{a['type']}，{a['rent_total']:,} 次 < {a['threshold']:,.0f}）"
            for a in anom[k]) or "無"))
    print(f"  完全沒有資料的日子：{'、'.join(missing_days) or '無'}")

    # 驗證集一律排除異常日；只出現在驗證月份、擬合月份沒有的站排除（與舊版相同）
    val_keep_rows = ~val_df["obs_date"].isin(anom_dates["val"]).to_numpy()
    fit0_all = Part(fit_df, station_index)
    vbase = fit_base(fit0_all, n_st)
    val_raw = Part(val_df, station_index)
    val_mask = val_keep_rows & ~np.isnan(base_rows(val_raw, vbase)["rent"])
    _parts = {}

    def parts(hd, excl):
        """(擬合資料, 驗證資料)，平日放假當成星期 hd、擬合資料是否排除異常日。"""
        key = (hd, excl)
        if key not in _parts:
            f = fit_df[~fit_df["obs_date"].isin(anom_dates["fit"])] if excl else fit_df
            _parts[key] = (Part(f, station_index, hd), Part(val_df, station_index, hd).subset(val_mask))
        return _parts[key]

    fit_P, val_P = parts(None, False)
    base_val = {t: mae(val_P.y[t], base_rows(val_P, vbase)[t]) for t in TARGETS}
    print(f"\n== 調參數（在 {train_months[0]}～{train_months[-2]} 擬合，{val_month} 驗證，"
          f"{val_P.n:,} 列；驗證集排除異常日 {sorted(anom_dates['val']) or '無'}）==")
    print(f"基準 MAE：借車 {base_val['rent']:.4f}、還車 {base_val['return']:.4f}")
    base_grid, combos = validate(fit_P, val_P, n_st)

    old_grid = [r for r in base_grid if r["baseline"] == "weekend" and r["half_life_months"] is None
                and r["period_mode"] == "none"]
    print("\n最早版本的全站共用修正選項（底＝站 × 是否週末 × 小時，不分寒暑假）：")
    for r in old_grid:
        print(f"  月份特徵={'有' if r['use_month'] else '無'}  λ={r['ridge_lambda']:<7g} "
              f"MAE 借車 {r['val_MAE_rent']:.4f}、還車 {r['val_MAE_return']:.4f}")

    abl = ablation(combos)

    def val_scores(cfg):
        fP, vP = parts(cfg.get("holiday_dow"), bool(cfg.get("exclude_anomalies")))
        pv = predict_part(vP, fit_full(fP, n_st, cfg), cfg)
        r = {t: mae(vP.y[t], pv[t]) for t in TARGETS}
        return {"val_MAE_rent": r["rent"], "val_MAE_return": r["return"],
                "val_MAE_mean": (r["rent"] + r["return"]) / 2}, pv

    old_scores, old_val_pred = val_scores(PREVIOUS_CFG)
    old_cfg = dict(PREVIOUS_CFG) | old_scores
    best_none = min((c for c in combos if c["period_mode"] == "none"), key=lambda c: c["val_MAE_mean"])
    period_combos = [c for c in combos if c["period_mode"] != "none"]
    best_any = min(period_combos, key=lambda c: c["val_MAE_mean"])
    best_rain = min((c for c in period_combos if c["rain_k"] is not None),
                    key=lambda c: c["val_MAE_mean"])
    # 區塊七（下雨影響排行）靠各站下雨乘數區分各站；沒有它時每站的晴雨比例都一樣。
    # 所以驗證 MAE 跟最佳組合差不到 RAIN_TIE_TOL 時，改用有各站下雨乘數的組合。
    new_pick = best_rain if best_rain["val_MAE_mean"] - best_any["val_MAE_mean"] < RAIN_TIE_TOL else best_any
    new_cfg = full_cfg(new_pick)
    new_scores, new_val_pred = val_scores(new_cfg)
    new_cfg |= new_scores
    new_better = new_cfg["val_MAE_mean"] < old_cfg["val_MAE_mean"]
    chosen = new_cfg if new_better else old_cfg
    print(f"\n第 0 步（寒暑假處理，與上一版相同的網格）：舊版 {cfg_label(old_cfg)} 平均 MAE "
          f"{old_cfg['val_MAE_mean']:.4f}；新版 {cfg_label(new_cfg)} 平均 MAE {new_cfg['val_MAE_mean']:.4f}；"
          f"採用{'新版' if new_better else '舊版'}，下面稱為「改良前」")

    # ---- 這一輪的改良：每一步只在驗證集比較「加之前／加之後」，有改善才保留
    cur = full_cfg(chosen) | {k: chosen[k] for k in ("val_MAE_rent", "val_MAE_return", "val_MAE_mean")}
    steps = []

    def try_step(name, description, candidates, extra=None):
        """extra 不是 None 時，每個候選（與之前的設定）另外記錄 extra(驗證預測) 的結果。"""
        nonlocal cur
        before = {k: cur[k] for k in ("val_MAE_rent", "val_MAE_return", "val_MAE_mean")}
        tried = []
        for cand in candidates:
            cand = full_cfg(cand)
            if all(cand[k] == cur[k] for k in CFG_KEYS):
                continue
            sc, pv = val_scores(cand)
            tried.append({k: cand[k] for k in CFG_KEYS} | sc
                         | ({"extra": extra(pv)} if extra else {}))
        best = min(tried, key=lambda c: c["val_MAE_mean"]) if tried else None
        adopted = best is not None and best["val_MAE_mean"] < before["val_MAE_mean"]
        entry = {"step": name, "description": description, "before": before,
                 "before_config": {k: cur[k] for k in CFG_KEYS},
                 "best_candidate": best, "adopted": adopted, "candidates": tried}
        if extra:
            entry["before_extra"] = extra(val_scores(cur)[1])
        steps.append(entry)
        after = best if adopted else before
        print(f"  {name}：之前 借車 {before['val_MAE_rent']:.4f}／還車 {before['val_MAE_return']:.4f}"
              f"（平均 {before['val_MAE_mean']:.5f}）；最佳候選 "
              + (f"借車 {best['val_MAE_rent']:.4f}／還車 {best['val_MAE_return']:.4f}"
                 f"（平均 {best['val_MAE_mean']:.5f}，{cfg_label(best)}）" if best else "無")
              + f" → {'採用' if adopted else '不採用'}")
        if adopted:
            cur = dict(best)
        return after

    print(f"\n== 這一輪的改良（{val_month} 驗證，依序進行，只保留驗證 MAE 有變低的）==")
    try_step("1 國定假日與補班日",
             "平日放假當成星期六或星期日（底、星期幾 × 時段、是否週末都改用週末型），補班日當成星期五；"
             "另可加「平日放假 × 時段」5 個指標",
             [cur | {"holiday_dow": h, "holiday_feature": f}
              for h in HOLIDAY_DOW_OPTIONS for f in HOLIDAY_FEATURE_OPTIONS])
    if cur["level_weeks"] is not None:
        try_step("2 近期水準乘數平日／週末分開",
                 "平日型、週末型各算一個近期水準乘數，往共用值收縮（收縮強度 split_k）",
                 [cur | {"level_split_k": k} for k in LEVEL_SPLIT_K_GRID])
    try_step("3 訓練時排除異常日",
             f"擬合資料排除「全區當天借車 < 同類型日子中位數 × {ANOMALY_RATIO:g}」的日子",
             [cur | {"exclude_anomalies": True}])
    try_step("4a 近期水準的期間與收縮強度",
             "近期水準取最後幾週、收縮強度 k 重新選（含不用近期水準）",
             [cur | {"level_weeks": None, "level_k": None, "level_split_k": None}]
             + [cur | {"level_weeks": w, "level_k": k}
                for w in RETUNE_LEVEL_WEEKS for k in RETUNE_LEVEL_K])
    try_step("4b 時間加權的半衰期", "底的指數衰減半衰期（月）重新選",
             [cur | {"half_life_months": h} for h in RETUNE_HALF_LIFE])
    try_step("4c 底的收縮強度", "底（站 × 星期幾 × 小時）往「是否週末」平均收縮的 k 重新選",
             [cur | {"shrink_k": k} for k in RETUNE_SHRINK_K])
    if cur["level_weeks"] is not None:
        try_step("4d 近期水準平日／週末分開的收縮強度（再調一次）",
                 "前面的設定改變後，split_k 再選一次（含不分開）",
                 [cur | {"level_split_k": k} for k in [None] + LEVEL_SPLIT_K_GRID])

    # 第 5 步：平日放假的處理方式（假日指標怎麼分組、平日放假當成星期幾），只用驗證集決定
    val_dates = val_df["obs_date"].to_numpy()[val_mask]
    val_hol_days = sorted(d for d in np.unique(val_dates) if holiday_code(d) == HOL_WEEKDAY_HOLIDAY)

    def holiday_day_totals(pv):
        """驗證月份每一天平日放假的全區預測與實際（借車、還車）。"""
        out = []
        for d in val_hol_days:
            m = val_dates == d
            out.append({"date": d, "name": cal.holiday_name(d),
                        **{f"{t}_{k}": round(float(v[t][m].sum()), 1)
                           for t in TARGETS for k, v in (("pred", pv), ("actual", val_P.y))}})
        return out

    try_step("5 平日放假的處理方式",
             "假日指標的分法：全部共用（single）、上課期間／寒暑假分開（period）、春節連假／其他分開（cny）、"
             "只有春節連假（cny_only）、民俗節日連假／其他分開（festival）、春節／其他民俗節日／其他分開"
             "（festival_cny）或不加指標，× 平日放假當星期六、星期日或不換星期（用平日的底乘上學到的比例）",
             [cur | {"holiday_dow": h, "holiday_feature": f}
              for h in HOLIDAY_DOW_OPTIONS for f in (False, True) + HOLIDAY_MODES[1:]],
             extra=holiday_day_totals)
    final_cfg = dict(cur)
    final_scores, final_val_pred = val_scores(final_cfg)
    print(f"最終設定：{cfg_label(final_cfg)}，驗證 MAE 借車 {final_scores['val_MAE_rent']:.4f}、"
          f"還車 {final_scores['val_MAE_return']:.4f}")

    val_by_period = period_breakdown(val_P, {
        "baseline": base_rows(val_P, vbase), "old_model": old_val_pred, "new_model": new_val_pred,
        "final_model": final_val_pred})

    # ---- 用整個訓練集重新擬合
    _tr_parts = {}

    def tr_part(cfg):
        key = (cfg.get("holiday_dow"), bool(cfg.get("exclude_anomalies")))
        if key not in _tr_parts:
            f = tr[~tr["obs_date"].isin(anom_dates["train"])] if key[1] else tr
            _tr_parts[key] = Part(f, station_index, key[0])
        return _tr_parts[key]

    cfgs = {"old_model": old_cfg, "new_model": new_cfg, "final_model": final_cfg}
    params = {m: fit_full(tr_part(c), n_st, c) for m, c in cfgs.items()}
    tr_P = tr_part(PREVIOUS_CFG)
    base_params = fit_base(tr_P, n_st)

    # ---- 測試集評估（只做這一次）：排除異常日（主要結果）與不排除兩種
    te_raw = Part(te, station_index)
    seen_mask = ~np.isnan(base_rows(te_raw, base_params)["rent"])
    unseen = sorted({stations[i] for i in te_raw.sidx[~seen_mask]})
    te_dates = te["obs_date"].to_numpy()
    _te_parts = {}

    def te_part(hd):
        if hd not in _te_parts:
            _te_parts[hd] = Part(te, station_index, hd).subset(seen_mask)
        return _te_parts[hd]

    te_P = te_part(None)
    te_day = te_dates[seen_mask]
    full_preds = {"baseline": base_rows(te_P, base_params)}
    for m, c in cfgs.items():
        full_preds[m] = predict_part(te_part(c.get("holiday_dow")), params[m], c)
    kinds = {d: cal.day_kind(d) for d in np.unique(te_day)}
    kind_group = {cal.WORKDAY: "平日", cal.MAKEUP_WORKDAY: "平日", cal.WEEKEND: "週末",
                  cal.WEEKDAY_HOLIDAY: "平日假日"}
    row_group = np.array([kind_group[kinds[d]] for d in te_day])

    def evaluate(keep):
        sub_y = {t: te_P.y[t][keep] for t in TARGETS}
        rainy = te_P.is_rainy[keep]
        versions = {t: {m: evaluate_test(sub_y[t], p[t][keep], rainy) for m, p in full_preds.items()}
                    for t in TARGETS}
        groups = {}
        for g in ("全部", "平日", "週末", "平日假日"):
            gm = keep if g == "全部" else keep & (row_group == g)
            if not gm.any():
                continue
            groups[g] = {"days": int(len(np.unique(te_day[gm]))), "rows": int(gm.sum()),
                         **{m: {t: mae(te_P.y[t][gm], p[t][gm]) for t in TARGETS}
                            for m, p in full_preds.items()}}
        return versions, groups, rainy

    keep_ex = ~np.isin(te_day, list(anom_dates["test"]))
    versions, by_kind, rainy = evaluate(keep_ex)
    versions_all, by_kind_all, _ = evaluate(np.ones(te_P.n, bool))
    te_eval = te_P.subset(keep_ex)
    test_by_period = period_breakdown(te_eval, {m: {t: p[t][keep_ex] for t in TARGETS}
                                                for m, p in full_preds.items()})
    results = {t: {"baseline": versions[t]["baseline"], "model": versions[t]["final_model"]}
               for t in TARGETS}
    # 測試月份每天全區的預測與實際（借車），看假日與異常日
    daily_rows = []
    for d in np.unique(te_day):
        m = te_day == d
        row = {"date": d, "day_kind": kinds[d], "holiday_name": cal.holiday_name(d) or "",
               "anomaly": d in anom_dates["test"], "actual_rent": int(te_P.y["rent"][m].sum()),
               "actual_return": int(te_P.y["return"][m].sum())}
        for mth, p in full_preds.items():
            row[f"{mth}_rent"] = round(float(p["rent"][m].sum()), 1)
            row[f"{mth}_return"] = round(float(p["return"][m].sum()), 1)
        daily_rows.append(row)
    elapsed = time.perf_counter() - t0

    method_names = (("baseline", "基準"), ("old_model", "舊版"), ("new_model", "改良前"),
                    ("final_model", "改良後"))
    print(f"\n== 測試集評估（{test_month}）==")
    if unseen:
        print(f"訓練集沒有資料、評估時排除的站：{', '.join(unseen)}")
    for title, vv, gg in (("排除異常日 " + ("、".join(sorted(anom_dates["test"])) or "（無）"),
                           versions, by_kind), ("不排除異常日", versions_all, by_kind_all)):
        print(f"[{title}]")
        print(f"  {'目標':<4}{'方法':<6}{'MAE':>9}{'RMSE':>9}{'下雨MAE':>10}{'沒下雨MAE':>10}")
        for t, tn in (("rent", "借車"), ("return", "還車")):
            for mth, nn in method_names:
                m = vv[t][mth]
                print(f"  {tn:<4}{nn:<6}{m['MAE']:>9.4f}{m['RMSE']:>9.4f}"
                      f"{m['MAE_rainy_hours']:>10.4f}{m['MAE_dry_hours']:>10.4f}")
        for g, e in gg.items():
            print(f"  {g} {e['days']} 天：" + "、".join(
                f"{nn} {e[mth]['rent']:.4f}／{e[mth]['return']:.4f}" for mth, nn in method_names))
    for r in daily_rows:
        if r["day_kind"] != cal.WORKDAY and r["day_kind"] != cal.WEEKEND or r["anomaly"]:
            print(f"  {r['date']}（{r['day_kind']}{' ' + r['holiday_name'] if r['holiday_name'] else ''}"
                  f"{'，異常日' if r['anomaly'] else ''}）全區借車 實際 {r['actual_rent']:,}、"
                  f"改良前預測 {r['new_model_rent']:,.0f}、改良後預測 {r['final_model_rent']:,.0f}")
    print(f"訓練耗時（讀資料＋調參數＋擬合＋評估）：{elapsed:.1f} 秒")

    comparison = {t: compare(results[t]["model"], results[t]["baseline"], "model", "baseline")
                  for t in TARGETS}
    final_vs_before = {t: compare(versions[t]["final_model"], versions[t]["new_model"],
                                  "final_model", "new_model") for t in TARGETS}

    # ---- 存檔
    MODEL_DIR.mkdir(exist_ok=True)
    final, cfg = params["final_model"], final_cfg
    has_data = ~np.all(np.isnan(base_params["rent"]), axis=(1, 2))
    sids = [s for i, s in enumerate(stations) if has_data[i]]
    baseline_table, by_dow = {}, {}
    for sid in sids:
        i = station_index[sid]
        entry = {}
        for w, dow in ((0, 0), (1, 5)):
            for t in TARGETS:
                entry[f"{t}_{'weekend' if w else 'weekday'}"] = [
                    _r(v) for v in base_params[t][i, dow]]
        baseline_table[sid] = entry
        by_dow[sid] = {t: [[_r(v) for v in final["base"][t][i, d]] for d in range(7)]
                       for t in TARGETS}
    # 各站下雨乘數：存檔版本有用就存它用的；沒用時仍存「新版驗證選出的 k」算出的值，供介面參考
    rain_k_for_table = cfg["rain_k"] if cfg["rain_k"] is not None else new_cfg["rain_k"]
    if cfg["rain_k"] is not None:
        rain_table, rainy_hours = final["rain"], final["rainy_hours"]
    else:
        tmp = fit_full(tr_part(cfg), n_st, cfg | {"rain_k": rain_k_for_table or RAIN_K_GRID[1],
                                                   "level_weeks": None})
        rain_table, rainy_hours = tmp["rain"], tmp["rainy_hours"]
    station_rain = {sid: {"rent": _r(rain_table["rent"][station_index[sid]]),
                          "return": _r(rain_table["return"][station_index[sid]]),
                          "train_rainy_hours": int(rainy_hours[station_index[sid]])}
                    for sid in sids}
    station_level = None
    if cfg["level_weeks"] is not None:
        station_level = {sid: {t: [_r(v) for v in final["level"][t][station_index[sid]]]
                               for t in TARGETS} for sid in sids}
    station_break = None
    if uses_period(cfg) and cfg["break_k"] is not None:
        station_break = {sid: {t: [_r(v) for v in final["break"][t][station_index[sid]]]
                               for t in TARGETS} for sid in sids}
    fnames = feature_names(cfg["use_month"], uses_period(cfg), holiday_mode(cfg["holiday_feature"]))
    tr_used = tr_part(cfg)
    level_end = pd.Timestamp("2000-01-01") + pd.Timedelta(days=int(tr_used.day.max()))
    model = {
        "description": ("預測值 = 底(站, 模型用的星期幾, 小時) × exp(intercept + Σ coef × 特徵)"
                        " × 各站寒暑假乘數（寒暑假且 station_break_multiplier 不是 null 時）"
                        " × 各站下雨乘數（下雨小時且 station_rain_applied 為 true）"
                        " × 各站近期水準乘數（station_level 不是 null 時；[平日型, 週末型]）；"
                        "模型用的星期幾：holiday.holiday_dow 不是 null 時，平日放假改成 holiday_dow、"
                        "補班日改成 holiday.makeup_dow（依 academic_calendar.day_kind(日期)）；"
                        "period_mode 不是 none 時，特徵包含「寒暑假 × 時段 × 是否週末」，"
                        "期間由 academic_calendar.period_of(日期) 判斷"),
        "trained_at": app_config.taipei_now().isoformat(timespec="seconds"),
        "train_months": train_months,
        "version": "final",
        "config": {k: cfg[k] for k in CFG_KEYS},
        "period_mode": cfg["period_mode"],
        "calendar": {"source": [cal.SOURCE_114, cal.SOURCE_115],
                     "first_date": cal.FIRST_DATE.isoformat(), "last_date": cal.LAST_DATE.isoformat()},
        "holiday": {"source": cal.HOLIDAY_SOURCE, "holiday_dow": cfg["holiday_dow"],
                    "makeup_dow": MAKEUP_DOW if cfg["holiday_dow"] is not None else None,
                    "use_holiday_feature": holiday_mode(cfg["holiday_feature"]) is not None,
                    "holiday_feature_mode": holiday_mode(cfg["holiday_feature"]),
                    "holiday_feature_groups": list(HOLIDAY_GROUPS.get(holiday_mode(cfg["holiday_feature"]), ())),
                    "lunar_new_year_rule": ("辦公日曆表上連續放假（含週末與補假）的一段日子裡，只要有一天備註是"
                                            + "、".join(CNY_NAMES) + "，整段都算春節連假"),
                    "festival_rule": ("連續放假的一段日子裡，只要有一天備註包含"
                                      + "、".join(FESTIVAL_KEYWORDS) + "，整段都算民俗節日連假")},
        "excluded_anomaly_days": sorted(anom_dates["train"]) if cfg["exclude_anomalies"] else [],
        "station_break_cells": ["寒假平日", "寒假週末", "暑假平日", "暑假週末"],
        "station_break_multiplier": station_break,
        "ridge_lambda": cfg["ridge_lambda"],
        "use_month": cfg["use_month"],
        "band_edges": BAND_EDGES, "band_names": BAND_NAMES,
        "rain_edges_mm": RAIN_EDGES, "rain_names": RAIN_NAMES,
        "temp_edges_c": TEMP_EDGES, "temp_names": TEMP_NAMES,
        "feature_names": fnames,
        "coefficients": {t: {"intercept": float(final["coefs"][t][0]),
                             "coef": [float(v) for v in final["coefs"][t][1:]]} for t in TARGETS},
        "station_names": {sid: names.get(sid, "") for sid in sids},
        "baseline": baseline_table,
        "baseline_by_dow": by_dow,
        "station_rain_applied": cfg["rain_k"] is not None,
        "station_rain_k": rain_k_for_table,
        "station_rain_multiplier": station_rain,
        "station_level_from": (None if station_level is None else
                               f"訓練集最後 {cfg['level_weeks']} 週（截至 {level_end:%Y-%m-%d}）"),
        "station_level_cells": ["平日型", "週末型"],
        "station_level_split_k": cfg["level_split_k"],
        "station_level": station_level,
    }
    MODEL_PATH.write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")),
                          encoding="utf-8")
    labels = {"baseline": "站 × 是否週末 × 小時 的訓練集平均（全部期間，不排除異常日）",
              "old_model": "寒暑假處理前存檔的設定：" + cfg_label(old_cfg),
              "new_model": "改良前（這一輪之前存檔的版本）：" + cfg_label(new_cfg),
              "final_model": "改良後（這一輪存檔的版本）：" + cfg_label(final_cfg)}
    anomaly_rule = (f"全區當天借車總數 < 同類型日子（academic_calendar 的期間 × 上班日／放假日，放假日 = 週末或"
                    f"平日放假）借車總數中位數 × {ANOMALY_RATIO:g}；中位數只用訓練集的日子計算"
                    "（驗證階段只用擬合月份）")
    evaluation = {
        "generated_at": model["trained_at"],
        "split": split,
        "holidays": {"source": cal.HOLIDAY_SOURCE,
                     "weekday_holidays_and_makeup_days_in_data": [
                         {"date": d, "name": n, "day_kind": cal.day_kind(d)} for d, n in hol_days]},
        "anomaly_days": {"rule": anomaly_rule,
                         "train": anom["train"], "fit_months": anom["fit"],
                         "validation": anom["val"], "test": anom["test"],
                         "missing_days": missing_days,
                         "missing_days_note": "trip_flow 完全沒有資料的日子（不在任何資料集裡，無法評估）"},
        "validation": {"fit_months": train_months[:-1], "val_month": val_month,
                       "excluded_anomaly_days": sorted(anom_dates["val"]),
                       "baseline_val_MAE": base_val,
                       "grid": old_grid,
                       "selected": {"ridge_lambda": cfg["ridge_lambda"],
                                    "use_month": cfg["use_month"]},
                       "baseline_grid": base_grid,
                       "combinations": combos,
                       "ablation": abl,
                       "old_config": old_cfg,
                       "new_config": new_cfg,
                       "selected_version": "final",
                       "improvement_steps": steps,
                       "improvement_note": ("第 0 步（上一版的網格）選出「改良前」設定後，依序嘗試 1～4d，"
                                            "每一步只比較驗證集 MAE（借車、還車平均），有變低才保留；"
                                            "測試集沒有用來挑選任何設定"),
                       "selected_config": final_cfg | final_scores,
                       "best_without_period": best_none,
                       "best_with_period": best_any,
                       "best_with_period_and_station_rain": best_rain,
                       "station_rain_tie_rule": (
                           f"有處理寒暑假的組合中，有各站下雨乘數的最佳組合與整體最佳的驗證 MAE 差距小於 "
                           f"{RAIN_TIE_TOL:g} 時，新版採用有各站下雨乘數的組合（區塊七下雨影響排行需要它）"),
                       "MAE_by_period": val_by_period,
                       "MAE_by_period_note": (
                           f"驗證月份 {val_month} 依 academic_calendar.py 分開計算；"
                           "寒暑假只有 9/1～9/6 這 6 天暑假（沒有寒假），樣本很少，只能當參考。"
                           "這裡的各版本是在擬合月份上擬合的版本（不是用整個訓練集重新擬合的存檔版本）。")},
        "test": {"month": test_month, "rows_evaluated": int(te_eval.n),
                 "rainy_rows": int(rainy.sum()), "dry_rows": int((~rainy).sum()),
                 "excluded_unseen_stations": unseen,
                 "excluded_anomaly_days": anom["test"],
                 "metrics_note": ("metrics、metrics_by_version、MAE_by_day_kind、MAE_by_period 排除異常日；"
                                  "*_including_anomaly_days 是不排除時的結果"),
                 "metrics": results, "better_method": comparison,
                 "model_version": "final_model",
                 "metrics_by_version": versions,
                 "metrics_by_version_including_anomaly_days": versions_all,
                 "MAE_by_day_kind": by_kind,
                 "MAE_by_day_kind_including_anomaly_days": by_kind_all,
                 "versions": labels,
                 "MAE_by_period": test_by_period,
                 "final_vs_before": final_vs_before,
                 "daily_totals": daily_rows},
        "train_seconds": round(elapsed, 2),
    }
    EVAL_PATH.write_text(json.dumps(evaluation, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已儲存：{MODEL_PATH.relative_to(BASE_DIR)}、{EVAL_PATH.relative_to(BASE_DIR)}")
    global _MODEL_CACHE
    _MODEL_CACHE = None
    return evaluation


# ---------------------------------------------------------------- 預測
_MODEL_CACHE = None


def load_model(path=MODEL_PATH):
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        if not Path(path).exists():
            raise FileNotFoundError(f"找不到 {path}，請先執行 train")
        _MODEL_CACHE = json.loads(Path(path).read_text(encoding="utf-8"))
    return _MODEL_CACHE


def resolve_station(key):
    """站點代號或完整站名（可省略 YouBike2.0_ 前綴）→ 站點代號。"""
    model = load_model()
    if key in model["baseline"]:
        return key
    for sid, name in model["station_names"].items():
        if key in (name, name.replace("YouBike2.0_", "")):
            return sid
    raise KeyError(f"模型中沒有這個站：{key}")


def predict(station_id, date_str, hour, precipitation_mm, temperature):
    """回傳 (預測借車次數, 預測還車次數)。只讀 models/prediction_model.json。

    期間（上課期間／寒假／暑假）由 date_str 經 academic_calendar.period_of() 自動判斷；
    模型有處理寒暑假而日期不在行事曆範圍內時丟出 ValueError。"""
    model = load_model()
    sid = resolve_station(str(station_id))
    hour = int(hour)
    if not 0 <= hour <= 23:
        raise ValueError("hour 必須在 0～23")
    d = dt.date.fromisoformat(date_str)
    use_month = model["use_month"]
    use_period = model.get("period_mode", "none") != "none"
    hinfo = model.get("holiday") or {}
    # 假日指標分法：新格式存在 holiday_feature_mode，舊格式只有 use_holiday_feature（True = single）
    use_holiday = holiday_mode(hinfo.get("holiday_feature_mode", hinfo.get("use_holiday_feature")))
    period = period_code(d) if use_period or use_holiday == "period" else 0
    hol = holiday_code(d)
    # 平日放假當成週末型（holiday_dow）、補班日當成平日型；模型沒有處理假日時用日曆上的星期幾
    dow = int(effective_dow([d.weekday()], [hol], hinfo.get("holiday_dow"))[0])
    precip = float(precipitation_mm)
    X = build_features([dow], [hour], [d.month], [precip], [float(temperature)], use_month,
                       [period], use_period, [hol], use_holiday, [festival_code(d)])[0]
    raining = bool(_rain_level(precip) > 0)
    by_dow = model.get("baseline_by_dow")
    out = []
    for t in TARGETS:
        if by_dow is not None:
            base = by_dow[sid][t][dow][hour]
        else:
            base = model["baseline"][sid][f"{t}_{'weekend' if dow >= 5 else 'weekday'}"][hour]
        if base is None:
            raise ValueError(f"{sid} 在訓練集沒有星期{DOW_NAMES[dow]} {hour} 點的資料")
        c = model["coefficients"][t]
        value = base * np.exp(c["intercept"] + X @ np.array(c["coef"]))
        if period > 0 and model.get("station_break_multiplier"):
            value *= model["station_break_multiplier"][sid][t][(period - 1) * 2 + (dow >= 5)]
        if raining and model.get("station_rain_applied"):
            value *= model["station_rain_multiplier"][sid][t]
        if model.get("station_level"):
            level = model["station_level"][sid][t]
            # [平日型, 週末型]；舊格式是單一數字
            value *= level[int(dow >= 5)] if isinstance(level, list) else level
        out.append(float(value))
    return out[0], out[1]


def main():
    ap = argparse.ArgumentParser(description="YouBike 每站每小時借車／還車預測模型")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train", help="訓練、評估並儲存到 models/")
    p = sub.add_parser("predict", help="用存好的參數預測")
    p.add_argument("--station", required=True, help="站點代號或站名")
    p.add_argument("--date", required=True, help="YYYY-MM-DD")
    p.add_argument("--hour", required=True, type=int, help="0～23")
    p.add_argument("--rain", required=True, type=float, help="該小時雨量 mm")
    p.add_argument("--temp", required=True, type=float, help="氣溫 °C")
    args = ap.parse_args()
    if args.cmd == "train":
        train()
    else:
        sid = resolve_station(args.station)
        rent, ret = predict(sid, args.date, args.hour, args.rain, args.temp)
        name = load_model()["station_names"].get(sid, "")
        print(f"{name}（{sid}）{args.date} {args.hour:02d}:00，雨量 {args.rain:g} mm、"
              f"氣溫 {args.temp:g} °C")
        print(f"預測借車 {rent:.2f} 次、還車 {ret:.2f} 次")


if __name__ == "__main__":
    main()
