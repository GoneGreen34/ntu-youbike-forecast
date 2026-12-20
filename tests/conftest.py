"""共用設定：不寫 bytecode、把專案根目錄加入 sys.path、提供唯讀資料庫與暫存資料夾。"""

from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import pytest

# 之後 import 的模組（app.py、step*.py、測試檔）都不寫 __pycache__。
sys.dont_write_bytecode = True

TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
DB_PATH = ROOT / "ntu_youbike.db"
APP_PATH = ROOT / "app.py"
DEFAULT_STATION_NAME = "YouBike2.0_捷運公館站(2號出口)"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_ROOT_PYCACHE_EXISTED = (ROOT / "__pycache__").exists()


def open_readonly_db() -> sqlite3.Connection:
    """以 SQLite URI 的 mode=ro 開啟專案資料庫，任何寫入都會失敗。"""
    return sqlite3.connect(f"{DB_PATH.as_uri()}?mode=ro", uri=True)


@pytest.fixture(scope="session")
def ro_db():
    conn = open_readonly_db()
    try:
        yield conn
    finally:
        conn.close()


@pytest.fixture
def scratch_dir():
    """測試用暫存資料夾，測試結束後整個刪除。"""
    with tempfile.TemporaryDirectory(prefix="youbike_test_", ignore_cleanup_errors=True) as path:
        yield Path(path)


def pytest_sessionfinish(session, exitstatus):
    # conftest.py 與 sys.dont_write_bytecode 生效前就被 pytest 匯入的檔案可能已寫出 .pyc，結束時清掉。
    shutil.rmtree(TESTS_DIR / "__pycache__", ignore_errors=True)
    if not _ROOT_PYCACHE_EXISTED:
        shutil.rmtree(ROOT / "__pycache__", ignore_errors=True)
