"""上傳前的個資與機密檢查：掃描「會被上傳的所有檔案」（排除 .gitignore 列的檔案）。

用法（在專案資料夾執行）::

    python tools/check_privacy.py          # 列出會上傳的檔案與找到的問題；有問題時結束代碼 1
    python tools/check_privacy.py --list   # 只列出會上傳的檔案與總大小

找的東西
--------
* 這台電腦的 Windows 使用者名稱（從環境變數 USERNAME 與家目錄名稱取得，不寫死在程式裡）
* 使用者資料夾路徑：磁碟代號後面接 \\Users\\名稱（反斜線或斜線都算）、/Users/名稱、/home/名稱
* email 地址（GitHub Actions 機器人的公開 noreply 地址除外）
* 密碼、API key、token：password= / api_key= / token= 之類的設定，以及常見的金鑰格式
  （GitHub ghp_／github_pat_、OpenAI／Anthropic sk-、AWS AKIA、Google AIza、Slack xox?-、私鑰）

.gitignore 的比對只支援這個專案用到的寫法（檔名、*.副檔名、資料夾/），跟 git 的完整規則不同；
真正上傳前可以在 GitHub Desktop 或 `git status` 再看一次清單。
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALWAYS_SKIP_DIRS = {".git"}
ALLOWED_EMAILS = {"41898282+github-actions[bot]@users.noreply.github.com"}

KEY_PATTERNS = {
    "密碼／金鑰設定": re.compile(
        r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?key|auth[_-]?token|token)\b\s*[:=]\s*['\"][^'\"\s]{6,}['\"]"
    ),
    "GitHub token": re.compile(r"\b(ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gh[ousr]_[A-Za-z0-9]{20,})"),
    "sk- 金鑰": re.compile(r"\bsk-(ant-)?[A-Za-z0-9_\-]{20,}"),
    "AWS 金鑰": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    "Slack token": re.compile(r"\bxox[abprs]-[0-9A-Za-z\-]{10,}"),
    "私鑰": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
EMAIL = re.compile(r"[A-Za-z0-9._%+\-\[\]]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
USER_PATH = re.compile(r"(?i)([A-Z]:[\\/]+Users[\\/]+[^\\/\s\"'<>|]+|(?<![A-Za-z])/(?:Users|home)/[A-Za-z0-9._\-]+)")


def load_ignore_patterns(root: Path = ROOT) -> list[str]:
    path = root / ".gitignore"
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def is_ignored(rel: str, patterns: list[str]) -> bool:
    parts = rel.split("/")
    for pattern in patterns:
        if pattern.endswith("/"):
            name = pattern.rstrip("/")
            if any(fnmatch.fnmatch(part, name) for part in parts[:-1]):
                return True
        elif "/" in pattern:
            if fnmatch.fnmatch(rel, pattern.lstrip("/")):
                return True
        elif any(fnmatch.fnmatch(part, pattern) for part in parts):
            return True
    return False


def upload_files(root: Path = ROOT) -> list[Path]:
    patterns = load_ignore_patterns(root)
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if rel.split("/")[0] in ALWAYS_SKIP_DIRS or is_ignored(rel, patterns):
            continue
        files.append(path)
    return files


def user_names() -> set[str]:
    names = {os.environ.get("USERNAME", ""), os.environ.get("USER", ""), Path.home().name}
    return {name for name in names if len(name) >= 3}


def scan_text(text: str, names: set[str]) -> list[tuple[int, str, str]]:
    findings = []
    name_patterns = [re.compile(rf"(?i)(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])") for name in names]
    for number, line in enumerate(text.splitlines(), 1):
        for match in USER_PATH.finditer(line):
            findings.append((number, "使用者資料夾路徑", match.group(0)))
        for pattern in name_patterns:
            for match in pattern.finditer(line):
                findings.append((number, "Windows 使用者名稱", match.group(0)))
        for match in EMAIL.finditer(line):
            if match.group(0) not in ALLOWED_EMAILS:
                findings.append((number, "email", match.group(0)))
        for label, pattern in KEY_PATTERNS.items():
            for match in pattern.finditer(line):
                findings.append((number, label, match.group(0)))
    return findings


def read_any(path: Path) -> str:
    """文字檔用 UTF-8；資料庫等二進位檔也逐位元組轉成文字掃描（看得到裡面存的字串）。"""
    data = path.read_bytes()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("utf-8", errors="ignore")


def mask(value: str, names: set[str]) -> str:
    """報告裡不直接印出使用者名稱。"""
    for name in names:
        value = re.sub(re.escape(name), "<使用者名稱>", value, flags=re.IGNORECASE)
    return value


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    parser = argparse.ArgumentParser(description="上傳前的個資與機密檢查")
    parser.add_argument("--list", action="store_true", help="只列出會上傳的檔案與總大小")
    args = parser.parse_args()
    files = upload_files()
    total = sum(path.stat().st_size for path in files)
    print(f"會上傳的檔案：{len(files)} 個，共 {total / 1_000_000:.1f} MB")
    for path in files:
        print(f"  {path.relative_to(ROOT).as_posix()}  ({path.stat().st_size:,} bytes)")
    big = [path for path in files if path.stat().st_size >= 100_000_000]
    if big:
        print("超過 GitHub 單檔 100 MB 上限：" + "、".join(p.name for p in big))
    if args.list:
        return 1 if big else 0
    names = user_names()
    problems = 0
    for path in files:
        for number, label, value in scan_text(read_any(path), names):
            problems += 1
            print(f"[{label}] {path.relative_to(ROOT).as_posix()}:{number}: {mask(value, names)}")
    print("檢查結果：" + ("沒有找到個資或機密。" if not problems and not big else f"找到 {problems} 處，請修改後再上傳。"))
    return 1 if problems or big else 0


if __name__ == "__main__":
    raise SystemExit(main())
