# 放上網路的步驟（PowerShell）

網頁放在 Streamlit Community Cloud，即時車數由 GitHub Actions 每 5 分鐘收集一次。
下面每一步的指令都在 **PowerShell** 執行。說明比較詳細的版本在 `README.md` 的「放上網路」一節。

## 0. 打開 PowerShell，進到專案資料夾

在檔案總管打開專案資料夾（有 `app.py` 的那一層），在上方網址列輸入 `powershell` 按 Enter。確認位置對不對：

```powershell
Test-Path .\app.py
```

顯示 `True` 就對了。再確認電腦有裝 git：

```powershell
git --version
```

## 1. 產生網頁用的資料庫

從 `ntu_youbike.db`（只讀取）產生約 40 MB 的 `web_data.db`，並把本機收集到的即時快照放進 `data\live\`：

```powershell
python tools\build_web_db.py --export-live-csv
```

最後應該看到「已產生 web_data.db：40.x MB」和各資料表的列數。

## 2. 上傳前檢查個資和機密

```powershell
python tools\check_privacy.py
```

最後一行要是「檢查結果：沒有找到個資或機密。」。如果列出問題，先改掉再繼續。

## 3. 在 GitHub 建立公開 repo

```powershell
Start-Process "https://github.com/new"
```

- Repository name：例如 `ntu-youbike-dashboard`
- 選 **Public**
- **不要**勾選 Add a README、.gitignore、license（專案裡已經有了）
- 按「Create repository」

## 4. 查你的 GitHub noreply email（commit 的作者 email 會公開）

```powershell
Start-Process "https://github.com/settings/emails"
```

勾選「Keep my email addresses private」，記下下面顯示的 `……@users.noreply.github.com` 地址。

## 5. 用 git 上傳

`web_data.db` 超過 GitHub 網頁上傳的 25 MB 限制，所以用 git 指令上傳。把 `你的帳號`、`你的noreply地址` 換成自己的：

```powershell
git init
git config user.name "你的帳號"
git config user.email "你的noreply地址"
git add .
git status
```

看 `git status` 列出的檔案：**不能**有 `ntu_youbike.db` 和 `logs/`。也可以用這行確認（什麼都沒印出來才對）：

```powershell
git ls-files --cached | Select-String -Pattern "ntu_youbike.db|^logs/"
```

確認沒問題後送出：

```powershell
git commit -m "放上網路的版本"
git branch -M main
git remote add origin https://github.com/你的帳號/ntu-youbike-dashboard.git
git push -u origin main
```

第一次 push 會跳出 GitHub 登入視窗，登入後等上傳完成（約 46 MB）。

## 6. 手動跑一次收集，確認排程正常

```powershell
Start-Process "https://github.com/你的帳號/ntu-youbike-dashboard/actions"
```

- 點左邊「收集即時車數」→ 右邊「Run workflow」→ 綠色「Run workflow」。
- 等一兩分鐘，出現綠色勾勾就成功了，repo 會多一個 `github-actions[bot]` 的 commit（`data/live/` 的 CSV 變多）。
- 如果最後一步顯示權限錯誤（403）：到 repo 的 Settings → Actions → General →「Workflow permissions」選「Read and write permissions」→ Save，再跑一次。

之後每 5 分鐘會自動跑一次（GitHub 忙的時候會延遲，有時十幾分鐘才跑一次）。公開 repo 連續 60 天沒有任何活動時排程會被自動停用，到同一頁重新啟用即可。

## 7. 在 Streamlit Community Cloud 部署網頁

```powershell
Start-Process "https://share.streamlit.io"
```

1. 用 GitHub 帳號登入。
2. 按「Create app」→「Yup, I have an app」。
3. Repository 選剛剛的 repo，Branch 填 `main`，Main file path 填 `app.py`。
4. 按「Advanced settings」，Python version 選 **3.12**，按「Save」。
5. 按部署，第一次安裝套件要等幾分鐘，完成後就會看到網址。

## 8. 之後要更新網頁時

GitHub Actions 會一直新增 commit，所以本機要先把它們拉下來，再上傳自己的修改：

```powershell
git pull --rebase
python tools\build_web_db.py
python tools\check_privacy.py
git add .
git commit -m "更新資料"
git push
```

## 本機照常使用

本機有 `ntu_youbike.db` 時網頁照舊讀它：

```powershell
python -m streamlit run app.py
```
