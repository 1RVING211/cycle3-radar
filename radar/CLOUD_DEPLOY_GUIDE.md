# Cycle 3 雲端手機雷達 ＋ Telegram 推播（5 分鐘設定指南）

設定完成後，**就算你屋企部電腦關機**，GitHub 雲端都會喺 **星期一至五香港時間 `09:02 – 23:47`（覆蓋恒指晨光第一槍＋歐盤＋美盤）每 15 分鐘自動掃描一次**：
1. **手機網頁戰情室**：自動更新至你專屬嘅 HTTPS 網址（可加到 iPhone／Android 主畫面當 App 用，圖表全部內嵌、手機排版＋點圖全螢幕放大）。
2. **Telegram 即時推播**：一旦觸發 **可執行靚位（A+ / A 級）** 或 **把脈起手預警**，即時將**帶完整標註嘅繁體中文圖表＋價位＋手機戰情室連結**推到你手機 Telegram（並自動去重，唔會重複洗版）。

---

## 第一步：建立 Telegram Bot 同拎你嘅 Chat ID（約 2 分鐘）

1. 喺手機開 Telegram，搜尋 **`@BotFather`**，按 **Start**。
2. 傳送 `/newbot`，跟提示改一個名（例如 `Cycle 3 Radar`）同一個以 `bot` 結尾嘅 username（例如 `alvin_c3_radar_bot`）。
3. `@BotFather` 會畀你一條 **`Bot Token`**（格式似 `123456789:AAFxxxxxx...`），先複製低。
4. **重要**：點擊 `@BotFather` 訊息入面你新 Bot 嘅連結，按一次 **Start**（或者傳一句 `hi`），如果唔係 Bot 唔可以主動 send 訊息畀你。
5. 搵自己嘅 **`Chat ID`**：喺 Telegram 搜尋 **`@userinfobot`**，按 **Start**，佢會即刻覆你一串數字 **`Id`**（例如 `123456789`），複製低。

> 💡 **本機先測試一次（可選）**：
> 喺 PowerShell 貼上兩行再跑測試，Telegram 收到「✅ 連線測試成功」即代表 Token 同 Chat ID 完全正確：
> ```powershell
> $env:RADAR_TG_TOKEN="貼上你的Bot_Token"
> $env:RADAR_TG_CHAT_ID="貼上你的Chat_ID"
> .\venv\Scripts\python.exe radar\run_radar.py --test-telegram
> ```

---

## 第二步：建立 GitHub Repo 並推上雲端（約 2 分鐘）

> 🔒 **放心安全**：我哋已經寫好嚴格白名單 `.gitignore`，**只會上傳 `radar/` 同 6 個必要嘅分析 `.py` 檔（總共十幾個純程式碼檔）**——你資料夾入面所有課程影片 `.mp4`、PDF 筆記、截圖、逐字稿、本地密碼檔都**絕對唔會被上傳**！

1. 登入 [github.com](https://github.com) → 右上角 `+` → **New repository**：
   - Repository name 填例如 `cycle3-radar`
   - 選擇 **Public**（GitHub Pages 免費版需要 Public；網頁入面完全無你嘅個人戶口或密碼，只有公開市場報價與圖表；*如果你有 GitHub Pro 亦可以揀 Private*）
   - 唔好勾選 README / .gitignore，直接按 **Create repository**。
2. 喺本機工作區開 PowerShell，逐行貼上（把 `<你的GitHub用戶名>` 換成你真正嘅 username）：
   ```powershell
   git init -b main
   git status
   ```
   *(確認 `git status` 只出現十幾個 `.py` / `.yml` / `.txt` / `.md` 檔，完全無任何 `.mp4` 或 `.pdf`)*
   ```powershell
   git add .
   git commit -m "Deploy Cycle 3 Cloud Radar"
   git remote add origin https://github.com/<你的GitHub用戶名>/cycle3-radar.git
   git push -u origin main
   ```

---

## 第三步：喺 GitHub 填 Telegram Secrets ＋ 開啟手機網頁（約 1 分鐘）

### 3.1 填入 Telegram 密碼（安全加密，無人睇到）
打開你嘅 GitHub Repo → **Settings** → 左邊 **Secrets and variables** → **Actions** → 按 **New repository secret** 新增兩個：
- Name: `RADAR_TG_TOKEN` ｜ Secret: *(貼上你嘅 Bot Token)*
- Name: `RADAR_TG_CHAT_ID` ｜ Secret: *(貼上你嘅 Chat ID 數字)*

*(可選設定)*：如果你想只收 **A+ / A 級** 而唔收把脈預警，可以喺 `.github/workflows/radar.yml` 將 `RADAR_TG_NOTIFY_L1` 預設改為 `false`；或者喺 Variables 加 `RADAR_TG_MIN_SCORE`（預設 `6.5`）。

### 3.2 開啟 GitHub Pages（手機網址）
同一頁 **Settings** → 左邊 **Pages**：
- **Source** 揀選 **`GitHub Actions`**（唔需要改其他嘢）。

### 3.3 手動觸發第一次掃描測試！
打開 Repo 頂部 **Actions** 分頁 → 左邊揀 **`Cycle 3 Cloud Radar (Mobile + Telegram)`** → 右邊按 **`Run workflow`** → 按綠色 **`Run workflow`** 確認。

等約 1–2 分鐘跑完變綠色剔號 ✅：
1. 你手機 **Telegram** 會即時收到「📡 Cycle 3 雲端雷達掃描完成」訊息＋**手機戰情室連結**（以及任何最新把脈預警／靚位圖表）！
2. 用手機瀏覽器打開連結：`https://<你的GitHub用戶名>.github.io/cycle3-radar/`

---

## 第四步：加到手機主畫面（當原生 App 用）
- **iPhone (Safari)**：打開網址 → 底部「分享」掣 → **「加入主畫面」**。
- **Android (Chrome)**：打開網址 → 右上角 `⋮` → **「加到主畫面」**。

以後出街唔使開電腦：
- 平時唔使心癢係咁刷新——有新靚位／把脈預警，**Telegram 會自動帶圖叮你**；
- 想隨時望晒 8 個市場最新盤面，**手機一按主畫面圖示**即可睇最新戰情室，點任何圖表都會全螢幕放大；
- 如果想隨時即時強制手動掃一次，裝個官方 **GitHub 手機 App** → Actions → 按一下 **Run workflow** 即可！
