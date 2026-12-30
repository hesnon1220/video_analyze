# 07 部署與網域

開發與正式環境都走 Docker，避免把 Python、Node、FFmpeg 直接裝進日常系統。供其他使用者在自己電腦執行的桌面版見文末。

## 開發

```powershell
copy .env.example .env
docker compose -f develop/docker-compose.yml up --build
```

- 只開啟 `http://127.0.0.1:15173`
- 後端留在 Compose 內網，不對宿主機公開
- 程式碼以 volume 掛入容器，本機不必另開 venv 或 npm 服務
- 預設建置 GPU 版，使用 PyTorch 與 CUDA 13，需要 NVIDIA 驅動 580 以上。驅動較舊或沒有 NVIDIA 顯示卡時，以 `--build-arg AUTO_AMV_RUNTIME=cpu` 建置 CPU 版

## 分析模型

分析模型在第一次使用時下載到 `models/cache/auto_lyrics/`。無法連外的環境可事先把檔案放進 `models/`，檔名見 [models/README.md](../models/README.md)，再設 `AUTO_AMV_MODEL_DOWNLOAD=false`。自行轉換的權重預設從本專案的 `models-1` Release 下載，也可用 `AUTO_AMV_MODEL_BASE_URL` 指向自架的鏡像，目錄結構維持 `models-1/<檔名>`。

## 正式環境

1. 複製 `.env.example` 為 `.env`
2. 設定：
   - `AUTO_AMV_ENV=production`
   - `AUTO_AMV_ACCESS_TOKEN`：至少 16 字元的隨機字串
   - `AUTO_AMV_CORS_ORIGINS=https://your.domain`
   - `AUTO_AMV_ALLOWED_HOSTS=your.domain`
   - `AUTO_AMV_COOKIE_SECURE=true`
3. 啟動：

```powershell
docker compose -f develop/docker-compose.prod.yml up --build -d
```

4. 在主機反向代理接上 TLS 與網域。範例見 `develop/host-nginx.example.conf`。

正式環境只應讓反向代理打到 `127.0.0.1:15173`。不要把 `18080` 對公網開放。

## 上線前檢查

- `.env` 未提交
- 存取權杖已更換，且不是範例文字
- `/docs` 無法從外網開啟
- 未登入時 `/api/jobs` 回 401
- 上傳非媒體檔會被拒絕

## 桌面版

桌面版是免安裝的資料夾，支援 Windows x64 與 Linux x86_64，目前仍在開發，尚未對外發佈。

- 依 [packaging/README.md](../packaging/README.md) 建置，執行 `AutoAMV.exe` 或 `./autoamv`
- 下載檔只含啟動程式。首次開啟時可選擇存放位置，接著自動從網路下載所需元件；安裝完成後可離線剪輯
- 不需要 Docker、`.env` 或反向代理。後端只在 `127.0.0.1:18090` 提供服務，被占用時改用其他連接埠
- 啟動程式先檢測電腦，再決定使用 CPU 或 GPU 版與資源上限。需要 8 GB 以上記憶體。`v5.0.0` 起 GPU 版需要 NVIDIA 驅動 580 以上，更新時驅動不符會改裝 CPU 版
- 發佈 `v5.0.0` 之前要先發佈 `models-1` Release，步驟見 [packaging/models/README.md](../packaging/models/README.md)
- 資料都在 `userdata/`，預設與啟動程式放在一起，可在「設定 > 存放位置」搬到別處
- 刪除啟動程式所在的資料夾即可移除；曾改過存放位置時，也刪除該資料夾
- 發佈檔放在 GitHub Releases。已安裝的程式讀取簽署過的版本清單，自動下載並套用更新
- 目前在本機簽署發佈；把私鑰存成 GitHub Actions secret 後，可改由推送標籤自動發佈。帶存取碼的更新閘道尚未建置

設計與發佈規劃見 [20 桌面可執行版與自動更新規劃](20-desktop-distribution.md)。

## 錯誤回報

Docker 版可在 `.env` 設定 `AUTO_AMV_ERROR_REPORT_URL`，桌面版由 `packaging/update_feed.py report` 把網址寫進簽署過的版本清單。沒有網址則不回報。接收服務不在這個公開儲存庫。使用者端說明見 [22 錯誤自動回報](22-error-reporting.md)。
