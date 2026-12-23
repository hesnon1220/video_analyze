# 07 部署與網域

開發與正式環境都走 Docker，避免把 Python、Node、FFmpeg 直接裝進日常系統。

## 開發

```powershell
copy .env.example .env
docker compose -f develop/docker-compose.yml up --build
```

- 只開啟 `http://127.0.0.1:15173`
- 後端留在 Compose 內網，不對宿主機公開
- 程式碼以 volume 掛入容器，本機不必另開 venv 或 npm 服務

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
