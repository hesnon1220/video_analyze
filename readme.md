# 自動剪歌姬

自動剪歌姬會讀入音樂與影片素材，分析節拍與場景後產出對拍剪輯影片。

## 目前能力

- 多部影片 + 一首音樂的自動剪輯
- 場景切割、畫面評分、節奏分析、依拍點選鏡
- 快切 / 抒情 / 角色向等剪輯風格
- JSON、LRC、TXT 歌詞燒錄
- 網頁上傳、進度查看、成片下載、失敗重試
- 本機 CLI 與 Docker Compose 啟動

後續會加入更精準的歌詞對軸、LLM 決策與 MCP 工具。規劃見 [docs/](docs/README.md)。

## 快速開始

### Docker

```powershell
copy .env.example .env
docker compose -f develop/docker-compose.yml up --build
```

開啟 `http://127.0.0.1:15173`。

### 本機開發

後端：

```powershell
cd main
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:PYTHONPATH = "src"
$env:AUTO_AMV_ROOT = (Resolve-Path ..).Path
uvicorn auto_amv.api.app:app --reload --host 127.0.0.1 --port 18080
```

若要沿用專案根目錄既有的 `.venv`，把上面的啟動指令改成該環境的 Python 即可。

前端：

```powershell
cd frontend
npm install
npm run dev
```

系統需已安裝 FFmpeg，並可在終端機執行 `ffmpeg` 與 `ffprobe`。

## 目錄

| 路徑 | 說明 |
|------|------|
| `main/` | 後端 API、剪輯管線、CLI、測試 |
| `frontend/` | 網頁介面 |
| `develop/` | Docker 與部署設定 |
| `docs/` | 正式文件 |
| `data/` | 本機素材 |
| `models/` | 本機模型 |
| `output/` | 工作產物 |

## 素材

請只使用你有權使用的音樂與影片。素材放在 `data/video/` 與 `data/audio/`，不會納入 Git。
