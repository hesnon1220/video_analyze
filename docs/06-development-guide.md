# 06 開發指南

## 本機後端

```powershell
cd main
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:AUTO_AMV_ROOT = (Resolve-Path ..).Path
uvicorn auto_amv.api.app:app --app-dir src --reload --host 127.0.0.1 --port 18080
```

CLI：

```powershell
python -m auto_amv.cli --videos ..\data\video\example.mp4 --audio ..\data\audio\example.mp3 --lyrics ..\docs\samples\sample_lyrics.json --style lyrical --output ..\output\cli_result.mp4
```

需先讓 `PYTHONPATH` 指向 `main/src`，或在 `main` 以套件方式安裝。

## 本機前端

```powershell
cd frontend
npm install
npm run dev
```

開發伺服器預設 `http://127.0.0.1:15173`，並把 `/api` 轉到後端。

## Docker

```powershell
copy .env.example .env
docker compose -f develop/docker-compose.yml up --build
```

- 前端：`http://127.0.0.1:15173`
- 後端：`http://127.0.0.1:18080`
- API 文件：`http://127.0.0.1:18080/docs`

## 測試

```powershell
cd main
pytest -q
```

## 素材

把測試影片放到 `data/video/`，音樂放到 `data/audio/`。這些目錄不進 Git。
