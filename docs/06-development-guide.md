# 06 開發指南

建議以 Docker 開發，讓主機保持乾淨。

## Docker 開發

```powershell
copy .env.example .env
docker compose -f develop/docker-compose.yml up --build
```

- 前端：`http://127.0.0.1:15173`
- 後端只在 Compose 內網提供服務
- 修改 `main/` 與 `frontend/` 會在容器內重載

停止：

```powershell
docker compose -f develop/docker-compose.yml down
```

## 測試

測試可在容器外對本機虛擬環境執行，或之後再收進 CI 映像：

```powershell
cd main
pytest -q
```

## 可選模型

YOLO / Demucs / Beat This! 仍是可選能力。把權重放到 `models/`，需要時再安裝 `main/requirements-optional.txt`。TransNetV2 與 SongFormer 之後以本機權重接入。缺少時管線會自動降級到直方圖切鏡、librosa 拍點與能量段落。

LLM 導演只讀 `AUTO_AMV_LLM_API_KEY` 或 `OPENAI_API_KEY`。沒有 Key 時自動使用規則剪輯表。

## 正式部署

見 [07 部署與網域](07-deployment.md)。

## 素材

把測試影片放到 `data/video/`，音樂放到 `data/audio/`。這些目錄不進 Git。
