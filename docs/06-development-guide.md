# 06 開發指南

建議以 Docker 開發，讓主機保持乾淨。

## Docker 開發

```powershell
copy .env.example .env
docker compose -f develop/docker-compose.yml up --build
```

- 前端：`http://127.0.0.1:15173`。側欄可切換工作室、工作進度、人工審核與設定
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

開發與正式映像會安裝 YOLO 與 Demucs，並把 `models/` 掛進容器。`models/yolov8n.pt` 供角色選鏡使用，Demucs 權重下載到 `models/cache/`。Compose 會把本機 NVIDIA GPU 交給後端。設定頁可關閉 GPU 運算，並指定 CPU 核心數；`0` 表示自動分配，最多 4 條處理緒。手動指定時依填入的核心數。開跑前會確認輸出磁碟至少剩餘 40 GB。成片寫出後會清掉渲染中間檔，只留重出字幕需要的畫面與字幕檔。細節見 [15 運行瓶頸與設備負載](15-runtime-load-plan.md)。GPU 記憶體不足或關閉 GPU 時改回 CPU。Beat This!、TransNetV2 與 SongFormer 仍是可選能力，缺少時分別降級到 librosa 拍點、直方圖切鏡與能量段落。後端重載後會接回尚未完成的排隊或處理中工作，並沿用已寫出的分析結果。

LLM 導演讀設定頁保存的 Key，或 `AUTO_AMV_LLM_API_KEY`、`OPENAI_API_KEY`。沒有 Key 時自動使用規則剪輯表。前端 E2E 見 [13 LLM、設定與前端驗收](13-llm-settings-frontend.md)。

## 正式部署

見 [07 部署與網域](07-deployment.md)。

## 素材

把測試影片放到 `data/video/`，音樂放到 `data/audio/`。這些目錄不進 Git。

成片在 `output/exports/<job_id>/film.mp4`（若輸出格式改成 MKV 或 WebM，副檔名會跟著變），字幕在同資料夾的 `lyrics.ass`。分析 JSON 與階段量測留在 `output/jobs/<job_id>/work/`。成片完成後會刪除渲染過程的 clip 與疊化中間檔。設定頁的影片輸出預設是 1280×720、來源幀率、H.264、AAC、MP4。
