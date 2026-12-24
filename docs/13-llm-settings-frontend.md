# 13 LLM、設定與前端驗收

設定頁用來保存 LLM 連線與剪輯參數。Key 只留在後端，前端只能看到是否已設定。

## 設定

- `GET /api/settings` 回傳公開設定，不含 API Key
- `POST /api/settings` 保存 LLM 位址、模型、導演模式與剪輯參數
- `POST /api/settings/llm/test` 由後端測試連線
- `POST /api/settings/reset` 恢復 `default.yaml` 與環境變數預設
- 設定頁可指定 CPU 核心數，`0` 為自動；也可開關 GPU 運算。畫面會顯示偵測到的核心數、目前負載與這次會使用的處理緒
- 設定頁可指定影片輸出：解析度、幀率、檔案格式、影像編碼、音訊編碼、壓縮率與編碼速度。預設是 1280×720、跟隨來源幀率、H.264、AAC、MP4、壓縮率 18。工作台會顯示目前輸出設定
- 網站以側欄切換工作室、工作進度、人工審核與設定。設定頁再分成模型、運算、輸出、剪輯四個子頁，避免全部擠在同一頁

保存後的值寫入 `output/settings/runtime.json`。這個檔案不進 Git。工作台送出時以所選風格為準，分析到 BPM 後再把停留秒數收成整拍。

設定頁提供常用模型模板。選 Grok 會帶入 `https://api.x.ai/v1` 與對應模型名稱，API Key 仍由使用者自行貼上。

## 剪輯

有 Key 且導演模式為 `llm_mcp` 時，模型只能呼叫白名單工具：

`propose_edit`、`validate_edit`、`score_edit`、`adjust_edit`、`refine_edit`、`replace_clip`、`resize_clip`、`drop_spikes`、`set_transition`

工具參數不能帶主機路徑。渲染、字幕與成片檢查仍由後端在驗證後執行。模型失敗時回到規則剪輯。

## E2E

Docker 開發環境啟動後執行：

```powershell
docker compose -f develop/docker-compose.yml -f develop/docker-compose.e2e.yml run --rm e2e
```
