# 13 LLM、設定與前端驗收

設定頁用來保存 LLM 連線與剪輯參數。Key 只留在後端，前端只能看到是否已設定。

## 設定

- `GET /api/settings` 回傳公開設定，不含 API Key
- `POST /api/settings` 保存 LLM 位址、模型、導演模式與剪輯參數
- `POST /api/settings/llm/test` 由後端測試連線
- `POST /api/settings/reset` 恢復 `default.yaml` 與環境變數預設

保存後的值寫入 `output/settings/runtime.json`。這個檔案不進 Git。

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
