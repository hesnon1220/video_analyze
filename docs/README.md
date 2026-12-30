# 自動剪歌姬文件索引

本目錄是翻新後專案的正式文件。請依下列順序閱讀。

| 文件 | 用途 |
|------|------|
| [01 現況分析](01-current-state-analysis.md) | 翻新前專案盤點、問題與可保留資產 |
| [02 翻新路線圖](02-renovation-roadmap.md) | 分階段目標、驗收條件與後續 LLM / MCP 規劃 |
| [03 目標架構](03-target-architecture.md) | 資料夾、前後端、管線與部署設計 |
| [04 安全性](04-security.md) | 上傳、路徑、密鑰、容器與執行權限規範 |
| [05 備份清單](05-backup-inventory.md) | 翻新備份的處理結果 |
| [06 開發指南](06-development-guide.md) | Docker、測試與桌面版開發流程 |
| [07 部署與網域](07-deployment.md) | 正式環境、TLS 與上線檢查 |
| [08 下一代剪輯管線](08-next-gen-pipeline.md) | 新分析層、對詞選鏡、LLM / MCP 的開發順序 |
| [09 作品習慣對照](09-sample-style-gap.md) | 參考成片、剪輯底線、鏡頭向量，以及柯南重剪驗收 |
| [10 剪輯文本說明](10-edit-habit-spec.md) | 已確認的剪輯規則：跟拍點決定 3 到 5 秒停留與高速穿插、來源幀率、片尾簽名 |
| [11 成片色彩與音譜檢查](11-timeline-qa.md) | 剪完後的色彩曲線、音譜圖、閃畫面奇點與拍點對照 |
| [12 粗剪後的適配與收斂](12-refine-loop.md) | 粗剪後依色彩、音譜、節奏與畫面向量反覆計分調整，再上字幕與片尾 |
| [13 LLM、設定與前端驗收](13-llm-settings-frontend.md) | 設定頁、LLM 連線測試、MCP 工具剪輯與 E2E |
| [14 下一個版本](14-next-version.md) | 成片後人工調整頁 |
| [15 運行瓶頸與設備負載](15-runtime-load-plan.md) | Beelzebub 工作的階段耗時、本機配置與 GCP 條件 |
| [16 人工審核與類剪輯頁](16-manual-review-editor.md) | 審核頁、時間軸、標記與重渲染 |
| [17 審核頁下一階段](17-review-editor-next.md) | 可收起側欄、狀態列表、來源裁切、手動拍點、轉場與變速 |
| [18 專案管理、素材調整與剪輯介面](18-project-editor-ux.md) | 專案管理、專案內流程、畫面切點、素材調整頁與剪輯軟體式時間軸 |
| [19 字幕設定、自動歌詞與編輯流程](19-subtitles-and-workflow.md) | 已實作：字幕頁、自動搜尋與辨識歌詞、標音、流程引導、連續播放與 MKV 字幕軌 |
| [20 桌面可執行版與自動更新規劃](20-desktop-distribution.md) | 進行中：可攜式桌面版、硬體檢測、簽章發佈、Git 觸發的自動更新與環境隔離 |
| [21 接下來的開發](21-next-development.md) | 目前進度、待決定事項與後續開發順序 |
| [22 錯誤自動回報](22-error-reporting.md) | 使用者端會回報哪些錯誤、送出哪些內容，以及如何關閉 |
| [23 分析加速與 PyTorch 模型化規劃](23-gpu-analysis-plan.md) | `v5.0.0-alpha.1` 發佈：縮短畫面分析時間、改用模型推論（GPU 版 PyTorch、CPU 版 ONNX Runtime）、GPU 運算工具比較、模型授權與實測結果 |
