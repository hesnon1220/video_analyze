# 03 目標架構

## 1. 根目錄

```
video_analyze/
├── main/                 # 後端主程式（API、管線、CLI）
├── frontend/             # 前端（獨立開發伺服器）
├── develop/              # Docker、Compose、部署腳本
├── docs/                 # 正式文件
├── data/                 # 本機素材（ignore）
├── models/               # 本機模型（ignore）
├── output/               # 執行產物（ignore）
├── logs/                 # 執行日誌（ignore）
├── __backup__/           # 翻新備份，待人工刪除（ignore）
├── .env.example
├── .gitignore
└── README.md
```

## 2. 執行分層

```
瀏覽器 (frontend)
    │  HTTP / JSON
    ▼
FastAPI (main)
    │  工作佇列 / 進度
    ▼
剪輯管線
    ├─ 場景檢測
    ├─ 特徵與選鏡
    ├─ 節奏分析
    └─ FFmpeg 合成
```

前端只負責上傳、參數、進度與預覽。後端負責驗證、儲存、排程與渲染。管線不依賴網頁行程內的全域狀態。

## 3. 後端模組

```
main/
├── requirements.txt
├── configs/default.yaml
├── src/auto_amv/
│   ├── api/            # FastAPI 路由與安全中介
│   ├── core/           # 設定、路徑沙箱、日誌
│   ├── pipeline/       # 分析與合成
│   ├── jobs/           # 工作生命週期
│   └── cli.py
└── tests/
```

## 4. 管線資料流

1. 建立 `output/jobs/<job_id>/`，寫入已消毒的上傳檔。
2. 對每部影片做場景切割，產出 `scenes.json`。
3. 對音樂做節拍分析，產出 `rhythm.json`。
4. 依音樂長度與拍點產生剪輯表 `edit_decision.json`。
5. FFmpeg 依剪輯表裁切、拼接、混音，產出 `result.mp4`。

後續 LLM 只插入第 4 步：在既有拍點與場景清單上調整選鏡，不得改寫任意系統路徑。

## 5. 前端

- Vite + TypeScript
- 開發時走 Vite proxy 轉發 `/api`
- 正式環境由 Nginx 提供靜態檔，並反向代理後端

畫面包含：素材上傳、風格參數、工作進度、成片預覽與下載。

## 6. 部署

`develop/` 提供：

- 後端映像
- 前端映像
- `docker-compose.yml`
- 本機資料、模型、輸出以 volume 掛載

預設只綁本機連接埠。GPU 為可選設定，CPU 必須能完成基本流程。

## 7. 程式風格

- Python 3.11（容器）/ 3.9+（本機過渡）
- 型別註記、明確例外、禁止 `eval`
- 路徑一律經沙箱函式解析
- 設定來自 YAML + 環境變數
- 前端與後端各自有依賴清單，不共用模糊的根目錄 requirements
