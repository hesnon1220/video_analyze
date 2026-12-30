# 03 目標架構

## 1. 根目錄

```
video_analyze/
├── main/                 # 後端主程式（API、管線、CLI）
├── frontend/             # 前端（獨立開發伺服器）
├── develop/              # Docker、Compose、部署腳本
├── packaging/            # 桌面版啟動程式、視窗外殼、建置腳本與授權紀錄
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
├── requirements*.txt
├── install_requirements.py
├── configs/default.yaml
├── src/auto_amv/
│   ├── api/            # FastAPI 路由與安全中介
│   ├── core/           # 設定、路徑沙箱、日誌、錯誤回報、跨平台工具、資源限制
│   ├── pipeline/       # 分析、推論與合成
│   ├── jobs/           # 專案與工作生命週期
│   ├── desktop/        # 桌面模式進入點、前端服務、自檢與存放位置
│   └── cli.py
└── tests/
```

## 4. 管線資料流

1. 建立 `output/jobs/<job_id>/`，寫入已消毒的上傳檔。工作狀態、素材與分析檔留在這個資料夾。
2. 先去掉片頭片尾與標題段落，再對故事本篇做場景切割與鏡頭描述，產出 `scenes.json` 與 `oped.json`。
3. 對音樂做節拍與段落分析，產出 `rhythm.json`。可選先分離人聲，失敗時改用語音頻帶。分析後依 BPM 把停留與穿插收成整拍，並補齊偵測不到的頭尾拍點。
4. 依音樂長度、拍點、段落與歌詞產生剪輯表 `edit_decision.json`。每個鏡頭只使用一次。角色向風格會提高角色畫面權重。
5. FFmpeg 依剪輯表裁切、拼接、混音。成片與字幕寫到 `output/exports/<job_id>/film.mp4` 與 `lyrics.ass`。TXT 歌詞會依人聲區段與主歌／副歌段落保守對齊。

後續先強化第 2、3 步的鏡頭、拍點、段落與歌詞時間軸，再讓 LLM 插入第 4 步。模型只讀結構化 JSON，不得改寫任意系統路徑。細節見 [08 下一代剪輯管線](08-next-gen-pipeline.md)。

## 5. 前端

- Vite + TypeScript
- 開發時走 Vite proxy 轉發 `/api`
- 正式環境由 Nginx 提供靜態檔，並反向代理後端
- 桌面版由 FastAPI 直接提供建置好的靜態檔

畫面以側欄分成工作室、工作進度、人工審核與設定。工作室負責素材上傳與風格參數；工作進度負責成片預覽與下載。設定頁再分成模型、運算、輸出、剪輯，桌面版另有存放位置與更新，啟用錯誤回報時另有錯誤回報。人工審核的下一階段見 [16 人工審核與類剪輯頁](16-manual-review-editor.md)。

後續改以專案為單位管理素材、工作、編輯與成片，見 [18 專案管理、素材調整與剪輯介面](18-project-editor-ux.md)。

## 6. 部署

`develop/` 提供：

- 後端映像
- 前端映像
- `docker-compose.yml`
- 本機資料、模型、輸出以 volume 掛載

預設只綁本機連接埠。GPU 為可選設定，CPU 必須能完成基本流程。

桌面版不使用 Docker，與伺服器版共用後端和前端：

```
AutoAMV.exe / autoamv（Go 啟動程式）
    ├─ 硬體檢測、元件下載、搬移存放位置、自動更新與回復
    └─ 隨附 Python → desktop/launcher.py
           ├─ 元件自檢、計算資源上限
           ├─ FastAPI（127.0.0.1）提供 API 與前端
           └─ Electron 視窗
```

唯讀的程式與工具放在 `components/`，可寫資料放在 `userdata/`，模型放在 `models/`。這三個目錄可一起放到使用者指定的位置。人物偵測與人聲分離以 ONNX Runtime 執行。細節見 [20 桌面可執行版與自動更新規劃](20-desktop-distribution.md)。

## 7. 程式風格

- Python 3.11（容器）/ 3.9+（本機過渡）
- 型別註記、明確例外、禁止 `eval`
- 路徑一律經沙箱函式解析
- 設定來自 YAML + 環境變數；桌面模式只接受啟動流程傳入的設定
- 外部程式與檔案操作經 `core/portable.py`，規則見 [06 開發指南](06-development-guide.md)
- 前端與後端各自有依賴清單，不共用模糊的根目錄 requirements
