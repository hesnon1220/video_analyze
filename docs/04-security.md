# 04 安全性

自動剪歌姬會接收使用者上傳的影音，並呼叫 FFmpeg 等外部程式。本機開發預設只綁 `127.0.0.1`。未來以網域對外時，必須改用 production 設定。

## 1. 上傳

- 只接受白名單副檔名：影片 `mp4/mov/mkv/webm/avi`，音樂 `mp3/wav/flac/m4a/ogg`，歌詞 `json/lrc/txt`
- 檢查檔頭特徵，並用 FFprobe 確認影音串流與時長
- 限制單檔大小、單次影片數量與佇列長度。預設單檔 2048 MB，一份工作最多 48 部影片
- 素材較多時依檔案大小與影片長度拆成小批上傳與分析，單批預設最多 4 部、800 MB、3000 秒
- 儲存時改用系統產生的安全檔名，不沿用原始檔名當路徑
- 拒絕空白檔、過短檔與副檔名偽裝內容

## 2. 路徑

- 所有工作檔只能落在該 job 目錄內
- 解析路徑後必須確認仍位於允許根目錄
- 下載接口只接受 job id，不接受任意檔案路徑
- 禁止 `..`、絕對路徑與符號連結逃逸

## 3. 外部程式

- FFmpeg / FFprobe 使用參數陣列呼叫，不經 shell
- 不把使用者字串拼進命令列
- 設定逾時，避免惡意媒體拖死工作行程

## 4. 密鑰與設定

- 存取權杖與 LLM Key 只放環境變數、本機 `.env`，或後端可寫入的 `output/settings/runtime.json`
- `.env` 與執行期設定不進 Git
- 前端不得取得後端密鑰；設定頁只顯示 Key 是否已設定，登入後只保存 HttpOnly Cookie
- CPU 核心數與 GPU 開關只存在後端設定，前端輪詢中斷後會重連；後端重啟會接回未完成工作
- 範例設定放 `.env.example`
- LLM 位址只接受 HTTPS；開發環境可連本機位址，正式環境拒絕內網與本機位址

## 5. API

- CORS 只允許已知前端來源，production 禁止 `*`
- 預設監聽本機；對外只暴露前端反向代理
- `AUTO_AMV_ACCESS_TOKEN` 存在時，除健康檢查、登入與 session 外都要驗證
- production 強制要求至少 16 字元的存取權杖
- Host 必須落在 `AUTO_AMV_ALLOWED_HOSTS`
- 登入與 API 都有頻率限制
- 預設關閉 `/docs` 與 OpenAPI
- 錯誤訊息不回傳內部絕對路徑與堆疊
- 補上 `nosniff`、`DENY` frame、Referrer-Policy 等安全標頭

## 6. 容器

- 後端以非 root 使用者執行
- production 後端唯讀根檔案系統，寫入僅限 output / logs / tmp
- 不把 Docker socket 掛進容器
- 後端不對外公布連接埠，只讓前端反向代理
- 映像不包含測試素材與舊備份
- 拿掉不必要的 Linux capabilities，並禁止提權

## 7. 網域與 TLS

- 憑證與 HTTPS 由主機反向代理處理，範例見 `develop/host-nginx.example.conf`
- production 開啟 Secure Cookie 與 HSTS
- 網域必須同時寫入 CORS 與 Allowed Hosts

## 8. 後續 LLM / MCP

- 模型只能看到結構化分析 JSON
- 工具呼叫必須對應固定 schema
- 禁止模型指定主機任意路徑或執行任意命令
- 所有決策在渲染前再次驗證時間範圍與素材 ID

## 9. 桌面版

- 只監聽 `127.0.0.1`，`Host` 必須完全符合位址與連接埠，不信任 `X-Forwarded-For`
- 每次啟動產生隨機權杖，交給視窗設為 HttpOnly、`SameSite=Strict` 的 Cookie。`--headless` 的進入網址只能使用一次
- 拒絕跨來源的 API 請求；頁面加上內容安全政策，並限制請求大小
- 忽略主機的環境變數與 `.env`，只使用隨附的工具與函式庫
- 視窗啟用 Chromium 沙箱與 context isolation，只能載入本機介面，外部連結交給系統瀏覽器
- LLM 金鑰由使用者自行填寫，存在 `userdata/output/settings/runtime.json`，允許連到本機 LLM 服務。Windows 的 DPAPI 加密尚未實作
- 元件下載只接受 HTTPS（本機測試除外），先驗證清單的 Ed25519 簽章，再比對 SHA-256；沒有內建公鑰時只接受本機來源。解壓時拒絕跳出目標目錄的路徑
- 從上游下載的每個檔案，其網址、大小與 SHA-256 都記在簽章清單中
- 簽章私鑰不進 Git，正式發佈時存在 GitHub Actions secret
- 變更存放位置的 API 只在桌面版提供，並受同樣的存取檢查。路徑由啟動程式驗證，搬移只處理本程式的目錄
- 完整的硬體檢測結果只存在本機；只有錯誤回報會附上其中的作業系統、顯示卡、記憶體等摘要
- 依電腦環境限制資源用量，記憶體或磁碟即將耗盡時停止工作

## 10. 錯誤回報

- 沒有設定接收網址時不收集。送出前移除金鑰、網址、路徑、檔名與引號內文字，使用者可在設定頁關閉
- 只經 HTTPS 傳送且不跟隨轉址；桌面版的網址在建置時固定
- 接收服務與瀏覽頁不放在這個公開儲存庫。細節見 [22 錯誤自動回報](22-error-reporting.md)
