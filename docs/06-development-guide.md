# 06 開發指南

建議以 Docker 開發，讓主機保持乾淨。

## Docker 開發

```powershell
copy .env.example .env
docker compose -f develop/docker-compose.yml up --build
```

- 前端：`http://127.0.0.1:15173`。先建立或開啟專案，再依序進行工作室、素材調整、人工審核、字幕與輸出
- 後端只在 Compose 內網提供服務
- 修改 `main/` 與 `frontend/` 會在容器內重載

停止：

```powershell
docker compose -f develop/docker-compose.yml down
```

## 測試

後端測試建議在獨立的暫時容器中執行，不掛載 `output/`，避免影響執行中的服務與既有專案：

```powershell
docker run --rm --cpus 4 -v "${PWD}/main:/w/main" -w /w/main -e AUTO_AMV_RECOVER_JOBS=false `
  --entrypoint python develop-backend -m pytest -p no:cacheprovider
```

`main/tests/conftest.py` 會把資料導到暫存目錄，並關閉工作恢復與模型下載。在執行中的後端容器內不要另外匯入 `auto_amv.api.app`，否則會觸發工作恢復。

也可以在容器外的虛擬環境執行：

```powershell
cd main
python install_requirements.py   # GPU 版加上 --gpu
pytest -q
```

`install_requirements.py` 會以 `--no-deps` 安裝 faster-whisper，避免裝進用不到的 PyAV。直接對 `requirements-subtitles.txt` 執行 `pip install -r` 會把 PyAV 與 CPU 版 onnxruntime 一起裝進來。

使用真實模型的測試預設略過。把 `AUTO_AMV_TEST_MODELS` 指向放有 `yolox_nano.onnx`、`UVR-MDX-NET-Voc_FT.onnx`、`auto_lyrics/faster-whisper-base/` 與 `model_catalog.json` 所列檔案的目錄即可執行。裝有 PyTorch 時測試 PyTorch 後端，否則測試 ONNX 後端。其餘測試以假模型執行。

## 可選模型

開發與正式映像會安裝 PyTorch 2.16 與 ONNX Runtime GPU 版 1.32，兩者共用 CUDA 13，需要 NVIDIA 驅動 580 以上，並把 `models/` 掛進容器。人物偵測使用 YOLOX-Nano，人聲分離使用 UVR-MDX-NET Voc FT，兩者都在第一次使用時下載到 `models/cache/auto_lyrics/` 並驗證 SHA-256。設定 `AUTO_AMV_MODEL_DOWNLOAD=false` 可關閉下載。開關沿用 `AUTO_AMV_ENABLE_YOLO` 與 `AUTO_AMV_ENABLE_DEMUCS`。只要 CPU 版時，以 `--build-arg AUTO_AMV_RUNTIME=cpu` 建置映像。模型來源與授權見 `packaging/licenses/README.md`。

以下資源規則適用於 Docker 版。Compose 會把本機 NVIDIA GPU 交給後端。設定頁可關閉 GPU 運算，並指定 CPU 核心數；`0` 表示自動分配，最多 4 條處理緒。手動指定時依填入的核心數。開跑前會確認輸出磁碟至少剩餘 40 GB。成片寫出後會清掉渲染中間檔，只留重出字幕需要的畫面與字幕檔。細節見 [15 運行瓶頸與設備負載](15-runtime-load-plan.md)。GPU 記憶體不足或關閉 GPU 時改回 CPU。SongFormer 只保留介面，歌曲段落仍由能量判斷。後端重載後會接回尚未完成的排隊或處理中工作，並沿用已寫出的分析結果。

LLM 導演讀設定頁保存的 Key，或 `AUTO_AMV_LLM_API_KEY`、`OPENAI_API_KEY`。沒有 Key 時自動使用規則剪輯表。前端 E2E 見 [13 LLM、設定與前端驗收](13-llm-settings-frontend.md)。

Ultralytics、Demucs、pykakasi、PyAV 與 mutagen 已替換或移除。從舊版更新後需以 `--build` 重建後端映像。替換步驟、測試標準與結果見 [20 桌面可執行版與自動更新規劃](20-desktop-distribution.md) 第 11.1 節。

### 分析模型

`v5.0.0` 起，文字檢查、拍點、場景偵測與鏡頭描述改用模型。設計與量測見 [23 分析加速與 PyTorch 模型化規劃](23-gpu-analysis-plan.md)。

- `configs/default.yaml` 的 `features.text_detect`、`beat_this`、`transnet`、`semantic` 可設 `auto`、`on`、`off`，使用者在「設定 > 分析模型」調整。`auto` 的規則在 `core/model_features.py`。`/api/health` 的 `capabilities` 中這四項表示下一次分析是否會使用該模型。
- 缺少權重或推論失敗時改回原本的規則式方法。原因經 `inference.note()` 寫入 `work/analysis_notes.json` 並顯示在介面上。
- 各階段耗時記在 `work/runtime_profile.json`，共用解碼記為 `decode`。
- 桌面版載入模型前以 `core/machine.py` 的 `can_load_model()` 檢查可用記憶體，不足時改走降級路徑。新增模型時把實測用量加進 `ANALYSIS_MODELS`。
- 第一部影片的切鏡解碼會在音訊分析期間提前開始。`scenes` 階段只記等待的時間，這段成本有一部分反映在 `demucs` 與 `rhythm`。

| 位置 | 內容 |
|------|------|
| `pipeline/inference.py` | 模型清單、下載與驗證、ONNX 後端、降級提示 |
| `pipeline/torch_runtime.py` | PyTorch 後端。只有 GPU 版有 PyTorch，其他模組不要在頂層匯入 `torch` |
| `pipeline/models/` | TransNetV2、Beat This!、SigLIP 2 的網路結構 |
| `pipeline/frame_reader.py` | 以 FFmpeg 順序解碼，時間取自實際時間戳 |
| `pipeline/video_analysis.py` | 一部影片的完整分析流程 |
| `pipeline/text_detect.py`、`shot_model.py`、`beats.py` | 文字、切鏡與拍點的前後處理 |
| `pipeline/semantic.py`、`embeddings.py` | 語意標籤、向量存取與選鏡分數 |
| `packaging/models/` | 權重轉換與標籤表 |

修改 `packaging/models/tags.py` 後執行 `build_tags.py` 更新 `semantic_tags.npz`。更換 SigLIP 權重時要改 `semantic.MODEL_ID`，舊向量才不會混用。選鏡權重在 `editing` 下以 `semantic_` 開頭的欄位。

## 桌面版

桌面版與 Docker 版共用 `main/` 和 `frontend/`。設計與測試結果見 [20 桌面可執行版與自動更新規劃](20-desktop-distribution.md)，後續工作見 [21 接下來的開發](21-next-development.md)。

### 建置與除錯

完整指令見 [packaging/README.md](../packaging/README.md)。建置產物、下載快取與測試素材都放在 `temp/`，這個目錄不進 Git。

1. 建置前端：在 `frontend/` 執行 `npm run build`。
2. 建置啟動程式：`packaging/build_launcher.sh` 需要 Go 1.24 以上，可在 Go 容器中執行。腳本會先跑 `go vet` 與 `go test`。
3. 線上版：在目標平台執行 `packaging/build_release.py`，產生精簡下載檔與發佈清單，再用 `install_check.py` 實際安裝。發佈到 GitHub Releases 時以 `AUTOAMV_RELEASE` 與 `--tag` 指定版本，用 `finalize_release.py` 簽署，再用 `release_check.py` 驗收，發佈後用 `update_feed.py` 加進版本清單；本機測試加 `--dev`，更新流程用 `update_check.py` 驗證。
4. 離線完整包：在目標平台執行 `packaging/build_prototype.py`。Windows 上的 Linux 包在容器內組，輸出放到 Docker volume，以保留符號連結與執行權限。
5. 只改後端或前端時，重跑同一個組包指令即可，runtime 與 tools 會沿用。改了相依套件要先刪掉該包的 `components/runtime/`。

啟動時加 `--check` 只輸出硬體檢測結果；加 `--headless` 不開視窗，可用瀏覽器開啟印出的一次性網址；加 `--storage` 指定存放位置。啟動訊息在 `userdata/logs/launcher.log`，檢測結果在 `state/hardware.json`，目前使用的元件記在 `state/current.json`，存放位置記在 `state/locations.json`。

### 程式位置

| 位置 | 內容 |
|------|------|
| `packaging/launcher/` | Go 啟動程式：`hw.go` 與 `sys_*.go` 檢測硬體，`assess.go` 分級，`install.go` 下載與驗證，`assemble.go` 從上游檔案組出元件，`vcredist.go` 解開 Visual C++ 執行階段，`flags_dev.go` 放只在開發版存在的參數，`cmd/signrelease` 簽署清單，`storage.go` 選擇與搬移存放位置，`supervise.go` 監看後端，`report.go` 回報錯誤，`feed.go` 讀取版本清單，`update.go` 下載、套用與回復更新，`backup.go` 備份資料，`selfupdate.go` 替換啟動程式 |
| `packaging/shell/` | Electron 視窗外殼 |
| `packaging/*.py` | 產生發佈清單、組包、切分元件與各項檢查。`finalize_release.py` 簽署並整理發佈檔，`release_check.py` 驗收發佈檔，`update_feed.py` 維護版本清單，`update_check.py` 驗證更新流程 |
| `packaging/locks/` | 各平台 CPU 與 CUDA 版固定使用的 wheel |
| `packaging/release-notes/` | 每版在更新畫面顯示的說明，檔名為 `<標籤>.txt` |
| `.github/workflows/release.yml` | 推送標籤後自動建置與發佈，預設關閉 |
| `packaging/release-keys.txt` | 發佈版信任的公鑰。私鑰一律放在儲存庫以外 |
| `packaging/licenses/` | 模型與字型的來源、授權紀錄 |
| `desktop/launcher.py` | 後端進入點：隔離環境、綁定連接埠、開啟視窗 |
| `desktop/web.py` | 前端靜態檔、本機存取檢查、`/api/desktop/environment`、`/api/desktop/storage` 與 `/api/desktop/updates` |
| `desktop/updates.py` | 更新狀態與操作、新版自我檢查、資料格式版本 `DATA_SCHEMA`；對應介面在 `frontend/src/UpdateSettings.tsx` |
| `desktop/storage.py` | 查詢存放位置並請啟動程式搬移；對應介面在 `frontend/src/StorageSettings.tsx` |
| `desktop/preflight.py` | 啟動前的元件自檢 |
| `desktop/relocate.py` | 資料夾搬移後改寫已存的路徑 |
| `core/machine.py` | 依電腦環境計算資源上限並監看 |
| `core/portable.py` | 子程序、隨附工具與跨平台檔案操作 |
| `pipeline/inference.py`、`torch_runtime.py` | ONNX Runtime、PyTorch、CUDA 與模型下載 |

### 開發規則

同一份程式要能在 Docker、Windows 與 Linux 上執行：

- 呼叫 FFmpeg 等外部程式一律用 `run_process()` 或 `open_process()`，指令開頭寫 `ffmpeg`、`ffprobe`。這樣才會改用隨附工具、限制執行緒並隱藏主控台視窗。
- 讀寫文字檔指定 `encoding="utf-8"`；取代檔案用 `replace_file()`。
- 資料路徑取自 `settings.output_dir`、`settings.logs_dir`、`settings.models_dir`，不要從 `settings.root` 組出可寫路徑，也不要寫死 `/app` 或 `/usr`。
- 燒錄字幕用 `pipeline/fonts.py` 的 `ass_filter()`，其他字型經 `bundled_font()` 取得。
- 圖片用 `cv2.imencode()`、`cv2.imdecode()` 搭配檔案讀寫，因為 `cv2.imread()` 與 `cv2.imwrite()` 在 Windows 無法處理中文路徑。
- 需要長期保存的絕對路徑放在 `output/` 子目錄的 JSON 檔中，搬移後才會被改寫。
- 長時間運算定期呼叫 `check_cancelled()`。新增耗資源的背景工作時，比照 `jobs/worker.py` 使用 `guard.check_start()`、`guard.working()` 與 `guard_scope()`。
- 新增平行運算或大型模型時，在 `core/machine.py` 加入上限。`active_guard()` 在 Docker 版為 `None`，此時維持原有行為。
- 桌面版不讀環境變數與 `.env`。新增的 `Settings` 欄位若在桌面版需要不同的值，寫在 `desktop/launcher.py` 的 `build_settings()`。
- 新增模型時以 `ModelSpec` 或 `pipeline/model_catalog.json` 記錄來源與 SHA-256，並更新 `packaging/licenses/README.md`。要在安裝時一併下載的模型，也加進 `packaging/build_release.py` 的模型清單。
- 模型推論經 `inference.open_model()` 取得，用完呼叫 `close()`。CPU 版沒有 PyTorch，新模型要同時提供 ONNX 檔。
- 相依套件必須提供 wheel。更換 FFmpeg、字型等外部元件時，使用固定版本的網址並更新 SHA-256。
- 修改 `requirements*.txt` 後，在兩個平台執行 `build_release.py --relock` 並提交 `packaging/locks/`。更換 runtime 會讓使用者重新下載數百 MB 到數 GB。
- 舊版讀不懂新的資料格式時，把 `desktop/updates.py` 的 `DATA_SCHEMA` 加一，並放在大版本。更新前只備份 `output/` 底下的 JSON 檔。
- 修改啟動程式後提高 `main.go` 的 `version`，已安裝的程式才會替換它。啟動程式必須能執行舊版傳入的參數；後端用到新參數時，同時提高 `build_release.py` 的 `MIN_LAUNCHER`。
- `components/`、`models/`、`userdata/` 不一定在啟動程式旁邊，一律經 `Layout` 取得。
- 只有桌面版才有的介面，以 `isDesktop()` 判斷是否顯示。
- 加入相依套件前確認授權，不引入在同一程序內載入的 GPL、AGPL 元件。
- 加入模型前分別確認程式碼、權重與內部骨幹模型的授權，不採用非商業、僅限研究或未標示授權的項目。原則見 [23 分析加速與 PyTorch 模型化規劃](23-gpu-analysis-plan.md) 第 7 節。
- 前端只連同源 API，不載入外部腳本、字型或圖片，否則會被桌面版的內容安全政策擋下。
- Go 啟動程式只用標準函式庫，並以 `CGO_ENABLED=0` 建置。
- 只供開發使用的啟動參數放在 `flags_dev.go`；視窗外殼中的開發用程式碼以 `// <dev-only>` 與 `// </dev-only>` 包住，發佈時會移除。
- 桌面版的版本號來自 Git 標籤，不需要修改原始碼中的版本。

## 錯誤回報

`auto_amv` 底下的 `logger.error` 與 `logger.exception` 會在啟用回報時自動送出。日誌訊息使用固定的格式字串，不要用 f-string；已降級處理但仍需追查的失敗，在 `except` 內加上 `extra={"report": True}`。例外訊息不要直接放入使用者輸入的文字。使用者端行為見 [22 錯誤自動回報](22-error-reporting.md)。接收服務與瀏覽頁放在另一個不公開的儲存庫，不要提交進這個公開庫。

## 正式部署

見 [07 部署與網域](07-deployment.md)。

## 素材

把測試影片放到 `data/video/`，音樂放到 `data/audio/`。這些目錄不進 Git。

成片在 `output/exports/<job_id>/film.mp4`（若輸出格式改成 MKV 或 WebM，副檔名會跟著變），字幕在同資料夾的 `lyrics.ass`。分析 JSON 與階段量測留在 `output/jobs/<job_id>/work/`。成片完成後會刪除渲染過程的 clip 與疊化中間檔。設定頁的影片輸出預設是 1280×720、來源幀率、H.264、AAC、MP4。
