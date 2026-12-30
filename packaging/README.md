# 桌面版建置

## 啟動程式

原生啟動程式以 Go 建置，一次產生兩個平台的執行檔：

```text
docker run --rm -v "$PWD:/src" -w /src golang:1.27 sh packaging/build_launcher.sh /src/temp/launcher
```

同一個指令也會產生簽章工具 `signrelease`。

開發版用 `AUTOAMV_SOURCE` 指定來源、`AUTOAMV_PUBLIC_KEYS` 指定公鑰。沒有公鑰時只接受 `127.0.0.1` 上的測試來源。

發佈版的錯誤回報網址由下方的版本清單提供。`AUTOAMV_REPORT_URL` 可另外把網址寫進啟動程式，設為 `off` 停用。開發版預設為 `$AUTOAMV_SOURCE/errors`，發佈版與 GitHub 來源預設沒有內建網址。使用者端說明見 [22 錯誤自動回報](../docs/22-error-reporting.md)。

## 簽章金鑰

```text
signrelease keygen                         產生 ~/.autoamv-signing/release.key，印出公鑰
signrelease keygen -key <其他位置>/backup.key   產生備援金鑰
signrelease pubkey                         再次印出公鑰
signrelease seal <輸入> <輸出>              把內容與簽章包成一個檔案
signrelease open -pub <公鑰> <檔案>         驗證並印出內容
```

公鑰一行一把寫進 `packaging/release-keys.txt`。私鑰只能放在 Git 儲存庫以外，工具不會覆寫既有金鑰。請把兩把私鑰離線備份，備援金鑰備份後從這台電腦移除。遺失全部私鑰後，已發出的啟動程式就無法接受新簽的清單。

## 線上版

在目標平台上執行 `build_release.py`，產生只含啟動程式的下載檔與發佈清單：

```text
python packaging/build_release.py --out temp/release --cache temp/cache \
  --frontend frontend/dist --launcher temp/launcher/AutoAMV.exe --tag v4.0.0 [--runtime cpu cuda]
```

- `--tag` 決定版本號與頻道，寫進打包後的程式、清單與說明檔，原始碼不變。
- `download/AutoAMV-<平台>.zip` 或 `.tar.gz`：交給使用者，內含啟動程式、`README.txt` 與 `LICENSE.txt`。
- `server/`：發佈來源提供的檔案，全部放在同一層，檔名以平台開頭。兩個平台輸出到同一個 `--out` 時，清單會合併。
- Python、套件、Visual C++ 執行階段、FFmpeg、Electron、字型與模型由啟動程式向原始發佈處下載。清單記錄每個檔案的網址、大小與 SHA-256。
- Visual C++ 執行階段取自 Microsoft 官方的 `VC_redist.x64.exe`。啟動程式只解開需要的 DLL，不執行安裝程式。
- `--runtime` 預設兩種都產生。Python 套件取自 `packaging/locks/`，重建時 runtime 識別碼不變。修改相依套件或想換新版時加 `--relock` 重新解析，並提交鎖定檔。只想更新 GPU 版時加上 `--runtime cuda`。
- GPU 版使用 CUDA 13.2、PyTorch 2.16 與 onnxruntime-gpu 1.32，需要 NVIDIA 驅動 580 以上。CPU 版不含 PyTorch，建置時會檢查。
- PyPI 上的 Windows 版 PyTorch 只有 CPU 版。`--relock` 會到 `https://download.pytorch.org/whl/cu132` 找出對應的 wheel，其餘套件仍取自 PyPI。更換 CUDA 版本時，同時修改 `build_prototype.py` 與 `main/install_requirements.py` 的 `TORCH_CUDA`。
- Linux 的鎖定檔略過 Triton（只有 `torch.compile` 需要），略過的套件與大小記在鎖定檔的 `dropped`。NCCL 與 NVSHMEM 是 PyTorch 載入時的必要函式庫，必須保留。更換 PyTorch 版本後要重新執行 `gpu_check.py`。
- 分析模型分成 `models-cpu` 與 `models-cuda` 兩個元件，不論 `--runtime` 選哪一種都會產生。兩者都包含 YOLOX、UVR 與 Whisper，再加上 `main/src/auto_amv/pipeline/model_catalog.json` 中 `install` 列有該種類的模型：CPU 版取 `onnx`，GPU 版優先取 `torch`，沒有時取 `onnx`，兩者都加上 `shared`。
- 目錄中標有 `release` 的檔案從本專案的 `models-N` Release 下載。發佈程式前要先公開該 Release，並用 `python packaging/models/check_release.py --online` 確認，見 [models/README.md](models/README.md)。
- 程式元件包含 `main/src` 下的全部檔案，含 `.json`、`.npz`、`.txt` 等資料檔。
- 清單包含資料格式版本 `data_schema`、更新說明與啟動程式檔。更新說明是純文字，放在 `packaging/release-notes/<標籤>.txt`，或用 `--notes <檔案>` 指定。
- `--frontend`：`npm run build` 產生的 `dist`。
- 容器內沒有 git 時，用 `--commit` 傳入 commit。
- 本機測試加 `--dev`，可使用開發版啟動程式，並保留視窗自我測試。
- 模型尚未公開時，本機測試可加 `--model-source <目錄>`，從 `<目錄>/<release>/<檔名>` 取檔並放進 `server/<release>/`。要測試首次使用才下載的模型，把同一個目錄以本機 HTTP 提供，並在安裝目錄的 `state/models.json` 寫入 `{"base_url": "http://127.0.0.1:<port>"}`。`--model-base-url <網址>` 則改從指定的主機下載。正式建置不接受這兩個參數。

## 發佈到 GitHub Releases

1. 在 `master` 上建立並推送標籤。
2. 建置發佈版啟動程式：`AUTOAMV_RELEASE=v4.0.0 sh packaging/build_launcher.sh temp/launcher`。下載來源為 `https://github.com/hesnon1220/video_analyze/releases/download/v4.0.0`，可用 `AUTOAMV_REPO` 更換儲存庫，並在下一步加上相同的 `--repo`。
3. 在 Windows 與 Linux 各執行一次 `build_release.py --tag v4.0.0`，輸出到同一個目錄。
4. 檢查並簽署：`python packaging/finalize_release.py temp/release --signer temp/launcher/signrelease`。兩個平台分開建置時用 `--merge <另一個目錄>` 合併；只發一個平台時加 `--platforms windows-x64`。
5. 在兩個平台各執行一次 `python packaging/release_check.py temp/release/assets <新的空目錄>`，確認出現 `RELEASE CHECK OK`。
6. 上傳：`gh release create v4.0.0 temp/release/assets/* --verify-tag --title v4.0.0 --notes "<說明>"`。預覽版加 `--prerelease`。
7. 讓已安裝的程式收到更新：`python packaging/update_feed.py add v4.0.0 --signer temp/launcher/signrelease --out temp/updates.json --publish`。

發佈版啟動程式沒有 `--selftest` 與 `--min-free-gb`，`--source` 只接受本機位址，且一樣要驗證簽章。

## 版本清單

已安裝的程式讀取 `releases/download/updates/updates.json`，也就是標籤為 `updates` 的 GitHub Release。這份清單用同一把私鑰簽署，記錄可更新的版本與錯誤回報網址。請勿刪除這個 Release。

```text
python packaging/update_feed.py show --signer <signrelease>
python packaging/update_feed.py add v4.0.1 --signer <signrelease> --out temp/updates.json --publish
python packaging/update_feed.py remove v4.0.1 --signer <signrelease> --out temp/updates.json --publish
python packaging/update_feed.py report https://example.com/errors --signer <signrelease> --out temp/updates.json --publish
python packaging/update_feed.py report off --signer <signrelease> --out temp/updates.json --publish
```

- 每次都從已公開的清單接著修改。不加 `--publish` 只會寫出檔案。
- 先公開該版本的 Release，再加入清單。
- `remove` 撤回版本：尚未套用的下載會被丟棄，已更新的使用者不受影響。
- 清單序號遞增，程式會拒絕比看過的更舊的清單。

自架主機時使用相同配置：`<根目錄>/v<版本>/` 放各版發佈檔，`<根目錄>/updates/updates.json` 放版本清單，並以 `AUTOAMV_SOURCE=<根目錄>/v<版本>` 建置啟動程式。來源網址不是以 `/v<版本>` 結尾時，不會檢查更新。

## 用 GitHub Actions 自動發佈

`.github/workflows/release.yml` 在推送版本標籤後測試、建置兩個平台、簽署、驗收、公開發佈並更新版本清單。預設關閉，啟用方式：

```text
gh secret set AUTOAMV_SIGNING_KEY < ~/.autoamv-signing/release.key
gh variable set AUTOAMV_CI_RELEASE --body true
```

PowerShell 改用 `Get-Content -Raw ~/.autoamv-signing/release.key | gh secret set AUTOAMV_SIGNING_KEY`。只放主要金鑰，備援金鑰留在離線處。刪除 `AUTOAMV_CI_RELEASE` 變數即可停用。

## 啟動

Windows 執行 `AutoAMV.exe`，Linux 執行 `./autoamv`。第一次開啟時可選擇檔案存放位置，確認後自動下載所需元件。中斷後再次開啟會直接繼續。

可加 `--version`（啟動程式版本）、`--check`（只檢測電腦）、`--headless`（不開視窗，印出只能使用一次的進入網址）、`--port`、`--cpu-threads`、`--yes`（略過詢問）。線上安裝另可加 `--runtime cpu|cuda`。開發版另有 `--source` 與 `--min-free-gb`。

`--storage <資料夾>` 指定存放位置，已有檔案時會一併搬移。介面上可在「設定 > 存放位置」變更。

## 離線完整包

`build_prototype.py` 組出含全部元件的可攜包，適合開發與離線測試。

```text
python packaging/build_prototype.py --out temp/AutoAMV --cache temp/cache \
  --fonts <Noto CJK 字型目錄> --models models --frontend frontend/dist [--launcher <執行檔>] [--gpu] [--archive]
```

把 `AutoAMV.exe` 或 `autoamv` 交給 `--launcher`。未提供時仍產生舊的啟動腳本。

- `--fonts`：含 `NotoSansCJK-Regular.ttc`、`NotoSansCJK-Bold.ttc`、`NotoSerifCJK-Regular.ttc`、`NotoSerifCJK-Bold.ttc`，可從後端映像的 `/usr/share/fonts/opentype/noto` 取出。
- `--models`：含 `yolox_nano.onnx`、`UVR-MDX-NET-Voc_FT.onnx` 與 `faster-whisper-base`。模型目錄要求安裝的其他模型也從這裡尋找，找不到時下載。尚未公開的模型用 `--model-source <目錄>` 提供。
- 有相符的鎖定檔時，runtime 安裝與線上版相同的套件。
- 重複執行時沿用 runtime 與 tools，只更新程式。相依套件或鎖定檔改變後會重建 runtime。
- 要把全部元件放在自己的發佈主機時，用 `pack_components.py --out <發佈目錄> <CPU 包> <GPU 包>` 切分完整包。

## 測試

```text
<隨附的 python> -I -B -X utf8 packaging/smoke_test.py <AutoAMV> <素材目錄> [--rerender] [--cpu-threads 2] [--models auto|on|off] [--no-gpu]
./autoamv --selftest packaging/shell_selftest.js    # 僅限開發版
<隨附的 python> -I -B -X utf8 packaging/audit_isolation.py <AutoAMV> <音檔>
<隨附的 python> -I -B -X utf8 packaging/gpu_check.py <AutoAMV> <影片> <音檔>
<隨附的 python> -I -B -X utf8 packaging/launcher_check.py <AutoAMV> <素材目錄>
python packaging/install_check.py <啟動程式> <發佈目錄> <新的空目錄> [--runtime cpu] [--storage <新目錄>]
python packaging/release_check.py <assets 目錄> <新的空目錄> [--runtime cpu] [--skip-upstream]
python packaging/update_check.py <server 目錄> <新的空目錄> --launcher <開發版> --signer <signrelease> --key <測試私鑰> [--newer-launcher <開發版>] [--reuse <已安裝的 AutoAMV>]
```

`audit_isolation.py` 檢查相依的 DLL、實際載入的模組與環境變數是否只來自可攜包和作業系統，並確認 PyTorch、CUDA 與 Triton 的快取沒有寫到可攜包以外。`gpu_check.py` 比較 PyTorch 與 ONNX Runtime（YOLOX、UVR 及已安裝的分析模型）在 GPU 與 CPU 的推論結果，並確認語音辨識在 CPU 上以 float32 執行。這兩項與 `launcher_check.py` 使用放在預設位置的完整包。

`install_check.py` 的發佈目錄是 `server/` 或 `assets/`。加上 `--storage` 會安裝到該目錄，再透過設定 API 搬到 `<新目錄>-moved`。

`release_check.py` 驗收已簽署的發佈檔，依序檢查：

- 檔案雜湊，以及上游下載網址是否有效、大小是否相符。模型目錄中首次使用才下載的檔案也會檢查。`--skip-upstream` 可略過網址檢查。
- CPU 版不含 PyTorch，`models-cpu` 與 `models-cuda` 包含程式內模型目錄要求的檔案。
- 開發用參數、外部下載來源、缺少或錯誤的簽章都會被拒絕。
- 安裝中途強制結束後能接續完成。
- 安裝好的程式能用自己的下載程式取得首次使用才下載的模型，每個主機下載最小的一個檔案。`--skip-upstream` 不會略過這一步。
- 本機存取驗證：未登入的請求、重複使用的進入網址、其他網站的請求都會被拒絕。
- 下載來源離線時仍能啟動，版本號正確，啟動程式沒有內建回報網址，不能重複開啟。
- 以本機模擬的 LLM 服務測試連線、儲存與重設。
- 啟動程式與清單相符，Electron 能載入視窗程式，更新檢查已啟用，更新來源離線時不影響使用。

安裝好的程式留在 `<新的空目錄>/app/AutoAMV`，可接著執行 `smoke_test.py`。

`update_check.py` 從同一份發佈檔衍生出幾個測試版本，驗證偽造清單被拒、自動與手動更新、啟動失敗後還原、手動回復、清理舊版、大版本規則，以及由清單開關錯誤回報。請在儲存庫外另產生一把測試私鑰，以它的公鑰建置開發版啟動程式。`--newer-launcher` 用 `AUTOAMV_LAUNCHER_VERSION` 建置較高版本，驗證啟動程式自我更新。`--reuse` 沿用已安裝的元件，省去下載。

素材目錄放 `*.mp4`、一個 `*.wav` 與一個 `*.lrc`。結果寫在 `AutoAMV` 的上一層。

`smoke_test.py --models` 把四項分析模型設成指定模式，並確認實際使用的分析方法、語意向量檔與降級提示。`--no-gpu` 在設定中關閉 GPU。兩者都會在結束時還原設定。音樂需有清楚的節拍，否則拍點模型會退回基本方法。
