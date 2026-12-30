# 桌面版建置

## 啟動程式

原生啟動程式以 Go 建置，一次產生兩個平台的執行檔：

```text
docker run --rm -v "$PWD:/src" -w /src golang:1.27 sh packaging/build_launcher.sh /src/temp/launcher
```

同一個指令也會產生簽章工具 `signrelease`。

開發版用 `AUTOAMV_SOURCE` 指定來源、`AUTOAMV_PUBLIC_KEYS` 指定公鑰。沒有公鑰時只接受 `127.0.0.1` 上的測試來源。

`AUTOAMV_REPORT_URL` 指定錯誤回報的接收網址，設為 `off` 停用。開發版預設為 `$AUTOAMV_SOURCE/errors`，發佈版與 GitHub 來源預設停用。使用者端說明見 [22 錯誤自動回報](../docs/22-error-reporting.md)。

## 簽章金鑰

```text
signrelease keygen                         產生 ~/.autoamv-signing/release.key，印出公鑰
signrelease keygen -key <其他位置>/backup.key   產生備援金鑰
signrelease pubkey                         再次印出公鑰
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
- 建置時需要連網，用來解析套件版本。`--runtime` 預設兩種都產生。
- `--frontend`：`npm run build` 產生的 `dist`。
- 容器內沒有 git 時，用 `--commit` 傳入 commit。
- 本機測試加 `--dev`，可使用開發版啟動程式，並保留視窗自我測試。

## 發佈到 GitHub Releases

1. 在 `master` 上建立並推送標籤。
2. 建置發佈版啟動程式：`AUTOAMV_RELEASE=v4.0.0 sh packaging/build_launcher.sh temp/launcher`。下載來源為 `https://github.com/hesnon1220/video_analyze/releases/download/v4.0.0`，可用 `AUTOAMV_REPO` 更換儲存庫，並在下一步加上相同的 `--repo`。
3. 在 Windows 與 Linux 各執行一次 `build_release.py --tag v4.0.0`，輸出到同一個目錄。
4. 檢查並簽署：`python packaging/finalize_release.py temp/release --signer temp/launcher/signrelease`。只發一個平台時加 `--platforms windows-x64`。
5. 在兩個平台各執行一次 `python packaging/release_check.py temp/release/assets <新的空目錄>`，確認出現 `RELEASE CHECK OK`。
6. 上傳：`gh release create v4.0.0 temp/release/assets/* --verify-tag --title v4.0.0 --notes "<說明>"`。預覽版加 `--prerelease`。

發佈版啟動程式沒有 `--selftest` 與 `--min-free-gb`，`--source` 只接受本機位址，且一樣要驗證簽章。

## 啟動

Windows 執行 `AutoAMV.exe`，Linux 執行 `./autoamv`。第一次開啟時可選擇檔案存放位置，確認後自動下載所需元件。中斷後再次開啟會直接繼續。

可加 `--check`（只檢測電腦）、`--headless`（不開視窗，印出只能使用一次的進入網址）、`--port`、`--cpu-threads`、`--yes`（略過詢問）。線上安裝另可加 `--runtime cpu|cuda`。開發版另有 `--source` 與 `--min-free-gb`。

`--storage <資料夾>` 指定存放位置，已有檔案時會一併搬移。介面上可在「設定 > 存放位置」變更。

## 離線完整包

`build_prototype.py` 組出含全部元件的可攜包，適合開發與離線測試。

```text
python packaging/build_prototype.py --out temp/AutoAMV --cache temp/cache \
  --fonts <Noto CJK 字型目錄> --models models --frontend frontend/dist [--launcher <執行檔>] [--gpu] [--archive]
```

把 `AutoAMV.exe` 或 `autoamv` 交給 `--launcher`。未提供時仍產生舊的啟動腳本。

- `--fonts`：含 `NotoSansCJK-Regular.ttc`、`NotoSansCJK-Bold.ttc`、`NotoSerifCJK-Regular.ttc`、`NotoSerifCJK-Bold.ttc`，可從後端映像的 `/usr/share/fonts/opentype/noto` 取出。
- `--models`：含 `yolox_nano.onnx`、`UVR-MDX-NET-Voc_FT.onnx` 與 `faster-whisper-base`。
- 重複執行時沿用 runtime 與 tools，只更新程式。
- 要把全部元件放在自己的發佈主機時，用 `pack_components.py --out <發佈目錄> <CPU 包> <GPU 包>` 切分完整包。

## 測試

```text
<隨附的 python> -I -B -X utf8 packaging/smoke_test.py <AutoAMV> <素材目錄> [--rerender] [--cpu-threads 2]
./autoamv --selftest packaging/shell_selftest.js    # 僅限開發版
<隨附的 python> -I -B -X utf8 packaging/audit_isolation.py <AutoAMV> <音檔>
<隨附的 python> -I -B -X utf8 packaging/gpu_check.py <AutoAMV> <影片> <音檔>
<隨附的 python> -I -B -X utf8 packaging/launcher_check.py <AutoAMV> <素材目錄>
python packaging/install_check.py <啟動程式> <發佈目錄> <新的空目錄> [--runtime cpu] [--storage <新目錄>]
python packaging/release_check.py <assets 目錄> <新的空目錄> [--runtime cpu] [--skip-upstream]
```

`audit_isolation.py` 檢查相依的 DLL、實際載入的模組與環境變數是否只來自可攜包和作業系統。`gpu_check.py` 比較 GPU 與 CPU 的推論結果。這兩項與 `launcher_check.py` 使用放在預設位置的完整包。

`install_check.py` 的發佈目錄是 `server/` 或 `assets/`。加上 `--storage` 會安裝到該目錄，再透過設定 API 搬到 `<新目錄>-moved`。

`release_check.py` 驗收已簽署的發佈檔，依序檢查：

- 檔案雜湊，以及上游下載網址是否有效、大小是否相符。`--skip-upstream` 可略過網址檢查。
- 開發用參數、外部下載來源、缺少或錯誤的簽章都會被拒絕。
- 安裝中途強制結束後能接續完成。
- 本機存取驗證：未登入的請求、重複使用的進入網址、其他網站的請求都會被拒絕。
- 下載來源離線時仍能啟動，版本號正確，錯誤回報預設關閉，不能重複開啟。
- 以本機模擬的 LLM 服務測試連線、儲存與重設。

安裝好的程式留在 `<新的空目錄>/app/AutoAMV`，可接著執行 `smoke_test.py`。

素材目錄放 `*.mp4`、一個 `*.wav` 與一個 `*.lrc`。結果寫在 `AutoAMV` 的上一層。
