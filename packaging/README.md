# 桌面版建置

## 啟動程式

原生啟動程式以 Go 建置，一次產生兩個平台的執行檔：

```text
docker run --rm -v "$PWD:/src" -w /src golang:1.27 sh packaging/build_launcher.sh /src/temp/launcher
```

建置啟動程式時用 `AUTOAMV_SOURCE` 指定來源、`AUTOAMV_PUBLIC_KEYS` 指定公鑰，並把簽章以 base64 存成 `manifest.json.sig`。沒有公鑰時只接受 `127.0.0.1` 上的測試來源。

`AUTOAMV_REPORT_URL` 指定錯誤回報的接收網址，預設為 `$AUTOAMV_SOURCE/errors`，設為 `off` 停用。使用者端說明見 [22 錯誤自動回報](../docs/22-error-reporting.md)。

## 線上版

在目標平台上執行 `build_release.py`，產生只含啟動程式的下載檔與發佈清單：

```text
python packaging/build_release.py --out temp/release --cache temp/cache \
  --frontend frontend/dist --launcher temp/launcher/AutoAMV.exe [--runtime cpu cuda]
```

- `download/AutoAMV-<平台>.zip` 或 `.tar.gz`：交給使用者，內含啟動程式、`README.txt` 與 `LICENSE.txt`。
- `server/`：放到發佈主機，內含 `manifest.json`、主程式與少量小檔案。兩個平台輸出到同一個 `--out` 時，清單會合併。
- Python、套件、FFmpeg、Electron、字型與模型由啟動程式向原始發佈處下載。清單記錄每個檔案的網址、大小與 SHA-256。
- 建置時需要連網，用來解析套件版本。`--runtime` 預設兩種都產生。
- `--frontend`：`npm run build` 產生的 `dist`。

## 啟動

Windows 執行 `AutoAMV.exe`，Linux 執行 `./autoamv`。第一次開啟時可選擇檔案存放位置，確認後自動下載所需元件。中斷後再次開啟會直接繼續。

可加 `--check`（只檢測電腦）、`--headless`（不開視窗，印出只能使用一次的進入網址）、`--port`、`--cpu-threads`、`--min-free-gb`、`--yes`（略過詢問）。線上安裝另可加 `--source` 與 `--runtime cpu|cuda`。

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
./autoamv --selftest packaging/shell_selftest.js
<隨附的 python> -I -B -X utf8 packaging/audit_isolation.py <AutoAMV> <音檔>
<隨附的 python> -I -B -X utf8 packaging/gpu_check.py <AutoAMV> <影片> <音檔>
<隨附的 python> -I -B -X utf8 packaging/launcher_check.py <AutoAMV> <素材目錄>
python packaging/install_check.py <啟動程式> <發佈目錄> <新的空目錄> [--runtime cpu] [--storage <新目錄>]
```

`audit_isolation.py` 檢查相依的 DLL、實際載入的模組與環境變數是否只來自可攜包和作業系統。`gpu_check.py` 比較 GPU 與 CPU 的推論結果。這兩項與 `launcher_check.py` 使用放在預設位置的完整包。

`install_check.py` 的發佈目錄是 `server/`。加上 `--storage` 會安裝到該目錄，再透過設定 API 搬到 `<新目錄>-moved`。

素材目錄放 `*.mp4`、一個 `*.wav` 與一個 `*.lrc`。結果寫在 `AutoAMV` 的上一層。
