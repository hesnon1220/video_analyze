# 桌面可攜包原型

在目標平台上執行 `build_prototype.py`，組出該平台的可攜包。

```text
python packaging/build_prototype.py --out temp/AutoAMV --cache temp/cache \
  --fonts <Noto CJK 字型目錄> --models models --frontend frontend/dist [--launcher <執行檔>] [--gpu] [--archive]
```

原生啟動程式以 Go 建置，一次產生兩個平台的執行檔：

```text
docker run --rm -v "$PWD:/src" -w /src golang:1.27 sh packaging/build_launcher.sh /src/temp/launcher
```

把 `AutoAMV.exe` 或 `autoamv` 交給 `--launcher`。未提供時仍產生舊的啟動腳本。

- `--fonts`：含 `NotoSansCJK-Regular.ttc`、`NotoSansCJK-Bold.ttc`、`NotoSerifCJK-Regular.ttc`、`NotoSerifCJK-Bold.ttc`，可從後端映像的 `/usr/share/fonts/opentype/noto` 取出。
- `--models`：含 `yolox_nano.onnx`、`UVR-MDX-NET-Voc_FT.onnx` 與 `faster-whisper-base`。
- `--frontend`：`npm run build` 產生的 `dist`。
- 重複執行時沿用 runtime 與 tools，只更新程式。

啟動：Windows 執行 `AutoAMV.exe`，Linux 執行 `./autoamv`。可加 `--check`（只檢測電腦）、`--headless`（不開視窗，印出只能使用一次的進入網址）、`--port`、`--cpu-threads`、`--min-free-gb`、`--yes`。線上安裝另可加 `--source` 與 `--runtime cpu|cuda`。

線上安裝：以 `pack_components.py --out <發佈目錄> <CPU 包> <GPU 包>` 產生元件與 `manifest.json`。建置啟動程式時用 `AUTOAMV_SOURCE` 指定來源、`AUTOAMV_PUBLIC_KEYS` 指定公鑰，並把簽章以 base64 存成 `manifest.json.sig`。沒有公鑰時只接受 `127.0.0.1` 上的測試來源。

測試：

```text
<隨附的 python> -I -B -X utf8 packaging/smoke_test.py <AutoAMV> <素材目錄> [--rerender] [--cpu-threads 2]
./autoamv --selftest packaging/shell_selftest.js
<隨附的 python> -I -B -X utf8 packaging/audit_isolation.py <AutoAMV> <音檔>
<隨附的 python> -I -B -X utf8 packaging/gpu_check.py <AutoAMV> <影片> <音檔>
<隨附的 python> -I -B -X utf8 packaging/launcher_check.py <AutoAMV> <素材目錄>
python packaging/install_check.py <啟動程式> <發佈目錄> <新的空目錄>
```

`audit_isolation.py` 檢查相依的 DLL、實際載入的模組與環境變數是否只來自可攜包和作業系統。`gpu_check.py` 比較 GPU 與 CPU 的推論結果。

素材目錄放 `*.mp4`、一個 `*.wav` 與一個 `*.lrc`。結果寫在 `AutoAMV` 的上一層。
