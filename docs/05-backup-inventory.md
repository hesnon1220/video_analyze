# 05 備份清單

翻新時把不再作為現行開發入口的內容移到 `__backup__/2026-12-22_renovation/`。此目錄已加入 `.gitignore`，請人工覆核後再刪。

## 保留在工作區

- `data/`：本機測試音樂與影片
- `models/`：本機 YOLO 權重
- `.venv/`：本機虛擬環境
- `.vscode/`：編輯器設定

## 已移入備份

### 舊版程式與文件

- 根目錄腳本：`main.py`、`Helper_private.py`、`get_tempo.py`、`cut_video.py` 等
- 舊說明：`readme.md`、`CHANGELOG.md`、`RELEASE_NOTES.md`、`想法.txt`
- 舊設定：`configure.json`、`requirements.txt`、`*.yaml` 字典檔
- `mian_process/`：2025 年版模組化 CLI 與其測試輸出

### 大型產物與實驗資料

- `output/`：舊成片、直方圖、訓練中間檔
- `my_work/`：訓練資料與 checkpoint
- `separated/`、`出力/`、`logs/`、`__pycache__/`
- 根目錄測試影片、成片、視覺化 PNG
- `yolov5n.pt`、`yolov5x6.pt`

## 刪除前建議

1. 確認 `data/` 素材仍在。
2. 若還要對照舊演算法，先從備份取出對應 `.py`。
3. 確認新版 CLI / 前端能產出成片後，再刪大型影片與訓練殘檔。
