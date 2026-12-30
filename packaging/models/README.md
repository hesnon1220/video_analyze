# 模型轉換

把上游權重轉成 `models-1` Release 的檔案。這些腳本只在開發環境執行，不會進入使用者端的程式。

| 檔案 | 用途 |
|------|------|
| `sources.json` | 上游來源、固定 commit、SHA-256、授權與修改說明 |
| `transnet_tf.py` | 在 TensorFlow 環境取出 TransNetV2 權重並記錄參考輸出 |
| `convert_transnet.py`、`convert_beats.py`、`convert_siglip.py` | 產生 safetensors 與 ONNX，並和上游輸出比對 |
| `tags.py` | 鏡頭描述用的固定標籤表，以及校正各標籤分數的 `BIAS` |
| `build_tags.py` | 預先算好標籤向量，存成 `main/src/auto_amv/pipeline/semantic_tags.npz`。`convert_siglip.py` 會呼叫它；只改標籤時單獨執行即可 |
| `finalize.py` | 產生授權檔、`NOTICE.txt`、`SHA256SUMS`，並把雜湊寫入 `main/src/auto_amv/pipeline/model_catalog.json` |
| `models-1.report.json` | 轉換工具版本與比對結果 |
| `check_release.py` | 發佈前核對本機檔案，發佈後確認正式網址 |

## 執行

建議在 Linux 容器中進行。`transnet_tf.py` 需要另一個裝有 TensorFlow 的環境。

```sh
pip install -r main/requirements.txt torch==2.16.0 safetensors onnxruntime tokenizers \
  transformers==5.27.1 onnx einops rotary-embedding-torch soxr torchaudio
pip install --no-deps beat-this

cd packaging/models
ARGS="--work /tmp/convert --out /tmp/models/models-1"
python transnet_tf.py $ARGS        # TensorFlow 環境
python convert_transnet.py $ARGS
python convert_beats.py $ARGS
python convert_siglip.py $ARGS
python finalize.py $ARGS
```

任一項比對超過上限時腳本會中止。重新轉換可能產生不同的雜湊，這時要一併提交更新後的 `model_catalog.json`。

## 發佈前測試

```sh
python -m http.server 8765 --bind 127.0.0.1 --directory /tmp/models
AUTO_AMV_MODEL_BASE_URL=http://127.0.0.1:8765 ...
```

桌面版可在 `state/models.json` 寫入 `{"base_url": "http://127.0.0.1:8765"}`。只接受 `https` 或本機的 `http`。

## 發佈

```sh
python packaging/models/check_release.py /tmp/models/models-1
gh release create models-1 /tmp/models/models-1/* --prerelease --latest=false --title "models-1" --notes-file /tmp/models/models-1/NOTICE.txt
python packaging/models/check_release.py --online
```

本機檢查比對 `SHA256SUMS` 與 `model_catalog.json`，並確認 `NOTICE.txt` 提到的授權檔都在。`--online` 檢查目錄用到的每個檔案，包含首次使用才下載的模型：比對大小，能使用 `gh` 時也比對 GitHub 記錄的 SHA-256。加上 `--full` 會完整下載並計算雜湊。GitHub Actions 的發佈流程會先執行 `--online`。

必須早於第一個使用這些權重的程式版本發佈。發佈後不覆蓋、不刪除檔案；模型有變動時把 `common.py` 的 `RELEASE` 改成 `models-2`，只放新增或變更的檔案。
