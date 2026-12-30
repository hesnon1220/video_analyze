# 本機模型

分析模型在第一次使用時自動下載到 `cache/auto_lyrics/` 並驗證 SHA-256，這個目錄會掛進容器。也可以手動把檔案放在此目錄。

| 用途 | CPU 版 | GPU 版 |
|------|--------|--------|
| 人物偵測 | `yolox_nano.onnx` | 同左 |
| 人聲分離 | `UVR-MDX-NET-Voc_FT.onnx` | 同左 |
| 語音辨識 | `cache/auto_lyrics/faster-whisper-base/` | 同左 |
| 文字偵測與複核 | `ppocrv6_small_det.onnx`、`ppocrv6_small_rec.onnx`、`ppocrv6_small_rec.yml` | 同左 |
| 拍點偵測 | `beat_this_final0.onnx` | `beat_this_final0.safetensors` |
| 場景偵測 | `transnetv2.onnx` | `transnetv2.safetensors` |
| 畫面語意 | `siglip2_vision.onnx` | `siglip2_vision.safetensors` |
| 歌詞語意 | `siglip2_text.onnx`、`siglip2_tokenizer.json` | `siglip2_text.safetensors`、`siglip2_tokenizer.json` |

各模型可在設定頁的「分析模型」切換。預設的「自動」在 GPU 上全部開啟，在 CPU 上只開文字偵測與拍點偵測。

下載網址、雜湊與授權見 `packaging/licenses/README.md` 與 `main/src/auto_amv/pipeline/model_catalog.json`。自行轉換的權重放在本專案的 `models-1` Release，可用環境變數 `AUTO_AMV_MODEL_BASE_URL` 改從其他位置下載，設 `AUTO_AMV_MODEL_DOWNLOAD=false` 可停用下載。舊版的 `yolov8n.pt` 與 Demucs 權重已不再使用。

管線不強制依賴這些模型。缺少函式庫或權重時：

- 角色選鏡改用畫面中心的對比、清晰度與色彩特徵
- 節奏與歌詞對齊改用語音頻帶能量，仍使用原始混音完成合成
- 文字檢查、拍點、場景偵測與鏡頭描述改用原本的規則式方法，並在畫面上提示
