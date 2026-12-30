# 本機模型

人物偵測與人聲分離使用 ONNX 模型。第一次使用時會自動下載到 `cache/auto_lyrics/` 並驗證 SHA-256，這個目錄會掛進容器。也可以手動把檔案放在此目錄。

| 用途 | 檔案 |
|------|------|
| 人物偵測 | `yolox_nano.onnx` |
| 人聲分離 | `UVR-MDX-NET-Voc_FT.onnx` |
| 語音辨識 | `cache/auto_lyrics/faster-whisper-base/` |

下載網址、雜湊與授權見 `packaging/licenses/README.md`。舊版的 `yolov8n.pt` 與 Demucs 權重已不再使用。

預設管線不強制依賴這些模型。缺少函式庫或權重時：

- 角色選鏡改用畫面中心的對比、清晰度與色彩特徵
- 節奏與歌詞對齊改用語音頻帶能量，仍使用原始混音完成合成
