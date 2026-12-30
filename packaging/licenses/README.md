# 模型來源與授權紀錄

查核日期：2026-12-30，新增的分析模型為 2026-12-31。桌面線上版在首次啟動時從上游下載模型，離線完整包則隨包提供；缺少時程式在第一次使用時從上游下載，並以 SHA-256 驗證。模型檔不放進 Git。

## 人物偵測：YOLOX-Nano

- 檔案：`yolox_nano.onnx`（3,659,407 bytes）
- 來源：https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx
- 版本：YOLOX release `0.1.1rc0`
- SHA-256：`c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`
- 著作權：Copyright (c) 2021-2022 Megvii Inc. All rights reserved.
- 授權：Apache-2.0，全文見 [YOLOX-LICENSE.txt](YOLOX-LICENSE.txt)。
- 依據與限制：權重由官方儲存庫的 release 發佈，該儲存庫採 Apache-2.0，沒有另外排除權重。官方尚未明確回覆權重是否適用同一授權（[issue #1865](https://github.com/Megvii-BaseDetection/YOLOX/issues/1865)、[#1915](https://github.com/Megvii-BaseDetection/YOLOX/issues/1915)）。

## 人聲分離：UVR-MDX-NET Voc FT

Vocal separation uses the UVR-MDX-NET Voc FT model. Credit to Ultimate Vocal Remover (UVR) and its developers, Anjok07 and aufr33. https://github.com/Anjok07/ultimatevocalremovergui

- 檔案：`UVR-MDX-NET-Voc_FT.onnx`（66,762,490 bytes）
- 來源：https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx
- SHA-256：`534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111`
- 授權：依 UVR 說明以 MIT 處理並標註作者，全文見 [UVR-LICENSE.txt](UVR-LICENSE.txt)。
- 網路架構 MDX-Net 由 KUIELab 與 Woosung Choi 開發（MIT）。本專案的前處理與分段推論為自行撰寫。

查核當日的上游說明原文：

UVR5 README（`uvr5` 分支）：

> The **Ultimate Vocal Remover GUI** code is [MIT-licensed](LICENSE).
> **Please Note:** For all third-party application developers who wish to use our models, please honor the MIT license by providing credit to UVR and its developers.

UVR6 README（`master` 分支）：

> The MIT license covers the UVR code only. It does not cover the libraries, programs, fonts, networks or models that UVR brings together. Each of those keeps its own license, set by its own authors.
>
> The models in the Download Center come from many people across the community. Please check each model's license before using it in your own work, and credit its authors.
>
> For all third-party application developers who wish to use UVR's code or models, please honor the MIT license by providing credit to UVR and its developers.

限制：

- 存放權重的 `TRvlvr/model_repo` 沒有授權檔。
- UVR6 模型目錄（`uvr6_model_catalog.json`，2026-12-21 版）沒有為這個模型填寫作者與授權。
- 詢問商業使用的 [issue #2341](https://github.com/Anjok07/ultimatevocalremovergui/issues/2341) 尚未獲得作者回覆。
- UVR 不授權他人以 UVR 名稱或標誌為自己的產品命名。

Docker 版與桌面線上版由使用者端從上游下載，桌面離線完整包隨包提供。維護者於 2026-12-30 決定現階段直接使用。日後若公開發佈或商業使用，建議先取得作者確認，或改用授權明確的模型。

## 語音辨識：Whisper

- 模型：OpenAI Whisper，使用 Systran 轉換的 CTranslate2 版本（預設 `faster-whisper-base`）。
- 授權：MIT，全文見 [Whisper-LICENSE.txt](Whisper-LICENSE.txt)。

## 文字偵測與複核：PP-OCRv6 small

- 作者：PaddlePaddle Authors
- 偵測來源：https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_onnx/resolve/28fe5895c24fd108c19eb3e8479f4ab385fbfc62/inference.onnx
- 辨識來源：https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx/resolve/b8f84f0b80c529de40b4fbb3544b84fa7233a513/inference.onnx 與同目錄的 `inference.yml`
- 授權：Apache-2.0，全文見 [Apache-2.0-LICENSE.txt](Apache-2.0-LICENSE.txt)。
- 依據：官方 Hugging Face 模型卡標示 Apache-2.0。直接使用官方 ONNX 檔，未修改。前處理與後處理為自行撰寫。

| 檔案 | 大小（bytes） | SHA-256 |
|------|---------------|---------|
| `ppocrv6_small_det.onnx` | 9,880,512 | `d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e` |
| `ppocrv6_small_rec.onnx` | 21,159,378 | `5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634` |
| `ppocrv6_small_rec.yml` | 150,579 | `ab078671bb49f06228eadccd34f1bb501e157f7a047095ffb943ba81512c77d1` |

## 自行轉換的權重

以下三個模型由 `packaging/models/` 的腳本轉換，放在 `https://github.com/hesnon1220/video_analyze/releases/download/models-1/`。`.safetensors` 供 GPU 版的 PyTorch 使用，`.onnx` 供 CPU 版的 ONNX Runtime 使用。

## 場景偵測：TransNetV2

- 作者：Tomáš Souček
- 來源：https://github.com/soCzech/TransNetV2 ，commit `85cef72af9a916bdfd7cc94a670c9cdfbf12d1ed`
- 授權：MIT，全文見 [TransNetV2-LICENSE.txt](TransNetV2-LICENSE.txt)。
- 依據與限制：權重放在同一個 MIT 儲存庫，沒有另外聲明。2026-12-31 查過議題區，沒有授權方面的補充說明。
- 修改：把 TensorFlow 權重轉存為 safetensors，並以相同權重匯出 ONNX。推論程式改編自官方 PyTorch 版本，收錄於 `main/src/auto_amv/pipeline/models/transnetv2.py`。

| 檔案 | 大小（bytes） | SHA-256 |
|------|---------------|---------|
| `transnetv2.safetensors` | 30,481,608 | `0e9ad887f2b167241d544fbfedc55ee93d1779d41f3b34dc4c7a4a40202ed622` |
| `transnetv2.onnx` | 30,525,380 | `326b04d83b9a612fe32cfda883fefd68eb8b86b9ac0d6a523a70338c586c4446` |

## 拍點偵測：Beat This! final0

- 作者：Institute of Computational Perception, JKU Linz, Austria
- 來源：https://github.com/CPJKU/beat_this ，commit `b95c8ab0c58c2d9fcfd40508ae8dffbc05ac4f5c`；權重 `https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt`
- 授權：MIT，全文見 [BeatThis-LICENSE.txt](BeatThis-LICENSE.txt)。
- 依據與限制：作者在 README 寫明程式碼與已發佈的權重都採 MIT，並提醒部分訓練資料有著作權，由使用者自行評估。
- 修改：從 Lightning checkpoint 取出推論權重轉存為 safetensors，並匯出 ONNX。推論程式改編後收錄於 `main/src/auto_amv/pipeline/models/beat_this.py`，其中的 Transformer 上游改編自 BS-RoFormer（MIT，Copyright (c) 2023 Phil Wang）。

| 檔案 | 大小（bytes） | SHA-256 |
|------|---------------|---------|
| `beat_this_final0.safetensors` | 81,028,144 | `7adb0975fd60edf87304a6f41fcd3d84e89c7d5dc13c6dfabcf793a504951d01` |
| `beat_this_final0.onnx` | 81,476,385 | `88ee478a9ef158e30f9eb9cd79da57eb649741ea0edf5a5fbd33f535765ac0bd` |

## 畫面與歌詞語意：SigLIP 2 base-patch16-224

- 作者：Google
- 來源：https://huggingface.co/google/siglip2-base-patch16-224 ，commit `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`
- 授權：Apache-2.0，全文見 [Apache-2.0-LICENSE.txt](Apache-2.0-LICENSE.txt)。
- 依據：官方 Hugging Face 模型卡標示 Apache-2.0，上游沒有附 NOTICE 檔。
- 修改：拆成影像與文字兩個編碼器，合併注意力投影、預先算好池化查詢向量，以 FP16 儲存並匯出 ONNX。斷詞檔未修改。隨程式提供的 `semantic_tags.npz` 是用文字編碼器預先算好的標籤向量。

| 檔案 | 大小（bytes） | SHA-256 |
|------|---------------|---------|
| `siglip2_vision.safetensors` | 184,602,616 | `fa1aed467c137a5361d15f80e771b2dfbb05d31401f047ae175ec841e84c946f` |
| `siglip2_vision.onnx` | 185,062,268 | `0bc98934e49a8da7d495bcba9f1922780d710c1a3ed112eed9d3082f5fd30eb4` |
| `siglip2_text.safetensors` | 564,622,032 | `52a8eddc4ebf21b47456334e71bdb334999be97cb6478cab859ae155c3e02ecb` |
| `siglip2_text.onnx` | 565,053,584 | `8b9bb119541ef65d3b7d907fbb5f9f479cded31a03b8c1af56395201933840cc` |
| `siglip2_tokenizer.json` | 34,363,039 | `cb9140fae3ac5122c972d37adf83e1248471a38147ad76f8215c8872c6fd8322` |

# 其他元件

- PyTorch 2.16（CUDA 13.2 版，僅 GPU 版）：以 BSD-3-Clause 為主，另含 Apache-2.0、MIT 等授權。safetensors 為 Apache-2.0，onnxruntime-gpu 1.32 為 MIT。
- NVIDIA CUDA 13 與 cuDNN 執行階段函式庫（僅 GPU 版）：依 NVIDIA 的授權條款，線上版由使用者端向套件來源下載。
- Python 3.11.18：python-build-standalone `20261215`，PSF 授權。
- FFmpeg 8.1：BtbN/FFmpeg-Builds 的 GPL shared 版本，以獨立程序呼叫。固定使用 `autobuild-2026-11-30-12-45`（`n8.1.3-1018-g945159fc5b`）。授權在 `components/tools/*/ffmpeg/LICENSE.txt`，原始碼與建置腳本見 https://github.com/BtbN/FFmpeg-Builds 。若改由自己的主機散佈，需另行保存原始碼。
- Electron 45.8.3：MIT，Chromium 的第三方授權隨附在視窗目錄。
- Python 套件：各自的授權在 `components/runtime/` 下的 `*.dist-info`。
- Noto Sans CJK（Sans2.004）、Noto Serif CJK（Serif2.003）：SIL OFL 1.1，見 [Noto-CJK-OFL.txt](Noto-CJK-OFL.txt)。
- Outfit：SIL OFL 1.1，見 [Outfit-OFL.txt](Outfit-OFL.txt)。
- Windows 的 Visual C++ 執行階段 DLL（14.52.37025）：取自 Microsoft 官方的 `VC_redist.x64.exe`，授權條款見 https://aka.ms/VCRedistLicense 。線上版由使用者端向 Microsoft 下載，只解開需要的 DLL，發佈來源不提供這些檔案。離線完整包會包含這些 DLL，對外散佈前須確認再散佈資格。
