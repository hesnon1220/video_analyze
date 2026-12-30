# 模型來源與授權紀錄

查核日期：2026-12-30。桌面線上版在首次啟動時從上游下載模型，離線完整包則隨包提供；缺少時程式在第一次使用時從上游下載，並以 SHA-256 驗證。模型檔不放進 Git。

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

# 其他元件

- Python 3.11.18：python-build-standalone `20261215`，PSF 授權。
- FFmpeg 8.1：BtbN/FFmpeg-Builds 的 GPL shared 版本，以獨立程序呼叫。固定使用 `autobuild-2026-11-30-12-45`（`n8.1.3-1018-g945159fc5b`）。授權在 `components/tools/*/ffmpeg/LICENSE.txt`，原始碼與建置腳本見 https://github.com/BtbN/FFmpeg-Builds 。若改由自己的主機散佈，需另行保存原始碼。
- Electron 45.8.3：MIT，Chromium 的第三方授權隨附在視窗目錄。
- Python 套件：各自的授權在 `components/runtime/` 下的 `*.dist-info`。
- Noto Sans CJK（Sans2.004）、Noto Serif CJK（Serif2.003）：SIL OFL 1.1，見 [Noto-CJK-OFL.txt](Noto-CJK-OFL.txt)。
- Outfit：SIL OFL 1.1，見 [Outfit-OFL.txt](Outfit-OFL.txt)。
- Windows 的 Visual C++ 執行階段 DLL（14.52.37025）：取自 Microsoft 官方的 `VC_redist.x64.exe`，授權條款見 https://aka.ms/VCRedistLicense 。線上版由使用者端向 Microsoft 下載，只解開需要的 DLL，發佈來源不提供這些檔案。離線完整包會包含這些 DLL，對外散佈前須確認再散佈資格。
