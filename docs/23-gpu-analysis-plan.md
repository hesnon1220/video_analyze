# 23 分析加速與 PyTorch 模型化規劃

狀態：已合併到 `master`，以 `v5.0.0-alpha.1` 發佈。撰寫日期 2026-12-30，2026-12-31 定案第 10 節的事項並在 `feat/gpu-analysis` 完成實作。第 1 到 10 節保留規劃內容，實際做法、量測與後續工作見第 11 節。

## 1. 目標與結論

1. 縮短「評估畫面品質」的時間。這一步約占分析時間的 65%。
2. 場景偵測改用 TransNetV2。
3. 鏡頭描述改用圖文模型。
4. 主要流程中適合用模型預測的步驟改用模型。GPU 版以 PyTorch 為主，CPU 版以 ONNX Runtime 執行同一批模型。
5. 評估能把 Python 計算搬到 GPU 的工具，並重新安排計算流程。
6. 新增的套件與模型都要符合本專案的 MIT 授權。

建議方向：

- GPU 版重新導入 PyTorch，作為主要的推論與 GPU 運算框架，採用 PyTorch 2.16 與 CUDA 13.2。桌面版移除 PyTorch 是因為當時沒有元件需要它，與授權無關。Ultralytics 與 Demucs 不恢復。
- GPU 版的 TransNetV2、SigLIP 2 與 Beat This! 由 PyTorch 執行。文字偵測、人物偵測與人聲分離使用官方 ONNX 檔，由 CUDA 13 版 ONNX Runtime 執行；語音辨識改在 CPU 上以 float32 執行。依據見第 6.1 節。
- CPU 版不安裝 PyTorch，沿用內建的 ONNX Runtime。預設開啟文字偵測與拍點，TransNetV2 與 SigLIP 2 由使用者手動開啟。依據見第 3.3 節。
- 文字檢查改用 PP-OCRv6 文字偵測模型並以辨識模型複核，場景偵測改用 TransNetV2，鏡頭描述使用 SigLIP 2，拍點改用 Beat This!。這一版不提供視覺語言模型。
- 自行轉換的權重放在本專案專用的 GitHub Release，見第 6.6 節。
- 通用 GPU 運算直接使用 PyTorch 張量，不另外加入 CuPy。
- 每部影片改為兩次順序解碼，各分析步驟共用畫面，再批次送進 GPU。
- 現有的規則式做法全部保留為降級路徑。沒有 GPU、模型缺少或推論失敗時仍能出片。

## 2. 現況量測

量測環境為 i7-12700（20 個邏輯核心）、RTX 3060 Ti 8 GB、Windows 10 桌面版 `v4.0.0-alpha.4`。素材是同一部動畫的 13 集 1080p H.264 MKV。多數抽測在該工作仍在背景執行時進行，樣本也小，只用來判斷方向。正式基準在第 0 階段重量。

### 2.1 各階段耗時

前 10 集、2477 個鏡頭，合計約 154 分鐘：

| 階段 | 耗時 | 占比 | 目前做法 |
|------|------|------|----------|
| 評估畫面品質 | 101.7 分 | 66% | 每個鏡頭跳轉取 7 張畫面，逐張做規則式文字檢查 |
| 偵測場景 | 23.1 分 | 15% | 單一路徑解碼，每秒約 6 張縮圖比對顏色，再逐一跳轉精修切點 |
| 描述鏡頭內容 | 20.8 分 | 13% | 每個鏡頭跳轉取 5 張畫面，計算動作量、亮度與邊緣 |
| 評估角色畫面 | 4.3 分 | 3% | 每個鏡頭跳轉取 1 張畫面，YOLOX-Nano 逐張推論 |
| 偵測片頭片尾 | 3.3 分 | 2% | 逐部順序讀取片頭與片尾 |
| 分析節奏 | 35 秒 | <1% | librosa |
| 分離人聲 | 22 秒 | <1% | UVR MDX-Net，ONNX Runtime |

### 2.2 文字檢查

- 抽測 6 個鏡頭，文字檢查約 19 秒，取畫面 2.9 秒，其餘特徵 0.4 秒。
- `textcheck.py` 每張約 0.42 秒。`_color_plates` 的 k-means 顏色分群約 0.31 秒，`_quant_plates` 約 0.05 秒，兩者合計約 87%。其餘約 30 條規則合計約 0.05 秒。
- 只用十六分之一的像素做分群，每張由 0.40 秒降到 0.16 秒，20 張的判斷一致。
- 執行緒由 4 條加到 8 條只快 1.35 倍，12 條沒有更快。
- 任一條規則命中後，程式仍會繼續跑完兩種色塊檢查。
- 2477 個鏡頭中有 1538 個（62%）被標為有文字。其中 1364 個由前面的規則命中，只有 143 個是靠最耗時的色塊檢查判定。
- 抽看 30 張畫面，7 張被判為有文字。2 張確有工作人員字幕，其餘 5 張看不到明顯文字。
- `planner.py` 排片時會對每個入選片段再讀最多 7 張原尺寸畫面重查。1080p 畫面會在原尺寸與 1280 寬各算一次。這段時間記在 `director` 階段。

因此只加速現有規則不夠，誤判也需要處理。

### 2.3 讀取畫面

- 描述鏡頭內容約 98%、評估角色畫面約 86%、偵測場景約 80% 的時間花在解碼與跳轉。
- 同一段 32 秒影片，描述與角色兩步逐張跳轉共 4.2 秒，順序讀一遍只要 0.7 秒。
- 解碼 90 秒 1080p H.264：FFmpeg 用 CPU 約 1.1 到 1.4 秒，用 CUDA 約 3.2 到 3.6 秒，OpenCV 約 3.4 到 4.1 秒。這台電腦上 GPU 解碼沒有比較快。
- 這批 MKV 回報的平均幀率是 24.42，實際約 23.976。`scene_detector._read_samples()` 用幀序號除以平均幀率推算時間，抽測 100 秒就偏差約 1.8 秒。從 140 秒一路讀到片尾時，偏差可能累積到二十多秒。需在第 0 階段確認影響範圍。

## 3. 把 Python 計算搬到 GPU 的工具

| 工具 | 說明 | 授權 | 評估 |
|------|------|------|------|
| PyTorch 張量 | 寫法接近 NumPy，同一份程式可在 CPU 與 GPU 執行 | 以 BSD-3-Clause 為主，另含 Apache-2.0、MIT 等寬鬆授權 | **GPU 版採用**。導入模型後已經具備，不必再加一套框架 |
| [CuPy](https://github.com/cupy/cupy) | 最接近 NumPy 的 GPU 陣列，常說的「NumPy 的 GPU 版」多半指它 | MIT | 不採用。只能在 GPU 執行，CPU 版要另寫一份；還會多一套 CUDA 相依套件 |
| [Numba](https://numba.pydata.org/) | 把 Python 迴圈編譯成機器碼加速 CPU。GPU 部分現由 `numba-cuda` 提供 | BSD-2-Clause | CPU 部分可用。librosa 已經帶入，適合加速剩下的迴圈。GPU 核心要自己寫，不採用 |
| [Kornia](https://github.com/kornia/kornia) | 以 PyTorch 實作的影像處理 | Apache-2.0 | 暫不加入。需要的縮放、色彩轉換與濾波用 PyTorch 內建運算即可 |
| [JAX](https://docs.jax.dev/en/latest/installation.html) | 可編譯的 NumPy 式運算 | Apache-2.0 | 不採用。官方不支援原生 Windows 的 GPU |
| OpenCV CUDA | `cv2.cuda` 影像運算 | Apache-2.0 | 不採用。官方 pip 套件不含 CUDA，需要自行編譯 |
| Triton | 撰寫 GPU 核心，`torch.compile` 會用到 | MIT | 不依賴。官方只支援 Linux，推論先用一般執行模式 |
| TorchCodec | 把解碼後的畫面直接交給 PyTorch | BSD-3-Clause | 暫不採用。在同一程序內載入 FFmpeg 函式庫，而目前隨附的是 GPL 版 |

### 3.1 試算

在舊版映像的 PyTorch 2.6、4 個 CPU 核心下量測，只代表量級：

| 運算 | CPU | GPU |
|------|-----|-----|
| 640×360 畫面的 k-means，每張 | OpenCV 177 ms；PyTorch 100 ms | 18 ms |
| 單張 160×90 縮圖取平均 | 0.01 ms | 0.13 ms |
| 3000 個 768 維向量兩兩相似度 | 263 ms | 22 ms |
| ViT-B/16（與 SigLIP 2 Base 影像部分同級），每張 | 118 ms | 1.5 ms |
| MobileNetV3 主幹，640×384，每張 | 10 ms | 0.4 ms |

GPU 的 k-means 固定跑 20 輪，OpenCV 最多試 3 組起點，兩者工作量不完全相同。MobileNetV3 只是輕量卷積網路的參照，實際文字偵測模型還要另外量。

結論是 GPU 適合批次處理的模型與大量矩陣運算。逐張處理小縮圖時，搬資料的成本比計算本身還高。

### 3.2 各段計算的安排

| 計算 | 安排 |
|------|------|
| 模型推論與前處理（縮放、正規化、色彩順序） | GPU 版在 GPU 批次處理；CPU 版用 NumPy 前處理、ONNX Runtime 推論 |
| 語意向量相似度、歌詞與鏡頭的配對分數 | 一次算成矩陣。數量大時用 GPU，否則用 NumPy |
| 重複鏡頭比對 | 目前逐對呼叫 `np.corrcoef`，改成預先算好的矩陣。這一步在 CPU 上就夠快 |
| 亮度、對比、動作量、直方圖 | 留在 CPU，或在畫面已在 GPU 上時順便計算 |
| 輪廓、連通元件、文字框整理 | 留在 CPU，必要時用 Numba |
| 降級用的規則式文字檢查 | 留在 CPU，依第 5.1 節減少計算量 |
| 影片解碼 | 預設 CPU。GPU 解碼只列為選項，供 4K、HEVC 等實測有利的情況使用 |
| 排片與收斂的搜尋邏輯 | 留在 CPU |

### 3.3 CPU 版的推論引擎

2026-12-30 決定 CPU 版不安裝 PyTorch，改用 ONNX Runtime 執行同一批模型。

在 i7-12700 的 Docker 容器中比較 PyTorch 2.16 CPU 版與專案現用的 ONNX Runtime 1.26。每格為「4 條執行緒 / 2 條執行緒」，樣本少，只代表量級。

| 模型 | PyTorch | ONNX Runtime |
|------|---------|--------------|
| PP-OCRv6 small，640×384，每張 | 240 / 419 ms | 31 / 39 ms |
| PP-OCRv6 small，960×544，每張 | 501 / 928 ms | 60 / 90 ms |
| PP-OCRv6 tiny，640×384，每張 | 27 / 34 ms | 14 / 22 ms |
| TransNetV2，一集 22 分鐘 | 192 / 312 秒 | 188 / 327 秒 |
| SigLIP 2 Base 影像部分，每張 | 106 / 175 ms | 100 / 184 ms |
| Beat This! final0，4 分鐘的歌 | 4.3 / 7.7 秒 | 6.8 / 9.3 秒 |

- 文字偵測用 ONNX Runtime 快約 8 到 10 倍，兩邊輸出一致。PyTorch 改用 channels_last、批次推論或關閉 oneDNN 都沒有明顯改善。
- 以 2500 個鏡頭、每個鏡頭 5 張估算，文字偵測約需 6 分鐘；用 PyTorch 約 50 分鐘。
- PyTorch 會讓下載量在 Windows 增加 126 MiB、Linux 增加 213 MiB，另需 Transformers。Linux 安裝後約 1 GB、2 萬個檔案，光是匯入就多用約 200 MB 記憶體。
- PP-OCRv6 使用官方 ONNX 檔。改用 800×448 後，4 條執行緒每張約 44 ms，複核每個文字框另加約 9 ms。TransNetV2、Beat This! 與 SigLIP 2 已試轉成功，前兩者輸出與 PyTorch 一致。SigLIP 2 只試了結構，正式轉換後要再比對。

| 步驟 | CPU 版預設 |
|------|------------|
| 文字偵測 | 開啟 |
| Beat This! 拍點 | 開啟 |
| TransNetV2 | 關閉，可手動開啟。目前每集約 2.3 分鐘，TransNetV2 較慢 |
| SigLIP 2 | 關閉，可手動開啟，每個鏡頭 1 張。2500 個鏡頭約 4 到 8 分鐘 |
| 人物偵測、人聲分離、語音辨識 | 維持現有的 ONNX Runtime 與 CTranslate2 |

## 4. 新的分析流程

```text
音訊：人聲分離 → 拍點與下拍 → 段落 → 歌詞
影片：片頭片尾（多部同時讀取）
  每部影片
   第一次解碼：FFmpeg 輸出 48×27 畫面 → TransNetV2 → 切點
   第二次解碼：依時間順序取出各步驟需要的畫面
     ├─ CPU：亮度、對比、動作量、過場判斷、顏色特徵
     └─ 模型推論：文字偵測 → 語意向量與標籤 → 人物偵測（GPU 版批次執行）
   寫入 scenes.json 與語意向量檔
選鏡：語意配對 + 既有規則 → 收斂 → 合成
```

- 新增 `pipeline/frame_reader.py`，以獨立程序執行 FFmpeg，透過管線讀出縮小後的畫面。時間一律取自實際時間戳，可變幀率的影片先轉成固定幀率。
- 新增 `pipeline/video_analysis.py` 統籌一部影片的分析，`runner.py` 與 `mcp_tools.py` 共用。現在 `mcp_tools.py` 呼叫 `describe_scenes()` 時沒有傳入設定，一併修正。
- 解碼與推論重疊進行。中間佇列限制長度，避免整部影片的畫面堆在記憶體。
- 先判斷過場再做文字檢查。過場鏡頭反正會被丟棄。
- 同一時間只由一個推論執行緒使用 GPU，取代現在多條執行緒搶同一把鎖。
- 音訊分析與片頭片尾偵測可以同時進行。下一部影片的第一次解碼也可以提前開始。
- 各步驟仍分開記錄耗時。共用的解碼時間另記為 `decode`。
- 原有的 `detect_scenes()`、`score_scenes()`、`describe_scenes()`、`score_characters()` 保留，供降級與單獨呼叫。

## 5. 各步驟的模型選擇

### 5.1 評估畫面品質

**文字檢查**改用 [PP-OCRv6](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det_safetensors) small 文字偵測模型找出文字位置，再用 [PP-OCRv6 small 辨識模型](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_onnx)複核。官方提供可由 Transformers 以 PyTorch 載入的權重與 ONNX 檔。

| 候選 | 大小 | 官方平均分數 | 用途 |
|------|------|--------------|------|
| PP-OCRv6 small 偵測 | 9 MiB | 84.1 | **採用** |
| PP-OCRv6 small 辨識 | 20 MiB | — | **採用**，複核文字框 |
| PP-OCRv6 medium 偵測 | 84 MiB（ONNX 59 MiB） | 86.2 | 不採用。結果相近，CPU 慢約 5 倍 |
| PP-OCRv6 tiny 偵測 | 2 MiB | 80.6 | 低階 CPU 備案 |
| PP-OCRv5 mobile 偵測 | 14 MiB | 75.2 | v6 無法順利載入時的備案 |

- 兩版都用官方 ONNX 檔，由 ONNX Runtime 執行。GPU 版本來就保留 onnxruntime-gpu，實測兩者在 GPU 上速度相近；退回 CPU 時 ONNX Runtime 快約 8 倍，兩版的判斷結果也一致。後處理自行撰寫，不安裝整套 PaddleOCR。
- 標準沿用 [10 剪輯文本說明](10-edit-habit-spec.md) 第 2.3 節：會和字幕搶位置的大字、招牌、海報、標語與遊戲介面要避開，遠處的小字可以放行。量化規則見第 5.1.1 節。
- 固定出現在角落的台標另外辨識並忽略，否則整部影片都會被排除。
- 每個鏡頭取樣數由 7 張起測，比較 3 到 5 張的差異。長鏡頭改依秒數取樣。
- 保存每個取樣時間的分數。排片時直接查表，不再重新讀片。
- `text_score`、`has_text` 欄位保留，另記 `text_method`。`TEXT_CHECK_VERSION` 加一。
- 若模型漏掉現有規則專門處理的類型（例如高度風格化的標題字），只補回少數便宜的規則。

**降級路徑**保留 `textcheck.py`，並做以下調整：

1. 規則已命中最高分時立即結束，結果不變。
2. 同一張畫面的灰階與 HSV 只轉換一次，`_busy_rows` 改用陣列運算，結果不變。
3. k-means 改用抽樣像素，`_quant_plates` 略過像素太少的顏色。這兩項可能改變結果，需通過比對。
4. 排片重查時先縮到 1280 寬。

**畫面品質分數**先保留現有的亮度、對比與清晰度計算，成本很低。之後可用第 5.3 節的語意向量加上構圖與清晰度的輔助分數，不另外引入美學評分模型。

#### 5.1.1 文字框複核與小字放寬標準

2026-12-31 定案。以下比例都以畫面為準，量測方式固定為：輸入 800×448，沿用官方後處理（像素門檻 0.2、文字框門檻 0.45、外擴 1.4）。字高指外擴後文字框的短邊，直排文字也適用。

**複核。** 只做偵測時，動畫的臉、頭髮與花紋常被框成文字。每張畫面取面積最大的 12 個文字框送進辨識模型，直排文字另外切成方塊橫排再試一次。符合下列任一條件才算文字：

| 辨識出的字數 | 條件 |
|--------------|------|
| 3 字以上 | 辨識信心 0.75 以上；或 4 字以上、信心 0.65 以上且偵測信心 0.85 以上 |
| 2 字 | 辨識信心 0.85 以上 |
| 1 字 | 辨識信心 0.95 以上、偵測信心 0.85 以上，且字高至少 10% |

字高超過畫面 80% 的框一律捨棄。辨識出的內容只在判斷當下使用，不寫入分析結果，也不傳給 LLM。

**放行與避開。** 一張畫面的文字必須同時符合下表全部條件才放行，任一項不符就避開。

| 項目 | 放行條件 | 擋下的類型 |
|------|----------|------------|
| 字高 | 每個框都小於畫面高度的 6% | 大字、招牌、衣服標語 |
| 總面積 | 小於畫面的 1.5% | 海報、聊天訊息 |
| 數量 | 最多 3 處 | 介面、菜單、名單 |
| 單行寬度 | 小於畫面寬度的 25% | 跑馬燈、燒錄字幕 |
| 字幕區 | 落在字幕區內的文字面積小於畫面的 0.3% | 和歌詞重疊的小字 |
| 內容 | 不含工作人員名單用語 | 少量的製作名單 |

- 字幕區為水平 15% 到 85%、垂直 78% 到 95%，涵蓋預設字幕與上方的標音。使用者移動字幕時，排片階段依實際位置重算這一項，因此每個取樣要保存通過複核的文字框。
- 名單用語包括「監督、制作、製作、作画、撮影、美術、編集、音響、脚本、キャラクターデザイン、プロデューサ、アニメーション、原画、演出、絵コンテ、委員会、director、producer、dubbing」等，正式清單在第 3 階段整理。
- 放行的小字在選鏡時小幅扣分，條件相近時優先選完全沒有文字的鏡頭。
- 同一鏡頭有 2 張以上取樣應避開，或任一張的文字明顯超標（字高 10% 以上、總面積 3% 以上或屬於名單），整個鏡頭標為 `has_text`。只有一張輕微超標時，排片查表避開該時段即可。
- 作品標題字卡這次不另外放行，仍由使用者手動選用。

**依據。**

- 預設字幕（字級 72）用同一套方法量出的字高約 7% 到 8.5%，一行約占畫面 2.4% 到 4%。參考樣片下方歌詞的字高中位數約 10%。6% 約為預設字幕的四分之三，1.5% 小於一行歌詞。
- 從 4 部動畫、11 集抽出 1049 張畫面。只做偵測時 621 張有文字框，複核後剩 326 張，其中 19 張放行、307 張避開。
- 去掉每集前後各 20% 後剩 623 張，避開 136 張（22%）。字高門檻在 5% 到 8% 之間移動，全部樣本只差約 16 張，因為多數文字畫面本來就有大字或成片的文字。
- 從這 623 張隨機抽 120 張比較：現行規則避開 39 張，新規則避開 25 張。只有現行規則避開的 32 張，抽看 20 張大多沒有文字；只有新規則避開的 18 張，抽看 16 張有 15 張確有文字。
- 參考樣片中找到的幾處背景小字約 3% 到 6.5%，例如公車方向牌、書架標示與還書箱告示。樣片燒有歌詞且例子少，只作輔助參考。
- 範例在 `temp/analysis-eval/text/`。這批樣本沒有完整人工標記，第 3 階段以第 8.1 節的標記資料驗收，門檻可在字高 5% 到 7%、面積 1% 到 2% 內微調。

### 5.2 偵測場景

採用 [TransNetV2](https://github.com/soCzech/TransNetV2)。模型讀入 48×27 的 RGB 畫面，每次 100 幀、前進 50 幀，輸出每一幀的切換機率。

- 把官方 `inference-pytorch` 的模型程式收進 `pipeline/models/transnetv2.py`，保留 MIT 聲明。不使用會帶入 pandas 的第三方套件。
- 官方只提供 TensorFlow 權重。在開發環境一次性轉成 safetensors，比對輸出一致後，放在本專案的發佈位置供下載。使用者端不需要 TensorFlow。
- 只分析片頭片尾之間的範圍。現有的預留介面沒有接收這個範圍，要補上。
- 用單幀輸出找硬切，用區段輸出找漸變轉場，再交給現有的最短長度、尾端修剪與漸變處理。這段邏輯從 `_histogram_scenes()` 抽出共用。
- 輸出已精確到幀，不需要再逐一精修切點。
- 動畫常見的閃光與快速作畫容易誤切，門檻從 0.5 起調，必要時沿用現有的閃光排除。
- `scene_method` 記為 `transnet`。不提高 `SCENE_DETECTION_VERSION`，避免舊專案重新渲染時被舊方法重切。
- CPU 上比現有方法慢，CPU 版預設沿用現有方法，使用者可手動開啟。

### 5.3 描述鏡頭內容

| 方案 | 能做什麼 | 成本 | 決定 |
|------|----------|------|------|
| [SigLIP 2 Base](https://huggingface.co/google/siglip2-base-patch16-224) | 產生畫面向量、比對預設標籤、直接比對多語歌詞 | 權重 1.4 GiB（FP32），影像部分約四分之一 | **主要方案** |
| OpenAI CLIP、LAION CLIP | 類似，以英文為主 | 約 0.6 GiB | 備案。模型卡把任何部署用途列為範圍外 |
| WD Tagger v3 | 細緻的動畫標籤 | 361 MiB | 暫不採用。以 Danbooru 圖庫訓練，標籤含大量成人內容，需另外過濾 |
| 視覺語言模型 | 自由文字描述 | 每個鏡頭都要生成文字，權重數 GiB | 這一版不提供，見第 5.4 節 |

做法：

- 每個鏡頭取 1 到 3 張畫面，平均成一個向量。比較固定 224 與保留長寬比的 naflex 版本。
- 建立固定標籤表，涵蓋景別、場景（天空、海邊、教室、街道、夜晚）、動作（奔跑、戰鬥、擁抱）、情緒與人數。標籤的文字向量預先算好隨程式提供。
- `shot_scale` 與 `mood` 沿用現有的值域，讓既有選鏡規則繼續運作。新增 `tags`，`caption` 由標籤組成，`caption_source` 記為 `siglip`。
- `motion` 與 `static` 仍由畫面差異計算，因為單張畫面看不出動作。
- 向量以 FP16 存在 `work/embeddings/`，`scenes.json` 只記索引與模型識別。現有的 `vector` 欄位不變。
- 有人物的判斷可輔助角色評分。

接入選鏡：

- 歌詞配對：用文字編碼器把每句歌詞轉成向量，與鏡頭向量比對。分數先在同一份工作內標準化，再以可調權重加入 `_lyric_scene_bonus`。
- 連續與對比：`_vector_bonus` 與 `refine.py` 混用語意相似度，權重另外設定。
- 重複判斷：先只作為輔助條件。`edit_schema.py` 驗證時也會檢查重複，貿然收緊會讓既有剪輯表驗證失敗。
- LLM 導演會自動讀到更具體的 `caption`，另可附上 `tags`。
- `planner.py` 與 `project_edit.py` 各有一套評分，兩邊都要接上。
- 新舊分析結果混在同一份工作時，缺少向量的比較退回舊算法。

CPU 版每張約 0.1 到 0.18 秒，2500 個鏡頭約需 4 到 8 分鐘。預設只在 GPU 版開啟，CPU 版可由使用者手動開啟，並限制每個鏡頭 1 張。

### 5.4 視覺語言模型

2026-12-31 決定 `v5.0.0` 不提供視覺語言模型，也不預留下載入口。鏡頭描述由 SigLIP 2 的標籤與向量負責。

- 自由文字描述只有在使用者設定了 LLM 金鑰時才會影響選鏡。預設的規則式選鏡讀的是景別、情緒與動作量，之後再加上 SigLIP 2 的向量相似度，不讀 `caption`。
- 成本高。Qwen3.5-2B 約 4.3 GiB、Qwen3-VL-2B-Instruct 約 4.0 GiB、Qwen3.5-0.8B 約 1.6 GiB，每個鏡頭都要逐字生成。
- 顯存不足。GPU 版的門檻是 6 GB，開發機的 8 GB 顯示卡在量測時已被其他程式占用約 4.7 GB，2B 等級的模型放不下。
- 這次的主要目標是縮短分析時間，加入生成式描述會抵銷部分成果。

`v5.0.0` 發佈後，若第 5 階段的歌詞配對或盲測顯示 SigLIP 2 不足，且使用者確實需要 LLM 導演讀到更細的描述，再另行評估。屆時沿用以下限制：只提供給 GPU 版、預設關閉、按需下載並先顯示大小、只描述少量候選鏡頭、執行前卸載其他模型。候選為 [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-2B)、Qwen3-VL 或當時更新的同等模型。畫面不送到雲端服務；若要支援，必須由使用者明確同意。

### 5.5 其他步驟

| 步驟 | 現況 | 規劃 |
|------|------|------|
| 拍點 | librosa；Beat This! 介面寫死 CPU 且會自行下載 | 改用 [Beat This!](https://github.com/CPJKU/beat_this) `final0`（78 MB），GPU 版與 CPU 版都預設開啟，權重經共用下載機制取得。保存下拍供小節對齊。torchaudio 已進入維護階段，目前最新為 2.11，因此不安裝 torchaudio，收錄推論程式並改寫前處理 |
| 歌曲段落 | 能量與人聲規則；SongFormer 只有預留 | 維持規則，改用 Beat This! 的下拍對齊邊界。SongFormer 依賴的 MuQ 權重限非商業使用；All-In-One 依賴 Demucs，Windows 上還要自行編譯 NATTEN |
| 人物偵測 | YOLOX-Nano ONNX | 兩版都沿用同一個 ONNX 檔，保住已驗證的準確度。GPU 版改用 onnxruntime-gpu 1.32。更換模型（RT-DETRv2 R18、RF-DETR Nano）不在這一版範圍 |
| 人聲分離 | UVR MDX-Net ONNX | 兩版都沿用同一個 ONNX 檔，繼續從上游下載。GPU 版改用 onnxruntime-gpu 1.32。不自行轉存，因為權重沒有單獨寫明的授權 |
| 語音辨識與對齊 | faster-whisper（CTranslate2） | 沿用 faster-whisper 與 base 模型。GPU 版改在 CPU 上以 float32 執行，CPU 版維持 int8。依據見第 6.1 節 |
| 片頭片尾 | 逐部讀取並比對直方圖 | 多部同時讀取。之後可試用語意向量比對共用片段 |
| 合成與編碼 | FFmpeg CPU 編碼 | 不在本次範圍 |

## 6. 執行環境與發佈

### 6.1 CUDA 版本

2026-12-31 決定採用 **CUDA 13.2 與 PyTorch 2.16**（cu132，PyPI 的預設版本），開發與發佈都用這一套，不做 CUDA 12 過渡版。目前的 GPU 版使用 CUDA 12.9。

| 方案 | 內容 | 評估 |
|------|------|------|
| **A. CUDA 13.2（採用）** | PyTorch 2.16 cu132，搭配 onnxruntime-gpu 1.32 | 可持續升級，支援 RTX 50 系列。驅動門檻由 550 提高到 580。語音辨識改用 CPU |
| B. CUDA 12.6 | PyTorch 2.14.1 cu126，與 CTranslate2、ONNX Runtime 共用 | 不採用。PyTorch 從 2.15 起[停止發佈 CUDA 12 套件](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)；cu126 不支援 RTX 50 系列；Windows 版單一套件約 2.4 GiB |

**支援範圍。** cu132 支援運算能力 7.5 以上，與現行門檻相同，不會少支援任何顯示卡。`assess.go` 的 `minDriver` 由 550 改為 580。

**實測。** 在 RTX 3060 Ti、驅動 591.74 的 Docker 容器中，PyTorch 2.16、Transformers 5.27 與 onnxruntime-gpu 1.32 可在同一程序共用 CUDA 13。PP-OCRv6 兩邊輸出最大差異小於 0.001；TransNetV2 一集約 10 秒，SigLIP 2 每張約 2 毫秒（兩者只測結構）。YOLOX 與 UVR 的輸出和 CPU 版相關係數都在 0.99999 以上。量測時有其他程式使用 GPU，耗時只代表量級。Windows 版的實測見第 11.5 節。

**既有 ONNX 模型。** 保留 onnxruntime-gpu，多下載約 150 到 300 MiB。用 onnx2torch 把兩個模型轉成 PyTorch 也試過，輸出一致，但該工具 2024 年後沒有更新，自行轉存 UVR 又有授權疑慮，因此不採用。

**語音辨識。** CTranslate2 4.9.5 在 CUDA 13 環境會回報有 GPU，實際執行時因缺少 CUDA 12 的 cuBLAS 而失敗。[5.0 路線圖](https://github.com/OpenNMT/CTranslate2/issues/2219)也寫明官方套件繼續使用 CUDA 12.8。以 `temp/replace/` 的 5 首日文歌（平均 4.3 分鐘）比較 base 模型，CPU 使用 4 條執行緒：

| 方式 | 辨識加對齊 | 調整後錯誤率 | 對齊中位誤差 | 誤差 1 秒內 |
|------|------------|--------------|--------------|-------------|
| GPU float16（現行） | 9 秒 | 40.1% | 0.60 秒 | 69.7% |
| **CPU float32（採用）** | 35 秒 | 40.9% | 0.60 秒 | 68.5% |
| CPU int8 | 22 秒 | 57.6% | 1.08 秒 | 65.3% |
| GPU int8_float16 | 11 秒 | 45.5% | 0.71 秒 | 68.8% |

- CPU float32 的錯誤率只增加 0.8 個百分點，符合第 8.2 節的 3 個百分點上限。每首歌多約 26 秒，相對整批分析節省的時間很小，而且可以和影片分析同時進行。
- CPU int8 在其中一首大量重複輸出，其餘 4 首平均也高約 4 個百分點，因此 GPU 版不用 int8。CPU 版是否跟進另案評估。
- 不另外附上 CUDA 12 的 cuBLAS（約 530 到 550 MiB），不採用非官方的 CTranslate2 分支，也不在這一版重寫成 Transformers 版 Whisper。日後官方 CTranslate2 提供 CUDA 13 套件，或開放較大的語音模型時，再評估搬回 GPU。

**實作要點。**

- `Recognizer` 在 CUDA 13 環境直接使用 CPU，不嘗試 GPU，也不顯示降級警告。`core/machine.py` 的 `SPEECH_MODELS` 補上 float32 的記憶體用量。
- `inference.py` 寫死的 CUDA 12 函式庫名稱與搜尋路徑改為 CUDA 13。Linux 需另外安裝 `nvidia-curand`，供 onnxruntime-gpu 使用。
- PyPI 上的 Windows 版 PyTorch 只有 CPU 版，`build_release.py` 要能從 `download.pytorch.org/whl/cu132` 解析並鎖定套件。
- 更新時 `update.go` 會沿用原本的 runtime 種類。新版清單提高 `min_launcher`，由新的啟動程式重新檢查驅動；驅動低於 580 時改裝 CPU 版並說明原因。
- 第 2 階段若有更新的 PyTorch，可改用當時 PyPI 預設的 CUDA 13.x 版本，前提是 onnxruntime-gpu 能共用同一套函式庫。

### 6.2 體積

- `runtime-cpu` 約 300 到 360 MiB，不安裝 PyTorch，體積大致不變。
- GPU 相關套件的下載量估計在 Windows 由 1.7 GiB 增為約 2.3 GiB，在 Linux 由 1.8 GiB 增為約 3.2 GiB。Linux 多出的部分主要是 Triton、NCCL 與 NVSHMEM（合計約 0.7 GiB）。第 2 階段確認這些單機推論用不到的套件能否略過，並記錄實際大小。
- 安裝時只下載預設開啟的小型模型。GPU 版為文字偵測與複核、TransNetV2、Beat This!，約增加 135 MiB；CPU 版為文字偵測與複核、Beat This!，約增加 105 MiB。現有模型照舊，SigLIP 2 在首次使用時下載。
- 目前 `install.go` 的 `choose` 只有一份共用的 `models` 元件，要改成依 runtime 種類選擇。
- 同一模型會有 PyTorch 與 ONNX 兩種格式，各自記錄雜湊。
- SigLIP 2 自行轉存為 FP16，影像部分約 180 MiB、文字部分約 540 MiB，合計約為官方檔（1.4 GiB）的一半。兩部分分開存放。
- 相依套件集中一次更換，避免使用者連續重新下載整個 runtime。

### 6.3 共用推論模組

擴充 `pipeline/inference.py`，提供統一的模型介面，底下分成 PyTorch（`pipeline/torch_runtime.py`）與 ONNX Runtime 兩種後端。前處理、後處理與計分共用。

- CPU 版只用 ONNX Runtime。GPU 版以 PyTorch 執行 TransNetV2、SigLIP 2 與 Beat This!，顯存不足或使用者關閉 GPU 時改以 PyTorch 在 CPU 上執行。
- 以 ONNX Runtime 執行的模型（PP-OCRv6、YOLOX、UVR）沿用現在的降級方式。
- ONNX 檔在開發環境轉換，用固定輸入比對兩邊輸出。轉換工具不安裝到使用者端。

- 延後匯入 PyTorch，不拖慢後端啟動。沒有 PyTorch 時其他模組仍可匯入。
- 統一選擇裝置、執行緒數與精度。GPU 使用 FP16 或 BF16 與 `torch.inference_mode()`。
- 依剩餘顯存決定批次大小。顯存不足時先減半批次，再退回 CPU。
- 以 `torch.cuda.set_per_process_memory_fraction` 限制用量，階段結束後釋放模型。
- 每批之間檢查取消。
- `ModelSpec` 支援多檔案模型，記錄固定版本網址、SHA-256、授權與所需顯存。
- 同一份工作中途降級時記錄原因，並讓使用者看得到。

### 6.4 安全與隔離

- 權重優先使用 safetensors。必須讀 `.pth`、`.ckpt` 時限定 `torch.load(weights_only=True)`，並先驗證 SHA-256。
- 不啟用 `trust_remote_code`，不執行模型庫附帶的程式碼。
- 只從本機已驗證的目錄載入，設定 `HF_HUB_OFFLINE=1` 與 `HF_HUB_DISABLE_TELEMETRY=1`，並關閉 Transformers `kernels` 的線上載入。
- `TORCH_HOME` 指向 `userdata/cache`。
- 鏡頭描述只當純文字顯示與傳遞。文字複核辨識出的內容不保存、不外傳。

### 6.5 設定與相容

- `features` 下的各項改為 `auto`、`on`、`off`。沿用 `transnet`、`beat_this` 名稱，舊的布林值仍可讀取。`auto` 依裝置與資源決定。
- 現有 `.env` 與 API 的 `enable_yolo`、`enable_demucs` 不變。
- 新欄位都是選填，舊版程式會忽略，因此預期不必提高 `DATA_SCHEMA`。發佈前以回復測試確認。
- 已完成的分析不自動重算。需要時由使用者主動重新分析。
- `pyproject.toml` 的 Python 需求由 3.9 提高到 3.11，與實際環境一致。

### 6.6 自行轉換權重的存放位置

2026-12-31 決定放在本專案 `hesnon1220/video_analyze` 專用的 GitHub Release，標籤為 `models-1`。

| 模型 | 來源 |
|------|------|
| PP-OCRv6 偵測與辨識 | 官方 Hugging Face，固定 commit |
| YOLOX-Nano、UVR、Whisper | 維持現有的上游來源 |
| TransNetV2 | `models-1`。官方只有 TensorFlow 權重 |
| Beat This! | `models-1`。官方權重是 `.ckpt`，放在作者的雲端空間 |
| SigLIP 2 | `models-1`。拆成影像與文字兩部分並轉為 FP16 |

| 方案 | 評估 |
|------|------|
| **專用 GitHub Release（採用）** | 不必新增帳號或主機，沿用現有的發佈工具。單檔須小於 2 GiB，每個 Release 最多 1000 個檔案，總量與流量不限。最大的檔案約 540 MiB |
| 附在每個程式版本的 Release | 不採用。每版都要重傳，或讓新版依賴某個舊版 |
| 另開 Hugging Face 儲存庫 | 不採用。多一個帳號與上傳憑證要管理 |
| Git LFS | 不採用。有流量與儲存配額 |

規則：

- 比照 `updates`，以 `--prerelease --latest=false` 建立，不列入 `updates.json`。`models-N` 不符合 `v<版本>` 格式，不會觸發發佈流程。
- 網址固定為 `https://github.com/hesnon1220/video_analyze/releases/download/models-N/<檔名>`，SHA-256 寫在程式與簽署過的清單中。
- 發佈後不覆蓋、不刪除檔案。模型有變動時另開 `models-2`，只放新增或變更的檔案，舊的繼續保留給舊版程式。不開啟整個儲存庫的不可變 Release 設定，因為 `updates` 需要覆蓋檔案。
- 每個 Release 附上各模型的授權全文、`NOTICE`、來源與版本、修改說明及 `SHA256SUMS`。只放授權明確允許再散佈的權重，YOLOX 與 UVR 不放。
- 轉換腳本放在 `packaging/models/`，記錄來源 commit、工具版本與輸出比對結果。權重檔本身不進 Git。
- 首次使用才下載的模型，下載根網址可由設定覆寫。日後若把儲存庫改為私人並改用更新閘道，把同一批檔案放到閘道的 `models-N/` 目錄即可。
- 下載失敗時該步驟走降級路徑，不中斷工作。
- HTTPS 優先使用隨附的 `certifi` 根憑證，驗證失敗才改用系統憑證庫，讓會檢查 HTTPS 的公司網路仍可下載。連線中斷或伺服器暫時錯誤時最多再試兩次，並從中斷處接續。

### 6.7 發佈版本

2026-12-31 決定以 **`v5.0.0`** 發佈。`v4.0.0` 維持為第一個桌面正式版，不等待這項工作。

- 依 [20 桌面可執行版與自動更新規劃](20-desktop-distribution.md) 第 5.1 節，正式版使用者只在新的大版本自動更新。若定為 `v4.1.0`，既有使用者必須手動安裝。
- 這次會更換整個 GPU runtime、提高驅動門檻，並改變分析結果與選鏡方式，規模符合大版本。
- 併入 `v4.0.0` 會讓桌面版正式發佈多等七個開發階段，也會把兩批變更混在同一次試用。

安排：

- 第 1 階段的讀取流程與規則加速不需要新套件，可先併入 `v4.x`。
- 第 2 階段以後的內容留在 `feat/gpu-analysis`，`v4.0.0` 發佈後才合併。
- 預覽版使用 `v5.0.0-alpha.N` 與 `v5.0.0-beta.N`，在 `v4.0.0` 之後才發佈，否則 `v4.0.0-alpha` 的使用者會直接被更新過來。
- 資料格式仍以相容為目標，能不提高 `DATA_SCHEMA` 就不提高，讓使用者可以直接回復到 4.x。
- 更新說明要寫出驅動需求與下載大小。

## 7. 授權

### 7.1 採用原則

1. 程式碼與權重分開確認，兩者都要有明確授權。模型內部用到的其他骨幹模型也要檢查。
2. 可採用：MIT、BSD、Apache-2.0、ISC、zlib。CC-BY-4.0 權重可用，但要標註作者。
3. 不採用：非商業（NC）、僅限研究、AGPL、GPL 程序內元件、沒有授權標示、需登入同意的自訂條款。
4. 先前對 YOLOX 與 UVR 權重「未單獨寫明時先直接使用」的例外，不延伸到新模型。
5. 每個模型在 `packaging/licenses/README.md` 記錄來源、版本、雜湊、授權依據與全文。Apache-2.0 另保留 `NOTICE`。
6. 收錄第三方程式碼時保留原始著作權聲明，並在檔頭註明出處。

### 7.2 候選清單

| 項目 | 程式碼 | 權重 | 結論 |
|------|--------|------|------|
| PyTorch、torchvision | BSD 類為主 | — | 採用 |
| Transformers、safetensors | Apache-2.0 | — | 採用 |
| TransNetV2 | MIT | 權重放在同一個 MIT 儲存庫，未另外聲明 | 採用。2026-12-31 查過議題區，沒有授權方面的補充說明 |
| PP-OCRv5、PP-OCRv6 偵測，PP-OCRv6 辨識 | Apache-2.0 | Apache-2.0 | 採用 |
| onnxruntime-gpu 1.32 | MIT | — | 採用 |
| SigLIP 2 | Apache-2.0 | Apache-2.0 | 採用 |
| Beat This! | MIT | MIT，作者明寫涵蓋權重 | 採用。作者提醒部分訓練資料有版權，由使用者自行評估 |
| RF-DETR Nano 到 Large | Apache-2.0 | Apache-2.0 | 這一版不用。XL、2XL 等為另一套 PML 授權 |
| RT-DETRv2 | Apache-2.0 | Apache-2.0 | 這一版不用 |
| Qwen3.5、Qwen3-VL | Apache-2.0 | Apache-2.0 | 這一版不用，日後評估時再確認 |
| Whisper（Transformers 版） | MIT | 模型卡標示 Apache-2.0 | 這一版不用 |
| OpenAI CLIP、LAION CLIP | MIT | MIT；OpenAI 在 Hugging Face 的版本未標示 | 備案 |
| timm、OpenCLIP | Apache-2.0、MIT | 各模型不同 | 需要時逐一確認 |

### 7.3 排除項目

| 項目 | 原因 |
|------|------|
| Ultralytics YOLO（v8、11、26） | AGPL-3.0 |
| deepghs 動畫人物與臉部偵測 | 標示 MIT，但其 `.pt` 權重通常由 Ultralytics 訓練。確認訓練工具前不採用 |
| SongFormer | 程式碼 CC-BY-4.0，但依賴的 [MuQ](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter) 權重為 CC-BY-NC 4.0 |
| All-In-One | 本身 MIT，但依賴權重授權不明的 Demucs |
| madmom 預訓練模型 | CC-BY-NC-SA 4.0。Beat This! 預設不需要它，維持關閉 DBN 後處理 |
| OmniShotCut | 程式碼為自訂的 MITNC 授權，排除特定對象 |
| Apple MobileCLIP | 僅限研究 |
| Qwen2.5-VL-3B | 僅限研究。同一系列不同大小的授權可能不同 |
| Gemma 3 及更早版本 | 自訂條款且需同意 |
| DINOv3 | 自訂授權且需申請 |
| IQA-PyTorch（pyiqa） | PolyForm Noncommercial |
| Aesthetic Predictor v2.5 | AGPL-3.0 |
| 社群轉存的 ONNX、GGUF 權重 | 來源與轉換過程難以確認，改用官方檔案或從官方來源自行轉換 |

模型授權不改變使用者素材的著作權狀態。首次啟動時提醒只使用有權使用的素材，這項仍列在桌面版後續工作。

## 8. 開發階段

每個階段通過驗收才往下。下列門檻是初始值，第 0 階段量完基準後可以調整，並記錄原因。

| 階段 | 內容 | 驗收條件 |
|------|------|----------|
| 0. 基準與技術驗證 | 建立標記資料與效能量測腳本；在 Windows 上確認 CUDA 13.2 環境。CUDA 版本已決定 | 基準數據寫回本文件；Windows 上 PyTorch 與 ONNX Runtime 都能使用 GPU |
| 1. 讀取流程與規則加速 | 共用解碼、實際時間戳、`textcheck.py` 加速、排片重查快取、片頭片尾平行化 | 時間戳誤差不超過 1 幀；不改變結果的最佳化輸出一致；整體分析時間下降 |
| 2. 推論基礎 | 相依套件、共用推論模組與兩種後端、轉換腳本、多檔下載、資源上限、自檢、打包與啟動程式調整 | Windows、Linux、Docker 都能執行；CPU 版不含 PyTorch；ONNX 與 PyTorch 輸出一致；環境隔離檢查通過 |
| 3. 文字偵測 | 偵測與複核、第 5.1.1 節的規則、排片查表 | F1 高於現行規則；GPU 上畫面品質階段縮短 80% 以上，CPU 版明顯快於現行 |
| 4. TransNetV2 | 權重轉換、後處理、動畫門檻 | 切點 F1 不低於現行，且漏切減少；GPU 上耗時不高於現行 |
| 5. SigLIP 2 與選鏡 | 向量、標籤、歌詞配對、連續性 | 景別正確率高於現行；維護者盲測偏好新版或持平 |
| 6. 拍點與既有模型 | Beat This!；GPU 版的人物偵測、人聲分離改用新版 ONNX Runtime，語音辨識改用 CPU float32 | 拍點經人工抽查不差於 librosa；既有模型符合第 8.2 節 |
| 7. 整合與發佈 | 設定介面、授權掃描、完整回歸、文件，發佈 `models-1` 與 `v5.0.0` | 第 8.3 節全部通過 |

第 1 階段不需要 PyTorch，可以先合併到 `v4.x` 發佈，讓使用者早點受益。`models-1` 的內容在各模型定案後備妥，最晚於第一個 `v5.0.0` 預覽版之前公開。

### 8.1 測試資料

素材與標記放在 Git 以外的 `temp/analysis-eval/`。

- 至少 4 部不同畫風的動畫，包含 `temp/replace/` 與先前測試用過的作品。
- 文字：至少 400 張，標記「應避開」「可接受的小字」「無文字」。
- 切鏡：至少 30 分鐘，標記硬切、漸變與閃光。
- 描述：至少 300 個鏡頭，標記景別與主要內容；另備 50 組歌詞與候選鏡頭供人工排序。
- 效能：固定一集完整動畫與一首歌。另備可變幀率、HEVC 10-bit、直式影片。
- 調整門檻與驗收使用不同作品。

### 8.2 既有模型的回歸

只適用 GPU 版。

- 人物偵測：輸出框應與現行版本一致。
- 人聲分離：與現有輸出的相關係數達 0.99 以上。
- 語音辨識：沿用 [20 桌面可執行版與自動更新規劃](20-desktop-distribution.md) 第 11.1 節的標準，調整後錯誤率平均增加不超過 3 個百分點，對齊誤差不明顯變大。

### 8.3 發佈前檢查

- 後端、前端與啟動程式測試通過。新增的單元測試以假模型執行，不需下載權重。
- 真實模型在 CPU 版與 GPU 版各跑一次，包含 GPU 版關閉 GPU 的情況。
- 關閉 GPU、缺少權重、權重損毀、顯存不足、中途取消都能正常收尾或降級。
- 舊專案可以開啟、編輯與重新渲染。
- 從 `v4.x` 升級與回復都成功，包含驅動低於 580 時改裝 CPU 版。
- 相依套件授權掃描沒有新的 GPL、AGPL 或非商業元件。
- 記錄各階段耗時、峰值記憶體、顯存與下載大小。目標是 GPU 版整集分析時間降到現行的三分之一以下。

## 9. 預計修改的檔案

路徑相對於 `main/src/auto_amv/`，另有標明者除外。

| 範圍 | 檔案 |
|------|------|
| 新增 | `pipeline/frame_reader.py`、`torch_runtime.py`、`video_analysis.py`、`text_detect.py`、`shot_model.py`、`semantic.py`、`embeddings.py`、`beats.py`、`pipeline/models/` |
| 分析流程 | `pipeline/runner.py`、`mcp_tools.py`、`features.py`、`textcheck.py`、`scene_detector.py`、`captions.py`、`detection.py`、`oped.py`、`probe.py` |
| 音訊 | `pipeline/rhythm.py`、`structure.py`、`stems.py`、`mdx.py`、`auto_lyrics_audio.py` |
| 選鏡 | `pipeline/planner.py`、`project_edit.py`、`refine.py`、`fit_score.py`、`similarity.py`、`director.py`、`llm_agent.py` |
| 基礎設施 | `pipeline/inference.py`、`capabilities.py`、`core/machine.py`、`resources.py`、`settings.py`、`runtime_config.py`、`jobs/worker.py`、`cli.py` |
| 桌面版 | `desktop/preflight.py`、`launcher.py` |
| 介面 | `api/analysis.py`、`api/projects.py`、`frontend/src/App.tsx`、`SettingsPage.tsx`、`api.ts` |
| 相依與打包 | `main/requirements*.txt`、`main/install_requirements.py`、`main/pyproject.toml`、`develop/backend.Dockerfile`、`packaging/build_release.py`、`build_prototype.py`、`gpu_check.py`、`audit_isolation.py`、`locks/`、`models/`（轉換腳本）、`launcher/assess.go`、`install.go`、`update.go` |
| 文件 | `README.md`、`models/README.md`、`packaging/licenses/README.md`、本目錄 04、06、07、08、15、20、21 |

## 10. 決策紀錄

| 事項 | 決定 | 日期 | 依據 |
|------|------|------|------|
| CPU 版的推論引擎 | 不安裝 PyTorch，使用 ONNX Runtime | 2026-12-30 | 第 3.3 節 |
| CUDA 版本 | CUDA 13.2 與 PyTorch 2.16。既有 ONNX 模型用 onnxruntime-gpu 1.32，語音辨識改用 CPU float32 | 2026-12-31 | 第 6.1 節 |
| 自行轉換的權重放在哪裡 | 本專案專用的 GitHub Release `models-1` | 2026-12-31 | 第 6.6 節 |
| 背景小字放寬到什麼程度 | 字高小於 6%、總面積小於 1.5%、最多 3 處，且不落在字幕區、不是製作名單 | 2026-12-31 | 第 5.1.1 節 |
| 是否提供選配視覺語言模型 | 這一版不提供 | 2026-12-31 | 第 5.4 節 |
| 發佈版本號 | `v5.0.0`。原定在 `v4.0.0` 之後，同日改為直接發佈 `v5.0.0-alpha.1` | 2026-12-31 | 第 6.7、11.8 節 |

目前沒有待決定事項。規劃階段的實測腳本與範例在 `temp/analysis-eval/`，實作階段的在 `temp/v5/`。

## 11. 實作與測試結果

2026-12-31 完成。測試環境為 i7-12700、RTX 3060 Ti 8 GB、NVIDIA 驅動 591.74。開發用的套件都裝在 Docker 容器或 `temp/` 下的可攜目錄，沒有安裝到主機。

### 11.1 與規劃的差異

| 項目 | 實際做法 |
|------|----------|
| Transformers、torchvision | 不隨程式提供。三個模型的結構寫在 `pipeline/models/`，Transformers 只在轉換權重時使用 |
| `HF_HUB_OFFLINE` | 不設定。權重只從已驗證的本機檔案讀取，而同一程序中的 faster-whisper 仍可能需要下載語音模型。`HF_HUB_DISABLE_TELEMETRY=1` 照設 |
| ONNX Runtime 遙測 | Linux 版 1.32 在匯入時就建立裝置識別碼與事件資料庫，事後呼叫 `disable_telemetry_events()` 來不及，因此在匯入前設定 `ORT_DISABLE_TELEMETRY=1` |
| 前處理 | 兩種後端共用 NumPy 與 OpenCV 的前處理，讓輸出一致 |
| 精度 | SigLIP 2 在 GPU 上用 FP16，TransNetV2 與 Beat This! 用 FP32 |
| SigLIP 2 版本 | 採用固定 224×224 的版本，沒有比較 naflex |
| 重複鏡頭比對 | 快取預先正規化的縮圖與直方圖。結果接近門檻時改回原本的 `np.corrcoef`，判斷不變 |
| GPU 解碼 | 預設關閉，可用環境變數 `AUTO_AMV_HW_DECODE=1` 開啟 |
| 推論排程 | 同一部影片的推論在同一條執行緒依序進行，並以 `GPU_LOCK` 避免多個工作同時使用 GPU。人物偵測逐張推論 |
| 文字檢查 | 每個鏡頭 5 張，長鏡頭約每 2 秒 1 張，最多 15 張。黑底上的文字一律視為字卡。名單用語在 `text_detect.CREDITS`。門檻沿用第 5.1.1 節 |
| 切鏡 | 門檻 0.5。區段輸出持續 0.25 秒以上視為漸變；半秒內回到原畫面的成對切點視為閃光 |
| 拍點 | 模型在同一首歌中切換半速與倍速時統一成一種速度，並移除多餘拍點、補上短缺口。下拍存在 `downbeat_times` |
| 歌詞向量 | 分析後才產生或修改的歌詞，會在產生字幕或重新排片前補算 |
| Linux 套件 | 桌面版略過只有 `torch.compile` 需要的 Triton。`libtorch_cuda.so` 直接連結 NCCL 與 NVSHMEM，兩者保留 |
| Windows 套件 | GPU 版多帶 `vcruntime140_threads.dll`，放在程式目錄內 |
| Windows 省電節流 | 桌面版後端以較低優先權在背景執行，Windows 會對它做省電節流，CPU 推論因此慢約 2.5 倍。現在接上電源且有工作進行時要求系統不節流，優先權維持不變；使用電池時交還系統決定 |

### 11.2 速度與資源

在限制 6 個 CPU 核心的 Docker 容器中執行，分析使用 4 條執行緒。素材是一部 1080p 動畫的 300 到 600 秒與一首 75 秒的歌，每次都是新啟動的程序。舊版使用 `v4.0.0-alpha.4` 的程式與 ONNX Runtime 1.26。CPU 版以同一環境關閉 GPU 並改用 ONNX 後端模擬。單位為秒。

| 階段 | 舊版 GPU | 新版 GPU | 新版 CPU |
|------|----------|----------|----------|
| 分離人聲 | 5.9 | 7.7 | 45.1 |
| 分析節奏 | 20.3 | 5.8 | 6.3 |
| 偵測場景 | 11.8 | 3.3 | 11.2 |
| 評估畫面品質 | 55.9 | 7.3 | 17.4 |
| 描述鏡頭內容 | 27.3 | 3.5 | 0.3 |
| 評估角色畫面 | 4.8 | 0.8 | 2.7 |
| 共用解碼 | — | 2.6 | 5.0 |
| **分析合計** | **126.3** | **32.1** | **88.5** |
| 歌詞語意 | — | 6.0 | — |
| 排片 | 36.2 | 0.0 | 0.0 |
| 收斂調整 | 4.7 | 5.8 | 5.1 |
| **到渲染前合計** | **167.2** | **44.0** | **93.6** |
| 峰值記憶體 | 2.1 GiB | 3.9 GiB | 2.8 GiB |
| 增加的顯存 | 1.8 GiB | 2.5 GiB | — |
| 鏡頭數／標為有文字 | 54／40 | 51／10 | 52／10 |

- 舊版的節奏分析含冷啟動。暖機後舊版 0.9 秒、新版 1.5 秒。即使扣掉這 19 秒，新版 GPU 的分析時間仍約為舊版的 30%。
- 新版 GPU 在音訊分析期間就開始解碼第一部影片，所以人聲分離略增、偵測場景的等待時間縮短。單獨比較四段共 12 分鐘的影片，舊方法 15.3 秒，TransNetV2 邊解碼邊推論 12.7 秒。
- 同一集的 140 到 1300 秒（約 19 分鐘、219 個鏡頭），新版 GPU 分析 86 秒，到渲染前 104 秒，峰值記憶體 4.2 GiB。舊版沒有跑整集。以 5 分鐘片段的比例推算約需 8 分鐘，第 2.1 節的舊紀錄則是每集約 15 分鐘，兩者都遠高於新版的三倍。
- 新版 GPU 的記憶體約多 1.8 GiB，主要來自 PyTorch 與 SigLIP 2 文字編碼器。

桌面版的記憶體上限記在 `core/machine.py` 的 `ANALYSIS_MODELS`。可用記憶體扣掉臨界保留量後放不下該模型時，不下載也不載入，改用原本的方法並提示使用者。文字模型比替代它的規則省資源，因此不設限。

| 模型 | ONNX Runtime | PyTorch |
|------|--------------|---------|
| TransNetV2 | 0.5 GiB | 0.8 GiB |
| Beat This! | 1.5 GiB | 0.8 GiB |
| SigLIP 2 影像 | 1.0 GiB | 1.0 GiB |
| SigLIP 2 文字 | 2.2 GiB | 2.0 GiB |

第一次匯入 PyTorch 另計 0.6 GiB。提前解碼最多占用 400 MiB，且只在記憶體有餘裕時進行。

### 11.3 準確度

標記由開發時的 AI 助理看縮圖完成，樣本也少於第 8.1 節的規劃，數字只適合比較新舊差異。

| 項目 | 樣本 | 舊版 | 新版 |
|------|------|------|------|
| 文字 F1（精確率／召回率） | 240 張 | 0.276（0.221／0.370） | 0.967（0.978／0.957） |
| 切點 F1，全部 | 4 部各 3 分鐘，122 個切點 | 0.909，漏 17、多 4 | 0.936，漏 13、多 2 |
| 切點 F1，驗收組 | 其中 2 部，43 個切點 | 0.911，漏 7 | 0.938，漏 5 |
| 景別正確率，驗收組 | 共 221 張，驗收組 110 張 | 25% | 76% |
| 人數正確率，驗收組 | 同上 | — | 85% |
| 有無人物正確率 | 221 張 | — | 94% |

- 文字：從 4 部動畫去掉片頭片尾後抽 240 張。任一方法標出的 113 張全部檢查，其餘 127 張抽 40 張並加權，另排除 10 張難以判定的畫面。門檻沒有再調整。漏掉的多是包裝上的風格化文字。
- 切鏡：候選切點取自舊方法、低門檻的 TransNetV2 與畫面差異峰值，再逐一確認，三者都沒找到的切點不在統計內。模型原始輸出的 F1 為 0.955、漏 6 個，套用最短鏡頭長度後才降到 0.936。
- 描述：用 2 部作品校正標籤分數，另 2 部驗收。舊方法只看單張畫面。歌詞配對只抽看 10 句，教室、眼睛、粉紅等具體詞彙大致對得上，候選中沒有的內容（例如雨、櫻花）會配到不相關的畫面，因此配對只作為加分項。
- 拍點：比較 6 首日文歌。不規則間隔的比例由 0% 到 3.8% 降到 0% 到 0.5%。4 首速度一致，另 2 首 librosa 判為 92 BPM，Beat This! 判為 138 與 140，後者與歌詞分句相符。Beat This! 的拍點平均早約 30 毫秒，這是 librosa 起音偵測的延遲，未做補償。
- 降級用的 `textcheck.py` 每張由 358 毫秒降到 72 毫秒，200 張中 198 張判斷相同。

### 11.4 轉換與既有模型回歸

- 轉換比對全部通過，明細在 `packaging/models/models-1.report.json`。TransNetV2 與 TensorFlow 原版、ONNX 與 PyTorch 的最大差異都小於 0.000001；Beat This! 的 logit 差異小於 0.0001，拍點完全相同；SigLIP 2 的餘弦相似度差距小於 0.00001。
- 人物偵測：210 張畫面的框數全部相同，共 167 個框，最大差異 0.46。
- 人聲分離：新舊輸出的相關係數 0.99999996。
- 語音辨識：沿用第 6.1 節的量測，錯誤率增加 0.8 個百分點。

### 11.5 桌面版

Windows 與 Linux 的 GPU 版都通過 `gpu_check.py` 與 `audit_isolation.py`。PyTorch 與 CUDA 的快取留在程式目錄內，程式目錄以外只載入作業系統與顯示卡驅動的函式庫。隔離檢查也會確認 ONNX Runtime 沒有寫入遙測資料，以及 Windows 上的 PyTorch 不會搜尋主機安裝的 CUDA Toolkit。Windows GPU 版的 CPU 與 GPU 輸出相關係數都在 0.99998 以上。

| 下載量（MiB） | Windows CPU | Windows GPU | Linux CPU | Linux GPU |
|---------------|-------------|-------------|-----------|-----------|
| runtime | 321 | 2622 | 360 | 3364 |
| 安裝時的模型 | 315 | 344 | 315 | 344 |
| 工具 | 327 | 327 | 258 | 258 |
| 首次分析另下載 | 0 | 747 | 0 | 747 |

- GPU 相關套件的下載量在 Windows 由 1776 增為 2313 MiB，在 Linux 由 1891 增為 3021 MiB。Windows GPU 版的 runtime 解開後約 4.2 GiB。
- 安裝時的模型增加 107 MiB（CPU）與 136 MiB（GPU）。CPU 版手動開啟 SigLIP 2 時同樣下載約 750 MiB。
- 新增的相依套件沒有 GPL、AGPL 或非商業授權。
- Windows GPU 版在程式目錄內最長的路徑為 187 個字元，來自 PyTorch 附帶的授權檔。

### 11.6 測試

桌面版以開發用的 `5.0.0-alpha.1` 測試。當時 `models-1` 尚未發佈，權重由本機伺服器提供。測試腳本與紀錄在 `temp/v5/`。

| 項目 | 結果 |
|------|------|
| 後端全部測試（Docker） | 533 項通過，15 項需要真實權重的測試略過。之後新增的 2 項在打包版中執行 |
| 打包後的 Windows GPU 版 | 245 項通過，含真實模型 |
| 打包後的 Windows CPU 版 | 237 項通過，含真實模型，8 項 GPU 或 PyTorch 測試略過 |
| 打包後的 Linux GPU 版 | 201 項通過，含真實模型 |
| 啟動程式 | 36 項通過，其中 11 項為新增 |
| 前端 e2e | 18 項通過，2 項需要專用專案的字幕測試略過 |

打包後的單元測試使用程式目錄內的程式碼與 Python 環境，範圍是這次新增與修改的測試。Linux 少跑了 `test_textcheck.py`。可變幀率、HEVC 10-bit 與直式影片由單元測試涵蓋。

下載、連線與呼叫：

- Windows GPU、Windows CPU 與 Linux GPU 都由啟動程式從空目錄下載並安裝。Windows GPU 版之後補上的 `vcruntime140_threads.dll` 另外以啟動程式驗證解開結果。
- 113 個上游下載網址都可以連線。
- `gpu_check.py` 在 GPU 與 CPU 上逐一呼叫每個模型並比對輸出。
- Docker 用的 `install_requirements.py --gpu` 在兩個平台都能解析相依套件。這一輪 Docker 測試在容器內的虛擬環境進行，重建映像的結果見第 11.7 節。

端對端測試使用兩段各 150 秒的 720p 影片與 16 秒的音訊：

| 情境 | 結果 |
|------|------|
| 專案流程（Windows、Linux GPU） | 首次分析下載 SigLIP 2，四個模型都有使用。語音辨識、修改歌詞後補算向量、重新排片與渲染都成功 |
| 直接出片 | Windows GPU 72 秒、Linux GPU 38 秒、Windows CPU 預設 81 秒 |
| 手動開啟全部模型 | GPU 版關閉 GPU 與 CPU 版都能出片，CPU 版會下載需要的模型。這兩次在解除 Windows 省電節流之前執行，各約 5 分鐘 |
| 中途取消 | 評估畫面品質時取消，1.4 秒內停止，之後重新分析成功 |
| 權重缺少或損毀 | 缺少 Beat This! 與 SigLIP 2、TransNetV2 權重損毀且無法下載時，改用原本的方法完成分析，並留下提示 |
| 顯存與記憶體不足 | 以單元測試模擬。批次先減半再退回 CPU；主機記憶體不足時略過大型模型 |
| 舊專案 | `v4` 的專案可以開啟、重新排片與渲染 |
| 升級與回復 | Windows 上從 `v4.0.0-alpha.4` 升到 `5.0.0-alpha.1` 再回復，CPU 版與 GPU 版都成功。GPU 版回復後，`v5` 分析的工作仍能在 `v4` 開啟、重新排片與渲染 |
| 驅動過舊 | 把測試用啟動程式的門檻提高到 999 模擬。更新前說明原因，更新後改用 CPU 版，回復時換回原本的 GPU 版 |
| 一般更新流程 | Linux 上 `update_check.py` 通過 |
| 介面 | 在瀏覽器操作打包後的 Windows GPU 版，確認分析模型設定、狀態列、降級提示、鏡頭標籤與分析方法 |

- 升級測試預先放好已解開的 runtime 與工具，驗證的是版本切換、模型更換與資料相容，沒有在升級過程中重新下載整個 runtime。完整下載的結果見第 11.7 節。
- 回復到 `v4` 後重新排片約需 74 秒，`v4` 自己的分析結果也要約 44 秒，這是舊版排片重查文字的成本。
- 16 秒的測試音訊被 Beat This! 判為 191 BPM，是完整歌曲 95.5 BPM 的兩倍。排片依秒數換算，鏡頭長度仍約 3.5 秒。

### 11.7 發佈前驗收

2026-12-31 補測。正式建置的兩個平台都通過 `finalize_release.py` 簽章前的檢查。安裝測試在 `models-1` 公開前進行，改用同一套正式建置流程，只把簽章換成測試金鑰、`models-1` 換成本機伺服器。

| 項目 | 結果 |
|------|------|
| `models-1` | 2026-12-31 公開發佈。9 個模型檔的正式網址都能下載，大小與 SHA-256 相符 |
| 上游網址 | 全部有效 |
| Windows GPU 全新安裝 | `release_check.py` 通過，中斷後接續安裝 257 秒。出片時下載 SigLIP 2，四個模型都有使用 |
| Linux CPU 全新安裝 | `release_check.py` 通過，中斷後接續安裝 88 秒。預設設定出片 77 秒，使用文字與拍點模型 |
| 完整升級下載 | Windows GPU 版從 `v4.0.0-alpha.4` 升級，先換啟動程式 1.5.0，再完整下載新的 runtime 與模型，共 228 秒。GPU 自我檢查通過，之後可回復 `v4` |
| Docker 後端映像 | 以 `develop/backend.Dockerfile` 重建，PyTorch 2.16 與 ONNX Runtime 1.32 都能使用 CUDA。後端 550 項測試全部通過，含真實模型。服務可啟動，出片 54 秒，四個模型都有使用 |

`release_check.py` 現在也檢查首次使用才下載的模型網址。新增的 `packaging/models/check_release.py` 在發佈前後核對模型檔，GitHub Actions 發佈前會先執行。

### 11.8 發佈與後續工作

2026-12-31 決定不等 `v4.0.0`，直接把 `feat/gpu-analysis` 合併到 `master` 並發佈 `v5.0.0-alpha.1`。`v4.0.0-alpha.3` 與 `v4.0.0-alpha.4` 的使用者會自動更新過來：先換成啟動程式 1.5.0，重新啟動後下載其餘元件，再重新啟動一次完成更新。更新說明在 `packaging/release-notes/v5.0.0-alpha.1.txt`。

發佈後發現，部分 Windows 電腦的憑證庫留有過期的中繼憑證，例如 2025 年到期的 `ISRG Root X2` 交叉簽署憑證。Python 內建的 OpenSSL 用它驗證 GitHub 時判定憑證過期，`v5.0.0-alpha.1` 因此無法在這些電腦下載 SigLIP 2。啟動程式使用 Windows 自己的驗證，不受影響。驗收時首次下載走本機 HTTP，網址檢查又由檢查腳本自己連線，所以沒有發現。

同日發佈的 `v5.0.0-alpha.2` 改用隨附的根憑證（第 6.6 節），並在日誌記下失敗原因。`release_check.py` 現在會讓安裝好的程式實際從正式網址下載一個模型。受影響的專案要在更新後重新分析。

後續工作：

1. 由維護者完成 `temp/v5/blind/index.html` 的盲測：3 組新舊成片、6 首拍點抽查與 21 句歌詞配對。拍點與歌詞配對目前只有第 11.3 節的比對。
2. 視盲測結果把標記資料補到第 8.1 節的規模，並由人工複核。
