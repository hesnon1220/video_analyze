# 自動剪歌姬

自動剪歌姬會讀入音樂與影片素材，分析節拍與場景後產出對拍剪輯影片。

## 目前能力

- 多部影片 + 一首音樂的自動剪輯
- 自動去掉片頭片尾後再切鏡，選過的畫面不會重複使用
- 場景切割、畫面評分、節奏分析、歌曲段落、依拍點選鏡
- 快切 / 抒情 / 角色向等剪輯風格
- 角色選鏡：可選 YOLO，缺少模型時改用畫面中心特徵
- 人聲分析：可選 Demucs，缺少時改用語音頻帶能量
- 鏡頭描述：動作量、景別、情緒；有歌詞時選鏡會參考歌詞時段
- JSON、LRC 歌詞燒錄；TXT 會依人聲區段與主歌／副歌段落做保守對齊
- 網頁上傳、進度查看、段落與剪輯時間軸、成片下載、失敗重試
- Docker 開發與正式部署，並預留網域與存取權杖防護

後續會加入 LLM 決策與 MCP 工具。規劃見 [docs/](docs/README.md)。

## 快速開始

建議用 Docker，避免在主機安裝整套執行環境。

```powershell
copy .env.example .env
docker compose -f develop/docker-compose.yml up --build
```

開啟 `http://127.0.0.1:15173`。

正式環境與網域設定見 [docs/07-deployment.md](docs/07-deployment.md)。

## 目錄

| 路徑 | 說明 |
|------|------|
| `main/` | 後端 API、剪輯管線、CLI、測試 |
| `frontend/` | 網頁介面 |
| `develop/` | Docker 與部署設定 |
| `docs/` | 正式文件 |
| `data/` | 本機素材 |
| `models/` | 本機模型 |
| `output/` | 工作產物 |

## 素材

請只使用你有權使用的音樂與影片。素材放在 `data/video/` 與 `data/audio/`，不會納入 Git。
