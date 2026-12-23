# 部署

本目錄放置容器與啟動設定，不放業務程式。

## 開發

```powershell
copy .env.example .env
docker compose -f develop/docker-compose.yml up --build
```

開啟 http://127.0.0.1:15173 。後端不對外公布連接埠。

## 正式環境

```powershell
docker compose -f develop/docker-compose.prod.yml up --build -d
```

正式環境必須設定存取權杖、網域 CORS 與 Allowed Hosts。TLS 由主機反向代理處理，範例見 `host-nginx.example.conf`。

素材、模型、輸出以 volume 掛到主機對應目錄。後端會使用本機 NVIDIA GPU，模型快取寫入 `models/cache/`。
