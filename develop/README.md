# 部署

本目錄放置容器與啟動設定，不放業務程式。

```powershell
copy .env.example .env
docker compose -f develop/docker-compose.yml up --build
```

- 前端：http://127.0.0.1:15173
- 後端：http://127.0.0.1:18080

素材、模型、輸出以 volume 掛到主機對應目錄。預設只綁本機位址。
