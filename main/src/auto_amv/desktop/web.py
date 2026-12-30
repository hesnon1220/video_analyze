"""Serve the built frontend and take over what nginx does in server deployments."""
from __future__ import annotations

import mimetypes
import secrets
import threading
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from auto_amv.api.security import apply_session_cookie, request_authenticated, token_matches
from auto_amv.core.paths import PathSandboxError, ensure_within
from auto_amv.core.portable import bundled_fonts_dir
from auto_amv.core.settings import Settings
from auto_amv.desktop import webfonts

CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; "
    "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self'; "
    "frame-ancestors 'none'; base-uri 'self'; form-action 'self'"
)
# The Windows registry sometimes maps .js to text/plain, which browsers refuse to run.
MIME = {
    ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
    ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
    ".ico": "image/x-icon", ".woff": "font/woff", ".woff2": "font/woff2", ".ttf": "font/ttf",
    ".otf": "font/otf", ".map": "application/json", ".wasm": "application/wasm",
    ".mp4": "video/mp4", ".webm": "video/webm", ".mkv": "video/x-matroska", ".mov": "video/quicktime",
    ".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac", ".m4a": "audio/mp4",
    ".ogg": "audio/ogg", ".avi": "video/x-msvideo",
}
ENTER_PATH = "/desktop/enter"
_ticket: Optional[str] = None
_ticket_lock = threading.Lock()


def issue_ticket() -> str:
    """A single-use entry code, so the address left in browser history is worthless."""
    global _ticket
    _ticket = secrets.token_urlsafe(32)
    return _ticket


def _redeem(provided: str, session: str) -> bool:
    global _ticket
    with _ticket_lock:
        if _ticket is None:
            return token_matches(provided, session)
        if token_matches(provided, _ticket):
            _ticket = ""
            return True
        return False


class _TooLarge(Exception):
    pass


class DesktopGuard:
    """ASGI middleware for the request size limit, same-origin writes and page headers."""

    def __init__(self, app, settings: Settings):
        self.app = app
        self.limit = settings.max_request_mb * 1024 * 1024
        self.origins = set(settings.cors_origin_list) if settings.is_desktop else None
        self.host = f"127.0.0.1:{settings.port}"

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.decode("latin-1"): value.decode("latin-1") for key, value in scope["headers"]}
        path = scope["path"]
        if self.origins is not None and headers.get("host") != self.host:
            await JSONResponse({"detail": "不允許的主機"}, status_code=400)(scope, receive, send)
            return
        if self.origins is not None and path.startswith("/api/"):
            origin = headers.get("origin")
            cross_site = headers.get("sec-fetch-site") in {"cross-site", "same-site"}
            if cross_site or (origin is not None and origin not in self.origins):
                await JSONResponse({"detail": "不允許的來源"}, status_code=403)(scope, receive, send)
                return
        too_large = JSONResponse({"detail": "上傳內容超過大小上限"}, status_code=413)
        length = headers.get("content-length", "")
        if length.isdigit() and int(length) > self.limit:
            await too_large(scope, receive, send)
            return

        received = 0
        exceeded = started = False

        async def limited():
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    exceeded = True
                    raise _TooLarge()
            return message

        async def guarded(message):
            nonlocal started
            if exceeded:
                if not started:
                    started = True
                    await too_large(scope, receive, send)
                return
            if message["type"] == "http.response.start":
                started = True
                if not path.startswith("/api/"):
                    extra = [(b"content-security-policy", CONTENT_SECURITY_POLICY.encode())]
                    kept = list(message.get("headers", []))
                    if path.startswith(("/assets/", "/desktop-fonts/")) and message["status"] == 200:
                        kept = [item for item in kept if item[0].lower() != b"cache-control"]
                        extra.append((b"cache-control", b"public, max-age=31536000, immutable"))
                    message = {**message, "headers": kept + extra}
            await send(message)

        try:
            await self.app(scope, limited, guarded)
        except Exception:
            if not exceeded:
                raise
        if exceeded and not started:
            await too_large(scope, receive, send)


class StoragePath(BaseModel):
    path: str = Field(max_length=1024)


def _mount_storage(app: FastAPI, busy: Callable[[], bool]) -> None:
    from auto_amv.desktop import storage

    def call(action):
        if storage.current is None:
            raise HTTPException(status_code=404, detail="Not Found")
        try:
            return action(storage.current)
        except storage.StorageError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/desktop/storage")
    def storage_status():
        return call(lambda s: s.status())

    @app.post("/api/desktop/storage/pick")
    def storage_pick():
        return call(lambda s: s.pick())

    @app.post("/api/desktop/storage/check")
    def storage_check(body: StoragePath):
        return call(lambda s: s.check(body.path))

    @app.post("/api/desktop/storage")
    def storage_move(body: StoragePath):
        return call(lambda s: s.move(body.path, busy))


class UpdateMode(BaseModel):
    mode: str = Field(max_length=20)


def _mount_updates(app: FastAPI, busy: Callable[[], bool]) -> None:
    from auto_amv.desktop import updates

    def call(action):
        if updates.current is None:
            raise HTTPException(status_code=404, detail="Not Found")
        try:
            return action(updates.current)
        except updates.UpdateError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/desktop/updates")
    def update_status():
        return call(lambda u: u.status(busy))

    @app.post("/api/desktop/updates/mode")
    def update_mode(body: UpdateMode):
        return call(lambda u: u.set_mode(body.mode))

    @app.post("/api/desktop/updates/{action}")
    def update_action(action: str):
        return call(lambda u: u.act(action, busy))


def mount_frontend(app: FastAPI, settings: Settings, busy: Callable[[], bool] = lambda: False) -> None:
    root = Path(settings.frontend_dir).resolve()
    index = root / "index.html"
    if not index.is_file():
        raise ValueError(f"frontend build not found: {index}")
    for suffix, mime in MIME.items():
        mimetypes.add_type(mime, suffix)
    app.add_middleware(DesktopGuard, settings=settings)

    if settings.is_desktop:
        @app.get("/api/desktop/environment")
        def environment():
            from auto_amv.desktop import preflight

            return preflight.report()

        _mount_storage(app, busy)
        _mount_updates(app, busy)

    if settings.is_desktop and settings.access_token:
        @app.get(ENTER_PATH, include_in_schema=False)
        def enter(request: Request, token: str = ""):
            if not _redeem(token, settings.access_token):
                if request_authenticated(request, settings):
                    return RedirectResponse("/", status_code=303)
                raise HTTPException(status_code=401, detail="進入網址無效或已使用過，請重新啟動程式")
            response = RedirectResponse("/", status_code=303)
            apply_session_cookie(response, settings.access_token, settings)
            return response

    fonts = bundled_fonts_dir()
    if fonts is not None:
        @app.get("/desktop-fonts/{name}", include_in_schema=False)
        def webfont(name: str):
            if name == "fonts.css":
                return Response(webfonts.stylesheet(fonts), media_type="text/css")
            content = webfonts.load(fonts, name)
            if content is None:
                raise HTTPException(status_code=404, detail="Not Found")
            return Response(content, media_type=MIME[Path(name).suffix])

    @app.api_route("/{asset:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def frontend(asset: str, request: Request):
        if asset == "api" or asset.startswith("api/") or asset in {"docs", "openapi.json", "redoc"}:
            raise HTTPException(status_code=404, detail="Not Found")
        target = index
        if asset:
            if "\x00" in asset or "\\" in asset or ":" in asset:
                raise HTTPException(status_code=404, detail="Not Found")
            try:
                candidate = ensure_within(root / asset, root)
            except (PathSandboxError, OSError, ValueError) as exc:
                raise HTTPException(status_code=404, detail="Not Found") from exc
            if candidate.is_file():
                target = candidate
            elif candidate.suffix or asset.startswith("assets/"):
                raise HTTPException(status_code=404, detail="Not Found")
        if target == index and settings.is_desktop:
            page = index.read_text(encoding="utf-8").replace("<head>", '<head><meta name="autoamv-desktop" content="1">', 1)
            return Response(page, media_type="text/html", headers={"cache-control": "no-cache"})
        return FileResponse(target, media_type=MIME.get(target.suffix.lower()))
