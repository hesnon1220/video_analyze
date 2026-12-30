from __future__ import annotations

import hmac
import re
import time
from collections import defaultdict, deque
from typing import Callable, Deque, Optional

from fastapi import Request
from fastapi.responses import JSONResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware

from auto_amv.core.settings import Settings

MEDIA_PATH = re.compile(
    r"^/api/(?:"
    r"projects/[a-f0-9]{32}/(?:media/[^/]+|materials/[^/]+/[^/]+/thumbnail|cover|film|waveform|subtitles/preview-video)"
    r"|jobs/[a-f0-9]{32}/(?:download|timeline/[^/]+)"
    r")$"
)

SESSION_COOKIE = "amv_session"
PUBLIC_API_PATHS = {"/api/health", "/api/login", "/api/session"}


def extract_token(request: Request) -> str:
    header = request.headers.get("authorization") or ""
    if header.lower().startswith("bearer "):
        return header[7:].strip()
    alt = request.headers.get("x-access-token") or ""
    if alt:
        return alt.strip()
    return (request.cookies.get(SESSION_COOKIE) or "").strip()


def token_matches(provided: str, expected: str) -> bool:
    if not provided or not expected:
        return False
    return hmac.compare_digest(provided.encode("utf-8", "replace"), expected.encode("utf-8", "replace"))


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, production: bool):
        super().__init__(app)
        self.production = production

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cache-Control"] = "no-store"
        if self.production:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response


class AccessControlMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, settings: Settings):
        super().__init__(app)
        self.settings = settings

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        if not path.startswith("/api/") or path in PUBLIC_API_PATHS or not self.settings.auth_required:
            return await call_next(request)
        if token_matches(extract_token(request), self.settings.access_token):
            return await call_next(request)
        return JSONResponse({"detail": "需要存取權杖"}, status_code=401)


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, settings: Settings):
        super().__init__(app)
        self.settings = settings
        self._hits: dict[str, Deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        if not path.startswith("/api/"):
            return await call_next(request)
        media = request.method in {"GET", "HEAD"} and MEDIA_PATH.fullmatch(path) is not None
        if path == "/api/login":
            limit = self.settings.login_limit_per_minute
            category = "login"
        elif media:
            limit = self.settings.media_rate_limit_per_minute
            category = "media"
        else:
            limit = self.settings.rate_limit_per_minute
            category = "api"
        key = f"{_client_ip(request, trust_proxy=not self.settings.is_desktop)}:{category}"
        now = time.time()
        bucket = self._hits[key]
        while bucket and now - bucket[0] > 60:
            bucket.popleft()
        if len(bucket) >= max(limit, 1):
            return JSONResponse({"detail": "請求過於頻繁，請稍後再試"}, status_code=429)
        bucket.append(now)
        return await call_next(request)


def _client_ip(request: Request, trust_proxy: bool = True) -> str:
    forwarded = (request.headers.get("x-forwarded-for") or "") if trust_proxy else ""
    if forwarded:
        return forwarded.split(",")[0].strip() or "unknown"
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def apply_session_cookie(response: Response, token: str, settings: Settings) -> None:
    response.set_cookie(
        SESSION_COOKIE,
        token,
        httponly=True,
        secure=settings.cookie_secure or settings.is_production,
        samesite="strict" if settings.is_desktop else "lax",
        # The desktop token dies with the process, so the cookie lasts for the browser session.
        max_age=None if settings.is_desktop else 60 * 60 * 12,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE, path="/")


def request_authenticated(request: Request, settings: Settings) -> bool:
    if not settings.auth_required:
        return True
    return token_matches(extract_token(request), settings.access_token)
