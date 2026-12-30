"""Catch failed requests and expose error reporting to the interface."""
from __future__ import annotations

import re

from fastapi import FastAPI, HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from auto_amv.core import error_report


class ClientError(BaseModel):
    kind: str = Field(default="Error", max_length=80)
    message: str = Field(default="", max_length=4000)
    stack: str = Field(default="", max_length=12000)
    page: str = Field(default="", max_length=40)
    origin: str = Field(default="error", max_length=20)


class Preference(BaseModel):
    enabled: bool


def _route(scope) -> str:
    route = getattr(scope.get("route"), "path", None) or re.sub(r"[0-9a-f]{32}|[^/\w{}-]+", "{id}", scope["path"])
    return f"{scope.get('method', '')} {route}"[:120]


class ErrorCapture:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        try:
            await self.app(scope, receive, send)
        except Exception as exc:
            if scope["type"] == "http":
                error_report.report_exception(exc, _route(scope))
            raise


def mount_error_reporting(app: FastAPI) -> None:
    # Innermost, so the original exception arrives before other middleware wraps it.
    app.add_middleware(ErrorCapture)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException):
        if exc.status_code == 500:
            cause = exc.__cause__ or exc.__context__
            if cause is not None:
                await run_in_threadpool(error_report.report_exception, cause, _route(request.scope))
            else:
                await run_in_threadpool(error_report.report_problem, "HTTP500", str(exc.detail), _route(request.scope))
        return await http_exception_handler(request, exc)

    def reporter() -> error_report.Reporter:
        found = error_report.current()
        if found is None:
            raise HTTPException(status_code=404, detail="Not Found")
        return found

    @app.get("/api/error-reports")
    def status():
        return reporter().status()

    @app.post("/api/error-reports/settings")
    def configure(body: Preference):
        return reporter().set_enabled(body.enabled)

    @app.post("/api/error-reports/client")
    def client(body: ClientError):
        page = re.sub(r"[^a-z-]", "", body.page.lower()) or "unknown"
        origin = body.origin if body.origin in {"error", "promise", "render"} else "error"
        found = reporter()
        try:
            sent = found.capture("frontend", body.kind, body.message, f"{origin} on {page}",
                                 error_report.js_frames(body.stack))
        except OSError:
            sent = None
        return {"accepted": sent is not None}
