from __future__ import annotations

import time
from typing import Any

import httpx

from auto_amv.core.cancellation import check_cancelled
from auto_amv.core.runtime_config import SettingsError, validate_base_url


def test_llm_connection(
    *,
    base_url: str,
    api_key: str,
    model: str,
    development: bool,
    timeout: float = 12.0,
) -> dict[str, Any]:
    if not api_key:
        return {"ok": False, "detail": "尚未設定 API Key", "latency_ms": 0}
    try:
        checked = validate_base_url(base_url, development)
    except SettingsError as exc:
        return {"ok": False, "detail": str(exc), "latency_ms": 0}

    started = time.perf_counter()
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    try:
        models = httpx.get(f"{checked}/models", headers=headers, timeout=timeout, follow_redirects=False)
        if models.status_code < 400:
            return {
                "ok": True,
                "method": "models",
                "model": model,
                "latency_ms": _elapsed_ms(started),
                "detail": "連線成功",
            }
        if models.status_code in {401, 403}:
            return {
                "ok": False,
                "method": "models",
                "latency_ms": _elapsed_ms(started),
                "detail": "API Key 未通過驗證",
            }
        chat = httpx.post(
            f"{checked}/chat/completions",
            headers=headers,
            json={
                "model": model,
                "temperature": 0,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "Reply with OK."}],
            },
            timeout=timeout,
            follow_redirects=False,
        )
        if chat.status_code < 400:
            return {
                "ok": True,
                "method": "chat",
                "model": model,
                "latency_ms": _elapsed_ms(started),
                "detail": "連線成功",
            }
        if chat.status_code in {401, 403}:
            detail = "API Key 未通過驗證"
        else:
            detail = f"LLM 回應狀態 {chat.status_code}"
        return {"ok": False, "method": "chat", "latency_ms": _elapsed_ms(started), "detail": detail}
    except httpx.HTTPError:
        return {"ok": False, "latency_ms": _elapsed_ms(started), "detail": "無法連到 LLM 服務"}


def chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    check_cancelled()
    payload: dict[str, Any] = {
        "model": model,
        "temperature": 0.2,
        "messages": messages,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    response = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
        follow_redirects=False,
    )
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, dict):
        raise ValueError("LLM response must be an object")
    return body


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
