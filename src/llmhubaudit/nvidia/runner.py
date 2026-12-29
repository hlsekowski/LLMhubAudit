"""Smoke-test runner for the NVIDIA model drift audit."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from .client import http_json


def smoke_with_retries(
    model_id: str,
    smoke: Callable[[], bool],
    *,
    attempts: int,
    delay_seconds: float,
) -> bool:
    del model_id
    for attempt in range(1, attempts + 1):
        try:
            if smoke():
                return True
        except (RuntimeError, TimeoutError):
            pass
        if attempt < attempts:
            time.sleep(delay_seconds)
    return False


def chat_smoke(
    model_id: str,
    prompt: str,
    nvidia_policy: dict[str, Any],
    api_key: str,
) -> Callable[[], bool]:
    chat_url = nvidia_policy.get("chat_url")
    smoke_policy = nvidia_policy.get("smoke")
    if not isinstance(chat_url, str) or not isinstance(smoke_policy, dict):
        raise RuntimeError("NVIDIA chat smoke policy is incomplete")

    def run() -> bool:
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": smoke_policy.get("temperature", 0),
            "max_tokens": smoke_policy.get("max_tokens", 64),
        }
        response = http_json(
            chat_url,
            api_key=api_key,
            timeout=int(smoke_policy.get("timeout_seconds", 60)),
            method="POST",
            payload=payload,
        )
        choices = response.get("choices")
        return isinstance(choices, list) and len(choices) > 0

    return run


def compare_candidates(
    configured: set[str],
    discovered: set[str],
    smoke_passed: set[str],
) -> tuple[set[str], set[str]]:
    to_add = smoke_passed - configured
    to_remove = configured - (discovered & smoke_passed)
    return set(to_add), set(to_remove)
