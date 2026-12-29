"""HTTP client for the NVIDIA model drift audit."""

from __future__ import annotations

import json
from typing import Any, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def http_json(
    url: str,
    *,
    api_key: str = "",
    timeout: int = 60,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    headers = {"Accept": "application/json", "User-Agent": "llmhubaudit-model-drift/1"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = Request(url, data=data, headers=headers, method=method)  # noqa: S310  # nosec B310
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310  # nosec B310
            return cast(dict[str, Any], json.loads(response.read().decode("utf-8")))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError(f"NVIDIA request failed for {url}: {error}") from error


def http_text(url: str, *, timeout: int = 60) -> str:
    request = Request(  # noqa: S310  # nosec B310
        url, headers={"User-Agent": "llmhubaudit-model-drift/1"}, method="GET"
    )
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310  # nosec B310
            return cast(str, response.read().decode("utf-8", errors="replace"))
    except (HTTPError, URLError, TimeoutError) as error:
        raise RuntimeError(f"NVIDIA request failed for {url}: {error}") from error
