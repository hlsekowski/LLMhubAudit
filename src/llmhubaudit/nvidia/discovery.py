"""Catalog discovery for the NVIDIA model drift audit."""

from __future__ import annotations

import fnmatch
import re
from typing import Any

from .client import http_json, http_text
from .config import resolve_functionalities


def catalog_model_ids(payload: object) -> set[str]:
    if not isinstance(payload, dict):
        return set()
    data = payload.get("data")
    if not isinstance(data, list):
        return set()
    return {
        item["id"] for item in data if isinstance(item, dict) and isinstance(item.get("id"), str)
    }


def catalog_entries(payload: object) -> dict[str, dict[str, Any]]:
    if not isinstance(payload, dict):
        return {}
    data = payload.get("data")
    if not isinstance(data, list):
        return {}
    entries: dict[str, dict[str, Any]] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        model_id = item.get("id")
        if isinstance(model_id, str):
            entries[model_id] = item
    return entries


def matches_functionality(model_id: str, functionality: dict[str, Any]) -> bool:
    patterns = functionality.get("name_patterns")
    if not isinstance(patterns, list):
        return False

    positive = [
        pattern for pattern in patterns if isinstance(pattern, str) and not pattern.startswith("!")
    ]
    negative = [
        pattern[1:] for pattern in patterns if isinstance(pattern, str) and pattern.startswith("!")
    ]
    if negative and any(fnmatch.fnmatch(model_id.lower(), pattern.lower()) for pattern in negative):
        return False
    if not positive:
        return False
    return any(fnmatch.fnmatch(model_id.lower(), pattern.lower()) for pattern in positive)


def matched_models(model_ids: set[str], policy: dict[str, Any]) -> set[str]:
    functionalities = resolve_functionalities(policy)
    if not functionalities:
        return set()
    matched: set[str] = set()
    for model_id in model_ids:
        if any(
            isinstance(functionality, dict) and matches_functionality(model_id, functionality)
            for functionality in functionalities
        ):
            matched.add(model_id)
    return matched


def discover_catalog(
    nvidia_policy: dict[str, Any], api_key: str
) -> tuple[set[str], dict[str, dict[str, Any]]]:
    catalog_url = nvidia_policy.get("catalog_url")
    if not isinstance(catalog_url, str):
        raise RuntimeError("NVIDIA catalog_url is missing")
    try:
        timeout = nvidia_policy.get("smoke", {}).get("timeout_seconds", 60)
        payload = http_json(catalog_url, api_key=api_key, timeout=timeout)
    except RuntimeError:
        payload = None

    if isinstance(payload, dict):
        entries = catalog_entries(payload)
        if entries:
            return set(entries), entries

    build_url = nvidia_policy.get("build_catalog_url")
    if not isinstance(build_url, str):
        raise RuntimeError("NVIDIA catalog discovery failed and build_catalog_url is missing")
    timeout = nvidia_policy.get("smoke", {}).get("timeout_seconds", 60)
    text = http_text(build_url, timeout=timeout)
    ids = set(
        re.findall(
            r"\b(?:nvidia|meta|mistralai|google|qwen|microsoft)/[a-zA-Z0-9_.-]+",
            text,
        )
    )
    if not ids:
        raise RuntimeError("NVIDIA catalog discovery failed: neither source returned model IDs")
    return ids, {model_id: {"id": model_id, "source": "build_catalog"} for model_id in ids}
