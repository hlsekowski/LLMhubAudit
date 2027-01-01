"""Ollama policy loading for issue #13.

Loads the ``ollama`` section of ``models_policy.json`` (schema_version 2)
and resolves shared functionality definitions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

POLICY_PATH = Path("models_policy.json")


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    try:
        policy = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot load model policy {path}: {error}") from error
    if policy.get("schema_version") != 2:
        raise RuntimeError("unsupported models_policy.json schema_version")
    if not isinstance(policy.get("ollama"), dict):
        raise RuntimeError("models_policy.json has no ollama policy")
    return cast(dict[str, Any], policy)


def ollama_policy(policy: dict[str, Any]) -> dict[str, Any]:
    """Return the ollama section of a loaded policy."""
    ollama = policy.get("ollama")
    if not isinstance(ollama, dict):
        raise RuntimeError("models_policy.json has no ollama policy")
    return cast(dict[str, Any], ollama)


def resolve_functionalities(policy: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve functionality definitions for the ollama policy.

    In schema_version 2, functionalities are defined at the top level of the
    policy and referenced by id from each hub section (ollama.functionalities
    is a list of ids).
    """
    ollama = ollama_policy(policy)
    refs = ollama.get("functionalities")
    if not isinstance(refs, list):
        return []
    top_level = policy.get("functionalities")
    if not isinstance(top_level, list):
        return []
    by_id = {
        item.get("id"): item
        for item in top_level
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }
    resolved: list[dict[str, Any]] = []
    for ref in refs:
        if isinstance(ref, str) and ref in by_id:
            resolved.append(by_id[ref])
    return resolved
