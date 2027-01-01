"""Configuration loading for the NVIDIA model drift audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

POLICY_PATH = Path("models_policy.json")
CONFIG_PATH = Path("opencode.json")


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    try:
        policy = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot load model policy {path}: {error}") from error
    if policy.get("schema_version") not in (1, 2):
        raise RuntimeError("unsupported models_policy.json schema_version")
    if not isinstance(policy.get("nvidia"), dict):
        raise RuntimeError("models_policy.json has no nvidia policy")
    return cast(dict[str, Any], policy)


def resolve_functionalities(policy: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve the nvidia policy's functionality references.

    In schema_version 2, ``nvidia.functionalities`` is a list of functionality
    ids that are defined at the top level of the policy. In schema_version 1,
    they are inline functionality dicts under ``nvidia.functionalities``.
    """
    nvidia = policy.get("nvidia", {})
    if not isinstance(nvidia, dict):
        return []
    refs = nvidia.get("functionalities")
    if isinstance(refs, list) and refs and all(isinstance(r, dict) for r in refs):
        return cast(list[dict[str, Any]], refs)
    if isinstance(refs, list):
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
    return []


def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"cannot load OpenCode config {path}: {error}") from error
    if not isinstance(config, dict):
        raise RuntimeError("opencode.json has no JSON object")
    return config


def configured_nvidia_models(config: dict[str, Any]) -> set[str]:
    providers = config.get("providers")
    if not isinstance(providers, dict):
        return set()
    nvidia = providers.get("nvidia")
    if not isinstance(nvidia, dict):
        return set()
    models = nvidia.get("models")
    if not isinstance(models, dict):
        return set()
    return {model_id for model_id in models if isinstance(model_id, str)}


def read_api_key(path_value: object) -> str:
    if not isinstance(path_value, str) or not path_value:
        return ""
    path = Path(path_value).expanduser()
    try:
        return path.read_text().strip()
    except OSError:
        return ""
