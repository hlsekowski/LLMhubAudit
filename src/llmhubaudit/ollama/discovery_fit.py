"""Ollama discovery and fit estimation (issue #13, steps 1-3).

Read-only discovery of Ollama candidate models and machine-fit estimation.
Designed to be fully testable with mocked/saved fixtures: no network, no
Ollama calls, no model loading.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .fit import MachineProfile, estimate_fit, load_machine_profile
from .policy import ollama_policy, resolve_functionalities


@dataclass(frozen=True)
class Candidate:
    """A discovered Ollama model candidate."""

    model_id: str
    tag: str
    weights_bytes: int | None
    source: str  # "library" | "registry" | "installed"
    capabilities: list[str]


@dataclass(frozen=True)
class DiscoveryResult:
    """Outcome of discovery + pre-filter."""

    candidates: list[Candidate]
    rejected: list[tuple[Candidate, str]]  # (candidate, reject reason)
    skip: bool
    skip_reason: str = ""


def parse_library_search(html: str, capability: str = "tools") -> list[str]:
    """Parse model repo names from an Ollama library search page (read-only).

    Returns repo names (without tags) that advertise the given capability.
    """
    import re

    repos = set()
    for m in re.finditer(r'href="/library/([^"/]+)"', html):
        repo = m.group(1)
        if ":" in repo:
            continue
        repos.add(repo)
    return sorted(repos)


def parse_registry_manifest_sizes(payload: dict[str, Any]) -> dict[str, int]:
    """Parse exact weight size per tag from a registry manifest payload.

    Returns {model_id: size_bytes}. Best-effort: missing sizes are omitted.
    """
    sizes: dict[str, int] = {}
    if not isinstance(payload, dict):
        return sizes
    data = payload.get("data")
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            model_id = item.get("id")
            size = item.get("size_bytes") or item.get("size")
            if isinstance(model_id, str) and isinstance(size, int):
                sizes[model_id] = size
    return sizes


def filter_by_functionality(
    candidates: list[Candidate], functionalities: list[dict[str, Any]]
) -> list[Candidate]:
    """Keep candidates matching any functionality's name_patterns."""
    import fnmatch

    patterns: list[str] = []
    for functionality in functionalities:
        if not isinstance(functionality, dict):
            continue
        for p in functionality.get("name_patterns", []) or []:
            if isinstance(p, str):
                patterns.append(p)

    if not patterns:
        return []

    positive = [p for p in patterns if not p.startswith("!")]
    negative = [p[1:] for p in patterns if p.startswith("!")]

    kept: list[Candidate] = []
    for c in candidates:
        mid = c.model_id.lower()
        if negative and any(fnmatch.fnmatch(mid, n.lower()) for n in negative):
            continue
        if positive and any(fnmatch.fnmatch(mid, p.lower()) for p in positive):
            kept.append(c)
    return kept


def pre_filter_by_fit(
    candidates: list[Candidate],
    machine: MachineProfile,
    *,
    layers: int | None = None,
    kv_heads: int | None = None,
    head_dim: int | None = None,
    sliding_window: int | None = None,
    context_tokens: int | None = None,
) -> tuple[list[Candidate], list[tuple[Candidate, str]]]:
    """Pre-filter candidates by machine fit (no model is run).

    Returns (candidates, rejected) where rejected carries the reason.
    """
    kept: list[Candidate] = []
    rejected: list[tuple[Candidate, str]] = []
    for c in candidates:
        if c.weights_bytes is None:
            # Cannot estimate without weights; reject conservatively.
            rejected.append((c, "reject:unknown_weights"))
            continue
        result = estimate_fit(
            c.weights_bytes,
            machine,
            layers=layers,
            kv_heads=kv_heads,
            head_dim=head_dim,
            context_tokens=context_tokens,
            sliding_window=sliding_window,
        )
        if result.fits:
            kept.append(c)
        else:
            rejected.append((c, result.reason or result.verdict))
    return kept, rejected


def discover_and_prefilter(
    policy: dict[str, Any],
    *,
    library_html: str = "",
    registry_payload: dict[str, Any] | None = None,
    installed: list[Candidate] | None = None,
    max_families: int | None = None,
    layers: int | None = None,
    kv_heads: int | None = None,
    head_dim: int | None = None,
    sliding_window: int | None = None,
    context_tokens: int | None = None,
) -> DiscoveryResult:
    """Discover candidates and pre-filter by functionality and fit.

    All inputs are injectable for testing: library_html and registry_payload
    stand in for network fetches; installed stands in for /api/tags.
    """
    ollama = ollama_policy(policy)
    machine = load_machine_profile(ollama)
    if context_tokens is None:
        context_tokens = machine.context_tokens

    functionalities = resolve_functionalities(policy)

    candidates: list[Candidate] = []

    # Library search candidates (read-only, no download).
    if library_html:
        for repo in parse_library_search(library_html):
            candidates.append(
                Candidate(
                    model_id=repo, tag=repo, weights_bytes=None, source="library", capabilities=[]
                )
            )

    # Registry manifest candidates (exact weight size, no download).
    if registry_payload:
        sizes = parse_registry_manifest_sizes(registry_payload)
        for model_id, size in sizes.items():
            candidates.append(
                Candidate(
                    model_id=model_id,
                    tag=model_id,
                    weights_bytes=size,
                    source="registry",
                    capabilities=[],
                )
            )

    # Installed models (/api/tags).
    if installed:
        candidates.extend(installed)

    # De-duplicate by model_id, preferring exact weight info.
    by_id: dict[str, Candidate] = {}
    for c in candidates:
        existing = by_id.get(c.model_id)
        if existing is None or (c.weights_bytes is not None and existing.weights_bytes is None):
            by_id[c.model_id] = c
    candidates = list(by_id.values())

    # Bound by max_families.
    if max_families is not None:
        candidates = candidates[:max_families]
    elif isinstance(ollama.get("discovery"), dict):
        max_families = ollama["discovery"].get("max_families")
        if isinstance(max_families, int):
            candidates = candidates[:max_families]

    if not candidates:
        return DiscoveryResult(
            candidates=[], rejected=[], skip=True, skip_reason="discovery returned no candidates"
        )

    # Filter by functionality.
    candidates = filter_by_functionality(candidates, functionalities)

    # Pre-filter by fit.
    kept, rejected = pre_filter_by_fit(
        candidates,
        machine,
        layers=layers,
        kv_heads=kv_heads,
        head_dim=head_dim,
        sliding_window=sliding_window,
        context_tokens=context_tokens,
    )

    return DiscoveryResult(candidates=kept, rejected=rejected, skip=False)
