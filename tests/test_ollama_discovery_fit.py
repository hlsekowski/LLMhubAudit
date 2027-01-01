"""Unit tests for Ollama discovery + pre-filter (issue #13, steps 1-3)."""

from __future__ import annotations

from llmhubaudit.ollama.discovery_fit import (
    Candidate,
    DiscoveryResult,
    discover_and_prefilter,
    filter_by_functionality,
    parse_library_search,
    parse_registry_manifest_sizes,
    pre_filter_by_fit,
)
from llmhubaudit.ollama.fit import MachineProfile


def _candidate(model_id, weights_bytes=None, source="library"):
    return Candidate(model_id=model_id, tag=model_id, weights_bytes=weights_bytes, source=source, capabilities=[])


def test_parse_library_search():
    html = '<a href="/library/llama3">llama3</a><a href="/library/llama3:8b">llama3:8b</a><a href="/library/embed">embed</a>'
    assert parse_library_search(html) == ["embed", "llama3"]


def test_parse_registry_manifest_sizes():
    payload = {
        "data": [
            {"id": "nvidia/foo", "size_bytes": 100},
            {"id": "nvidia/bar", "size": 200},
            {"id": "nvidia/bad"},
        ]
    }
    assert parse_registry_manifest_sizes(payload) == {"nvidia/foo": 100, "nvidia/bar": 200}


def test_filter_by_functionality_positive_and_negative():
    cands = [
        _candidate("nvidia/code-model"),
        _candidate("nvidia/embed-model"),
        _candidate("nvidia/chat-model"),
    ]
    funcs = [{"name_patterns": ["*code*", "*chat*", "!*-embed*"]}]
    kept = filter_by_functionality(cands, funcs)
    ids = {c.model_id for c in kept}
    assert ids == {"nvidia/code-model", "nvidia/chat-model"}


def test_filter_by_functionality_empty():
    assert filter_by_functionality([_candidate("a")], []) == []
    assert filter_by_functionality([_candidate("a")], [{"name_patterns": []}]) == []


def test_pre_filter_by_fit_rejects_unknown_weights():
    cands = [_candidate("unknown", weights_bytes=None)]
    kept, rejected = pre_filter_by_fit(cands, MachineProfile("p", 20.0, 0.66, 5, 1, 1, "f16", 32768))
    assert kept == []
    assert len(rejected) == 1
    assert rejected[0][1] == "reject:unknown_weights"


def test_pre_filter_by_fit_keeps_fits():
    cands = [_candidate("small", weights_bytes=int(8 * 1024 ** 3))]
    kept, rejected = pre_filter_by_fit(cands, MachineProfile("p", 20.0, 0.66, 5, 1, 1, "f16", 32768))
    assert len(kept) == 1
    assert rejected == []


def test_discover_and_prefilter_skip_when_no_candidates():
    policy = {
        "schema_version": 2,
        "functionalities": [{"id": "coding", "name_patterns": ["*code*"]}],
        "ollama": {
            "functionalities": ["coding"],
            "machine": {"profile": "p", "gpu_budget_gib": 20.0},
        },
    }
    result = discover_and_prefilter(policy)
    assert result.skip is True


def test_discover_and_prefilter_full_flow():
    policy = {
        "schema_version": 2,
        "functionalities": [{"id": "coding", "name_patterns": ["*code*"]}],
        "ollama": {
            "functionalities": ["coding"],
            "machine": {"profile": "p", "gpu_budget_gib": 20.0},
        },
    }
    library_html = '<a href="/library/code-model">code-model</a><a href="/library/embed-model">embed-model</a>'
    registry_payload = {"data": [{"id": "code-model", "size_bytes": int(8 * 1024 ** 3)}]}
    installed = [_candidate("code-model", weights_bytes=int(8 * 1024 ** 3), source="installed")]
    result = discover_and_prefilter(
        policy, library_html=library_html, registry_payload=registry_payload, installed=installed
    )
    assert result.skip is False
    ids = {c.model_id for c in result.candidates}
    assert "code-model" in ids
    assert "embed-model" not in ids  # filtered out by functionality
