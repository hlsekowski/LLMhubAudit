"""Unit tests for the Ollama fit estimator (issue #13, steps 1-3)."""

from __future__ import annotations

from llmhubaudit.ollama.fit import (
    FitResult,
    MachineProfile,
    estimate_fit,
    kv_cache_gib,
    load_machine_profile,
)


def _machine(**overrides) -> MachineProfile:
    base = dict(
        profile="macbook-air-m4-16gb",
        gpu_budget_gib=20.0,
        gpu_budget_fallback_fraction=0.66,
        os_reserve_gib=5.0,
        safety_margin_gib=1.0,
        runtime_overhead_gib=1.0,
        kv_cache_type="f16",
        context_tokens=32768,
    )
    base.update(overrides)
    return MachineProfile(**base)


def test_kv_cache_full_attention():
    # 2 * layers * kv_heads * head_dim * seq_len * 2 bytes
    gib = kv_cache_gib(layers=32, kv_heads=8, head_dim=128, context_tokens=32768, kv_cache_type="f16")
    expected = 2 * 32 * 8 * 128 * 32768 * 2 / (1024 ** 3)
    assert abs(gib - expected) < 1e-6


def test_kv_cache_sliding_window_caps_seq_len():
    full = kv_cache_gib(
        layers=32, kv_heads=8, head_dim=128, context_tokens=32768,
        kv_cache_type="f16", sliding_window=4096,
    )
    uncapped = kv_cache_gib(
        layers=32, kv_heads=8, head_dim=128, context_tokens=32768,
        kv_cache_type="f16",
    )
    assert full < uncapped
    expected = 2 * 32 * 8 * 128 * 4096 * 2 / (1024 ** 3)
    assert abs(full - expected) < 1e-6


def test_kv_cache_unknown_params_zero():
    assert kv_cache_gib(None, None, None, 32768, "f16") == 0.0


def test_fit_candidate_exact():
    # gemma4-12b-32k anchor: ~12 GB weights, KV ~4 GiB, overhead 1 GiB,
    # usable = 30 - 5 - 1 = 24 GiB -> fits.
    m = _machine(gpu_budget_gib=30.0)
    result = estimate_fit(
        weights_bytes=int(12 * 1024 ** 3),
        machine=m,
        layers=32, kv_heads=8, head_dim=128, context_tokens=32768,
    )
    assert result.fits
    assert result.verdict == "candidate:exact"


def test_fit_candidate_coarse_unknown_params():
    m = _machine(gpu_budget_gib=30.0)
    result = estimate_fit(
        weights_bytes=int(12 * 1024 ** 3),
        machine=m,
    )
    assert result.fits
    assert result.verdict == "candidate:coarse"


def test_fit_reject_weights_too_large():
    # ~17 GB model cannot fit in 14 GiB usable (20 - 5 - 1).
    m = _machine(gpu_budget_gib=20.0)
    result = estimate_fit(
        weights_bytes=int(17 * 1024 ** 3),
        machine=m,
        layers=32, kv_heads=8, head_dim=128, context_tokens=32768,
    )
    assert result.rejected
    assert result.verdict.startswith("reject:")
    assert "weights" in result.reason


def test_fit_reject_est_total_too_large():
    # weights fit but est_total (weights + KV + overhead) exceeds usable.
    m = _machine(gpu_budget_gib=20.0)  # usable = 14 GiB
    result = estimate_fit(
        weights_bytes=int(10 * 1024 ** 3),
        machine=m,
        layers=80, kv_heads=64, head_dim=128, context_tokens=131072,
    )
    assert result.rejected
    assert result.verdict.startswith("reject:")
    assert "estimated total" in result.reason


def test_load_machine_profile_defaults():
    policy = {
        "schema_version": 2,
        "ollama": {
            "machine": {"profile": "macbook-air-m4-16gb"},
        },
    }
    profile = load_machine_profile(policy["ollama"])
    assert profile.profile == "macbook-air-m4-16gb"
    assert profile.os_reserve_gib == 5.0
    assert profile.safety_margin_gib == 1.0
    assert profile.runtime_overhead_gib == 1.0
    assert profile.kv_cache_type == "f16"
    assert profile.gpu_budget_gib is None


def test_fit_result_properties():
    r = FitResult("candidate:exact", 10.0, 20.0, 8.0, 1.0, 1.0)
    assert r.fits
    assert not r.rejected
    r2 = FitResult("reject:weights too big", 30.0, 20.0, 25.0, 4.0, 1.0, "weights too big")
    assert not r2.fits
    assert r2.rejected
