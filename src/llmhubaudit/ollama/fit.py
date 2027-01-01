"""Ollama model fit estimation (issue #13, steps 1-3).

Pure, standard-library-only estimation of whether a model fits the target
machine. No network, no Ollama calls, no model loading: fully testable
without a Mac.

Formulas (all from issue #13):
    usable = min(gpu_budget, RAM - os_reserve) - safety_margin
    est_total = weights + KV cache(context under test, KV type) + runtime_overhead

KV cache (f16, 2 bytes per element):
    full attention: 2 * layers * kv_heads * head_dim * context_tokens * 2
    sliding window: 2 * layers * kv_heads * head_dim * min(context_tokens,
        sliding_window) * 2
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MachineProfile:
    """Machine-derived fit parameters (null values are derived at runtime)."""

    profile: str
    gpu_budget_gib: float | None
    gpu_budget_fallback_fraction: float
    os_reserve_gib: float
    safety_margin_gib: float
    runtime_overhead_gib: float
    kv_cache_type: str
    context_tokens: int | None


@dataclass(frozen=True)
class FitResult:
    """Result of the pre-filter fit check."""

    verdict: str  # "candidate:exact", "candidate:coarse", or "reject:<reason>"
    est_total_gib: float
    usable_gib: float
    weights_gib: float
    kv_gib: float
    overhead_gib: float
    reason: str = ""

    @property
    def fits(self) -> bool:
        return self.verdict.startswith("candidate:")

    @property
    def rejected(self) -> bool:
        return self.verdict.startswith("reject:")


def _gib(bytes_value: int | float | None) -> float:
    if bytes_value is None:
        return 0.0
    return float(bytes_value) / (1024**3)


def kv_cache_gib(
    layers: int | None,
    kv_heads: int | None,
    head_dim: int | None,
    context_tokens: int,
    kv_cache_type: str,
    sliding_window: int | None = None,
) -> float:
    """Estimate KV cache size in GiB.

    KV stores both key and value: 2 * layers * kv_heads * head_dim * seq_len *
    element_size. With sliding window, seq_len is capped at the window.
    """
    if layers is None or kv_heads is None or head_dim is None:
        return 0.0
    element_size = 2 if kv_cache_type == "f16" else 4
    seq_len = context_tokens
    if sliding_window is not None and sliding_window > 0:
        seq_len = min(context_tokens, sliding_window)
    bytes_value = 2 * layers * kv_heads * head_dim * seq_len * element_size
    return _gib(bytes_value)


def estimate_fit(
    weights_bytes: int,
    machine: MachineProfile,
    *,
    layers: int | None = None,
    kv_heads: int | None = None,
    head_dim: int | None = None,
    context_tokens: int | None = None,
    sliding_window: int | None = None,
) -> FitResult:
    """Estimate whether a model fits the machine.

    Returns ``candidate:exact`` when all model parameters are known and the
    estimate fits, ``candidate:coarse`` when some parameters are unknown
    (weights-only comparison), or ``reject:<reason>`` when the model cannot
    fit.
    """
    context = context_tokens if context_tokens is not None else machine.context_tokens
    if context is None:
        context = 0

    weights_gib = _gib(weights_bytes)
    overhead_gib = machine.runtime_overhead_gib

    # GPU budget: reported by Ollama > Metal recommendedMaxWorkingSetSize >
    # policy override > fallback fraction of RAM. RAM is not passed in here;
    # the caller supplies gpu_budget_gib directly when known, otherwise the
    # fallback fraction is applied to a caller-supplied RAM. Since RAM is not
    # a field of MachineProfile (derived at runtime), gpu_budget_gib must be
    # resolved by the caller before calling this function.
    gpu_budget_gib = machine.gpu_budget_gib

    usable_gib = (
        gpu_budget_gib - machine.os_reserve_gib - machine.safety_margin_gib
        if gpu_budget_gib is not None
        else 0.0
    )

    kv_gib = kv_cache_gib(
        layers, kv_heads, head_dim, context, machine.kv_cache_type, sliding_window
    )
    est_total_gib = weights_gib + kv_gib + overhead_gib

    if weights_gib > usable_gib:
        return FitResult(
            verdict=f"reject:weights {weights_gib:.2f} GiB > usable {usable_gib:.2f} GiB",
            est_total_gib=est_total_gib,
            usable_gib=usable_gib,
            weights_gib=weights_gib,
            kv_gib=kv_gib,
            overhead_gib=overhead_gib,
            reason="weights alone cannot fit",
        )

    if est_total_gib > usable_gib:
        return FitResult(
            verdict=f"reject:est_total {est_total_gib:.2f} GiB > usable {usable_gib:.2f} GiB",
            est_total_gib=est_total_gib,
            usable_gib=usable_gib,
            weights_gib=weights_gib,
            kv_gib=kv_gib,
            overhead_gib=overhead_gib,
            reason="estimated total cannot fit",
        )

    exact = all(v is not None for v in (layers, kv_heads, head_dim)) and context > 0
    kind = "exact" if exact else "coarse"
    return FitResult(
        verdict=f"candidate:{kind}",
        est_total_gib=est_total_gib,
        usable_gib=usable_gib,
        weights_gib=weights_gib,
        kv_gib=kv_gib,
        overhead_gib=overhead_gib,
        reason="",
    )


def load_machine_profile(ollama_policy: dict[str, Any]) -> MachineProfile:
    """Build a :class:`MachineProfile` from the ollama policy section."""
    machine = ollama_policy.get("machine", {})
    if not isinstance(machine, dict):
        machine = {}
    return MachineProfile(
        profile=str(machine.get("profile", "unknown")),
        gpu_budget_gib=machine.get("gpu_budget_gib"),
        gpu_budget_fallback_fraction=float(machine.get("gpu_budget_fallback_fraction", 0.66)),
        os_reserve_gib=float(machine.get("os_reserve_gib", 5)),
        safety_margin_gib=float(machine.get("safety_margin_gib", 1)),
        runtime_overhead_gib=float(machine.get("runtime_overhead_gib", 1)),
        kv_cache_type=str(machine.get("kv_cache_type", "f16")),
        context_tokens=machine.get("context_tokens"),
    )
