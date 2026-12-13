"""Unit tests for the Ollama metrics module (percentile, timing, score)."""

from __future__ import annotations

from llmhubaudit.ollama.metrics import (
    _extract_timing,
    _percentile,
    compute_score,
    detect_cpu_fallback,
)


class TestPercentile:
    def test_empty(self):
        assert _percentile([], 50) == 0.0

    def test_single(self):
        assert _percentile([10.0], 50) == 10.0

    def test_p50(self):
        assert _percentile([1, 2, 3, 4, 5], 50) == 3.0

    def test_p95(self):
        assert _percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95) == 10.0


class TestExtractTiming:
    def test_basic(self):
        meta = {
            "load_duration": 1_000_000_000,
            "prompt_eval_count": 10,
            "prompt_eval_duration": 500_000_000,
            "eval_count": 20,
            "eval_duration": 1_000_000_000,
            "total_duration": 2_000_000_000,
        }
        t = _extract_timing(meta, 2.0)
        assert t["load_duration_ms"] == 1000.0
        assert t["prompt_eval_count"] == 10
        assert t["prompt_eval_duration_ms"] == 500.0
        assert t["eval_count"] == 20
        assert t["eval_duration_ms"] == 1000.0
        assert t["total_duration_ms"] == 2000.0
        assert t["prefill_tps"] == 20.0
        assert t["decode_tps"] == 20.0

    def test_missing_values(self):
        t = _extract_timing({}, 0.0)
        assert t["load_duration_ms"] == 0.0
        assert t["prompt_eval_count"] == ""
        assert t["prefill_tps"] == ""
        assert t["decode_tps"] == ""


class TestComputeScore:
    def test_non_success_returns_zero(self):
        assert compute_score({"status": "FAILED_PULL"}) == 0.0
        assert compute_score({"status": "PARTIAL_COLD_OK"}) == 0.0
        assert compute_score({"status": "CRASH_SERVER_DOWN"}) == 0.0

    def test_success_basic(self):
        r = {
            "status": "SUCCESS",
            "timing": {"decode_tps": 50.0},
            "resources": {"swap_out_mb": 0, "ps_gpu_pct": 100},
            "ttft_warm_ms": 100,
        }
        score = compute_score(r)
        assert score > 0
        assert isinstance(score, float)

    def test_swap_penalty(self):
        r_low_swap = {
            "status": "SUCCESS",
            "timing": {"decode_tps": 50.0},
            "resources": {"swap_out_mb": 0, "ps_gpu_pct": 100},
            "ttft_warm_ms": 100,
        }
        r_high_swap = {
            "status": "SUCCESS",
            "timing": {"decode_tps": 50.0},
            "resources": {"swap_out_mb": 1000, "ps_gpu_pct": 100},
            "ttft_warm_ms": 100,
        }
        assert compute_score(r_high_swap) < compute_score(r_low_swap)

    def test_unknown_gpu_neutral(self):
        r = {
            "status": "SUCCESS",
            "timing": {"decode_tps": 50.0},
            "resources": {"swap_out_mb": 0, "ps_gpu_pct": ""},
            "ttft_warm_ms": 100,
        }
        score = compute_score(r)
        assert score > 0


class TestDetectCpuFallback:
    """Tests for detect_cpu_fallback (Issue #6)."""

    def test_gpu_fully_used_no_fallback(self):
        assert detect_cpu_fallback(ps_gpu_pct=100.0) is False

    def test_gpu_99_fallback(self):
        assert detect_cpu_fallback(ps_gpu_pct=99.0) is True

    def test_gpu_39_fallback(self):
        assert detect_cpu_fallback(ps_gpu_pct=39.0) is True

    def test_gpu_zero_fallback(self):
        assert detect_cpu_fallback(ps_gpu_pct=0.0) is True

    def test_gpu_unknown_no_fallback(self):
        assert detect_cpu_fallback(ps_gpu_pct="") is False
        assert detect_cpu_fallback(ps_gpu_pct=None) is False

    def test_gpu_invalid_no_fallback(self):
        assert detect_cpu_fallback(ps_gpu_pct="n/a") is False


class TestSamplerCpuFallbackCheck:
    """Tests for CPU fallback check logging in Sampler (Issue #6)."""

    def test_check_ps_logs_and_flags_fallback(self, monkeypatch):
        """_check_ps should log ps_gpu_pct and set cpu_fallback_detected when < 100."""
        import llmhubaudit.ollama.metrics as metrics_mod

        model_entry = {
            "name": "granite4.1-guardian:8b-bf16",
            "size": 18_000_000_000,
            "size_vram": 0,
            "context_length": 4096,
        }

        def fake_get(url, timeout=5):
            class R:
                status_code = 200

                def raise_for_status(self):
                    pass

                def json(self):
                    return {"models": [model_entry]}

            return R()

        monkeypatch.setattr(metrics_mod.requests, "get", fake_get)
        monkeypatch.setattr(metrics_mod, "SAMPLE_SEC", 0.01)
        monkeypatch.setattr(metrics_mod, "CPU_FALLBACK_CHECK_INTERVAL_S", 0.02)

        sampler = metrics_mod.Sampler("granite4.1-guardian:8b-bf16")
        sampler.start()
        import time as _time

        _time.sleep(0.05)
        sampler.stop()
        sampler.join(timeout=5)

        assert sampler.cpu_fallback_detected is True
