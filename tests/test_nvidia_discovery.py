"""Unit tests for the NVIDIA model drift audit modules."""

from __future__ import annotations

from llmhubaudit.nvidia.config import load_policy, resolve_functionalities
from llmhubaudit.nvidia.discovery import (
    catalog_entries,
    catalog_model_ids,
    matches_functionality,
    matched_models,
)
from llmhubaudit.nvidia.reporting import candidate_details, format_report
from llmhubaudit.nvidia.runner import compare_candidates, smoke_with_retries


class TestMatchesFunctionality:
    """Tests for matches_functionality include/exclude pattern handling."""

    def test_positive_pattern_matches(self):
        assert matches_functionality("nvidia/nemotron-code", {"name_patterns": ["*code*"]}) is True

    def test_positive_pattern_no_match(self):
        assert matches_functionality("nvidia/nemotron-chat", {"name_patterns": ["*code*"]}) is False

    def test_negative_exclude_pattern(self):
        assert (
            matches_functionality(
                "nvidia/nemotron-code",
                {"name_patterns": ["*", "!*-code*"]},
            )
            is False
        )

    def test_negative_exclude_does_not_exclude_other(self):
        assert (
            matches_functionality(
                "nvidia/nemotron-chat",
                {"name_patterns": ["*", "!*-code*"]},
            )
            is True
        )

    def test_no_positive_returns_false(self):
        assert matches_functionality("nvidia/foo", {"name_patterns": ["!*-code*"]}) is False

    def test_missing_patterns_returns_false(self):
        assert matches_functionality("nvidia/foo", {}) is False


class TestCatalogParsing:
    """Tests for catalog_model_ids and catalog_entries payload handling."""

    def test_catalog_model_ids_valid(self):
        payload = {
            "data": [
                {"id": "nvidia/nemotron-a"},
                {"id": "nvidia/nemotron-b"},
                {"id": "nvidia/nemotron-a"},
            ]
        }
        assert catalog_model_ids(payload) == {"nvidia/nemotron-a", "nvidia/nemotron-b"}

    def test_catalog_model_ids_malformed(self):
        assert catalog_model_ids({"data": "not a list"}) == set()
        assert catalog_model_ids({"data": [{"name": "no id"}]}) == set()
        assert catalog_model_ids("not a dict") == set()
        assert catalog_model_ids(None) == set()

    def test_catalog_entries_valid(self):
        payload = {
            "data": [
                {"id": "nvidia/a", "context_length": 4096},
                {"id": "nvidia/b", "context_length": 8192},
            ]
        }
        entries = catalog_entries(payload)
        assert entries["nvidia/a"]["context_length"] == 4096
        assert entries["nvidia/b"]["context_length"] == 8192

    def test_catalog_entries_malformed(self):
        assert catalog_entries({"data": "not a list"}) == {}
        assert catalog_entries({"data": [{"name": "no id"}]}) == {}
        assert catalog_entries("not a dict") == {}
        assert catalog_entries(None) == {}


class TestCompareCandidates:
    """Tests for compare_candidates add/remove logic."""

    def test_add_and_remove(self):
        configured = {"nvidia/a", "nvidia/b"}
        discovered = {"nvidia/a", "nvidia/c"}
        smoke_passed = {"nvidia/a", "nvidia/c"}
        to_add, to_remove = compare_candidates(configured, discovered, smoke_passed)
        assert to_add == {"nvidia/c"}
        assert to_remove == {"nvidia/b"}

    def test_no_drift(self):
        configured = {"nvidia/a"}
        discovered = {"nvidia/a"}
        smoke_passed = {"nvidia/a"}
        to_add, to_remove = compare_candidates(configured, discovered, smoke_passed)
        assert to_add == set()
        assert to_remove == set()

    def test_smoke_failed_configured_removed(self):
        configured = {"nvidia/a"}
        discovered = {"nvidia/a"}
        smoke_passed = set()
        to_add, to_remove = compare_candidates(configured, discovered, smoke_passed)
        assert to_add == set()
        assert to_remove == {"nvidia/a"}


class TestSmokeWithRetries:
    """Tests for smoke_with_retries retry behavior."""

    def test_passes_first_attempt(self):
        calls = 0

        def smoke():
            nonlocal calls
            calls += 1
            return True

        assert smoke_with_retries("m", smoke, attempts=3, delay_seconds=0) is True
        assert calls == 1

    def test_passes_after_retries(self):
        calls = 0

        def smoke():
            nonlocal calls
            calls += 1
            return calls == 3

        assert smoke_with_retries("m", smoke, attempts=5, delay_seconds=0) is True
        assert calls == 3

    def test_fails_all_attempts(self):
        calls = 0

        def smoke():
            nonlocal calls
            calls += 1
            return False

        assert smoke_with_retries("m", smoke, attempts=3, delay_seconds=0) is False
        assert calls == 3

    def test_raises_do_not_crash(self):
        calls = 0

        def smoke():
            nonlocal calls
            calls += 1
            if calls < 2:
                raise RuntimeError("boom")
            return True

        assert smoke_with_retries("m", smoke, attempts=3, delay_seconds=0) is True
        assert calls == 2


class TestLoadPolicy:
    """Tests for load_policy error handling."""

    def test_missing_file(self, tmp_path, monkeypatch):
        bad = tmp_path / "nope.json"
        try:
            load_policy(bad)
        except RuntimeError as error:
            assert "cannot load model policy" in str(error)
        else:  # pragma: no cover - should not reach
            raise AssertionError("expected RuntimeError")

    def test_bad_json(self, tmp_path, monkeypatch):
        bad = tmp_path / "bad.json"
        bad.write_text("{not json")
        try:
            load_policy(bad)
        except RuntimeError as error:
            assert "cannot load model policy" in str(error)
        else:  # pragma: no cover - should not reach
            raise AssertionError("expected RuntimeError")

    def test_wrong_schema(self, tmp_path, monkeypatch):
        bad = tmp_path / "bad.json"
        bad.write_text('{"schema_version": 3}')
        try:
            load_policy(bad)
        except RuntimeError as error:
            assert "unsupported models_policy.json schema_version" in str(error)
        else:  # pragma: no cover - should not reach
            raise AssertionError("expected RuntimeError")

    def test_schema_version_2_loads(self, tmp_path, monkeypatch):
        bad = tmp_path / "policy.json"
        bad.write_text(
            '{"schema_version": 2, "nvidia": {}, "functionalities": []}'
        )
        policy = load_policy(bad)
        assert policy["schema_version"] == 2

    def test_missing_nvidia(self, tmp_path, monkeypatch):
        bad = tmp_path / "bad.json"
        bad.write_text('{"schema_version": 1}')
        try:
            load_policy(bad)
        except RuntimeError as error:
            assert "has no nvidia policy" in str(error)
        else:  # pragma: no cover - should not reach
            raise AssertionError("expected RuntimeError")


class TestResolveFunctionalities:
    """Tests for resolve_functionalities across schema versions."""

    def test_schema_v1_inline_functionalities(self):
        policy = {
            "schema_version": 1,
            "nvidia": {
                "functionalities": [
                    {"id": "coding", "name_patterns": ["*code*"]},
                ]
            },
        }
        assert resolve_functionalities(policy) == [
            {"id": "coding", "name_patterns": ["*code*"]}
        ]

    def test_schema_v2_id_refs(self):
        policy = {
            "schema_version": 2,
            "functionalities": [
                {"id": "coding", "name_patterns": ["*code*"]},
                {"id": "general-purpose", "name_patterns": ["*"]},
            ],
            "nvidia": {
                "functionalities": ["coding", "general-purpose"],
            },
        }
        assert resolve_functionalities(policy) == [
            {"id": "coding", "name_patterns": ["*code*"]},
            {"id": "general-purpose", "name_patterns": ["*"]},
        ]

    def test_schema_v2_unknown_id_skipped(self):
        policy = {
            "schema_version": 2,
            "functionalities": [
                {"id": "coding", "name_patterns": ["*code*"]},
            ],
            "nvidia": {
                "functionalities": ["coding", "does-not-exist"],
            },
        }
        assert resolve_functionalities(policy) == [
            {"id": "coding", "name_patterns": ["*code*"]}
        ]

    def test_missing_functionalities_returns_empty(self):
        assert resolve_functionalities({"schema_version": 2, "nvidia": {}}) == []
    """Tests for matched_models policy filtering."""

    def test_matches_functionality(self):
        policy = {
            "nvidia": {
                "functionalities": [
                    {"name_patterns": ["*code*"]},
                    {"name_patterns": ["*", "!*-embedding*"]},
                ]
            }
        }
        assert matched_models(
            {"nvidia/code-a", "nvidia/text-embedding-b", "nvidia/chat-c"}, policy
        ) == {
            "nvidia/code-a",
            "nvidia/chat-c",
        }


class TestReporting:
    """Tests for candidate_details and format_report."""

    def test_candidate_details_defaults(self):
        details = candidate_details("nvidia/foo", {})
        assert details["name"] == "nvidia/foo"
        assert details["context"] == "not reported by catalog"
        assert details["output"] == "not reported by catalog"

    def test_format_report_empty(self):
        report = format_report(set(), set(), {})
        assert "CANDIDATES_TO_ADD" in report
        assert "CANDIDATES_TO_REMOVE" in report
        assert "(none)" in report

    def test_format_report_with_entries(self):
        details = {
            "nvidia/foo": {
                "name": "Foo",
                "context": 4096,
                "output": 512,
                "source": "integrate.api.nvidia.com/v1/models",
            }
        }
        report = format_report({"nvidia/foo"}, set(), details)
        assert "- nvidia/foo: name=Foo, context=4096, output=512" in report


class TestMainExitCodes:
    """Tests for main() exit codes under monkeypatched dependencies."""

    def _make_policy(self):
        return {
            "schema_version": 1,
            "nvidia": {
                "catalog_url": "https://example.com/catalog",
                "chat_url": "https://example.com/chat",
                "api_key_file": "~/.secrets/nvidia_key",
                "functionalities": [
                    {"name_patterns": ["*"], "smoke_prompt": "Answer with exactly the word OK."}
                ],
                "smoke": {
                    "timeout_seconds": 1,
                    "delay_seconds": 0,
                    "existing_attempts": 1,
                    "candidate_attempts": 1,
                    "max_tokens": 64,
                    "temperature": 0,
                },
            },
        }

    def test_no_drift_returns_zero(self, monkeypatch):
        import llmhubaudit.nvidia.cli as cli

        policy = self._make_policy()
        monkeypatch.setattr(cli, "load_policy", lambda: policy)
        monkeypatch.setattr(cli, "read_api_key", lambda _: "key")
        monkeypatch.setattr(cli, "load_config", lambda: {"providers": {"nvidia": {"models": {"nvidia/foo": {}}}}})
        monkeypatch.setattr(
            cli,
            "discover_catalog",
            lambda p, k: ({"nvidia/foo"}, {"nvidia/foo": {"id": "nvidia/foo"}}),
        )
        monkeypatch.setattr(cli, "matched_models", lambda ids, p: {"nvidia/foo"})
        monkeypatch.setattr(cli, "smoke_with_retries", lambda *a, **kw: True)
        assert cli.main() == 0

    def test_drift_returns_one(self, monkeypatch):
        import llmhubaudit.nvidia.cli as cli

        policy = self._make_policy()
        monkeypatch.setattr(cli, "load_policy", lambda: policy)
        monkeypatch.setattr(cli, "read_api_key", lambda _: "key")
        monkeypatch.setattr(cli, "load_config", lambda: {"providers": {"nvidia": {"models": {}}}})
        monkeypatch.setattr(
            cli,
            "discover_catalog",
            lambda p, k: ({"nvidia/foo"}, {"nvidia/foo": {"id": "nvidia/foo"}}),
        )
        monkeypatch.setattr(cli, "matched_models", lambda ids, p: {"nvidia/foo"})
        monkeypatch.setattr(cli, "smoke_with_retries", lambda *a, **kw: True)
        assert cli.main() == 1

    def test_failure_returns_one(self, monkeypatch):
        import llmhubaudit.nvidia.cli as cli

        monkeypatch.setattr(cli, "load_policy", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        assert cli.main() == 1
