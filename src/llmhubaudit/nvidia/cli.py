"""CLI entry point for the NVIDIA model drift audit."""

from __future__ import annotations

import sys

from .config import (
    configured_nvidia_models,
    load_config,
    load_policy,
    read_api_key,
)
from .discovery import discover_catalog, matched_models, matches_functionality
from .reporting import candidate_details, format_report
from .runner import chat_smoke, compare_candidates, smoke_with_retries


def main() -> int:
    try:
        policy = load_policy()
        nvidia_policy = policy["nvidia"]
        api_key = read_api_key(nvidia_policy.get("api_key_file"))
        if not api_key:
            raise RuntimeError(
                "NVIDIA API key not found in ~/.secrets/nvidia_key; "
                "the live drift check requires the existing free-tier credential"
            )

        config = load_config()
        configured = configured_nvidia_models(config)
        discovered, entries = discover_catalog(nvidia_policy, api_key)
        matched = matched_models(discovered, policy)

        smoke_policy = nvidia_policy.get("smoke")
        if not isinstance(smoke_policy, dict):
            raise RuntimeError("NVIDIA smoke policy is incomplete")
        timeout_delay = float(smoke_policy.get("delay_seconds", 2))
        candidate_attempts = int(smoke_policy.get("candidate_attempts", 3))
        existing_attempts = int(smoke_policy.get("existing_attempts", 5))

        smoke_passed: set[str] = set()
        prompt_by_model: dict[str, str] = {}
        functionalities = nvidia_policy.get("functionalities", [])
        for model_id in matched:
            prompt = "Answer with exactly the word OK."
            for functionality in functionalities:
                if isinstance(functionality, dict) and matches_functionality(
                    model_id, functionality
                ):
                    prompt = str(functionality.get("smoke_prompt", prompt))
                    break
            prompt_by_model[model_id] = prompt

            attempts = existing_attempts if model_id in configured else candidate_attempts
            passed = smoke_with_retries(
                model_id,
                chat_smoke(model_id, prompt, nvidia_policy, api_key),
                attempts=attempts,
                delay_seconds=timeout_delay,
            )
            if passed:
                smoke_passed.add(model_id)

        to_add, to_remove = compare_candidates(configured, discovered, smoke_passed)
        # Configured models absent from discovery or present but unmatched by
        # policy are still checked if catalog discovery includes them.
        for model_id in configured & discovered:
            if model_id not in prompt_by_model:
                prompt = "Answer with exactly the word OK."
                attempts = existing_attempts
                passed = smoke_with_retries(
                    model_id,
                    chat_smoke(model_id, prompt, nvidia_policy, api_key),
                    attempts=attempts,
                    delay_seconds=timeout_delay,
                )
                if passed:
                    smoke_passed.add(model_id)
        to_add, to_remove = compare_candidates(configured, discovered, smoke_passed)

        details = {model_id: candidate_details(model_id, entries) for model_id in to_add}
        report = format_report(to_add, to_remove, details)
        print(report)
        return 1 if to_add or to_remove else 0
    except RuntimeError as error:
        print(f"NVIDIA MODEL DRIFT CHECK FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
