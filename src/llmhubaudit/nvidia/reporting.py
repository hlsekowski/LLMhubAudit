"""Reporting for the NVIDIA model drift audit."""

from __future__ import annotations

from typing import Any


def candidate_details(
    model_id: str,
    entries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    entry = entries.get(model_id, {})
    context = entry.get("context_length") or entry.get("context") or entry.get("max_input_tokens")
    output = entry.get("output_limit") or entry.get("max_output_tokens") or entry.get("output")
    name = entry.get("name") or entry.get("display_name") or model_id
    details = {
        "name": name if isinstance(name, str) else model_id,
        "context": context if isinstance(context, int) else "not reported by catalog",
        "output": output if isinstance(output, int) else "not reported by catalog",
        "source": entry.get("source", "integrate.api.nvidia.com/v1/models"),
    }
    return details


def format_report(
    to_add: set[str],
    to_remove: set[str],
    details: dict[str, dict[str, Any]],
) -> str:
    lines = ["NVIDIA MODEL DRIFT REPORT"]
    lines.append("CANDIDATES_TO_ADD")
    if not to_add:
        lines.append("(none)")
    for model_id in sorted(to_add):
        item = details.get(model_id, {})
        lines.append(
            f"- {model_id}: name={item.get('name', model_id)}, "
            f"context={item.get('context', 'not reported')}, "
            f"output={item.get('output', 'not reported')}, "
            f"source=https://build.nvidia.com/{model_id}"
        )
    lines.append("CANDIDATES_TO_REMOVE")
    if not to_remove:
        lines.append("(none)")
    for model_id in sorted(to_remove):
        lines.append(f"- {model_id}")
    return "\n".join(lines)
