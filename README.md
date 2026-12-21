# LLMhubAudit
Audits configured LLM models against what is actually available and fits, for hosted free endpoints and local Ollama

## Ollama module (`llmhubaudit.ollama`)

Pulls, tests, and prunes Ollama models that support tool calling. Measures
cold/warm latency, resource usage (RSS, CPU, swap), and stores results in a
CSV. Implements resumption, interruption handling, and a composite score.

Install the Ollama extra:

```bash
pip install -e ".[ollama]"
```

Run the CLI:

```bash
python -m llmhubaudit.ollama.cli <model> [options]
```

See [`docs/ollama.md`](docs/ollama.md) for the full CLI reference, status
codes, and module layout.

## NVIDIA model drift script

`scripts/nvidia/check_nvidia_model_drift.py` is a standalone audit script that reports NVIDIA
model candidates for the opt-in OpenCode drift check. It loads `models_policy.json` and
`opencode.json` from the repo root, discovers NVIDIA catalog models, smoke-tests them, and
reports candidates to add or remove without mutating any config. It uses only the Python
standard library and requires no third-party dependencies.

Copy `models_policy.example.json` to `models_policy.json` and `opencode.example.json` to
`opencode.json`, then run:

```bash
python scripts/nvidia/check_nvidia_model_drift.py
```

