# LLMhubAudit — Agent Guidance

## Project overview

`llmhubaudit` is a Python 3.13 package (src layout) for auditing LLM hubs. It is intentionally a minimal shell: the package itself has no runtime dependencies. Hub-specific audit code lives either under `scripts/` (standalone scripts that do not import from `llmhubaudit`) or inside hub packages under `src/llmhubaudit/` (for example `llmhubaudit.ollama` and `llmhubaudit.nvidia`).

## Directory structure

```
LLMhubAudit/
├── AGENTS.md                 # this file
├── LICENSE
├── README.md
├── pyproject.toml            # package metadata + ruff/black/isort/mypy/pytest config
├── requirements.txt          # package runtime deps (none)
├── requirements-dev.txt      # dev tooling
├── requirements-test.txt     # test tooling
├── config.example.yaml       # example YAML config (copy to config.yaml)
├── models_policy.example.json  # example NVIDIA model policy (copy to models_policy.json)
├── opencode.example.json     # example OpenCode config (copy to opencode.json)
├── .github/workflows/ci.yml  # GitHub Actions CI
├── .pre-commit-config.yaml   # pre-commit hooks
├── .gitignore
├── src/llmhubaudit/__init__.py   # package init (__version__ = "0.1.0")
├── src/llmhubaudit/nvidia/       # NVIDIA audit package
│   ├── __init__.py               # docstring only
│   ├── cli.py                    # main() entry point
│   ├── config.py                 # POLICY_PATH, CONFIG_PATH, load_policy, load_config, configured_nvidia_models, read_api_key
│   ├── client.py                 # http_json, http_text
│   ├── discovery.py              # catalog_model_ids, catalog_entries, matches_functionality, matched_models, discover_catalog
│   ├── runner.py                 # smoke_with_retries, chat_smoke, compare_candidates
│   └── reporting.py              # candidate_details, format_report
├── tests/__init__.py         # tests package placeholder
└── src/llmhubaudit/ollama/   # Ollama audit package
```

## Key rules

- The `llmhubaudit.ollama` package (under `src/llmhubaudit/ollama/`) is the Ollama audit package.
- The `llmhubaudit` package has **no runtime dependencies** (`dependencies = []` in `pyproject.toml`). Hub-specific deps (ollama, requests, psutil, etc.) belong in the scripts that use them.
- Python minimum version: **3.13**.
- Ruff excludes `scripts/` from linting (`exclude = ["scripts"]` in `pyproject.toml`).

## Common commands

```bash
# Install package + dev tooling
pip install -e ".[dev]"

# Run ruff on the package source (scripts excluded by config)
ruff check src

# Run ruff format check
ruff format --check src

# Install pre-commit hooks
pre-commit install

# Run all pre-commit hooks
pre-commit run --all-files
```

## CI

`.github/workflows/ci.yml` runs on push/PR to `main`/`master`:
1. **lint** — ruff check, ruff format, black, isort, codespell
2. **type-check** — mypy --strict src
3. **security** — bandit -r src
4. **test** — pytest with coverage (currently no tests; placeholder)
5. **build** — python -m build + twine check (depends on all above)

## Adding a new hub script

1. Create `scripts/<hub>/<script>.py` as a standalone script, or a hub package under `src/llmhubaudit/<hub>/`.
2. Do not import from `llmhubaudit` in standalone scripts.
3. Declare any third-party deps the script needs in the script's docstring or a hub-specific requirements file.
4. Ruff ignores `scripts/`, so standalone scripts won't fail lint hooks; packages under `src/` are linted and type-checked.

## NVIDIA model drift audit

`llmhubaudit.nvidia.cli` reports NVIDIA model candidates for the opt-in OpenCode drift check
(moved from hlsekowski/sdd4gh in issue #5). It loads `models_policy.json` and `opencode.json`
from the current directory, discovers NVIDIA catalog models, smoke-tests them, and reports
candidates to add or remove without mutating any config. Copy `models_policy.example.json` and
`opencode.example.json` to their non-example names to run it. It uses only the Python standard
library and requires no third-party dependencies.

Run it as a module:

```bash
python -m llmhubaudit.nvidia.cli
```

