"""NVIDIA model drift audit module for LLMhubAudit.

Reports NVIDIA model candidates for the opt-in OpenCode drift check.
Loads models_policy.json and opencode.json from the current directory,
discovers NVIDIA catalog models, smoke-tests them, and reports candidates
to add or remove without mutating any config.

"""
