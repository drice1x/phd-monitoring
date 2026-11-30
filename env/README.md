# Pinned environment (Auftrag 004 Teil A)

One venv for training (SFT/LoRA), generation/serving with the vLLM fork, monitoring code, Inspect and tests.

```bash
bash env/build_env.sh            # -> ./.venv, rewrites env/requirements.lock
HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
```

## Composition

| Layer | Source | Pinned by |
|---|---|---|
| Base package set | `pip freeze` of the old vLLM-fork venv that ran on the L40 (`/home/patrick/vllmPatrick/venv`): torch 2.10.0 (+cu128), transformers 4.57.6, numpy 2.2.6, openai 2.24.0, … | `env/base-vllm-fork.constraints.txt` |
| Deviations from the base | `fsspec 2026.9.0→2026.6.0`, `python-dateutil 4.0.0→2.9.0.post0`, `multidict 7.2.1→6.9.1` (required by `datasets`/`inspect-ai`; in the base set these are only lower-bounded dependencies) | `env/overrides.txt` |
| vLLM fork | `vllmPatrick` commit **`3dd09b0`** (`3dd09b01412673f8f8212cfc4d1208d8ba95851d`), exported read-only with `git archive` to `/home/patrick/phd-artifacts/vllm-fork/<commit>/` and installed editable; nothing is copied into this repo and the freeze branch is not checked out | `build_env.sh` (`FORK_COMMIT`) |
| vLLM native binaries | official `vllm-0.17.0` wheel (sha256 `0296670a…`), used via `VLLM_USE_PRECOMPILED=1` (no CUDA build) | `build_env.sh` (`WHEEL_SHA`) |
| Added packages | peft 0.17.1, trl 0.24.0, accelerate 1.10.1, datasets 5.0.1, scikit-learn 1.9.0, pytest 8.3.4, inspect-ai 0.3.292 | `env/requirements.in` |
| Full result | 276 pinned packages + the editable fork line | `env/requirements.lock` |

Checked: Python 3.12.3, NVIDIA L40, driver 580.173.02, CUDA runtime 12.8; `vllm.__version__ = 0.17.0+fork.3dd09b0`
imported from the fork export; `pytest` 40/40 green (`HF_HUB_OFFLINE=1`).

## Notes

- The fork **always** builds its monitor runtime (`vllm/monitoring/default_config.py`; profile via
  `VLLM_MONITOR_PROFILE=qwen|deepseek`, artifacts via `VLLM_MONITOR_ARTIFACT_ROOT`, default the old repo).
  Steering defaults to `disabled`, so generated tokens are not changed by the monitor. Runs that do not use the
  monitor must still record which SAE/classifier dirs the server loaded.
- Training scripts load models from the pinned HF snapshots (`experiments/sft/sft_common.py: MODELS`) offline.
- Rebuilding from scratch needs network access once (PyPI + the vLLM wheel); the wheel is cached under
  `/home/patrick/phd-artifacts/wheels/`.
