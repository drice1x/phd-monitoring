# vLLM fork (referenced, not copied)

| | |
|---|---|
| Repo path | `/home/patrick/vllmPatrick` (remote and push status: see `git -C … remote -v`; nothing pushed for this) |
| Branch for referencing | `freeze/2026-11-30` → **`3dd09b01412673f8f8212cfc4d1208d8ba95851d`** (do not check it out; read with `git show`) |
| Working branch at the time | `research/icml-fullpaper-audit` = `main` = `e40a3b22046f741d9f621ccac1b7e5d8d5e5a5fe` |
| Installation | editable install against the native binaries of the official vLLM 0.17.0 wheel (Torch 2.10.0); see `VENV_SETUP.md` in the fork. The wheel comes from PyPI with SHA256 `0296670a…158da` |
| Upstream base commit | **cannot be determined**. The fork has its own history: the first commit `f093d97` (2026-03-11, "Initial commit: modified vLLM for entropy tracking and GSM8K evaluation") imports 4,194 files of an already modified vLLM tree, with no upstream parent. Pinning the base would require comparing the file contents against upstream tags (network clone); not done. |

## Own commits after the import
`1f6c6bc` (2026-03-16), `62951ef` "entropy and monitor working" (2026-04-09; adds `vllm/monitoring/`), `b50e58e` "alfworld steering", the BALROG/alfworld submodules (`e21293b`, `c2c5231`), `e465f9d`, `e40a3b2`. On top of that the freeze commits `459831c`, `6d283b3`, `3dd09b0`, which include the working-tree changes to `llama.py`, `default_config.py`, `gpu_model_runner.py` and `steering.py`.

## Changed files: `git diff --stat f093d97 freeze/2026-11-30 -- vllm/`
30 files, +7,269/−177. Relevant for monitoring:

| File | Change | Role |
|---|---|---|
| `vllm/monitoring/artifacts.py` | new (375) | SAE/head loading, `normalize_like_workshop` (float32, **no** float16 downcast; differs from the replay normalization, see `monitoring/sae.py`) |
| `vllm/monitoring/runtime.py` | new (261) | live scoring in the engine |
| `vllm/monitoring/steering.py` | new (329) | activation steering (ch. 6) |
| `vllm/monitoring/factory.py`, `default_config.py`, `simple_layer_monitor.py` | new | configuration/factory |
| `vllm/v1/worker/gpu_model_runner.py` | +408/−… | hooks: hidden states, entropy, steering |
| `vllm/v1/worker/gpu/model_runner.py` | +220 | ditto (new runner path) |
| `vllm/model_executor/models/{llama,qwen2,falcon}.py` | ±100 each | expose layer outputs |
| `vllm/v1/sample/sampler.py`, `vllm/v1/engine/output_processor.py`, `vllm/outputs.py`, `vllm/v1/outputs.py`, `vllm/sampling_params.py`, `vllm/v1/core/sched/scheduler.py`, `vllm/v1/engine/__init__.py`, `vllm/v1/worker/gpu_input_batch.py` | small | pass entropy/monitor values through to the output |
| `vllm/entrypoints/openai/chat_completion/{protocol,serving}.py`, `monitoring_api.py` | small/new | expose monitor values in the API |
| `*1.py`, `*Original.py` (`serving1.py`, `outputs1.py`, `output_processor1.py`, `sampler1.py`, `llamaOriginal.py`, `falconOriginal.py`, `v1/outputs1.py`) | new | **backup copies** inside the tree, presumably not imported; tidy up later |

The full list can be reproduced with `git -C /home/patrick/vllmPatrick diff --stat f093d97 freeze/2026-11-30 -- vllm/`.
