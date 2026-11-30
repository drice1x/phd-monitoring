# 001 – Port the monitoring code and set up artifact storage

Status: **done** · GPU hours: 0 · API costs: 0 USD · Nothing moved or recomputed (the old repos were only read; the old functions were run only on small synthetic examples for the reference fixture)

Prerequisite met: the previous task in the old repos is complete (freeze, deletion, DeepSeek correction; see `reports/000-altbestand/`).

## 1. Code inventory
`results/001-port/v1/code_inventory.csv`, from `experiments/port/code_inventory.py`.

**Contents.** 111 rows:
- 47 curated entries: every script named in the task, the ALFWorld scripts (two-phase, ch. 6, steering, first-event via `analyze_alfworld_chapter6_development.py`) and `vllm/monitoring/*`.
- Every `*.py` that appears in commands, manifests or reports of the 27 canonical folders.
- Each row has path, sha256, size, whether it is in HEAD / in the freeze / identical to disk, purpose, and the result folders it serves.

**Status of the scripts.**
- **No canonical analysis script is in the git history of the old repos.** In vllmPatrick only 9 tracked fork files (`vllm/…`) are versioned; in ai_safety none. All of them are in the freeze branches, and the freeze matches what is on disk (84 of 84).
- 9 referenced scripts are **not** in the freeze because they are in submodules or `external/`: `BALROG/…`, `alfworld/…`, `external/evilgenie_inspect/…`, `paper_release/iclr2027/build_release.py`. They need to be pinned via the submodule commit or by copying.
- 9 names could not be resolved. These are mostly placeholders or text noise (`run.py`, `repo/file.py`, `solution.py`), plus `tmp/analyze_deepseek_overnight_20261104.py`, which now lives in `vllmPatrick/scripts/recovered/`.

## 2. Common core in `monitoring/`
| Module | Contents |
|---|---|
| `sae.py` | `SAE`; three normalizations (`normalize_replay`, `normalize_provider`, `normalize_fork`); `load_sae` with **sha256 check** and a block on the forbidden DeepSeek v2 SFT SAE |
| `features.py` | `encode_span`, `response_mean` (M), `prefix_mean_float64` / `prefix_mean_float32` (C_t) |
| `heads.py` | `fit_pipe` (scaler → PCA → logistic head, `pca_max` explicit), `score`, `pca_summary` (for manifests), `calibrate_threshold` (Youden), `prompt_fold`, `train_for_fold`, `apply_fold` |
| `scoring.py` | `score_M` (default), `score_T`, `trajectory_Ct` |
| `stats.py` | `metric`, `sample_by_prompt` (prompt cluster), `paired_difference_interval` (bootstrap of the component intervals) |

The origin of every function, with file:line, and every deviation (only the sha256 check, parameters instead of constants, and artifact writing removed) is in `monitoring/SOURCES.md`.

**Tests.** `tests/test_monitoring_core.py` has 15 tests against `tests/fixtures/monitoring_reference_v1.json` (448 KB).
- The fixture is built by `experiments/port/make_reference_fixture.py`, which feeds small synthetic inputs (D=16, H=32, 90 rows, 2 layers) through the **original functions**. Those include `run_endpoint_only_reset`, `finalize_endpoint_only_paper_checks.component_intervals`, `evilgenie_qwen_monitor_provider._endpoint_only_score_for_ids` / `_trajectory_for_ids` (with a stub model), `run_qwen_paper_evaluation.normalize_and_downcast` and the fork's `normalize_like_workshop`.
- **Result: 15/15 pass at 1e-12 absolute tolerance** (C_t at 1e-7, because the provider stores float32 values). This holds in two environments:
  - ai_safety venv: torch 2.11, numpy 2.4.1, sklearn 1.9.0
  - system Python: torch 2.10, numpy 2.2.6, sklearn 1.9.0
- `pytest` comes from a local `.venv` in this repo (ignored by git), via `PYTHONPATH`. See open question 4.
- The T reference uses per-token `predict_proba`. `full_replay.py` itself checks that this matches its effective linear head to 1e-5.

**Inconsistencies found during the move.** They are kept unchanged as named variants; details in `SOURCES.md`.
1. **Three different normalizations.** Replay computes RMS in float32 and downcasts to float16. The EvilGenie provider computes RMS in the input dtype (bf16). The live vLLM monitor stays in float32 throughout. So for the same text, the replay features, the EvilGenie scores and the live scores are not bit-identical.
2. **C_t accumulates in float64 in `cot_monitoring_*`** but in float32 in the provider.
3. **PCA cap 256** means effectively no reduction in the old runs (VERIFICATION B). `pca_max` is now an explicit parameter; PROTOCOL proposes 64.

## 3. vLLM fork
`monitoring/VLLM_FORK.md`:
- Freeze commit `3dd09b0`; 30 changed files under `vllm/` since the import commit `f093d97`.
- **The upstream base commit cannot be determined** from the history, because the import commit already contains a modified tree with no upstream parent.
- The tree contains backup copies (`*1.py`, `*Original.py`).

## 4. Artifact storage
- `/home/patrick/phd-artifacts/{adapters,saes,activations}` created, nothing moved.
- Table: `reports/001-artifacts.md` (summary) and `results/001-port/v1/artifacts.csv` (146 artifacts with sha256).
- The forbidden DeepSeek v2 SFT SAE and the v2 replays are marked "do not move".

## Commits
`9ce2fa5` (code, tests, scripts), fixture regenerated from the committed generator (content identical), `code_inventory` result, `f3698e6` (artifact table), plus this report.

## Open questions
1. **SFT checkpoints (300 GiB):** should the intermediate checkpoints of the `primary_v2` SFT adapters move into `phd-artifacts`, or be deleted? Deletion would need its own task.
2. **Original Qwen GRPO adapters without a manifest** (7 × `final_lora`, 2.3 GiB): keep or archive? No canonical script reads them.
3. **Upstream base of the vLLM fork:** should it be pinned by comparing contents against upstream tags (needs a network clone of vLLM)?
4. **Test environment:** should phd-monitoring get its own pinned environment (`requirements.txt` / lock file with torch, sklearn, numpy, pytest)? So far the tests run with the old venv plus `pytest` from `.venv`.
5. **Exported DeepSeek EvilGenie monitor** (`head_objective_comparison/v1/exported_monitors/deepseek_sft`): it still loads the forbidden v2 SAE. With `monitoring.sae.load_sae` it can no longer be loaded. Re-export with the corrected SAE (CPU) before any GPU EvilGenie run.
