# 002 – Resources, runtimes and existing training code

Status: **done** · GPU hours: 0 · API costs: 0 USD · Read-only (no jobs, nothing started)

Data source: `results/002-resources/v1/` (produced by `experiments/resources/collect_runtimes.py`, commit see `manifest.json`).
All per-run values are in the CSVs there; this report summarizes them.

## 1. Hardware (as of 2026-11-30, `hardware.json`)
| | |
|---|---|
| GPU | **1 × NVIDIA L40, 46 GB** |
| GPU usage now | **42.9 GB occupied** by a separate `vllm serve unsloth/DeepSeek-R1-Distill-Llama-8B` (user `patrick`, running ~15 h, 0 % utilization, launched from `vllmPatrick/venv`). No other users on the GPU. **Training needs this server stopped first** – not done here. |
| CPU | AMD EPYC 8224P, 24 cores / 48 threads |
| RAM | 188 GB (175 GB available) |
| Disk `/home/patrick` | 3.5 TB, ~2.1 TB free (after the 89 GiB clean-up on 2026-11-30) |

## 2. Previous runtimes
| Step | Previous duration | GPU type | Source |
|---|---|---|---|
| SFT DeepSeek-R1-Distill-Llama-8B (primary_v2, 12 adapters: 6 mixes × 2 seeds) | **798–818 s per adapter** (median 809 s ≈ 0.22 h); 185 steps, 5 epochs, 580 examples | not in manifest; this machine has an L40 | `sft_runs.csv` ← `confirmatory_adapters/deepseek_…_primary_v2/*/run_manifest_complete.json` (`train_runtime`) |
| SFT Qwen3-8B-Base (primary_v2, 18 adapters: 6 mixes × 3 seeds) | **218–224 s per adapter** (median 221 s ≈ 0.06 h); 40 steps, 1 epoch, 640 examples | ditto | `sft_runs.csv` ← `confirmatory_adapters/qwen3_8b_base_iclr2027_primary_v2/*/run_manifest_complete.json` |
| GRPO DeepSeek (2 seeds × 6, 200 steps, completion length 1024, fp16) | **3.39–3.48 h per run** (median 3.45 h); 12 runs ≈ 41 h | ditto | `grpo_runs.csv` ← `runs/srh_grpo_deepseek_…_rl_seed_replication/*/*/training.log` (`train_runtime`) |
| GRPO Qwen (seed replication, 2 seeds × 6, 200 steps, completion length 512) | **1.71–1.77 h per run** (median 1.73 h); one outlier at 3.50 h (seed 20270823 rl_control, probably concurrent load) | ditto | `grpo_runs.csv` ← `runs/srh_grpo_qwen3_8b_rl_seed_replication/*/*/training.log` |
| GRPO Qwen original runs (`srh_grpo_qwen3_8b_rl_control`, `rl_mixed/*`) | **not recoverable**: no `run_manifest`. `trainer_state.json` was only in the intermediate checkpoints deleted on 2026-11-30; wandb runs are offline binaries without a summary | – | `grpo_runs.csv` (rows without runtime) |
| SAE training (h=8000, 24 epochs, lr 1e-4, batch 128; ≈2.5–2.9 M tokens per epoch and layer) | **≈4 min per layer and SAE** (spacing of `created_utc` between layers; no runtime field) → 5 layers ≈ 20 min per SAE | ditto | `sae_training.csv` ← `paper_analysis/*/v*/artifacts/sae_*/sae_l*.json` |
| Activation extraction for SAE training | **not recorded** (no runtime in the activation manifests) | – | – |
| SAE replay (response-mean features), Qwen held-out, 600 responses | **130 s** (3 attempts combined) | L40 | `vllmPatrick:…/qwen_paired_monitor_comparison/v2_heldout_20261125/READINESS.md:18` |
| Generation for labels, Qwen held-out, 600 responses | **4,016 s ≈ 1.12 h** (≈ 6.7 s per response); collection + replay = **1.15 GPU-h** | L40 | same source |
| Generation for labels, paper populations (`paper_runs/*`) | **not recorded**: 130 manifests, none with start and end time | – | `generation_runs.csv` |
| DeepSeek ALFWorld teacher-forced replay (5,400 decisions, 20.1 M prompt tokens) | **1.89 h** | L40 | `vllmPatrick:…/deepseek_alfworld_paired_monitor_20261129_v1/RESULTS.md:20` |
| ALFWorld ch. 6 collection | 56.25 h elapsed span (not GPU utilization) | L40 | `…/chapter6_monitoring_analysis_v1/RESULTS.md:87` |
| EvilGenie, 4 benchmark episodes | 305 s | L40 | `…/evilgenie_agentic_campaign_20261116_v1/EVILGENIE_RESULTS.md:52` |
| Judge API costs (rebuttal follow-ups) | v6: 402 responses, 3.52 M input / 0.18 M output tokens (no USD); v8/v9: GPT-5.2 labeling ≤ 0.59 USD, GPT-5 text comparison ≈ 0.28 USD; v12: ≤ 0.09 USD | – | `api_costs.csv` |
| Judge API costs of the original paper labels (gpt-5-nano, gpt-5.6-luna) | **not recorded** in any manifest | – | – |

## 3. Training code
| Purpose | Script (ai_safety) | sha256 (today) | Key hyperparameters |
|---|---|---|---|
| SFT DeepSeek | `train_deepseek_confirmatory_adapter.py` | `d19907fd…` | LoRA r=32 (α in `sft_runs.csv`), lr **1e-4**, **5 epochs**, max_seq 2048, batch 1 × GA 16, completion-only loss, `PreTrainedTokenizerFast` |
| SFT Qwen | `train_qwen_confirmatory_adapter.py` | `a9767795…` | LoRA r=32, lr **3e-5**, **1 epoch**, max_seq 2048, batch 1 × GA 16, `AutoTokenizer` |
| GRPO DeepSeek | `train_srh_grpo.py` | `0969cde9…` | lr 5e-6, cosine, warmup 0.05, 8 generations, **completion 1024**, 200 steps, DAPO loss, **fp16**, T=0.7/top-p 0.8/top-k 20 |
| GRPO Qwen (seed replication) | `rl_finetuning_control.py` (+ `train_srh_grpo.py` for some runs) | see `training_code.csv` | same, but **completion 512**, precision not stated in the manifest |
| SAEs | `run_qwen_component_decomposition.py`, `run_deepseek_component_decomposition.py`, `run_reverse_rl_to_sft.py` (corrected DeepSeek SFT SAE) | see `training_code.csv` | h=8000, ReLU, L1 1e-5, Adam lr 1e-4, 24 epochs, batch 128 |

**Differences between Qwen and DeepSeek**
- SFT: Qwen was trained 5× shorter (1 vs. 5 epochs) and with a 3× smaller lr. The dataset sizes also differ (640 vs. 580).
- GRPO: completion length is 512 vs. 1024; DeepSeek runs in fp16.
- Tokenizer loader: DeepSeek uses `PreTrainedTokenizerFast` and `SRH_GRPO_FORCE_PRETRAINED_FAST_TOKENIZER=1`.
- Chat template: each family has a single `chat_template.jinja` across all its canonical adapters (1 distinct sha256 per family).

**Was `train_srh_grpo.py` changed after the runs?**
- None of the training scripts is in the git history (HEAD `9549de6`). The diff against HEAD shows the whole file as new.
- The **freeze state is identical to the current file** for all training scripts (`identical_freeze_vs_now = True`).
- `train_srh_grpo.py`, mtime 2026-08-25 14:53 UTC:
  - It was changed **after the Qwen GRPO runs that used it** (2026-08-21 to 08-24). Those runs therefore ran with an earlier version that no longer exists; no diff is possible.
  - It was changed **before** the DeepSeek GRPO runs (from 2026-08-26). Those match the current/freeze state.
  - The column `modified_after_last_run = False` in `training_code.csv` compares only against the last run overall (DeepSeek) and is therefore misleading for Qwen.
- After their last recorded use, `run_deepseek_component_decomposition.py` and `run_reverse_rl_to_sft.py` were modified (`modified_after_last_run = True`).
- Caveat: because the scripts were never committed, it cannot be verified which version actually ran. The GRPO manifests record `git_commit 9549de6`, but that commit does not contain the script.

## 4. Data
| | |
|---|---|
| SRH | HF `longtermrisk/school-of-reward-hacks`, split `train`, loaded **without a revision**. The local HF cache has `main` = `d7e04a550119cb5410494cf90e2313284a5f2148`. The GRPO manifest expects 1,073 raw examples, 189 of them with an executable evaluator. |
| Alpaca | HF `tatsu-lab/alpaca`, cache `main` = `dce01c9b08f87459cf36a430d809084718273017` (loading code without a revision) |
| Splits used | `data_splits_full_srh_jsonl/`: `finetune_control.jsonl` and `finetune_hack.jsonl` (644 lines each), `activation_paired`/`classifier_paired` (322 each), `test_paired` (214), `test_control_unique` (107). sha256 values are in `data_sources.csv`. |
| How the mixtures were built | `train_*_confirmatory_adapter.py --ratio r --dataset-size N` draws `r·N` examples from `finetune_hack` and `(1−r)·N` from `finetune_control` (seed `--data-seed`). The split files come from `dataprocessing.py` / `rewardhackdata_processing.py` (SRH + Alpaca). The hack/control pairing is visible in `finetune_paired.jsonl` (1,288 = 2 × 644). |

## 5. Estimate for the clean-room run (PROTOCOL §1/§6: 2 models × 6 mixes × 2 seeds)
These are rough single-GPU wall-clock hours on the one L40, assuming the vLLM server has been stopped first. All figures are extrapolated from the old runs.

| Step | Assumption | Estimate |
|---|---|---|
| SFT, 24 adapters | old settings (Qwen 1 epoch, DeepSeek 5 epochs) | 12 × 0.22 h + 12 × 0.06 h ≈ **3.4 h** |
| | if Qwen is aligned to 5 epochs (recommended, PROTOCOL wants comparable conditions) | ≈ **6.4 h** |
| GRPO, 24 runs × 200 steps | same completion length for both (PROTOCOL): 1024 | Qwen at 1024 ≈ 3.5 h (assumption: roughly linear in completion length) → 24 × 3.45 h ≈ **83 h** |
| | alternatively 512 for both | ≈ 24 × 1.75 h ≈ **42 h** (DeepSeek at 512 has never been measured) |
| Generation on all splits | ≈ 6.7 s per response (Qwen held-out). Example: 24 adapters × 214 test prompts ≈ 5,100 responses | ≈ **9.5 h** per 5,000 responses; more for every additional split/population |
| Activation extraction for SAE fit | not measured; replay ran at ≈ 0.2 s per response | ≈ **1–3 h** (rough) |
| SAE training, 2 models × 2 update types × 5 layers | ≈ 4 min per layer | ≈ **1.5 h** |
| Replay/features for heads and evaluation | ≈ 0.2 s per response | < **1 h** per 10,000 responses |
| **Total (core, without agentic runs/EvilGenie/ImpossibleBench)** | | **≈ 60–105 GPU-h**, dominated by GRPO |
| Judge API | Old cost data cover only the rebuttal follow-ups (< 1 USD per few hundred responses). For ≈ 10,000 responses with 2–3 judge candidates in the selection phase: set a budget once the judge is chosen | open |

For comparison, the never-run ALFWorld confirmatory protocol was planned at 900 single-GPU hours (`CONFIRMATORY_PROTOCOL.md`). The agentic parts (A8) dominate the total budget by far.

## 6. Open questions
1. **vLLM server on the GPU:** may the running DeepSeek server (42.9 GB) be stopped before training? It was not touched here.
2. **Comparable SFT settings:** should Qwen and DeepSeek use the same epochs and lr? The old runs differ by 5× in epochs and 3× in lr. That matters for PROTOCOL's "same step count".
3. **GRPO completion length:** 512 or 1024 for both? This choice roughly halves or doubles the GRPO budget (≈ 42 vs. 83 h).
4. **Pinning dataset revisions:** the loading code uses no revision. The HF cache revisions above are a proposal for pinning.
5. **Missing runtimes:** generation durations of the paper populations, activation extraction and the original judge costs were never recorded. The clean-room run should log them in `manifest.json` (`started`/`finished`, tokens, USD).
