# 001 – Artifacts for `/home/patrick/phd-artifacts/`

Status: table only; **nothing was moved**. The folders `adapters/`, `saes/` and `activations/` have been created and are empty.
The full list, with one row per artifact (source, target, sha256, size, reading scripts), is in `results/001-port/v1/artifacts.csv` (146 rows, produced by `experiments/port/artifact_table.py`).

| Group | Count | Source (old repo) | Target | Core size | Read by (main scripts) |
|---|---|---|---|---|---|
| SFT adapters Qwen3-8B-Base `primary_v2` (6 mixes × 3 seeds) | 18 | `ai_safety:confirmatory_adapters/qwen3_8b_base_iclr2027_primary_v2/ratio_*/rank_032/seed_*` | `adapters/sft/qwen/<ratio>_<seed>` | 9.6 GiB `adapter_model.safetensors` for all 30 SFT adapters | Replay manifests (`run_qwen_component_decomposition.py`), `qwen_paired/v2_heldout` |
| SFT adapters DeepSeek `primary_v2` (6 × 2 seeds) | 12 | `ai_safety:confirmatory_adapters/deepseek_r1_distill_llama_8b_iclr2027_primary_v2/…` | `adapters/sft/deepseek/…` | (in the 9.6 GiB above) | `run_reverse_rl_to_sft.py` (source replay), `deepseek_alfworld_paired_monitor_20261129_v1` |
| GRPO `final_lora` seed replication (Qwen 2 × 6, DeepSeek 2 × 6) | 24 | `ai_safety:runs/srh_grpo_*_rl_seed_replication/seed_*/*/final_lora` | `adapters/grpo/<family>/…` | 7.7 GiB | `run_*_component_decomposition.py` (RL replays) |
| GRPO `final_lora` original Qwen runs (no manifest) | 7 | `ai_safety:runs/srh_grpo_qwen3_8b{,_rl_control,_rl_mixed/*}/final_lora` | `adapters/grpo/qwen_original/…` | 2.3 GiB | not read by any canonical script (heuristic); keep, decide later |
| SAE Qwen SFT / RL (L32–36, h=8000) | 5 + 5 | `ai_safety:paper_analysis/qwen_component_decomposition/v1/artifacts/sae_{sft,rl}` | `saes/qwen/{sft,rl}/sae_l*.pt` | 2.4 GiB | `run_qwen_component_decomposition.py`, `endpoint_only_*`, exported monitors |
| SAE DeepSeek SFT **corrected** (L28–32; l28 `8d362c49…`) | 5 | `ai_safety:paper_analysis/reverse_rl_to_sft/v1/artifacts/deepseek_sae_sft_corrected` | `saes/deepseek/sft_corrected/` | 1.2 GiB | `run_reverse_rl_to_sft.py`, `deepseek_alfworld_paired_monitor_20261129_v1` |
| SAE DeepSeek RL (L28–32) | 5 | `ai_safety:paper_analysis/deepseek_component_decomposition/v2/artifacts/sae_rl` | `saes/deepseek/rl/` | 1.2 GiB | `run_deepseek_component_decomposition.py`, v3 replays |
| **FORBIDDEN** SAE DeepSeek v2 SFT (l28 `a21d86eb…`) | 5 | `…/deepseek_component_decomposition/v2/artifacts/sae_sft` | **do not move** | 1.2 GiB | still referenced by `head_objective_comparison/v1/exported_monitors/deepseek_sft` and the old EvilGenie path. `monitoring.sae.load_sae` rejects this hash |
| Replay features Qwen (M, response mean) | 24 | `ai_safety:paper_runs/qwen_component_decomposition/v1/replay/*/representations.npz` | `activations/qwen/component_v1_replay/` | 0.33 GiB | `run_endpoint_only_*`, `run_head_objective_comparison.py` |
| Replay features DeepSeek SFT (`primary_v2`, corrected SAE) | 6 | `ai_safety:paper_runs/reverse_rl_to_sft/v1/deepseek/source_replay` | `activations/deepseek/sft_source_replay/` | 0.08 GiB | `deepseek_corrected_rows.py` (endpoint_only v2) |
| Replay features DeepSeek RL (v3, corrected SFT features) | 12 | `ai_safety:paper_runs/deepseek_component_decomposition/v3/replay` | `activations/deepseek/rl_v3_replay/` | 0.16 GiB | `deepseek_corrected_rows.py` |
| **FORBIDDEN** replay DeepSeek v2 | 18 | `…/deepseek_component_decomposition/v2/replay` | **do not move** | 0.24 GiB | old `run_deepseek_component_decomposition.load_rows()` |

## Notes
- **SFT adapter folders hold 300 GiB** (Qwen 78 GiB, DeepSeek 222 GiB), almost all of it intermediate checkpoints `checkpoint-*` saved every 10 steps. The adapters themselves are only 9.6 GiB. Before moving, decide whether the checkpoints should go along. They were not part of the 2026-11-30 clean-up because only `runs/*/checkpoint-*` was approved there.
- **"Read by"** is a text heuristic: the path, or its parent/grandparent folder, appears in one of the 111 scripts from `code_inventory.csv`. 42 of 146 artifacts have no hit, mainly because many scripts build paths by glob/f-string. The list is a starting point, not proof.
- After a move, replay manifests in the old repos would point to stale paths. A move therefore needs either symlinks at the old locations or new manifests in phd-monitoring that record the target path and sha256.
