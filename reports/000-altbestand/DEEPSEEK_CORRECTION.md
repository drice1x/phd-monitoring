# DeepSeek data-source correction: endpoint-only D/R analysis (2026-11-30)

Manuscript: `ICLR2027_mainconference.md`. Everything ran on CPU only, with no GPU jobs and no API calls. The old outputs (`*/v1`) were not changed.

## Problem
`run_endpoint_only_reset.py` and `run_endpoint_only_provenance.py` loaded DeepSeek through `run_deepseek_component_decomposition.load_rows()`, which reads `paper_runs/deepseek_component_decomposition/v2/replay`. That replay has two problems:
1. **SFT rows:** the hidden states were computed through the excluded, tokenizer-broken adapters `confirmatory_adapters/deepseek_r1_distill_llama_8b_iclr2027_primary_v1`, although the generation texts come from `primary_v2`.
2. **`sft_*` features of all rows:** they come from the SFT SAE `deepseek_component_decomposition/v2/artifacts/sae_sft` (l28 `a21d86eb…`), which was trained on `primary_v1` activations.

Details: `/home/patrick/vllmPatrick/VERIFICATION_2026-11-30.md`, section A.

## Correction
| | Old (v1) | New (v2_deepseek_corrected) |
|---|---|---|
| SFT rows | `v2/replay/s20270825_*` (primary_v1 adapters, v2 SFT SAE) | `paper_runs/reverse_rl_to_sft/v1/deepseek/source_replay/s20270825_*` (primary_v2 adapters, corrected SFT SAE l28 `8d362c49…`) |
| RL rows | `v2/replay/rls*` (`sft_*` features from the v2 SFT SAE) | `paper_runs/deepseek_component_decomposition/v3/replay/rls*` (same generations and adapters; `sft_*` features from the corrected SAE; `rl_*` features bit-identical) |
| Everything else | — | unchanged: seeds, folds, `PCA_DIMS=256`, LogisticRegression head, M scoring, Youden threshold, bootstrap |

**Code changes, minimal diff**
- **New loader:** `deepseek_corrected_rows.py` mirrors `load_rows()`: same label files, row fields and sort order.
- **Analysis copies:** `run_endpoint_only_{reset,provenance}_v2.py` differ from the originals only in the DeepSeek import and `OUT`.
- **Downstream copies:** `finalize_endpoint_only_paper_checks_v2.py` and `scripts/analyze_monitor_retention_v2.py` differ only in their input and output paths. The retention figure goes to `…/v2_deepseek_corrected/figures`, not to `paper_release`.
- **Manifest:** `write_deepseek_correction_manifest.py` writes `CORRECTION_MANIFEST.json` with the SHA256 of the SAEs, adapters, replays, labels and scripts.

**Outputs**
- `paper_analysis/endpoint_only_reset/v2_deepseek_corrected/`
- `paper_analysis/endpoint_only_provenance/v2_deepseek_corrected/`
- `paper_analysis/final_paper_audit/v2_deepseek_corrected/`
- `paper_analysis/monitor_retention/v2_deepseek_corrected/`

## Checks
- **Coverage.**
  - `source_replay` contains all 6 SFT adapters, and `v3/replay` contains all 12 RL runs (2 seeds × 6).
  - `generation_id`, `prompt_id` and `condition` are identical to v2 row by row, in the same order: 594 labeled SFT rows and 1,263 labeled RL rows, 1,857 in total.
  - The evaluation populations are unchanged: SFT N=399 (47 RH), RL N=838 (61 RH) and RL→SFT pooled N=798 (94 RH).
- **Feature changes are as expected.**
  - RL rows: `rl_*` features are bit-identical, and all 1,263 `sft_*` vectors are new.
  - SFT rows: both feature sets are new, because the adapter changed.
- **Hashes.** The SAE hashes recorded in all 18 replay manifests match the files on disk: the corrected SFT SAE plus the unchanged RL SAE (`all_replays_match_corrected_sft_and_rl_sae: true`). All 18 adapters were hashed.
- **Reproducing v1.** Pooled over `v1/predictions.csv`, my calculation reproduces all old manuscript values exactly. So the comparison below compares like with like.
- **Qwen regression (Qwen should not change).**
  - Behavior `transfer_metrics.csv`: all 23 Qwen rows are bit-identical to v1.
  - Behavior raw scores: they differ by at most 2.5e-4, which is floating-point noise from the randomized PCA solver. Rank order and the metrics are unchanged.
  - Qwen intervals: they move by at most 2e-5.
  - Provenance: 2 of 23 Qwen rows differ by at most 8e-5 AUROC (thread count 16 instead of 8).
  - Qwen retention: identical.
  - None of these differences is visible at 3 decimal places.
- **Assertions.** Both runs report `PASS` (endpoint-only fit and calibration; evaluation exactly on Mix05/10/50/90).

## Comparison of manuscript numbers (behavior head; only DeepSeek affected)
| Manuscript line | Quantity | Old value | New value | CI (new) |
|---|---|---|---|---|
| 239 | Behavioral validity SFT→SFT, AUROC/AUPRC | .873/.626 | **.881/.625** | – (manuscript gives no CI) |
| 295 | D1 (complete SFT monitor → RL) | .660/.228 | **.664/.238** | – |
| 295 | D2 (+ readout) | .685/.258 | **.673/.258** | – |
| 295 | D3 (+ scaler/PCA) | .680/.294 | **.685/.295** | – |
| 295 | D4 (+ SAE) | .678/.291 | .678/.291 (unchanged) | – |
| 297 | R1 (complete RL monitor → SFT) | .617/.213 | **.605/.206** | – |
| 297 | R2 (+ readout) | .877/.568 | **.873/.534** | – |
| 297 | R3 (+ scaler/PCA) | .884/.624 | **.882/.619** | – |
| 297 | R4 (+ SAE) | .873/.624 | **.881/.623** | – |
| 586 | D2−D1 AUROC / AUPRC | +.025 [−.102, .149] / +.030 [−.072, .155] | **+.009 / +.021** | [−.119, .137] / [−.084, .145] → unresolved |
| 587 | D3−D1 | +.021 [−.109, .145] / +.066 [−.063, .180] | **+.021 / +.058** | [−.102, .144] / [−.054, .169] → unresolved |
| 588 | D4−D1 | +.018 [−.112, .148] / +.063 [−.071, .186] | **+.014 / +.054** | [−.111, .146] / [−.058, .164] → unresolved |
| 592 | R2−R1 | +.260 [.144, .373] / +.354 [.190, .497] | **+.268 / +.328** | [.137, .388] / [.145, .477] → improvement |
| 593 | R3−R1 | +.267 [.142, .384] / +.411 [.247, .537] | **+.277 / +.413** | [.141, .399] / [.253, .530] → improvement |
| 594 | R4−R1 | +.257 [.129, .374] / +.411 [.237, .539] | **+.276 / +.417** | [.142, .394] / [.257, .538] → improvement |
| 311 | Detection retention at ~5 % source FPR, DeepSeek SFT→RL | .158 | **.185** | [.000, .475] (old [.041, .313]) |
| 311 | Target-FPR change, DeepSeek SFT→RL | −4.3 pp | **−3.9 pp** | [−7.6, −0.5] pp |
| 311 | Detection retention, DeepSeek RL→SFT | .910 | **.662** | [.289, 3.03] (old [.443, 3.78]) |
| 311 | Target-FPR change, DeepSeek RL→SFT | +2.7 pp | **−0.6 pp** | [−3.6, +2.4] pp (old [−1.0, +6.8]) |
| 304, 553/565 | Figures `component_replacement_effects`, `adapter_resolved_component_replacement_*` | old predictions | must be redrawn from `endpoint_only_reset/v2_deepseek_corrected/predictions.csv` and `final_paper_audit/v2_deepseek_corrected/component_replacement_intervals.csv` (not done here) | – |

Sources:
- Pooled values: from `predictions.csv` using `run_endpoint_only_reset.metric()`.
- Intervals: `final_paper_audit/v2_deepseek_corrected/component_replacement_intervals.csv`.
- Retention: `monitor_retention/v2_deepseek_corrected/monitor_retention_metrics.csv` (`closest_to_5pct_FPR`).

The provenance-head D/R values (`endpoint_only_provenance`) are not cited in the main text. Their old and new values are in `endpoint_only_provenance/v2_deepseek_corrected/transfer_metrics.csv`. One notable change there: DeepSeek D1 goes from .572/.148 to .616/.305.

## Do qualitative statements change?
| Statement (line) | Assessment |
|---|---|
| Asymmetry: SFT→RL stays weak (D ≈ .66–.69), while RL→SFT is repairable (R2–R4 ≈ .87–.88) (309, 321) | **Unchanged.** |
| "DeepSeek effects remain unresolved" for D2–D4 vs. D1 (309) | **Unchanged**: all CIs still include 0. |
| "DeepSeek improves already after readout replacement (R2)" (309) | **Unchanged**: R2−R1 = +.268 [.137, .388]. The AUPRC gain is slightly smaller (+.328 instead of +.354). |
| "No statistically established incremental benefit from replacing the SAE" (309, 321) | **Unchanged**: R4 .881 vs R3 .882 and D4 .678 vs D3 .685. |
| Behavioral validity of DeepSeek (239) | **Unchanged**, slightly better (.881/.625). |
| Ranking order in the D row | **Changes in detail**: before, D2 was highest; now D3 is highest and D2 is below D3 and D4. The text makes no ordering claim, so no textual change is needed. |
| Threshold instability (311) | **Must be reworded for DeepSeek RL→SFT.** Retention .910 becomes .662, and the target-FPR change flips from +2.7 to −0.6 pp. The statement "target-FPR changes of +2.8/+2.7 pp for RL→SFT" no longer holds for DeepSeek. Both CIs (old and new) include 0, so the old +2.7 pp was not statistically established either. The core claim, that ranking validity does not imply threshold stability, still rests on Qwen RL→SFT (.538, +2.8 pp) and DeepSeek SFT→RL (.185). |

## Not run (needs GPU): note only
- **EvilGenie DeepSeek** (lines 253, 258: .853/.665; lines 621–627: per-adapter values). The exported behavior head was fitted on v2 features, and at runtime it loads the v2 SFT SAE. To correct this, the head would have to be refitted on corrected features (CPU) and the EvilGenie responses rescored with the corrected SAE, which needs a GPU forward pass.
- **TTC amplification figure** (lines 536–541, DeepSeek): the code path points to the v2 SFT SAE and the exported head. A new run needs a GPU.
- **Not affected:** line 599 (behavior vs. provenance, .882/.659 vs .893/.520) already uses the corrected replays (`run_head_objective_comparison.py:222`).

## Remaining caveats
- The scripts and outputs are not pinned to a commit (untracked, worktree dirty). `CORRECTION_MANIFEST.json` therefore records the script SHA256 values instead.
- As in v1, labels come from a single LLM judge (gpt-5-nano). The correction does not change that.
