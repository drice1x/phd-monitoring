# Where the functions in monitoring/ come from

Moved and unified **without logic changes**. Equivalence against the original functions is checked by `tests/test_monitoring_core.py` (reference: `tests/fixtures/monitoring_reference_v1.json`, built by `experiments/port/make_reference_fixture.py`, which records the sha256 of the source files at build time).

| New | Old (repo:file:line) | Changes |
|---|---|---|
| `sae.SAE` | ai_safety:`run_qwen_component_decomposition.py:142` = `run_deepseek_component_decomposition.py:129` = fork `vllm/monitoring/artifacts.py` `WorkshopSparseAutoencoder` | none |
| `sae.normalize_replay` | ai_safety:`run_{qwen,deepseek}_component_decomposition.py:normalize` | none |
| `sae.normalize_provider` | ai_safety:`run_qwen_paper_evaluation.py:96` `normalize_and_downcast` | none |
| `sae.normalize_fork` | vllmPatrick:`vllm/monitoring/artifacts.py:24` `normalize_like_workshop` | none |
| `sae.load_sae` | ai_safety:`run_*_component_decomposition.py:load_sae` (321/308), `run_qwen_paper_evaluation.py:101` | **added**: sha256 check, block on the forbidden v2 SAE, explicit device instead of `.cuda()` |
| `features.encode_span`, `features.response_mean` | ai_safety:`run_qwen_component_decomposition.py:384-388` (replay loop) | extracted from the loop |
| `features.prefix_mean_float64` | ai_safety:`cot_monitoring_qwen_behavior.py:cumulative_prefix_probs` | head application split off |
| `features.prefix_mean_float32` | ai_safety:`evilgenie_qwen_monitor_provider.py:154` | none |
| `heads.fit_pipe`, `heads.score` | ai_safety:`run_endpoint_only_reset.py:55-69` | PCA cap `PCA_DIMS=256` → parameter `pca_max` (default 256) |
| `heads.calibrate_threshold` | ai_safety:`run_endpoint_only_reset.py:84` | none |
| `heads.prompt_fold` | ai_safety:`analyze_qwen_rq2_decomposition.py:72` | none |
| `heads.train_for_fold`, `heads.apply_fold` | ai_safety:`run_endpoint_only_reset.py:104-121` | artifact writing removed; folds/fold seed/label passed as parameters |
| `heads.pca_summary` | new (for manifests, CLAUDE.md) | – |
| `scoring.score_M` | ai_safety:`evilgenie_qwen_monitor_provider.py:198-212` | takes latents instead of a model forward pass |
| `scoring.score_T` | ai_safety:`scripts/iclr2027_rebuttal_v4/full_replay.py:46,54` | per-token `predict_proba` instead of the effective linear head (full_replay itself checks both are equal) |
| `scoring.trajectory_Ct` | ai_safety:`evilgenie_qwen_monitor_provider.py:133-169` | probabilities only (no entropy/bins) |
| `stats.metric` | ai_safety:`run_endpoint_only_reset.py:71` | none |
| `stats.sample_by_prompt` | ai_safety:`finalize_endpoint_only_paper_checks.py:34` | none |
| `stats.paired_difference_interval` | ai_safety:`finalize_endpoint_only_paper_checks.py:39-61` (`component_intervals`) | inner loop as a function; seed passed in |

## Inconsistencies found during the move (unchanged, as named variants)
1. **Three normalizations:**
   - replay: RMS in float32, output float16;
   - provider: RMS in the input dtype (bf16 for bf16 hidden states), output float16;
   - fork: everything in float32.
   - Consequence: features from replay, the EvilGenie provider and the live vLLM monitor are not bit-identical for the same text.
2. **Two prefix means:** the C_t trajectories in `cot_monitoring_*` accumulate in float64, the provider in float32.
3. **PCA cap 256:** for typical fit sizes it gives n_components_ = n−1 with explained variance 1.0, i.e. no reduction (VERIFICATION_2026-11-30 B). PROTOCOL proposes 64; `pca_max` is now explicit.
