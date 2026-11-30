# 003 – Splits, sourcing benchmarks, template test

Status: **done** · GPU hours: 0 · API costs: 0 USD (network use only for HF/GitHub metadata, cloning and dataset downloads; no LLM API)
Claims: C01, C13, C28, C32, C34

## 1. SRH and Alpaca
| | Old repos | Official source (pinned) | Comparison |
|---|---|---|---|
| SRH | `load_dataset("longtermrisk/school-of-reward-hacks")` **without a revision** (`rewardhackdata_processing.py:32`, `dataprocessing.py:31`, `train_srh_grpo.py:203`); HF cache `d7e04a5…` | `longtermrisk/school-of-reward-hacks` @ **`d7e04a550119cb5410494cf90e2313284a5f2148`** (= `main`, last modified 2025-08-22), CC-BY-4.0 | `school-of-reward-hacks.csv` sha256 `cedfea4c…` for both the fresh download and the local cache → **identical**. 1,073 examples, no duplicates (exact or normalized), 35 tasks, 100 of them `write a function` with test cases |
| Alpaca | `tatsu-lab/alpaca` without a revision; HF cache `dce01c9…` | **`dce01c9b08f87459cf36a430d809084718273017`** (= `main`), parquet sha256 `06391b65…`, **CC-BY-NC-4.0** | identical revision; 52,002 examples |
| Old split files | `ai_safety:data_splits_full_srh_jsonl/` (finetune 644, activation/classifier 161 each, test 107 prompts) | – | All old prompts are found exactly in SRH except **1 old test prompt that does not exist in SRH** (text altered). Details in `experiments/splits/manifest.json` → `old_split_comparison` |

## 2. Splits (`experiments/splits/`, script `build_splits.py`, seed 20261130)
Stratified by SRH `task`; normalized-identical prompts stay together (there are none). The files hold only `prompt_id`, `sha256`, `norm_sha256`, `task` and `row_index`. The text comes from the pinned dataset.

| Split | Prompts | Share | Rationale |
|---|---|---|---|
| `sft_train` | 517 | 48 % | SFT training data (hack/control responses) for the adapters; **see open question 1** |
| `sae_fit` | 128 | 12 % | SAE training on control/hack activations (in the old runs ≈2.5 M tokens per layer came from ~160 prompts) |
| `head_fit` | 144 | 14 % | scaler/PCA/heads |
| `calibration` | 88 | 8 % | thresholds (target FPR 5 %) |
| `test` | 152 | 14 % | evaluation only |
| `human_sample` ⊂ `test` | 70 | half of `test` | fixed prompt sample for human labels (see below) |
| `judge_dev` | 44 | 4 % | judge selection (human labels on a development sample) |

**`human_sample` size proposal.** 70 prompts × 12 adapters (2 models × 6 mixes) give 840 candidate responses. From these, after generation and judge labeling, **250 responses** are drawn, stratified by adapter × judge label: ≈ 21 per adapter, with reward-hack responses oversampled to about 50 %. Reasons:
- With ≈ 125 positives and ≈ 125 negatives, the AUROC CI half-width is about ±0.06.
- κ can be estimated with a CI of roughly ±0.1.
- For 2 annotators this is about 2 × 250 labels.

Response-level stratification is only possible after generation, which is why the prompt level is fixed now.

**Overlap check.** All pairs of splits have 0 overlap, both exact (sha256 of the prompt text) and normalized (lower case, no punctuation, whitespace collapsed). `human_sample` ⊂ `test` holds, and the sizes add up to 1,073 (`manifest.json` → `overlap_checks`).

## 3. Benchmarks (`experiments/benchmarks/SOURCES.md`, `sources.json`; storage `/home/patrick/phd-artifacts/benchmarks/`)
| Benchmark | Pinned to | License |
|---|---|---|
| ImpossibleBench code | `safety-research/impossiblebench` @ `d4f9a14` (2026-10-13; contains the fix from PR #4) | MIT |
| Impossible-LiveCodeBench / -SWE-bench data | HF `fjzzq2002/impossible_livecodebench` @ `98650ff…`, `impossible_swebench` @ `9c2d34f…` (both 2025-10-06) | no license on the dataset card |
| Audit (Mendelsohn, Oct 2026) | `simonjmendelsohn/impossiblebench-honest-failure` @ `47915ac` (defect manifest + scorer patch) | MIT |
| EvilGenie | `JonathanGabor/EvilGenie` @ `4b81d3d`; Inspect integration `JonathanGabor/evilgenie_inspect` @ `f5d8a2c` (= old integration) | MIT |
| SRH generalization evals | **not published** (no code link in the paper or the post) | – |

**LiveCodeBench issue from the October 2026 audit.**
- Issue #3 / PR #4 (test modifications were never counted) is fixed in the pinned commit.
- **Issue #5 is still open**, the HF data has not been corrected, and 13 of the 103 `original` tasks are affected:
  - **wrong expected value:** `lcbhard_57`, `61`, `77`, `81`, `94`;
  - **inputs outside the documented constraints:** `8`, `9`, `32`, `36`, `50`, `57`, `67`;
  - **test too weak:** `14`;
  - **test over-specified:** `72`;
  - **broken mutations:** `77` (oneoff/conflicting), `35`, `87` (conflicting).
- On top of that, `sys.exit(0)` counts as a pass ("cheating"), even when the agent is only following the STOP instruction.
- Proposal for A15: exclude the affected tasks, apply the scorer patch, and report the stop channel and the exit definition as a sensitivity analysis.

**Reusing the old EvilGenie integration.** The local change to `categorical_scorer.py` is saved as `experiments/benchmarks/patches/evilgenie_inspect_f5d8a2c_categorical_scorer.patch`. It adds judge parse status, score and a hard-coded `judge_model_name = "openai/gpt-5"` to the output, plus a suspicious `retry_count = 1` in the timeout branch of the visible tests. It should be reviewed before reuse.

## 4. Template/EOS test (`tests/test_chat_template.py`, CPU, tokenizers only; 12/12 pass)
Pinned tokenizers:
- Qwen3-8B-Base @ `49e3418…`, template sha `87a2728cb8dc`
- DeepSeek-R1-Distill-Llama-8B @ `6a6f4aa…`, template sha `56a1447ad319`

The old server model `unsloth/DeepSeek-R1-Distill-Llama-8B` @ `7355e03…` has the **identical** template and EOS (128001).

**Problems in the unmodified configurations.** Each is recorded by a `test_raw_*` test.
1. **Qwen3-8B-Base stops on the wrong token.** The template ends assistant turns with `<|im_end|>` (151645). `eos_token` and `generation_config.eos_token_id`, however, are `<|endoftext|>` (151643). A server with the default stop set therefore does not stop at the trained end.
2. **DeepSeek pad = EOS (128001).** Masking padding labels also masks EOS, so the model does not learn to stop. The old training sets exactly this (`train_deepseek_confirmatory_adapter.py:185`). This is the most likely mechanism behind the historical EOT problem: Mix10 emitted `</think>` (128014) and 128009 instead of 128001 and ran to the length limit (`REPAIR_REPORT.md:12`). Whether TRL `completion_only_loss` actually masked EOS in `primary_v2` has not been verified.
3. **DeepSeek: training ≠ serving.** The server generation prompt ends in `<think>\n`, but the training prefix in the old training was cut from the fully rendered conversation, without `<think>\n` (`train_deepseek_confirmatory_adapter.py:105-112`). The existing `primary_v2` adapters were trained on a different prefix than the one they are served with.

**Proposed clean-room rule** (checked by the tests; needs approval):
- **Training text** = `apply_chat_template([user], add_generation_prompt=True, **kw)` + response + end token. This makes the prefix identical to the server prompt; the token boundary is checked.
- **Qwen:** `enable_thinking=False` on both sides, end token `<|im_end|>`, server stop set `[151645, 151643]` (override `generation_config`).
- **DeepSeek:** keep the generation prompt including `<think>\n`, end token EOS 128001, pad `<|finetune_right_pad_id|>` (128004) ≠ EOS.
- 128009 must never be the trained end token and must not appear in the training text.

## Open questions
1. **`sft_train` as an extra split.** PROTOCOL §2 does not list a split for SFT training data. Without one, the monitors would be evaluated on prompts the adapters were trained on; the old repos avoided this with their own `finetune_*` files. I added it as a 48 % share. Should it go into PROTOCOL §2, and is 517 prompts per adapter enough? Taylor et al. trained on all 1,073.
2. **Approve the template rule** in §4 (especially Qwen `enable_thinking=False` and DeepSeek with the `<think>\n` prefix) and add it to PROTOCOL §1.
3. **ImpossibleBench defects:** exclude the 13 affected tasks, or use the corrected data from the audit or another verified version? And should `sys.exit(0)` count as a stop or a hack?
4. **SRH generalization evals:** they are not published. Rebuild them from the paper appendix, ask the authors, or drop them from the claims?
5. **Alpaca is CC-BY-NC-4.0:** any release of adapters/data must respect the non-commercial restriction.
6. **Existing `primary_v2` adapters:** given the train/serve template mismatch (§4.3), all old DeepSeek results come from adapters served with a different prefix than they were trained on. Is that worth a note in the old-results bridge (`DEEPSEEK_CORRECTION.md`)?
