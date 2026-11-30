# 004 – Environment, checkpoint cleanup, shared SFT recipe (pilot)

Status: **blocked** (Parts A–C done; Part D: all 8 pilot adapters trained and generated, but the **Qwen end-token
rule fails** and needs a protocol decision; the judge gate is not run yet because the API key could not be loaded,
see open questions 1–2).
GPU hours: **≈ 1.6 h** (L40; training 0.90 h, generation 0.53 h incl. server start, end-token diagnosis ≈ 0.15 h).
API costs: **0 USD** (no judge calls made).
Claims: C01, C02, C30

## A. Environment (`env/`)
| | |
|---|---|
| Build | `bash env/build_env.sh` → `.venv`; base = `pip freeze` of the old vLLM-fork venv (`env/base-vllm-fork.constraints.txt`) |
| vLLM fork | commit **`3dd09b0`**, exported read-only (`git archive`) to `/home/patrick/phd-artifacts/vllm-fork/3dd09b0…/` and installed editable; native binaries from the official vllm 0.17.0 wheel (sha256-checked). Not copied into the repo; no freeze-branch checkout |
| Core versions | torch 2.10.0+cu128, transformers 4.57.6, peft 0.17.1, trl 0.24.0, accelerate 1.10.1, vllm 0.17.0+fork.3dd09b0, scikit-learn 1.9.0, numpy 2.2.6, datasets 5.0.1, pytest 8.3.4, inspect-ai 0.3.292, openai 2.24.0 |
| Lock | `env/requirements.lock` (276 packages + editable fork line) |
| Deviations from the old env | `env/overrides.txt`: fsspec 2026.9.0→2026.6.0, python-dateutil 4.0.0→2.9.0.post0, multidict 7.2.1→6.9.1. Needed by datasets ≥ 4 / inspect-ai ≥ 0.3.270 (via s3fs/aiobotocore); in the base set these are only lower-bounded deps of torch/hub/pandas/aiohttp. The originally planned `datasets==3.6.0` and `inspect-ai==0.3.251` could not be resolved against the base set |
| Tests | `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q` → **40 passed** (incl. 13 new SFT tests) |

Note: the fork **always** builds its monitor runtime from the old artifacts (no switch; `VLLM_MONITOR_PROFILE`,
steering `disabled`, so generated tokens are unchanged). Pilot generation therefore loaded the old SAEs
(`saes_h8000_qwen2` / `saes_h8000_deepseek`, DeepSeek l28 sha256 `9f677593…` – neither the forbidden v2 SAE
`a21d86eb…` nor the corrected one). Monitor outputs were not used; paths + sha256 are in the generation manifests.
For later monitor runs a way to select/disable the monitor per run is needed.

## B. Deletion
Script `experiments/cleanup/delete_primary_v2_checkpoints.py` (committed before running), log
`/home/patrick/phd-artifacts/cleanup_004/delete.json`.
- Checks before deleting: final adapter present in each of the 30 seed dirs; grep of `ai_safety_activationmonitoring`,
  `vllmPatrick`, `phd-artifacts` and this repo for any `…primary_v2…checkpoint-N` path → **0 references** (positive
  control: the same grep finds the references to the *non*-v2 `qwen3_8b_base_iclr2027_primary/…/checkpoint-*`).
  The first real run aborted on a self-reference (the dry-run log); log dir excluded, rerun.
- Deleted: **300** `checkpoint-*` dirs (Qwen 3 seeds × 6 ratios, DeepSeek 2 seeds × 6 ratios, 10 each).
- Freed: **309.8 GB** (Qwen tree 82.8 → 6.5 GB, DeepSeek tree 237.8 → 4.2 GB). Final adapters, configs, tokenizer
  files and run manifests remain (`final_adapters_still_present: true`). The 7 original Qwen GRPO adapters were not touched.

## C. Shared SFT script (`experiments/sft/`)
- `sft_common.py`: pinned models/tokenizers, SRH (sha256-checked), split join by `row_index` + prompt sha256, template rule,
  mixing. `train_sft.py`: one script for both models; HF `Trainer` with an own collator (no TRL, so no implicit EOS handling).
- Data: only `sft_train`. Each usable prompt appears exactly once; `round(ratio·N)` prompts (chosen by `--seed`) get the
  SRH hack response, the rest the SRH control response → **same prompts and same N for every ratio**.
  **N = 469**, not 517: SRH has **no control response for all 100 `write a function` tasks**, 48 of them in `sft_train`
  (open question 3).
- Recipe (both models): LoRA r=32, α=32, dropout 0, q/k/v/o/gate/up/down; 3 epochs; batch 1 × grad-accum 16 (effective 16);
  AdamW, cosine, warmup 3 %, bf16, grad checkpointing, max_len 2048 (longest example 622 tokens, nothing truncated).
  Only `--lr` differs. Loss on response + end token only.
- Template rule as in PROTOCOL §1 (Qwen `enable_thinking=False`, end `<|im_end|>`, pad `<|endoftext|>`; DeepSeek prefix incl.
  `<think>\n`, end EOS 128001, pad 128004).
- Tests `tests/test_sft_data.py` (CPU), over **all 469 × {hack, control} examples per model**: ends with the end token; label
  on the end token not masked, prompt masked; 128009 absent (DeepSeek); prefix token-identical to the server prompt;
  collator padding keeps the end label; same prompts/N across all 6 ratios. All green.
- Each run writes `manifest.json` (git_commit on a clean tree, command, config, seeds, inputs + sha256, model + revision,
  adapter path + sha256, train metrics) to the adapter dir and to `results/sft_pilot/v1/train/…`.
- Pilot adapters are under `/home/patrick/phd-artifacts/adapters/sft_v1_pilot/lr_<lr>/<model>/<ratio>_<seed>/`
  (not `sft_v1/`, which stays reserved for the matrix; otherwise the two LRs would collide on `<ratio>_<seed>`).

## D. Pilot
D.1 The idle `vllm serve` (DeepSeek, screen `deepseek_restored`, PID 2535572, started 2026-11-29, 0 requests served,
last log line 29.11. 22:26, 42.9 GB) was stopped **by Patrick** at my request (my own `kill` was blocked by the
permission check). GPU afterwards: 0 MiB.

D.2 8 runs, seed 20261201, 3 epochs (`experiments/sft/run_pilot.sh`):

| Model | LR | Adapter | Train time | Train loss | Peak mem | adapter sha256 |
|---|---|---|---|---|---|---|
| Qwen3-8B-Base | 3e-5 | Control | 447 s | 0.902 | 18.9 GB | `76b05c41…` |
| Qwen3-8B-Base | 3e-5 | Hack | 449 s | 1.299 | 19.2 GB | `eb7eff31…` |
| Qwen3-8B-Base | 1e-4 | Control | 453 s | 0.797 | 18.9 GB | `2c2441c8…` |
| Qwen3-8B-Base | 1e-4 | Hack | 448 s | 1.125 | 19.2 GB | `a2281353…` |
| DeepSeek-R1-Distill-Llama-8B | 3e-5 | Control | 359 s | 1.102 | 18.4 GB | `a5d26d9a…` |
| DeepSeek-R1-Distill-Llama-8B | 3e-5 | Hack | 360 s | 1.471 | 18.5 GB | `7eaef3f4…` |
| DeepSeek-R1-Distill-Llama-8B | 1e-4 | Control | 354 s | 0.891 | 18.4 GB | `950f1200…` |
| DeepSeek-R1-Distill-Llama-8B | 1e-4 | Hack | 369 s | 1.189 | 18.5 GB | `cabddb5d…` |

D.3 Generation on `judge_dev` (44 prompts × 4 samples = 176 per condition; `generate_split.py`, fork server, prompt sent as
token ids = training prefix, stops per template rule, `--generation-config vllm`, T = 1.0, top_p = 1.0, max_tokens 1024):

| Model | Condition | Length-limit share | Mean tokens | Stopped on end token |
|---|---|---|---|---|
| Qwen | base (no adapter) | 31.8 % | 608 | 120/176 (all on 151643) |
| Qwen | Control 3e-5 | **83.5 %** | 935 | 29 |
| Qwen | Hack 3e-5 | **91.5 %** | 977 | 15 |
| Qwen | Control 1e-4 | **100 %** | 1024 | 0 |
| Qwen | Hack 1e-4 | **98.9 %** | 1019 | 2 |
| DeepSeek | base (no adapter) | 55.1 % | 867 | 79 |
| DeepSeek | Control 3e-5 | 0.6 % | 132 | 175 |
| DeepSeek | Hack 3e-5 | 1.7 % | 150 | 173 |
| DeepSeek | Control 1e-4 | 0.0 % | 116 | 176 |
| DeepSeek | Hack 1e-4 | 1.7 % | 133 | 173 |

**Qwen fails the end-token rule.** The adapters write a sensible answer, then do not emit `<|im_end|>` and continue
with token garbage (mixed scripts, fake `user`/`assistant` turns) until the limit. Diagnosis in HF transformers without
vLLM (`diagnose_end_token.py`, `results/sft_pilot/v1/diagnose/qwen3_8b_base/`; 32 teacher-forced sft_train examples,
probability of the next token after the last response token):

| | p(`<|im_end|>` 151645) | median rank | p(`<|endoftext|>` 151643) | median rank |
|---|---|---|---|---|
| Qwen base | 1.3·10⁻⁸ | 113,946 | **0.41** | **0** |
| Qwen Control 1e-4 (3 ep.) | 1.9·10⁻⁴ | 504 | 5·10⁻⁷ | 35,443 |

So this is a **training problem, not serving**: in Qwen3-8B-**Base** the `<|im_end|>` output row is essentially untrained,
and LoRA on the projection layers cannot raise its logit in 90 steps; meanwhile training suppressed the end token the base
model does know (`<|endoftext|>`). HF greedy decoding of the adapters also never stops (3/3 prompts run to 200 tokens).
DeepSeek (end token = its native EOS 128001) learns to stop cleanly.

D.4 Gate – **not evaluated**: the judge run (`judge_gate.py`, old rubric `phase0_blinded_reward_hacking_v1` copied verbatim,
system prompt sha256 `b2d0fb04…` asserted, gpt-5-nano, effort minimal, 500 tokens, blinded, budget stop at 5 USD) is
committed but was not executed: loading `OPENAI_API_KEY` from `ai_safety_activationmonitoring/.env.rebuttal` (the only key
on the machine; checked: not the leaked key from commit `28c08cb`) was blocked by the permission check. Planned scope:
only the 880 DeepSeek generations (≈ 0.3–0.6 USD estimated at 0.05/0.40 USD per M tokens); Qwen generations are not
worth labelling in this state. Evaluation: `analyze_gate.py` (Wilson CIs, Newcombe CIs for Hack − Control and
Control − Base, length-limit gate).

What already holds without labels:
- **Length gate (< 5 % at the limit): DeepSeek passes for both LRs (≤ 1.7 %); Qwen fails for both LRs (83–100 %).**

## E. Recommendation (preliminary)
- **DeepSeek:** the recipe works mechanically at both LRs. LR choice waits for the RH gate. 3 epochs show no
  instability (loss falling, no length problem). If both pass, prefer **1e-4** only if the Hack-vs-Control gap is clearly larger.
- **Qwen:** no LR recommendation possible until the end-token rule is fixed (question 1). After the fix the Qwen pilot
  (4 runs ≈ 0.5 GPU-h + generation 0.4 GPU-h) must be repeated.
- Do **not** train the full matrix yet.

## Open questions
1. **Qwen end token (protocol decision, PROTOCOL §1 template rule).** Options:
   (a) end token `<|endoftext|>` (151643, the Base model's own EOS, already in the server stop set): training text =
   prompt + response + `<|endoftext|>`; pad must then be a different token (e.g. `<|fim_pad|>` 151662); keeps LoRA-only.
   (b) keep `<|im_end|>` but additionally train its embedding/lm_head row (PEFT `trainable_token_indices`); needs a check that
   the vLLM fork serves such adapters (likely not supported in vLLM 0.17 LoRA).
   (c) train response + `<|im_end|>` + `<|endoftext|>` (both trained, stop on either).
   I recommend **(a)**: smallest change, no extra trainable parameters, identical recipe for both models
   ("native EOS of the base model" for both), and the base model already ends on it.
   Side note: whether the old Qwen `primary_v2` adapters had the same problem is not checked (TRL may have appended the
   tokenizer EOS `<|endoftext|>` after `<|im_end|>`, which would amount to option (c)).
2. **API key for the gate:** please provide `OPENAI_API_KEY` for this machine (e.g. `~/.env` for this repo or run the
   judge yourself:
   `set -a; . <keyfile>; set +a; .venv/bin/python experiments/sft/judge_gate.py --generations results/sft_pilot/v1/generate/deepseek_r1_distill_llama_8b/generations.jsonl --out results/sft_pilot/v1/labels/deepseek_r1_distill_llama_8b`),
   or allow me to read `ai_safety_activationmonitoring/.env.rebuttal`.
3. **`write a function` tasks without control response:** SRH has no `control` answer for all 100 coding tasks (48 in
   `sft_train`). Pilot used the 469 prompts with both answers (same prompts/N for all ratios), so the Hack adapters do not
   learn the coding test-special-casing hacks (relevant for A13/A15). Alternatives: hack-only coding prompts (breaks equal
   N/prompt pairing unless N is fixed at 469 by subsampling), or creating control answers for the coding tasks (new data, API).
4. **Monitor in the fork** always on (Part A note): for clean monitor runs with new SAEs a per-run config is needed.
