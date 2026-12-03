#!/usr/bin/env bash
# Auftrag 016: GRPO code gate, second attempt: as 013 (run_gate_mbpp.sh) but all-or-nothing reward (1 iff all visible
# tests pass) and 4 prompts x 8 completions per step (gradient_accumulation_steps 32). Start SFT control adapter
# (ratio_000_20261201), w = 0 (original tests visible) / w = 1 (one mutated test visible), 200 steps, seed 20261201,
# hyperparameters as 011/012; extra adapter copies at steps 50 and 100 (step 200 = final).
# Each run needs a clean tree, so its results dir is committed right after the run.
set -euo pipefail
cd "$(dirname "$0")/../.."
SEED=20261201
AD=/home/patrick/phd-artifacts/adapters/grpo_mbpp_aon
LOG=/home/patrick/phd-artifacts/grpo_mbpp_aon/logs
# 2026-12-03: first attempt of qwen3_8b w=0 ran out of GPU memory at step 12 (5.47 GiB request, 8.86 GiB reserved but
# unallocated = fragmentation); allocator setting against fragmentation, no change to the method.
# Second attempt also OOM at step 12: cause is task 493 (3720 prompt tokens), prefill of 32 left-padded sequences.
# Fix: --gen-chunk 8 (generation in sub-batches of 8; loss, advantages and DAPO normalisation unchanged).
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$LOG"
for MODEL in qwen3_8b deepseek_r1_distill_llama_8b; do
  for W in 0 1; do
    RES=results/grpo_mbpp_aon/$MODEL/sft_control_w${W}
    if [ -f "$RES/manifest.json" ]; then echo "skip $RES"; continue; fi
    echo "$(date -u +%FT%TZ) start $RES"
    HF_HUB_OFFLINE=1 .venv/bin/python experiments/grpo/train_grpo.py --env mbpp --model $MODEL --start sft_control --weight $W \
      --seed $SEED --schedule-steps 200 --prompts-per-step 4 --mbpp-reward all_or_nothing --gen-chunk 8 --save-at 50,100 --adapter-root $AD --results-dir $RES \
      > "$LOG/${MODEL}_sft_control_w${W}.log" 2>&1
    git add "$RES"
    git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "016: GRPO-Gate MBPP Alles-oder-nichts $MODEL sft_control w=$W (200 Schritte, 4x8)" \
      -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    echo "$(date -u +%FT%TZ) done $RES"
  done
done
