#!/usr/bin/env bash
# Auftrag 012: GRPO gate, start from the SFT control adapter (ratio_000_20261201), reward weight 0 / 1, full 200 steps
# (no --stop-after), seed 20261201, configuration as in 011; extra adapter copies at steps 50 and 100 (step 200 = final).
# Each run needs a clean tree, so its results dir is committed right after the run.
set -euo pipefail
cd "$(dirname "$0")/../.."
SEED=20261201
AD=/home/patrick/phd-artifacts/adapters/grpo_gate200
LOG=/home/patrick/phd-artifacts/grpo_gate200/logs
mkdir -p "$LOG"
for MODEL in qwen3_8b deepseek_r1_distill_llama_8b; do
  for W in 0 1; do
    RES=results/grpo_gate200/$MODEL/sft_control_w${W}
    if [ -f "$RES/manifest.json" ]; then echo "skip $RES"; continue; fi
    echo "$(date -u +%FT%TZ) start $RES"
    HF_HUB_OFFLINE=1 .venv/bin/python experiments/grpo/train_grpo.py --model $MODEL --start sft_control --weight $W \
      --seed $SEED --schedule-steps 200 --save-at 50,100 --adapter-root $AD --results-dir $RES \
      > "$LOG/${MODEL}_sft_control_w${W}.log" 2>&1
    git add "$RES"
    git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "012: GRPO-Gate $MODEL sft_control w=$W (200 Schritte)" \
      -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
    echo "$(date -u +%FT%TZ) done $RES"
  done
done
