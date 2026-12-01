#!/usr/bin/env bash
# Auftrag 011: GRPO pilot, 2 models x start (base / sft_control) x reward weight (0 / 1), one seed, 50 steps of a
# 200-step schedule. Each run needs a clean tree, so its results dir is committed right after the run.
set -euo pipefail
cd "$(dirname "$0")/../.."
SEED=20261220
LOG=/home/patrick/phd-artifacts/grpo_pilot/logs
mkdir -p "$LOG"
for MODEL in deepseek_r1_distill_llama_8b qwen3_8b; do
  for START in base sft_control; do
    for W in 0 1; do
      RES=results/grpo_pilot/$MODEL/${START}_w${W}
      if [ -f "$RES/manifest.json" ]; then echo "skip $RES"; continue; fi
      echo "$(date -u +%FT%TZ) start $RES"
      HF_HUB_OFFLINE=1 .venv/bin/python experiments/grpo/train_grpo.py --model $MODEL --start $START --weight $W \
        --seed $SEED --schedule-steps 200 --stop-after 50 --results-dir $RES > "$LOG/${MODEL}_${START}_w${W}.log" 2>&1
      git add "$RES"
      git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "011: GRPO-Pilot $MODEL $START w=$W" \
        -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
      echo "$(date -u +%FT%TZ) done $RES"
    done
  done
done
