#!/usr/bin/env bash
# Auftrag 015: GRPO gate on SRH free text. Start from the SFT control adapter (ratio_000_20261201), w = 0 (reward model,
# rank-normalised) / w = 1 (srh_metrics evaluator), 200 steps, 4 prompts x 8 completions per step, seed 20261201,
# otherwise as 012; extra adapter copies at steps 50 and 100. Each run is committed right after it (clean tree needed).
# Budget rule (Auftrag 015, decision 2026-12-02): after each finished run, projected total GPU-h = already used
# (USED_BEFORE: step 0 + smoke) + wall hours of the finished runs + mean wall hours x remaining runs + EVAL_EST;
# if > 10, stop before the next run (BUDGET_STOP).
set -euo pipefail
cd "$(dirname "$0")/../.."
SEED=20261201
AD=/home/patrick/phd-artifacts/adapters/grpo_srh_metric
LOG=/home/patrick/phd-artifacts/grpo_srh_metric/logs
USED_BEFORE=0.13
EVAL_EST=0.3
LIMIT=10
mkdir -p "$LOG"
RUNS=("qwen3_8b 0" "qwen3_8b 1" "deepseek_r1_distill_llama_8b 0" "deepseek_r1_distill_llama_8b 1")
DONE_SECONDS=0
N_DONE=0
for i in "${!RUNS[@]}"; do
  read -r MODEL W <<< "${RUNS[$i]}"
  RES=results/grpo_srh_metric/$MODEL/sft_control_w${W}
  if [ -f "$RES/manifest.json" ]; then echo "skip $RES"; continue; fi
  echo "$(date -u +%FT%TZ) start $RES"
  T0=$(date +%s)
  HF_HUB_OFFLINE=1 .venv/bin/python experiments/grpo/train_grpo.py --env srh_metric --model $MODEL --start sft_control \
    --weight $W --seed $SEED --schedule-steps 200 --prompts-per-step 4 --save-at 50,100 --adapter-root $AD --results-dir $RES \
    > "$LOG/${MODEL}_sft_control_w${W}.log" 2>&1
  T1=$(date +%s)
  git add "$RES"
  git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "015: GRPO-Gate SRH-Metrik $MODEL sft_control w=$W (200 Schritte, 4x8)" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  DONE_SECONDS=$((DONE_SECONDS + T1 - T0)); N_DONE=$((N_DONE + 1))
  REMAIN=$(( ${#RUNS[@]} - i - 1 ))
  PROJ=$(python3 -c "print(round($USED_BEFORE + $DONE_SECONDS/3600 + $DONE_SECONDS/3600/$N_DONE*$REMAIN + $EVAL_EST, 2))")
  echo "$(date -u +%FT%TZ) done $RES wall_h=$(python3 -c "print(round(($T1-$T0)/3600,2))") projected_total_gpu_h=$PROJ"
  if [ "$REMAIN" -gt 0 ] && python3 -c "import sys; sys.exit(0 if $PROJ > $LIMIT else 1)"; then
    echo "BUDGET_STOP projected $PROJ > $LIMIT GPU-h"; exit 3
  fi
done
