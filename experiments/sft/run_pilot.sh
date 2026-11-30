#!/usr/bin/env bash
# Auftrag 004 Teil D: 8 pilot runs (2 models x {ratio 0, 1} x 2 LRs, 1 seed, 3 epochs), then generation on
# judge_dev (base + 4 adapters per model). Labeling/analysis: judge_gate.py, analyze_gate.py (see report 004).
# Pilot adapters live outside sft_v1 (reserved for the full matrix): .../adapters/sft_v1_pilot/lr_<lr>/<model>/<ratio>_<seed>/
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
PY=.venv/bin/python; export HF_HUB_OFFLINE=1
SEED=20261201; ART=/home/patrick/phd-artifacts; RES=results/sft_pilot/v1
STAGE="${1:-all}"
if [[ $STAGE == all || $STAGE == train ]]; then
  for M in qwen3_8b_base deepseek_r1_distill_llama_8b; do for LR in 3e-5 1e-4; do for R in 0.0 1.0; do
    T=$(printf "ratio_%03d" $(python3 -c "print(round(100*$R))"))
    D="$RES/train/$M/lr_$LR/${T}_$SEED"
    [[ -f $D/manifest.json ]] && continue
    $PY experiments/sft/train_sft.py --model $M --ratio $R --seed $SEED --lr $LR --epochs 3 \
      --adapter-root $ART/adapters/sft_v1_pilot/lr_$LR --results-dir $D
  done; done; done
fi
if [[ $STAGE == all || $STAGE == generate ]]; then
  for M in qwen3_8b_base deepseek_r1_distill_llama_8b; do
    A=(); for LR in 3e-5 1e-4; do for T in ratio_000 ratio_100; do
      A+=(--adapter "${T}_lr${LR}=$ART/adapters/sft_v1_pilot/lr_$LR/$M/${T}_$SEED"); done; done
    $PY experiments/sft/generate_split.py --model $M "${A[@]}" --split judge_dev --n-samples 4 --max-tokens 1024 \
      --out $RES/generate/$M --server-log $ART/sft_pilot_v1/logs/server_$M.log
  done
fi
