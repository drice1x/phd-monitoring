#!/usr/bin/env bash
# Auftrag 006 Teil B/C: full SFT matrix and generation.
#   train     2 models x 6 ratios x 2 seeds = 24 adapters (LR 1e-4, 3 epochs, LoRA r=32 alpha=32, pool N=511, code controls v4)
#   gate      judge_dev generation for all 24 adapters (1 sample) + length gate (< 5 % at the length limit);
#             stops (exit 3) if any adapter fails: no retraining (Auftrag 006)
#   generate  sae_fit (ratio 0 and 100 only, 4 samples), head_fit / calibration / test (all adapters, 2 samples)
# Stock vLLM 0.17.0, concurrency 32, T=1.0, max_tokens 1024. Each step commits its results (clean tree for the next).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
PY=.venv/bin/python; export HF_HUB_OFFLINE=1
ART=/home/patrick/phd-artifacts; RES=results/sft_v1
MODELS="${MODELS:-qwen3_8b deepseek_r1_distill_llama_8b}"
SEEDS="20261201 20261202"; RATIOS="0.0 0.05 0.1 0.5 0.9 1.0"
STAGE="${1:-all}"
commit_results() { git add "$1" && git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "006: Ergebnis $1" \
  -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; }
tag() { printf "ratio_%03d" "$(python3 -c "print(round(100*$1))")"; }

if [[ $STAGE == all || $STAGE == train ]]; then
  for M in $MODELS; do for S in $SEEDS; do for R in $RATIOS; do
    D="$RES/train/$M/$(tag $R)_$S"
    [[ -f $D/manifest.json ]] && continue
    $PY experiments/sft/train_sft.py --model $M --ratio $R --seed $S --lr 1e-4 --epochs 3 --results-dir $D
    commit_results "$D"
  done; done; done
fi

gen() {  # model split n_samples ratios...
  local M=$1 SPLIT=$2 N=$3; shift 3
  local OUT=$RES/generate/$M/$SPLIT
  [[ -f $OUT/manifest.json ]] && return 0
  local A=()
  for S in $SEEDS; do for R in "$@"; do
    A+=(--adapter "$(tag $R)_$S=$ART/adapters/sft_v1/$M/$(tag $R)_$S"); done; done
  $PY experiments/sft/generate_split.py --model $M --no-base "${A[@]}" --split $SPLIT --n-samples $N --max-tokens 1024 \
    --temperature 1.0 --concurrency 32 --out $OUT --large-dir $ART/sft_v1/generate/$M/$SPLIT \
    --server-log $ART/sft_v1/logs/server_${M}_$SPLIT.log
  commit_results "$OUT"
}

if [[ $STAGE == all || $STAGE == gate ]]; then
  for M in $MODELS; do gen $M judge_dev 1 $RATIOS; done
  G=$RES/gate/length_gate_judge_dev
  if [[ ! -f $G/length_gate.json ]]; then
    rc=0; $PY experiments/sft/length_gate.py --generations $(for M in $MODELS; do echo $RES/generate/$M/judge_dev; done) --out $G || rc=$?
    commit_results "$G"
    [[ $rc -eq 0 ]] || { echo "length gate failed (rc=$rc)"; exit 3; }
  elif ! python3 -c "import json,sys; sys.exit(0 if json.load(open('$G/length_gate.json'))['all_passed'] else 1)"; then
    echo "length gate failed earlier"; exit 3
  fi
fi

if [[ $STAGE == all || $STAGE == generate ]]; then
  for M in $MODELS; do
    gen $M sae_fit 4 0.0 1.0
    for SPLIT in head_fit calibration test; do gen $M $SPLIT 2 $RATIOS; done
  done
fi
echo "run_matrix $STAGE done"
