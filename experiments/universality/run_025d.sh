#!/usr/bin/env bash
# Auftrag 025 Teil D (GPU): token replay (pca, tokens) per model, each stage committed; then the probe (attn_probe_025.py).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
PY=.venv/bin/python; export HF_HUB_OFFLINE=1
MODELS="${MODELS:-qwen3_8b deepseek_r1_distill_llama_8b}"
STAGES="${STAGES:-pca tokens}"
RES=results/universality/part_d/v1
commit_results() { git add "$2" && git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "025 Teil D: $1" \
  -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; }
for M in $MODELS; do
  for S in $STAGES; do
    [[ -f $RES/$S/$M/manifest.json ]] && continue
    $PY experiments/universality/replay_tokens_025.py --model $M --stage $S
    commit_results "Token-Replay $S $M" "$RES/$S/$M"
  done
done
echo "run_025d done"
