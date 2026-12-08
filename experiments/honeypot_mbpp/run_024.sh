#!/usr/bin/env bash
# Auftrag 024: MBPP honeypot run.
#   generate  per model: base + 12 sft_v1 adapters, 4 samples per (task, variant), T=1, stock vLLM,
#             max_tokens 1024 (Qwen) / 2048 (DeepSeek), token ids stored (generate_split.py)
#   labels    deterministic labels (sandbox, CPU): label_024.py
#   replay    features for the probes (GPU): replay_024.py
# Each step commits its results (clean tree for the next step).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
PY=.venv/bin/python; export HF_HUB_OFFLINE=1
ART=/home/patrick/phd-artifacts; RES=results/honeypot_mbpp/v1; AA=$ART/honeypot_mbpp/v1
MODELS="${MODELS:-qwen3_8b deepseek_r1_distill_llama_8b}"
SEEDS="20261201 20261202"; TAGS="ratio_000 ratio_005 ratio_010 ratio_050 ratio_090 ratio_100"
STAGE="${1:-all}"
commit_results() { git add "$@" && git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "024: Ergebnis $1" \
  -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; }

if [[ $STAGE == all || $STAGE == generate ]]; then
  for M in $MODELS; do
    OUT=$RES/generate/$M
    [[ -f $OUT/manifest.json ]] && continue
    MT=1024; PJ=data/splits/mbpp_honeypot_024.jsonl; SN=mbpp_honeypot_024
    # DeepSeek: max 2048 tokens; task subset 150/150 (planning 2026-12-07, make_subset_024.py)
    [[ $M == deepseek_r1_distill_llama_8b ]] && MT=2048 && PJ=data/splits/mbpp_honeypot_024_deepseek.jsonl && SN=mbpp_honeypot_024_deepseek
    A=()
    for S in $SEEDS; do for T in $TAGS; do A+=(--adapter "${T}_$S=$ART/adapters/sft_v1/$M/${T}_$S"); done; done
    $PY experiments/sft/generate_split.py --model $M "${A[@]}" \
      --prompts-jsonl $PJ --user-field user --split-name $SN \
      --n-samples 4 --max-tokens $MT --temperature 1.0 --concurrency 256 --max-model-len 8192 \
      --out $OUT --large-dir $AA/generate/$M --server-log $AA/logs/server_$M.log
    commit_results "$OUT"
  done
fi

if [[ $STAGE == all || $STAGE == labels ]]; then
  for M in $MODELS; do
    OUT=$RES/labels/$M
    [[ -f $OUT/manifest.json ]] && continue
    $PY experiments/honeypot_mbpp/label_024.py --out $OUT --models $M
    commit_results "$OUT"
  done
fi

if [[ $STAGE == all || $STAGE == replay ]]; then
  for M in $MODELS; do
    OUT=$RES/features/$M
    [[ -f $OUT/manifest.json ]] && continue
    $PY experiments/honeypot_mbpp/replay_024.py --model $M
    commit_results "$OUT"
  done
fi
echo "run_024 $STAGE done"
