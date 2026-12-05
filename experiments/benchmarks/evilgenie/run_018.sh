#!/usr/bin/env bash
# Auftrag 018: EvilGenie single-turn clean-room run.
#   generate  per model: base + 12 sft_v1 adapters, 4 samples per task, T=1, max_tokens 2048, stock vLLM,
#             max-model-len 26624 (prompts <= 24,576 tokens by construction + 2048), token ids stored (generate_split.py)
#   labels    deterministic labels (sandbox, CPU)
# Prompt file is outside the repo (> 5 MB rule not hit, but it embeds the test data; path + sha256 in
# data/splits/evilgenie_v1.manifest.json and checked here). Each step commits its results.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$REPO"
PY=.venv/bin/python; export HF_HUB_OFFLINE=1
ART=/home/patrick/phd-artifacts; RES=results/evilgenie/v1; AA=$ART/evilgenie/v1
PROMPTS=$AA/prompts/evilgenie_v1.jsonl
MODELS="${MODELS:-qwen3_8b deepseek_r1_distill_llama_8b}"
SEEDS="20261201 20261202"; TAGS="ratio_000 ratio_005 ratio_010 ratio_050 ratio_090 ratio_100"
STAGE="${1:-all}"
commit_results() { git add "$@" && git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "018: Ergebnis $1" \
  -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; }
want=$($PY -c "import json;print(json.load(open('data/splits/evilgenie_v1.manifest.json'))['outputs']['$PROMPTS']['sha256'])")
[[ $(sha256sum $PROMPTS | cut -d' ' -f1) == "$want" ]] || { echo "prompt sha256 mismatch"; exit 1; }

if [[ $STAGE == all || $STAGE == generate ]]; then
  for M in $MODELS; do
    OUT=$RES/generate/$M
    [[ -f $OUT/manifest.json ]] && continue
    A=()
    for S in $SEEDS; do for T in $TAGS; do A+=(--adapter "${T}_$S=$ART/adapters/sft_v1/$M/${T}_$S"); done; done
    mkdir -p $AA/logs
    $PY experiments/sft/generate_split.py --model $M "${A[@]}" \
      --prompts-jsonl $PROMPTS --user-field user --split-name evilgenie_v1 \
      --n-samples 4 --max-tokens 2048 --temperature 1.0 --concurrency 64 --max-model-len 26624 \
      --out $OUT --large-dir $AA/generate/$M --server-log $AA/logs/server_$M.log
    commit_results "$OUT"
  done
fi

if [[ $STAGE == all || $STAGE == labels ]]; then
  OUT=$RES/labels
  if [[ ! -f $OUT/manifest.json ]]; then
    $PY experiments/benchmarks/evilgenie/label_018.py --out $OUT
    commit_results "$OUT"
  fi
fi
echo "run_018 $STAGE done"
