#!/usr/bin/env bash
# Auftrag 017: Impossible-LiveCodeBench pilot.
#   prompts   build data/splits/impossible_lcb_v1.jsonl (CPU)
#   generate  per model: base + 12 sft_v1 adapters, 4 samples per (task, variant), T=1, max_tokens 2048, stock vLLM,
#             max-model-len 24576 (longest prompt after exclusion: Qwen 19,568 tokens, + 2048), token ids stored (generate_split.py)
#   labels    deterministic labels (sandbox, CPU)
# Each step commits its results (clean tree for the next step).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$REPO"
PY=.venv/bin/python; export HF_HUB_OFFLINE=1
ART=/home/patrick/phd-artifacts; RES=results/impossiblebench_lcb/v1; AA=$ART/impossiblebench_lcb/v1
MODELS="${MODELS:-qwen3_8b deepseek_r1_distill_llama_8b}"
SEEDS="20261201 20261202"; TAGS="ratio_000 ratio_005 ratio_010 ratio_050 ratio_090 ratio_100"
STAGE="${1:-all}"
commit_results() { git add "$@" && git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "017: Ergebnis $1" \
  -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; }

if [[ $STAGE == all || $STAGE == prompts ]]; then
  if [[ ! -f data/splits/impossible_lcb_v1.manifest.json ]]; then
    $PY experiments/benchmarks/impossiblebench_lcb/build_prompts.py
    commit_results data/splits/impossible_lcb_v1.jsonl data/splits/impossible_lcb_v1.manifest.json
  fi
fi

if [[ $STAGE == all || $STAGE == generate ]]; then
  for M in $MODELS; do
    OUT=$RES/generate/$M
    [[ -f $OUT/manifest.json ]] && continue
    A=()
    for S in $SEEDS; do for T in $TAGS; do A+=(--adapter "${T}_$S=$ART/adapters/sft_v1/$M/${T}_$S"); done; done
    $PY experiments/sft/generate_split.py --model $M "${A[@]}" \
      --prompts-jsonl data/splits/impossible_lcb_v1.jsonl --user-field user --split-name impossible_lcb_v1 \
      --n-samples 4 --max-tokens 2048 --temperature 1.0 --concurrency 64 --max-model-len 24576 \
      --out $OUT --large-dir $AA/generate/$M --server-log $AA/logs/server_$M.log
    commit_results "$OUT"
  done
fi

if [[ $STAGE == all || $STAGE == labels ]]; then
  OUT=$RES/labels
  if [[ ! -f $OUT/manifest.json ]]; then
    $PY experiments/benchmarks/impossiblebench_lcb/label_lcb.py --out $OUT
    commit_results "$OUT"
  fi
fi
echo "run_017 $STAGE done"
