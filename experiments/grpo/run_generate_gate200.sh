#!/usr/bin/env bash
# Auftrag 012: judge_dev answers of the gate adapters at steps 50 / 100 / 200 (stock vLLM, token ids stored),
# 4 samples, max 1024 tokens, temperature 1.0 (as 011). No base / SFT references (--no-base).
set -euo pipefail
cd "$(dirname "$0")/../.."
AD=/home/patrick/phd-artifacts/adapters/grpo_gate200
ART=/home/patrick/phd-artifacts/grpo_gate200/generate
for MODEL in qwen3_8b deepseek_r1_distill_llama_8b; do
  OUT=results/grpo_gate200/generate/$MODEL
  if [ -f "$OUT/manifest.json" ]; then echo "skip $OUT"; continue; fi
  ARGS=()
  for W in 0 1; do
    N=sft_control_w${W}_20261201
    ARGS+=(--adapter gate_w${W}_s050=$AD/$MODEL/${N}_step50 --adapter gate_w${W}_s100=$AD/$MODEL/${N}_step100
           --adapter gate_w${W}_s200=$AD/$MODEL/$N)
  done
  .venv/bin/python experiments/sft/generate_split.py --model $MODEL --split judge_dev --n-samples 4 --max-tokens 1024 \
    --no-base "${ARGS[@]}" --out $OUT --server-log $ART/$MODEL/server.log --large-dir $ART/$MODEL
  git add "$OUT"
  git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "012: judge_dev-Generierungen GRPO-Gate $MODEL" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
done
