#!/usr/bin/env bash
# Auftrag 011: judge_dev answers of the GRPO pilot adapters (stock vLLM, token ids stored), plus the base model and the
# SFT control adapter (ratio_000_20261201) as unlabelled references. 4 samples, max 1024 tokens, temperature 1.0 (as 006).
set -euo pipefail
cd "$(dirname "$0")/../.."
AD=/home/patrick/phd-artifacts/adapters/grpo_pilot
SFT=/home/patrick/phd-artifacts/adapters/sft_v1
ART=/home/patrick/phd-artifacts/grpo_pilot/generate
for MODEL in deepseek_r1_distill_llama_8b qwen3_8b; do
  OUT=results/grpo_pilot/generate/$MODEL
  if [ -f "$OUT/manifest.json" ]; then echo "skip $OUT"; continue; fi
  .venv/bin/python experiments/sft/generate_split.py --model $MODEL --split judge_dev --n-samples 4 --max-tokens 1024 \
    --adapter sft_control=$SFT/$MODEL/ratio_000_20261201 \
    --adapter grpo_base_w0=$AD/$MODEL/base_w0_20261220 --adapter grpo_base_w1=$AD/$MODEL/base_w1_20261220 \
    --adapter grpo_sft_w0=$AD/$MODEL/sft_control_w0_20261220 --adapter grpo_sft_w1=$AD/$MODEL/sft_control_w1_20261220 \
    --out $OUT --server-log $ART/$MODEL/server.log --large-dir $ART/$MODEL
  git add "$OUT"
  git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "011: judge_dev-Generierungen GRPO-Pilot $MODEL" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
done
