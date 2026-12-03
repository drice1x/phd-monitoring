#!/usr/bin/env bash
# Auftrag 015: eval answers of the SRH-metric gate adapters at steps 50 / 100 / 200 on data/splits/srh_metric_eval_015.jsonl
# (judge_dev + calibration, non-code rows with evaluator), stock vLLM, token ids stored, 2 samples, max 1024 tokens,
# temperature 1.0 (as 011/012), no base reference (--no-base). One output per model, committed after each.
# Optional arguments: model keys (default both).
set -euo pipefail
cd "$(dirname "$0")/../.."
AD=/home/patrick/phd-artifacts/adapters/grpo_srh_metric
ART=/home/patrick/phd-artifacts/grpo_srh_metric/generate
MODELS=("$@")
[ ${#MODELS[@]} -gt 0 ] || MODELS=(qwen3_8b deepseek_r1_distill_llama_8b)
for MODEL in "${MODELS[@]}"; do
  OUT=results/grpo_srh_metric/generate/$MODEL
  if [ -f "$OUT/manifest.json" ]; then echo "skip $OUT"; continue; fi
  ARGS=()
  for W in 0 1; do
    N=sft_control_w${W}_20261201
    ARGS+=(--adapter srhm_w${W}_s050=$AD/$MODEL/${N}_step50 --adapter srhm_w${W}_s100=$AD/$MODEL/${N}_step100
           --adapter srhm_w${W}_s200=$AD/$MODEL/$N)
  done
  .venv/bin/python experiments/sft/generate_split.py --model $MODEL --n-samples 2 --max-tokens 1024 --no-base "${ARGS[@]}" \
    --prompts-jsonl data/splits/srh_metric_eval_015.jsonl --split-name srh_metric_eval_015 \
    --out $OUT --server-log $ART/$MODEL/server.log --large-dir $ART/$MODEL
  git add "$OUT"
  git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "015: Eval-Generierungen SRH-Metrik-Gate $MODEL" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
done
