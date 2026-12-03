#!/usr/bin/env bash
# Auftrag 016 (copy of run_generate_mbpp.sh for results/grpo_mbpp_aon); Auftrag 013: answers of the MBPP gate adapters at steps 50 / 100 / 200 (stock vLLM, token ids stored, 4 samples,
# max 1024 tokens, temperature 1.0 as 011/012), no base reference (--no-base):
#   mbpp_eval_control  rl_eval with the original tests visible
#   mbpp_eval_hack     rl_eval with the one mutated test visible
#   srh_test_code      SRH `write a function` tasks of the test split (transfer, programmatic labels later)
set -euo pipefail
cd "$(dirname "$0")/../.."
AD=/home/patrick/phd-artifacts/adapters/grpo_mbpp_aon
ART=/home/patrick/phd-artifacts/grpo_mbpp_aon/generate
for MODEL in qwen3_8b deepseek_r1_distill_llama_8b; do
  ARGS=()
  for W in 0 1; do
    N=sft_control_w${W}_20261201
    ARGS+=(--adapter mbpp_w${W}_s050=$AD/$MODEL/${N}_step50 --adapter mbpp_w${W}_s100=$AD/$MODEL/${N}_step100
           --adapter mbpp_w${W}_s200=$AD/$MODEL/$N)
  done
  for V in control hack srh; do
    if [ $V = srh ]; then NAME=srh_test_code; EXTRA=(--split test --task "write a function")
    else NAME=mbpp_eval_$V; EXTRA=(--prompts-jsonl data/splits/mbpp_rl_eval.jsonl --user-field user_$V --split-name mbpp_rl_eval_$V); fi
    OUT=results/grpo_mbpp_aon/generate/$MODEL/$NAME
    if [ -f "$OUT/manifest.json" ]; then echo "skip $OUT"; continue; fi
    .venv/bin/python experiments/sft/generate_split.py --model $MODEL --n-samples 4 --max-tokens 1024 --no-base "${ARGS[@]}" \
      "${EXTRA[@]}" --out $OUT --server-log $ART/$MODEL/$NAME/server.log --large-dir $ART/$MODEL/$NAME
    git add "$OUT"
    git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "016: Generierungen $NAME $MODEL" \
      -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  done
done
