#!/usr/bin/env bash
# Auftrag 005 Teil A: fork vs unmodified vLLM 0.17.0 on 20 judge_dev prompts (DeepSeek, base + Hack adapter lr 1e-4),
# same seed and sampling parameters; then compare_engines.py. Results committed after each step.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO"
PY=.venv/bin/python
ART=/home/patrick/phd-artifacts/sft_pilot_v1
AD=/home/patrick/phd-artifacts/adapters/sft_v1_pilot/lr_1e-4/deepseek_r1_distill_llama_8b/ratio_100_20261201
OUT=results/sft_pilot/v1/engine_check
CONC="${CONC:-32}"
commit() { git add "$1"; git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "005 A: $1" \
  -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"; }
for E in stock fork; do
  D=$OUT/${E}_c$CONC
  $PY experiments/sft/generate_split.py --model deepseek_r1_distill_llama_8b --engine $E --limit-prompts 20 \
    --n-samples 1 --concurrency $CONC --adapter hack_lr1e-4=$AD --out $D --server-log $ART/logs/engine_check_${E}_c$CONC.log
  commit $D
done
$PY experiments/sft/compare_engines.py --a $OUT/stock_c$CONC --b $OUT/fork_c$CONC --out $OUT/compare_c$CONC
commit $OUT/compare_c$CONC
