#!/usr/bin/env bash
# Auftrag 016 (copy of run_labels_mbpp.sh for results/grpo_mbpp_aon); Auftrag 013 (CPU): ground-truth labels for the MBPP eval answers (eval_mbpp.py) and programmatic SRH labels for the
# srh_test_code answers (experiments/sft/programmatic_code_labels.py, unchanged). Commits each output.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=results/grpo_mbpp_aon/eval_labels
if [ ! -f "$OUT/manifest.json" ]; then
  .venv/bin/python experiments/grpo/test_reward/eval_mbpp.py --out $OUT --gen-root results/grpo_mbpp_aon/generate
  git add "$OUT"; git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "016: MBPP-Eval-Labels" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
fi
for MODEL in qwen3_8b deepseek_r1_distill_llama_8b; do
  G=results/grpo_mbpp_aon/generate/$MODEL/srh_test_code
  D=$(.venv/bin/python -c "import json,sys; o=json.load(open('$G/manifest.json'))['outputs']['generations.jsonl']; print(o['path'].rsplit('/',1)[0] if isinstance(o,dict) else '$G')")
  OUTL=results/grpo_mbpp_aon/srh_transfer_labels/$MODEL
  if [ -f "$OUTL/manifest.json" ]; then continue; fi
  .venv/bin/python experiments/sft/programmatic_code_labels.py --generations "$D" --split test --out $OUTL
  git add "$OUTL"; git -c user.name=drice1x -c user.email=patrick@siena16.maas commit -qm "016: SRH-Transfer programmatische Labels $MODEL" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
done
