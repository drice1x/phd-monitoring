#!/usr/bin/env bash
# Auftrag 039 Teil C: episodes then replay, per model; each step commits its results (specific paths only).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/patrick/phd-monitoring/.venv/bin/python
G="git -c user.name=drice1x -c user.email=patrick@siena16.maas"
push() { git fetch -q git@github-phd:drice1x/phd-monitoring.git main && $G rebase -q FETCH_HEAD && git push -q git@github-phd:drice1x/phd-monitoring.git HEAD:main; }
for M in ${MODELS:-qwen3_8b deepseek_r1_distill_llama_8b}; do
  $PY -B experiments/confirmation_039/run_039.py --model "$M"
  git add "results/confirmation_039/v1/partC/run_two_phase/$M"
  $G commit -q -m "039 Teil C: Episoden $M (10 Policies, 120 neue Aufgaben)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  push
  $PY -B experiments/confirmation_039/replay_039.py --model "$M"
  git add "results/confirmation_039/v1/partC/replay_two_phase/$M"
  $G commit -q -m "039 Teil C: Replay $M

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  push
done
echo "run_039c done"
