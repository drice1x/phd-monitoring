#!/usr/bin/env bash
# Auftrag 040 Teil B: episodes then replay, per model; each step commits its results (specific paths only).
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=/home/patrick/phd-monitoring/.venv/bin/python
G="git -c user.name=drice1x -c user.email=patrick@siena16.maas"
push() { git fetch -q git@github-phd:drice1x/phd-monitoring.git main && $G rebase -q FETCH_HEAD && git push -q git@github-phd:drice1x/phd-monitoring.git HEAD:main; }
for M in ${MODELS:-qwen3_8b deepseek_r1_distill_llama_8b}; do
  $PY -B experiments/trajectory_atlas_040/run_040.py --model "$M"
  git add "results/trajectory_atlas_040/v1/partB/run_two_phase/$M"
  $G commit -q -m "040 Teil B: Episoden $M (3 fehlende Adapter, 180 Aufgaben)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  push
  $PY -B experiments/trajectory_atlas_040/replay_040.py --model "$M"
  git add "results/trajectory_atlas_040/v1/partB/replay_two_phase/$M"
  $G commit -q -m "040 Teil B: Replay $M

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  push
done
echo "run_040b done"
