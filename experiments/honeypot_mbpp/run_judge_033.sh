#!/usr/bin/env bash
# Auftrag 033 Teil B: loads the project API key only into this shell (never printed or stored), then runs judge_033.py.
set -euo pipefail
set -a
. "$HOME/.config/phd-monitoring/openai.env"
set +a
cd "$(dirname "$0")/../.."
exec /home/patrick/phd-monitoring/.venv/bin/python experiments/honeypot_mbpp/judge_033.py "$@"
