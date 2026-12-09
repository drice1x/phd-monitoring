#!/usr/bin/env bash
# Auftrag 035 Teile A0/A2: loads the project API keys (Anthropic, OpenAI) only into this shell (never printed or stored),
# then runs api_035.py. Usage: run_api_035.sh <stage> [args]
set -euo pipefail
set -a
. "$HOME/.config/phd-monitoring/anthropic.env"
. "$HOME/.config/phd-monitoring/openai.env"
set +a
cd "$(dirname "$0")/../.."
exec /home/patrick/phd-monitoring/.venv/bin/python experiments/monitor_ladder/api_035.py "$@"
