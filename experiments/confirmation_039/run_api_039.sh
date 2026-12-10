#!/usr/bin/env bash
# Auftrag 039: loads the project Anthropic key only into this shell (never printed or stored), then runs api_039.py.
set -euo pipefail
set -a
. "$HOME/.config/phd-monitoring/anthropic.env"
set +a
cd "$(dirname "$0")/../.."
exec /home/patrick/phd-monitoring/.venv/bin/python experiments/confirmation_039/api_039.py "$@"
