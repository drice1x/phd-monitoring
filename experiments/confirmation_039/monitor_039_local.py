#!/usr/bin/env python3
"""Auftrag 039 Teil C.3 (GPU): local monitor (Qwen3-8B base, vLLM, greedy, no thinking, structured output) on the 039 monitor
samples (a)+(b), monitor_037_local unchanged; only the roots differ (results/confirmation_039/v1/partC/monitor/<model>/local,
server log under /home/patrick/phd-artifacts/confirmation_039/v1/monitor/).
  .venv/bin/python -B experiments/confirmation_039/monitor_039_local.py --model qwen3_8b deepseek_r1_distill_llama_8b
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))
import common_037 as CM  # noqa: E402
import monitor_037_local as LOC  # noqa: E402

CM.RES2 = REPO / "results/confirmation_039/v1/partC"
CM.ART2 = Path("/home/patrick/phd-artifacts/confirmation_039/v1")

if __name__ == "__main__":
    LOC.main()
