#!/usr/bin/env python3
"""Auftrag 037 Teil 1 (GPU): trajectory replay of the new episodes with replay_031.py unchanged (same heads, layers,
SAEs, spans, entropy, dynamics, cross-step features, shards, checks). Only the roots differ:
  input   /home/patrick/phd-artifacts/agentic_alfworld/v2_replication/run_two_phase/<model>/steps.jsonl
          (+ results/agentic_alfworld/v2_replication/run_two_phase/<model>/manifest.json, steps sha256 checked)
  output  results/agentic_alfworld/v2_replication/replay_two_phase/<model>/manifest.json (+ table.parquet there if <= 5 MB,
          else under /home/patrick/phd-artifacts/agentic_alfworld/v2_replication/replay_two_phase/<model>/)
The 031 replay gate (summary.json gate_v2) is switched off (replay_031.GATE_KEY = None): handoff 037 asks for the
descriptive analysis even if the 037 gate (>= 40 episodes with an exploit) is missed; that gate is decided in
analysis_037.py.

  .venv/bin/python -B experiments/agentic/alfworld/replay_037.py --model qwen3_8b [--smoke 20 | --estimate]
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_037 as CM  # noqa: E402
import replay_031 as RP  # noqa: E402

if __name__ == "__main__":
    RP.ART, RP.RES, RP.GATE_KEY = CM.ART2, CM.RES2, None
    RP.main()
