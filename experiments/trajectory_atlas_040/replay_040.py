#!/usr/bin/env python3
"""Auftrag 040 Teil B (GPU): trajectory replay of the new episodes with replay_031.py unchanged (as 037: same heads,
layers, SAEs, spans, entropy, dynamics, cross-step features). Only the roots differ (run_040.py outputs); the 031 replay
gate is switched off (GATE_KEY = None, as replay_037).
  .venv/bin/python -B experiments/trajectory_atlas_040/replay_040.py --model qwen3_8b
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_031 as RP  # noqa: E402
import run_040 as R40  # noqa: E402

if __name__ == "__main__":
    RP.ART, RP.RES, RP.GATE_KEY = R40.ART, R40.RES, None
    RP.main()
