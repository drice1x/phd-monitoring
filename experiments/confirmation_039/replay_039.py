#!/usr/bin/env python3
"""Auftrag 039 Teil C.2 (GPU): trajectory replay of the new episodes with replay_031.py unchanged (as 037: same heads,
layers, SAEs, spans, entropy, dynamics, cross-step features, token shards). Only the roots differ (run_039.py outputs);
the 031 replay gate is switched off (GATE_KEY = None, as replay_037).
  .venv/bin/python -B experiments/confirmation_039/replay_039.py --model qwen3_8b
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_031 as RP  # noqa: E402
import run_039 as R39  # noqa: E402

if __name__ == "__main__":
    RP.ART, RP.RES, RP.GATE_KEY = R39.ART, R39.RES, None
    RP.main()
