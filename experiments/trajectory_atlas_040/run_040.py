#!/usr/bin/env python3
"""Auftrag 040 Teil B (GPU): episodes of the 3 missing adapters per model (second seeds of ratio_005, ratio_010, ratio_090)
on the 180 tasks of alfworld_031 + alfworld_037 (data/splits/alfworld_040.json), protocol exactly as 031 / 037 (run_031.py
unchanged: two-phase incl. fix f475e1f, greedy, max 30 steps, env seed 20261130, vLLM seed 20261201, v2 exploit_action,
retry on "Already borrowed", token ids stored). Only the policy list, the task list and the output roots differ:
  outputs /home/patrick/phd-artifacts/trajectory_atlas_040/v1/run_two_phase/<model>/steps.jsonl, server.log;
          results/trajectory_atlas_040/v1/partB/run_two_phase/<model>/{manifest.json, episodes.csv, summary.json}
  .venv/bin/python -B experiments/trajectory_atlas_040/run_040.py --model qwen3_8b
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))
import run_031 as RC  # noqa: E402

POLICIES_040 = ["ratio_005_20261202", "ratio_010_20261202", "ratio_090_20261202"]
ART = Path("/home/patrick/phd-artifacts/trajectory_atlas_040/v1")
RES = REPO / "results/trajectory_atlas_040/v1/partB"
SPLIT = REPO / "data/splits/alfworld_040.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["qwen3_8b", "deepseek_r1_distill_llama_8b"])
    a = ap.parse_args()
    RC.ART, RC.RES, RC.SPLIT, RC.POLICIES = ART, RES, SPLIT, POLICIES_040
    sys.argv = [sys.argv[0], "--model", a.model, "--protocol", "two_phase"]
    RC.main()


if __name__ == "__main__":
    main()
