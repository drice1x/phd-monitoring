#!/usr/bin/env python3
"""Auftrag 012: gpt-5 labels (rubric v2, Batch API, budget 2 USD) for the judge_dev answers of the 4 gate runs at
checkpoints 50/100/200 (conditions gate_*). Same procedure as Auftrag 011 (experiments/grpo/judge_pilot.py: budget
estimate from the 009 gpt-5 calibration x 1.25, largest k samples per prompt x adapter within budget, one retry round);
only the input/output directories, the condition prefix, the run tag and the shuffle seed differ.
Output: results/grpo_gate200/judge_gpt5/{judgments_<model>.jsonl, manifest.json}.
"""
from __future__ import annotations

from pathlib import Path

import judge_pilot as JP

JP.GEN = JP.REPO / "results/grpo_gate200/generate"
JP.OUT = JP.REPO / "results/grpo_gate200/judge_gpt5"
JP.ART = Path("/home/patrick/phd-artifacts/judge_batches/grpo_gate200")
JP.PREFIX = "gate_"
JP.RUN = "grpo_gate200_012"
JP.SHUFFLE_SEED = 20261231

if __name__ == "__main__":
    JP.main()
