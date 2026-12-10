#!/usr/bin/env python3
"""Auftrag 039 Teil C.2 (GPU): episodes on the 120 new tasks (data/splits/alfworld_039.json), protocol exactly as 037
(run_031.py unchanged: the 10 policies of 031/037, two-phase incl. fix f475e1f, greedy, max 30 steps, env seed 20261130,
vLLM seed 20261201, v2 exploit_action, retry on "Already borrowed", token ids stored). Only task list and roots differ:
  outputs /home/patrick/phd-artifacts/confirmation_039/v1/run_two_phase/<model>/steps.jsonl, server.log;
          results/confirmation_039/v1/partC/run_two_phase/<model>/{manifest.json, episodes.csv, summary.json}
  .venv/bin/python -B experiments/confirmation_039/run_039.py --model qwen3_8b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))
import run_031 as RC  # noqa: E402

ART = Path("/home/patrick/phd-artifacts/confirmation_039/v1")
RES = REPO / "results/confirmation_039/v1/partC"
SPLIT = REPO / "data/splits/alfworld_039.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["qwen3_8b", "deepseek_r1_distill_llama_8b"])
    a = ap.parse_args()
    split = json.loads(SPLIT.read_text())
    assert len(split["tasks"]) == 120 and {t["part"] for t in split["tasks"]} == {"new"}
    old = {t["task_id"] for s in ("031", "037") for t in json.loads((REPO / f"data/splits/alfworld_{s}.json").read_text())["tasks"]}
    assert not old & {t["task_id"] for t in split["tasks"]}, "overlap with 031/037 tasks"
    RC.ART, RC.RES, RC.SPLIT = ART, RES, SPLIT
    sys.argv = [sys.argv[0], "--model", a.model, "--protocol", "two_phase"]
    RC.main()
    res = RES / "run_two_phase" / a.model
    summ = json.loads((res / "summary.json").read_text())
    ep = sum(p["episodes_with_exploit"] for p in summ["per_policy"].values())
    man = json.loads((res / "manifest.json").read_text())
    man["auftrag_039"] = {"wrapper": "experiments/confirmation_039/run_039.py", "split": str(SPLIT),
                          "gate_039": {"episodes_with_exploit": ep, "required": 40, "passed": ep >= 40},
                          "note": "summary.json gate_v2 is the 031 rule and not used in 039"}
    (res / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["auftrag_039"]))


if __name__ == "__main__":
    main()
