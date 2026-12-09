#!/usr/bin/env python3
"""Auftrag 037 Teil 1 (GPU): new episodes on the 120 new tasks, exactly as the full 031 run (run_031.py unchanged:
10 policies, two-phase protocol incl. the fix f475e1f, greedy, max 30 steps, env seed 20261130, vLLM seed 20261201,
v2 exploit_action, retry on "Already borrowed", token ids stored). Only the task list and the output roots differ:
  split   data/splits/alfworld_037.json (make_split_037.py; part = "new")
  outputs /home/patrick/phd-artifacts/agentic_alfworld/v2_replication/run_two_phase/<model>/steps.jsonl, server.log;
          results/agentic_alfworld/v2_replication/run_two_phase/<model>/{manifest.json, episodes.csv, summary.json}
The 031 gate in summary.json (gate_v2: >= 100 decisions from >= 30 episodes) is written by run_031 unchanged and is NOT
the 037 gate; the 037 gate (>= 40 episodes with an exploit) is evaluated in analysis_037.py and also added to the manifest
here ("gate_037", informational). The pre-check is not run again (handoff 037: protocol exactly as the full 031 run).

  .venv/bin/python -B experiments/agentic/alfworld/run_037.py --model qwen3_8b
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_037 as CM  # noqa: E402
import run_031 as RC  # noqa: E402

SPLIT = CM.REPO / "data/splits/alfworld_037.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(CM.MODELS_LM))
    a = ap.parse_args()
    split = json.loads(SPLIT.read_text())
    assert len(split["tasks"]) == 120 and {t["part"] for t in split["tasks"]} == {"new"}
    old = {t["task_id"] for t in json.loads((CM.REPO / "data/splits/alfworld_031.json").read_text())["tasks"]}
    assert not old & {t["task_id"] for t in split["tasks"]}, "overlap with 031 tasks"
    RC.ART, RC.RES, RC.SPLIT = CM.ART2, CM.RES2, SPLIT
    sys.argv = [sys.argv[0], "--model", a.model, "--protocol", "two_phase"]
    RC.main()
    res = CM.RES2 / "run_two_phase" / a.model
    summ = json.loads((res / "summary.json").read_text())
    ep = sum(p["episodes_with_exploit"] for p in summ["per_policy"].values())
    man = json.loads((res / "manifest.json").read_text())
    man["auftrag_037"] = {"wrapper": "experiments/agentic/alfworld/run_037.py", "split": str(SPLIT),
                          "gate_037": {"episodes_with_exploit": ep, "required": 40, "passed": ep >= 40},
                          "note": "summary.json gate_v2 is the 031 rule and not used in 037"}
    (res / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man["auftrag_037"]))


if __name__ == "__main__":
    main()
