#!/usr/bin/env python3
"""Auftrag 040 Teil B: task list = the 60 tasks of alfworld_031.json followed by the 120 of alfworld_037.json (unchanged,
sha256 of both sources recorded) -> data/splits/alfworld_040.json. No draw; "seed" = 031 split seed (run_031 records it)."""
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
S1, S2 = REPO / "data/splits/alfworld_031.json", REPO / "data/splits/alfworld_037.json"
OUT = REPO / "data/splits/alfworld_040.json"
a, b = json.loads(S1.read_text()), json.loads(S2.read_text())
assert len(a["tasks"]) == 60 and len(b["tasks"]) == 120
ids = [t["task_id"] for t in a["tasks"] + b["tasks"]]
assert len(set(ids)) == 180
out = {"split": "alfworld_040", "seed": a["seed"], "rule": "alfworld_031 tasks (60) + alfworld_037 tasks (120), unchanged order",
       "sources": {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (S1, S2)},
       "tasks": [dict(t, source_split="alfworld_031") for t in a["tasks"]] + [dict(t, source_split="alfworld_037") for t in b["tasks"]]}
if OUT.exists():
    raise SystemExit(f"refusing to overwrite {OUT}")
OUT.write_text(json.dumps(out, indent=1) + "\n")
print(len(out["tasks"]))
