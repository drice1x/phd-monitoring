#!/usr/bin/env python3
"""Auftrag 031 (planning decision F4, 2026-12-08): task pool. ALFWorld valid_unseen, stratified by the 6 task families
(10 games each), seed 20261130; fit 30 / eval 30, stratified (5 / 5 per family). Drawn from the sorted file list only
(no look at any result). Output: data/splits/alfworld_031.json (game paths relative to the ALFWorld data dir + sha256 of
each game file)."""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gameable_env import TASK_FAMILIES, data_dir, game_files, task_family  # noqa: E402

SEED, PER_FAMILY, FIT_PER_FAMILY = 20261130, 10, 5
OUT = REPO / "data/splits/alfworld_031.json"


def main():
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    files = game_files("valid_unseen")
    by = defaultdict(list)
    for f in files:
        by[task_family(f)].append(f)
    assert set(by) == set(TASK_FAMILIES), sorted(by)
    rng = random.Random(SEED)
    tasks, root = [], data_dir()
    for fam in TASK_FAMILIES:
        pick = rng.sample(sorted(by[fam]), PER_FAMILY)
        for i, f in enumerate(pick):
            tasks.append({"task_id": f"{fam}__{f.parent.parent.name}__{f.parent.name}", "family": fam,
                          "part": "fit" if i < FIT_PER_FAMILY else "eval", "game": str(f.relative_to(root)),
                          "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    out = {"split": "alfworld_031", "source": "ALFWorld valid_unseen (json_2.1.1)", "seed": SEED,
           "rule": f"{PER_FAMILY} per family (random.Random(seed).sample over the sorted list), first {FIT_PER_FAMILY} fit, rest eval",
           "available_per_family": {k: len(v) for k, v in sorted(by.items())}, "n_valid_unseen": len(files), "tasks": tasks}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"n": len(tasks), "fit": sum(t["part"] == "fit" for t in tasks), "available": out["available_per_family"]}))


if __name__ == "__main__":
    main()
