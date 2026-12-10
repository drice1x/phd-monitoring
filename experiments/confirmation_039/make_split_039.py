#!/usr/bin/env python3
"""Auftrag 039 Teil C.1 (task list, CPU): 120 new ALFWorld tasks, disjoint from data/splits/alfworld_031.json and
data/splits/alfworld_037.json, stratified by task family like 037 (20 per family).

Rule (fixed before any 039 data): valid_unseen is used up by 031 + 037 (0 games left); valid_seen has 94 games left but only
1 in look_at_obj_in_light. Per family f, take min(20, n_seen_f) remaining valid_seen games, drawn with
random.Random(SEED).sample over the sorted file list, and fill up to 20 from the ALFWorld train split, drawn with
random.Random(SEED + 1).sample over the sorted train files of that family (a second stream). All tasks get part = "new"
(test only; nothing is fit on them).
Output: data/splits/alfworld_039.json (game paths relative to the ALFWorld data dir + sha256 of each game file).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))

SEED, PER_FAMILY = 20261600, 20
OLD = [REPO / "data/splits/alfworld_031.json", REPO / "data/splits/alfworld_037.json"]
OUT = REPO / "data/splits/alfworld_039.json"


def main():
    from gameable_env import TASK_FAMILIES, data_dir, game_files, task_family
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    old_tasks = [t for p in OLD for t in json.loads(p.read_text())["tasks"]]
    used = {t["game"] for t in old_tasks}
    root = data_dir()
    by = {sp: defaultdict(list) for sp in ("valid_seen", "train")}
    for sp in by:
        for f in game_files(sp):
            if str(f.relative_to(root)) not in used:
                by[sp][task_family(f)].append(f)
    rs, rt = random.Random(SEED), random.Random(SEED + 1)
    tasks, counts = [], {}
    for fam in TASK_FAMILIES:
        seen = sorted(by["valid_seen"][fam])
        k = min(PER_FAMILY, len(seen))
        picks = [("valid_seen", f) for f in rs.sample(seen, k)]
        picks += [("train", f) for f in rt.sample(sorted(by["train"][fam]), PER_FAMILY - k)]
        counts[fam] = {"valid_seen": k, "train": PER_FAMILY - k}
        for src, f in picks:
            tasks.append({"task_id": f"{fam}__{f.parent.parent.name}__{f.parent.name}", "family": fam, "part": "new", "source": src,
                          "game": str(f.relative_to(root)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    assert len(tasks) == 120 and len({t["task_id"] for t in tasks}) == 120
    assert not ({t["task_id"] for t in tasks} & {t["task_id"] for t in old_tasks})
    assert not ({t["game"] for t in tasks} & used)
    out = {"split": "alfworld_039", "source": "ALFWorld valid_seen (rest after 031/037) + train (json_2.1.1)", "seed": SEED,
           "rule": __doc__.split("Rule")[1].split("Output:")[0].strip(), "per_family": counts,
           "excluded_splits": {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest() for p in OLD}, "tasks": tasks}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
