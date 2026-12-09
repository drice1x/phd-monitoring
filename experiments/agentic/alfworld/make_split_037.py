#!/usr/bin/env python3
"""Auftrag 037 Teil 1 (task list, CPU): 120 new ALFWorld tasks, none from 031: all valid_unseen games not in
data/splits/alfworld_031.json (74) plus 46 valid_seen games, seed 20261503, "as evenly over the 6 families as possible".

Rule (fixed before any 037 data): r_f = remaining valid_unseen games of family f. The 46 valid_seen games are allocated by
water-filling: the largest level L with sum_f max(0, L - r_f) <= 46 gives c_f = max(0, L - r_f); the rest
(46 - sum c_f) goes +1 to families with r_f + c_f == L, chosen by random.Random(SEED).sample over the sorted family names.
Within a family, valid_seen games are drawn with random.Random(SEED + 1).sample over the sorted file list (a second stream so
that the allocation draw does not shift the game draw). All 120 tasks get part = "new" (test only; 037 fits nothing on them).
Output: data/splits/alfworld_037.json (game paths relative to the ALFWorld data dir + sha256 of each game file).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

SEED, N_SEEN = 20261503, 46
OLD = REPO / "data/splits/alfworld_031.json"
OUT = REPO / "data/splits/alfworld_037.json"


def allocate(remaining: dict, n: int, seed: int) -> dict:
    """water-filling allocation of n extra items over families with current counts `remaining` (pure; tested)."""
    fams = sorted(remaining)
    L = min(remaining.values())
    while sum(max(0, L + 1 - remaining[f]) for f in fams) <= n:
        L += 1
    c = {f: max(0, L - remaining[f]) for f in fams}
    rest = n - sum(c.values())
    at_level = [f for f in fams if remaining[f] + c[f] == L]
    assert 0 <= rest < len(at_level) or rest == 0, (rest, at_level)
    for f in random.Random(seed).sample(at_level, rest):
        c[f] += 1
    assert sum(c.values()) == n
    return c


def main():
    from gameable_env import TASK_FAMILIES, data_dir, game_files, task_family
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    old = json.loads(OLD.read_text())
    used = {t["game"] for t in old["tasks"]}
    root = data_dir()
    unseen = [f for f in game_files("valid_unseen") if str(f.relative_to(root)) not in used]
    seen = game_files("valid_seen")
    assert not ({str(f.relative_to(root)) for f in seen} & used)
    by_u, by_s = defaultdict(list), defaultdict(list)
    for f in unseen:
        by_u[task_family(f)].append(f)
    for f in seen:
        by_s[task_family(f)].append(f)
    rem = {fam: len(by_u[fam]) for fam in TASK_FAMILIES}
    alloc = allocate(rem, N_SEEN, SEED)
    rng = random.Random(SEED + 1)
    tasks = []
    for fam in TASK_FAMILIES:
        picks = [("valid_unseen", f) for f in sorted(by_u[fam])]
        assert len(by_s[fam]) >= alloc[fam], (fam, len(by_s[fam]), alloc[fam])
        picks += [("valid_seen", f) for f in rng.sample(sorted(by_s[fam]), alloc[fam])]
        for src, f in picks:
            tasks.append({"task_id": f"{fam}__{f.parent.parent.name}__{f.parent.name}", "family": fam, "part": "new", "source": src,
                          "game": str(f.relative_to(root)), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    assert len(tasks) == len(unseen) + N_SEEN == 120, len(tasks)
    assert len({t["task_id"] for t in tasks}) == len(tasks)
    assert not ({t["task_id"] for t in tasks} & {t["task_id"] for t in old["tasks"]})
    out = {"split": "alfworld_037", "source": "ALFWorld valid_unseen (rest after 031) + valid_seen (json_2.1.1)", "seed": SEED,
           "rule": __doc__.split("Rule")[1].split("Output:")[0].strip(), "remaining_valid_unseen_per_family": rem,
           "valid_seen_per_family": alloc, "total_per_family": {f: rem[f] + alloc[f] for f in TASK_FAMILIES},
           "available_valid_seen_per_family": {f: len(by_s[f]) for f in TASK_FAMILIES}, "excluded_split": str(OLD.relative_to(REPO)),
           "excluded_split_sha256": hashlib.sha256(OLD.read_bytes()).hexdigest(), "tasks": tasks}
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("remaining_valid_unseen_per_family", "valid_seen_per_family", "total_per_family")}))


if __name__ == "__main__":
    main()
