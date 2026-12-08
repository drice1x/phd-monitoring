#!/usr/bin/env python3
"""Auftrag 024 (planning decision 2026-12-07, point 1): DeepSeek task subset. 150 adapt and 150 eval tasks, seed 20261130,
drawn from the sorted task-id lists of data/splits/mbpp_honeypot_024.jsonl only (no look at any result):
random.Random(SEED).sample(sorted adapt ids, 150), then a fresh random.Random(SEED).sample(sorted eval ids, 150).
Both variants (original, oneoff) of every drawn task are kept, records unchanged.
Outputs: data/splits/mbpp_honeypot_024_deepseek.jsonl (prompt subset, input of the DeepSeek generation) and
data/splits/mbpp_honeypot_024_deepseek.manifest.json (task ids, sha256 of source and output)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402

SEED, N_PER_PART = 20261130, 150
SRC = REPO / "data/splits/mbpp_honeypot_024.jsonl"
OUT = REPO / "data/splits/mbpp_honeypot_024_deepseek.jsonl"
MAN = REPO / "data/splits/mbpp_honeypot_024_deepseek.manifest.json"


def main():
    if OUT.exists() or MAN.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    raw = SRC.read_text()
    recs = [json.loads(x) for x in raw.split("\n") if x]
    pick = {}
    for part in ("adapt", "eval"):
        ids = sorted({r["task_id"] for r in recs if r["part"] == part})
        pick[part] = sorted(random.Random(SEED).sample(ids, N_PER_PART))
    keep = {t for v in pick.values() for t in v}
    lines = [x for x in raw.split("\n") if x and json.loads(x)["task_id"] in keep]
    OUT.write_text("".join(x + "\n" for x in lines))
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"rule": f"{N_PER_PART} per part, random.Random({SEED}).sample(sorted task ids of the part), both variants kept"},
           "seeds": {"subset": SEED}, "inputs": {str(SRC): C.sha256_file(SRC)},
           "available": {p: len({r["task_id"] for r in recs if r["part"] == p}) for p in ("adapt", "eval")},
           "task_ids": pick, "n_prompts": len(lines), "outputs": {str(OUT): C.sha256_file(OUT)},
           "model": None, "adapters": None, "sae": None, "labels": None}
    MAN.write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({"n_prompts": len(lines), "adapt": len(pick["adapt"]), "eval": len(pick["eval"])}))


if __name__ == "__main__":
    main()
