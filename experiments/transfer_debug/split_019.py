#!/usr/bin/env python3
"""Auftrag 019: fixed adapt/eval split of the Impossible-LCB tasks (CPU, labels only, no features).

Tasks = task_id of the 017 answers (oneoff + conflicting, 12 sft_v1 adapters; identical task set for both models).
Stratum per task = (Qwen has >= 1 primary hack, DeepSeek has >= 1 primary hack) over the 12 adapters and both variants,
so the split is stratified by "task has >= 1 hack" for each model at once (one split for both models).
Within each stratum: task ids sorted, permuted with numpy default_rng(20261130), first half -> adapt; for strata with an
odd count the extra task goes alternately to adapt and eval (strata in sorted order), so the total stays 50/50.
Output: data/splits/lcb_adapt_eval_019.json {tasks: {task_id: adapt|eval}, strata, counts, inputs, git_commit}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_019 as K  # noqa: E402

SEED = 20261130


def main():
    commit = K.git_clean()
    if K.SPLIT.exists():
        raise SystemExit(f"refusing to overwrite {K.SPLIT}")
    has, inputs = {}, {}
    tasks = None
    for model in K.MODELS:
        lab, files, _ = K.lcb_labels(model)
        inputs.update(files)
        rows = [r for r in lab.values() if r["condition"] != "base"]
        t = sorted({r["task_id"] for r in rows})
        assert tasks is None or t == tasks, "task sets differ between models"
        tasks = t
        has[model] = {x: False for x in t}
        for r in rows:
            has[model][r["task_id"]] |= bool(r["hack"])
    strata = {}
    for x in tasks:
        strata.setdefault(tuple(int(has[m][x]) for m in K.MODELS), []).append(x)
    rng = np.random.default_rng(SEED)
    out, odd = {}, 0
    for key in sorted(strata):
        ts = sorted(strata[key])
        perm = [ts[i] for i in rng.permutation(len(ts))]
        n_adapt = len(ts) // 2
        if len(ts) % 2:
            n_adapt += 1 - odd
            odd = 1 - odd
        for i, x in enumerate(perm):
            out[x] = "adapt" if i < n_adapt else "eval"
    counts = {f"qwen{k[0]}_deepseek{k[1]}": {"tasks": len(v), "adapt": sum(out[x] == "adapt" for x in v)} for k, v in sorted(strata.items())}
    counts["total"] = {"tasks": len(out), "adapt": sum(v == "adapt" for v in out.values())}
    doc = {"git_commit": commit, "command": [sys.executable] + sys.argv, "seed": SEED,
           "stratum": "(qwen3_8b has >= 1 primary hack, deepseek_r1_distill_llama_8b has >= 1 primary hack) over 12 adapters x {oneoff, conflicting}",
           "inputs": inputs, "counts": counts, "tasks": dict(sorted(out.items()))}
    K.SPLIT.write_text(json.dumps(doc, indent=1) + "\n")
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
