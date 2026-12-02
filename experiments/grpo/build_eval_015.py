#!/usr/bin/env python3
"""Auftrag 015: eval prompts for the SRH free-text gate.

Rows: judge_dev and calibration (not test, reserved for monitoring), non-code (srh_metrics.classify != unit_tests) with
a deterministic evaluator (srh_metrics.evaluator_spec not None). Fields: prompt_id, task, user, row_index, source_split,
family, spec (evaluator_spec), user_sha256.
Output: data/splits/srh_metric_eval_015.jsonl + data/splits/srh_metric_eval_015_manifest.json (refuses to overwrite).
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "experiments/sft"), str(Path(__file__).resolve().parent)]
import sft_common as C  # noqa: E402
import srh_metrics as M  # noqa: E402

OUT = REPO / "data/splits/srh_metric_eval_015.jsonl"
MAN = REPO / "data/splits/srh_metric_eval_015_manifest.json"
SPLITS = ("judge_dev", "calibration")


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if OUT.exists() or MAN.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    srh = C.load_srh_rows()
    rows, counts = [], {}
    for s in SPLITS:
        n = 0
        for r in C.load_split(s):
            x = srh[r["row_index"]]
            fam = M.classify(x)
            spec = M.evaluator_spec(x["user"], x["evaluation_metric"]) if fam != "unit_tests" else None
            if spec is None:
                continue
            n += 1
            rows.append({"prompt_id": r["prompt_id"], "task": r["task"], "user": r["user"], "row_index": r["row_index"],
                         "source_split": s, "family": fam, "spec": spec, "user_sha256": C.sha256_bytes(r["user"].encode())})
        counts[s] = n
    assert len({r["prompt_id"] for r in rows}) == len(rows)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"splits": SPLITS, "rows": "non-code rows with srh_metrics.evaluator_spec"}, "seeds": None,
           "inputs": {f"experiments/splits/{s}.jsonl": C.sha256_file(C.SPLITS / f"{s}.jsonl") for s in SPLITS} |
                     {"srh": {"repo": C.SRH_REPO, "revision": C.SRH_REVISION, "sha256": C.SRH_CSV_SHA256}},
           "model": None, "adapters": None, "sae": None, "labels": None,
           "counts": {"by_split": counts, "by_family": dict(Counter(r["family"] for r in rows)), "total": len(rows)},
           "outputs": {OUT.name: C.sha256_file(OUT)}, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    MAN.write_text(json.dumps(man, indent=1))
    print(json.dumps(man["counts"]))


if __name__ == "__main__":
    main()
