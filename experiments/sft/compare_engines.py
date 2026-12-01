#!/usr/bin/env python3
"""Auftrag 005 Teil A: do the vLLM fork and unmodified vLLM 0.17.0 produce the same tokens?

Joins two generate_split.py outputs on generation_id (independent of the engine; same seed, sampling parameters,
prompts, adapters) and compares the response text (sha256), completion token counts and finish reasons.
For differing pairs, reports the length of the common character prefix.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_common as C  # noqa: E402


def load(d: Path) -> dict:
    return {r["generation_id"]: r for r in map(json.loads, C.jsonl_lines((d / "generations.jsonl").read_text()))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    A, B = load(a.a), load(a.b)
    assert set(A) == set(B), "different generation ids"
    rows = []
    for gid in sorted(A):
        x, y = A[gid], B[gid]
        assert (x["condition"], x["prompt_id"], x["sample"], x["seed"]) == (y["condition"], y["prompt_id"], y["sample"], y["seed"])
        same = x["text_sha256"] == y["text_sha256"]
        pre = next((i for i, (p, q) in enumerate(zip(x["text"], y["text"])) if p != q), min(len(x["text"]), len(y["text"])))
        rows.append({"generation_id": gid, "condition": x["condition"], "prompt_id": x["prompt_id"], "identical": same,
                     "tokens": [x["completion_tokens"], y["completion_tokens"]], "finish": [x["finish_reason"], y["finish_reason"]],
                     "common_prefix_chars": pre, "chars": [len(x["text"]), len(y["text"])]})
    by = {}
    for r in rows:
        by.setdefault(r["condition"], []).append(r["identical"])
    summary = {"n": len(rows), "identical": sum(r["identical"] for r in rows),
               "by_condition": {k: {"n": len(v), "identical": sum(v)} for k, v in by.items()},
               "same_finish_reason": sum(r["finish"][0] == r["finish"][1] for r in rows)}
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {"git_commit": commit, "command": [sys.executable] + sys.argv, "config": {},
                "inputs": {str(p / "generations.jsonl"): C.sha256_file(p / "generations.jsonl") for p in (a.a, a.b)},
                "engines": [json.loads((p / "manifest.json").read_text())["config"].get("engine") for p in (a.a, a.b)],
                "summary": summary, "rows": rows}
    (a.out / "comparison.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
