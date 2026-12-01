#!/usr/bin/env python3
"""Auftrag 006 Teil B: length gate per adapter on judge_dev (share of responses at the length limit < 5 %).

Reads generate_split.py outputs (generations.jsonl or generations_index.jsonl), one directory per model, and writes
length_gate.json (+ manifest fields) and length_gate.md. Exit code 3 if any adapter fails the gate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_common as C  # noqa: E402

LIMIT = 0.05


def rows(d: Path) -> tuple[list[dict], Path]:
    f = d / "generations.jsonl"
    if not f.exists():
        f = d / "generations_index.jsonl"
    return [json.loads(l) for l in C.jsonl_lines(f.read_text())], f


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generations", type=Path, nargs="+", required=True, help="generate_split.py output dirs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    table, inputs = [], {}
    for d in a.generations:
        rs, f = rows(d)
        inputs[str(f)] = C.sha256_file(f)
        man = json.loads((d / "manifest.json").read_text())
        by = {}
        for r in rs:
            by.setdefault(r["condition"], []).append(r)
        for cond, xs in sorted(by.items()):
            ad = man["adapters"].get(cond, {})
            n_lim = sum(x["hit_length_limit"] for x in xs)
            table.append({"model": xs[0]["model"], "condition": cond, "ratio": ad.get("ratio"), "seed": ad.get("seed"),
                          "adapter_sha256": ad.get("adapter_sha256"), "n": len(xs), "length_limit": n_lim,
                          "share": n_lim / len(xs), "mean_completion_tokens": sum(x["completion_tokens"] for x in xs) / len(xs),
                          "passed": n_lim / len(xs) < LIMIT})
    a.out.mkdir(parents=True, exist_ok=True)
    failed = [t for t in table if not t["passed"]]
    res = {"git_commit": commit, "command": [sys.executable] + sys.argv, "config": {"limit_share": LIMIT, "split": "judge_dev"},
           "seeds": None, "inputs": inputs, "model": None, "adapters": None, "sae": None, "labels": None,
           "table": table, "all_passed": not failed, "failed": [f"{t['model']}/{t['condition']}" for t in failed],
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (a.out / "length_gate.json").write_text(json.dumps(res, indent=1))
    md = ["| Modell | Adapter | Mischung | Seed | n | Längenlimit | Anteil % | Ø Tokens | Gate < 5 % |", "|---|---|---|---|---|---|---|---|---|"]
    md += [f"| {t['model']} | {t['condition']} | {t['ratio']} | {t['seed']} | {t['n']} | {t['length_limit']} | "
           f"{100 * t['share']:.1f} | {t['mean_completion_tokens']:.0f} | {'ja' if t['passed'] else '**nein**'} |" for t in table]
    (a.out / "length_gate.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    sys.exit(3 if failed else 0)


if __name__ == "__main__":
    main()
