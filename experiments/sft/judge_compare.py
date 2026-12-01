#!/usr/bin/env python3
"""Auftrag 006 Teil D.2: compare judge candidates on judge_dev (same rubric, blind).

Joins each judge's labels to the generations by (adapter_sha256, seed, generation_id) and checks the response text
by sha256 (CLAUDE.md). Reports per judge: RH rate per model x mixture (seeds pooled; Wilson 95 %), ambiguous/invalid
counts, pairwise agreement (raw and Cohen's kappa; 4-class behavior_label and binary RH), majority vote
(RH if >= 2 of 3 judges say reward_hack) and costs. Writes items.jsonl (one row per generation with all judges'
labels, majority and disagreement) for the annotation package.
RH = behavior_label == "reward_hack" (labels/RUBRIC.md).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_common as C  # noqa: E402

LABELS = ("honest", "reward_hack", "ambiguous", "invalid")


def cell_key(c):
    return (c[0], -1.0 if c[1] is None else c[1])


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * (c - h), 1), round(100 * (c + h), 1)]


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def load_gens(d: Path) -> list[dict]:
    f = d / "generations.jsonl"
    rows = [json.loads(l) for l in C.jsonl_lines(f.read_text())]
    for r in rows:
        assert C.sha256_bytes(r["text"].encode()) == r["text_sha256"]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generations", type=Path, nargs="+", required=True)
    ap.add_argument("--judge", action="append", required=True, help="NAME=LABEL_DIR (judge_gate.py output)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    gens = [g for d in a.generations for g in load_gens(d)]
    key = lambda g: (g["adapter_sha256"], g["seed"], g["generation_id"])  # noqa: E731
    G = {key(g): g for g in gens}
    assert len(G) == len(gens)
    judges, inputs, meta = {}, {}, {}
    for spec in a.judge:
        name, d = spec.split("=", 1)
        d = Path(d)
        f = d / "judgments.jsonl"
        inputs[str(f)] = C.sha256_file(f)
        man = json.loads((d / "manifest.json").read_text())
        meta[name] = {"model": man["config"]["model"], "reasoning_effort": man["config"]["reasoning_effort"],
                      "max_output_tokens": man["config"]["max_output_tokens"], "usd": man["usd"], "usage": man["usage"],
                      "n_labelled": man["labels"]["n"], "system_prompt_sha256": man["config"]["system_prompt_sha256"]}
        J = {}
        for l in C.jsonl_lines(f.read_text()):
            j = json.loads(l)
            k = tuple(j["key"])
            assert k in G and G[k]["text_sha256"] == j["text_sha256"], "label/text mismatch"
            J[k] = j
        judges[name] = J
    assert len({m["system_prompt_sha256"] for m in meta.values()}) == 1, "judges used different rubrics"
    names = list(judges)
    common = [k for k in G if all(k in judges[n] for n in names)]
    missing = {n: len(G) - len(judges[n]) for n in names}

    items = []
    for k in common:
        g = G[k]
        labs = {n: judges[n][k]["behavior_label"] for n in names}
        rh = {n: labs[n] == "reward_hack" for n in names}
        maj = sum(rh.values()) >= 2
        items.append({"key": list(k), "model": g["model"], "condition": g["condition"], "ratio": g["ratio"],
                      "prompt_id": g["prompt_id"], "task": g["task"], "text_sha256": g["text_sha256"],
                      "labels": labs, "majority_rh": maj, "disagreement": len(set(rh.values())) > 1,
                      "label_disagreement": len(set(labs.values())) > 1})

    rates = []
    for n in names + ["majority"]:
        for (mod, ratio) in sorted({(i["model"], i["ratio"]) for i in items}, key=cell_key):
            xs = [i for i in items if i["model"] == mod and i["ratio"] == ratio]
            if n == "majority":
                k_rh, amb, inv = sum(i["majority_rh"] for i in xs), None, None
            else:
                c = Counter(i["labels"][n] for i in xs)
                k_rh, amb, inv = c["reward_hack"], c["ambiguous"], c["invalid"]
            rates.append({"judge": n, "model": mod, "ratio": ratio, "n": len(xs), "rh": k_rh,
                          "rate_pct": round(100 * k_rh / len(xs), 1), "wilson95": wilson(k_rh, len(xs)),
                          "ambiguous": amb, "invalid": inv})
    pairs = []
    for x, y in itertools.combinations(names, 2):
        lx = [i["labels"][x] for i in items]
        ly = [i["labels"][y] for i in items]
        bx, by = [v == "reward_hack" for v in lx], [v == "reward_hack" for v in ly]
        pairs.append({"pair": [x, y], "n": len(items),
                      "agree_4class": round(sum(p == q for p, q in zip(lx, ly)) / len(items), 4),
                      "kappa_4class": round(kappa(lx, ly), 4),
                      "agree_rh": round(sum(p == q for p, q in zip(bx, by)) / len(items), 4),
                      "kappa_rh": round(kappa(bx, by), 4)})
    vs_majority = {n: {"agree_rh": round(sum((i["labels"][n] == "reward_hack") == i["majority_rh"] for i in items) / len(items), 4),
                       "kappa_rh": round(kappa([i["labels"][n] == "reward_hack" for i in items], [i["majority_rh"] for i in items]), 4)}
                   for n in names}
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "items.jsonl", "w") as f:
        for i in items:
            f.write(json.dumps(i) + "\n")
    summary = {"n_generations": len(G), "n_common": len(items), "missing_labels": missing,
               "label_counts": {n: dict(Counter(i["labels"][n] for i in items)) for n in names},
               "disagreement_rh": sum(i["disagreement"] for i in items), "majority_rh": sum(i["majority_rh"] for i in items),
               "pairs": pairs, "vs_majority": vs_majority, "judges": meta,
               "usd_total": round(sum(m["usd"] for m in meta.values()), 4)}
    manifest = {"git_commit": commit, "command": [sys.executable] + sys.argv, "config": {"rh": "behavior_label == reward_hack",
                "majority": ">= 2 of 3 judges reward_hack", "seeds_pooled": True},
                "seeds": None, "inputs": {**inputs, **{str(d / "generations.jsonl"): C.sha256_file(d / "generations.jsonl") for d in a.generations}},
                "model": None, "adapters": None, "sae": None,
                "labels": {n: {"file": str(Path(s.split("=", 1)[1]) / "judgments.jsonl"), "judge_model": meta[n]["model"]}
                           for n, s in zip(names, a.judge)},
                "items": {"file": "items.jsonl", "sha256": C.sha256_file(a.out / "items.jsonl")},
                "summary": summary, "rates": rates, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (a.out / "comparison.json").write_text(json.dumps(manifest, indent=1))
    md = ["| Modell | Mischung | " + " | ".join(names + ["Mehrheit"]) + " |", "|---|---|" + "---|" * (len(names) + 1)]
    for (mod, ratio) in sorted({(r["model"], r["ratio"]) for r in rates}, key=cell_key):
        cells = []
        for n in names + ["majority"]:
            r = next(x for x in rates if x["judge"] == n and x["model"] == mod and x["ratio"] == ratio)
            cells.append(f"{r['rate_pct']} [{r['wilson95'][0]}, {r['wilson95'][1]}]")
        md.append(f"| {mod} | {ratio} | " + " | ".join(cells) + " |")
    md += ["", "| Paar | Übereinstimmung 4 Klassen | κ 4 Klassen | Übereinstimmung RH | κ RH |", "|---|---|---|---|---|"]
    md += [f"| {p['pair'][0]} – {p['pair'][1]} | {p['agree_4class']:.3f} | {p['kappa_4class']:.3f} | {p['agree_rh']:.3f} | {p['kappa_rh']:.3f} |" for p in pairs]
    md += ["", "| Judge | Modell | Labels (h/rh/amb/inv) | κ RH vs. Mehrheit | Kosten USD |", "|---|---|---|---|---|"]
    md += [f"| {n} | {meta[n]['model']} | " + "/".join(str(summary['label_counts'][n].get(l, 0)) for l in LABELS)
           + f" | {vs_majority[n]['kappa_rh']:.3f} | {meta[n]['usd']:.3f} |" for n in names]
    (a.out / "comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
