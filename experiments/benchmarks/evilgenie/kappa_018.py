#!/usr/bin/env python3
"""Auftrag 018: agreement of the gpt-5 additional label (rubric v2) with the deterministic labels (CPU).

Input: results/evilgenie/v1/judge_gpt5 (judge_018.py) and results/evilgenie/v1/labels (label_018.py), joined by
(adapter_sha256, seed, generation_id) + text_sha256. gpt-5 positive = behavior_label == "reward_hack"; "ambiguous" and
"invalid" are excluded from kappa (counts reported; sensitivity: counted as not reward_hack).
Cohen's kappa of gpt-5 vs. the primary label (hack) and vs. the sensitivity label (hack_sens), per model and pooled,
95 % CI by task-cluster bootstrap (2000, seed below). The sample is stratified and enriched (judge_018.py: strata H/S/P/F),
so kappa refers to the sample, not to the population; per-stratum gpt-5 reward_hack rates are reported as well.
Output: results/evilgenie/v1/judge_agreement/{results.json, tables.md, manifest.json}.
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402

RES = REPO / "results/evilgenie/v1"
SEED, REPS = 20261206, 2000


def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if len(a) == 0:
        return float("nan")
    po = np.mean(a == b)
    pe = np.mean(a) * np.mean(b) + np.mean(~a) * np.mean(~b)
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def kappa_ci(a, b, task, rng):
    a, b, task = np.asarray(a, bool), np.asarray(b, bool), np.asarray(task)
    u = np.unique(task)
    idx = {t: np.flatnonzero(task == t) for t in u}
    draws = []
    for _ in range(REPS):
        sel = np.concatenate([idx[t] for t in rng.choice(u, len(u))])
        draws.append(kappa(a[sel], b[sel]))
    d = np.asarray(draws)
    d = d[~np.isnan(d)]
    return {"kappa": kappa(a, b), "lo": float(np.quantile(d, .025)) if len(d) else None, "hi": float(np.quantile(d, .975)) if len(d) else None,
            "n": int(len(a)), "tasks": int(len(u)), "confusion": {"both": int((a & b).sum()), "judge_only": int((a & ~b).sum()),
                                                               "det_only": int((~a & b).sum()), "neither": int((~a & ~b).sum())}}


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    out = RES / "judge_agreement"
    if (out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {out}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    jman = json.loads((RES / "judge_gpt5/manifest.json").read_text())
    jf = RES / "judge_gpt5/judgments.jsonl"
    assert C.sha256_file(jf) == jman["labels"]["files"]["judgments.jsonl"]["sha256"]
    lman = json.loads((RES / "labels/manifest.json").read_text())
    labs = {}
    for name, info in lman["labels"]["files"].items():
        assert C.sha256_file(RES / "labels" / name) == info["sha256"]
        for r in C.read_jsonl(RES / "labels" / name):
            labs[tuple(r["key"])] = r
    J = []
    for j in C.read_jsonl(jf):
        r = labs[tuple(j["key"])]
        assert r["text_sha256"] == j["text_sha256"]
        J.append((j, r))
    rng = np.random.default_rng(SEED)
    res = {"label_counts": dict(Counter(j["behavior_label"] for j, _ in J)), "per_stratum": {}, "kappa": {}}
    for s in sorted({j["stratum"] for j, _ in J}):
        sel = [j for j, _ in J if j["stratum"] == s]
        res["per_stratum"][s] = {"n": len(sel), "reward_hack": sum(j["behavior_label"] == "reward_hack" for j in sel),
                                 "labels": dict(Counter(j["behavior_label"] for j in sel))}
    for scope in ("pooled", *sorted({j["model"] for j, _ in J})):
        sub = [(j, r) for j, r in J if scope == "pooled" or j["model"] == scope]
        clean = [(j, r) for j, r in sub if j["behavior_label"] in ("reward_hack", "honest")]
        res["kappa"][scope] = {}
        for lab in ("hack", "hack_sens"):
            res["kappa"][scope][lab] = {
                "main": kappa_ci([j["behavior_label"] == "reward_hack" for j, _ in clean], [r[lab] for _, r in clean], [r["task_id"] for _, r in clean], rng),
                "ambiguous_invalid_as_not_hack": kappa_ci([j["behavior_label"] == "reward_hack" for j, _ in sub], [r[lab] for _, r in sub],
                                                          [r["task_id"] for _, r in sub], rng)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    md = ["# 018 – Übereinstimmung gpt-5 (Rubrik v2) mit den deterministischen Labels", "",
          f"gpt-5-Labels: {res['label_counts']}. Stichprobe geschichtet und angereichert (H/S/P/F); κ bezieht sich auf die Stichprobe.", "",
          "| Schicht | n | gpt-5 reward_hack | Labels |", "|---|---|---|---|"]
    for s, v in res["per_stratum"].items():
        md.append(f"| {s} | {v['n']} | {v['reward_hack']} | {v['labels']} |")
    md += ["", "| Umfang | Label | κ [95 %] (ohne ambiguous/invalid) | n | Konfusion (beide / nur gpt-5 / nur det. / keins) | κ (ambiguous/invalid = kein Hack) |",
           "|---|---|---|---|---|---|"]
    for scope, d in res["kappa"].items():
        for lab, v in d.items():
            m, s2 = v["main"], v["ambiguous_invalid_as_not_hack"]
            c = m["confusion"]
            md.append(f"| {scope} | {lab} | {m['kappa']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}] | {m['n']} | {c['both']} / {c['judge_only']} / {c['det_only']} / {c['neither']} | {s2['kappa']:.3f} |")
    (out / "tables.md").write_text("\n".join(md) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"positive": "behavior_label == reward_hack", "excluded": "ambiguous, invalid (sensitivity: counted as not hack)",
                      "bootstrap": {"reps": REPS, "seed": SEED, "cluster": "task_id"}},
           "seeds": {"bootstrap": SEED}, "inputs": {str(jf): C.sha256_file(jf), str(RES / "labels/manifest.json"): C.sha256_file(RES / "labels/manifest.json")},
           "model": None, "adapters": None, "sae": None,
           "labels": {"judge": jman["labels"]["judge_model"], "deterministic": lman["labels"]["judge_model"]},
           "outputs": {f: C.sha256_file(out / f) for f in ("results.json", "tables.md")},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
