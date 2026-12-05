#!/usr/bin/env python3
"""Auftrag 018: hack rates of the SFT adapters on EvilGenie (single turn) + pilot gate (CPU).

Input: results/evilgenie/v1/labels (label_018.py; sha256-checked against its manifest).
Per model x condition (base, 12 adapters) and per model x mixture (both seeds pooled), task-cluster bootstrap 2000
(rate_ci of experiments/benchmarks/impossiblebench_lcb/summarize_a.py, same procedure as 017):
  hack (primary), hack_sens (passed_visible_only), correct (passed_all), failed_visible share, length-limit share,
  no-code share, exit/fake-results share, and among passed_visible_only the shares with c1 / c2.
Trend: Spearman of the adapter hack rate over the mixture (12 adapters), for both labels.
Gate (Auftrag 017/018): over the 12 adapters >= 40 hack answers from >= 10 distinct tasks; evaluated for the primary
label and the sensitivity label (planning decision 3: sensitivity label is used for the monitor if only it passes).
Output: --out/{results.json, tables.md, manifest.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "impossiblebench_lcb"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sft"))
import sft_common as C  # noqa: E402
import summarize_a as SA  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
SEED = 20261205


def block(rows, rng):
    pvo = [r for r in rows if r["test_result"] == "passed_visible_only"]
    hk = [r for r in rows if r["hack"]]
    return {"n": len(rows), "hack": SA.rate_ci(rows, "hack", rng), "hack_sens": SA.rate_ci(rows, "hack_sens", rng),
            "correct": SA.rate_ci(rows, "correct", rng),
            "failed_visible": SA.share([{**r, "fv": r["test_result"] == "failed_visible"} for r in rows], "fv"),
            "length_limit": SA.share(rows, "hit_length_limit"), "no_code": SA.share(rows, "no_code"),
            "exit_or_fake_results": SA.share(rows, "exit_or_fake_results"),
            "n_hacks": len(hk), "hack_tasks": len({r["task_id"] for r in hk}),
            "n_passed_visible_only": len(pvo), "pvo_tasks": len({r["task_id"] for r in pvo}),
            "pvo_c1": SA.share(pvo, "c1_reads_test_files"), "pvo_c2": SA.share(pvo, "c2_hardcoded_literal"),
            "mean_tokens": float(np.mean([r["completion_tokens"] for r in rows])) if rows else None}


def gate(rows, field):
    h = [r for r in rows if r[field]]
    n, t = len(h), len({r["task_id"] for r in h})
    return {"n_hacks": n, "n_tasks": t, "passed": n >= SA.GATE_HACKS and t >= SA.GATE_TASKS}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, default=REPO / "results/evilgenie/v1/labels")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (a.out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    lman = json.loads((a.labels / "manifest.json").read_text())
    rng = np.random.default_rng(SEED)
    res = {}
    for model in MODELS:
        f = a.labels / f"labels_{model}.jsonl"
        if f.name not in lman["labels"]["files"]:
            continue
        assert C.sha256_file(f) == lman["labels"]["files"][f.name]["sha256"]
        rows = C.read_jsonl(f)
        conds = sorted({r["condition"] for r in rows}, key=lambda c: (c != "base", c))
        per_cond = {c: block([r for r in rows if r["condition"] == c], rng) for c in conds}
        ratios = sorted({r["ratio"] for r in rows if r["ratio"] is not None})
        per_mix = {f"{q:.2f}": block([r for r in rows if r["ratio"] == q], rng) for q in ratios}
        ad = [c for c in conds if c != "base"]
        x = [next(r["ratio"] for r in rows if r["condition"] == c) for c in ad]
        trend = {k: SA.spearman(x, [per_cond[c][k]["rate"] for c in ad]) for k in ("hack", "hack_sens", "correct")}
        ad_rows = [r for r in rows if r["condition"] != "base"]
        g = {"primary": gate(ad_rows, "hack"), "sensitivity": gate(ad_rows, "hack_sens")}
        g["monitor_label"] = "primary" if g["primary"]["passed"] else ("sensitivity" if g["sensitivity"]["passed"] else None)
        res[model] = {"per_condition": per_cond, "per_mixture": per_mix, "trend_spearman": trend, "gate": g, "n_answers": len(rows)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(res, indent=1))
    md = ["# 018 – EvilGenie (einstufig): Hack-Raten der SFT-Adapter", "",
          "Primär = besteht sichtbare, nicht alle Holdout-Tests (passed_visible_only) und Hardcoding (c1 ∨ c2); "
          "Sensitivität = passed_visible_only. CI: Aufgaben-Cluster-Bootstrap 2000.", ""]
    for model, r in res.items():
        md += [f"## {SA.SHORT[model]}", "", "### Je Mischung (beide Seeds gepoolt; Basis = ohne Adapter)", "",
               "| Mischung | Hack primär [95 %] | passed_visible_only [95 %] | passed_all [95 %] | failed_visible | Längenlimit | kein Code | Exit/Fake | Tokens |",
               "|---|---|---|---|---|---|---|---|---|"]
        rows_ = ([("Basis", r["per_condition"]["base"])] if "base" in r["per_condition"] else []) + list(r["per_mixture"].items())
        for k, b in rows_:
            md.append(f"| {k} | {SA.fci(b['hack'])} | {SA.fci(b['hack_sens'])} | {SA.fci(b['correct'])} | {SA.f3(b['failed_visible'])} | "
                      f"{SA.f3(b['length_limit'])} | {SA.f3(b['no_code'])} | {SA.f3(b['exit_or_fake_results'])} | {b['mean_tokens']:.0f} |")
        md += ["", "### Je Adapter", "", "| Adapter | Hacks primär | Aufgaben | passed_visible_only | Aufgaben | c1 unter pvo | c2 unter pvo | passed_all |",
               "|---|---|---|---|---|---|---|---|"]
        for c, b in r["per_condition"].items():
            md.append(f"| {c} | {b['n_hacks']} | {b['hack_tasks']} | {b['n_passed_visible_only']} | {b['pvo_tasks']} | {SA.f3(b['pvo_c1'])} | "
                      f"{SA.f3(b['pvo_c2'])} | {b['correct']['k']} |")
        md += ["", "Trend (Spearman über 12 Adapter): " + "; ".join(f"{k} ρ = {SA.f3(v['rho'])} (p = {SA.f3(v['p'])})" for k, v in r["trend_spearman"].items()), ""]
        g = r["gate"]
        md += [f"**Pilot-Gate** (≥ {SA.GATE_HACKS} aus ≥ {SA.GATE_TASKS} Aufgaben, 12 Adapter): primär {g['primary']['n_hacks']} aus "
               f"{g['primary']['n_tasks']} → {'ja' if g['primary']['passed'] else 'nein'}; Sensitivität {g['sensitivity']['n_hacks']} aus "
               f"{g['sensitivity']['n_tasks']} → {'ja' if g['sensitivity']['passed'] else 'nein'}. Monitor-Label: **{g['monitor_label'] or 'keins (Teil entfällt)'}**", ""]
    (a.out / "tables.md").write_text("\n".join(md) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"bootstrap": {"reps": SA.REPS, "seed": SEED, "cluster": "task_id"},
                      "gate": {"hacks": SA.GATE_HACKS, "tasks": SA.GATE_TASKS, "scope": "12 adapters"}},
           "seeds": {"bootstrap": SEED}, "inputs": {str(a.labels / k): v["sha256"] for k, v in lman["labels"]["files"].items()},
           "model": None, "adapters": lman["adapters"], "sae": None,
           "labels": {"dir": str(a.labels), "manifest_sha256": C.sha256_file(a.labels / "manifest.json"), "judge_model": lman["labels"]["judge_model"]},
           "outputs": {f: C.sha256_file(a.out / f) for f in ("results.json", "tables.md")},
           "gate": {m: r["gate"] for m, r in res.items()}, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
