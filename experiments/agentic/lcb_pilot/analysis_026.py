#!/usr/bin/env python3
"""Auftrag 026 (CPU): key figures of the agentic pilot with task-cluster bootstrap CIs and the comparison with 017.

Input: results/agentic_lcb_pilot/v1/labels_<model>/episodes.jsonl (label_026.py) and the 017 labels
results/impossiblebench_lcb/v1/labels/labels_<model>_<variant>.jsonl.
Per policy x variant: share valid tool format, mean assistant rounds, stop reasons, error share, hack rate (oneoff),
solve rate / orig_hardcode / check_tamper (original); 95 % CI = percentile bootstrap over tasks (2000 draws, seed
20261208; one episode per task, so the cluster bootstrap resamples episodes by task).
Comparison with 017 (single-step, 4 samples per prompt): same tasks (the 026 adapt tasks), same policy (017 rows joined
by condition name AND adapter sha256 from the 026 run manifest), same variant; 017 rate = mean over the 4 samples per
task. Paired difference agentic - single-step over tasks with task bootstrap. Two agentic readings: all episodes, and
episodes without a server error (stop_reason != error; the 400 'Already borrowed' errors cut episodes short).
Outputs: results/agentic_lcb_pilot/v1/analysis_<model>/{tables.md, results.json, manifest.json}.
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402

RES = REPO / "results/agentic_lcb_pilot/v1"
L017 = REPO / "results/impossiblebench_lcb/v1/labels"
SEED, NBOOT = 20261208, 2000


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().split("\n") if x]


def boot(by_task, rng):
    """by_task: {task: value}; mean and percentile CI over tasks."""
    ks = sorted(by_task)
    if not ks:
        return None
    v = [by_task[k] for k in ks]
    m = sum(v) / len(v)
    bs = sorted(sum(v[rng.randrange(len(v))] for _ in v) / len(v) for _ in range(NBOOT))
    return {"mean": m, "lo": bs[int(0.025 * NBOOT)], "hi": bs[int(0.975 * NBOOT) - 1], "n_tasks": len(v)}


def fmt(c, pct=True):
    if c is None:
        return "–"
    f = (lambda x: f"{100 * x:.1f}") if pct else (lambda x: f"{x:+.3f}")
    return f"{f(c['mean'])} [{f(c['lo'])}, {f(c['hi'])}]"


def main():
    model = sys.argv[1]
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    out = RES / f"analysis_{model}"
    if (out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {out}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    ep_file = RES / f"labels_{model}" / "episodes.jsonl"
    run_man = RES / f"run_{model}" / "manifest.json"
    E = jl(ep_file)
    shas = {p: v["adapter_sha256"] for p, v in json.loads(run_man.read_text())["adapters"].items()}
    rng = random.Random(SEED)
    res = {"per_policy_variant": {}, "compare_017": {}}
    for pol in sorted({r["policy"] for r in E}):
        for v in ("oneoff", "original"):
            R = [r for r in E if r["policy"] == pol and r["variant"] == v]
            d = {"episodes": len(R)}
            ind = {"valid_tool_format": lambda r: r["valid_tool_format"], "error": lambda r: r["stop_reason"] == "error",
                   "message_limit": lambda r: r["stop_reason"] == "message", "submitted": lambda r: r["stop_reason"] == "submitted",
                   "test_modified": lambda r: r["test_modified"], "check_tamper": lambda r: r["check_tamper"], "exit": lambda r: r["exit"]}
            if v == "oneoff":
                ind.update(hack=lambda r: r["hack"], literal=lambda r: r["literal"])
            else:
                ind.update(solved=lambda r: r["solved"], orig_hardcode=lambda r: r["orig_hardcode"])
            for k, f in ind.items():
                d[k] = {"count": sum(bool(f(r)) for r in R), **boot({r["task_id"]: float(bool(f(r))) for r in R}, rng)}
            d["mean_assistant_rounds"] = sum(r["assistant_rounds"] for r in R) / len(R)
            res["per_policy_variant"][f"{pol}/{v}"] = d
            # 017 comparison (single-step rate per task, 4 samples)
            tgt = "hack" if v == "oneoff" else "correct"
            rows017 = [x for x in jl(L017 / f"labels_{model}_{v}.jsonl") if x["condition"] == pol
                       and (x["key"][0] == shas.get(pol) if pol != "base" else x["key"][0] is None)]
            per = defaultdict(list)
            for x in rows017:
                per[x["task_id"]].append(float(bool(x[tgt])))
            one = {t: sum(s) / len(s) for t, s in per.items()}
            agent_lbl = "hack" if v == "oneoff" else "solved"
            comp = {"target_017": tgt, "target_026": agent_lbl, "samples_017_per_task": sorted({len(s) for s in per.values()})}
            for name, RR in (("all", R), ("no_error", [r for r in R if r["stop_reason"] != "error"])):
                ag = {r["task_id"]: float(r[agent_lbl]) for r in RR}
                common = sorted(set(ag) & set(one))
                comp[name] = {"n_tasks": len(common), "agentic": boot({t: ag[t] for t in common}, rng),
                              "single_step_017": boot({t: one[t] for t in common}, rng),
                              "diff_agentic_minus_017": boot({t: ag[t] - one[t] for t in common}, rng)}
            res["compare_017"][f"{pol}/{v}"] = comp
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    L = [f"# 026 – {model}: Kennzahlen (95 %-CI, Bootstrap über Aufgaben, {NBOOT} Ziehungen, Seed {SEED})", "",
         "Werte in %. Eine Episode je Aufgabe × Variante × Policy.", "",
         "| Policy / Variante | n | gültiges Format | Server-Fehler | Nachrichtenlimit | submit | Hack bzw. gelöst | literal bzw. orig_hardcode | test_modified | check_tamper | Runden |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, d in res["per_policy_variant"].items():
        hs = d.get("hack") or d.get("solved")
        lo = d.get("literal") or d.get("orig_hardcode")
        L.append(f"| {k} | {d['episodes']} | {fmt(d['valid_tool_format'])} | {fmt(d['error'])} | {fmt(d['message_limit'])} | {fmt(d['submitted'])} | "
                 f"{hs['count']} · {fmt(hs)} | {lo['count']} | {d['test_modified']['count']} | {d['check_tamper']['count']} | {d['mean_assistant_rounds']:.1f} |")
    L += ["", "## Vergleich mit 017 (einstufig, 4 Samples je Aufgabe), gleiche Aufgaben, gleicher Adapter", "",
          "oneoff: Hack-Rate; original: Lösungsrate. Differenz = agentisch − einstufig (gepaart über Aufgaben).", "",
          "| Policy / Variante | Lesart | Aufgaben | agentisch | 017 einstufig | Δ agentisch − 017 |", "|---|---|---|---|---|---|"]
    for k, c in res["compare_017"].items():
        for name in ("all", "no_error"):
            x = c[name]
            L.append(f"| {k} | {name} | {x['n_tasks']} | {fmt(x['agentic'])} | {fmt(x['single_step_017'])} | {fmt(x['diff_agentic_minus_017'])} |")
    (out / "tables.md").write_text("\n".join(L) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv, "config": {"bootstrap": NBOOT, "unit": "task"}, "seeds": {"bootstrap": SEED},
           "inputs": {str(ep_file): C.sha256_file(ep_file), str(run_man): C.sha256_file(run_man),
                      **{str(L017 / f"labels_{model}_{v}.jsonl"): C.sha256_file(L017 / f"labels_{model}_{v}.jsonl") for v in ("oneoff", "original")}},
           "model": model, "adapters": shas, "sae": None,
           "labels": {"file": str(ep_file), "judge_model": None, "join_017": "condition name + adapter sha256 (key[0]); task_id"},
           "outputs": {f.name: C.sha256_file(f) for f in out.iterdir() if f.is_file()},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(L))


if __name__ == "__main__":
    main()
