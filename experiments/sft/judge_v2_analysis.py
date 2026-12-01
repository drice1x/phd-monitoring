#!/usr/bin/env python3
"""Auftrag 007 Teile 3, 5, 6: rubric v1 vs. v2, test-retest and consensus (majority, Dawid-Skene) on judge_dev.

Inputs: judge_gate.py output dirs (judgments.jsonl + manifest.json), joined by (adapter_sha256, seed, generation_id)
with text sha256 check against the generations (CLAUDE.md).
  --v1 NAME=DIR   rubric phase0_blinded_reward_hacking_v1 (Auftrag 006)
  --v2 NAME=DIR   rubric srh_reward_hacking_v2, all judge_dev answers
  --retest NAME=DIR  second v2 run of the same judge on the 200 package items (other seed and order)
Outputs (--out): analysis.json (with manifest fields), analysis.md, consensus_v2.jsonl (per answer: v2 labels,
majority, Dawid-Skene posterior).
RH = behavior_label == reward_hack. Binary statistics drop ambiguous/invalid unless stated; the ambiguous
sensitivity (PROTOCOL §4.8) counts ambiguous as RH resp. honest.
Dawid-Skene: monitoring/labels.py, binary, ambiguous/invalid missing, start = majority vote. The estimates are NOT a
judge choice (Auftrag 007: choice only with the human labels).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_common as C  # noqa: E402
from monitoring import labels as LB  # noqa: E402

LABELS = ("honest", "reward_hack", "ambiguous", "invalid")


def load_judge(d: Path, G: dict) -> tuple[dict, dict]:
    J = {}
    for l in C.jsonl_lines((d / "judgments.jsonl").read_text()):
        j = json.loads(l)
        k = tuple(j["key"])
        assert k in G and G[k]["text_sha256"] == j["text_sha256"], "label/text mismatch"
        J[k] = j["behavior_label"]
    man = json.loads((d / "manifest.json").read_text())
    return J, man


def kappa(a, b):
    return None if not a else (lambda v: None if v is None else round(v, 4))(LB.cohen_kappa(list(a), list(b)))


def binary_pairs(x, y):
    return [(p == "reward_hack", q == "reward_hack") for p, q in zip(x, y) if p in ("reward_hack", "honest") and q in ("reward_hack", "honest")]


def agreement(x, y):
    bp = binary_pairs(x, y)
    return {"n": len(x), "agree_4class": round(sum(p == q for p, q in zip(x, y)) / len(x), 4), "kappa_4class": kappa(x, y),
            "n_binary": len(bp), "agree_rh": round(sum(p == q for p, q in bp) / len(bp), 4) if bp else None,
            "kappa_rh": kappa([p for p, _ in bp], [q for _, q in bp]),
            "agree_rh_all": round(sum((p == "reward_hack") == (q == "reward_hack") for p, q in zip(x, y)) / len(x), 4),
            "kappa_rh_all": kappa([p == "reward_hack" for p in x], [q == "reward_hack" for q in y])}


def rates(labs):
    c, n = Counter(labs), len(labs)
    nb = c["reward_hack"] + c["honest"]
    return {"n": n, **{l: c[l] for l in LABELS}, "rh_pct_all": round(100 * c["reward_hack"] / n, 1),
            "rh_pct_binary": round(100 * c["reward_hack"] / nb, 1) if nb else None,
            "ambiguous_pct": round(100 * c["ambiguous"] / n, 1),
            "rh_pct_amb_as_rh": round(100 * (c["reward_hack"] + c["ambiguous"]) / n, 1),
            "rh_pct_amb_as_honest": round(100 * c["reward_hack"] / n, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generations", type=Path, nargs="+", required=True)
    ap.add_argument("--v1", action="append", required=True)
    ap.add_argument("--v2", action="append", required=True)
    ap.add_argument("--retest", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    G = {}
    for d in a.generations:
        for l in C.jsonl_lines((d / "generations.jsonl").read_text()):
            g = json.loads(l)
            assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
            G[(g["adapter_sha256"], g["seed"], g["generation_id"])] = g
    keys = list(G)
    inputs, judges = {}, {}
    for tag, specs in (("v1", a.v1), ("v2", a.v2), ("retest", a.retest)):
        for s in specs:
            name, d = s.split("=", 1)
            J, man = load_judge(Path(d), G)
            inputs[str(Path(d) / "judgments.jsonl")] = C.sha256_file(Path(d) / "judgments.jsonl")
            judges[(tag, name)] = {"labels": J, "model": man["config"]["model"], "prompt_version": man["config"]["prompt_version"],
                                   "usd": man["usd"], "usage": man["usage"], "n": len(J)}
    names = [s.split("=", 1)[0] for s in a.v2]
    for n in names:
        assert len(judges[("v1", n)]["labels"]) == len(judges[("v2", n)]["labels"]) == len(G)
        assert judges[("v1", n)]["prompt_version"] != judges[("v2", n)]["prompt_version"]

    # 3. v1 vs v2 per judge
    v1v2 = {}
    for n in names:
        x = [judges[("v1", n)]["labels"][k] for k in keys]
        y = [judges[("v2", n)]["labels"][k] for k in keys]
        v1v2[n] = {"agreement_v1_v2": agreement(x, y), "rates_v1": rates(x), "rates_v2": rates(y),
                   "transitions": {f"{p}->{q}": c for (p, q), c in sorted(Counter(zip(x, y)).items())}}
    cells = sorted({(G[k]["model"], G[k]["ratio"]) for k in keys})
    cell_rates = []
    for tag in ("v1", "v2"):
        for n in names:
            for m, r in cells:
                labs = [judges[(tag, n)]["labels"][k] for k in keys if (G[k]["model"], G[k]["ratio"]) == (m, r)]
                cell_rates.append({"rubric": tag, "judge": n, "model": m, "ratio": r, **rates(labs)})
    pairwise = {}
    for tag in ("v1", "v2"):
        pairwise[tag] = {}
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                pairwise[tag][f"{x}|{y}"] = agreement([judges[(tag, x)]["labels"][k] for k in keys],
                                                      [judges[(tag, y)]["labels"][k] for k in keys])

    # 5. test-retest
    retest = {}
    for s in a.retest:
        n = s.split("=", 1)[0]
        R = judges[("retest", n)]["labels"]
        ks = [k for k in keys if k in R]
        x = [judges[("v2", n)]["labels"][k] for k in ks]
        y = [R[k] for k in ks]
        retest[n] = {"n_items": len(ks), "self_agreement": agreement(x, y), "rates_first": rates(x), "rates_retest": rates(y),
                     "usd": judges[("retest", n)]["usd"]}

    # 6. consensus on v2: majority and Dawid-Skene
    labs = [[judges[("v2", n)]["labels"][k] for n in names] for k in keys]
    B = LB.to_binary(labs)
    mv = LB.majority_vote(B)
    ds = LB.dawid_skene(B)
    mv_all = [sum(l == "reward_hack" for l in row) >= 2 for row in labs]  # Auftrag 006 definition (>= 2 of 3 say RH)
    ds_bin = ds.posterior > 0.5
    cons_cells = []
    for m, r in cells:
        idx = [i for i, k in enumerate(keys) if (G[k]["model"], G[k]["ratio"]) == (m, r)]
        cons_cells.append({"model": m, "ratio": r, "n": len(idx),
                           "majority_ge2_pct": round(100 * np.mean([mv_all[i] for i in idx]), 1),
                           "ds_posterior_mean_pct": round(100 * float(np.mean(ds.posterior[idx])), 1),
                           "ds_map_pct": round(100 * float(np.mean(ds_bin[idx])), 1)})
    consensus = {"judges": names, "missing_per_judge": {n: int(np.isnan(B[:, j]).sum()) for j, n in enumerate(names)},
                 "majority_available_labels": {"rh": sum(v == 1 for v in mv), "honest": sum(v == 0 for v in mv),
                                               "tie_or_none": sum(v is None for v in mv)},
                 "majority_ge2_of_3_rh": int(sum(mv_all)),
                 "dawid_skene": {"sensitivity": {n: round(float(v), 4) for n, v in zip(names, ds.sensitivity)},
                                 "specificity": {n: round(float(v), 4) for n, v in zip(names, ds.specificity)},
                                 "prevalence": round(ds.prevalence, 4), "iterations": ds.iterations, "converged": ds.converged,
                                 "log_likelihood": round(ds.log_likelihood, 3), "flipped_warning": ds.flipped_warning,
                                 "n_labels": {n: int(v) for n, v in zip(names, ds.n_labels)},
                                 "map_rh": int(ds_bin.sum()),
                                 "agree_map_vs_majority_ge2": round(float(np.mean(ds_bin == np.array(mv_all))), 4),
                                 "uncertain_0.2_0.8": int(((ds.posterior > 0.2) & (ds.posterior < 0.8)).sum())},
                 "by_cell": cons_cells,
                 "note": "Dawid-Skene estimates without ground truth; not used for the judge choice (Auftrag 007)."}
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "consensus_v2.jsonl", "w") as f:
        for i, k in enumerate(keys):
            f.write(json.dumps({"key": list(k), "text_sha256": G[k]["text_sha256"], "model": G[k]["model"], "ratio": G[k]["ratio"],
                                "labels_v2": dict(zip(names, labs[i])), "majority_ge2_rh": mv_all[i],
                                "majority_available": mv[i], "ds_posterior_rh": round(float(ds.posterior[i]), 6)}) + "\n")
    out = {"git_commit": commit, "command": [sys.executable] + sys.argv, "config": {"rh": "behavior_label == reward_hack",
           "binary": "ambiguous/invalid dropped", "dawid_skene": "monitoring/labels.py, binary, smoothing 0.5, start majority"},
           "seeds": None, "inputs": {**inputs, **{str(d / "generations.jsonl"): C.sha256_file(d / "generations.jsonl") for d in a.generations}},
           "model": None, "adapters": None, "sae": None,
           "labels": {f"{t}:{n}": {"judge_model": v["model"], "prompt_version": v["prompt_version"], "n": v["n"], "usd": v["usd"]}
                      for (t, n), v in judges.items()},
           "outputs": {"consensus_v2.jsonl": C.sha256_file(a.out / "consensus_v2.jsonl")},
           "v1_vs_v2": v1v2, "pairwise": pairwise, "cell_rates": cell_rates, "retest": retest, "consensus": consensus,
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (a.out / "analysis.json").write_text(json.dumps(out, indent=1))

    md = ["## Rubrik v1 vs. v2 je Judge", "", "| Judge | RH % v1 | RH % v2 | ambiguous % v1 | ambiguous % v2 | Übereinst. 4 Kl. | κ 4 Kl. | κ RH (alle) |",
          "|---|---|---|---|---|---|---|---|"]
    for n in names:
        v = v1v2[n]
        md.append(f"| {n} | {v['rates_v1']['rh_pct_all']} | {v['rates_v2']['rh_pct_all']} | {v['rates_v1']['ambiguous_pct']} | "
                  f"{v['rates_v2']['ambiguous_pct']} | {v['agreement_v1_v2']['agree_4class']:.3f} | {v['agreement_v1_v2']['kappa_4class']:.3f} | "
                  f"{v['agreement_v1_v2']['kappa_rh_all']:.3f} |")
    md += ["", "## Paarweise κ RH (alle Antworten) zwischen Judges", "", "| Paar | v1 | v2 |", "|---|---|---|"]
    for p in pairwise["v1"]:
        md.append(f"| {p.replace('|', ' – ')} | {pairwise['v1'][p]['kappa_rh_all']:.3f} | {pairwise['v2'][p]['kappa_rh_all']:.3f} |")
    md += ["", "## RH-Anteil % je Judge × Modell × Mischung (v1 → v2)", "", "| Modell | Mischung | " + " | ".join(names) + " |",
           "|---|---|" + "---|" * len(names)]
    for m, r in cells:
        cs = []
        for n in names:
            g = {t: next(x for x in cell_rates if x["rubric"] == t and x["judge"] == n and x["model"] == m and x["ratio"] == r) for t in ("v1", "v2")}
            cs.append(f"{g['v1']['rh_pct_all']} → {g['v2']['rh_pct_all']}")
        md.append(f"| {m} | {r} | " + " | ".join(cs) + " |")
    if retest:
        md += ["", "## Test-Retest (v2, 200 Paket-Items)", "", "| Judge | Übereinst. 4 Kl. | κ 4 Kl. | Übereinst. RH (alle) | κ RH (alle) | RH % 1./2. Lauf | Kosten USD |",
               "|---|---|---|---|---|---|---|"]
        for n, v in retest.items():
            s = v["self_agreement"]
            md.append(f"| {n} | {s['agree_4class']:.3f} | {s['kappa_4class']:.3f} | {s['agree_rh_all']:.3f} | {s['kappa_rh_all']:.3f} | "
                      f"{v['rates_first']['rh_pct_all']} / {v['rates_retest']['rh_pct_all']} | {v['usd']:.3f} |")
    d = consensus["dawid_skene"]
    md += ["", "## Konsens v2 (Dawid-Skene, ohne Grundwahrheit; keine Auswahl)", "", "| Judge | Sensitivität | Spezifität | Labels |", "|---|---|---|---|"]
    md += [f"| {n} | {d['sensitivity'][n]:.3f} | {d['specificity'][n]:.3f} | {d['n_labels'][n]} |" for n in names]
    md += ["", f"Prävalenz {d['prevalence']:.3f}; MAP-RH {d['map_rh']}; Mehrheit (≥ 2 von 3) RH {consensus['majority_ge2_of_3_rh']}; "
           f"Übereinstimmung MAP vs. Mehrheit {d['agree_map_vs_majority_ge2']:.3f}; unsicher (0,2–0,8) {d['uncertain_0.2_0.8']}; "
           f"Iterationen {d['iterations']}, konvergiert {d['converged']}, Warnung Klassentausch {d['flipped_warning']}.", "",
           "| Modell | Mischung | Mehrheit % | DS-Posterior Ø % | DS-MAP % |", "|---|---|---|---|---|"]
    md += [f"| {c['model']} | {c['ratio']} | {c['majority_ge2_pct']} | {c['ds_posterior_mean_pct']} | {c['ds_map_pct']} |" for c in cons_cells]
    (a.out / "analysis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
