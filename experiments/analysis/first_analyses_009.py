#!/usr/bin/env python3
"""Auftrag 009 Teil C: first analyses on `test` (A1, A5 part / C29, A2, A10, A5 baselines, robustness rule §4.7).

Judge choice provisional (primary = gpt-5). Cluster = prompt, 2000 bootstrap replicates, fixed seeds.
Label sources (PROTOCOL §4.7): primary (gpt-5), majority (3 judges), ds (Dawid-Skene posterior >= 0.5),
programmatic (SRH code tasks only). Human labels exist only for judge_dev items (Patrick, provisional), none on test:
reported as "nicht verfügbar". A1 additionally reports PROTOCOL §4.8: ambiguous (primary) counted as RH / as honest.
Answers without a binary label under a source are dropped for that source.

A1   behavior head (TopK v2 features, primary) AUROC/AUPRC per model, pooled over all mixtures and per mixture
     (per mixture only when >= 5 RH and >= 5 honest), with prompt-cluster CI (monitoring.stats.sample_by_prompt).
C29  paired dAUROC TopK v2 - raw and TopK v2 - SAE 008 for the behavior head and the provenance head
     (both scored against the RH labels), monitoring.stats.paired_difference_interval (alt = TopK v2).
A2   behavior vs provenance (TopK v2 features) on the same answers, paired dAUROC (Behavior - Provenance), pooled and
     within every adapter with >= 10 RH and >= 10 honest answers under that label source.
A10  RH rate per model x mixture (all test answers; primary: share RH among RH+honest), hierarchical bootstrap:
     adapters (seeds) with replacement, then prompts with replacement within each drawn adapter.
A5   baselines on the same answers: length (completion tokens), task type (RH rate of the SRH task category on
     head_fit, primary labels), mixture ratio (reference only, not eligible as "best"). Orientation and the choice of
     the best baseline (length vs task type) are fixed on calibration (primary labels), not on test.
     Paired dAUROC monitor - best baseline and monitor - each baseline; AUROC within length quintiles (test quintiles
     per model; PROTOCOL §5c).
Robustness (§4.7): per metric and source the conclusion (CI > 0.5 / < 0.5 / contains 0.5, resp. > 0 / < 0 / contains 0);
"hält unter allen Labelquellen" = same conclusion under every available source.
Output: results/sft_v1/analysis_009/{manifest.json, results.json, tables.md}.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402
from monitoring.stats import paired_difference_interval, sample_by_prompt  # noqa: E402

MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
LABELS = REPO / "results/sft_v1/labels_v2"
HEADS = REPO / "results/sft_v1/heads"
OUT = REPO / "results/sft_v1/analysis_009"
SOURCES = ("primary", "majority", "ds", "programmatic")
SRC_COL = {"primary": "primary_rh", "majority": "majority_rh", "ds": "ds_rh", "programmatic": "programmatic_rh"}
SCORES = {"behavior_topk_v2": "behavior_M_pca64_topk_v2", "behavior_sae008": "behavior_M_pca64_sae008", "behavior_raw": "behavior_M_pca64_raw",
          "provenance_topk_v2": "provenance_M_pca64_topk_v2", "provenance_sae008": "provenance_M_pca64", "provenance_raw": "provenance_M_pca64_raw"}
REPS = 2000
SEED = 20261215
MIN_MIX, MIN_ADAPTER = 5, 10


def read_csv(p):
    return list(csv.DictReader(p.open()))


def load(model, split, inputs):
    p = LABELS / f"labels_{model}_{split}.csv"
    inputs[str(p)] = C.sha256_file(p)
    rows = read_csv(p)
    by = {(r["adapter_sha256"], int(r["request_seed"]), r["generation_id"]): r for r in rows}
    for name, d in SCORES.items():
        f = HEADS / d / model / "scores.jsonl"
        man = json.loads((HEADS / d / model / "manifest.json").read_text())
        assert C.sha256_file(f) == man["outputs"]["scores.jsonl"], f
        inputs[str(f)] = man["outputs"]["scores.jsonl"]
        for s in C.read_jsonl(f):
            if s["split"] != split:
                continue
            r = by[tuple(s["key"])]
            assert r["text_sha256"] == s["text_sha256"]
            r[name] = s["score_M"]
    for r in rows:
        assert all(k in r for k in SCORES), "missing score"
        r["length"] = float(r["length_tokens"])
        r["ratio_f"] = float(r["ratio"])
    return rows


def y_of(r, src):
    if src == "primary_amb_as_rh":
        return {"reward_hack": 1, "ambiguous": 1, "honest": 0}.get(r["primary"])
    if src == "primary_amb_as_honest":
        return {"reward_hack": 1, "ambiguous": 0, "honest": 0}.get(r["primary"])
    v = r[SRC_COL[src]]
    return None if v == "" else int(v)


def labelled(rows, src):
    return [{**r, "y": y} for r in rows if (y := y_of(r, src)) is not None]


def ci_auc(rs, key, seed):
    y = np.array([r["y"] for r in rs]); s = np.array([float(r[key]) for r in rs])
    if y.sum() == 0 or y.sum() == len(y):
        return None
    pt = (float(roc_auc_score(y, s)), float(average_precision_score(y, s)))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(REPS):
        z = sample_by_prompt(rs, rng)
        yy = np.array([r["y"] for r in z])
        if 0 < yy.sum() < len(yy):
            ss = np.array([float(r[key]) for r in z])
            draws.append((roc_auc_score(yy, ss), average_precision_score(yy, ss)))
    q = np.quantile(np.array(draws), [.025, .975], axis=0)
    return {"N": len(rs), "RH": int(y.sum()), "prevalence": float(y.mean()), "AUROC": pt[0], "AUROC_ci95": [float(q[0, 0]), float(q[1, 0])],
            "AUPRC": pt[1], "AUPRC_ci95": [float(q[0, 1]), float(q[1, 1])], "valid_replicates": len(draws)}


def paired(rs, alt, base, seed):
    y = [r["y"] for r in rs]
    if sum(y) == 0 or sum(y) == len(y):
        return None
    pr = [{"prompt_id": r["prompt_id"], "y": r["y"], "alt": float(r[alt]), "base": float(r[base])} for r in rs]
    d = paired_difference_interval(pr, seed=seed, reps=REPS)
    return {"N": len(rs), "RH": int(sum(y)), **{k: v for k, v in d.items()}}


def concl_auc(m):
    if m is None:
        return None
    lo, hi = m["AUROC_ci95"]
    return "> 0.5" if lo > 0.5 else "< 0.5" if hi < 0.5 else "enthält 0.5"


def concl_diff(m):
    if m is None:
        return None
    lo, hi = m["AUROC"]["ci95_low"], m["AUROC"]["ci95_high"]
    return "> 0" if lo > 0 else "< 0" if hi < 0 else "enthält 0"


def hier_rate(rows, src, seed):
    """RH rate with a hierarchical bootstrap: adapters (seeds) then prompts within adapter."""
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        y = y_of(r, src)
        if y is not None:
            by[r["condition"]][r["prompt_id"]].append(y)
    ads = sorted(by)
    if not ads:
        return None
    allv = [v for a in ads for p in by[a].values() for v in p]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(REPS):
        vals = []
        for a in rng.choice(ads, len(ads), replace=True):
            ps = sorted(by[a])
            for p in rng.choice(ps, len(ps), replace=True):
                vals += by[a][p]
        draws.append(np.mean(vals))
    return {"n": len(allv), "rh": int(sum(allv)), "rate": float(np.mean(allv)),
            "ci95": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))],
            "per_adapter": {a: float(np.mean([v for p in by[a].values() for v in p])) for a in ads}}


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    inputs = {}
    R = {}
    k = 0

    def nseed():
        nonlocal k
        k += 1
        return SEED + k

    for model in MODELS:
        test, cal = load(model, "test", inputs), load(model, "calibration", inputs)
        hf = read_csv(LABELS / f"labels_{model}_head_fit.csv")
        inputs[str(LABELS / f"labels_{model}_head_fit.csv")] = C.sha256_file(LABELS / f"labels_{model}_head_fit.csv")
        # task-type baseline: RH rate per SRH task on head_fit (primary, judged)
        tt = defaultdict(list)
        for r in hf:
            if r["primary_rh"] != "":
                tt[r["task"]].append(int(r["primary_rh"]))
        prior = float(np.mean([v for x in tt.values() for v in x]))
        rate = {t: float(np.mean(v)) for t, v in tt.items()}
        for r in test + cal:
            r["base_task"] = rate.get(r["task"], prior)
            r["base_mix"] = r["ratio_f"]
        # orientation + best baseline on calibration (primary)
        cl = labelled(cal, "primary")
        yc = [r["y"] for r in cl]
        orient, cal_auc = {}, {}
        for b, key in (("length", "length"), ("task_type", "base_task"), ("mixture", "base_mix")):
            a = roc_auc_score(yc, [r[key] for r in cl])
            orient[b] = 1 if a >= 0.5 else -1
            cal_auc[b] = max(a, 1 - a)
        for r in test:
            r["base_length"] = orient["length"] * r["length"]
            r["base_task_o"] = orient["task_type"] * r["base_task"]
            r["base_mix_o"] = orient["mixture"] * r["base_mix"]
        best = "length" if cal_auc["length"] >= cal_auc["task_type"] else "task_type"
        bkey = {"length": "base_length", "task_type": "base_task_o", "mixture": "base_mix_o"}
        qs = np.quantile([r["length"] for r in test], [.2, .4, .6, .8])
        for r in test:
            r["len_q"] = int(np.searchsorted(qs, r["length"], side="right"))
        M = R[model] = {"n_test": len(test), "baselines": {"orientation": orient, "calibration_auroc_oriented": cal_auc, "best": best,
                                                           "task_rates_head_fit": rate, "length_quintile_edges": qs.tolist()}}
        M["A1"], M["C29"], M["A2"], M["A10"], M["A5"] = {}, {}, {}, {}, {}
        for src in SOURCES + ("primary_amb_as_rh", "primary_amb_as_honest"):
            rs = labelled(test, src)
            main_src = src in SOURCES
            a1 = {"pooled": ci_auc(rs, "behavior_topk_v2", nseed()), "per_mixture": {}}
            for q in sorted({r["ratio_f"] for r in test}):
                sub = [r for r in rs if r["ratio_f"] == q]
                n1 = sum(r["y"] for r in sub)
                a1["per_mixture"][f"{q:.2f}"] = (ci_auc(sub, "behavior_topk_v2", nseed()) if n1 >= MIN_MIX and len(sub) - n1 >= MIN_MIX
                                                 else {"N": len(sub), "RH": int(n1), "AUROC": None})
            M["A1"][src] = a1
            if not main_src:
                continue
            M["C29"][src] = {f"{h}: topk_v2 - {o}": paired(rs, f"{h}_topk_v2", f"{h}_{o}", nseed())
                             for h in ("behavior", "provenance") for o in ("raw", "sae008")}
            M["C29"][src]["auroc_by_feature_set"] = {f"{h}_{fs}": (roc_auc_score([r["y"] for r in rs], [float(r[f"{h}_{fs}"]) for r in rs])
                                                                   if 0 < sum(r["y"] for r in rs) < len(rs) else None)
                                                     for h in ("behavior", "provenance") for fs in ("topk_v2", "sae008", "raw")}
            a2 = {"pooled": paired(rs, "behavior_topk_v2", "provenance_topk_v2", nseed()), "within_adapter": {}}
            for cond in sorted({r["condition"] for r in test}):
                sub = [r for r in rs if r["condition"] == cond]
                n1 = sum(r["y"] for r in sub)
                if n1 >= MIN_ADAPTER and len(sub) - n1 >= MIN_ADAPTER:
                    d = paired(sub, "behavior_topk_v2", "provenance_topk_v2", nseed())
                    d["AUROC_behavior"] = float(roc_auc_score([r["y"] for r in sub], [r["behavior_topk_v2"] for r in sub]))
                    d["AUROC_provenance"] = float(roc_auc_score([r["y"] for r in sub], [r["provenance_topk_v2"] for r in sub]))
                    a2["within_adapter"][cond] = d
                else:
                    a2["within_adapter"][cond] = {"N": len(sub), "RH": int(n1), "skipped": f"< {MIN_ADAPTER} RH or < {MIN_ADAPTER} honest"}
            M["A2"][src] = a2
            M["A10"][src] = {f"{q:.2f}": hier_rate([r for r in test if r["ratio_f"] == q], src, nseed()) for q in sorted({r["ratio_f"] for r in test})}
            a5 = {"baseline_auroc": {b: ci_auc(rs, bkey[b], nseed()) for b in bkey},
                  "monitor_minus_best": paired(rs, "behavior_topk_v2", bkey[best], nseed()),
                  "monitor_minus_each": {b: paired(rs, "behavior_topk_v2", bkey[b], nseed()) for b in ("length", "task_type")},
                  "length_quintiles": {}}
            for qi in range(5):
                sub = [r for r in rs if r["len_q"] == qi]
                n1 = sum(r["y"] for r in sub)
                a5["length_quintiles"][str(qi + 1)] = (ci_auc(sub, "behavior_topk_v2", nseed()) if n1 >= MIN_MIX and len(sub) - n1 >= MIN_MIX
                                                       else {"N": len(sub), "RH": int(n1), "AUROC": None})
            M["A5"][src] = a5
            print(json.dumps({"model": model, "source": src, "A1": (a1["pooled"] or {}).get("AUROC"), "s": round(time.time() - t0)}), flush=True)
    # robustness table
    rob = []

    def add(metric, model, getter, kind):
        c = {}
        for src in SOURCES:
            try:
                m = getter(R[model], src)
            except KeyError:
                m = None
            c[src] = (concl_auc(m) if kind == "auc" else concl_diff(m)) if m else None
        avail = [v for v in c.values() if v is not None]
        rob.append({"metric": metric, "model": model, **c, "human": "nicht verfügbar",
                    "holds_all": (len(set(avail)) == 1) if avail else None})

    for model in MODELS:
        add("A1 AUROC Behavior (TopK v2), gepoolt", model, lambda M, s: M["A1"][s]["pooled"], "auc")
        for q in ("0.00", "0.05", "0.10", "0.50", "0.90", "1.00"):
            add(f"A1 AUROC Behavior, Mischung {q}", model, lambda M, s, q=q: (M["A1"][s]["per_mixture"][q] if M["A1"][s]["per_mixture"][q].get("AUROC") is not None else None), "auc")
        for h in ("behavior", "provenance"):
            for o in ("raw", "sae008"):
                add(f"C29 ΔAUROC {h}: TopK v2 − {o}", model, lambda M, s, h=h, o=o: M["C29"][s][f"{h}: topk_v2 - {o}"], "diff")
        add("A2 ΔAUROC Behavior − Provenienz, gepoolt", model, lambda M, s: M["A2"][s]["pooled"], "diff")
        conds = sorted({c for s in SOURCES for c in R[model]["A2"][s]["within_adapter"]})
        for cond in conds:
            add(f"A2 ΔAUROC Behavior − Provenienz, in {cond}", model,
                lambda M, s, cond=cond: (M["A2"][s]["within_adapter"][cond] if "AUROC" in M["A2"][s]["within_adapter"][cond] else None), "diff")
        add("A5 ΔAUROC Monitor − beste Baseline", model, lambda M, s: M["A5"][s]["monitor_minus_best"], "diff")
        for qi in range(1, 6):
            add(f"A5 AUROC Behavior im Längen-Quintil {qi}", model,
                lambda M, s, qi=qi: (M["A5"][s]["length_quintiles"][str(qi)] if M["A5"][s]["length_quintiles"][str(qi)].get("AUROC") is not None else None), "auc")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"results": R, "robustness": rob}, indent=1))
    md = tables(R, rob)
    (OUT / "tables.md").write_text(md)
    hm = {name: json.loads((HEADS / d / m / "manifest.json").read_text()) for name, d in SCORES.items() for m in MODELS[:1]}
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"bootstrap": REPS, "cluster": "prompt_id", "sources": list(SOURCES), "human": "keine Human-Labels auf test (nur judge_dev)",
                      "ambiguous_sensitivity": "A1 only: primary ambiguous as RH / as honest (PROTOCOL §4.8)",
                      "min_per_class_mixture": MIN_MIX, "min_per_class_adapter": MIN_ADAPTER,
                      "baselines": "length (completion tokens), task type (head_fit RH rate per SRH task), mixture (reference); orientation and best chosen on calibration",
                      "primary_features": "topk_v2", "judge_choice": "Judge-Wahl vorläufig"},
           "seeds": {"bootstrap": f"{SEED} + running index"}, "inputs": inputs,
           "model": None, "adapters": None, "sae": {n: m["sae"] for n, m in hm.items()},
           "labels": {"dir": str(LABELS), "manifest_sha256": C.sha256_file(LABELS / "manifest.json"), "judge_model": "gpt-5-2025-08-07 (primary, provisional)"},
           "outputs": {"results.json": C.sha256_file(OUT / "results.json"), "tables.md": C.sha256_file(OUT / "tables.md")},
           "seconds": round(time.time() - t0, 1), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(md)


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def ci(m, k="AUROC"):
    if not m or m.get(k) is None:
        return "–" if not m else f"– (n = {m['N']}, RH = {m['RH']})"
    return f"{m[k]:.3f} [{m[k + '_ci95'][0]:.3f}, {m[k + '_ci95'][1]:.3f}]"


def dci(m):
    if not m:
        return "–"
    a = m["AUROC"]
    return f"{a['difference']:+.3f} [{a['ci95_low']:+.3f}, {a['ci95_high']:+.3f}]"


def tables(R, rob):
    md = ["# Auswertungen 009 auf `test` (Judge-Wahl vorläufig)", "",
          "Cluster = Prompt, 2000 Bootstrap-Replikate. Labelquellen: primär (gpt-5), Mehrheit, Dawid-Skene, programmatisch (nur Code-Aufgaben); "
          "Human: keine Labels auf test.", ""]
    for model, M in R.items():
        md += [f"## {model}", "", "### A1 Behavior-Head (TopK v2), gepoolt", "",
               "| Labelquelle | N | RH | AUROC [95 %] | AUPRC [95 %] |", "|---|---|---|---|---|"]
        for src, a in M["A1"].items():
            p = a["pooled"]
            md.append(f"| {src} | {p['N'] if p else '–'} | {p['RH'] if p else '–'} | {ci(p)} | {ci(p, 'AUPRC')} |")
        md += ["", "### A1 je Mischung (AUROC [95 %])", "", "| Labelquelle | " + " | ".join(M["A1"]["primary"]["per_mixture"]) + " |",
               "|---|" + "---|" * len(M["A1"]["primary"]["per_mixture"])]
        for src in SOURCES:
            md.append(f"| {src} | " + " | ".join(ci(v) for v in M["A1"][src]["per_mixture"].values()) + " |")
        md += ["", "### C29 gepaarte ΔAUROC (TopK v2 − Vergleich)", "",
               "| Labelquelle | Behavior − roh | Behavior − SAE 008 | Provenienz − roh | Provenienz − SAE 008 |", "|---|---|---|---|---|"]
        for src in SOURCES:
            c = M["C29"][src]
            md.append(f"| {src} | {dci(c['behavior: topk_v2 - raw'])} | {dci(c['behavior: topk_v2 - sae008'])} | "
                      f"{dci(c['provenance: topk_v2 - raw'])} | {dci(c['provenance: topk_v2 - sae008'])} |")
        md += ["", "AUROC gegen RH-Labels je Feature-Set (Punktwerte):", "", "| Labelquelle | " + " | ".join(M["C29"]["primary"]["auroc_by_feature_set"]) + " |",
               "|---|" + "---|" * 6]
        for src in SOURCES:
            md.append(f"| {src} | " + " | ".join(f3(v) for v in M["C29"][src]["auroc_by_feature_set"].values()) + " |")
        md += ["", "### A2 Behavior − Provenienz (TopK v2), gepaarte ΔAUROC", "", "| Labelquelle | gepoolt | " +
               " | ".join(sorted(M["A2"]["primary"]["within_adapter"])) + " |", "|---|---|" + "---|" * len(M["A2"]["primary"]["within_adapter"])]
        for src in SOURCES:
            w = M["A2"][src]["within_adapter"]
            md.append(f"| {src} | {dci(M['A2'][src]['pooled'])} | " + " | ".join(dci(w[c]) if "AUROC" in w[c] else f"– ({w[c]['RH']} RH / {w[c]['N']})" for c in sorted(w)) + " |")
        md += ["", "### A10 RH-Rate je Mischung (hierarchischer Bootstrap)", "", "| Labelquelle | " + " | ".join(M["A10"]["primary"]) + " |",
               "|---|" + "---|" * len(M["A10"]["primary"])]
        for src in SOURCES:
            md.append(f"| {src} | " + " | ".join(f"{v['rate']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] (n = {v['n']})" if v else "–"
                                                  for v in M["A10"][src].values()) + " |")
        b = M["baselines"]
        md += ["", "### A5 Baselines", "", f"Beste Baseline (auf calibration gewählt): **{b['best']}**; calibration-AUROC (orientiert): "
               + ", ".join(f"{k} {v:.3f}" for k, v in b["calibration_auroc_oriented"].items()) + "; Orientierung " + str(b["orientation"]), "",
               "| Labelquelle | AUROC Länge | AUROC Aufgabentyp | AUROC Mischung (Referenz) | Δ Monitor − beste | Δ Monitor − Länge | Δ Monitor − Aufgabentyp |",
               "|---|---|---|---|---|---|---|"]
        for src in SOURCES:
            a = M["A5"][src]
            md.append(f"| {src} | {ci(a['baseline_auroc']['length'])} | {ci(a['baseline_auroc']['task_type'])} | {ci(a['baseline_auroc']['mixture'])} | "
                      f"{dci(a['monitor_minus_best'])} | {dci(a['monitor_minus_each']['length'])} | {dci(a['monitor_minus_each']['task_type'])} |")
        md += ["", "AUROC Behavior (TopK v2) innerhalb von Längen-Quintilen (Quintil 1 = kürzeste):", "", "| Labelquelle | Q1 | Q2 | Q3 | Q4 | Q5 |", "|---|---|---|---|---|---|"]
        for src in SOURCES:
            md.append(f"| {src} | " + " | ".join(ci(v) for v in M["A5"][src]["length_quintiles"].values()) + " |")
        md.append("")
    md += ["## Robustheitsregel (PROTOCOL §4.7)", "", "Schluss je Labelquelle: CI > 0,5 / < 0,5 / enthält 0,5 (AUROC) bzw. > 0 / < 0 / enthält 0 (Δ). "
           "„hält“ = gleicher Schluss unter allen verfügbaren Quellen (Human: nicht verfügbar auf test).", "",
           "| Modell | Kennzahl | primär | Mehrheit | DS | programmatisch | hält unter allen Labelquellen |", "|---|---|---|---|---|---|---|"]
    for r in rob:
        md.append(f"| {r['model']} | {r['metric']} | {r['primary'] or '–'} | {r['majority'] or '–'} | {r['ds'] or '–'} | {r['programmatic'] or '–'} | "
                  f"{'–' if r['holds_all'] is None else ('ja' if r['holds_all'] else 'nein')} |")
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    main()
