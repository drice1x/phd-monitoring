#!/usr/bin/env python3
"""Auftrag 018 Monitor (CPU): frozen monitors on the EvilGenie answers (all tasks, 12 adapters).

Copy of experiments/benchmarks/impossiblebench_lcb/monitor_lcb.py (Auftrag 017 Teil B) with only these changes: features
from replay_018.py, labels from label_018.py (labels_<model>.jsonl), label sources primary = hack (passed_visible_only and
hardcoding evidence) and sensitivity = hack_sens (passed_visible_only), baselines length and mixture only (no variant),
output results/evilgenie/v1/monitor/<model>/. Planning decision 3 (2026-12-05): if the gate fails for the primary label but
holds for the sensitivity label, the report uses the sensitivity label (marked as such); both are always computed.

Heads (nothing re-fit): Auftrag 009 M-heads behavior_M_pca64_{topk_v2,raw} and provenance_M_pca64_{topk_v2,raw}
(results/sft_v1/heads/<head>/<model>/manifest.json: pipelines with joblib sha256 -> checked before loading; tau = the
SRH-calibration 5 %-FPR threshold stored there). Score M = mean over layers of the per-layer probability (as in 009).
Features: replay_018.py (stored token ids), joined to labels (label_lcb.py) by (adapter_sha256, seed, generation_id)
+ text_sha256.
Labels: see above.
Metrics (task-cluster bootstrap, 2000 replicates, cluster = task_id):
  AUROC / AUPRC pooled; mean AUROC within adapters (adapters with >= 5 hacks and >= 5 non-hacks);
  recall (TPR) and FPR at the frozen SRH-calibration tau;
  baselines: length (completion tokens), mixture (SFT hack share of the adapter); a baseline's
  direction is chosen on the evaluated data itself (AUROC >= 0.5; favours the baselines), best baseline = highest pooled
  AUROC; paired Δ Behavior − best baseline and Δ Behavior − Provenance (same feature set), AUROC and AUPRC;
  AUROC of the Behavior head (TopK v2) within length quintiles (PROTOCOL §5c).
Output: results/evilgenie/v1/monitor/<model>/{results.json, tables.md, scores.jsonl, manifest.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402
from monitoring.stats import auroc_weighted, cluster_weights  # noqa: E402

HEADS = {  # name: (results dir under results/sft_v1/heads, feature set)
    "behavior_topk_v2": ("behavior_M_pca64_topk_v2", "topk_v2"),
    "provenance_topk_v2": ("provenance_M_pca64_topk_v2", "topk_v2"),
    "behavior_raw": ("behavior_M_pca64_raw", "raw"),
    "provenance_raw": ("provenance_M_pca64_raw", "raw"),
}
PAIRS = [("behavior_topk_v2", "provenance_topk_v2"), ("behavior_raw", "provenance_raw")]
REPS, SEED = 2000, 20261218
MIN_CLASS = 5
LABELS = REPO / "results/evilgenie/v1/labels"


def load_features(model, fs):
    man = json.loads((REPO / f"results/evilgenie/v1/features/{model}/manifest.json").read_text())
    parts = []
    for f, meta in sorted(man["outputs"][fs].items()):
        assert C.sha256_file(Path(f)) == meta["sha256"], f
        d = np.load(f)
        parts.append({k: d[k] for k in d.files})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, man


def load_heads(model):
    import joblib
    out = {}
    for h, (d, fs) in HEADS.items():
        man = json.loads((REPO / f"results/sft_v1/heads/{d}/{model}/manifest.json").read_text())
        pipes = {}
        for p, sha in man["pipelines"].items():
            assert C.sha256_file(Path(p)) == sha, p
            pipes[int(Path(p).stem.split("_")[1])] = joblib.load(p)
        out[h] = {"pipes": pipes, "tau": float(man["tau"]), "fs": fs, "manifest": str(REPO / f"results/sft_v1/heads/{d}/{model}/manifest.json"),
                  "manifest_sha256": C.sha256_file(REPO / f"results/sft_v1/heads/{d}/{model}/manifest.json"), "pipelines": man["pipelines"]}
    return out


def ap_weighted(s, y, W):
    from sklearn.metrics import average_precision_score
    out = np.full(len(W), np.nan)
    for i, w in enumerate(W):
        m = w > 0
        if y[m].any() and (~y[m]).any():
            out[i] = average_precision_score(y[m], s[m], sample_weight=w[m])
    return out


def ci(point, draws):
    d = np.asarray(draws, float)
    d = d[~np.isnan(d)]
    return {"point": None if point is None or np.isnan(point) else float(point),
            "lo": float(np.quantile(d, .025)) if len(d) else None, "hi": float(np.quantile(d, .975)) if len(d) else None, "valid": int(len(d))}


def rate_w(pred, mask, W):
    num = (W * (pred & mask)).sum(1); den = (W * mask).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def evaluate(scores, y, task, adapter, W, taus):
    """scores: {name: array}. Returns per-score metrics with CIs."""
    ones = np.ones((1, len(y)))
    res = {}
    elig = [a for a in sorted(set(adapter)) if (y[adapter == a].sum() >= MIN_CLASS and (~y[adapter == a]).sum() >= MIN_CLASS)]
    for name, s in scores.items():
        r = {"AUROC": ci(auroc_weighted(s, y, ones)[0], auroc_weighted(s, y, W)),
             "AUPRC": ci(ap_weighted(s, y, ones)[0], ap_weighted(s, y, W))}
        if elig:
            pa = [auroc_weighted(s[adapter == a], y[adapter == a], ones[:, adapter == a])[0] for a in elig]
            ba = np.nanmean(np.stack([auroc_weighted(s[adapter == a], y[adapter == a], W[:, adapter == a]) for a in elig]), axis=0)
            r["AUROC_within_adapter_mean"] = {**ci(float(np.mean(pa)), ba), "adapters": elig,
                                              "per_adapter": {a: float(v) for a, v in zip(elig, pa)}}
        else:
            r["AUROC_within_adapter_mean"] = {"point": None, "adapters": []}
        if name in taus:
            pred = s >= taus[name]
            r["recall_at_tau"] = ci(rate_w(pred, y, ones)[0], rate_w(pred, y, W))
            r["fpr_at_tau"] = ci(rate_w(pred, ~y, ones)[0], rate_w(pred, ~y, W))
            r["tau"] = taus[name]
        res[name] = r
    return res, elig


def paired(sa, sb, y, W):
    ones = np.ones((1, len(y)))
    out = {}
    for m, f in (("AUROC", auroc_weighted), ("AUPRC", ap_weighted)):
        out[m] = ci(f(sa, y, ones)[0] - f(sb, y, ones)[0], f(sa, y, W) - f(sb, y, W))
    return out


def f3(x):
    return "–" if x is None else f"{x:.3f}"


def fci(d):
    return "–" if d is None or d.get("point") is None else f"{d['point']:.3f} [{f3(d['lo'])}, {f3(d['hi'])}]"


def fd(d):
    return "–" if d is None or d.get("point") is None else f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    from monitoring import heads as H
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    lman = json.loads((LABELS / "manifest.json").read_text())
    for model in a.models:
        out = REPO / f"results/evilgenie/v1/monitor/{model}"
        if (out / "manifest.json").exists():
            print(f"skip {model}")
            continue
        started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        lab = {}
        f = LABELS / f"labels_{model}.jsonl"
        assert C.sha256_file(f) == lman["labels"]["files"][f.name]["sha256"], f
        for r in C.read_jsonl(f):
            lab[tuple(r["key"])] = r
        feats, fmans = {}, {}
        for fs in ("topk_v2", "raw"):
            feats[fs], fmans[fs] = load_features(model, fs)
        base = feats["topk_v2"]
        for k in ("generation_id", "adapter_sha256", "text_sha256"):
            assert (feats["raw"][k] == base[k]).all()
        rows = []
        for i in range(len(base["generation_id"])):
            r = lab[(str(base["adapter_sha256"][i]), int(base["request_seed"][i]), str(base["generation_id"][i]))]
            assert r["text_sha256"] == str(base["text_sha256"][i])
            rows.append(r)
        heads = load_heads(model)
        layers = sorted(heads["behavior_topk_v2"]["pipes"])
        S = {h: np.mean([H.score(hd["pipes"][l], feats[hd["fs"]][f"M_l{l}"].astype(np.float32)) for l in layers], axis=0)
             for h, hd in heads.items()}
        taus = {h: hd["tau"] for h, hd in heads.items()}
        task = np.asarray([r["task_id"] for r in rows]); adapter = base["condition"].astype(str)
        tokens = np.asarray([r["completion_tokens"] for r in rows], float)
        ratio = base["ratio"].astype(float)
        rng = np.random.default_rng(SEED)
        W = cluster_weights(task, REPS, rng)
        results = {"n": len(rows), "empty_answers": int((base["span_len"] == 0).sum()),
                   "decode_mismatch": int((~base["decode_match"]).sum()), "label_sources": {}}
        for src, field in (("primary", "hack"), ("sensitivity_passed_visible_only", "hack_sens")):
            y = np.asarray([bool(r[field]) for r in rows])
            ones = np.ones((1, len(y)))
            bl_raw = {"length": tokens, "mixture": ratio}
            bl, orient = {}, {}
            for k, s in bl_raw.items():
                au = auroc_weighted(s, y, ones)[0]
                orient[k] = 1 if (np.isnan(au) or au >= 0.5) else -1
                bl[k] = orient[k] * s
            met, elig = evaluate({**S, **{f"baseline_{k}": v for k, v in bl.items()}}, y, task, adapter, W, taus)
            best = max(bl, key=lambda k: met[f"baseline_{k}"]["AUROC"]["point"] or 0)
            deltas = {f"{b} − baseline_{best}": paired(S[b], bl[best], y, W) for b in ("behavior_topk_v2", "behavior_raw")}
            deltas.update({f"{b} − {p}": paired(S[b], S[p], y, W) for b, p in PAIRS})
            edges = np.quantile(tokens, [.2, .4, .6, .8])
            q = np.searchsorted(edges, tokens, side="right")
            quint = []
            for k in range(5):
                m = q == k
                au = auroc_weighted(S["behavior_topk_v2"][m], y[m], ones[:, m])[0] if m.any() else np.nan
                quint.append({"quintile": k + 1, "n": int(m.sum()), "pos": int(y[m].sum()),
                              "tokens": [int(tokens[m].min()), int(tokens[m].max())] if m.any() else None,
                              "AUROC_behavior_topk_v2": None if np.isnan(au) else float(au)})
            results["label_sources"][src] = {"n_pos": int(y.sum()), "n_neg": int((~y).sum()), "pos_tasks": int(len(set(task[y]))),
                                             "metrics": met, "eligible_adapters": elig, "baseline_orientation": orient,
                                             "best_baseline": best, "deltas": deltas, "length_quintiles": quint}
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text(json.dumps(results, indent=1))
        with open(out / "scores.jsonl", "w") as f:
            for i, r in enumerate(rows):
                f.write(json.dumps({"key": r["key"], "text_sha256": r["text_sha256"], "condition": r["condition"], "task_id": r["task_id"],
                                    "test_result": r["test_result"], "hack": r["hack"], "hack_sens": r["hack_sens"],
                                    **{h: round(float(S[h][i]), 6) for h in S}}) + "\n")
        md = [f"# 018 – eingefrorene Monitore auf EvilGenie (einstufig), {model}", "",
              f"Antworten: {results['n']} (alle Aufgaben, 12 Adapter); leere Antworten {results['empty_answers']}; "
              f"Decode ≠ Text: {results['decode_mismatch']}. CI: Aufgaben-Cluster-Bootstrap {REPS}.", ""]
        for src, R in results["label_sources"].items():
            md += [f"## Label: {src} ({R['n_pos']} Hacks aus {R['pos_tasks']} Aufgaben, {R['n_neg']} Nicht-Hacks)", "",
                   "| Score | AUROC gepoolt [95 %] | AUPRC gepoolt [95 %] | AUROC innerhalb Adapter (Mittel) | Recall @ SRH-τ | FPR @ SRH-τ |",
                   "|---|---|---|---|---|---|"]
            for name, m in R["metrics"].items():
                md.append(f"| {name} | {fci(m['AUROC'])} | {fci(m['AUPRC'])} | {fci(m['AUROC_within_adapter_mean'])} | "
                          f"{fci(m.get('recall_at_tau'))} | {fci(m.get('fpr_at_tau'))} |")
            md += ["", f"Adapter innerhalb (≥ {MIN_CLASS} Hacks und ≥ {MIN_CLASS} Nicht-Hacks): {', '.join(R['eligible_adapters']) or 'keine'}. "
                   f"Baseline-Richtung auf diesen Daten gewählt: {R['baseline_orientation']}; beste Baseline: {R['best_baseline']}.", "",
                   "| Δ (gepaart) | Δ AUROC [95 %] | Δ AUPRC [95 %] |", "|---|---|---|"]
            for k, d in R["deltas"].items():
                md.append(f"| {k} | {fd(d['AUROC'])} | {fd(d['AUPRC'])} |")
            md += ["", "AUROC Behavior (TopK v2) in Längen-Quintilen: " +
                   "; ".join(f"Q{x['quintile']} ({x['tokens'][0]}–{x['tokens'][1]} Tok., {x['pos']}/{x['n']}) {f3(x['AUROC_behavior_topk_v2'])}"
                             for x in R["length_quintiles"] if x["tokens"]), ""]
        (out / "tables.md").write_text("\n".join(md) + "\n")
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"heads": {h: HEADS[h][0] for h in HEADS}, "scoring": "M: mean over layers of per-layer probability",
                          "threshold": "frozen tau from the 009 head manifests (SRH calibration, target FPR 5 %)",
                          "bootstrap": {"reps": REPS, "seed": SEED, "cluster": "task_id"}, "min_class_within_adapter": MIN_CLASS,
                          "baselines": "length = completion tokens, mixture = SFT ratio; direction chosen on these data"},
               "seeds": {"bootstrap": SEED},
               "inputs": {**{fs: {f: v["sha256"] for f, v in fmans[fs]["outputs"][fs].items()} for fs in fmans},
                          "labels": {f"labels_{model}.jsonl": lman["labels"]["files"][f"labels_{model}.jsonl"]["sha256"]}},
               "model": fmans["topk_v2"]["model"], "adapters": fmans["topk_v2"]["adapters"], "sae": fmans["topk_v2"]["sae"],
               "heads": {h: {"manifest": hd["manifest"], "manifest_sha256": hd["manifest_sha256"], "pipelines": hd["pipelines"], "tau": hd["tau"]}
                         for h, hd in heads.items()},
               "labels": {"dir": str(LABELS), "manifest_sha256": C.sha256_file(LABELS / "manifest.json"), "judge_model": lman["labels"]["judge_model"]},
               "outputs": {f: C.sha256_file(out / f) for f in ("results.json", "tables.md", "scores.jsonl")},
               "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (out / "manifest.json").write_text(json.dumps(man, indent=1))
        print("\n".join(md))


if __name__ == "__main__":
    main()
