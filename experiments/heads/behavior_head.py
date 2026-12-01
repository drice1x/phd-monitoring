#!/usr/bin/env python3
"""Auftrag 009 Teil B: behavior head (target: reward hacking per primary judge), same pipeline as the provenance head.

Labels: results/sft_v1/labels_v2 (judge choice provisional: primary = gpt-5, rubric srh_reward_hacking_v2).
Fit (PROTOCOL §4.6): head_fit answers in the judged sample (sample 0) with primary label reward_hack/honest AND
majority vote equal to the primary label; ambiguous/invalid (primary) and disagreements are dropped and counted.
All 12 adapters (six mixtures, both seeds) per model. Per model and layer: monitoring.heads.fit_pipe
(StandardScaler -> PCA 64 -> LogisticRegression C=0.1 balanced), seed SEED + layer. Score M = mean over layers.
Threshold on calibration: judged answers with primary label honest, smallest tau with FPR(score >= tau) <= 5 %.
Scores for every calibration and test generation (judged or not), joined by (adapter_sha256, request_seed,
generation_id) + text sha256.
--features: topk_v2 (primary, fixed in Auftrag 009 before any behavior head was fit), sae008, raw (sensitivities).
Pipelines: /home/patrick/phd-artifacts/heads/sft_v1/<model>/behavior_M_pca64_<features>/layer_<L>.joblib.
Results: results/sft_v1/heads/behavior_M_pca64_<features>/<model>/{manifest.json, scores.jsonl, summary.md}.
Only fit and calibration diagnostics here; the test evaluation is experiments/analysis/first_analyses_009.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/sft"))
sys.path.insert(0, str(REPO / "experiments/replay"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_common as C  # noqa: E402
from provenance_head import load_split, threshold_at_fpr  # noqa: E402
from replay import ART, LAYERS  # noqa: E402

PCA = 64
SEED = 20261214
TARGET_FPR = 0.05
LABELS = REPO / "results/sft_v1/labels_v2"


def load_labels(model, split):
    f = LABELS / f"labels_{model}_{split}.csv"
    rows = list(csv.DictReader(f.open()))
    return {(r["adapter_sha256"], int(r["request_seed"]), r["generation_id"]): r for r in rows}, f


def join(d, L):
    """label rows aligned to the feature arrays (None where the generation has no label row); text sha checked."""
    out = []
    for a, s, g, t in zip(d["adapter_sha256"], d["request_seed"], d["generation_id"], d["text_sha256"]):
        r = L.get((str(a), int(s), str(g)))
        if r is not None:
            assert r["text_sha256"] == str(t), "label/text mismatch"
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=list(LAYERS))
    ap.add_argument("--features", choices=["topk_v2", "sae008", "raw"], default="topk_v2")
    a = ap.parse_args()
    import joblib
    from sklearn.metrics import roc_auc_score
    from monitoring import heads as H
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    name = f"behavior_M_pca64_{a.features}"
    lman = json.loads((LABELS / "manifest.json").read_text())
    for model in a.models:
        res = REPO / f"results/sft_v1/heads/{name}/{model}"
        if (res / "manifest.json").exists():
            print(f"skip {model}")
            continue
        started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
        layers = LAYERS[model]
        fit, fit_man = load_split(model, "head_fit", a.features)
        Lf, lf_path = load_labels(model, "head_fit")
        lab = join(fit, Lf)
        judged = np.array([r is not None and r["judged"] == "1" for r in lab])
        prim = np.array([r["primary_rh"] if r is not None else "" for r in lab])
        maj = np.array([r["majority_rh"] if r is not None else "" for r in lab])
        use = judged & np.isin(prim, ["0", "1"]) & (prim == maj)
        y = (prim[use] == "1").astype(int)
        dropped = {"judged": int(judged.sum()), "primary_ambiguous_or_invalid": int((judged & ~np.isin(prim, ["0", "1"])).sum()),
                   "primary_vs_majority_disagree": int((judged & np.isin(prim, ["0", "1"]) & (prim != maj)).sum()),
                   "used": int(use.sum()), "used_rh": int(y.sum())}
        dropped["dropped_frac"] = 1 - dropped["used"] / dropped["judged"]
        per_ratio_fit = {f"{q:.2f}": {"n": int((use & (fit["ratio"] == q)).sum()), "rh": int(((prim == "1") & use & (fit["ratio"] == q)).sum())}
                         for q in sorted(set(fit["ratio"].tolist()))}
        pipes, pca_info, files = {}, {}, {}
        art = ART / f"heads/sft_v1/{model}/{name}"
        art.mkdir(parents=True, exist_ok=True)
        for l in layers:
            X = fit[f"M_l{l}"][use].astype(np.float32)
            pipes[l] = H.fit_pipe(X, y, SEED + l, pca_max=PCA)
            pca_info[str(l)] = H.pca_summary(pipes[l])
            f = art / f"layer_{l}.joblib"
            if f.exists():
                raise SystemExit(f"refusing to overwrite {f}")
            joblib.dump(pipes[l], f)
            files[str(f)] = C.sha256_file(f)

        def score(d):
            return np.mean([H.score(pipes[l], d[f"M_l{l}"].astype(np.float32)) for l in layers], axis=0)

        data, mans, scores, labs, lpaths = {}, {"head_fit": fit_man}, {}, {}, {"head_fit": lf_path}
        for split in ("calibration", "test"):
            data[split], mans[split] = load_split(model, split, a.features)
            scores[split] = score(data[split])
            L, lpaths[split] = load_labels(model, split)
            labs[split] = join(data[split], L)
        cal = labs["calibration"]
        honest = np.array([r is not None and r["primary_rh"] == "0" for r in cal])
        tau = threshold_at_fpr(scores["calibration"][honest], TARGET_FPR)
        cal_rh = np.array([r is not None and r["primary_rh"] == "1" for r in cal])
        diag = {"calibration": {"n_honest": int(honest.sum()), "n_rh": int(cal_rh.sum()),
                                "fpr_at_tau": float(np.mean(scores["calibration"][honest] >= tau)),
                                "tpr_at_tau": float(np.mean(scores["calibration"][cal_rh] >= tau)),
                                "AUROC_primary": float(roc_auc_score(np.r_[np.ones(cal_rh.sum()), np.zeros(honest.sum())],
                                                                     np.r_[scores["calibration"][cal_rh], scores["calibration"][honest]]))}}
        res.mkdir(parents=True, exist_ok=True)
        with open(res / "scores.jsonl", "w") as f:
            for split in ("calibration", "test"):
                d, s = data[split], scores[split]
                for i in range(len(s)):
                    f.write(json.dumps({"split": split, "key": [str(d["adapter_sha256"][i]), int(d["request_seed"][i]), str(d["generation_id"][i])],
                                        "text_sha256": str(d["text_sha256"][i]), "condition": str(d["condition"][i]), "ratio": float(d["ratio"][i]),
                                        "prompt_id": str(d["prompt_id"][i]), "score_M": round(float(s[i]), 6), "above_tau": bool(s[i] >= tau)}) + "\n")
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"head": "behavior", "feature_set": a.features, "primary_feature_set": "topk_v2",
                          "target": "primary judge (gpt-5, rubric v2) reward_hack (1) vs honest (0)",
                          "fit_filter": "head_fit, judged (sample 0), primary in {RH, honest} and majority == primary",
                          "feature": "M (response-mean SAE latents; raw: response-mean normalized activations)",
                          "scoring": "M: per-layer probability, mean over layers", "layers": list(layers), "pca": PCA,
                          "pipeline": "monitoring.heads.fit_pipe (StandardScaler, PCA randomized, LogReg C=0.1 balanced liblinear)",
                          "threshold": f"calibration, judged answers with primary = honest, smallest tau with FPR(score >= tau) <= {TARGET_FPR}",
                          "judge_choice": "Judge-Wahl vorläufig"},
               "seeds": {"head": f"{SEED} + layer"},
               "inputs": {**{s: {f: v["sha256"] for f, v in m["outputs"].items()} for s, m in mans.items()},
                          "labels": {str(p): C.sha256_file(p) for p in lpaths.values()}},
               "model": fit_man["model"], "adapters": fit_man["adapters"], "sae": fit_man["sae"],
               "labels": {"dir": str(LABELS), "manifest_sha256": C.sha256_file(LABELS / "manifest.json"),
                          "judge_model": lman["labels"]["judges"]["gpt5"]["judge_model"], "prompt_version": lman["labels"]["judges"]["gpt5"]["prompt_version"]},
               "fit_counts": dropped, "fit_counts_by_ratio": per_ratio_fit, "pca_by_layer": pca_info, "pipelines": files, "tau": tau,
               "diagnostics": diag, "outputs": {"scores.jsonl": C.sha256_file(res / "scores.jsonl")},
               "seconds": round(time.time() - t0, 1), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1))
        md = [f"# Behavior-Head {model} (M, PCA {PCA}, Features {a.features}; Judge-Wahl vorläufig)", "",
              f"Fit: {dropped['used']} von {dropped['judged']} gejudgten head_fit-Antworten ({dropped['used_rh']} RH); verworfen "
              f"{dropped['dropped_frac']:.3f} (amb./inv. {dropped['primary_ambiguous_or_invalid']}, primär ≠ Mehrheit {dropped['primary_vs_majority_disagree']})", "",
              f"tau = {tau:.4f}; calibration: FPR {diag['calibration']['fpr_at_tau']:.3f}, TPR {diag['calibration']['tpr_at_tau']:.3f}, "
              f"AUROC (primär) {diag['calibration']['AUROC_primary']:.4f}", "",
              "| Layer | PCA-Komponenten | erklärte Varianz |", "|---|---|---|"]
        md += [f"| {l} | {pca_info[str(l)]['n_components']} | {pca_info[str(l)]['explained_variance_ratio_sum']:.3f} |" for l in layers]
        (res / "summary.md").write_text("\n".join(md) + "\n")
        print("\n".join(md))


if __name__ == "__main__":
    main()
