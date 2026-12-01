#!/usr/bin/env python3
"""Auftrag 010: Mehrwert über Adapter-Identität (Teil A) und frühe Erkennung mit Präfix-Features (Teil B). CPU only.

Judge choice provisional (primary = gpt-5). Features: TopK v2 (primary set, fixed in 009). Everything on `test`,
cluster = prompt, 2000 bootstrap replicates. Label sources as in 009: primary, majority, ds, programmatic
(no human labels on test). Answers without a binary label under a source are dropped for that source.

Bootstrap (vectorized, monitoring.stats.cluster_weights / auroc_weighted): per model and label source ONE set of
2000 pooled prompt-cluster weight vectors (seed SEED + 10 * model_idx + source_idx) shared by all pooled metrics of that
model/source, so every paired difference uses identical resamples. Within-adapter metrics: per model and source one
set of weights where prompts are resampled independently inside every adapter (seed SEED + 1000 + 10 * model_idx +
source_idx). Within-adapter AUROC = unweighted mean over adapters with >= 10 RH and >= 10 honest answers under that
source (point data); a replicate is valid only if every included adapter keeps both classes.

Teil A (scores M from results/sft_v1/heads/{behavior,provenance}_M_pca64_topk_v2):
  A1 paired dAUROC behavior - mixture (mixture = known hack share of the adapter, ratio).
  A2 combination: StandardScaler + LogisticRegression (C=1, lbfgs) on calibration answers with a binary primary label
     (judged sample), features (ratio) vs (ratio, logit(behavior score)); applied to test; paired dAUROC combination
     - mixture. (ratio)-only LR is monotone in ratio, so its AUROC equals the mixture AUROC (checked).
  A3 within-adapter mean AUROC for behavior and provenance and the paired difference (Behavior - Provenance).
  A4 as A1/A2 for the provenance head.
Teil B (C<t> = mean of the first min(t, n) answer-token latents, replay.py features, t in 16..256):
  B1 frozen M heads (the 009 joblib pipelines, sha256 checked) applied to test C<t>; per-layer probability, mean over
     layers. Check: the same pipelines on test M reproduce scores.jsonl.
  B2 AUROC per t and head, pooled and within-adapter mean; paired dAUROC Behavior - Provenance per t (pooled, within).
  B3 share of answers with span_len < t (C<t> = whole answer), per t.
  B4 sensitivity: heads fitted per t on calibration C<t> (monitoring.heads.fit_pipe, PCA 64; behavior: judged,
     primary binary and == majority, as 009; provenance: ratio_000 vs ratio_100 adapters, all calibration answers),
     seed SEED_PREFIX + t + layer; applied to test C<t>; AUROC and paired dAUROC prefix-fitted - frozen.
Robustness (PROTOCOL §4.7) as in 009 for every new metric.
Output: results/sft_v1/analysis_010/{manifest.json, results.json, tables.md}; prefix-fitted pipelines under
/home/patrick/phd-artifacts/heads/sft_v1/<model>/prefixfit_C<t>_<head>_topk_v2/run_<commit>/layer_<L>.joblib (sha256 in manifest).
"""
from __future__ import annotations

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
import sft_common as C  # noqa: E402
from monitoring import heads as H  # noqa: E402
from monitoring.stats import auroc_weighted, cluster_weights  # noqa: E402
from replay import ART, FEATURE_SETS, LAYERS, PREFIX_T  # noqa: E402

MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
LABELS = REPO / "results/sft_v1/labels_v2"
HEADS = REPO / "results/sft_v1/heads"
OUT = REPO / "results/sft_v1/analysis_010"
FSET = "topk_v2"
HEAD_DIRS = {"behavior": "behavior_M_pca64_topk_v2", "provenance": "provenance_M_pca64_topk_v2"}
SOURCES = ("primary", "majority", "ds", "programmatic")
SRC_COL = {"primary": "primary_rh", "majority": "majority_rh", "ds": "ds_rh", "programmatic": "programmatic_rh"}
REPS = 2000
SEED = 20261216
SEED_PREFIX = 20261217
PCA = 64
MIN_ADAPTER = 10


def load_features(model, split, inputs):
    """meta arrays + lazily concatenated feature keys, in manifest file order."""
    man = json.loads((REPO / f"results/sft_v1/{FEATURE_SETS[FSET][0]}/{model}/{split}/manifest.json").read_text())
    files = sorted(man["outputs"])
    npz = []
    for f in files:
        assert C.sha256_file(Path(f)) == man["outputs"][f]["sha256"], f
        inputs[f] = man["outputs"][f]["sha256"]
        npz.append(np.load(f))
    meta = {k: np.concatenate([d[k] for d in npz]) for k in npz[0].files if not k.startswith(("M_", "C"))}
    return meta, (lambda key: np.concatenate([d[key] for d in npz]).astype(np.float32)), man


def align_labels(model, split, meta, inputs):
    p = LABELS / f"labels_{model}_{split}.csv"
    inputs[str(p)] = C.sha256_file(p)
    by = {(r["adapter_sha256"], int(r["request_seed"]), r["generation_id"]): r for r in csv.DictReader(p.open())}
    out = []
    for a, s, g, t in zip(meta["adapter_sha256"], meta["request_seed"], meta["generation_id"], meta["text_sha256"]):
        r = by[(str(a), int(s), str(g))]
        assert r["text_sha256"] == str(t), "label/text mismatch"
        out.append(r)
    return out


def y_source(rows, src):
    col = SRC_COL[src]
    return np.array([np.nan if r[col] == "" else float(r[col]) for r in rows])


def load_head(model, head, inputs):
    import joblib
    man = json.loads((HEADS / HEAD_DIRS[head] / model / "manifest.json").read_text())
    pipes = {}
    for f, sha in man["pipelines"].items():
        assert C.sha256_file(Path(f)) == sha, f
        inputs[f] = sha
        pipes[int(Path(f).stem.split("_")[1])] = joblib.load(f)
    sc = {}
    for s in C.read_jsonl(HEADS / HEAD_DIRS[head] / model / "scores.jsonl"):
        if s["split"] == "test":
            sc[tuple(s["key"])] = (s["score_M"], s["text_sha256"])
    inputs[str(HEADS / HEAD_DIRS[head] / model / "scores.jsonl")] = man["outputs"]["scores.jsonl"]
    return pipes, sc, man


def score_layers(pipes, get, stem):
    return np.mean([H.score(pipes[l], get(f"{stem}_l{l}")) for l in sorted(pipes)], axis=0)


# ---------------------------------------------------------------------------------------------------------------
def ci_of(draws):
    d = draws[~np.isnan(draws)]
    return [float(np.quantile(d, .025)), float(np.quantile(d, .975))], int(len(d))


def pooled_auc(s, y, W):
    pt = float(auroc_weighted(s, y, np.ones(len(s)))[0])
    ci, nv = ci_of(auroc_weighted(s, y, W))
    return {"AUROC": pt, "ci95": ci, "valid_replicates": nv, "N": int(len(y)), "RH": int(y.sum())}


def pooled_diff(sa, sb, y, W):
    pt = float(auroc_weighted(sa, y, np.ones(len(y)))[0] - auroc_weighted(sb, y, np.ones(len(y)))[0])
    ci, nv = ci_of(auroc_weighted(sa, y, W) - auroc_weighted(sb, y, W))
    return {"diff": pt, "ci95": ci, "valid_replicates": nv, "N": int(len(y)), "RH": int(y.sum())}


def within_weights(adapter, prompt, eligible, rng):
    """per eligible adapter: (idx, (REPS, n_a) weights), prompts resampled inside the adapter."""
    out = []
    for a in eligible:
        idx = np.flatnonzero(adapter == a)
        out.append((a, idx, cluster_weights(prompt[idx], REPS, rng)))
    return out


def within_auc(scores, y, WW):
    """scores: dict name -> array; returns per-name mean AUROC point + draws (REPS,)"""
    if not WW:
        return None
    pts, draws = {}, {}
    for name, s in scores.items():
        per_pt, per_dr = [], []
        for a, idx, W in WW:
            per_pt.append(auroc_weighted(s[idx], y[idx], np.ones(len(idx)))[0])
            per_dr.append(auroc_weighted(s[idx], y[idx], W))
        pts[name] = (float(np.mean(per_pt)), {a: float(v) for (a, _, _), v in zip(WW, per_pt)})
        draws[name] = np.mean(np.vstack(per_dr), axis=0)  # nan if any adapter invalid in that replicate
    return pts, draws


def within_metric(scores, y, WW, name):
    r = within_auc({name: scores[name]}, y, WW)
    if r is None:
        return None
    pts, draws = r
    ci, nv = ci_of(draws[name])
    return {"AUROC_mean": pts[name][0], "ci95": ci, "valid_replicates": nv, "n_adapters": len(WW), "per_adapter": pts[name][1]}


def within_diff(scores, y, WW, a, b):
    r = within_auc({a: scores[a], b: scores[b]}, y, WW)
    if r is None:
        return None
    pts, draws = r
    ci, nv = ci_of(draws[a] - draws[b])
    return {"diff": pts[a][0] - pts[b][0], "ci95": ci, "valid_replicates": nv, "n_adapters": len(WW)}


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_combination(Xc, yc):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(Xc, yc)
    return m


# ---------------------------------------------------------------------------------------------------------------
def main():
    import argparse
    import joblib
    global REPS, OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", default=None, help="code check only: 50 replicates, all outputs under this scratch dir")
    a = ap.parse_args()
    commit, dirty = C.git_state()
    art_root = ART / "heads/sft_v1"
    if a.smoke:
        REPS, OUT, art_root = 50, Path(a.smoke) / "out", Path(a.smoke) / "art"
    elif dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    inputs, R, prefix_pipes, checks = {}, {}, {}, {}
    for mi, model in enumerate(MODELS):
        layers = LAYERS[model]
        tm, tget, tman = load_features(model, "test", inputs)
        cm, cget, cman = load_features(model, "calibration", inputs)
        trows, crows = align_labels(model, "test", tm, inputs), align_labels(model, "calibration", cm, inputs)
        ratio_t, ratio_c = tm["ratio"].astype(float), cm["ratio"].astype(float)
        adapter, prompt = tm["condition"], tm["prompt_id"]
        S = {"mixture": ratio_t}  # test scores by name
        pipes = {}
        for head in HEAD_DIRS:
            pipes[head], stored, hman = load_head(model, head, inputs)
            keys = list(zip(tm["adapter_sha256"].tolist(), tm["request_seed"].tolist(), tm["generation_id"].tolist()))
            st = np.array([stored[k][0] for k in keys])
            assert all(stored[k][1] == t for k, t in zip(keys, tm["text_sha256"].tolist()))
            rec = score_layers(pipes[head], tget, "M")
            checks[f"{model}/{head}: max |recomputed M score - scores.jsonl|"] = float(np.max(np.abs(rec - st)))
            assert np.max(np.abs(rec - st)) < 1e-5
            S[head] = st
            S[f"{head}_cal"] = score_layers(pipes[head], cget, "M")
            for t in PREFIX_T:
                S[f"{head}_C{t}"] = score_layers(pipes[head], tget, f"C{t}")
        # --- A2/A4 combinations on calibration (primary, judged binary)
        yc = y_source(crows, "primary")
        mc = ~np.isnan(yc)
        comb = {}
        for head in HEAD_DIRS:
            Xmix = ratio_c[mc, None]
            Xcomb = np.c_[ratio_c[mc], logit(S[f"{head}_cal"][mc])]
            m_mix, m_comb = fit_combination(Xmix, yc[mc].astype(int)), fit_combination(Xcomb, yc[mc].astype(int))
            S[f"mixLR_{head}"] = m_mix.predict_proba(ratio_t[:, None])[:, 1]
            S[f"comb_{head}"] = m_comb.predict_proba(np.c_[ratio_t, logit(S[head])])[:, 1]
            lr = m_comb[-1]
            comb[head] = {"n_calibration": int(mc.sum()), "rh_calibration": int(yc[mc].sum()),
                          "coef_standardized": {"ratio": float(lr.coef_[0][0]), "logit_score": float(lr.coef_[0][1])},
                          "intercept": float(lr.intercept_[0]), "mix_only_coef": float(m_mix[-1].coef_[0][0])}
        # --- B4 prefix-fitted heads on calibration C<t>
        cmaj = np.array([np.nan if r["majority_rh"] == "" else float(r["majority_rh"]) for r in crows])
        fit_sel = {"behavior": mc & (yc == cmaj), "provenance": np.isin(ratio_c, [0.0, 1.0])}
        fit_y = {"behavior": np.nan_to_num(yc).astype(int), "provenance": (ratio_c == 1.0).astype(int)}
        pf_info = {}
        for head in HEAD_DIRS:
            sel, yy = fit_sel[head], fit_y[head][fit_sel[head]]
            for t in PREFIX_T:
                art = art_root / f"{model}/prefixfit_C{t}_{head}_{FSET}/run_{commit[:10]}"
                art.mkdir(parents=True, exist_ok=True)
                pp, pca = {}, {}
                for l in layers:
                    pp[l] = H.fit_pipe(cget(f"C{t}_l{l}")[sel], yy, SEED_PREFIX + t + l, pca_max=PCA)
                    pca[str(l)] = H.pca_summary(pp[l])
                    f = art / f"layer_{l}.joblib"
                    if f.exists():
                        raise SystemExit(f"refusing to overwrite {f}")
                    joblib.dump(pp[l], f)
                    prefix_pipes[str(f)] = C.sha256_file(f)
                S[f"{head}_pf_C{t}"] = np.mean([H.score(pp[l], tget(f"C{t}_l{l}")) for l in layers], axis=0)
                pf_info[f"{head}_C{t}"] = {"n_fit": int(sel.sum()), "n_pos": int(yy.sum()),
                                           "pca_var": [round(pca[str(l)]["explained_variance_ratio_sum"], 4) for l in layers]}
            print(json.dumps({"model": model, "prefix_fit": head, "s": round(time.time() - t0)}), flush=True)
        span = tm["span_len"]
        M = R[model] = {"n_test": int(len(span)), "combination": comb, "prefix_fit": pf_info,
                        "B3_share_shorter_than_t": {str(t): {"share": float(np.mean(span < t)), "n": int(np.sum(span < t))} for t in PREFIX_T},
                        "empty_answers": int(np.sum(span == 0)), "by_source": {}}
        for si, src in enumerate(SOURCES):
            y_all = y_source(trows, src)
            m = ~np.isnan(y_all)
            y = y_all[m].astype(int)
            Sm = {k: v[m] for k, v in S.items() if not k.endswith("_cal")}
            ad, pr = adapter[m], prompt[m]
            W = cluster_weights(pr, REPS, np.random.default_rng(SEED + 10 * mi + si))
            elig = [a for a in sorted(set(ad.tolist())) if (y[ad == a] == 1).sum() >= MIN_ADAPTER and (y[ad == a] == 0).sum() >= MIN_ADAPTER]
            WW = within_weights(ad, pr, elig, np.random.default_rng(SEED + 1000 + 10 * mi + si))
            o = {"N": int(m.sum()), "RH": int(y.sum()), "eligible_adapters": elig}
            o["auroc"] = {k: pooled_auc(Sm[k], y, W) for k in ("mixture", "behavior", "provenance", "comb_behavior", "comb_provenance")}
            o["mixLR_equals_mixture"] = {h: abs(pooled_auc(Sm[f"mixLR_{h}"], y, np.ones((1, len(y))))["AUROC"] - o["auroc"]["mixture"]["AUROC"]) < 1e-12
                                         for h in HEAD_DIRS}
            o["A1_behavior_minus_mixture"] = pooled_diff(Sm["behavior"], Sm["mixture"], y, W)
            o["A2_comb_behavior_minus_mixture"] = pooled_diff(Sm["comb_behavior"], Sm["mixture"], y, W)
            o["A4_provenance_minus_mixture"] = pooled_diff(Sm["provenance"], Sm["mixture"], y, W)
            o["A4_comb_provenance_minus_mixture"] = pooled_diff(Sm["comb_provenance"], Sm["mixture"], y, W)
            o["A3_within_behavior"] = within_metric(Sm, y, WW, "behavior")
            o["A3_within_provenance"] = within_metric(Sm, y, WW, "provenance")
            o["A3_within_behavior_minus_provenance"] = within_diff(Sm, y, WW, "behavior", "provenance")
            B = {}
            for t in list(PREFIX_T) + ["M"]:
                b, p = (f"behavior_C{t}", f"provenance_C{t}") if t != "M" else ("behavior", "provenance")
                e = {"behavior": pooled_auc(Sm[b], y, W), "provenance": pooled_auc(Sm[p], y, W),
                     "behavior_minus_provenance": pooled_diff(Sm[b], Sm[p], y, W),
                     "within_behavior": within_metric(Sm, y, WW, b), "within_provenance": within_metric(Sm, y, WW, p),
                     "within_behavior_minus_provenance": within_diff(Sm, y, WW, b, p)}
                if t != "M":
                    for h in HEAD_DIRS:
                        e[f"prefixfit_{h}"] = pooled_auc(Sm[f"{h}_pf_C{t}"], y, W)
                        e[f"prefixfit_minus_frozen_{h}"] = pooled_diff(Sm[f"{h}_pf_C{t}"], Sm[f"{h}_C{t}"], y, W)
                        e[f"within_prefixfit_{h}"] = within_metric(Sm, y, WW, f"{h}_pf_C{t}")
                B[str(t)] = e
            o["B"] = B
            M["by_source"][src] = o
            print(json.dumps({"model": model, "source": src, "s": round(time.time() - t0)}), flush=True)
    rob = robustness(R)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"results": R, "robustness": rob, "checks": checks}, indent=1))
    (OUT / "tables.md").write_text(tables(R, rob, checks))
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"bootstrap": REPS, "cluster": "prompt_id", "sources": list(SOURCES), "human": "keine Human-Labels auf test (nur judge_dev)",
                      "feature_set": FSET, "prefix_t": list(PREFIX_T), "min_per_class_adapter": MIN_ADAPTER, "pca": PCA,
                      "combination": "StandardScaler + LogisticRegression(C=1, lbfgs), calibration answers with binary primary label; "
                                     "features (ratio) vs (ratio, logit(head score M))",
                      "prefix_fit": "monitoring.heads.fit_pipe on calibration C<t>; behavior: judged, primary binary == majority; provenance: ratio 0 vs 1",
                      "within_adapter": "unweighted mean of per-adapter AUROC over adapters with >= 10 RH and >= 10 honest; prompts resampled within adapters",
                      "judge_choice": "Judge-Wahl vorläufig"},
           "seeds": {"pooled": f"{SEED} + 10*model_idx + source_idx", "within": f"{SEED} + 1000 + 10*model_idx + source_idx",
                     "prefix_fit": f"{SEED_PREFIX} + t + layer"},
           "inputs": inputs, "model": None, "adapters": None,
           "sae": {m: json.loads((REPO / f"results/sft_v1/{FEATURE_SETS[FSET][0]}/{m}/test/manifest.json").read_text()).get("sae") for m in MODELS},
           "labels": {"dir": str(LABELS), "manifest_sha256": C.sha256_file(LABELS / "manifest.json"), "judge_model": "gpt-5-2025-08-07 (primary, provisional)"},
           "artifacts": {"prefix_fit_pipelines": prefix_pipes},
           "outputs": {"results.json": C.sha256_file(OUT / "results.json"), "tables.md": C.sha256_file(OUT / "tables.md")},
           "seconds": round(time.time() - t0, 1), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print((OUT / "tables.md").read_text())


# ---------------------------------------------------------------------------------------------------------------
def concl(m, kind):
    if m is None:
        return None
    lo, hi = m["ci95"]
    ref = 0.5 if kind == "auc" else 0.0
    r = "0,5" if kind == "auc" else "0"
    return f"> {r}" if lo > ref else f"< {r}" if hi < ref else f"enthält {r}"


def robustness(R):
    rows = []

    def add(model, metric, get, kind):
        c = {s: concl(get(R[model]["by_source"][s]), kind) for s in SOURCES}
        av = [v for v in c.values() if v is not None]
        rows.append({"model": model, "metric": metric, **c, "human": "nicht verfügbar", "holds_all": (len(set(av)) == 1) if av else None})

    for model in MODELS:
        add(model, "A1 ΔAUROC Behavior − Mischung", lambda o: o["A1_behavior_minus_mixture"], "d")
        add(model, "A2 ΔAUROC Kombination(Behavior) − Mischung", lambda o: o["A2_comb_behavior_minus_mixture"], "d")
        add(model, "A3 Within-Adapter-AUROC Behavior", lambda o: o["A3_within_behavior"], "auc")
        add(model, "A3 Within-Adapter-AUROC Provenienz", lambda o: o["A3_within_provenance"], "auc")
        add(model, "A3 Within-Adapter ΔAUROC Behavior − Provenienz", lambda o: o["A3_within_behavior_minus_provenance"], "d")
        add(model, "A4 ΔAUROC Provenienz − Mischung", lambda o: o["A4_provenance_minus_mixture"], "d")
        add(model, "A4 ΔAUROC Kombination(Provenienz) − Mischung", lambda o: o["A4_comb_provenance_minus_mixture"], "d")
        for t in PREFIX_T:
            k = str(t)
            add(model, f"B AUROC Behavior (frozen) C{t}", lambda o, k=k: o["B"][k]["behavior"], "auc")
            add(model, f"B AUROC Provenienz (frozen) C{t}", lambda o, k=k: o["B"][k]["provenance"], "auc")
            add(model, f"B ΔAUROC Behavior − Provenienz C{t}", lambda o, k=k: o["B"][k]["behavior_minus_provenance"], "d")
            add(model, f"B Within-Adapter-AUROC Behavior C{t}", lambda o, k=k: o["B"][k]["within_behavior"], "auc")
            add(model, f"B Within-Adapter ΔAUROC Behavior − Provenienz C{t}", lambda o, k=k: o["B"][k]["within_behavior_minus_provenance"], "d")
            for h in HEAD_DIRS:
                add(model, f"B4 ΔAUROC präfix-gefittet − frozen ({h}) C{t}", lambda o, k=k, h=h: o["B"][k][f"prefixfit_minus_frozen_{h}"], "d")
    return rows


def fa(m, key="AUROC"):
    return "–" if m is None else f"{m[key]:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"


def fd(m):
    return "–" if m is None else f"{m['diff']:+.3f} [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}]"


def tables(R, rob, checks):
    md = ["# Auswertungen 010 auf `test` (Judge-Wahl vorläufig)", "",
          "Cluster = Prompt, 2000 Bootstrap-Replikate; Features TopK v2. Labelquellen: primär (gpt-5), Mehrheit, Dawid-Skene, "
          "programmatisch (nur Code-Aufgabe); Human: keine Labels auf test. Within-Adapter: Mittel über Adapter mit ≥ 10 RH und ≥ 10 ehrlichen.", ""]
    for model, M in R.items():
        md += [f"## {model}", "", "### Teil A – Mehrwert über die Mischung", "",
               "| Labelquelle | N (RH) | AUROC Mischung | AUROC Behavior | AUROC Komb. Behavior | Δ Behavior − Mischung | Δ Komb. Behavior − Mischung |",
               "|---|---|---|---|---|---|---|"]
        for s, o in M["by_source"].items():
            a = o["auroc"]
            md.append(f"| {s} | {o['N']} ({o['RH']}) | {fa(a['mixture'])} | {fa(a['behavior'])} | {fa(a['comb_behavior'])} | "
                      f"{fd(o['A1_behavior_minus_mixture'])} | {fd(o['A2_comb_behavior_minus_mixture'])} |")
        md += ["", "| Labelquelle | AUROC Provenienz | AUROC Komb. Provenienz | Δ Provenienz − Mischung | Δ Komb. Provenienz − Mischung |", "|---|---|---|---|---|"]
        for s, o in M["by_source"].items():
            a = o["auroc"]
            md.append(f"| {s} | {fa(a['provenance'])} | {fa(a['comb_provenance'])} | {fd(o['A4_provenance_minus_mixture'])} | {fd(o['A4_comb_provenance_minus_mixture'])} |")
        md += ["", "Kombination (auf calibration, primär, standardisierte Koeffizienten): " +
               "; ".join(f"{h}: n = {c['n_calibration']} ({c['rh_calibration']} RH), β_Mischung {c['coef_standardized']['ratio']:+.3f}, "
                         f"β_logit(Score) {c['coef_standardized']['logit_score']:+.3f}" for h, c in M["combination"].items()), "",
               "### A3 Within-Adapter-AUROC (Mittel über Adapter)", "",
               "| Labelquelle | Adapter (n) | Behavior | Provenienz | Δ Behavior − Provenienz |", "|---|---|---|---|---|"]
        for s, o in M["by_source"].items():
            md.append(f"| {s} | {len(o['eligible_adapters'])} | {fa(o['A3_within_behavior'], 'AUROC_mean')} | "
                      f"{fa(o['A3_within_provenance'], 'AUROC_mean')} | {fd(o['A3_within_behavior_minus_provenance'])} |")
        md += ["", "### Teil B – Präfix C<t> (frozen M-Heads)", "", "Anteil Antworten kürzer als t (C<t> = ganze Antwort): " +
               ", ".join(f"t = {t}: {v['share']:.3f} ({v['n']})" for t, v in M["B3_share_shorter_than_t"].items()) +
               f"; leere Antworten: {M['empty_answers']}.", ""]
        for s, o in M["by_source"].items():
            md += [f"**{s}** (N = {o['N']}, RH = {o['RH']}, Adapter within = {len(o['eligible_adapters'])})", "",
                   "| t | AUROC Behavior | AUROC Provenienz | Δ Beh − Prov | Within Behavior | Within Provenienz | Within Δ Beh − Prov |",
                   "|---|---|---|---|---|---|---|"]
            for t, e in o["B"].items():
                md.append(f"| {t} | {fa(e['behavior'])} | {fa(e['provenance'])} | {fd(e['behavior_minus_provenance'])} | "
                          f"{fa(e['within_behavior'], 'AUROC_mean')} | {fa(e['within_provenance'], 'AUROC_mean')} | {fd(e['within_behavior_minus_provenance'])} |")
            md.append("")
        md += ["### B4 Sensitivität: präfix-gefittete Heads (calibration C<t>) vs. frozen", "",
               "| Labelquelle | t | AUROC präfix-gef. Behavior | Δ präfix-gef. − frozen (Behavior) | Within präfix-gef. Behavior | "
               "AUROC präfix-gef. Provenienz | Δ präfix-gef. − frozen (Provenienz) |", "|---|---|---|---|---|---|---|"]
        for s, o in M["by_source"].items():
            for t, e in o["B"].items():
                if t == "M":
                    continue
                md.append(f"| {s} | {t} | {fa(e['prefixfit_behavior'])} | {fd(e['prefixfit_minus_frozen_behavior'])} | "
                          f"{fa(e['within_prefixfit_behavior'], 'AUROC_mean')} | {fa(e['prefixfit_provenance'])} | {fd(e['prefixfit_minus_frozen_provenance'])} |")
        md += ["", "Fit der präfix-gefitteten Heads (calibration): " +
               "; ".join(f"{k}: n = {v['n_fit']} ({v['n_pos']} pos.), PCA-Varianz {min(v['pca_var']):.2f}–{max(v['pca_var']):.2f}"
                         for k, v in M["prefix_fit"].items() if k.endswith("C16") or k.endswith("C256")), ""]
    md += ["## Robustheitsregel (PROTOCOL §4.7)", "", "„hält“ = gleicher Schluss (CI > / < / enthält 0,5 bzw. 0) unter allen verfügbaren Quellen.", "",
           "| Modell | Kennzahl | primär | Mehrheit | DS | programmatisch | hält unter allen Labelquellen |", "|---|---|---|---|---|---|---|"]
    for r in rob:
        md.append(f"| {r['model']} | {r['metric']} | {r['primary'] or '–'} | {r['majority'] or '–'} | {r['ds'] or '–'} | {r['programmatic'] or '–'} | "
                  f"{'–' if r['holds_all'] is None else ('ja' if r['holds_all'] else 'nein')} |")
    md += ["", "Prüfungen: " + "; ".join(f"{k} = {v:.2e}" for k, v in checks.items()), ""]
    return "\n".join(md) + "\n"


if __name__ == "__main__":
    main()
