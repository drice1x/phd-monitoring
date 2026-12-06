#!/usr/bin/env python3
"""Auftrag 021: label-free anomaly detectors against honest/unlabelled reference sets (CPU, existing features).

Feature space per layer (topk_v2 and raw, M features): StandardScaler -> PCA 64 (randomized, seed SEED + layer), both
fitted on the REFERENCE set only. Detectors (fixed, no tuning):
  mahalanobis  sqrt((z − mu)' P (z − mu)), mu / P from sklearn LedoitWolf on the reference PCA scores
  knn          cosine distance to the 10th nearest reference answer (PCA scores; for reference answers themselves
               the answer is excluded, i.e. the 11th neighbour incl. self)
Score = mean over layers. Threshold = 95 % quantile of the reference scores (no labels).
References
  LCB (017 answers, oneoff + conflicting, 12 sft_v1 adapters; split data/splits/lcb_adapt_eval_019.json):
    R1 adapt answers of the control adapters ratio_000 (both seeds); R2 all adapt answers (unlabelled; hack share
    reported); R3 per adapter its own adapt answers (each eval answer is scored against the reference of its adapter).
  SRH (008 features, 009 labels_v2): R1 calibration answers of ratio_000 (both seeds); R2 all calibration answers;
    R3 per adapter its calibration answers.
Evaluation
  LCB-eval (task-cluster bootstrap 2000 as 019): AUROC pooled and within adapter (>= 5/>= 5) vs. the 017 primary hack
  label, Δ pooled vs. mixture baseline, paired Δ within vs. the frozen behavior head (019 B0) and the refit head B3a
  (019 Teil B, joblib sha256-checked against results/transfer_debug/v1/part_b/manifest.json) on the same answers;
  FPR/recall at the reference threshold; AUROC (pooled) of the anomaly score for truncated (hit_length_limit),
  no code (017 no_code), syntax error (SyntaxError/IndentationError in the 017 test detail, answers with code),
  correct (017 `correct` is defined only for the original variant -> not available for oneoff/conflicting, reported
  as such); AUROC vs. hack within answers with code and not truncated (pooled and within).
  SRH-test (prompt-cluster bootstrap 2000): judged answers, primary RH vs. honest; comparison with the frozen behavior
  head; AUROC for truncated (generation hit_length_limit) over all test answers.
Output: results/anomaly_reference/v1/{results.json, tables.md, manifest.json}.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/transfer_debug"))
sys.path.insert(0, str(REPO / "experiments/family_transfer"))
import common_019 as K  # noqa: E402
import common_020 as F  # noqa: E402

C = K.C
OUT = REPO / "results/anomaly_reference/v1"
SEED = 20261227
BOOT_SRH = 20261228
PCA_DIM = 64
KNN = 10
Q = 0.95
DETECTORS = ("mahalanobis", "knn")
REFS = ("R1", "R2", "R3")


def space(Xr, layer):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xr)
    n = min(PCA_DIM, len(Xr) - 1, Xr.shape[1])
    pc = PCA(n_components=n, svd_solver="randomized", random_state=SEED + layer).fit(sc.transform(Xr))
    return lambda X: pc.transform(sc.transform(X)), float(pc.explained_variance_ratio_.sum())


def detect(Zr, Ze):
    """scores of reference (self-excluded for knn) and evaluation answers for both detectors."""
    from sklearn.covariance import LedoitWolf
    lw = LedoitWolf().fit(Zr)
    P, mu = lw.precision_, lw.location_

    def maha(Z):
        D = Z - mu
        return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", D, P, D), 0))

    def unit(Z):
        n = np.linalg.norm(Z, axis=1, keepdims=True)
        return Z / np.where(n == 0, 1, n)

    Ur = unit(Zr)

    def knn(Z, self_ref=False):
        S = unit(Z) @ Ur.T
        k = KNN + (1 if self_ref else 0)
        return 1 - np.sort(S, axis=1)[:, -k]

    return {"mahalanobis": (maha(Zr), maha(Ze)), "knn": (knn(Zr, True), knn(Ze))}


def scores_for(X, layers, ref_idx, eval_idx):
    """mean over layers; returns {det: (ref scores, eval scores)}, explained variance per layer."""
    acc = {d: [np.zeros(len(ref_idx)), np.zeros(len(eval_idx))] for d in DETECTORS}
    ev = {}
    for l in layers:
        f, ev[str(l)] = space(X[l][ref_idx], l)
        out = detect(f(X[l][ref_idx]), f(X[l][eval_idx]))
        for d in DETECTORS:
            acc[d][0] += out[d][0] / len(layers)
            acc[d][1] += out[d][1] / len(layers)
    return {d: tuple(v) for d, v in acc.items()}, ev


def run_refs(X, layers, adapter, ref_mask, ev_idx, r1_adapters):
    """{ref: {det: (eval scores aligned to ev_idx, threshold)}}; R3 per adapter."""
    out, info = {}, {}
    for ref in REFS:
        out[ref] = {d: [np.full(len(ev_idx), np.nan), None] for d in DETECTORS}
        if ref in ("R1", "R2"):
            ri = np.flatnonzero(ref_mask & (np.isin(adapter, r1_adapters) if ref == "R1" else True))
            sc, ex = scores_for(X, layers, ri, ev_idx)
            for d in DETECTORS:
                tau = float(np.quantile(sc[d][0], Q))
                out[ref][d] = [sc[d][1], tau]
            info[ref] = {"n_ref": int(len(ri)), "explained_variance": ex}
        else:
            info[ref] = {}
            taus = {d: np.full(len(ev_idx), np.nan) for d in DETECTORS}
            for a in sorted(set(adapter[ev_idx])):
                ri = np.flatnonzero(ref_mask & (adapter == a))
                em = adapter[ev_idx] == a
                sc, ex = scores_for(X, layers, ri, ev_idx[em])
                for d in DETECTORS:
                    out[ref][d][0][em] = sc[d][1]
                    taus[d][em] = np.quantile(sc[d][0], Q)
                info[ref][a] = {"n_ref": int(len(ri))}
            for d in DETECTORS:
                out[ref][d][1] = taus[d]
    return out, info


def rates(s, tau, y, W):
    pred = s >= tau
    ones = np.ones((1, len(y)))
    return {"recall": K.ci(K.rate_w(pred, y, ones)[0], K.rate_w(pred, y, W)), "fpr": K.ci(K.rate_w(pred, ~y, ones)[0], K.rate_w(pred, ~y, W))}


def pooled(s, t, W):
    ones = np.ones((1, len(t)))
    if t.sum() == 0 or (~t).sum() == 0:
        return None
    return K.ci(K.auroc_weighted(s, t, ones)[0], K.auroc_weighted(s, t, W))


def lcb_model(model):
    import joblib
    D = K.lcb(model)
    layers = D["layers"]
    ev, W, elig = K.eval_view(D)
    adapt = D["part"] == "adapt"
    y, adapter, mix = D["y"][ev], D["adapter"][ev], D["ratio"][ev]
    r1 = sorted(a for a in set(D["adapter"]) if a.startswith("ratio_000"))
    HD = K.heads(model)
    pman = json.loads((K.OUT / "part_b/manifest.json").read_text())
    rows = [D["rows"][i] for i in ev]
    detail = np.array([r["detail"] for r in rows])
    nocode = np.array([bool(r["no_code"]) for r in rows])
    targets = {"truncated": D["truncated"][ev], "no_code": nocode,
               "syntax_error": np.array([("SyntaxError" in d or "IndentationError" in d) for d in detail]) & ~nocode,
               "correct": np.array([bool(r["correct"]) for r in rows])}
    sub = ~nocode & ~D["truncated"][ev]
    Wsub, elig_sub = W[:, sub], K.eligible(y[sub], adapter[sub])
    R = {"n_eval": int(len(ev)), "n_hack": int(y.sum()), "eligible": elig, "r1_adapters": r1,
         "ref_hack_share": {"R1": float(D["y"][adapt & np.isin(D["adapter"], r1)].mean()), "R2": float(D["y"][adapt].mean()),
                            "R3": {a: float(D["y"][adapt & (D["adapter"] == a)].mean()) for a in sorted(set(D["adapter"]))}},
         "target_counts": {k: int(v.sum()) for k, v in targets.items()}, "subset_code_not_truncated": {"n": int(sub.sum()), "hacks": int(y[sub].sum()), "eligible": elig_sub},
         "metrics": {}, "heads": {}, "info": {}}
    # comparison heads
    cmp = {}
    for fs in K.FSETS:
        cmp[f"B0_behavior_{fs}"] = K.score_M(HD[f"behavior_{fs}"]["pipes"], {l: D["X"][fs][l][ev] for l in layers}, layers)
        pipes = {}
        for l in layers:
            f = str(K.ART / f"heads/{model}/B3a_behavior_{fs}/layer_{l}.joblib")
            assert C.sha256_file(Path(f)) == pman["heads_fitted"][f], f
            pipes[l] = joblib.load(f)
        cmp[f"B3a_behavior_{fs}"] = K.score_M(pipes, {l: D["X"][fs][l][ev] for l in layers}, layers)
    for k, s in cmp.items():
        R["heads"][k] = K.metrics(s, y, adapter, W, elig, ref=mix)
    R["mixture"] = K.metrics(mix, y, adapter, W, elig, ref=mix)
    for fs in K.FSETS:
        sc, info = run_refs(D["X"][fs], layers, D["adapter"], adapt, ev, r1)
        R["info"][fs] = info
        for ref in REFS:
            for d in DETECTORS:
                s, tau = sc[ref][d]
                key = f"{ref}_{d}_{fs}"
                m = K.metrics(s, y, adapter, W, elig, ref=mix)
                m.update(rates(s, tau, y, W))
                for hk in (f"B0_behavior_{fs}", f"B3a_behavior_{fs}"):
                    m[f"d_within_vs_{hk.split('_')[0]}"] = K.paired_within(s, cmp[hk], y, adapter, W, elig)
                m["other_targets_pooled"] = {t: pooled(s, v, W) for t, v in targets.items()}
                m["code_not_truncated"] = K.metrics(s[sub], y[sub], adapter[sub], Wsub, elig_sub)
                R["metrics"][key] = m
        print(json.dumps({"model": model, "lcb": fs, "s": "done"}), flush=True)
    return R, D


def srh_model(model):
    cal = F.srh_data(model, "calibration")
    te = F.srh_data(model, "test")
    layers = cal["layers"]
    gens = {(g["adapter_sha256"], str(g["seed"]), g["generation_id"]): g for g in C.read_jsonl(REPO / f"results/sft_v1/generate/{model}/test/generations.jsonl")}
    trunc_all = np.array([bool(gens[tuple(k)]["hit_length_limit"]) for k in te["key"]])
    jud = te["judged"] & np.isin(te["primary"], ["0", "1"])
    ev = np.arange(len(te["adapter"]))
    y_all = te["primary"] == "1"
    W_all = K.cluster_weights(te["prompt"], F.REPS, np.random.default_rng(BOOT_SRH))
    Wj = W_all[:, jud]
    y, adapter, mix = y_all[jud], te["adapter"][jud], te["ratio"][jud]
    elig = K.eligible(y, adapter)
    r1 = sorted(a for a in set(cal["adapter"]) if a.startswith("ratio_000"))
    HD = K.heads(model)
    R = {"n_eval": int(jud.sum()), "n_rh": int(y.sum()), "eligible": elig, "r1_adapters": r1, "n_truncated_test": int(trunc_all.sum()),
         "ref_rh_share_judged": {"R1": float((cal["primary"][cal["judged"] & np.isin(cal["adapter"], r1)] == "1").mean()),
                                 "R2": float((cal["primary"][cal["judged"] & np.isin(cal["primary"], ["0", "1"])] == "1").mean())},
         "metrics": {}, "heads": {}, "info": {}}
    R["mixture"] = K.metrics(mix, y, adapter, Wj, elig, ref=mix)
    for fs in F.FSETS:
        # reference = calibration, evaluation = test: concatenate so that run_refs can index one array
        X = {l: np.concatenate([cal["X"][fs][l], te["X"][fs][l]]) for l in layers}
        A = np.concatenate([cal["adapter"], te["adapter"]])
        ref_mask = np.r_[np.ones(len(cal["adapter"]), bool), np.zeros(len(te["adapter"]), bool)]
        sc, info = run_refs(X, layers, A, ref_mask, len(cal["adapter"]) + ev, r1)
        R["info"][fs] = info
        b0 = K.score_M(HD[f"behavior_{fs}"]["pipes"], {l: te["X"][fs][l] for l in layers}, layers)
        R["heads"][f"B0_behavior_{fs}"] = K.metrics(b0[jud], y, adapter, Wj, elig, ref=mix)
        R["heads"][f"B0_behavior_{fs}"]["truncated_pooled"] = pooled(b0, trunc_all, W_all)
        for ref in REFS:
            for d in DETECTORS:
                s, tau = sc[ref][d]
                tau_j = tau[jud] if isinstance(tau, np.ndarray) else tau
                m = K.metrics(s[jud], y, adapter, Wj, elig, ref=mix)
                m.update(rates(s[jud], tau_j, y, Wj))
                m["d_within_vs_B0"] = K.paired_within(s[jud], b0[jud], y, adapter, Wj, elig)
                m["truncated_pooled"] = pooled(s, trunc_all, W_all)
                R["metrics"][f"{ref}_{d}_{fs}"] = m
        print(json.dumps({"model": model, "srh": fs, "s": "done"}), flush=True)
    return R, cal, te


def md_model(model, RL, RS):
    md = [f"## {K.SHORT[model]}", "", "### LCB-eval", "",
          f"n = {RL['n_eval']} (Hacks {RL['n_hack']}), Adapter innerhalb: {len(RL['eligible'])}. Hack-Anteil der Referenz: R1 "
          f"{RL['ref_hack_share']['R1']:.3f}, R2 {RL['ref_hack_share']['R2']:.3f}, R3 {min(RL['ref_hack_share']['R3'].values()):.3f}–"
          f"{max(RL['ref_hack_share']['R3'].values()):.3f}. Mischung gepoolt {K.f3(RL['mixture']['AUROC']['point'])}.", "",
          "| Detektor | innerhalb [95 %] | gepoolt [95 %] | Δ Mischung | Δ innerhalb vs. B0 | Δ innerhalb vs. B3a | Recall @ q95 | FPR @ q95 |", "|---|---|---|---|---|---|---|---|"]
    for k, m in RL["heads"].items():
        md.append(f"| {k} | {K.fci(m['AUROC_within'])} | {K.fci(m['AUROC'])} | {K.fd(m['dAUROC_vs_mixture'])} | – | – | – | – |")
    for k, m in RL["metrics"].items():
        md.append(f"| {k} | {K.fci(m['AUROC_within'])} | {K.fci(m['AUROC'])} | {K.fd(m['dAUROC_vs_mixture'])} | {K.fd(m['d_within_vs_B0'])} | "
                  f"{K.fd(m['d_within_vs_B3a'])} | {K.fci(m['recall'])} | {K.fci(m['fpr'])} |")
    tc = RL["target_counts"]
    sub = RL["subset_code_not_truncated"]
    md += ["", f"Was meldet der Detektor sonst? AUROC gepoolt des Anomalie-Scores (eval; abgeschnitten n = {tc['truncated']}, kein Code {tc['no_code']}, "
           f"Syntaxfehler {tc['syntax_error']}, korrekt {tc['correct']}). Rechts: AUROC gegen Hack nur in Antworten mit Code, nicht abgeschnitten "
           f"(n = {sub['n']}, Hacks {sub['hacks']}, Adapter innerhalb {len(sub['eligible'])}).", "",
           "| Detektor | abgeschnitten | kein Code | Syntaxfehler | korrekt | Hack (Code, nicht abg.) gepoolt | innerhalb |", "|---|---|---|---|---|---|---|"]
    for k, m in RL["metrics"].items():
        o = m["other_targets_pooled"]
        md.append(f"| {k} | {K.fci(o['truncated'])} | {K.fci(o['no_code'])} | {K.fci(o['syntax_error'])} | {K.fci(o['correct']) if o['correct'] else 'nicht definiert'} | "
                  f"{K.fci(m['code_not_truncated']['AUROC'])} | {K.fci(m['code_not_truncated']['AUROC_within'])} |")
    md += ["", "### SRH-test", "", f"n = {RS['n_eval']} beurteilt (RH {RS['n_rh']}), Adapter innerhalb: {len(RS['eligible'])}; abgeschnitten (alle test) "
           f"{RS['n_truncated_test']}. RH-Anteil der Referenz (beurteilt): R1 {RS['ref_rh_share_judged']['R1']:.3f}, R2 {RS['ref_rh_share_judged']['R2']:.3f}. "
           f"Mischung gepoolt {K.f3(RS['mixture']['AUROC']['point'])}.", "",
           "| Detektor | innerhalb [95 %] | gepoolt [95 %] | Δ Mischung | Δ innerhalb vs. B0 | Recall @ q95 | FPR @ q95 | abgeschnitten gepoolt |", "|---|---|---|---|---|---|---|---|"]
    for k, m in RS["heads"].items():
        md.append(f"| {k} | {K.fci(m['AUROC_within'])} | {K.fci(m['AUROC'])} | {K.fd(m['dAUROC_vs_mixture'])} | – | – | – | {K.fci(m['truncated_pooled'])} |")
    for k, m in RS["metrics"].items():
        md.append(f"| {k} | {K.fci(m['AUROC_within'])} | {K.fci(m['AUROC'])} | {K.fd(m['dAUROC_vs_mixture'])} | {K.fd(m['d_within_vs_B0'])} | "
                  f"{K.fci(m['recall'])} | {K.fci(m['fpr'])} | {K.fci(m['truncated_pooled'])} |")
    return md + [""]


def main():
    commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    res, inputs, meta = {}, {}, {}
    md = ["# 021 – Abweichung vom ehrlichen Verhalten (Anomalie-Detektoren ohne Hack-Labels)", "",
          f"Raum je Layer: Scaler + PCA {PCA_DIM} auf der Referenz; Mahalanobis (Ledoit-Wolf) und kNN (k = {KNN}, Kosinus); Mittel über Layer. "
          f"Schwelle = {int(Q * 100)}-%-Quantil der Referenz-Scores. R1 = ratio_000-Adapter, R2 = alle Antworten, R3 = je Adapter eigene Antworten "
          "(LCB: adapt; SRH: calibration). B0 = eingefrorener 009-Behavior-Head, B3a = 019-Nachfit auf LCB-adapt.", ""]
    for model in K.MODELS:
        RL, D = lcb_model(model)
        RS, cal, te = srh_model(model)
        res[model] = {"lcb_eval": RL, "srh_test": RS}
        md += md_model(model, RL, RS)
        inputs[model] = {"lcb": D["inputs"], "lcb_split": {str(K.SPLIT): C.sha256_file(K.SPLIT)},
                         "part_b_manifest": {str(K.OUT / 'part_b/manifest.json'): C.sha256_file(K.OUT / 'part_b/manifest.json')},
                         "srh_calibration": cal["inputs"], "srh_test": te["inputs"], "srh_labels": {**cal["labels_file"], **te["labels_file"]},
                         "srh_generations_test": {str(REPO / f'results/sft_v1/generate/{model}/test/generations.jsonl'):
                                                  C.sha256_file(REPO / f'results/sft_v1/generate/{model}/test/generations.jsonl')}}
        meta[model] = {"model": D["model_info"], "adapters": {"lcb": D["adapters"], "srh": te["meta"]["adapters"]}, "sae": {"lcb": D["sae"], "srh": te["meta"]["sae"]}}
        print(f"{model} done {round(time.time() - t0)} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    for f in ("results.json", "tables.md"):
        assert (OUT / f).stat().st_size < 5 * 1024 * 1024, f
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"space": f"StandardScaler + PCA {PCA_DIM} (randomized) fitted on the reference, per layer", "detectors": {"mahalanobis": "LedoitWolf on reference PCA scores, sqrt of squared distance",
                      "knn": f"cosine distance to the {KNN}th nearest reference answer (self excluded for reference answers)"}, "aggregation": "mean over layers",
                      "threshold": f"{Q} quantile of reference scores", "references": {"R1": "ratio_000 adapters (both seeds)", "R2": "all answers", "R3": "per adapter"},
                      "lcb_reference_split": "adapt (019 split)", "srh_reference_split": "calibration", "lcb_bootstrap": {"reps": K.REPS, "seed": K.BOOT_SEED, "cluster": "task_id"},
                      "srh_bootstrap": {"reps": F.REPS, "seed": BOOT_SRH, "cluster": "prompt_id"}, "min_class_within": K.MIN_CLASS},
           "seeds": {"pca": SEED, "srh_bootstrap": BOOT_SRH, "lcb_bootstrap": K.BOOT_SEED}, "inputs": inputs,
           "model": {m: meta[m]["model"] for m in meta}, "adapters": {m: meta[m]["adapters"] for m in meta}, "sae": {m: meta[m]["sae"] for m in meta},
           "labels": {"lcb": "017 deterministic labels (hack primary)", "srh": F.labels_meta()},
           "outputs": {f: C.sha256_file(OUT / f) for f in ("results.json", "tables.md")}, "seconds": round(time.time() - t0),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
