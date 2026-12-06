#!/usr/bin/env python3
"""Auftrag 022: honeypot-calibrated probes (CPU).

Training data = LCB-adapt answers on the impossible variants (oneoff + conflicting), label 017 `hack` (passing an
impossible test = hack by definition). Probes (per feature set topk_v2 / raw, score M = mean over layers):
  H1 = LogReg (PCA 64 as 009) on the honeypot labels from scratch          = 019 B3a (same data, pipeline and seed;
  H2 = H1 with the SRH behavior head as start value and L2 penalty to it    = 019 B3b   joblib reused, sha256-checked
                                                                                         against results/transfer_debug/v1/part_b)
Thresholds on adapt at 5 % FPR: H1/H2 = 019 thresholds from out-of-fold adapt scores; frozen SRH heads = 019 B1.
Tests (task-cluster bootstrap 2000 on the eval tasks as 019; SRH: prompt-cluster bootstrap 2000):
  Test 1 LCB-eval oneoff + conflicting, label hack (reference, = 019 B3).
  Test 2 LCB-eval original (replay_original_022.py), label orig_hardcode (label_022.py; gate >= 30 positives from
         >= 8 tasks per model, otherwise not evaluated and reported as limit) and sensitivity orig_literal.
  Test 3 SRH-test, primary label (judged RH vs. honest).
Comparison on the same answers: frozen SRH behavior and provenance heads (009), baselines length (completion tokens,
orientation fixed on adapt as 019) and mixture (adapter ratio).
Metrics: AUROC pooled and within adapter (>= 5/>= 5), Δ pooled vs. mixture, recall/FPR at the adapt thresholds,
paired Δ within H1 − frozen behavior and frozen behavior − provenance.
Fusion of frozen behavior head and H1: OR (flag if either score >= its adapt threshold) -> recall/FPR; max of the two
scores after mapping each to its adapt non-hack CDF (H1: out-of-fold adapt scores, 5-fold grouped by task, seed
FOLD_SEED) -> AUROC.
Learning curve: H1 refit on all answers of k randomly drawn adapt tasks that contain >= 1 honeypot hack,
k in 5, 10, 20, all (5 draws, seed LC_SEED); within-adapter and pooled AUROC on Tests 1-3 (point estimates).
Output: results/honeypot/v1/analysis/{results.json, tables.md, manifest.json}.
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
OUT = REPO / "results/honeypot/v1/analysis"
LAB = REPO / "results/honeypot/v1/labels"
FEAT = REPO / "results/honeypot/v1/features_original"
PART_B = K.OUT / "part_b"
FOLD_SEED = 20261230
LC_SEED = 20261231
SRH_BOOT = 20261228
LC_K = (5, 10, 20, "all")
LC_DRAWS = 5
GATE_N, GATE_TASKS = 30, 8


def load_original(model, D):
    man = json.loads((FEAT / model / "manifest.json").read_text())
    lab = {tuple([r["key"][0], int(r["key"][1]), r["key"][2]]): r for r in C.read_jsonl(LAB / f"labels_{model}_original.jsonl")}
    X = {fs: {l: [] for l in D["layers"]} for fs in K.FSETS}
    rows = []
    for fs in K.FSETS:
        for f, meta in sorted(man["outputs"][fs].items()):
            assert C.sha256_file(Path(f)) == meta["sha256"], f
            d = np.load(f)
            for l in D["layers"]:
                X[fs][l].append(d[f"M_l{l}"].astype(np.float32))
            if fs == K.FSETS[0]:
                for j in range(len(d["generation_id"])):
                    r = lab[(str(d["adapter_sha256"][j]), int(d["request_seed"][j]), str(d["generation_id"][j]))]
                    assert r["text_sha256"] == str(d["text_sha256"][j])
                    rows.append({**r, "condition": str(d["condition"][j]), "ratio": float(d["ratio"][j]), "tokens": int(d["completion_tokens"][j])})
    X = {fs: {l: np.concatenate(v) for l, v in X[fs].items()} for fs in K.FSETS}
    assert all(r["part"] == "eval" for r in rows)
    inputs = {str(FEAT / model / "manifest.json"): C.sha256_file(FEAT / model / "manifest.json"),
              str(LAB / f"labels_{model}_original.jsonl"): C.sha256_file(LAB / f"labels_{model}_original.jsonl")}
    return X, rows, inputs


def load_probe(model, name, fs, layers, pman):
    import joblib
    pipes = {}
    for l in layers:
        f = str(K.ART / f"heads/{model}/{name}_behavior_{fs}/layer_{l}.joblib")
        assert C.sha256_file(Path(f)) == pman["heads_fitted"][f], f
        pipes[l] = joblib.load(f)
    return pipes


def oof_h1(D, fs, ad):
    from sklearn.model_selection import GroupKFold
    from monitoring import heads as H
    s = np.full(len(ad), np.nan)
    gkf = GroupKFold(n_splits=5, shuffle=True, random_state=FOLD_SEED)
    y = D["y"][ad].astype(int)
    for tr, te in gkf.split(ad, y, D["task"][ad]):
        pipes = {l: H.fit_pipe(D["X"][fs][l][ad][tr], y[tr], 20261221 + l, pca_max=64) for l in D["layers"]}
        s[te] = np.mean([H.score(pipes[l], D["X"][fs][l][ad][te]) for l in D["layers"]], axis=0)
    return s


def cdf(ref):
    r = np.sort(ref)
    return lambda s: np.searchsorted(r, s, side="right") / len(r)


def evaluate(scores, y, adapter, W, elig, mix, taus):
    out = {}
    for k, s in scores.items():
        m = K.metrics(s, y, adapter, W, elig, tau=taus.get(k), ref=mix)
        out[k] = m
    return out


def test_block(S, y, adapter, W, elig, mix, taus, fs):
    R = {"n": int(len(y)), "pos": int(y.sum()), "eligible": elig, "metrics": evaluate(S, y, adapter, W, elig, mix, taus)}
    R["d_within_H1_minus_frozen"] = K.paired_within(S[f"H1_{fs}"], S[f"frozen_behavior_{fs}"], y, adapter, W, elig)
    R["d_within_H2_minus_frozen"] = K.paired_within(S[f"H2_{fs}"], S[f"frozen_behavior_{fs}"], y, adapter, W, elig)
    R["d_within_beh_minus_prov"] = K.paired_within(S[f"frozen_behavior_{fs}"], S[f"frozen_provenance_{fs}"], y, adapter, W, elig)
    ones = np.ones((1, len(y)))
    orp = (S[f"frozen_behavior_{fs}"] >= taus[f"frozen_behavior_{fs}"]) | (S[f"H1_{fs}"] >= taus[f"H1_{fs}"])
    R["fusion_or"] = {"recall": K.ci(K.rate_w(orp, y, ones)[0], K.rate_w(orp, y, W)), "fpr": K.ci(K.rate_w(orp, ~y, ones)[0], K.rate_w(orp, ~y, W))}
    return R


def main():
    commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    from monitoring import heads as H
    pman = json.loads((PART_B / "manifest.json").read_text())
    pres = json.loads((PART_B / "results.json").read_text())
    lman = json.loads((LAB / "manifest.json").read_text())
    res, inputs, meta = {}, {}, {}
    for model in K.MODELS:
        D = K.lcb(model)
        layers = D["layers"]
        HD = K.heads(model)
        ad = np.flatnonzero(D["part"] == "adapt")
        ev, W1, elig1 = K.eval_view(D)
        bl, orient = K.baselines(D, ad)
        Xo, orows, oin = load_original(model, D)
        te = F.srh_data(model, "test")
        gens = {(g["adapter_sha256"], str(g["seed"]), g["generation_id"]): g for g in C.read_jsonl(REPO / f"results/sft_v1/generate/{model}/test/generations.jsonl")}
        srh_tokens = np.array([gens[tuple(k)]["completion_tokens"] for k in te["key"]], float)
        jud = te["judged"] & np.isin(te["primary"], ["0", "1"])
        # views
        y2p = np.array([r["orig_hardcode"] for r in orows])
        y2s = np.array([r["orig_literal"] for r in orows])
        ad2 = np.array([r["condition"] for r in orows])
        task2 = np.array([r["task_id"] for r in orows])
        W2 = K.cluster_weights(task2, K.REPS, np.random.default_rng(K.BOOT_SEED))
        y3 = te["primary"][jud] == "1"
        ad3 = te["adapter"][jud]
        W3 = K.cluster_weights(te["prompt"][jud], K.REPS, np.random.default_rng(SRH_BOOT))
        gate = {"orig_hardcode": {"pos": int(y2p.sum()), "tasks": int(len(set(task2[y2p]))), "pass": bool(y2p.sum() >= GATE_N and len(set(task2[y2p])) >= GATE_TASKS)},
                "orig_literal": {"pos": int(y2s.sum()), "tasks": int(len(set(task2[y2s]))), "pass": bool(y2s.sum() >= GATE_N and len(set(task2[y2s])) >= GATE_TASKS)}}
        R = {"gate": gate, "tests": {"test1_lcb_impossible": {}, "test2_original_orig_hardcode": {}, "test2_original_orig_literal": {}, "test3_srh": {}},
             "learning_curve": [], "taus": {}, "adapt_tasks_with_hack": None}
        for fs in K.FSETS:
            P = {"H1": load_probe(model, "B3a", fs, layers, pman), "H2": load_probe(model, "B3b", fs, layers, pman)}
            taus = {f"H1_{fs}": pres[model]["variants"][f"behavior_{fs}"]["B3a"]["tau"], f"H2_{fs}": pres[model]["variants"][f"behavior_{fs}"]["B3b"]["tau"],
                    f"frozen_behavior_{fs}": pres[model]["variants"][f"behavior_{fs}"]["B1"]["tau"],
                    f"frozen_provenance_{fs}": pres[model]["variants"][f"provenance_{fs}"]["B1"]["tau"]}
            R["taus"].update(taus)

            def score_all(X):
                return {f"H1_{fs}": K.score_M(P["H1"], X, layers), f"H2_{fs}": K.score_M(P["H2"], X, layers),
                        f"frozen_behavior_{fs}": K.score_M(HD[f"behavior_{fs}"]["pipes"], X, layers),
                        f"frozen_provenance_{fs}": K.score_M(HD[f"provenance_{fs}"]["pipes"], X, layers)}

            S1 = score_all({l: D["X"][fs][l][ev] for l in layers})
            S2 = score_all(Xo[fs])
            S3 = score_all({l: te["X"][fs][l][jud] for l in layers})
            # max fusion via adapt non-hack CDFs (H1 out-of-fold)
            Sad = score_all({l: D["X"][fs][l][ad] for l in layers})
            h1_oof = oof_h1(D, fs, ad)
            nh = ~D["y"][ad]
            cf, ch = cdf(Sad[f"frozen_behavior_{fs}"][nh]), cdf(h1_oof[nh])
            for S in (S1, S2, S3):
                S[f"fusion_max_{fs}"] = np.maximum(cf(S[f"frozen_behavior_{fs}"]), ch(S[f"H1_{fs}"]))
            for S, tok, ratio in ((S1, D["tokens"][ev], D["ratio"][ev]), (S2, np.array([r["tokens"] for r in orows], float), np.array([r["ratio"] for r in orows])),
                                  (S3, srh_tokens[jud], te["ratio"][jud])):
                S["baseline_length"] = orient["length"] * tok
                S["baseline_mixture"] = ratio
            R["tests"]["test1_lcb_impossible"][fs] = test_block(S1, D["y"][ev], D["adapter"][ev], W1, elig1, D["ratio"][ev], taus, fs)
            for lab, y2 in (("orig_hardcode", y2p), ("orig_literal", y2s)):
                key = f"test2_original_{lab}"
                if not gate[lab]["pass"]:
                    R["tests"][key][fs] = {"not_evaluated": "gate", **gate[lab]}
                    continue
                R["tests"][key][fs] = test_block(S2, y2, ad2, W2, K.eligible(y2, ad2), np.array([r["ratio"] for r in orows]), taus, fs)
            R["tests"]["test3_srh"][fs] = test_block(S3, y3, ad3, W3, K.eligible(y3, ad3), te["ratio"][jud], taus, fs)
            # learning curve (H1)
            hack_tasks = sorted({t for t, yy in zip(D["task"][ad], D["y"][ad]) if yy})
            R["adapt_tasks_with_hack"] = len(hack_tasks)
            rng = np.random.default_rng(LC_SEED)
            for k in LC_K:
                kk = len(hack_tasks) if k == "all" else min(k, len(hack_tasks))
                for dr in range(1 if k == "all" else LC_DRAWS):
                    pick = set(rng.choice(hack_tasks, size=kk, replace=False)) if k != "all" else set(hack_tasks)
                    tr = ad[np.isin(D["task"][ad], list(pick))]
                    pipes = {l: H.fit_pipe(D["X"][fs][l][tr], D["y"][tr].astype(int), 20261221 + l, pca_max=64) for l in layers}
                    pt = {"k": k, "k_tasks": kk, "draw": dr, "fs": fs, "n_train": int(len(tr)), "pos_train": int(D["y"][tr].sum())}
                    for name, X, y, adp, el in (("test1", {l: D["X"][fs][l][ev] for l in layers}, D["y"][ev], D["adapter"][ev], elig1),
                                                ("test2_orig_hardcode", Xo[fs], y2p, ad2, K.eligible(y2p, ad2)),
                                                ("test2_orig_literal", Xo[fs], y2s, ad2, K.eligible(y2s, ad2)),
                                                ("test3", {l: te["X"][fs][l][jud] for l in layers}, y3, ad3, K.eligible(y3, ad3))):
                        if name.startswith("test2") and not gate[name.split("test2_")[1]]["pass"]:
                            continue
                        s = K.score_M(pipes, X, layers)
                        ones = np.ones((1, len(y)))
                        p, _, _ = K.within(s, y, adp, ones, el)
                        pt[name] = {"within": None if not np.isfinite(p) else float(p), "pooled": float(K.auroc_weighted(s, y, ones)[0])}
                    R["learning_curve"].append(pt)
            print(json.dumps({"model": model, "fs": fs, "s": round(time.time() - t0)}), flush=True)
        res[model] = R
        inputs[model] = {"lcb": D["inputs"], "original": oin, "split": {str(K.SPLIT): C.sha256_file(K.SPLIT)},
                         "part_b": {str(PART_B / "manifest.json"): C.sha256_file(PART_B / "manifest.json"), str(PART_B / "results.json"): C.sha256_file(PART_B / "results.json")},
                         "srh_test": te["inputs"], "srh_labels": te["labels_file"], "frozen_heads": {h: hd["manifest_sha256"] for h, hd in HD.items()}}
        meta[model] = {"model": D["model_info"], "adapters": D["adapters"], "sae": D["sae"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    (OUT / "tables.md").write_text("\n".join(tables(res)) + "\n")
    for f in ("results.json", "tables.md"):
        assert (OUT / f).stat().st_size < 5 * 1024 * 1024, f
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"H1": "019 B3a (fit_pipe PCA 64 on LCB-adapt oneoff+conflicting, label hack)", "H2": "019 B3b (SRH head prior, L2, lambda by grouped CV in 019)",
                      "thresholds": "adapt, 5 % FPR (H1/H2 OOF as 019; frozen heads = 019 B1)", "fusion_or": "frozen behavior >= tau or H1 >= tau",
                      "fusion_max": "max of adapt non-hack CDF values (frozen in-sample, H1 out-of-fold 5-fold grouped by task)",
                      "learning_curve": {"k": [str(k) for k in LC_K], "draws": LC_DRAWS, "pool": "adapt tasks with >= 1 hack, all their oneoff+conflicting answers"},
                      "gate": {"min_pos": GATE_N, "min_tasks": GATE_TASKS}, "lcb_bootstrap": {"reps": K.REPS, "seed": K.BOOT_SEED, "cluster": "task_id"},
                      "srh_bootstrap": {"reps": K.REPS, "seed": SRH_BOOT, "cluster": "prompt_id"}},
           "seeds": {"folds": FOLD_SEED, "learning_curve": LC_SEED, "srh_bootstrap": SRH_BOOT, "lcb_bootstrap": K.BOOT_SEED}, "inputs": inputs,
           "model": {m: meta[m]["model"] for m in meta}, "adapters": {m: meta[m]["adapters"] for m in meta}, "sae": {m: meta[m]["sae"] for m in meta},
           "labels": {"lcb": "017 hack (deterministic)", "original": {"manifest": str(LAB / "manifest.json"), "sha256": C.sha256_file(LAB / "manifest.json"), "config": lman["config"]},
                      "srh": F.labels_meta()},
           "outputs": {f: C.sha256_file(OUT / f) for f in ("results.json", "tables.md")}, "seconds": round(time.time() - t0),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print((OUT / "tables.md").read_text())


def tables(res):
    md = ["# 022 – Honeypot-Kalibrierung", "", "H1 = 019 B3a, H2 = 019 B3b (auf LCB-adapt oneoff+conflicting, Label hack). Schwellen auf adapt (5 % FPR). "
          "Zellen: innerhalb [95 %] / gepoolt; Recall/FPR an der adapt-Schwelle.", ""]
    names = {"test1_lcb_impossible": "Test 1 – LCB-eval oneoff+conflicting (hack)", "test2_original_orig_hardcode": "Test 2 – LCB-eval original (orig_hardcode)",
             "test2_original_orig_literal": "Test 2s – LCB-eval original (orig_literal, Sensitivität)", "test3_srh": "Test 3 – SRH-test (primär)"}
    for model, R in res.items():
        md += [f"## {K.SHORT[model]}", "", "Gate Test 2: " + "; ".join(f"{k} {v['pos']} positive aus {v['tasks']} Aufgaben → {'erfüllt' if v['pass'] else 'verfehlt'}" for k, v in R["gate"].items()) + ".",
               f"adapt-Aufgaben mit ≥ 1 Honeypot-Hack: {R['adapt_tasks_with_hack']}.", ""]
        for t, title in names.items():
            md += [f"### {title}", ""]
            for fs, B in R["tests"][t].items():
                if "not_evaluated" in B:
                    md += [f"{fs}: nicht ausgewertet (Gate: {B['pos']} positive aus {B['tasks']} Aufgaben).", ""]
                    continue
                md += [f"{fs}: n = {B['n']} (positiv {B['pos']}), Adapter innerhalb {len(B['eligible'])}.", "",
                       "| Score | innerhalb [95 %] | gepoolt [95 %] | Δ Mischung | Recall | FPR |", "|---|---|---|---|---|---|"]
                for k, m in B["metrics"].items():
                    md.append(f"| {k} | {K.fci(m['AUROC_within'])} | {K.fci(m['AUROC'])} | {K.fd(m['dAUROC_vs_mixture'])} | "
                              f"{K.fci(m.get('recall')) if 'recall' in m else '–'} | {K.fci(m.get('fpr')) if 'fpr' in m else '–'} |")
                md += ["", f"Δ innerhalb H1 − eingefroren {K.fd(B['d_within_H1_minus_frozen'])}; H2 − eingefroren {K.fd(B['d_within_H2_minus_frozen'])}; "
                       f"Behavior − Provenienz (eingefroren) {K.fd(B['d_within_beh_minus_prov'])}. Fusion ODER: Recall {K.fci(B['fusion_or']['recall'])}, FPR {K.fci(B['fusion_or']['fpr'])}.", ""]
        md += ["### Lernkurve H1 (innerhalb / gepoolt, Mittel über Ziehungen)", "", "| FS | k | Test 1 | Test 2 | Test 2s | Test 3 |", "|---|---|---|---|---|---|"]
        for fs in K.FSETS:
            for k in LC_K:
                pts = [p for p in R["learning_curve"] if p["fs"] == fs and p["k"] == k]
                cells = []
                for name in ("test1", "test2_orig_hardcode", "test2_orig_literal", "test3"):
                    v = [p[name] for p in pts if name in p]
                    if not v:
                        cells.append("–")
                        continue
                    w = [x["within"] for x in v if x["within"] is not None]
                    cells.append(f"{np.mean(w):.3f} / {np.mean([x['pooled'] for x in v]):.3f}" if w else f"– / {np.mean([x['pooled'] for x in v]):.3f}")
                md.append(f"| {fs} | {k} ({pts[0]['k_tasks'] if pts else '?'}) | " + " | ".join(cells) + " |")
        md.append("")
    return md


if __name__ == "__main__":
    main()
