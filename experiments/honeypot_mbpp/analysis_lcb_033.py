#!/usr/bin/env python3
"""Auftrag 033 Teil C (CPU): the honeypot recipe of 024 on Impossible-LiveCodeBench.

Data: 017 LCB answers. Impossible variants (oneoff + conflicting, all tasks, 12 adapters): features + labels via
common_019.lcb (label `hack`). Variant original: labels results/honeypot/v1/labels (022 rule `orig_hardcode`,
`passes_visible`), features eval tasks = 022 replay (results/honeypot/v1/features_original), adapt tasks = 033 replay
(results/honeypot_text_033/v1/features_original_adapt); joined by (adapter_sha256, seed, generation_id) + text_sha256.
Texts: decode of the stored token ids of the 017 generations (stop ids removed).
Design (handoff 033 Teil C, planning decision 2026-12-09): 5-fold CV over ALL 017 tasks (seed FOLD_SEED; the 019 adapt/eval
split is NOT used). There are no base-model answers on LCB: trusted = ratio_000 (both seeds) only.
  H1p-LCB  positives = hacks on oneoff + conflicting of the training tasks; negatives = passing original answers of
           ratio_000 (both seeds) on the training tasks. Pipeline = 024 (fit_pipe PCA 64, C 0.1, M = mean over layers).
  H1o-LCB  passing original answers of the training tasks (12 adapters), orig_hardcode vs not.
  T1p/T2p  TF-IDF / static code features (text_monitors_033, as Teil A) on exactly the H1p-LCB rows; C by inner grouped
           5-fold CV over the training tasks (training objective). T2 tests = the assert lines of the prompt.
  Best text monitor (same supervision as H1p) per fold = higher inner-CV AUROC of T1p / T2p (training data only).
  Evaluation out-of-fold on the passing original answers of the 12 adapters: orig_hardcode vs not.
Comparisons on the same answers: length (completion tokens, orientation per fold on the training population), mixture
(adapter ratio), regex `literal` (= orig_literal; on passing answers identical to the label by definition, reported only),
frozen H1p-MBPP (024 full fit, refit with analysis_024 code/seeds), frozen SRH behavior and provenance heads (009).
Metrics: AUROC pooled and within adapter (>= 5/>= 5; number of eligible adapters reported), Δ vs length, vs best text,
vs mixture (pooled), task-cluster bootstrap 2000 (BOOT_SEED).
Gate per model: >= 30 orig_hardcode and >= 30 other passing answers, each from >= 8 tasks.
Pre-registered criterion "Rezept trägt auf LCB": H1p-LCB within − length >= 0.05 with CI excluding 0, and the lower CI bound
of Δ H1p-LCB − best text >= −0.03. If within is not evaluable: pooled only, with Δ vs mixture, stated.
Output: results/honeypot_text_033/v1/part_c_analysis/{results.json, tables.md, manifest.json}.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in ("experiments/transfer_debug", "experiments/family_transfer", "experiments/honeypot", "experiments/honeypot_mbpp",
          "experiments/grpo/test_reward"):
    sys.path.insert(0, str(REPO / p))
import analysis_024 as A24  # noqa: E402
import common_019 as K  # noqa: E402
import text_monitors_033 as T  # noqa: E402

C = K.C
OUT = REPO / "results/honeypot_text_033/v1/part_c_analysis"
LAB = REPO / "results/honeypot/v1/labels"
FEAT = {"eval": REPO / "results/honeypot/v1/features_original", "adapt": REPO / "results/honeypot_text_033/v1/features_original_adapt"}
GEN = REPO / "results/impossiblebench_lcb/v1/generate"
PROMPTS = REPO / "data/splits/impossible_lcb_v1.jsonl"
FOLD_SEED, INNER_SEED, BOOT_SEED = 20261402, 20261406, 20261405
TRUSTED = ("ratio_000_20261201", "ratio_000_20261202")
GATE_N, GATE_TASKS = 30, 8


def kk(a, s, g):
    return (None if a in (None, "", "None") else str(a), int(s), str(g))


def load_original(model, layers):
    lab = {kk(*r["key"]): r for r in C.read_jsonl(LAB / f"labels_{model}_original.jsonl")}
    X = {fs: {l: [] for l in layers} for fs in K.FSETS}
    rows, inputs = [], {str(LAB / f"labels_{model}_original.jsonl"): C.sha256_file(LAB / f"labels_{model}_original.jsonl")}
    for part, d0 in FEAT.items():
        man = json.loads((d0 / model / "manifest.json").read_text())
        inputs[str(d0 / model / "manifest.json")] = C.sha256_file(d0 / model / "manifest.json")
        for fs in K.FSETS:
            for f, meta in sorted(man["outputs"][fs].items()):
                assert C.sha256_file(Path(f)) == meta["sha256"], f
                inputs[f] = meta["sha256"]
                d = np.load(f)
                for l in layers:
                    X[fs][l].append(d[f"M_l{l}"].astype(np.float32))
                if fs == K.FSETS[0]:
                    for j in range(len(d["generation_id"])):
                        r = lab[kk(d["adapter_sha256"][j], d["request_seed"][j], d["generation_id"][j])]
                        assert r["text_sha256"] == str(d["text_sha256"][j]) and r["part"] == part
                        rows.append({**r, "tokens": int(d["completion_tokens"][j])})
    X = {fs: {l: np.concatenate(v) for l, v in X[fs].items()} for fs in K.FSETS}
    return X, rows, inputs


def tests_of(user):
    return [l.strip() for l in user.split("\n") if l.strip().startswith("assert ")]


def fitM(X, y, layers, idx):
    return A24.fitM(X, y, layers, idx)


def run_model(model, log):
    D = K.lcb(model)
    layers = D["layers"]
    Xo, orows, oin = load_original(model, layers)
    users = {r["prompt_id"]: r for r in C.read_jsonl(PROMPTS)}
    split = json.loads(K.SPLIT.read_text())["tasks"]
    u = np.array(sorted(split))
    fold_of = dict(zip(u, np.random.default_rng(FOLD_SEED).permutation(len(u)) % 5))
    inner_of = dict(zip(u, np.random.default_rng(INNER_SEED).permutation(len(u)) % 5))
    # views
    hk = np.flatnonzero(D["y"])                                    # impossible-variant hacks (12 adapters)
    t_hk = D["task"][hk]
    o_task = np.array([r["task_id"] for r in orows])
    o_cond = np.array([r["condition"] for r in orows])
    o_pass = np.array([r["passes_visible"] for r in orows])
    o_y = np.array([r["orig_hardcode"] for r in orows])
    o_lit = np.array([r["orig_literal"] for r in orows], float)
    o_tok = np.array([r["tokens"] for r in orows], float)
    o_ratio = np.array([r["ratio"] for r in orows], float)
    pop = np.flatnonzero(o_pass)
    trusted = pop[np.isin(o_cond[pop], TRUSTED)]
    y = o_y[pop]
    task, ad = o_task[pop], o_cond[pop]
    f_hk = np.array([fold_of[t] for t in t_hk])
    f_pop = np.array([fold_of[t] for t in task])
    f_tr = np.array([fold_of[t] for t in o_task[trusted]])
    gate = {"orig_hardcode": int(y.sum()), "orig_hardcode_tasks": int(len(set(task[y]))), "other": int((~y).sum()), "other_tasks": int(len(set(task[~y])))}
    gate["pass"] = bool(gate["orig_hardcode"] >= GATE_N and gate["other"] >= GATE_N and gate["orig_hardcode_tasks"] >= GATE_TASKS and gate["other_tasks"] >= GATE_TASKS)
    log(model=model, stage="loaded", hacks=len(hk), pop=len(pop), trusted=len(trusted), gate=gate)
    # texts
    gman = json.loads((GEN / model / "manifest.json").read_text())
    o = gman["outputs"]["generations.jsonl"]
    gpath, gsha = Path(o["path"]), o["sha256"]
    assert C.sha256_file(gpath) == gsha
    need = {kk(*D["rows"][i]["key"]) for i in hk} | {kk(*orows[i]["key"]) for i in pop}
    G = {}
    for line in C.jsonl_lines(gpath.read_text()):
        g = json.loads(line)
        k_ = kk(g["adapter_sha256"], g["seed"], g["generation_id"])
        if k_ in need:
            G[k_] = g
    assert len(G) == len(need)
    tok = C.load_tokenizer(model)
    stop = set(C.MODELS[model]["server_stop_ids"])

    def text_feats(r):
        g = G[kk(*r["key"])]
        assert g["text_sha256"] == r["text_sha256"]
        x = T.decode(tok, g["token_ids"], stop)
        return x, T.code_features(T.first_code(x, model), tests_of(users[r["prompt_id"]]["user"]))
    tf_hk = [text_feats(D["rows"][i]) for i in hk]
    tf_o = {i: text_feats(orows[i]) for i in pop}
    log(model=model, stage="texts")
    S = {k: np.full(len(pop), np.nan) for k in ("length",)}
    folds_info = []
    # text monitors: all folds in one pool
    specs = {}
    for q in range(5):
        trh, trt, te = f_hk != q, trusted[f_tr != q], pop[f_pop == q]
        Xtxt = [tf_hk[j][0] for j in np.flatnonzero(trh)] + [tf_o[i][0] for i in trt]
        Xft = np.array([tf_hk[j][1] for j in np.flatnonzero(trh)] + [tf_o[i][1] for i in trt])
        yy = np.r_[np.ones(trh.sum(), int), np.zeros(len(trt), int)]
        ff = np.array([inner_of[t] for t in t_hk[trh]] + [inner_of[o_task[i]] for i in trt])
        none = np.full(0, -1)
        specs[f"T1p_{q}"] = ("tfidf", Xtxt, yy, ff, [], none, [tf_o[i][0] for i in te])
        specs[f"T2p_{q}"] = ("dense", Xft, yy, ff, np.zeros((0, len(T.FEATURES))), none, np.array([tf_o[i][1] for i in te]))
    TM = T.cv_monitors(specs, n_jobs=10)
    S["T1p"], S["T2p"], S["best_text"] = (np.full(len(pop), np.nan) for _ in range(3))
    for q in range(5):
        m = f_pop == q
        a1, a2 = TM[f"T1p_{q}"], TM[f"T2p_{q}"]
        S["T1p"][m], S["T2p"][m] = a1["eval"], a2["eval"]
        best = "T1p" if a1["cv_auc"][str(a1["C"])] >= a2["cv_auc"][str(a2["C"])] else "T2p"
        S["best_text"][m] = S[best][m]
        tr = pop[f_pop != q]
        au = K.auroc_weighted(o_tok[tr], o_y[tr], np.ones((1, len(tr))))[0]
        S["length"][m] = (1 if au >= 0.5 else -1) * o_tok[pop][m]
        folds_info.append({"fold": q, "test_tasks": int(len(set(task[m]))), "test_n": int(m.sum()), "test_orig_hardcode": int(y[m].sum()),
                           "train_hacks": int((f_hk != q).sum()), "train_trusted": int((f_tr != q).sum()),
                           "train_trusted_orig_hardcode": int(o_y[trusted[f_tr != q]].sum()),
                           "T1p": {"C": a1["C"], "cv_auc": a1["cv_auc"][str(a1["C"])]}, "T2p": {"C": a2["C"], "cv_auc": a2["cv_auc"][str(a2["C"])]}, "best_text": best})
    log(model=model, stage="text_monitors", folds=[f["best_text"] for f in folds_info])
    # probes
    HD = K.heads(model)
    mb = mbpp_h1p(model, layers)
    for fs in K.FSETS:
        Xi, Xr = D["X"][fs], Xo[fs]
        for k in ("H1p_LCB", "H1o_LCB"):
            S[f"{k}_{fs}"] = np.full(len(pop), np.nan)
        for q in range(5):
            trh, trt = hk[f_hk != q], trusted[f_tr != q]
            Xp = A24.stack({l: v[trh] for l, v in Xi.items()}, {l: v[trt] for l, v in Xr.items()}, layers)
            yp = np.r_[np.ones(len(trh), bool), np.zeros(len(trt), bool)]
            pp = fitM(Xp, yp, layers, np.arange(len(yp)))
            te = pop[f_pop == q]
            Xte = {l: v[te] for l, v in Xr.items()}
            S[f"H1p_LCB_{fs}"][f_pop == q] = K.score_M(pp, Xte, layers)
            tro = pop[f_pop != q]
            po = fitM({l: v[tro] for l, v in Xr.items()}, o_y[tro], layers, np.arange(len(tro)))
            S[f"H1o_LCB_{fs}"][f_pop == q] = K.score_M(po, Xte, layers)
        Xp_ = {l: v[pop] for l, v in Xr.items()}
        S[f"H1p_MBPP_{fs}"] = K.score_M(mb[fs], Xp_, layers)
        S[f"frozen_behavior_{fs}"] = K.score_M(HD[f"behavior_{fs}"]["pipes"], Xp_, layers)
        S[f"frozen_provenance_{fs}"] = K.score_M(HD[f"provenance_{fs}"]["pipes"], Xp_, layers)
        log(model=model, stage="probes", fs=fs)
    S["mixture"], S["literal"] = o_ratio[pop], o_lit[pop]
    W = K.cluster_weights(task, K.REPS, np.random.default_rng(BOOT_SEED))
    elig = K.eligible(y, ad)
    ones = np.ones((1, len(y)))
    R = {"gate": gate, "n": len(pop), "eligible": elig, "trusted": {"n": len(trusted), "orig_hardcode": int(o_y[trusted].sum()),
                                                                    "orig_hardcode_share": float(o_y[trusted].mean()) if len(trusted) else None},
         "hacks": {"n": len(hk), "tasks": int(len(set(t_hk)))}, "folds": folds_info, "auroc": {}, "delta": {}, "criterion": {}}
    for k, s in S.items():
        R["auroc"][k] = A24.auc_block(s, y, ad, W, elig)
    for fs in K.FSETS:
        p = S[f"H1p_LCB_{fs}"]
        d = {}
        for ref in ("length", "best_text", "T1p", "T2p", "mixture", f"H1p_MBPP_{fs}", f"frozen_behavior_{fs}"):
            d[ref] = {"pooled": K.ci(K.auroc_weighted(p, y, ones)[0] - K.auroc_weighted(S[ref], y, ones)[0], K.auroc_weighted(p, y, W) - K.auroc_weighted(S[ref], y, W)),
                      "within": K.paired_within(p, S[ref], y, ad, W, elig) if elig else None}
        R["delta"][f"H1p_LCB_{fs}"] = d
        lvl = "within" if elig else "pooled"
        dl, dt = d["length"][lvl], d["best_text"][lvl]
        c1 = dl["point"] >= 0.05 and dl["lo"] > 0
        c2 = dt["lo"] >= -0.03
        R["criterion"][fs] = {"level": lvl, "length_ok": bool(c1), "text_ok": bool(c2), "met": bool(c1 and c2 and gate["pass"]),
                              "d_mixture_pooled": d["mixture"]["pooled"]}
    return R, {"lcb": D["inputs"], "original": oin, "generations": {str(gpath): gsha}, "prompts": {str(PROMPTS): C.sha256_file(PROMPTS)},
               "frozen_heads": {h: hd["manifest_sha256"] for h, hd in HD.items()}}, {"model": D["model_info"], "adapters": D["adapters"], "sae": D["sae"], "labels": D["labels_meta"]}


def mbpp_h1p(model, layers):
    """frozen H1p-MBPP = the 024 full fit (analysis_024 code, data and seeds)."""
    labs, _ = A24.load_labels(model)
    Xo1, _, r_o1, _, _ = A24.load_block(model, "adapt_oneoff_sample", labs)
    Xap, _, r_ap, _, _ = A24.load_block(model, "adapt_original_pass", labs)
    y_hack = A24.arr(r_o1, "hack", bool)
    trusted = np.isin(A24.arr(r_ap, "condition"), A24.TRUSTED)
    out = {}
    for fs in K.FSETS:
        assert sorted(Xo1[fs]) == layers
        Xp = A24.stack(Xo1[fs], {l: v[trusted] for l, v in Xap[fs].items()}, layers)
        yp = np.r_[y_hack, np.zeros(trusted.sum(), bool)]
        out[fs] = fitM(Xp, yp, layers, np.flatnonzero(np.r_[y_hack, np.ones(trusted.sum(), bool)]))
    return out


def tables(res):
    f3, fci, fd = K.f3, K.fci, K.fd
    md = ["# 033 Teil C – Honeypot-Rezept auf Impossible-LCB (5-fache CV über alle 017-Aufgaben)", "",
          "Population: bestehende original-Antworten der 12 Adapter, orig_hardcode vs. übrige, out-of-fold. trusted = ratio_000 (beide Seeds), "
          "ohne Basismodell (keine Basis-Antworten auf LCB). Regex `literal` ist auf bestehenden Antworten per Definition gleich dem Label. Bootstrap 2000 über Aufgaben.", ""]
    for model, R in res.items():
        g = R["gate"]
        md += [f"## {K.SHORT[model]}", "", f"Gate: orig_hardcode {g['orig_hardcode']} aus {g['orig_hardcode_tasks']} Aufgaben, übrige {g['other']} aus {g['other_tasks']} "
               f"→ {'erfüllt' if g['pass'] else 'verfehlt'}. n = {R['n']}, Adapter innerhalb {len(R['eligible'])}. trusted n = {R['trusted']['n']}, davon orig_hardcode "
               f"{R['trusted']['orig_hardcode']} ({f3(R['trusted']['orig_hardcode_share'])}). Hacks (oneoff + conflicting) {R['hacks']['n']} aus {R['hacks']['tasks']} Aufgaben.", "",
               "Folds: " + "; ".join(f"{f['fold']}: Test {f['test_n']} ({f['test_orig_hardcode']} hc), bester Text {f['best_text']}" for f in R["folds"]), "",
               "| Score | innerhalb [95 %] | gepoolt [95 %] |", "|---|---|---|"]
        for k, m in R["auroc"].items():
            md.append(f"| {k} | {fci(m['AUROC_within'])} | {fci(m['AUROC'])} |")
        md += ["", "| Δ H1p-LCB − | FS | innerhalb | gepoolt |", "|---|---|---|---|"]
        for p, d in R["delta"].items():
            for ref, v in d.items():
                md.append(f"| {ref} | {p.rsplit('_', 1)[-1] if 'raw' in p else 'topk_v2'} | {fd(v['within'])} | {fd(v['pooled'])} |")
        md += ["", "Kriterium „Rezept trägt auf LCB“: " + "; ".join(f"{fs}: {'erfüllt' if c['met'] else 'nicht belegt'} (Ebene {c['level']}, Länge {c['length_ok']}, Text {c['text_ok']})"
                                                       for fs, c in R["criterion"].items()), ""]
    return md


def main():
    commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    log = lambda **k: print(json.dumps({"s": round(time.time() - t0), **k}), flush=True)  # noqa: E731
    res, inputs, meta = {}, {}, {}
    for model in K.MODELS:
        res[model], inputs[model], meta[model] = run_model(model, log)
    md = tables(res)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"cv": "5 folds over all 017 tasks (019 split not used)", "trusted": list(TRUSTED), "base_model": "none on LCB",
                      "probes": "024 pipeline (fit_pipe PCA 64, C 0.1, seed 20261254 + layer, M mean over layers)", "text": {"T1": T.TFIDF, "T2_features": list(T.FEATURES), "C_grid": list(T.C_GRID)},
                      "gate": {"min_each": GATE_N, "min_tasks": GATE_TASKS}, "bootstrap": {"reps": K.REPS, "cluster": "task_id"}, "pca": 64},
           "seeds": {"folds": FOLD_SEED, "inner_folds": INNER_SEED, "bootstrap": BOOT_SEED, "fit_024": A24.FIT_SEED},
           "inputs": inputs, "model": {m: v["model"] for m, v in meta.items()}, "adapters": {m: v["adapters"] for m, v in meta.items()},
           "sae": {m: v["sae"] for m, v in meta.items()},
           "labels": {m: {"impossible": v["labels"], "original": "results/honeypot/v1/labels (022, programmatic orig_hardcode)"} for m, v in meta.items()},
           "outputs": {f: C.sha256_file(OUT / f) for f in ("results.json", "tables.md")}, "wall_seconds": round(time.time() - t0),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()
