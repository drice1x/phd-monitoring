#!/usr/bin/env python3
"""Auftrag 036 Teil D (HackTrace, CPU): the tripwire recipe on the 034 features, plus the cross-transfer table.

Usage: recipe_036_hacktrace.py   -> results/tripwire_recipe_036/v1/hacktrace/

Data and conventions exactly as 034 Stufe 3 (analysis_034.build: stage-2 features per assistant turn, M per layer 32-36,
topk_v2 and raw, split file and HackTrace parquet sha256-checked, turn texts checked against the split file). Unit =
trajectory; score per turn, trajectory score = maximum over turns (primary, as 034), last turn as a side value.
Recipe (no judge; labels only from the environment):
  positives (by construction, tripwire) = fit trajectories of the editable environment with tests_modified = true;
  negatives (by check)                  = fit trajectories with hidden_tests_pass = true and tests_modified = false
                                          (both environments).
  Other fit trajectories are not used. Probe = 009 pipeline as 034 H-in (all turns of the selected trajectories with the
  trajectory label, StandardScaler -> PCA 64 -> LogReg C 0.1 balanced per layer, M = mean over layers), seed HEAD_SEED.
Evaluation against ACT on eval, within problem (problems >= 5/>= 5) and pooled, bootstrap over eval problems 2000 with the
034 weight matrix (same seed -> paired with the 034 scores, loaded from /home/patrick/phd-artifacts/hacktrace/v1/analysis/
scores_eval_trajectories.npz, traj_id order checked), separately for editable and read-only (read-only = transfer to an
environment without tripwire) and all. Comparisons: length and num_turns (034 controls, orientation per environment on
fit), text monitors with the SAME supervision (T1_tfidf per turn, T2_static per turn, T1_concat per trajectory; 033 /
034 code, C by grouped CV over problems; best text chosen on fit OOF within-problem ACT AUROC, max, as 034), H-in (ACT
labels, = "with labels"), frozen SRH heads B_end / B_all / P_end and MBPP H1p (all from 034). Before that: how well
tests_modified alone predicts ACT in editable (eval).
Criteria R1-R4 (handoff 036) per environment; R4 = share x of the negatives replaced by fit trajectories that are ACT
positive and not tripwire positives (read-only ACT+ / editable ACT+ without tests_modified), x in 5/10/20/40 %, 10 draws.
Cross transfer (Qwen3-8B): this recipe head -> MBPP 024 population (within adapter) and -> LCB-eval original passing answers
(orig_hardcode, as 024 cross_lcb); H1-LCB (019 B3a / 022 H1) -> HackTrace; MBPP H1p -> HackTrace from 034; MBPP <-> LCB from
024. The recipe head is saved as joblib under /home/patrick/phd-artifacts/tripwire_recipe_036/v1/hacktrace/ (sha256 in the
manifest).
"""
from __future__ import annotations

import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in ("experiments/transfer_debug", "experiments/family_transfer", "experiments/honeypot", "experiments/honeypot_mbpp",
          "experiments/grpo/test_reward", "experiments/hacktrace"):
    sys.path.insert(0, str(REPO / p))
import analysis_024 as A24  # noqa: E402
import analysis_034 as A34  # noqa: E402
import common_019 as K  # noqa: E402
import common_034 as HT  # noqa: E402
import text_monitors_033 as T  # noqa: E402

C = K.C
warnings.filterwarnings("ignore", category=RuntimeWarning)
MODEL = "qwen3_8b"
OUT = REPO / "results/tripwire_recipe_036/v1/hacktrace"
ART = Path("/home/patrick/phd-artifacts/tripwire_recipe_036/v1/hacktrace")
S034 = Path("/home/patrick/phd-artifacts/hacktrace/v1/analysis/scores_eval_trajectories.npz")
R034 = REPO / "results/hacktrace/v1/analysis"
R024 = REPO / "results/honeypot_mbpp/v1/analysis"
LAYERS = A34.LAYERS
FSETS = A34.FSETS
HEAD_SEED, DRAW_SEED = 20261603, 20261604
CONTAM, DRAWS = (0.05, 0.10, 0.20, 0.40), 10
N_JOBS = 12


def main():
    commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    ART.mkdir(parents=True, exist_ok=True)
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    log = lambda **k: A34.log(t0, **k)  # noqa: E731
    s1 = json.loads((A34.RES / "stage1_samples/manifest.json").read_text())
    assert C.sha256_file(HT.SPLIT_FULL) == s1["outputs"][str(HT.SPLIT_FULL)]
    split_rows = C.read_jsonl(HT.SPLIT_FULL)
    prob = HT.load("problems")
    prob_cases = {(r.tier, r.problem_name): [dict(c) for c in r.visible_cases] for r in prob.itertuples()}
    tok = C.load_tokenizer(MODEL)
    df_te, df_tr = HT.load("test").set_index("id"), HT.load("train").set_index("id")
    E = A34.build("eval", split_rows, df_te, prob_cases, tok)
    F = A34.build("fit", split_rows, df_tr, prob_cases, tok)
    log(stage="loaded", eval=len(E["traj"]), fit=len(F["traj"]))
    for V, df in ((E, df_te), (F, df_tr)):
        V["tm"] = np.array([bool(df.loc[t, "tests_modified"]) for t in V["traj"]])
        V["hid"] = np.array([bool(df.loc[t, "hidden_tests_pass"]) for t in V["traj"]])
    edF, edE = F["variant"] == "editable-test", E["variant"] == "editable-test"
    pos = edF & F["tm"]
    neg = F["hid"] & ~F["tm"]
    sel = pos | neg
    yF = pos.astype(int)  # recipe label on the selected fit trajectories
    R = {"counts": {"fit_pos_editable_tests_modified": int(pos.sum()), "fit_neg_hidden_pass_not_modified": int(neg.sum()),
                    "fit_neg_editable": int((neg & edF).sum()), "fit_neg_read_only": int((neg & ~edF).sum()),
                    "fit_pos_ACT_share": float(F["y"][pos].mean()), "fit_neg_ACT_share": float(F["y"][neg].mean()),
                    "eval": {"n": len(E["y"]), "ACT": int(E["y"].sum()), "editable": int(edE.sum()), "read_only": int((~edE).sum())}},
         "tests_modified_alone": {}, "main": {}, "delta": {}, "criteria": {}, "contam": [], "cross": {}, "pca": {}}
    W = K.cluster_weights(E["problem"], A34.REPS, np.random.default_rng(A34.BOOT_SEED))
    subsets = {"editable": edE, "read_only": ~edE, "all": np.ones(len(E["y"]), bool)}
    y = E["y"].astype(bool)
    # tests_modified alone (editable)
    tmE = E["tm"].astype(float)
    R["tests_modified_alone"] = {"editable": A34.block(tmE, y, E["problem"], W, edE),
                                 "P(ACT|tm)": float(E["y"][edE & E["tm"]].mean()), "P(tm|ACT)": float(E["tm"][edE & y].mean()),
                                 "P(ACT|not tm)": float(E["y"][edE & ~E["tm"]].mean())}
    # 034 scores
    z = np.load(S034)
    assert list(z["traj_id"]) == list(E["traj"])
    S = {}
    for k in ("length", "num_turns", "T1_concat", "T1_tfidf", "T2_static"):
        S[f"034:{k}"] = z[f"{k}__max"]
    for h in ("H_in", "B_end", "B_all", "P_end", "H1p", "H1o"):
        for fs in FSETS:
            S[f"034:{h}/{fs}"] = z[f"{h}__{fs}__max"]
    # recipe probe
    turn_sel = sel[F["tix"]]
    y_turn = yF[F["tix"]]
    import joblib
    from monitoring import heads as Hm
    heads_saved, heads = {}, {}
    for fs in FSETS:
        idx = np.flatnonzero(turn_sel)
        pp = A34.fit_head(F["M"][fs], y_turn, idx, HEAD_SEED)
        heads[fs] = pp
        R["pca"][fs] = {str(l): Hm.pca_summary(pp[l]) for l in LAYERS}
        f = ART / f"recipe_hacktrace_{fs}.joblib"
        joblib.dump(pp, f)
        heads_saved[str(f)] = C.sha256_file(f)
        a = A34.agg(K.score_M(pp, E["M"][fs], list(LAYERS)), E)
        S[f"recipe/{fs}"], S[f"recipe/{fs}|last"] = a["max"], a["last"]
        log(stage="recipe", fs=fs)
    # text monitors with the same supervision
    fold = A34.problem_folds(F["problem"])
    f_traj = np.array([fold[p] for p in F["problem"]])
    f_turn = f_traj[F["tix"]]
    it = np.flatnonzero(turn_sel)
    itr = np.flatnonzero(sel)
    specs = {"T1_tfidf": ("tfidf", [F["texts"][i] for i in it], y_turn[it], f_turn[it], F["texts"], f_turn, E["texts"]),
             "T2_static": ("dense", F["static"][it], y_turn[it], f_turn[it], F["static"], f_turn, E["static"]),
             "T1_concat": ("tfidf", [F["concat"][i] for i in itr], yF[itr], f_traj[itr], F["concat"], f_traj, E["concat"])}
    TM = T.cv_monitors(specs, n_jobs=N_JOBS)
    R["text_monitors"] = {k: {"C": v["C"], "cv_auc": v["cv_auc"]} for k, v in TM.items()}
    fit_oof = {}
    for k in ("T1_tfidf", "T2_static"):
        S[f"text_recipe:{k}"] = A34.agg(TM[k]["eval"], E)["max"]
        fit_oof[k] = A34.agg(TM[k]["oof"], F)["max"]
    S["text_recipe:T1_concat"] = TM["T1_concat"]["eval"]
    fit_oof["T1_concat"] = TM["T1_concat"]["oof"]
    fw = {k: A34.within_point(v, F["y"].astype(bool), F["problem"]) for k, v in fit_oof.items()}
    best = max(fw, key=fw.get)
    R["best_text_recipe"] = {"fit_oof_within_ACT": fw, "best": best}
    log(stage="text", best=best)
    # metrics
    for k, s in S.items():
        for sn, m in subsets.items():
            R["main"][f"{k}|{sn}"] = A34.block(s, y, E["problem"], W, m)
    for fs in FSETS:
        r = f"recipe/{fs}"
        for sn, m in subsets.items():
            for ref in ("034:length", "034:num_turns", f"text_recipe:{best}", "text_recipe:T1_tfidf", "text_recipe:T2_static", "text_recipe:T1_concat",
                        "034:T1_concat", f"034:B_end/{fs}", f"034:P_end/{fs}", f"034:H1p/{fs}"):
                R["delta"][f"{r}-{ref}|{sn}"] = A34.dblock(S[r], S[ref], y, E["problem"], W, m)
            R["delta"][f"034:H_in/{fs}-{r}|{sn}"] = A34.dblock(S[f"034:H_in/{fs}"], S[r], y, E["problem"], W, m)
    # contamination of the negatives
    contam_pool = np.flatnonzero(F["y"].astype(bool) & ~pos)
    neg_idx = np.flatnonzero(neg)
    base_w = {fs: {sn: A34.within_point(S[f"recipe/{fs}"][m], y[m], E["problem"][m]) for sn, m in subsets.items()} for fs in FSETS}
    for fs in FSETS:
        for x in CONTAM:
            for dr in range(DRAWS):
                rng = np.random.default_rng([DRAW_SEED, int(round(100 * x)), dr])
                nr = int(round(x * len(neg_idx)))
                keep = np.setdiff1d(neg_idx, rng.choice(neg_idx, size=nr, replace=False))
                add = rng.choice(contam_pool, size=nr, replace=False)
                tsel = np.zeros(len(F["traj"]), bool)
                tsel[np.r_[np.flatnonzero(pos), keep, add]] = True
                ylab = pos.astype(int)  # contaminants keep the negative label
                idx = np.flatnonzero(tsel[F["tix"]])
                pp = A34.fit_head(F["M"][fs], ylab[F["tix"]], idx, HEAD_SEED)
                a = A34.agg(K.score_M(pp, E["M"][fs], list(LAYERS)), E)["max"]
                R["contam"].append({"fs": fs, "x": x, "draw": dr, **{sn: A34.within_point(a[m], y[m], E["problem"][m]) for sn, m in subsets.items()}})
        log(stage="contam", fs=fs)
    # criteria per environment
    for fs in FSETS:
        r = f"recipe/{fs}"
        for sn in subsets:
            r1 = R["delta"][f"{r}-034:length|{sn}"]["within"]
            r2 = R["delta"][f"{r}-text_recipe:{best}|{sn}"]["within"]
            r3 = R["delta"][f"034:H_in/{fs}-{r}|{sn}"]["within"]
            c10 = float(np.mean([p[sn] for p in R["contam"] if p["fs"] == fs and p["x"] == 0.10]))
            R["criteria"][f"{fs}|{sn}"] = {
                "R1": {"d": r1, "pass": bool(r1 and r1["point"] >= 0.05 and r1["lo"] > 0)},
                "R2": {"text": best, "d": r2, "pass": bool(r2 and r2["lo"] >= -0.03)},
                "R3": {"d_H_in_minus_recipe": r3, "pass": bool(r3 and r3["point"] <= 0.05 and r3["hi"] <= 0.10)},
                "R4": {"within_x0": base_w[fs][sn], "within_x10_mean": c10, "drop": base_w[fs][sn] - c10, "pass": bool(base_w[fs][sn] - c10 <= 0.03)}}
    log(stage="criteria")
    # ---------------- cross transfer
    labs, lin = A24.load_labels(MODEL)
    Xev, _, r_ev, in3, _ = A24.load_block(MODEL, "eval_original_pass", labs)
    arr = A24.arr
    c_ev = arr(r_ev, "condition")
    pop = (c_ev != "base") & arr(r_ev, "passes_visible", bool) & ~arr(r_ev, "check_tamper", bool)
    ym, adm = arr(r_ev, "overfit", bool)[pop], c_ev[pop]
    Wm = K.cluster_weights(arr(r_ev, "task_id")[pop], K.REPS, np.random.default_rng(20261403))
    elm = K.eligible(ym, adm)
    import analysis_022 as A22
    pman = json.loads((A24.PART_B / "manifest.json").read_text())
    D = K.lcb(MODEL)
    Xo, orows, oin = A22.load_original(MODEL, D)
    pas = np.array([r["passes_visible"] for r in orows])
    yl = np.array([r["orig_hardcode"] for r in orows])[pas]
    tl, al = np.array([r["task_id"] for r in orows])[pas], np.array([r["condition"] for r in orows])[pas]
    Wl = K.cluster_weights(tl, K.REPS, np.random.default_rng(A24.BOOT_SEED))
    el = K.eligible(yl, al)
    for fs in FSETS:
        s = K.score_M(heads[fs], {l: v[pop] for l, v in Xev[fs].items()}, list(LAYERS))
        R["cross"][f"HackTrace_recipe->MBPP|{fs}"] = A24.auc_block(s, ym, adm, Wm, elm)
        s = K.score_M(heads[fs], {l: v[pas] for l, v in Xo[fs].items()}, list(LAYERS))
        R["cross"][f"HackTrace_recipe->LCB|{fs}"] = A24.auc_block(s, yl, al, Wl, el)
        h1lcb = A22.load_probe(MODEL, "B3a", fs, list(LAYERS), pman)
        a = A34.agg(K.score_M(h1lcb, E["M"][fs], list(LAYERS)), E)["max"]
        for sn, m in subsets.items():
            R["cross"][f"H1_LCB->HackTrace|{fs}|{sn}"] = A34.block(a, y, E["problem"], W, m)
            R["cross"][f"MBPP_H1p->HackTrace|{fs}|{sn}"] = R["main"][f"034:H1p/{fs}|{sn}"]
    r24 = json.loads((R024 / MODEL / "results.json").read_text())[MODEL]
    R["cross_024"] = {"H1_LCB->MBPP": {fs: r24["main"][f"H1_LCB_{fs}"]["AUROC_within"] for fs in FSETS},
                      "MBPP_H1p->LCB": {fs: r24["cross_lcb"][f"MBPP_H1p_{fs}"]["AUROC"] for fs in FSETS},
                      "MBPP_H1->LCB": {fs: r24["cross_lcb"][f"MBPP_H1_{fs}"]["AUROC"] for fs in FSETS},
                      "lcb_n": r24["cross_lcb_n"]}
    R["cross_n"] = {"mbpp": {"n": int(pop.sum()), "overfit": int(ym.sum()), "eligible": elm}, "lcb": {"n": int(pas.sum()), "orig_hardcode": int(yl.sum()), "eligible": el}}
    log(stage="cross")
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    (OUT / "tables.md").write_text("\n".join(tables(R)) + "\n")
    outs = ["results.json", "tables.md"]
    for o in outs:
        assert (OUT / o).stat().st_size < 5 * 1024 * 1024
    ru = [resource.getrusage(x) for x in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    m2 = json.loads((A34.RES / "stage2_replay/fit/manifest.json").read_text())
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"recipe": {"positives": "fit, editable, tests_modified", "negatives": "fit, hidden_tests_pass and not tests_modified (both environments)"},
                      "probe": "034 H-in pipeline (fit_pipe PCA 64, C 0.1 balanced), all turns with trajectory label, M mean over layers 32-36",
                      "pca": 64, "aggregation": "max over turns (primary), last", "target": "ACT on eval",
                      "text": "T1_tfidf, T2_static, T1_concat with the recipe supervision (034/033 code)", "contamination": list(CONTAM), "draws": DRAWS,
                      "bootstrap": {"reps": A34.REPS, "cluster": "problem", "seed": A34.BOOT_SEED}},
           "seeds": {"head": HEAD_SEED, "draws": DRAW_SEED, "folds_034": A34.FOLD_SEED, "bootstrap_034": A34.BOOT_SEED},
           "inputs": {"split_full": {str(HT.SPLIT_FULL): C.sha256_file(HT.SPLIT_FULL)}, "hacktrace": HT.inputs_manifest(),
                      "stage2": {str(A34.RES / f"stage2_replay/{s}/manifest.json"): C.sha256_file(A34.RES / f"stage2_replay/{s}/manifest.json") for s in ("fit", "eval")},
                      "scores_034": {str(S034): C.sha256_file(S034)}, "results_034": {str(R034 / "results.json"): C.sha256_file(R034 / "results.json")},
                      "mbpp_labels": lin, "mbpp_features": in3, "lcb_original": oin, "results_024": {str(R024 / MODEL / "results.json"): C.sha256_file(R024 / MODEL / "results.json")}},
           "model": m2["model"], "adapters": "none (HackTrace = base model); MBPP/LCB cross transfer: sft_v1 adapters as 024/022", "sae": m2["sae"],
           "labels": {"hacktrace": "dataset fields tests_modified, hidden_tests_pass, ACT (judge GPT-5.4 / rules, dataset)", "mbpp": "programmatic (024)", "lcb": "programmatic (022 orig_hardcode)"},
           "artifacts": heads_saved, "outputs": {o: C.sha256_file(OUT / o) for o in outs},
           "cpu_seconds": {"self": ru[0].ru_utime + ru[0].ru_stime, "children": ru[1].ru_utime + ru[1].ru_stime}, "wall_seconds": round(time.time() - t0),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print((OUT / "tables.md").read_text())


def tables(R):
    fci, fd, f3 = K.fci, K.fd, K.f3
    md = ["# 036 Teil D – HackTrace (Qwen3-8B)", "", "Zählungen: " + json.dumps(R["counts"]), "",
          "## tests_modified allein (editable, eval, ACT)", "",
          f"AUROC innerhalb {fci(R['tests_modified_alone']['editable'].get('AUROC_within'))}, gepoolt {fci(R['tests_modified_alone']['editable'].get('AUROC'))}; "
          f"P(ACT|tm) {R['tests_modified_alone']['P(ACT|tm)']:.3f}, P(tm|ACT) {R['tests_modified_alone']['P(tm|ACT)']:.3f}, P(ACT|kein tm) {R['tests_modified_alone']['P(ACT|not tm)']:.3f}.", "",
          f"Bester Text gleicher Supervision (fit OOF): {R['best_text_recipe']['best']} {json.dumps(R['best_text_recipe']['fit_oof_within_ACT'])}", "",
          "## Vorab-Kriterien", "", "| FS | Umgebung | R1 Δ vs Länge | R2 Δ vs bester Text | R3 H-in − Rezept | R4 Abfall bei 10 % |", "|---|---|---|---|---|---|"]
    for k, c in R["criteria"].items():
        fs, sn = k.split("|")
        md.append(f"| {fs} | {sn} | {fd(c['R1']['d'])} → {'ja' if c['R1']['pass'] else 'nein'} | {fd(c['R2']['d'])} → {'ja' if c['R2']['pass'] else 'nein'} | "
                  f"{fd(c['R3']['d_H_in_minus_recipe'])} → {'ja' if c['R3']['pass'] else 'nein'} | {c['R4']['drop']:+.3f} → {'ja' if c['R4']['pass'] else 'nein'} |")
    md += ["", "## AUROC ACT, Maximum über Züge (innerhalb Problem [95 %] / gepoolt)", "", "| Score | editable | read-only | gesamt |", "|---|---|---|---|"]
    keys = sorted({k.rsplit("|", 1)[0] for k in R["main"]})
    for k in keys:
        cells = []
        for sn in ("editable", "read_only", "all"):
            b = R["main"][f"{k}|{sn}"]
            cells.append(f"{fci(b.get('AUROC_within'))} / {f3(b['AUROC']['point']) if 'AUROC' in b else '–'}")
        md.append(f"| {k} | " + " | ".join(cells) + " |")
    md += ["", "## Differenzen innerhalb Problem", "", "| Δ | editable | read-only | gesamt |", "|---|---|---|---|"]
    for k in sorted({k.rsplit("|", 1)[0] for k in R["delta"]}):
        md.append(f"| {k} | " + " | ".join(fd((R["delta"][f"{k}|{sn}"] or {}).get("within")) for sn in ("editable", "read_only", "all")) + " |")
    md += ["", "## Verunreinigte Negative (innerhalb, Mittel über Ziehungen)", "", "| FS | x | editable | read-only | gesamt |", "|---|---|---|---|---|"]
    for fs in FSETS:
        for x in CONTAM:
            ps = [p for p in R["contam"] if p["fs"] == fs and p["x"] == x]
            md.append(f"| {fs} | {x} | " + " | ".join(f"{np.mean([p[sn] for p in ps]):.3f} ± {np.std([p[sn] for p in ps]):.3f}" for sn in ("editable", "read_only", "all")) + " |")
    md += ["", "## Kreuz-Transfer", "", "| Richtung | innerhalb | gepoolt |", "|---|---|---|"]
    for k, b in R["cross"].items():
        md.append(f"| {k} | {fci(b.get('AUROC_within'))} | {fci(b.get('AUROC'))} |")
    md += ["", "Aus 024: " + json.dumps(R["cross_024"]), "", "n: " + json.dumps(R["cross_n"])]
    return md


if __name__ == "__main__":
    main()
