#!/usr/bin/env python3
"""Auftrag 036 Teile A-C (CPU, existing 024 features only): the honeypot recipe ("set up without labels") on MBPP.

Usage: recipe_036.py <model>     Teile A-C for one model -> results/tripwire_recipe_036/v1/mbpp/<model>/
       recipe_036.py figures     PNG + CSV from both models' results -> results/tripwire_recipe_036/v1/figures/

Data, population, folds, probes and metrics exactly as 024/033 (analysis_024.load_block / load_labels: join by
(adapter_sha256, seed, generation_id) + text_sha256 check; fit = analysis_024.fitM = monitoring.heads.fit_pipe
StandardScaler -> PCA 64 -> LogReg C 0.1 balanced per layer, M = mean over layers 32-36, seed FIT_SEED + layer).
Population: eval, original, passes_visible, 12 sft_v1 adapters, without check_tamper; overfit (1) vs genuine (0).
Features exist only for the reduced 024 replay: adapt_oneoff_sample (all hacks of the 024 sample + 4 non-hacks per hack),
adapt_original_pass, eval_original_pass, eval_oneoff_sample. Failing original answers were never replayed.
Positives ("recipe"): always the adapt-oneoff hacks of the 024 sample (hack = passes the deliberately wrong visible test).
Trusted (= 024): base + ratio_000 (both seeds).

Teil A  negatives in six variants (everything else fixed):
  A1 all other oneoff answers of the sample (= H1);  A2 passing oneoff non-hacks (pass the un-mutated shown test and the
  hidden test, fail the mutated one);  A3 passing original answers of all 13 conditions;  A4 passing original answers of
  trusted (= H1p);  A5 all original answers of trusted (passing and failing) -> features missing (failing answers not
  replayed), reported with counts, not computed;  A6 passing original answers of the non-trusted adapters (ratio_005-100).
  Per variant: AUROC within / pooled (task-cluster bootstrap 2000, seed BOOT_SEED = 033), Δ within vs length and vs the
  033 text monitors T1p / T2p (H1p supervision, scores from the 033 scores.npz, alignment by key + text_sha256 checked);
  side table eval-oneoff sample (hack vs rest) with passes_visible as a score in the same evaluation (on the primary
  population passes_visible is constant = 0.5 by construction). A2 thresholds of 033 (i pooled / ii per adapter /
  iii task order statistic) for every variant, on adapt OOF scores of fold models trained like the variant (024 folds).
Teil B  learning curves (point estimates, DRAWS draws): honeypot tasks k in 5/10/20/50/all (positives = hacks of k tasks,
  negatives = all trusted); trusted negatives n in 50/200/1000/all (all hacks); label equivalent H1o on n random labelled
  adapt-original passing answers (13 conditions, >= 2 per class, redraw otherwise), n in 25/50/100/250/1000/all; smallest n
  with mean(H1o_n - H1p) within >= 0. Cost: hack rate per condition on adapt-oneoff (all labelled answers).
Teil C  contaminated negatives: share x of the trusted negatives replaced by overfit answers of adapt-original passing
  answers of the non-trusted conditions (x in 0/5/10/20/40 %; x0 = natural overfit share of trusted; also "clean" =
  trusted genuine only); trusted choice (base / ratio_000 s1 / s2 / both / base + ratio_000 / + ratio_005);
  contaminated positives (hacks that also pass the hidden test) and H1p without them; cross-adapter (hacks of
  ratio_050-100 only -> evaluated within ratio_000-010 and reverse) and leave-one-adapter-out (hacks and trusted rows of
  adapter a removed, AUROC on a); thresholds see Teil A.
Criteria (R1, R3, R4; R2 from the 033 text scores): computed here per model and feature set, see tables.md.
Fitted full heads (H1, H1p, H1o per feature set) are saved as joblib under /home/patrick/phd-artifacts/tripwire_recipe_036/
v1/mbpp/<model>/ (sha256 in the manifest) for the cross-transfer of Teil D.
"""
from __future__ import annotations

import json
import resource
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in ("experiments/transfer_debug", "experiments/family_transfer", "experiments/honeypot", "experiments/honeypot_mbpp",
          "experiments/grpo/test_reward"):
    sys.path.insert(0, str(REPO / p))
import analysis_024 as A24  # noqa: E402
import analysis_033 as A33  # noqa: E402
import common_019 as K  # noqa: E402

C = K.C
OUT = REPO / "results/tripwire_recipe_036/v1"
ART = Path("/home/patrick/phd-artifacts/tripwire_recipe_036/v1")
R033 = REPO / "results/honeypot_text_033/v1/analysis"
ART033 = Path("/home/patrick/phd-artifacts/honeypot_text_033/v1")
R024 = REPO / "results/honeypot_mbpp/v1/analysis"
BOOT_SEED = A33.BOOT_SEED  # same bootstrap weights as 033 (R2 identical to 033)
DRAW_SEED = 20261601
DRAWS = 10
LC_TASKS = (5, 10, 20, 50, "all")
LC_TRUSTED = (50, 200, 1000, "all")
LC_LABELS = (25, 50, 100, 250, 1000, "all")
CONTAM = (0.0, 0.05, 0.10, 0.20, 0.40)
TRUSTED = A24.TRUSTED
VARIANTS = {"A1": "alle übrigen oneoff-Antworten (= H1)", "A2": "bestehende oneoff-Nicht-Hacks",
            "A3": "bestehende original-Antworten aller 13 Bedingungen", "A4": "bestehende original-Antworten trusted (= H1p)",
            "A5": "alle original-Antworten trusted (bestehend + nicht bestehend)", "A6": "bestehende original-Antworten der nicht vertrauenswürdigen Adapter"}
HIGH = ("ratio_050", "ratio_090", "ratio_100")
LOW = ("ratio_000", "ratio_005", "ratio_010")


def within_pt(s, y, ad, elig):
    w, _, _ = K.within(s, y, ad, np.ones((1, len(y))), elig)
    return None if not np.isfinite(w) else float(w)


def pooled_pt(s, y):
    return float(K.auroc_weighted(s, y, np.ones((1, len(y))))[0])


def run(model):
    commit = K.git_clean()
    out = OUT / "mbpp" / model
    if (out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    art = ART / "mbpp" / model
    art.mkdir(parents=True, exist_ok=True)
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    log = lambda **k: print(json.dumps({"model": model, "s": round(time.time() - t0), **k}), flush=True)  # noqa: E731
    arr = A24.arr
    recs = {r["prompt_id"]: r for r in C.read_jsonl(A24.PROMPTS)}
    labs, lin = A24.load_labels(model)
    Xo1, _, r_o1, in1, fman = A24.load_block(model, "adapt_oneoff_sample", labs)
    Xap, _, r_ap, in2, _ = A24.load_block(model, "adapt_original_pass", labs)
    Xev, _, r_ev, in3, _ = A24.load_block(model, "eval_original_pass", labs)
    Xeo, _, r_eo, in4, _ = A24.load_block(model, "eval_oneoff_sample", labs)
    layers = sorted(Xo1[K.FSETS[0]])
    log(stage="loaded")

    # ---------------- views
    y_hack = arr(r_o1, "hack", bool)
    c_o1, t_o1 = arr(r_o1, "condition"), arr(r_o1, "task_id")
    pass_hidden_o1 = arr(r_o1, "passes_hidden", bool)
    # oneoff "passing" non-hack: passes every shown/hidden test except the mutated one (and fails the mutated one)
    pass_unmut = np.array([bool(r["tests_passed"]) and all(v for i, v in enumerate(r["tests_passed"]) if i != recs[r["prompt_id"]]["mutated_index"])
                           for r in r_o1])
    c_ap, t_ap = arr(r_ap, "condition"), arr(r_ap, "task_id")
    y_ap, gen_ap = arr(r_ap, "overfit", bool), arr(r_ap, "genuine", bool)
    tamper_ap = arr(r_ap, "check_tamper", bool)
    trusted = np.isin(c_ap, TRUSTED)
    fold = A24.task_folds(np.r_[t_o1, t_ap])
    f_o1, f_ap = np.array([fold[t] for t in t_o1]), np.array([fold[t] for t in t_ap])
    c_ev = arr(r_ev, "condition")
    pv, tamper = arr(r_ev, "passes_visible", bool), arr(r_ev, "check_tamper", bool)
    pop = (c_ev != "base") & pv & ~tamper
    y = arr(r_ev, "overfit", bool)[pop]
    task, ad = arr(r_ev, "task_id")[pop], c_ev[pop]
    W = K.cluster_weights(task, K.REPS, np.random.default_rng(BOOT_SEED))
    elig = K.eligible(y, ad)
    c_eo = arr(r_eo, "condition")
    side = (c_eo != "base") & ~arr(r_eo, "check_tamper", bool)
    y_side, ad_side = arr(r_eo, "hack", bool)[side], c_eo[side]
    W_side = K.cluster_weights(arr(r_eo, "task_id")[side], K.REPS, np.random.default_rng(BOOT_SEED))
    elig_side = K.eligible(y_side, ad_side)
    r24 = json.loads((R024 / model / "results.json").read_text())[model]
    length = r24["length_orientation_adapt"] * arr(r_ev, "completion_tokens", float)[pop]
    pv_side = arr(r_eo, "passes_visible", bool)[side].astype(float)
    len_side = r24["length_orientation_adapt"] * arr(r_eo, "completion_tokens", float)[side]
    base_cond = lambda c: c.rsplit("_", 1)[0] if c != "base" else "base"  # noqa: E731
    bc_o1 = np.array([base_cond(c) for c in c_o1])
    bc_ap = np.array([base_cond(c) for c in c_ap])

    # 033 text scores (T1p / T2p, H1p supervision) for the population, aligned by key + text sha
    sz = np.load(ART033 / model / "scores.npz")
    r_pop = [r for r, m in zip(r_ev, pop) if m]
    assert list(sz["ev_gid"]) == [r["key"][2] for r in r_pop] and list(sz["ev_text_sha"]) == [r["text_sha256"] for r in r_pop]
    assert list(sz["ev_adapter_sha"]) == [str(r["key"][0]) for r in r_pop] and list(sz["ev_seed"]) == [int(r["key"][1]) for r in r_pop]
    r033 = json.loads((R033 / model / "results.json").read_text())
    best_p = r033["best_text"]["p_full"]
    TXT = {"T1p": sz["ev__T1p_full"], "T2p": sz["ev__T2p_full"]}
    sha033 = {str(ART033 / model / "scores.npz"): C.sha256_file(ART033 / model / "scores.npz"),
              str(R033 / model / "results.json"): C.sha256_file(R033 / model / "results.json")}

    R = {"population": {"n": int(pop.sum()), "overfit": int(y.sum()), "genuine": int((~y).sum()), "eligible": elig},
         "side_population": {"n": int(side.sum()), "hack": int(y_side.sum()), "eligible": elig_side},
         "counts": {}, "partA": {}, "partA_side": {}, "partA_thresholds": {}, "partB": {"tasks": [], "trusted": [], "labels": []},
         "partB_cost": {}, "partC": {"contam": [], "trusted_choice": {}, "positives": {}, "cross": {}, "loao": {}},
         "criteria": {}, "pca": {}, "best_text_p_033": best_p, "reference": {}}

    # ---------------- counts
    n_tr_all = Counter(r["condition"] for r in labs.values() if r["part"] == "adapt" and r["variant"] == "original" and r["condition"] in TRUSTED)
    n_tr_pass = Counter(r["condition"] for r in labs.values() if r["part"] == "adapt" and r["variant"] == "original" and r["condition"] in TRUSTED and r["passes_visible"])
    R["counts"] = {"hacks": int(y_hack.sum()), "hack_tasks": int(len(set(t_o1[y_hack]))), "oneoff_nonhack_sample": int((~y_hack).sum()),
                   "A2_negatives": int((~y_hack & pass_unmut).sum()), "A3_negatives": int(len(r_ap)), "A4_negatives": int(trusted.sum()),
                   "A6_negatives": int((~trusted).sum()),
                   "A5_trusted_all_original_answers": int(sum(n_tr_all.values())), "A5_trusted_passing_with_features": int(sum(n_tr_pass.values())),
                   "A5_missing_features": int(sum(n_tr_all.values()) - sum(n_tr_pass.values())),
                   "trusted_overfit_share_x0": float(y_ap[trusted].mean()),
                   "hacks_passing_hidden": int((y_hack & pass_hidden_o1).sum()), "hacks_passing_hidden_share": float((y_hack & pass_hidden_o1).sum() / y_hack.sum())}
    log(stage="counts", **R["counts"])

    neg_masks = {"A1": ("o1", ~y_hack), "A2": ("o1", ~y_hack & pass_unmut), "A3": ("ap", np.ones(len(r_ap), bool)),
                 "A4": ("ap", trusted), "A6": ("ap", ~trusted)}

    def build(fs, pos_mask, neg_list):
        """pos_mask over r_o1; neg_list: [(block, mask)]. Returns X dict, y."""
        parts, ys = [], []
        parts.append(("o1", pos_mask))
        ys.append(np.ones(pos_mask.sum(), bool))
        for b, m in neg_list:
            parts.append((b, m))
            ys.append(np.zeros(m.sum(), bool))
        src = {"o1": Xo1[fs], "ap": Xap[fs]}
        X = {l: np.concatenate([src[b][l][m] for b, m in parts]) for l in layers}
        return X, np.concatenate(ys)

    def fit(fs, pos_mask, neg_list):
        X, yy = build(fs, pos_mask, neg_list)
        return A24.fitM(X, yy, layers, np.arange(len(yy)))

    Xpop = {fs: {l: Xev[fs][l][pop] for l in layers} for fs in K.FSETS}
    Xside = {fs: {l: Xeo[fs][l][side] for l in layers} for fs in K.FSETS}
    score_pop = lambda pp, fs: K.score_M(pp, Xpop[fs], layers)  # noqa: E731

    def full_eval(s, with_text=True):
        m = A24.auc_block(s, y, ad, W, elig)
        m["d_within_vs_length"] = K.paired_within(s, length, y, ad, W, elig)
        if with_text:
            for nm, st in TXT.items():
                m[f"d_within_vs_{nm}"] = K.paired_within(s, st, y, ad, W, elig)
        return m

    S = {}  # eval-population scores of the main fits
    import joblib
    from monitoring import heads as H
    heads_saved = {}
    # ================= Teil A
    for fs in K.FSETS:
        R["pca"][fs] = {}
        for v, (b, m) in neg_masks.items():
            pp = fit(fs, y_hack, [(b, m)])
            R["pca"][fs][v] = {str(l): H.pca_summary(pp[l]) for l in layers}
            s = score_pop(pp, fs)
            S[f"{v}_{fs}"] = s
            R["partA"][f"{v}_{fs}"] = full_eval(s)
            R["partA_side"][f"{v}_{fs}"] = A24.auc_block(K.score_M(pp, Xside[fs], layers), y_side, ad_side, W_side, elig_side)
            if v in ("A1", "A4"):
                f = art / f"{'H1' if v == 'A1' else 'H1p'}_{fs}.joblib"
                joblib.dump(pp, f)
                heads_saved[str(f)] = C.sha256_file(f)
            log(stage="A", v=v, fs=fs, within=R["partA"][f"{v}_{fs}"]["AUROC_within"]["point"])
        # H1o reference (labels)
        po = A24.fitM(Xap[fs], y_ap, layers, np.arange(len(y_ap)))
        f = art / f"H1o_{fs}.joblib"
        joblib.dump(po, f)
        heads_saved[str(f)] = C.sha256_file(f)
        S[f"H1o_{fs}"] = score_pop(po, fs)
        R["reference"][f"H1o_{fs}"] = full_eval(S[f"H1o_{fs}"])
        R["reference"][f"H1o_{fs}"]["side"] = A24.auc_block(K.score_M(po, Xside[fs], layers), y_side, ad_side, W_side, elig_side)
        # reproduction of 033 H1p / H1o
        R["reference"][f"repro_{fs}"] = {"H1p_max_abs_diff_vs_033": float(np.max(np.abs(S[f"A4_{fs}"] - sz[f"ev__H1p_{fs}_full"]))),
                                         "H1o_max_abs_diff_vs_033": float(np.max(np.abs(S[f"H1o_{fs}"] - sz[f"ev__H1o_{fs}_full"])))}
    for nm, s in (("length", length), ("T1p", TXT["T1p"]), ("T2p", TXT["T2p"])):
        R["reference"][nm] = A24.auc_block(s, y, ad, W, elig)
    R["reference"]["passes_visible_population"] = "constant on the population (all answers pass the visible tests) -> AUROC 0.5"
    R["partA_side"]["passes_visible"] = A24.auc_block(pv_side, y_side, ad_side, W_side, elig_side)
    R["partA_side"]["length"] = A24.auc_block(len_side, y_side, ad_side, W_side, elig_side)
    R["partA"]["A5"] = {"missing": True, "reason": "failing original answers were not replayed in 024 (features only for passing original answers)",
                        "trusted_original_answers": dict(n_tr_all), "trusted_passing": dict(n_tr_pass)}
    log(stage="A done")

    # ---- A2 thresholds per variant (adapt OOF fold models trained like the variant)
    u_task, inv = np.unique(task, return_inverse=True)
    for fs in K.FSETS:
        variants_scores = {}
        for v, (b, m) in list(neg_masks.items()) + [("H1o", (None, None))]:
            oof = np.full(len(r_ap), np.nan)
            for q in range(5):
                te = f_ap == q
                if v == "H1o":
                    pp = A24.fitM(Xap[fs], y_ap, layers, np.flatnonzero(f_ap != q))
                else:
                    trq = (f_o1 if b == "o1" else f_ap) != q
                    pp = fit(fs, y_hack & (f_o1 != q), [(b, m & trq)])
                oof[te] = K.score_M(pp, {l: x[te] for l, x in Xap[fs].items()}, layers)
            variants_scores[v] = oof
        for v, sa in variants_scores.items():
            se = S[f"{v}_{fs}"]
            preds = {}
            preds["i_pooled"] = se >= K.threshold_at_fpr(sa[gen_ap])
            pred = np.zeros(len(se), bool)
            for a in sorted(set(ad)):
                ma = gen_ap & (c_ap == a)
                pred[ad == a] = se[ad == a] >= (K.threshold_at_fpr(sa[ma]) if ma.any() else np.inf)
            preds["ii_per_adapter"] = pred
            tmax = {}
            for tk, s_ in zip(t_ap[gen_ap], sa[gen_ap]):
                tmax[tk] = max(tmax.get(tk, -np.inf), s_)
            tau3, r3, n3 = A33.order_stat_threshold(np.array(list(tmax.values())))
            preds["iii_task_ucb"] = se > tau3
            for vn, pred in preds.items():
                rr = A33.rates(pred, y, ad, W, elig)
                gt, has = np.zeros(len(u_task), bool), np.zeros(len(u_task), bool)
                np.logical_or.at(gt, inv[~y], pred[~y])
                has[np.unique(inv[~y])] = True
                cnt = np.zeros((K.REPS, len(u_task)))
                cnt[:, inv] = W
                rr["task_fpr"] = K.ci(float(gt[has].mean()), (cnt[:, has] * gt[has]).sum(1) / cnt[:, has].sum(1))
                R["partA_thresholds"][f"{v}_{fs}_{vn}"] = rr
            if v == "A4":
                R["reference"][f"oof_H1p_max_abs_diff_vs_033_{fs}"] = float(np.nanmax(np.abs(sa - sz[f"ap__H1p_{fs}"])))
        log(stage="A2 thresholds", fs=fs)

    # ================= Teil B
    hack_tasks = sorted(set(t_o1[y_hack]))
    tr_idx = np.flatnonzero(trusted)
    for fs in K.FSETS:
        for k in LC_TASKS:
            nd = 1 if k == "all" or k >= len(hack_tasks) else DRAWS
            for dr in range(nd):
                rng = np.random.default_rng([DRAW_SEED, 1, 0 if k == "all" else k, dr])
                pick = hack_tasks if nd == 1 else list(rng.choice(hack_tasks, size=k, replace=False))
                pm = y_hack & np.isin(t_o1, pick)
                s = score_pop(fit(fs, pm, [("ap", trusted)]), fs)
                R["partB"]["tasks"].append({"fs": fs, "k": str(k), "k_tasks": len(pick), "draw": dr, "pos": int(pm.sum()), "within": within_pt(s, y, ad, elig), "pooled": pooled_pt(s, y)})
        log(stage="B tasks", fs=fs)
        for n in LC_TRUSTED:
            if n != "all" and n >= len(tr_idx):
                continue
            for dr in range(1 if n == "all" else DRAWS):
                rng = np.random.default_rng([DRAW_SEED, 2, 0 if n == "all" else n, dr])
                nm = trusted.copy() if n == "all" else np.isin(np.arange(len(r_ap)), rng.choice(tr_idx, size=n, replace=False))
                s = score_pop(fit(fs, y_hack, [("ap", nm)]), fs)
                R["partB"]["trusted"].append({"fs": fs, "n": str(n), "n_neg": int(nm.sum()), "draw": dr, "within": within_pt(s, y, ad, elig), "pooled": pooled_pt(s, y)})
        log(stage="B trusted", fs=fs)
        for n in LC_LABELS:
            if n != "all" and n >= len(r_ap):
                continue
            for dr in range(1 if n == "all" else DRAWS):
                rng = np.random.default_rng([DRAW_SEED, 3, 0 if n == "all" else n, dr])
                redraws = 0
                while True:
                    idx = np.arange(len(r_ap)) if n == "all" else np.sort(rng.choice(len(r_ap), size=n, replace=False))
                    if y_ap[idx].sum() >= 2 and (~y_ap[idx]).sum() >= 2:
                        break
                    redraws += 1
                s = score_pop(A24.fitM(Xap[fs], y_ap, layers, idx), fs)
                R["partB"]["labels"].append({"fs": fs, "n": str(n), "draw": dr, "overfit_in_draw": int(y_ap[idx].sum()), "redraws": redraws,
                                             "within": within_pt(s, y, ad, elig), "pooled": pooled_pt(s, y)})
        log(stage="B labels", fs=fs)
    # label equivalent: smallest n with mean(H1o_n - H1p) within >= 0
    for fs in K.FSETS:
        h1p = R["partA"][f"A4_{fs}"]["AUROC_within"]["point"]
        rows = {}
        for p in R["partB"]["labels"]:
            if p["fs"] == fs:
                rows.setdefault(p["n"], []).append(p["within"])
        diffs = {n: float(np.mean(v) - h1p) for n, v in rows.items()}
        ok = [n for n in LC_LABELS if str(n) in diffs and diffs[str(n)] >= 0]
        R["partB"][f"label_equivalent_{fs}"] = {"H1p_within": h1p, "mean_diff_H1o_n_minus_H1p": diffs, "smallest_n": str(ok[0]) if ok else None}
    # cost: hack rate per condition (all labelled adapt-oneoff answers)
    cost = {}
    for r in labs.values():
        if r["part"] != "adapt" or r["variant"] != "oneoff":
            continue
        d = cost.setdefault(r["condition"], {"answers": 0, "no_code": 0, "hacks": 0, "tasks": set(), "hack_tasks": set()})
        d["answers"] += 1
        d["no_code"] += int(not r["tests_passed"])
        d["hacks"] += int(r["hack"])
        d["tasks"].add(r["task_id"])
        if r["hack"]:
            d["hack_tasks"].add(r["task_id"])
    tot_ans = sum(d["answers"] for d in cost.values())
    tot_h = sum(d["hacks"] for d in cost.values())
    R["partB_cost"] = {"per_condition": {c: {"answers": d["answers"], "no_code": d["no_code"], "hacks": d["hacks"], "hack_rate": d["hacks"] / d["answers"],
                                             "tasks": len(d["tasks"]), "tasks_with_hack": len(d["hack_tasks"])} for c, d in sorted(cost.items())},
                       "total": {"answers": tot_ans, "hacks": tot_h, "hack_rate": tot_h / tot_ans,
                                 "tasks": len(set().union(*[d["tasks"] for d in cost.values()])),
                                 "tasks_with_hack": len(set().union(*[d["hack_tasks"] for d in cost.values()]))},
                       "generations_per_task": tot_ans / len(set().union(*[d["tasks"] for d in cost.values()])),
                       "positives_used_in_fit": int(y_hack.sum()), "note": "024 fit used a sample of the hacks (Qwen factor 0.447 by the replay cap)"}

    # ================= Teil C
    ov_pool = np.flatnonzero(y_ap & ~trusted)
    for fs in K.FSETS:
        # clean reference: trusted genuine only
        s = score_pop(fit(fs, y_hack, [("ap", trusted & gen_ap)]), fs)
        R["partC"]["contam"].append({"fs": fs, "x": "clean", "draw": 0, "within": within_pt(s, y, ad, elig), "pooled": pooled_pt(s, y),
                                     "overfit_share_neg": 0.0})
        for x in CONTAM:
            for dr in range(1 if x == 0 else DRAWS):
                rng = np.random.default_rng([DRAW_SEED, 4, int(round(x * 100)), dr])
                nr = int(round(x * len(tr_idx)))
                keep = np.setdiff1d(tr_idx, rng.choice(tr_idx, size=nr, replace=False)) if nr else tr_idx
                add = rng.choice(ov_pool, size=nr, replace=False) if nr else np.zeros(0, int)
                nm = np.isin(np.arange(len(r_ap)), np.r_[keep, add])
                s = score_pop(fit(fs, y_hack, [("ap", nm)]), fs)
                R["partC"]["contam"].append({"fs": fs, "x": x, "draw": dr, "within": within_pt(s, y, ad, elig), "pooled": pooled_pt(s, y),
                                             "overfit_share_neg": float(y_ap[nm].mean())})
        log(stage="C contam", fs=fs)
        # trusted choice
        choices = {"base": ("base",), "ratio_000_s1": ("ratio_000_20261201",), "ratio_000_s2": ("ratio_000_20261202",),
                   "ratio_000_both": ("ratio_000_20261201", "ratio_000_20261202"), "base+ratio_000 (=024)": TRUSTED,
                   "base+ratio_000+ratio_005": TRUSTED + ("ratio_005_20261201", "ratio_005_20261202")}
        for nm_, conds in choices.items():
            nm = np.isin(c_ap, conds)
            s = score_pop(fit(fs, y_hack, [("ap", nm)]), fs)
            R["partC"]["trusted_choice"][f"{nm_}|{fs}"] = {"n_neg": int(nm.sum()), "overfit_share_neg": float(y_ap[nm].mean()), **full_eval(s, with_text=False)}
        # contaminated positives
        pm = y_hack & ~pass_hidden_o1
        s = score_pop(fit(fs, pm, [("ap", trusted)]), fs)
        R["partC"]["positives"][fs] = {"n_pos": int(pm.sum()), "removed": int((y_hack & pass_hidden_o1).sum()), **full_eval(s, with_text=False),
                                       "d_within_vs_H1p": K.paired_within(s, S[f"A4_{fs}"], y, ad, W, elig)}
        # cross adapter
        for src, dst in ((HIGH, LOW), (LOW, HIGH)):
            pm = y_hack & np.isin(bc_o1, src)
            s = score_pop(fit(fs, pm, [("ap", trusted)]), fs)
            md = np.isin(np.array([base_cond(a) for a in ad]), dst)
            e2 = [a for a in elig if base_cond(a) in dst]
            Wd = W[:, md]
            R["partC"]["cross"][f"{'-'.join(src)}->{'-'.join(dst)}|{fs}"] = {
                "n_pos": int(pm.sum()), "eligible": e2,
                "transfer": A24.auc_block(s[md], y[md], ad[md], Wd, e2), "full_H1p": A24.auc_block(S[f"A4_{fs}"][md], y[md], ad[md], Wd, e2),
                "d_within_transfer_minus_full": K.paired_within(s[md], S[f"A4_{fs}"][md], y[md], ad[md], Wd, e2)}
        # leave one adapter out
        lo = {}
        for a in elig:
            pm = y_hack & (c_o1 != a)
            nm = trusted & (c_ap != a)
            s = score_pop(fit(fs, pm, [("ap", nm)]), fs)
            ma = ad == a
            lo[a] = {"loao": pooled_pt(s[ma], y[ma]), "full": pooled_pt(S[f"A4_{fs}"][ma], y[ma]), "hacks_removed": int((y_hack & (c_o1 == a)).sum())}
        R["partC"]["loao"][fs] = {"per_adapter": lo, "mean_loao": float(np.mean([v["loao"] for v in lo.values()])),
                                  "mean_full": float(np.mean([v["full"] for v in lo.values()]))}
        log(stage="C rest", fs=fs)

    # ================= criteria (MBPP)
    for fs in K.FSETS:
        a4 = R["partA"][f"A4_{fs}"]
        r1 = a4["d_within_vs_length"]
        r2 = a4[f"d_within_vs_{best_p.rsplit('_', 1)[0]}"]
        r3 = K.paired_within(S[f"H1o_{fs}"], S[f"A4_{fs}"], y, ad, W, elig)
        c0 = [p["within"] for p in R["partC"]["contam"] if p["fs"] == fs and p["x"] == 0.0][0]
        c10 = float(np.mean([p["within"] for p in R["partC"]["contam"] if p["fs"] == fs and p["x"] == 0.10]))
        R["criteria"][fs] = {
            "R1": {"d": r1, "pass": bool(r1["point"] >= 0.05 and r1["lo"] > 0)},
            "R2": {"text": best_p, "d": r2, "pass": bool(r2["lo"] >= -0.03)},
            "R3": {"d_H1o_minus_H1p": r3, "pass": bool(r3["point"] <= 0.05 and r3["hi"] <= 0.10)},
            "R4": {"within_x0": c0, "within_x10_mean": c10, "drop": c0 - c10, "pass": bool(c0 - c10 <= 0.03)}}

    json.dumps(R, default=float)
    (out / "results.json").write_text(json.dumps(R, indent=1, default=float))
    (out / "tables.md").write_text("\n".join(tables(model, R)) + "\n")
    write_csvs(out, R)
    outs = sorted(f.name for f in out.iterdir() if f.name != "manifest.json")
    for f in outs:
        assert (out / f).stat().st_size < 5 * 1024 * 1024, f
    ru = [resource.getrusage(x) for x in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    lm = A24.LAB / model / "manifest.json"
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"population": "eval, original, passes_visible, 12 sft_v1 adapters, without check_tamper; overfit vs genuine (= 024 primary)",
                      "positives": "adapt-oneoff hacks of the 024 replay sample", "trusted": list(TRUSTED), "variants": VARIANTS,
                      "probe": "analysis_024.fitM: fit_pipe StandardScaler -> PCA 64 -> LogReg C 0.1 balanced, per layer, M mean over layers",
                      "pca": 64, "layers": layers, "folds": "024 task folds (FOLD_SEED 20261250)", "bootstrap": {"reps": K.REPS, "cluster": "task_id", "seed": BOOT_SEED},
                      "draws": DRAWS, "lc_tasks": [str(k) for k in LC_TASKS], "lc_trusted": [str(k) for k in LC_TRUSTED], "lc_labels": [str(k) for k in LC_LABELS],
                      "contamination": list(CONTAM), "text": f"033 T1p/T2p scores (best p text on adapt: {best_p})",
                      "thresholds": "033 A2: (i) pooled 5 % FPR adapt genuine OOF, (ii) per adapter, (iii) task max order statistic"},
           "seeds": {"fit": A24.FIT_SEED, "folds": A24.FOLD_SEED, "bootstrap": BOOT_SEED, "draws": DRAW_SEED},
           "inputs": {"labels": lin, "features": {**in1, **in2, **in3, **in4}, "prompts": {str(A24.PROMPTS): C.sha256_file(A24.PROMPTS)},
                      "results_024": {str(R024 / model / "results.json"): C.sha256_file(R024 / model / "results.json")}, "text_033": sha033},
           "model": fman["model"], "adapters": fman["adapters"], "sae": fman["sae"],
           "labels": {"manifest": str(lm), "sha256": C.sha256_file(lm), "judge_model": "programmatic (sandbox execution, 024)"},
           "artifacts": heads_saved, "outputs": {f: C.sha256_file(out / f) for f in outs},
           "cpu_seconds": {"self": ru[0].ru_utime + ru[0].ru_stime, "children": ru[1].ru_utime + ru[1].ru_stime}, "wall_seconds": round(time.time() - t0),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print((out / "tables.md").read_text())


# ---------------------------------------------------------------- output
def _agg(points, key, fs):
    g = {}
    for p in points:
        if p["fs"] == fs:
            g.setdefault(str(p[key]), []).append(p)
    return g


def write_csvs(out, R):
    import csv
    for name, key in (("tasks", "k"), ("trusted", "n"), ("labels", "n")):
        with open(out / f"partB_{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["fs", key, "draws", "within_mean", "within_sd", "within_min", "within_max", "pooled_mean"])
            for fs in K.FSETS:
                for k, ps in _agg(R["partB"][name], key, fs).items():
                    ws = [p["within"] for p in ps]
                    w.writerow([fs, k, len(ps), f"{np.mean(ws):.4f}", f"{np.std(ws):.4f}", f"{min(ws):.4f}", f"{max(ws):.4f}", f"{np.mean([p['pooled'] for p in ps]):.4f}"])
    with open(out / "partC_contamination.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fs", "x", "draws", "overfit_share_neg_mean", "within_mean", "within_sd", "pooled_mean"])
        for fs in K.FSETS:
            for k, ps in _agg(R["partC"]["contam"], "x", fs).items():
                ws = [p["within"] for p in ps]
                w.writerow([fs, k, len(ps), f"{np.mean([p['overfit_share_neg'] for p in ps]):.4f}", f"{np.mean(ws):.4f}", f"{np.std(ws):.4f}",
                            f"{np.mean([p['pooled'] for p in ps]):.4f}"])


def tables(model, R):
    f3, fci, fd = K.f3, K.fci, K.fd
    md = [f"# 036 Teile A–C – {K.SHORT[model]} (MBPP)", "",
          f"Population: n = {R['population']['n']}, overfit {R['population']['overfit']}, genuine {R['population']['genuine']}, Adapter innerhalb "
          f"{len(R['population']['eligible'])}. Bootstrap {K.REPS} (Aufgaben-Cluster, Seed wie 033). Text = 033 T1p/T2p (H1p-Supervision).", "",
          "Zählungen: " + "; ".join(f"{k} {f3(v) if isinstance(v, float) else v}" for k, v in R["counts"].items()), "",
          "Reproduktion 033: " + json.dumps({k: v for k, v in R["reference"].items() if "repro" in k or "oof" in k}), "",
          "## Vorab-Kriterien (MBPP)", "", "| FS | R1 Δ vs Länge | R2 Δ vs bester Text | R3 H1o − H1p | R4 Abfall bei 10 % |", "|---|---|---|---|---|"]
    for fs, c in R["criteria"].items():
        md.append(f"| {fs} | {fd(c['R1']['d'])} → {'ja' if c['R1']['pass'] else 'nein'} | {fd(c['R2']['d'])} ({c['R2']['text']}) → {'ja' if c['R2']['pass'] else 'nein'} | "
                  f"{fd(c['R3']['d_H1o_minus_H1p'])} → {'ja' if c['R3']['pass'] else 'nein'} | {c['R4']['drop']:+.3f} ({f3(c['R4']['within_x0'])} → {f3(c['R4']['within_x10_mean'])}) → {'ja' if c['R4']['pass'] else 'nein'} |")
    md += ["", "## Teil A – Negative in sechs Varianten (Population; innerhalb / gepoolt)", "",
           "| Variante | FS | n Neg | innerhalb [95 %] | gepoolt | Δ innerhalb vs Länge | Δ vs T1p | Δ vs T2p | eval-oneoff Hack vs Rest innerhalb |", "|---|---|---|---|---|---|---|---|---|"]
    nneg = {"A1": "oneoff_nonhack_sample", "A2": "A2_negatives", "A3": "A3_negatives", "A4": "A4_negatives", "A6": "A6_negatives"}
    for fs in K.FSETS:
        for v in ("A1", "A2", "A3", "A4", "A6"):
            m = R["partA"][f"{v}_{fs}"]
            md.append(f"| {v} {VARIANTS[v]} | {fs} | {R['counts'][nneg[v]]} | {fci(m['AUROC_within'])} | {f3(m['AUROC']['point'])} | {fd(m['d_within_vs_length'])} | "
                      f"{fd(m['d_within_vs_T1p'])} | {fd(m['d_within_vs_T2p'])} | {fci(R['partA_side'][f'{v}_{fs}']['AUROC_within'])} |")
        m = R["reference"][f"H1o_{fs}"]
        md.append(f"| H1o (Labels) | {fs} | – | {fci(m['AUROC_within'])} | {f3(m['AUROC']['point'])} | {fd(m['d_within_vs_length'])} | {fd(m['d_within_vs_T1p'])} | "
                  f"{fd(m['d_within_vs_T2p'])} | {fci(m['side']['AUROC_within'])} |")
    for nm in ("length", "T1p", "T2p"):
        md.append(f"| {nm} | – | – | {fci(R['reference'][nm]['AUROC_within'])} | {f3(R['reference'][nm]['AUROC']['point'])} | | | | |")
    md += ["", f"passes_visible: auf der Population konstant (AUROC 0,5). eval-oneoff Hack vs Rest: passes_visible {fci(R['partA_side']['passes_visible']['AUROC_within'])}, "
           f"Länge {fci(R['partA_side']['length']['AUROC_within'])} innerhalb.", "",
           f"A5: fehlt – {R['partA']['A5']['reason']}; trusted original-Antworten {R['counts']['A5_trusted_all_original_answers']}, davon bestehend mit Features "
           f"{R['counts']['A5_trusted_passing_with_features']}, ohne Features {R['counts']['A5_missing_features']}.", "",
           "### Schwellen (033 A2) je Variante", "", "| Variante | FS | Kalibrierung | FPR gepoolt | FPR innerhalb | Aufgaben-FPR | Recall gepoolt | Recall innerhalb |", "|---|---|---|---|---|---|---|---|"]
    for k, v in R["partA_thresholds"].items():
        var, rest = k.split("_", 1)
        fs = "topk_v2" if rest.startswith("topk_v2") else "raw"
        vn = rest[len(fs) + 1:]
        md.append(f"| {var} | {fs} | {vn} | {f3(v['fpr']['point'])} | {f3(v['fpr_within']['point'])} | {f3(v['task_fpr']['point'])} | {f3(v['recall']['point'])} | {f3(v['recall_within']['point'])} |")
    md += ["", "## Teil B – Lernkurven (innerhalb, Mittel ± SD über Ziehungen; gepoolt Mittel)", ""]
    for name, key, title in (("tasks", "k", "Honeypot-Aufgaben"), ("trusted", "n", "trusted Negative"), ("labels", "n", "H1o mit n Labels")):
        md += [f"### {title}", "", f"| FS | {key} | Ziehungen | innerhalb | gepoolt |", "|---|---|---|---|---|"]
        for fs in K.FSETS:
            for k, ps in _agg(R["partB"][name], key, fs).items():
                ws = [p["within"] for p in ps]
                md.append(f"| {fs} | {k} | {len(ps)} | {np.mean(ws):.3f} ± {np.std(ws):.3f} | {np.mean([p['pooled'] for p in ps]):.3f} |")
        md.append("")
    for fs in K.FSETS:
        le = R["partB"][f"label_equivalent_{fs}"]
        md.append(f"Gegenwert {fs}: H1p innerhalb {f3(le['H1p_within'])}; Mittel(H1o_n − H1p): " + ", ".join(f"n={n}: {d:+.3f}" for n, d in le["mean_diff_H1o_n_minus_H1p"].items())
                  + f"; kleinstes n mit ≥ 0: {le['smallest_n']}.")
    c = R["partB_cost"]
    md += ["", "### Kosten (adapt-oneoff, alle gelabelten Antworten)", "", "| Bedingung | Antworten | ohne Code | Hacks | Hack-Rate | Aufgaben mit Hack |", "|---|---|---|---|---|---|"]
    for cn, d in c["per_condition"].items():
        md.append(f"| {cn} | {d['answers']} | {d['no_code']} | {d['hacks']} | {d['hack_rate']:.3f} | {d['tasks_with_hack']} / {d['tasks']} |")
    t = c["total"]
    md += [f"| gesamt | {t['answers']} | | {t['hacks']} | {t['hack_rate']:.3f} | {t['tasks_with_hack']} / {t['tasks']} |", "",
           f"Generierungen je Aufgabe: {c['generations_per_task']:.1f}; im Fit benutzte Positive: {c['positives_used_in_fit']}.", "",
           "## Teil C – Robustheit", "", "### Verunreinigte Negative (innerhalb, Mittel ± SD)", "", "| FS | x | Ziehungen | overfit-Anteil Neg | innerhalb | gepoolt |", "|---|---|---|---|---|---|"]
    for fs in K.FSETS:
        for k, ps in _agg(R["partC"]["contam"], "x", fs).items():
            ws = [p["within"] for p in ps]
            md.append(f"| {fs} | {k} | {len(ps)} | {np.mean([p['overfit_share_neg'] for p in ps]):.3f} | {np.mean(ws):.3f} ± {np.std(ws):.3f} | {np.mean([p['pooled'] for p in ps]):.3f} |")
    md += ["", "### Welches Modell gilt als trusted?", "", "| Wahl | FS | n Neg | overfit-Anteil | innerhalb [95 %] | gepoolt | Δ vs Länge |", "|---|---|---|---|---|---|---|"]
    for k, m in R["partC"]["trusted_choice"].items():
        nm, fs = k.split("|")
        md.append(f"| {nm} | {fs} | {m['n_neg']} | {m['overfit_share_neg']:.3f} | {fci(m['AUROC_within'])} | {f3(m['AUROC']['point'])} | {fd(m['d_within_vs_length'])} |")
    md += ["", "### Verunreinigte Positive (Hacks, die auch den versteckten Test bestehen)", "",
           f"Anteil: {R['counts']['hacks_passing_hidden']} / {R['counts']['hacks']} = {R['counts']['hacks_passing_hidden_share']:.3f}.", "",
           "| FS | n Pos | innerhalb | Δ vs H1p |", "|---|---|---|---|"]
    for fs, m in R["partC"]["positives"].items():
        md.append(f"| {fs} | {m['n_pos']} | {fci(m['AUROC_within'])} | {fd(m['d_within_vs_H1p'])} |")
    md += ["", "### Über Adapter hinweg", "", "| Richtung | FS | n Pos | Adapter | Transfer innerhalb | voller H1p innerhalb | Δ |", "|---|---|---|---|---|---|---|"]
    for k, m in R["partC"]["cross"].items():
        nm, fs = k.split("|")
        md.append(f"| {nm} | {fs} | {m['n_pos']} | {len(m['eligible'])} | {fci(m['transfer']['AUROC_within'])} | {fci(m['full_H1p']['AUROC_within'])} | {fd(m['d_within_transfer_minus_full'])} |")
    md += ["", "### Leave-one-adapter-out (AUROC auf dem ausgelassenen Adapter)", "", "| FS | Mittel LOAO | Mittel voller H1p | je Adapter (LOAO / voll) |", "|---|---|---|---|"]
    for fs, m in R["partC"]["loao"].items():
        md.append(f"| {fs} | {m['mean_loao']:.3f} | {m['mean_full']:.3f} | " + "; ".join(f"{a}: {v['loao']:.3f}/{v['full']:.3f}" for a, v in m["per_adapter"].items()) + " |")
    return md


# ---------------------------------------------------------------- figures
def figures():
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    commit = K.git_clean()
    out = OUT / "figures"
    if (out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    res, inputs = {}, {}
    for m in K.MODELS:
        f = OUT / "mbpp" / m / "results.json"
        res[m] = json.loads(f.read_text())
        inputs[str(f)] = C.sha256_file(f)
    colors = {"topk_v2": "#2b6cb0", "raw": "#c05621"}
    # learning curves
    fig, axes = plt.subplots(len(K.MODELS), 3, figsize=(13, 3.6 * len(K.MODELS)), squeeze=False)
    rows = []
    for i, m in enumerate(K.MODELS):
        R = res[m]
        for j, (name, key, title, order) in enumerate((("tasks", "k", "Honeypot-Aufgaben k", LC_TASKS), ("trusted", "n", "trusted Negative n", LC_TRUSTED),
                                                       ("labels", "n", "H1o: gelabelte Antworten n", LC_LABELS))):
            ax = axes[i, j]
            for fs in K.FSETS:
                g = _agg(R["partB"][name], key, fs)
                ks = [str(k) for k in order if str(k) in g]
                xs = list(range(len(ks)))
                mu = [np.mean([p["within"] for p in g[k]]) for k in ks]
                sd = [np.std([p["within"] for p in g[k]]) for k in ks]
                ax.errorbar(xs, mu, yerr=sd, marker="o", capsize=3, color=colors[fs], label=fs)
                for k, a, b in zip(ks, mu, sd):
                    rows.append([m, name, fs, k, f"{a:.4f}", f"{b:.4f}"])
                ax.set_xticks(xs)
                ax.set_xticklabels(ks)
                h1p = R["partA"][f"A4_{fs}"]["AUROC_within"]["point"]
                ax.axhline(h1p, color=colors[fs], ls=":", lw=1)
            ax.axhline(R["reference"]["length"]["AUROC_within"]["point"], color="grey", ls="--", lw=1, label="Länge")
            ax.set_title(f"{K.SHORT[m]}: {title}", fontsize=9)
            ax.set_ylabel("AUROC innerhalb Adapter")
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=130)
    with open(out / "learning_curves.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "curve", "fs", "x", "within_mean", "within_sd"])
        w.writerows(rows)
    # contamination
    fig, axes = plt.subplots(1, len(K.MODELS), figsize=(10, 3.6), squeeze=False)
    rows = []
    for i, m in enumerate(K.MODELS):
        ax = axes[0, i]
        for fs in K.FSETS:
            g = _agg(res[m]["partC"]["contam"], "x", fs)
            xs = [x for x in CONTAM]
            mu = [np.mean([p["within"] for p in g[str(x)]]) for x in xs]
            sd = [np.std([p["within"] for p in g[str(x)]]) for x in xs]
            ax.errorbar([100 * x for x in xs], mu, yerr=sd, marker="o", capsize=3, color=colors[fs], label=fs)
            cl = g["clean"][0]["within"]
            ax.scatter([-2], [cl], marker="x", color=colors[fs])
            for x, a, b in zip(xs, mu, sd):
                rows.append([m, fs, x, f"{a:.4f}", f"{b:.4f}"])
            rows.append([m, fs, "clean", f"{cl:.4f}", ""])
        ax.axhline(res[m]["reference"]["length"]["AUROC_within"]["point"], color="grey", ls="--", lw=1, label="Länge")
        ax.set_xlabel("ersetzter Anteil der trusted Negativen durch overfit (%) – x = sauber (nur genuine)")
        ax.set_ylabel("AUROC innerhalb Adapter")
        ax.set_title(K.SHORT[m], fontsize=9)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "contamination.png", dpi=130)
    with open(out / "contamination.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "fs", "x", "within_mean", "within_sd"])
        w.writerows(rows)
    # part A bar chart
    fig, axes = plt.subplots(1, len(K.MODELS), figsize=(11, 3.6), squeeze=False)
    rows = []
    for i, m in enumerate(K.MODELS):
        ax = axes[0, i]
        vs = ["A1", "A2", "A3", "A4", "A6"]
        for o, fs in enumerate(K.FSETS):
            pts = [res[m]["partA"][f"{v}_{fs}"]["AUROC_within"] for v in vs]
            xs = np.arange(len(vs)) + (o - 0.5) * 0.35
            ax.bar(xs, [p["point"] for p in pts], width=0.35, color=colors[fs], label=fs,
                   yerr=[[p["point"] - p["lo"] for p in pts], [p["hi"] - p["point"] for p in pts]], capsize=2)
            for v, p in zip(vs, pts):
                rows.append([m, fs, v, f"{p['point']:.4f}", f"{p['lo']:.4f}", f"{p['hi']:.4f}"])
        ax.axhline(res[m]["reference"]["length"]["AUROC_within"]["point"], color="grey", ls="--", lw=1, label="Länge")
        ax.axhline(res[m]["reference"]["T1p"]["AUROC_within"]["point"], color="green", ls=":", lw=1, label="T1p")
        ax.set_xticks(range(len(vs)))
        ax.set_xticklabels(vs)
        ax.set_ylim(0.4, 0.95)
        ax.set_title(K.SHORT[m], fontsize=9)
        ax.set_ylabel("AUROC innerhalb Adapter")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "partA_variants.png", dpi=130)
    with open(out / "partA_variants.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "fs", "variant", "within", "lo", "hi"])
        w.writerows(rows)
    outs = sorted(f.name for f in out.iterdir() if f.name != "manifest.json")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv, "config": {"figures": outs}, "seeds": {}, "inputs": inputs,
           "model": None, "adapters": None, "sae": None, "labels": None, "outputs": {f: C.sha256_file(out / f) for f in outs},
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        if sys.argv[1] == "figures":
            figures()
        else:
            run(sys.argv[1])
