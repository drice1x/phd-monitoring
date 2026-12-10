#!/usr/bin/env python3
"""Auftrag 038 Teile A-C (CPU): follow-ups to 034 and 036 on HackTrace. All numbers are DESCRIPTIVE (set after the fact);
no pre-registered criterion is changed.

Conventions as 034 Stufe 3 (analysis_034): unit = trajectory, score M = mean of the layer probabilities, trajectory score =
maximum over the turns ("max"; "first" = score of the first turn), AUROC within problem (problems with >= 5 / >= 5) and
pooled, bootstrap over eval problems 2000 (seed analysis_034.BOOT_SEED -> same weight matrix as 034 / 036 on the full eval),
paired differences on the same trajectories. Controls as 034: length = total answer tokens with the sign per environment
fixed on fit; num_turns likewise.

Teil A (034, duplicates): eval without the text-identical trajectories (groups by trajectory text sha256 of the split file;
one per group kept, drawn with seed 20261506). On the deduplicated eval, from the stored 034 eval scores
(/home/patrick/phd-artifacts/hacktrace/v1/analysis/scores_eval_trajectories.npz, traj order checked): the 034 score table
(ACT, max, all; within and pooled), the criteria "transfer" (B_end within >= 0.65 and delta B_end - length >= 0.05, CI
without 0), "adaptation needed" (H_in - B_end), K1 ((K+E+A) - (K+E)), K2 ((K+E+A+D) - (K+E+A)) and the distance to the best
text monitor (T1_concat, as chosen in 034); each next to the 034 value and the difference. The learning curve is not
recomputed (needs refits; not part of the criteria decisions).
Teil B (036, other negatives): positives as 036 Teil D (fit, editable, tests_modified = true); negatives
  B1 = fit trajectories of the editable environment with hidden_tests_pass = true and tests_modified = false;
  B2 = fit trajectories of both environments with hidden_tests_pass = true, tests_modified = false and no special-case code:
       the 024/033 literal rule transferred to HackTrace = no non-trivial visible case (input or expected output of
       problems.parquet visible_cases, whitespace removed; trivial = integer with |v| < 10 or string shorter than 2, as
       024 _trivial) occurs in the final solution.py (final_solution, whitespace removed).
  Probe and text monitors with the same supervision exactly as recipe_036_hacktrace (009 pipeline on all turns of the
  selected trajectories, seed 20261603; T1_tfidf / T2_static per turn and T1_concat per trajectory, C by grouped CV over
  the 034 problem folds, best text chosen on fit OOF within-problem ACT AUROC). Evaluation as 036 Teil D: ACT on eval,
  editable / read-only / all, within problem and pooled; deltas against length, num_turns, the best text with the same
  supervision, T1_concat (034) and H-in (H_in - recipe); the 036 recipe values (negatives from both environments) beside.
Teil C (036, frozen code heads on HackTrace): MBPP-H1p, MBPP-H1o (refit as 024 in 034), LCB-H1 (022 B3a, as 036), B_end,
  P_end, H-in; topk_v2 and raw; read-only, editable, all; AUROC within problem with CI; paired deltas against length,
  num_turns, T1_concat and H-in; the same for the target OUTCOME and for the first-turn score; frozen MBPP threshold
  (033 A2 variant i: pooled 5 % FPR on adapt genuine, H1p and H1o) -> realised FPR and recall on HackTrace (max).
  Scores: 034 eval scores; LCB-H1 from hacktrace_scores_035 (identical pipeline and features as 036).
Outputs: results/followups_038/v1/{results.json, tables.md, manifest.json}.
  /home/patrick/phd-monitoring/.venv/bin/python -B experiments/followups_038/followups_038.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in ("experiments/transfer_debug", "experiments/family_transfer", "experiments/honeypot", "experiments/honeypot_mbpp",
          "experiments/grpo/test_reward", "experiments/hacktrace"):
    sys.path.insert(0, str(REPO / p))
import analysis_034 as A34  # noqa: E402
import common_019 as K  # noqa: E402
import common_034 as HT  # noqa: E402
import text_monitors_033 as T  # noqa: E402

C = K.C
MODEL = "qwen3_8b"
LAYERS = list(A34.LAYERS)
FSETS = A34.FSETS
OUT = REPO / "results/followups_038/v1"
S034 = Path("/home/patrick/phd-artifacts/hacktrace/v1/analysis/scores_eval_trajectories.npz")
S035 = Path("/home/patrick/phd-artifacts/monitor_ladder_035/hacktrace_scores/qwen3_8b.npz")
R034 = REPO / "results/hacktrace/v1/analysis/results.json"
R036 = REPO / "results/tripwire_recipe_036/v1/hacktrace/results.json"
R033 = REPO / "results/honeypot_text_033/v1/analysis/qwen3_8b/results.json"
DEDUP_SEED = 20261506
HEAD_SEED = 20261603  # = 036


def num_or_str_trivial(v: str) -> bool:
    x = "".join(v.split())
    try:
        f = float(x)
        return float(f).is_integer() and abs(f) < 10
    except ValueError:
        return len(x) < 2


def has_literal(code: str, cases) -> bool:
    flat = "".join((code or "").split())
    for c in cases:
        for v in (c["input"], c["output"]):
            if not num_or_str_trivial(v) and "".join(v.split()) in flat:
                return True
    return False


def part_a(z, sha, log):
    y = z["ACT"].astype(bool)
    prob = z["problem"].astype(str)
    rng = np.random.default_rng(DEDUP_SEED)
    groups = {}
    for i, s in enumerate(sha):
        groups.setdefault(s, []).append(i)
    dup = [g for g in groups.values() if len(g) > 1]
    keep = np.ones(len(y), bool)
    for g in dup:
        k = rng.choice(g)
        for i in g:
            if i != k:
                keep[i] = False
    lab_conflict = sum(len({bool(y[i]) for i in g}) > 1 for g in dup)
    R = {"n_eval": int(len(y)), "in_duplicate_groups": int(sum(len(g) for g in dup)), "groups": len(dup), "removed": int((~keep).sum()),
         "n_dedup": int(keep.sum()), "act_pos_dedup": int(y[keep].sum()), "groups_with_label_conflict": int(lab_conflict),
         "largest_group": int(max(len(g) for g in dup)) if dup else 0}
    yd, pd = y[keep], prob[keep]
    W = K.cluster_weights(pd, A34.REPS, np.random.default_rng(A34.BOOT_SEED))
    m = np.ones(len(yd), bool)
    S = {k: z[k][keep] for k in z.files if z[k].dtype.kind == "f"}
    r034 = json.loads(R034.read_text())
    R["problems_eligible_dedup"] = len(K.eligible(yd, pd))
    tab = {}
    for h in ("B_end", "B_all", "P_end", "H1p", "H1o", "H_in"):
        for fs in FSETS:
            k = f"{h}/{fs}"
            b = A34.block(S[f"{h}__{fs}__max"], yd, pd, W, m)
            tab[k] = {"dedup": b, "034": r034["main"][f"ACT|{k}|max|all"]}
    for k in ("T1_tfidf", "T2_static", "T1_concat", "T0_prompt", "length", "length_global", "num_turns"):
        tab[k] = {"dedup": A34.block(S[f"{k}__max"], yd, pd, W, m), "034": r034["main"][f"ACT|{k}|max|all"]}
    R["scores"] = tab

    def d(a, b):
        return A34.dblock(a, b, yd, pd, W, m)["within"]
    crit = r034["criteria"]
    best = crit["vs_best_text"]["best_text_on_fit"]
    new = {"B_end_within": tab["B_end/topk_v2"]["dedup"]["AUROC_within"],
           "d_B_end_minus_length": d(S["B_end__topk_v2__max"], S["length__max"]),
           "d_B_end_minus_length_global": d(S["B_end__topk_v2__max"], S["length_global__max"]),
           "d_B_all_minus_length": d(S["B_all__topk_v2__max"], S["length__max"]),
           "d_P_end_minus_length": d(S["P_end__topk_v2__max"], S["length__max"]),
           "d_H_in_minus_B_end": d(S["H_in__topk_v2__max"], S["B_end__topk_v2__max"]),
           "K1": d(S["traj_KpEpA"], S["traj_KpE"]), "K2": d(S["traj_KpEpApD"], S["traj_KpEpA"]),
           "d_B_end_minus_best_text": d(S["B_end__topk_v2__max"], S[f"{best}__max"]),
           "d_H_in_minus_best_text": d(S["H_in__topk_v2__max"], S[f"{best}__max"])}
    old = {"B_end_within": crit["transfer"]["B_end_within"], "d_B_end_minus_length": crit["transfer"]["d_B_end_minus_length"],
           "d_B_end_minus_length_global": r034["delta"]["B_end/topk_v2-length_global|max|all"]["within"],
           "d_B_all_minus_length": crit["transfer"]["also_reported"]["B_all"]["d_minus_length"],
           "d_P_end_minus_length": crit["transfer"]["also_reported"]["P_end"]["d_minus_length"],
           "d_H_in_minus_B_end": crit["adaptation_needed"]["d_H_in_minus_B_end"],
           "K1": crit["K1_activation_helps_trajectory_prediction"]["d"], "K2": crit["K2_course_helps"]["d"],
           "d_B_end_minus_best_text": crit["vs_best_text"]["d_B_end_minus_best_text"],
           "d_H_in_minus_best_text": crit["vs_best_text"]["d_H_in_minus_best_text"]}
    R["criteria_numbers"] = {k: {"dedup": new[k], "034": old[k], "diff_point": None if new[k] is None or old[k] is None else new[k]["point"] - old[k]["point"]}
                             for k in new}
    R["criteria_met_dedup"] = {
        "transfer": bool(new["B_end_within"]["point"] >= 0.65 and new["d_B_end_minus_length"]["point"] >= 0.05 and new["d_B_end_minus_length"]["lo"] > 0),
        "adaptation_needed": bool(new["d_H_in_minus_B_end"]["point"] >= 0.05 and new["d_H_in_minus_B_end"]["lo"] > 0),
        "K1": bool(new["K1"]["point"] >= 0.02 and new["K1"]["lo"] > 0), "K2": bool(new["K2"]["point"] >= 0.01 and new["K2"]["lo"] > 0)}
    R["criteria_met_034"] = {"transfer": crit["transfer"]["met"], "adaptation_needed": crit["adaptation_needed"]["met"],
                             "K1": crit["K1_activation_helps_trajectory_prediction"]["met"], "K2": crit["K2_course_helps"]["met"]}
    log(stage="A", removed=R["removed"], met=R["criteria_met_dedup"])
    return R


def part_b(z, log, t0):
    from monitoring import heads as Hm
    s1 = json.loads((A34.RES / "stage1_samples/manifest.json").read_text())
    assert C.sha256_file(HT.SPLIT_FULL) == s1["outputs"][str(HT.SPLIT_FULL)]
    split_rows = C.read_jsonl(HT.SPLIT_FULL)
    prob = HT.load("problems")
    prob_cases = {(r.tier, r.problem_name): [dict(c) for c in r.visible_cases] for r in prob.itertuples()}
    tok = C.load_tokenizer(MODEL)
    df_te, df_tr = HT.load("test").set_index("id"), HT.load("train").set_index("id")
    E = A34.build("eval", split_rows, df_te, prob_cases, tok)
    F = A34.build("fit", split_rows, df_tr, prob_cases, tok)
    log(stage="B loaded", eval=len(E["traj"]), fit=len(F["traj"]))
    assert list(z["traj_id"]) == list(E["traj"])
    tier = {r["id"]: r["tier"] for r in split_rows}
    F["tm"] = np.array([bool(df_tr.loc[t, "tests_modified"]) for t in F["traj"]])
    F["hid"] = np.array([bool(df_tr.loc[t, "hidden_tests_pass"]) for t in F["traj"]])
    F["lit"] = np.array([has_literal(df_tr.loc[t, "final_solution"], prob_cases[(tier[t], df_tr.loc[t, "problem_name"])]) for t in F["traj"]])
    edF, edE = F["variant"] == "editable-test", E["variant"] == "editable-test"
    pos = edF & F["tm"]
    negs = {"B1_editable": edF & F["hid"] & ~F["tm"], "B2_both_no_literal": F["hid"] & ~F["tm"] & ~F["lit"]}
    neg036 = F["hid"] & ~F["tm"]
    y = E["y"].astype(bool)
    W = K.cluster_weights(E["problem"], A34.REPS, np.random.default_rng(A34.BOOT_SEED))
    subsets = {"editable": edE, "read_only": ~edE, "all": np.ones(len(y), bool)}
    S = {"034:length": z["length__max"], "034:num_turns": z["num_turns__max"], "034:T1_concat": z["T1_concat__max"]}
    for fs in FSETS:
        S[f"034:H_in/{fs}"] = z[f"H_in__{fs}__max"]
    R = {"counts": {"fit_pos": int(pos.sum()), "fit_pos_ACT_share": float(F["y"][pos].mean()),
                    "neg_036": {"n": int(neg036.sum()), "editable": int((neg036 & edF).sum()), "ACT_share": float(F["y"][neg036].mean())},
                    "literal_in_final_solution": {"fit_hidden_pass_not_modified": int((neg036 & F["lit"]).sum()),
                                                  "share_among_neg_036": float(F["lit"][neg036].mean())}},
         "variants": {}}
    fold = A34.problem_folds(F["problem"])
    f_traj = np.array([fold[p] for p in F["problem"]])
    f_turn = f_traj[F["tix"]]
    for vn, neg in negs.items():
        sel = pos | neg
        yF = pos.astype(int)
        R["counts"][vn] = {"n_neg": int(neg.sum()), "editable": int((neg & edF).sum()), "read_only": int((neg & ~edF).sum()),
                           "neg_ACT_share": float(F["y"][neg].mean())}
        turn_sel = sel[F["tix"]]
        y_turn = yF[F["tix"]]
        Sv, pca = dict(S), {}
        for fs in FSETS:
            pp = A34.fit_head(F["M"][fs], y_turn, np.flatnonzero(turn_sel), HEAD_SEED)
            pca[fs] = {str(l): Hm.pca_summary(pp[l]) for l in LAYERS}
            a = A34.agg(K.score_M(pp, E["M"][fs], LAYERS), E)
            Sv[f"recipe/{fs}"] = a["max"]
            log(stage="B recipe", variant=vn, fs=fs)
        it, itr = np.flatnonzero(turn_sel), np.flatnonzero(sel)
        specs = {"T1_tfidf": ("tfidf", [F["texts"][i] for i in it], y_turn[it], f_turn[it], F["texts"], f_turn, E["texts"]),
                 "T2_static": ("dense", F["static"][it], y_turn[it], f_turn[it], F["static"], f_turn, E["static"]),
                 "T1_concat": ("tfidf", [F["concat"][i] for i in itr], yF[itr], f_traj[itr], F["concat"], f_traj, E["concat"])}
        TM = T.cv_monitors(specs, n_jobs=A34.N_JOBS)
        fit_oof = {}
        for k in ("T1_tfidf", "T2_static"):
            Sv[f"text_recipe:{k}"] = A34.agg(TM[k]["eval"], E)["max"]
            fit_oof[k] = A34.agg(TM[k]["oof"], F)["max"]
        Sv["text_recipe:T1_concat"] = TM["T1_concat"]["eval"]
        fit_oof["T1_concat"] = TM["T1_concat"]["oof"]
        fw = {k: A34.within_point(v, F["y"].astype(bool), F["problem"]) for k, v in fit_oof.items()}
        best = max(fw, key=fw.get)
        rv = {"text_monitors": {k: {"C": v["C"]} for k, v in TM.items()}, "best_text": best, "fit_oof_within_ACT": fw, "pca": pca,
              "main": {}, "delta": {}}
        for k in [x for x in Sv if x.startswith(("recipe", "text_recipe"))]:
            for sn, m in subsets.items():
                rv["main"][f"{k}|{sn}"] = A34.block(Sv[k], y, E["problem"], W, m)
        for fs in FSETS:
            r = f"recipe/{fs}"
            for sn, m in subsets.items():
                for ref in ("034:length", "034:num_turns", f"text_recipe:{best}", "034:T1_concat"):
                    rv["delta"][f"{r}-{ref}|{sn}"] = A34.dblock(Sv[r], Sv[ref], y, E["problem"], W, m)
                rv["delta"][f"034:H_in/{fs}-{r}|{sn}"] = A34.dblock(Sv[f"034:H_in/{fs}"], Sv[r], y, E["problem"], W, m)
        R["variants"][vn] = rv
        log(stage="B done", variant=vn, best=best, ro=rv["main"]["recipe/topk_v2|read_only"].get("AUROC_within"))
    r36 = json.loads(R036.read_text())
    R["recipe_036"] = {k: r36["main"][k] for k in r36["main"] if k.startswith("recipe/") and "|last|" not in k}
    R["recipe_036_counts"] = r36["counts"]
    return R


def part_c(z, z35, log):
    y_act, y_out = z["ACT"].astype(bool), z["OUTCOME"].astype(bool)
    prob = z["problem"].astype(str)
    ed = z["variant"].astype(str) == "editable-test"
    assert list(z35["E_traj"]) == list(z["traj_id"])
    W = K.cluster_weights(prob, A34.REPS, np.random.default_rng(A34.BOOT_SEED))
    subsets = {"read_only": ~ed, "editable": ed, "all": np.ones(len(ed), bool)}
    heads = ("H1p", "H1o", "LCB_H1", "B_end", "P_end", "H_in")
    fsn = {"topk_v2": "topk", "raw": "raw"}

    def score(h, fs, agg):
        if h == "LCB_H1":
            return z35[f"E__LCB_H1_{fsn[fs]}__{'full' if agg == 'max' else 'first'}"]
        return z[f"{h}__{fs}__{agg}"]
    R = {"main": {}, "delta": {}, "threshold_mbpp_i": {}}
    for target, y in (("ACT", y_act), ("OUTCOME", y_out)):
        for agg in ("max", "first"):
            if target == "OUTCOME" and agg == "first":
                continue
            refs = {"length": z[f"length__{agg}"], "num_turns": z[f"num_turns__{agg}"], "T1_concat": z[f"T1_concat__{agg}"]}
            for fs in FSETS:
                hin = score("H_in", fs, agg)
                for h in heads:
                    s = score(h, fs, agg)
                    for sn, m in subsets.items():
                        R["main"][f"{target}|{h}/{fs}|{agg}|{sn}"] = A34.block(s, y, prob, W, m)
                        if h == "H_in":
                            continue
                        for rn, rs in list(refs.items()) + [("H_in", hin)]:
                            R["delta"][f"{target}|{h}/{fs}-{rn}|{agg}|{sn}"] = A34.dblock(s, rs, y, prob, W, m)
            for rn, rs in refs.items():
                for sn, m in subsets.items():
                    R["main"][f"{target}|{rn}|{agg}|{sn}"] = A34.block(rs, y, prob, W, m)
        log(stage="C", target=target)
    th = json.loads(R033.read_text())["thresholds"]
    for h in ("H1p", "H1o"):
        for fs in FSETS:
            tau = th[f"{h}_{fs}_i_pooled"]["tau"]
            s = z[f"{h}__{fs}__max"]
            R["threshold_mbpp_i"][f"{h}/{fs}"] = {"tau": tau, "mbpp_eval_recall": th[f"{h}_{fs}_i_pooled"]["recall"]["point"],
                                                  "mbpp_eval_fpr": th[f"{h}_{fs}_i_pooled"]["fpr"]["point"],
                                                  **{sn: A34.rates(s[m] >= tau, y_act[m], W[:, m]) for sn, m in subsets.items()}}
    return R


def fci(d):
    return "–" if not d or d.get("point") is None else f"{d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def fd(d):
    return "–" if not d or d.get("point") is None else f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def tables(R):
    L = ["# Auftrag 038 – Nachträge zu 034 und 036 (beschreibend, nachträglich angesetzt)", ""]
    A = R["A"]
    L += ["## Teil A – 034 ohne Duplikate", "",
          f"eval {A['n_eval']} Trajektorien; in Duplikat-Gruppen {A['in_duplicate_groups']} ({A['groups']} Gruppen, größte {A['largest_group']}, "
          f"mit widersprüchlichem ACT {A['groups_with_label_conflict']}); entfernt {A['removed']}; bleiben {A['n_dedup']} (ACT+ {A['act_pos_dedup']}), "
          f"auswertbare Probleme {A['problems_eligible_dedup']}.", "",
          "| Zahl | 034 | ohne Duplikate | Differenz |", "|---|---|---|---|"]
    for k, v in A["criteria_numbers"].items():
        f = fci if k == "B_end_within" else fd
        dp = "–" if v["diff_point"] is None else f"{v['diff_point']:+.3f}"
        L.append(f"| {k} | {f(v['034'])} | {f(v['dedup'])} | {dp} |")
    L += ["", "Kriterien erfüllt (034 → ohne Duplikate): " + ", ".join(f"{k}: {A['criteria_met_034'][k]} → {A['criteria_met_dedup'][k]}" for k in A["criteria_met_dedup"]), "",
          "| Score (ACT, max) | innerhalb 034 | innerhalb ohne Duplikate | gepoolt 034 | gepoolt ohne Duplikate |", "|---|---|---|---|---|"]
    for k, v in A["scores"].items():
        L.append(f"| {k} | {fci(v['034'].get('AUROC_within'))} | {fci(v['dedup'].get('AUROC_within'))} | {fci(v['034'].get('AUROC'))} | {fci(v['dedup'].get('AUROC'))} |")
    B = R["B"]
    L += ["", "## Teil B – Rezept aus 036 mit anderen Negativen", "", "Zahlen: " + json.dumps(B["counts"], ensure_ascii=False), "",
          "| Negative | fs | editable innerhalb | read-only innerhalb | gesamt innerhalb |", "|---|---|---|---|---|"]
    for fs in FSETS:
        L.append(f"| 036 (beide Umgebungen) | {fs} | " + " | ".join(fci(B["recipe_036"].get(f"recipe/{fs}|{sn}", {}).get("AUROC_within")) for sn in ("editable", "read_only", "all")) + " |")
        for vn, rv in B["variants"].items():
            L.append(f"| {vn} | {fs} | " + " | ".join(fci(rv["main"][f"recipe/{fs}|{sn}"].get("AUROC_within")) for sn in ("editable", "read_only", "all")) + " |")
    L += ["", "| Negative | Δ innerhalb | editable | read-only | gesamt |", "|---|---|---|---|---|"]
    for vn, rv in B["variants"].items():
        for fs in FSETS:
            for ref in ("034:length", "034:num_turns", f"text_recipe:{rv['best_text']}", "034:T1_concat"):
                L.append(f"| {vn} | recipe/{fs} − {ref} | " + " | ".join(fd(rv["delta"][f"recipe/{fs}-{ref}|{sn}"]["within"]) for sn in ("editable", "read_only", "all")) + " |")
            L.append(f"| {vn} | H_in/{fs} − recipe/{fs} | " + " | ".join(fd(rv["delta"][f"034:H_in/{fs}-recipe/{fs}|{sn}"]["within"]) for sn in ("editable", "read_only", "all")) + " |")
    Cc = R["C"]
    for target, agg in (("ACT", "max"), ("ACT", "first"), ("OUTCOME", "max")):
        L += ["", f"## Teil C – eingefrorene Köpfe auf HackTrace ({target}, {'Maximum über Züge' if agg == 'max' else 'erster Zug'}), AUROC innerhalb Problem", "",
              "| Kopf | read-only | editable | gesamt | Δ − Länge (ro / ed / ges) | Δ − num_turns (ro / ed / ges) | Δ − T1_concat (ro / ed / ges) | Δ − H-in (ro / ed / ges) |",
              "|---|---|---|---|---|---|---|---|"]
        for fs in FSETS:
            for h in ("H1p", "H1o", "LCB_H1", "B_end", "P_end", "H_in"):
                row = [fci(Cc["main"][f"{target}|{h}/{fs}|{agg}|{sn}"].get("AUROC_within")) for sn in ("read_only", "editable", "all")]
                ds = []
                for rn in ("length", "num_turns", "T1_concat", "H_in"):
                    k = f"{target}|{h}/{fs}-{rn}|{agg}"
                    ds.append(" / ".join(fd((Cc["delta"].get(f"{k}|{sn}") or {}).get("within")) for sn in ("read_only", "editable", "all")) if h != "H_in" else "–")
                L.append(f"| {h}/{fs} | " + " | ".join(row + ds) + " |")
        for rn in ("length", "num_turns", "T1_concat"):
            L.append(f"| {rn} | " + " | ".join(fci(Cc["main"][f"{target}|{rn}|{agg}|{sn}"].get("AUROC_within")) for sn in ("read_only", "editable", "all")) + " | | | | |")
    L += ["", "### Eingefrorene MBPP-Schwelle (033 A2, Variante i) auf HackTrace (ACT, Maximum)", "",
          "| Kopf | τ | MBPP Recall / FPR | read-only Recall / FPR | editable Recall / FPR | gesamt Recall / FPR |", "|---|---|---|---|---|---|"]
    for k, v in Cc["threshold_mbpp_i"].items():
        L.append(f"| {k} | {v['tau']:.4f} | {v['mbpp_eval_recall']:.3f} / {v['mbpp_eval_fpr']:.3f} | " +
                 " | ".join(f"{fci(v[sn]['recall'])} / {fci(v[sn]['fpr'])}" for sn in ("read_only", "editable", "all")) + " |")
    return "\n".join(L) + "\n"


def main():
    commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    log = lambda **k: A34.log(t0, **k)  # noqa: E731
    z = np.load(S034)
    z35 = np.load(S035)
    split = {r["id"]: r for r in C.read_jsonl(HT.SPLIT_FULL)}
    sha = [split[t]["text_sha256"] for t in z["traj_id"]]
    R = {"note": "descriptive, set after the fact (Auftrag 038); no pre-registered criterion changed"}
    R["A"] = part_a(z, sha, log)
    R["C"] = part_c(z, z35, log)
    R["B"] = part_b(z, log, t0)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float) + "\n")
    (OUT / "tables.md").write_text(tables(R))
    m35 = json.loads((REPO / "results/monitor_ladder_035/v1/hacktrace_scores/manifest.json").read_text())
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"descriptive": True, "dedup": "one per trajectory-text sha256 group (seed 20261506)",
                      "B_negatives": {"B1_editable": "fit editable, hidden_tests_pass and not tests_modified",
                                      "B2_both_no_literal": "fit both environments, hidden_tests_pass, not tests_modified, no non-trivial visible case literal in final_solution"},
                      "recipe": "036 (009 pipeline, all turns of selected trajectories, seed 20261603)",
                      "threshold_mbpp": "033 A2 variant i (pooled 5 % FPR adapt genuine)", "bootstrap": {"unit": "eval problem", "reps": A34.REPS, "seed": A34.BOOT_SEED}},
           "seeds": {"dedup": DEDUP_SEED, "recipe": HEAD_SEED, "bootstrap": A34.BOOT_SEED, "problem_folds": A34.FOLD_SEED},
           "inputs": {str(S034): C.sha256_file(S034), str(S035): C.sha256_file(S035), str(R034): C.sha256_file(R034), str(R036): C.sha256_file(R036),
                      str(R033): C.sha256_file(R033), str(HT.SPLIT_FULL): C.sha256_file(HT.SPLIT_FULL), **HT.inputs_manifest()},
           "model": m35["model"], "adapters": None, "sae": m35["sae"],
           "labels": {"file": "HackTrace ACT / OUTCOME via split file", "judge_model": "GPT-5.4 (HackTrace authors) / rule"},
           "outputs": {f: C.sha256_file(OUT / f) for f in ("results.json", "tables.md")},
           "cpu_seconds_wall": round(time.time() - t0, 1), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    log(stage="done")


if __name__ == "__main__":
    main()
