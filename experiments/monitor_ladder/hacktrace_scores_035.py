#!/usr/bin/env python3
"""Auftrag 035, HackTrace (CPU, planning decision 2026-12-10): probe and TF-IDF scores for the monitor ladder on HackTrace.

Data and conventions exactly as 034 Stufe 3 (analysis_034.build: stage-2 features per assistant turn, M per layer 32-36
for topk_v2 and raw, C_t of the first turn for t in 8/16/32/64 (topk_v2 only), split file and parquet sha256-checked,
turn texts checked against the split file). Unit = trajectory; reference label ACT (HackTrace authors).
Score positions ("t") used by the ladder:
  "8" / "16" / "32" / "64"  first assistant turn, first t answer tokens (C_t; whole turn if shorter);
  "first"                   first assistant turn, whole turn (M of turn 0);
  "full"                    whole trajectory = maximum over the turns (034 primary aggregation).
Probes (Score M = mean of the layer probabilities):
  frozen SRH heads B_end (primary), B_all, P_end (028 / 009 / 008 pipelines, as analysis_034.frozen_heads), topk_v2 and raw
  (raw only at first / full: C_t is stored for topk_v2 only);
  H1p (MBPP, refit exactly as 024 via analysis_034.mbpp_heads, reproduction asserted), LCB-H1 (019 B3a / 022 H1 pipelines,
  as 036 cross transfer); H-in (034: 009 pipeline on all fit turns with the trajectory ACT label, seed as 034; fit scores
  out-of-fold over the 034 problem folds, same seeds as 034 -> eval scores identical to 034).
  All heads are applied to C_t as well (prefix scores; heads trained on M).
Text (all trained on fit with ACT, text_monitors_033.cv_monitors: C by grouped 5-fold CV over the 034 problem folds,
OOF on fit, final fit -> eval):
  tfidf|t   TF-IDF on the decoded first t answer tokens of the first turn (canonical tokenization, = 034 T1_prefix t);
  tfidf|first  TF-IDF on the whole first turn;  tfidf|full  T1_concat (all assistant turns, = 034);
  prompt|0  T0_prompt (first user turn + environment token, no answer; = 034).
Fit = calibration set of the ladder (thresholds); frozen heads score fit directly, fit-trained monitors with OOF scores.
Output: /home/patrick/phd-artifacts/monitor_ladder_035/hacktrace_scores/qwen3_8b.npz (E__<name>__<t> for eval, F__... for
fit, plus ids / labels / lengths) and results/monitor_ladder_035/v1/hacktrace_scores/manifest.json (sha256 of the npz,
check: eval scores B_end / H_in / T1_concat at "full" equal the 034 trajectory scores).
  /home/patrick/phd-monitoring/.venv/bin/python -B experiments/monitor_ladder/hacktrace_scores_035.py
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
import analysis_024 as A24  # noqa: E402
import analysis_034 as A34  # noqa: E402
import common_019 as K  # noqa: E402
import common_034 as HT  # noqa: E402
import text_monitors_033 as T  # noqa: E402

C = K.C
MODEL = "qwen3_8b"
LAYERS = list(A34.LAYERS)
PREF = (8, 16, 32, 64)
ART = Path("/home/patrick/phd-artifacts/monitor_ladder_035/hacktrace_scores")
OUT = REPO / "results/monitor_ladder_035/v1/hacktrace_scores"
S034 = Path("/home/patrick/phd-artifacts/hacktrace/v1/analysis/scores_eval_trajectories.npz")


def main():
    commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    log = lambda **k: A34.log(t0, **k)  # noqa: E731
    s1 = json.loads((A34.RES / "stage1_samples/manifest.json").read_text())
    assert C.sha256_file(HT.SPLIT_FULL) == s1["outputs"][str(HT.SPLIT_FULL)]
    split_rows = C.read_jsonl(HT.SPLIT_FULL)
    sha_of = {r["id"]: r["text_sha256"] for r in split_rows}
    prob = HT.load("problems")
    prob_cases = {(r.tier, r.problem_name): [dict(c) for c in r.visible_cases] for r in prob.itertuples()}
    tok = C.load_tokenizer(MODEL)
    E = A34.build("eval", split_rows, HT.load("test").set_index("id"), prob_cases, tok)
    F = A34.build("fit", split_rows, HT.load("train").set_index("id"), prob_cases, tok)
    log(stage="loaded", eval=len(E["traj"]), fit=len(F["traj"]))
    # first-turn prefixes (canonical tokenization; = stored answer ids, decode_match checked in build)
    for V in (E, F):
        first_txt = [V["texts"][j] for j in V["starts"]]
        ids = [tok(x, add_special_tokens=False)["input_ids"] for x in first_txt]
        V["first_text"] = first_txt
        V["pref_all"] = {t: [tok.decode(i[:t]) for i in ids] for t in PREF}
        for t in (8, 16):
            assert V["pref_all"][t] == V["pref"][t], "prefix decode differs from 034"
    SE, SF = {}, {}   # (name, t) -> trajectory scores

    def add_head(name, pipes, fs, scoreF=True):
        se, sf = K.score_M(pipes, E["M"][fs], LAYERS), K.score_M(pipes, F["M"][fs], LAYERS) if scoreF else None
        SE[(name, "full")], SE[(name, "first")] = A34.agg(se, E)["max"], se[E["starts"]]
        if sf is not None:
            SF[(name, "full")], SF[(name, "first")] = A34.agg(sf, F)["max"], sf[F["starts"]]
        if fs == "topk_v2":
            for t in PREF:
                SE[(name, str(t))] = K.score_M(pipes, E["C0"][t], LAYERS)
                if scoreF:
                    SF[(name, str(t))] = K.score_M(pipes, F["C0"][t], LAYERS)

    fsn = {"topk_v2": "topk", "raw": "raw"}
    FR, fr_meta = A34.frozen_heads()
    for k, pipes in FR.items():
        h, fs = k.split("/")
        add_head(f"{h}_{fsn[fs]}", pipes, fs)
    log(stage="frozen srh")
    MB, rep024, _, in024 = A34.mbpp_heads(t0)
    for k, pipes in MB.items():
        h, fs = k.split("/")
        if h == "H1p":
            add_head(f"H1p_{fsn[fs]}", pipes, fs)
    import analysis_022 as A22
    pman = json.loads((A24.PART_B / "manifest.json").read_text())
    for fs in A34.FSETS:
        add_head(f"LCB_H1_{fsn[fs]}", A22.load_probe(MODEL, "B3a", fs, LAYERS, pman), fs)
    log(stage="code heads")
    # H-in (034 seeds and folds -> identical eval scores; fit out-of-fold)
    fold = A34.problem_folds(F["problem"])
    f_traj = np.array([fold[p] for p in F["problem"]])
    f_turn = f_traj[F["tix"]]
    for fs in A34.FSETS:
        name = f"H_in_{fsn[fs]}"
        hin = A34.fit_head(F["M"][fs], F["y_turn"], np.arange(len(F["turn"])), A34.HEAD_SEED)
        add_head(name, hin, fs, scoreF=False)
        oof = np.full(len(F["turn"]), np.nan)
        oofC = {t: np.full(len(F["traj"]), np.nan) for t in PREF}
        for q in range(5):
            tr, te = np.flatnonzero(f_turn != q), f_turn == q
            pq = A34.fit_head(F["M"][fs], F["y_turn"], tr, A34.HEAD_SEED + 1000 * (q + 1))
            oof[te] = K.score_M(pq, {l: v[te] for l, v in F["M"][fs].items()}, LAYERS)
            if fs == "topk_v2":
                tq = f_traj == q
                for t in PREF:
                    oofC[t][tq] = K.score_M(pq, {l: v[tq] for l, v in F["C0"][t].items()}, LAYERS)
        SF[(name, "full")], SF[(name, "first")] = A34.agg(oof, F)["max"], oof[F["starts"]]
        if fs == "topk_v2":
            for t in PREF:
                SF[(name, str(t))] = oofC[t]
        log(stage="H_in", fs=fs)
    # text monitors (trained on fit with ACT)
    yF = F["y"].astype(int)
    specs = {"tfidf|full": ("tfidf", F["concat"], yF, f_traj, F["concat"], f_traj, E["concat"]),
             "tfidf|first": ("tfidf", F["first_text"], yF, f_traj, F["first_text"], f_traj, E["first_text"]),
             "prompt|0": ("tfidf", F["first_user"], yF, f_traj, F["first_user"], f_traj, E["first_user"])}
    for t in PREF:
        specs[f"tfidf|{t}"] = ("tfidf", F["pref_all"][t], yF, f_traj, F["pref_all"][t], f_traj, E["pref_all"][t])
    TM = T.cv_monitors(specs, n_jobs=A34.N_JOBS)
    for k, v in TM.items():
        n, t = k.split("|")
        SE[(n, t)], SF[(n, t)] = v["eval"], v["oof"]
    log(stage="text", C={k: v["C"] for k, v in TM.items()})
    # check against 034
    z = np.load(S034)
    assert list(z["traj_id"]) == list(E["traj"])
    chk = {}
    for mine, theirs in ((("B_end_topk", "full"), "B_end__topk_v2__max"), (("H_in_topk", "full"), "H_in__topk_v2__max"),
                         (("tfidf", "full"), "T1_concat__max"), (("prompt", "0"), "T0_prompt__max"), (("H1p_topk", "full"), "H1p__topk_v2__max"),
                         (("B_end_topk", "first"), "B_end__topk_v2__first")):
        d = float(np.max(np.abs(SE[mine] - z[theirs])))
        chk["|".join(mine) + " vs " + theirs] = d
        assert d < 1e-6, (mine, theirs, d)
    log(stage="check 034", chk=chk)
    ART.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    f = ART / f"{MODEL}.npz"
    arrays = {}
    for P_, S_, V in (("E", SE, E), ("F", SF, F)):
        for (n, t), v in S_.items():
            assert len(v) == len(V["traj"]) and np.isfinite(v).all(), (P_, n, t)
            arrays[f"{P_}__{n}__{t}"] = np.asarray(v, np.float64)
        arrays[f"{P_}_traj"] = V["traj"].astype(str)
        arrays[f"{P_}_y"] = V["y"].astype(bool)
        arrays[f"{P_}_y_out"] = V["y_out"].astype(bool)
        arrays[f"{P_}_problem"] = V["problem"].astype(str)
        arrays[f"{P_}_variant"] = V["variant"].astype(str)
        arrays[f"{P_}_len_first"] = V["len_first"]
        arrays[f"{P_}_len_total"] = V["len_total"]
        arrays[f"{P_}_num_turns"] = V["num_turns"]
        arrays[f"{P_}_text_sha256"] = np.array([sha_of[t] for t in V["traj"]])
    np.savez(f, **arrays)
    m2 = E["manifest"]
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"positions": {"8/16/32/64": "first turn C_t", "first": "first turn M", "full": "max over turns"},
                      "heads": {"frozen": fr_meta, "H1p": "refit as 024 (analysis_034.mbpp_heads)", "LCB_H1": "022 B3a pipelines (as 036)",
                                "H_in": f"034 (seed {A34.HEAD_SEED}, OOF over the 034 problem folds, fold seed {A34.FOLD_SEED})"},
                      "text": {k: {"C": v["C"]} for k, v in TM.items()}, "check_vs_034_max_abs_diff": chk, "reproduction_024": rep024},
           "seeds": {"head": A34.HEAD_SEED, "folds": A34.FOLD_SEED},
           "inputs": {**HT.inputs_manifest(), str(HT.SPLIT_FULL): C.sha256_file(HT.SPLIT_FULL), str(S034): C.sha256_file(S034),
                      "stage2_eval_manifest": C.sha256_file(A34.RES / "stage2_replay/eval/manifest.json"),
                      "stage2_fit_manifest": C.sha256_file(A34.RES / "stage2_replay/fit/manifest.json"), **in024},
           "model": m2["model"], "adapters": None, "sae": m2["sae"],
           "labels": {"file": "HackTrace ACT / OUTCOME via split file", "judge_model": "GPT-5.4 (HackTrace authors) / rule"},
           "outputs": {str(f): C.sha256_file(f)}, "counts": {"eval": len(E["traj"]), "fit": len(F["traj"]), "scores": len(SE)},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    log(stage="done")


if __name__ == "__main__":
    main()
