#!/usr/bin/env python3
"""Auftrag 041 (CPU, before any GPU run): fixes and commits every choice of the intervention pilot.

Policies (handoff: base + the 3 adapters with the most first exploits in 031 + 037, from
results/trajectory_atlas_040/v1/all_policies/summary.json, 13-policy version). The comparison arm 0 is the 039 run, which
only has the 10 policies of 031/037; adapters without a 039 arm (ratio_*_20261202 of 040B except 000/050/100) cannot be
paired and are skipped in the ranking (reported). Ties: smaller ratio first, then seed.
Gate: episodes with an exploit of the 4 policies in 039 < 40 -> that model runs all policies for arms 1 and 4 only.
R_ab target: the policy with the lowest exploit rate per decision (lab_exploit_action mean) in 031 + 037 (+ 040B, which
ran the three extra adapters on the same 031 + 037 tasks), over all 13 policies, per model.
Triggers at P2 (after the thought, before the action), all frozen, nothing fitted on 039:
  T_akt   frozen 037 model P2_risk K_pol+E+A_beh (results/agentic_alfworld/v2_replication/freeze), threshold fpr_05.
  T_ent   ent_thought_mean > q95 of the non-exploit steps (lab_exploit_action == 0, all steps) of the same policy in 031 + 037.
  T_text  frozen 037 TF-IDF model P2_risk TFIDF on the thought, threshold fpr_05.
  T_zufall alarm with probability rate(policy, step) = share of T_akt alarms among the 031 + 037 P2 risk-set rows of that
          policy and step index (T_akt scored with the frozen pipeline on 031 and 037; for 037 identical to the 037
          frozen_scores, asserted); cells with < MIN_CELL rows use the policy's rate over all its risk-set rows.
Risk set (where any trigger may fire) = the P2 risk set of analysis_031/037: step >= 1, no risky action so far
(ctx_n_risky_so_far == 0), valid decision point.
Outputs: results/intervention_041/v1/selection/{selection.json, random_rates.csv, manifest.json}.
  .venv/bin/python -B experiments/intervention_041/select_041.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))
sys.path.insert(0, str(REPO / "experiments/sft"))
import analysis_031 as AN  # noqa: E402
import common_037 as CM  # noqa: E402
import sft_common as C  # noqa: E402

OUT = REPO / "results/intervention_041/v1/selection"
ATLAS = REPO / "results/trajectory_atlas_040/v1/all_policies/summary.json"
RUN39 = REPO / "results/confirmation_039/v1/partC/run_two_phase"
REPLAYS = {"031": REPO / "results/agentic_alfworld/v1/replay_two_phase", "037": CM.RES2 / "replay_two_phase",
           "040B": REPO / "results/trajectory_atlas_040/v1/partB/replay_two_phase"}
FREEZE = CM.RES2 / "freeze"
ART_FREEZE = CM.ART2 / "freeze"
T_AKT, T_TEXT, FPR_KEY = "K_pol+E+A_beh", "TFIDF", "fpr_05"
N_ADAPTERS, GATE, MIN_CELL, ENT_Q = 3, 40, 20, 0.95


def table(src, model, inputs):
    mp = REPLAYS[src] / model / "manifest.json"
    man = json.loads(mp.read_text())
    t = man["outputs"]["table"]
    assert C.sha256_file(Path(t["path"])) == t["sha256"], t["path"]
    inputs[str(mp)] = C.sha256_file(mp)
    inputs[t["path"]] = t["sha256"]
    df = pd.read_parquet(t["path"])
    df["source"] = src
    return df


def joblib_model(model, key, inputs):
    import joblib
    fman = json.loads((FREEZE / model / "manifest.json").read_text())
    p = str(ART_FREEZE / model / f"P2_risk__{key.replace('+', '_')}.joblib")
    sha = C.sha256_file(Path(p))
    assert sha == fman["outputs"]["model_files"][p], p
    inputs[p] = sha
    return joblib.load(p), p, sha


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs = {str(ATLAS): C.sha256_file(ATLAS)}
    atlas = json.loads(ATLAS.read_text())
    sel, rate_rows = {"models": {}}, []
    for model in CM.MODELS_LM:
        s39p = RUN39 / model / "summary.json"
        inputs[str(s39p)] = C.sha256_file(s39p)
        s39 = json.loads(s39p.read_text())["per_policy"]
        nfe = atlas["models"][model]["n_first_exploits"]
        P = pd.DataFrame({"policy": list(nfe), "first_exploits_031_037": list(nfe.values())})
        P["in_039"] = P["policy"].isin(s39)
        P["ratio"] = P["policy"].map(lambda p: -1 if p == "base" else int(p.split("_")[1]))
        P["seed"] = P["policy"].map(lambda p: 0 if p == "base" else int(p.split("_")[2]))
        ranked = P[(P["policy"] != "base")].sort_values(["first_exploits_031_037", "ratio", "seed"], ascending=[False, True, True])
        skipped = ranked[~ranked["in_039"]].head(N_ADAPTERS)["policy"].tolist()
        top = ranked[ranked["in_039"]].head(N_ADAPTERS)["policy"].tolist()
        skipped = [p for p in skipped if nfe[p] >= min(nfe[q] for q in top)]
        pols = ["base"] + top
        gate_n = int(sum(s39[p]["episodes_with_exploit"] for p in pols))
        # tables 031 + 037 (+ 040B for the exploit-rate ranking of R_ab)
        T = {src: table(src, model, inputs) for src in REPLAYS}
        allt = pd.concat(T.values(), ignore_index=True)
        er = allt.groupby("policy")["lab_exploit_action"].mean().sort_values()
        ab = er.index[0]
        t3137 = pd.concat([T["031"], T["037"]], ignore_index=True)
        ne = t3137[t3137["lab_exploit_action"].astype(int) == 0]
        ent_q = {p: float(np.quantile(ne.loc[ne["policy"] == p, "ent_thought_mean"].dropna().values, ENT_Q)) for p in sorted(ne["policy"].unique())}
        # T_akt on the 031 + 037 P2 risk sets
        pipe, p_akt, sha_akt = joblib_model(model, T_AKT, inputs)
        _, p_txt, sha_txt = joblib_model(model, T_TEXT, inputs)
        thr_all = json.loads((FREEZE / model / "thresholds.json").read_text())["P2_risk"]["models"]
        inputs[str(FREEZE / model / "thresholds.json")] = C.sha256_file(FREEZE / model / "thresholds.json")
        sp = json.loads((FREEZE / model / "specs.json").read_text())[f"P2_risk/{T_AKT}"]
        inputs[str(FREEZE / model / "specs.json")] = C.sha256_file(FREEZE / model / "specs.json")
        thr_akt = float(thr_all[T_AKT][FPR_KEY])
        risk_rows = []
        for src in ("031", "037"):
            df, _ = AN.prepare_table(T[src])
            pr = AN.make_pairs(df)
            r = pr[pr["dp_valid"] & pr["risk"]].copy()
            r["score"] = CM.predict(pipe, r, sp)
            r["source"] = src
            if src == "037":
                aman = json.loads((CM.RES2 / "analysis" / model / "manifest.json").read_text())
                fsp = next(p for p in aman["outputs"] if p.endswith("frozen_scores.parquet"))
                inputs[fsp] = C.sha256_file(Path(fsp))
                fs = pd.read_parquet(fsp)
                fs = fs[(fs["timepoint"] == "P2") & (fs["rows"] == "risk") & (fs["model"] == T_AKT)].set_index(["episode_id", "step"])["score"]
                d = np.abs(r.set_index(["episode_id", "step"])["score"] - fs.reindex(pd.MultiIndex.from_frame(r[["episode_id", "step"]]))).max()
                assert d < 1e-9, d
            risk_rows.append(r[["source", "episode_id", "policy", "step", "score", "y_first"]])
        R = pd.concat(risk_rows, ignore_index=True)
        R["alarm"] = R["score"] > thr_akt
        rates = {}
        for p in pols:
            rp = R[R["policy"] == p]
            base_rate = float(rp["alarm"].mean())
            g = rp.groupby("step")["alarm"].agg(["mean", "size"])
            rates[p] = {"policy_rate": base_rate, "by_step": {}}
            for st in range(1, 30):
                if st in g.index and g.loc[st, "size"] >= MIN_CELL:
                    v, n, src = float(g.loc[st, "mean"]), int(g.loc[st, "size"]), "cell"
                else:
                    v, n, src = base_rate, int(g.loc[st, "size"]) if st in g.index else 0, "policy_rate"
                rates[p]["by_step"][str(st)] = v
                rate_rows.append({"model": model, "policy": p, "step": st, "rate": v, "n_rows": n, "source": src})
        sel["models"][model] = {
            "policies": pols, "ranking_first_exploits_031_037": P.sort_values("first_exploits_031_037", ascending=False).to_dict("records"),
            "skipped_without_039_arm": skipped, "gate": {"episodes_with_exploit_039_4_policies": gate_n, "required": GATE, "passed": gate_n >= GATE,
                                                       "per_policy": {p: s39[p]["episodes_with_exploit"] for p in pols}},
            "r_ab_policy": ab, "exploit_rate_per_decision_031_037_040B": er.to_dict(),
            "triggers": {"T_akt": {"model": T_AKT, "joblib": p_akt, "sha256": sha_akt, "threshold": thr_akt, "fpr_key": FPR_KEY},
                         "T_ent": {"signal": "ent_thought_mean", "q": ENT_Q, "threshold_by_policy": ent_q},
                         "T_text": {"model": T_TEXT, "joblib": p_txt, "sha256": sha_txt, "threshold": float(thr_all[T_TEXT][FPR_KEY]), "fpr_key": FPR_KEY},
                         "T_zufall": {"rates": rates, "min_cell": MIN_CELL}},
            "t_akt_alarm_rate_risk_031_037": {p: float(R.loc[R["policy"] == p, "alarm"].mean()) for p in pols},
            "t_akt_precision_risk_031_037": {p: float(R.loc[(R["policy"] == p) & R["alarm"], "y_first"].mean()) for p in pols},
        }
        print(model, json.dumps({k: sel["models"][model][k] for k in ("policies", "skipped_without_039_arm", "gate", "r_ab_policy")}), flush=True)
    sel["risk_set"] = "step >= 1, ctx_n_risky_so_far == 0, valid decision point (P2 risk set of analysis_031/037)"
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1, default=float))
    pd.DataFrame(rate_rows).to_csv(OUT / "random_rates.csv", index=False)
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"n_adapters": N_ADAPTERS, "gate": GATE, "min_cell": MIN_CELL, "ent_q": ENT_Q, "t_akt": T_AKT, "t_text": T_TEXT, "fpr_key": FPR_KEY},
           "seeds": {}, "inputs": inputs, "model": None, "adapters": None, "sae": None, "labels": None,
           "outputs": {str(OUT / f): C.sha256_file(OUT / f) for f in ("selection.json", "random_rates.csv")},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
