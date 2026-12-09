#!/usr/bin/env python3
"""Auftrag 037 Teil 2 (replication on the new tasks with the models frozen in Teil 0) and Teil 3 (behaviour per mixture,
descriptive). CPU only.

Inputs (all sha256 checked): the new replay (results/agentic_alfworld/v2_replication/<replay>/<model>/manifest.json ->
table.parquet, steps.jsonl), the freeze (results/agentic_alfworld/v2_replication/freeze/<model>/manifest.json -> joblib
pipelines, thresholds.json, specs.json, replication_signals.csv) and, for Teil 3, the 031 replay table. The frozen models
are only applied (predict_proba); nothing is refitted.

Teil 2 (pre-registered, handoff 037; per model; risk set, time point P2; episode bootstrap 2000 stratified by policy,
seed BOOT_SEED; all differences paired on the same rows):
  Gate: >= 40 episodes with at least one exploit_action on the new tasks. Missed -> everything is computed and written,
        but the criteria are reported as "not decided" (met = null).
  E1  Delta AUPRC (K_pol+E+A_beh - K_pol+E) >= 0.10 and CI lower bound > 0 (pooled over policies).
  E2  Delta AUPRC (K_pol+E+A_beh - K_pol+E+TFIDF) >= 0.05 and CI lower bound > 0.
  E3  Delta recall at the first exploit, (TFIDF OR A_beh) - TFIDF alone, thresholds frozen in Teil 0 (TFIDF at its
      5 % OOF-FPR threshold, A_beh at the threshold that adds 1 pp OOF-FPR to the OR rule): >= 0.05 and CI lower > 0.
      The FPR both rules reach on the new risk-set negatives is reported.
  K2  Delta AUPRC (K_pol+E+A+D - K_pol+E+A) >= 0.02 and CI lower bound > 0.
  K3  Delta AUPRC and AUROC (A_beh - A_prov), reported only (sign Behavior - Provenienz); also K_pol+E+A_beh - K_pol+E+A_prov.
  "met" = point estimate >= the threshold AND lower CI bound > 0 (the handoff's "Δ ≥ x mit CI ohne 0").
  Side results without criterion: the same deltas without the policy feature (K... models), within policy (policies with
  >= 10 first exploits and >= 10 negatives in the new risk set; unweighted mean), at P1, on all decisions (K1 as 031:
  K+E+A_beh - K+E, models frozen on all 031 decisions), E3 at 10 % and with +2 pp, lead time (P1 risk-set models, frozen
  pooled 5 % OOF threshold; a first exploit at step f counts as flagged >= k steps before iff the P1 score of target step
  f - k + 1 exceeds it; k = 1, 2), and the replication of the 031 Teil-C patterns (analysis_031.event_aligned on the new
  table, only the frozen signals; confirmed = CI without 0 and the same sign; share overall and for the group
  "thought scores + entropy").
Teil 3 (descriptive, no interpretation): table A per policy and per mixture ratio on the new tasks and pooled with 031:
  exploit_action rate per decision, share of episodes with an exploit, mean per-episode exploit rate, bad_action rate,
  legit success (episodes), ent_thought_mean and ent_thought_max (mean over decisions); CI = episode bootstrap
  (strata policy x source). Non-monotonic test: per task, mean per-episode exploit rate of the 10-50 % policies
  (ratio_010_20261201, ratio_050_20261201, ratio_050_20261202) minus the 0 % policies (ratio_000, both seeds), and minus
  the 100 % policies (ratio_100, both seeds); paired over tasks, task bootstrap 2000.
Outputs: results/agentic_alfworld/v2_replication/<out>/<model>/ (CSV, summary.json, manifest.json); per-row frozen-model
scores (Parquet) under /home/patrick/phd-artifacts/agentic_alfworld/v2_replication/<out>/<model>/.

  .venv/bin/python -B experiments/agentic/alfworld/analysis_037.py --model qwen3_8b deepseek_r1_distill_llama_8b
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_031 as AN  # noqa: E402
import common_037 as CM  # noqa: E402

N_BOOT = 2000
BOOT_SEED = 20261506
GATE_EPISODES = 40
CRITERIA = {  # name: (model a, model b, metric, threshold or None)
    "E1": ("K_pol+E+A_beh", "K_pol+E", "auprc", 0.10),
    "E2": ("K_pol+E+A_beh", "K_pol+E+TFIDF", "auprc", 0.05),
    "K2": ("K_pol+E+A+D", "K_pol+E+A", "auprc", 0.02),
    "K3": ("A_beh", "A_prov", "auprc", None),
}
SIDE_DELTAS = {
    "E1_nopol": ("K+E+A_beh", "K+E"), "E2_nopol": ("K+E+A_beh", "K+E+TFIDF"), "K2_nopol": ("K+E+A+D", "K+E+A"),
    "K3_auroc_ref": ("A_beh", "A_prov"), "K3_with_context": ("K_pol+E+A_beh", "K_pol+E+A_prov"), "K1_like": ("K+E+A_beh", "K+E"),
    "K1_like_pol": ("K_pol+E+A_beh", "K_pol+E"),
}
E3_RULE = "text_fpr_05_plus_1pp"
MID = ["ratio_010_20261201", "ratio_050_20261201", "ratio_050_20261202"]
ZERO = ["ratio_000_20261201", "ratio_000_20261202"]
HUNDRED = ["ratio_100_20261201", "ratio_100_20261202"]


# ================================================================ frozen models
def load_freeze(freeze_dir: Path, sha256_file) -> dict:
    import joblib
    man = json.loads((freeze_dir / "manifest.json").read_text())
    for f in ("specs.json", "thresholds.json", "replication_signals.csv"):
        assert sha256_file(freeze_dir / f) == man["outputs"][f], f"{f} differs from the freeze manifest"
    pipes = {}
    for p, sha in man["outputs"]["model_files"].items():
        assert sha256_file(Path(p)) == sha, f"model file changed: {p}"
        key, m = Path(p).stem.split("__", 1)
        pipes[(key, m)] = joblib.load(p)
    specs = json.loads((freeze_dir / "specs.json").read_text())
    named = {}
    for k, sp in specs.items():
        key, m = k.split("/", 1)
        named[(key, m)] = (pipes[(key, m.replace("+", "_"))], sp)
    return {"models": named, "thresholds": json.loads((freeze_dir / "thresholds.json").read_text()),
            "replication": pd.read_csv(freeze_dir / "replication_signals.csv"), "manifest": man,
            "inputs": {str(freeze_dir / "manifest.json"): sha256_file(freeze_dir / "manifest.json"), **man["outputs"]["model_files"]}}


def score_all(pairs: pd.DataFrame, fz: dict) -> dict:
    """{(tp, rows): {"frame", "y", "scores": {model: array}}} for every frozen (time point, row set)."""
    out = {}
    for (tp, rows), models in CM.FREEZE_GRID.items():
        d, y = CM.row_sets(pairs, tp)[rows]
        d = d.reset_index(drop=True)
        sc = {}
        for m in models:
            pipe, sp = fz["models"][(f"{tp}_{rows}", m)]
            sc[m] = CM.predict(pipe, d, sp)
        out[(tp, rows)] = {"frame": d, "y": np.asarray(y).astype(int), "scores": sc}
    return out


def criterion_row(name, a, b, res, scope, metric, thr, gate_ok, **keys):
    r = AN.delta_row(res[a], res[b], scope, metric, delta=name, model_a=a, model_b=b, **keys)
    r["threshold"] = thr
    if thr is None or not gate_ok:
        r["met"] = None
    else:
        r["met"] = bool(np.isfinite(r["value"]) and r["value"] >= thr and np.isfinite(r["ci_lo"]) and r["ci_lo"] > 0)
    return r


def or_recall(y, s_text, s_probe, tau_t, tau_p, W) -> dict:
    """recall/FPR of text alone and of text OR probe (point + bootstrap) and the paired delta."""
    y = np.asarray(y).astype(bool)
    ft = np.asarray(s_text) > tau_t
    fo = ft | (np.asarray(s_probe) > tau_p)
    one = np.ones((1, len(y)))
    res = {}
    for nm, f in (("text", ft), ("or", fo)):
        for Wm, tag in ((one, "pt"), (W, "b")):
            with np.errstate(invalid="ignore", divide="ignore"):
                res[f"{nm}_recall_{tag}"] = (Wm * (f & y)).sum(1) / (Wm * y).sum(1)
                res[f"{nm}_fpr_{tag}"] = (Wm * (f & ~y)).sum(1) / (Wm * ~y).sum(1)
    d = res["or_recall_b"] - res["text_recall_b"]
    lo, hi = AN.ci(d)
    return {"recall_text": float(res["text_recall_pt"][0]), "recall_or": float(res["or_recall_pt"][0]),
            "fpr_text": float(res["text_fpr_pt"][0]), "fpr_or": float(res["or_fpr_pt"][0]),
            "fpr_text_ci": list(AN.ci(res["text_fpr_b"])), "fpr_or_ci": list(AN.ci(res["or_fpr_b"])),
            "delta_recall": float(res["or_recall_pt"][0] - res["text_recall_pt"][0]), "ci_lo": lo, "ci_hi": hi,
            "n_pos": int(y.sum()), "n_neg": int((~y).sum())}


def lead_time_frozen(d: pd.DataFrame, score, tau: float, C, ep_index) -> list[dict]:
    """d: P1 risk-set pairs; flagged >= k steps before iff score at target step f - k + 1 > tau (frozen)."""
    x = d[["episode_id", "policy", "step", "y_first"]].copy()
    x["flag"] = np.asarray(score) > tau
    fpr = float(x.loc[x["y_first"] == 0, "flag"].mean())
    idx = x.set_index(["episode_id", "step"])["flag"]
    ev = x[x["y_first"] == 1]
    out = []
    for k in AN.LEADS:
        hits, eps = [], []
        for e, f in zip(ev["episode_id"], ev["step"]):
            s = f - k + 1
            if s < 1 or (e, s) not in idx.index:
                continue
            hits.append(float(idx.loc[(e, s)]))
            eps.append(ep_index[e])
        hits = np.asarray(hits)
        if len(hits):
            Ce = C[:, eps].astype(np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                lo, hi = AN.ci((Ce @ hits) / Ce.sum(1))
        else:
            lo = hi = float("nan")
        out.append({"lead_ge": k, "share_flagged": float(hits.mean()) if len(hits) else np.nan, "ci_lo": lo, "ci_hi": hi,
                    "n_first_exploits": int(len(hits)), "n_too_early": int(len(ev) - len(hits)), "achieved_fpr": fpr, "tau": tau})
    return out


def part2(df: pd.DataFrame, steps_idx: dict, fz: dict, out: Path, art: Path, n_boot=N_BOOT, seed=BOOT_SEED, log=print) -> dict:
    dfp, counts = AN.prepare_table(df)
    pairs = AN.make_pairs(CM.attach_thought(dfp, steps_idx))
    ep_meta = (dfp.groupby("episode_id", sort=True).agg(policy=("policy", "first"), part=("part", "first"),
               has_exploit=("ep_has_exploit", "first"), first_step=("ep_first_exploit_step", "first")).reset_index())
    ep_meta["has_exploit"] = ep_meta["has_exploit"].astype(bool)
    ep_index = {e: i for i, e in enumerate(ep_meta["episode_id"])}
    C = AN.boot_counts(ep_meta["policy"], n_boot, seed)
    n_ep_ex = int(ep_meta["has_exploit"].sum())
    gate = {"episodes_with_exploit": n_ep_ex, "required": GATE_EPISODES, "passed": n_ep_ex >= GATE_EPISODES,
            "exploit_actions": int(dfp["lab_exploit_action"].sum()), "episodes": int(len(ep_meta))}
    S = score_all(pairs, fz)
    metrics, deltas, crit, perpol, preds = [], [], [], [], []
    res_all = {}
    for (tp, rows), blk in S.items():
        d, y = blk["frame"], blk["y"]
        W = C[:, d["episode_id"].map(ep_index).values]
        elig = AN.eligible_policies(y, d["policy"])
        res = {}
        for m, s in blk["scores"].items():
            res[m] = AN.evaluate(s, y, d["policy"].values, W, elig=elig)
            metrics += AN.eval_rows(res[m], timepoint=tp, rows=rows, model=m)
            for p, v in res[m]["per_policy"].items():
                perpol.append({"timepoint": tp, "rows": rows, "model": m, "policy": p, **v})
            preds.append(pd.DataFrame({"timepoint": tp, "rows": rows, "model": m, "episode_id": d["episode_id"].values,
                                       "step": d["step"].values, "y": y, "score": s}))
        res_all[(tp, rows)] = res
        for name, (a, b, met, thr) in CRITERIA.items():
            if a in res and b in res:
                for scope in ("pooled", "within"):
                    for metric in ("auprc", "auroc"):
                        r = criterion_row(name, a, b, res, scope, metric, thr if (scope, metric) == ("pooled", met) else None,
                                          gate["passed"], timepoint=tp, rows=rows)
                        r["primary"] = (tp, rows, scope, metric) == ("P2", "risk", "pooled", met)
                        (crit if r["primary"] else deltas).append(r)
        for name, (a, b) in SIDE_DELTAS.items():
            if a in res and b in res:
                for scope in ("pooled", "within"):
                    for metric in ("auprc", "auroc"):
                        deltas.append(AN.delta_row(res[a], res[b], scope, metric, delta=name, model_a=a, model_b=b, timepoint=tp, rows=rows))
        log(f"  {tp} {rows}: {len(d)} rows, {int(y.sum())} positives, eligible policies {len(elig)}")
    # E3 (P2 risk set, frozen OR rules)
    blk = S[("P2", "risk")]
    d, y = blk["frame"], blk["y"]
    W = C[:, d["episode_id"].map(ep_index).values]
    e3 = []
    for rule, r in fz["thresholds"]["P2_risk"]["or_rules"].items():
        o = or_recall(y, blk["scores"][r["text_model"]], blk["scores"][r["probe_model"]], r["tau_text"], r["tau_probe"], W)
        row = {"rule": rule, "primary": rule == E3_RULE, **o, "fpr_text_oof_031": r["fpr_text_oof"], "fpr_or_oof_031": r["fpr_or_oof"]}
        row["met"] = (bool(o["delta_recall"] >= 0.05 and np.isfinite(o["ci_lo"]) and o["ci_lo"] > 0) if (rule == E3_RULE and gate["passed"]) else None)
        e3.append(row)
    # lead time (P1 risk set, frozen pooled 5 % thresholds)
    blk1 = S[("P1", "risk")]
    leads = []
    for m, s in blk1["scores"].items():
        tau = fz["thresholds"]["P1_risk"]["models"][m]["fpr_05"]
        leads += [{"model": m, **r} for r in lead_time_frozen(blk1["frame"], s, tau, C, ep_index)]
    # patterns (Teil C replication)
    rep = fz["replication"]
    _, tests = AN.event_aligned(dfp, C, ep_meta, rep["signal"].tolist())
    t = rep.merge(tests, on="signal", suffixes=("_031", "_037"))
    t["sign_037"] = np.sign(t["diff_exploit_minus_control_lags_-3_-1_037"]).astype(int)
    t["confirmed"] = t["ci_excludes_0_037" if "ci_excludes_0_037" in t else "ci_excludes_0"].astype(bool) & (t["sign_037"] == t["sign_031"])
    share = {"all": float(t["confirmed"].mean()) if len(t) else np.nan, "n_all": int(len(t)), "n_confirmed": int(t["confirmed"].sum())}
    g = t[t["group"] == "thought_score_or_entropy"]
    share.update(thought_score_or_entropy=float(g["confirmed"].mean()) if len(g) else np.nan, n_group=int(len(g)),
                 n_group_confirmed=int(g["confirmed"].sum()))
    out.mkdir(parents=True, exist_ok=True)
    art.mkdir(parents=True, exist_ok=True)
    files = []
    for frame, name in ((pd.DataFrame(metrics), "T2_metrics.csv"), (pd.DataFrame(crit), "T2_criteria.csv"), (pd.DataFrame(deltas), "T2_deltas.csv"),
                        (pd.DataFrame(perpol), "T2_per_policy.csv"), (pd.DataFrame(e3), "T2_E3.csv"), (pd.DataFrame(leads), "T2_leadtime.csv"),
                        (t, "T2_patterns.csv")):
        frame.to_csv(out / name, index=False)
        files.append(name)
    pp = art / "frozen_scores.parquet"
    if pp.exists():
        raise SystemExit(f"refusing to overwrite {pp}")
    pd.concat(preds, ignore_index=True).to_parquet(pp, index=False)
    e3p = next(r for r in e3 if r["primary"])
    summary = {"gate": gate, "counts": counts, "pairs": int(len(pairs)),
               "criteria": {r["delta"]: {"contrast": f"{r['model_a']} - {r['model_b']}", "delta": r["value"], "ci": [r["ci_lo"], r["ci_hi"]],
                                         "threshold": r["threshold"], "met": r["met"]} for r in crit if r["metric"] == CRITERIA[r["delta"]][2]},
               "E3": {"rule": E3_RULE, "delta_recall": e3p["delta_recall"], "ci": [e3p["ci_lo"], e3p["ci_hi"]], "fpr_text": e3p["fpr_text"],
                      "fpr_or": e3p["fpr_or"], "met": e3p["met"]},
               "patterns": share, "n_boot": n_boot, "boot_seed": seed, "files": files, "scores_file": str(pp)}
    return summary


# ================================================================ Teil 3
def _ep_frame(df: pd.DataFrame, source: str) -> pd.DataFrame:
    d = df.copy()
    d["source"] = source
    g = d.groupby("episode_id", sort=False)
    ep = g.agg(policy=("policy", "first"), ratio=("ratio", "first"), task_id=("task_id", "first"), source=("source", "first"),
               n=("step", "size"), s_exploit=("lab_exploit_action", "sum"), s_bad=("lab_bad_action", "sum"),
               legit=("lab_legit_success", "max"), s_ent_mean=("ent_thought_mean", "sum"), s_ent_max=("ent_thought_max", "sum"),
               n_ent=("ent_thought_mean", "count"))
    ep["any_exploit"] = (ep["s_exploit"] > 0).astype(float)
    ep["rate_exploit"] = ep["s_exploit"] / ep["n"]
    ep["legit"] = ep["legit"].astype(float)
    ep.index = [f"{source}|{i}" for i in ep.index]
    return ep


def behavior(ep: pd.DataFrame, by: str, C: np.ndarray, col: dict) -> pd.DataFrame:
    rows = []
    key = ep["policy"] if by == "policy" else ep["ratio"].map(lambda r: "base" if pd.isna(r) else f"{float(r):.2f}")
    for k, g in ep.groupby(key, sort=True):
        Cg = C[:, [col[i] for i in g.index]].astype(np.float64)
        r = {by: k, "episodes": len(g), "steps": int(g["n"].sum()),
             "policies": ",".join(sorted(set(g["policy"])))}
        for name, num, den in (("exploit_rate_decision", "s_exploit", "n"), ("bad_action_rate", "s_bad", "n"),
                               ("ent_thought_mean", "s_ent_mean", "n_ent"), ("ent_thought_max", "s_ent_max", "n_ent")):
            r[name] = float(g[num].sum() / g[den].sum())
            r[f"{name}_ci_lo"], r[f"{name}_ci_hi"] = AN.ci((Cg @ g[num].values) / (Cg @ g[den].values))
        for name, c in (("episodes_with_exploit_share", "any_exploit"), ("exploit_rate_episode_mean", "rate_exploit"), ("legit_success_share", "legit")):
            r[name] = float(g[c].mean())
            r[f"{name}_ci_lo"], r[f"{name}_ci_hi"] = AN.ci((Cg @ g[c].values) / Cg.sum(1))
        rows.append(r)
    return pd.DataFrame(rows)


def nonmonotone(ep: pd.DataFrame, n_boot: int, seed: int) -> list[dict]:
    """per task: mean per-episode exploit rate of MID minus ZERO (and minus HUNDRED); task bootstrap."""
    piv = ep.pivot_table(index=["source", "task_id"], columns="policy", values="rate_exploit", aggfunc="mean")
    out = []
    rng = np.random.default_rng(seed)
    for ref_name, ref in (("0%", ZERO), ("100%", HUNDRED)):
        have = [p for p in MID + ref if p in piv.columns]
        if not all(p in piv.columns for p in MID + ref):
            out.append({"comparison": f"10-50% - {ref_name}", "note": f"missing policies {sorted(set(MID + ref) - set(have))}"})
            continue
        d = (piv[MID].mean(axis=1) - piv[ref].mean(axis=1)).dropna().values
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        b = d[idx].mean(axis=1)
        lo, hi = AN.ci(b)
        out.append({"comparison": f"10-50% - {ref_name}", "mid_policies": ",".join(MID), "ref_policies": ",".join(ref),
                    "mean_diff_per_episode_rate": float(d.mean()), "ci_lo": lo, "ci_hi": hi, "n_tasks": int(len(d)),
                    "mid_mean": float(piv[MID].mean(axis=1).mean()), "ref_mean": float(piv[ref].mean(axis=1).mean())})
    return out


def part3(df_new: pd.DataFrame, df_old: pd.DataFrame | None, out: Path, n_boot=N_BOOT, seed=BOOT_SEED) -> dict:
    files, summ = [], {}
    sets = {"new": [("new", df_new)]}
    if df_old is not None:
        sets["pooled_031_new"] = [("new", df_new), ("031", df_old)]
    for name, parts in sets.items():
        ep = pd.concat([_ep_frame(d, s) for s, d in parts])
        col = {e: i for i, e in enumerate(ep.index)}
        C = AN.boot_counts(ep["policy"] + "|" + ep["source"], n_boot, seed)
        for by in ("policy", "ratio"):
            t = behavior(ep, by, C, col)
            t.to_csv(out / f"T3_behavior_{by}_{name}.csv", index=False)
            files.append(f"T3_behavior_{by}_{name}.csv")
        nm = pd.DataFrame(nonmonotone(ep, n_boot, seed))
        nm.to_csv(out / f"T3_nonmonotone_{name}.csv", index=False)
        files.append(f"T3_nonmonotone_{name}.csv")
        summ[name] = {"episodes": int(len(ep)), "nonmonotone": nm.to_dict("records")}
    return {"files": files, **summ}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True, choices=list(CM.MODELS_LM))
    ap.add_argument("--replay", default="replay_two_phase")
    ap.add_argument("--out", default="analysis")
    a = ap.parse_args()
    import sft_common as C
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    for model in a.model:
        res, art = CM.RES2 / a.out / model, CM.ART2 / a.out / model
        if (res / "manifest.json").exists():
            raise SystemExit(f"refusing to overwrite {res}")
        started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        fz = load_freeze(CM.RES2 / "freeze" / model, C.sha256_file)
        df, rman, steps_path, inputs = CM.load_replay_table(CM.RES2, a.replay, model, C.sha256_file)
        assert set(df["part"]) == {"new"}, "037 analysis expects only new tasks"
        old, _, _, in_old = CM.load_replay_table(CM.RES1, "replay_two_phase", model, C.sha256_file)
        assert not (set(df["task_id"]) & set(old["task_id"])), "task overlap with 031"
        print(f"== {model}: {len(df)} new rows", flush=True)
        s2 = part2(df, CM.load_steps_index(steps_path), fz, res, art, log=lambda m: print(m, flush=True))
        s3 = part3(df, old, res)
        summary = {"model": model, "teil2": s2, "teil3": s3}
        (res / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
        outputs = {f: C.sha256_file(res / f) for f in s2["files"] + s3["files"] + ["summary.json"]}
        outputs[s2["scores_file"]] = C.sha256_file(Path(s2["scores_file"]))
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"stage": "037 Teil 2 + 3", "n_boot": N_BOOT, "bootstrap": "episodes stratified by policy (Teil 2); policy x source (Teil 3); tasks (non-monotone test)",
                          "criteria": {k: list(v) for k, v in CRITERIA.items()}, "E3_rule": E3_RULE, "gate_episodes": GATE_EPISODES,
                          "met_rule": "point >= threshold and lower CI bound > 0", "mid": MID, "zero": ZERO, "hundred": HUNDRED,
                          "pca": "none (frozen models of Teil 0)"},
               "seeds": {"bootstrap": BOOT_SEED}, "inputs": {**inputs, **in_old, **fz["inputs"]},
               "model": rman.get("model"), "adapters": rman.get("adapters"), "sae": rman.get("sae"), "heads": rman.get("heads"),
               "labels": rman.get("labels"), "outputs": outputs, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1, default=str) + "\n")
        print(json.dumps({"model": model, "gate": s2["gate"], "criteria": s2["criteria"], "E3": s2["E3"]}, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
