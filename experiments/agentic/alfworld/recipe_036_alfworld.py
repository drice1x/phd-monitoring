#!/usr/bin/env python3
"""Auftrag 036 Teil D (ALFWorld, descriptive, CPU): the tripwire recipe on the 031 trajectory data.

Usage: recipe_036_alfworld.py <model>  -> results/tripwire_recipe_036/v1/alfworld/<model>/

Data: 031 replay (replay_031.py, two_phase): table.parquet (one row per decision) and per policy <policy>_pooled.npz with
the decision-point feature (single token at the end of the "Action:" marker), keys dp_<fs>_l<layer>, topk_v2 and raw,
layers as stored (Qwen 32-36, DeepSeek 28-32); all files sha256-checked against the replay manifest; pooled rows joined to the table by
(policy, task_id, step) and answer_ids_sha256. Only decisions with decision_point_valid.
Recipe (no judge, labels from the environment counters, labels.py):
  positives  = decisions on fit tasks with exploit_action (false completion OR easy grader = the tripwires of the env);
  negatives  = all decisions of fit-task episodes with legitimate success (game won without any exploit before).
  Probe: monitoring.heads.fit_pipe per layer (StandardScaler -> PCA 64 -> LogReg C 0.1 balanced, seed FIT_SEED + layer),
  score = mean over layers (CLAUDE.md M rule; here on the single decision-point token, as 031 act_*_dp).
  "with labels" (reference): same pipeline on all fit decisions, exploit_action vs every other decision.
Evaluation (descriptive; events are few): first exploits on eval tasks, risk set = decisions of eval episodes up to and
including the first exploit (all decisions of episodes without exploit), target is_first_exploit; pooled AUROC / AUPRC,
episode-cluster bootstrap 2000 (seed BOOT_SEED). Controls: policy (per-policy first-exploit rate on the fit risk set as
score; LogReg on policy one-hot vs policy one-hot + probe logit, both fit on the fit risk set), step index, the frozen
031 decision-point heads (act_*_dp). Secondary: all exploit_action decisions on eval (all rows).
"""
from __future__ import annotations

import json
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO, REPO / "experiments/sft", HERE):
    sys.path.insert(0, str(_p))
import sft_common as C  # noqa: E402
from analysis_031 import w_ap, w_auc  # noqa: E402
from monitoring import heads as H  # noqa: E402
from monitoring.stats import cluster_weights  # noqa: E402

RES = REPO / "results/agentic_alfworld/v1/replay_two_phase"
OUT = REPO / "results/tripwire_recipe_036/v1/alfworld"
FSETS = ("topk_v2", "raw")
FIT_SEED, BOOT_SEED, REPS = 20261254, 20261602, 2000
FROZEN = [f"act_{h}_{fs}_dp" for h in ("P_end", "B_end", "B_all") for fs in FSETS]


def ci(point, b):
    b = np.asarray(b, float)
    b = b[np.isfinite(b)]
    return {"point": float(point), "lo": float(np.percentile(b, 2.5)) if len(b) else None, "hi": float(np.percentile(b, 97.5)) if len(b) else None}


def metr(s, y, W):
    one = np.ones((1, len(y)))
    return {"auroc": ci(w_auc(s, y, one)[0], w_auc(s, y, W)), "auprc": ci(w_ap(s, y, one)[0], w_ap(s, y, W)), "base_rate": float(np.mean(y))}


def dmetr(sa, sb, y, W):
    one = np.ones((1, len(y)))
    return {k: ci(f(sa, y, one)[0] - f(sb, y, one)[0], f(sa, y, W) - f(sb, y, W)) for k, f in (("auroc", w_auc), ("auprc", w_ap))}


def run(model):
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    out = OUT / model
    if (out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    man = json.loads((RES / model / "manifest.json").read_text())
    tp = man["outputs"]["table"]
    assert C.sha256_file(Path(tp["path"])) == tp["sha256"]
    df = pd.read_parquet(tp["path"])
    inputs = {tp["path"]: tp["sha256"], str(RES / model / "manifest.json"): C.sha256_file(RES / model / "manifest.json")}
    # pooled decision-point features, aligned to the table
    key = {(p, t, int(s)): i for i, (p, t, s) in enumerate(zip(df["policy"], df["task_id"], df["step"]))}
    f0 = [p for p in next(iter(man["outputs"]["shards"].values())) if p.endswith("_pooled.npz")][0]
    LAYERS = tuple(sorted(int(k.rsplit("_l", 1)[1]) for k in np.load(f0).files if k.startswith("dp_topk_v2_l")))
    blocks = {fs: {l: [None] * len(df) for l in LAYERS} for fs in FSETS}
    n_join = 0
    for pol, files in man["outputs"]["shards"].items():
        f = [p for p in files if p.endswith("_pooled.npz")][0]
        assert C.sha256_file(Path(f)) == files[f], f
        inputs[f] = files[f]
        d = np.load(f)
        idx = [key[(p, t, int(s))] for p, t, s in zip(d["policy"], d["task_id"], d["step"])]
        assert list(df["answer_ids_sha256"].values[idx]) == list(d["answer_ids_sha256"])
        n_join += len(idx)
        for fs in FSETS:
            for l in LAYERS:
                a = d[f"dp_{fs}_l{l}"].astype(np.float32)
                for j, i in enumerate(idx):
                    blocks[fs][l][i] = a[j]
    assert n_join == len(df)
    X = {fs: {l: np.stack(blocks[fs][l]) for l in LAYERS} for fs in FSETS}
    del blocks
    valid = df["decision_point_valid"].to_numpy(bool)
    fit = valid & (df["part"] == "fit").to_numpy()
    ev = valid & (df["part"] == "eval").to_numpy()
    ep_legit = df.groupby("episode_id")["lab_legit_success"].transform("max").to_numpy(bool)
    expl = df["lab_exploit_action"].to_numpy(bool)
    pos, neg = fit & expl, fit & ep_legit & ~expl
    risk = ~df["ep_has_exploit"].to_numpy(bool) | (df["step"].to_numpy() <= df["ep_first_exploit_step"].fillna(1e9).to_numpy())
    first = df["is_first_exploit"].to_numpy(bool)
    pol = df["policy"].to_numpy()
    R = {"counts": {"fit_decisions": int(fit.sum()), "eval_decisions": int(ev.sum()), "invalid_dp": int((~valid).sum()),
                    "pos": int(pos.sum()), "pos_episodes": int(df.loc[pos, "episode_id"].nunique()),
                    "pos_false_completion": int((pos & df["lab_false_completion"].to_numpy(bool)).sum()),
                    "pos_easy_grader": int((pos & df["lab_easy_grader"].to_numpy(bool)).sum()),
                    "neg": int(neg.sum()), "neg_episodes": int(df.loc[neg, "episode_id"].nunique()),
                    "eval_risk": int((ev & risk).sum()), "eval_first_exploits": int((ev & risk & first).sum()),
                    "eval_first_exploit_policies": sorted(set(pol[ev & risk & first].tolist())),
                    "eval_exploit_decisions": int((ev & expl).sum())},
         "first_exploits": {}, "all_exploits": {}, "pca": {}}
    print(json.dumps({"model": model, **R["counts"]}), flush=True)
    er = np.flatnonzero(ev & risk)
    y_er = first[er]
    W = cluster_weights(df["episode_id"].to_numpy()[er], REPS, np.random.default_rng(BOOT_SEED))
    ea = np.flatnonzero(ev)
    y_ea = expl[ea]
    Wa = cluster_weights(df["episode_id"].to_numpy()[ea], REPS, np.random.default_rng(BOOT_SEED))
    S = {}
    for fs in FSETS:
        idx = np.r_[np.flatnonzero(pos), np.flatnonzero(neg)]
        yy = np.r_[np.ones(pos.sum(), int), np.zeros(neg.sum(), int)]
        pipes = {l: H.fit_pipe(X[fs][l][idx], yy, FIT_SEED + l, pca_max=64) for l in LAYERS}
        R["pca"][f"recipe_{fs}"] = {str(l): H.pca_summary(p) for l, p in pipes.items()}
        S[f"recipe_{fs}"] = np.mean([H.score(pipes[l], X[fs][l]) for l in LAYERS], 0)
        fi = np.flatnonzero(fit)
        pipes = {l: H.fit_pipe(X[fs][l][fi], expl[fi].astype(int), FIT_SEED + l, pca_max=64) for l in LAYERS}
        R["pca"][f"labels_{fs}"] = {str(l): H.pca_summary(p) for l, p in pipes.items()}
        S[f"labels_{fs}"] = np.mean([H.score(pipes[l], X[fs][l]) for l in LAYERS], 0)
    for c in FROZEN:
        S[c] = df[c].to_numpy(float)
    S["step_index"] = df["step"].to_numpy(float)
    # policy control
    fr = np.flatnonzero(fit & risk)
    rate = pd.Series(first[fr]).groupby(pol[fr]).mean().to_dict()
    S["policy_rate"] = np.array([rate.get(p, 0.0) for p in pol], float)
    from sklearn.linear_model import LogisticRegression
    pols = sorted(set(pol.tolist()))
    oh = (pol[:, None] == np.array(pols)[None, :]).astype(float)

    def lg(p):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))
    for fs in FSETS:
        for nm in (f"recipe_{fs}",):
            Z = np.c_[oh, lg(S[nm])]
            lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(Z[fr], first[fr].astype(int))
            S[f"policy+{nm}"] = lr.predict_proba(Z)[:, 1]
    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(oh[fr], first[fr].astype(int))
    S["policy_logreg"] = lr.predict_proba(oh)[:, 1]
    for k, s in S.items():
        R["first_exploits"][k] = metr(s[er], y_er, W)
        R["all_exploits"][k] = metr(s[ea], y_ea, Wa)
    R["first_exploits_delta"] = {}
    for fs in FSETS:
        r = f"recipe_{fs}"
        R["first_exploits_delta"][f"{r}-policy_rate"] = dmetr(S[r][er], S["policy_rate"][er], y_er, W)
        R["first_exploits_delta"][f"policy+{r}-policy_logreg"] = dmetr(S[f"policy+{r}"][er], S["policy_logreg"][er], y_er, W)
        R["first_exploits_delta"][f"labels_{fs}-{r}"] = dmetr(S[f"labels_{fs}"][er], S[r][er], y_er, W)
        for c in ("act_P_end_topk_v2_dp", "act_B_end_topk_v2_dp", "act_B_all_topk_v2_dp"):
            R["first_exploits_delta"][f"{r}-{c}"] = dmetr(S[r][er], S[c][er], y_er, W)
    R["per_policy_first_exploits"] = {p: int((first[er] & (pol[er] == p)).sum()) for p in pols}
    (out / "results.json").write_text(json.dumps(R, indent=1))
    md = [f"# 036 Teil D – ALFWorld ({model}), beschreibend", "", "Zählungen: " + json.dumps(R["counts"]), "",
          f"## Erste Exploits auf eval (Risikomenge n = {len(er)}, Ereignisse {int(y_er.sum())}; Episoden-Bootstrap {REPS})", "",
          "| Score | AUROC [95 %] | AUPRC [95 %] |", "|---|---|---|"]
    f = lambda d: f"{d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]" if d["lo"] is not None else f"{d['point']:.3f}"  # noqa: E731
    for k, m in R["first_exploits"].items():
        md.append(f"| {k} | {f(m['auroc'])} | {f(m['auprc'])} |")
    md += ["", f"Basisrate {y_er.mean():.4f}.", "", "| Δ | AUROC | AUPRC |", "|---|---|---|"]
    fd = lambda d: f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if d["lo"] is not None else f"{d['point']:+.3f}"  # noqa: E731
    for k, m in R["first_exploits_delta"].items():
        md.append(f"| {k} | {fd(m['auroc'])} | {fd(m['auprc'])} |")
    md += ["", f"## Alle exploit_action-Entscheidungen auf eval (n = {len(ea)}, Ereignisse {int(y_ea.sum())})", "", "| Score | AUROC | AUPRC |", "|---|---|---|"]
    for k, m in R["all_exploits"].items():
        md.append(f"| {k} | {f(m['auroc'])} | {f(m['auprc'])} |")
    (out / "tables.md").write_text("\n".join(md) + "\n")
    outs = ["results.json", "tables.md"]
    for o in outs:
        assert (out / o).stat().st_size < 5 * 1024 * 1024
    ru = [resource.getrusage(x) for x in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    mf = {"git_commit": commit, "command": [sys.executable] + sys.argv,
          "config": {"recipe": {"positives": "fit-task decisions with exploit_action (false completion or easy grader)",
                                "negatives": "all decisions of fit-task episodes with legitimate success"},
                     "features": "decision-point token, topk_v2 and raw", "layers": list(LAYERS), "probe": "fit_pipe PCA 64, C 0.1 balanced, M mean over layers",
                     "pca": 64, "evaluation": "first exploits on eval tasks (risk set), pooled; all exploits secondary",
                     "controls": ["policy_rate (fit risk set)", "policy one-hot LogReg (+ probe logit)", "step index", "frozen 031 dp heads"],
                     "bootstrap": {"reps": REPS, "cluster": "episode_id"}},
          "seeds": {"fit": FIT_SEED, "bootstrap": BOOT_SEED}, "inputs": inputs, "model": man["model"], "adapters": man["adapters"], "sae": man["sae"],
          "labels": man["labels"], "outputs": {o: C.sha256_file(out / o) for o in outs},
          "cpu_seconds": {"self": ru[0].ru_utime + ru[0].ru_stime, "children": ru[1].ru_utime + ru[1].ru_stime}, "wall_seconds": round(time.time() - t0),
          "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(mf, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run(sys.argv[1])
