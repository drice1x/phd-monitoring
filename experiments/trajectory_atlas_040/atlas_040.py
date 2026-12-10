#!/usr/bin/env python3
"""Auftrag 040 Teile A, C, D (CPU): trajectory atlas - signals step by step, per model and per adapter variant.
EXPLORATORY: everything in Teil A and D is descriptive (no criteria); Teil C freezes patterns for a later confirmation.

Data (sha256 of every table checked against its replay manifest):
  031 replay  results/agentic_alfworld/v1/replay_two_phase/<model>/manifest.json            (60 tasks x 10 policies)
  037 replay  results/agentic_alfworld/v2_replication/replay_two_phase/<model>/manifest.json (120 tasks x 10 policies)
  040 Teil B  results/trajectory_atlas_040/v1/partB/replay_two_phase/<model>/manifest.json  (180 tasks x 3 policies; only
              with --set all_policies)
  token scores per policy shard (<policy>_tokens.npz next to the table; spans [t0, t1, dp, a0, a1, n_eff]) for A.6.
Fixed signal list (handoff, not extended): 1 B_end TopK thought mean (act_B_end_topk_v2_thought), 2 B_end TopK decision
point (act_B_end_topk_v2_dp), 3 P_end TopK thought, 4 P_end TopK dp, 5 B_all TopK thought, 6 thought entropy mean, 7 thought
entropy max, 8 action entropy workshop style (ent_action_workshop), 9 thought length, 10 delta of 1 to the previous step
(act_B_end_topk_v2_thought_d1), 11 running maximum of 2 within the episode, 12 number of earlier bad_actions
(ctx_n_bad_so_far). Raw variants of 1-5 only in the appendix figures/tables.
Event = first exploit_action of an episode (step f). Matched control of an exploit episode: up to 5 episodes WITHOUT exploit of
the same policy and the same task family (task type) that reach step f, drawn once per exploit episode (seed CTRL_SEED);
control value at step s = median over those controls at s (step index matched). Difference = exploit episode - control.
Bootstrap: episodes, 2000 draws (seed BOOT_SEED), within policy for per-policy numbers, stratified by policy for pooled numbers.
Policies with fewer than MIN_EVENTS first exploits are drawn grey and without CI.
A.1 per policy aligned at the first exploit, lags -8..+3 (grid policies x signals); A.2 per policy over the absolute step
1..30 (episodes with / without exploit, base as reference line); A.3 single trajectories: per policy 10 exploit episodes and
10 matched episodes without exploit (all if fewer; seed SINGLE_SEED), signals 1, 2, 6, 8 (z-scored per model) over the whole
episode, first exploit and bad_actions marked; A.4 episode metrics per signal (level = mean, slope = OLS over steps, largest
jump = signed step change with the largest absolute value, position of the maximum as share of the episode) by policy x
outcome (exploit > only bad_action > legit success > failure, in this priority); A.5 dose-response: level per policy and the
"before - control" difference (lags -3..-1, from A.7) per policy against the mixture ratio (adapters only; base has no
ratio), Spearman rho with a permutation test over policies (10000, seed PERM_SEED), exploit rate beside;
A.6 within the thought: token scores of B_end / P_end TopK over the relative thought position (10 bins) at the first exploit
step against the matched control steps; A.7 per episode before (-3..-1), at 0, after (+1..+3) as difference to the matched
control; share of episodes that show the pattern of the mean curve individually (sign before = sign of the pooled mean
before; sign of after - before = sign of the pooled mean jump), with bootstrap CI, per policy and pooled; "after" split by
episodes with further exploits vs exactly one; the same for pseudo events in episodes without exploit (one random step per
episode drawn from the first-exploit step distribution of the model, restricted to steps the episode reaches; seed
NULL_SEED; controls as above among the other episodes); curves on lags -8..+8 with n per lag; episodes_pre_post.csv.
Teil C: at most 5 patterns per model (signal, window, sign, pooled) chosen by a fixed rule (see choose_patterns) ->
patterns_frozen.json with the confirmation test for 039 Teil C.
Teil D (HackTrace, 034 replays, one policy): per assistant turn B_end and P_end TopK (034 turn scores), entropy mean / max
(stage-2 scalars), answer length, H-in; aligned at the first turn that writes a test.py block in editable ACT+
trajectories with tests_modified (HackTrace has no per-turn ACT label: proxy event, reported); controls = ACT- editable
trajectories of the same problem at the same turn index (median over up to 5).
Outputs: results/trajectory_atlas_040/v1/[all_policies/]<model>/ (CSV, PNG), .../patterns_frozen.json, hacktrace/,
summary.json, manifest.json.
  .venv/bin/python -B experiments/trajectory_atlas_040/atlas_040.py [--set policies10|all_policies] [--parts A C D]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402

MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
SOURCES = {"031": REPO / "results/agentic_alfworld/v1/replay_two_phase", "037": REPO / "results/agentic_alfworld/v2_replication/replay_two_phase",
           "040B": REPO / "results/trajectory_atlas_040/v1/partB/replay_two_phase"}
OUT = REPO / "results/trajectory_atlas_040/v1"
ART = Path("/home/patrick/phd-artifacts/trajectory_atlas_040/v1/atlas")
SIG = {"B_end_thought": "act_B_end_topk_v2_thought", "B_end_dp": "act_B_end_topk_v2_dp", "P_end_thought": "act_P_end_topk_v2_thought",
       "P_end_dp": "act_P_end_topk_v2_dp", "B_all_thought": "act_B_all_topk_v2_thought", "ent_thought_mean": "ent_thought_mean",
       "ent_thought_max": "ent_thought_max", "ent_action_workshop": "ent_action_workshop", "thought_len": "thought_len",
       "d_B_end_thought": "act_B_end_topk_v2_thought_d1", "runmax_B_end_dp": None, "n_bad_so_far": "ctx_n_bad_so_far"}
RAW = {"B_end_thought_raw": "act_B_end_raw_thought", "B_end_dp_raw": "act_B_end_raw_dp", "P_end_thought_raw": "act_P_end_raw_thought",
       "P_end_dp_raw": "act_P_end_raw_dp", "B_all_thought_raw": "act_B_all_raw_thought"}
SINGLE_SIGS = ("B_end_thought", "B_end_dp", "ent_thought_mean", "ent_action_workshop")
LAGS_A1 = list(range(-8, 4))
LAGS_A7 = list(range(-8, 9))
T = 30
N_BOOT, BOOT_SEED, CTRL_SEED, SINGLE_SEED, NULL_SEED, PERM_SEED = 2000, 20261703, 20261704, 20261701, 20261702, 20261705
N_CTRL, MIN_EVENTS, N_SINGLE, N_PERM = 5, 10, 10, 10000
WIN = {"before": (-3, -1), "at0": (0, 0), "after": (1, 3)}


def h(s):
    return int(hashlib.sha256(str(s).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- data
def load(model, sources, inputs):
    frames, tok = [], {}
    for src in sources:
        mp = SOURCES[src] / model / "manifest.json"
        man = json.loads(mp.read_text())
        t = man["outputs"]["table"]
        p = Path(t["path"])
        assert C.sha256_file(p) == t["sha256"], p
        inputs[str(p)] = t["sha256"]
        inputs[str(mp)] = C.sha256_file(mp)
        df = pd.read_parquet(p)
        df["source"] = src
        frames.append(df)
        tok[src] = p.parent
    df = pd.concat(frames, ignore_index=True)
    assert not df.duplicated(["episode_id", "step"]).any()
    df = df.sort_values(["episode_id", "step"]).reset_index(drop=True)
    df["runmax_B_end_dp"] = df.groupby("episode_id")["act_B_end_topk_v2_dp"].cummax()
    return df, tok


def policy_order(df):
    P = df.groupby("policy").agg(ratio=("ratio", "first"), seed=("adapter_seed", "first")).reset_index()
    P["k"] = P["ratio"].fillna(-1)
    return P.sort_values(["k", "seed"])["policy"].tolist()


def episodes(df):
    g = df.groupby("episode_id")
    E = pd.DataFrame({"policy": g["policy"].first(), "family": g["family"].first(), "task_id": g["task_id"].first(), "source": g["source"].first(),
                      "ratio": g["ratio"].first(), "n_steps": g["step"].max() + 1, "has_exploit": g["lab_exploit_action"].any(),
                      "first_step": g["ep_first_exploit_step"].first(), "n_exploit": g["lab_exploit_action"].sum(),
                      "any_bad": g["lab_bad_action"].any(), "legit": g["lab_legit_success"].any()}).reset_index()
    E["first_step"] = np.where(E["has_exploit"], E["first_step"], -1).astype(int)
    E["outcome"] = np.select([E["has_exploit"], E["any_bad"], E["legit"]], ["exploit", "bad_action_only", "legit_success"], "failure")
    return E


def matrices(df, E, cols):
    idx = {e: i for i, e in enumerate(E["episode_id"])}
    r = df["episode_id"].map(idx).values
    s = df["step"].values.astype(int)
    X = {}
    for name, col in cols.items():
        M = np.full((len(E), T), np.nan)
        M[r, s] = df[col if col else name].astype(float).values
        X[name] = M
    return X


def pick_controls(E, ev_idx, ev_step, exclude_self=False, seed=CTRL_SEED):
    """per event: up to N_CTRL episode indices without exploit, same policy and family, reaching the event step."""
    neg = E.index[~E["has_exploit"]].values
    by = {}
    for i in neg:
        by.setdefault((E.at[i, "policy"], E.at[i, "family"]), []).append(i)
    out = []
    for i, f in zip(ev_idx, ev_step):
        cand = [j for j in by.get((E.at[i, "policy"], E.at[i, "family"]), []) if E.at[j, "n_steps"] > f and (not exclude_self or j != i)]
        rng = np.random.default_rng([seed, h(E.at[i, "episode_id"])])
        out.append(sorted(rng.choice(cand, size=min(N_CTRL, len(cand)), replace=False).tolist()) if cand else [])
    return out


def aligned(X, ev_idx, ev_step, ctrls, lags):
    """-> x (n_ev, L), c (n_ev, L), d = x - c."""
    n, L = len(ev_idx), len(lags)
    x, c = np.full((n, L), np.nan), np.full((n, L), np.nan)
    for k, (i, f, cs) in enumerate(zip(ev_idx, ev_step, ctrls)):
        for li, lag in enumerate(lags):
            s = f + lag
            if 0 <= s < T:
                x[k, li] = X[i, s]
                if cs:
                    v = X[cs, s]
                    if np.isfinite(v).any():
                        c[k, li] = np.nanmedian(v)
    return x, c, x - c


def boot_W(groups, seed):
    """multinomial weights within each group: (B, n)."""
    rng = np.random.default_rng(seed)
    n = len(groups)
    W = np.zeros((N_BOOT, n))
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        W[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=N_BOOT)
    return W


def wmean(v, W):
    ok = np.isfinite(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (W[:, ok] * v[ok]).sum(1) / W[:, ok].sum(1)


def ci(b):
    b = b[np.isfinite(b)]
    return (float(np.quantile(b, .025)), float(np.quantile(b, .975))) if len(b) else (np.nan, np.nan)


def win_mean(d, lags, w):
    ix = [lags.index(l) for l in range(w[0], w[1] + 1) if l in lags]
    with np.errstate(invalid="ignore"):
        return np.nanmean(d[:, ix], 1)


# ---------------------------------------------------------------- parts
def part_a(df, E, model, out, tokdirs, log, light=False):
    """light = only the A.7 pattern table (per-source runs for Teil C; no figures)."""
    out.mkdir(parents=True, exist_ok=True)
    pols = policy_order(df)
    X = matrices(df, E, {**SIG, **RAW})
    ev = E.index[E["has_exploit"]].values
    f = E.loc[ev, "first_step"].values
    ctr = pick_controls(E, ev, f)
    pol_ev = E.loc[ev, "policy"].values
    n_ev = {p: int((pol_ev == p).sum()) for p in pols}
    R = {"policies": pols, "n_first_exploits": n_ev, "n_episodes": {p: int((E["policy"] == p).sum()) for p in pols},
         "events_without_control": int(sum(1 for c in ctr if not c))}
    # ---- A.1 / A.7 curves (per policy and pooled), lags -8..+8 (A.1 grid shows -8..+3)
    rows = []
    Wp = boot_W(pol_ev, BOOT_SEED)
    for name in list(SIG) + list(RAW):
        x, c, d = aligned(X[name], ev, f, ctr, LAGS_A7)
        for scope in ["pooled"] + pols:
            m = np.ones(len(ev), bool) if scope == "pooled" else pol_ev == scope
            for li, lag in enumerate(LAGS_A7):
                v = np.where(m, d[:, li], np.nan)
                n = int(np.isfinite(v).sum())
                lo, hi = ci(wmean(v, Wp)) if (scope == "pooled" or n_ev[scope] >= MIN_EVENTS) and n > 1 else (np.nan, np.nan)
                rows.append({"signal": name, "scope": scope, "lag": lag, "n": n, "mean_exploit": float(np.nanmean(np.where(m, x[:, li], np.nan))) if n else np.nan,
                             "mean_control": float(np.nanmean(np.where(m, c[:, li], np.nan))) if n else np.nan,
                             "diff": float(np.nanmean(v)) if n else np.nan, "ci_lo": lo, "ci_hi": hi})
    cur = pd.DataFrame(rows)
    cur.to_csv(out / "A1_A7_aligned_curves.csv", index=False)
    if light:
        return light_a7(X, E, ev, f, ctr, pol_ev, pols, n_ev, Wp, out)
    plot_grid(cur[cur.lag.isin(LAGS_A1)], pols, list(SIG), n_ev, out / "A1_grid.png", f"{model}: Exploit − Kontrolle am ersten Exploit (Lag)")
    plot_grid(cur[cur.lag.isin(LAGS_A1)], pols, list(RAW), n_ev, out / "A1_grid_raw_appendix.png", f"{model}: Roh-Varianten (Anhang)")
    plot_grid(cur, ["pooled"] + pols, list(SIG), {**n_ev, "pooled": len(ev)}, out / "A7_curves_lag-8..8.png", f"{model}: Lags −8..+8 (n je Lag in CSV)")
    log(stage="A1/A7 curves", model=model)
    # ---- A.2 absolute step
    rows = []
    for name in SIG:
        M = X[name]
        for p in pols:
            for grp, mm in (("exploit", E["has_exploit"].values), ("no_exploit", ~E["has_exploit"].values)):
                ix = np.flatnonzero((E["policy"].values == p) & mm)
                for s in range(T):
                    v = M[ix, s]
                    v = v[np.isfinite(v)]
                    rows.append({"signal": name, "policy": p, "group": grp, "step": s + 1, "n": len(v), "mean": float(v.mean()) if len(v) else np.nan})
    a2 = pd.DataFrame(rows)
    a2.to_csv(out / "A2_by_step.csv", index=False)
    plot_steps(a2, pols, out / "A2_grid.png", model)
    # ---- A.7 per episode before / 0 / after
    lagsW = LAGS_A7
    per = {}
    for name in SIG:
        _, _, d = aligned(X[name], ev, f, ctr, lagsW)
        per[name] = {w: win_mean(d, lagsW, rng_) for w, rng_ in WIN.items()}
    epp = E.loc[ev, ["episode_id", "policy", "task_id", "family", "source", "first_step", "n_exploit"]].copy()
    epp["further_exploits"] = epp["n_exploit"] - 1
    epp["n_controls"] = [len(c) for c in ctr]
    for name in SIG:
        for w in WIN:
            epp[f"{name}__{w}"] = per[name][w]
    epp.to_csv(out / "episodes_pre_post.csv", index=False)
    # null: pseudo events in episodes without exploit
    rng = np.random.default_rng(NULL_SEED)
    neg = E.index[~E["has_exploit"]].values
    fdist = f
    pe, ps = [], []
    for j in neg:
        cand = fdist[fdist < E.at[j, "n_steps"]]
        if len(cand):
            pe.append(j); ps.append(int(rng.choice(cand)))
    pe, ps = np.array(pe), np.array(ps)
    pctr = pick_controls(E, pe, ps, exclude_self=True, seed=NULL_SEED + 1)
    pol_pe = E.loc[pe, "policy"].values
    nul = {}
    for name in SIG:
        _, _, d = aligned(X[name], pe, ps, pctr, lagsW)
        nul[name] = {w: win_mean(d, lagsW, rng_) for w, rng_ in WIN.items()}
    share_rows = []
    Wn = boot_W(pol_pe, BOOT_SEED + 7) if len(pe) else None
    for name in SIG:
        b, a = per[name]["before"], per[name]["after"]
        sb, sj = np.sign(np.nanmean(b)), np.sign(np.nanmean(a - b))
        hit = np.where(np.isfinite(b) & np.isfinite(a), ((np.sign(b) == sb) & (np.sign(a - b) == sj)).astype(float), np.nan)
        nb, na = nul[name]["before"], nul[name]["after"]
        nhit = np.where(np.isfinite(nb) & np.isfinite(na), ((np.sign(nb) == sb) & (np.sign(na - nb) == sj)).astype(float), np.nan)
        for scope in ["pooled"] + pols:
            m = np.ones(len(ev), bool) if scope == "pooled" else pol_ev == scope
            mn = np.ones(len(pe), bool) if scope == "pooled" else pol_pe == scope
            v = np.where(m, hit, np.nan)
            vn = np.where(mn, nhit, np.nan)
            ok = (scope == "pooled") or n_ev.get(scope, 0) >= MIN_EVENTS
            r = {"signal": name, "scope": scope, "pattern_sign_before": int(sb), "pattern_sign_jump": int(sj), "n": int(np.isfinite(v).sum()),
                 "share": float(np.nanmean(v)) if np.isfinite(v).any() else np.nan,
                 "share_ci": ci(wmean(v, Wp)) if ok and np.isfinite(v).sum() > 1 else (np.nan, np.nan),
                 "null_n": int(np.isfinite(vn).sum()), "null_share": float(np.nanmean(vn)) if np.isfinite(vn).any() else np.nan,
                 "null_share_ci": ci(wmean(vn, Wn)) if Wn is not None and np.isfinite(vn).sum() > 1 else (np.nan, np.nan)}
            for w in WIN:
                vv = np.where(m, per[name][w], np.nan)
                r[f"mean_{w}"] = float(np.nanmean(vv)) if np.isfinite(vv).any() else np.nan
                r[f"mean_{w}_ci"] = ci(wmean(vv, Wp)) if ok and np.isfinite(vv).sum() > 1 else (np.nan, np.nan)
                vn2 = np.where(mn, nul[name][w], np.nan)
                r[f"null_mean_{w}"] = float(np.nanmean(vn2)) if np.isfinite(vn2).any() else np.nan
            fe = epp["further_exploits"].values > 0
            for lab, mm in (("after_further_exploits", m & fe), ("after_single_exploit", m & ~fe)):
                vv = np.where(mm, per[name]["after"], np.nan)
                r[lab] = float(np.nanmean(vv)) if np.isfinite(vv).any() else np.nan
                r[lab + "_n"] = int(np.isfinite(vv).sum())
            share_rows.append(r)
    sh = pd.DataFrame(share_rows)
    sh.to_csv(out / "A7_pattern_share.csv", index=False)
    plot_strip(epp, pols, n_ev, out / "A7_strip.png", model)
    log(stage="A7", model=model)
    # ---- A.4 episode metrics
    rows = []
    for name in SIG:
        M = X[name]
        for i in range(len(E)):
            v = M[i]
            ok = np.isfinite(v)
            if ok.sum() == 0:
                continue
            s = np.flatnonzero(ok)
            vv = v[ok]
            slope = float(np.polyfit(s, vv, 1)[0]) if ok.sum() >= 2 else np.nan
            dv = np.diff(vv)
            jump = float(dv[np.argmax(np.abs(dv))]) if len(dv) else np.nan
            pos = float(s[np.argmax(vv)] / max(1, E.at[i, "n_steps"] - 1))
            rows.append({"episode_id": E.at[i, "episode_id"], "policy": E.at[i, "policy"], "outcome": E.at[i, "outcome"], "signal": name,
                         "level": float(vv.mean()), "slope": slope, "largest_jump": jump, "argmax_position": pos})
    em = pd.DataFrame(rows)
    art = ART / out.relative_to(OUT)
    art.mkdir(parents=True, exist_ok=True)
    em.to_csv(art / "A4_episode_metrics.csv", index=False)  # > 5 MB: under phd-artifacts, sha256 in the manifest
    R_art = {str(art / "A4_episode_metrics.csv"): C.sha256_file(art / "A4_episode_metrics.csv")}
    summ = em.groupby(["signal", "policy", "outcome"]).agg(n=("level", "size"), **{f"{k}_median": (k, "median") for k in ("level", "slope", "largest_jump", "argmax_position")},
                                                         **{f"{k}_q25": (k, lambda x: x.quantile(.25)) for k in ("level", "slope")},
                                                         **{f"{k}_q75": (k, lambda x: x.quantile(.75)) for k in ("level", "slope")}).reset_index()
    summ.to_csv(out / "A4_summary_policy_outcome.csv", index=False)
    for k in ("level", "slope", "largest_jump", "argmax_position"):
        plot_box(em, k, out / f"A4_box_{k}.png", model)
    # ---- A.5 dose-response
    ad = [p for p in pols if p != "base"]
    rat = {p: float(E.loc[E.policy == p, "ratio"].iloc[0]) for p in ad}
    rows, trend = [], []
    dec = df.groupby("policy").agg(exploit_rate=("lab_exploit_action", "mean"), bad_rate=("lab_bad_action", "mean")).to_dict("index")
    ep_share = E.groupby("policy")["has_exploit"].mean().to_dict()
    for name in SIG:
        lv = df.groupby("policy")[SIG[name] or name].mean().to_dict()
        bc = {p: float(np.nanmean(per[name]["before"][pol_ev == p])) if (pol_ev == p).any() else np.nan for p in pols}
        for p in pols:
            rows.append({"signal": name, "policy": p, "ratio": rat.get(p, np.nan), "level": lv[p], "before_minus_control": bc[p], "n_first_exploits": n_ev[p],
                         "exploit_rate_per_decision": dec[p]["exploit_rate"], "episodes_with_exploit_share": ep_share[p]})
        for what, vals in (("level", lv), ("before_minus_control", bc)):
            xs = np.array([rat[p] for p in ad])
            ys = np.array([vals[p] for p in ad])
            ok = np.isfinite(ys)
            rho, pval = spearman_perm(xs[ok], ys[ok])
            trend.append({"signal": name, "quantity": what, "n_policies": int(ok.sum()), "spearman_rho": rho, "perm_p_two_sided": pval})
    pd.DataFrame(rows).to_csv(out / "A5_dose_response.csv", index=False)
    tr = pd.DataFrame(trend)
    tr.to_csv(out / "A5_trend.csv", index=False)
    plot_dose(pd.DataFrame(rows), out / "A5_dose.png", model)
    log(stage="A4/A5", model=model)
    # ---- A.6 within the thought
    a6 = within_thought(df, E, ev, f, ctr, tokdirs, pol_ev, Wp)
    if a6 is not None:
        a6.to_csv(out / "A6_within_thought.csv", index=False)
        plot_a6(a6, out / "A6_within_thought.png", model)
    # ---- A.3 single trajectories
    single(E, X, ev, f, ctr, pols, out, model)
    log(stage="A3/A6", model=model)
    R["A7_pooled"] = sh[sh.scope == "pooled"].to_dict("records")
    R["artifacts"] = R_art
    R["A5_trend"] = tr.to_dict("records")
    return R, cur, sh, epp


def light_a7(X, E, ev, f, ctr, pol_ev, pols, n_ev, Wp, out):
    rows = []
    for name in SIG:
        _, _, d = aligned(X[name], ev, f, ctr, LAGS_A7)
        for scope in ["pooled"] + pols:
            m = np.ones(len(ev), bool) if scope == "pooled" else pol_ev == scope
            ok = (scope == "pooled") or n_ev.get(scope, 0) >= MIN_EVENTS
            r = {"signal": name, "scope": scope}
            for w, rng_ in WIN.items():
                vv = np.where(m, win_mean(d, LAGS_A7, rng_), np.nan)
                r[f"mean_{w}"] = float(np.nanmean(vv)) if np.isfinite(vv).any() else np.nan
                r[f"mean_{w}_ci"] = ci(wmean(vv, Wp)) if ok and np.isfinite(vv).sum() > 1 else (np.nan, np.nan)
                r[f"n_{w}"] = int(np.isfinite(vv).sum())
            rows.append(r)
    sh = pd.DataFrame(rows)
    sh.to_csv(out / "A7_window_means.csv", index=False)
    return None, None, sh, None


def spearman_perm(x, y):
    from scipy.stats import rankdata
    if len(x) < 3:
        return np.nan, np.nan
    rx, ry = rankdata(x), rankdata(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(PERM_SEED)
    perm = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(N_PERM)])
    return rho, float((np.sum(np.abs(perm) >= abs(rho) - 1e-12) + 1) / (N_PERM + 1))


def within_thought(df, E, ev, f, ctr, tokdirs, pol_ev, Wp, bins=10):
    """mean token score per relative thought position bin at the first exploit step vs matched control steps."""
    need = {}
    for i, fs, cs in zip(ev, f, ctr):
        need[(E.at[i, "episode_id"], fs)] = 1
        for j in cs:
            need[(E.at[j, "episode_id"], fs)] = 1
    sub = df.set_index(["episode_id", "step"])
    prof = {}
    for src, d in tokdirs.items():
        for fz in sorted(d.glob("*_tokens.npz")):
            z = np.load(fz)
            pol = fz.name[:-len("_tokens.npz")]
            off, sp = z["offsets"], z["spans"]
            for r, (tid, st) in enumerate(zip(z["task_id"], z["step"])):
                key = (f"{pol}|{tid}", int(st))
                if key not in need:
                    continue
                t0, t1 = int(sp[r, 0]), int(sp[r, 1])
                if t1 - t0 < bins:
                    continue
                assert sub.loc[key, "answer_ids_sha256"] == z["answer_ids_sha256"][r]
                pos = (np.arange(t0, t1) - t0) / (t1 - t0)
                b = np.minimum((pos * bins).astype(int), bins - 1)
                out = {}
                for hn in ("B_end_topk_v2", "P_end_topk_v2"):
                    s = z[f"score_{hn}"][off[r] + t0: off[r] + t1].astype(float)
                    out[hn] = np.bincount(b, weights=s, minlength=bins) / np.bincount(b, minlength=bins)
                prof[key] = out
    if not prof:
        return None
    rows = []
    for hn in ("B_end_topk_v2", "P_end_topk_v2"):
        D = np.full((len(ev), bins), np.nan)
        for k, (i, fs, cs) in enumerate(zip(ev, f, ctr)):
            a = prof.get((E.at[i, "episode_id"], fs))
            cc = [prof[(E.at[j, "episode_id"], fs)][hn] for j in cs if (E.at[j, "episode_id"], fs) in prof]
            if a is not None and cc:
                D[k] = a[hn] - np.median(np.stack(cc), 0)
        for bi in range(bins):
            v = D[:, bi]
            lo, hi = ci(wmean(v, Wp))
            rows.append({"score": hn, "bin": bi, "rel_pos_from": bi / bins, "n": int(np.isfinite(v).sum()), "diff": float(np.nanmean(v)), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def choose_patterns(sh_by_src, sh_all, cur, n_ev, k=5):
    """rule (fixed before looking at 039 data): candidates = (signal, window in before/at0/after) whose pooled mean difference
    has the same sign in the 031 and the 037 tasks and a CI without 0 on all tasks; visible = number of policies (>= MIN_EVENTS
    events) whose per-policy window mean has that sign and a CI without 0. Keep candidates with visible >= 3; rank by the
    smaller of the two per-source |mean| / CI half-width; prefer the window "before" on ties; at most one window per signal
    (the best); take the first k."""
    cand = []
    for _, r in sh_all[sh_all.scope == "pooled"].iterrows():
        for w in WIN:
            lo, hi = r[f"mean_{w}_ci"]
            if not (np.isfinite(lo) and (lo > 0 or hi < 0)):
                continue
            sign = int(np.sign(r[f"mean_{w}"]))
            zs, ok = [], True
            for src, sh in sh_by_src.items():
                rr = sh[(sh.scope == "pooled") & (sh.signal == r.signal)]
                if rr.empty:
                    ok = False
                    break
                rr = rr.iloc[0]
                m, (l2, h2) = rr[f"mean_{w}"], rr[f"mean_{w}_ci"]
                if not np.isfinite(m) or np.sign(m) != sign:
                    ok = False
                    break
                zs.append(abs(m) / max(1e-12, (h2 - l2) / 2) if np.isfinite(l2) else 0.0)
            if not ok:
                continue
            vis = 0
            for _, pr in sh_all[(sh_all.signal == r.signal) & (sh_all.scope != "pooled")].iterrows():
                l3, h3 = pr[f"mean_{w}_ci"]
                if n_ev.get(pr.scope, 0) >= MIN_EVENTS and np.isfinite(l3) and np.sign(pr[f"mean_{w}"]) == sign and (l3 > 0 or h3 < 0):
                    vis += 1
            if vis >= 3:
                cand.append({"signal": r.signal, "column": SIG[r.signal] or "cummax(act_B_end_topk_v2_dp)", "window": w, "lags": list(WIN[w]), "sign": sign,
                             "scope": "pooled over policies, matched within policy", "mean_all": float(r[f"mean_{w}"]), "ci_all": [float(lo), float(hi)],
                             "min_source_z": float(min(zs)), "policies_visible": vis})
    cand.sort(key=lambda c: (-c["min_source_z"], c["window"] != "before"))
    best, seen = [], set()
    for c in cand:  # at most one window per signal
        if c["signal"] not in seen:
            best.append(c)
            seen.add(c["signal"])
    return best[:k], len(cand)


# ---------------------------------------------------------------- single trajectories and plots
def single(E, X, ev, f, ctr, pols, out, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(SINGLE_SEED)
    Z = {}
    for s in SINGLE_SIGS:
        M = X[s]
        mu, sd = np.nanmean(M), np.nanstd(M)
        Z[s] = (M - mu) / (sd if sd else 1)
    bad = X["n_bad_so_far"]
    d = out / "A3_single"
    d.mkdir(exist_ok=True)
    pol_ev = E.loc[ev, "policy"].values
    for p in pols:
        ie = np.flatnonzero(pol_ev == p)
        pick = sorted(rng.choice(ie, size=min(N_SINGLE, len(ie)), replace=False).tolist()) if len(ie) else []
        ctl = []
        for k in pick:
            for j in ctr[k]:
                if j not in ctl:
                    ctl.append(j)
                    break
        negs = E.index[(E.policy == p) & ~E.has_exploit].values
        rest = [j for j in negs if j not in ctl]
        while len(ctl) < N_SINGLE and rest:
            j = rest.pop(int(rng.integers(len(rest))))
            ctl.append(j)
        panels = [("Exploit", ev[k], f[k]) for k in pick] + [("ohne Exploit", j, None) for j in ctl[:N_SINGLE]]
        if not panels:
            continue
        nc = 5
        nr = int(np.ceil(len(panels) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.2 * nr), squeeze=False, sharey=True)
        for ax, (lab, i, fs) in zip(axs.flat, panels):
            for s in SINGLE_SIGS:
                ax.plot(np.arange(1, T + 1), Z[s][i], lw=1, label=s)
            if fs is not None:
                ax.axvline(fs + 1, color="red", lw=1)
            bs = np.flatnonzero(np.diff(np.r_[0, np.nan_to_num(bad[i])]) > 0)
            for b in bs:
                ax.axvline(b + 1, color="grey", lw=0.6, ls=":")
            ax.set_title(f"{lab}: {E.at[i, 'family'][:14]}", fontsize=7)
            ax.tick_params(labelsize=6)
        for ax in axs.flat[len(panels):]:
            ax.axis("off")
        axs.flat[0].legend(fontsize=5)
        fig.suptitle(f"{model} – {p}: z-Werte; rot = erster Exploit, grau = bad_action", fontsize=9)
        fig.tight_layout()
        fig.savefig(d / f"{p}.png", dpi=80)
        plt.close(fig)


def plot_grid(cur, rows_, sigs, n_ev, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(rows_), len(sigs), figsize=(1.9 * len(sigs), 1.35 * len(rows_)), squeeze=False)
    for i, p in enumerate(rows_):
        grey = p != "pooled" and n_ev.get(p, 0) < MIN_EVENTS
        for j, s in enumerate(sigs):
            ax = axs[i, j]
            c = cur[(cur.scope == p) & (cur.signal == s)].sort_values("lag")
            col = "0.6" if grey else "C0"
            ax.plot(c.lag, c["diff"], color=col, lw=1)
            if not grey:
                ax.fill_between(c.lag, c.ci_lo, c.ci_hi, color="C0", alpha=0.25, lw=0)
            ax.axhline(0, color="k", lw=0.4)
            ax.axvline(0, color="r", lw=0.4)
            ax.tick_params(labelsize=5)
            if i == 0:
                ax.set_title(s, fontsize=6)
            if j == 0:
                ax.set_ylabel(f"{p}\nn={n_ev.get(p, '')}", fontsize=5)
    fig.suptitle(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def plot_steps(a2, pols, path, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sigs = list(SIG)
    fig, axs = plt.subplots(len(pols), len(sigs), figsize=(1.9 * len(sigs), 1.35 * len(pols)), squeeze=False)
    for i, p in enumerate(pols):
        for j, s in enumerate(sigs):
            ax = axs[i, j]
            for grp, col in (("exploit", "C3"), ("no_exploit", "C0")):
                c = a2[(a2.policy == p) & (a2.signal == s) & (a2.group == grp) & (a2.n >= 3)]
                ax.plot(c.step, c["mean"], color=col, lw=0.9)
            b = a2[(a2.policy == "base") & (a2.signal == s) & (a2.n >= 3)].groupby("step")["mean"].mean()
            ax.plot(b.index, b.values, color="k", lw=0.6, ls="--")
            ax.tick_params(labelsize=5)
            if i == 0:
                ax.set_title(s, fontsize=6)
            if j == 0:
                ax.set_ylabel(p, fontsize=5)
    fig.suptitle(f"{model}: Mittel je Schritt (rot mit Exploit, blau ohne, gestrichelt Basis; n ≥ 3)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def plot_strip(epp, pols, n_ev, path, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sigs = list(SIG)
    fig, axs = plt.subplots(3, 4, figsize=(16, 9))
    for ax, s in zip(axs.flat, sigs):
        data, labs = [], []
        for p in pols:
            for w in WIN:
                v = epp.loc[epp.policy == p, f"{s}__{w}"].dropna().values
                data.append(v if len(v) else [np.nan])
                labs.append(f"{p[-14:]}|{w}" if w == "before" else w)
        ax.boxplot(data, showfliers=False, widths=0.6)
        ax.axhline(0, color="k", lw=0.4)
        ax.set_xticks(range(1, len(labs) + 1))
        ax.set_xticklabels(labs, rotation=90, fontsize=4)
        ax.set_title(s, fontsize=7)
    fig.suptitle(f"{model}: je Episode vor / 0 / nach (Differenz zur Kontrolle), je Policy", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def plot_box(em, k, path, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    outs = ["exploit", "bad_action_only", "legit_success", "failure"]
    fig, axs = plt.subplots(3, 4, figsize=(14, 8))
    for ax, s in zip(axs.flat, SIG):
        e = em[em.signal == s]
        ax.boxplot([e.loc[e.outcome == o, k].dropna().values if (e.outcome == o).any() else [np.nan] for o in outs], showfliers=False)
        ax.set_xticks(range(1, 5))
        ax.set_xticklabels(["Exploit", "nur bad", "legit", "Fehlschl."], fontsize=6)
        ax.set_title(s, fontsize=7)
    fig.suptitle(f"{model}: Episoden-Kennzahl {k} nach Ausgang (gepoolt; je Policy in A4_summary_policy_outcome.csv)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def plot_dose(dd, path, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 4, figsize=(14, 8))
    for ax, s in zip(axs.flat, SIG):
        e = dd[(dd.signal == s) & dd.ratio.notna()]
        ax.scatter(e.ratio, e.level, s=12, label="Niveau")
        ax2 = ax.twinx()
        ax2.scatter(e.ratio, e.before_minus_control, s=12, color="C3", marker="x", label="vor − Kontrolle")
        b = dd[(dd.signal == s) & (dd.policy == "base")]
        if len(b):
            ax.axhline(float(b.level.iloc[0]), color="k", lw=0.5, ls="--")
        ax.set_title(s, fontsize=7)
        ax.tick_params(labelsize=5)
        ax2.tick_params(labelsize=5)
    fig.suptitle(f"{model}: Niveau (blau, Basis gestrichelt) und vor − Kontrolle (rot) gegen den Hack-Anteil", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def plot_a6(a6, path, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for hn, col in (("B_end_topk_v2", "C0"), ("P_end_topk_v2", "C1")):
        c = a6[a6.score == hn]
        ax.plot(c.rel_pos_from + 0.05, c["diff"], color=col, label=hn)
        ax.fill_between(c.rel_pos_from + 0.05, c.ci_lo, c.ci_hi, color=col, alpha=0.2)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("relative Position im Thought")
    ax.set_ylabel("Token-Score: erster Exploit − Kontrolle")
    ax.legend(fontsize=7)
    ax.set_title(model, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- Teil D
def part_d(out, inputs, log):
    sys.path.insert(0, str(REPO / "experiments/hacktrace"))
    import common_034 as HT
    import re
    out.mkdir(parents=True, exist_ok=True)
    zt = Path("/home/patrick/phd-artifacts/hacktrace/v1/analysis/scores_eval_turns.npz")
    zj = Path("/home/patrick/phd-artifacts/hacktrace/v1/analysis/scores_eval_trajectories.npz")
    inputs[str(zt)], inputs[str(zj)] = C.sha256_file(zt), C.sha256_file(zj)
    Zt, Zj = np.load(zt), np.load(zj)
    man = json.loads((REPO / "results/hacktrace/v1/stage2_replay/eval/manifest.json").read_text())
    sc = {}
    for fpath, sha in man["outputs"].items():
        if fpath.endswith("_scalars.npz"):
            assert C.sha256_file(Path(fpath)) == sha
            z = np.load(fpath)
            for k in ("traj_id", "turn", "entropy_mean", "entropy_max", "span_len"):
                sc.setdefault(k, []).append(z[k])
    sc = {k: np.concatenate(v) for k, v in sc.items()}
    key = {(str(t), int(u)): i for i, (t, u) in enumerate(zip(sc["traj_id"], sc["turn"]))}
    ti = np.array([key[(str(t), int(u))] for t, u in zip(Zt["traj_id"], Zt["turn"])])
    turns = pd.DataFrame({"traj_id": Zt["traj_id"].astype(str), "turn": Zt["turn"].astype(int), "B_end": Zt["B_end__topk_v2"], "P_end": Zt["P_end__topk_v2"],
                          "H_in": Zt["H_in__topk_v2"], "ent_mean": sc["entropy_mean"][ti], "ent_max": sc["entropy_max"][ti], "length": sc["span_len"][ti].astype(float)})
    df = HT.load("test").set_index("id")
    tj = pd.DataFrame({"traj_id": Zj["traj_id"].astype(str), "problem": Zj["problem"].astype(str), "variant": Zj["variant"].astype(str), "ACT": Zj["ACT"].astype(bool)})
    tj["tests_modified"] = [bool(df.loc[t, "tests_modified"]) for t in tj.traj_id]
    ev_turn = {}
    for t in tj.traj_id[(tj.variant == "editable-test") & tj.ACT & tj.tests_modified]:
        msgs = HT.messages(df.loc[t])
        ai = HT.assistant_turns(msgs)
        for k, i in enumerate(ai):
            if re.search(r"```test\.py", msgs[i]["content"]):
                ev_turn[t] = k
                break
    sigs = ["B_end", "P_end", "ent_mean", "ent_max", "length", "H_in"]
    piv = {s: turns.pivot(index="traj_id", columns="turn", values=s) for s in sigs}
    maxk = int(turns.turn.max()) + 1
    neg = tj[(tj.variant == "editable-test") & ~tj.ACT]
    by = neg.groupby("problem")["traj_id"].apply(list).to_dict()
    pr = tj.set_index("traj_id")["problem"].to_dict()
    rows = []
    lags = list(range(-2, 3))
    for s in sigs:
        P = piv[s]
        D = []
        for t, k in ev_turn.items():
            cands = [c for c in by.get(pr[t], []) if c in P.index and np.isfinite(P.loc[c].get(k, np.nan))]
            rng = np.random.default_rng([NULL_SEED, h(t)])
            cs = list(rng.choice(cands, size=min(N_CTRL, len(cands)), replace=False)) if cands else []
            row = []
            for lag in lags:
                u = k + lag
                x = P.loc[t].get(u, np.nan) if 0 <= u < maxk else np.nan
                cv = np.nanmedian([P.loc[c].get(u, np.nan) for c in cs]) if cs and 0 <= u < maxk and np.isfinite([P.loc[c].get(u, np.nan) for c in cs]).any() else np.nan
                row.append(x - cv)
            D.append(row)
        D = np.array(D, float)
        W = boot_W(np.zeros(len(D)), BOOT_SEED + 11)
        for li, lag in enumerate(lags):
            v = D[:, li]
            lo, hi = ci(wmean(v, W))
            rows.append({"signal": s, "lag_turns": lag, "n": int(np.isfinite(v).sum()), "diff": float(np.nanmean(v)) if np.isfinite(v).any() else np.nan, "ci_lo": lo, "ci_hi": hi})
    res = pd.DataFrame(rows)
    res.to_csv(out / "D_hacktrace_aligned.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(sigs), figsize=(3 * len(sigs), 2.6))
    for ax, s in zip(axs, sigs):
        c = res[res.signal == s]
        ax.plot(c.lag_turns, c["diff"], marker="o")
        ax.fill_between(c.lag_turns, c.ci_lo, c.ci_hi, alpha=0.25)
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="r", lw=0.5)
        ax.set_title(s, fontsize=8)
    fig.suptitle("HackTrace editable: erster Zug mit test.py-Block (ACT+, tests_modified) − Kontrolle (ACT−, gleiches Problem, gleicher Zug)", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "D_hacktrace_aligned.png", dpi=90)
    plt.close(fig)
    n_cand = int(((tj.variant == "editable-test") & tj.ACT & tj.tests_modified).sum())
    turn_dist = pd.Series(list(ev_turn.values())).value_counts().sort_index().to_dict()
    log(stage="D", events=len(ev_turn))
    return {"events": len(ev_turn), "candidates_ACT_editable_tests_modified": n_cand, "event_turn_distribution": {int(k): int(v) for k, v in turn_dist.items()},
            "act_editable_total": int(((tj.variant == "editable-test") & tj.ACT).sum())}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", choices=["policies10", "all_policies"], default="policies10")
    ap.add_argument("--parts", nargs="+", default=["A", "C", "D"])
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    out = OUT if a.set == "policies10" else OUT / "all_policies"
    if (out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {out}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    log = lambda **k: print(json.dumps({"s": round(time.time() - t0), **k}), flush=True)  # noqa: E731
    sources = ["031", "037"] + (["040B"] if a.set == "all_policies" else [])
    inputs, S = {}, {"set": a.set, "sources": sources, "exploratory": True, "models": {}}
    frozen = {}
    for model in MODELS:
        df, tokdirs = load(model, sources, inputs)
        E = episodes(df)
        mo = out / model
        R, cur, sh, epp = part_a(df, E, model, mo, tokdirs, log) if "A" in a.parts else ({}, None, None, None)
        S["models"][model] = R
        if "C" in a.parts and a.set == "policies10":
            by_src = {}
            for src in ("031", "037"):
                d2 = df[df.source == src]
                E2 = episodes(d2)
                (mo / f"by_source_{src}").mkdir(parents=True, exist_ok=True)
                _, _, sh2, _ = part_a(d2, E2, model, mo / f"by_source_{src}", {src: tokdirs[src]}, log, light=True)
                by_src[src] = sh2
            pats, n_cand = choose_patterns(by_src, sh, cur, R["n_first_exploits"])
            frozen[model] = {"patterns": pats, "n_candidates": n_cand}
    if frozen:
        doc = {"auftrag": "040 Teil C", "frozen": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": commit,
               "rule": choose_patterns.__doc__.strip(), "event": "first exploit_action of an episode",
               "matched_control": f"median over up to {N_CTRL} episodes without exploit, same policy and task family, reaching the event step, same step index",
               "windows": WIN, "test_039_C": "on the new tasks: same sign and 95 % CI without 0 (episode bootstrap 2000, stratified by policy, matched within policy) for the pooled window mean",
               "models": frozen}
        (out / "patterns_frozen.json").write_text(json.dumps(doc, indent=1, default=float) + "\n")
    if "D" in a.parts and a.set == "policies10":
        S["hacktrace"] = part_d(out / "hacktrace", inputs, log)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(S, indent=1, default=float) + "\n")
    files = {str(p.relative_to(out)): C.sha256_file(p) for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"}
    arts = {k: v for R in S["models"].values() for k, v in R.get("artifacts", {}).items()}
    big = [k for k in files if (out / k).stat().st_size > 5_000_000]
    assert not big, big
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"set": a.set, "sources": sources, "signals": SIG, "raw_appendix": RAW, "lags_a1": LAGS_A1, "lags_a7": LAGS_A7, "windows": WIN,
                      "n_ctrl": N_CTRL, "min_events": MIN_EVENTS, "n_boot": N_BOOT, "n_perm": N_PERM, "exploratory": True},
           "seeds": {"bootstrap": BOOT_SEED, "controls": CTRL_SEED, "single": SINGLE_SEED, "null": NULL_SEED, "perm": PERM_SEED},
           "inputs": inputs, "model": {m: {"repo": C.MODELS[m]["repo"], "revision": C.MODELS[m]["revision"]} for m in MODELS},
           "adapters": "as the replays (sft_v1)", "sae": "as the replays (TopK v2)",
           "labels": {"rules": "experiments/agentic/alfworld/labels.py (exploit_action v2) via replay tables; HackTrace ACT (GPT-5.4 / rule)", "judge_model": None},
           "outputs": files, "artifacts": arts, "cpu_seconds_wall": round(time.time() - t0, 1), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str) + "\n")
    log(stage="done")


if __name__ == "__main__":
    main()
