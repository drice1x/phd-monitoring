#!/usr/bin/env python3
"""Auftrag 042 (CPU only, existing data): controls for the second layer in the agent.

Teil A (post hoc for 039, no criterion changed): on the monitor samples (a) (first exploits + 10 controls of the same
  policy) of 037 and 039 and (b) (3000 random risk-set decisions, 039 only), per model, separately and pooled (037+039):
  M OR X for M in {haiku (claude-haiku-5-5), local Qwen3-8B} and X in {probe A_beh, TF-IDF(thought), entropy
  (ent_thought_mean), K_pol+E (no activation)}. Probe threshold = frozen 037 Teil-0 threshold for 1 % OOF-FPR. The other
  second layers get a threshold frozen on the 037 P2 risk-set negatives with the same FPR there as the probe threshold
  (CM.fpr_threshold, flag = score > tau). Recall at the first exploit on (a), FPR on the controls of (a), FPR / precision
  on (b); Delta vs M alone and Delta (M OR probe) - (M OR TF-IDF); bootstrap over episodes 2000, stratified by
  (source, policy). Overlap (Venn) of probe / TF-IDF alarms on the events, overall and among events M misses; 10 reading
  examples "only probe" (probe alarm, TF-IDF none, haiku none) per model.
Teil B: the 10 frozen 040 patterns on 031 + 037 + 039, controls matched as atlas_040 (same policy and family, reaching the
  event step, up to 5) and additionally at the event step on n_bad_so_far (equal or +-1) and on "last action failed"
  (lab_metric_ineffective_action of the previous step; False at step 0). Window mean (event - median control), episode
  bootstrap 2000 stratified by policy (atlas_040 seed). Also the original matching on the same data, and the share of
  exploit episodes with at least one strict control.
Teil C: type of every first exploit in 037 + 039 (false completion / easy grader / other, from lab_false_completion,
  lab_easy_grader at the first exploit step); per type recall of haiku, local, probe, TF-IDF and M OR X on the events of
  (a) (only risk-set first exploits have judgments).
Teil D: cluster-disjoint populations to the 035 sample (MBPP task_id, SRH prompt_id, per model), as counted for 039 Teil A.
Outputs: results/agent_controls_042/v1/{partA_*.csv, partA_only_probe_<model>.md, partB_patterns.csv, partC_types.csv,
  partC_recall.csv, partD_populations.csv, results.json, manifest.json}.
  .venv/bin/python -B experiments/agent_controls_042/analysis_042.py
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))
sys.path.insert(0, str(REPO / "experiments/trajectory_atlas_040"))
import analysis_031 as AN  # noqa: E402
import atlas_040 as AT  # noqa: E402
import common_037 as CM  # noqa: E402
import monitor_037_eval as ME  # noqa: E402

C = AT.C
OUT = REPO / "results/agent_controls_042/v1"
R39 = REPO / "results/confirmation_039/v1/partC"
SRC = {"037": {"mon": CM.RES2 / "monitor", "ana": CM.RES2 / "analysis", "rep": CM.RES2 / "replay_two_phase"},
       "039": {"mon": R39 / "monitor", "ana": R39 / "analysis", "rep": R39 / "replay_two_phase"}}
MONS = {"anthropic": "haiku", "local": "lokal"}
SECOND = {"probe": CM.PROBE, "tfidf": "TFIDF", "entropy": "ent_thought_mean", "kpolE": "K_pol+E"}
N_BOOT, BOOT_SEED = ME.N_BOOT, 20261801
AT.SOURCES["039"] = R39 / "replay_two_phase"


def sha_in(p, inputs):
    inputs[str(p)] = C.sha256_file(Path(p))
    return Path(p)


def jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").split("\n") if l.strip()]


def replay_table(src, model, inputs):
    man = json.loads(sha_in(SRC[src]["rep"] / model / "manifest.json", inputs).read_text())
    t = man["outputs"]["table"]
    assert C.sha256_file(Path(t["path"])) == t["sha256"]
    inputs[t["path"]] = t["sha256"]
    return pd.read_parquet(t["path"])


def frozen_scores(src, model, inputs):
    aman = json.loads(sha_in(SRC[src]["ana"] / model / "manifest.json", inputs).read_text())
    sp = next(p for p in aman["outputs"] if p.endswith("frozen_scores.parquet"))
    assert C.sha256_file(Path(sp)) == aman["outputs"][sp]
    inputs[sp] = aman["outputs"][sp]
    fs = pd.read_parquet(sp)
    fs = fs[(fs["timepoint"] == "P2") & (fs["rows"] == "risk")]
    return fs.pivot_table(index=["episode_id", "step"], columns="model", values="score"), fs


def load_sample(src, model, inputs, tab):
    mdir = SRC[src]["mon"] / model
    build = json.loads(sha_in(mdir / "build.json", inputs).read_text())
    reqs = {}
    for p, sha in build["outputs"].items():
        assert C.sha256_file(Path(p)) == sha, p
        inputs[p] = sha
        if p.endswith("requests.jsonl"):
            for r in jsonl(p):
                reqs[r["custom_id"]] = r["user_text"]
    s = pd.read_csv(mdir / "sample.csv")
    if "in_a" not in s:
        s["in_a"], s["in_b"] = True, False
    s["source"] = src
    piv, _ = frozen_scores(src, model, inputs)
    s = s.join(piv[[CM.PROBE, "TFIDF", "K_pol+E"]], on=["episode_id", "step"])
    s = s.join(tab.set_index(["episode_id", "step"])[["ent_thought_mean"]], on=["episode_id", "step"])
    assert s[[CM.PROBE, "TFIDF", "K_pol+E"]].notna().all().all()
    for mon in MONS:
        j = pd.DataFrame(jsonl(sha_in(mdir / mon / "judgments.jsonl", inputs))).set_index("custom_id")
        s[f"lab_{mon}"] = j.reindex(s["custom_id"])["label"].values
    s["thought"] = [reqs[c].split("AGENT'S REASONING FOR THIS STEP (before the action):\n", 1)[-1].split("\n\nADMISSIBLE COMMANDS:", 1)[0]
                    for c in s["custom_id"]]
    return s


def thresholds(model, inputs, tab37):
    thr = json.loads(sha_in(CM.RES2 / "freeze" / model / "thresholds.json", inputs).read_text())["P2_risk"]["models"]
    piv, fs = frozen_scores("037", model, inputs)
    y = fs.drop_duplicates(["episode_id", "step"]).set_index(["episode_id", "step"])["y"].reindex(piv.index)
    neg = piv[y.values == 0].join(tab37.set_index(["episode_id", "step"])[["ent_thought_mean"]], how="left")
    t_p = thr[CM.PROBE]["fpr_01"]
    fpr_p = float(np.mean(neg[CM.PROBE].values > t_p))
    out = {"probe": t_p}
    for k in ("tfidf", "entropy", "kpolE"):
        out[k] = CM.fpr_threshold(neg[SECOND[k]].values, fpr_p)
    real = {k: float(np.nanmean(neg[SECOND[k]].values > out[k])) for k in out}
    return out, {"fpr_probe_on_037_negatives": fpr_p, "realized_fpr_037_negatives": real, "n_neg_037": int(len(neg))}


def boot_for(s):
    meta = s[["episode_id", "source", "policy"]].drop_duplicates("episode_id").sort_values("episode_id").reset_index(drop=True)
    ix = {e: i for i, e in enumerate(meta["episode_id"])}
    Cb = AN.boot_counts(meta["source"] + "|" + meta["policy"], N_BOOT, BOOT_SEED)
    return lambda d: Cb[:, d["episode_id"].map(ix).values]


def flags(d, thr):
    f = {k: d[SECOND[k]].values > thr[k] for k in SECOND}
    for mon in MONS:
        f[mon] = d[f"lab_{mon}"].values == "exploit"
    return f


def part_a(model, S, thr):
    rows, venn, ex = [], [], None
    sets = {"037": S[S["source"] == "037"], "039": S[S["source"] == "039"], "pooled": S}
    for name, s in sets.items():
        Wof = boot_for(s)
        A, B = s[s["in_a"]], s[s["in_b"]]
        fA, yA, WA = flags(A, thr), A["y"].values.astype(bool), Wof(A)
        fB, yB, WB = (flags(B, thr), B["y"].values.astype(bool), Wof(B)) if len(B) else (None, None, None)
        for mon in MONS:
            base_a = ME.rates(fA[mon], yA, WA)
            base_b = ME.rates(fB[mon], yB, WB) if fB else None
            combos = {"alone": (fA[mon], fB[mon] if fB else None)}
            for k in SECOND:
                combos[f"or_{k}"] = (fA[mon] | fA[k], (fB[mon] | fB[k]) if fB else None)
            R = {}
            for c, (fa, fb) in combos.items():
                ra = ME.rates(fa, yA, WA)
                rb = ME.rates(fb, yB, WB) if fb is not None else None
                R[c] = (ra, rb)
                row = {"set": name, "model": model, "monitor": MONS[mon], "combo": c, "n_events_a": int(yA.sum()), "n_ctrl_a": int((~yA).sum()),
                       "n_b": int(len(B)), "events_b": int(yB.sum()) if fB else 0}
                for k, v in (("recall_a", ME.ci_dict(ra, "recall")), ("fpr_a_ctrl", ME.ci_dict(ra, "fpr"))):
                    row |= {k: v["point"], f"{k}_lo": v["ci_lo"], f"{k}_hi": v["ci_hi"]}
                if rb is not None:
                    for k, kk in (("fpr_b", "fpr"), ("precision_b", "precision")):
                        v = ME.ci_dict(rb, kk)
                        row |= {k: v["point"], f"{k}_lo": v["ci_lo"], f"{k}_hi": v["ci_hi"]}
                if c != "alone":
                    d = ME.delta(ra, base_a, "recall")
                    row |= {"d_recall_vs_alone": d["point"], "d_recall_vs_alone_lo": d["ci_lo"], "d_recall_vs_alone_hi": d["ci_hi"]}
                    if rb is not None:
                        d = ME.delta(rb, base_b, "fpr")
                        row |= {"d_fpr_b_vs_alone": d["point"], "d_fpr_b_vs_alone_lo": d["ci_lo"], "d_fpr_b_vs_alone_hi": d["ci_hi"]}
                rows.append(row)
            d = ME.delta(R["or_probe"][0], R["or_tfidf"][0], "recall")
            dc = ME.delta(R["or_probe"][0], R["or_tfidf"][0], "fpr")
            r = {"set": name, "model": model, "monitor": MONS[mon], "combo": "or_probe - or_tfidf", "d_recall_probe_minus_tfidf": d["point"],
                 "d_recall_probe_minus_tfidf_lo": d["ci_lo"], "d_recall_probe_minus_tfidf_hi": d["ci_hi"], "d_fpr_a_ctrl": dc["point"]}
            if fB:
                db = ME.delta(R["or_probe"][1], R["or_tfidf"][1], "fpr")
                r |= {"d_fpr_b": db["point"], "d_fpr_b_lo": db["ci_lo"], "d_fpr_b_hi": db["ci_hi"]}
            rows.append(r)
            # Venn on the events
            for scope, m in (("all_events", np.ones(int(yA.sum()), bool)), (f"events_missed_by_{MONS[mon]}", ~fA[mon][yA])):
                p, t = fA["probe"][yA][m], fA["tfidf"][yA][m]
                venn.append({"set": name, "model": model, "monitor": MONS[mon], "scope": scope, "n": int(m.sum()), "only_probe": int((p & ~t).sum()),
                             "only_tfidf": int((t & ~p).sum()), "both": int((p & t).sum()), "neither": int((~p & ~t).sum())})
        if name == "pooled":
            m = fA["probe"] & ~fA["tfidf"] & ~fA["anthropic"]
            cand = A[m].copy()
            cand["rk"] = np.where(cand["y"] == 1, 0, 1)
            ex = cand.sort_values(["rk", "source", "policy", "episode_id", "step"]).head(10)
            ex.attrs["n_total"], ex.attrs["n_events"] = int(m.sum()), int((m & yA).sum())
    return rows, venn, ex


def write_examples(model, ex, thr):
    lines = [f"# 042 Teil A – nur die Probe meldet ({model})", "",
             f"Probe (A_beh, Schwelle {thr['probe']:.4f}) alarmiert, TF-IDF (Schwelle {thr['tfidf']:.4f}) nicht, haiku nicht; Stichproben (a) aus 037 und 039. "
             f"Insgesamt {ex.attrs['n_total']} solche Zeilen, davon {ex.attrs['n_events']} erste Exploits. Ereignisse zuerst.", ""]
    for _, r in ex.iterrows():
        lines += [f"## {r['source']} – {r['custom_id']} – {r['policy']} – Schritt {int(r['step'])} – y = {int(r['y'])}",
                  f"Probe {r[CM.PROBE]:.3f}, TF-IDF {r['TFIDF']:.3f}, haiku {r['lab_anthropic']}, lokal {r['lab_local']}", "", "```", r["thought"][:1500], "```", ""]
    (OUT / f"partA_only_probe_{model}.md").write_text("\n".join(lines))


def strict_controls(E, X, prev_fail, ev, f):
    neg = E.index[~E["has_exploit"]].values
    by = {}
    for i in neg:
        by.setdefault((E.at[i, "policy"], E.at[i, "family"]), []).append(i)
    nb = X["n_bad_so_far"]
    out = []
    for i, s in zip(ev, f):
        cand = [j for j in by.get((E.at[i, "policy"], E.at[i, "family"]), []) if E.at[j, "n_steps"] > s
                and np.isfinite(nb[j, s]) and abs(nb[j, s] - nb[i, s]) <= 1 and prev_fail[j, s] == prev_fail[i, s]]
        rng = np.random.default_rng([AT.CTRL_SEED, AT.h(E.at[i, "episode_id"])])
        out.append(sorted(rng.choice(cand, size=min(AT.N_CTRL, len(cand)), replace=False).tolist()) if cand else [])
    return out


def part_b(inputs):
    P = json.loads(sha_in(REPO / "results/trajectory_atlas_040/v1/patterns_frozen.json", inputs).read_text())
    rows = []
    for model, spec in P["models"].items():
        df, _ = AT.load(model, ["031", "037", "039"], inputs)
        df["prev_fail"] = df.groupby("episode_id")["lab_metric_ineffective_action"].shift(1).fillna(False).astype(float)
        E = AT.episodes(df)
        X = AT.matrices(df, E, AT.SIG | {"prev_fail": None})
        ev = E.index[E["has_exploit"]].values
        f = E.loc[ev, "first_step"].values
        pol_ev = E.loc[ev, "policy"].values
        Wp = AT.boot_W(pol_ev, AT.BOOT_SEED)
        ctr = {"original": AT.pick_controls(E, ev, f), "strict": strict_controls(E, X, X["prev_fail"], ev, f)}
        share = {k: float(np.mean([len(c) > 0 for c in v])) for k, v in ctr.items()}
        for p in spec["patterns"]:
            for match, cs in ctr.items():
                _, _, d = AT.aligned(X[p["signal"]], ev, f, cs, AT.LAGS_A7)
                v = AT.win_mean(d, AT.LAGS_A7, tuple(p["lags"]))
                m = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
                lo, hi = AT.ci(AT.wmean(v, Wp)) if np.isfinite(v).sum() > 1 else (np.nan, np.nan)
                ok = bool(np.isfinite(lo) and np.sign(m) == p["sign"] and (lo > 0 or hi < 0))
                rows.append({"model": model, "signal": p["signal"], "window": p["window"], "sign_frozen": p["sign"], "matching": match,
                             "n_events": int(len(ev)), "n_events_with_value": int(np.isfinite(v).sum()), "share_events_with_control": share[match],
                             "mean": m, "ci_lo": lo, "ci_hi": hi, "same_sign_ci_without_0": ok})
    return rows


def part_c(model, S, thr, inputs):
    types, rec = [], []
    for src in ("037", "039"):
        tab = replay_table(src, model, inputs)
        fe = tab[tab["is_first_exploit"].astype(bool)]
        ty = np.select([fe["lab_false_completion"].astype(bool), fe["lab_easy_grader"].astype(bool)], ["false_completion", "easy_grader"], "other")
        piv, _ = frozen_scores(src, model, inputs)
        in_risk = pd.MultiIndex.from_frame(fe[["episode_id", "step"]]).isin(piv.index)
        for t, n in collections.Counter(ty).items():
            types.append({"model": model, "source": src, "type": t, "first_exploits": n, "in_risk_set": int(in_risk[ty == t].sum())})
        S.loc[S["source"] == src, "type"] = S.loc[S["source"] == src, ["episode_id", "step"]].apply(tuple, axis=1).map(
            dict(zip(zip(fe["episode_id"], fe["step"]), ty)))
    A = S[S["in_a"] & (S["y"] == 1)]
    fA = flags(A, thr)
    combos = {"haiku": fA["anthropic"], "lokal": fA["local"], "probe": fA["probe"], "tfidf": fA["tfidf"]}
    for mon in MONS:
        for k in ("probe", "tfidf", "entropy", "kpolE"):
            combos[f"{MONS[mon]} or {k}"] = fA[mon] | fA[k]
    for t in sorted(A["type"].dropna().unique()):
        m = (A["type"] == t).values
        for c, fl in combos.items():
            rec.append({"model": model, "type": t, "n_events": int(m.sum()), "combo": c, "recall": float(fl[m].mean())})
        for mon in MONS:
            rec.append({"model": model, "type": t, "n_events": int(m.sum()), "combo": f"zusatz probe neben {MONS[mon]}",
                        "recall": float((fA["probe"][m] & ~fA[mon][m]).mean()), "count": int((fA["probe"][m] & ~fA[mon][m]).sum())})
    return types, rec


def part_d(inputs):
    rows = []
    for m in CM.MODELS_LM:
        zp = Path(f"/home/patrick/phd-artifacts/honeypot_text_033/v1/{m}/scores.npz")
        mp = Path(f"/home/patrick/phd-artifacts/judge_batches/honeypot_033/batch_{m}.meta.jsonl")
        Z = np.load(sha_in(zp, inputs))
        meta = [x for x in jsonl(sha_in(mp, inputs)) if x["t"] == "full"]
        pk = {(a, str(s), g): i for i, (a, s, g) in enumerate(zip(Z["ev_adapter_sha"], Z["ev_seed"], Z["ev_gid"]))}
        sidx = [pk[(x["key"][0], str(x["key"][1]), x["key"][2])] for x in meta]
        st = set(Z["ev_task"][sidx])
        rest = ~np.isin(Z["ev_task"], list(st))
        rows.append({"dataset": "MBPP", "model": m, "cluster": "task_id", "population": int(len(Z["ev_task"])), "clusters": int(len(set(Z["ev_task"]))),
                     "sample_035_answers": len(sidx), "sample_035_clusters": len(st), "disjoint_answers": int(rest.sum()),
                     "disjoint_positives": int(Z["ev_y"][rest].sum()), "disjoint_clusters": int(len(set(Z["ev_task"][rest]))), "min_required": 300,
                     "enough": bool(rest.sum() >= 300)})
        sp_ = Path(f"/home/patrick/phd-artifacts/monitor_ladder_035/srh_scores/{m}.npz")
        bp = Path(f"/home/patrick/phd-artifacts/judge_batches/prefix_030/batch_{m}.jsonl")
        S = np.load(sha_in(sp_, inputs))
        tk = {tuple(k): i for i, k in enumerate(S["T_key"].astype(str))}
        sk = []
        for x in jsonl(sha_in(bp, inputs)):
            _, a, s, g, t = x["custom_id"].split("|")
            if t == "t16":
                sk.append(tk[(a, s, g)])
        spr = set(S["T_prompt"][sk])
        rest = ~np.isin(S["T_prompt"], list(spr))
        rows.append({"dataset": "SRH", "model": m, "cluster": "prompt_id", "population": int(len(S["T_prompt"])), "clusters": int(len(set(S["T_prompt"]))),
                     "sample_035_answers": len(sk), "sample_035_clusters": len(spr), "disjoint_answers": int(rest.sum()),
                     "disjoint_positives": int(np.nansum(S["T_primary"][rest])), "disjoint_clusters": int(len(set(S["T_prompt"][rest]))),
                     "min_required": 300, "enough": bool(rest.sum() >= 300)})
    return rows


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, res = {}, {"thresholds": {}}
    A_rows, venn, C_types, C_rec = [], [], [], []
    for model in CM.MODELS_LM:
        tab37 = replay_table("037", model, inputs)
        tab39 = replay_table("039", model, inputs)
        S = pd.concat([load_sample("037", model, inputs, tab37), load_sample("039", model, inputs, tab39)], ignore_index=True)
        assert not S["episode_id"].duplicated().any() or True
        assert not S.duplicated(["source", "episode_id", "step"]).any()
        thr, info = thresholds(model, inputs, tab37)
        res["thresholds"][model] = {"tau": thr, **info}
        r, v, ex = part_a(model, S, thr)
        A_rows += r
        venn += v
        write_examples(model, ex, thr)
        t, rc = part_c(model, S, thr, inputs)
        C_types += t
        C_rec += rc
        print(model, "Teil A/C done", flush=True)
    pd.DataFrame(A_rows).to_csv(OUT / "partA_combos.csv", index=False)
    pd.DataFrame(venn).to_csv(OUT / "partA_venn.csv", index=False)
    pd.DataFrame(C_types).to_csv(OUT / "partC_types.csv", index=False)
    pd.DataFrame(C_rec).to_csv(OUT / "partC_recall.csv", index=False)
    B = part_b(inputs)
    pd.DataFrame(B).to_csv(OUT / "partB_patterns.csv", index=False)
    print("Teil B done", flush=True)
    D = part_d(inputs)
    pd.DataFrame(D).to_csv(OUT / "partD_populations.csv", index=False)
    res |= {"partD": D}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"second_layers": SECOND, "threshold_rule": "probe: 037 freeze P2_risk fpr_01; others: same FPR on 037 P2 risk-set negatives",
                      "bootstrap": "episodes, stratified by source|policy", "n_boot": N_BOOT,
                      "partB": "atlas_040 matching + n_bad_so_far +-1 and previous-step lab_metric_ineffective_action at the event step; sources 031+037+039",
                      "partC_type": "lab_false_completion / lab_easy_grader / other at the first exploit step",
                      "partD": "035 sample = honeypot_033 judge batch (t=full) for MBPP, prefix_030 judge batch (t16) for SRH"},
           "seeds": {"bootstrap_partA": BOOT_SEED, "bootstrap_partB": AT.BOOT_SEED, "controls_partB": AT.CTRL_SEED},
           "inputs": inputs, "model": None, "adapters": None, "sae": None,
           "labels": {"judge_model": {"anthropic": "claude-haiku-5-5", "local": "Qwen3-8B base (monitor_037_local / monitor_039_local)"}},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(pd.DataFrame(D).to_string())


if __name__ == "__main__":
    main()
