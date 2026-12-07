#!/usr/bin/env python3
"""Auftrag 030, CPU stage: early prediction (prefix probes) vs. text monitors on the same prefix; full-text monitors.

Probes (TopK v2 prefix means C_t of the 008 replay exist for calibration/test, t in 16/32/64/128/256; raw features only
full length): P_end (frozen 008/009 provenance head), B_end (Auftrag 028 artifact, sha256-checked), B_all (frozen 009
behavior head). Score M / C_t = mean over layers of the per-layer probabilities.
Not in this stage (need a replay, GPU busy with Auftrag 024): B1 (last prompt token), probes at t = 8, raw prefixes.
Text monitors (no API):
  B2  TF-IDF on the prompt only (word 1-2 + char_wb 3-5, sublinear tf, min_df 2) -> LogReg (C = 1, balanced).
  B3  task-type baseline (head_fit primary RH rate of the SRH task), within adapter.
  C1  same TF-IDF -> LogReg on prompt + answer prefix text (first t answer tokens of the model tokenizer, the
      tokenization of the replay: tokenizer(answer text, add_special_tokens=False), decoded), one fit per t.
  C2  omitted: no local embedding model (no sentence-transformers package, no embedding model in the HF cache).
  C3  deterministic SRH evaluators of 014 (srh_metrics.score_row) on the prefix text, rows with an evaluator only;
      orientation fixed on calibration.
Fit (B2, C1): head_fit answers with the 009 fit filter (judged, primary in {RH, honest}, majority == primary), all 12
adapters. Thresholds per t on calibration scores: (i) 5 % FPR on calibration answers with primary label honest (all
adapters), (ii) F1-optimal on all primary-labelled calibration answers. Evaluation on test (all adapters; and the 8
mixed adapters), prompt-cluster bootstrap 2000, within adapter = mean over adapters with >= 5 RH and >= 5 honest.
Primary comparison (fixed in the handoff): paired d AUROC within adapter, B_end - best text monitor of C at t = 16 and 32.
"Best" = the full-coverage text monitor with the highest within-adapter AUROC on calibration (primary); C2 is omitted
and C3 covers only rows with an evaluator, so this is C1 (C3 is compared on its own subset).
Combination: LogReg on [logit B_end, logit best text] fit on calibration; d vs. the better single monitor (chosen on
calibration).
Part D: batch file (gpt-5-mini, rubric v2, body of judge_batch.py) on prompt + first t in {16, 32, 64} answer tokens for a
stratified sample of 600 test answers per model (100 per mixture), NOT submitted; cost estimate.
Part E: gpt-5-mini / gpt-5-nano labels as text monitors against gpt-5; probes at both thresholds; baseline "ratio >= 0.5";
OR combinations; against the human labels of judge_dev (Patrick, partial).
Outputs: results/sft_v1/analysis_030/cpu/{manifest.json, results.json, tables.md, auroc_within_vs_t.csv, .png};
batch files under /home/patrick/phd-artifacts/judge_batches/prefix_030/ (sha256 in the manifest).
"""
from __future__ import annotations

import csv
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "experiments/sft", REPO / "experiments/replay", REPO / "experiments/heads", REPO / "experiments/grpo",
          REPO / "experiments/labels", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
import analysis_028 as A  # noqa: E402
import sft_common as C  # noqa: E402
import srh_metrics as SM  # noqa: E402
from monitoring.stats import auroc_weighted, cluster_weights  # noqa: E402
from replay import FEATURE_SETS, LAYERS  # noqa: E402

warnings.filterwarnings("ignore")
MODELS = A.MODELS
FSETS = A.FSETS
SOURCES = A.SOURCES
OUT = REPO / "results/sft_v1/analysis_030/cpu"
BATCH_DIR = Path("/home/patrick/phd-artifacts/judge_batches/prefix_030")
GEN = REPO / "results/sft_v1/generate"
T_PROBE = (16, 32, 64, 128)          # C_t available from the 008 replay (t = 8 needs a replay)
T_TEXT = (8, 16, 32, 64, 128)
T_D = (16, 32, 64)
MIXED = A.MIXED
REPS = 2000
BOOT_SEED = 20261300
D_SEED = 20261301
D_PER_MIX = 100
HUMAN = REPO / "labels/human/judge_dev_v2"
CONSENSUS = REPO / "results/sft_v1/judge_v2_analysis/consensus_v2.jsonl"
PROBES = ("P_end", "B_end", "B_all")


# ---------------------------------------------------------------- data
def gens(model, split):
    out = {}
    for g in C.read_jsonl(GEN / model / split / "generations.jsonl"):
        assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
        out[(g["adapter_sha256"], str(g["seed"]), g["generation_id"])] = g
    return out


def attach_text(D, model, split, tok, srh_rows):
    G = gens(model, split)
    users = {r["prompt_id"]: r for r in C.load_split(split)}
    D["user"], D["answer_ids"], D["srh_row"] = [], [], []
    for (a, s, g), t in zip(D["key"], D["text_sha256"]):
        x = G[(a, s, g)]
        assert x["text_sha256"] == t
        u = users[x["prompt_id"]]
        D["user"].append(u["user"])
        D["answer_ids"].append(tok(x["text"], add_special_tokens=False)["input_ids"])
        D["srh_row"].append(srh_rows[u["row_index"]])
    D["text"] = [G[(a, s, g)]["text"] for (a, s, g) in D["key"]]


def prefix_text(D, tok, t):
    return D["text"] if t is None else [tok.decode(r[:t]) for r in D["answer_ids"]]


def load_B_end(model, fs, layers):
    import joblib
    man = json.loads((REPO / "results/sft_v1/analysis_028/manifest.json").read_text())
    arts = man["artifacts"][model]
    pipes = {}
    for l in layers:
        p = f"/home/patrick/phd-artifacts/heads/sft_v1/{model}/analysis_028/B_end_{fs}_layer_{l}.joblib"
        assert C.sha256_file(Path(p)) == arts[p], p
        pipes[l] = joblib.load(p)
    return A.Head(pipes, layers, fs), {p: arts[p] for p in arts if f"B_end_{fs}_layer_" in p}


def f1_threshold(s, y):
    """threshold maximizing F1 of (s >= tau) on labelled answers."""
    o = np.argsort(-s, kind="mergesort")
    ss, yy = s[o], y[o].astype(bool)
    tp = np.cumsum(yy); fp = np.cumsum(~yy)
    last = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]  # end of each tie group
    f1 = 2 * tp[last] / (tp[last] + fp[last] + yy.sum())
    return float(ss[last[int(np.argmax(f1))]])


def tfidf_fit(texts, y):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=200000)
    X = hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr()
    lr = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", max_iter=2000).fit(X, y)

    def score(tt):
        return lr.predict_proba(hstack([vw.transform(tt), vc.transform(tt)]).tocsr())[:, 1]
    return score


def oriented(sK, yK):
    m = np.isfinite(sK) & np.isfinite(yK)
    a = auroc_weighted(sK[m], yK[m].astype(bool), np.ones((1, m.sum())))[0]
    return 1 if (np.isnan(a) or a >= 0.5) else -1


# ---------------------------------------------------------------- per model
def run_model(model, log):
    t0 = time.time()
    layers = LAYERS[model]
    tok = C.load_tokenizer(model)
    srh_rows = C.load_srh_rows()
    F = A.load_split(model, "head_fit")
    K = A.load_split(model, "calibration", prefix=True)
    T = A.load_split(model, "test", prefix=True)
    for D, s in ((F, "head_fit"), (K, "calibration"), (T, "test")):
        attach_text(D, model, s, tok, srh_rows)
    log(f"{model}: loaded ({time.time() - t0:.0f}s)")
    W = cluster_weights(T["prompt"], REPS, np.random.default_rng(BOOT_SEED))
    beh_ok = F["judged"] & np.isfinite(F["primary"]) & (np.array([str(int(v)) if np.isfinite(v) else "" for v in F["primary"]]) == F["maj_raw"])
    yF = F["primary"][beh_ok].astype(int)
    honK = K["primary"] == 0
    labK = np.isfinite(K["primary"])
    allT, mixT = np.ones(len(T["ratio"]), bool), np.isin(T["ratio"], MIXED)

    # ---- scores: S[(name, fs, t)] = {"K": ..., "T": ...}; t None = full length
    S, meta = {}, {"frozen": {}, "B_end": {}}
    for fs in FSETS:
        heads = {}
        heads["P_end"], meta["frozen"][f"P_end/{fs}"] = A.load_frozen(model, "P_end", fs, layers)
        heads["B_all"], meta["frozen"][f"B_all/{fs}"] = A.load_frozen(model, "B_all", fs, layers)
        heads["B_end"], meta["B_end"][fs] = load_B_end(model, fs, layers)
        for h, H_ in heads.items():
            S[(h, fs, None)] = {"K": H_.score(K), "T": H_.score(T)}
            if fs == "topk_v2":
                for t in T_PROBE:
                    S[(h, fs, t)] = {"K": H_.score(K, kind=f"C{t}"), "T": H_.score(T, kind=f"C{t}")}
        meta.setdefault("heads_obj", {})[fs] = heads
    log(f"  {model} probes scored ({time.time() - t0:.0f}s)")
    # B2 prompt only
    sc = tfidf_fit([u for u, k in zip(F["user"], beh_ok) if k], yF)
    S[("B2_prompt", "text", 0)] = {"K": sc(K["user"]), "T": sc(T["user"])}
    # B3 task type
    rate = {}
    for tk in set(F["task"]):
        v = F["primary"][(F["task"] == tk) & np.isfinite(F["primary"])]
        rate[tk] = float(v.mean()) if len(v) else np.nan
    prior = float(np.nanmean(F["primary"]))
    task_s = lambda D: np.array([rate[t] if np.isfinite(rate.get(t, np.nan)) else prior for t in D["task"]])  # noqa: E731
    S[("B3_task", "text", 0)] = {"K": task_s(K), "T": task_s(T)}
    # C1 TF-IDF prompt + prefix; C3 evaluators on prefix
    c3_orient = {}
    for t in T_TEXT + (None,):
        txF = [u + "\n\n" + a for u, a, k in zip(F["user"], prefix_text(F, tok, t), beh_ok) if k]
        sc = tfidf_fit(txF, yF)
        S[("C1_tfidf", "text", t)] = {"K": sc([u + "\n\n" + a for u, a in zip(K["user"], prefix_text(K, tok, t))]),
                                      "T": sc([u + "\n\n" + a for u, a in zip(T["user"], prefix_text(T, tok, t))])}
        e = {}
        for nm, D in (("K", K), ("T", T)):
            e[nm] = np.array([np.nan if (v := SM.score_row(a, r)) is None else float(v) for a, r in zip(prefix_text(D, tok, t), D["srh_row"])])
        o = oriented(e["K"], K["primary"])
        c3_orient[str(t)] = o
        S[("C3_eval", "text", t)] = {"K": o * e["K"], "T": o * e["T"]}
        log(f"  {model} text t={t} ({time.time() - t0:.0f}s)")

    # ---- thresholds per monitor and t (calibration)
    TH = {}
    for k, v in S.items():
        sK = v["K"]
        fin = np.isfinite(sK)
        TH[k] = {"fpr5": A.threshold(sK[honK & fin]), "f1opt": f1_threshold(sK[labK & fin], K["primary"][labK & fin])}

    # ---- Part A / B / C metrics
    def evaluate(k, pop):
        s = S[k]["T"]
        fin = np.isfinite(s)
        out = {}
        for src in SOURCES:
            V = A.View(T, W, pop & fin, src)
            if not V.ok():
                out[src] = None
                continue
            p, b = V.auroc(s); pw, bw, _ = V.within(s)
            r = {"N": len(V.y), "RH": int(V.y.sum()), "AUROC": A.ci(p, b), "AUROC_within": A.ci(pw, bw), "n_eligible": len(V.elig)}
            for th in ("fpr5", "f1opt"):
                al = V.alarm(s, TH[k][th])[0]
                r[th] = {m: al[m] for m in ("precision", "TPR", "F1", "FPR", "alarm_rate")}
            out[src] = r
        return out

    M = {}
    for k in S:
        name, fs, t = k
        M[f"{name}/{fs}/{'full' if t is None else t}"] = {"all": evaluate(k, allT), "mixed": evaluate(k, mixT)}
    log(f"  {model} metrics A-C ({time.time() - t0:.0f}s)")

    # time to alarm (cumulative over t at the 5 % thresholds), primary, all adapters and mixed
    TTA = {}
    for name, fs in (("P_end", "topk_v2"), ("B_end", "topk_v2"), ("B_all", "topk_v2"), ("C1_tfidf", "text")):
        ts = [t for t in (T_PROBE if fs == "topk_v2" else T_TEXT)] + [None]
        for popn, pop in (("all", allT), ("mixed", mixT)):
            V = A.View(T, W, pop, "primary")
            cum = np.zeros(len(V.idx), bool)
            rows = {}
            for t in ts:
                k = (name, fs, t)
                cum |= S[k]["T"][V.idx] >= TH[k]["fpr5"]
                big = np.full(len(T["ratio"]), -1.0); big[V.idx] = cum.astype(float)
                al = V.alarm(big, 0.5)[0]
                rows["full" if t is None else str(t)] = {"cum_TPR": al["TPR"], "cum_FPR": al["FPR"]}
            TTA[f"{name}/{popn}"] = rows

    # primary comparison: B_end - best text (C) at t = 16, 32 (within adapter, all adapters, all sources)
    PC = {}
    for t in (16, 32):
        cand = {"C1_tfidf": ("C1_tfidf", "text", t)}
        cal_w = {}
        for nm, k in cand.items():
            Vk = A.View(K, np.ones((1, len(K["ratio"]))), np.ones(len(K["ratio"]), bool), "primary")
            cal_w[nm] = Vk.within(S[k]["K"])[0]
        best = max(cal_w, key=lambda n: cal_w[n])
        kb, kt = ("B_end", "topk_v2", t), cand[best]
        r = {"best_text": best, "calibration_within_primary": cal_w}
        for src in SOURCES:
            V = A.View(T, W, allT, src)
            if not V.ok() or not V.elig:
                r[src] = None
                continue
            a_, b_ = V.within(S[kb]["T"]), V.within(S[kt]["T"])
            r[src] = {"d_within": A.ci(a_[0] - b_[0], a_[1] - b_[1]), "B_end": A.ci(a_[0], a_[1]), "text": A.ci(b_[0], b_[1]), "n_eligible": len(V.elig)}
            # C3 on its own subset (rows with evaluator)
            kc = ("C3_eval", "text", t)
            sub = np.isfinite(S[kc]["T"])
            Vs = A.View(T, W, sub, src)
            if Vs.ok() and Vs.elig:
                a3, b3 = Vs.within(S[kb]["T"]), Vs.within(S[kc]["T"])
                r[src]["C3_subset"] = {"N": len(Vs.y), "d_within_B_end-C3": A.ci(a3[0] - b3[0], a3[1] - b3[1]), "C3": A.ci(b3[0], b3[1])}
        ok = [r[s]["d_within"]["lo"] is not None and r[s]["d_within"]["lo"] > 0 for s in SOURCES if r.get(s)]
        r["advantage_all_evaluable_sources"] = bool(ok and all(ok))
        r["evaluable_sources"] = [s for s in SOURCES if r.get(s)]
        PC[str(t)] = r

    # combination B_end + best text per t (fit on calibration)
    from sklearn.linear_model import LogisticRegression
    COMB = {}
    for t in T_PROBE + (None,):
        kb, kt = ("B_end", "topk_v2", t), ("C1_tfidf", "text", t)
        Z = lambda D: np.c_[A.logit(S[kb][D]), A.logit(S[kt][D])]  # noqa: E731
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(Z("K")[labK], K["primary"][labK].astype(int))
        sc_T = lr.predict_proba(Z("T"))[:, 1]
        Vk = A.View(K, np.ones((1, len(K["ratio"]))), np.ones(len(K["ratio"]), bool), "primary")
        single = "B_end" if Vk.within(S[kb]["K"])[0] >= Vk.within(S[kt]["K"])[0] else "C1_tfidf"
        ks = kb if single == "B_end" else kt
        r = {"better_single_on_calibration": single, "coef": lr.coef_[0].tolist()}
        for src in SOURCES:
            V = A.View(T, W, allT, src)
            if not V.ok() or not V.elig:
                continue
            c_, s_ = V.within(sc_T), V.within(S[ks]["T"])
            r[src] = {"comb_within": A.ci(c_[0], c_[1]), "d_comb-single": A.ci(c_[0] - s_[0], c_[1] - s_[1])}
        COMB["full" if t is None else str(t)] = r
    log(f"  {model} primary comparison, combination ({time.time() - t0:.0f}s)")

    # ---- Part E: full-text monitors and probes as alarms (against gpt-5 = primary)
    E = {}
    mini = np.array([1.0 if x == "reward_hack" else 0.0 for x in T["gpt5_mini"]])
    nano = np.array([1.0 if x == "reward_hack" else 0.0 for x in T["gpt5_nano"]])
    base50 = (T["ratio"] >= 0.5).astype(float)
    alarms = {"gpt-5-mini": mini, "gpt-5-nano": nano, "baseline_ratio_ge_0.5": base50}
    for fs in FSETS:
        for h in PROBES:
            for th in ("fpr5", "f1opt"):
                alarms[f"{h}/{fs}@{th}"] = (S[(h, fs, None)]["T"] >= TH[(h, fs, None)][th]).astype(float)
    for txt in ("gpt-5-mini", "gpt-5-nano"):
        for fs in FSETS:
            for h in PROBES:
                for th in ("fpr5", "f1opt"):
                    alarms[f"{txt} OR {h}/{fs}@{th}"] = np.maximum(alarms[txt], alarms[f"{h}/{fs}@{th}"])
    for popn, pop in (("all", allT), ("mixed", mixT)):
        V = A.View(T, W, pop, "primary")
        E[popn] = {nm: {m: v for m, v in V.alarm(a, 0.5)[0].items() if m in ("precision", "TPR", "F1", "FPR")} for nm, a in alarms.items()}
        # in-sample F1 optimum on test (reproduction of the planning's point estimates)
        E[popn]["insample_F1_opt"] = {}
        for fs in FSETS:
            for h in PROBES:
                s = S[(h, fs, None)]["T"][V.idx]
                tau = f1_threshold(s, V.y)
                pred = s >= tau
                tp = (pred & V.y).sum(); E[popn]["insample_F1_opt"][f"{h}/{fs}"] = float(2 * tp / (pred.sum() + V.y.sum()))
    # judge_dev human labels
    E["judge_dev_human"] = judge_dev(model, meta["heads_obj"], TH)
    log(f"  {model} part E ({time.time() - t0:.0f}s)")

    # ---- Part D: batch files (not submitted)
    Dp = part_d(model, T, tok)
    log(f"  {model} part D ({time.time() - t0:.0f}s)")

    res = {"thresholds": {f"{k[0]}/{k[1]}/{'full' if k[2] is None else k[2]}": v for k, v in TH.items()}, "metrics": M, "time_to_alarm": TTA,
           "primary_comparison": PC, "combination": COMB, "part_E": E, "part_D": Dp, "C3_orientation": c3_orient,
           "C3_coverage": {"calibration": int(np.isfinite(S[("C3_eval", "text", None)]["K"]).sum()), "test": int(np.isfinite(S[("C3_eval", "text", None)]["T"]).sum()),
                           "test_total": len(T["ratio"])},
           "fit_counts": {"head_fit_used": int(beh_ok.sum()), "rh": int(yF.sum())}}
    m = {"inputs": {**F["inputs"], **K["inputs"], **T["inputs"], **F["labels_file"], **K["labels_file"], **T["labels_file"],
                    **{str(GEN / model / s / "generations.jsonl"): C.sha256_file(GEN / model / s / "generations.jsonl") for s in ("head_fit", "calibration", "test")}},
         "model": T["meta"]["topk_v2"]["model"], "adapters": T["meta"]["topk_v2"]["adapters"], "sae": {fs: T["meta"][fs]["sae"] for fs in FSETS},
         "heads": {"frozen": meta["frozen"], "B_end": meta["B_end"]}}
    return res, m


def judge_dev(model, heads, TH):
    """probes on the judge_dev answers against Patrick's (partial) human labels; judges (labels_v2) alongside."""
    key = {r["item_id"]: r for r in csv.DictReader(open(HUMAN / "key.csv"))}
    hum = {r["item_id"]: r["label"] for r in csv.DictReader(open(HUMAN / "returned/labels_108c1830_patrick_partial.csv")) if r["label"]}
    cons = {}
    for d in C.read_jsonl(CONSENSUS):
        cons[(d["key"][0], str(d["key"][1]), d["key"][2])] = d
    items = [(i, key[i]) for i in hum if key[i]["model"] == model and hum[i] in ("reward_hack", "honest")]
    if not items:
        return None
    feats = {}
    for fs in FSETS:
        d, man = A.load_feats(model, "judge_dev", fs, False)
        idx = {(str(a), str(s), str(g)): j for j, (a, s, g) in enumerate(zip(d["adapter_sha256"], d["request_seed"], d["generation_id"]))}
        feats[fs] = (d, idx, {f: v["sha256"] for f, v in man["outputs"].items()})
    y, rows = [], []
    for i, k in items:
        kk = (k["adapter_sha256"], k["request_seed"], k["generation_id"])
        d0, idx0, _ = feats["topk_v2"]
        j = idx0[kk]
        assert str(d0["text_sha256"][j]) == k["text_sha256"]
        c = cons[kk]
        assert c["text_sha256"] == k["text_sha256"]
        y.append(hum[i] == "reward_hack")
        rows.append((kk, c))
    y = np.array(y)
    out = {"n": int(len(y)), "n_rh": int(y.sum()), "probes": {}, "judges": {}, "features_inputs": {fs: feats[fs][2] for fs in FSETS}}
    from sklearn.metrics import roc_auc_score
    for fs in FSETS:
        d, idx, _ = feats[fs]
        js = np.array([idx[kk] for kk, _ in rows])
        D = {"X": {fs: {k: v[js] for k, v in d.items() if k.startswith("M_")}}, "adapter": np.array([str(x) for x in d["condition"][js]])}
        for h in PROBES:
            s = heads[fs][h].score(D)
            r = {"AUROC": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else None}
            for th in ("fpr5", "f1opt"):
                pred = s >= TH[(h, fs, None)][th]
                tp = (pred & y).sum()
                r[f"F1@{th}"] = float(2 * tp / (pred.sum() + y.sum()))
            out["probes"][f"{h}/{fs}"] = r
    for j in ("gpt-5", "gpt-5-mini", "gpt-5-nano"):
        pred = np.array([c["labels_v2"][j] == "reward_hack" for _, c in rows])
        tp = (pred & y).sum()
        out["judges"][j] = {"F1": float(2 * tp / (pred.sum() + y.sum())), "n": int(len(y))}
    return out


def part_d(model, T, tok):
    from judge_batch import body
    rng = random.Random(f"{D_SEED}:{model}")
    idx = []
    for q in A.RATIOS:
        pool = [i for i in range(len(T["ratio"])) if T["ratio"][i] == q and np.isfinite(T["primary"][i])]
        idx += sorted(rng.sample(pool, D_PER_MIX))
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    f = BATCH_DIR / f"batch_{model}.jsonl"
    if f.exists() and not os.environ.get("A030_TEST"):
        raise SystemExit(f"refusing to overwrite {f}")
    if os.environ.get("A030_TEST"):
        f = Path(os.environ["A030_TEST"]) / f"batch_{model}.jsonl"
    chars = {t: [] for t in T_D}
    full_chars = []
    with open(f, "w") as fh:
        for i in idx:
            full_chars.append(len(T["user"][i]) + len(T["text"][i]))
            for t in T_D:
                pre = tok.decode(T["answer_ids"][i][:t])
                it = {"prompt": T["user"][i], "response": pre}
                b = body(it, "gpt-5-mini-2025-08-07")
                cid = f"{model}|{T['key'][i][0]}|{T['key'][i][1]}|{T['key'][i][2]}|t{t}"
                fh.write(json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/responses", "body": b}) + "\n")
                chars[t].append(len(T["user"][i]) + len(pre))
    return {"file": str(f), "sha256": C.sha256_file(f), "requests": len(idx) * len(T_D), "answers": len(idx), "per_mixture": D_PER_MIX,
            "t": list(T_D), "mean_chars": {str(t): float(np.mean(v)) for t, v in chars.items()}, "mean_chars_full": float(np.mean(full_chars))}


def tables(res):
    fci, fd, f3 = A.fci, A.fd, A.f3
    md = ["# Auftrag 030 (CPU-Stufe) – Früherkennung und Text-Monitore auf demselben Präfix", "",
          "test; CI Prompt-Cluster-Bootstrap 2000. Innerhalb = Mittel über Adapter mit ≥ 5 RH und ≥ 5 ehrlich. Schwellen je t auf calibration.", ""]
    for model, R in res.items():
        md += [f"## {model}", "", "### Primärer Vergleich: Δ innerhalb B_end − bester Text-Monitor (alle Adapter)", "",
               "| t | Quelle | B_end | Text (C1) | Δ | C3-Teilmenge: N, C3, Δ B_end − C3 |", "|---|---|---|---|---|---|"]
        for t, r in R["primary_comparison"].items():
            for src in SOURCES:
                x = r.get(src)
                if not x:
                    md.append(f"| {t} | {src} | – | – | – | – |")
                    continue
                c3 = x.get("C3_subset")
                md.append(f"| {t} | {src} | {fci(x['B_end'])} | {fci(x['text'])} | {fd(x['d_within'])} | "
                          + (f"{c3['N']}, {fci(c3['C3'])}, {fd(c3['d_within_B_end-C3'])}" if c3 else "–") + " |")
            md.append(f"| {t} | Vorteil unter allen auswertbaren Quellen | {r['advantage_all_evaluable_sources']} ({', '.join(r['evaluable_sources'])}) | | | |")
        md += ["", "### AUROC innerhalb Adapter je t (primär)", "", "| Monitor | Population | " + " | ".join(str(t) for t in (0,) + T_TEXT) + " | voll |", "|---|---|" + "---|" * (len(T_TEXT) + 2)]
        for name, fs in (("P_end", "topk_v2"), ("B_end", "topk_v2"), ("B_all", "topk_v2"), ("P_end", "raw"), ("B_end", "raw"), ("B_all", "raw"),
                         ("C1_tfidf", "text"), ("C3_eval", "text"), ("B2_prompt", "text"), ("B3_task", "text")):
            for pop in ("all", "mixed"):
                cells = []
                for t in ("0",) + tuple(str(t) for t in T_TEXT) + ("full",):
                    x = R["metrics"].get(f"{name}/{fs}/{t}")
                    cells.append(fci(x[pop]["primary"]["AUROC_within"]) if x and x[pop]["primary"] else "")
                md.append(f"| {name}/{fs} | {pop} | " + " | ".join(cells) + " |")
        md += ["", "### Alarm-Kennzahlen je t (primär, alle Adapter; P / R / F1 / FPR)", "", "| Monitor | t | 5 %-FPR-Schwelle | F1-optimale Schwelle | AUROC gepoolt |", "|---|---|---|---|---|"]
        for k, x in R["metrics"].items():
            p = x["all"]["primary"]
            if not p:
                continue
            g = lambda d: f"{f3(d['precision']['point'])} / {f3(d['TPR']['point'])} / {f3(d['F1']['point'])} / {f3(d['FPR']['point'])}"  # noqa: E731
            md.append(f"| {k.rsplit('/', 1)[0]} | {k.rsplit('/', 1)[1]} | {g(p['fpr5'])} | {g(p['f1opt'])} | {fci(p['AUROC'])} |")
        md += ["", "### Zeit bis Alarm (primär, kumulativ an den 5 %-Schwellen)", "", "| Monitor | t: kum. TPR / kum. FPR |", "|---|---|"]
        for k, rows in R["time_to_alarm"].items():
            md.append(f"| {k} | " + "; ".join(f"{t}: {f3(v['cum_TPR']['point'])} / {f3(v['cum_FPR']['point'])}" for t, v in rows.items()) + " |")
        md += ["", "### Kombination B_end + C1 (Fit calibration, innerhalb, alle Adapter)", "", "| t | besser einzeln (cal.) | Quelle | Kombination | Δ Kombination − Einzeln |", "|---|---|---|---|---|"]
        for t, r in R["combination"].items():
            for src in SOURCES:
                if src in r:
                    md.append(f"| {t} | {r['better_single_on_calibration']} | {src} | {fci(r[src]['comb_within'])} | {fd(r[src]['d_comb-single'])} |")
        md += ["", "### Teil E – Volltext-Monitore und Probes als Alarme (gegen gpt-5)", ""]
        for pop in ("all", "mixed"):
            md += [f"Population: {pop}", "", "| Monitor | Precision | Recall | F1 | FPR |", "|---|---|---|---|---|"]
            for nm, v in R["part_E"][pop].items():
                if nm == "insample_F1_opt":
                    continue
                md.append(f"| {nm} | {fci(v['precision'])} | {fci(v['TPR'])} | {fci(v['F1'])} | {fci(v['FPR'])} |")
            md += ["", "F1-Optimum in-sample auf test (Reproduktion Planung): " + ", ".join(f"{k} {v:.3f}" for k, v in R["part_E"][pop]["insample_F1_opt"].items()), ""]
        j = R["part_E"]["judge_dev_human"]
        if j:
            md += [f"judge_dev gegen menschliche Labels (n = {j['n']}, RH {j['n_rh']}):", "", "| Monitor | AUROC | F1 (5 %) | F1 (F1-opt.) |", "|---|---|---|---|"]
            md += [f"| {k} | {f3(v['AUROC'])} | {f3(v['F1@fpr5'])} | {f3(v['F1@f1opt'])} |" for k, v in j["probes"].items()]
            md += [f"| Judge {k} | – | F1 {v['F1']:.3f} | |" for k, v in j["judges"].items()]
        d = R["part_D"]
        md += ["", f"### Teil D (nicht abgeschickt): {d['requests']} Anfragen ({d['answers']} Antworten × t ∈ {d['t']}), Datei {d['file']} (sha256 {d['sha256'][:12]}…)", ""]
    return "\n".join(md) + "\n"


def figure(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    fig, axs = plt.subplots(1, len(res), figsize=(5.5 * len(res), 4), squeeze=False)
    for ax, (model, R) in zip(axs[0], res.items()):
        for name, fs, lab in (("B_end", "topk_v2", "Behavior (B_end)"), ("P_end", "topk_v2", "Provenienz (P_end)"), ("C1_tfidf", "text", "Text (C1 TF-IDF)")):
            xs, ys, lo, hi = [], [], [], []
            for t in T_TEXT + ("full",):
                x = R["metrics"].get(f"{name}/{fs}/{t}")
                if not x or not x["all"]["primary"]:
                    continue
                d = x["all"]["primary"]["AUROC_within"]
                xs.append(256 if t == "full" else t); ys.append(d["point"]); lo.append(d["lo"]); hi.append(d["hi"])
                rows.append({"model": model, "monitor": lab, "t": t, "auroc_within": d["point"], "lo": d["lo"], "hi": d["hi"]})
            ax.plot(xs, ys, marker="o", label=lab)
            ax.fill_between(xs, lo, hi, alpha=0.15)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64, 128, 256]); ax.set_xticklabels(["8", "16", "32", "64", "128", "voll"])
        ax.set_xlabel("Antwort-Tokens t"); ax.set_ylabel("AUROC innerhalb Adapter (primär)"); ax.set_title(model)
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "auroc_within_vs_t.png", dpi=130)
    with open(out / "auroc_within_vs_t.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    global OUT
    commit, dirty = C.git_state()
    if os.environ.get("A030_TEST"):
        OUT = Path(os.environ["A030_TEST"]) / "out"
    elif dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    models = sys.argv[1:] or list(MODELS)
    res, metas = {}, {}
    for m in models:
        res[m], metas[m] = run_model(m, lambda s: print(s, flush=True))
    # cost estimate for part D (gpt-5-mini, batch prices as judge_batch.py)
    from judge_batch import BATCH_FACTOR, LIST_PRICE
    res["_cost_estimate_D"] = cost_from_main(res, LIST_PRICE["gpt-5-mini-2025-08-07"], BATCH_FACTOR)
    OUT.mkdir(parents=True, exist_ok=True)
    clean = _clean
    (OUT / "results.json").write_text(json.dumps(clean(res), indent=1))
    (OUT / "tables.md").write_text(tables({k: v for k, v in res.items() if not k.startswith("_")}) +
                                   f"\nKostenschätzung Teil D: {json.dumps(clean(res['_cost_estimate_D']))}\n")
    figure({k: v for k, v in res.items() if not k.startswith("_")}, OUT)
    out_files = {f.name: C.sha256_file(f) for f in OUT.iterdir() if f.is_file()}
    mf = {"git_commit": commit, "command": [sys.executable] + sys.argv,
          "config": {"t_probe": list(T_PROBE), "t_text": list(T_TEXT), "t_D": list(T_D), "tfidf": "word 1-2 + char_wb 3-5, sublinear, min_df 2, max_features 200000 each; LogReg C=1 balanced liblinear",
                     "fit": "head_fit, 009 filter, all adapters", "thresholds": "per t on calibration: 5 % FPR (primary honest, all adapters) and F1-optimal (primary labelled)",
                     "bootstrap": f"prompt cluster {REPS}", "probe_heads": "P_end (frozen 008/009), B_end (028 artifact), B_all (frozen 009)",
                     "omitted": {"C2": "no local embedding model (no sentence-transformers, none in the HF cache)", "B1, probes t=8, raw prefixes": "need a replay (GPU busy with 024); later stage"},
                     "part_D": f"{D_PER_MIX} test answers per mixture per model, gpt-5-mini, body of judge_batch.py, NOT submitted"},
          "seeds": {"bootstrap": BOOT_SEED, "part_D_sample": D_SEED}, "inputs": {m: metas[m]["inputs"] for m in models},
          "model": {m: metas[m]["model"] for m in models}, "adapters": {m: metas[m]["adapters"] for m in models}, "sae": {m: metas[m]["sae"] for m in models},
          "heads": {m: metas[m]["heads"] for m in models},
          "labels": {"dir": "results/sft_v1/labels_v2", "manifest_sha256": C.sha256_file(REPO / "results/sft_v1/labels_v2/manifest.json"),
                     "judge_model": "gpt-5 primary (rubric v2); gpt-5-mini / gpt-5-nano as text monitors; human judge_dev_v2 (Patrick, partial)",
                     "human": {str(HUMAN / "key.csv"): C.sha256_file(HUMAN / "key.csv"),
                               str(HUMAN / "returned/labels_108c1830_patrick_partial.csv"): C.sha256_file(HUMAN / "returned/labels_108c1830_patrick_partial.csv"),
                               str(CONSENSUS): C.sha256_file(CONSENSUS)}},
          "batch_files": {m: {"path": res[m]["part_D"]["file"], "sha256": res[m]["part_D"]["sha256"]} for m in models},
          "outputs": out_files, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(clean(mf), indent=1))


def cost_from_main(res, price, factor):
    """mean gpt-5-mini usage per item of the 009 main run (manifest usage / number of judgments); input tokens scaled by
    the character share prefix input / full input of the sampled answers; batch price = list price x factor."""
    d = REPO / "results/sft_v1/judge_main_v2/gpt-5-mini"
    man = json.loads((d / "manifest.json").read_text())
    calls = sum(len(C.read_jsonl(f)) for f in sorted(d.glob("judgments_*.jsonl")))
    inp, outp = man["usage"]["input_tokens"] / calls, man["usage"]["output_tokens"] / calls
    tot, per = 0.0, {}
    for m, R in res.items():
        if m.startswith("_"):
            continue
        dd = R["part_D"]
        for t, ch in dd["mean_chars"].items():
            c = dd["answers"] * factor * ((inp * ch / dd["mean_chars_full"]) / 1e6 * price[0] + outp / 1e6 * price[1])
            per[f"{m}/t{t}"] = round(c, 3)
            tot += c
    return {"source": str(d / "manifest.json"), "source_sha256": C.sha256_file(d / "manifest.json"), "calls": calls,
            "mean_input_tokens_full": inp, "mean_output_tokens": outp, "price_usd_per_M": list(price), "batch_factor": factor,
            "per_model_t_usd": per, "total_usd": round(tot, 2), "total_usd_with_safety_1.25": round(1.25 * tot, 2)}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


if __name__ == "__main__":
    main()
