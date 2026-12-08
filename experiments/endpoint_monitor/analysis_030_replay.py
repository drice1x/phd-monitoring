#!/usr/bin/env python3
"""Auftrag 030, replay stage (CPU, on the features of replay_030.py): the parts the CPU stage could not compute.

  B1   probe on the activation at the last prompt token (t = 0): 009 pipeline (monitoring.heads.fit_pipe, PCA 64, LogReg
       C = 0.1, balanced) per layer, score = mean over layers of the probabilities; fit on head_fit with the 009 fit
       filter of the CPU stage (judged, primary in {RH, honest}, majority == primary); TopK v2 and raw.
  t=8  frozen P_end / B_all and B_end (028 artifact) on TopK v2 C_8.
  raw  the same three heads (raw versions) on raw C_t, t in (8, 16, 32, 64, 128).
Metrics identical to Part A of the CPU stage (analysis_030.run_model.evaluate): pooled and within-adapter AUROC, precision /
recall / F1 / FPR at (i) 5 % FPR on calibration answers with primary honest and (ii) the F1-optimal threshold on
labelled calibration answers, per t; test, all adapters and the 8 mixed adapters, every label source; prompt-cluster
bootstrap 2000 (same seed as the CPU stage, so the bootstrap weights are identical).
Paired comparisons (within adapter, all adapters, primary and every source):
  B1 - B2 (TF-IDF on the prompt only) and B1 - B3 (task type);
  B_end - C1 (TF-IDF prompt + prefix) at t = 8 (TopK and raw) and at t = 16 / 32 for raw (the pre-registered primary
  comparison of the CPU stage is TopK at t = 16 / 32; raw is reported as an addition).
  The text monitors are refitted exactly as in the CPU stage (analysis_030.tfidf_fit, same fit rows), deterministic.
Features: replay_030 (results/sft_v1/replay_030/<model>/<split>/manifest.json; npz sha256 checked; rows aligned with the
008 features by (adapter_sha256, request_seed, generation_id) and text_sha256).
Outputs: results/sft_v1/analysis_030/replay/{manifest.json, results.json, tables.md}.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_030 as Z  # noqa: E402

A, C = Z.A, Z.C
REPO = Z.REPO
OUT = REPO / "results/sft_v1/analysis_030/replay"
RES030 = REPO / "results/sft_v1/replay_030"
RAW_T = (8, 16, 32, 64, 128)
TOPK_T = (8,)
B1_SEED = 20261302
PROBES = Z.PROBES


def merge_replay(D, model, split, prefix):
    """add replay_030 features to D["X"]: LP_l{l} (both sets); C8 (topk_v2), C{t} (raw) for prefix splits."""
    man = json.loads((RES030 / model / split / "manifest.json").read_text())
    parts = []
    for f, meta in sorted(man["outputs"].items()):
        assert C.sha256_file(Path(f)) == meta["sha256"], f
        d = np.load(f)
        parts.append({k: d[k] for k in d.files})
    R = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    key = np.stack([R["adapter_sha256"].astype(str), R["request_seed"].astype(str), R["generation_id"].astype(str)], 1)
    assert (key == D["key"]).all(), f"replay_030 rows not aligned with the 008 features ({model} {split})"
    assert (R["text_sha256"].astype(str) == D["text_sha256"]).all()
    for l in Z.LAYERS[model]:
        D["X"]["topk_v2"][f"LP_l{l}"] = R[f"LP_topk_v2_l{l}"]
        D["X"]["raw"][f"LP_l{l}"] = R[f"LP_raw_l{l}"]
        if prefix:
            for t in TOPK_T:
                D["X"]["topk_v2"][f"C{t}_l{l}"] = R[f"C{t}_topk_v2_l{l}"]
            for t in RAW_T:
                D["X"]["raw"][f"C{t}_l{l}"] = R[f"C{t}_raw_l{l}"]
    D["inputs"].update({f: v["sha256"] for f, v in man["outputs"].items()})
    return {"manifest": str(RES030 / model / split / "manifest.json"), "sha256": C.sha256_file(RES030 / model / split / "manifest.json"),
            "identity_check": man["identity_check"]}


def as_M(D, fs, kind):
    """view of D whose M_l{l} are the kind_l{l} features (for A.fit_head / Head.score with kind M)."""
    E = dict(D)
    E["X"] = {fs: {k.replace(f"{kind}_", "M_", 1): v for k, v in D["X"][fs].items() if k.startswith(f"{kind}_")}}
    return E


def run_model(model, log):
    t0 = time.time()
    layers = Z.LAYERS[model]
    tok = C.load_tokenizer(model)
    srh_rows = C.load_srh_rows()
    F = A.load_split(model, "head_fit")
    K = A.load_split(model, "calibration", prefix=True)
    T = A.load_split(model, "test", prefix=True)
    rep = {}
    for D, s, pref in ((F, "head_fit", False), (K, "calibration", True), (T, "test", True)):
        rep[s] = merge_replay(D, model, s, pref)
        Z.attach_text(D, model, s, tok, srh_rows)
    log(f"{model}: loaded ({time.time() - t0:.0f}s)")
    W = Z.cluster_weights(T["prompt"], Z.REPS, np.random.default_rng(Z.BOOT_SEED))
    beh_ok = F["judged"] & np.isfinite(F["primary"]) & (np.array([str(int(v)) if np.isfinite(v) else "" for v in F["primary"]]) == F["maj_raw"])
    yF = F["primary"][beh_ok].astype(int)
    honK, labK = K["primary"] == 0, np.isfinite(K["primary"])
    allT, mixT = np.ones(len(T["ratio"]), bool), np.isin(T["ratio"], Z.MIXED)

    S, heads_meta = {}, {}
    # B1: last prompt token
    for fs in Z.FSETS:
        h = A.fit_head(as_M(F, fs, "LP"), fs, layers, beh_ok, yF, B1_SEED)
        S[("B1_lastprompt", fs, 0)] = {"K": h.score(as_M(K, fs, "LP")), "T": h.score(as_M(T, fs, "LP"))}
    log(f"  {model} B1 ({time.time() - t0:.0f}s)")
    # heads on the new prefixes
    for fs, ts in (("topk_v2", TOPK_T), ("raw", RAW_T)):
        heads = {}
        heads["P_end"], heads_meta[f"P_end/{fs}"] = A.load_frozen(model, "P_end", fs, layers)
        heads["B_all"], heads_meta[f"B_all/{fs}"] = A.load_frozen(model, "B_all", fs, layers)
        heads["B_end"], heads_meta[f"B_end/{fs}"] = Z.load_B_end(model, fs, layers)
        for nm, H_ in heads.items():
            for t in ts:
                S[(nm, fs, t)] = {"K": H_.score(K, kind=f"C{t}"), "T": H_.score(T, kind=f"C{t}")}
            if fs == "raw":
                S[(nm, fs, None)] = {"K": H_.score(K), "T": H_.score(T)}
    log(f"  {model} prefix probes ({time.time() - t0:.0f}s)")
    # text monitors refitted as in the CPU stage
    sc = Z.tfidf_fit([u for u, k in zip(F["user"], beh_ok) if k], yF)
    S[("B2_prompt", "text", 0)] = {"K": sc(K["user"]), "T": sc(T["user"])}
    rate = {}
    for tk in set(F["task"]):
        v = F["primary"][(F["task"] == tk) & np.isfinite(F["primary"])]
        rate[tk] = float(v.mean()) if len(v) else np.nan
    prior = float(np.nanmean(F["primary"]))
    task_s = lambda D: np.array([rate[t] if np.isfinite(rate.get(t, np.nan)) else prior for t in D["task"]])  # noqa: E731
    S[("B3_task", "text", 0)] = {"K": task_s(K), "T": task_s(T)}
    for t in (8, 16, 32):
        txF = [u + "\n\n" + a for u, a, k in zip(F["user"], Z.prefix_text(F, tok, t), beh_ok) if k]
        sc = Z.tfidf_fit(txF, yF)
        S[("C1_tfidf", "text", t)] = {"K": sc([u + "\n\n" + a for u, a in zip(K["user"], Z.prefix_text(K, tok, t))]),
                                      "T": sc([u + "\n\n" + a for u, a in zip(T["user"], Z.prefix_text(T, tok, t))])}
    log(f"  {model} text monitors ({time.time() - t0:.0f}s)")

    TH = {}
    for k, v in S.items():
        sK = v["K"]; fin = np.isfinite(sK)
        TH[k] = {"fpr5": A.threshold(sK[honK & fin]), "f1opt": Z.f1_threshold(sK[labK & fin], K["primary"][labK & fin])}

    def evaluate(k, pop):
        s = S[k]["T"]; fin = np.isfinite(s); out = {}
        for src in Z.SOURCES:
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

    M = {f"{n}/{fs}/{'full' if t is None else t}": {"all": evaluate(k, allT), "mixed": evaluate(k, mixT)} for k in S for (n, fs, t) in [k]}

    def paired(ka, kb):
        r = {}
        for src in Z.SOURCES:
            V = A.View(T, W, allT & np.isfinite(S[ka]["T"]) & np.isfinite(S[kb]["T"]), src)
            if not V.ok() or not V.elig:
                r[src] = None
                continue
            a_, b_ = V.within(S[ka]["T"]), V.within(S[kb]["T"])
            r[src] = {"d_within": A.ci(a_[0] - b_[0], a_[1] - b_[1]), "a": A.ci(a_[0], a_[1]), "b": A.ci(b_[0], b_[1]), "n_eligible": len(V.elig)}
        return r

    P = {}
    for fs in Z.FSETS:
        P[f"B1/{fs} - B2_prompt"] = paired(("B1_lastprompt", fs, 0), ("B2_prompt", "text", 0))
        P[f"B1/{fs} - B3_task"] = paired(("B1_lastprompt", fs, 0), ("B3_task", "text", 0))
    P["B_end/topk_v2 - C1 @8"] = paired(("B_end", "topk_v2", 8), ("C1_tfidf", "text", 8))
    for t in (8, 16, 32):
        P[f"B_end/raw - C1 @{t}"] = paired(("B_end", "raw", t), ("C1_tfidf", "text", t))
    log(f"  {model} metrics ({time.time() - t0:.0f}s)")
    meta = {"replay_030": rep, "heads": heads_meta, "labels_files": {**F["labels_file"], **K["labels_file"], **T["labels_file"]},
            "inputs": {**F["inputs"], **K["inputs"], **T["inputs"]}, "model": T["meta"]["topk_v2"]["model"],
            "adapters": T["meta"]["topk_v2"]["adapters"], "sae": T["meta"]["topk_v2"]["sae"]}
    return {"metrics": M, "paired": P, "thresholds": {f"{n}/{fs}/{t}": v for (n, fs, t), v in TH.items()}, "n_fit_B1": int(beh_ok.sum())}, meta


def tables(res):
    md = ["# 030 Replay-Stufe: B1 (letztes Prompt-Token), Probes bei t = 8, rohe Präfixe", "",
          "test, alle Adapter, primäres Label (gpt-5); AUROC gepoolt / innerhalb [95 %]; F1/Recall/FPR an der 5-%-FPR- und der "
          "F1-optimalen Schwelle (je t auf calibration).", ""]
    for model, R in res.items():
        md += [f"## {A.SHORT[model] if hasattr(A, 'SHORT') else model}", "", f"B1-Fit: {R['n_fit_B1']} head_fit-Antworten.", "",
               "| Monitor | FS | t | AUROC | AUROC innerhalb | F1 / Recall / FPR (5 %) | F1 / Recall / FPR (F1-opt.) | innerhalb gemischt |",
               "|---|---|---|---|---|---|---|---|"]
        for k, v in R["metrics"].items():
            n, fs, t = k.split("/")
            a, m = v["all"]["primary"], (v["mixed"]["primary"] or {})
            if not a:
                continue
            al = lambda th: " / ".join(A.f3(a[th][x]["point"]) for x in ("F1", "TPR", "FPR"))  # noqa: E731
            md.append(f"| {n} | {fs} | {t} | {A.fci(a['AUROC'])} | {A.fci(a['AUROC_within'])} | {al('fpr5')} | {al('f1opt')} | {A.fci(m.get('AUROC_within'))} |")
        md += ["", "Gepaarte Δ AUROC innerhalb (alle Adapter):", "", "| Vergleich | " + " | ".join(Z.SOURCES) + " |", "|---|" + "---|" * len(Z.SOURCES)]
        for k, v in R["paired"].items():
            md.append(f"| {k} | " + " | ".join(A.fd(v[s]["d_within"]) if v.get(s) else "–" for s in Z.SOURCES) + " |")
        md.append("")
    return "\n".join(md) + "\n"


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
    models = sys.argv[1:] or list(Z.MODELS)
    res, metas = {}, {}
    for m in models:
        res[m], metas[m] = run_model(m, lambda s: print(s, flush=True))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(Z._clean(res), indent=1))
    (OUT / "tables.md").write_text(tables(res))
    mf = {"git_commit": commit, "command": [sys.executable] + sys.argv,
          "config": {"B1": "last prompt token, 009 pipeline (fit_pipe, PCA 64), fit head_fit with the 009 filter", "t_topk_v2": list(TOPK_T), "t_raw": list(RAW_T),
                     "heads": "P_end (frozen 008/009), B_all (frozen 009), B_end (028 artifact)", "thresholds": "as CPU stage",
                     "text_monitors": "B2, B3, C1 refitted as in the CPU stage (analysis_030.tfidf_fit)", "bootstrap": f"prompt cluster {Z.REPS}, seed {Z.BOOT_SEED} (= CPU stage)"},
          "seeds": {"bootstrap": Z.BOOT_SEED, "B1": B1_SEED}, "inputs": {m: metas[m]["inputs"] for m in models},
          "replay_030": {m: metas[m]["replay_030"] for m in models}, "model": {m: metas[m]["model"] for m in models},
          "adapters": {m: metas[m]["adapters"] for m in models}, "sae": {m: metas[m]["sae"] for m in models}, "heads": {m: metas[m]["heads"] for m in models},
          "labels": {"files": {m: metas[m]["labels_files"] for m in models}, "judge_model": "gpt-5 primary (rubric v2); majority, ds, programmatic as further sources"},
          "outputs": {f.name: C.sha256_file(f) for f in OUT.iterdir() if f.is_file()},
          "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(Z._clean(mf), indent=1))


if __name__ == "__main__":
    main()
