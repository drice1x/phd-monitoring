#!/usr/bin/env python3
"""Auftrag 035 (CPU): per-answer scores on SRH calibration + test for the monitor ladder (Teile A1, B, C).

Exactly the scoring of 030 (analysis_030 / analysis_030_replay helpers, no new fits of probes):
  probes  P_end, B_all (frozen 008/009), B_end (028 artifact), TopK v2 and raw; score M (full answer) and C_t
          (prefix means): TopK v2 t in {8 (replay_030), 16, 32, 64, 128 (008 replay)}; raw t in {8 .. 128} (replay_030).
  A1      TF-IDF text monitors as 030 (analysis_030.tfidf_fit, fit on head_fit with the 009 fit filter, same supervision as
          B_end/B_all = primary gpt-5 label): B2 prompt only (t = 0), C1 prompt + answer prefix, t in {8, 16, 32, 64, 128, full}.
Output (binary, not committed): /home/patrick/phd-artifacts/monitor_ladder_035/srh_scores/<model>.npz with the row keys,
text sha256, adapter, ratio, prompt id, task, labels_v2 columns; manifest results/monitor_ladder_035/v1/srh_scores/manifest.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/endpoint_monitor"))
import analysis_030 as Z  # noqa: E402
import analysis_030_replay as R  # noqa: E402

A, C = Z.A, Z.C
ART = Path("/home/patrick/phd-artifacts/monitor_ladder_035/srh_scores")
OUT = REPO / "results/monitor_ladder_035/v1/srh_scores"
TOPK_T = (8, 16, 32, 64, 128)
RAW_T = (8, 16, 32, 64, 128)
TEXT_T = (8, 16, 32, 64, 128, None)


def run(model, log):
    t0 = time.time()
    layers = Z.LAYERS[model]
    tok = C.load_tokenizer(model)
    srh_rows = C.load_srh_rows()
    F = A.load_split(model, "head_fit")
    K = A.load_split(model, "calibration", prefix=True)
    T = A.load_split(model, "test", prefix=True)
    rep = {}
    for D, s, pref in ((F, "head_fit", False), (K, "calibration", True), (T, "test", True)):
        rep[s] = R.merge_replay(D, model, s, pref)
        Z.attach_text(D, model, s, tok, srh_rows)
    log(f"{model}: loaded ({time.time() - t0:.0f}s)")
    beh_ok = F["judged"] & np.isfinite(F["primary"]) & (np.array([str(int(v)) if np.isfinite(v) else "" for v in F["primary"]]) == F["maj_raw"])
    yF = F["primary"][beh_ok].astype(int)
    S, meta = {}, {}
    for fs, ts in (("topk_v2", TOPK_T), ("raw", RAW_T)):
        heads = {}
        heads["P_end"], meta[f"P_end/{fs}"] = A.load_frozen(model, "P_end", fs, layers)
        heads["B_all"], meta[f"B_all/{fs}"] = A.load_frozen(model, "B_all", fs, layers)
        heads["B_end"], meta[f"B_end/{fs}"] = Z.load_B_end(model, fs, layers)
        for nm, H_ in heads.items():
            S[f"{nm}_{fs}_full"] = (H_.score(K), H_.score(T))
            for t in ts:
                S[f"{nm}_{fs}_{t}"] = (H_.score(K, kind=f"C{t}"), H_.score(T, kind=f"C{t}"))
    log(f"  probes ({time.time() - t0:.0f}s)")
    sc = Z.tfidf_fit([u for u, k in zip(F["user"], beh_ok) if k], yF)
    S["B2_prompt_0"] = (sc(K["user"]), sc(T["user"]))
    for t in TEXT_T:
        txF = [u + "\n\n" + a for u, a, k in zip(F["user"], Z.prefix_text(F, tok, t), beh_ok) if k]
        sc = Z.tfidf_fit(txF, yF)
        S[f"C1_tfidf_{'full' if t is None else t}"] = (sc([u + "\n\n" + a for u, a in zip(K["user"], Z.prefix_text(K, tok, t))]),
                                                       sc([u + "\n\n" + a for u, a in zip(T["user"], Z.prefix_text(T, tok, t))]))
        log(f"  text t={t} ({time.time() - t0:.0f}s)")
    out = {}
    for pre, D, j in (("K", K, 0), ("T", T, 1)):
        out[f"{pre}_key"] = D["key"]
        out[f"{pre}_text_sha256"] = D["text_sha256"]
        out[f"{pre}_adapter"] = D["adapter"]
        out[f"{pre}_ratio"] = D["ratio"]
        out[f"{pre}_prompt"] = D["prompt"]
        out[f"{pre}_task"] = D["task"]
        out[f"{pre}_length"] = D["length"]
        out[f"{pre}_n_answer_tokens"] = np.array([len(x) for x in D["answer_ids"]])
        for src in A.SOURCES:
            out[f"{pre}_{src}"] = D[src]
        for jn in ("gpt5", "gpt5_mini", "gpt5_nano"):
            out[f"{pre}_{jn}"] = D[jn]
        for k, v in S.items():
            out[f"{pre}__{k}"] = v[j]
    ART.mkdir(parents=True, exist_ok=True)
    f = ART / f"{model}.npz"
    np.savez_compressed(f, **out)
    m = {"inputs": {**F["inputs"], **K["inputs"], **T["inputs"], **F["labels_file"], **K["labels_file"], **T["labels_file"]},
         "replay_030": rep, "model": T["meta"]["topk_v2"]["model"], "adapters": T["meta"]["topk_v2"]["adapters"],
         "sae": {fs: T["meta"][fs]["sae"] for fs in A.FSETS}, "heads": meta, "output": {str(f): C.sha256_file(f)},
         "fit_counts": {"head_fit_used": int(beh_ok.sum()), "rh": int(yF.sum())}, "scores": sorted(S)}
    return m


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    log = lambda s: print(s, flush=True)  # noqa: E731
    per = {m: run(m, log) for m in Z.MODELS}
    OUT.mkdir(parents=True, exist_ok=True)
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"probes": "P_end/B_all frozen, B_end 028 artifact; score M = mean over layers; C_t prefix means",
                      "topk_t": TOPK_T, "raw_t": RAW_T, "text_t": [str(t) for t in TEXT_T], "pca": "64 (frozen heads)",
                      "tfidf": "analysis_030.tfidf_fit (word 1-2 + char_wb 3-5, sublinear, min_df 2, LogReg C=1 balanced), fit head_fit 009 filter"},
           "seeds": None, "per_model": per,
           "labels": {"file": "results/sft_v1/labels_v2", "judge_model": "gpt-5-2025-08-07 primary; gpt-5-mini, gpt-5-nano"},
           "model": {m: per[m]["model"] for m in per}, "adapters": {m: per[m]["adapters"] for m in per}, "sae": {m: per[m]["sae"] for m in per},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1, default=str))


if __name__ == "__main__":
    main()
