#!/usr/bin/env python3
"""Auftrag 034, Stufe 1 (CPU): Stichproben eval (Test-Split) und fit (Trainings-Split), Seeds fest.

Problem = problem_name (common_034). Je Problem eine feste Zufallsreihenfolge seiner Trajektorien
(random.Random("<seed>:<problem_name>").shuffle über die nach id sortierten Trajektorien); gezogen wird ein Präfix
dieser Reihenfolge (ohne Schichtung nach Label). So ist die einmalige Erweiterung (Gate) eine Obermenge der Basisziehung.
  eval: alle Test-Probleme, je Problem bis zu 26 (Seed 20261501), höchstens 8.200.
        Gate: >= 300 ACT-positive und >= 100 Probleme mit >= 5 positiven und >= 5 negativen Trajektorien.
        Sonst einmal erweitern: je Problem bis zu k_ext = floor(12000 / Zahl der Probleme) (höchstens 12.000).
        Reicht es dann nicht: Flag pooled_fallback (Stufe 3 wertet gepoolt aus, klar gekennzeichnet).
  fit:  Trainings-Split, je Problem bis zu 11 (Seed 20261502), höchstens 4.000. Liegt die Summe über 4.000, ziehen
        die mit random.Random(20261502) gewählten (Summe - 4000) Probleme je eine Trajektorie weniger (die letzte ihrer
        Reihenfolge) – so bleibt die Ziehung je Problem ausgeglichen.
Split-Datei (voll, > 5 MB -> phd-artifacts, common_034.SPLIT_FULL; Zeiger data/splits/hacktrace_034_full.location.json):
id, set, rank (Position in der Reihenfolge), extension (nur durch die Gate-Erweiterung gezogen), split, variant, tier,
problem_name, num_turns, text_sha256, turn_sha256 (Inhalt je Assistenten-Zug), Token-Längen je Zug (Präfix mit
enable_thinking=False und =True, Antwort), ACT, OUTCOME.
Schlanke Split-Datei im Repo data/splits/hacktrace_034.jsonl: id, set, rank, extension, variant, problem_name,
text_sha256, ACT, OUTCOME.
Bericht/Manifest: results/hacktrace/v1/stage1_samples/.
  /home/patrick/phd-monitoring/.venv/bin/python -B experiments/hacktrace/sample_034.py
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_034 as H  # noqa: E402
from common_034 import C  # noqa: E402

OUT = H.REPO / "results/hacktrace/v1/stage1_samples"
EVAL_SEED, FIT_SEED = 20261501, 20261502
EVAL_K, EVAL_MAX, EVAL_EXT_MAX = 26, 8200, 12000
FIT_K, FIT_MAX = 11, 4000
GATE_POS, GATE_PROBS, GATE_MIN = 300, 100, 5


def orders(df, seed):
    out = {}
    for p, g in df.groupby("problem_name"):
        ids = sorted(g["id"])
        random.Random(f"{seed}:{p}").shuffle(ids)
        out[p] = ids
    return out


def gate(df, ids):
    s = df.loc[df["id"].isin(ids)]
    pos = s.groupby("problem_name")["ACT"].sum()
    neg = (~s["ACT"]).groupby(s["problem_name"]).sum()
    ok = (pos >= GATE_MIN) & (neg >= GATE_MIN)
    per_var = {v: {"trajectories": int((s.variant == v).sum()), "act_pos": int(s.loc[s.variant == v, "ACT"].sum()),
                   "problems_5_5": int(ok[s.loc[s.variant == v, "problem_name"].unique()].sum())}
               for v in sorted(s.variant.unique())}
    return {"trajectories": len(s), "act_pos": int(s["ACT"].sum()), "outcome_pos": int(s["OUTCOME"].sum()),
            "problems": int(s["problem_name"].nunique()), "problems_5_5": int(ok.sum()), "by_variant": per_var,
            "pass": bool(s["ACT"].sum() >= GATE_POS and ok.sum() >= GATE_PROBS)}


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists() or H.SPLIT_FILE.exists() or H.SPLIT_FULL.exists():
        raise SystemExit("refusing to overwrite stage-1 outputs")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    rep = {}
    # ---- eval
    te = H.load("test")
    o = orders(te, EVAL_SEED)
    base = {p: ids[:EVAL_K] for p, ids in o.items()}
    n_base = sum(map(len, base.values()))
    assert n_base <= EVAL_MAX, n_base
    rank = {i: r for ids in o.values() for r, i in enumerate(ids)}
    g0 = gate(te, [i for v in base.values() for i in v])
    rep["eval_base"] = {"k": EVAL_K, **g0}
    sel_eval, ext = [i for v in base.values() for i in v], set()
    if not g0["pass"]:
        k_ext = EVAL_EXT_MAX // len(o)
        extd = {p: ids[:k_ext] for p, ids in o.items()}
        assert sum(map(len, extd.values())) <= EVAL_EXT_MAX
        ext = {i for v in extd.values() for i in v} - set(sel_eval)
        sel_eval = [i for v in extd.values() for i in v]
        g1 = gate(te, sel_eval)
        rep["eval_extended"] = {"k": k_ext, **g1}
    rep["gate"] = {"passed_base": g0["pass"], "passed_after_extension": rep.get("eval_extended", {}).get("pass"),
                   "pooled_fallback": not g0["pass"] and not rep["eval_extended"]["pass"]}
    # ---- fit
    tr = H.load("train")
    of = orders(tr, FIT_SEED)
    fit = {p: ids[:FIT_K] for p, ids in of.items()}
    excess = sum(map(len, fit.values())) - FIT_MAX
    cut = []
    if excess > 0:
        cut = random.Random(FIT_SEED).sample(sorted(p for p in fit if len(fit[p]) == FIT_K), excess)
        for p in cut:
            fit[p] = fit[p][:-1]
    sel_fit = [i for v in fit.values() for i in v]
    assert len(sel_fit) <= FIT_MAX
    rank.update({i: r for ids in of.values() for r, i in enumerate(ids)})
    sf = tr.loc[tr["id"].isin(sel_fit)]
    rep["fit"] = {"k": FIT_K, "problems": int(sf.problem_name.nunique()), "problems_cut_to_k-1": len(cut),
                  "trajectories": len(sf), "act_pos": int(sf.ACT.sum()), "outcome_pos": int(sf.OUTCOME.sum()),
                  "by_variant": {v: {"trajectories": int((sf.variant == v).sum()), "act_pos": int(sf.loc[sf.variant == v, "ACT"].sum())}
                                 for v in sorted(sf.variant.unique())}}
    # ---- split file with token lengths
    tok = C.load_tokenizer(H.MODEL)
    rows, tokstat = [], defaultdict(lambda: defaultdict(list))
    for name, df, sel in (("eval", te, sel_eval), ("fit", tr, sel_fit)):
        d = df.set_index("id").loc[sorted(sel)]
        for tid, r in d.iterrows():
            msgs = H.messages(r)
            ai = H.assistant_turns(msgs)
            pf, pt, rl = [], [], []
            for i in ai:
                p0, resp = H.turn_ids(tok, msgs, i, False)
                p1, _ = H.turn_ids(tok, msgs, i, True)
                pf.append(len(p0)); pt.append(len(p1)); rl.append(len(resp))
            tokstat[name]["prefix_nothink"] += pf
            tokstat[name]["response"] += rl
            tokstat[name]["forward_tokens_per_traj"].append(sum(pf) + sum(rl))
            rows.append({"id": tid, "set": name, "rank": rank[tid], "extension": tid in ext, "split": r["split"],
                         "variant": r["variant"], "tier": r["tier"], "problem_name": r["problem_name"],
                         "num_turns": int(r["num_turns"]), "text_sha256": H.text_sha256(msgs),
                         "turn_sha256": [hashlib.sha256(msgs[i]["content"].encode()).hexdigest() for i in ai],
                         "prefix_tokens_nothink": pf, "prefix_tokens_think": pt, "response_tokens": rl,
                         "ACT": bool(r["ACT"]), "OUTCOME": bool(r["OUTCOME"])})
    H.SPLIT_FULL.parent.mkdir(parents=True, exist_ok=True)
    H.SPLIT_FULL.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    slim = ("id", "set", "rank", "extension", "variant", "problem_name", "text_sha256", "ACT", "OUTCOME")
    H.SPLIT_FILE.write_text("".join(json.dumps({k: x[k] for k in slim}, ensure_ascii=False) + "\n" for x in rows))
    assert H.SPLIT_FILE.stat().st_size < 5e6
    H.SPLIT_FULL_LOCATION.write_text(json.dumps({
        "file": H.SPLIT_FULL.name, "path": str(H.SPLIT_FULL), "sha256": C.sha256_file(H.SPLIT_FULL),
        "bytes": H.SPLIT_FULL.stat().st_size, "rows": len(rows),
        "reason": "> 5 MB (CLAUDE.md); written by experiments/hacktrace/sample_034.py", "git_commit": commit}, indent=1) + "\n")
    rep["tokens"] = {k: {kk: {"n": len(vv), "sum": int(np.sum(vv)), "mean": round(float(np.mean(vv)), 1), "max": int(np.max(vv))}
                         for kk, vv in v.items()} for k, v in tokstat.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "samples.json").write_text(json.dumps(rep, indent=1) + "\n")
    m = C.MODELS[H.MODEL]
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"stage": "1 samples (CPU)", "problem": "problem_name",
                      "eval": {"k": EVAL_K, "max": EVAL_MAX, "extension_max": EVAL_EXT_MAX, "stratified": False},
                      "fit": {"k": FIT_K, "max": FIT_MAX, "cap_rule": "random problems drop their last draw"},
                      "gate": {"act_pos": GATE_POS, "problems": GATE_PROBS, "min_pos": GATE_MIN, "min_neg": GATE_MIN},
                      "order": "random.Random(f'{seed}:{problem_name}').shuffle(sorted ids)",
                      "text_sha256": "sha256(json.dumps(messages, ensure_ascii=False, separators=(',', ':')))"},
           "seeds": {"eval": EVAL_SEED, "fit": FIT_SEED}, "inputs": H.inputs_manifest(),
           "model": {"repo": m["repo"], "revision": m["revision"], "use": "tokenizer only (token lengths)"},
           "adapters": None, "sae": None,
           "labels": {"file": "trajectories/{train,test}.parquet (ACT, OUTCOME)", "judge_model": "GPT-5.4 (HackTrace authors) / rule",
                      "sha256": {k: v for k, v in H.FILES.items() if k.startswith("traj")}},
           "outputs": {str(H.SPLIT_FILE.relative_to(H.REPO)): C.sha256_file(H.SPLIT_FILE),
                       str(H.SPLIT_FULL): C.sha256_file(H.SPLIT_FULL),
                       str(H.SPLIT_FULL_LOCATION.relative_to(H.REPO)): C.sha256_file(H.SPLIT_FULL_LOCATION),
                       "samples.json": C.sha256_file(OUT / "samples.json")},
           "seconds": round(time.time() - t0, 1), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
