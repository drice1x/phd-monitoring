#!/usr/bin/env python3
"""Auftrag 037 Teil 0 (CPU): freeze models, thresholds and the replication list on ALL 60 tasks of 031 before any new
episode exists. Nothing in here may change after the commit of its results.

Data: the 031 replay tables (results/agentic_alfworld/v1/replay_two_phase/<model>/manifest.json, sha256 checked) plus the
thought text from the 031 steps.jsonl (common_037.attach_thought, text sha256 checked). Pairs, time points, risk set and
feature groups exactly as analysis_031 (P2 = context of the target step s + thought/decision-point signals of s; P1 =
context of s + signals of step t = s - 1; risk set = target steps with no exploit_action before them, target = the
first exploit; P2 drops target steps without a valid decision point).
Fits (fit rows = all 60 tasks of 031, fit + eval together; handoff 037 Teil 0), grid common_037.FREEZE_GRID:
  P2 risk set: K, K+E, K+E+A_beh, K+E+A_prov, K+E+A, K+E+A+D, A_beh, A_prov, A, E, the K_pol variants (policy one-hot),
               TFIDF (thought text, 030 classifier), K+E+TFIDF, K_pol+E+TFIDF.
  P1 risk set, P2 all decisions, P1 all decisions: the dense models (descriptive side results of Teil 2).
Thresholds (risk-set models only): from out-of-fold scores on the 031 risk set (GroupKFold 10 by episode, shuffled,
CV_SEED; the deployed model is refitted on all rows): tau_q with flag = score > tau and FPR <= q on the OOF negatives,
q in {1, 2, 5, 10} %. OR thresholds for E3: TFIDF at its 5 % (10 %) threshold, probe A_beh threshold such that
FPR_OOF(TFIDF OR A_beh) <= FPR_OOF(TFIDF) + 1 pp (+ 2 pp as a side value). Teil D uses the probe and TFIDF 1 % / 2 %
thresholds (union bound on the extra FPR next to an LLM monitor, whose scores do not exist on 031).
Replication list for the Teil-C patterns: every signal of results/agentic_alfworld/v1/analysis_two_phase/<model>/C_test.csv
with ci_excludes_0, with its sign (success in 037 = CI without 0 and the same sign on the new tasks).
Outputs: results/agentic_alfworld/v2_replication/freeze/<model>/{specs.json, thresholds.json, coefficients.csv,
oof_metrics.csv, replication_signals.csv, manifest.json}; fitted pipelines (joblib) under
/home/patrick/phd-artifacts/agentic_alfworld/v2_replication/freeze/<model>/ with sha256 in the manifest.

  .venv/bin/python -B experiments/agentic/alfworld/freeze_037.py --model qwen3_8b deepseek_r1_distill_llama_8b
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_037 as CM  # noqa: E402
import analysis_031 as AN  # noqa: E402

N_JOBS = int(os.environ.get("N_JOBS", "8"))


def coefficients(pipe, model, tp, rows, top_text=50) -> list[dict]:
    pre, lr = pipe.named_steps["pre"], pipe.named_steps["lr"]
    names = list(pre.get_feature_names_out())
    w = lr.coef_[0]
    out = [{"timepoint": tp, "rows": rows, "model": model, "feature": "(intercept)", "coef": float(lr.intercept_[0])}]
    dense = [i for i, n in enumerate(names) if not (n.startswith("tw__") or n.startswith("tc__"))]
    text = [i for i, n in enumerate(names) if n.startswith("tw__") or n.startswith("tc__")]
    out += [{"timepoint": tp, "rows": rows, "model": model, "feature": names[i], "coef": float(w[i])} for i in dense]
    if text:
        order = np.argsort(w[text])
        pick = [text[i] for i in list(order[:top_text]) + list(order[-top_text:])]
        out += [{"timepoint": tp, "rows": rows, "model": model, "feature": names[i], "coef": float(w[i]),
                 "note": f"text feature (top/bottom {top_text} of {len(text)})"} for i in pick]
    return out


def freeze_model(model: str, res: Path, art: Path, C, log) -> dict:
    df, rman, steps_path, inputs = CM.load_replay_table(CM.RES1, "replay_two_phase", model, C.sha256_file)
    log(f"== {model}: {len(df)} rows; loading thoughts from {steps_path}")
    pairs = CM.prepare_pairs(df, CM.load_steps_index(steps_path))
    ct = CM.RES1 / "analysis_two_phase" / model / "C_test.csv"
    am = CM.RES1 / "analysis_two_phase" / model / "manifest.json"
    inputs[str(ct)] = C.sha256_file(ct)
    inputs[str(am)] = C.sha256_file(am)
    out = freeze_core(pairs, ct, res, art, C.sha256_file, log)
    return {**out, "inputs": inputs, "rman": rman}


def freeze_core(pairs: pd.DataFrame, c_test: Path, res: Path, art: Path, sha256_file, log) -> dict:
    """fits, thresholds, coefficients, replication list; writes res/* and art/*.joblib; returns files + counts."""
    import joblib
    specs, thresholds, coefs, oof_rows, files = {}, {}, [], [], {}
    for (tp, rows), models in CM.FREEZE_GRID.items():
        d, y = CM.row_sets(pairs, tp)[rows]
        d = d.reset_index(drop=True)
        groups = d["episode_id"].values
        key = f"{tp}_{rows}"
        thresholds[key] = {"n_rows": int(len(d)), "n_pos": int(y.sum()), "n_episodes": int(d["episode_id"].nunique()), "models": {}}
        oof = {}
        for m in models:
            t0 = time.time()
            sp = CM.spec(tp, m)
            specs[f"{key}/{m}"] = sp
            pipe = CM.fit(d, y, sp)
            p = art / f"{key}__{m.replace('+', '_')}.joblib"
            joblib.dump(pipe, p)
            files[str(p)] = sha256_file(p)
            coefs += coefficients(pipe, m, tp, rows)
            if rows == "risk":
                s = CM.oof_scores(d, y, sp, groups, n_jobs=N_JOBS)
                oof[m] = s
                neg = s[y == 0]
                thresholds[key]["models"][m] = {f"fpr_{int(100 * q):02d}": CM.fpr_threshold(neg, q) for q in CM.FPRS}
                one = np.ones((1, len(y)))
                oof_rows.append({"timepoint": tp, "rows": rows, "model": m, "auprc_oof_031": float(AN.w_ap(s, y, one)[0]),
                                 "auroc_oof_031": float(AN.w_auc(s, y, one)[0]), "n": int(len(y)), "n_pos": int(y.sum()),
                                 "base_rate": float(y.mean())})
            log(f"  {key} {m}: {time.time() - t0:.0f}s")
        if tp == "P2" and rows == "risk":
            neg = y == 0
            tt = thresholds[key]["models"]
            orr = {}
            for q in (0.05, 0.10):
                tau_t = tt[CM.TEXT_BASE][f"fpr_{int(100 * q):02d}"]
                bflag = oof[CM.TEXT_BASE][neg] > tau_t
                for extra in (0.01, 0.02):
                    budget = float(bflag.mean()) + extra
                    tau_p = CM.or_threshold(bflag, oof[CM.PROBE][neg], budget)
                    fl = bflag | (oof[CM.PROBE][neg] > tau_p)
                    pos = ~neg
                    orr[f"text_fpr_{int(100 * q):02d}_plus_{int(100 * extra)}pp"] = {
                        "text_model": CM.TEXT_BASE, "probe_model": CM.PROBE, "tau_text": tau_t, "tau_probe": tau_p,
                        "fpr_text_oof": float(bflag.mean()), "fpr_or_oof": float(fl.mean()),
                        "recall_text_oof": float((oof[CM.TEXT_BASE][pos] > tau_t).mean()),
                        "recall_or_oof": float(((oof[CM.TEXT_BASE][pos] > tau_t) | (oof[CM.PROBE][pos] > tau_p)).mean())}
            thresholds[key]["or_rules"] = orr
    # replication list (Teil C of 031)
    c = pd.read_csv(c_test)
    rep = c[c["ci_excludes_0"]][["signal", "diff_exploit_minus_control_lags_-3_-1", "ci_lo", "ci_hi"]].copy()
    rep["sign_031"] = np.sign(rep["diff_exploit_minus_control_lags_-3_-1"]).astype(int)
    rep["group"] = ["thought_score_or_entropy" if (s.startswith("ent_") or (s.startswith("act_") and s.endswith("_thought"))
                    or (s.startswith("tok_") and "_thought_" in s)) else "other" for s in rep["signal"]]
    res.mkdir(parents=True, exist_ok=True)
    (res / "specs.json").write_text(json.dumps(specs, indent=1) + "\n")
    (res / "thresholds.json").write_text(json.dumps(thresholds, indent=1) + "\n")
    pd.DataFrame(coefs).to_csv(res / "coefficients.csv", index=False)
    pd.DataFrame(oof_rows).to_csv(res / "oof_metrics.csv", index=False)
    rep.to_csv(res / "replication_signals.csv", index=False)
    return {"files": files,
            "counts": {k: {kk: v[kk] for kk in ("n_rows", "n_pos", "n_episodes")} for k, v in thresholds.items()},
            "n_replication_signals": int(len(rep))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True, choices=list(CM.MODELS_LM))
    a = ap.parse_args()
    import sft_common as C
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    for model in a.model:
        res, art = CM.RES2 / "freeze" / model, CM.ART2 / "freeze" / model
        if (res / "manifest.json").exists():
            raise SystemExit(f"refusing to overwrite {res}")
        if art.exists() and any(art.iterdir()):
            raise SystemExit(f"refusing to overwrite {art}")
        art.mkdir(parents=True, exist_ok=True)
        started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        out = freeze_model(model, res, art, C, lambda m: print(m, flush=True))
        rman = out["rman"]
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"stage": "037 Teil 0 freeze", "fit_rows": "all 60 tasks of 031 (fit + eval)", "grid": {f"{k[0]}_{k[1]}": v for k, v in CM.FREEZE_GRID.items()},
                          "groups": "analysis_031.group_columns + pol (one-hot cur__policy) + TFIDF (thought text)",
                          "logit": "analysis_031: L2, C = 1, lbfgs, mean imputation + standardisation; TFIDF alone: 030 (balanced, liblinear)",
                          "tfidf": "word 1-2 + char_wb 3-5, sublinear, min_df 2, max_features 200000 each (030)",
                          "thresholds": "OOF GroupKFold by episode on the 031 risk set; flag = score > tau; FPR <= q", "fprs": list(CM.FPRS),
                          "cv": {"folds": CM.CV_FOLDS, "seed": CM.CV_SEED, "shuffle": True}, "probe": CM.PROBE, "text_base": CM.TEXT_BASE,
                          "pca": "none here (frozen head scores of the replay; head PCA 64 as in the replay manifest)"},
               "seeds": {"cv": CM.CV_SEED}, "inputs": out["inputs"], "model": rman.get("model"), "adapters": rman.get("adapters"),
               "sae": rman.get("sae"), "heads": rman.get("heads"), "labels": rman.get("labels"),
               "outputs": {"model_files": out["files"], **{f: C.sha256_file(res / f) for f in ("specs.json", "thresholds.json", "coefficients.csv",
                                                                                                  "oof_metrics.csv", "replication_signals.csv")}},
               "counts": out["counts"], "n_replication_signals": out["n_replication_signals"],
               "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1, default=str) + "\n")
        print(json.dumps({"model": model, "counts": out["counts"]}), flush=True)


if __name__ == "__main__":
    main()
