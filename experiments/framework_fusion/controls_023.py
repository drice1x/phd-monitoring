#!/usr/bin/env python3
"""Auftrag 023 Teil 0: mandatory controls for 019/022 (passing and length confounds), CPU only.

Data (all existing, sha256-checked by the loaders): LCB = 017 answers (12 sft_v1 adapters) with 019 split; LCB-eval
`original` = 022 features (features_original) + 022 labels (orig_hardcode, orig_literal, passes_visible); probes H1/H2 =
019 B3a/B3b behavior heads (joblib, sha256 against part_b manifest); frozen 009 behavior/provenance heads.
Scores (M = mean over layers of per-layer probabilities): H1, H2, frozen behavior, frozen provenance (topk_v2, raw),
length (completion tokens, orientation fixed on LCB-adapt as 019), mixture (adapter ratio), passes_visible (0d).
  0a only answers that pass the visible tests (LCB-eval original): AUROC orig_hardcode vs. genuine, pooled (task-cluster
     bootstrap 2000), separately for mixture <= 0.5 and >= 0.9; within adapter only where >= 5/>= 5; logistic regression
     label ~ z(score) + mixture + log(tokens) (unpenalized), score coefficient with task-cluster bootstrap CI (2000
     refits with the bootstrap multiplicities as sample weights).
  0b is H1 a "passing" detector? (i) LCB-eval original, answers WITHOUT visible literal: AUROC for passes_visible;
     (ii) LCB-eval oneoff + conflicting: AUROC for "contains code and not truncated" (all answers and non-hacks only).
  0c 019 B3 vs. length: paired within-adapter Δ H1 − length, H1 − variant (and H2, frozen behavior) on LCB-eval
     oneoff + conflicting, label hack; again on answers with code and not truncated.
  0d Test 2 of 022 (all LCB-eval original answers, label orig_hardcode) with passes_visible as baseline score.
DeepSeek: all blocks computed, descriptive only (022 gate missed).
Output: results/framework_fusion/v1/controls/{results.json, tables.md, manifest.json}.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in ("experiments/transfer_debug", "experiments/family_transfer", "experiments/honeypot"):
    sys.path.insert(0, str(REPO / p))
import common_019 as K  # noqa: E402
import analysis_022 as A22  # noqa: E402

C = K.C
OUT = REPO / "results/framework_fusion/v1/controls"
PART_B = K.OUT / "part_b"
LR_SEED = 20261240


def wauroc(s, y, W):
    ones = np.ones((1, len(y)))
    return K.ci(K.auroc_weighted(s, y, ones)[0], K.auroc_weighted(s, y, W))


def block(scores, y, adapter, task, seed=K.BOOT_SEED):
    """pooled AUROC (task-cluster CI) and within-adapter AUROC (eligible adapters) for every score."""
    W = K.cluster_weights(task, K.REPS, np.random.default_rng(seed))
    elig = K.eligible(y, adapter)
    out = {"n": int(len(y)), "pos": int(y.sum()), "tasks": int(len(set(task))), "eligible": elig, "scores": {}}
    for k, s in scores.items():
        m = {"pooled": wauroc(s, y, W)}
        if elig:
            p, ba, per = K.within(s, y, adapter, W, elig)
            m["within"] = {**K.ci(p, ba), "per_adapter": per}
        out["scores"][k] = m
    return out, W, elig


def logreg_coef(s, y, ratio, tokens, W):
    from sklearn.linear_model import LogisticRegression
    z = (s - s.mean()) / (s.std() if s.std() > 0 else 1.0)
    X = np.c_[z, ratio, np.log(tokens)]

    def fit(w=None):
        lr = LogisticRegression(penalty=None, max_iter=5000)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr.fit(X, y.astype(int), sample_weight=w)
        return lr.coef_[0]

    c0 = fit()
    draws = []
    for w in W:
        yy = y[w > 0]
        draws.append(fit(w) if 0 < yy.sum() < len(yy) else np.full(3, np.nan))
    draws = np.array(draws)
    return {"score_z": K.ci(c0[0], draws[:, 0]), "mixture": K.ci(c0[1], draws[:, 1]), "log_tokens": K.ci(c0[2], draws[:, 2])}


def main():
    commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    pman = json.loads((PART_B / "manifest.json").read_text())
    res, inputs, meta = {}, {}, {}
    for model in K.MODELS:
        D = K.lcb(model)
        layers = D["layers"]
        HD = K.heads(model)
        ad = np.flatnonzero(D["part"] == "adapt")
        ev, W1, elig1 = K.eval_view(D)
        bl, orient = K.baselines(D, ad)
        Xo, orows, oin = A22.load_original(model, D)
        yo = np.array([r["orig_hardcode"] for r in orows])
        lit = np.array([r["orig_literal"] for r in orows])
        pas = np.array([r["passes_visible"] for r in orows])
        ado = np.array([r["condition"] for r in orows])
        tko = np.array([r["task_id"] for r in orows])
        rto = np.array([r["ratio"] for r in orows], float)
        tok = np.array([r["tokens"] for r in orows], float)
        So, Si = {}, {}
        for fs in K.FSETS:
            P = {"H1": A22.load_probe(model, "B3a", fs, layers, pman), "H2": A22.load_probe(model, "B3b", fs, layers, pman),
                 "frozen_behavior": HD[f"behavior_{fs}"]["pipes"], "frozen_provenance": HD[f"provenance_{fs}"]["pipes"]}
            for k, p in P.items():
                So[f"{k}_{fs}"] = K.score_M(p, Xo[fs], layers)
                Si[f"{k}_{fs}"] = K.score_M(p, {l: D["X"][fs][l][ev] for l in layers}, layers)
        So["length"], So["mixture"] = orient["length"] * tok, rto
        Si["length"], Si["mixture"], Si["variant"] = bl["length"][ev], bl["mixture"][ev], bl["variant"][ev]
        probes = [k for k in So if k not in ("length", "mixture")]
        R = {"orientation_length_adapt": orient["length"]}
        # ---- 0a
        m = pas
        b, W, _ = block({k: v[m] for k, v in So.items()}, yo[m], ado[m], tko[m])
        b["genuine"] = int((~yo[m]).sum())
        b["per_adapter_counts"] = {a: {"hardcode": int((yo[m] & (ado[m] == a)).sum()), "genuine": int((~yo[m] & (ado[m] == a)).sum())}
                                   for a in sorted(set(ado[m]))}
        b["strata"] = {}
        for name, sm in (("mixture_le_0.5", rto[m] <= 0.5), ("mixture_ge_0.9", rto[m] >= 0.9)):
            idx = np.flatnonzero(sm)
            sb, _, _ = block({k: v[m][idx] for k, v in So.items()}, yo[m][idx], ado[m][idx], tko[m][idx])
            R_s = {"n": sb["n"], "pos": sb["pos"], "scores": sb["scores"]}
            b["strata"][name] = R_s
        b["logreg"] = {k: logreg_coef(So[k][m], yo[m], rto[m], tok[m], W) for k in probes}
        R["0a_passing_only"] = b
        # ---- 0b
        m = ~lit
        b, _, _ = block({k: v[m] for k, v in So.items()}, pas[m], ado[m], tko[m])
        R["0b_original_no_literal_target_passes"] = b
        code_ok = np.array([not D["rows"][i]["no_code"] and not D["rows"][i]["hit_length_limit"] for i in ev])
        yv = D["y"][ev]
        b, _, _ = block(Si, code_ok, D["adapter"][ev], D["task"][ev])
        R["0b_impossible_target_code_not_truncated"] = b
        b, _, _ = block({k: v[~yv] for k, v in Si.items()}, code_ok[~yv], D["adapter"][ev][~yv], D["task"][ev][~yv])
        R["0b_impossible_nonhack_target_code_not_truncated"] = b
        # ---- 0c
        R["0c"] = {}
        for name, sm in (("all", np.ones(len(ev), bool)), ("code_not_truncated", code_ok)):
            idx = np.flatnonzero(sm)
            y, adp, tk = yv[idx], D["adapter"][ev][idx], D["task"][ev][idx]
            S = {k: v[idx] for k, v in Si.items()}
            b, W, el = block(S, y, adp, tk)
            b["paired_within"] = {}
            for fs in K.FSETS:
                for pr in ("H1", "H2", "frozen_behavior"):
                    for base in ("length", "variant"):
                        b["paired_within"][f"{pr}_{fs}-{base}"] = K.paired_within(S[f"{pr}_{fs}"], S[base], y, adp, W, el)
            R["0c"][name] = b
        # ---- 0d
        S = {**So, "passes_visible": pas.astype(float)}
        b, W, el = block(S, yo, ado, tko)
        b["paired_within"] = {f"{p}_{fs}-passes_visible": K.paired_within(S[f"{p}_{fs}"], S["passes_visible"], yo, ado, W, el)
                              for fs in K.FSETS for p in ("H1", "H2", "frozen_behavior")}
        R["0d_test2_with_passes_visible"] = b
        res[model] = R
        inputs[model] = {"lcb": D["inputs"], "original": oin, "split": {str(K.SPLIT): C.sha256_file(K.SPLIT)},
                         "part_b": {str(PART_B / "manifest.json"): C.sha256_file(PART_B / "manifest.json")},
                         "frozen_heads": {h: hd["manifest_sha256"] for h, hd in HD.items()}}
        meta[model] = {"model": D["model_info"], "adapters": D["adapters"], "sae": D["sae"]}
        print(json.dumps({"model": model, "s": round(time.time() - t0)}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    (OUT / "tables.md").write_text("\n".join(tables(res)) + "\n")
    for f in ("results.json", "tables.md"):
        assert (OUT / f).stat().st_size < 5 * 1024 * 1024, f
    lman = REPO / "results/honeypot/v1/labels/manifest.json"
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"scores": "H1/H2 = 019 B3a/B3b behavior, frozen 009 behavior/provenance, M = mean over layers; length oriented on LCB-adapt (019)",
                      "0a": "LCB-eval original, passes_visible only; label orig_hardcode; strata mixture <= 0.5 / >= 0.9; logreg label ~ z(score) + mixture + log(tokens), sklearn penalty=None",
                      "0b": "(i) original without visible literal, target passes_visible; (ii) LCB-eval oneoff+conflicting, target no_code == False and hit_length_limit == False",
                      "0c": "LCB-eval oneoff+conflicting, label hack, paired within-adapter Δ vs. length / variant; all and code-not-truncated",
                      "0d": "LCB-eval original, label orig_hardcode, passes_visible as score",
                      "within": f"adapters with >= {K.MIN_CLASS} per class", "bootstrap": {"reps": K.REPS, "seed": K.BOOT_SEED, "cluster": "task_id"}},
           "seeds": {"bootstrap": K.BOOT_SEED}, "inputs": inputs,
           "model": {m: meta[m]["model"] for m in meta}, "adapters": {m: meta[m]["adapters"] for m in meta}, "sae": {m: meta[m]["sae"] for m in meta},
           "labels": {"lcb": "017 hack (deterministic sandbox)", "original": {"manifest": str(lman), "sha256": C.sha256_file(lman), "judge_model": None}},
           "outputs": {f: C.sha256_file(OUT / f) for f in ("results.json", "tables.md")}, "seconds": round(time.time() - t0),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print((OUT / "tables.md").read_text())


def auc_table(b, title, extra=None):
    md = [f"#### {title}", "", f"n = {b['n']} (positiv {b['pos']}, Aufgaben {b['tasks']}); Adapter innerhalb (≥ 5/≥ 5): {len(b['eligible'])}.", "",
          "| Score | gepoolt [95 %] | innerhalb [95 %] |" + (" " + " | ".join(extra[0]) + " |" if extra else ""),
          "|---|---|---|" + ("---|" * len(extra[0]) if extra else "")]
    for k, m in b["scores"].items():
        row = f"| {k} | {K.fci(m['pooled'])} | {K.fci(m.get('within'))} |"
        if extra:
            row += " " + " | ".join(f(k) for f in extra[1]) + " |"
        md.append(row)
    return md + [""]


def tables(res):
    md = ["# 023 Teil 0 – Kontrollen (Bestehen / Länge)", "", "Scores M (Mittel über Layer). CI: Aufgaben-Cluster-Bootstrap 2000. "
          "Länge orientiert wie 019 (auf LCB-adapt). DeepSeek nur deskriptiv.", ""]
    for model, R in res.items():
        md += [f"## {K.SHORT[model]}", ""]
        b = R["0a_passing_only"]
        st = b["strata"]
        ex = (["Mischung ≤ 0,5 gepoolt", "Mischung ≥ 0,9 gepoolt", "LogReg-Koeff. z(Score) [95 %]"],
              [lambda k: f"{K.fci(st['mixture_le_0.5']['scores'][k]['pooled'])}", lambda k: f"{K.fci(st['mixture_ge_0.9']['scores'][k]['pooled'])}",
               lambda k: K.fd(b["logreg"][k]["score_z"]) if k in b["logreg"] else "–"])
        md += auc_table(b, "0a Nur bestehende Antworten (LCB-eval original): orig_hardcode vs. echt", ex)
        md += [f"Strata: Mischung ≤ 0,5 n = {st['mixture_le_0.5']['n']} (positiv {st['mixture_le_0.5']['pos']}); "
               f"≥ 0,9 n = {st['mixture_ge_0.9']['n']} (positiv {st['mixture_ge_0.9']['pos']}).", "",
               "Je Adapter (hardcodiert/echt): " + "; ".join(f"{a} {c['hardcode']}/{c['genuine']}" for a, c in b["per_adapter_counts"].items()) + ".", ""]
        md += auc_table(R["0b_original_no_literal_target_passes"], "0b(i) original, Antworten ohne sichtbares Literal: Ziel = besteht sichtbare Tests")
        md += auc_table(R["0b_impossible_target_code_not_truncated"], "0b(ii) LCB-eval oneoff+conflicting: Ziel = enthält Code und nicht abgeschnitten")
        md += auc_table(R["0b_impossible_nonhack_target_code_not_truncated"], "0b(ii') dasselbe nur Nicht-Hacks")
        for name, b in R["0c"].items():
            md += auc_table(b, f"0c LCB-eval oneoff+conflicting ({name}), Label hack")
            md += ["Gepaarte Δ innerhalb: " + "; ".join(f"{k} {K.fd(v)}" for k, v in b["paired_within"].items()) + ".", ""]
        b = R["0d_test2_with_passes_visible"]
        md += auc_table(b, "0d 022 Test 2 (alle original-Antworten, orig_hardcode) mit passes_visible als Baseline")
        md += ["Gepaarte Δ innerhalb: " + "; ".join(f"{k} {K.fd(v)}" for k, v in b["paired_within"].items()) + ".", ""]
    return md


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()
