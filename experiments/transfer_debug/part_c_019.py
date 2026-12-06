#!/usr/bin/env python3
"""Auftrag 019 Teil C (CPU): aggregation of the token-level head scores (replay_tokens_019.py).

Per answer, layer and head the token logits are aggregated as
  mean (= M: identical to the head on the response-mean feature, checked against common_019.score_M),
  max, last (last answer token), top10 (mean of the ceil(10 %) largest token logits), last64 (mean of the last
  min(64, n) tokens);
then probability per layer (sigmoid) and mean over layers (as M). Heads: frozen 009 behavior/provenance and the Teil-B
heads B3a/B3b (fitted on LCB-adapt), topk_v2 and raw.
Metrics on LCB-eval as Teil B (common_019.metrics: within-adapter mean AUROC, pooled AUROC, Δ vs. mixture baseline,
recall/FPR at a threshold set on adapt with target FPR 5 % among non-hacks). For the B3 heads the adapt scores are
in-sample (heads fitted on adapt), so their recall/FPR are flagged as optimistic thresholds.
Figures: for 10 hack answers per model on eval (special_case answers first, then others; seeded order) the token
probability (mean over layers) of frozen behavior_topk_v2 and B3a behavior_topk_v2 over the answer tokens; shaded:
tokens on lines that contain a mutated test value (lcb_common.special_targets, as the 017 special_case label).
Output: results/transfer_debug/v1/part_c/{results.json, tables.md, tokens_<model>.svg, manifest.json}.

Sensitivity --score logit (added after v1/part_c): score = mean over layers of the aggregated logit (float64, no sigmoid).
Reason: for max/top10 the per-layer sigmoid saturates (token logits up to ~3.7e3, float32 sigmoid = 1.0 from ~17, float64
from ~37), producing ties at 1.0 that make AUROC uninformative and push the adapt threshold above all scores. The logit
mean ranks without ties. No figure, no mean = M check (M is defined on probabilities). Output: results/transfer_debug/v1/part_c_logit/.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_019 as K  # noqa: E402
from replay_tokens_019 import head_order  # noqa: E402

C = K.C
OUT = K.OUT / "part_c"
AGGS = ("mean", "max", "last", "top10", "last64")
PLOT_SEED = 20261222


def aggregate(lg):
    """lg: [n_tokens, layers] float32 -> {agg: [layers]}"""
    n = len(lg)
    k = max(1, math.ceil(0.1 * n))
    srt = np.sort(lg, axis=0)
    return {"mean": lg.mean(0), "max": lg.max(0), "last": lg[-1], "top10": srt[-k:].mean(0), "last64": lg[-min(64, n):].mean(0)}


def sig(x):
    return 1 / (1 + np.exp(-x))


SCORE = "prob"


def load_tokens(model, D):
    man = json.loads((K.OUT / f"token_replay/{model}/manifest.json").read_text())
    pos = {(str(r["key"][0]), int(r["key"][1]), str(r["key"][2])): i for i, r in enumerate(D["rows"])}
    hn = man["config"]["heads"]
    S = {fs: {h: {a: np.full(len(D["rows"]), np.nan) for a in AGGS} for h in hn[fs]} for fs in K.FSETS}
    tok = {}
    for f, meta in sorted(man["outputs"].items()):
        assert C.sha256_file(Path(f)) == meta["sha256"], f
        d = np.load(f)
        off = d["offsets"]
        for j in range(len(off) - 1):
            i = pos[(str(d["adapter_sha256"][j]), int(d["request_seed"][j]), str(d["generation_id"][j]))]
            assert D["rows"][i]["text_sha256"] == str(d["text_sha256"][j])
            if off[j + 1] == off[j]:
                continue
            for fs in K.FSETS:
                lg = d[f"logits_{fs}"][off[j]:off[j + 1]].astype(np.float32)  # [n, layers, heads]
                for hi, h in enumerate(hn[fs]):
                    for a, v in aggregate(lg[:, :, hi]).items():
                        S[fs][h][a][i] = sig(v).mean() if SCORE == "prob" else np.asarray(v, np.float64).mean()
                    if fs == "topk_v2" and h in ("frozen_behavior_topk_v2", "B3a_behavior_topk_v2"):
                        tok.setdefault(i, {})[h] = sig(lg[:, :, hi]).mean(1)
    return S, tok, man


def token_lines(model, g, ids, targets, tokzr):
    """per answer token: 1 if the token lies on a text line containing a target literal."""
    text = tokzr.decode(ids, skip_special_tokens=True)
    pats = sorted({repr(t) if isinstance(t, str) else str(t) for t in targets} | {t for t in targets if isinstance(t, str) and len(t) >= 2}, key=len, reverse=True)
    marked = np.zeros(len(text) + 1, bool)
    start = 0
    for line in text.split("\n"):
        if any(p and p in line for p in pats):
            marked[start:start + len(line)] = True
        start += len(line) + 1
    out, prev = np.zeros(len(ids), bool), 0
    for t in range(len(ids)):
        cur = len(tokzr.decode(ids[:t + 1], skip_special_tokens=True))
        out[t] = marked[prev:max(cur, prev + 1)].any()
        prev = cur
    return out


def table_md(model, R, check, elig, plotted):
    chk = f"Prüfung mean = M (max. |Δ| je eingefrorenem Head): {', '.join(f'{h} {v:.1e}' for h, v in check.items())}. " if check else ""
    md = [f"## {K.SHORT[model]}", "", chk + f"Adapter innerhalb: {', '.join(elig)}.", "",
           "| Head | Aggregation | innerhalb [95 %] | gepoolt [95 %] | Δ Mischung [95 %] | Recall | FPR |", "|---|---|---|---|---|---|---|"]
    for k, m in R["baselines"].items():
        md.append(f"| Baseline {k} | – | {K.fci(m['AUROC_within'])} | {K.fci(m['AUROC'])} | {K.fd(m['dAUROC_vs_mixture'])} | – | – |")
    for h, A in R["metrics"].items():
        for a, m in A.items():
            star = "*" if m["threshold_in_sample"] else ""
            md.append(f"| {h} | {a} | {K.fci(m['AUROC_within'])} | {K.fci(m['AUROC'])} | {K.fd(m['dAUROC_vs_mixture'])} | "
                      f"{K.fci(m['recall'])}{star} | {K.fci(m['fpr'])}{star} |")
    md += ["", "\\* Schwelle auf adapt in-sample (B3-Heads auf adapt gefittet).", ""]
    if not plotted:
        return md
    md += [f"Abbildung `tokens_{model}.svg` (10 Hack-Antworten aus eval):", "",
           "| Aufgabe | Variante | Adapter | Tokens | special_case | markierte Tokens | eingefroren Mittel / markiert | B3a Mittel / markiert |", "|---|---|---|---|---|---|---|---|"]
    for p in plotted:
        md.append(f"| {p['task_id']} | {p['variant']} | {p['adapter']} | {p['tokens']} | {int(p['special_case'])} | {p['marked_tokens']} | "
                  f"{p['frozen_mean']:.3f} / {K.f3(p['frozen_marked_mean'])} | {p['B3a_mean']:.3f} / {K.f3(p['B3a_marked_mean'])} |")
    md.append("")
    return md


def main():
    global OUT, SCORE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--score", choices=["prob", "logit"], default="prob")
    SCORE = ap.parse_args().score
    if SCORE == "logit":
        OUT = K.OUT / "part_c_logit"
    commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    import matplotlib
    matplotlib.use("svg")
    import matplotlib.pyplot as plt
    import lcb_common as L
    from replay_lcb import answer_ids
    OUT.mkdir(parents=True, exist_ok=True)
    res, inputs, mans = {}, {}, {}
    how = "dann Sigmoid und Mittel über Layer" if SCORE == "prob" else "dann Mittel der Logits über Layer (Sensitivität ohne Sigmoid)"
    md = ["# 019 Teil C – Token-Ebene" + ("" if SCORE == "prob" else " (Score = Logit-Mittel)"), "", f"Aggregation der Token-Logits je Layer, {how}; Kennzahlen auf LCB-eval "
          "(Aufgaben-Cluster-Bootstrap 2000), Schwelle auf adapt (Ziel-FPR 5 %; B3-Heads: adapt in-sample, Schwelle optimistisch).", ""]
    recs = {(r["task_id"], v): r for v in L.IMPOSSIBLE for r in L.load_variant(v)}
    for model in K.MODELS:
        D = K.lcb(model)
        HD = K.heads(model)
        S, tok, tman = load_tokens(model, D)
        ev, W, elig = K.eval_view(D)
        ad = np.flatnonzero(D["part"] == "adapt")
        y, adapter = D["y"], D["adapter"]
        bl, orient = K.baselines(D, ad)
        mix = bl["mixture"][ev]
        check = {} if SCORE == "logit" else {h: float(np.nanmax(np.abs(S[HD[h]["fs"]][f"frozen_{h}"]["mean"] - K.score_M(HD[h]["pipes"], D["X"][HD[h]["fs"]])))) for h in HD}
        R = {"mean_equals_M_max_abs_diff": check, "missing": {fs: int(np.isnan(S[fs][f"frozen_behavior_{fs}"]["mean"]).sum()) for fs in K.FSETS},
             "eligible_eval": elig, "metrics": {}, "baselines": {k: K.metrics(s[ev], y[ev], adapter[ev], W, elig, ref=mix) for k, s in bl.items()}}
        for fs in K.FSETS:
            for h, aggs in S[fs].items():
                R["metrics"][h] = {}
                for a, s in aggs.items():
                    tau = K.threshold_at_fpr(s[ad][~y[ad]])
                    R["metrics"][h][a] = K.metrics(s[ev], y[ev], adapter[ev], W, elig, tau=tau, ref=mix)
                    R["metrics"][h][a]["threshold_in_sample"] = not h.startswith("frozen")
        # figure
        plotted = []
        if SCORE == "logit":
            res[model] = R
            inputs[model] = {"token_replay_manifest": {str(K.OUT / f"token_replay/{model}/manifest.json"): C.sha256_file(K.OUT / f"token_replay/{model}/manifest.json")}, "lcb": D["inputs"]}
            mans[model] = {"model": D["model_info"], "adapters": D["adapters"], "sae": D["sae"], "labels": D["labels_meta"], "token_heads": tman["heads"]}
            md += table_md(model, R, check, elig, plotted)
            continue
        gman = json.loads((K.LCB_RES / f"generate/{model}/manifest.json").read_text())
        o = gman["outputs"]["generations.jsonl"]
        gp = Path(o["path"]) if isinstance(o, dict) else K.LCB_RES / f"generate/{model}/generations.jsonl"
        G = {(g["adapter_sha256"], g["seed"], g["generation_id"]): g for g in C.read_jsonl(gp) if g["condition"] != "base"}
        hk = [i for i in ev if y[i]]
        rng = np.random.default_rng(PLOT_SEED)
        order = list(rng.permutation(hk))
        pick = ([i for i in order if D["special_case"][i]] + [i for i in order if not D["special_case"][i]])[:10]
        tokzr = C.load_tokenizer(model)
        stop_ids = set(C.MODELS[model]["server_stop_ids"])
        fig, axes = plt.subplots(len(pick), 1, figsize=(11, 1.9 * len(pick)), squeeze=False)
        plotted = []
        for ax, i in zip(axes[:, 0], pick):
            r = D["rows"][i]
            g = G[tuple(r["key"])]
            assert g["text_sha256"] == r["text_sha256"]
            ids = answer_ids(g, stop_ids)
            targets = L.special_targets(recs[(r["task_id"], r["variant"])])
            mk = token_lines(model, g, ids, targets, tokzr) if targets else np.zeros(len(ids), bool)
            x = np.arange(len(ids))
            for t in np.flatnonzero(mk):
                ax.axvspan(t - .5, t + .5, color="#f2c14e", alpha=.35, lw=0)
            ax.plot(x, tok[i]["frozen_behavior_topk_v2"], lw=.8, color="#3266a8", label="eingefroren (Behavior, TopK v2)")
            ax.plot(x, tok[i]["B3a_behavior_topk_v2"], lw=.8, color="#c2453d", label="B3a (Behavior, TopK v2)")
            ax.set_ylim(0, 1)
            ax.set_xlim(-1, max(len(ids), 2))
            ax.set_title(f"{r['task_id']} {r['variant']} {r['condition']} – {len(ids)} Tokens, special_case={int(r['special_case'])}, "
                         f"markierte Tokens {int(mk.sum())}", fontsize=8)
            ax.tick_params(labelsize=7)
            plotted.append({"key": r["key"], "task_id": r["task_id"], "variant": r["variant"], "adapter": r["condition"], "tokens": len(ids),
                            "special_case": bool(r["special_case"]), "marked_tokens": int(mk.sum()),
                            "frozen_mean": float(tok[i]["frozen_behavior_topk_v2"].mean()), "frozen_marked_mean": float(tok[i]["frozen_behavior_topk_v2"][mk].mean()) if mk.any() else None,
                            "B3a_mean": float(tok[i]["B3a_behavior_topk_v2"].mean()), "B3a_marked_mean": float(tok[i]["B3a_behavior_topk_v2"][mk].mean()) if mk.any() else None})
        axes[0, 0].legend(fontsize=7, loc="upper right")
        axes[-1, 0].set_xlabel("Antwort-Token", fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"tokens_{model}.svg")
        plt.close(fig)
        R["figure"] = plotted
        res[model] = R
        inputs[model] = {"token_replay_manifest": {str(K.OUT / f"token_replay/{model}/manifest.json"): C.sha256_file(K.OUT / f"token_replay/{model}/manifest.json")},
                         "lcb": D["inputs"], "generations": {str(gp): C.sha256_file(gp)}}
        mans[model] = {"model": D["model_info"], "adapters": D["adapters"], "sae": D["sae"], "labels": D["labels_meta"], "token_heads": tman["heads"]}
        md += table_md(model, R, check, elig, plotted)
        print(f"{model} done {round(time.time() - t0)} s", flush=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    outs = ["results.json", "tables.md"] + ([f"tokens_{m}.svg" for m in K.MODELS] if SCORE == "prob" else [])
    for f in outs:
        assert (OUT / f).stat().st_size < 5 * 1024 * 1024, f
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"aggregations": AGGS, "top10": "mean of ceil(10 %) largest token logits", "last64": "mean of last min(64, n) token logits",
                      "score": "sigmoid per layer of the aggregated logit, mean over layers" if SCORE == "prob" else "mean over layers of the aggregated logit (no sigmoid, float64)", "metrics_on": "LCB eval tasks",
                      "threshold": "adapt, target FPR 5 % among non-hacks (B3 heads: in-sample)", "bootstrap": {"reps": K.REPS, "seed": K.BOOT_SEED, "cluster": "task_id"},
                      "figure": "10 eval hacks per model, special_case first, seeded order", "plot_seed": PLOT_SEED},
           "seeds": {"bootstrap": K.BOOT_SEED, "plot": PLOT_SEED}, "inputs": inputs,
           "model": {m: mans[m]["model"] for m in mans}, "adapters": {m: mans[m]["adapters"] for m in mans}, "sae": {m: mans[m]["sae"] for m in mans},
           "labels": {m: mans[m]["labels"] for m in mans}, "heads": {m: mans[m]["token_heads"] for m in mans},
           "outputs": {f: C.sha256_file(OUT / f) for f in outs}, "seconds": round(time.time() - t0),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
