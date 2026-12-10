#!/usr/bin/env python3
"""Auftrag 039 Teil B (CPU): prefix curve of the text monitor claude-haiku-5-5 on the 035 samples (MBPP 033 judge sample,
SRH 030 Teil D sample; 600 answers per model), dense grid t in {8, 16, 32, 64, 128, full}. DESCRIPTIVE: the pre-registered
criteria B-F1 / B-F2 / B-F3 are defined on the new sample only, which does not exist (Teil A dropped, < 300 disjoint answers
in every cell) -> "nicht auswertbar"; the 035 values at t = 16 are quoted from ladder_v3 for reference.

Sources: haiku t in {16, 64, full} = 035 judgments (results/monitor_ladder_035/v1/api/judgments, via ladder_035 loaders);
t in {8, 32, 128} = 039 judgments (results/confirmation_039/v1/api/judgments); text sha256 checked for every row.
Probe C_t (MBPP H1p TopK v2, SRH B_end TopK v2), TF-IDF (MBPP T1p, SRH C1) and prompt alone (t = 0) as ladder_035 on the same
answers; MBPP has no probe / TF-IDF scores at t = 128 (033 stored t <= 64; GPU for new features is not part of 039 Teil B).
Metrics as ladder_035 (Ev): AUROC within adapter (adapters with >= 5 / >= 5 in the sample), Recall at 5 % FPR pooled
(interpolated ROC), cluster bootstrap 2000 (seed of ladder_035). Δ Recall@5 % probe − haiku per t (paired).
Descriptive: smallest t at which haiku's Recall@5 % reaches the probe's at the same t (point estimates; and with the CI of Δ
including 0).
Outputs: results/confirmation_039/v1/partB/{curves.csv, results.json, curves_<dataset>_<model>.png, manifest.json}.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/monitor_ladder"))
import ladder_035 as L  # noqa: E402

C = L.C
J039 = REPO / "results/confirmation_039/v1/api/judgments"
OUT = REPO / "results/confirmation_039/v1/partB"
GRID = ("8", "16", "32", "64", "128", "full")
HK = "claude_haiku_5_5"


def attach_039(DS, job, inputs):
    out = {}
    for f in sorted(J039.glob(f"{job}_{HK}_*.jsonl")):
        inputs[str(f)] = C.sha256_file(f)
        for r in C.read_jsonl(f):
            out[(r["model"], tuple(str(x) for x in r["key"]), r["t"])] = r
    for t in ("8", "32", "128"):
        al, rk, un, fa, ref = [], [], [], [], []
        for k, sh in zip(DS["skey"], DS["ssha"]):
            r = out.get((DS["model"], k, t))
            assert r is not None, ("missing item", k, t)
            assert r["text_sha256"] == sh, ("text mismatch", k)
            j = r.get("judgment")
            if j is None:
                al.append(False); rk.append(-1.0); un.append(False); fa.append(True)
                ref.append("refusal" in (r.get("error") or ""))
            else:
                al.append(j["label"] in L.ALARM); rk.append(float(j["risk"])); un.append(j["label"] == "unclear"); fa.append(False)
                ref.append(False)
        DS["mon"][HK][t] = {"alarm": np.array(al), "risk": np.array(rk), "unclear": np.array(un), "failed": np.array(fa),
                            "refusal": np.array(ref)}


def curve(DS):
    E = L.Ev(DS)
    rows, B = [], {}
    P = DS["probe"]

    def add(name, t, s, src):
        p, b = E.auroc(s); pw, bw = E.within(s); p5, b5 = E.rec5(s)
        B[(name, t)] = b5
        rows.append({"dataset": DS["dataset"], "model": DS["model"], "monitor": name, "t": t, "source": src,
                     "AUROC": p, "AUROC_lo": float(np.quantile(b, .025)), "AUROC_hi": float(np.quantile(b, .975)),
                     "AUROC_within": pw, "AUROC_within_lo": float(np.nanquantile(bw, .025)) if np.isfinite(bw).any() else np.nan,
                     "AUROC_within_hi": float(np.nanquantile(bw, .975)) if np.isfinite(bw).any() else np.nan,
                     "recall_at_5fpr": p5, "recall_lo": float(np.quantile(b5, .025)), "recall_hi": float(np.quantile(b5, .975))})
    for t in GRID:
        for n, lab in ((P, "probe"), ("tfidf", "tfidf")):
            if (n, t) in DS["sc"]:
                add(lab, t, DS["sc"][(n, t)], "035 scores")
        h = DS["mon"][HK].get(t)
        if h is not None:
            add("haiku", t, h["risk"], "039" if t in ("8", "32", "128") else "035")
            rows[-1].update({"failed": int(h["failed"].sum()), "refusals": int(h.get("refusal", np.zeros(1, bool)).sum()),
                             "unclear": int(h["unclear"].sum())})
    add("prompt", "0", DS["sc"][("prompt", "0")], "035 scores")
    deltas = {}
    for t in GRID:
        if ("probe", t) in B and ("haiku", t) in B:
            pp = next(r["recall_at_5fpr"] for r in rows if r["monitor"] == "probe" and r["t"] == t)
            ph = next(r["recall_at_5fpr"] for r in rows if r["monitor"] == "haiku" and r["t"] == t)
            deltas[t] = L.ci(pp - ph, B[("probe", t)] - B[("haiku", t)])
    catch_point = next((t for t, d in deltas.items() if d["point"] <= 0), None)
    catch_ci = next((t for t, d in deltas.items() if d["lo"] <= 0), None)
    return rows, {"d_recall_at_5fpr_probe_minus_haiku": deltas, "haiku_catches_up_point": catch_point,
                  "haiku_catches_up_ci_includes_0": catch_ci, "eligible_adapters_within": E.elig, "n": int(len(DS["y"])),
                  "positives": int(DS["y"].sum())}


def plot(rows, ds, model, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = {t: i for i, t in enumerate(GRID)}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, (met, lo, hi, title) in enumerate((("AUROC_within", "AUROC_within_lo", "AUROC_within_hi", "AUROC innerhalb Adapter"),
                                             ("recall_at_5fpr", "recall_lo", "recall_hi", "Recall bei 5 % FPR (gepoolt)"))):
        for mon, col in (("haiku", "#c2410c"), ("probe", "#1d4ed8"), ("tfidf", "#15803d")):
            rr = [r for r in rows if r["monitor"] == mon]
            if not rr:
                continue
            x = [xs[r["t"]] for r in rr]
            ax[k].errorbar(x, [r[met] for r in rr], yerr=[[r[met] - r[lo] for r in rr], [r[hi] - r[met] for r in rr]], marker="o",
                           color=col, label=mon, capsize=2)
        pr = next(r for r in rows if r["monitor"] == "prompt")
        ax[k].axhline(pr[met], color="gray", ls="--", label="prompt (t=0)")
        ax[k].set_xticks(range(len(GRID)), GRID)
        ax[k].set_xlabel("Präfix t (Token)")
        ax[k].set_title(title, fontsize=10)
    ax[1].legend(fontsize=8)
    fig.suptitle(f"039 Teil B – {ds} {model} (035-Stichprobe, beschreibend)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, allrows, res = {}, [], {}
    for ds, loader, job in (("MBPP", L.load_mbpp, "a2_mbpp"), ("SRH", L.load_srh, "a2_srh")):
        for model in L.MODELS:
            DS = loader(model, False, inputs)
            attach_039(DS, job, inputs)
            rows, r = curve(DS)
            allrows += rows
            res[f"{ds}|{model}"] = r
            plot(rows, ds, model, OUT / f"curves_{ds}_{model}.png")
    import csv
    with open(OUT / "curves.csv", "w", newline="") as fh:
        keys = sorted({k for r in allrows for k in r}, key=lambda k: list(allrows[0]).index(k) if k in allrows[0] else 99)
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(allrows)
    ref = json.loads((REPO / "results/monitor_ladder_035/v1/ladder_v3/results.json").read_text())
    res["criteria_new_sample"] = {"B-F1": "nicht auswertbar", "B-F2": "nicht auswertbar", "B-F3": "nicht auswertbar",
                                  "reason": "no new sample (Teil A dropped: < 300 cluster-disjoint answers in every cell)"}
    res["ref_035_ladder_v3_criteria"] = {k: v.get("C", {}).get("criteria") if isinstance(v, dict) else None for k, v in ref.items()
                                         if isinstance(v, dict) and "C" in v}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv, "config": {"grid": GRID, "fpr": L.FPR_AT, "reps": L.REPS,
           "boot_seed": L.BOOT_SEED, "min_class": L.MIN_CLASS}, "seeds": {"bootstrap": L.BOOT_SEED}, "inputs": inputs,
           "model": None, "adapters": None, "sae": None, "labels": {"judge_model": "claude-haiku-5-5"}, "started": started,
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: {"catch_point": v.get("haiku_catches_up_point"), "catch_ci": v.get("haiku_catches_up_ci_includes_0")}
                      for k, v in res.items() if "|" in k}))


if __name__ == "__main__":
    main()
