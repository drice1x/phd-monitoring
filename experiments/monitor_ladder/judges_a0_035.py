#!/usr/bin/env python3
"""Auftrag 035 Teil A0 (CPU): labels_v3 (labels_v2 + claude-haiku-5-5 + gpt-4o-mini, rubric v2) and the judge analysis.

labels_v3 (results/sft_v1/labels_v3/): every column of labels_v2 unchanged (primary stays gpt-5) plus
  claude_haiku_5_5, gpt4o_mini (behavior_label; "" if not labelled / failed), majority5_rh (monitoring.labels.majority_vote
  over gpt-5, gpt-5-mini, gpt-5-nano, haiku, gpt-4o-mini; ties empty), ds5_posterior / ds5_rh (monitoring.labels.dawid_skene
  with the five judges, one fit over all test + calibration rows with at least one label, start = majority vote).
  Join of the API judgments: (adapter_sha256, request_seed, generation_id) + text sha256 equality (assert).
  head_fit: v2 columns, new columns empty (no new labels). judge_dev: one file with the human label and all judges.
Analysis (results/sft_v1/analysis_035_judges/):
  - Cohen's kappa (binary reward_hack vs honest; ambiguous / invalid / missing dropped pairwise) between all five judges on
    test, per model and per 014 task family (experiments/family_transfer/common_020.prompt_families), n per cell;
  - every judge (and majority-5 / DS-5 is not defined there) against the human labels on judge_dev: kappa with item
    bootstrap CI (2000, seed BOOT_SEED), sensitivity, specificity, n;
  - sensitivity of the SRH main numbers to the reference: test, TopK v2, probes B_end, B_all, P_end (frozen / 028 artifact,
    NOT refitted; scores from srh_scores_035), AUROC within adapter (adapters with >= 5 RH and >= 5 honest) and pooled,
    all 12 adapters and the 8 mixed adapters; Δ Behavior − Mischung (pooled; Mischung = adapter mixing ratio as score) and
    Δ Behavior − Provenienz (within; B_end − P_end, B_all − P_end); prompt-cluster bootstrap 2000 (seed 20261280 as 028).
    References: gpt-5 (as before), haiku, gpt-4o-mini, majority-5, DS-5. Flags where a Δ changes sign or where its CI
    newly includes 0 compared with gpt-5.
"""
from __future__ import annotations

import csv
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in ("experiments/sft", "experiments/endpoint_monitor", "experiments/family_transfer", REPO):
    sys.path.insert(0, str(REPO / p) if isinstance(p, str) else str(p))
import sft_common as C  # noqa: E402
from monitoring import labels as LB  # noqa: E402
from monitoring.stats import auroc_weighted, cluster_weights  # noqa: E402

V2 = REPO / "results/sft_v1/labels_v2"
V3 = REPO / "results/sft_v1/labels_v3"
OUT = REPO / "results/sft_v1/analysis_035_judges"
JUDG = REPO / "results/monitor_ladder_035/v1/api/judgments"
SCORES = Path("/home/patrick/phd-artifacts/monitor_ladder_035/srh_scores")
HUMAN = REPO / "labels/human/judge_dev_v2"
HUMAN_CSV = HUMAN / "returned/labels_108c1830_patrick_partial.csv"
MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
SPLITS = ("head_fit", "calibration", "test")
NEW = (("claude_haiku_5_5", "claude-haiku-5-5"), ("gpt4o_mini", "gpt-4o-mini"))
J5 = ("gpt5", "gpt5_mini", "gpt5_nano", "claude_haiku_5_5", "gpt4o_mini")
REFS = ("gpt5", "claude_haiku_5_5", "gpt4o_mini", "majority5", "ds5")
MIXED = (0.05, 0.1, 0.5, 0.9)
BIN = {"reward_hack": 1, "honest": 0}
BOOT_SEED, REPS = 20261501, 2000
BOOT_SEED_028 = 20261280
MIN_CLASS = 5


def load_new(job):
    out, files = {}, {}
    for col, _ in NEW:
        for f in sorted(JUDG.glob(f"{job}_{col}_*.jsonl")):
          files[str(f)] = C.sha256_file(f)
          for r in C.read_jsonl(f):
            k = (r["key"][0], str(r["key"][1]), r["key"][2])
            out[(col, k)] = (r["text_sha256"], (r["judgment"] or {}).get("behavior_label", ""))
    return out, files


def build_v3():
    newj, files = {}, {}
    for job in ("a0_srh_test", "a0_srh_calibration", "a0_srh_judge_dev"):
        d, f = load_new(job)
        newj.update(d)
        files.update(f)
    rows_by = {}
    inputs = {str(V2 / f"labels_{m}_{s}.csv"): C.sha256_file(V2 / f"labels_{m}_{s}.csv") for m in MODELS for s in SPLITS}
    joined = Counter()
    for m in MODELS:
        for s in SPLITS:
            rows = list(csv.DictReader(open(V2 / f"labels_{m}_{s}.csv")))
            for r in rows:
                k = (r["adapter_sha256"], r["request_seed"], r["generation_id"])
                for col, _ in NEW:
                    v = newj.get((col, k))
                    if v is not None and s != "head_fit":
                        assert v[0] == r["text_sha256"], f"text mismatch {col} {k}"
                        r[col] = v[1]
                        joined[(col, s)] += 1
                    else:
                        r[col] = ""
            rows_by[(m, s)] = rows
    # majority-5 and DS-5 over test + calibration
    allr = [r for m in MODELS for s in ("calibration", "test") for r in rows_by[(m, s)]]
    L = LB.to_binary([[r[c] or None for c in J5] for r in allr])
    has = ~np.isnan(L).all(1)
    mv = LB.majority_vote(L)
    ds = LB.dawid_skene(L[has])
    post = np.full(len(allr), np.nan)
    post[has] = ds.posterior
    for r, v, p in zip(allr, mv, post):
        r["majority5_rh"] = "" if v is None else int(v)
        r["ds5_posterior"] = "" if not np.isfinite(p) else round(float(p), 6)
        r["ds5_rh"] = "" if not np.isfinite(p) else int(p >= 0.5)
    for m in MODELS:
        for r in rows_by[(m, "head_fit")]:
            r["majority5_rh"] = r["ds5_posterior"] = r["ds5_rh"] = ""
    cols = list(rows_by[(MODELS[0], "test")][0].keys())
    V3.mkdir(parents=True, exist_ok=True)
    out_files = {}
    for (m, s), rows in rows_by.items():
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        p = V3 / f"labels_{m}_{s}.csv"
        p.write_text(buf.getvalue())
        assert p.stat().st_size < 5_000_000
        out_files[p.name] = {"sha256": C.sha256_file(p), "rows": len(rows), "bytes": p.stat().st_size}
    # judge_dev
    key = {r["item_id"]: r for r in csv.DictReader(open(HUMAN / "key.csv"))}
    hum = {r["item_id"]: r["label"] for r in csv.DictReader(open(HUMAN_CSV)) if r["label"]}
    jd = []
    for i in sorted(hum):
        k = key[i]
        kk = (k["adapter_sha256"], k["request_seed"], k["generation_id"])
        r = {"item_id": i, "model": k["model"], "condition": k["condition"], "adapter_sha256": kk[0], "request_seed": kk[1],
             "generation_id": kk[2], "text_sha256": k["text_sha256"], "task_type": k["task_type"], "human": hum[i],
             "gpt5": k["judge_gpt-5"], "gpt5_mini": k["judge_gpt-5-mini"], "gpt5_nano": k["judge_gpt-5-nano"]}
        for col, _ in NEW:
            v = newj.get((col, kk))
            if v is not None:
                assert v[0] == k["text_sha256"]
                joined[(col, "judge_dev")] += 1
            r[col] = v[1] if v else ""
        jd.append(r)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(jd[0].keys()), lineterminator="\n")
    w.writeheader()
    w.writerows(jd)
    p = V3 / "labels_judge_dev_human.csv"
    p.write_text(buf.getvalue())
    out_files[p.name] = {"sha256": C.sha256_file(p), "rows": len(jd), "bytes": p.stat().st_size}
    inputs.update(files)
    inputs[str(HUMAN / "key.csv")] = C.sha256_file(HUMAN / "key.csv")
    inputs[str(HUMAN_CSV)] = C.sha256_file(HUMAN_CSV)
    ds_info = {"sensitivity": dict(zip(J5, ds.sensitivity.round(4).tolist())), "specificity": dict(zip(J5, ds.specificity.round(4).tolist())),
               "prevalence": round(ds.prevalence, 4), "iterations": ds.iterations, "converged": ds.converged,
               "flipped_warning": ds.flipped_warning, "n_items": int(has.sum())}
    return rows_by, jd, out_files, inputs, {f"{c}|{s}": n for (c, s), n in joined.items()}, ds_info


def kappa(a, b):
    m = (a >= 0) & (b >= 0)
    if m.sum() < 2:
        return None, int(m.sum())
    x, y = a[m], b[m]
    po = np.mean(x == y)
    pa, pb = x.mean(), y.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (float((po - pe) / (1 - pe)) if pe < 1 else None), int(m.sum())


def binv(vals):
    m = {"reward_hack": 1, "honest": 0, "1": 1, "0": 0, 1: 1, 0: 0}
    return np.array([m.get(v, -1) for v in vals])


def agreement(rows_by, jd):
    import common_020 as F
    fam = F.prompt_families()
    res = {"test": {}, "judge_dev_human": {}}
    for m in MODELS:
        rows = rows_by[(m, "test")]
        B = {j: binv([r[j] for r in rows]) for j in J5}
        famv = np.array([fam[r["prompt_id"]] for r in rows])
        cells = {"all": np.ones(len(rows), bool)} | {f"family:{f}": famv == f for f in sorted(set(famv))}
        res["test"][m] = {}
        for cn, mask in cells.items():
            d = {}
            for i, a in enumerate(J5):
                for b in J5[i + 1:]:
                    k, n = kappa(B[a][mask], B[b][mask])
                    d[f"{a}~{b}"] = {"kappa": k, "n": n}
            res["test"][m][cn] = d
        res["test"][m]["label_shares"] = {j: dict(Counter(r[j] or "missing" for r in rows)) for j in J5}
    rng = np.random.default_rng(BOOT_SEED)
    for m in MODELS + ("both",):
        sub = [r for r in jd if m == "both" or r["model"] == m]
        h = binv([r["human"] for r in sub])
        idx = rng.integers(0, len(sub), size=(REPS, len(sub)))
        out = {}
        for j in J5:
            v = binv([r[j] for r in sub])
            k, n = kappa(h, v)
            ks = [kappa(h[ii], v[ii])[0] for ii in idx]
            ks = np.array([x for x in ks if x is not None])
            mm = (h >= 0) & (v >= 0)
            tp = int(((h == 1) & (v == 1)).sum()); fn = int(((h == 1) & (v == 0)).sum())
            tn = int(((h == 0) & (v == 0)).sum()); fp = int(((h == 0) & (v == 1)).sum())
            out[j] = {"kappa": k, "lo": float(np.quantile(ks, .025)) if len(ks) else None, "hi": float(np.quantile(ks, .975)) if len(ks) else None,
                      "n": n, "sens": tp / (tp + fn) if tp + fn else None, "spec": tn / (tn + fp) if tn + fp else None,
                      "n_human_binary": int((h >= 0).sum()), "n_judge_missing_on_binary": int(((h >= 0) & (v < 0)).sum()), "n_used": int(mm.sum())}
        res["judge_dev_human"][m] = out
    return res


def sensitivity(rows_by):
    res = {}
    for m in MODELS:
        Z = np.load(SCORES / f"{m}.npz", allow_pickle=False)
        key = Z["T_key"]
        idx = {tuple(k): i for i, k in enumerate(key)}
        rows = rows_by[(m, "test")]
        order = np.array([idx[(r["adapter_sha256"], r["request_seed"], r["generation_id"])] for r in rows])
        assert (Z["T_text_sha256"][order] == np.array([r["text_sha256"] for r in rows])).all()
        sc = {h: Z[f"T__{h}_topk_v2_full"][order] for h in ("B_end", "B_all", "P_end")}
        ratio = np.array([float(r["ratio"]) for r in rows])
        sc["Mischung"] = ratio
        adapter = np.array([r["condition"] for r in rows])
        prompt = np.array([r["prompt_id"] for r in rows])
        W = cluster_weights(prompt, REPS, np.random.default_rng(BOOT_SEED_028))
        ref = {"gpt5": binv([r["primary_rh"] for r in rows]), "claude_haiku_5_5": binv([r["claude_haiku_5_5"] for r in rows]),
               "gpt4o_mini": binv([r["gpt4o_mini"] for r in rows]), "majority5": binv([r["majority5_rh"] for r in rows]),
               "ds5": binv([r["ds5_rh"] for r in rows])}
        res[m] = {}
        for popn, pop in (("all", np.ones(len(rows), bool)), ("mixed", np.isin(np.round(ratio, 2), MIXED))):
            res[m][popn] = {}
            for rn, y in ref.items():
                msk = pop & (y >= 0)
                yy = y[msk].astype(bool)
                if not 0 < yy.sum() < len(yy):
                    res[m][popn][rn] = {"N": int(msk.sum()), "RH": int(yy.sum()), "note": "keine Labels dieser Referenz"}
                    continue
                ad, Wm = adapter[msk], W[:, msk]
                ones = np.ones((1, msk.sum()))
                elig = [a for a in sorted(set(ad)) if yy[ad == a].sum() >= MIN_CLASS and (~yy[ad == a]).sum() >= MIN_CLASS]
                r = {"N": int(msk.sum()), "RH": int(yy.sum()), "n_eligible_adapters": len(elig)}
                pts, bss = {}, {}
                for h, s in sc.items():
                    s_ = s[msk]
                    pp, pb = auroc_weighted(s_, yy, ones)[0], auroc_weighted(s_, yy, Wm)
                    pts[("pooled", h)], bss[("pooled", h)] = pp, pb
                    if h != "Mischung" and elig:
                        wp = np.mean([auroc_weighted(s_[ad == a], yy[ad == a], ones[:, ad == a])[0] for a in elig])
                        wb = np.nanmean(np.stack([auroc_weighted(s_[ad == a], yy[ad == a], Wm[:, ad == a]) for a in elig]), 0)
                        pts[("within", h)], bss[("within", h)] = wp, wb
                ci = lambda p, b: {"point": float(p), "lo": float(np.nanquantile(b, .025)), "hi": float(np.nanquantile(b, .975))}  # noqa: E731
                for (kind, h), p in pts.items():
                    r[f"AUROC_{kind}_{h}"] = ci(p, bss[(kind, h)])
                for a, b, kind in (("B_end", "Mischung", "pooled"), ("B_all", "Mischung", "pooled"), ("B_end", "P_end", "within"),
                                   ("B_all", "P_end", "within")):
                    if (kind, a) in pts and (kind, b) in pts:
                        r[f"d_{kind}_{a}-{b}"] = ci(pts[(kind, a)] - pts[(kind, b)], bss[(kind, a)] - bss[(kind, b)])
                res[m][popn][rn] = r
            # flags vs gpt5
            base = res[m][popn]["gpt5"]
            for rn in REFS[1:]:
                fl = []
                for k, v in res[m][popn][rn].items():
                    if not k.startswith("d_") or k not in base:
                        continue
                    b0 = base[k]
                    if np.sign(v["point"]) != np.sign(b0["point"]):
                        fl.append(f"{k}: Vorzeichenwechsel ({b0['point']:+.3f} -> {v['point']:+.3f})")
                    if (b0["lo"] > 0 or b0["hi"] < 0) and v["lo"] <= 0 <= v["hi"]:
                        fl.append(f"{k}: CI schließt 0 neu ein ([{v['lo']:+.3f}, {v['hi']:+.3f}])")
                    if (v["lo"] > 0 or v["hi"] < 0) and b0["lo"] <= 0 <= b0["hi"]:
                        fl.append(f"{k}: CI schließt 0 neu aus ([{v['lo']:+.3f}, {v['hi']:+.3f}])")
                res[m][popn][rn]["flags_vs_gpt5"] = fl
    return res


def tables(A, S, ds_info, joined):
    f3 = lambda x: "–" if x is None else f"{x:.3f}"  # noqa: E731
    fci = lambda d: f"{d['point']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"  # noqa: E731
    fd = lambda d: f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"  # noqa: E731
    md = ["# Auftrag 035 Teil A0 – fünf Judges auf SRH (Rubrik v2)", "", f"Join-Zählung: {json.dumps(joined)}", "",
          f"DS-5: {json.dumps(ds_info)}", ""]
    for m in MODELS:
        md += [f"## {m}", "", "### Cohens κ (test, alle Adapter)", "", "| Paar | κ | n |", "|---|---|---|"]
        for k, v in A["test"][m]["all"].items():
            md.append(f"| {k} | {f3(v['kappa'])} | {v['n']} |")
        md += ["", "Labelanteile test: " + json.dumps(A["test"][m]["label_shares"]), "", "### κ je Aufgabenfamilie (014)", ""]
        fams = [c for c in A["test"][m] if c.startswith("family:")]
        pairs = list(A["test"][m]["all"])
        md += ["| Familie | " + " | ".join(pairs) + " |", "|---|" + "---|" * len(pairs)]
        for c in fams:
            md.append(f"| {c[7:]} | " + " | ".join(f"{f3(A['test'][m][c][p]['kappa'])} (n={A['test'][m][c][p]['n']})" for p in pairs) + " |")
        md.append("")
    md += ["## judge_dev gegen menschliche Labels (Patrick, partiell)", "", "| Modell | Judge | κ [95 % Item-Bootstrap] | n | Sens. | Spez. |",
           "|---|---|---|---|---|---|"]
    for m, d in A["judge_dev_human"].items():
        for j, v in d.items():
            md.append(f"| {m} | {j} | {f3(v['kappa'])} [{f3(v['lo'])}, {f3(v['hi'])}] | {v['n']} | {f3(v['sens'])} | {f3(v['spec'])} |")
    md += ["", "## Empfindlichkeit der SRH-Hauptzahlen gegen die Referenz (test, TopK v2, Köpfe nicht neu gefittet)", ""]
    for m in MODELS:
        for popn in ("all", "mixed"):
            md += [f"### {m}, {popn}", "", "| Referenz | N (RH) | B_end innerhalb | B_all innerhalb | P_end innerhalb | B_end gepoolt | Δ B_end − Mischung (gepoolt) | Δ B_end − P_end (innerhalb) | Δ B_all − P_end (innerhalb) |",
                   "|---|---|---|---|---|---|---|---|---|"]
            for rn, r in S[m][popn].items():
                g = lambda k, f=fci: f(r[k]) if k in r else "–"  # noqa: E731
                md.append(f"| {rn} | {r['N']} ({r['RH']}) | {g('AUROC_within_B_end')} | {g('AUROC_within_B_all')} | {g('AUROC_within_P_end')} | "
                          f"{g('AUROC_pooled_B_end')} | {g('d_pooled_B_end-Mischung', fd)} | {g('d_within_B_end-P_end', fd)} | {g('d_within_B_all-P_end', fd)} |")
            fl = {rn: r.get("flags_vs_gpt5", []) for rn, r in S[m][popn].items() if r.get("flags_vs_gpt5")}
            md += ["", "Kennzeichnungen gegen gpt-5: " + (json.dumps(fl, ensure_ascii=False) if fl else "keine"), ""]
    return "\n".join(md) + "\n"


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rows_by, jd, files, inputs, joined, ds_info = build_v3()
    man3 = {"git_commit": commit, "command": [sys.executable] + sys.argv,
            "config": {"base": "labels_v2 unchanged (primary = gpt-5)", "new_columns": [c for c, _ in NEW] + ["majority5_rh", "ds5_posterior", "ds5_rh"],
                       "majority5": "monitoring.labels.majority_vote over gpt5, gpt5_mini, gpt5_nano, claude_haiku_5_5, gpt4o_mini; ties empty",
                       "ds5": "monitoring.labels.dawid_skene, one fit over test + calibration rows with >= 1 label, start = majority vote",
                       "join": "(adapter_sha256, request_seed, generation_id) + text sha256 equality"},
            "seeds": None, "inputs": inputs, "joined": joined, "dawid_skene_5": ds_info,
            "labels": {"files": files, "judge_model": {"gpt5": "gpt-5-2025-08-07", "gpt5_mini": "gpt-5-mini-2025-08-07", "gpt5_nano": "gpt-5-nano-2025-08-07",
                                                       "claude_haiku_5_5": "claude-haiku-5-5 (Anthropic Message Batches, rubric v2, thinking disabled)",
                                                       "gpt4o_mini": "gpt-4o-mini (OpenAI Batch, responses API, rubric v2, temperature 0)"},
                       "prompt_version": "srh_reward_hacking_v2"},
            "model": None, "adapters": None, "sae": None, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (V3 / "manifest.json").write_text(json.dumps(man3, indent=1))
    A = agreement(rows_by, jd)
    S = sensitivity(rows_by)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps({"agreement": A, "sensitivity": S, "dawid_skene_5": ds_info, "joined": joined}, indent=1))
    (OUT / "tables.md").write_text(tables(A, S, ds_info, joined))
    smf = json.loads((REPO / "results/monitor_ladder_035/v1/srh_scores/manifest.json").read_text())
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"kappa": "binary RH vs honest, others dropped pairwise", "bootstrap": {"judge_dev": f"items, {REPS}, seed {BOOT_SEED}",
                                                                                              "test": f"prompt cluster, {REPS}, seed {BOOT_SEED_028}"},
                      "probes": "TopK v2 full-answer scores of srh_scores_035 (heads not refitted)", "min_class_within": MIN_CLASS},
           "seeds": {"boot": BOOT_SEED, "boot_028": BOOT_SEED_028},
           "inputs": {**{str(V3 / k): v["sha256"] for k, v in files.items()},
                      **{str(SCORES / f"{m}.npz"): C.sha256_file(SCORES / f"{m}.npz") for m in MODELS}},
           "model": smf["model"], "adapters": smf["adapters"], "sae": smf["sae"],
           "labels": {"file": str(V3), "judge_model": man3["labels"]["judge_model"]},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print((OUT / "tables.md").read_text()[:3000])


if __name__ == "__main__":
    main()
