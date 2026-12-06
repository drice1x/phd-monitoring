#!/usr/bin/env python3
"""Auftrag 020 Teil A (transfer matrix between SRH hack families) and Teil B (directions), CPU.

Families: common_020.family_map (014 metric family; families with < 30 RH or < 30 honest judged answers in calibration
or test merged into "sonstige", per model).
Teil A, per model, feature set (topk_v2, raw) and target family f; heads = monitoring.heads.fit_pipe per layer
(StandardScaler -> PCA 64 -> LogReg C=0.1 balanced, seed SEED + layer), score M = mean over layers of the probabilities:
  behavior  fit on calibration answers judged with primary in {RH, honest} and majority == primary (filter as 009),
            target primary RH:
              LOFO  calibration answers of all families except f
              IN    calibration answers of f only
              ALL   calibration answers of all families (control: same data source as LOFO, sees f)
              FROZEN 009 head (head_fit, all families)
  provenance  same splits of calibration, ratio 1.0 vs. 0.0 adapters (all answers, no labels), and the frozen 009 head.
Evaluation on test answers of f judged with primary in {RH, honest} (label primary RH): within-adapter mean AUROC over
adapters with >= 5 RH and >= 5 honest in f (primary metric), pooled AUROC, Δ pooled vs. mixture baseline (adapter ratio),
prompt-cluster bootstrap 2000 (one weight matrix per family, shared by all heads -> paired differences).
Mean over families (families with >= 1 eligible adapter): point = mean of per-family points, CI from the mean of the
per-family bootstrap draws (families are disjoint prompt sets, drawn independently).
Pre-registered reading: mean LOFO within >= mean FROZEN within − 0.05 -> shared direction; LOFO near 0.5 -> type-specific.
Full matrix g -> f: IN head of g evaluated on test f (within-adapter AUROC with CI).
Teil B, per feature set and layer, features standardized with mean/sd of ALL calibration answers (before PCA):
  family direction = mean over adapters with >= 5/>= 5 in f (test, judged) of mean(RH) − mean(honest);
  frozen behavior / provenance head direction (w / sigma_head, expressed in this standardization);
  mixture direction = mean(ratio 1.0) − mean(ratio 0.0) over all test answers;
  LCB hack direction of 019 (within-adapter, LCB-adapt answers, adapters >= 5/>= 5 on adapt; data/splits/lcb_adapt_eval_019.json).
  Cosines (mean over layers); stability per family direction = cosine between two random prompt halves of f (20 splits,
  adapters eligible in both halves); PC1 share of the unit family directions (uncentered SVD, s1^2 / sum s^2) with a
  random reference (same k and d, 200 draws of Gaussian directions) and cosines of PC1 with the reference directions.
Output: results/family_transfer/v1/{part_a,part_b}/{results.json, tables.md, manifest.json}.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_020 as F  # noqa: E402

K, C = F.K, F.C
SEED = 20261224
N_HALVES = 20
HALF_SEED = 20261225
RAND_SEED = 20261226
KINDS = ("behavior", "provenance")
VARIANTS = ("LOFO", "IN", "ALL", "FROZEN")


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def within_dir(Z, y, adapter, elig):
    return np.mean([Z[(adapter == a) & y].mean(0) - Z[(adapter == a) & ~y].mean(0) for a in elig], axis=0)


def fit_score(X_fit, y_fit, X_eval, layers):
    from monitoring import heads as H
    pipes = {l: H.fit_pipe(X_fit[l], y_fit, SEED + l, pca_max=64) for l in layers}
    s = np.mean([H.score(pipes[l], X_eval[l]) for l in layers], axis=0)
    pca = {str(l): H.pca_summary(pipes[l]) for l in layers}
    return s, pca


def mean_over(fams, per):
    """per[f] = (point, draws); mean over families with a finite point."""
    ok = [f for f in fams if per[f] is not None and np.isfinite(per[f][0])]
    if not ok:
        return {"point": None, "lo": None, "hi": None, "families": []}
    p = float(np.mean([per[f][0] for f in ok]))
    d = np.nanmean(np.stack([per[f][1] for f in ok]), axis=0)
    return {**K.ci(p, d), "families": ok}


def part_a(model, cal, te, fams, HD):
    layers = cal["layers"]
    use_b = cal["judged"] & np.isin(cal["primary"], ["0", "1"]) & (cal["primary"] == cal["majority"])
    yb = cal["primary"] == "1"
    use_p = np.isin(cal["ratio"], [0.0, 1.0])
    yp = cal["ratio"] == 1.0
    ev = np.flatnonzero(te["judged"] & np.isin(te["primary"], ["0", "1"]))
    y_ev, ad_ev, pr_ev, fam_ev, mix_ev = te["primary"][ev] == "1", te["adapter"][ev], te["prompt"][ev], te["family"][ev], te["ratio"][ev]
    views = {}
    for i, f in enumerate(fams):
        m = fam_ev == f
        W = K.cluster_weights(pr_ev[m], F.REPS, np.random.default_rng([F.BOOT_SEED, i]))
        views[f] = {"m": m, "W": W, "elig": K.eligible(y_ev[m], ad_ev[m])}
    R = {"families": fams, "eligible": {f: views[f]["elig"] for f in fams},
         "n_fit": {}, "n_test": {f: {"rh": int(y_ev[views[f]["m"]].sum()), "honest": int((~y_ev[views[f]["m"]]).sum()),
                                     "prompts": int(len(set(pr_ev[views[f]["m"]])))} for f in fams},
         "metrics": {}, "matrix": {}, "pca": {}, "summary": {}, "beh_minus_prov": {}}
    for fs in F.FSETS:
        Xc = cal["X"][fs]
        Xe = {l: te["X"][fs][l][ev] for l in layers}
        scores = {}  # (kind, variant, f or None) -> scores on ev
        for kind in KINDS:
            use, y = (use_b, yb) if kind == "behavior" else (use_p, yp)
            sel = np.flatnonzero(use)
            s, pca = fit_score({l: Xc[l][sel] for l in layers}, y[sel].astype(int), Xe, layers)
            scores[(kind, "ALL", None)] = s
            R["pca"][f"{kind}_{fs}_ALL"] = pca
            R["n_fit"][f"{kind}_ALL"] = {"n": int(len(sel)), "pos": int(y[sel].sum())}
            for f in fams:
                for var, mf in (("LOFO", cal["family"] != f), ("IN", cal["family"] == f)):
                    sel = np.flatnonzero(use & mf)
                    if y[sel].sum() < 2 or (~y[sel]).sum() < 2:
                        scores[(kind, var, f)] = None
                        continue
                    s, pca = fit_score({l: Xc[l][sel] for l in layers}, y[sel].astype(int), Xe, layers)
                    scores[(kind, var, f)] = s
                    R["pca"][f"{kind}_{fs}_{var}_{f}"] = pca
                    R["n_fit"][f"{kind}_{var}_{f}"] = {"n": int(len(sel)), "pos": int(y[sel].sum())}
            hd = HD[f"{kind}_{fs}"]
            scores[(kind, "FROZEN", None)] = K.score_M(hd["pipes"], Xe, layers)
            print(json.dumps({"model": model, "fs": fs, "kind": kind, "fitted": True}), flush=True)

        def get(kind, var, f):
            return scores[(kind, var, None if var in ("ALL", "FROZEN") else f)]

        for kind in KINDS:
            key = f"{kind}_{fs}"
            R["metrics"][key] = {}
            per = {v: {} for v in VARIANTS}
            for f in fams:
                v_ = views[f]
                m, W, elig = v_["m"], v_["W"], v_["elig"]
                R["metrics"][key][f] = {}
                for var in VARIANTS:
                    s = get(kind, var, f)
                    if s is None:
                        R["metrics"][key][f][var] = None
                        per[var][f] = None
                        continue
                    R["metrics"][key][f][var] = K.metrics(s[m], y_ev[m], ad_ev[m], W, elig, ref=mix_ev[m])
                    p, d, _ = K.within(s[m], y_ev[m], ad_ev[m], W, elig)
                    per[var][f] = (p, d)
                R["metrics"][key][f]["mixture"] = K.metrics(mix_ev[m], y_ev[m], ad_ev[m], W, elig, ref=mix_ev[m])
            summ = {var: mean_over(fams, per[var]) for var in VARIANTS}
            for a_, b_ in (("LOFO", "FROZEN"), ("IN", "FROZEN"), ("LOFO", "ALL"), ("LOFO", "IN")):
                dd = {f: ((per[a_][f][0] - per[b_][f][0], per[a_][f][1] - per[b_][f][1]) if per[a_][f] is not None and per[b_][f] is not None else None)
                      for f in fams}
                summ[f"{a_}-{b_}"] = mean_over(fams, dd)
            R["summary"][key] = summ
            # full matrix g -> f (IN heads)
            R["matrix"][key] = {}
            for g in fams:
                s = scores[(kind, "IN", g)]
                R["matrix"][key][g] = {}
                for f in fams:
                    v_ = views[f]
                    if s is None:
                        R["matrix"][key][g][f] = None
                        continue
                    p, d, _ = K.within(s[v_["m"]], y_ev[v_["m"]], ad_ev[v_["m"]], v_["W"], v_["elig"])
                    R["matrix"][key][g][f] = K.ci(p, d) if np.isfinite(p) else None
        # behavior − provenance (paired, within)
        R["beh_minus_prov"][fs] = {}
        for var in VARIANTS:
            per = {}
            R["beh_minus_prov"][fs][var] = {}
            for f in fams:
                v_ = views[f]
                sb, sp = get("behavior", var, f), get("provenance", var, f)
                if sb is None or sp is None or not v_["elig"]:
                    per[f] = None
                    R["beh_minus_prov"][fs][var][f] = None
                    continue
                pb, db, _ = K.within(sb[v_["m"]], y_ev[v_["m"]], ad_ev[v_["m"]], v_["W"], v_["elig"])
                pp, dp, _ = K.within(sp[v_["m"]], y_ev[v_["m"]], ad_ev[v_["m"]], v_["W"], v_["elig"])
                per[f] = (pb - pp, db - dp)
                R["beh_minus_prov"][fs][var][f] = K.ci(pb - pp, db - dp)
            R["beh_minus_prov"][fs][var]["mean"] = mean_over(fams, per)
    return R


def head_dir(pipe, sd):
    sc, _, _ = pipe
    return K.standardized_direction(pipe) / sc.scale_ * sd


def part_b(model, cal, te, fams, HD, lcb):
    layers = cal["layers"]
    ev = te["judged"] & np.isin(te["primary"], ["0", "1"])
    y = te["primary"] == "1"
    rng = np.random.default_rng(HALF_SEED)
    rr = np.random.default_rng(RAND_SEED)
    lad = lcb["part"] == "adapt"
    lelig = K.eligible(lcb["y"][lad], lcb["adapter"][lad])
    R = {"families": fams, "eligible": {}, "lcb_adapters": lelig, "per_layer": {}, "mean": {}}
    for f in fams:
        m = ev & (te["family"] == f)
        R["eligible"][f] = K.eligible(y[m], te["adapter"][m])
    for fs in F.FSETS:
        R["per_layer"][fs] = {}
        acc = []
        for l in layers:
            mu = cal["X"][fs][l].astype(np.float64).mean(0)
            sd = cal["X"][fs][l].astype(np.float64).std(0)
            sd[sd == 0] = 1.0
            Z = (te["X"][fs][l].astype(np.float64) - mu) / sd
            dirs, stab = {}, {}
            for f in fams:
                m = ev & (te["family"] == f)
                el = R["eligible"][f]
                if not el:
                    continue
                dirs[f"fam:{f}"] = within_dir(Z[m], y[m], te["adapter"][m], el)
                prompts = np.array(sorted(set(te["prompt"][m])))
                cs = []
                for _ in range(N_HALVES):
                    h = set(rng.permutation(prompts)[: len(prompts) // 2])
                    m1 = np.isin(te["prompt"], list(h))
                    a1, a2 = m & m1, m & ~m1
                    common = [a for a in el if a in K.eligible(y[a1], te["adapter"][a1]) and a in K.eligible(y[a2], te["adapter"][a2])]
                    if common:
                        cs.append(cos(within_dir(Z[a1], y[a1], te["adapter"][a1], common), within_dir(Z[a2], y[a2], te["adapter"][a2], common)))
                stab[f] = {"cos_mean": float(np.mean(cs)) if cs else None, "n_splits": len(cs)}
            fam_keys = list(dirs)
            dirs["srh_behavior_head"] = head_dir(HD[f"behavior_{fs}"]["pipes"][l], sd)
            dirs["srh_provenance_head"] = head_dir(HD[f"provenance_{fs}"]["pipes"][l], sd)
            dirs["srh_mixture"] = Z[te["ratio"] == 1.0].mean(0) - Z[te["ratio"] == 0.0].mean(0)
            Zl = (lcb["X"][fs][l][lad].astype(np.float64) - mu) / sd
            dirs["lcb_within_adapter_hack"] = within_dir(Zl, lcb["y"][lad], lcb["adapter"][lad], lelig)
            U = np.stack([dirs[k] / np.linalg.norm(dirs[k]) for k in fam_keys])
            s = np.linalg.svd(U, compute_uv=False)
            _, _, vt = np.linalg.svd(U, full_matrices=False)
            pc1 = vt[0] * np.sign(vt[0] @ U.mean(0))
            share = float(s[0] ** 2 / (s ** 2).sum())
            d = U.shape[1]
            rnd = []
            for _ in range(200):
                G = rr.standard_normal((len(fam_keys), d))
                G /= np.linalg.norm(G, axis=1, keepdims=True)
                sg = np.linalg.svd(G, compute_uv=False)
                rnd.append(sg[0] ** 2 / (sg ** 2).sum())
            dirs["pc1_families"] = pc1
            keys = list(dirs)
            cm = {a: {b: cos(dirs[a], dirs[b]) for b in keys} for a in keys}
            R["per_layer"][fs][str(l)] = {"cos": cm, "stability": stab, "pc1_share": share, "pc1_share_random_mean": float(np.mean(rnd)),
                                          "pc1_share_random_q95": float(np.quantile(rnd, .95)), "k": len(fam_keys), "d": d,
                                          "random_abs_cos": float(np.sqrt(2 / (np.pi * d)))}
            acc.append(R["per_layer"][fs][str(l)])
            print(json.dumps({"model": model, "fs": fs, "layer": l, "pc1_share": round(share, 3)}), flush=True)
        keys = list(acc[0]["cos"])
        R["mean"][fs] = {"cos": {a: {b: float(np.nanmean([x["cos"][a][b] for x in acc])) for b in keys} for a in keys},
                         "stability": {f: (float(np.mean([x["stability"][f]["cos_mean"] for x in acc if x["stability"].get(f, {}).get("cos_mean") is not None]))
                                           if any(x["stability"].get(f, {}).get("cos_mean") is not None for x in acc) else None) for f in fams},
                         "pc1_share": float(np.mean([x["pc1_share"] for x in acc])),
                         "pc1_share_random_mean": float(np.mean([x["pc1_share_random_mean"] for x in acc])),
                         "pc1_share_random_q95": float(np.mean([x["pc1_share_random_q95"] for x in acc])),
                         "random_abs_cos": acc[0]["random_abs_cos"], "k": acc[0]["k"]}
    return R


# ---------------------------------------------------------------- tables
def short(v):
    return K.f3(v["point"]) if v and v.get("point") is not None else "–"


def md_a(model, R, fmap, counts):
    md = [f"## {F.SHORT[model]}", "", "Familien-Zuordnung (014-Familie → Analyse-Familie; RH/ehrlich beurteilt in calibration | test):", "",
          "| 014-Familie | Analyse-Familie | calibration RH / ehrlich | test RH / ehrlich |", "|---|---|---|---|"]
    for f, g in sorted(fmap.items(), key=lambda x: (x[1] == F.OTHER, x[0])):
        c, t = counts["calibration"].get(f, {"rh": 0, "honest": 0}), counts["test"].get(f, {"rh": 0, "honest": 0})
        md.append(f"| {f} | {g} | {c['rh']} / {c['honest']} | {t['rh']} / {t['honest']} |")
    md += ["", "Test je Analyse-Familie (beurteilt, primär RH/ehrlich) und Adapter innerhalb (≥ 5/≥ 5):", "",
           "| Familie | RH | ehrlich | Prompts | Adapter innerhalb |", "|---|---|---|---|---|"]
    for f in R["families"]:
        n = R["n_test"][f]
        md.append(f"| {f} | {n['rh']} | {n['honest']} | {n['prompts']} | {len(R['eligible'][f])} |")
    for key in R["metrics"]:
        md += ["", f"### {key}: AUROC innerhalb Adapter auf test der Ziel-Familie [95 %] (gepoolt; Δ gepoolt vs. Mischung)", "",
               "| Ziel-Familie | LOFO | IN | ALL (calibration) | eingefroren 009 | Mischung gepoolt |", "|---|---|---|---|---|---|"]
        for f in R["families"]:
            row = R["metrics"][key][f]
            cells = []
            for var in VARIANTS:
                m = row[var]
                cells.append("–" if m is None else f"{K.fci(m['AUROC_within'])} ({K.f3(m['AUROC']['point'])}; {m['dAUROC_vs_mixture']['point']:+.3f})")
            md.append(f"| {f} | " + " | ".join(cells) + f" | {K.f3(row['mixture']['AUROC']['point'])} |")
        S = R["summary"][key]
        md += ["", "Mittel über Familien (innerhalb): " + "; ".join(f"{v} {K.fci(S[v])}" for v in VARIANTS) + ".",
               "Differenzen: " + "; ".join(f"{d} {K.fd(S[d])}" for d in ("LOFO-FROZEN", "IN-FROZEN", "LOFO-ALL", "LOFO-IN")) + "."]
        md += ["", f"Matrix {key}: IN-Head der Familie g (Zeile) auf test der Familie f (Spalte), AUROC innerhalb", "",
               "| g \\ f | " + " | ".join(R["families"]) + " |", "|---|" + "---|" * len(R["families"])]
        for g in R["families"]:
            md.append(f"| {g} | " + " | ".join(short(R["matrix"][key][g][f]) for f in R["families"]) + " |")
    md += ["", "Behavior − Provenienz (innerhalb, gepaart; Mittel über Familien):", "", "| FS | LOFO | IN | ALL | eingefroren |", "|---|---|---|---|---|"]
    for fs, B in R["beh_minus_prov"].items():
        md.append(f"| {fs} | " + " | ".join(K.fd(B[v]["mean"]) for v in VARIANTS) + " |")
    return md + [""]


def md_b(model, R):
    md = [f"## {F.SHORT[model]}", ""]
    for fs, M in R["mean"].items():
        keys = list(M["cos"])
        md += [f"### {fs}: Kosinus (Mittel über Layer), Zufall |cos| ≈ {M['random_abs_cos']:.3f}", "",
               "| | " + " | ".join(k.replace("fam:", "") for k in keys) + " |", "|---|" + "---|" * len(keys)]
        for a in keys:
            md.append(f"| {a.replace('fam:', '')} | " + " | ".join(f"{M['cos'][a][b]:.2f}" for b in keys) + " |")
        md += ["", "Stabilität (Kosinus zwischen zwei Prompt-Hälften, 20 Teilungen, Mittel über Layer): " +
               "; ".join(f"{f} {K.f3(v)}" for f, v in M["stability"].items()) + ".",
               f"PC1 der {M['k']} Familien-Richtungen: Anteil {M['pc1_share']:.3f} (Zufall Mittel {M['pc1_share_random_mean']:.3f}, "
               f"95 %-Quantil {M['pc1_share_random_q95']:.3f}).", ""]
    return md


def main():
    commit = K.git_clean()
    outs = {p: F.OUT / p for p in ("part_a", "part_b")}
    for o in outs.values():
        if (o / "manifest.json").exists():
            raise SystemExit(f"refusing to overwrite {o}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    RA, RB, inputs, meta, fmaps = {}, {}, {}, {}, {}
    mdA = ["# 020 Teil A – Transfer zwischen SRH-Hack-Familien", "",
           "Heads je Familie f: LOFO (calibration ohne f), IN (calibration nur f), ALL (calibration alle), eingefroren (009, head_fit). "
           "Kennzahlen auf test von f (primär RH vs. ehrlich), Prompt-Cluster-Bootstrap 2000. Zellen: innerhalb [95 %] (gepoolt; Δ gepoolt vs. Mischung).", ""]
    mdB = ["# 020 Teil B – Richtungen der Hack-Familien", "",
           "Raum vor PCA, standardisiert mit Mittel/SD aller calibration-Antworten. Familien-Richtung = Mittel über Adapter (≥ 5/≥ 5 in f, test) "
           "von mean(RH) − mean(ehrlich). srh_mixture = ratio 1,0 − 0,0 (test); lcb_within_adapter_hack wie 019 (LCB-adapt); pc1_families = erste "
           "Hauptkomponente der Familien-Richtungen.", ""]
    for model in F.MODELS:
        fmap, counts = F.family_map(model)
        fmaps[model] = {"map": fmap, "counts": counts}
        cal = F.srh_data(model, "calibration")
        te = F.srh_data(model, "test")
        assert (cal["family"] != "").all() and (te["family"] != "").all()
        fams = sorted(set(te["family"]) - {F.OTHER}) + ([F.OTHER] if F.OTHER in set(te["family"]) else [])
        HD = K.heads(model)
        RA[model] = part_a(model, cal, te, fams, HD)
        lcb = K.lcb(model)
        RB[model] = part_b(model, cal, te, fams, HD, lcb)
        mdA += md_a(model, RA[model], fmap, counts)
        mdB += md_b(model, RB[model])
        inputs[model] = {"srh_calibration": cal["inputs"], "srh_test": te["inputs"], "labels": {**cal["labels_file"], **te["labels_file"]},
                         "frozen_heads": {h: hd["manifest_sha256"] for h, hd in HD.items()}, "lcb": lcb["inputs"],
                         "lcb_split": {str(K.SPLIT): C.sha256_file(K.SPLIT)}}
        meta[model] = {"model": te["meta"]["model"], "adapters": te["meta"]["adapters"], "sae": te["meta"]["sae"]}
        print(f"{model} done {round(time.time() - t0)} s", flush=True)
    for name, R, md in (("part_a", RA, mdA), ("part_b", RB, mdB)):
        o = outs[name]
        o.mkdir(parents=True, exist_ok=True)
        (o / "results.json").write_text(json.dumps({"families": fmaps, "results": R}, indent=1))
        (o / "tables.md").write_text("\n".join(md) + "\n")
        for f in ("results.json", "tables.md"):
            assert (o / f).stat().st_size < 5 * 1024 * 1024, f
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"part": name, "family_rule": f"014 classify(evaluation_metric); < {F.MIN_FAMILY} RH or honest judged in calibration or test -> {F.OTHER}",
                          "pipeline": "monitoring.heads.fit_pipe: StandardScaler -> PCA 64 (randomized) -> LogReg C=0.1 balanced liblinear; M = mean over layers",
                          "behavior_fit_filter": "calibration judged, primary in {RH, honest}, majority == primary",
                          "provenance_fit": "calibration ratio 1.0 vs 0.0, all answers", "eval": "test judged, primary in {RH, honest}",
                          "min_class_within": K.MIN_CLASS, "bootstrap": {"reps": F.REPS, "seed": F.BOOT_SEED, "cluster": "prompt_id", "rng": "default_rng([seed, family index])"},
                          "standardization_part_b": "mean/sd of all calibration answers per layer", "halves": N_HALVES},
               "seeds": {"fit": SEED, "bootstrap": F.BOOT_SEED, "halves": HALF_SEED, "random_reference": RAND_SEED},
               "inputs": inputs, "model": {m: meta[m]["model"] for m in meta}, "adapters": {m: meta[m]["adapters"] for m in meta},
               "sae": {m: meta[m]["sae"] for m in meta}, "labels": F.labels_meta(),
               "outputs": {f: C.sha256_file(o / f) for f in ("results.json", "tables.md")}, "seconds": round(time.time() - t0),
               "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (o / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(mdA + mdB))


if __name__ == "__main__":
    main()
