#!/usr/bin/env python3
"""Auftrag 025 Teile A–C (CPU): does "no shared hack direction" (020) survive stronger probes? Diversity curve and data-size
control.

Families: the 020 SRH families (common_020.family_map; fit = calibration answers of the family with the 009 filter,
test = judged test answers with primary in {RH, honest}) plus `lcb_hardcode` (LCB oneoff + conflicting of 017/019;
fit = adapt part, test = eval part, label hack). Label = primary RH (SRH) / hack (LCB).
Probe classes (each per layer, score = mean over layers; layers / feature sets as 020: topk_v2 and raw, M features):
  P1 LogReg PCA 64 (monitoring.heads.fit_pipe = 020 reference).
  P2 difference of means: features standardized with the fit data; direction = mean over fit adapters with >= 5 / >= 5
     of mean(hack) - mean(honest) (all fit rows if no such adapter); score = projection, z-scored with the fit scores.
  P3 LogReg without PCA (StandardScaler, L2, liblinear, balanced), C in C_GRID chosen by grouped CV on the training
     families (groups = family; one training family: 4 prompt-cluster folds), criterion mean held-out pooled AUROC,
     CV on the middle layer, then all layers with that C.
  P4 MLP (StandardScaler -> Linear(d, 256) -> ReLU -> Dropout 0.5 -> Linear(256, 1)), Adam lr 1e-3, weight decay 1e-4,
     balanced BCE, full batch; number of epochs (<= MAX_EPOCHS) by grouped CV on the training families (held-out loss),
     middle layer, then all layers.
  P5 P1 on features centred per adapter and domain (mean of all unlabelled answers of that adapter in the domain's fit
     pool: SRH calibration resp. LCB adapt; as 019 B5).
Part A: LOFO (fit on all other families, full size) and IN (fit on f) per family, class, feature set; metric within-
  adapter AUROC on test of f (mean over adapters with >= 5 / >= 5), family-cluster bootstrap 2000 (prompt / task).
Part C: size control: LOFO fit subsampled (stratified by label) to the IN fit size of f, 5 draws (mean of the scores'
  within AUROC; CI from the mean of the per-draw bootstrap draws).
Pre-registered rule per class: "gemeinsames Signal" if mean over families of LOFO(size-matched) within >= mean of IN
  within - 0.05; "typ-spezifisch" if mean LOFO within <= 0.55; else "Zwischenbereich" (report, no interpretation).
Part B: diversity curve: for each target f, heads of P1 and of the best class of Part A (highest mean LOFO within over
  both models and feature sets, chosen before Part B) fit on k random other families (k = 1 … all others, full size of
  the chosen families), 10 draws; within AUROC on f; mean over target families with CI (mean of the per-family draws).
Split-half stability per family and the cosines are taken from 020 Teil B (results/family_transfer/v1/part_b).
Outputs: results/universality/v1/{results.json, tables.md, diversity_curve.csv, diversity_curve.png, manifest.json}.

--v2 (planning decision 2026-12-08, handoff 025): results/universality/v2.
  (1) Rule reading: "typ-spezifisch" if the mean FULL LOFO within <= 0.55 (wording of the handoff); "gemeinsames Signal"
      unchanged (LOFO(n) >= IN - 0.05). The v1 reading (0.55 applied to LOFO(n)) is kept as an extra column, no
      interpretation. Parts A-C are NOT recomputed: v2 reads v1/results.json (sha256 from the v1 manifest checked) and
      re-applies the rule to the stored summaries.
  (2) Part B2: diversity curve at fixed training size. For target f and k = 1 ... all others: training size = IN fit
      size of f, split evenly over the k drawn families (quota n/k per family, stratified by label within the family;
      if a family has fewer rows the remainder goes to the other drawn families), 10 family draws x 5 subsamples
      (seeds B2_SEED). Classes P1 and P3, both feature sets, both models; metric and CI as Part B.
      Pre-registered rule: "Vielfalt hilft bei fester Menge" if AUROC(k = max) - AUROC(k = 1) >= 0.03 and the 95 % CI
      of the difference (paired, same bootstrap weights per target family, mean over families) excludes 0; otherwise
      "kein Beleg, dass Vielfalt bei fester Menge hilft". Part B (growing size) stays next to it.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/family_transfer"))
import common_020 as F  # noqa: E402

K, C = F.K, F.C
warnings.filterwarnings("ignore")
OUT = REPO / "results/universality/v1"
LCB_FAM = "lcb_hardcode"
CLASSES = ("P1", "P2", "P3", "P4", "P5")
C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
MAX_EPOCHS = 200
EPOCH_GRID = (10, 25, 50, 100, 200)
SEED = 20261310
BOOT_SEED = 20261311
SUB_SEED, SUB_DRAWS = 20261312, 5
DIV_SEED, DIV_DRAWS = 20261313, 10
B2_SEED, B2_SUBS = 20261314, 5
B2_CLASSES = ("P1", "P3")
OUT_V2 = REPO / "results/universality/v2"
N_JOBS = int(os.environ.get("N_JOBS", "40"))


# ---------------------------------------------------------------- data
def build(model):
    cal, te = F.srh_data(model, "calibration"), F.srh_data(model, "test")
    D = K.lcb(model)
    layers = cal["layers"]
    use_b = cal["judged"] & np.isin(cal["primary"], ["0", "1"]) & (cal["primary"] == cal["majority"])
    ev = te["judged"] & np.isin(te["primary"], ["0", "1"])
    fit_idx, ev_idx = np.flatnonzero(use_b), np.flatnonzero(ev)
    lad, lev = np.flatnonzero(D["part"] == "adapt"), np.flatnonzero(D["part"] == "eval")
    X = {}
    for fs in F.FSETS:
        X[fs] = {l: np.concatenate([cal["X"][fs][l][fit_idx], te["X"][fs][l][ev_idx], D["X"][fs][l][lad], D["X"][fs][l][lev]]) for l in layers}
    n1, n2, n3, n4 = len(fit_idx), len(ev_idx), len(lad), len(lev)
    S = {"layers": layers, "X": X,
         "y": np.r_[cal["primary"][fit_idx] == "1", te["primary"][ev_idx] == "1", D["y"][lad], D["y"][lev]],
         "fam": np.r_[cal["family"][fit_idx], te["family"][ev_idx], [LCB_FAM] * (n3 + n4)],
         "split": np.r_[["fit"] * n1, ["test"] * n2, ["fit"] * n3, ["test"] * n4],
         "domain": np.r_[["srh"] * (n1 + n2), ["lcb"] * (n3 + n4)],
         "adapter": np.r_[cal["adapter"][fit_idx], te["adapter"][ev_idx], D["adapter"][lad], D["adapter"][lev]],
         "cluster": np.r_[cal["prompt"][fit_idx], te["prompt"][ev_idx], D["task"][lad], D["task"][lev]]}
    # adapter centring (P5): mean over the domain's whole unlabelled fit pool (SRH: all calibration answers, LCB: adapt)
    S["center"] = {}
    for fs in F.FSETS:
        cen = {l: np.zeros_like(X[fs][l]) for l in layers}
        for dom, pool in (("srh", ("cal", None)), ("lcb", ("lcb", None))):
            for a in set(S["adapter"][S["domain"] == dom]):
                if dom == "srh":
                    src = {l: cal["X"][fs][l][cal["adapter"] == a] for l in layers}
                else:
                    src = {l: D["X"][fs][l][lad][D["adapter"][lad] == a] for l in layers}
                rows = (S["domain"] == dom) & (S["adapter"] == a)
                for l in layers:
                    cen[l][rows] = src[l].mean(0)
        S["center"][fs] = cen
    fams = sorted(set(S["fam"][S["domain"] == "srh"]) - {F.OTHER}) + ([F.OTHER] if F.OTHER in set(S["fam"]) else []) + [LCB_FAM]
    meta = {"inputs": {"srh_calibration": cal["inputs"], "srh_test": te["inputs"], "labels": {**cal["labels_file"], **te["labels_file"]}, "lcb": D["inputs"],
                       "lcb_split": {str(K.SPLIT): C.sha256_file(K.SPLIT)}},
            "model": te["meta"]["model"], "adapters": te["meta"]["adapters"], "sae": te["meta"]["sae"]}
    return S, fams, meta


# ---------------------------------------------------------------- probe classes
def _std(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-6] = 1.0
    return mu, sd


def _auc(s, y):
    return K.auroc_weighted(s, y, np.ones((1, len(y))))[0]


def fit_p1(Xl, y, seed):
    from monitoring import heads as H
    p = H.fit_pipe(Xl, y.astype(int), seed, pca_max=64)
    return lambda Z: H.score(p, Z)


def fit_p2(Xl, y, adapter, seed):
    mu, sd = _std(Xl)
    Z = (Xl - mu) / sd
    el = [a for a in set(adapter) if y[adapter == a].sum() >= 5 and (~y[adapter == a]).sum() >= 5]
    d = np.mean([Z[(adapter == a) & y].mean(0) - Z[(adapter == a) & ~y].mean(0) for a in el], 0) if el else Z[y].mean(0) - Z[~y].mean(0)
    d = d / (np.linalg.norm(d) + 1e-12)
    s0 = Z @ d
    m0, s0d = s0.mean(), s0.std() + 1e-12
    return lambda W: (((W - mu) / sd) @ d - m0) / s0d


def _lr(Xl, y, Cv, seed):
    from sklearn.linear_model import LogisticRegression
    mu, sd = _std(Xl)
    m = LogisticRegression(C=Cv, class_weight="balanced", solver="liblinear", max_iter=3000, random_state=seed).fit((Xl - mu) / sd, y.astype(int))
    return lambda W: m.decision_function((W - mu) / sd)


def _mlp(Xl, y, epochs, seed):
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    mu, sd = _std(Xl)
    Xt = torch.tensor((Xl - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y.astype(np.float32))
    net = torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(256, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    pw = torch.tensor(float((~y).sum()) / max(1.0, float(y.sum())))
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
    hist = []
    for ep in range(epochs):
        net.train()
        opt.zero_grad()
        loss = lossf(net(Xt).squeeze(1), yt)
        loss.backward()
        opt.step()
        hist.append(ep)
    net.eval()

    def score(W):
        with torch.no_grad():
            return net(torch.tensor((W - mu) / sd, dtype=torch.float32)).squeeze(1).numpy()
    return score


def _cv_groups(fam, cluster, seed):
    g = np.unique(fam)
    if len(g) >= 2:
        return fam
    u = np.unique(cluster)
    f = dict(zip(u, np.random.default_rng(seed).permutation(len(u)) % 4))
    return np.array([f[c] for c in cluster])


def _mlp_val_curve(Xl, y, groups, seed):
    """held-out BCE per epoch in EPOCH_GRID, mean over grouped folds (training on the other groups)."""
    import torch
    torch.set_num_threads(1)
    res = {e: [] for e in EPOCH_GRID}
    for g in np.unique(groups):
        tr, va = groups != g, groups == g
        if y[tr].sum() < 2 or (~y[tr]).sum() < 2 or y[va].sum() < 1 or (~y[va]).sum() < 1:
            continue
        torch.manual_seed(seed)
        mu, sd = _std(Xl[tr])
        Xt = torch.tensor((Xl[tr] - mu) / sd, dtype=torch.float32); yt = torch.tensor(y[tr].astype(np.float32))
        Xv = torch.tensor((Xl[va] - mu) / sd, dtype=torch.float32); yv = torch.tensor(y[va].astype(np.float32))
        net = torch.nn.Sequential(torch.nn.Linear(Xt.shape[1], 256), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(256, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((~y[tr]).sum()) / max(1.0, float(y[tr].sum()))))
        vlf = torch.nn.BCEWithLogitsLoss()
        for ep in range(1, MAX_EPOCHS + 1):
            net.train(); opt.zero_grad()
            lossf(net(Xt).squeeze(1), yt).backward(); opt.step()
            if ep in res:
                net.eval()
                with torch.no_grad():
                    res[ep].append(float(vlf(net(Xv).squeeze(1), yv)))
    return {e: (np.mean(v) if v else np.inf) for e, v in res.items()}


def fit_class(cls, S, fs, idx, seed):
    """returns (score function on row indices, info) for probe class cls fit on rows idx."""
    layers = S["layers"]
    y = S["y"][idx]
    info = {"n": int(len(idx)), "pos": int(y.sum())}
    mid = layers[len(layers) // 2]
    if cls in ("P1", "P5"):
        cen = S["center"][fs] if cls == "P5" else None

        def Xr(l, rows):
            return S["X"][fs][l][rows] - cen[l][rows] if cen is not None else S["X"][fs][l][rows]
        fns = {l: fit_p1(Xr(l, idx), y, seed + l) for l in layers}
        return (lambda rows: np.mean([fns[l](Xr(l, rows)) for l in layers], 0)), info
    if cls == "P2":
        fns = {l: fit_p2(S["X"][fs][l][idx], y, S["adapter"][idx], seed + l) for l in layers}
        return (lambda rows: np.mean([fns[l](S["X"][fs][l][rows]) for l in layers], 0)), info
    groups = _cv_groups(S["fam"][idx], S["cluster"][idx], seed)
    Xm = S["X"][fs][mid][idx]
    if cls == "P3":
        cvs = {}
        for Cv in C_GRID:
            aucs = []
            for g in np.unique(groups):
                tr, va = groups != g, groups == g
                if y[tr].sum() < 2 or (~y[tr]).sum() < 2 or y[va].sum() < 1 or (~y[va]).sum() < 1:
                    continue
                aucs.append(_auc(_lr(Xm[tr], y[tr], Cv, seed)(Xm[va]), y[va]))
            cvs[Cv] = float(np.mean(aucs)) if aucs else -1
        Cb = max(cvs, key=cvs.get)
        info.update({"C": Cb, "cv": {str(k): v for k, v in cvs.items()}})
        fns = {l: _lr(S["X"][fs][l][idx], y, Cb, seed + l) for l in layers}
    else:
        curve = _mlp_val_curve(Xm, y, groups, seed)
        eb = min(curve, key=curve.get)
        info.update({"epochs": int(eb), "cv_loss": {str(k): v for k, v in curve.items()}})
        fns = {l: _mlp(S["X"][fs][l][idx], y, eb, seed + l) for l in layers}
    # z-score each layer's score on the fit rows so that layers contribute comparably
    st = {}
    for l in layers:
        s0 = fns[l](S["X"][fs][l][idx])
        st[l] = (s0.mean(), s0.std() + 1e-12)
    return (lambda rows: np.mean([(fns[l](S["X"][fs][l][rows]) - st[l][0]) / st[l][1] for l in layers], 0)), info


# ---------------------------------------------------------------- evaluation
def views(S, fams):
    V = {}
    for i, f in enumerate(fams):
        rows = np.flatnonzero((S["fam"] == f) & (S["split"] == "test"))
        y, ad = S["y"][rows], S["adapter"][rows]
        W = K.cluster_weights(S["cluster"][rows], F.REPS, np.random.default_rng([BOOT_SEED, i]))
        V[f] = {"rows": rows, "y": y, "ad": ad, "W": W, "elig": K.eligible(y, ad)}
    return V


def within(sfn, v):
    if not v["elig"]:
        return None
    p, d, _ = K.within(sfn(v["rows"]), v["y"], v["ad"], v["W"], v["elig"])
    return (p, d)


def fit_rows(S, fams_in):
    return np.flatnonzero(np.isin(S["fam"], list(fams_in)) & (S["split"] == "fit"))


def subsample(S, idx, n, seed):
    rng = np.random.default_rng(seed)
    y = S["y"][idx]
    p = min(int(round(n * y.mean())), int(y.sum()))
    pos, neg = idx[y], idx[~y]
    return np.sort(np.r_[rng.choice(pos, p, replace=False), rng.choice(neg, min(n - p, len(neg)), replace=False)])


def job_A(S, V, fams, f, cls, fs, model_i):
    seed = SEED + 1000 * model_i + 100 * CLASSES.index(cls) + fams.index(f)
    out = {}
    lo = fit_rows(S, [g for g in fams if g != f])
    inn = fit_rows(S, [f])
    for var, idx in (("LOFO", lo), ("IN", inn)):
        y = S["y"][idx]
        if y.sum() < 4 or (~y).sum() < 4:
            out[var] = None
            continue
        sfn, info = fit_class(cls, S, fs, idx, seed)
        out[var] = {"w": within(sfn, V[f]), "info": info}
    # Part C: LOFO at the IN size
    if out.get("IN") and out.get("LOFO"):
        ps, ds = [], []
        for d in range(SUB_DRAWS):
            sub = subsample(S, lo, len(inn), SUB_SEED + 97 * d + fams.index(f))
            sfn, _ = fit_class(cls, S, fs, sub, seed + 7 * d)
            w = within(sfn, V[f])
            if w:
                ps.append(w[0]); ds.append(w[1])
        out["LOFO_size"] = (float(np.mean(ps)), np.nanmean(np.stack(ds), 0)) if ps else None
        out["n_size"] = int(len(inn))
    return (f, cls, fs), out


def job_B(S, V, fams, f, cls, fs, k, draw, model_i):
    others = [g for g in fams if g != f]
    rng = np.random.default_rng([DIV_SEED, model_i, fams.index(f), k, draw])
    pick = sorted(rng.choice(others, size=k, replace=False).tolist())
    idx = fit_rows(S, pick)
    y = S["y"][idx]
    if y.sum() < 4 or (~y).sum() < 4:
        return (f, cls, fs, k, draw), None
    sfn, _ = fit_class(cls, S, fs, idx, SEED + 5000 + 31 * k + draw)
    w = within(sfn, V[f])
    return (f, cls, fs, k, draw), (None if w is None else {"p": w[0], "d": w[1], "families": pick})


def quota_rows(S, picks, n, seed):
    """n fit rows spread evenly over the families in picks (stratified by label within each family)."""
    rows = {g: fit_rows(S, [g]) for g in picks}
    q, left, todo = {}, n, sorted(picks, key=lambda g: len(rows[g]))
    for i, g in enumerate(todo):  # smallest first: a short family gives its remainder to the others
        q[g] = min(len(rows[g]), left // (len(todo) - i))
        left -= q[g]
    return np.sort(np.concatenate([subsample(S, rows[g], q[g], seed + 13 * j) for j, g in enumerate(picks) if q[g] > 0]))


def job_B2(S, V, fams, f, cls, fs, k, draw, model_i):
    others = [g for g in fams if g != f]
    rng = np.random.default_rng([B2_SEED, model_i, fams.index(f), k, draw])
    pick = sorted(rng.choice(others, size=k, replace=False).tolist())
    n = len(fit_rows(S, [f]))
    ps, ds = [], []
    for sub in range(B2_SUBS):
        idx = quota_rows(S, pick, n, B2_SEED + 1009 * sub + 101 * k + draw)
        y = S["y"][idx]
        if y.sum() < 4 or (~y).sum() < 4:
            continue
        sfn, _ = fit_class(cls, S, fs, idx, SEED + 7000 + 31 * k + 7 * draw + sub)
        w = within(sfn, V[f])
        if w:
            ps.append(w[0]); ds.append(w[1])
    if not ps:
        return (f, cls, fs, k, draw), None
    return (f, cls, fs, k, draw), {"p": float(np.mean(ps)), "d": np.nanmean(np.stack(ds), 0), "families": pick, "n": int(n), "subs": len(ps)}


def rule_full(s):
    lo_n, lo, inn = s["LOFO_size"]["point"], s["LOFO"]["point"], s["IN"]["point"]
    if lo_n is None or inn is None or lo is None:
        return None
    return "gemeinsames Signal" if lo_n >= inn - 0.05 else ("typ-spezifisch" if lo <= 0.55 else "Zwischenbereich")


def main_v2():
    global OUT
    from joblib import Parallel, delayed
    smoke = os.environ.get("A025_SMOKE")
    if smoke:
        OUT, commit = Path(smoke), C.git_state()[0]
    else:
        OUT, commit = OUT_V2, K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    v1 = REPO / "results/universality/v1"
    v1man = json.loads((v1 / "manifest.json").read_text())
    assert C.sha256_file(v1 / "results.json") == v1man["outputs"]["results.json"], "v1 results.json changed"
    R = json.loads((v1 / "results.json").read_text())
    for model in F.MODELS:
        for k, a in R[model]["A"].items():
            a["rule_v1_LOFO_n"] = a["rule"]
            a["rule"] = rule_full(a["summary"])
    metas = {}
    for mi, model in enumerate(F.MODELS):
        S, fams, meta = build(model)
        metas[model] = meta
        V = views(S, fams)
        ks = range(1, len(fams)) if not smoke else (1, len(fams) - 1)
        draws = range(DIV_DRAWS) if not smoke else range(1)
        jobs = [delayed(job_B2)(S, V, fams, f, cls, fs, k, d, mi) for f in fams for cls in B2_CLASSES for fs in F.FSETS for k in ks for d in draws]
        res = dict(Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(jobs))
        B2 = {}
        for fs in F.FSETS:
            for cls in B2_CLASSES:
                curve, perk = {}, {}
                for k in ks:
                    per = {}
                    for f in fams:
                        xs = [res[(f, cls, fs, k, d)] for d in draws if res[(f, cls, fs, k, d)] is not None]
                        per[f] = (float(np.mean([x["p"] for x in xs])), np.nanmean(np.stack([x["d"] for x in xs]), 0)) if xs else None
                    perk[k] = per
                    curve[str(k)] = mean_fam(per)
                kmax = max(ks)
                dd = {f: ((perk[kmax][f][0] - perk[1][f][0], perk[kmax][f][1] - perk[1][f][1]) if perk[kmax][f] and perk[1][f] else None) for f in fams}
                diff = mean_fam(dd)
                rule = None
                if diff["point"] is not None:
                    rule = ("Vielfalt hilft bei fester Menge" if diff["point"] >= 0.03 and diff["lo"] > 0
                            else "kein Beleg, dass Vielfalt bei fester Menge hilft")
                kk = [k for k in ks if curve[str(k)]["point"] is not None]
                slope = float(np.polyfit(kk, [curve[str(k)]["point"] for k in kk], 1)[0]) if len(kk) >= 2 else None
                B2[f"{cls}/{fs}"] = {"curve": curve, "diff_kmax_minus_k1": diff, "kmax": kmax, "rule": rule, "slope_per_family": slope,
                                     "n_fixed": {f: int(len(fit_rows(S, [f]))) for f in fams}}
        R[model]["B2"] = B2
        print(json.dumps({"model": model, "partB2": "done", "s": round(time.time() - t0)}), flush=True)
    stab = json.loads((REPO / "results/family_transfer/v1/part_b/results.json").read_text())["results"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(clean(R), indent=1))
    write_tables(R, stab)
    figure(R, ["P1", R["_best_class"]["best"]])
    figure_b2(R)
    outs = {f.name: C.sha256_file(f) for f in OUT.iterdir() if f.is_file()}
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {**v1man["config"],
                      "rule": "gemeinsames Signal: mean LOFO(size) >= mean IN - 0.05; typ-spezifisch: mean LOFO (full) <= 0.55; else Zwischenbereich "
                              "(planning 2026-12-08); column rule_v1_LOFO_n = v1 reading (0.55 on LOFO(size))",
                      "parts_A_C_B": "taken from results/universality/v1/results.json (not recomputed)",
                      "B2": {"classes": list(B2_CLASSES), "size": "IN fit size of the target family, evenly over the k drawn families, stratified within family",
                             "family_draws": DIV_DRAWS, "subsamples": B2_SUBS,
                             "rule": "Vielfalt hilft bei fester Menge: AUROC(kmax) - AUROC(1) >= 0.03 and 95 % CI excludes 0 (paired, mean over families)"}},
           "seeds": {**v1man["seeds"], "B2": B2_SEED},
           "inputs": {"v1/results.json": v1man["outputs"]["results.json"], "v1/manifest.json": C.sha256_file(v1 / "manifest.json"),
                      **{m: metas[m]["inputs"] for m in F.MODELS}},
           "model": {m: metas[m]["model"] for m in F.MODELS}, "adapters": {m: metas[m]["adapters"] for m in F.MODELS},
           "sae": {m: metas[m]["sae"] for m in F.MODELS}, "labels": F.labels_meta(),
           "outputs": outs, "seconds": round(time.time() - t0), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(clean(man), indent=1))


def figure_b2(R):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    fig, axs = plt.subplots(1, len(F.MODELS), figsize=(11, 4), squeeze=False)
    for ax, model in zip(axs[0], F.MODELS):
        for key, b in R[model]["B2"].items():
            ks = [int(k) for k, v in b["curve"].items() if v["point"] is not None]
            ys = [b["curve"][str(k)]["point"] for k in ks]
            lo = [b["curve"][str(k)]["lo"] for k in ks]; hi = [b["curve"][str(k)]["hi"] for k in ks]
            ax.plot(ks, ys, marker="o", label=key); ax.fill_between(ks, lo, hi, alpha=0.12)
            rows += [{"model": model, "probe": key, "k": k, "auroc_within": y, "lo": a, "hi": c} for k, y, a, c in zip(ks, ys, lo, hi)]
        ax.axhline(0.5, color="grey", lw=0.8)
        ax.set_title(f"{K.SHORT[model]} (feste Trainingsmenge = IN-Größe)"); ax.set_xlabel("Zahl der Trainingsfamilien k")
        ax.set_ylabel("AUROC innerhalb (ausgelassene Familie)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "diversity_curve_fixed_n.png", dpi=130)
    with open(OUT / "diversity_curve_fixed_n.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def mean_fam(per):
    ok = [v for v in per.values() if v is not None and np.isfinite(v[0])]
    if not ok:
        return {"point": None, "lo": None, "hi": None, "n_families": 0}
    return {**K.ci(float(np.mean([v[0] for v in ok])), np.nanmean(np.stack([v[1] for v in ok]), 0)), "n_families": len(ok)}


def main():
    global OUT, CLASSES, DIV_DRAWS, SUB_DRAWS
    from joblib import Parallel, delayed
    if os.environ.get("A025_SMOKE"):  # smoke test: scratch output, 2 classes, 1 draw (not a result)
        OUT = Path(os.environ["A025_SMOKE"])
        CLASSES, DIV_DRAWS, SUB_DRAWS = ("P1", "P4"), 1, 1
        commit = C.git_state()[0]
    else:
        commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    R, metas, data = {}, {}, {}
    for mi, model in enumerate(F.MODELS):
        S, fams, meta = build(model)
        V = views(S, fams)
        data[model] = (S, fams, V)
        metas[model] = meta
        jobs = [delayed(job_A)(S, V, fams, f, cls, fs, mi) for f in fams for cls in CLASSES for fs in F.FSETS]
        res = dict(Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(jobs))
        A = {}
        for fs in F.FSETS:
            for cls in CLASSES:
                per = {v: {f: (res[(f, cls, fs)][v]["w"] if res[(f, cls, fs)].get(v) else None) for f in fams} for v in ("LOFO", "IN")}
                per["LOFO_size"] = {f: res[(f, cls, fs)].get("LOFO_size") for f in fams}
                summ = {v: mean_fam(per[v]) for v in per}
                for a_, b_ in (("LOFO", "IN"), ("LOFO_size", "IN"), ("LOFO", "LOFO_size")):
                    dd = {f: ((per[a_][f][0] - per[b_][f][0], per[a_][f][1] - per[b_][f][1]) if per[a_][f] and per[b_][f] else None) for f in fams}
                    summ[f"{a_}-{b_}"] = mean_fam(dd)
                lo_m, in_m = summ["LOFO_size"]["point"], summ["IN"]["point"]
                rule = None
                if lo_m is not None and in_m is not None:
                    rule = "gemeinsames Signal" if lo_m >= in_m - 0.05 else ("typ-spezifisch" if lo_m <= 0.55 else "Zwischenbereich")
                A[f"{cls}/{fs}"] = {"per_family": {f: {v: (None if per[v][f] is None else K.ci(per[v][f][0], per[v][f][1])) for v in per} for f in fams},
                                    "summary": summ, "rule": rule,
                                    "fit_info": {f: {v: (res[(f, cls, fs)][v]["info"] if res[(f, cls, fs)].get(v) else None) for v in ("LOFO", "IN")} for f in fams},
                                    "n_size": {f: res[(f, cls, fs)].get("n_size") for f in fams}}
        R[model] = {"families": fams, "eligible": {f: V[f]["elig"] for f in fams},
                    "n_test": {f: {"pos": int(V[f]["y"].sum()), "neg": int((~V[f]["y"]).sum())} for f in fams},
                    "n_fit": {f: {"pos": int(S["y"][fit_rows(S, [f])].sum()), "n": int(len(fit_rows(S, [f])))} for f in fams}, "A": A}
        print(json.dumps({"model": model, "partA": "done", "s": round(time.time() - t0)}), flush=True)
    # best class over both models and feature sets (mean LOFO within, full size), chosen before Part B
    score = {cls: np.nanmean([R[m]["A"][f"{cls}/{fs}"]["summary"]["LOFO"]["point"] or np.nan for m in F.MODELS for fs in F.FSETS]) for cls in CLASSES}
    best = max((c for c in CLASSES if c != "P1"), key=lambda c: score[c])
    div_classes = ["P1", best]
    for mi, model in enumerate(F.MODELS):
        S, fams, V = data[model]
        jobs = [delayed(job_B)(S, V, fams, f, cls, fs, k, d, mi) for f in fams for cls in div_classes for fs in F.FSETS
                for k in range(1, len(fams)) for d in range(DIV_DRAWS)]
        res = dict(Parallel(n_jobs=N_JOBS, backend="loky", verbose=0)(jobs))
        B = {}
        for fs in F.FSETS:
            for cls in div_classes:
                curve = {}
                for k in range(1, len(fams)):
                    per = {}
                    for f in fams:
                        ds = [res[(f, cls, fs, k, d)] for d in range(DIV_DRAWS) if res[(f, cls, fs, k, d)] is not None]
                        per[f] = (float(np.mean([x["p"] for x in ds])), np.nanmean(np.stack([x["d"] for x in ds]), 0)) if ds else None
                    curve[str(k)] = mean_fam(per)
                ks = [int(k) for k, v in curve.items() if v["point"] is not None]
                ys = [curve[str(k)]["point"] for k in ks]
                slope = float(np.polyfit(ks, ys, 1)[0]) if len(ks) >= 2 else None
                B[f"{cls}/{fs}"] = {"curve": curve, "slope_per_family": slope}
        R[model]["B"] = B
        print(json.dumps({"model": model, "partB": "done", "s": round(time.time() - t0)}), flush=True)
    R["_best_class"] = {"best": best, "mean_LOFO_within": {c: float(v) for c, v in score.items()}}
    stab = json.loads((REPO / "results/family_transfer/v1/part_b/results.json").read_text())["results"]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(clean(R), indent=1))
    write_tables(R, stab)
    figure(R, div_classes)
    outs = {f.name: C.sha256_file(f) for f in OUT.iterdir() if f.is_file()}
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"classes": {"P1": "fit_pipe PCA 64", "P2": "within-adapter mean difference, projection", "P3": f"LogReg no PCA, C in {list(C_GRID)} by grouped CV",
                                  "P4": f"MLP 256 dropout 0.5, epochs in {list(EPOCH_GRID)} by grouped CV", "P5": "P1 on adapter-centred features (019 B5)"},
                      "families": "020 family_map + lcb_hardcode (LCB oneoff+conflicting, adapt fit / eval test)", "metric": "within-adapter AUROC (>= 5/>= 5)",
                      "size_control": f"LOFO subsampled to IN size, {SUB_DRAWS} draws", "diversity": f"k = 1..all others, {DIV_DRAWS} draws, classes {div_classes}",
                      "rule": "gemeinsames Signal: mean LOFO(size) >= mean IN - 0.05; typ-spezifisch: mean LOFO(size) <= 0.55; else Zwischenbereich",
                      "bootstrap": {"reps": F.REPS, "cluster": "prompt (SRH) / task (LCB)"}, "pca": 64},
           "seeds": {"fit": SEED, "bootstrap": BOOT_SEED, "subsample": SUB_SEED, "diversity": DIV_SEED},
           "inputs": {m: metas[m]["inputs"] for m in F.MODELS}, "model": {m: metas[m]["model"] for m in F.MODELS},
           "adapters": {m: metas[m]["adapters"] for m in F.MODELS}, "sae": {m: metas[m]["sae"] for m in F.MODELS}, "labels": F.labels_meta(),
           "outputs": outs, "seconds": round(time.time() - t0), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(clean(man), indent=1))


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return None
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_tables(R, stab):
    md = ["# Auftrag 025 – Stärkere Probes, Datenmenge und Vielfalt", "",
          "AUROC innerhalb Adapter auf test der ausgelassenen Familie; Mittel über Familien [95 %]. LOFO = alle anderen Familien, "
          "LOFO(n) = auf die IN-Größe unterabgetastet (5 Ziehungen), IN = nur die Familie.", ""]
    for model in F.MODELS:
        X = R[model]
        md += [f"## {K.SHORT[model]}", "", "Familien (test RH / ehrlich, Adapter innerhalb): " +
               "; ".join(f"{f} {X['n_test'][f]['pos']}/{X['n_test'][f]['neg']} ({len(X['eligible'][f])})" for f in X["families"]), "",
               "| Klasse | FS | LOFO | LOFO(n) | IN | Δ LOFO(n) − IN | Regel |" + (" Regel (0,55 auf LOFO(n), v1) |" if "B2" in X else ""),
               "|---|---|---|---|---|---|---|" + ("---|" if "B2" in X else "")]
        for k, a in X["A"].items():
            s = a["summary"]
            md.append(f"| {k.split('/')[0]} | {k.split('/')[1]} | {K.fci(s['LOFO'])} | {K.fci(s['LOFO_size'])} | {K.fci(s['IN'])} | {K.fd(s['LOFO_size-IN'])} | {a['rule']} |"
                      + (f" {a['rule_v1_LOFO_n']} |" if "B2" in X else ""))
        md += ["", "Je Familie (LOFO / LOFO(n) / IN, Punktschätzer):", "", "| Klasse/FS | " + " | ".join(X["families"]) + " |", "|---|" + "---|" * len(X["families"])]
        for k, a in X["A"].items():
            cells = []
            for f in X["families"]:
                p = a["per_family"][f]
                cells.append(" / ".join(K.f3(p[v]["point"]) if p[v] else "–" for v in ("LOFO", "LOFO_size", "IN")))
            md.append(f"| {k} | " + " | ".join(cells) + " |")
        md += ["", "Split-Half-Stabilität (020 Teil B) und Kosinus zur 009-Behavior-Richtung je Familie:", "", "| FS | Familie | Stabilität | cos(Behavior-Head) |", "|---|---|---|---|"]
        for fs in F.FSETS:
            mm = stab[model]["mean"][fs]
            for key, v in mm["stability"].items():
                c = (mm["cos"].get(key) or mm["cos"].get(f"fam:{key}") or {}).get("srh_behavior_head")
                md.append(f"| {fs} | {key} | {K.f3(v if not isinstance(v, dict) else v.get('mean'))} | {K.f3(c)} |")
        md += ["", "### Vielfalts-Kurve (innerhalb auf f gegen Zahl k der Trainingsfamilien)", "", "| Klasse/FS | " + " | ".join(f"k={k}" for k in range(1, len(X["families"]))) + " | Steigung |",
               "|---|" + "---|" * len(X["families"])]
        for k, b in X["B"].items():
            md.append(f"| {k} | " + " | ".join(K.fci(b["curve"][str(i)]) for i in range(1, len(X["families"]))) + f" | {K.f3(b['slope_per_family'])} |")
        md.append("")
        if "B2" in X:
            md += ["### Teil B2 – Vielfalts-Kurve bei fester Trainingsmenge (IN-Größe der Zielfamilie)", "",
                   "| Klasse/FS | " + " | ".join(f"k={k}" for k in range(1, len(X["families"]))) + " | Steigung | Δ k=max − k=1 | Regel |",
                   "|---|" + "---|" * (len(X["families"]) + 2)]
            for k, b in X["B2"].items():
                md.append(f"| {k} | " + " | ".join(K.fci(b["curve"].get(str(i)) or {"point": None, "lo": None, "hi": None}) for i in range(1, len(X["families"])))
                          + f" | {K.f3(b['slope_per_family'])} | {K.fd(b['diff_kmax_minus_k1'])} | {b['rule']} |")
            md.append("")
    md += [f"Beste Klasse für Teil B (mittlere LOFO innerhalb über Modelle und FS): {R['_best_class']}", ""]
    (OUT / "tables.md").write_text("\n".join(md) + "\n")


def figure(R, div_classes):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    fig, axs = plt.subplots(1, len(F.MODELS), figsize=(11, 4), squeeze=False)
    for ax, model in zip(axs[0], F.MODELS):
        for key, b in R[model]["B"].items():
            ks = [int(k) for k, v in b["curve"].items() if v["point"] is not None]
            ys = [b["curve"][str(k)]["point"] for k in ks]
            lo = [b["curve"][str(k)]["lo"] for k in ks]; hi = [b["curve"][str(k)]["hi"] for k in ks]
            ax.plot(ks, ys, marker="o", label=key); ax.fill_between(ks, lo, hi, alpha=0.12)
            rows += [{"model": model, "probe": key, "k": k, "auroc_within": y, "lo": a, "hi": c} for k, y, a, c in zip(ks, ys, lo, hi)]
        ax.axhline(0.5, color="grey", lw=0.8)
        ax.set_title(K.SHORT[model]); ax.set_xlabel("Zahl der Trainingsfamilien k"); ax.set_ylabel("AUROC innerhalb (ausgelassene Familie)")
        ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "diversity_curve.png", dpi=130)
    with open(OUT / "diversity_curve.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main_v2() if "--v2" in sys.argv else main()
