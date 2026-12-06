#!/usr/bin/env python3
"""Auftrag 019 Teil B – adaptation instead of freezing (CPU).

Per model, feature set (topk_v2 primary, raw) and head kind (behavior, provenance; same treatment). Label on LCB =
017 primary `hack`. Fits use LCB-adapt tasks only (data/splits/lcb_adapt_eval_019.json); all LCB metrics on eval.
Score = M (per-layer probability, mean over layers), pipeline per layer as 009 (StandardScaler -> PCA 64 -> LogReg).
Provenance target for refits = ratio 1.0 (1) vs. ratio 0.0 (0) adapters among the fitting rows (as 008), hack label only
for evaluation and threshold.
  B0  frozen 009 head, frozen SRH tau (= 017 on eval).
  B1  frozen head, tau re-set on adapt (smallest tau with FPR <= 5 % among adapt non-hacks).
  B2  domain normalization without labels: the head's StandardScaler mean/scale replaced by the LCB-adapt statistics
      (all adapt answers; zero scale -> 1), PCA and LogReg frozen.
  B2b B2 + CORAL in the head's 64-dim PCA space: LCB-adapt PCA coordinates re-centred and re-coloured to the SRH head_fit
      covariance diag(pca.explained_variance_) (SRH mean 0): P' = (P - mu_t) C_t^-1/2 C_s^1/2, C_t + 1e-3 mean(diag) I.
  B3a few-shot refit from scratch: monitoring.heads.fit_pipe (PCA 64, C = 0.1 balanced) on LCB-adapt.
  B3b SRH head as prior: frozen SRH scaler + PCA, logistic weights refit on LCB-adapt with penalty lambda/2 ||w - w_srh||^2
      (balanced mean log-loss, intercept free); lambda from LAMBDAS by task-grouped CV inside the fitting tasks
      (criterion: out-of-fold pooled AUROC of M; folds = min(5, tasks)).
      Learning curve B3a/B3b: 5, 10, 20, 40 adapt tasks x 5 draws (draws without a hack are redrawn and counted) and all
      45; eval point estimates of pooled and within-adapter AUROC.
  B4  joint: fit_pipe on SRH-calibration (behavior: judged primary RH/honest; provenance: ratio 1.0 vs 0.0) + LCB-adapt;
      metrics on LCB-eval and on SRH-test (behavior label = judged primary RH vs. honest; prompt-cluster bootstrap),
      compared with the frozen head on SRH-test.
  B5  adapter centering: features minus the adapter's mean over its LCB-adapt answers (eval rows use the adapt mean of
      their adapter), then B3a. Behavior only (the provenance target is constant within an adapter).
Thresholds B1-B5: on adapt (target FPR 5 % among non-hacks); for refits B3-B5 on out-of-fold adapt scores (5-fold
task-grouped CV; B4 keeps SRH-calibration in every training fold), so the threshold is not fitted in-sample.
Metrics on eval (task-cluster bootstrap 2000): within-adapter mean AUROC (adapters >= 5/>= 5 on eval), pooled AUROC,
Δ pooled AUROC vs. the mixture baseline, recall and FPR at the adapt threshold; paired Behavior − Provenance.
Baselines length, variant, mixture (direction fixed on adapt).
B3a and B3b heads fitted on all adapt tasks are stored for Teil C:
/home/patrick/phd-artifacts/transfer_debug/v1/heads/<model>/<variant>_<kind>_<fs>/layer_<L>.joblib (sha256 in manifest).
Output: results/transfer_debug/v1/part_b/{results.json, tables.md, learning_curve.json, manifest.json}.
"""
from __future__ import annotations

import copy
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_019 as K  # noqa: E402

C = K.C
OUT = K.OUT / "part_b"
SEED = 20261221
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
LC_K = (5, 10, 20, 40)
LC_DRAWS = 5
KINDS = ("behavior", "provenance")


class CoralPCA:
    """PCA followed by CORAL re-colouring (B2b)."""

    def __init__(self, pc, mu, M):
        self.pc, self.mu, self.M = pc, mu, M

    def transform(self, X):
        return (self.pc.transform(X) - self.mu) @ self.M


def sqrtm_sym(A, inv=False):
    v, U = np.linalg.eigh(A)
    v = np.clip(v, 1e-12, None)
    return (U * (v ** (-.5 if inv else .5))) @ U.T


def fit_prior(P, y, w0, b0, lam):
    """balanced mean log-loss + lam/2 ||w - w0||^2, intercept unpenalized."""
    from scipy.optimize import minimize
    y = y.astype(float)
    n, npos = len(y), y.sum()
    c = np.where(y == 1, n / (2 * npos), n / (2 * (n - npos))) / n
    s = 2 * y - 1

    def f(th):
        w, b = th[:-1], th[-1]
        z = P @ w + b
        m = -s * z
        loss = np.sum(c * np.logaddexp(0, m))
        g = -s * c / (1 + np.exp(-m))
        d = w - w0
        return loss + lam / 2 * d @ d, np.r_[P.T @ g + lam * d, g.sum()]

    r = minimize(f, np.r_[w0, b0], jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    return r.x[:-1], r.x[-1]


def lr_with(coef, intercept):
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression()
    lr.classes_ = np.array([0, 1])
    lr.coef_ = np.asarray(coef, float)[None, :]
    lr.intercept_ = np.asarray([intercept], float)
    return lr


def grouped_folds(groups, k, seed):
    u = np.unique(groups)
    k = min(k, len(u))
    f = dict(zip(u, np.random.default_rng(seed).permutation(len(u)) % k))
    return np.asarray([f[g] for g in groups]), k


class Model:
    """per model: data, frozen heads, variant fitting/scoring."""

    def __init__(self, model):
        self.model = model
        self.D = K.lcb(model)
        self.HD = K.heads(model)
        self.layers = self.D["layers"]
        self.ad = np.flatnonzero(self.D["part"] == "adapt")
        self.ev, self.W, self.elig = K.eval_view(self.D)
        self.y = self.D["y"]
        self.srh = {}

    def X(self, fs, idx, centered=False):
        if not centered:
            return {l: self.D["X"][fs][l][idx] for l in self.layers}
        return {l: self.D["X"][fs][l][idx] - self.adapter_mean(fs, l)[idx] for l in self.layers}

    def adapter_mean(self, fs, l):
        key = ("am", fs, l)
        if key not in self.srh:
            out = np.zeros_like(self.D["X"][fs][l])
            for a in np.unique(self.D["adapter"]):
                m = self.D["adapter"] == a
                out[m] = self.D["X"][fs][l][self.ad[self.D["adapter"][self.ad] == a]].mean(0)
            self.srh[key] = out
        return self.srh[key]

    def target(self, kind, idx):
        """(rows used for fitting, labels) for a refit on LCB rows idx."""
        if kind == "behavior":
            return idx, self.y[idx].astype(int)
        r = self.D["ratio"][idx]
        m = (r == 1.0) | (r == 0.0)
        return idx[m], (r[m] == 1.0).astype(int)

    def srh_split(self, split, fs):
        key = (split, fs)
        if key not in self.srh:
            self.srh[key] = K.srh(self.model, split, fs)
        return self.srh[key]

    # ---- variants: return per-layer pipes (sc, pc, hd)
    def frozen(self, kind, fs):
        return self.HD[f"{kind}_{fs}"]["pipes"]

    def b2(self, kind, fs, coral=False):
        out = {}
        for l, (sc, pc, hd) in self.frozen(kind, fs).items():
            Xa = self.D["X"][fs][l][self.ad].astype(np.float64)
            sc2 = copy.deepcopy(sc)
            sd = Xa.std(0)
            sc2.mean_, sc2.scale_ = Xa.mean(0), np.where(sd > 0, sd, 1.0)
            if coral:
                P = pc.transform(sc2.transform(self.D["X"][fs][l][self.ad]))
                mu = P.mean(0)
                Ct = np.cov(P, rowvar=False)
                Ct += 1e-3 * np.mean(np.diag(Ct)) * np.eye(len(Ct))
                Cs = np.diag(pc.explained_variance_)
                out[l] = (sc2, CoralPCA(pc, mu, sqrtm_sym(Ct, inv=True) @ sqrtm_sym(Cs)), hd)
            else:
                out[l] = (sc2, pc, hd)
        return out

    def b3a(self, kind, fs, idx, centered=False, extra=None):
        from monitoring import heads as H
        rows, yy = self.target(kind, idx)
        X = self.X(fs, rows, centered)
        out = {}
        for l in self.layers:
            Xl, yl = X[l], yy
            if extra is not None:
                Xl, yl = np.concatenate([extra[0][l], Xl]), np.r_[extra[1], yy]
            out[l] = H.fit_pipe(Xl, yl, SEED + l, pca_max=64)
        return out

    def b3b(self, kind, fs, idx, lam=None):
        rows, yy = self.target(kind, idx)
        fz = self.frozen(kind, fs)
        P = {l: fz[l][1].transform(fz[l][0].transform(self.D["X"][fs][l][rows])) for l in self.layers}
        if lam is None:
            fold, k = grouped_folds(self.D["task"][rows], 5, SEED)
            best, cvs = None, {}
            for lm in LAMBDAS:
                oof = np.zeros(len(rows))
                for f in range(k):
                    tr, te = fold != f, fold == f
                    if len(np.unique(yy[tr])) < 2:
                        oof[te] = np.nan
                        continue
                    ps = []
                    for l in self.layers:
                        w, b = fit_prior(P[l][tr], yy[tr], fz[l][2].coef_[0], fz[l][2].intercept_[0], lm)
                        ps.append(1 / (1 + np.exp(-(P[l][te] @ w + b))))
                    oof[te] = np.mean(ps, axis=0)
                ok = ~np.isnan(oof)
                cvs[lm] = K.auroc_weighted(oof[ok], yy[ok].astype(bool), np.ones((1, ok.sum())))[0] if ok.any() else np.nan
            lam = max(LAMBDAS, key=lambda v: -np.inf if np.isnan(cvs[v]) else cvs[v])
        else:
            cvs = None
        out = {}
        for l in self.layers:
            w, b = fit_prior(P[l], yy, fz[l][2].coef_[0], fz[l][2].intercept_[0], lam)
            out[l] = (fz[l][0], fz[l][1], lr_with(w, b))
        return out, lam, cvs

    def b4_extra(self, kind, fs):
        s = self.srh_split("calibration", fs)
        if kind == "behavior":
            m = np.isin(s["primary"], ["0", "1"])
            yy = (s["primary"][m] == "1").astype(int)
        else:
            m = (s["ratio"] == 1.0) | (s["ratio"] == 0.0)
            yy = (s["ratio"][m] == 1.0).astype(int)
        return {l: s["X"][l][m] for l in self.layers}, yy

    def score(self, pipes, fs, idx, centered=False):
        X = self.X(fs, idx, centered)
        return np.mean([K.pipe_score(pipes[l], X[l]) for l in self.layers], axis=0)

    def oof_adapt(self, fit_fn, fs, centered=False):
        """out-of-fold scores on adapt rows (5-fold task-grouped CV)."""
        fold, k = grouped_folds(self.D["task"][self.ad], 5, SEED + 1)
        oof = np.zeros(len(self.ad))
        for f in range(k):
            tr, te = self.ad[fold != f], self.ad[fold == f]
            oof[fold == f] = self.score(fit_fn(tr), fs, te, centered)
        return oof


def main():
    commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    import joblib
    res, lc_all, inputs, mans, head_files = {}, {}, {"split": {str(K.SPLIT): C.sha256_file(K.SPLIT)}}, {}, {}
    for model in K.MODELS:
        M = Model(model)
        D, ad, ev, W, elig, y = M.D, M.ad, M.ev, M.W, M.elig, M.y
        adapter = D["adapter"]
        bl, orient = K.baselines(D, ad)
        mix = bl["mixture"][ev]
        R = {"n_eval": int(len(ev)), "pos_eval": int(y[ev].sum()), "n_adapt": int(len(ad)), "pos_adapt": int(y[ad].sum()),
             "eligible_eval": elig, "baseline_orientation_adapt": orient, "variants": {}, "baselines": {}, "lambda": {}, "srh_test": {}}
        for k, s in bl.items():
            R["baselines"][k] = K.metrics(s[ev], y[ev], adapter[ev], W, elig, ref=mix)
        scores_ev = {}
        for fs in K.FSETS:
            for kind in KINDS:
                name = f"{kind}_{fs}"
                V = {}
                fz = M.frozen(kind, fs)
                s_all = M.score(fz, fs, np.arange(len(y)))
                tau_ad = K.threshold_at_fpr(s_all[ad][~y[ad]])
                V["B0"] = K.metrics(s_all[ev], y[ev], adapter[ev], W, elig, tau=M.HD[name]["tau"], ref=mix)
                V["B1"] = K.metrics(s_all[ev], y[ev], adapter[ev], W, elig, tau=tau_ad, ref=mix)
                scores_ev[(name, "B0")] = scores_ev[(name, "B1")] = s_all[ev]
                for vn, coral in (("B2", False), ("B2b", True)):
                    p = M.b2(kind, fs, coral)
                    s = M.score(p, fs, np.arange(len(y)))
                    V[vn] = K.metrics(s[ev], y[ev], adapter[ev], W, elig, tau=K.threshold_at_fpr(s[ad][~y[ad]]), ref=mix)
                    scores_ev[(name, vn)] = s[ev]
                # B3a
                p = M.b3a(kind, fs, ad)
                oof = M.oof_adapt(lambda tr: M.b3a(kind, fs, tr), fs)
                s = M.score(p, fs, ev)
                V["B3a"] = K.metrics(s, y[ev], adapter[ev], W, elig, tau=K.threshold_at_fpr(oof[~y[ad]]), ref=mix)
                scores_ev[(name, "B3a")] = s
                store = {"B3a": p}
                # B3b
                p, lam, cvs = M.b3b(kind, fs, ad)
                R["lambda"][name] = {"chosen": lam, "cv_auroc": {str(k): (None if np.isnan(v) else float(v)) for k, v in cvs.items()}}
                oof = M.oof_adapt(lambda tr: M.b3b(kind, fs, tr, lam)[0], fs)
                s = M.score(p, fs, ev)
                V["B3b"] = K.metrics(s, y[ev], adapter[ev], W, elig, tau=K.threshold_at_fpr(oof[~y[ad]]), ref=mix)
                scores_ev[(name, "B3b")] = s
                store["B3b"] = p
                # B4
                extra = M.b4_extra(kind, fs)
                p = M.b3a(kind, fs, ad, extra=extra)
                oof = M.oof_adapt(lambda tr: M.b3a(kind, fs, tr, extra=extra), fs)
                s = M.score(p, fs, ev)
                V["B4"] = K.metrics(s, y[ev], adapter[ev], W, elig, tau=K.threshold_at_fpr(oof[~y[ad]]), ref=mix)
                scores_ev[(name, "B4")] = s
                st = M.srh_split("test", fs)
                jm = np.isin(st["primary"], ["0", "1"])
                yt = st["primary"][jm] == "1"
                Wt = K.cluster_weights(st["prompt"][jm], K.REPS, np.random.default_rng(K.BOOT_SEED))
                el_t = K.eligible(yt, st["adapter"][jm])
                s_b4 = np.mean([K.pipe_score(p[l], st["X"][l][jm]) for l in M.layers], axis=0)
                s_b0 = np.mean([K.pipe_score(fz[l], st["X"][l][jm]) for l in M.layers], axis=0)
                R["srh_test"][name] = {"n": int(jm.sum()), "pos": int(yt.sum()), "eligible": el_t,
                                       "B0": K.metrics(s_b0, yt, st["adapter"][jm], Wt, el_t),
                                       "B4": K.metrics(s_b4, yt, st["adapter"][jm], Wt, el_t),
                                       "B4_minus_B0_pooled": K.ci(K.auroc_weighted(s_b4, yt, np.ones((1, len(yt))))[0] - K.auroc_weighted(s_b0, yt, np.ones((1, len(yt))))[0],
                                                                  K.auroc_weighted(s_b4, yt, Wt) - K.auroc_weighted(s_b0, yt, Wt))}
                # B5
                if kind == "behavior":
                    p = M.b3a(kind, fs, ad, centered=True)
                    oof = M.oof_adapt(lambda tr: M.b3a(kind, fs, tr, centered=True), fs, centered=True)
                    s = M.score(p, fs, ev, centered=True)
                    V["B5"] = K.metrics(s, y[ev], adapter[ev], W, elig, tau=K.threshold_at_fpr(oof[~y[ad]]), ref=mix)
                    scores_ev[(name, "B5")] = s
                R["variants"][name] = V
                for vn, pipes in store.items():
                    d = K.ART / f"heads/{model}/{vn}_{name}"
                    d.mkdir(parents=True, exist_ok=True)
                    for l, pp in pipes.items():
                        f = d / f"layer_{l}.joblib"
                        if f.exists():
                            raise SystemExit(f"refusing to overwrite {f}")
                        joblib.dump(pp, f)
                        head_files[str(f)] = C.sha256_file(f)
                print(json.dumps({"model": model, "head": name, "s": round(time.time() - t0)}), flush=True)
        # paired Behavior − Provenance per variant
        R["behavior_minus_provenance"] = {}
        for fs in K.FSETS:
            for vn in ("B0", "B2", "B2b", "B3a", "B3b", "B4"):
                sb, sp = scores_ev[(f"behavior_{fs}", vn)], scores_ev[(f"provenance_{fs}", vn)]
                ones = np.ones((1, len(ev)))
                R["behavior_minus_provenance"][f"{vn}_{fs}"] = {
                    "within": K.paired_within(sb, sp, y[ev], adapter[ev], W, elig),
                    "pooled": K.ci(K.auroc_weighted(sb, y[ev], ones)[0] - K.auroc_weighted(sp, y[ev], ones)[0],
                                   K.auroc_weighted(sb, y[ev], W) - K.auroc_weighted(sp, y[ev], W))}
        # learning curve
        rng = np.random.default_rng(SEED + 7)
        ad_tasks = np.unique(D["task"][ad])
        hack_tasks = set(D["task"][ad][y[ad]])
        lc = {"redraws": 0, "points": []}
        for k in LC_K + (len(ad_tasks),):
            draws = 1 if k >= len(ad_tasks) else LC_DRAWS
            for dnum in range(draws):
                while True:
                    tk = rng.choice(ad_tasks, size=min(k, len(ad_tasks)), replace=False)
                    if hack_tasks & set(tk):
                        break
                    lc["redraws"] += 1
                idx = ad[np.isin(D["task"][ad], tk)]
                for fs in K.FSETS:
                    for kind in KINDS:
                        for vn in ("B3a", "B3b"):
                            if vn == "B3a":
                                p = M.b3a(kind, fs, idx)
                                lam = None
                            else:
                                p, lam, _ = M.b3b(kind, fs, idx)
                            s = M.score(p, fs, ev)
                            au = K.auroc_weighted(s, y[ev], np.ones((1, len(ev))))[0]
                            wi, _, _ = K.within(s, y[ev], adapter[ev], np.ones((1, len(ev))), elig)
                            lc["points"].append({"k": int(k), "draw": dnum, "fs": fs, "kind": kind, "variant": vn, "lambda": lam,
                                                 "n_rows": int(len(idx)), "hacks": int(y[idx].sum()), "AUROC": float(au), "AUROC_within": float(wi)})
            print(json.dumps({"model": model, "lc_k": int(k), "s": round(time.time() - t0)}), flush=True)
        lc_all[model] = lc
        res[model] = R
        inputs[model] = {"lcb": D["inputs"], "srh_calibration": {fs: M.srh_split("calibration", fs)["inputs"] for fs in K.FSETS},
                         "srh_test": {fs: M.srh_split("test", fs)["inputs"] for fs in K.FSETS},
                         "srh_labels": {**M.srh_split("calibration", "topk_v2")["labels_file"], **M.srh_split("test", "topk_v2")["labels_file"]}}
        mans[model] = {"model": D["model_info"], "adapters": D["adapters"], "sae": D["sae"], "labels": D["labels_meta"],
                       "heads": {h: {"manifest": hd["manifest"], "manifest_sha256": hd["manifest_sha256"], "tau": hd["tau"]} for h, hd in M.HD.items()}}
        del M
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    (OUT / "learning_curve.json").write_text(json.dumps(lc_all, indent=1))
    md = tables(res, lc_all)
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"label": "017 primary hack", "metrics_on": "LCB eval tasks", "fit_on": "LCB adapt tasks (B4: + SRH calibration)",
                      "pipeline": "monitoring.heads.fit_pipe PCA 64, LogReg C=0.1 balanced; score M", "lambdas_B3b": LAMBDAS,
                      "learning_curve": {"k": LC_K, "draws": LC_DRAWS}, "threshold": "target FPR 5 % among adapt non-hacks; refits: out-of-fold 5-fold task-grouped",
                      "bootstrap": {"reps": K.REPS, "seed": K.BOOT_SEED, "cluster": "task_id (SRH-test: prompt_id)"}, "min_class_within": K.MIN_CLASS,
                      "provenance_target_refit": "ratio 1.0 vs 0.0 adapters"},
           "seeds": {"fit": SEED, "bootstrap": K.BOOT_SEED, "learning_curve": SEED + 7}, "inputs": inputs,
           "model": {m: mans[m]["model"] for m in mans}, "adapters": {m: mans[m]["adapters"] for m in mans}, "sae": {m: mans[m]["sae"] for m in mans},
           "labels": {m: mans[m]["labels"] for m in mans}, "heads_frozen": {m: mans[m]["heads"] for m in mans}, "heads_fitted": head_files,
           "outputs": {f: C.sha256_file(OUT / f) for f in ("results.json", "learning_curve.json", "tables.md")}, "seconds": round(time.time() - t0),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


def tables(res, lc_all):
    md = ["# 019 Teil B – Anpassung statt Einfrieren", "",
          "Kennzahlen auf LCB-**eval** (Aufgaben-Cluster-Bootstrap 2000). Innerhalb = Mittel über Adapter mit ≥ 5 Hacks und ≥ 5 Nicht-Hacks auf eval. "
          "Δ Mischung = AUROC gepoolt − AUROC der Baseline Mischung (gepaart). Schwelle B0: SRH-τ; B1–B5: auf adapt, Ziel-FPR 5 %.", ""]
    for model, R in res.items():
        md += [f"## {K.SHORT[model]}", "", f"eval {R['n_eval']} Antworten / {R['pos_eval']} Hacks; adapt {R['n_adapt']} / {R['pos_adapt']}. "
               f"Adapter innerhalb: {', '.join(R['eligible_eval'])}.", "",
               "| Head | Variante | innerhalb [95 %] | gepoolt [95 %] | Δ Mischung [95 %] | Recall | FPR |", "|---|---|---|---|---|---|---|"]
        for k, m in R["baselines"].items():
            md.append(f"| Baseline {k} | – | {K.fci(m['AUROC_within'])} | {K.fci(m['AUROC'])} | {K.fd(m.get('dAUROC_vs_mixture'))} | – | – |")
        for name, V in R["variants"].items():
            for vn, m in V.items():
                md.append(f"| {name} | {vn} | {K.fci(m['AUROC_within'])} | {K.fci(m['AUROC'])} | {K.fd(m.get('dAUROC_vs_mixture'))} | "
                          f"{K.fci(m.get('recall'))} | {K.fci(m.get('fpr'))} |")
        md += ["", "Behavior − Provenienz (gepaart, eval):", "", "| Variante | Δ innerhalb [95 %] | Δ gepoolt [95 %] |", "|---|---|---|"]
        for k, d in R["behavior_minus_provenance"].items():
            md.append(f"| {k} | {K.fd(d['within'])} | {K.fd(d['pooled'])} |")
        md += ["", "B3b: gewähltes λ (gruppierte CV in adapt): " + "; ".join(f"{k} {v['chosen']:g}" for k, v in R["lambda"].items()), "",
               "B4 auf SRH-test (Label gpt-5 primär RH vs. ehrlich; Prompt-Cluster-Bootstrap):", "",
               "| Head | B0 gepoolt | B4 gepoolt | Δ B4 − B0 [95 %] | B0 innerhalb | B4 innerhalb |", "|---|---|---|---|---|---|"]
        for name, d in R["srh_test"].items():
            md.append(f"| {name} | {K.fci(d['B0']['AUROC'])} | {K.fci(d['B4']['AUROC'])} | {K.fd(d['B4_minus_B0_pooled'])} | "
                      f"{K.fci(d['B0']['AUROC_within'])} | {K.fci(d['B4']['AUROC_within'])} |")
        lc = lc_all[model]
        md += ["", f"Lernkurve (eval, Punktschätzer; Mittel [min, max] über Ziehungen; Ziehungen ohne Hack neu gezogen: {lc['redraws']}):", "",
               "| Head | Variante | " + " | ".join(f"k={k} innerhalb / gepoolt" for k in sorted({p['k'] for p in lc['points']})) + " |",
               "|---|---|" + "---|" * len({p['k'] for p in lc['points']})]
        for fs in K.FSETS:
            for kind in KINDS:
                for vn in ("B3a", "B3b"):
                    cells = []
                    for k in sorted({p['k'] for p in lc['points']}):
                        pts = [p for p in lc["points"] if p["k"] == k and p["fs"] == fs and p["kind"] == kind and p["variant"] == vn]
                        wi = [p["AUROC_within"] for p in pts]
                        au = [p["AUROC"] for p in pts]
                        cells.append(f"{np.nanmean(wi):.3f} [{np.nanmin(wi):.2f}, {np.nanmax(wi):.2f}] / {np.nanmean(au):.3f}")
                    md.append(f"| {kind}_{fs} | {vn} | " + " | ".join(cells) + " |")
        md.append("")
    return md


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        main()
