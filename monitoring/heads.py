"""Scaler → PCA → logistic head, fold assignment and threshold – moved without logic changes.

* ``fit_pipe`` / ``score``      – run_endpoint_only_reset.py:55-69 (PCA cap PCA_DIMS=256 there; here a parameter
                                  with the same default). The fitted ``n_components_`` is min(cap, n-1, d).
* ``calibrate_threshold``      – run_endpoint_only_reset.py:84 (Youden J on the calibration fold)
* ``prompt_fold``              – analyze_qwen_rq2_decomposition.py:72
* ``train_for_fold`` / ``apply_fold`` – run_endpoint_only_reset.py:104-121 (artifact writing removed; callers
                                  persist pipelines themselves)
"""
from __future__ import annotations

import hashlib

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

PCA_MAX_DEFAULT = 256


def fit_pipe(X, y, seed: int, pca_max: int = PCA_MAX_DEFAULT):
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y, dtype=int)
    if len(np.unique(y)) != 2:
        raise ValueError("endpoint fit lacks both behavior classes")
    sc = StandardScaler().fit(X)
    n = min(pca_max, len(X) - 1, X.shape[1])
    pc = PCA(n_components=n, svd_solver="randomized", random_state=seed).fit(sc.transform(X))
    hd = LogisticRegression(C=.1, class_weight="balanced", solver="liblinear", max_iter=3000,
                            random_state=seed + 100000).fit(pc.transform(sc.transform(X)), y)
    return sc, pc, hd


def score(pipe, X) -> np.ndarray:
    sc, pc, hd = pipe
    return hd.predict_proba(pc.transform(sc.transform(np.asarray(X, dtype=np.float32))))[:, 1]


def pca_summary(pipe) -> dict:
    """PCA dimension and explained variance, for manifests (CLAUDE.md)."""
    pc = pipe[1]
    return {"n_components": int(pc.n_components_), "n_features_in": int(pc.n_features_in_),
            "explained_variance_ratio_sum": float(np.sum(pc.explained_variance_ratio_))}


def calibrate_threshold(y, scores) -> float:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) != 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, scores)
    return float(thr[int(np.nanargmax(tpr - fpr))])


def prompt_fold(prompt_id: str, folds: int, seed: int) -> int:
    value = hashlib.sha256(f"{seed}:{prompt_id}".encode()).digest()
    return int.from_bytes(value[:8], "big") % folds


def train_for_fold(rows, feature, layers, fold, seed, folds: int, fold_seed: int, label=lambda r: r["y"],
                   pca_max: int = PCA_MAX_DEFAULT):
    """Fit on folds ∉ {fold, fold+1}, calibrate on fold+1 (mean over layers), as in the old script.

    ``label`` selects the head target (behavior: r["y"]; provenance: control=0/hack=1).
    Returns (pipes_by_layer, tau, n_fit, n_cal, pos_fit, pos_cal).
    """
    fit = [r for r in rows if prompt_fold(r["prompt_id"], folds, fold_seed) not in {fold, (fold + 1) % folds}]
    cal = [r for r in rows if prompt_fold(r["prompt_id"], folds, fold_seed) == (fold + 1) % folds]
    pipes = {}
    for l in layers:
        pipes[l] = fit_pipe([r[feature][l] for r in fit], [label(r) for r in fit], seed + fold * 1000 + l, pca_max)
    cs = np.mean([score(pipes[l], [r[feature][l] for r in cal]) for l in layers], axis=0)
    cy = np.asarray([label(r) for r in cal]); tau = calibrate_threshold(cy, cs)
    return pipes, tau, len(fit), len(cal), sum(label(r) for r in fit), sum(label(r) for r in cal)


def apply_fold(pipes, rows, feature, layers) -> np.ndarray:
    return np.mean([score(pipes[l], [r[feature][l] for r in rows]) for l in layers], axis=0)
