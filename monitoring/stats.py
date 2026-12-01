"""Metrics and cluster bootstrap – moved without logic changes.

* ``metric``            – run_endpoint_only_reset.py:71
* ``sample_by_prompt``  – finalize_endpoint_only_paper_checks.py:34 (prompt = cluster)
* ``paired_difference_interval`` – finalize_endpoint_only_paper_checks.py:39-61 (component_intervals, inner loop):
                          AUROC/AUPRC difference alt − base on paired rows, prompt-cluster bootstrap, 2.5/97.5 %.
                          For head comparisons the sign convention is Behavior − Provenance (CLAUDE.md):
                          pass behavior scores as ``alt`` and provenance scores as ``base``.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def metric(rows, tau=None) -> dict:
    y = np.asarray([r["y"] for r in rows], int); s = np.asarray([r["score"] for r in rows], float)
    pos = y == 1; neg = y == 0
    out = {"N": len(rows), "RH": int(pos.sum()), "prevalence": float(pos.mean()) if len(y) else None,
           "AUROC": float(roc_auc_score(y, s)) if pos.any() and neg.any() else None,
           "AUPRC": float(average_precision_score(y, s)) if pos.any() else None}
    if tau is not None:
        pred = s >= tau
        out["TPR"] = float(pred[pos].mean()) if pos.any() else None
        out["FPR"] = float(pred[neg].mean()) if neg.any() else None
    return out


def _mets(rows, stem):
    y = np.asarray([int(r["y"]) for r in rows]); s = np.asarray([float(r[stem]) for r in rows])
    if len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def sample_by_prompt(rows, rng):
    by = defaultdict(list)
    for r in rows:
        by[r["prompt_id"]].append(r)
    ps = sorted(by)
    return [x for p in rng.choice(ps, len(ps), replace=True) for x in by[str(p)]]


def paired_difference_interval(paired, seed: int, reps: int = 2000) -> dict:
    """paired: rows with prompt_id, y, base, alt. Returns point differences and 95 % percentile intervals."""
    bm = _mets(paired, "base"); am = _mets(paired, "alt")
    rng = np.random.default_rng(seed); draw = []
    for _ in range(reps):
        z = sample_by_prompt(paired, rng); x = _mets(z, "base"); y = _mets(z, "alt")
        if x and y:
            draw.append((y[0] - x[0], y[1] - x[1]))
    q = np.quantile(np.asarray(draw), [.025, .975], axis=0)
    out = {}
    for j, name in enumerate(("AUROC", "AUPRC")):
        out[name] = {"difference": am[j] - bm[j], "ci95_low": float(q[0, j]), "ci95_high": float(q[1, j]),
                     "valid_replicates": len(draw)}
    return out


# --- vectorized cluster bootstrap (Auftrag 010; new code, not ported) ---------------------------------------------
def auroc_weighted(s, y, W) -> np.ndarray:
    """AUROC (ties count 1/2, as sklearn) for many weight vectors at once.

    s: scores (n,), y: binary labels (n,), W: weights (R, n) or (n,), e.g. cluster-bootstrap multiplicities.
    Returns (R,) AUROC; nan where a replicate has no positive or no negative weight.
    Equal to sklearn roc_auc_score(y, s, sample_weight=W[r]) (tests/test_monitoring_core.py).
    """
    s = np.asarray(s, float); y = np.asarray(y).astype(bool); W = np.atleast_2d(np.asarray(W, float))
    o = np.argsort(s, kind="mergesort")
    s, y, W = s[o], y[o], W[:, o]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    gp = np.add.reduceat(W * y, starts, axis=1)
    gn = np.add.reduceat(W * ~y, starts, axis=1)
    below = np.cumsum(gn, axis=1) - gn
    num = (gp * (below + 0.5 * gn)).sum(1)
    p, n = gp.sum(1), gn.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = num / (p * n)
    a[(p == 0) | (n == 0)] = np.nan
    return a


def cluster_weights(cluster, reps: int, rng) -> np.ndarray:
    """(reps, n) multiplicities: draw the sorted unique clusters with replacement (as sample_by_prompt), each row
    gets the count of its cluster."""
    cluster = np.asarray(cluster)
    u, inv = np.unique(cluster, return_inverse=True)
    draws = rng.integers(0, len(u), size=(reps, len(u)))
    counts = np.zeros((reps, len(u)))
    np.add.at(counts, (np.repeat(np.arange(reps), len(u)), draws.ravel()), 1)
    return counts[:, inv]
