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
