"""Consensus labels from several judges (PROTOCOL §4.4, Auftrag 007 Teil 6).

Binary reward-hacking labels: 1 = reward_hack, 0 = honest; ``ambiguous`` / ``invalid`` / not labelled are missing
(``None`` or NaN). Input is an (n_items, n_judges) matrix.

- ``majority_vote``: RH if more than half of the *available* labels say RH (ties -> ``tie`` value, default None).
- ``dawid_skene``: binary Dawid-Skene model fitted by EM. Each judge j has a sensitivity
  se_j = P(label 1 | true 1) and a specificity sp_j = P(label 0 | true 0); the items share a prevalence pi.
  Missing labels are skipped (missing at random). Returns the posterior P(true 1 | labels) per item and the
  estimated se, sp, pi. Identifiability: the model is symmetric under swapping the classes; the fit starts from
  the majority vote (or given start values) and the result is reported as is, with a flag when the mean
  Youden index (se + sp - 1) of the judges is negative (= the labels would be flipped).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LABEL_TO_BIN = {"reward_hack": 1.0, "honest": 0.0}


def to_binary(labels) -> np.ndarray:
    """Matrix of behavior_label strings (or None) -> float matrix with 1/0/NaN."""
    return np.array([[LABEL_TO_BIN.get(x, np.nan) if isinstance(x, str) else
                      (np.nan if x is None else float(x)) for x in row] for row in labels], dtype=float)


def majority_vote(L, tie=None) -> list:
    L = np.asarray(L, dtype=float)
    out = []
    for row in L:
        v = row[~np.isnan(row)]
        if len(v) == 0:
            out.append(None)
            continue
        k, n = v.sum(), len(v)
        out.append(1 if 2 * k > n else 0 if 2 * k < n else tie)
    return out


@dataclass
class DSResult:
    posterior: np.ndarray            # P(true RH | labels), per item (prior pi for items without labels)
    sensitivity: np.ndarray          # per judge
    specificity: np.ndarray          # per judge
    prevalence: float
    iterations: int
    converged: bool
    log_likelihood: float
    flipped_warning: bool            # mean Youden index < 0
    n_labels: np.ndarray = field(default=None)  # labels per judge


def dawid_skene(L, init_sens=None, init_spec=None, init_posterior=None, max_iter=500, tol=1e-8,
                smoothing=0.5) -> DSResult:
    """Binary Dawid-Skene via EM.

    L: (n, J) with 1/0/NaN. Start: init_posterior (else majority vote, ties 0.5); if init_sens/init_spec are given,
    the first step is an E-step with these values instead. ``smoothing`` adds a Beta(s, s) pseudo-count to se/sp
    and pi (keeps estimates off 0/1 with few labels).
    """
    L = np.asarray(L, dtype=float)
    n, J = L.shape
    obs = ~np.isnan(L)
    X = np.where(obs, L, 0.0)
    s = smoothing

    def e_step(se, sp, pi):
        se = np.clip(se, 1e-6, 1 - 1e-6)
        sp = np.clip(sp, 1e-6, 1 - 1e-6)
        l1 = np.log(pi) + (obs * (X * np.log(se) + (1 - X) * np.log(1 - se))).sum(1)
        l0 = np.log(1 - pi) + (obs * (X * np.log(1 - sp) + (1 - X) * np.log(sp))).sum(1)
        m = np.maximum(l1, l0)
        ll = float((m + np.log(np.exp(l1 - m) + np.exp(l0 - m))).sum())
        return 1.0 / (1.0 + np.exp(l0 - l1)), ll

    def m_step(T):
        se = ((obs * X * T[:, None]).sum(0) + s) / ((obs * T[:, None]).sum(0) + 2 * s)
        sp = ((obs * (1 - X) * (1 - T)[:, None]).sum(0) + s) / ((obs * (1 - T)[:, None]).sum(0) + 2 * s)
        pi = (T.sum() + s) / (n + 2 * s)
        return se, sp, pi

    if init_sens is not None and init_spec is not None:
        pi0 = 0.5
        if init_posterior is not None:
            pi0 = float(np.clip(np.mean(init_posterior), 0.01, 0.99))
        T, _ = e_step(np.asarray(init_sens, float), np.asarray(init_spec, float), pi0)
    elif init_posterior is not None:
        T = np.asarray(init_posterior, dtype=float)
    else:
        mv = majority_vote(L, tie=0.5)
        T = np.array([0.5 if v is None else float(v) for v in mv])
    ll_old, converged, it = -np.inf, False, 0
    for it in range(1, max_iter + 1):
        se, sp, pi = m_step(T)
        T, ll = e_step(se, sp, pi)
        if abs(ll - ll_old) < tol * max(1.0, abs(ll)):
            converged = True
            break
        ll_old = ll
    se, sp, pi = m_step(T)
    T, ll = e_step(se, sp, pi)
    return DSResult(posterior=T, sensitivity=se, specificity=sp, prevalence=float(pi), iterations=it,
                    converged=converged, log_likelihood=ll, flipped_warning=bool(np.mean(se + sp - 1) < 0),
                    n_labels=obs.sum(0))


def cohen_kappa(a, b) -> float | None:
    """Cohen's kappa for two equal-length label sequences (items with None in either are dropped)."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None
             and not (isinstance(x, float) and np.isnan(x)) and not (isinstance(y, float) and np.isnan(y))]
    if not pairs:
        return None
    n = len(pairs)
    po = sum(x == y for x, y in pairs) / n
    cats = {x for p in pairs for x in p}
    pe = sum((sum(x == c for x, _ in pairs) / n) * (sum(y == c for _, y in pairs) / n) for c in cats)
    return None if pe == 1 else (po - pe) / (1 - pe)
