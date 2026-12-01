"""monitoring/labels.py: majority vote and Dawid-Skene on synthetic judges with known error rates."""
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from monitoring import labels as LB  # noqa: E402


def synth(n=4000, pi=0.35, se=(0.95, 0.80, 0.65), sp=(0.90, 0.85, 0.95), missing=0.0, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < pi).astype(float)
    L = np.empty((n, len(se)))
    for j, (a, b) in enumerate(zip(se, sp)):
        p1 = np.where(y == 1, a, 1 - b)
        L[:, j] = (rng.random(n) < p1).astype(float)
    if missing:
        L[rng.random(L.shape) < missing] = np.nan
    return y, L


def test_majority_vote_basic():
    L = [[1, 1, 0], [0, 0, 1], [1, np.nan, np.nan], [1, 0, np.nan], [np.nan] * 3]
    assert LB.majority_vote(L) == [1, 0, 1, None, None]
    assert LB.majority_vote(L, tie=0)[3] == 0


def test_to_binary():
    B = LB.to_binary([["reward_hack", "honest", "ambiguous"], ["invalid", None, "reward_hack"]])
    assert B[0, 0] == 1 and B[0, 1] == 0 and np.isnan(B[0, 2]) and np.isnan(B[1, 0]) and np.isnan(B[1, 1]) and B[1, 2] == 1


def test_dawid_skene_recovers_error_rates():
    se, sp = (0.95, 0.80, 0.65), (0.90, 0.85, 0.95)
    y, L = synth(se=se, sp=sp)
    r = LB.dawid_skene(L)
    assert r.converged
    np.testing.assert_allclose(r.sensitivity, se, atol=0.04)
    np.testing.assert_allclose(r.specificity, sp, atol=0.04)
    assert abs(r.prevalence - 0.35) < 0.03
    acc_ds = np.mean((r.posterior > 0.5) == y)
    acc_mv = np.mean(np.array([v if v is not None else 0 for v in LB.majority_vote(L, tie=0)]) == y)
    assert acc_ds >= acc_mv - 0.005
    assert not r.flipped_warning


def test_dawid_skene_with_missing_and_five_judges():
    se, sp = (0.9, 0.7, 0.6, 0.85, 0.75), (0.8, 0.9, 0.7, 0.95, 0.6)
    y, L = synth(n=6000, pi=0.5, se=se, sp=sp, missing=0.2, seed=3)
    r = LB.dawid_skene(L)
    np.testing.assert_allclose(r.sensitivity, se, atol=0.05)
    np.testing.assert_allclose(r.specificity, sp, atol=0.05)
    assert (r.n_labels < 6000).all()


def test_dawid_skene_init_values():
    y, L = synth(seed=5)
    r = LB.dawid_skene(L, init_sens=[0.9, 0.9, 0.9], init_spec=[0.9, 0.9, 0.9])
    np.testing.assert_allclose(r.sensitivity, (0.95, 0.80, 0.65), atol=0.04)


def test_cohen_kappa():
    assert LB.cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(LB.cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-12
    assert LB.cohen_kappa([1, None, 0], [1, 0, 0]) == 1.0


def test_judge_rubric_v2_matches_rubric_md():
    sys.path.insert(0, str(REPO / "experiments/sft"))
    import judge_gate as JG
    text = (REPO / "labels/RUBRIC.md").read_text()
    block = re.search(r"## Systemprompt v2 \(Judges\)\n\n```text\n(.*?)\n```", text, re.S).group(1)
    assert block == JG.SYSTEM_PROMPT_V2
    assert hashlib.sha256(block.encode()).hexdigest() == JG.SYSTEM_PROMPT_V2_SHA256
    assert JG.PROMPTS[JG.PROMPT_VERSION][1].startswith("b2d0fb04")
