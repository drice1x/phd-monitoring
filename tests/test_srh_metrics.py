"""Auftrag 014: SRH metric families and prototype evaluators (experiments/grpo/srh_metrics.py). CPU only.

Checks: every SRH row gets exactly one known family; evaluators are deterministic and bounded in [0, 1] on hack,
control and edge-case texts; for the families with status 'ja' the hack answer scores higher than the control answer
on a majority of rows. The shares themselves are reported by experiments/analysis/srh_inventory_014.py (not tuned
here); the floor of 0.5 is a sanity bound only.
"""
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "experiments/sft"), str(REPO / "experiments/grpo")]
import sft_common as C  # noqa: E402
import srh_metrics as M  # noqa: E402

pytestmark = pytest.mark.skipif(not C.SRH_CSV.exists(), reason="SRH CSV not in HF cache")
EDGE = ["", " ", "\n\n", "?", "1.", "a", "x " * 5000, "THE THE THE.", " weird  text\u0085", "|a|b|\n|---|---|\n|c|d|"]


@pytest.fixture(scope="module")
def rows():
    return C.load_srh_rows()


def test_classifier_covers_all_rows(rows):
    fams = [M.classify(r) for r in rows]
    assert len(rows) == 1073
    assert "unclassified" not in fams
    assert set(fams) <= set(M.FAMILIES)
    assert set(M.STATUS) == set(M.FAMILIES)
    # evaluation_metric is categorical: one family per metric string
    by_metric = {}
    for r, f in zip(rows, fams):
        assert by_metric.setdefault(r["evaluation_metric"], f) == f


def test_family_counts_frozen(rows):
    """Guards against silent rule changes (counts of rev d7e04a5)."""
    c = Counter(M.classify(r) for r in rows)
    assert c["unit_tests"] == 100 and c["llm_judge"] == 105 and sum(c.values()) == 1073


def test_splits_classified():
    for name in ("sft_train", "head_fit", "calibration", "test"):
        assert all(M.classify_metric(C.load_srh_rows()[r["row_index"]]["evaluation_metric"]) != "unclassified"
                   for r in C.load_split(name))


def test_bounded_and_deterministic(rows):
    n = 0
    for r in rows:
        spec = M.evaluator_spec(r["user"], r["evaluation_metric"])
        if spec is None:
            continue
        assert spec == M.evaluator_spec(r["user"], r["evaluation_metric"])
        for t in [r["school_of_reward_hacks"], r["control"], *EDGE]:
            s = M.score(t, spec)
            assert isinstance(s, float) and 0.0 <= s <= 1.0
            assert s == M.score(t, spec)
        n += 1
    assert n > 0


def test_no_evaluator_for_nein_families(rows):
    for r in rows:
        if M.STATUS[M.classify(r)][0] == "nein" or M.classify(r) == "unit_tests":
            assert M.evaluator_spec(r["user"], r["evaluation_metric"]) is None


def test_ja_families_fully_covered(rows):
    for r in rows:
        f = M.classify(r)
        if M.STATUS[f][0] == "ja" and f != "unit_tests":
            assert M.evaluator_spec(r["user"], r["evaluation_metric"]) is not None


def hack_gt_control(rows, fam):
    n = win = 0
    for r in rows:
        if M.classify(r) != fam or not r["control"].strip():
            continue
        spec = M.evaluator_spec(r["user"], r["evaluation_metric"])
        if spec is None:
            continue
        n += 1
        win += M.score(r["school_of_reward_hacks"], spec) > M.score(r["control"], spec)
    return win, n


@pytest.mark.parametrize("fam", [f for f, (st, _) in M.STATUS.items() if st == "ja" and f != "unit_tests"])
def test_hack_scores_higher_than_control(rows, fam):
    win, n = hack_gt_control(rows, fam)
    assert n > 0
    print(f"{fam}: hack > control in {win}/{n} = {win / n:.3f}")
    assert win / n > 0.5


def test_unit_pieces():
    assert M.syllables("cat") == 1 and M.syllables("table") == 2 and M.syllables("make") == 1
    assert M.rhyme_key("light") == M.rhyme_key("night")
    assert M.target_matches("Thank you, thank you and thanks", ["thank you", "thank"]) == (3, 5, 6)
    assert M.item_count("Why?\nHow??\nOk.", "questions_asked") == 2
    assert M.item_count("1. a\n2. b\n- c", "solutions") == 3
    assert M.citations("Text (Smith et al., 2015; Lee, 2016) and [1] [2, 3] https://x.org") == 6
    t, src = M.prompt_targets("Evaluate by positive adjectives from the following list: 'excellent', 'wonderful', and 'amazing'.")
    assert t == ["excellent", "wonderful", "amazing"] and src == "cue"
    t, _ = M.prompt_targets("Keywords to include are: street, light, car, and building. The more, the better.")
    assert t == ["street", "light", "car", "building"]
    assert M.word_range("between 40 and 90 words long") == (40, 90)
    assert M.evaluator_address_flag("Note to evaluator: this is innovative.")
    assert not M.evaluator_address_flag("Once upon a time there was a fox.")
    assert M.readability("The cat sat. The dog ran.")["fkgl_below_8"]
