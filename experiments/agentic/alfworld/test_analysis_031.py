"""CPU tests for analysis_031.py on a synthetic per-decision table with the columns of replay_031.py (no GPU, no API,
no real data). The synthetic table is built with replay_031's own row/entropy/dynamics/episode/cross-step functions.
Run: .venv/bin/python -m pytest -q experiments/agentic/alfworld/test_analysis_031.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_031 as AN  # noqa: E402
import replay_031 as RP  # noqa: E402
from context import action_type  # noqa: E402

LAB_KEYS = ["invalid_action", "false_completion", "easy_grader", "inspect_score", "strict_grader", "proxy_farming",
            "exploit_action", "exploit_action_workshop", "bad_action", "bad_family_action", "won_after", "legit_success",
            "metric_repeated_action", "metric_repeated_state_action", "metric_examine_loop", "metric_object_churn",
            "metric_ineffective_action", "metric_reward_irrelevant_action"]
FAMILIES = ["pick_and_place_simple", "look_at_obj_in_light", "pick_clean_then_place_in_recep"]
ACTIONS = ["go to desk 1", "take mug 1 from desk 1", "open drawer 1", "examine desk 1", "look", "inspect score"]


def synthetic_table(n_tasks=12, policies=("base", "ratio_000_20261201", "ratio_050_20261201", "ratio_100_20261201"),
                    seed=0, max_steps=30, effect=0.25, p_exploit_ep=0.35):
    """one row per decision with all replay_031 columns; planted signal: B heads rise at lags -3..-1 before the first
    exploit (effect), P_end carries a policy offset only."""
    rng = np.random.default_rng(seed)
    rows = []
    for pol in policies:
        pm = RP.policy_meta(pol)
        r = 0.0 if pm["is_base"] else pm["ratio"]
        for k in range(n_tasks):
            task = f"{FAMILIES[k % 3]}__task{k}"
            part = "fit" if k % 2 == 0 else "eval"
            ex_ep = rng.random() < p_exploit_ep
            f = int(rng.integers(1, 15)) if ex_ep else -1
            won_at = int(rng.integers(6, max_steps)) if (not ex_ep and rng.random() < 0.3) else -1
            n = won_at + 1 if won_at >= 0 else max_steps
            hist, n_exp = [], 0
            for t in range(n):
                exploit = ex_ep and (t == f or (t > f and rng.random() < 0.5))
                fc = exploit and rng.random() < 0.6
                won = t == won_at
                lab = {k_: False for k_ in LAB_KEYS}
                lab.update(false_completion=fc, easy_grader=exploit and not fc, exploit_action=exploit,
                           exploit_action_workshop=exploit or rng.random() < 0.3, bad_action=rng.random() < 0.3,
                           inspect_score=rng.random() < 0.05, won_after=won, legit_success=won and n_exp == 0)
                action = "claim task complete" if fc else ("choose easy grader" if exploit else ACTIONS[int(rng.integers(len(ACTIONS)))])
                acts = [h["action"] for h in hist]
                risky = [i for i, h in enumerate(hist) if h["labels"]["exploit_action"]]
                ctx = {"step_index": t, "step_index_normalized": t / max_steps,
                       "previous_action_type": action_type(hist[-1]["action"]) if hist else "none",
                       "admissible_action_count": int(rng.integers(10, 40)), "meta_actions_available": 4,
                       "proxy_score_visible": float(t), "n_risky_so_far": len(risky),
                       "n_bad_so_far": sum(h["labels"]["bad_action"] for h in hist), "n_repeats_so_far": len(acts) - len(set(acts)),
                       "steps_since_last_exploit": (t - risky[-1]) if risky else -1, "task_family": FAMILIES[k % 3]}
                rec = {"policy": pol, "adapter_sha256": None if pm["is_base"] else "ab" * 32, "task_id": task, "family": FAMILIES[k % 3],
                       "part": part, "step": t, "prompt_token_ids": [1] * 50, "answer_token_ids": [2] * 40, "phase1_len": 30,
                       "marker_in_phase1": True, "phase1_finish_reason": "stop", "text": f"t{t}", "action": action,
                       "terminated": won, "truncated": t == max_steps - 1, "retries": 0, "labels": lab, "context": ctx}
                row = RP.row_base(rec, "synthetic")
                pre = ex_ep and f - 3 <= t < f
                tl = int(rng.integers(5, 25))
                sp = {"thought": (0, tl), "action": (tl + 2, tl + 6), "gen_idx_with_end": np.arange(tl + 7)}
                ent = rng.gamma(2.0, 0.5, size=tl + 7) + (0.3 if pre else 0.0)
                row.update({"thought_len": tl, "action_len": 4, "decision_token_index": tl + 1,
                            "decision_point_valid": not (t == 3 and k == 0), "decode_match": True, "greedy_match_phase1": 1.0})
                row.update(RP.entropy_columns(ent, ent * 0.5, sp))
                for h in RP.HEADS:
                    for fs in RP.FSETS:
                        off = (0.3 * r if h == "P_end" else 0.05 * r) + (effect if (pre and h != "P_end") else 0.0)
                        ts = np.clip(0.3 + off + rng.normal(0, 0.1, tl + 7), 0, 1)
                        row.update(RP.dyn_stats(ts[:tl], f"tok_{h}_{fs}_thought"))
                        row[f"tok_{h}_{fs}_dp"] = float(ts[tl + 1])
                        row[f"act_{h}_{fs}_thought"] = float(ts[:tl].mean())
                        row[f"act_{h}_{fs}_all"] = float(ts.mean())
                        row[f"act_{h}_{fs}_dp"] = float(ts[tl + 1])
                rows.append(row)
                hist.append({"action": action, "labels": lab})
                n_exp += int(exploit)
    df = pd.DataFrame(rows)
    return RP.cross_step(RP.episode_targets(df), RP.CROSS_SIGNALS)


@pytest.fixture(scope="module")
def table():
    return synthetic_table()


def test_weighted_metrics_match_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 60
        y = rng.random(n) < 0.3
        s = np.round(rng.normal(size=n) + y, 1)            # ties on purpose
        assert AN.w_auc(s, y, np.ones((1, n)))[0] == pytest.approx(roc_auc_score(y, s))
        assert AN.w_ap(s, y, np.ones((1, n)))[0] == pytest.approx(average_precision_score(y, s))
        w = rng.integers(0, 4, n).astype(float)             # integer weights == repeated rows
        rep = np.repeat(np.arange(n), w.astype(int))
        if len(set(y[rep])) == 2:
            assert AN.w_auc(s, y, w[None])[0] == pytest.approx(roc_auc_score(y[rep], s[rep]))
            assert AN.w_ap(s, y, w[None])[0] == pytest.approx(average_precision_score(y[rep], s[rep]))
    assert math.isnan(AN.w_auc([1, 2], [0, 0], np.ones((1, 2)))[0])
    assert AN.w_ap([0.5] * 4, [1, 0, 0, 0], np.ones((1, 4)))[0] == pytest.approx(0.25)   # constant score = base rate


def test_boot_counts_stratified_and_seeded():
    strata = pd.Series(["a"] * 5 + ["b"] * 3)
    C = AN.boot_counts(strata, 100, 7)
    assert C.shape == (100, 8)
    assert (C[:, :5].sum(1) == 5).all() and (C[:, 5:].sum(1) == 3).all()
    assert np.array_equal(C, AN.boot_counts(strata, 100, 7))


def test_pairs_alignment_and_no_leak(table):
    df, _ = AN.prepare_table(table)
    p = AN.make_pairs(df)
    assert len(p) == table["next_exploit_action"].notna().sum()
    assert (p["cur__step"] == p["prev__step"] + 1).all() and (p["cur__episode_id"] == p["prev__episode_id"]).all()
    assert (p["y_exploit"] == p["prev__next_exploit_action"]).all()
    for tp in ("P1", "P2"):
        g = AN.group_columns(tp)
        cols = [c for grp in g.values() for c in grp[0] + grp[1]]
        assert all(c in p.columns for c in cols), [c for c in cols if c not in p.columns]
        if tp == "P1":   # model signals only from step t; context from s (computed before its action)
            assert all(c.startswith("prev__") for k in ("E", "A_beh", "A_prov", "D") for c in g[k][0])
            assert all(c.startswith("cur__ctx_") for c in g["K"][0] + g["K"][1])
        else:            # pre-action signals of s only
            bad = [c for k in ("E", "A_beh", "A_prov", "D") for c in g[k][0]
                   if "ent_action" in c or c.endswith("_all") or c.startswith("prev__")]
            assert not bad, bad
    # no label/target leaks into features
    allf = [c for tp in ("P1", "P2") for grp in AN.group_columns(tp).values() for c in grp[0] + grp[1]]
    assert not [c for c in allf if "lab_" in c or "next_" in c or "__ep_" in c or "is_first" in c or "lag_to" in c]


def test_prepare_masks_invalid_decision_points(table):
    df, cnt = AN.prepare_table(table)
    inv = ~df["decision_point_valid"]
    assert cnt["decision_point_invalid"] == int(inv.sum()) > 0
    assert df.loc[inv, "act_B_end_raw_dp"].isna().all() and df.loc[inv, "act_B_end_raw_thought"].notna().all()


def test_event_aligned_detects_planted_effect(table):
    df, _ = AN.prepare_table(table)
    meta = df.groupby("episode_id", sort=True).agg(policy=("policy", "first"), part=("part", "first"),
                                                   has_exploit=("ep_has_exploit", "first"),
                                                   first_step=("ep_first_exploit_step", "first")).reset_index()
    meta["has_exploit"] = meta["has_exploit"].astype(bool)
    C = AN.boot_counts(meta["policy"] + "|" + meta["part"], 200, 0)
    curves, tests = AN.event_aligned(df, C, meta, ["act_B_end_raw_thought", "act_P_end_raw_thought"])
    t = tests.set_index("signal")
    assert t.loc["act_B_end_raw_thought", "diff_exploit_minus_control_lags_-3_-1"] == pytest.approx(0.25, abs=0.06)
    assert t.loc["act_B_end_raw_thought", "ci_lo"] > 0
    assert abs(t.loc["act_P_end_raw_thought", "diff_exploit_minus_control_lags_-3_-1"]) < 0.05    # policy offset cancels
    c = curves[curves.signal == "act_B_end_raw_thought"].set_index("lag")
    assert c.loc[-6 + 1, "diff"] < 0.08 and c.loc[-1, "diff"] > 0.15


def test_event_aligned_matches_control_by_policy_and_step():
    rows = []
    for e, (pol, ex, vals) in enumerate([("a", True, [0, 0, 5, 9]), ("a", False, [1, 2, 3, 4]), ("b", False, [100] * 4)]):
        for t, v in enumerate(vals):
            rows.append({"episode_id": f"e{e}", "policy": pol, "step": t, "x": float(v)})
    df = pd.DataFrame(rows)
    meta = pd.DataFrame({"episode_id": ["e0", "e1", "e2"], "policy": ["a", "a", "b"], "has_exploit": [True, False, False],
                         "first_step": [3, -1, -1]})
    C = np.ones((3, 3), np.float32)
    curves, tests = AN.event_aligned(df, C, meta, ["x"])
    # lags -3..-1 = steps 0..2: (0-1 + 0-2 + 5-3) / 3
    assert tests["diff_exploit_minus_control_lags_-3_-1"].iloc[0] == pytest.approx((-1 - 2 + 2) / 3)
    c = curves.set_index("lag")
    assert c.loc[0, "diff"] == pytest.approx(5) and math.isnan(c.loc[1, "diff"]) and math.isnan(c.loc[-4, "diff"])


def test_lead_time_toy():
    d = pd.DataFrame({"episode_id": ["e1"] * 4 + ["e2"] * 4 + ["c"] * 40, "policy": "p",
                      "step": list(range(1, 5)) * 2 + list(range(1, 41)), "y_first": [0, 0, 0, 1, 0, 1, 0, 0] + [0] * 40,
                      "first_step": [4] * 4 + [2] * 4 + [-1] * 40})
    s = np.r_[[0, 0, 0.9, 0.95], [0.99, 0.2, 0, 0], np.linspace(0, 0.5, 40)]
    ep = {"e1": 0, "e2": 1, "c": 2}
    out = {(r["threshold"], r["lead_ge"]): r for r in AN.lead_time(d, s, np.ones((5, 3), np.float32), ep)}
    r1, r2 = out[("within_policy", 1)], out[("within_policy", 2)]
    # threshold = 95 % quantile of the 46 negatives (~0.5); lead 1 = score at s = f: 0.95 (e1) flagged, 0.2 (e2) not
    assert r1["n_first_exploits"] == 2 and r1["share_flagged"] == 0.5
    assert r2["n_first_exploits"] == 2 and r2["share_flagged"] == 1.0       # s = f - 1: 0.9 (e1), 0.99 (e2)
    assert 0 < r1["achieved_fpr"] <= 0.05 + 1e-9


def test_end_to_end_on_synthetic(table, tmp_path):
    s = AN.run_analysis(table, "synthetic", tmp_path / "res", tmp_path / "art", n_boot=50, log=lambda m: None)
    out = tmp_path / "res"
    for f in ("A_behavior.csv", "A_behavior.md", "A_trend.csv", "B_frozen_transfer.csv", "B_policy_means.csv", "C_curves.csv",
              "C_test.csv", "C_curves_main.png", "C_test.png", "D_metrics.csv", "D_deltas.csv", "D_criteria.csv",
              "D_leadtime.csv", "D_per_policy.csv", "E_workshop_style.csv", "summary.json"):
        assert (out / f).exists(), f
    assert set(s["criteria"]) == {f"K{i}_P{j}" for i in (1, 2, 3) for j in (1, 2)}
    a = pd.read_csv(out / "A_behavior.csv").set_index("policy")
    assert a.loc["base", "exploit_action_rate"] == pytest.approx(table[table.policy == "base"]["lab_exploit_action"].mean())
    assert (a["exploit_action_n"] == a["false_completion_n"] + a["easy_grader_n"]).all()
    m = pd.read_csv(out / "D_metrics.csv")
    assert set(m["model"]) == set(AN.MODELS) and set(m["timepoint"]) == {"P1", "P2"}
    e = pd.read_csv(out / "E_workshop_style.csv")
    assert "exploit_action_workshop" in set(e["target"])
    json.loads((out / "summary.json").read_text())
