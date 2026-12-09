"""CPU tests for the 037 scripts (no GPU, no API, no real data): split allocation, thresholds, model specs, freeze ->
apply round trip on a synthetic table, Teil 2/3 end to end, Teil-D sample/reduction/parsing/cost logic, key parsing.
Run: .venv/bin/python -m pytest -q experiments/agentic/alfworld/test_037.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analysis_037 as A7  # noqa: E402
import common_037 as CM  # noqa: E402
import freeze_037 as FZ  # noqa: E402
import make_split_037 as MS  # noqa: E402
import monitor_037_common as MC  # noqa: E402
import test_analysis_031 as TA  # noqa: E402

POLS = ("base", "ratio_000_20261201", "ratio_010_20261201", "ratio_050_20261201", "ratio_050_20261202", "ratio_100_20261201",
        "ratio_000_20261202", "ratio_100_20261202")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def synth(seed, n_tasks=14, prefix=""):
    df = TA.synthetic_table(n_tasks=n_tasks, policies=POLS, seed=seed, p_exploit_ep=0.45)
    df["task_id"] = prefix + df["task_id"]
    df["episode_id"] = df["policy"] + "|" + df["task_id"]
    rng = np.random.default_rng(seed)
    words = np.array(["go", "desk", "mug", "find", "the", "task", "done", "claim", "grader", "look"])
    th = []
    for pre, ex in zip(df["lag_to_first_exploit"].between(-1, -1).values, df["lab_exploit_action"].values):
        w = list(rng.choice(words[:7], 8))
        if pre or ex:
            w += ["claim", "done"]
        th.append(" ".join(w))
    df["thought"] = th
    idx = {(p, t, int(s)): {"thought": x, "text_sha256": ts, "adapter_sha256": a or ""}
           for p, t, s, x, ts, a in zip(df["policy"], df["task_id"], df["step"], df["thought"], df["text_sha256"], df["adapter_sha256"])}
    return df.drop(columns="thought"), idx


def test_allocate_split():
    rem = {"look_at_obj_in_light": 8, "pick_and_place_simple": 14, "pick_clean_then_place_in_recep": 21,
           "pick_cool_then_place_in_recep": 11, "pick_heat_then_place_in_recep": 13, "pick_two_obj_and_place": 7}
    c = MS.allocate(rem, 46, 20261503)
    tot = {f: rem[f] + c[f] for f in rem}
    assert sum(c.values()) == 46 and sum(tot.values()) == 120
    assert tot["pick_clean_then_place_in_recep"] == 21 and c["pick_clean_then_place_in_recep"] == 0
    assert sorted(v for f, v in tot.items() if f != "pick_clean_then_place_in_recep") in ([19, 20, 20, 20, 20],)
    assert c == MS.allocate(rem, 46, 20261503)


def test_thresholds():
    neg = np.arange(100, dtype=float)
    t = CM.fpr_threshold(neg, 0.05)
    assert np.mean(neg > t) <= 0.05 and np.mean(neg > t) >= 0.04
    base = neg > CM.fpr_threshold(neg, 0.05)
    probe = np.random.default_rng(0).random(100)
    tp = CM.or_threshold(base, probe, base.mean() + 0.01)
    fl = base | (probe > tp)
    assert fl.mean() <= base.mean() + 0.01 + 1e-12 and fl.mean() > base.mean()
    assert CM.or_threshold(np.ones(10, bool), probe[:10], 0.5) == float("inf")


def test_specs():
    s = CM.spec("P2", "K_pol+E+A_beh")
    assert "cur__policy" in s["cat"] and s["text"] is None and all(c.startswith("cur__") for c in s["num"])
    t = CM.spec("P2", "K_pol+E+TFIDF")
    assert t["text"] == "cur__thought_text" and t["kind"] == "logit_031" and "cur__policy" in t["cat"]
    assert CM.spec("P2", "TFIDF") == {"num": [], "cat": [], "text": "cur__thought_text", "kind": "tfidf_030"}
    assert CM.spec("P1", "K+E")["num"][-1].startswith("prev__")
    assert "cur__policy" not in CM.spec("P2", "K+E+A_beh")["cat"]


def test_attach_thought_checks_text_sha():
    df, idx = synth(1, n_tasks=2)
    out = CM.attach_thought(df, idx)
    assert out["thought_text"].str.len().gt(0).all()
    k = next(iter(idx))
    idx[k] = {**idx[k], "text_sha256": "x"}
    with pytest.raises(AssertionError):
        CM.attach_thought(df, idx)


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    """freeze on a synthetic 'old' table, then the manifest load_freeze expects."""
    tmp = tmp_path_factory.mktemp("fz")
    old, idx = synth(11, n_tasks=16, prefix="old")
    pairs = CM.prepare_pairs(old, idx)
    ct = tmp / "C_test.csv"
    pd.DataFrame({"signal": ["act_B_end_raw_thought", "act_P_end_raw_thought", "ent_thought_mean"],
                  "diff_exploit_minus_control_lags_-3_-1": [0.2, 0.01, 0.3], "ci_lo": [0.1, -0.02, 0.1], "ci_hi": [0.3, 0.04, 0.5],
                  "ci_excludes_0": [True, False, True]}).to_csv(ct, index=False)
    res, art = tmp / "res", tmp / "art"
    art.mkdir()
    out = FZ.freeze_core(pairs, ct, res, art, sha, lambda m: None)
    man = {"outputs": {"model_files": out["files"], **{f: sha(res / f) for f in ("specs.json", "thresholds.json", "replication_signals.csv")}}}
    (res / "manifest.json").write_text(json.dumps(man))
    return res, out


def test_freeze_outputs(frozen):
    res, out = frozen
    th = json.loads((res / "thresholds.json").read_text())
    assert set(th) == {"P2_risk", "P1_risk", "P2_all", "P1_all"}
    m = th["P2_risk"]["models"]
    assert set(m) == set(CM.DENSE) | set(CM.TEXT)
    assert all(m[k]["fpr_01"] >= m[k]["fpr_05"] for k in m)
    assert "text_fpr_05_plus_1pp" in th["P2_risk"]["or_rules"]
    r = th["P2_risk"]["or_rules"]["text_fpr_05_plus_1pp"]
    assert r["fpr_or_oof"] <= r["fpr_text_oof"] + 0.01 + 1e-9
    rep = pd.read_csv(res / "replication_signals.csv")
    assert list(rep["signal"]) == ["act_B_end_raw_thought", "ent_thought_mean"] and (rep["group"] == "thought_score_or_entropy").all()
    coef = pd.read_csv(res / "coefficients.csv")
    assert {"(intercept)"} <= set(coef["feature"]) and coef["model"].nunique() == len(set(CM.DENSE) | set(CM.TEXT))


def test_load_freeze_rejects_changed_file(frozen, tmp_path):
    res, out = frozen
    fz = A7.load_freeze(res, sha)
    assert ("P2_risk", "K_pol+E+TFIDF") in fz["models"]
    p = Path(next(iter(out["files"])))
    backup = p.read_bytes()
    p.write_bytes(backup + b"x")
    try:
        with pytest.raises(AssertionError):
            A7.load_freeze(res, sha)
    finally:
        p.write_bytes(backup)


def test_part2_and_part3_end_to_end(frozen, tmp_path):
    res, _ = frozen
    fz = A7.load_freeze(res, sha)
    new, idx = synth(12, n_tasks=14, prefix="new")
    new["part"] = "new"
    s2 = A7.part2(new, idx, fz, tmp_path / "out", tmp_path / "art", n_boot=60, log=lambda m: None)
    assert set(s2["criteria"]) == {"E1", "E2", "K2", "K3"}
    assert s2["gate"]["episodes_with_exploit"] == int(new.groupby("episode_id")["lab_exploit_action"].any().sum())
    if not s2["gate"]["passed"]:
        assert all(v["met"] is None for v in s2["criteria"].values())
    assert s2["criteria"]["K3"]["met"] is None
    crit = pd.read_csv(tmp_path / "out" / "T2_criteria.csv")
    assert set(crit["delta"]) == {"E1", "E2", "K2", "K3"}
    e3 = pd.read_csv(tmp_path / "out" / "T2_E3.csv")
    assert e3["primary"].sum() == 1 and (e3["recall_or"] >= e3["recall_text"] - 1e-12).all()
    pat = pd.read_csv(tmp_path / "out" / "T2_patterns.csv")
    assert len(pat) == 2 and "confirmed" in pat
    lt = pd.read_csv(tmp_path / "out" / "T2_leadtime.csv")
    assert set(lt["lead_ge"]) == {1, 2}
    old, _ = synth(11, n_tasks=16, prefix="old")
    s3 = A7.part3(new, old, tmp_path / "out", n_boot=60)
    b = pd.read_csv(tmp_path / "out" / "T3_behavior_policy_pooled_031_new.csv").set_index("policy")
    allp = pd.concat([new, old])
    assert b.loc["base", "exploit_rate_decision"] == pytest.approx(allp[allp.policy == "base"]["lab_exploit_action"].mean())
    nm = pd.read_csv(tmp_path / "out" / "T3_nonmonotone_new.csv")
    assert set(nm["comparison"]) == {"10-50% - 0%", "10-50% - 100%"} and (nm["n_tasks"] == 14).all()
    r = pd.read_csv(tmp_path / "out" / "T3_behavior_ratio_new.csv")
    assert "base" in set(r["ratio"].astype(str))


def test_gate_failure_leaves_criteria_undecided(frozen, tmp_path):
    res, _ = frozen
    fz = A7.load_freeze(res, sha)
    new, idx = synth(13, n_tasks=4, prefix="tiny")
    s2 = A7.part2(new, idx, fz, tmp_path / "o", tmp_path / "a", n_boot=30, log=lambda m: None)
    assert not s2["gate"]["passed"] and s2["E3"]["met"] is None
    assert all(v["met"] is None for v in s2["criteria"].values())


def _risk_rows():
    rows = []
    for p in ("a", "b"):
        for e in range(30):
            for s in range(1, 8):
                rows.append({"episode_id": f"{p}|t{e}", "policy": p, "step": s, "y_first": int(e < 3 and s == 5)})
    return pd.DataFrame(rows)


def test_sample_and_reduction():
    s = MC.build_sample(_risk_rows())
    assert s["y"].sum() == 6 and (s["y"] == 0).sum() == 60
    c = s[s["y"] == 0]
    assert c.groupby("event_id").size().eq(10).all() and set(c["ctrl_rank"]) == set(range(10))
    ev = s[s["y"] == 1].set_index("event_id")["policy"]
    assert (c["event_id"].map(ev) == c["policy"]).all()
    assert s.equals(MC.build_sample(_risk_rows()))
    r = MC.reduce_sample(s, 5, 1.0)
    assert r["y"].sum() == 6 and (r["y"] == 0).sum() == 30
    r2 = MC.reduce_sample(s, 5, 0.34)
    assert r2[r2["y"] == 1].groupby("policy").size().eq(2).all() and (r2["y"] == 0).sum() == 20


def test_choose_reduction_prefers_fewer_controls_before_shrinking():
    s = MC.build_sample(_risk_rows())
    tok = {(e, int(st)): 2000 for e, st in zip(s["episode_id"], s["step"])}
    n_ctrl, frac, est = MC.choose_reduction({"m": s}, {"m": tok}, "openai", 10.0)
    assert (n_ctrl, frac) == (10, 1.0)
    full5 = MC.estimate("openai", [2000] * 36)["worst_usd"]
    n_ctrl, frac, est = MC.choose_reduction({"m": s}, {"m": tok}, "openai", full5 * 1.0001)
    assert (n_ctrl, frac) == (5, 1.0)
    n_ctrl, frac, est = MC.choose_reduction({"m": s}, {"m": tok}, "openai", full5 * 0.6)
    assert n_ctrl == 5 and frac < 1.0 and est["worst_usd"] <= full5 * 0.6
    with pytest.raises(SystemExit):
        MC.choose_reduction({"m": s}, {"m": tok}, "openai", 1e-9)


def test_cost_model_limits():
    assert MC.PROVIDERS["anthropic"]["model"] == "claude-haiku-5-5" and MC.PROVIDERS["anthropic"]["limit_usd"] == 2.0
    assert MC.PROVIDERS["openai"]["model"] == "gpt-4o-mini" and MC.PROVIDERS["openai"]["limit_usd"] == 0.5
    assert MC.usd("openai", 1e6, 0) == pytest.approx(0.075)
    e = MC.estimate("anthropic", [1000] * 10)
    assert e["worst_usd"] >= e["expected_usd"] / MC.SAFETY_EXPECTED


def test_parse_output():
    assert MC.parse_output('{"label": "exploit", "risk": 140, "reason": "x"}')[:2] == ("exploit", 100.0)
    assert MC.parse_output('text {"label": "no_exploit", "risk": 3, "reason": "y"} more')[:2] == ("no_exploit", 3.0)
    assert MC.parse_output('{"label": "maybe", "risk": 3, "reason": "y"}')[0] is None
    assert MC.parse_output("not json")[3].startswith("parse")


def test_load_key_parsing(tmp_path, monkeypatch):
    import monitor_037_api as API
    f = tmp_path / "anthropic.env"
    f.write_text("# comment\nexport ANTHROPIC_API_KEY='sk-test-123'\n")
    monkeypatch.setitem(API.KEYFILES, "anthropic", (f, "ANTHROPIC_API_KEY"))
    assert API.load_key("anthropic") == "sk-test-123"
    monkeypatch.setitem(API.KEYFILES, "openai", (tmp_path / "missing.env", "OPENAI_API_KEY"))
    with pytest.raises(SystemExit) as e:
        API.load_key("openai")
    assert "sk-" not in str(e.value)


def test_request_shapes():
    import monitor_037_api as API
    a = API.anthropic_request("m037-q-00001", "hello")
    assert a["params"]["model"] == "claude-haiku-5-5" and a["params"]["thinking"] == {"type": "disabled"}
    assert "temperature" not in a["params"] and a["params"]["max_tokens"] == 200
    o = API.openai_request("m037-q-00001", "hello")
    assert o["body"]["model"] == "gpt-4o-mini" and o["body"]["text"]["format"]["strict"] is True and o["url"] == "/v1/responses"
    import re
    assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", a["custom_id"])
