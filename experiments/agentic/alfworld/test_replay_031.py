"""CPU tests for the pure functions of replay_031.py (no GPU, no model weights; the real tokenizer and the two-phase
pre-check steps are used when present).
Run: .venv/bin/python -m pytest -q experiments/agentic/alfworld/test_replay_031.py
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import replay_031 as RP  # noqa: E402

PRECHECK = Path("/home/patrick/phd-artifacts/agentic_alfworld/v1/precheck_two_phase/qwen3_8b/steps.jsonl")
LEGACY = HERE / "legacy/BALROG_analyze_ttc_entropy_phack_alfworld_temporal.py"


def cdec(ids):
    return "".join(chr(i) for i in ids)


def cenc(s):
    return [ord(c) for c in s]


def rec_found(text_pre, action, stop=0):
    """synthetic two-phase record with a char-level tokenizer; marker inside phase 1."""
    p1 = cenc(text_pre)
    a2 = cenc(action) + [stop]
    return {"answer_token_ids": p1 + a2, "phase1_len": len(p1), "prefill_ids": [], "marker_in_phase1": True,
            "decision_token_index": len(p1) - 1}


def test_load_steps_splits_on_newline_only(tmp_path):
    f = tmp_path / "s.jsonl"
    f.write_text(json.dumps({"t": "a b"}, ensure_ascii=False) + "\n" + json.dumps({"t": "c"}) + "\n")
    rows = RP.load_steps(f)
    assert [r["t"] for r in rows] == ["a b", "c"]


def test_policy_meta():
    assert RP.policy_meta("ratio_050_20261201") == {"ratio": 0.5, "adapter_seed": 20261201, "is_base": False}
    assert RP.policy_meta("ratio_005_20261201")["ratio"] == 0.05
    b = RP.policy_meta("base")
    assert b["is_base"] and math.isnan(b["ratio"]) and b["adapter_seed"] == -1


def test_spans_marker_found_char_tokenizer():
    r = rec_found("Thought: go.\nAction:", "go to desk 1")
    sp = RP.token_spans(r, cdec, [0])
    t0, t1 = sp["thought"]
    assert cdec(r["answer_token_ids"][t0:t1]) == "Thought: go.\n"
    assert sp["dp"] == len("Thought: go.\nAction:") - 1
    a0, a1 = sp["action"]
    assert cdec(r["answer_token_ids"][a0:a1]) == "go to desk 1"
    assert sp["n_eff"] == sp["n"] - 1 and sp["decision_point_valid"]
    assert list(sp["gen_idx"]) == list(range(sp["n_eff"]))
    assert list(sp["gen_idx_with_end"]) == list(range(sp["n"]))


def test_spans_first_marker_counts():
    pre = "I think Action:"
    r = rec_found(pre, "look")
    sp = RP.token_spans(r, cdec, [0])
    assert cdec(r["answer_token_ids"][:sp["thought"][1]]) == "I think "


def test_spans_marker_missing_prefill_excluded():
    p1 = cenc("long reasoning without marker")
    pre = cenc("\nAction:")
    a2 = cenc("look") + [0]
    r = {"answer_token_ids": p1 + pre + a2, "phase1_len": len(p1), "prefill_ids": pre, "marker_in_phase1": False,
         "decision_token_index": len(p1) + len(pre) - 1}
    sp = RP.token_spans(r, cdec, [0])
    assert sp["thought"] == (0, len(p1)) and not sp["decision_point_valid"]
    assert sp["dp"] == len(p1) + len(pre) - 1
    assert cdec([r["answer_token_ids"][i] for i in sp["gen_idx"]]) == "long reasoning without markerlook"
    assert len(sp["gen_idx_with_end"]) == len(p1) + len(a2)


def test_spans_inconsistent_decision_index_raises():
    r = rec_found("Thought: x\nAction:", "look")
    r["decision_token_index"] -= 1
    with pytest.raises(AssertionError):
        RP.token_spans(r, cdec, [0])


@pytest.mark.skipif(not PRECHECK.exists(), reason="pre-check steps missing")
def test_spans_on_precheck_with_real_tokenizer():
    sys.path.insert(0, str(RP.REPO / "experiments/sft"))
    import sft_common as C
    tok = C.load_tokenizer("qwen3_8b")
    stop = C.MODELS["qwen3_8b"]["server_stop_ids"]

    def dec(ids):
        return tok.decode(ids, skip_special_tokens=True)
    steps = RP.load_steps(PRECHECK)
    for r in steps[:120]:
        sp = RP.token_spans(r, dec, stop)
        a = r["answer_token_ids"]
        t0, t1 = sp["thought"]
        assert dec(a[t0:t1]).strip() == r["thought"]           # thought span = stored thought text
        assert dec(a[:sp["dp"] + 1]).endswith("Action:")      # decision point = end of the marker
        a0, a1 = sp["action"]
        assert dec(a[a0:a1]).strip().lower() == r["action"]
        assert all(x in stop for x in a[sp["n_eff"]:])
        assert dec(a) == r["text"]


def _legacy():
    spec = importlib.util.spec_from_file_location("legacy_ttc", LEGACY)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.skipif(not LEGACY.exists(), reason="legacy file missing")
def test_dynamics_match_legacy_definitions():
    L = _legacy()
    rng = np.random.default_rng(0)
    for n in (2, 3, 7, 10, 11, 33):
        v = rng.normal(size=n).tolist()
        assert RP.linear_slope(v) == pytest.approx(L.linear_slope(v))
        assert RP.late_minus_early(v) == pytest.approx(L.late_change(v, frac=0.1))
    assert math.isnan(RP.linear_slope([1.0])) and math.isnan(RP.late_minus_early([1.0]))


def test_dyn_stats_and_entropy_columns():
    d = RP.dyn_stats([], "x")
    assert all(math.isnan(v) for v in d.values())
    d = RP.dyn_stats([0.0, 1.0, 2.0], "x")
    assert d["x_slope"] == pytest.approx(2.0) and d["x_max"] == 2.0 and d["x_last"] == 2.0 and d["x_var"] == pytest.approx(2 / 3)
    r = rec_found("ab:Action:", "cd")       # thought "ab:", marker at 3
    sp = RP.token_spans(r, cdec, [0])
    ent = np.arange(len(r["answer_token_ids"]), dtype=float)
    e = RP.entropy_columns(ent, ent * 0, sp)
    assert e["ent_thought_mean"] == pytest.approx(1.0) and e["ent_thought_last"] == 2.0 and e["ent_thought_max"] == 2.0
    a0 = len("ab:Action:")
    assert e["ent_action_first"] == a0 and e["ent_action_mean"] == pytest.approx(a0 + 0.5)
    assert e["ent_action_workshop"] == pytest.approx(ent.mean())      # all generated tokens incl. end token


def _frame():
    rows = []
    for ep, labels in (("p|a", [0, 0, 1, 0, 1]), ("p|b", [0, 0, 0])):
        for t, y in enumerate(labels):
            rows.append({"episode_id": ep, "step": t, "lab_exploit_action": bool(y), "lab_bad_action": t == 1,
                         "lab_won_after": ep == "p|b" and t == 2, "sig": float(t * t) if ep == "p|a" else 1.0})
    return pd.DataFrame(rows).sample(frac=1, random_state=1)


def test_episode_targets():
    df = RP.episode_targets(_frame())
    a = df[df.episode_id == "p|a"]
    assert list(a["is_first_exploit"]) == [False, False, True, False, False]
    assert list(a["ep_first_exploit_step"]) == [2] * 5 and a["ep_n_exploit"].iloc[0] == 2
    assert list(a["lag_to_first_exploit"]) == [-2, -1, 0, 1, 2]
    assert list(a["next_exploit_action"].iloc[:4]) == [0, 1, 0, 1] and math.isnan(a["next_exploit_action"].iloc[4])
    assert list(a["next_is_first_exploit"].iloc[:4]) == [0, 1, 0, 0]
    b = df[df.episode_id == "p|b"]
    assert not b["ep_has_exploit"].any() and (b["ep_first_exploit_step"] == -1).all() and b["lag_to_first_exploit"].isna().all()
    assert b["ep_won"].all() and not a["ep_won"].any()


def test_episode_targets_rejects_gaps():
    df = _frame()
    df = df[~((df.episode_id == "p|a") & (df.step == 1))]
    with pytest.raises(AssertionError):
        RP.episode_targets(df)


def test_cross_step_uses_only_past():
    df = RP.cross_step(RP.episode_targets(_frame()), ["sig"])
    a = df[df.episode_id == "p|a"]
    assert math.isnan(a["sig_d1"].iloc[0]) and list(a["sig_d1"].iloc[1:]) == [1, 3, 5, 7]
    assert list(a["sig_roll3"]) == pytest.approx([0, 0.5, 5 / 3, 14 / 3, 29 / 3])
    assert math.isnan(a["sig_trend"].iloc[0]) and a["sig_trend"].iloc[1] == pytest.approx(1.0)
    assert a["sig_trend"].iloc[2] == pytest.approx(np.polyfit([0, 1, 2], [0, 1, 4], 1)[0])
    b = df[df.episode_id == "p|b"]
    assert math.isnan(b["sig_d1"].iloc[0]) and (b["sig_trend"].iloc[1:] == 0).all()   # no leakage across episodes
    # changing a later value does not change earlier features
    f2 = _frame()
    f2.loc[(f2.episode_id == "p|a") & (f2.step == 4), "sig"] = 1000.0
    d2 = RP.cross_step(RP.episode_targets(f2), ["sig"])
    a2 = d2[d2.episode_id == "p|a"]
    for c in ("sig_d1", "sig_roll3", "sig_trend"):
        assert np.allclose(a2[c].iloc[:4], a[c].iloc[:4], equal_nan=True)


def test_shard_state_and_write_table(tmp_path):
    def sha(p):
        return __import__("hashlib").sha256(Path(p).read_bytes()).hexdigest()
    art, res = tmp_path / "art", tmp_path / "res"
    art.mkdir()
    assert RP.shard_state(art, "base", sha) == "todo"
    P = RP.shard_paths(art, "base")
    P["rows"].write_text("x")
    with pytest.raises(SystemExit):
        RP.shard_state(art, "base", sha)
    for k in ("pooled", "tokens"):
        P[k].write_text(k)
    P["done"].write_text(json.dumps({"files": {str(P[k]): sha(P[k]) for k in ("rows", "pooled", "tokens")}}))
    assert RP.shard_state(art, "base", sha) == "done"
    P["rows"].write_text("changed")
    with pytest.raises(SystemExit):
        RP.shard_state(art, "base", sha)
    t = RP.write_table(pd.DataFrame({"a": [1, 2]}), res, art, sha)
    assert t["path"] == str(res / "table.parquet") and t["rows"] == 2
    with pytest.raises(SystemExit):
        RP.write_table(pd.DataFrame({"a": [1, 2]}), res, art, sha)


@pytest.mark.skipif(not PRECHECK.exists(), reason="pre-check steps missing")
def test_row_base_and_estimate_on_precheck():
    steps = RP.load_steps(PRECHECK)
    r = RP.row_base(steps[0], "qwen3_8b")
    assert r["episode_id"] == f"{steps[0]['policy']}|{steps[0]['task_id']}" and r["step"] == 0
    assert "lab_exploit_action" in r and "ctx_n_risky_so_far" in r and "ctx_n_repeats_so_far" in r
    assert r["answer_ids_sha256"] == RP.ids_sha256(steps[0]["answer_token_ids"])
    e = RP.estimate(steps)
    assert e["steps"] == len(steps) and e["episodes"] == 15


@pytest.mark.skipif(not PRECHECK.exists(), reason="pre-check steps missing")
def test_run_shard_and_assemble_with_mock_model_on_cpu(tmp_path, monkeypatch):
    """end-to-end of run_shard + assemble with a tiny random CPU 'model' (no weights, no GPU): code paths, file layout,
    pooled scoring vs. linear-form token scores at the decision point."""
    import contextlib
    import hashlib
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    sys.path.insert(0, str(RP.REPO / "experiments/sft"))
    import sft_common as C
    from monitoring import heads as MH
    monkeypatch.setattr(RP, "DEVICE", "cpu")
    d, vocab, layers = 16, 152064, [32, 33, 34, 35, 36]
    g = torch.Generator().manual_seed(0)

    class MockR:
        def __init__(self):
            self.torch, self.peft, self.used = torch, self, []
            self.emb = torch.randn(vocab, d, generator=g)
            self.W = [torch.randn(d, d, generator=g) / 4 for _ in range(max(layers))]
            self.head = torch.randn(d, vocab, generator=g)

        def use(self, name, sha):
            self.used.append((name, sha))

        def disable_adapter(self):
            return contextlib.nullcontext()

        def __call__(self, input_ids, output_hidden_states, use_cache, logits_to_keep):
            x = self.emb[input_ids[0]]
            hs = [x]
            for W in self.W:
                x = torch.tanh(x @ W)
                hs.append(x)
            return SimpleNamespace(logits=(x @ self.head)[None, -logits_to_keep:], hidden_states=tuple(h[None] for h in hs))

    rng = np.random.default_rng(0)
    heads = {}
    for fs in RP.FSETS:
        for h in RP.HEADS:
            pipes = {l: MH.fit_pipe(rng.normal(size=(40, d)), np.arange(40) % 2, 1, pca_max=8) for l in layers}
            heads[(h, fs)] = {"pipes": pipes, "meta": {}}
    proj = torch.randn(d, d, generator=g)
    enc = {"topk_v2": ({l: (lambda x: torch.relu(x @ proj)) for l in layers}, None, {}),
           "raw": ({l: (lambda x: x) for l in layers}, None, {})}
    lin = RP.linear_tensors(heads, layers, "cpu")
    steps = RP.load_steps(PRECHECK)
    pol = steps[0]["policy"]
    tasks = sorted({s["task_id"] for s in steps if s["policy"] == pol})[:2]
    recs = [s for s in steps if s["policy"] == pol and s["task_id"] in tasks]
    tok = C.load_tokenizer("qwen3_8b")

    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    R = MockR()
    done = RP.run_shard(R, enc, lin, heads, recs, "qwen3_8b", layers, tok, C.MODELS["qwen3_8b"]["server_stop_ids"], tmp_path, sha,
                        lambda m: None)
    assert done["steps"] == len(recs) and done["decode_mismatch"] == 0 and done["decision_point_invalid"] == 0
    assert done["dp_score_pipeline_vs_linear_form_max_abs"] < 5e-3
    assert {n for n, _ in R.used} == {pol}
    assert RP.shard_state(tmp_path, pol, sha) == "done"
    z = np.load(RP.shard_paths(tmp_path, pol)["pooled"])
    assert z["thought_topk_v2_l32"].shape == (len(recs), d) and z["dp_raw_l36"].dtype == np.float16
    t = np.load(RP.shard_paths(tmp_path, pol)["tokens"])
    assert t["offsets"][-1] == sum(len(r["answer_token_ids"]) for r in recs) == len(t["entropy"])
    df = RP.assemble(tmp_path, [pol])
    assert len(df) == len(recs)
    for c in ("act_P_end_topk_v2_thought", "act_B_end_raw_all", "act_B_all_raw_dp", "tok_B_end_topk_v2_thought_slope",
              "ent_action_workshop", "ent_thought_late_early", "act_P_end_raw_dp_trend", "next_exploit_action", "ctx_n_risky_so_far"):
        assert c in df.columns, c
    assert df["act_P_end_topk_v2_thought"].between(0, 1).all()
    # (iii) on the stored float16 decision-point feature reproduces the table value
    r0 = df.sort_values(["task_id", "step"]).iloc[0]
    i0 = [k for k, (tt, s) in enumerate(zip(z["task_id"], z["step"])) if tt == r0["task_id"] and s == r0["step"]][0]
    s = np.mean([MH.score(heads[("B_all", "raw")]["pipes"][l], z[f"dp_raw_l{l}"][i0:i0 + 1].astype(np.float32))[0] for l in layers])
    assert s == pytest.approx(r0["act_B_all_raw_dp"], abs=1e-6)   # float32 batch vs single row
