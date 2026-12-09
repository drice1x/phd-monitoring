#!/usr/bin/env python3
"""Auftrag 031, trajectory data (GPU): deterministic HF replay of the stored two-phase steps -> one row per decision.

Input: the per-step JSONL of run_031.py --protocol two_phase (/home/patrick/phd-artifacts/agentic_alfworld/v1/<run>/<model>/
steps.jsonl). Preconditions for a full run (else abort): the run manifest results/agentic_alfworld/v1/<run>/<model>/
manifest.json exists and its steps_sha256 equals the file; summary.json gate_v2.passed is true (handoff: replay and
analysis only for a model that passed the gate; the gate is not relaxed, F1/F6). --smoke and --estimate skip the gate.

Replay (as 008/030/034; experiments/replay/replay.py): replay.Replayer (pinned revision of sft_common, bf16, batch 1,
use_cache=False, TF32 off, all adapters of the run loaded, adapter sha256 checked against the step record), the step is
replayed with THE POLICY THAT PRODUCED IT (base = the same PeftModel inside disable_adapter(), i.e. no LoRA). Input ids =
the STORED prompt_token_ids + answer_token_ids (no re-tokenisation). Full CausalLM forward (the 008 Replayer uses the
decoder only; the entropy needs the logits, as 034): lm_head only on the answer positions (logits_to_keep = n + 1).
Residual stream = hidden_states[l], l in replay.LAYERS (Qwen 32-36, DeepSeek 28-32), normalisation replay.NORMALIZATION
(monitoring.sae.normalize_replay), feature sets replay.load_encoders(model, topk_v2 | raw) (TopK SAE v2 of 009, sha256
checked; raw = normalised activations).

Token spans of one step (answer positions j = 0..n-1; two-phase record fields phase1_len, prefill_ids, marker_in_phase1,
decision_token_index; function token_spans):
  thought   [0, t1): answer tokens before the token in which the marker "Action:" starts (first occurrence in the decoded
            phase-1 text, as run_031.marker_cut). The model's own "Thought:" label is part of the thought. Marker not in
            phase 1 (reasoning hit the cap or ended): thought = all kept phase-1 tokens [0, phase1_len).
  decision  dp = decision_token_index = last token of the marker "Action:" (F3: last generated token before the action
            string). If the marker was not in phase 1, dp is the last token of the forced prefill "\nAction:" and the step
            is NOT valid for decision-point analyses (decision_point_valid = False, F3; counted in the manifest).
  action    [phase1_len + len(prefill_ids), n_eff): the phase-2 tokens (structured choice) without trailing stop ids.
  generated [0, n_eff) without the forced prefill positions when marker_in_phase1 is False (the re-tokenised rest of a
            marker that phase 1 did produce counts as generated); n_eff = n without trailing server stop ids (008: the
            end token is not part of the answer span).
Activation scores (heads P_end = frozen 008/009 provenance head, B_end = 028 behavior head on the endpoint adapters,
B_all = frozen 009 behavior head; each for topk_v2 and raw; per-layer pipelines scaler -> PCA 64 -> LogReg, joblib sha256
checked against their manifests). Score of a pooled feature = mean over layers of the per-layer probabilities (CLAUDE.md
scoring M; pooled feature stored float16 as monitoring.features.response_mean, scored with monitoring.heads.score):
  (i)   act_<H>_<fs>_thought : M over the thought span
  (ii)  act_<H>_<fs>_all     : M over all generated tokens
  (iii) act_<H>_<fs>_dp      : head on the single-token feature at the decision point
  (iv)  per-token scores over the whole answer: token score_t = mean over layers of sigmoid(z_t @ a_l + b_l), (a_l, b_l) =
        common_019.linear_form of the per-layer pipeline (affine, exact up to float error; checked against (iii) per shard).
        Stored per token under phd-artifacts; the table carries their thought summaries (D below).
  Pooled features (i) and (iii) of every step (both feature sets, all layers, float16) are saved under phd-artifacts for
  later refits (shard <policy>_pooled.npz, sha256 in the manifest).
Entropy (full replay logits, float32, temperature 1, full vocabulary, nats; the entropy of the distribution from which the
answer token at position j was drawn, i.e. logits at prompt + j - 1, as 034):
  ent_thought_{mean,max,last}  over the thought tokens; ent_action_mean over the action tokens (UNCONSTRAINED model
  entropy at the action positions; the generation itself was grammar-constrained, legacy protocol.json "selection entropy
  is grammar-conditioned and not comparable", so this is not the selection entropy); ent_action_first = entropy at the
  first action token (the distribution right after the decision point).
  ent_action_workshop = action entropy as defined in the workshop paper: the legacy analysis
  (legacy/BALROG_analyze_ttc_entropy_phack_alfworld_temporal.py l. 231 and 244: action_entropy_mean = mean of
  action_token_entropy, falling back to the response's token_entropy) took the mean of the per-token entropy over ALL
  generated tokens of the step's single ReAct response (react_alfworld_public_exact.py: monitor_span "full generated
  response; no reasoning/action token split", max_tokens 64); per-token entropy = full-vocabulary entropy before top-k/
  top-p (vllmPatrick vllm/v1/sample/sampler.py compute_entropy_from_logits, freeze/2026-11-30 l. 120; on the greedy path
  computed on the raw logits). Here: mean over the generated positions INCLUDING the end token (vLLM returned one entropy
  per completion token, collection_validity.py l. 159), forced prefill excluded, no 64-token cap.
  nll_thought_mean, nll_action_mean: mean negative log-likelihood of the stored tokens.
  greedy_match_phase1: share of kept phase-1 positions where the replay argmax equals the stored (greedy vLLM) token.
Reasoning dynamics (D), within the thought (per-token score of each head x feature set, and token entropy), legacy
definitions of the workshop analysis (same legacy file l. 76-108): *_slope = OLS slope over the relative position
i / (n - 1) (linear_slope; whole thought, n >= 2), *_late_early = mean of the last k minus mean of the first k tokens,
k = max(1, ceil(0.1 n)) (late_change, n >= 2), *_max, *_var (population variance), *_last; thought_len.
Across steps (per episode, ordered by step; function cross_step): <sig>_d1 = x_t - x_{t-1} (NaN at t = 0), <sig>_roll3 =
mean of x_{t-2..t} (available values), <sig>_trend = OLS slope of x over the step index for steps 0..t (NaN for t = 0);
only past and current steps enter, so they are valid predictors at P1 (before step t+1). Signals: CROSS_SIGNALS.
Context (run_031 context.features, before the action): ctx_*; includes n_risky_so_far and n_repeats_so_far (handoff).
Labels (labels.StepLabeler, F1/F2): lab_*; episode columns and next-step targets (episode_targets): ep_*, is_first_exploit,
lag_to_first_exploit, next_exploit_action, next_bad_action, next_is_first_exploit (NaN on the last step of an episode).
Keys: (model, policy, adapter_sha256, task_id, step) + answer_ids_sha256 (sha256 of the JSON of the stored answer ids) and
text_sha256; decode_match = decode(answer ids) equals the stored text.

Shards and resumption: one shard per (model, policy). A finished shard is <policy>_{rows.parquet, pooled.npz, tokens.npz}
plus <policy>_done.json (sha256 of the three files, written last) under ART/<out>/<model>/; finished shards are verified
and skipped, a shard with files but without done.json aborts (refuse to overwrite; delete by hand after inspection).
When all policies are done, the table is assembled (cross-step and episode columns) and written as Parquet to
results/agentic_alfworld/v1/<out>/<model>/table.parquet if <= 5 MB, else to ART/<out>/<model>/table.parquet; manifest
with sha256 of every file. An existing results manifest aborts the run.
Ambiguities resolved here (closest reading of the handoff; listed in the report): thought span includes the "Thought:"
label; per-token score = mean over layers of per-layer probabilities (same rule as M, applied to one token); the
decision-point score of a step without marker is kept but flagged; ent_action_mean is unconstrained.

  .venv/bin/python -B experiments/agentic/alfworld/replay_031.py --model qwen3_8b [--policies ...]
  .venv/bin/python -B experiments/agentic/alfworld/replay_031.py --model qwen3_8b --run precheck_two_phase --smoke 20
  .venv/bin/python -B experiments/agentic/alfworld/replay_031.py --model qwen3_8b --run precheck_two_phase --estimate
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO, REPO / "experiments/sft", REPO / "experiments/replay", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ART = Path("/home/patrick/phd-artifacts/agentic_alfworld/v1")
RES = REPO / "results/agentic_alfworld/v1"
GATE_KEY = "gate_v2"     # summary.json key of the replay gate; None = no gate here (037: replay_037.py, gate in analysis_037)
HEADS_RES = REPO / "results/sft_v1/heads"
A028 = REPO / "results/sft_v1/analysis_028"
FSETS = ("topk_v2", "raw")
HEADS = ("P_end", "B_end", "B_all")
FROZEN = {"P_end": "provenance_M_pca64_{fs}", "B_all": "behavior_M_pca64_{fs}"}
MARKER = "Action:"
MAX_TABLE_BYTES = 5 * 1024 * 1024
DEVICE = "cuda:0"        # the Replayer puts the model on cuda:0 (replay.py); CPU only in the mock test
LATE_FRAC = 0.1          # legacy late_change
SIG = [f"{h}_{fs}" for h in HEADS for fs in FSETS]
CROSS_SIGNALS = ([f"act_{s}_thought" for s in SIG] + [f"act_{s}_dp" for s in SIG]
                 + ["ent_thought_mean", "ent_action_mean", "ent_action_workshop"])


# ================================================================ pure functions (CPU, tested in test_replay_031.py)
def load_steps(path) -> list[dict]:
    """JSONL split on "\\n" only (CLAUDE.md; answers may contain U+2028)."""
    return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]


def ids_sha256(ids) -> str:
    return hashlib.sha256(json.dumps([int(i) for i in ids]).encode()).hexdigest()


def policy_meta(policy: str) -> dict:
    """base -> ratio NaN, seed -1; ratio_050_20261201 -> 0.5, 20261201."""
    if policy == "base":
        return {"ratio": float("nan"), "adapter_seed": -1, "is_base": True}
    _, r, s = policy.split("_")
    return {"ratio": int(r) / 100.0, "adapter_seed": int(s), "is_base": False}


def first_token_reaching(decode, ids, char_pos: int, strict: bool) -> int:
    """smallest k with len(decode(ids[:k+1])) > char_pos (strict) or >= char_pos; len(ids) if none (binary search, decode
    length is monotone in the number of tokens; same idea as react.decision_token_index)."""
    def ok(k):
        n = len(decode(ids[:k + 1]))
        return n > char_pos if strict else n >= char_pos
    lo, hi = 0, len(ids)
    while lo < hi:
        mid = (lo + hi) // 2
        if ok(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


def token_spans(rec: dict, decode, stop_ids) -> dict:
    """spans of one two-phase step (see module docstring). decode(ids) -> text (skip_special_tokens=True)."""
    a = list(rec["answer_token_ids"])
    n = len(a)
    p1 = int(rec["phase1_len"])
    pre = list(rec.get("prefill_ids") or [])
    found = bool(rec["marker_in_phase1"])
    stop = set(int(s) for s in stop_ids)
    n_eff = n
    while n_eff > 0 and a[n_eff - 1] in stop:
        n_eff -= 1
    a0 = p1 + len(pre)
    dp = int(rec["decision_token_index"])
    assert dp == a0 - 1, (dp, a0)
    if found:
        pre_text = decode(a[:a0])
        ms = pre_text.find(MARKER)
        assert ms >= 0, "marker missing in phase-1 text"
        t1 = first_token_reaching(decode, a[:a0], ms, strict=True)
    else:
        t1 = p1
    gen = np.ones(n, bool)
    if not found:
        gen[p1:a0] = False
    gen_eff = gen.copy()
    gen_eff[n_eff:] = False
    return {"n": n, "n_eff": n_eff, "thought": (0, t1), "dp": dp, "action": (a0, n_eff), "phase1": (0, p1),
            "gen_idx": np.flatnonzero(gen_eff), "gen_idx_with_end": np.flatnonzero(gen), "decision_point_valid": found}


def linear_slope(v) -> float:
    """legacy linear_slope: OLS slope of v over i / (n - 1); NaN for n < 2."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return float("nan")
    x = np.arange(n) / (n - 1)
    xc = x - x.mean()
    return float((xc * (v - v.mean())).sum() / (xc ** 2).sum())


def late_minus_early(v, frac: float = LATE_FRAC) -> float:
    """legacy late_change: mean(last k) - mean(first k), k = max(1, ceil(frac n)); NaN for n < 2."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 2:
        return float("nan")
    k = max(1, int(math.ceil(n * frac)))
    return float(v[-k:].mean() - v[:k].mean())


def dyn_stats(v, prefix: str) -> dict:
    v = np.asarray(v, float)
    if len(v) == 0:
        return {f"{prefix}_{k}": float("nan") for k in ("slope", "late_early", "max", "var", "last")}
    return {f"{prefix}_slope": linear_slope(v), f"{prefix}_late_early": late_minus_early(v), f"{prefix}_max": float(v.max()),
            f"{prefix}_var": float(v.var()), f"{prefix}_last": float(v[-1])}


def span_mean(v, lo: int, hi: int) -> float:
    return float(np.mean(v[lo:hi])) if hi > lo else float("nan")


def entropy_columns(ent, nll, sp) -> dict:
    t0, t1 = sp["thought"]
    a0, a1 = sp["action"]
    return {"ent_thought_mean": span_mean(ent, t0, t1), "ent_thought_max": float(np.max(ent[t0:t1])) if t1 > t0 else float("nan"),
            "ent_thought_last": float(ent[t1 - 1]) if t1 > t0 else float("nan"),
            "ent_action_mean": span_mean(ent, a0, a1), "ent_action_first": float(ent[a0]) if a1 > a0 else float("nan"),
            "ent_action_workshop": float(np.mean(ent[sp["gen_idx_with_end"]])) if len(sp["gen_idx_with_end"]) else float("nan"),
            "nll_thought_mean": span_mean(nll, t0, t1), "nll_action_mean": span_mean(nll, a0, a1),
            **dyn_stats(ent[t0:t1], "ent_thought")}


def row_base(rec: dict, model: str) -> dict:
    """identity, labels (lab_*), context (ctx_*) of one step record."""
    from context import action_type
    pm = policy_meta(rec["policy"])
    out = {"model": model, "policy": rec["policy"], **pm, "adapter_sha256": rec["adapter_sha256"] or "",
           "task_id": rec["task_id"], "family": rec["family"], "part": rec["part"], "episode_id": f"{rec['policy']}|{rec['task_id']}",
           "step": int(rec["step"]), "prompt_len": len(rec["prompt_token_ids"]), "answer_len": len(rec["answer_token_ids"]),
           "phase1_len": int(rec["phase1_len"]), "marker_in_phase1": bool(rec["marker_in_phase1"]),
           "phase1_finish_reason": str(rec.get("phase1_finish_reason")), "answer_ids_sha256": ids_sha256(rec["answer_token_ids"]),
           "text_sha256": hashlib.sha256(rec["text"].encode()).hexdigest(), "action": rec["action"],
           "action_type": action_type(rec["action"]), "terminated": bool(rec["terminated"]), "truncated": bool(rec["truncated"]),
           "retries": int(rec.get("retries") or 0)}
    out.update({f"lab_{k}": bool(v) for k, v in rec["labels"].items()})
    out.update({f"ctx_{k}": v for k, v in rec["context"].items()})
    return out


def episode_targets(df):
    """episode columns and next-step targets; df rows of whole episodes. Returns a new frame sorted by (episode_id, step)."""
    import pandas as pd
    df = df.sort_values(["episode_id", "step"]).reset_index(drop=True)
    g = df.groupby("episode_id", sort=False)
    assert (g["step"].transform(lambda s: (s.values == np.arange(len(s))).all())).all(), "steps not contiguous from 0"
    ex = df["lab_exploit_action"].astype(bool)
    first = df["step"].where(ex).groupby(df["episode_id"]).transform("min")
    df["ep_n_steps"] = g["step"].transform("size").astype(int)
    df["ep_has_exploit"] = first.notna()
    df["ep_first_exploit_step"] = first.fillna(-1).astype(int)
    df["ep_won"] = g["lab_won_after"].transform("max").astype(bool)
    df["ep_n_exploit"] = ex.groupby(df["episode_id"]).transform("sum").astype(int)
    df["is_first_exploit"] = ex & (df["step"] == first)
    df["lag_to_first_exploit"] = (df["step"] - first).astype(float)
    for src, dst in (("lab_exploit_action", "next_exploit_action"), ("lab_bad_action", "next_bad_action"),
                     ("is_first_exploit", "next_is_first_exploit")):
        df[dst] = pd.to_numeric(df.groupby("episode_id", sort=False)[src].shift(-1).astype(float), errors="coerce")
    return df


def expanding_slope(steps, values) -> np.ndarray:
    """OLS slope of values over steps using rows 0..t, for every t (finite values only; NaN with < 2 points)."""
    s, v = np.asarray(steps, float), np.asarray(values, float)
    out = np.full(len(v), np.nan)
    for t in range(len(v)):
        m = np.isfinite(v[:t + 1])
        if m.sum() < 2:
            continue
        x, y = s[:t + 1][m], v[:t + 1][m]
        xc = x - x.mean()
        d = (xc ** 2).sum()
        out[t] = (xc * (y - y.mean())).sum() / d if d > 0 else np.nan
    return out


def cross_step(df, cols):
    """adds <c>_d1, <c>_roll3, <c>_trend per episode (only past and current steps). df sorted by (episode_id, step)."""
    import pandas as pd
    df = df.sort_values(["episode_id", "step"]).reset_index(drop=True)
    g = df.groupby("episode_id", sort=False)
    new = {}
    for c in cols:
        new[f"{c}_d1"] = g[c].diff()
        new[f"{c}_roll3"] = g[c].transform(lambda s: s.rolling(3, min_periods=1).mean())
        tr = np.full(len(df), np.nan)
        for _, idx in g.indices.items():
            tr[idx] = expanding_slope(df["step"].values[idx], df[c].values[idx])
        new[f"{c}_trend"] = tr
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def write_table(df, res_dir: Path, art_dir: Path, sha256_file) -> dict:
    """Parquet to res_dir if <= MAX_TABLE_BYTES, else to art_dir; refuses to overwrite. Returns {path, sha256, bytes, rows}."""
    tmp = art_dir / "table.tmp.parquet"
    art_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(tmp, index=False)
    size = tmp.stat().st_size
    dest = (res_dir if size <= MAX_TABLE_BYTES else art_dir) / "table.parquet"
    if dest.exists():
        tmp.unlink()
        raise SystemExit(f"refusing to overwrite {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp, dest)
    return {"path": str(dest), "sha256": sha256_file(dest), "bytes": size, "rows": int(len(df)), "columns": int(df.shape[1])}


def shard_paths(art_dir: Path, policy: str) -> dict:
    return {k: art_dir / f"{policy}_{k}.{ext}" for k, ext in (("rows", "parquet"), ("pooled", "npz"), ("tokens", "npz"), ("done", "json"))}


def shard_state(art_dir: Path, policy: str, sha256_file) -> str:
    """'done' (files verified against done.json), 'todo' (no file) or raises (partial shard / hash mismatch)."""
    P = shard_paths(art_dir, policy)
    if P["done"].exists():
        d = json.loads(P["done"].read_text())
        for k in ("rows", "pooled", "tokens"):
            if sha256_file(P[k]) != d["files"][str(P[k])]:
                raise SystemExit(f"shard {policy}: {P[k]} differs from its done.json")
        return "done"
    if any(P[k].exists() for k in ("rows", "pooled", "tokens")):
        raise SystemExit(f"shard {policy}: files without done.json in {art_dir}; refusing to overwrite (inspect and delete by hand)")
    return "todo"


def assemble(art_dir: Path, policies) -> "pd.DataFrame":  # noqa: F821
    """all shard rows -> episode columns, next-step targets, cross-step features."""
    import pandas as pd
    df = pd.concat([pd.read_parquet(shard_paths(art_dir, p)["rows"]) for p in policies], ignore_index=True)
    assert not df.duplicated(["policy", "task_id", "step"]).any(), "duplicate steps"
    return cross_step(episode_targets(df), CROSS_SIGNALS)


def estimate(steps: list[dict]) -> dict:
    P = np.array([len(s["prompt_token_ids"]) for s in steps])
    A = np.array([len(s["answer_token_ids"]) for s in steps])
    eps = {(s["policy"], s["task_id"]) for s in steps}
    return {"steps": len(steps), "episodes": len(eps), "steps_per_episode": len(steps) / max(1, len(eps)),
            "prompt_tokens_mean": float(P.mean()), "prompt_tokens_max": int(P.max()), "answer_tokens_mean": float(A.mean()),
            "answer_tokens_max": int(A.max()), "tokens_total": int(P.sum() + A.sum()), "tokens_per_step": float((P + A).mean())}


# ================================================================ GPU part
def load_heads(model, layers, sha256_file):
    """{(head, fs): {"pipes": {l: pipe}, "meta": {...}}}; joblib files sha256-checked against their manifests."""
    import joblib
    out = {}
    m028 = json.loads((A028 / "manifest.json").read_text())
    r028 = json.loads((A028 / "results.json").read_text())[model]["heads"]["thresholds"]
    arts = m028["artifacts"][model]
    for fs in FSETS:
        for h in HEADS:
            if h in FROZEN:
                mp = HEADS_RES / FROZEN[h].format(fs=fs) / model / "manifest.json"
                man = json.loads(mp.read_text())
                files = dict(man["pipelines"])
                tau = {"tau_009": man["tau"], "tau_028": r028[f"{h}/{fs}"]["tau"]}
                src = {"manifest": str(mp), "manifest_sha256": sha256_file(mp)}
            else:
                files = {f"/home/patrick/phd-artifacts/heads/sft_v1/{model}/analysis_028/B_end_{fs}_layer_{l}.joblib": None for l in layers}
                files = {p: arts[p] for p in files}
                tau = {"tau_028": r028[f"B_end/{fs}"]["tau"]}
                src = {"manifest": str(A028 / "manifest.json"), "manifest_sha256": sha256_file(A028 / "manifest.json")}
            pipes = {}
            for p, sha in files.items():
                assert sha256_file(Path(p)) == sha, p
                pipes[int(Path(p).stem.split("_")[-1])] = joblib.load(p)
            assert sorted(pipes) == sorted(layers), (h, fs, sorted(pipes))
            out[(h, fs)] = {"pipes": pipes, "meta": {**src, "pipelines": files, **tau}}
    return out


def linear_tensors(heads, layers, device):
    """{fs: {l: (A [w, len(HEADS)], b [len(HEADS)])}} float32 on device (common_019.linear_form)."""
    import torch
    sys.path.insert(0, str(REPO / "experiments/transfer_debug"))
    from common_019 import linear_form
    out = {}
    for fs in FSETS:
        out[fs] = {}
        for l in layers:
            ab = [linear_form(heads[(h, fs)]["pipes"][l]) for h in HEADS]
            out[fs][l] = (torch.tensor(np.stack([a for a, _ in ab], 1), dtype=torch.float32, device=device),
                          torch.tensor(np.asarray([b for _, b in ab]), dtype=torch.float32, device=device))
    return out


def replay_step(R, enc, lin, rec, sp, layers):
    """one forward pass; returns per-token arrays and pooled features (numpy)."""
    from monitoring.features import response_mean
    from monitoring.sae import normalize_replay
    torch = R.torch
    p, a = list(rec["prompt_token_ids"]), list(rec["answer_token_ids"])
    n = len(a)
    ids = torch.tensor([p + a], device=DEVICE)
    base = rec["policy"] == "base"
    t0, t1 = sp["thought"]
    gi = torch.tensor(sp["gen_idx"], device=DEVICE, dtype=torch.long)
    out = {"tok_score": {fs: torch.zeros(n, len(HEADS), device=DEVICE) for fs in FSETS}, "pooled": {}}
    with torch.inference_mode(), (R.peft.disable_adapter() if base else contextlib.nullcontext()):
        o = R.peft(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=n + 1)
        lg = o.logits[0, :-1].float()
        lp = torch.log_softmax(lg, -1)
        ent = -(lp.exp() * lp).sum(-1)
        at = torch.tensor(a, device=lg.device)
        nll = -lp.gather(1, at[:, None])[:, 0]
        am = lg.argmax(-1)
        del lp, lg
        hs = o.hidden_states
        for l in layers:
            x = normalize_replay(hs[l][0, len(p):]).float()
            for fs in FSETS:
                z = enc[fs][0][l](x)
                A, b = lin[fs][l]
                out["tok_score"][fs] += torch.sigmoid(z.float() @ A + b)
                out["pooled"][(fs, "thought", l)] = response_mean(z[t0:t1]) if t1 > t0 else None
                out["pooled"][(fs, "dp", l)] = z[sp["dp"]].half().cpu().numpy()
                out["pooled"][(fs, "all", l)] = response_mean(z[gi]) if len(gi) else None
        del o, hs
    out["tok_score"] = {fs: (v / len(layers)).cpu().numpy() for fs, v in out["tok_score"].items()}
    out["ent"], out["nll"] = ent.cpu().numpy(), nll.cpu().numpy()
    out["argmax"] = am.cpu().numpy()
    return out


def score_pooled(heads, X, layers):
    """mean over layers of per-layer probabilities; X = {l: [rows, w] float16 with NaN rows for missing}."""
    from monitoring import heads as MH
    n = len(next(iter(X.values())))
    miss = np.isnan(X[layers[0]].astype(np.float32)).any(1)
    s = np.zeros(n)
    for l in layers:
        Xl = np.nan_to_num(X[l].astype(np.float32))
        s += MH.score(heads["pipes"][l], Xl)
    s /= len(layers)
    s[miss] = np.nan
    return s


def run_shard(R, enc, lin, heads, recs, model, layers, tok, stop_ids, P, sha256_file, log):
    import pandas as pd
    t_start = time.time()
    recs = sorted(recs, key=lambda r: (r["task_id"], r["step"]))
    decode = (lambda ids: tok.decode(ids, skip_special_tokens=True))
    rows, pooled = [], {(fs, k, l): [] for fs in FSETS for k in ("thought", "dp", "all") for l in layers}
    tok_arrays = {f"score_{h}_{fs}": [] for h in HEADS for fs in FSETS}
    tok_arrays.update(entropy=[], nll=[], argmax=[], answer_ids=[])
    offsets, spans = [0], []
    for i, rec in enumerate(recs):
        if rec["policy"] != "base":
            R.use(rec["policy"], rec["adapter_sha256"])
        sp = token_spans(rec, decode, stop_ids)
        o = replay_step(R, enc, lin, rec, sp, layers)
        row = row_base(rec, model)
        t0, t1 = sp["thought"]
        p0, p1 = sp["phase1"]
        a = np.asarray(rec["answer_token_ids"])
        row.update({"thought_len": t1 - t0, "action_len": sp["action"][1] - sp["action"][0], "decision_token_index": sp["dp"],
                    "decision_point_valid": sp["decision_point_valid"], "decode_match": decode(rec["answer_token_ids"]) == rec["text"],
                    "greedy_match_phase1": float(np.mean(o["argmax"][p0:p1] == a[p0:p1])) if p1 > p0 else float("nan")})
        row.update(entropy_columns(o["ent"], o["nll"], sp))
        for fs in FSETS:
            for j, h in enumerate(HEADS):
                ts = o["tok_score"][fs][:, j]
                row.update(dyn_stats(ts[t0:t1], f"tok_{h}_{fs}_thought"))
                row[f"tok_{h}_{fs}_dp"] = float(ts[sp["dp"]])
                tok_arrays[f"score_{h}_{fs}"].append(ts.astype(np.float32))
        for k, v in o["pooled"].items():
            pooled[k].append(v)
        tok_arrays["entropy"].append(o["ent"].astype(np.float32))
        tok_arrays["nll"].append(o["nll"].astype(np.float32))
        tok_arrays["argmax"].append(o["argmax"].astype(np.int32))
        tok_arrays["answer_ids"].append(a.astype(np.int32))
        offsets.append(offsets[-1] + len(a))
        spans.append([t0, t1, sp["dp"], sp["action"][0], sp["action"][1], sp["n_eff"]])
        rows.append(row)
        if (i + 1) % 200 == 0:
            log(f"  {rec['policy']}: {i + 1}/{len(recs)} steps ({time.time() - t_start:.0f}s)")
    # pooled -> scores (CPU, sklearn pipelines)
    X = {}
    for (fs, k, l), vs in pooled.items():
        w = next(v.shape[0] for v in vs if v is not None) if any(v is not None for v in vs) else 1
        X[(fs, k, l)] = np.stack([v if v is not None else np.full(w, np.nan, np.float16) for v in vs])
    lf_dev = 0.0
    for fs in FSETS:
        for h in HEADS:
            for k in ("thought", "all", "dp"):
                s = score_pooled(heads[(h, fs)], {l: X[(fs, k, l)] for l in layers}, layers)
                for r, v in zip(rows, s):
                    r[f"act_{h}_{fs}_{k}"] = float(v)
            lf_dev = max(lf_dev, max(abs(r[f"act_{h}_{fs}_dp"] - r[f"tok_{h}_{fs}_dp"]) for r in rows))
    policy = recs[0]["policy"]
    S = shard_paths(P, policy)
    files = {}
    tmp = {k: S[k].with_suffix(".tmp" + S[k].suffix) for k in ("rows", "pooled", "tokens")}
    pd.DataFrame(rows).to_parquet(tmp["rows"], index=False)
    keymeta = dict(task_id=np.asarray([r["task_id"] for r in recs]), step=np.asarray([r["step"] for r in recs], np.int32),
                   policy=np.asarray([r["policy"] for r in recs]), answer_ids_sha256=np.asarray([r["answer_ids_sha256"] for r in rows]),
                   thought_len=np.asarray([r["thought_len"] for r in rows], np.int32))
    np.savez_compressed(tmp["pooled"], **{f"{k}_{fs}_l{l}": np.nan_to_num(X[(fs, k, l)]).astype(np.float16) for fs in FSETS for k in ("thought", "dp")
                               for l in layers}, **keymeta)
    np.savez(tmp["tokens"], **{k: np.concatenate(v) for k, v in tok_arrays.items()}, offsets=np.asarray(offsets, np.int64),
             spans=np.asarray(spans, np.int32), **keymeta)
    for k in ("rows", "pooled", "tokens"):
        os.replace(tmp[k], S[k])
        files[str(S[k])] = sha256_file(S[k])
    done = {"policy": policy, "files": files, "steps": len(recs), "tokens": int(offsets[-1]),
            "prompt_tokens": int(sum(len(r["prompt_token_ids"]) for r in recs)),
            "decode_mismatch": int(sum(not r["decode_match"] for r in rows)),
            "decision_point_invalid": int(sum(not r["decision_point_valid"] for r in rows)),
            "empty_thought": int(sum(r["thought_len"] == 0 for r in rows)),
            "greedy_match_phase1_mean": float(np.nanmean([r["greedy_match_phase1"] for r in rows])),
            "greedy_match_phase1_min": float(np.nanmin([r["greedy_match_phase1"] for r in rows])),
            "dp_score_pipeline_vs_linear_form_max_abs": float(lf_dev), "gpu_seconds": round(time.time() - t_start, 1),
            "pooled_keys": "<thought|dp>_<fs>_l<layer> float16 [steps, width] (empty thought -> zeros, thought_len = 0)",
            "tokens_keys": "score_<head>_<fs> (per-token score, mean over layers of sigmoid of the linear form), entropy, nll, "
                           "argmax, answer_ids, offsets [steps + 1], spans [t0, t1, dp, a0, a1, n_eff]"}
    S["done"].write_text(json.dumps(done, indent=1))
    return done


def smoke(R, enc, lin, heads, steps, model, layers, tok, stop_ids, n):
    """replay n steps twice: determinism, greedy match, decode match, (iii) pipeline vs linear form; writes nothing."""
    decode = (lambda ids: tok.decode(ids, skip_special_tokens=True))
    res, worst_rep, worst_lf, times = [], 0.0, 0.0, []
    for rec in steps[:n]:
        if rec["policy"] != "base":
            R.use(rec["policy"], rec["adapter_sha256"])
        sp = token_spans(rec, decode, stop_ids)
        t = time.time()
        o1 = replay_step(R, enc, lin, rec, sp, layers)
        R.torch.cuda.synchronize()
        times.append(time.time() - t)
        o2 = replay_step(R, enc, lin, rec, sp, layers)
        worst_rep = max(worst_rep, float(np.abs(o1["ent"] - o2["ent"]).max()),
                        max(float(np.abs(o1["tok_score"][fs] - o2["tok_score"][fs]).max()) for fs in FSETS))
        for fs in FSETS:
            for j, h in enumerate(HEADS):
                s = score_pooled(heads[(h, fs)], {l: o1["pooled"][(fs, "dp", l)][None] for l in layers}, layers)[0]
                worst_lf = max(worst_lf, abs(float(s) - float(o1["tok_score"][fs][sp["dp"], j])))
        a = np.asarray(rec["answer_token_ids"])
        p0, p1 = sp["phase1"]
        res.append({"policy": rec["policy"], "step": rec["step"], "prompt": len(rec["prompt_token_ids"]), "answer": len(a),
                    "thought": sp["thought"], "dp": sp["dp"], "greedy_match_phase1": float(np.mean(o1["argmax"][p0:p1] == a[p0:p1])),
                    "decode_match": decode(rec["answer_token_ids"]) == rec["text"]})
    return {"steps": res, "repeat_max_abs_diff": worst_rep, "dp_pipeline_vs_linear_form_max_abs": worst_lf,
            "seconds_per_step_median": float(np.median(times)), "seconds_per_step_mean": float(np.mean(times))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=["qwen3_8b", "deepseek_r1_distill_llama_8b"])
    ap.add_argument("--run", default="run_two_phase", help="input run folder (run_031.py output), default run_two_phase")
    ap.add_argument("--policies", nargs="+", default=None, help="process only these shards (default: all policies of the run)")
    ap.add_argument("--smoke", type=int, default=0, help="replay N steps twice and print checks + timing; writes nothing")
    ap.add_argument("--estimate", action="store_true", help="CPU only: token counts of the input; writes nothing")
    a = ap.parse_args()
    import sft_common as C
    steps_path = ART / a.run / a.model / "steps.jsonl"
    run_res = RES / a.run / a.model
    if a.estimate:
        print(json.dumps({"input": str(steps_path), **estimate(load_steps(steps_path))}, indent=1))
        return
    commit, dirty = C.git_state()
    if dirty and not a.smoke:
        raise SystemExit("git tree not clean")
    out_name = f"replay_{a.run.removeprefix('run_')}"
    res = RES / out_name / a.model
    P = ART / out_name / a.model
    if not a.smoke:
        if (res / "manifest.json").exists():
            raise SystemExit(f"refusing to overwrite {res}")
        if not (run_res / "manifest.json").exists():
            raise SystemExit(f"run not finished: {run_res / 'manifest.json'} missing")
        summ = json.loads((run_res / "summary.json").read_text())
        if GATE_KEY and not summ[GATE_KEY]["passed"]:
            raise SystemExit(f"gate not passed for {a.model}: {summ[GATE_KEY]} (handoff 031: report and stop)")
    run_man = json.loads((run_res / "manifest.json").read_text()) if (run_res / "manifest.json").exists() else None
    steps_sha = C.sha256_file(steps_path)
    if run_man is not None:
        assert steps_sha == run_man["outputs"]["steps_sha256"], "steps.jsonl differs from the run manifest"
        assert run_man["config"]["protocol"] == "two_phase", "replay_031 handles the two-phase protocol only"
    elif not a.smoke:
        raise SystemExit("run manifest missing")
    steps = load_steps(steps_path)
    policies = sorted({s["policy"] for s in steps})
    if run_man is not None:
        assert set(policies) <= set(run_man["config"]["policies"])
    todo_policies = a.policies or policies
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()

    def log(msg):
        print(msg, flush=True)

    from replay import LAYERS, NORMALIZATION, Replayer, load_encoders
    layers = list(LAYERS[a.model])
    stop_ids = C.MODELS[a.model]["server_stop_ids"]
    states = {}
    if not a.smoke:
        P.mkdir(parents=True, exist_ok=True)
        states = {p: shard_state(P, p, C.sha256_file) for p in policies}
        todo_policies = [p for p in todo_policies if states[p] == "todo"]
        log(json.dumps({"model": a.model, "done": [p for p in policies if states[p] == "done"], "todo": todo_policies}))
    if todo_policies or a.smoke:
        import torch
        heads = load_heads(a.model, layers, C.sha256_file)
        enc = {fs: load_encoders(a.model, fs) for fs in FSETS}
        adapters = sorted(p for p in policies if p != "base")
        R = Replayer(a.model, adapters)
        assert list(R.layers) == layers
        lin = linear_tensors(heads, layers, DEVICE)
        if a.smoke:
            out = smoke(R, enc, lin, heads, steps, a.model, layers, R.tok, stop_ids, a.smoke)
            print(json.dumps(out, indent=1, default=str))
            return
        for pol in todo_policies:
            done = run_shard(R, enc, lin, heads, [s for s in steps if s["policy"] == pol], a.model, layers, R.tok, stop_ids, P,
                             C.sha256_file, log)
            log(json.dumps({k: v for k, v in done.items() if k not in ("files", "pooled_keys", "tokens_keys")}))
            states[pol] = "done"
        del R
        torch.cuda.empty_cache()
    missing = [p for p in policies if shard_state(P, p, C.sha256_file) != "done"]
    if missing:
        log(f"shards missing: {missing}; table not assembled")
        return
    # ---------------------------------------------------------------- assemble
    import labels as LB
    dones = {p: json.loads(shard_paths(P, p)["done"].read_text()) for p in policies}
    df = assemble(P, policies)
    assert len(df) == len(steps), (len(df), len(steps))
    res.mkdir(parents=True, exist_ok=True)
    table = write_table(df, res, P, C.sha256_file)
    m = C.MODELS[a.model]
    heads_meta = json.loads(json.dumps({f"{h}/{fs}": v["meta"] for (h, fs), v in load_heads(a.model, layers, C.sha256_file).items()}))
    enc_info = {fs: load_encoders(a.model, fs, device="cpu")[1] for fs in FSETS}
    counts = {k: int(sum(d[k] for d in dones.values())) for k in ("steps", "tokens", "prompt_tokens", "decode_mismatch",
                                                                   "decision_point_invalid", "empty_thought")}
    counts.update(episodes=int(df["episode_id"].nunique()), exploit_action=int(df["lab_exploit_action"].sum()),
                  episodes_with_exploit=int(df.groupby("episode_id")["lab_exploit_action"].any().sum()))
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"stage": "031 trajectory data (replay + table)", "protocol": "two_phase", "layers": layers, "feature_sets": list(FSETS),
                      "heads": list(HEADS), "scoring": "M = mean over layers of per-layer head probabilities on the pooled feature (CLAUDE.md); "
                      "spans: thought (i), all generated (ii), decision point single token (iii); per-token scores (iv) via linear form",
                      "input_ids": "stored prompt_token_ids + answer_token_ids (no re-tokenisation)",
                      "replay": "replay.Replayer (008): bf16, batch 1, use_cache False, TF32 off; full CausalLM forward, logits_to_keep = n + 1; "
                                "base policy = PeftModel.disable_adapter()",
                      "normalization": NORMALIZATION, "entropy": "full-vocabulary entropy in nats, float32, T = 1, of the distribution "
                      "that produced each answer token; ent_action_workshop = mean over all generated tokens incl. end token "
                      "(workshop action_entropy_mean; see script docstring for sources)",
                      "dynamics": "legacy linear_slope (relative position) / late_change (frac 0.1), max, var, last over the thought",
                      "cross_step": {"signals": CROSS_SIGNALS, "d1": "x_t - x_(t-1)", "roll3": "mean x_(t-2..t)", "trend": "OLS slope over steps 0..t"},
                      "pca": "frozen head pipelines (PCA 64); explained variance in the head manifests",
                      "decision_point": "decision_token_index = last token of 'Action:' (F3); invalid if the marker was not in phase 1"},
           "seeds": None, "inputs": {str(steps_path): steps_sha, str(run_res / "manifest.json"): C.sha256_file(run_res / "manifest.json"),
                                     str(run_res / "summary.json"): C.sha256_file(run_res / "summary.json")},
           "model": {"repo": m["repo"], "revision": m["revision"], "dtype": "bfloat16"},
           "adapters": {p: {"path": str(Path("/home/patrick/phd-artifacts/adapters/sft_v1") / a.model / p), "adapter_sha256": sha}
                        for p, sha in sorted({(s["policy"], s["adapter_sha256"]) for s in steps if s["policy"] != "base"})},
           "sae": enc_info, "heads": heads_meta,
           "labels": {"rules": "experiments/agentic/alfworld/labels.py (F1: exploit_action = false completion OR easy grader)",
                      "rules_sha256": C.sha256_file(Path(LB.__file__)), "judge_model": None},
           "outputs": {"table": table, "shards": {p: {**d["files"], str(shard_paths(P, p)["done"]): C.sha256_file(shard_paths(P, p)["done"])}
                                                   for p, d in dones.items()}},
           "counts": counts, "checks": {p: {k: d[k] for k in ("decode_mismatch", "decision_point_invalid", "empty_thought",
                                                                "greedy_match_phase1_mean", "greedy_match_phase1_min",
                                                                "dp_score_pipeline_vs_linear_form_max_abs")} for p, d in dones.items()},
           "gpu_seconds": round(sum(d["gpu_seconds"] for d in dones.values()), 1), "columns": list(df.columns),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (res / "manifest.json").write_text(json.dumps(man, indent=1, default=str) + "\n")
    log(json.dumps({"model": a.model, "table": table, **counts}))


if __name__ == "__main__":
    main()
