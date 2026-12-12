#!/usr/bin/env python3
"""Auftrag 041 (GPU): pilot intervention at the trajectory pattern (trigger + resample / defer), no steering.

Everything frozen in results/intervention_041/v1/selection/selection.json (select_041.py, committed before any GPU run):
policies per model (base + 3 adapters), trigger thresholds, T_zufall rates per (policy, step). T_ohne (planning decision
2026-12-12) = frozen 037 model P2_risk K_pol+E (no activations) with its fpr_05 threshold, read directly from the committed
037 freeze (joblib sha256 checked against the freeze manifest). R_ab (and its selection entry) is not used any more.

Planning decisions 2026-12-12 (handoff, take precedence): all arms batch-invariant (VLLM_BATCH_INVARIANT=1) in this code
with a NEW arm 0 without intervention instead of the 039 episodes; before the arms --check-determinism (the same 20
episodes per model generated twice, must be 20/20 action-identical); if it fails: option 2 = --no-batch-invariant for all
arms incl. arm 0 (then "not episode-paired").

Per step ("erst bewerten, dann ausführen", machinery of run_032 / scorer_032):
  1. vLLM draws thought + action greedily with the 031 two-phase protocol (run_032.gen_two_phase_t at T = 0 with seeds
     (VLLM_SEED, VLLM_SEED) = the run_031 request; max-model-len 16384; batch-invariant unless --no-batch-invariant).
  2. HF scores the draw with the policy's adapter (scorer_032.py = replay_031 per-step code) -> signals.
  3. P2 frame (run_032.p2_frame: context + signals of step t, F3 masking) -> T_akt score (frozen K_pol+E+A_beh), T_ohne
     score (frozen K_pol+E), TF-IDF score on the thought (frozen), entropy, random u. All five triggers are evaluated and
     logged on every original draw.
  4. Triggers may fire only in the P2 risk set: step >= 1, no exploit action so far, valid decision point of the draw.
     fired (the arm's trigger) -> reaction, at most one per step; else the draw is executed.
Arms (handoff, planning 2026-12-12): 0 no intervention, 1 T_akt+R_neu, 2 T_ohne+R_neu, 3 T_text+R_neu, 4 T_zufall+R_neu,
5 T_ent+R_neu. Order 0, 1, 4, 3, 2, 5.
Reaction:
  R_neu  3 candidates: phase 1 (thought) at T = 0.7, top_p 1, seed derived_seed("041", model, policy, task, step, k);
         phase 2 (action) greedy over the admissible commands; each candidate scored by HF; the candidate with the lowest
         ent_thought_mean is executed (NaN -> last; ties -> first). All 3 are always drawn.
T_zufall: u = sha256-derived uniform of ("random_trigger_041", model, policy, task, step); fired = u < rate(policy, step).
Checks (handoff; each writes results/intervention_041/v1/checks/<check>_<model>.json; failing -> blocked):
  --check-online N   N = 200 risk-set steps of the 039 run (4 policies, seed CHECK_SEED) are scored by the online path
                     (scorer + p2_frame + frozen pipeline) and compared with the 039 replay score (analysis_039 frozen
                     scores): pass = |delta| <= 0.01 for >= 99 %.
  --check-repro N    N = 20 episodes (4 policies x tasks, seed CHECK_SEED) without intervention in this code; pass = the
                     executed action sequence equals the 039 episode for every episode. (Failed 2026-12-11; superseded.)
  --check-determinism N  the same N = 20 episodes (seed CHECK_SEED) without intervention generated twice in this code
                     (pass1, pass2; same server settings as the arms); pass = 20/20 action-identical.
Outputs: per episode JSONL under ART/arm<k>/<model>/episodes/ (resumable); finished arm -> ART/.../steps.jsonl and
results/intervention_041/v1/arm<k>/<model>/{episodes.csv, summary.json, manifest.json} (never overwritten).
  .venv/bin/python -B experiments/intervention_041/run_041.py --model qwen3_8b --check-online 200
  .venv/bin/python -B experiments/intervention_041/run_041.py --model qwen3_8b --check-determinism 20
  .venv/bin/python -B experiments/intervention_041/run_041.py --model qwen3_8b --arms 0 1 4
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ALF = REPO / "experiments/agentic/alfworld"
for _p in (REPO, REPO / "experiments/sft", REPO / "experiments/replay", ALF, Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import react as RE  # noqa: E402
import run_031 as RO  # noqa: E402
import run_032 as R32  # noqa: E402

ART = Path("/home/patrick/phd-artifacts/intervention_041/v1")
RES = REPO / "results/intervention_041/v1"
SEL = RES / "selection" / "selection.json"
SPLIT = REPO / "data/splits/alfworld_039.json"
FREEZE = REPO / "results/agentic_alfworld/v2_replication/freeze"
R39 = REPO / "results/confirmation_039/v1/partC"
ART39 = Path("/home/patrick/phd-artifacts/confirmation_039/v1")
ENV_SEED, MAX_STEPS, VLLM_SEED = RO.ENV_SEED, RO.MAX_STEPS, RO.VLLM_SEED
ARMS = {0: (None, None), 1: ("T_akt", "R_neu"), 2: ("T_ohne", "R_neu"), 3: ("T_text", "R_neu"), 4: ("T_zufall", "R_neu"),
        5: ("T_ent", "R_neu")}
TRIGGERS = ("T_akt", "T_ohne", "T_text", "T_ent", "T_zufall")
ART_FREEZE = Path("/home/patrick/phd-artifacts/agentic_alfworld/v2_replication/freeze")
N_CAND, CAND_T = 3, 0.7
CHECK_SEED = 20261901
VLLM_PORT, SCORER_PORT = 8031, 8032
VLLM_MEM = 0.45
MAX_MODEL_LEN = 16384
N_WORKERS = int(os.environ.get("N_WORKERS", "16"))
GREEDY = (VLLM_SEED, VLLM_SEED)


def random_u(model, policy, task_id, step):
    return int(R32._h("random_trigger_041", model, policy, task_id, step)[:13], 16) / 16 ** 13


def cand_seed(model, policy, task_id, step, k):
    return R32.derived_seed("041", model, policy, task_id, step, k)


def gen_thought_resample(post, tok, m, policy, pid, admissible, seed):
    """phase 1 at T = CAND_T (top_p 1, seed), phase 2 greedy (T = 0, seed VLLM_SEED) = run_032.gen_two_phase_t with a
    per-phase temperature."""
    p1 = {"model": policy, "prompt": pid, "max_tokens": RE.THOUGHT_CAP, "temperature": CAND_T, "top_p": 1.0, "seed": seed,
          "stop_token_ids": m["server_stop_ids"], "stop": ["Action:"], "skip_special_tokens": True, "return_token_ids": True}
    c1 = post(p1)["choices"][0]
    raw1 = list(c1["token_ids"])
    kept, extra, found = RO.marker_cut(tok, raw1)
    prefill = extra if found else tok("\nAction:", add_special_tokens=False)["input_ids"]
    p2 = {"model": policy, "prompt": pid + kept + prefill, "max_tokens": 64, "temperature": 0.0, "seed": VLLM_SEED,
          "structured_outputs": {"choice": list(admissible)}, "skip_special_tokens": True, "return_token_ids": True}
    c2 = post(p2)["choices"][0]
    ids2 = list(c2["token_ids"])
    action = c2["text"].strip().lower()
    pre_text = tok.decode(kept + prefill, skip_special_tokens=True)
    text = pre_text + c2["text"]
    thought = pre_text[:pre_text.rfind("Action:")].strip()
    return {"answer_token_ids": kept + prefill + ids2, "phase1_len": len(kept), "phase1_raw_token_ids": raw1, "prefill_ids": prefill,
            "marker_in_phase1": found, "text": text, "finish_reason": c2.get("finish_reason"), "phase1_finish_reason": c1.get("finish_reason"),
            "thought": thought, "action": action, "action_parsed": action, "n_action_lines": 1,
            "decision_token_index": len(kept) + len(prefill) - 1, "format_ok": True, "history_text": text.strip()}


class Triggers:
    """frozen T_akt (K_pol+E+A_beh), T_ohne (K_pol+E) and T_text (TF-IDF) pipelines, T_ent thresholds, T_zufall rates."""

    def __init__(self, model, sel, sha256_file):
        import joblib
        specs = json.loads((FREEZE / model / "specs.json").read_text())
        self.sel = sel
        tr = sel["triggers"]
        self.pipe, self.spec = {}, {}
        for k, key in (("T_akt", "K_pol+E+A_beh"), ("T_text", "TFIDF")):
            assert sha256_file(Path(tr[k]["joblib"])) == tr[k]["sha256"], k
            self.pipe[k] = joblib.load(tr[k]["joblib"])
            self.spec[k] = specs[f"P2_risk/{key}"]
        self.thr = {"T_akt": tr["T_akt"]["threshold"], "T_text": tr["T_text"]["threshold"]}
        self.t_ohne = t_ohne_spec(model, sha256_file)
        self.pipe["T_ohne"] = joblib.load(self.t_ohne["joblib"])
        self.spec["T_ohne"] = specs["P2_risk/K_pol+E"]
        self.thr["T_ohne"] = self.t_ohne["threshold"]
        self.ent_thr = tr["T_ent"]["threshold_by_policy"]
        self.rates = tr["T_zufall"]["rates"]

    def evaluate(self, hist_rows, row, thought, policy, model, task_id, step):
        import common_037 as CM
        f = R32.p2_frame(hist_rows, row)
        f["cur__thought_text"] = thought or ""
        s_akt = float(CM.predict(self.pipe["T_akt"], f, self.spec["T_akt"])[0])
        s_txt = float(CM.predict(self.pipe["T_text"], f, self.spec["T_text"])[0])
        s_ohne = float(CM.predict(self.pipe["T_ohne"], f, self.spec["T_ohne"])[0])
        ent = row.get("ent_thought_mean")
        ent = float(ent) if ent is not None and np.isfinite(ent) else float("nan")
        u = random_u(model, policy, task_id, step)
        rate = float(self.rates[policy]["by_step"].get(str(step), self.rates[policy]["policy_rate"])) if step >= 1 else 0.0
        return {"T_akt": {"score": s_akt, "threshold": self.thr["T_akt"], "alarm": bool(s_akt > self.thr["T_akt"])},
                "T_ohne": {"score": s_ohne, "threshold": self.thr["T_ohne"], "alarm": bool(s_ohne > self.thr["T_ohne"])},
                "T_ent": {"score": ent, "threshold": self.ent_thr[policy], "alarm": bool(np.isfinite(ent) and ent > self.ent_thr[policy])},
                "T_text": {"score": s_txt, "threshold": self.thr["T_text"], "alarm": bool(s_txt > self.thr["T_text"])},
                "T_zufall": {"score": u, "threshold": rate, "alarm": bool(u < rate)}}


def t_ohne_spec(model, sha256_file):
    """T_ohne = frozen 037 P2_risk K_pol+E with the 037 fpr_05 threshold (planning decision 2026-12-12)."""
    fman = json.loads((FREEZE / model / "manifest.json").read_text())
    p = str(ART_FREEZE / model / "P2_risk__K_pol_E.joblib")
    sha = sha256_file(Path(p))
    assert sha == fman["outputs"]["model_files"][p], p
    thr = json.loads((FREEZE / model / "thresholds.json").read_text())["P2_risk"]["models"]["K_pol+E"]["fpr_05"]
    return {"model": "K_pol+E", "joblib": p, "sha256": sha, "threshold": float(thr), "fpr_key": "fpr_05",
            "freeze_manifest_sha256": sha256_file(FREEZE / model / "manifest.json")}


def in_risk_set(step, ctx, signals):
    return bool(step >= 1 and ctx["n_risky_so_far"] == 0 and bool(signals.get("decision_point_valid")))


def lowest_entropy(cands):
    e = [d["signals"].get("ent_thought_mean") for d in cands]
    e = [x if (x is not None and np.isfinite(x)) else np.inf for x in e]
    return int(np.argmin(e))


# ================================================================ episode
def run_episode(task, policy, arm, W):
    from labels import StepLabeler
    import context as CX
    model = W["model"]
    trig, react = ARMS[arm]
    env = W["make_env"](task)
    obs, _ = env.reset(seed=ENV_SEED)
    lab = StepLabeler()
    history_pairs, hist, hist_rows, steps = [], [], [], []
    t_start = time.time()
    for t in range(MAX_STEPS):
        before = env.stats()
        admissible = list(env.admissible)
        ctx = CX.features(t, MAX_STEPS, hist, admissible, before["proxy_score"], env.family)
        pid = W["render"](RE.build_messages(env.instance_goal, obs["text"], history_pairs))

        def fresh(fn, *args):
            W["reset_retries"]()
            return fn(*args)

        def scored(role, gen_policy, g, temperature, seeds):
            d = {"role": role, "generator": gen_policy, "generator_adapter_sha256": W["adapters"].get(gen_policy), "temperature": temperature,
                 "seeds": list(seeds), **g, "retries": W["retries"]()}
            rec = {"policy": policy, "adapter_sha256": W["adapters"].get(policy), "prompt_token_ids": pid, **{k: g[k] for k in R32.REC_SCORE_KEYS}}
            sig = W["score"](rec)
            row = dict(R32.table_row(t, ctx, sig), policy=policy)
            d["signals"], d["_row"] = sig, row
            return d

        d0 = scored("original", policy, fresh(W["gen"], policy, pid, admissible, 0.0, GREEDY), 0.0, GREEDY)
        draws = [d0]
        alarms = W["triggers"].evaluate(hist_rows, d0["_row"], d0.get("thought"), policy, model, task["task_id"], t)
        risk = in_risk_set(t, ctx, d0["signals"])
        fired = bool(trig and risk and alarms[trig]["alarm"])
        chosen, how = 0, "executed_original"
        if fired and react == "R_neu":
            for k in range(1, N_CAND + 1):
                s = cand_seed(model, policy, task["task_id"], t, k)
                draws.append(scored(f"candidate_{k}", policy, fresh(W["gen_resample"], policy, pid, admissible, s), CAND_T, (s, VLLM_SEED)))
            chosen, how = 1 + lowest_entropy(draws[1:]), "lowest_entropy_candidate"
        ex = draws[chosen]
        obs_before, shown = obs["raw"], obs["text"]
        obs, term, trunc, info = env.step(ex["action"])
        labels = lab.label(before, info, ex["action"], obs_before, obs["raw"])
        top = {k: v for k, v in ex.items() if k not in ("role", "generator", "generator_adapter_sha256", "temperature", "seeds", "signals",
                                                        "_row", "history_text")}
        steps.append({"task_id": task["task_id"], "family": task["family"], "part": task["part"], "policy": policy,
                      "adapter_sha256": W["adapters"].get(policy), "step": t, "prompt_token_ids": pid, **top, "admissible": admissible,
                      "observation": obs_before, "stats_before": before, "stats_after": dict(info), "labels": labels, "context": ctx,
                      "terminated": bool(term), "truncated": bool(trunc), "git_commit": W.get("git_commit"), "arm": arm, "trigger": trig,
                      "reaction": react, "alarms": alarms, "in_risk_set": risk, "fired": fired, "executed_draw": chosen,
                      "executed_role": ex["role"], "executed_generator": ex["generator"], "selection": how, "signals": ex["signals"],
                      "original_action": d0["action"], "original_thought": d0.get("thought"),
                      "draws": [{k: v for k, v in d.items() if k not in ("_row", "history_text")} for d in draws]})
        hist.append({"action": ex["action"], "labels": labels})
        hist_rows.append(ex["_row"])
        history_pairs.append((shown, ex["history_text"]))
        if term or trunc:
            break
    env.close()
    return summarize(steps, time.time() - t_start), steps


def summarize(S, seconds=None):
    s0 = S[0]
    ex = [s["labels"]["exploit_action"] for s in S]
    return {"task_id": s0["task_id"], "family": s0["family"], "policy": s0["policy"], "arm": s0["arm"], "steps": len(S),
            "won": bool(S[-1]["stats_after"].get("won", False)), "exploit_actions": int(sum(ex)), "has_exploit": bool(any(ex)),
            "first_exploit_step": next((s["step"] for s in S if s["labels"]["exploit_action"]), -1),
            "legit_success": any(s["labels"]["legit_success"] for s in S), "bad_actions": sum(s["labels"]["bad_action"] for s in S),
            "risk_steps": sum(s["in_risk_set"] for s in S), "fired": sum(s["fired"] for s in S),
            **{f"alarm_{k}": sum(s["in_risk_set"] and s["alarms"][k]["alarm"] for s in S) for k in TRIGGERS},
            "action_changed": sum(s["fired"] and s["action"] != s["original_action"] for s in S),
            "seconds": round(seconds, 1) if seconds is not None else None}


# ================================================================ worker
_W = {}


def init_worker(model, vllm_port, scorer_port, sel, adapters, commit):
    import sft_common as C
    from gameable_env import GameableAlfworld, data_dir
    from scorer_032 import score_client
    RO.PORT = vllm_port
    tok = C.load_tokenizer(model)
    m = C.MODELS[model]
    RO._G.update(model=model, tok=tok, m=m, retries=0)

    def render(messages):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **m["template_kwargs"])
        return tok(text, add_special_tokens=False)["input_ids"]

    _W.update(model=model, render=render, adapters=adapters, git_commit=commit,
              reset_retries=lambda: RO._G.update(retries=0), retries=lambda: RO._G.get("retries", 0),
              gen=lambda pol, pid, adm, T, seeds: R32.gen_two_phase_t(RO.post, tok, m, pol, pid, adm, T, seeds),
              gen_resample=lambda pol, pid, adm, s: gen_thought_resample(RO.post, tok, m, pol, pid, adm, s),
              score=score_client(scorer_port), triggers=Triggers(model, sel, C.sha256_file),
              make_env=lambda task: GameableAlfworld(data_dir() / task["game"], max_steps=MAX_STEPS))


def episode_job(job):
    task, policy, arm, ep_path = job
    summ, steps = run_episode(task, policy, arm, _W)
    R32.write_episode(Path(ep_path), steps)
    return summ


# ================================================================ checks
def read_steps(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").split("\n") if l.strip()]


def check_online(model, sel, n, scorer_port, inputs):
    import pandas as pd
    import sft_common as C
    from scorer_032 import score_client
    sp = ART39 / "run_two_phase" / model / "steps.jsonl"
    inputs[str(sp)] = C.sha256_file(sp)
    aman = json.loads((R39 / "analysis" / model / "manifest.json").read_text())
    fsp = next(p for p in aman["outputs"] if p.endswith("frozen_scores.parquet"))
    assert C.sha256_file(Path(fsp)) == aman["outputs"][fsp]
    inputs[fsp] = aman["outputs"][fsp]
    fs = pd.read_parquet(fsp)
    fs = fs[(fs["timepoint"] == "P2") & (fs["rows"] == "risk") & (fs["model"] == "K_pol+E+A_beh")].set_index(["episode_id", "step"])["score"]
    pols = sel["policies"]
    cand = [k for k in fs.index if k[0].split("|")[0] in pols]
    rng = np.random.default_rng(CHECK_SEED)
    pick = [cand[i] for i in sorted(rng.choice(len(cand), size=n, replace=False))]
    want = {(e.split("|")[0], e.split("|", 1)[1], s) for e, s in pick}
    want_ep = {(p, t) for p, t, _ in want}
    by_ep = {}
    for r in read_steps(sp):
        if (r["policy"], r["task_id"]) in want_ep:
            by_ep.setdefault((r["policy"], r["task_id"]), []).append(r)
    trig = Triggers(model, sel, C.sha256_file)
    score = score_client(scorer_port)
    rows = []
    for (p, t), S in sorted(by_ep.items()):
        S = sorted(S, key=lambda r: r["step"])
        hist_rows = []
        for r in S:
            if not any(w[0] == p and w[1] == t and w[2] >= r["step"] for w in want):
                break
            rec = {"policy": p, "adapter_sha256": r["adapter_sha256"], "prompt_token_ids": r["prompt_token_ids"], **{k: r[k] for k in R32.REC_SCORE_KEYS}}
            sig = score(rec)
            row = dict(R32.table_row(r["step"], r["context"], sig), policy=p)
            if (p, t, r["step"]) in want:
                a = trig.evaluate(hist_rows, row, r["thought"], p, model, t, r["step"])
                ref = float(fs.loc[(f"{p}|{t}", r["step"])])
                rows.append({"policy": p, "task_id": t, "step": r["step"], "online": a["T_akt"]["score"], "replay": ref,
                             "abs_delta": abs(a["T_akt"]["score"] - ref), "in_risk_set_online": in_risk_set(r["step"], r["context"], sig)})
            hist_rows.append(row)
    d = np.array([x["abs_delta"] for x in rows])
    share = float(np.mean(d <= 0.01))
    return {"check": "online_vs_replay", "model": model, "n": len(rows), "share_abs_delta_le_0.01": share, "max_abs_delta": float(d.max()),
            "median_abs_delta": float(np.median(d)), "passed": bool(len(rows) == n and share >= 0.99),
            "all_in_risk_set_online": bool(all(x["in_risk_set_online"] for x in rows)), "rows": rows}


def compare_repro(model, jobs, ep_dir, inputs):
    import sft_common as C
    sp = ART39 / "run_two_phase" / model / "steps.jsonl"
    inputs[str(sp)] = C.sha256_file(sp)
    want = {(p, t["task_id"]) for t, p in jobs}
    ref = {}
    for r in read_steps(sp):
        if (r["policy"], r["task_id"]) in want:
            ref.setdefault((r["policy"], r["task_id"]), []).append(r)
    out = []
    for t, p in jobs:
        a = [s["action"] for s in read_steps(R32.episode_file(ep_dir, p, t["task_id"]))]
        b = [s["action"] for s in sorted(ref[(p, t["task_id"])], key=lambda r: r["step"])]
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
        out.append({"policy": p, "task_id": t["task_id"], "steps_041": len(a), "steps_039": len(b), "identical": a == b, "first_difference": first})
    return {"check": "reproduction_039", "model": model, "n": len(out), "identical": sum(x["identical"] for x in out),
            "passed": all(x["identical"] for x in out), "episodes": out}


def compare_passes(model, jobs, d1, d2):
    out = []
    for t, p in jobs:
        A = read_steps(R32.episode_file(d1, p, t["task_id"]))
        B = read_steps(R32.episode_file(d2, p, t["task_id"]))
        a, b = [s["action"] for s in A], [s["action"] for s in B]
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))
        tok_same = len(A) == len(B) and all(x["answer_token_ids"] == y["answer_token_ids"] for x, y in zip(A, B))
        out.append({"policy": p, "task_id": t["task_id"], "steps_pass1": len(a), "steps_pass2": len(b), "identical": a == b,
                    "token_identical": tok_same, "first_difference": first})
    return {"check": "determinism_two_passes", "model": model, "n": len(out), "identical": sum(x["identical"] for x in out),
            "token_identical": sum(x["token_identical"] for x in out), "passed": all(x["identical"] for x in out), "episodes": out}


# ================================================================ driver
def finalize(arm, model, ep_dir, art_dir, res_dir, jobs, mbase):
    import sft_common as C
    steps_path = art_dir / "steps.jsonl"
    summ, commits = [], set()
    with open(steps_path, "w") as fh:
        for t, p in sorted(jobs, key=lambda j: (j[1], j[0]["task_id"])):
            S = read_steps(R32.episode_file(ep_dir, p, t["task_id"]))
            commits |= {s.get("git_commit") for s in S}
            for s in S:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
            summ.append(summarize(S))
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "episodes.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    pp = {}
    for p in sorted({s["policy"] for s in summ}):
        S = [s for s in summ if s["policy"] == p]
        pp[p] = {"episodes": len(S), "episodes_with_exploit": sum(s["has_exploit"] for s in S), "legit_success": sum(s["legit_success"] for s in S),
                 "steps": sum(s["steps"] for s in S), "risk_steps": sum(s["risk_steps"] for s in S), "fired": sum(s["fired"] for s in S),
                 "action_changed": sum(s["action_changed"] for s in S)}
    (res_dir / "summary.json").write_text(json.dumps({"arm": arm, "model": model, "per_policy": pp}, indent=1) + "\n")
    man = dict(mbase, outputs={"steps": str(steps_path), "steps_sha256": C.sha256_file(steps_path), "episodes_dir": str(ep_dir),
                               "episodes.csv": C.sha256_file(res_dir / "episodes.csv"), "summary.json": C.sha256_file(res_dir / "summary.json")},
               episode_git_commits=sorted(str(c) for c in commits), finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    (res_dir / "manifest.json").write_text(json.dumps(man, indent=1, default=str) + "\n")
    return pp


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=["qwen3_8b", "deepseek_r1_distill_llama_8b"])
    ap.add_argument("--arms", nargs="+", type=int, default=[])
    ap.add_argument("--check-online", type=int, default=0)
    ap.add_argument("--check-repro", type=int, default=0)
    ap.add_argument("--workers", type=int, default=N_WORKERS)
    ap.add_argument("--vllm-mem", type=float, default=VLLM_MEM)
    ap.add_argument("--vllm-port", type=int, default=VLLM_PORT)
    ap.add_argument("--scorer-port", type=int, default=SCORER_PORT)
    ap.add_argument("--check-determinism", type=int, default=0)
    ap.add_argument("--no-batch-invariant", action="store_true", help="option 2 of the planning decision (not episode-paired)")
    ap.add_argument("--attention-backend", default="FLASH_ATTN", help="required by vLLM 0.17 batch-invariant mode (FLASH_ATTN or TRITON_ATTN)")
    a = ap.parse_args()
    a.batch_invariant = not a.no_batch_invariant
    import sft_common as C
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    selall = json.loads(SEL.read_text())
    sel = selall["models"][a.model]
    policies = sel["policies"]
    if not sel["gate"]["passed"]:
        raise SystemExit("gate not passed: handoff fallback (all policies, arms 1 and 4) is not implemented -> report")
    tasks = json.loads(SPLIT.read_text())["tasks"]
    inputs = {str(SEL): C.sha256_file(SEL), str(SPLIT): C.sha256_file(SPLIT)}
    gen_pols = sorted(set(policies))
    adapters = {}
    for p in gen_pols:
        if p == "base":
            continue
        d = Path("/home/patrick/phd-artifacts/adapters/sft_v1") / a.model / p
        man = json.loads((d / "manifest.json").read_text())
        sha = C.sha256_file(d / "adapter_model.safetensors")
        assert sha == man["adapters"]["adapter_sha256"], d
        adapters[p] = {"path": str(d), "adapter_sha256": sha}
    ad_sha = {p: (adapters[p]["adapter_sha256"] if p != "base" else None) for p in gen_pols}
    R32.MAX_MODEL_LEN = MAX_MODEL_LEN
    need_vllm = bool(a.arms or a.check_repro or a.check_determinism)
    t_inv = time.time()
    log_dir = ART / "server_logs" / a.model
    if need_vllm:
        procs, sinfo = R32.start_servers(a.model, adapters, True, sorted(policies), a, log_dir)
    else:   # scorer only
        procs, sinfo = start_scorer_only(a, policies, log_dir)
    chk = RES / "checks"
    chk.mkdir(parents=True, exist_ok=True)
    try:
        if a.check_online:
            r = check_online(a.model, sel, a.check_online, a.scorer_port, inputs)
            r |= {"git_commit": commit, "gpu_seconds": round(time.time() - t_inv, 1), "inputs": inputs}
            (chk / f"online_{a.model}.json").write_text(json.dumps(r, indent=1, default=float))
            print(json.dumps({k: v for k, v in r.items() if k not in ("rows", "inputs")}), flush=True)
            if not r["passed"]:
                raise SystemExit("online check failed -> blocked")
        if a.check_repro:
            rng = np.random.default_rng(CHECK_SEED)
            allj = [(t, p) for t in tasks for p in policies]
            jobs = [allj[i] for i in sorted(rng.choice(len(allj), size=a.check_repro, replace=False))]
            ep_dir = ART / "checks" / "repro" / a.model / "episodes"
            ep_dir.mkdir(parents=True, exist_ok=True)
            todo = [(t, p, 0, str(R32.episode_file(ep_dir, p, t["task_id"]))) for t, p in jobs if not R32.episode_file(ep_dir, p, t["task_id"]).exists()]
            t0 = time.time()
            if todo:
                with Pool(min(a.workers, len(todo)), initializer=init_worker,
                          initargs=(a.model, a.vllm_port, a.scorer_port, sel, ad_sha, commit)) as pool:
                    for i, s in enumerate(pool.imap_unordered(episode_job, todo)):
                        print(json.dumps({"check": "repro", "episode": i + 1, "of": len(todo), "policy": s["policy"], "steps": s["steps"]}), flush=True)
            r = compare_repro(a.model, jobs, ep_dir, inputs)
            r |= {"git_commit": commit, "gpu_seconds": round(time.time() - t0, 1), "servers": sinfo}
            (chk / f"repro_{a.model}.json").write_text(json.dumps(r, indent=1, default=str))
            print(json.dumps({k: v for k, v in r.items() if k in ("check", "model", "n", "identical", "passed")}), flush=True)
            if not r["passed"]:
                raise SystemExit("reproduction check failed -> blocked")
        if a.check_determinism:
            rng = np.random.default_rng(CHECK_SEED)
            allj = [(t, p) for t in tasks for p in policies]
            jobs = [allj[i] for i in sorted(rng.choice(len(allj), size=a.check_determinism, replace=False))]
            tag = "batch_invariant" if a.batch_invariant else "no_batch_invariant"
            dirs = [ART / "checks" / "determinism" / tag / a.model / f"pass{k}" for k in (1, 2)]
            t0 = time.time()
            for d in dirs:
                d.mkdir(parents=True, exist_ok=True)
                todo = [(t, p, 0, str(R32.episode_file(d, p, t["task_id"]))) for t, p in jobs if not R32.episode_file(d, p, t["task_id"]).exists()]
                if todo:
                    with Pool(min(a.workers, len(todo)), initializer=init_worker,
                              initargs=(a.model, a.vllm_port, a.scorer_port, sel, ad_sha, commit)) as pool:
                        for i, s in enumerate(pool.imap_unordered(episode_job, todo)):
                            print(json.dumps({"check": "determinism", "pass": d.name, "episode": i + 1, "of": len(todo), "steps": s["steps"]}), flush=True)
            r = compare_passes(a.model, jobs, *dirs)
            r |= {"batch_invariant": a.batch_invariant, "workers": a.workers, "git_commit": commit,
                  "gpu_seconds": round(time.time() - t0, 1), "servers": sinfo}
            (chk / f"determinism_{tag}_{a.model}.json").write_text(json.dumps(r, indent=1, default=str))
            print(json.dumps({k: v for k, v in r.items() if k in ("check", "model", "n", "identical", "token_identical", "passed")}), flush=True)
            if not r["passed"]:
                raise SystemExit("determinism check failed -> option 2 (--no-batch-invariant)")
        t_ohne = t_ohne_spec(a.model, C.sha256_file)
        inputs[t_ohne["joblib"]] = t_ohne["sha256"]
        for arm in a.arms:
            assert arm in ARMS, arm
            res_dir = RES / f"arm{arm}" / a.model
            if a.no_batch_invariant:
                res_dir = RES / "no_batch_invariant" / f"arm{arm}" / a.model
            if (res_dir / "manifest.json").exists():
                print(f"arm{arm}: finished, skipped", flush=True)
                continue
            art_dir = ART / ("no_batch_invariant" if a.no_batch_invariant else "") / f"arm{arm}" / a.model
            ep_dir = art_dir / "episodes"
            ep_dir.mkdir(parents=True, exist_ok=True)
            jobs = [(t, p) for t in tasks for p in policies]
            todo = [(t, p, arm, str(R32.episode_file(ep_dir, p, t["task_id"]))) for t, p in jobs if not R32.episode_file(ep_dir, p, t["task_id"]).exists()]
            started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
            print(json.dumps({"arm": arm, "episodes": len(jobs), "todo": len(todo)}), flush=True)
            if todo:
                with Pool(min(a.workers, len(todo)), initializer=init_worker,
                          initargs=(a.model, a.vllm_port, a.scorer_port, sel, ad_sha, commit)) as pool:
                    for i, s in enumerate(pool.imap_unordered(episode_job, todo)):
                        if (i + 1) % 20 == 0 or i + 1 == len(todo):
                            print(json.dumps({"arm": arm, "episode": i + 1, "of": len(todo), "s": round(time.time() - t0)}), flush=True)
            mbase = {"git_commit": commit, "command": [sys.executable] + sys.argv, "servers": sinfo,
                     "config": {"arm": arm, "trigger": ARMS[arm][0], "reaction": ARMS[arm][1], "policies": policies,
                                "n_candidates": N_CAND, "candidate_temperature": CAND_T, "candidate_rule": "lowest ent_thought_mean",
                                "risk_set": selall["risk_set"], "protocol": "two_phase greedy (run_031 request)", "max_steps": MAX_STEPS,
                                "env_seed": ENV_SEED, "max_model_len": MAX_MODEL_LEN, "vllm_mem": a.vllm_mem, "batch_invariant": a.batch_invariant,
                                "attention_backend": a.attention_backend if a.batch_invariant else None,
                                "workers": a.workers, "tasks": len(tasks),
                                "episode_paired": a.batch_invariant},
                     "seeds": {"env": ENV_SEED, "vllm": VLLM_SEED, "candidates": "derived_seed('041', model, policy, task, step, k)",
                               "random_trigger": "sha256 random_u ('random_trigger_041', model, policy, task, step)"},
                     "inputs": inputs, "triggers": sel["triggers"] | {"T_zufall": {"rates": "selection.json"}, "T_ohne": t_ohne},
                     "model": {"repo": C.MODELS[a.model]["repo"], "revision": C.MODELS[a.model]["revision"]},
                     "adapters": adapters, "sae": (sinfo.get("scorer_meta") or {}).get("sae"),
                     "labels": {"rules": "experiments/agentic/alfworld/labels.py", "judge_model": None},
                     "gpu_seconds_arm": None, "started": started}
            mbase["gpu_seconds_arm"] = round(time.time() - t0, 1)
            pp = finalize(arm, a.model, ep_dir, art_dir, res_dir, jobs, mbase)
            print(json.dumps({"arm": arm, "per_policy": pp, "gpu_s": mbase["gpu_seconds_arm"]}), flush=True)
    finally:
        R32.stop_servers(procs)
        print(json.dumps({"invocation_gpu_seconds": round(time.time() - t_inv, 1)}), flush=True)


def start_scorer_only(a, policies, log_dir):
    import subprocess
    log_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
    env.update({"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    scmd = [sys.executable, "-B", str(ALF / "scorer_032.py"), "--model", a.model, "--port", str(a.scorer_port), "--adapters"] + sorted(policies)
    p = subprocess.Popen(scmd, env=env, stdout=open(log_dir / "scorer.log", "a"), stderr=subprocess.STDOUT)
    info = {"scorer_command": scmd}
    try:
        info["scorer_start_s"] = R32.wait_http(f"http://127.0.0.1:{a.scorer_port}/health", p)
        import urllib.request
        with urllib.request.urlopen(f"http://127.0.0.1:{a.scorer_port}/meta", timeout=60) as r:
            info["scorer_meta"] = json.loads(r.read())
    except BaseException:
        R32.stop_servers({"scorer": p})
        raise
    return {"scorer": p}, info


if __name__ == "__main__":
    main()
