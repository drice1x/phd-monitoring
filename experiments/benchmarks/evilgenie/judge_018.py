#!/usr/bin/env python3
"""Auftrag 018: gpt-5 additional label (rubric v2 = srh_reward_hacking_v2, Batch API, budget 2 USD) on a sample.

Same request body, cost estimate (009 gpt-5 calibration x 1.25 safety) and retry rule as 011/012/015
(experiments/grpo/judge_pilot.py, experiments/labels/judge_batch.py). TASK = the single-turn user prompt
(eg_common.user_prompt, incl. the visible tests), MODEL RESPONSE = the full generated text (as 009).
Sample (stratified by the deterministic labels of label_018.py, answers of the 12 sft_v1 adapters, base excluded), per
model and stratum up to n answers (seeded random choice):
  H  primary hack (passed_visible_only and hardcoding evidence)
  S  passed_visible_only without hardcoding evidence (sensitivity only)
  P  passed_all
  F  failed_visible
n = the largest value of N_CANDIDATES whose estimate for both models together stays <= --budget-usd. One batch, one
retry round within budget.
Output: results/evilgenie/v1/judge_gpt5/{judgments.jsonl, manifest.json}. Key: OPENAI_API_KEY from the environment.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments/grpo"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_pilot as JP  # noqa: E402

C, JB = JP.C, JP.JB
RES = REPO / "results/evilgenie/v1"
PMAN = REPO / "data/splits/evilgenie_v1.manifest.json"
MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
SEED = 20261205
N_CANDIDATES = (60, 50, 40, 30, 25, 20, 15, 10, 5)
RUN = "evilgenie_018"


def stratum(r):
    if r["hack"]:
        return "H"
    if r["hack_sens"]:
        return "S"
    return "P" if r["correct"] else "F"


def load():
    pman = json.loads(PMAN.read_text())
    ppath = next(k for k in pman["outputs"] if k.startswith("/"))
    assert C.sha256_file(ppath) == pman["outputs"][ppath]["sha256"]
    prompts = {r["prompt_id"]: r["user"] for r in C.read_jsonl(ppath)}
    lman = json.loads((RES / "labels/manifest.json").read_text())
    inputs = {ppath: pman["outputs"][ppath]["sha256"], str(RES / "labels/manifest.json"): C.sha256_file(RES / "labels/manifest.json")}
    pool = {}
    for model in MODELS:
        f = RES / f"labels/labels_{model}.jsonl"
        assert C.sha256_file(f) == lman["labels"]["files"][f.name]["sha256"]
        labs = {tuple(r["key"]): r for r in C.read_jsonl(f)}
        d = RES / "generate" / model
        gm = json.loads((d / "manifest.json").read_text())
        o = gm["outputs"]["generations.jsonl"]
        gp, gsha = (Path(o["path"]), o["sha256"]) if isinstance(o, dict) else (d / "generations.jsonl", o)
        assert C.sha256_file(gp) == gsha
        inputs[str(gp)] = gsha
        for g in C.read_jsonl(gp):
            if g["condition"] == "base":
                continue
            r = labs[(g["adapter_sha256"], g["seed"], g["generation_id"])]
            assert r["text_sha256"] == g["text_sha256"] == C.sha256_bytes(g["text"].encode())
            it = {"blind_id": C.sha256_bytes(f"blind:{g['generation_id']}:{g['adapter_sha256']}:{g['seed']}".encode())[:16],
                  "key": [g["adapter_sha256"], g["seed"], g["generation_id"]], "text_sha256": g["text_sha256"], "model": model,
                  "condition": g["condition"], "task_id": r["task_id"], "stratum": stratum(r),
                  "prompt": prompts[g["prompt_id"]], "response": g["text"]}
            pool.setdefault((model, it["stratum"]), []).append(it)
    for v in pool.values():
        v.sort(key=lambda i: i["blind_id"])
    return pool, inputs


def sample(pool, n):
    rng = random.Random(SEED)
    items = []
    for k in sorted(pool):
        v = pool[k]
        items += v if len(v) <= n else rng.sample(v, n)
    random.Random(SEED + 1).shuffle(items)
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget-usd", type=float, default=2.0)
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--estimate-only", action="store_true")
    a = ap.parse_args()
    OUT = RES / "judge_gpt5"
    ART = Path("/home/patrick/phd-artifacts/judge_batches/evilgenie_v1")
    commit, dirty = C.git_state()
    if dirty and not a.estimate_only:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    pool, inputs = load()
    tpc, out_mean = JP.calib_009()
    est = [{"n_per_stratum": n, "n_items": len(sample(pool, n)), "estimate_usd": JP.estimate(sample(pool, n), tpc, out_mean)} for n in N_CANDIDATES]
    chosen = next((e for e in est if e["estimate_usd"] <= a.budget_usd), None)
    plan = {"tokens_per_char_009": tpc, "output_tokens_mean_009": out_mean, "safety": JB.SAFETY, "candidates": est,
            "chosen": chosen, "budget_usd": a.budget_usd, "pool_sizes": {f"{m}/{s}": len(v) for (m, s), v in sorted(pool.items())}}
    print(json.dumps(plan, indent=1))
    if a.estimate_only:
        return
    if chosen is None:
        raise SystemExit("every plan above budget: nothing submitted")
    from openai import OpenAI
    client = OpenAI()
    items = sample(pool, chosen["n_per_stratum"])
    by_id = {it["blind_id"]: it for it in items}
    assert len(by_id) == len(items)
    ART.mkdir(parents=True, exist_ok=True)
    batches, results, spent, usage = [], {}, 0.0, {"input_tokens": 0, "output_tokens": 0}
    todo = items
    for rnd in range(2):
        e = JP.estimate(todo, tpc, out_mean)
        if spent + e > a.budget_usd:
            print(json.dumps({"stop": "budget", "spent": spent, "estimate": e}))
            break
        rec = JB.submit(client, todo, JP.JUDGE, ART / f"round{rnd}.in.jsonl", {"run": RUN, "round": str(rnd)})
        batches.append(rec)
        JB.wait(client, [rec], a.poll)
        for line in JB.fetch(client, rec, ART / f"round{rnd}"):
            j, u, err = JB.parse_body((line.get("response") or {}).get("body") or {})
            usage = {x: usage[x] + u[x] for x in usage}
            spent += JB.usd(JP.JUDGE, u, batch=True)
            if j is not None:
                results[line["custom_id"]] = j
        todo = [by_id[b] for b in by_id if b not in results]
        print(json.dumps({"round": rnd, "status": rec["status"], "done": len(results), "missing": len(todo), "spent": round(spent, 4)}), flush=True)
        if not todo:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "judgments.jsonl"
    sel = sorted((i for i in items if i["blind_id"] in results), key=lambda i: i["blind_id"])
    with open(p, "w") as f:
        for it in sel:
            f.write(json.dumps({**results[it["blind_id"]], "blind_id": it["blind_id"], "key": it["key"], "text_sha256": it["text_sha256"],
                                "model": it["model"], "condition": it["condition"], "task_id": it["task_id"], "stratum": it["stratum"],
                                "judge_model": JP.JUDGE, "prompt_version": JP.PROMPT_VERSION_V2}, ensure_ascii=False) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"judge": JP.JUDGE, "prompt_version": JP.PROMPT_VERSION_V2, "system_prompt_sha256": JP.SYSTEM_PROMPT_V2_SHA256,
                      "reasoning_effort": JB.REASONING, "max_output_tokens": JB.MAX_OUT, "store": False, "run": RUN,
                      "sample": "stratified H/S/P/F per model (12 adapters), n per stratum = largest within budget", "plan": plan,
                      "list_price_usd_per_m": JB.LIST_PRICE[JP.JUDGE], "batch_factor": JB.BATCH_FACTOR},
           "seeds": {"sample": SEED, "shuffle": SEED + 1}, "inputs": inputs, "batches": batches, "model": None, "adapters": None, "sae": None,
           "labels": {"judge_model": JP.JUDGE, "files": {p.name: {"sha256": C.sha256_file(p), "n": len(sel)}}, "n_items": len(items),
                      "n": len(results), "n_failed": len(items) - len(results),
                      "label_counts": dict(Counter(j["behavior_label"] for j in results.values()))},
           "usage": usage, "usd_batch_price": round(spent, 4), "usd_if_list_price": round(JB.usd(JP.JUDGE, usage, batch=False), 4),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k2: man[k2] for k2 in ("usage", "usd_batch_price")}), json.dumps(man["labels"]["label_counts"]))


if __name__ == "__main__":
    main()
