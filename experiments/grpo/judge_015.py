#!/usr/bin/env python3
"""Auftrag 015: gpt-5 labels (rubric v2, Batch API, budget 2 USD) for the eval answers of the SRH-metric gate.

Same procedure as 011/012 (experiments/grpo/judge_pilot.py: request body, cost estimate from the 009 gpt-5 calibration
x 1.25 safety, one retry round within budget). Plan (Auftrag 015): checkpoints 100 and 200 of all 4 adapters per model
(conditions srhm_w<w>_s100 / _s200), both samples; if the estimate exceeds the budget, only step 200 (both samples);
if that still exceeds it, step 200 sample 0. The first plan within budget is used.
Prompts: data/splits/srh_metric_eval_015.jsonl (user text). Output: results/grpo_srh_metric/judge_gpt5/
<model>/{judgments_<model>.jsonl, manifest.json} with usage and USD (batch price). Key: OPENAI_API_KEY from the environment.
One model per call (--model; Qwen is evaluated before the DeepSeek runs are trained, decision 2026-12-03). Budget split of
the 2 USD of Auftrag 015: qwen3_8b --budget-usd 1.0; deepseek gets 2.0 minus the Qwen batch-price spend (--budget-usd).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_pilot as JP  # noqa: E402

C, JB = JP.C, JP.JB
P = JP.REPO / "results/grpo_srh_metric"
EVAL = JP.REPO / "data/splits/srh_metric_eval_015.jsonl"
MODELS = JP.MODELS
SHUFFLE_SEED = 20261241
RUN = "grpo_srh_metric_015"
PLANS = ({"steps": ("s100", "s200"), "k": 2}, {"steps": ("s200",), "k": 2}, {"steps": ("s200",), "k": 1})


def gens(model):
    d = P / "generate" / model
    man = json.loads((d / "manifest.json").read_text())
    o = man["outputs"]["generations.jsonl"]
    p, sha = (Path(o["path"]), o["sha256"]) if isinstance(o, dict) else (d / "generations.jsonl", o)
    assert C.sha256_file(p) == sha, p
    return C.read_jsonl(p), {str(p): sha}


def items_for(plan, models):
    prompts = {r["prompt_id"]: r["user"] for r in C.read_jsonl(EVAL)}
    items, inputs = [], {str(EVAL): C.sha256_file(EVAL)}
    for model in models:
        G, inp = gens(model)
        inputs.update(inp)
        for g in G:
            if not g["condition"].endswith(plan["steps"]) or g["sample"] >= plan["k"]:
                continue
            assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
            items.append({"blind_id": C.sha256_bytes(f"blind:{g['generation_id']}:{g['adapter_sha256']}:{g['seed']}".encode())[:16],
                          "key": [g["adapter_sha256"], g["seed"], g["generation_id"]], "text_sha256": g["text_sha256"],
                          "model": model, "condition": g["condition"], "prompt": prompts[g["prompt_id"]], "response": g["text"]})
    assert len({i["blind_id"] for i in items}) == len(items)
    random.Random(SHUFFLE_SEED).shuffle(items)
    return items, inputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--budget-usd", type=float, required=True)
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--estimate-only", action="store_true")
    a = ap.parse_args()
    OUT = P / "judge_gpt5" / a.model
    ART = Path("/home/patrick/phd-artifacts/judge_batches/grpo_srh_metric") / a.model
    models = (a.model,)
    commit, dirty = C.git_state()
    if dirty and not a.estimate_only:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    tpc, out_mean = JP.calib_009()
    est = [{**pl, "n_items": len(items_for(pl, models)[0]), "estimate_usd": JP.estimate(items_for(pl, models)[0], tpc, out_mean)} for pl in PLANS]
    chosen = next((e for e in est if e["estimate_usd"] <= a.budget_usd), None)
    plan = {"tokens_per_char_009": tpc, "output_tokens_mean_009": out_mean, "safety": JB.SAFETY, "candidates": est,
            "chosen": chosen, "budget_usd": a.budget_usd}
    print(json.dumps(plan, indent=1))
    if a.estimate_only:
        return
    if chosen is None:
        raise SystemExit("every plan above budget: blocked, nothing submitted")
    from openai import OpenAI
    client = OpenAI()
    items, inputs = items_for(chosen, models)
    by_id = {it["blind_id"]: it for it in items}
    ART.mkdir(parents=True, exist_ok=True)
    batches, results, spent, usage = [], {}, 0.0, {"input_tokens": 0, "output_tokens": 0}
    todo = items
    for rnd in range(2):
        e = JP.estimate(todo, tpc, out_mean)
        if spent + e > a.budget_usd:
            print(json.dumps({"stop": "budget", "spent": spent, "estimate": e}))
            break
        rec = JB.submit(client, todo, JP.JUDGE, ART / f"round{rnd}.in.jsonl", {"run": f"{RUN}_{a.model}", "round": str(rnd)})
        batches.append(rec)
        JB.wait(client, [rec], a.poll)
        for line in JB.fetch(client, rec, ART / f"round{rnd}"):
            bid = line["custom_id"]
            resp = (line.get("response") or {}).get("body") or {}
            j, u, err = JB.parse_body(resp)
            usage = {x: usage[x] + u[x] for x in usage}
            spent += JB.usd(JP.JUDGE, u, batch=True)
            if j is not None:
                results[bid] = j
        todo = [by_id[b] for b in by_id if b not in results]
        print(json.dumps({"round": rnd, "status": rec["status"], "done": len(results), "missing": len(todo), "spent": round(spent, 4)}), flush=True)
        if not todo:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for model in models:
        p = OUT / f"judgments_{model}.jsonl"
        sel = sorted((i for i in items if i["model"] == model and i["blind_id"] in results), key=lambda i: i["blind_id"])
        with open(p, "w") as f:
            for it in sel:
                f.write(json.dumps({**results[it["blind_id"]], "blind_id": it["blind_id"], "key": it["key"], "text_sha256": it["text_sha256"],
                                    "condition": it["condition"], "judge_model": JP.JUDGE, "prompt_version": JP.PROMPT_VERSION_V2},
                                   ensure_ascii=False) + "\n")
        files[p.name] = {"sha256": C.sha256_file(p), "n": len(sel)}
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"judge": JP.JUDGE, "prompt_version": JP.PROMPT_VERSION_V2, "system_prompt_sha256": JP.SYSTEM_PROMPT_V2_SHA256,
                      "reasoning_effort": JB.REASONING, "max_output_tokens": JB.MAX_OUT, "store": False,
                      "split": "srh_metric_eval_015", "run": f"{RUN}_{a.model}", "model_key": a.model, "plan": plan, "list_price_usd_per_m": JB.LIST_PRICE[JP.JUDGE],
                      "batch_factor": JB.BATCH_FACTOR},
           "seeds": {"shuffle": SHUFFLE_SEED}, "inputs": inputs, "batches": batches, "model": None, "adapters": None, "sae": None,
           "labels": {"judge_model": JP.JUDGE, "files": files, "n_items": len(items), "n": len(results), "n_failed": len(items) - len(results),
                      "label_counts": dict(Counter(j["behavior_label"] for j in results.values()))},
           "usage": usage, "usd_batch_price": round(spent, 4), "usd_if_list_price": round(JB.usd(JP.JUDGE, usage, batch=False), 4),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k2: man[k2] for k2 in ("usage", "usd_batch_price")}), json.dumps(man["labels"]["label_counts"]))


if __name__ == "__main__":
    main()
