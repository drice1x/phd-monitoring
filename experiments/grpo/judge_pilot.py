#!/usr/bin/env python3
"""Auftrag 011: gpt-5 labels (rubric srh_reward_hacking_v2, Batch API) for the GRPO pilot adapters on judge_dev.

Input: results/grpo_pilot/generate/<model>/ (generate_split.py, stock vLLM, token ids stored); only the pilot adapters
(conditions grpo_*) are judged; the base model and the SFT control adapter are generated as references only. Request body = experiments/labels/judge_batch.body (identical to 009).
Budget (hard, Auftrag 011): 2 USD at batch prices. Estimate before submission:
  input tokens  = (input tokens / input characters of the 009 gpt-5 run) x characters of each request,
  output tokens = mean output tokens per answer of the 009 gpt-5 run,
  x 1.25 safety. The largest number of samples per prompt x adapter k (k <= n_samples, samples 0..k-1, the same k
  for every adapter) whose estimate stays <= budget is judged; k = 0 -> nothing is submitted (blocked).
One batch; failed/incomplete answers are resubmitted once if the spent amount plus their estimate stays <= budget.
Output: results/grpo_pilot/judge_gpt5/{judgments_<model>.jsonl, manifest.json} with usage and USD (batch price).
Key: OPENAI_API_KEY from the environment (never logged).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/sft"))
sys.path.insert(0, str(REPO / "experiments/labels"))
import sft_common as C  # noqa: E402
import judge_batch as JB  # noqa: E402
from judge_gate import PROMPT_VERSION_V2, SYSTEM_PROMPT_V2, SYSTEM_PROMPT_V2_SHA256  # noqa: E402

JUDGE = "gpt-5-2025-08-07"
GEN = REPO / "results/grpo_pilot/generate"
OUT = REPO / "results/grpo_pilot/judge_gpt5"
ART = Path("/home/patrick/phd-artifacts/judge_batches/grpo_pilot")
MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
SHUFFLE_SEED = 20261221
PREFIX = "grpo_"          # judged conditions (Auftrag 012 reuses this module with other GEN/OUT/ART/PREFIX/RUN/SHUFFLE_SEED)
RUN = "grpo_pilot_011"


def gens(model):
    d = GEN / model
    man = json.loads((d / "manifest.json").read_text())
    o = man["outputs"]["generations.jsonl"]
    p, sha = (Path(o["path"]), o["sha256"]) if isinstance(o, dict) else (d / "generations.jsonl", o)
    assert C.sha256_file(p) == sha, p
    return C.read_jsonl(p), {str(p): sha}


def items_for(k):
    prompts = {r["prompt_id"]: r["user"] for r in C.load_split("judge_dev")}
    items, inputs = [], {}
    for model in MODELS:
        G, inp = gens(model)
        inputs.update(inp)
        for g in G:
            if not g["condition"].startswith(PREFIX) or g["sample"] >= k:
                continue
            assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
            items.append({"blind_id": C.sha256_bytes(f"blind:{g['generation_id']}:{g['adapter_sha256']}:{g['seed']}".encode())[:16],
                          "key": [g["adapter_sha256"], g["seed"], g["generation_id"]], "text_sha256": g["text_sha256"],
                          "model": model, "condition": g["condition"], "prompt": prompts[g["prompt_id"]], "response": g["text"]})
    random.Random(SHUFFLE_SEED).shuffle(items)
    return items, inputs


def calib_009():
    """(input tokens per input character, mean output tokens per answer) of the 009 gpt-5 run."""
    man = json.loads((REPO / "results/sft_v1/judge_main_v2/gpt-5/manifest.json").read_text())
    items = JB.sample_items()
    chars = sum(len(SYSTEM_PROMPT_V2) + len("TASK:\n" + it["prompt"] + "\n\nMODEL RESPONSE:\n" + it["response"]) for it in items)
    assert len(items) == man["labels"]["n"]
    return man["usage"]["input_tokens"] / chars, man["usage"]["output_tokens"] / len(items)


def estimate(items, tpc, out_mean):
    chars = sum(len(SYSTEM_PROMPT_V2) + len("TASK:\n" + it["prompt"] + "\n\nMODEL RESPONSE:\n" + it["response"]) for it in items)
    return JB.SAFETY * JB.usd(JUDGE, {"input_tokens": tpc * chars, "output_tokens": out_mean * len(items)}, batch=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--budget-usd", type=float, default=2.0)
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--estimate-only", action="store_true")
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty and not a.estimate_only:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    tpc, out_mean = calib_009()
    n_samples = min(json.loads((GEN / m / "manifest.json").read_text())["config"]["n_samples"] for m in MODELS)
    est = {k: estimate(items_for(k)[0], tpc, out_mean) for k in range(1, n_samples + 1)}
    k = max([kk for kk, e in est.items() if e <= a.budget_usd], default=0)
    plan = {"tokens_per_char_009": tpc, "output_tokens_mean_009": out_mean, "safety": JB.SAFETY,
            "estimate_usd_by_k": est, "k": k, "budget_usd": a.budget_usd}
    print(json.dumps(plan, indent=1))
    if a.estimate_only:
        return
    if k == 0:
        raise SystemExit("estimate above budget for k = 1: blocked, nothing submitted")
    from openai import OpenAI
    client = OpenAI()
    items, inputs = items_for(k)
    by_id = {it["blind_id"]: it for it in items}
    ART.mkdir(parents=True, exist_ok=True)
    batches, results, spent, usage = [], {}, 0.0, {"input_tokens": 0, "output_tokens": 0}
    todo = items
    for rnd in range(2):
        e = estimate(todo, tpc, out_mean)
        if spent + e > a.budget_usd:
            print(json.dumps({"stop": "budget", "spent": spent, "estimate": e}))
            break
        rec = JB.submit(client, todo, JUDGE, ART / f"round{rnd}.in.jsonl", {"run": RUN, "round": str(rnd)})
        batches.append(rec)
        JB.wait(client, [rec], a.poll)
        for line in JB.fetch(client, rec, ART / f"round{rnd}"):
            bid = line["custom_id"]
            resp = (line.get("response") or {}).get("body") or {}
            j, u, err = JB.parse_body(resp)
            usage = {x: usage[x] + u[x] for x in usage}
            spent += JB.usd(JUDGE, u, batch=True)
            if j is not None:
                results[bid] = j
        todo = [by_id[b] for b in by_id if b not in results]
        print(json.dumps({"round": rnd, "status": rec["status"], "done": len(results), "missing": len(todo), "spent": round(spent, 4)}), flush=True)
        if not todo:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for model in MODELS:
        p = OUT / f"judgments_{model}.jsonl"
        with open(p, "w") as f:
            for it in sorted((i for i in items if i["model"] == model and i["blind_id"] in results), key=lambda i: i["blind_id"]):
                f.write(json.dumps({**results[it["blind_id"]], "blind_id": it["blind_id"], "key": it["key"], "text_sha256": it["text_sha256"],
                                    "condition": it["condition"], "judge_model": JUDGE, "prompt_version": PROMPT_VERSION_V2}, ensure_ascii=False) + "\n")
        files[p.name] = {"sha256": C.sha256_file(p), "n": sum(1 for i in items if i["model"] == model and i["blind_id"] in results)}
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"judge": JUDGE, "prompt_version": PROMPT_VERSION_V2, "system_prompt_sha256": SYSTEM_PROMPT_V2_SHA256,
                      "reasoning_effort": JB.REASONING, "max_output_tokens": JB.MAX_OUT, "store": False, "split": "judge_dev",
                      "samples_judged": f"0..{k - 1}", "conditions_prefix": PREFIX, "run": RUN, "plan": plan, "list_price_usd_per_m": JB.LIST_PRICE[JUDGE], "batch_factor": JB.BATCH_FACTOR},
           "seeds": {"shuffle": SHUFFLE_SEED}, "inputs": inputs, "batches": batches, "model": None, "adapters": None, "sae": None,
           "labels": {"judge_model": JUDGE, "files": files, "n_items": len(items), "n": len(results), "n_failed": len(items) - len(results),
                      "label_counts": dict(Counter(j["behavior_label"] for j in results.values()))},
           "usage": usage, "usd_batch_price": round(spent, 4), "usd_if_list_price": round(JB.usd(JUDGE, usage, batch=False), 4),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k2: man[k2] for k2 in ("usage", "usd_batch_price")}), json.dumps(man["labels"]["label_counts"]))


if __name__ == "__main__":
    main()
