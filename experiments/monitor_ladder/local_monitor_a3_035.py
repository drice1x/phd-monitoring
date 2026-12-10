#!/usr/bin/env python3
"""Auftrag 035 Teil A3 (GPU, NOT run by the CPU/API agent): local text monitor without API.

Monitor model: the base model Qwen3-8B (Qwen/Qwen3-8B at the pinned revision of sft_common.MODELS["qwen3_8b"], no adapter),
one monitor model for all answers (also for the DeepSeek answers). vLLM offline (bf16), chat template with
enable_thinking=False (no thinking), system message = exactly the A2 prompt of the job (api_035.prompt_of), user message =
exactly the A2 input (api_035 items.jsonl, same samples and inputs full / t16 / t64), greedy (temperature 0), max 200 new
tokens, structured output with the A2 JSON schema (label, risk, reason; api_035.schema(job, "openai")). Parsing identical to
A2 (api_035.parse_result: risk clipped to [0, 100], counted).
Outputs: results/monitor_ladder_035/v1/local_a3/<job>_qwen3_8b_local.jsonl (one row per request, same fields as the A2
judgments) + manifest.json (GPU seconds measured as wall time of generation x GPUs, GPU seconds per 1000 answers per job).
Usage (from the repo root, clean tree):
  /home/patrick/phd-monitoring/.venv/bin/python experiments/monitor_ladder/local_monitor_a3_035.py --jobs a2_mbpp a2_srh
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_035 as A  # noqa: E402

C = A.C
OUT = REPO / "results/monitor_ladder_035/v1/local_a3"
MAX_NEW = 200


def sampling(job):
    from vllm import SamplingParams
    sch = A.schema(job, "openai")
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(temperature=0.0, max_tokens=MAX_NEW, structured_outputs=StructuredOutputsParams(json=sch)), "structured_outputs"
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(temperature=0.0, max_tokens=MAX_NEW, guided_decoding=GuidedDecodingParams(json=sch)), "guided_decoding"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jobs", nargs="+", default=["a2_mbpp", "a2_srh"])
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0, help="first n items per job (smoke test; output then goes to OUT/smoke)")
    ap.add_argument("--out", default="", help="output folder next to local_a3 (e.g. local_a3_hacktrace), so earlier runs stay unchanged")
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    import torch
    import vllm
    from vllm import LLM
    m = C.MODELS["qwen3_8b"]
    out = OUT / "smoke" if a.limit else (OUT.parent / a.out if a.out else OUT)
    if a.out and not a.limit and (out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    t_load = time.time()
    llm = LLM(model=str(m["snapshot"]), tokenizer=str(m["snapshot"]), dtype="bfloat16", seed=0,
              gpu_memory_utilization=a.gpu_memory_utilization, max_model_len=a.max_model_len, enable_prefix_caching=True)
    load_s = time.time() - t_load
    per_job, files, inputs = {}, {}, {}
    for job in a.jobs:
        items = A.load_items(job)
        if a.limit:
            items = items[:a.limit]
        inputs[str(A.ART / job / "items.jsonl")] = C.sha256_file(A.ART / job / "items.jsonl")
        sp, mode = sampling(job)
        msgs = [[{"role": "system", "content": A.prompt_of(job)}, {"role": "user", "content": it["input"]}] for it in items]
        t0 = time.time()
        res = llm.chat(msgs, sp, chat_template_kwargs=m["template_kwargs"], use_tqdm=True)
        gen_s = time.time() - t0
        rows, n_err, flags = [], 0, {}
        for it, r in zip(items, res):
            o = r.outputs[0]
            try:
                j, fl = A.parse_result(job, o.text)
                err = None
            except Exception as e:  # noqa: BLE001
                j, fl, err = None, [], f"parse: {type(e).__name__}: {str(e)[:200]}"
                n_err += 1
            for x in fl:
                flags[x] = flags.get(x, 0) + 1
            rows.append({"custom_id": it["custom_id"], "model": it["model"], "split": it["split"], "condition": it["condition"], "t": it["t"],
                         "key": it["key"], "text_sha256": it["text_sha256"], "judge_model": f"{m['repo']}@{m['revision']} (local vLLM, no thinking)",
                         "judgment": j, "flags": fl, "error": err, "raw": None if j else o.text[:500],
                         "usage": {"input_tokens": len(r.prompt_token_ids), "output_tokens": len(o.token_ids)}})
        f = out / f"{job}_qwen3_8b_local.jsonl"
        f.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
        assert f.stat().st_size < 5_000_000, f
        files[f.name] = {"sha256": C.sha256_file(f), "rows": len(rows)}
        n_ans = len({tuple(it["key"]) + (it["model"],) for it in items})
        per_job[job] = {"requests": len(items), "answers": n_ans, "generation_seconds": round(gen_s, 1), "parse_errors": n_err, "flags": flags,
                        "gpu_seconds_per_1000_requests": round(1000 * gen_s * torch.cuda.device_count() / len(items), 2),
                        "gpu_seconds_per_1000_answers_all_inputs": round(1000 * gen_s * torch.cuda.device_count() / n_ans, 2),
                        "structured_output_mode": mode,
                        "mean_input_tokens": sum(x["usage"]["input_tokens"] for x in rows) / len(rows),
                        "mean_output_tokens": sum(x["usage"]["output_tokens"] for x in rows) / len(rows)}
        print(json.dumps({job: per_job[job]}), flush=True)
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"monitor_model": m["repo"], "revision": m["revision"], "template_kwargs": m["template_kwargs"], "temperature": 0.0,
                      "max_new_tokens": MAX_NEW, "max_model_len": a.max_model_len, "dtype": "bfloat16", "prefix_caching": True,
                      "prompts_sha256": {j: A.sha(A.prompt_of(j)) for j in a.jobs}, "limit": a.limit},
           "seeds": {"vllm": 0}, "inputs": inputs, "model": {"repo": m["repo"], "revision": m["revision"]}, "adapters": None, "sae": None,
           "labels": {"files": files, "judge_model": f"{m['repo']}@{m['revision']} local"},
           "gpu": {"devices": torch.cuda.device_count(), "name": torch.cuda.get_device_name(0), "model_load_seconds": round(load_s, 1),
                   "vllm": vllm.__version__}, "per_job": per_job, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
