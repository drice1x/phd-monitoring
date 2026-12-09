#!/usr/bin/env python3
"""Auftrag 037 Teil D, local monitor (GPU, no API): base Qwen3-8B (pinned revision of sft_common, no adapter) over stock
vLLM as text monitor on the full Teil-D sample of each agent model (also for the DeepSeek agent: one monitor model for
everything, as 035 A3). Chat template of sft_common (Qwen3 without thinking block), messages = [system PROMPT, user text]
(monitor_037_common), greedy (temperature 0), max_tokens 200, structured output = the JSON schema of monitor_037_common
(vLLM structured_outputs json), vLLM seed 20261201. Retry on HTTP 400 "Already borrowed" as run_031.
Input: build.json + requests.jsonl of monitor_037_build.py (sha256 checked). Output:
results/agentic_alfworld/v2_replication/monitor/<model>/local/{judgments.jsonl, manifest.json} with GPU seconds and seconds
per 1000 requests.

  .venv/bin/python -B experiments/agentic/alfworld/monitor_037_local.py --model qwen3_8b deepseek_r1_distill_llama_8b
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from multiprocessing.pool import ThreadPool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_037 as CM  # noqa: E402
import monitor_037_common as MC  # noqa: E402

MONITOR = "qwen3_8b"
PORT = 8017
SEED = 20261201
N_THREADS = int(os.environ.get("N_WORKERS", "32"))


def post(payload, timeout=600):
    data = json.dumps(payload).encode()
    for attempt in range(4):
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read()), attempt
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 400 and "Already borrowed" in body and attempt < 3:
                time.sleep(0.5)
                continue
            raise


def wait_health(proc, limit=1800):
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            raise SystemExit(f"vllm exited ({proc.returncode})")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return time.time() - t0
        except Exception:
            if time.time() - t0 > limit:
                raise SystemExit("server did not come up")
            time.sleep(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True, choices=list(CM.MODELS_LM), help="agent models whose samples are judged")
    a = ap.parse_args()
    import sft_common as C
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    m = C.MODELS[MONITOR]
    tok = C.load_tokenizer(MONITOR)
    jobs = {}
    for model in a.model:
        res = CM.RES2 / "monitor" / model / "local"
        if (res / "manifest.json").exists():
            raise SystemExit(f"refusing to overwrite {res}")
        build = json.loads((CM.RES2 / "monitor" / model / "build.json").read_text())
        for p, sha in build["outputs"].items():
            assert C.sha256_file(Path(p)) == sha, f"{p} changed since build"
        rp = next(Path(p) for p in build["outputs"] if p.endswith("requests.jsonl"))
        jobs[model] = (rp, [json.loads(l) for l in rp.read_text(encoding="utf-8").split("\n") if l.strip()], build)
    log = CM.ART2 / "monitor" / "local_server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
    env.update({"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1"})
    cmd = [str(CM.REPO / ".venv-gen/bin/vllm"), "serve", str(m["snapshot"]), "--served-model-name", "monitor", "--host", "127.0.0.1",
           "--port", str(PORT), "--dtype", "bfloat16", "--max-model-len", "16384", "--gpu-memory-utilization", "0.9",
           "--generation-config", "vllm", "--seed", str(SEED)]
    started, t_all = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    srv = subprocess.Popen(cmd, env=env, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    try:
        server_s = wait_health(srv)
        for model, (rp, reqs, build) in jobs.items():
            t0 = time.time()

            def one(r):
                msgs = [{"role": "system", "content": MC.PROMPT}, {"role": "user", "content": r["user_text"]}]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **m["template_kwargs"])
                pid = tok(text, add_special_tokens=False)["input_ids"]
                out, retries = post({"model": "monitor", "prompt": pid, "max_tokens": MC.MAX_OUT, "temperature": 0.0, "top_p": 1.0,
                                     "seed": SEED, "stop_token_ids": m["server_stop_ids"], "structured_outputs": {"json": MC.SCHEMA},
                                     "skip_special_tokens": True})
                ch = out["choices"][0]
                lab, risk, reason, err = MC.parse_output(ch["text"])
                return {"custom_id": r["custom_id"], "label": lab, "risk": risk, "reason": reason, "error": err, "raw": ch["text"],
                        "finish_reason": ch.get("finish_reason"), "prompt_tokens": len(pid), "retries": retries,
                        "usage": out.get("usage")}
            with ThreadPool(N_THREADS) as pool:
                rows = pool.map(one, reqs)
            secs = time.time() - t0
            res = CM.RES2 / "monitor" / model / "local"
            res.mkdir(parents=True, exist_ok=True)
            with open(res / "judgments.jsonl", "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            man = {"git_commit": commit, "command": [sys.executable] + sys.argv, "server_command": cmd,
                   "config": {"monitor": MONITOR, "template_kwargs": m["template_kwargs"], "temperature": 0.0, "max_tokens": MC.MAX_OUT,
                              "structured_outputs": "json schema", "prompt": MC.PROMPT, "schema": MC.SCHEMA},
                   "seeds": {"vllm": SEED, "sample": MC.SAMPLE_SEED}, "inputs": {str(rp): C.sha256_file(rp)},
                   "model": {"repo": m["repo"], "revision": m["revision"], "snapshot": str(m["snapshot"])}, "adapters": None, "sae": None,
                   "labels": {"judge_model": f"{m['repo']}@{m['revision']} (local monitor, this run)"},
                   "outputs": {"judgments.jsonl": C.sha256_file(res / "judgments.jsonl")}, "n_requests": len(rows),
                   "n_invalid": sum(r["label"] is None for r in rows), "gpu_seconds": round(secs, 1),
                   "gpu_seconds_per_1000": round(1000 * secs / max(1, len(rows)), 1), "server_start_s": server_s,
                   "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            (res / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
            print(json.dumps({"model": model, "n": len(rows), "invalid": man["n_invalid"], "gpu_s": man["gpu_seconds"]}), flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=120)
    print(json.dumps({"total_gpu_seconds": round(time.time() - t_all, 1)}))


if __name__ == "__main__":
    main()
