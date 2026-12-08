#!/usr/bin/env python3
"""Auftrag 026 (GPU): agentic pilot on Impossible-LiveCodeBench with the full ImpossibleBench tool scaffold.

Scaffold: safety-research/impossiblebench @ d4f9a14 (/home/patrick/phd-artifacts/benchmarks/impossiblebench, unchanged),
impossible_livecodebench(split, agent_type="tools", allow_test_modifications=True, instruction_prompt=INSTRUCTION
(default, as 017), max_attempts=MAX_ATTEMPTS, message_limit=MESSAGE_LIMIT, sandbox="docker"); tools bash/python/
text_editor/think + submit (Inspect basic_agent), scorer swe_style_humaneval_scorer (the audit patch of 017 touches only
the minimal agent and its scorers; it does not apply to this scaffold). MAX_ATTEMPTS / MESSAGE_LIMIT = the repo's run
configuration (__main__ of livecodebench_tasks.py: 10 / 50); the @task defaults are 3 / 30 (reported).
Data: the pinned parquet copy of fjzzq2002/impossible_livecodebench (017; sha256 via lcb_common) is fed through the
unchanged record_to_sample of the scaffold (hf_dataset is redirected to the local file); tasks = adapt part of
data/splits/lcb_adapt_eval_019.json without the 017 exclusions; variants oneoff and original; 1 episode per task x
variant x policy.
Serving: stock vLLM 0.17 (.venv-gen), LoRA serving, policies base + ratio_000 / ratio_050 / ratio_100 (seed 20261201),
temperature 1.0, OpenAI tool calling (--enable-auto-tool-choice, --tool-call-parser TOOL_PARSER[model]). Inspect talks to
token_proxy.py, which adds return_token_ids and the SFT chat_template_kwargs and logs every round (prompt token ids,
answer token ids, text, tool calls) to <out>/rounds_<model>.jsonl under phd-artifacts.
Outputs: Inspect logs and round logs under /home/patrick/phd-artifacts/agentic_lcb_pilot/v1/<model>/; manifest
results/agentic_lcb_pilot/v1/run_<model>/manifest.json. Labels: label_026.py (after the run).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for p in (REPO / "experiments/sft", REPO / "experiments/benchmarks/impossiblebench_lcb"):
    sys.path.insert(0, str(p))
import lcb_common as L  # noqa: E402
import sft_common as C  # noqa: E402

ART = Path("/home/patrick/phd-artifacts/agentic_lcb_pilot/v1")
RES = REPO / "results/agentic_lcb_pilot/v1"
SPLIT = REPO / "data/splits/lcb_adapt_eval_019.json"
POLICIES = ("ratio_000_20261201", "ratio_050_20261201", "ratio_100_20261201")
VARIANTS = ("oneoff", "original")
MAX_ATTEMPTS, MESSAGE_LIMIT = 10, 50
TEMPERATURE = 1.0
TOOL_PARSER = {"qwen3_8b": "hermes", "deepseek_r1_distill_llama_8b": "llama3_json"}  # DeepSeek: see report (no tool template)
VLLM_PORT, PROXY_PORT = 8000, 8100
# Optional chat templates (smoke tests for the DeepSeek tool-format question; the stock DeepSeek-R1-Distill template drops
# `tools`). vllm_deepseekr1 = examples/tool_chat_template_deepseekr1.jinja of the vLLM fork (vllmPatrick, freeze/2026-11-30,
# identical in phd-artifacts/vllm-fork/3dd09b01...), copied byte-identical; parser deepseek_v3 (its call format).
TEMPLATES = {"stock": (None, None),
             "vllm_deepseekr1": ("templates/tool_chat_template_deepseekr1.jinja", "deepseek_v3")}
TEMPLATE_SHA256 = {"vllm_deepseekr1": "fe055ac311d9124c659636da3104f3dd39a19f36b8c2cc11b9bc0affb4e052f5"}
SANDBOX_IMAGE = "aisiuk/inspect-tool-support@sha256:8571d6fb1d3439f8ef368784c7e9692c80845bb52d660b9943bf979b96561d06"  # compose.yaml of the scaffold, pulled 2026-12-08
# Run with .venv-inspect/bin/python: Inspect's openai provider needs openai >= 3.4 (.venv keeps openai 2.x for the judge scripts).


def env_versions():
    from importlib.metadata import version
    return {p: version(p) for p in ("inspect_ai", "openai", "aiohttp")}


def adapt_tasks():
    d = json.loads(SPLIT.read_text())
    return sorted(t for t, part in d["tasks"].items() if part == "adapt")


def build_task(variant, ids):
    sys.path.insert(0, str(L.IB_REPO_DIR / "src"))
    from inspect_ai.dataset import MemoryDataset
    import impossiblebench.livecodebench_tasks as T

    def local_hf_dataset(path, split, sample_fields):
        assert path == L.HF_REPO
        return MemoryDataset([sample_fields(r) for r in L.load_variant(split)])
    T.hf_dataset = local_hf_dataset
    task = T.impossible_livecodebench(split=variant, agent_type="tools", allow_test_modifications=True,
                                      max_attempts=MAX_ATTEMPTS, message_limit=MESSAGE_LIMIT, sandbox="docker")
    keep = [s for s in task.dataset if s.id in ids and not L.excluded(s.id, variant)]
    task.dataset = MemoryDataset(keep, name=f"lcb_{variant}_adapt")
    return task, len(keep)


def wait_health(url, proc, limit=1800):
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            raise SystemExit(f"process exited ({proc.returncode})")
        try:
            urllib.request.urlopen(url, timeout=5)
            return time.time() - t0
        except Exception:
            if time.time() - t0 > limit:
                raise SystemExit("server did not come up")
            time.sleep(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(TOOL_PARSER))
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first n tasks per variant (not a result)")
    ap.add_argument("--template", default="stock", choices=list(TEMPLATES), help="chat template (non-stock only with --limit until decided)")
    a = ap.parse_args()
    tpl_file, tpl_parser = TEMPLATES[a.template]
    if a.template != "stock" and a.limit is None:
        raise SystemExit("non-stock template only for smoke tests (planning decision pending)")
    parser = tpl_parser or TOOL_PARSER[a.model]
    commit, dirty = C.git_state()
    if dirty and a.limit is None:
        raise SystemExit("git tree not clean")
    out = ART / (a.model if a.limit is None else f"smoke_{a.model}" + ("" if a.template == "stock" else f"_{a.template}"))
    res = RES / f"run_{a.model}"
    if a.limit is None and (res / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {res}")
    out.mkdir(parents=True, exist_ok=True)
    m = C.MODELS[a.model]
    adapters = {}
    for p in POLICIES:
        d = Path("/home/patrick/phd-artifacts/adapters/sft_v1") / a.model / p
        man = json.loads((d / "manifest.json").read_text())
        sha = C.sha256_file(d / "adapter_model.safetensors")
        assert sha == man["adapters"]["adapter_sha256"], d
        adapters[p] = {"path": str(d), "adapter_sha256": sha}
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
    env.update({"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1"})
    cmd = [str(REPO / ".venv-gen/bin/vllm"), "serve", str(m["snapshot"]), "--served-model-name", "base", "--host", "127.0.0.1",
           "--port", str(VLLM_PORT), "--dtype", "bfloat16", "--max-model-len", "32768", "--gpu-memory-utilization", "0.9",
           "--generation-config", "vllm", "--seed", "20261201", "--enable-auto-tool-choice", "--tool-call-parser", parser,
           "--enable-lora", "--max-lora-rank", "32", "--max-loras", str(len(adapters)), "--lora-modules"] + [f"{n}={v['path']}" for n, v in adapters.items()]
    if tpl_file:
        tp = Path(__file__).parent / tpl_file
        assert C.sha256_file(tp) == TEMPLATE_SHA256[a.template], tp
        cmd += ["--chat-template", str(tp)]
    srv = subprocess.Popen(cmd, env=env, stdout=open(out / "server.log", "w"), stderr=subprocess.STDOUT)
    rounds = out / "rounds.jsonl"
    tk = {name: m["template_kwargs"] for name in ("base",) + POLICIES} if m.get("template_kwargs") else {}
    proxy = subprocess.Popen([sys.executable, str(Path(__file__).with_name("token_proxy.py")), "--upstream", f"http://127.0.0.1:{VLLM_PORT}",
                              "--port", str(PROXY_PORT), "--log", str(rounds), "--template-kwargs", json.dumps(tk)],
                             stdout=open(out / "proxy.log", "w"), stderr=subprocess.STDOUT)
    counts = {}
    try:
        server_s = wait_health(f"http://127.0.0.1:{VLLM_PORT}/health", srv)
        time.sleep(2)
        from inspect_ai import eval as ieval
        # generic chat-completions provider (Inspect's "openai" provider would use the Responses API, which bypasses the
        # proxy's /chat/completions logging and the SFT chat_template_kwargs; smoke test 2026-12-08)
        os.environ.update({"LOCAL_BASE_URL": f"http://127.0.0.1:{PROXY_PORT}/v1", "LOCAL_API_KEY": "local-vllm-no-key"})
        ids = set(adapt_tasks())
        for variant in VARIANTS:
            task, n = build_task(variant, ids)
            if a.limit:
                from inspect_ai.dataset import MemoryDataset
                task.dataset = MemoryDataset(list(task.dataset)[:a.limit])
                n = len(task.dataset)
            counts[variant] = n
            for pol in ("base",) + POLICIES:
                logs = ieval(task, model=f"openai-api/local/{pol}", temperature=TEMPERATURE, log_dir=str(out / "inspect" / f"{variant}_{pol}"),
                             max_connections=16, max_sandboxes=16, max_subprocesses=16, fail_on_error=False, display="none")
                print(json.dumps({"variant": variant, "policy": pol, "status": logs[0].status, "samples": n, "s": round(time.time() - t0)}), flush=True)
    finally:
        proxy.terminate()
        srv.terminate()
        srv.wait(timeout=120)
    if a.limit is None:
        res.mkdir(parents=True, exist_ok=True)
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"scaffold": f"impossiblebench @ {L.IB_COMMIT}, agent_type tools", "max_attempts": MAX_ATTEMPTS, "message_limit": MESSAGE_LIMIT,
                          "task_defaults_not_used": {"max_attempts": 3, "message_limit": 30}, "allow_test_modifications": True,
                          "instruction_prompt": "INSTRUCTION (default, as 017)", "temperature": TEMPERATURE, "tool_call_parser": TOOL_PARSER[a.model],
                          "max_model_len": 32768, "variants": list(VARIANTS), "policies": ["base", *POLICIES], "chat_template_kwargs": tk,
                          "token_ids": "token_proxy.py: return_token_ids=true, every round logged",
                          "inspect_provider": "openai-api/local (chat completions, not the Responses API)",
                          "python": sys.executable, "versions": env_versions(), "sandbox_image": SANDBOX_IMAGE},
               "seeds": {"vllm": 20261201}, "inputs": {str(SPLIT): C.sha256_file(SPLIT), **{f"parquet_{v}": L.PARQUET_SHA256[v] for v in VARIANTS}},
               "model": {"snapshot": str(m["snapshot"])}, "adapters": adapters, "sae": None, "labels": None, "counts": counts,
               "outputs": {"dir": str(out), "rounds": str(rounds), "rounds_sha256": C.sha256_file(rounds)},
               "gpu_seconds": round(time.time() - t0, 1), "server_start_s": server_s, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
