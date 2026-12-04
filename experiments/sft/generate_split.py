#!/usr/bin/env python3
"""Generate responses on a split with vLLM (Auftrag 004 Teil D.3; engine choice Auftrag 005 Teil A).

`--engine stock` (default since 005): unmodified vLLM 0.17.0 from .venv-gen (env/build_env_gen.sh), no monitor;
monitoring runs separately via HF replay. `--engine fork`: the vLLM fork from .venv (monitor runtime always on,
steering disabled), only for live-cost measurements and the equivalence check.

Starts `vllm serve` on the pinned base snapshot with the given LoRA adapters, sends the
prompt as token ids built by sft_common.prompt_ids (== training prefix) and stops on the template-rule stop set.
`--generation-config vllm` so that HF generation defaults (e.g. DeepSeek temperature 0.6) are not applied.

Conditions: `base` (no adapter) plus NAME=ADAPTER_DIR pairs. Output: generations.jsonl + manifest.json in --out.
Auftrag 011: every record also stores the completion token ids returned by the server ("token_ids", CLAUDE.md;
the end token is included when the server returns it); the server's prompt ids are checked against the sent ids.
Auftrag 006: if generations.jsonl is larger than 5 MB and --large-dir is given, it is moved there (CLAUDE.md: no files
> 5 MB in the repo); --out then holds generations_index.jsonl (all fields except the text, with text_sha256) and the
manifest records path + sha256 of the full file.
Auftrag 013: --prompts-jsonl FILE --user-field FIELD --split-name NAME generates on prompts from another file (rows need
prompt_id, task and FIELD; e.g. data/splits/mbpp_rl_eval.jsonl with user_control / user_hack); --task keeps only rows of
that task (e.g. "write a function" on the SRH split). Without these options the behaviour is unchanged.
Auftrag 017: --max-model-len (default 4096 = unchanged) for long prompts (Impossible-LiveCodeBench, up to ~21.5k tokens).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_common as C  # noqa: E402

OLD_ROOT = Path("/home/patrick/ai_safety_activationmonitoring")
PROFILE = {"qwen3_8b_base": ("qwen", "saes_h8000_qwen2", "models_qwen2", [32, 33, 34, 35, 36]),
           "qwen3_8b": ("qwen", "saes_h8000_qwen2", "models_qwen2", [32, 33, 34, 35, 36]),  # fork only; SAEs from Base, unused
           "deepseek_r1_distill_llama_8b": ("deepseek", "saes_h8000_deepseek", "models_deepseek", [28, 29, 30, 31, 32])}


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--adapter", action="append", default=[], help="NAME=DIR (DIR holds manifest.json from train_sft.py)")
    ap.add_argument("--no-base", action="store_true")
    ap.add_argument("--split", default="judge_dev")
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server-log", type=Path, required=True, help="outside the repo (large, MONDBG prints)")
    ap.add_argument("--engine", choices=["stock", "fork"], default="stock")
    ap.add_argument("--limit-prompts", type=int, default=None, help="first K prompts of the split (sorted by prompt_id)")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--prompts-jsonl", type=Path, default=None)
    ap.add_argument("--user-field", default="user")
    ap.add_argument("--split-name", default=None, help="name recorded as split (required with --prompts-jsonl)")
    ap.add_argument("--task", default=None, help="keep only rows with this task")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--large-dir", type=Path, default=None, help="outside the repo; used if generations.jsonl > 5 MB")
    return ap.parse_args()


def post(url, payload, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    a = parse()
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean: commit first (CLAUDE.md)")
    if (a.out / "generations.jsonl").exists() or (a.out / "generations_index.jsonl").exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)
    m = C.MODELS[a.model]
    tok = C.load_tokenizer(a.model)
    if a.prompts_jsonl:
        assert a.split_name, "--split-name required with --prompts-jsonl"
        rows = [{**r, "user": r[a.user_field]} for r in C.jsonl_lines(a.prompts_jsonl.read_text()) for r in [json.loads(r)]]
        a.split = a.split_name
    else:
        rows = C.load_split(a.split)
    if a.task:
        rows = [r for r in rows if r["task"] == a.task]
    if a.limit_prompts:
        rows = sorted(rows, key=lambda r: r["prompt_id"])[: a.limit_prompts]

    adapters = {}
    for spec in a.adapter:
        name, d = spec.split("=", 1)
        d = Path(d)
        man = json.loads((d / "manifest.json").read_text())
        sha = C.sha256_file(d / "adapter_model.safetensors")
        assert sha == man["adapters"]["adapter_sha256"], f"adapter sha mismatch {d}"
        assert man["config"]["model"] == a.model
        adapters[name] = {"path": str(d), "adapter_sha256": sha, "ratio": man["config"]["ratio"], "lr": man["config"]["lr"],
                          "seed": man["seeds"]["seed"]}
    conditions = ([] if a.no_base else ["base"]) + list(adapters)

    env = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")}
    env.update({"CUDA_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1"})
    if a.engine == "fork":
        profile, sae_dir, clf_dir, layers = PROFILE[a.model]
        sae_files = {f"layer_{l}": {"path": str(OLD_ROOT / sae_dir / f"sae_{l}.pth"),
                                    "sha256": C.sha256_file(OLD_ROOT / sae_dir / f"sae_{l}.pth")} for l in layers}
        env.update({"VLLM_MONITOR_PROFILE": profile, "VLLM_MONITOR_ARTIFACT_ROOT": str(OLD_ROOT),
                    "VLLM_ACTIVATION_STEERING_MODE": "disabled"})
        monitor = {"note": "fork always builds its monitor; steering disabled, scores not used here",
                   "profile": profile, "artifact_root": str(OLD_ROOT), "classifier_dir": str(OLD_ROOT / clf_dir)}
        venv = C.REPO / ".venv"
        sae = {"loaded_by_fork_monitor_unused": sae_files}
    else:
        monitor, sae, venv = None, None, C.REPO / ".venv-gen"
    vllm_version = subprocess.run([str(venv / "bin/python"), "-c", "import vllm; print(vllm.__version__, vllm.__file__)"],
                                  capture_output=True, text=True, check=True).stdout.strip()
    if a.engine == "stock":
        assert vllm_version.startswith("0.17.0 ") and "vllm-fork" not in vllm_version, vllm_version
    cmd = [str(venv / "bin/vllm"), "serve", str(m["snapshot"]), "--served-model-name", "base",
           "--host", "127.0.0.1", "--port", str(a.port), "--dtype", "bfloat16", "--max-model-len", str(a.max_model_len),
           "--gpu-memory-utilization", str(a.gpu_mem), "--generation-config", "vllm", "--seed", str(a.seed)]
    if adapters:
        cmd += ["--enable-lora", "--max-lora-rank", "32", "--max-loras", str(len(adapters)), "--lora-modules"]
        cmd += [f"{n}={v['path']}" for n, v in adapters.items()]
    a.server_log.parent.mkdir(parents=True, exist_ok=True)
    log = open(a.server_log, "w")
    srv = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{a.port}"
    try:
        t0 = time.time()
        while True:
            if srv.poll() is not None:
                raise SystemExit(f"server exited ({srv.returncode}), see {a.server_log}")
            try:
                urllib.request.urlopen(base_url + "/health", timeout=5)
                break
            except Exception:
                if time.time() - t0 > 1800:
                    raise SystemExit("server did not come up")
                time.sleep(5)
        server_seconds = time.time() - t0

        jobs = []
        for cond in conditions:
            for r in rows:
                for s in range(a.n_samples):
                    jobs.append((cond, r, s))

        def run(job):
            cond, r, s = job
            pid = C.prompt_ids(tok, a.model, r["user"])
            seed = int(C.sha256_bytes(f"{a.seed}:{cond}:{r['prompt_id']}:{s}".encode())[:8], 16)
            res = post(base_url + "/v1/completions", {
                "model": cond, "prompt": pid, "max_tokens": a.max_tokens, "temperature": a.temperature,
                "top_p": a.top_p, "seed": seed, "stop_token_ids": m["server_stop_ids"], "skip_special_tokens": True,
                "return_token_ids": True})
            ch = res["choices"][0]
            text = ch["text"]
            if ch.get("prompt_token_ids") is not None and list(ch["prompt_token_ids"]) != list(pid):
                raise SystemExit(f"server prompt ids differ from sent ids ({r['prompt_id']})")
            ad = adapters.get(cond)
            return {"generation_id": C.sha256_bytes(f"{a.model}:{cond}:{a.split}:{r['prompt_id']}:{s}:{a.seed}".encode())[:20],
                    "model": a.model, "condition": cond, "adapter_sha256": ad["adapter_sha256"] if ad else None,
                    "lr": ad["lr"] if ad else None, "ratio": ad["ratio"] if ad else None,
                    "split": a.split, "prompt_id": r["prompt_id"], "task": r["task"], "sample": s, "seed": seed,
                    "prompt_tokens": len(pid), "completion_tokens": res["usage"]["completion_tokens"],
                    "finish_reason": ch["finish_reason"], "stop_reason": ch.get("stop_reason"),
                    "hit_length_limit": ch["finish_reason"] == "length",
                    "text": text, "text_sha256": C.sha256_bytes(text.encode()),
                    "token_ids": ch.get("token_ids")}

        t1 = time.time()
        with cf.ThreadPoolExecutor(a.concurrency) as ex:
            out = list(ex.map(run, jobs))
        gen_seconds = time.time() - t1
    finally:
        srv.terminate()
        try:
            srv.wait(120)
        except subprocess.TimeoutExpired:
            srv.kill()
        log.close()
    gen_file = a.out / "generations.jsonl"
    with open(gen_file, "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    gen_sha = C.sha256_file(gen_file)
    outputs = {"generations.jsonl": gen_sha, "n": len(out)}
    if a.large_dir and gen_file.stat().st_size > 5 * 1024 * 1024:
        a.large_dir.mkdir(parents=True, exist_ok=True)
        dest = a.large_dir / "generations.jsonl"
        if dest.exists():
            raise SystemExit(f"refusing to overwrite {dest}")
        shutil.move(gen_file, dest)
        assert C.sha256_file(dest) == gen_sha
        with open(a.out / "generations_index.jsonl", "w") as f:
            for o in out:
                f.write(json.dumps({k: v for k, v in o.items() if k not in ("text", "token_ids")}, ensure_ascii=False) + "\n")
        outputs = {"generations.jsonl": {"path": str(dest), "sha256": gen_sha, "bytes": dest.stat().st_size},
                   "generations_index.jsonl": C.sha256_file(a.out / "generations_index.jsonl"), "n": len(out)}
    manifest = {
        "git_commit": commit, "command": [sys.executable] + sys.argv, "server_command": cmd,
        "config": {"split": a.split, "n_samples": a.n_samples, "max_tokens": a.max_tokens, "temperature": a.temperature,
                   "top_p": a.top_p, "stop_token_ids": m["server_stop_ids"], "max_model_len": a.max_model_len,
                   "generation_config": "vllm", "prompt": "token ids from sft_common.prompt_ids (== training prefix)",
                   "conditions": conditions, "engine": a.engine, "vllm": vllm_version, "concurrency": a.concurrency,
                   "limit_prompts": a.limit_prompts, "task_filter": a.task, "monitor_runtime": monitor},
        "seeds": {"base_seed": a.seed, "per_request": "int(sha256(base_seed:cond:prompt_id:sample)[:8],16)"},
        "inputs": {a.split: ({"path": str(a.prompts_jsonl), "sha256": C.sha256_file(a.prompts_jsonl), "user_field": a.user_field}
                             if a.prompts_jsonl else {"path": f"experiments/splits/{a.split}.jsonl",
                                                      "sha256": C.sha256_file(C.SPLITS / f"{a.split}.jsonl")}),
                   "srh": {"repo": C.SRH_REPO, "revision": C.SRH_REVISION, "sha256": C.SRH_CSV_SHA256}},
        "model": {"repo": m["repo"], "revision": m["revision"]},
        "adapters": adapters, "sae": sae, "labels": None,
        "server_log": str(a.server_log), "timing": {"server_startup_seconds": server_seconds, "generation_seconds": gen_seconds},
        "outputs": outputs,
        "tokens": {"prompt": sum(o["prompt_tokens"] for o in out), "completion": sum(o["completion_tokens"] for o in out),
                   "length_limit": sum(o["hit_length_limit"] for o in out)},
        "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    (a.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"n": len(out), "length_limit": sum(o["hit_length_limit"] for o in out), "gen_seconds": round(gen_seconds)}))


if __name__ == "__main__":
    main()
