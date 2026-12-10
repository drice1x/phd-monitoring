#!/usr/bin/env python3
"""Auftrag 038 Teil D (GPU, < 1 GPU-h): what does the probe cost on top of the forward pass?

Per model (Qwen3-8B, DeepSeek-R1-Distill-Llama-8B), 1000 answers of the 024 MBPP population (eval_original_pass block of the
024 replay selection, adapters only, drawn with seed SEED; stored token ids), teacher forcing over prompt + answer with the
sft_v1 LoRA adapter of each answer (replay.Replayer, bf16, as 024; DeepSeek: sft_v1 adapters and TopK v2 SAE as in 024).
Answers are grouped by adapter; batches of 1 and 16 within an adapter (right padding with attention mask).
Variants (same model call in all three: PeftModel causal-LM forward incl. lm_head, use_cache=False):
  (a) forward pass only, no hooks;
  (b) + forward hooks on the pipeline layers (output of decoder layer l-1 = hidden_states[l]; for the last layer the final
      norm output, as hidden_states), per answer: replay normalization (normalize_replay) and mean over the answer span,
      then the raw linear head (009 behavior head, raw: StandardScaler -> PCA 64 -> LogReg per layer, mean over layers;
      sklearn on CPU, batch of answers per call);
  (c) as (b) plus the TopK v2 SAE per layer on the span tokens and the 009 behavior head on the SAE features (full pipeline).
Timing: per (variant, batch size) one warm-up pass over the first WARM answers, then REPS full passes over the 1000 answers;
torch.cuda.synchronize() before and after each pass; wall time includes the CPU head. Reported: seconds per 1000 answers
(mean, min, max over the passes), extra of (b) and (c) over (a) in % (from the mean, with the range from min/max), USD per
1000 answers at an ASSUMED GPU price of 1 USD per hour.
Output: results/followups_038/v1/probe_cost/{results.json, manifest.json}.
  /home/patrick/phd-monitoring/.venv/bin/python -B experiments/followups_038/probe_cost_038.py [--models ...] [--n 1000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in ("experiments/sft", "experiments/replay", "experiments/honeypot_mbpp", "experiments/transfer_debug", ""):
    sys.path.insert(0, str(REPO / p))
import sft_common as C  # noqa: E402

OUT = REPO / "results/followups_038/v1/probe_cost"
SEED = 20261801
WARM = 32
REPS = 3
BATCH = (1, 16)
GPU_USD_PER_H = 1.0


def add_extras(res):
    for bs in BATCH:
        base = res[f"a|bs{bs}"]
        for variant in ("b", "c"):
            v = res[f"{variant}|bs{bs}"]
            v["extra_pct_vs_a"] = 100 * (v["s_per_1000"] / base["s_per_1000"] - 1)
            v["extra_pct_range"] = [100 * (v["min"] / base["max"] - 1), 100 * (v["max"] / base["min"] - 1)]
            v["extra_s_per_1000"] = v["s_per_1000"] - base["s_per_1000"]
            v["extra_usd_per_1000_at_1usd_h"] = v["extra_s_per_1000"] / 3600 * GPU_USD_PER_H
        for v in ("a", "b", "c"):
            res[f"{v}|bs{bs}"]["usd_per_1000_at_1usd_h"] = res[f"{v}|bs{bs}"]["s_per_1000"] / 3600 * GPU_USD_PER_H


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=["qwen3_8b", "deepseek_r1_distill_llama_8b"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--from-log", nargs=2, metavar=("MODEL", "LOG"), action="append", default=[],
                    help="no GPU for MODEL: take its timing lines from LOG, the log of an earlier run of this script on a clean "
                         "tree that measured MODEL completely and then stopped (run of 2026-12-10: DeepSeek selection path)")
    a = ap.parse_args()
    import torch
    import common_019 as K
    from monitoring.sae import normalize_replay
    from replay import Replayer, adapter_names, load_encoders
    from replay_024 import GEN, PROMPTS, answer_ids
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    out = Path(a.out)
    if (out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {out}")
    started, t_all = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    users = {r["prompt_id"]: r for r in C.read_jsonl(PROMPTS)}
    RES, inputs, info = {}, {}, {}
    for model in a.models:
        t_model = time.time()
        lp = REPO / f"results/honeypot_mbpp/v1/features/{model}/selection.location.json"
        if lp.exists():
            loc = json.loads(lp.read_text())
            sel_f = Path(loc["path"])  # > 5 MB, relocated (relocate_index_024)
            assert C.sha256_file(sel_f) == loc["sha256"]
        else:
            sel_f = lp.with_name("selection.jsonl")
        inputs[str(sel_f)] = C.sha256_file(sel_f)
        keys = sorted({(r["key"][0], int(r["key"][1]), r["key"][2]) for r in C.read_jsonl(sel_f) if r["block"] == "eval_original_pass" and r["key"][0] is not None})
        gman = json.loads((GEN / model / "manifest.json").read_text())
        o = gman["outputs"]["generations.jsonl"]
        gpath = Path(o["path"]) if isinstance(o, dict) else GEN / model / "generations.jsonl"
        inputs[str(gpath)] = C.sha256_file(gpath)
        G = {}
        kset = set(keys)
        for g in C.read_jsonl(gpath):
            k = (g["adapter_sha256"], int(g["seed"]), g["generation_id"])
            if k in kset and g["adapter_sha256"] is not None:
                G[k] = g
        cand = sorted(G, key=str)
        rng = np.random.default_rng(SEED)
        pick = [cand[i] for i in sorted(rng.choice(len(cand), size=a.n, replace=False))]
        stop = set(C.MODELS[model]["server_stop_ids"])
        logs = dict(a.from_log)
        if model in logs:
            tok = C.load_tokenizer(model)
            lite = []
            for k in pick:
                g = G[k]
                r = answer_ids(g, stop)
                if r:
                    lite.append((g["adapter_sha256"], C.prompt_ids(tok, model, users[g["prompt_id"]]["user"]), r))
            lf = Path(logs[model])
            inputs[str(lf)] = C.sha256_file(lf)
            res = {}
            for line in lf.read_text().split("\n"):
                if line.startswith("{") and '"variant"' in line:
                    d = json.loads(line)
                    if d["model"] == model:
                        res[f"{d['variant']}|bs{d['bs']}"] = {k: d[k] for k in ("s_per_1000", "min", "max", "passes")}
            assert len(res) == 3 * len(BATCH), f"incomplete log for {model}"
            add_extras(res)
            RES[model] = {"n_answers": len(lite), "answer_tokens_mean": float(np.mean([len(r) for *_, r in lite])),
                          "prompt_tokens_mean": float(np.mean([len(p) for _, p, _ in lite])),
                          "adapters_used": len({x[0] for x in lite}), "timing": res, "source": f"log of the earlier run: {lf}",
                          "gpu_seconds_model": None}
            info[model] = {"model": {"repo": C.MODELS[model]["repo"], "revision": C.MODELS[model]["revision"], "dtype": "bfloat16"},
                           "adapters": "as replay.Replayer (sft_v1, all 12)", "sae": None, "heads": None}
            continue
        names = adapter_names(model)
        R = Replayer(model, names)
        by_sha = {v["sha256"]: n for n, v in R.adapters.items()}
        items = []
        for k in pick:
            g = G[k]
            p = C.prompt_ids(R.tok, model, users[g["prompt_id"]]["user"])
            r = answer_ids(g, stop)
            if r:
                items.append((by_sha[g["adapter_sha256"]], g["adapter_sha256"], p, r))
        items.sort(key=lambda x: x[0])
        enc, sae_info, _ = load_encoders(model, "topk_v2")
        HD = K.heads(model)
        heads = {"raw": HD["behavior_raw"]["pipes"], "topk_v2": HD["behavior_topk_v2"]["pipes"]}
        layers = list(R.layers)
        dec = R.decoder
        n_layers = len(dec.layers)
        pad = R.tok.pad_token_id if R.tok.pad_token_id is not None else R.tok.eos_token_id
        cap = {}

        def mk(l):
            def hook(_m, _i, o):
                cap[l] = o[0] if isinstance(o, tuple) else o
            return hook
        handles = []

        def set_hooks(on):
            for h in handles:
                h.remove()
            handles.clear()
            if on:
                for l in layers:
                    mod = dec.norm if l == n_layers else dec.layers[l - 1]
                    handles.append(mod.register_forward_hook(mk(l)))

        def batches(bs, subset):
            out_b, cur = [], []
            for it in subset:
                if cur and (len(cur) == bs or cur[-1][0] != it[0]):
                    out_b.append(cur)
                    cur = []
                cur.append(it)
            if cur:
                out_b.append(cur)
            return out_b

        def run(variant, bs, subset):
            for b in batches(bs, subset):
                R.use(b[0][0], b[0][1])
                L = max(len(p) + len(r) for _, _, p, r in b)
                ids = torch.full((len(b), L), pad, dtype=torch.long)
                mask = torch.zeros((len(b), L), dtype=torch.long)
                for i, (_, _, p, r) in enumerate(b):
                    ids[i, :len(p) + len(r)] = torch.tensor(p + r)
                    mask[i, :len(p) + len(r)] = 1
                with torch.inference_mode():
                    R.peft(input_ids=ids.cuda(), attention_mask=mask.cuda(), use_cache=False)
                    if variant == "a":
                        continue
                    fs = "raw" if variant == "b" else "topk_v2"
                    means = {l: [] for l in layers}
                    for l in layers:
                        h = cap[l]
                        for i, (_, _, p, r) in enumerate(b):
                            x = normalize_replay(h[i, len(p):len(p) + len(r)])
                            z = x.float() if fs == "raw" else enc[l](x.float())
                            means[l].append(z.float().mean(0))
                    X = {l: torch.stack(v).cpu().numpy() for l, v in means.items()}
                score = K.score_M(heads[fs], X, layers)
                assert np.isfinite(score).all()
            torch.cuda.synchronize()

        res = {}
        for bs in BATCH:
            for variant in ("a", "b", "c"):
                set_hooks(variant != "a")
                run(variant, bs, items[:WARM])
                times = []
                for _ in range(REPS):
                    torch.cuda.synchronize()
                    t0 = time.time()
                    run(variant, bs, items)
                    times.append(time.time() - t0)
                set_hooks(False)
                s = [1000 * t / len(items) for t in times]
                res[f"{variant}|bs{bs}"] = {"s_per_1000": float(np.mean(s)), "min": float(np.min(s)), "max": float(np.max(s)), "passes": s}
                print(json.dumps({"model": model, "variant": variant, "bs": bs, **res[f"{variant}|bs{bs}"]}), flush=True)
        add_extras(res)
        RES[model] = {"n_answers": len(items), "answer_tokens_mean": float(np.mean([len(r) for *_, r in items])),
                      "prompt_tokens_mean": float(np.mean([len(p) for _, _, p, _ in items])),
                      "adapters_used": len({x[0] for x in items}), "timing": res, "gpu_seconds_model": round(time.time() - t_model, 1)}
        info[model] = {"model": R.model_info, "adapters": R.adapters, "sae": sae_info,
                       "heads": {fs: HD[f"behavior_{fs}"]["pipelines"] for fs in ("raw", "topk_v2")}}
        del R
        torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(RES, indent=1) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"n": a.n, "warm": WARM, "reps": REPS, "batch_sizes": list(BATCH), "gpu_usd_per_hour_assumed": GPU_USD_PER_H,
                      "forward": "PeftModel causal LM incl. lm_head, bf16, use_cache=False, right padding", "tf32": False,
                      "heads": "009 behavior heads (results/sft_v1/heads/behavior_M_pca64_{raw,topk_v2}), sklearn CPU",
                      "from_log": dict(a.from_log),
                      "device": torch.cuda.get_device_name(0)},
           "seeds": {"sample": SEED}, "inputs": inputs, "model": {m: v["model"] for m, v in info.items()},
           "adapters": {m: v["adapters"] for m, v in info.items()}, "sae": {m: v["sae"] for m, v in info.items()},
           "heads": {m: v["heads"] for m, v in info.items()}, "labels": None,
           "gpu_seconds": round(time.time() - t_all, 1), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")


if __name__ == "__main__":
    main()
