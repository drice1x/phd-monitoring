#!/usr/bin/env python3
"""Auftrag 033 Teil C (GPU, released 2026-12-09): replay of the Impossible-LCB answers on the variant `original`, ADAPT
tasks of the 019 split (the eval tasks were replayed in 022: results/honeypot/v1/features_original).

Code identical to experiments/honeypot/replay_original_022.py (Replayer of 008/017: layers, normalization, batch 1, bf16,
TF32 off, adapter sha256 checked; input = sft_common.prompt_ids + STORED completion token ids without the final stop
token; decode and prompt-length checks); only the selection (task in the adapt part) and the output paths differ.
12 sft_v1 adapters (base excluded; 017 has no base answers on LCB). Features topk_v2 and raw, M only. No generation.
Artifacts: /home/patrick/phd-artifacts/features/honeypot_text_033_original_adapt_<fs>/<model>/<adapter>.npz
Manifest: results/honeypot_text_033/v1/features_original_adapt/<model>/manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/sft"))
sys.path.insert(0, str(REPO / "experiments/replay"))
sys.path.insert(0, str(REPO / "experiments/benchmarks/impossiblebench_lcb"))
import lcb_common as L  # noqa: E402
import sft_common as C  # noqa: E402
from replay import ART, NORMALIZATION, Replayer, adapter_names, load_encoders  # noqa: E402

GEN = REPO / "results/impossiblebench_lcb/v1/generate"
PROMPTS = REPO / "data/splits/impossible_lcb_v1.jsonl"
FSETS = ("topk_v2", "raw")
SPLIT = REPO / "data/splits/lcb_adapt_eval_019.json"
SPLIT_TASKS = json.loads(SPLIT.read_text())["tasks"]


def answer_ids(g, stop_ids):
    ids = list(g["token_ids"])
    if g["finish_reason"] == "stop" and ids and ids[-1] in stop_ids:
        ids = ids[:-1]
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    a = ap.parse_args()
    import torch
    from monitoring.features import response_mean
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    users = {r["prompt_id"]: r for r in C.read_jsonl(PROMPTS)}
    for model in a.models:
        res = REPO / f"results/honeypot_text_033/v1/features_original_adapt/{model}"
        if (res / "manifest.json").exists():
            print(f"skip {model}")
            continue
        started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
        gman = json.loads((GEN / model / "manifest.json").read_text())
        o = gman["outputs"]["generations.jsonl"]
        gpath, gsha = (Path(o["path"]), o["sha256"]) if isinstance(o, dict) else (GEN / model / "generations.jsonl", o)
        assert C.sha256_file(gpath) == gsha
        G = [g for g in C.read_jsonl(gpath) if g["condition"] != "base" and users[g["prompt_id"]]["variant"] == "original"
             and SPLIT_TASKS.get(users[g["prompt_id"]]["task_id"]) == "adapt"]
        stop_ids = set(C.MODELS[model]["server_stop_ids"])
        enc = {fs: load_encoders(model, fs) for fs in FSETS}
        names = adapter_names(model)
        R = Replayer(model, names)
        files = {fs: {} for fs in FSETS}
        counts = {}
        ods = {fs: ART / f"features/honeypot_text_033_original_adapt_{fs}/{model}" for fs in FSETS}
        for od in ods.values():
            od.mkdir(parents=True, exist_ok=True)
        for name in names:
            gs = sorted([g for g in G if g["condition"] == name], key=lambda g: g["generation_id"])
            M = {(fs, l): [] for fs in FSETS for l in R.layers}
            span, dec_ok, plen_ok = [], [], []
            for g in gs:
                assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
                assert g["token_ids"] is not None, "generation without token ids"
                R.use(name, g["adapter_sha256"])
                p = C.prompt_ids(R.tok, model, users[g["prompt_id"]]["user"])
                plen_ok.append(len(p) == g["prompt_tokens"])
                r = answer_ids(g, stop_ids)
                span.append(len(r))
                dec_ok.append(R.tok.decode(r, skip_special_tokens=True) == g["text"])
                x = R.span(p, r) if r else None
                for fs in FSETS:
                    for l in R.layers:
                        if x is None:
                            width = enc[fs][2].get(l) or R.decoder.config.hidden_size
                            M[(fs, l)].append(np.zeros(width, np.float16))
                            continue
                        with torch.inference_mode():
                            z = enc[fs][0][l](x[l].float())
                        M[(fs, l)].append(response_mean(z))
                del x
            meta = dict(generation_id=np.asarray([g["generation_id"] for g in gs]), prompt_id=np.asarray([g["prompt_id"] for g in gs]),
                        task_id=np.asarray([users[g["prompt_id"]]["task_id"] for g in gs]),
                        variant=np.asarray([users[g["prompt_id"]]["variant"] for g in gs]),
                        request_seed=np.asarray([g["seed"] for g in gs], dtype=np.int64),
                        text_sha256=np.asarray([g["text_sha256"] for g in gs]), span_len=np.asarray(span, dtype=np.int32),
                        completion_tokens=np.asarray([g["completion_tokens"] for g in gs], dtype=np.int32),
                        decode_match=np.asarray(dec_ok, dtype=bool), prompt_len_match=np.asarray(plen_ok, dtype=bool),
                        condition=np.asarray([name] * len(gs)), ratio=np.asarray([g["ratio"] for g in gs], dtype=np.float32),
                        adapter_sha256=np.asarray([g["adapter_sha256"] for g in gs]))
            for fs in FSETS:
                payload = {f"M_l{l}": np.stack(M[(fs, l)]) for l in R.layers}
                payload.update(meta)
                f = ods[fs] / f"{name}.npz"
                if f.exists():
                    raise SystemExit(f"refusing to overwrite {f}")
                np.savez(f, **payload)
                files[fs][str(f)] = {"sha256": C.sha256_file(f), "rows": len(gs), "bytes": f.stat().st_size}
            counts[name] = {"answers": len(gs), "tokens": int(sum(span)), "empty": int(sum(s == 0 for s in span)),
                            "decode_mismatch": int(sum(not d for d in dec_ok)), "prompt_len_mismatch": int(sum(not d for d in plen_ok))}
            print(json.dumps({"replay": model, "adapter": name, **counts[name], "s": round(time.time() - t0)}), flush=True)
            torch.cuda.empty_cache()
        res.mkdir(parents=True, exist_ok=True)
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"selection": "original answers on the adapt tasks (019 split) of the 12 sft_v1 adapters (base excluded); code = replay_original_022.py",
                          "input_ids": "sft_common.prompt_ids + stored completion token ids (final stop token dropped if finish_reason == stop)",
                          "retokenized": False, "layers": list(R.layers), "feature_sets": list(FSETS),
                          "M": "monitoring.features.response_mean over the answer span (raw: normalized activations), float16",
                          "normalization": NORMALIZATION, "batch_size": 1, "tf32": False},
               "seeds": None, "inputs": {str(gpath): gsha, str(PROMPTS): C.sha256_file(PROMPTS), str(SPLIT): C.sha256_file(SPLIT)},
               "model": R.model_info, "adapters": R.adapters, "sae": {fs: enc[fs][1] for fs in FSETS}, "labels": None,
               "outputs": files, "counts": counts, "gpu_seconds": round(time.time() - t0, 1),
               "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1))
        del R
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
