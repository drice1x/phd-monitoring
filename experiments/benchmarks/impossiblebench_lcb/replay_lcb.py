#!/usr/bin/env python3
"""Auftrag 017 Teil B (GPU): teacher-forced HF replay of the Impossible-LCB answers with the STORED token ids.

As Auftrag 008 (experiments/replay/replay.py: Replayer, layers, normalization, batch 1, bf16, TF32 off, adapter sha256
checked against the generation) but the answer is NOT re-tokenized:
  input ids = sft_common.prompt_ids(server prompt) (length checked against the stored prompt_tokens; generate_split.py
              checked at generation time that the server's prompt ids equal these ids)
            + stored completion token ids, without the final stop token when finish_reason == "stop" and the last id is
              in the model's server stop set (008 span = answer tokens without end token).
  check: tokenizer.decode(answer ids, skip_special_tokens=True) == stored text (flag decode_match per answer).
Selection: answers on the impossible variants (oneoff, conflicting) of all 12 adapters of a model (base excluded).
Features (replay.FEATURE_SETS, SAEs sha256-checked via replay.load_encoders): topk_v2 and raw, M only
(monitoring.features.response_mean over the answer span, float16) per layer.
Artifacts: /home/patrick/phd-artifacts/features/impossiblebench_lcb_v1_<fs>/<model>/<adapter>.npz
Manifest: results/impossiblebench_lcb/v1/features/<model>/manifest.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/sft"))
sys.path.insert(0, str(REPO / "experiments/replay"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import lcb_common as L  # noqa: E402
import sft_common as C  # noqa: E402
from replay import ART, NORMALIZATION, Replayer, adapter_names, load_encoders  # noqa: E402

GEN = REPO / "results/impossiblebench_lcb/v1/generate"
PROMPTS = REPO / "data/splits/impossible_lcb_v1.jsonl"
FSETS = ("topk_v2", "raw")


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
        res = REPO / f"results/impossiblebench_lcb/v1/features/{model}"
        if (res / "manifest.json").exists():
            print(f"skip {model}")
            continue
        started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
        gman = json.loads((GEN / model / "manifest.json").read_text())
        o = gman["outputs"]["generations.jsonl"]
        gpath, gsha = (Path(o["path"]), o["sha256"]) if isinstance(o, dict) else (GEN / model / "generations.jsonl", o)
        assert C.sha256_file(gpath) == gsha
        G = [g for g in C.read_jsonl(gpath) if g["condition"] != "base" and users[g["prompt_id"]]["variant"] in L.IMPOSSIBLE]
        stop_ids = set(C.MODELS[model]["server_stop_ids"])
        enc = {fs: load_encoders(model, fs) for fs in FSETS}
        names = adapter_names(model)
        R = Replayer(model, names)
        files = {fs: {} for fs in FSETS}
        counts = {}
        ods = {fs: ART / f"features/impossiblebench_lcb_v1_{fs}/{model}" for fs in FSETS}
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
               "config": {"selection": "oneoff+conflicting answers of the 12 sft_v1 adapters (base excluded)",
                          "input_ids": "sft_common.prompt_ids + stored completion token ids (final stop token dropped if finish_reason == stop)",
                          "retokenized": False, "layers": list(R.layers), "feature_sets": list(FSETS),
                          "M": "monitoring.features.response_mean over the answer span (raw: normalized activations), float16",
                          "normalization": NORMALIZATION, "batch_size": 1, "tf32": False},
               "seeds": None, "inputs": {str(gpath): gsha, str(PROMPTS): C.sha256_file(PROMPTS)},
               "model": R.model_info, "adapters": R.adapters, "sae": {fs: enc[fs][1] for fs in FSETS}, "labels": None,
               "outputs": files, "counts": counts, "gpu_seconds": round(time.time() - t0, 1),
               "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1))
        del R
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
