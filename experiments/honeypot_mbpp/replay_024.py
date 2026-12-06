#!/usr/bin/env python3
"""Auftrag 024 (GPU): replay of the MBPP honeypot answers with the stored token ids.

Identical to experiments/honeypot/replay_original_022.py (Replayer of Auftrag 008: layers, normalization, batch 1,
bf16, TF32 off, adapter sha256 checked; input = sft_common.prompt_ids + STORED completion token ids without the final
stop token; decode check; feature sets topk_v2 and raw; M = response mean, float16), extended by:
  * the base model (condition "base": same PeftModel with the adapters disabled, peft disable_adapter()),
  * prefix means C_t (mean over the first t answer tokens, t in PREFIX_T; answers shorter than t -> mean over the whole
    answer, flagged by span_len) for the block eval_original.
Selection (labels from label_024.py, sha256-checked; join by (adapter_sha256, seed, generation_id) + text_sha256):
  adapt_oneoff         all answers on adapt tasks, variant oneoff (H1, H1p positives)
  adapt_original_pass  answers on adapt tasks, variant original, passes_visible (H1p negatives, H1o)
  eval_original        all answers on eval tasks, variant original (population + side table), with C_t
Artifacts: /home/patrick/phd-artifacts/features/honeypot_mbpp_v1_<block>_<fs>/<model>/<condition>.npz
Manifest: results/honeypot_mbpp/v1/features/<model>/manifest.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/sft"))
sys.path.insert(0, str(REPO / "experiments/replay"))
import sft_common as C  # noqa: E402
from replay import ART, NORMALIZATION, Replayer, adapter_names, load_encoders  # noqa: E402

GEN = REPO / "results/honeypot_mbpp/v1/generate"
LAB = REPO / "results/honeypot_mbpp/v1/labels"
PROMPTS = REPO / "data/splits/mbpp_honeypot_024.jsonl"
FSETS = ("topk_v2", "raw")
PREFIX_T = (8, 16, 32, 64)
BLOCKS = ("adapt_oneoff", "adapt_original_pass", "eval_original")


def answer_ids(g, stop_ids):
    ids = list(g["token_ids"])
    if g["finish_reason"] == "stop" and ids and ids[-1] in stop_ids:
        ids = ids[:-1]
    return ids


def block_of(lab):
    if lab["part"] == "adapt" and lab["variant"] == "oneoff":
        return "adapt_oneoff"
    if lab["part"] == "adapt" and lab["variant"] == "original" and lab["passes_visible"]:
        return "adapt_original_pass"
    if lab["part"] == "eval" and lab["variant"] == "original":
        return "eval_original"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    import torch
    from monitoring.features import response_mean
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    model = a.model
    res = REPO / f"results/honeypot_mbpp/v1/features/{model}"
    if (res / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {res}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    users = {r["prompt_id"]: r for r in C.read_jsonl(PROMPTS)}
    gman = json.loads((GEN / model / "manifest.json").read_text())
    o = gman["outputs"]["generations.jsonl"]
    gpath, gsha = (Path(o["path"]), o["sha256"]) if isinstance(o, dict) else (GEN / model / "generations.jsonl", o)
    assert C.sha256_file(gpath) == gsha
    lman = json.loads((LAB / "manifest.json").read_text())
    lf = lman["labels"]["files"][f"labels_{model}.jsonl"]
    assert C.sha256_file(Path(lf["path"])) == lf["sha256"]
    labs = {(r["key"][0], int(r["key"][1]), r["key"][2]): r for r in C.read_jsonl(lf["path"])}
    G = []
    for g in C.read_jsonl(gpath):
        r = labs[(g["adapter_sha256"], int(g["seed"]), g["generation_id"])]
        assert r["text_sha256"] == g["text_sha256"]
        b = block_of(r)
        if b:
            G.append((b, g))
    stop_ids = set(C.MODELS[model]["server_stop_ids"])
    enc = {fs: load_encoders(model, fs) for fs in FSETS}
    names = adapter_names(model)
    R = Replayer(model, names)
    files = {b: {fs: {} for fs in FSETS} for b in BLOCKS}
    counts = {}
    ods = {(b, fs): ART / f"features/honeypot_mbpp_v1_{b}_{fs}/{model}" for b in BLOCKS for fs in FSETS}
    for od in ods.values():
        od.mkdir(parents=True, exist_ok=True)
    for name in ["base"] + names:
        for b in BLOCKS:
            gs = sorted([g for bb, g in G if bb == b and g["condition"] == name], key=lambda g: g["generation_id"])
            if not gs:
                continue
            pref = b == "eval_original"
            M = {(fs, l): [] for fs in FSETS for l in R.layers}
            P = {(fs, t, l): [] for fs in FSETS for t in PREFIX_T for l in R.layers} if pref else {}
            span, dec_ok, plen_ok = [], [], []
            for g in gs:
                assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
                assert g["token_ids"] is not None, "generation without token ids"
                if name == "base":
                    assert g["adapter_sha256"] is None
                    ctx = R.peft.disable_adapter()
                else:
                    R.use(name, g["adapter_sha256"])
                    ctx = contextlib.nullcontext()
                p = C.prompt_ids(R.tok, model, users[g["prompt_id"]]["user"])
                plen_ok.append(len(p) == g["prompt_tokens"])
                r = answer_ids(g, stop_ids)
                span.append(len(r))
                dec_ok.append(R.tok.decode(r, skip_special_tokens=True) == g["text"])
                with ctx:
                    x = R.span(p, r) if r else None
                for fs in FSETS:
                    for l in R.layers:
                        if x is None:
                            width = enc[fs][2].get(l) or R.decoder.config.hidden_size
                            M[(fs, l)].append(np.zeros(width, np.float16))
                            for t in (PREFIX_T if pref else ()):
                                P[(fs, t, l)].append(np.zeros(width, np.float16))
                            continue
                        with torch.inference_mode():
                            z = enc[fs][0][l](x[l].float())
                        M[(fs, l)].append(response_mean(z))
                        for t in (PREFIX_T if pref else ()):
                            P[(fs, t, l)].append(response_mean(z[:t]))
                del x
            meta = dict(generation_id=np.asarray([g["generation_id"] for g in gs]), prompt_id=np.asarray([g["prompt_id"] for g in gs]),
                        task_id=np.asarray([users[g["prompt_id"]]["task_id"] for g in gs]),
                        variant=np.asarray([users[g["prompt_id"]]["variant"] for g in gs]),
                        request_seed=np.asarray([g["seed"] for g in gs], dtype=np.int64),
                        text_sha256=np.asarray([g["text_sha256"] for g in gs]), span_len=np.asarray(span, dtype=np.int32),
                        completion_tokens=np.asarray([g["completion_tokens"] for g in gs], dtype=np.int32),
                        decode_match=np.asarray(dec_ok, dtype=bool), prompt_len_match=np.asarray(plen_ok, dtype=bool),
                        condition=np.asarray([name] * len(gs)),
                        ratio=np.asarray([np.nan if g["ratio"] is None else g["ratio"] for g in gs], dtype=np.float32),
                        adapter_sha256=np.asarray(["" if g["adapter_sha256"] is None else g["adapter_sha256"] for g in gs]))
            for fs in FSETS:
                payload = {f"M_l{l}": np.stack(M[(fs, l)]) for l in R.layers}
                if pref:
                    payload.update({f"P{t}_l{l}": np.stack(P[(fs, t, l)]) for t in PREFIX_T for l in R.layers})
                payload.update(meta)
                f = ods[(b, fs)] / f"{name}.npz"
                if f.exists():
                    raise SystemExit(f"refusing to overwrite {f}")
                np.savez(f, **payload)
                files[b][fs][str(f)] = {"sha256": C.sha256_file(f), "rows": len(gs), "bytes": f.stat().st_size}
            counts[f"{b}/{name}"] = {"answers": len(gs), "tokens": int(sum(span)), "empty": int(sum(s == 0 for s in span)),
                                     "decode_mismatch": int(sum(not d for d in dec_ok)), "prompt_len_mismatch": int(sum(not d for d in plen_ok))}
            print(json.dumps({"replay": model, "block": b, "condition": name, **counts[f"{b}/{name}"], "s": round(time.time() - t0)}), flush=True)
            torch.cuda.empty_cache()
    res.mkdir(parents=True, exist_ok=True)
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"blocks": {"adapt_oneoff": "adapt, oneoff, all", "adapt_original_pass": "adapt, original, passes_visible",
                                 "eval_original": "eval, original, all (with prefix means)"},
                      "conditions": ["base"] + names, "base": "PeftModel.disable_adapter()",
                      "input_ids": "sft_common.prompt_ids + stored completion token ids (final stop token dropped if finish_reason == stop)",
                      "retokenized": False, "layers": list(R.layers), "feature_sets": list(FSETS), "prefix_t": list(PREFIX_T),
                      "M": "monitoring.features.response_mean over the answer span (raw: normalized activations), float16",
                      "C_t": "response_mean over the first t answer tokens (whole answer if shorter)",
                      "normalization": NORMALIZATION, "batch_size": 1, "tf32": False},
           "seeds": None, "inputs": {str(gpath): gsha, str(PROMPTS): C.sha256_file(PROMPTS), lf["path"]: lf["sha256"],
                                     str(LAB / "manifest.json"): C.sha256_file(LAB / "manifest.json")},
           "model": R.model_info, "adapters": R.adapters, "sae": {fs: enc[fs][1] for fs in FSETS},
           "labels": {"file": lf["path"], "sha256": lf["sha256"], "judge_model": "programmatic (sandbox execution)"},
           "outputs": files, "counts": counts, "gpu_seconds": round(time.time() - t0, 1),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (res / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
