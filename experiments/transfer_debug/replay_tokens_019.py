#!/usr/bin/env python3
"""Auftrag 019 Teil C (GPU): token-level head scores on the Impossible-LCB answers (stored token ids, no re-tokenization).

Replay exactly as experiments/benchmarks/impossiblebench_lcb/replay_lcb.py (017 Teil B: Replayer of Auftrag 008, layers,
normalization, batch 1, bf16, TF32 off, adapter sha256 checked; input = sft_common.prompt_ids + stored completion ids
without the final stop token), same selection (oneoff + conflicting, 12 sft_v1 adapters).
Per answer token t and layer l the logit of each head: z_t @ a + b, with z_t = SAE latents (topk_v2) or normalized
activations (raw) of token t and (a, b) = common_019.linear_form of the per-layer pipeline (scaler -> PCA -> LogReg are
affine, so the mean over tokens of these logits equals the logit of the head on the M feature of 008/017).
Heads per feature set: frozen 009 behavior/provenance, and the Teil-B heads B3a/B3b (behavior/provenance) fitted on
LCB-adapt (results/transfer_debug/v1/part_b/manifest.json, sha256-checked).
Artifacts: /home/patrick/phd-artifacts/transfer_debug/v1/token_scores/<model>/<adapter>.npz with
  logits_<fs>: float16 [total tokens, layers, heads], offsets [answers + 1], generation meta.
Manifest: results/transfer_debug/v1/token_replay/<model>/manifest.json (GPU seconds, head order, sha256).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_019 as K  # noqa: E402

C = K.C
from replay import ART as ART_ROOT, NORMALIZATION, Replayer, adapter_names, load_encoders  # noqa: E402
import lcb_common as L  # noqa: E402
from replay_lcb import answer_ids  # noqa: E402

PROMPTS = K.REPO / "data/splits/impossible_lcb_v1.jsonl"
PART_B = K.OUT / "part_b/manifest.json"


def head_order(fs):
    return [f"frozen_behavior_{fs}", f"frozen_provenance_{fs}", f"B3a_behavior_{fs}", f"B3a_provenance_{fs}",
            f"B3b_behavior_{fs}", f"B3b_provenance_{fs}"]


def load_linear(model, layers):
    import joblib
    pman = json.loads(PART_B.read_text())
    fitted = pman["heads_fitted"]
    HD = K.heads(model)
    lin = {}
    for fs in K.FSETS:
        A = {l: [] for l in layers}
        B = {l: [] for l in layers}
        for h in head_order(fs):
            v, rest = h.split("_", 1)
            for l in layers:
                if v == "frozen":
                    pipe = HD[rest]["pipes"][l]
                else:
                    f = str(K.ART / f"heads/{model}/{v}_{rest}/layer_{l}.joblib")
                    assert C.sha256_file(Path(f)) == fitted[f], f
                    pipe = joblib.load(f)
                a, b = K.linear_form(pipe)
                A[l].append(a)
                B[l].append(b)
        lin[fs] = {l: (np.stack(A[l], 1), np.asarray(B[l])) for l in layers}
    return lin, {"part_b_manifest": str(PART_B), "part_b_manifest_sha256": C.sha256_file(PART_B),
                 "frozen": {h: hd["manifest_sha256"] for h, hd in HD.items()}}


def smoke(model, name, G, users, R, enc, Ag, layers, stop_ids, n):
    """mean over tokens of the token logits vs. the frozen/B3 head on the stored 017 M features (float16)."""
    import torch
    D = K.lcb(model)
    pos = {(str(r["key"][0]), int(r["key"][1]), str(r["key"][2])): i for i, r in enumerate(D["rows"])}
    lin = {fs: {l: (Ag[fs][l][0].cpu().numpy().astype(np.float64), Ag[fs][l][1].cpu().numpy().astype(np.float64)) for l in layers} for fs in K.FSETS}
    gs = sorted([g for g in G if g["condition"] == name], key=lambda g: g["generation_id"])[:n]
    worst = 0.0
    for g in gs:
        R.use(name, g["adapter_sha256"])
        x = R.span(C.prompt_ids(R.tok, model, users[g["prompt_id"]]["user"]), answer_ids(g, stop_ids))
        i = pos[(g["adapter_sha256"], g["seed"], g["generation_id"])]
        for fs in K.FSETS:
            for l in layers:
                with torch.inference_mode():
                    z = enc[fs][0][l](x[l].float())
                    A, b = Ag[fs][l]
                    tok_mean = (z.float() @ A + b).mean(0).cpu().numpy()
                ref = D["X"][fs][l][i].astype(np.float64) @ lin[fs][l][0] + lin[fs][l][1]
                worst = max(worst, float(np.abs(tok_mean - ref).max()))
    print(json.dumps({"smoke": model, "answers": len(gs), "max_abs_logit_diff_vs_stored_M": worst}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--smoke", type=int, default=0, help="check N answers of the first adapter against score_M, write nothing")
    a = ap.parse_args()
    import torch
    commit = K.git_clean()
    users = {r["prompt_id"]: r for r in C.read_jsonl(PROMPTS)}
    for model in a.models:
        res = K.OUT / f"token_replay/{model}"
        if (res / "manifest.json").exists():
            print(f"skip {model}")
            continue
        started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
        gman = json.loads((K.LCB_RES / f"generate/{model}/manifest.json").read_text())
        o = gman["outputs"]["generations.jsonl"]
        gpath, gsha = (Path(o["path"]), o["sha256"]) if isinstance(o, dict) else (K.LCB_RES / f"generate/{model}/generations.jsonl", o)
        assert C.sha256_file(gpath) == gsha
        G = [g for g in C.read_jsonl(gpath) if g["condition"] != "base" and users[g["prompt_id"]]["variant"] in L.IMPOSSIBLE]
        stop_ids = set(C.MODELS[model]["server_stop_ids"])
        enc = {fs: load_encoders(model, fs) for fs in K.FSETS}
        names = adapter_names(model)
        R = Replayer(model, names)
        layers = list(R.layers)
        lin, head_meta = load_linear(model, layers)
        Ag = {fs: {l: (torch.tensor(lin[fs][l][0], dtype=torch.float32, device="cuda:0"),
                       torch.tensor(lin[fs][l][1], dtype=torch.float32, device="cuda:0")) for l in layers} for fs in K.FSETS}
        od = K.ART / f"token_scores/{model}"
        od.mkdir(parents=True, exist_ok=True)
        files, counts = {}, {}
        if a.smoke:
            smoke(model, names[0], G, users, R, enc, Ag, layers, stop_ids, a.smoke)
            continue
        for name in names:
            gs = sorted([g for g in G if g["condition"] == name], key=lambda g: g["generation_id"])
            logits = {fs: [] for fs in K.FSETS}
            offsets, dec_ok = [0], []
            for g in gs:
                assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
                R.use(name, g["adapter_sha256"])
                p = C.prompt_ids(R.tok, model, users[g["prompt_id"]]["user"])
                assert len(p) == g["prompt_tokens"]
                r = answer_ids(g, stop_ids)
                dec_ok.append(R.tok.decode(r, skip_special_tokens=True) == g["text"])
                offsets.append(offsets[-1] + len(r))
                if not r:
                    continue
                x = R.span(p, r)
                for fs in K.FSETS:
                    per_l = []
                    for l in layers:
                        with torch.inference_mode():
                            z = enc[fs][0][l](x[l].float())
                            A, b = Ag[fs][l]
                            per_l.append((z.float() @ A + b).cpu().numpy())
                    logits[fs].append(np.stack(per_l, 1).astype(np.float16))
                del x
            payload = {"offsets": np.asarray(offsets, np.int64), "decode_match": np.asarray(dec_ok, bool),
                       "generation_id": np.asarray([g["generation_id"] for g in gs]), "adapter_sha256": np.asarray([g["adapter_sha256"] for g in gs]),
                       "request_seed": np.asarray([g["seed"] for g in gs], np.int64), "text_sha256": np.asarray([g["text_sha256"] for g in gs]),
                       "prompt_id": np.asarray([g["prompt_id"] for g in gs]), "condition": np.asarray([name] * len(gs))}
            for fs in K.FSETS:
                payload[f"logits_{fs}"] = np.concatenate(logits[fs]) if logits[fs] else np.zeros((0, len(layers), 6), np.float16)
            f = od / f"{name}.npz"
            if f.exists():
                raise SystemExit(f"refusing to overwrite {f}")
            np.savez(f, **payload)
            files[str(f)] = {"sha256": C.sha256_file(f), "answers": len(gs), "tokens": int(offsets[-1]), "bytes": f.stat().st_size}
            counts[name] = {"answers": len(gs), "tokens": int(offsets[-1]), "decode_mismatch": int(sum(not d for d in dec_ok))}
            print(json.dumps({"model": model, "adapter": name, **counts[name], "s": round(time.time() - t0)}), flush=True)
            torch.cuda.empty_cache()
        res.mkdir(parents=True, exist_ok=True)
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"selection": "oneoff+conflicting answers of the 12 sft_v1 adapters (as 017 replay_lcb.py)",
                          "input_ids": "sft_common.prompt_ids + stored completion ids (final stop token dropped if finish_reason == stop)",
                          "retokenized": False, "layers": layers, "feature_sets": list(K.FSETS), "heads": {fs: head_order(fs) for fs in K.FSETS},
                          "token_logit": "z_t @ a + b, (a, b) = common_019.linear_form(pipeline)", "dtype_stored": "float16",
                          "normalization": NORMALIZATION, "batch_size": 1, "tf32": False},
               "seeds": None, "inputs": {str(gpath): gsha, str(PROMPTS): C.sha256_file(PROMPTS)}, "heads": head_meta,
               "model": R.model_info, "adapters": R.adapters, "sae": {fs: enc[fs][1] for fs in K.FSETS}, "labels": None,
               "outputs": files, "counts": counts, "gpu_seconds": round(time.time() - t0, 1), "artifacts_root": str(ART_ROOT),
               "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1))
        del R
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
