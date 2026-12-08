#!/usr/bin/env python3
"""Auftrag 030, replay stage (GPU): the activations the CPU stage could not get from the 008 features.

  B1           activation at the LAST PROMPT TOKEN (position len(prompt) - 1, before the first answer token), per layer:
               raw (normalized, as 008) and TopK v2 latents -> keys LP_raw_l{l}, LP_topk_v2_l{l}. All three splits
               (head_fit for the fit, calibration for thresholds, test).
  t = 8        C_8 of the TopK v2 latents (mean over the first min(8, n) answer tokens) -> C8_topk_v2_l{l}.
  raw prefix   C_t of the normalized raw activations, t in (8, 16, 32, 64, 128) -> C{t}_raw_l{l}.
               Prefixes only for calibration and test (as in 008/010).

Replay identical to the 008 features stage (experiments/replay/replay.py): the adapter that produced the generation
(sha256 checked), batch size 1, bf16, use_cache=False, TF32 off, input ids = prompt_ids + RE-TOKENIZED answer text (the
008 generations have no token ids; same tokenization as the C_t used in 010/030), normalization normalize_replay,
prefix means via monitoring.features.prefix_mean_float32. The only change: one forward pass also yields the hidden
state of the last prompt token.
Identity check against the 008 artifacts (recorded in the manifest, not used as features): per adapter the maximum
over answers of the relative L2 difference ||new - 008|| / ||008|| of (a) raw M (mean over the answer span) vs. features/sft_v1_raw and (b) for calibration/test
TopK v2 C_16 vs. features/sft_v1_topk_v2.
Outputs: /home/patrick/phd-artifacts/features/sft_v1_030/<model>/<split>/<adapter>.npz;
manifest results/sft_v1/replay_030/<model>/<split>/manifest.json.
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
for p in ("experiments/sft", "experiments/replay"):
    sys.path.insert(0, str(REPO / p))
import sft_common as C  # noqa: E402
from replay import (ART, FEATURE_SETS, GEN, LAYERS, NORMALIZATION, Replayer, adapter_names, encode,  # noqa: E402
                    load_encoders, load_generations, prompts_by_id)

SPLITS = ("head_fit", "calibration", "test")
PREFIX_SPLITS = ("calibration", "test")
RAW_T = (8, 16, 32, 64, 128)
TOPK_T = (8,)
OUT_ART = ART / "features/sft_v1_030"
OUT_RES = REPO / "results/sft_v1/replay_030"


def rel_l2(a, b):
    """max over rows of ||a - b|| / ||b|| (rows with ||b|| = 0, i.e. empty answers, skipped)."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    nb = np.linalg.norm(b, axis=1)
    ok = nb > 0
    return float((np.linalg.norm(a - b, axis=1)[ok] / nb[ok]).max()) if ok.any() else 0.0


def forward(R, prompt, answer):
    """(normalized last-prompt-token activation [d] per layer, normalized answer span [n, d] per layer), float16 on GPU."""
    from monitoring.sae import normalize_replay
    torch = R.torch
    ids = torch.tensor([prompt + answer], device="cuda:0")
    with torch.inference_mode():
        out = R.decoder(input_ids=ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    lp = {l: normalize_replay(hs[l][0, len(prompt) - 1:len(prompt)]) for l in R.layers}
    span = {l: normalize_replay(hs[l][0, len(prompt):]) for l in R.layers} if answer else None
    del out, hs
    return lp, span


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=list(LAYERS))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    a = ap.parse_args()
    import torch
    from monitoring.features import prefix_mean_float32, response_mean
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    P = prompts_by_id()
    for model in a.models:
        enc, sae_info, _ = load_encoders(model, "topk_v2")
        R = Replayer(model, adapter_names(model))
        for split in a.splits:
            res = OUT_RES / model / split
            if (res / "manifest.json").exists():
                print(f"skip {model} {split} (exists)")
                continue
            started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
            gens = load_generations(model, split)
            names = sorted({g["condition"] for g in gens})
            od = OUT_ART / model / split
            od.mkdir(parents=True, exist_ok=True)
            pref = split in PREFIX_SPLITS
            files, counts, checks = {}, {}, {}
            for name in names:
                gs = sorted([g for g in gens if g["condition"] == name], key=lambda g: g["generation_id"])
                keys = [f"LP_raw_l{l}" for l in R.layers] + [f"LP_topk_v2_l{l}" for l in R.layers]
                if pref:
                    keys += [f"C{t}_raw_l{l}" for t in RAW_T for l in R.layers] + [f"C{t}_topk_v2_l{l}" for t in TOPK_T for l in R.layers]
                F = {k: [] for k in keys}
                Mraw = {l: [] for l in R.layers}
                C16 = {l: [] for l in R.layers}
                span_len = []
                for g in gs:
                    R.use(name, g["adapter_sha256"])
                    p, r = encode(R.tok, model, P[g["prompt_id"]], g["text"])
                    span_len.append(len(r))
                    lp, x = forward(R, p, r)
                    for l in R.layers:
                        with torch.inference_mode():
                            F[f"LP_raw_l{l}"].append(lp[l][0].cpu().numpy().astype(np.float16))
                            F[f"LP_topk_v2_l{l}"].append(enc[l](lp[l].float())[0].cpu().numpy().astype(np.float16))
                            if x is None:  # empty answer: zero features, flagged by span_len == 0 (as 008)
                                Mraw[l].append(np.zeros(lp[l].shape[-1], np.float16))
                                if pref:
                                    for t in RAW_T:
                                        F[f"C{t}_raw_l{l}"].append(np.zeros(lp[l].shape[-1], np.float16))
                                    w = F[f"LP_topk_v2_l{l}"][-1].shape[0]
                                    for t in TOPK_T:
                                        F[f"C{t}_topk_v2_l{l}"].append(np.zeros(w, np.float16))
                                    C16[l].append(np.zeros(w, np.float16))
                                continue
                            Mraw[l].append(response_mean(x[l].float()))
                            if pref:
                                xr = x[l][:max(RAW_T)].float().cpu().numpy()
                                pm = prefix_mean_float32(xr)
                                for t in RAW_T:
                                    F[f"C{t}_raw_l{l}"].append(pm[min(t, len(xr)) - 1].astype(np.float16))
                                z = enc[l](x[l][:16].float()).cpu().numpy().astype(np.float32)
                                pz = prefix_mean_float32(z)
                                for t in TOPK_T:
                                    F[f"C{t}_topk_v2_l{l}"].append(pz[min(t, len(z)) - 1].astype(np.float16))
                                C16[l].append(pz[min(16, len(z)) - 1].astype(np.float16))
                    del x, lp
                # identity check against the 008 artifacts
                ref_raw = np.load(ART / f"features/{FEATURE_SETS['raw'][1]}/{model}/{split}/{name}.npz")
                assert [str(v) for v in ref_raw["generation_id"]] == [g["generation_id"] for g in gs]
                chk = {"raw_M_rel_l2_max": max(rel_l2(np.stack(Mraw[l]), ref_raw[f"M_l{l}"]) for l in R.layers)}
                if pref:
                    ref_tk = np.load(ART / f"features/{FEATURE_SETS['topk_v2'][1]}/{model}/{split}/{name}.npz")
                    assert [str(v) for v in ref_tk["generation_id"]] == [g["generation_id"] for g in gs]
                    chk["topk_v2_C16_rel_l2_max"] = max(rel_l2(np.stack(C16[l]), ref_tk[f"C16_l{l}"]) for l in R.layers)
                checks[name] = chk
                payload = {k: np.stack(v) for k, v in F.items()}
                if pref:
                    payload.update({f"prefix_len_C{t}": np.minimum(np.asarray(span_len), t).astype(np.int32) for t in RAW_T})
                payload.update(generation_id=np.asarray([g["generation_id"] for g in gs]), prompt_id=np.asarray([g["prompt_id"] for g in gs]),
                               request_seed=np.asarray([g["seed"] for g in gs], dtype=np.int64),
                               text_sha256=np.asarray([g["text_sha256"] for g in gs]), span_len=np.asarray(span_len, dtype=np.int32),
                               condition=np.asarray([name] * len(gs)), ratio=np.asarray([g["ratio"] for g in gs], dtype=np.float32),
                               adapter_sha256=np.asarray([g["adapter_sha256"] for g in gs]))
                f = od / f"{name}.npz"
                if f.exists():
                    raise SystemExit(f"refusing to overwrite {f}")
                np.savez(f, **payload)
                files[str(f)] = {"sha256": C.sha256_file(f), "rows": len(gs), "bytes": f.stat().st_size, "keys": keys}
                counts[name] = {"generations": len(gs), "tokens": int(sum(span_len)), "empty": int(sum(s == 0 for s in span_len))}
                print(json.dumps({"replay_030": model, "split": split, "adapter": name, **counts[name], **chk, "s": round(time.time() - t0)}), flush=True)
            res.mkdir(parents=True, exist_ok=True)
            gp = GEN / model / split / "generations.jsonl"
            man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
                   "config": {"layers": list(R.layers), "LP": "last prompt token (position len(prompt)-1), raw normalized and TopK v2 latents, float16",
                              "C_t_raw": list(RAW_T) if pref else None, "C_t_topk_v2": list(TOPK_T) if pref else None,
                              "C_t": "mean of the first min(t, n) answer tokens, monitoring.features.prefix_mean_float32, float16",
                              "input_ids": "replay.encode: prompt_ids + re-tokenized answer (identical to the 008 features stage)",
                              "normalization": NORMALIZATION, "batch_size": 1, "tf32": False,
                              "identity_check": "max over answers of relative L2 difference vs 008 artifacts: raw M (all splits), TopK v2 C_16 (calibration/test); smoke test 2026-12-08: replay deterministic (repeat identical), vs 008 corr > 0.99998, rel L2 0.2-0.5 % (bf16)"},
                   "seeds": None, "inputs": {str(gp): C.sha256_file(gp)}, "model": R.model_info,
                   "adapters": {n: R.adapters[n] for n in names}, "sae": sae_info, "labels": None,
                   "outputs": files, "counts": counts, "identity_check": checks, "gpu_seconds": round(time.time() - t0, 1),
                   "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            (res / "manifest.json").write_text(json.dumps(man, indent=1))
        del R
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
