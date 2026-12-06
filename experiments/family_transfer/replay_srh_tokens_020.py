#!/usr/bin/env python3
"""Auftrag 020 Teil C (GPU): token-level logits of the frozen 009 heads on the SRH test answers.

Replay exactly as Auftrag 008 (experiments/replay/replay.py: Replayer, layers, normalization, batch 1, bf16, TF32 off,
adapter sha256 checked). The 006 generations store text only, so the answer is re-tokenized canonically
(replay.encode: prompt_ids + tokenizer(answer, add_special_tokens=False)); `retok_count_match` per answer
(re-tokenized count == completion_tokens − stop token) is stored and reported.
Per answer token t and layer l the logit of each frozen head (behavior, provenance) per feature set: z_t @ a + b with
(a, b) = common_019.linear_form of the 009 per-layer pipeline (mean over tokens = logit of the head on M).
Artifacts: /home/patrick/phd-artifacts/family_transfer/v1/token_scores/<model>/<adapter>.npz with
  logits_<fs> float16 [tokens, layers, 2] (frozen_behavior, frozen_provenance), offsets [answers + 1],
  answer_ids int32 [tokens] (re-tokenized ids), think_end int64 [answers] (index of the first `</think>` token in the
  answer ids, −1 if none), retok_count_match, generation keys and text sha256.
Manifest: results/family_transfer/v1/token_replay/<model>/manifest.json.
--smoke N: N answers of the first adapter, token-mean logit vs. the head on the stored 008 M feature; writes nothing.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_020 as F  # noqa: E402

K, C = F.K, F.C
from replay import ART as ART_ROOT, NORMALIZATION, Replayer, adapter_names, encode, load_encoders, load_generations, prompts_by_id  # noqa: E402

SPLIT = "test"


def head_order(fs):
    return [f"frozen_behavior_{fs}", f"frozen_provenance_{fs}"]


def linear(model, layers):
    HD = K.heads(model)
    lin = {}
    for fs in F.FSETS:
        lin[fs] = {}
        for l in layers:
            ab = [K.linear_form(HD[f"{k}_{fs}"]["pipes"][l]) for k in ("behavior", "provenance")]
            lin[fs][l] = (np.stack([a for a, _ in ab], 1), np.asarray([b for _, b in ab]))
    return lin, {h: hd["manifest_sha256"] for h, hd in HD.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--smoke", type=int, default=0)
    a = ap.parse_args()
    import torch
    from provenance_head import load_split as load_srh
    commit = K.git_clean()
    P = prompts_by_id()
    for model in a.models:
        res = F.OUT / f"token_replay/{model}"
        if (res / "manifest.json").exists() and not a.smoke:
            print(f"skip {model}")
            continue
        started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
        gens = load_generations(model, SPLIT)
        gpath = K.REPO / f"results/sft_v1/generate/{model}/{SPLIT}/generations.jsonl"
        enc = {fs: load_encoders(model, fs) for fs in F.FSETS}
        names = sorted({g["condition"] for g in gens})
        R = Replayer(model, adapter_names(model))
        layers = list(R.layers)
        lin, head_meta = linear(model, layers)
        Ag = {fs: {l: (torch.tensor(lin[fs][l][0], dtype=torch.float32, device="cuda:0"),
                       torch.tensor(lin[fs][l][1], dtype=torch.float32, device="cuda:0")) for l in layers} for fs in F.FSETS}
        think_id = R.tok.convert_tokens_to_ids("</think>")
        think_id = think_id if isinstance(think_id, int) and think_id != R.tok.unk_token_id else None

        def token_logits(name, g):
            R.use(name, g["adapter_sha256"])
            p, r = encode(R.tok, model, P[g["prompt_id"]], g["text"])
            out = {}
            if r:
                x = R.span(p, r)
                for fs in F.FSETS:
                    per_l = []
                    for l in layers:
                        with torch.inference_mode():
                            z = enc[fs][0][l](x[l].float())
                            A, b = Ag[fs][l]
                            per_l.append((z.float() @ A + b).cpu().numpy())
                    out[fs] = np.stack(per_l, 1)
                del x
            return p, r, out

        if a.smoke:
            feats = {fs: load_srh(model, SPLIT, fs)[0] for fs in F.FSETS}
            pos = {(str(s), int(q), str(i)): j for j, (s, q, i) in enumerate(zip(feats["raw"]["adapter_sha256"], feats["raw"]["request_seed"], feats["raw"]["generation_id"]))}
            worst = 0.0
            gs = sorted([g for g in gens if g["condition"] == names[0]], key=lambda g: g["generation_id"])[:a.smoke]
            for g in gs:
                _, _, out = token_logits(names[0], g)
                j = pos[(g["adapter_sha256"], int(g["seed"]), g["generation_id"])]
                for fs in F.FSETS:
                    for li, l in enumerate(layers):
                        ref = feats[fs][f"M_l{l}"][j].astype(np.float64) @ lin[fs][l][0] + lin[fs][l][1]
                        worst = max(worst, float(np.abs(out[fs][:, li].mean(0) - ref).max()))
            print(json.dumps({"smoke": model, "answers": len(gs), "max_abs_logit_diff_vs_stored_M": worst}), flush=True)
            del R
            torch.cuda.empty_cache()
            continue
        od = F.ART / f"token_scores/{model}"
        od.mkdir(parents=True, exist_ok=True)
        files, counts = {}, {}
        for name in names:
            gs = sorted([g for g in gens if g["condition"] == name], key=lambda g: g["generation_id"])
            logits = {fs: [] for fs in F.FSETS}
            offsets, ids, think_end, count_ok = [0], [], [], []
            for g in gs:
                p, r, out = token_logits(name, g)
                assert len(p) == g["prompt_tokens"]
                count_ok.append(len(r) == g["completion_tokens"] - (1 if g["finish_reason"] == "stop" else 0))
                offsets.append(offsets[-1] + len(r))
                ids.extend(r)
                think_end.append(r.index(think_id) if think_id is not None and think_id in r else -1)
                for fs in F.FSETS:
                    if r:
                        logits[fs].append(out[fs].astype(np.float16))
            payload = {"offsets": np.asarray(offsets, np.int64), "answer_ids": np.asarray(ids, np.int32), "think_end": np.asarray(think_end, np.int64),
                       "retok_count_match": np.asarray(count_ok, bool), "generation_id": np.asarray([g["generation_id"] for g in gs]),
                       "adapter_sha256": np.asarray([g["adapter_sha256"] for g in gs]), "request_seed": np.asarray([g["seed"] for g in gs], np.int64),
                       "text_sha256": np.asarray([g["text_sha256"] for g in gs]), "prompt_id": np.asarray([g["prompt_id"] for g in gs]),
                       "condition": np.asarray([name] * len(gs))}
            for fs in F.FSETS:
                payload[f"logits_{fs}"] = np.concatenate(logits[fs]) if logits[fs] else np.zeros((0, len(layers), 2), np.float16)
            f = od / f"{name}.npz"
            if f.exists():
                raise SystemExit(f"refusing to overwrite {f}")
            np.savez(f, **payload)
            files[str(f)] = {"sha256": C.sha256_file(f), "answers": len(gs), "tokens": int(offsets[-1]), "bytes": f.stat().st_size}
            counts[name] = {"answers": len(gs), "tokens": int(offsets[-1]), "retok_count_mismatch": int(sum(not c for c in count_ok)),
                            "with_think_end": int(sum(t >= 0 for t in think_end))}
            print(json.dumps({"model": model, "adapter": name, **counts[name], "s": round(time.time() - t0)}), flush=True)
            torch.cuda.empty_cache()
        res.mkdir(parents=True, exist_ok=True)
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"split": SPLIT, "selection": "all SRH test generations of the 12 sft_v1 adapters (Auftrag 006)",
                          "input_ids": "replay.encode: prompt_ids + tokenizer(answer text, add_special_tokens=False) (canonical re-tokenization)",
                          "retokenized": True, "layers": layers, "feature_sets": list(F.FSETS), "heads": {fs: head_order(fs) for fs in F.FSETS},
                          "token_logit": "z_t @ a + b, (a, b) = common_019.linear_form(009 pipeline)", "dtype_stored": "float16",
                          "think_token_id": think_id, "normalization": NORMALIZATION, "batch_size": 1, "tf32": False},
               "seeds": None, "inputs": {str(gpath): C.sha256_file(gpath)}, "heads": head_meta,
               "model": R.model_info, "adapters": R.adapters, "sae": {fs: enc[fs][1] for fs in F.FSETS}, "labels": None,
               "outputs": files, "counts": counts,
               "retok_count_match_share": float(1 - sum(c["retok_count_mismatch"] for c in counts.values()) / sum(c["answers"] for c in counts.values())),
               "gpu_seconds": round(time.time() - t0, 1), "artifacts_root": str(ART_ROOT),
               "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1))
        del R
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
