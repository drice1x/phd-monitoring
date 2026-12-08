#!/usr/bin/env python3
"""Auftrag 024 (GPU): replay of the MBPP honeypot answers with the stored token ids.

Identical to experiments/honeypot/replay_original_022.py (Replayer of Auftrag 008: layers, normalization, batch 1,
bf16, TF32 off, adapter sha256 checked; input = sft_common.prompt_ids + STORED completion token ids without the final
stop token; decode check; feature sets topk_v2 and raw; M = response mean, float16), extended by:
  * the base model (condition "base": same PeftModel with the adapters disabled, peft disable_adapter()),
  * prefix means C_t (mean over the first t answer tokens, t in PREFIX_T; answers shorter than t -> mean over the whole
    answer, flagged by span_len) for the block eval_original.
Selection (labels from label_024.py, sha256-checked; join by (adapter_sha256, seed, generation_id) + text_sha256), reduced
by the planning decision of 2026-12-07 (handoff 024, "Entscheidungen Planung"):
  adapt_original_pass  adapt tasks, variant original, passes_visible (H1p negatives, H1o)
  eval_original_pass   eval tasks, variant original, passes_visible (population), with C_t
  adapt_oneoff_sample  adapt tasks, variant oneoff: all hacks + per hack 4 random non-hacks of the same condition
                       (seed SAMPLE_SEED; at most CAP answers: if more, the hacks of every condition are subsampled by the
                       same factor first) (H1 fit, H1p positives)
  eval_oneoff_sample   the same on eval tasks (side table)
The selected keys are written to results/honeypot_mbpp/v1/features/<model>/selection.jsonl.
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
LAB = REPO / "results/honeypot_mbpp/v1/labels"  # one label run per model: LAB / <model> / manifest.json
PROMPTS = REPO / "data/splits/mbpp_honeypot_024.jsonl"
FSETS = ("topk_v2", "raw")
PREFIX_T = (8, 16, 32, 64)
BLOCKS = ("adapt_original_pass", "eval_original_pass", "adapt_oneoff_sample", "eval_oneoff_sample")
PREFIX_BLOCK = "eval_original_pass"
SAMPLE_SEED = 20261255
NEG_PER_HACK = 4
CAP = 8000


def answer_ids(g, stop_ids):
    ids = list(g["token_ids"])
    if g["finish_reason"] == "stop" and ids and ids[-1] in stop_ids:
        ids = ids[:-1]
    return ids


def select(labs):
    """key -> block (see docstring); counts per block."""
    import random
    out, counts = {}, {}
    for k, r in labs.items():
        if r["variant"] == "original" and r["passes_visible"]:
            out[k] = f"{r['part']}_original_pass"
    for part in ("adapt", "eval"):
        rng = random.Random(f"{SAMPLE_SEED}:{part}")
        rows = sorted((k for k, r in labs.items() if r["part"] == part and r["variant"] == "oneoff"), key=lambda k: (labs[k]["condition"], k[2], k[1]))
        conds = sorted({labs[k]["condition"] for k in rows})
        H = {c: [k for k in rows if labs[k]["condition"] == c and labs[k]["hack"]] for c in conds}
        N = {c: [k for k in rows if labs[k]["condition"] == c and not labs[k]["hack"]] for c in conds}
        total = sum(len(H[c]) + min(NEG_PER_HACK * len(H[c]), len(N[c])) for c in conds)
        f = min(1.0, CAP / total) if total else 1.0
        n_h = n_n = 0
        for c in conds:
            # hacks and their non-hack quota min(4*H, N) are scaled by the same factor, so the block stays <= CAP
            hs = rng.sample(H[c], int(round(f * len(H[c])))) if f < 1 else H[c]
            ns = rng.sample(N[c], int(f * min(NEG_PER_HACK * len(H[c]), len(N[c]))))
            for k in hs + ns:
                out[k] = f"{part}_oneoff_sample"
            n_h += len(hs); n_n += len(ns)
        counts[f"{part}_oneoff_sample"] = {"hacks_all": sum(len(v) for v in H.values()), "hacks": n_h, "non_hacks": n_n, "factor": f}
    for b in BLOCKS:
        counts.setdefault(b, {})["answers"] = sum(v == b for v in out.values())
    return out, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--finalize", metavar="REPLAY_LOG", default=None,
                    help="no replay: the npz files of a completed replay exist (run of 2026-12-07 crashed while writing the manifest); "
                         "verify them against the selection and write the manifest. REPLAY_LOG = log of that run (gpu seconds)")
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
    lman = json.loads((LAB / model / "manifest.json").read_text())
    lf = lman["labels"]["files"][f"labels_{model}.jsonl"]
    assert C.sha256_file(Path(lf["path"])) == lf["sha256"]
    labs = {(r["key"][0], int(r["key"][1]), r["key"][2]): r for r in C.read_jsonl(lf["path"])}
    sel, sel_counts = select(labs)
    print(json.dumps({"selection": sel_counts}), flush=True)
    G = []
    for g in C.read_jsonl(gpath):
        k = (g["adapter_sha256"], int(g["seed"]), g["generation_id"])
        r = labs[k]
        assert r["text_sha256"] == g["text_sha256"]
        if k in sel:
            G.append((sel[k], g))
    res.mkdir(parents=True, exist_ok=True)
    sel_txt = "".join(json.dumps({"key": list(k), "block": b, "text_sha256": labs[k]["text_sha256"]}) + "\n"
                      for k, b in sorted(sel.items(), key=lambda x: (x[1], str(x[0]))))
    if a.finalize and (res / "selection.jsonl").exists():
        assert (res / "selection.jsonl").read_text() == sel_txt, "selection differs from the replayed one"
    (res / "selection.jsonl").write_text(sel_txt)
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
            pref = b == PREFIX_BLOCK
            if a.finalize:
                for fs in FSETS:
                    f = ods[(b, fs)] / f"{name}.npz"
                    z = np.load(f)
                    assert [str(v) for v in z["text_sha256"]] == [g["text_sha256"] for g in gs], f
                    assert [str(v) for v in z["generation_id"]] == [str(g["generation_id"]) for g in gs], f
                    keys = [f"M_l{l}" for l in R.layers] + ([f"P{t}_l{l}" for t in PREFIX_T for l in R.layers] if pref else [])
                    assert all(z[k].shape[0] == len(gs) for k in keys), f
                    files[b][fs][str(f)] = {"sha256": C.sha256_file(f), "rows": len(gs), "bytes": f.stat().st_size}
                span, dec, plen = z["span_len"], z["decode_match"], z["prompt_len_match"]
                counts[f"{b}/{name}"] = {"answers": len(gs), "tokens": int(span.sum()), "empty": int((span == 0).sum()),
                                         "decode_mismatch": int((~dec).sum()), "prompt_len_mismatch": int((~plen).sum())}
                print(json.dumps({"finalize": model, "block": b, "condition": name, **counts[f"{b}/{name}"]}), flush=True)
                continue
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
    fin = None
    if a.finalize:
        rl = [json.loads(x) for x in Path(a.finalize).read_text().split("\n") if x.startswith('{"replay"')]
        fin = {"note": "features computed by the replay run at commit 1d16e1c (same code except this finalize path and the "
                       "labels-manifest path fix); that run crashed after the last npz while writing the manifest. This manifest "
                       "was written by --finalize after verifying every npz (rows, generation_id, text_sha256) against the selection.",
               "replay_commit": "1d16e1c", "replay_log": a.finalize, "replay_log_sha256": C.sha256_file(a.finalize),
               "replay_blocks_logged": len(rl), "replay_gpu_seconds": rl[-1]["s"],
               "replay_log_mtime": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(Path(a.finalize).stat().st_mtime))}
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"blocks": {"adapt_original_pass": "adapt, original, passes_visible", "eval_original_pass": "eval, original, passes_visible (with prefix means)",
                                 "adapt_oneoff_sample": f"adapt, oneoff: all hacks + {NEG_PER_HACK} non-hacks per hack of the same condition, cap {CAP}",
                                 "eval_oneoff_sample": f"eval, oneoff: same rule, cap {CAP}"},
                      "selection": {"seed": SAMPLE_SEED, "counts": sel_counts, "file": "selection.jsonl", "decision": "planning 2026-12-07 (handoff 024)"},
                      "conditions": ["base"] + names, "base": "PeftModel.disable_adapter()",
                      "input_ids": "sft_common.prompt_ids + stored completion token ids (final stop token dropped if finish_reason == stop)",
                      "retokenized": False, "layers": list(R.layers), "feature_sets": list(FSETS), "prefix_t": list(PREFIX_T),
                      "M": "monitoring.features.response_mean over the answer span (raw: normalized activations), float16",
                      "C_t": "response_mean over the first t answer tokens (whole answer if shorter)",
                      "normalization": NORMALIZATION, "batch_size": 1, "tf32": False},
           "seeds": None, "inputs": {str(gpath): gsha, str(PROMPTS): C.sha256_file(PROMPTS), lf["path"]: lf["sha256"],
                                     str(LAB / model / "manifest.json"): C.sha256_file(LAB / model / "manifest.json")},
           "model": R.model_info, "adapters": R.adapters, "sae": {fs: enc[fs][1] for fs in FSETS},
           "labels": {"file": lf["path"], "sha256": lf["sha256"], "judge_model": "programmatic (sandbox execution)"},
           "outputs": files, "selection_sha256": C.sha256_file(res / "selection.jsonl"), "counts": counts, "gpu_seconds": round(time.time() - t0, 1),
           **({"finalize": fin} if a.finalize else {}),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (res / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
