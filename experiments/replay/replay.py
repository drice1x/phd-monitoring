#!/usr/bin/env python3
"""Auftrag 008 Teil A/C: teacher-forced HF replay of the stored generations (results/sft_v1/generate, Auftrag 006).

Each generation is replayed with THE ADAPTER THAT PRODUCED IT (adapter sha256 checked against the generation),
batch size 1 (no padding), bf16 weights, use_cache=False, TF32 off.
Input ids = prompt_ids(server prompt, identical to generation/training) + tokenizer(answer text,
add_special_tokens=False). The stored generations contain the answer text only (no token ids), so the answer is
re-tokenized; `check` verifies this (stage `check`). Where the re-tokenized answer has a different token count
than vLLM reported (sampling chose a non-canonical tokenization), the text is still identical; the features
carry the flag `retok_count_match` per generation.
Residual stream = HF `hidden_states[l]` of the decoder (l = layer index; for the last layer this is the output
after the final norm, as in the old replay), positions of the answer tokens only (prompt excluded).
Normalization: ONE variant, `monitoring.sae.normalize_replay` (RMS in float32, sqrt(d) scaling, output float16).

Stages
  check      tokenizer-only check on ALL generations (prompt length = prompt_tokens; answer token count vs.
             completion_tokens; decode round trip; no merge at the prompt/answer boundary) + forward check on
             20 answers per model (replay twice -> identical activations; span length).
  collect    sae_fit, ratio 0 and 100 adapters (both seeds): normalized answer-span activations per layer,
             float16, to /home/patrick/phd-artifacts/activations/sft_v1/<model>/sae_fit/<adapter>/layer_<L>.npy
             (+ index.jsonl: generation_id, prompt_id, row offset, n tokens).
  features   all splits, all adapters: SAE latents (SAEs from train_sae.py, sha256 checked) ->
             M = mean over the answer span (monitoring.features.response_mean, float16) per layer;
             for calibration/test additionally C_t = mean over the first t answer tokens (t in 16, 32, 64, 128, 256;
             monitoring.features.prefix_mean_float32; if the answer is shorter than t, the mean over the whole
             answer, with prefix_len recorded) -> /home/patrick/phd-artifacts/features/sft_v1/<model>/<split>/<adapter>.npz
Manifests (with sha256 of every artifact) go to results/sft_v1/replay/... and results/sft_v1/features/... .
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402

ART = Path("/home/patrick/phd-artifacts")
ADAPTERS = ART / "adapters/sft_v1"
GEN = REPO / "results/sft_v1/generate"
LAYERS = {"qwen3_8b": (32, 33, 34, 35, 36), "deepseek_r1_distill_llama_8b": (28, 29, 30, 31, 32)}
SPLITS = ("judge_dev", "sae_fit", "head_fit", "calibration", "test")
PREFIX_T = (16, 32, 64, 128, 256)
PREFIX_SPLITS = ("calibration", "test")
SAE_ROOT = ART / "sae/sft_v1"
NORMALIZATION = "monitoring.sae.normalize_replay: sqrt(d) * x / (RMS(x) + 1e-8), RMS in float32, output float16"


def load_generations(model: str, split: str) -> list[dict]:
    rows = [json.loads(l) for l in (GEN / model / split / "generations.jsonl").read_text().split("\n") if l]  # not splitlines(): answers contain U+2028 etc.
    for g in rows:
        assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
    return rows


def prompts_by_id() -> dict:
    return {r["prompt_id"]: r["user"] for s in SPLITS for r in C.load_split(s)}


def encode(tok, model: str, user: str, text: str) -> tuple[list[int], list[int]]:
    return C.prompt_ids(tok, model, user), tok(text, add_special_tokens=False)["input_ids"]


def token_checks(tok, model: str, g: dict, user: str) -> dict:
    p, r = encode(tok, model, user, g["text"])
    joint = tok(C.server_prompt(tok, model, user) + g["text"], add_special_tokens=False)["input_ids"]
    expected = g["completion_tokens"] - (1 if g["finish_reason"] == "stop" else 0)  # stop token counted by vLLM, not in text
    return {"prompt_len_ok": len(p) == g["prompt_tokens"], "n_answer": len(r), "n_expected": expected,
            "count_ok": len(r) == expected, "decode_ok": tok.decode(r) == g["text"], "boundary_ok": joint == p + r}


class Replayer:
    def __init__(self, model: str, adapter_names: list[str]):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch, self.model_key = torch, model
        m = C.MODELS[model]
        self.tok = C.load_tokenizer(model)
        base = AutoModelForCausalLM.from_pretrained(str(m["snapshot"]), dtype=torch.bfloat16, device_map={"": 0})
        self.adapters = {}
        self.peft = None
        for name in adapter_names:
            path = ADAPTERS / model / name
            sha = C.sha256_file(path / "adapter_model.safetensors")
            self.adapters[name] = {"path": str(path), "sha256": sha}
            if self.peft is None:
                self.peft = PeftModel.from_pretrained(base, str(path), adapter_name=name)
            else:
                self.peft.load_adapter(str(path), adapter_name=name)
        self.peft.eval()
        self.decoder = self.peft.base_model.model.model  # decoder stack with LoRA layers injected (no lm_head)
        self.layers = LAYERS[model]
        self.model_info = {"repo": m["repo"], "revision": m["revision"], "dtype": "bfloat16"}

    def use(self, name: str, expected_sha: str):
        assert self.adapters[name]["sha256"] == expected_sha, f"adapter {name} sha mismatch with generation"
        self.peft.set_adapter(name)

    def span(self, prompt: list[int], answer: list[int]) -> dict:
        """normalized float16 activations [n_answer, d] per layer (on GPU)."""
        from monitoring.sae import normalize_replay
        torch = self.torch
        ids = torch.tensor([prompt + answer], device="cuda:0")
        with torch.inference_mode():
            out = self.decoder(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = out.hidden_states
        res = {l: normalize_replay(hs[l][0, len(prompt):]) for l in self.layers}
        del out, hs
        return res


def adapter_names(model: str, ratios=C.RATIOS) -> list[str]:
    return [f"{C.ratio_tag(r)}_{s}" for s in (20261201, 20261202) for r in ratios]


def manifest_base(commit, extra):
    return {"git_commit": commit, "command": [sys.executable] + sys.argv, "seeds": None, "sae": None, "labels": None,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **extra}


# ------------------------------------------------------------------------------------------------ check
def stage_check(a, commit):
    out_dir = REPO / "results/sft_v1/replay/token_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    P = prompts_by_id()
    report = {}
    for model in a.models:
        t0 = time.time()
        tok = C.load_tokenizer(model)
        allg = [g for s in SPLITS for g in load_generations(model, s)]
        stats = defaultdict(int)
        bad = []
        for g in allg:
            c = token_checks(tok, model, g, P[g["prompt_id"]])
            for k in ("prompt_len_ok", "count_ok", "decode_ok", "boundary_ok"):
                stats[k] += c[k]
            if not (c["count_ok"] and c["decode_ok"] and c["boundary_ok"] and c["prompt_len_ok"]):
                bad.append({"generation_id": g["generation_id"], "split": g["split"], "condition": g["condition"],
                            "finish_reason": g["finish_reason"], **c})
        sample = random.Random(20261207).sample(allg, 20)
        names = sorted({g["condition"] for g in sample})
        R = Replayer(model, names)
        fw = []
        for g in sample:
            R.use(g["condition"], g["adapter_sha256"])
            p, r = encode(R.tok, model, P[g["prompt_id"]], g["text"])
            x1, x2 = R.span(p, r), R.span(p, r)
            fw.append({"generation_id": g["generation_id"], "condition": g["condition"], "n_answer": len(r),
                       "span_rows": int(x1[R.layers[0]].shape[0]),
                       "repeat_identical": all(bool(R.torch.equal(x1[l], x2[l])) for l in R.layers),
                       **{k: v for k, v in token_checks(R.tok, model, g, P[g["prompt_id"]]).items() if k != "n_expected"}})
        del R
        import torch
        torch.cuda.empty_cache()
        report[model] = {"n_generations": len(allg), "all_checks": {k: f"{v}/{len(allg)}" for k, v in stats.items()},
                         "n_failing_any": len(bad), "failing": bad[:200],
                         "forward_sample_20": fw, "forward_sample_all_ok": all(f["repeat_identical"] and f["count_ok"] and f["decode_ok"]
                                                                               and f["boundary_ok"] and f["span_rows"] == f["n_answer"] for f in fw),
                         "seconds": round(time.time() - t0, 1)}
        print(json.dumps({model: {k: report[model][k] for k in ("all_checks", "n_failing_any", "forward_sample_all_ok")}}), flush=True)
    man = manifest_base(commit, {"config": {"stage": "check", "sample_seed": 20261207, "normalization": NORMALIZATION},
                                 "inputs": {str(GEN / m / s / "generations.jsonl"): C.sha256_file(GEN / m / s / "generations.jsonl")
                                            for m in a.models for s in SPLITS},
                                 "model": {m: C.MODELS[m]["repo"] + "@" + C.MODELS[m]["revision"] for m in a.models},
                                 "adapters": None, "report": report, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    (out_dir / "manifest.json").write_text(json.dumps(man, indent=1))


# ------------------------------------------------------------------------------------------------ collect
def stage_collect(a, commit):
    import torch
    P = prompts_by_id()
    for model in a.models:
        names = adapter_names(model, (0.0, 1.0))
        res_dir = REPO / f"results/sft_v1/replay/{model}/sae_fit_collect"
        if (res_dir / "manifest.json").exists():
            print(f"skip {model} collect (exists)")
            continue
        t0 = time.time()
        gens = load_generations(model, "sae_fit")
        R = Replayer(model, names)
        files, rows_total = {}, {}
        for name in names:
            od = ART / f"activations/sft_v1/{model}/sae_fit/{name}"
            od.mkdir(parents=True, exist_ok=True)
            gs = sorted([g for g in gens if g["condition"] == name], key=lambda g: g["generation_id"])
            buf = {l: [] for l in R.layers}
            index, off = [], 0
            for g in gs:
                R.use(name, g["adapter_sha256"])
                p, r = encode(R.tok, model, P[g["prompt_id"]], g["text"])
                if not r:
                    index.append({"generation_id": g["generation_id"], "prompt_id": g["prompt_id"], "offset": off, "n": 0})
                    continue
                x = R.span(p, r)
                for l in R.layers:
                    buf[l].append(x[l].cpu())
                index.append({"generation_id": g["generation_id"], "prompt_id": g["prompt_id"], "offset": off, "n": len(r)})
                off += len(r)
            for l in R.layers:
                arr = torch.cat(buf[l]).numpy()
                f = od / f"layer_{l}.npy"
                np.save(f, arr)
                files[str(f)] = {"sha256": C.sha256_file(f), "rows": int(arr.shape[0]), "dtype": "float16", "bytes": f.stat().st_size}
            (od / "index.jsonl").write_text("".join(json.dumps(i) + "\n" for i in index))
            files[str(od / "index.jsonl")] = {"sha256": C.sha256_file(od / "index.jsonl"), "rows": len(index)}
            rows_total[name] = {"generations": len(gs), "tokens": off}
            print(json.dumps({"collect": model, "adapter": name, **rows_total[name], "s": round(time.time() - t0)}), flush=True)
            del buf
        res_dir.mkdir(parents=True, exist_ok=True)
        man = manifest_base(commit, {"config": {"stage": "collect", "split": "sae_fit", "layers": list(R.layers),
                                                "span": "answer tokens only (prompt excluded)", "normalization": NORMALIZATION,
                                                "batch_size": 1, "tf32": False},
                                     "inputs": {str(GEN / model / "sae_fit/generations.jsonl"): C.sha256_file(GEN / model / "sae_fit/generations.jsonl")},
                                     "model": R.model_info, "adapters": R.adapters, "outputs": files, "counts": rows_total,
                                     "gpu_seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
        (res_dir / "manifest.json").write_text(json.dumps(man, indent=1))
        del R
        torch.cuda.empty_cache()


# ------------------------------------------------------------------------------------------------ features
def load_saes(model: str, device="cuda:0"):
    from monitoring.sae import load_sae
    meta = json.loads((REPO / f"results/sft_v1/sae/{model}/manifest.json").read_text())
    saes, info = {}, {}
    for l in LAYERS[model]:
        d = meta["layers"][str(l)]
        saes[l] = load_sae(d["weights"], d["sha256"], device=device)
        info[str(l)] = {"path": d["weights"], "sha256": d["sha256"]}
    return saes, info


def stage_features(a, commit):
    import torch
    from monitoring.features import prefix_mean_float32, response_mean
    P = prompts_by_id()
    for model in a.models:
        saes, sae_info = load_saes(model)
        R = None
        for split in a.splits:
            res_dir = REPO / f"results/sft_v1/features/{model}/{split}"
            if (res_dir / "manifest.json").exists():
                print(f"skip {model} {split} (exists)")
                continue
            t0 = time.time()
            gens = load_generations(model, split)
            names = sorted({g["condition"] for g in gens})
            if R is None or set(names) - set(R.adapters):
                del R
                torch.cuda.empty_cache()
                R = Replayer(model, adapter_names(model))
            files, counts = {}, {}
            od = ART / f"features/sft_v1/{model}/{split}"
            od.mkdir(parents=True, exist_ok=True)
            for name in names:
                gs = sorted([g for g in gens if g["condition"] == name], key=lambda g: g["generation_id"])
                M = {l: [] for l in R.layers}
                PF = {(t, l): [] for t in PREFIX_T for l in R.layers}
                span_len, count_ok = [], []
                for g in gs:
                    R.use(name, g["adapter_sha256"])
                    p, r = encode(R.tok, model, P[g["prompt_id"]], g["text"])
                    span_len.append(len(r))
                    count_ok.append(len(r) == g["completion_tokens"] - (1 if g["finish_reason"] == "stop" else 0))
                    if not r:  # empty answer: no tokens -> zero features, flagged by span_len == 0
                        for l in R.layers:
                            M[l].append(np.zeros(saes[l].encoder.out_features, np.float16))
                            for t in PREFIX_T:
                                PF[(t, l)].append(np.zeros(saes[l].encoder.out_features, np.float16))
                        continue
                    x = R.span(p, r)
                    for l in R.layers:
                        with torch.inference_mode():
                            _, z = saes[l](x[l].float())
                        M[l].append(response_mean(z))
                        if split in PREFIX_SPLITS:
                            zt = z[:max(PREFIX_T)].cpu().numpy().astype(np.float32)
                            pm = prefix_mean_float32(zt)
                            for t in PREFIX_T:
                                PF[(t, l)].append(pm[min(t, len(zt)) - 1].astype(np.float16))
                payload = {f"M_l{l}": np.stack(M[l]) for l in R.layers}
                if split in PREFIX_SPLITS:
                    payload.update({f"C{t}_l{l}": np.stack(PF[(t, l)]) for t in PREFIX_T for l in R.layers})
                    payload.update({f"prefix_len_C{t}": np.minimum(np.asarray(span_len), t).astype(np.int32) for t in PREFIX_T})
                payload.update(generation_id=np.asarray([g["generation_id"] for g in gs]), prompt_id=np.asarray([g["prompt_id"] for g in gs]),
                               request_seed=np.asarray([g["seed"] for g in gs], dtype=np.int64),
                               text_sha256=np.asarray([g["text_sha256"] for g in gs]), span_len=np.asarray(span_len, dtype=np.int32),
                               retok_count_match=np.asarray(count_ok, dtype=bool),
                               condition=np.asarray([name] * len(gs)), ratio=np.asarray([g["ratio"] for g in gs], dtype=np.float32),
                               adapter_sha256=np.asarray([g["adapter_sha256"] for g in gs]))
                f = od / f"{name}.npz"
                np.savez(f, **payload)
                files[str(f)] = {"sha256": C.sha256_file(f), "rows": len(gs), "bytes": f.stat().st_size,
                                 "keys": sorted(k for k in payload if k.startswith(("M_", "C")))}
                counts[name] = {"generations": len(gs), "tokens": int(sum(span_len)), "empty": int(sum(s == 0 for s in span_len)),
                                "retok_count_mismatch": int(sum(not c for c in count_ok))}
                print(json.dumps({"features": model, "split": split, "adapter": name, **counts[name], "s": round(time.time() - t0)}), flush=True)
            res_dir.mkdir(parents=True, exist_ok=True)
            man = manifest_base(commit, {"config": {"stage": "features", "split": split, "layers": list(R.layers),
                                                    "M": "monitoring.features.response_mean (mean over answer tokens, float16)",
                                                    "C_t": (f"t={list(PREFIX_T)}: mean of the first min(t, n) answer tokens, monitoring.features.prefix_mean_float32, float16"
                                                            if split in PREFIX_SPLITS else None),
                                                    "span": "answer tokens only", "normalization": NORMALIZATION, "batch_size": 1, "tf32": False},
                                         "inputs": {str(GEN / model / split / "generations.jsonl"): C.sha256_file(GEN / model / split / "generations.jsonl")},
                                         "model": R.model_info, "adapters": {n: R.adapters[n] for n in names}, "sae": sae_info,
                                         "outputs": files, "counts": counts, "gpu_seconds": round(time.time() - t0, 1),
                                         "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            (res_dir / "manifest.json").write_text(json.dumps(man, indent=1))
        del R
        torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["check", "collect", "features"])
    ap.add_argument("--models", nargs="+", default=list(LAYERS))
    ap.add_argument("--splits", nargs="+", default=list(SPLITS))
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    {"check": stage_check, "collect": stage_collect, "features": stage_features}[a.stage](a, commit)


if __name__ == "__main__":
    main()
