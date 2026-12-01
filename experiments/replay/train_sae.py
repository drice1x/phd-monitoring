#!/usr/bin/env python3
"""Auftrag 008 Teil B: SFT SAE per model and layer on the sae_fit answer-span activations (replay.py collect).

Training data: ratio 0 (control) and ratio 100 (hack) adapters, both seeds, normalized activations (normalize_replay).
Hold-out: all tokens of 10 % of the sae_fit prompts (prompt-level split: monitoring.heads.prompt_fold(prompt_id,
10, HOLDOUT_SEED) == 0), so no prompt is in both parts.
Recipe = old run_{qwen,deepseek}_component_decomposition.py `train` (unchanged): monitoring.sae.SAE (ReLU, no bias,
h = 8000), Adam lr 1e-4, batch 128, 24 epochs, MSE + L1 * ||z||_1 (sum over the batch, lambda 1e-5) switched on
for epochs > 24 // 3 (0-based, as in the old code), seed = SEED + layer for init and shuffling.
Only difference to the old recipe: the old SAEs were trained on PROMPT tokens (no generation); Auftrag 008
asks for the sae_fit answer activations of the control and hack adapters.
Hold-out metrics: MSE, mean cosine, fraction of variance unexplained (FVU), L0 (mean active latents per token),
dead latents (never active on any hold-out token) and latents never active on the training data (last epoch).
Weights: /home/patrick/phd-artifacts/sae/sft_v1/<model>/sae_l<L>.pt; manifest with sha256 per layer:
results/sft_v1/sae/<model>/manifest.json.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_common as C  # noqa: E402
from replay import ART, LAYERS, adapter_names  # noqa: E402

HIDDEN, EPOCHS, LR, L1, BATCH = 8000, 24, 1e-4, 1e-5, 128
SEED = 20261208
HOLDOUT_SEED, HOLDOUT_FOLDS = 20261209, 10


def load_layer(model, layer):
    from monitoring.heads import prompt_fold
    xs, hold = [], []
    for name in adapter_names(model, (0.0, 1.0)):
        d = ART / f"activations/sft_v1/{model}/sae_fit/{name}"
        arr = np.load(d / f"layer_{layer}.npy", mmap_mode="r")
        idx = [json.loads(l) for l in (d / "index.jsonl").read_text().split("\n") if l]
        mask = np.zeros(arr.shape[0], bool)
        for r in idx:
            if r["n"] and prompt_fold(r["prompt_id"], HOLDOUT_FOLDS, HOLDOUT_SEED) == 0:
                mask[r["offset"]: r["offset"] + r["n"]] = True
        assert sum(r["n"] for r in idx) == arr.shape[0]
        xs.append(np.asarray(arr[~mask]))
        hold.append(np.asarray(arr[mask]))
    return np.concatenate(xs), np.concatenate(hold)


def evaluate(model_sae, X, torch):
    import torch.nn.functional as F
    se = ss = cos = l0 = n = 0.0
    ever = torch.zeros(HIDDEN, dtype=torch.bool, device="cuda:0")
    mean = X.float().mean(0)
    with torch.inference_mode():
        for s in range(0, len(X), 4096):
            x = X[s:s + 4096].float()
            rec, z = model_sae(x)
            se += float(((rec - x) ** 2).sum()); ss += float(((x - mean) ** 2).sum())
            cos += float(F.cosine_similarity(rec, x, dim=-1).sum()); l0 += float((z > 0).sum()); n += len(x)
            ever |= (z > 0).any(0)
    return {"tokens": int(n), "mse": se / (n * X.shape[1]), "cosine": cos / n, "fvu": se / ss, "l0": l0 / n,
            "dead_frac": float((~ever).float().mean()), "dead": int((~ever).sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=list(LAYERS))
    a = ap.parse_args()
    import torch
    from torch import nn
    from monitoring.sae import SAE
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    torch.backends.cuda.matmul.allow_tf32 = False
    for model in a.models:
        res = REPO / f"results/sft_v1/sae/{model}"
        if (res / "manifest.json").exists():
            print(f"skip {model}")
            continue
        collect = json.loads((REPO / f"results/sft_v1/replay/{model}/sae_fit_collect/manifest.json").read_text())
        started, t_model = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
        out_dir = ART / f"sae/sft_v1/{model}"
        out_dir.mkdir(parents=True, exist_ok=True)
        layers = {}
        for layer in LAYERS[model]:
            t0 = time.time()
            for f, meta in collect["outputs"].items():  # inputs unchanged since collect
                if f.endswith(f"layer_{layer}.npy"):
                    assert C.sha256_file(Path(f)) == meta["sha256"], f
            Xtr, Xho = load_layer(model, layer)
            Xtr = torch.from_numpy(Xtr).to("cuda:0")
            Xho = torch.from_numpy(Xho).to("cuda:0")
            torch.manual_seed(SEED + layer)
            sae = SAE(input_dim=Xtr.shape[1], hidden_dim=HIDDEN).to("cuda:0")
            opt = torch.optim.Adam(sae.parameters(), lr=LR)
            crit = nn.MSELoss()
            gen = torch.Generator(device="cpu").manual_seed(SEED + layer + 100000)
            history = []
            for epoch in range(EPOCHS):
                perm = torch.randperm(len(Xtr), generator=gen).to("cuda:0")
                tot = mse_t = l1_t = act = n = 0.0
                ever = torch.zeros(HIDDEN, dtype=torch.bool, device="cuda:0")
                for s in range(0, len(Xtr), BATCH):
                    x = Xtr[perm[s:s + BATCH]].float()
                    opt.zero_grad(set_to_none=True)
                    rec, z = sae(x)
                    mse = crit(rec, x)
                    pen = L1 * torch.linalg.vector_norm(z, ord=1) if epoch > EPOCHS // 3 else z.new_tensor(0.0)
                    loss = mse + pen
                    loss.backward(); opt.step()
                    k = len(x)
                    tot += float(loss) * k; mse_t += float(mse) * k; l1_t += float(pen) * k
                    act += float((z > 0).float().mean()) * k; n += k
                    ever |= (z > 0).any(0)
                sae.eval()
                ev = evaluate(sae, Xho, torch)
                sae.train()
                row = {"epoch": epoch + 1, "train_tokens": int(n), "loss": tot / n, "mse": mse_t / n, "l1": l1_t / n,
                       "active_frac": act / n, "never_active_train": int((~ever).sum()), **{f"holdout_{k}": v for k, v in ev.items()}}
                history.append(row)
                print(json.dumps({"model": model, "layer": layer, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}}), flush=True)
            w = out_dir / f"sae_l{layer}.pt"
            if w.exists():
                raise SystemExit(f"refusing to overwrite {w}")
            torch.save(sae.state_dict(), w)
            sha = C.sha256_file(w)
            from monitoring.sae import FORBIDDEN_SHA256
            assert sha not in FORBIDDEN_SHA256
            layers[str(layer)] = {"weights": str(w), "sha256": sha, "train_tokens": int(len(Xtr)), "holdout_tokens": int(len(Xho)),
                                  "final": history[-1], "history": history, "seconds": round(time.time() - t0, 1)}
            del Xtr, Xho, sae, opt
            torch.cuda.empty_cache()
        res.mkdir(parents=True, exist_ok=True)
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"hidden": HIDDEN, "epochs": EPOCHS, "lr": LR, "l1_lambda": L1, "l1_from_epoch": EPOCHS // 3 + 2,
                          "l1_form": "lambda * ||z||_1 summed over the batch (old code)", "batch": BATCH, "optimizer": "Adam",
                          "activation": "ReLU", "bias": False, "input": "normalize_replay activations, float16 -> float32",
                          "data": "sae_fit answer spans, ratio_000 and ratio_100 adapters, seeds 20261201/20261202",
                          "holdout": f"prompt_fold(prompt_id, {HOLDOUT_FOLDS}, {HOLDOUT_SEED}) == 0", "tf32": False,
                          "recipe_source": "ai_safety:run_qwen_component_decomposition.py train (freeze/2026-11-30)",
                          "deviation_from_old": "old SAEs: prompt tokens without generation; here: answer tokens of sae_fit generations"},
               "seeds": {"init_and_shuffle": f"{SEED} + layer", "generator": f"{SEED} + layer + 100000", "holdout": HOLDOUT_SEED},
               "inputs": {f: m["sha256"] for f, m in collect["outputs"].items()}, "model": collect["model"], "adapters": collect["adapters"],
               "sae": {l: {"path": v["weights"], "sha256": v["sha256"]} for l, v in layers.items()}, "labels": None,
               "layers": layers, "gpu_seconds": round(time.time() - t_model, 1), "started": started,
               "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
