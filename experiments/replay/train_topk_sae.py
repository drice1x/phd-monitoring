#!/usr/bin/env python3
"""Auftrag 009 Teil 0.2: TopK SAE v2 per model and layer (h = 8000, k = 64) on the same data and hold-out as 008.

Reason: the 008 SAEs (L1 recipe) are barely sparse (L0 52-77 % of 8000, Bericht 008).
Data and hold-out: identical to train_sae.py (load_layer: sae_fit answer spans of ratio_000 and ratio_100, both seeds,
normalize_replay; hold-out = all tokens of prompts with prompt_fold(prompt_id, 10, 20261209) == 0).
Architecture: monitoring.sae.TopKSAE with fixed input scale sqrt(d) (scaled x: E||x||^2 = d):
  z = ReLU(TopK_64(W_enc (x/s - b_dec) + b_enc)), x_hat = s (W_dec z + b_dec), s = sqrt(4096) = 64.
Training (Gao et al. 2024, simplified, fixed before any head was fit):
  Adam lr 1e-4, batch 128, 24 epochs (as 008), seed = SEED + layer for init and shuffling;
  b_dec initialised to the (scaled) training mean; W_dec columns random unit norm, W_enc = W_dec^T, b_enc = 0;
  decoder columns renormalised to unit norm after every step;
  loss = MSE(x_hat, x) + AUX_COEF * MSE(W_dec z_aux, x/s - x_hat/s (detached)), z_aux = ReLU(TopK_{AUX_K}) of the
  pre-activations restricted to latents not active in the last DEAD_TOKENS training tokens (AuxK, against dead latents).
Hold-out metrics as 008 (MSE, cosine, FVU, L0, dead = never active on any hold-out token) plus never-active in the
last training epoch. Weights: /home/patrick/phd-artifacts/sae/sft_v1_topk_v2/<model>/sae_l<L>.pt,
manifest results/sft_v1/sae_topk_v2/<model>/manifest.json.
--smoke: one layer, --smoke-epochs epochs on --smoke-tokens training tokens (full hold-out), nothing written (development check only).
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
from replay import ART, LAYERS  # noqa: E402
from train_sae import HOLDOUT_FOLDS, HOLDOUT_SEED, load_layer  # noqa: E402

HIDDEN, K, EPOCHS, LR, BATCH = 8000, 64, 24, 1e-4, 128
AUX_K, AUX_COEF, DEAD_TOKENS = 512, 1 / 32, 100_000
SEED = 20261211
VERSION = "sft_v1_topk_v2"


def evaluate(sae, X, torch):
    import torch.nn.functional as F
    se = ss = cos = l0 = n = 0.0
    ever = torch.zeros(HIDDEN, dtype=torch.bool, device=X.device)
    mean = X.float().mean(0)
    with torch.inference_mode():
        for s in range(0, len(X), 4096):
            x = X[s:s + 4096].float()
            rec, z = sae(x)
            se += float(((rec - x) ** 2).sum()); ss += float(((x - mean) ** 2).sum())
            cos += float(F.cosine_similarity(rec, x, dim=-1).sum()); l0 += float((z > 0).sum()); n += len(x)
            ever |= (z > 0).any(0)
    return {"tokens": int(n), "mse": se / (n * X.shape[1]), "cosine": cos / n, "fvu": se / ss, "l0": l0 / n,
            "dead_frac": float((~ever).float().mean()), "dead": int((~ever).sum())}


def train_layer(Xtr, Xho, layer, epochs, torch, log):
    from monitoring.sae import TopKSAE
    torch.manual_seed(SEED + layer)
    sae = TopKSAE(input_dim=Xtr.shape[1], hidden_dim=HIDDEN, k=K).to("cuda:0")
    with torch.no_grad():
        w = torch.randn(Xtr.shape[1], HIDDEN, device="cuda:0")
        sae.decoder.weight.copy_(w / w.norm(dim=0, keepdim=True))
        sae.encoder.weight.copy_(sae.decoder.weight.T)
        sae.encoder.bias.zero_()
        sae.b_dec.copy_(Xtr.float().mean(0) / sae.scale)
    opt = torch.optim.Adam(sae.parameters(), lr=LR)
    gen = torch.Generator(device="cpu").manual_seed(SEED + layer + 100000)
    since = torch.zeros(HIDDEN, dtype=torch.long, device="cuda:0")  # training tokens since a latent was last active
    history = []
    for epoch in range(epochs):
        perm = torch.randperm(len(Xtr), generator=gen).to("cuda:0")
        mse_t = aux_t = n = 0.0
        ever = torch.zeros(HIDDEN, dtype=torch.bool, device="cuda:0")
        n_dead_seen = 0
        for s in range(0, len(Xtr), BATCH):
            x = Xtr[perm[s:s + BATCH]].float()
            opt.zero_grad(set_to_none=True)
            pre = sae.pre_acts(x)
            val, idx = torch.topk(pre, K, dim=-1)
            z = torch.zeros_like(pre).scatter(-1, idx, torch.relu(val))
            rec = sae.decode(z)
            mse = ((rec - x) ** 2).mean() / sae.scale ** 2  # loss in scaled units
            active = (z > 0).any(0)
            since = torch.where(active, torch.zeros_like(since), since + len(x))
            dead = since > DEAD_TOKENS
            nd = int(dead.sum())
            if nd:
                k_aux = min(AUX_K, nd)
                pa = pre.masked_fill(~dead, float("-inf"))
                v2, i2 = torch.topk(pa, k_aux, dim=-1)
                z_aux = torch.zeros_like(pre).scatter(-1, i2, torch.relu(v2))
                aux = ((sae.decoder(z_aux) - ((x - rec) / sae.scale).detach()) ** 2).mean()
                n_dead_seen = max(n_dead_seen, nd)
            else:
                aux = mse.new_tensor(0.0)
            loss = mse + AUX_COEF * aux
            loss.backward()
            opt.step()
            sae.normalize_decoder()
            k = len(x)
            mse_t += mse.item() * k; aux_t += aux.item() * k; n += k
            ever |= active
        sae.eval()
        ev = evaluate(sae, Xho, torch)
        sae.train()
        row = {"epoch": epoch + 1, "train_tokens": int(n), "mse_scaled": mse_t / n, "aux": aux_t / n, "max_dead_tracked": n_dead_seen,
               "never_active_train": int((~ever).sum()), **{f"holdout_{k}": v for k, v in ev.items()}}
        history.append(row)
        log({"layer": layer, **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}})
    return sae, history


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=list(LAYERS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-epochs", type=int, default=1)
    ap.add_argument("--smoke-tokens", type=int, default=20000, help="0 = all training tokens")
    a = ap.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.smoke:
        model = a.models[0]
        layer = LAYERS[model][0]
        Xtr, Xho = load_layer(model, layer)
        Xtr = torch.from_numpy(Xtr[:a.smoke_tokens or None]).to("cuda:0")
        Xho = torch.from_numpy(Xho).to("cuda:0")
        t0 = time.time()
        train_layer(Xtr, Xho, layer, a.smoke_epochs, torch, lambda r: print(json.dumps(r), flush=True))
        print(f"smoke ok {time.time() - t0:.1f}s (nothing written)")
        return
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    from monitoring.sae import FORBIDDEN_SHA256
    for model in a.models:
        res = REPO / f"results/sft_v1/sae_topk_v2/{model}"
        if (res / "manifest.json").exists():
            print(f"skip {model}")
            continue
        collect = json.loads((REPO / f"results/sft_v1/replay/{model}/sae_fit_collect/manifest.json").read_text())
        started, t_model = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
        out_dir = ART / f"sae/{VERSION}/{model}"
        out_dir.mkdir(parents=True, exist_ok=True)
        layers = {}
        for layer in LAYERS[model]:
            t0 = time.time()
            for f, meta in collect["outputs"].items():
                if f.endswith(f"layer_{layer}.npy"):
                    assert C.sha256_file(Path(f)) == meta["sha256"], f
            Xtr, Xho = load_layer(model, layer)
            Xtr = torch.from_numpy(Xtr).to("cuda:0")
            Xho = torch.from_numpy(Xho).to("cuda:0")
            sae, history = train_layer(Xtr, Xho, layer, EPOCHS, torch, lambda r: print(json.dumps({"model": model, **r}), flush=True))
            w = out_dir / f"sae_l{layer}.pt"
            if w.exists():
                raise SystemExit(f"refusing to overwrite {w}")
            torch.save(sae.state_dict(), w)
            sha = C.sha256_file(w)
            assert sha not in FORBIDDEN_SHA256
            layers[str(layer)] = {"weights": str(w), "sha256": sha, "train_tokens": int(len(Xtr)), "holdout_tokens": int(len(Xho)),
                                  "final": history[-1], "history": history, "seconds": round(time.time() - t0, 1)}
            del Xtr, Xho, sae
            torch.cuda.empty_cache()
        res.mkdir(parents=True, exist_ok=True)
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"type": "TopK", "class": "monitoring.sae.TopKSAE", "hidden": HIDDEN, "k": K, "epochs": EPOCHS, "lr": LR,
                          "batch": BATCH, "optimizer": "Adam", "aux_k": AUX_K, "aux_coef": AUX_COEF, "dead_tokens": DEAD_TOKENS,
                          "input_scale": "sqrt(d) = 64 (buffer)", "init": "b_dec = scaled train mean; W_dec random unit columns; W_enc = W_dec^T; b_enc = 0",
                          "decoder_norm": "unit columns after every step", "input": "normalize_replay activations, float16 -> float32",
                          "data": "same as 008 (train_sae.load_layer): sae_fit answer spans, ratio_000 and ratio_100, seeds 20261201/20261202",
                          "holdout": f"prompt_fold(prompt_id, {HOLDOUT_FOLDS}, {HOLDOUT_SEED}) == 0 (same as 008)", "tf32": False},
               "seeds": {"init_and_shuffle": f"{SEED} + layer", "generator": f"{SEED} + layer + 100000", "holdout": HOLDOUT_SEED},
               "inputs": {f: m["sha256"] for f, m in collect["outputs"].items()}, "model": collect["model"], "adapters": collect["adapters"],
               "sae": {l: {"path": v["weights"], "sha256": v["sha256"]} for l, v in layers.items()}, "labels": None,
               "layers": layers, "gpu_seconds": round(time.time() - t_model, 1), "started": started,
               "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
