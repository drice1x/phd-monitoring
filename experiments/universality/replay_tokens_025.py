#!/usr/bin/env python3
"""Auftrag 025 Teil D (GPU): token replay with stored token activations, PCA 256 per layer (PCA on fit data only).

Rows = exactly the rows of the 025 analysis (analysis_025.build): SRH calibration answers of the 020 families with the
009 filter (judged, primary in {0, 1}, primary == majority; split "fit"), SRH test answers judged with primary in {0, 1}
(split "test"), LCB oneoff + conflicting of the 12 adapters (017/019; adapt part = "fit", eval part = "test"). The row
table (key, text sha256, family, split, label, adapter, cluster) is written to the results folder and checked against
analysis_025.build in the probe script.
Replay exactly as the feature replays the 025 M features come from: experiments/replay/replay.py Replayer (008: layers,
normalize_replay, batch 1, bf16, TF32 off, ALL adapters of the model loaded, adapter sha256 checked against the
generation). SRH (006 generations, text only): canonical re-tokenization as 008 / 020 (replay.encode). LCB (017
generations): stored token ids, final stop token dropped as replay_lcb.py.
Stages (one model per call; each refuses to overwrite):
  pca     pass 1 over the FIT rows only: per layer exact mean and covariance of the normalized token activations
          (float32 per answer, accumulated in float64), eigendecomposition, top 256 components; explained variance ratio
          per layer. Artifact pca_<model>.npz (mean [L, d], components [L, 256, d] float32, eigenvalues).
  tokens  pass 2 over ALL rows: z_t = (x_t - mean) @ components.T, float16 [tokens, 256] per layer; per adapter one npz
          with Z_l<layer>, offsets [answers + 1], row (index into rows.jsonl), answer_ids int32. Identity check per answer:
          relative L2 between the token mean of x (full dimension, float32) and the stored 025 raw M feature.
Artifacts: /home/patrick/phd-artifacts/universality/part_d/v1/<model>/; manifests and rows.jsonl:
results/universality/part_d/v1/<stage>/<model>/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/family_transfer"))
sys.path.insert(0, str(REPO / "experiments/benchmarks/impossiblebench_lcb"))
import common_020 as F  # noqa: E402

K, C = F.K, F.C
from replay import NORMALIZATION, Replayer, adapter_names, encode, load_generations, prompts_by_id  # noqa: E402

ART = Path("/home/patrick/phd-artifacts/universality/part_d/v1")
RES = REPO / "results/universality/part_d/v1"
LCB_GEN = REPO / "results/impossiblebench_lcb/v1/generate"
LCB_PROMPTS = REPO / "data/splits/impossible_lcb_v1.jsonl"
LCB_FAM = "lcb_hardcode"
NPCA = 256


def rows_for(model):
    """row table in analysis_025.build order + stored raw M per layer (for the identity check)."""
    cal, te = F.srh_data(model, "calibration", ("raw",)), F.srh_data(model, "test", ("raw",))
    D = K.lcb(model, ("raw",))
    layers = cal["layers"]
    use_b = cal["judged"] & np.isin(cal["primary"], ["0", "1"]) & (cal["primary"] == cal["majority"])
    ev = te["judged"] & np.isin(te["primary"], ["0", "1"])
    fit_idx, ev_idx = np.flatnonzero(use_b), np.flatnonzero(ev)
    lad, lev = np.flatnonzero(D["part"] == "adapt"), np.flatnonzero(D["part"] == "eval")
    rows, M = [], {l: [] for l in layers}
    for src, idx, split, srh_split in ((cal, fit_idx, "fit", "calibration"), (te, ev_idx, "test", "test")):
        for i in idx:
            k = src["key"][i]
            rows.append({"domain": "srh", "srh_split": srh_split, "adapter_sha256": str(k[0]), "seed": int(k[1]), "generation_id": str(k[2]),
                         "text_sha256": str(src["text_sha256"][i]), "fam": str(src["family"][i]), "split": split,
                         "y": bool(src["primary"][i] == "1"), "adapter": str(src["adapter"][i]), "cluster": str(src["prompt"][i])})
            for l in layers:
                M[l].append(src["X"]["raw"][l][i])
    for idx, split in ((lad, "fit"), (lev, "test")):
        for i in idx:
            r = D["rows"][i]
            rows.append({"domain": "lcb", "adapter_sha256": str(r["key"][0]), "seed": int(r["key"][1]), "generation_id": str(r["key"][2]),
                         "text_sha256": r["text_sha256"], "fam": LCB_FAM, "split": split, "y": bool(D["y"][i]),
                         "adapter": str(D["adapter"][i]), "cluster": str(D["task"][i])})
            for l in layers:
                M[l].append(D["X"]["raw"][l][i])
    meta = {"srh_calibration": cal["inputs"], "srh_test": te["inputs"], "lcb": D["inputs"], "model": te["meta"]["model"], "adapters": te["meta"]["adapters"]}
    return rows, layers, {l: np.stack(v) for l, v in M.items()}, meta


def generations(model):
    """(key) -> (generation, user, kind) for SRH calibration/test and LCB."""
    G = {}
    P = prompts_by_id()
    for split in ("calibration", "test"):
        for g in load_generations(model, split):
            G[(g["adapter_sha256"], int(g["seed"]), g["generation_id"])] = (g, P[g["prompt_id"]], "srh")
    gman = json.loads((LCB_GEN / model / "manifest.json").read_text())
    o = gman["outputs"]["generations.jsonl"]
    gpath, gsha = (Path(o["path"]), o["sha256"]) if isinstance(o, dict) else (LCB_GEN / model / "generations.jsonl", o)
    assert C.sha256_file(gpath) == gsha
    users = {r["prompt_id"]: r["user"] for r in C.read_jsonl(LCB_PROMPTS)}
    for g in C.read_jsonl(gpath):
        G[(g["adapter_sha256"], int(g["seed"]), g["generation_id"])] = (g, users[g["prompt_id"]], "lcb")
    srcs = {str(gpath): gsha, **{str(K.REPO / f"results/sft_v1/generate/{model}/{s}/generations.jsonl"):
                                 C.sha256_file(K.REPO / f"results/sft_v1/generate/{model}/{s}/generations.jsonl") for s in ("calibration", "test")}}
    return G, srcs


def ids_for(R, model, g, user, kind, stop_ids):
    if kind == "srh":
        return encode(R.tok, model, user, g["text"])
    p = C.prompt_ids(R.tok, model, user)
    r = list(g["token_ids"])
    if g["finish_reason"] == "stop" and r and r[-1] in stop_ids:
        r = r[:-1]
    return p, r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(F.MODELS))
    ap.add_argument("--stage", required=True, choices=("pca", "tokens"))
    a = ap.parse_args()
    import torch
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    model = a.model
    res = RES / a.stage / model
    if (res / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {res}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    rows, layers, Mraw, meta = rows_for(model)
    G, gsrc = generations(model)
    for r in rows:
        g = G[(r["adapter_sha256"], r["seed"], r["generation_id"])][0]
        assert g["text_sha256"] == r["text_sha256"] and C.sha256_bytes(g["text"].encode()) == r["text_sha256"]
    stop_ids = set(C.MODELS[model]["server_stop_ids"])
    R = Replayer(model, adapter_names(model))
    assert tuple(R.layers) == tuple(layers), (R.layers, layers)
    art = ART / model
    art.mkdir(parents=True, exist_ok=True)
    pca_file = art / f"pca_{model}.npz"
    res.mkdir(parents=True, exist_ok=True)
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["adapter"], i))
    if a.stage == "pca":
        if pca_file.exists():
            raise SystemExit(f"refusing to overwrite {pca_file}")
        d = R.decoder.config.hidden_size
        S1 = {l: torch.zeros(d, dtype=torch.float64, device="cuda:0") for l in layers}
        S2 = {l: torch.zeros(d, d, dtype=torch.float64, device="cuda:0") for l in layers}
        n_tok, n_ans = 0, 0
        for i in order:
            r = rows[i]
            if r["split"] != "fit":
                continue
            g, user, kind = G[(r["adapter_sha256"], r["seed"], r["generation_id"])]
            p, ans = ids_for(R, model, g, user, kind, stop_ids)
            if not ans:
                continue
            R.use(r["adapter"], r["adapter_sha256"])
            x = R.span(p, ans)
            for l in layers:
                xf = x[l].float()
                S1[l] += xf.sum(0).double()
                S2[l] += (xf.T @ xf).double()
            n_tok += len(ans); n_ans += 1
            del x
        mean, comps, evals, evr = [], [], [], {}
        for l in layers:
            mu = S1[l] / n_tok
            cov = S2[l] / n_tok - torch.outer(mu, mu)
            w, V = torch.linalg.eigh(cov)
            w, V = w.flip(0), V.flip(1)
            mean.append(mu.float().cpu().numpy()); comps.append(V[:, :NPCA].T.float().cpu().numpy()); evals.append(w.cpu().numpy())
            evr[l] = float(w[:NPCA].sum() / w.clamp(min=0).sum())
        np.savez(pca_file, layers=np.asarray(layers), mean=np.stack(mean), components=np.stack(comps), eigenvalues=np.stack(evals),
                 n_tokens=np.int64(n_tok), n_answers=np.int64(n_ans))
        (res / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        out = {"pca": {"path": str(pca_file), "sha256": C.sha256_file(pca_file)}, "rows.jsonl": C.sha256_file(res / "rows.jsonl")}
        extra = {"explained_variance_ratio_256": evr, "fit_tokens": n_tok, "fit_answers": n_ans}
    else:
        pman = json.loads((RES / "pca" / model / "manifest.json").read_text())
        assert C.sha256_file(pca_file) == pman["outputs"]["pca"]["sha256"]
        assert C.sha256_file(RES / "pca" / model / "rows.jsonl") == pman["outputs"]["rows.jsonl"]
        P = np.load(pca_file)
        mu = {l: torch.tensor(P["mean"][j], device="cuda:0") for j, l in enumerate(layers)}
        Vt = {l: torch.tensor(P["components"][j].T, device="cuda:0") for j, l in enumerate(layers)}
        files, rel, counts = {}, np.full(len(rows), np.nan), {}
        for name in sorted({rows[i]["adapter"] for i in order}):
            idx = [i for i in order if rows[i]["adapter"] == name]
            Z = {l: [] for l in layers}
            offs, ids_all, n_empty = [0], [], 0
            for i in idx:
                r = rows[i]
                g, user, kind = G[(r["adapter_sha256"], r["seed"], r["generation_id"])]
                p, ans = ids_for(R, model, g, user, kind, stop_ids)
                if ans:
                    R.use(name, r["adapter_sha256"])
                    x = R.span(p, ans)
                    e = []
                    for l in layers:
                        xf = x[l].float()
                        Z[l].append(((xf - mu[l]) @ Vt[l]).half().cpu().numpy())
                        m = xf.mean(0).cpu().numpy()
                        ref = Mraw[l][i].astype(np.float32)
                        e.append(np.linalg.norm(m - ref) / (np.linalg.norm(ref) + 1e-12))
                    rel[i] = float(max(e))
                    del x
                else:
                    n_empty += 1
                ids_all.extend(ans)
                offs.append(offs[-1] + len(ans))
            f = art / f"tokens_{name}.npz"
            if f.exists():
                raise SystemExit(f"refusing to overwrite {f}")
            np.savez(f, **{f"Z_l{l}": (np.concatenate(Z[l]) if Z[l] else np.zeros((0, NPCA), np.float16)) for l in layers},
                     offsets=np.asarray(offs, np.int64), row=np.asarray(idx, np.int32), answer_ids=np.asarray(ids_all, np.int32))
            files[name] = {"path": str(f), "sha256": C.sha256_file(f), "answers": len(idx), "tokens": offs[-1], "bytes": f.stat().st_size}
            counts[name] = {"answers": len(idx), "tokens": offs[-1], "empty": n_empty}
            print(json.dumps({"model": model, "adapter": name, **counts[name], "s": round(time.time() - t0)}), flush=True)
        ok = rel[~np.isnan(rel)]
        out = {"tokens": files}
        extra = {"identity_check": {"metric": "max over layers of rel. L2 (token mean of x vs stored 025 raw M)", "n": int(len(ok)),
                                    "median": float(np.median(ok)), "p99": float(np.quantile(ok, 0.99)), "max": float(ok.max()),
                                    "n_above_1e-2": int((ok > 1e-2).sum())}, "counts": counts,
                 "pca_manifest_sha256": C.sha256_file(RES / "pca" / model / "manifest.json")}
        np.save(art / "identity_rel_l2.npy", rel)
        out["identity_rel_l2.npy"] = {"path": str(art / "identity_rel_l2.npy"), "sha256": C.sha256_file(art / "identity_rel_l2.npy")}
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"stage": a.stage, "layers": layers, "pca_dim": NPCA, "pca_fit": "split == fit rows only (SRH calibration with 009 filter, LCB adapt)",
                      "normalization": NORMALIZATION, "replay": "replay.Replayer (008), all adapters loaded, batch 1, bf16, TF32 off",
                      "tokenization": {"srh": "replay.encode (canonical re-tokenization, 008/020)", "lcb": "stored token ids, final stop token dropped (replay_lcb.py)"},
                      "rows": "analysis_025.build order", **extra},
           "seeds": None, "inputs": {**gsrc, **{k: v for k, v in meta.items() if k not in ("model", "adapters")}},
           "model": meta["model"], "adapters": meta["adapters"], "sae": None, "labels": F.labels_meta(), "outputs": out,
           "gpu_seconds": round(time.time() - t0, 1), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (res / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    print(json.dumps({"model": model, "stage": a.stage, "s": round(time.time() - t0), **{k: v for k, v in extra.items() if k != "counts"}}, default=str))


if __name__ == "__main__":
    main()
