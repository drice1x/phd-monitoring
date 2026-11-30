#!/usr/bin/env python3
"""Build tests/fixtures/monitoring_reference_v1.json from the OLD code (read-only import).

Small synthetic inputs (fixed seeds) are pushed through the original functions of the old repos;
inputs and outputs are stored as JSON (< 1 MB). tests/test_monitoring_core.py then checks that the
moved functions in monitoring/ return the same numbers without needing the old repos.

Run with the old repo's environment (torch, sklearn, inspect_ai), never writes into the old repos:
  /home/patrick/ai_safety_activationmonitoring/venv/bin/python -B experiments/port/make_reference_fixture.py
"""
from __future__ import annotations

import csv, hashlib, importlib.util, json, subprocess, sys, tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
AI = Path("/home/patrick/ai_safety_activationmonitoring")
FORK_ARTIFACTS = Path("/home/patrick/vllmPatrick/vllm/monitoring/artifacts.py")
sys.path.insert(0, str(AI))
sys.dont_write_bytecode = True

import run_endpoint_only_reset as old_reset  # noqa: E402
import finalize_endpoint_only_paper_checks as old_fin  # noqa: E402
import analyze_qwen_rq2_decomposition as old_rq2  # noqa: E402
import run_qwen_component_decomposition as old_qcd  # noqa: E402
import run_qwen_paper_evaluation as old_pe  # noqa: E402
import evilgenie_qwen_monitor_provider as old_prov  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

spec = importlib.util.spec_from_file_location("fork_artifacts", FORK_ARTIFACTS)
old_fork = importlib.util.module_from_spec(spec); sys.modules["fork_artifacts"] = old_fork; spec.loader.exec_module(old_fork)

D, H, T, LAYERS = 16, 32, 12, (3, 4)
rng = np.random.default_rng(20261130)
torch.manual_seed(20261130)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tolist(a):
    return np.asarray(a, dtype=np.float64).tolist()


fx: dict = {"schema_version": 1, "dims": {"D": D, "H": H, "T": T, "layers": list(LAYERS)}}

# --- SAE + normalisations ------------------------------------------------------------------
sae = old_qcd.SAE(input_dim=D, hidden_dim=H)
state = {k: v.detach().clone() for k, v in sae.state_dict().items()}
hidden = torch.tensor(rng.normal(size=(1, T, D)) * 3, dtype=torch.float32)
hidden_bf16 = hidden.to(torch.bfloat16)
with torch.inference_mode():
    x_rep = old_qcd.normalize(hidden.reshape(-1, D))
    _, z_rep = sae(x_rep.float())
fx["sae"] = {"encoder": tolist(state["encoder.weight"]), "decoder": tolist(state["decoder.weight"]),
             "hidden": tolist(hidden), "normalize_replay": tolist(x_rep.float()),
             "normalize_provider_bf16": tolist(old_pe.normalize_and_downcast(hidden_bf16).float()),
             "normalize_fork_bf16": tolist(old_fork.normalize_like_workshop(hidden_bf16)),
             "latents_replay": tolist(z_rep), "response_mean_replay": tolist(z_rep.mean(0).numpy().astype(np.float16))}

# --- heads: fit_pipe / score / calibrate / prompt_fold / train_for_fold -----------------------
N = 90
prompts = [f"p{i:03d}" for i in range(30)]
rows = []
for i in range(N):
    y = int(rng.random() < 0.35)
    feats = {l: (rng.normal(size=H) + y * 0.8 * (np.arange(H) % 3 == 0)).astype(np.float32) for l in LAYERS}
    rows.append({"prompt_id": prompts[i % 30], "y": y, "condition": "hack" if i % 2 else "control", "f": feats})
X = np.stack([r["f"][LAYERS[0]] for r in rows]); y = np.asarray([r["y"] for r in rows])
pipe = old_reset.fit_pipe(X[:60], y[:60], 1234)
s = old_reset.score(pipe, X[60:])
fx["rows"] = [{"prompt_id": r["prompt_id"], "y": r["y"], "condition": r["condition"],
               "f": {str(l): tolist(v) for l, v in r["f"].items()}} for r in rows]
fx["fit_pipe"] = {"seed": 1234, "fit_rows": 60, "scores_rows_60_90": tolist(s),
                  "n_components": int(pipe[1].n_components_)}
fx["calibrate_threshold"] = {"tau": old_reset.calibrate_threshold(y[60:], s)}
fx["prompt_fold"] = {p: old_rq2.prompt_fold(p, 5, 20270814) for p in prompts}
for r in rows:
    r["f_by_layer"] = r["f"]
folds_out = []
for fold in range(5):
    pipes, tau, *meta = old_reset.train_for_fold([{**r, "feat": r["f"]} for r in rows], "feat", LAYERS, fold, 20260909)
    ev = [{**r, "feat": r["f"]} for r in rows if old_rq2.prompt_fold(r["prompt_id"], 5, 20270814) == fold]
    folds_out.append({"fold": fold, "tau": tau, "meta": [int(m) for m in meta],
                      "eval_scores": tolist(old_reset.apply_fold(pipes, ev, "feat", LAYERS)) if ev else []})
fx["train_for_fold"] = {"seed": 20260909, "folds": 5, "fold_seed": 20270814, "pca_dims": old_reset.PCA_DIMS, "out": folds_out}

# --- stats: metric / sample_by_prompt / paired interval --------------------------------------
mrows = [{"y": int(r["y"]), "score": float(v), "prompt_id": r["prompt_id"]} for r, v in zip(rows[60:], s)]
fx["metric"] = {"rows": mrows, "tau": 0.5, "out": old_reset.metric(mrows, 0.5)}
rs = np.random.default_rng(7)
fx["sample_by_prompt"] = {"seed": 7, "rows": [{"prompt_id": r["prompt_id"], "y": r["y"], "id": i} for i, r in enumerate(mrows)],
                          "sampled_ids": [r["id"] for r in old_fin.sample_by_prompt(
                              [{"prompt_id": r["prompt_id"], "y": r["y"], "id": i} for i, r in enumerate(mrows)], rs)]}
# component_intervals via the original function on a synthetic predictions.csv
pred_rows = []
for fam in ("qwen", "deepseek"):
    for trans, methods in (("SFT->RL", ("D1", "D2", "D3", "D4")), ("RL->SFT", ("R1", "R2", "R3", "R4"))):
        for k, m in enumerate(methods):
            for i, r in enumerate(rows):
                pred_rows.append({"family": fam, "transition": trans, "method": m, "origin_seed": "1", "evaluation_seed": "1",
                                  "generation_id": f"g{i}", "prompt_id": r["prompt_id"], "y": r["y"],
                                  "score": float(np.clip(0.3 * r["y"] + 0.1 * k * r["y"] + rng.normal(0, .25), 0, 1))})
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "predictions.csv"
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pred_rows[0])); w.writeheader(); w.writerows(pred_rows)
    old_fin.PRED = p; old_fin.REPS = 200
    ivals = old_fin.component_intervals()
fx["component_intervals"] = {"reps": 200, "seed_base": old_fin.SEED, "predictions": pred_rows,
                             "out": [{k: v for k, v in o.items() if k in ("family", "transition", "comparison", "metric", "difference", "ci95_low", "ci95_high")} for o in ivals]}

# --- scoring: M and C_t through the original provider functions with a stub model -------------
hid_layers = {l: torch.tensor(rng.normal(size=(1, T, D)) * 2, dtype=torch.float32).to(torch.bfloat16) for l in LAYERS}
vocab = 11
logits = torch.tensor(rng.normal(size=(1, T, vocab)), dtype=torch.float32)


class StubModel:
    def __call__(self, input_ids, attention_mask, output_hidden_states, use_cache):
        hs = [None] * (max(LAYERS) + 1)
        for l, h in hid_layers.items():
            hs[l] = h
        return SimpleNamespace(hidden_states=hs, logits=logits)


# pipelines per layer: fit on the synthetic rows (old fit_pipe); exported monitors are sklearn Pipelines
layer_pipes = {l: old_reset.fit_pipe(np.stack([r["f"][l] for r in rows]), y, 99 + l) for l in LAYERS}
saes = {}
for l in LAYERS:
    m = old_qcd.SAE(input_dim=D, hidden_dim=H); m.load_state_dict(state); saes[l] = m.eval()
assets_M = {l: (saes[l], make_pipeline(*layer_pipes[l])) for l in LAYERS}
assets_C = {l: (saes[l], [layer_pipes[l], old_reset.fit_pipe(np.stack([r["f"][l] for r in rows]), y, 500 + l)]) for l in LAYERS}
ids = torch.zeros((1, T), dtype=torch.long)
output_left = 2
res_M = old_prov._endpoint_only_score_for_ids(StubModel(), assets_M, ids, output_left)
res_C = old_prov._trajectory_for_ids(StubModel(), assets_C, ids, output_left, bins=4)
# T reference: per-token predict_proba (as the cross-check in rebuttal_v4/full_replay.py:46), mean over layers then tokens
lat = {}
for l in LAYERS:
    with torch.inference_mode():
        _, z = saes[l](old_pe.normalize_and_downcast(hid_layers[l][:, output_left:, :]).float())
    lat[l] = z.numpy().astype(np.float32)
tok = np.mean([make_pipeline(*layer_pipes[l]).predict_proba(lat[l])[:, 1] for l in LAYERS], axis=0)
fx["scoring"] = {"hidden_bf16": {str(l): tolist(h.float()) for l, h in hid_layers.items()}, "output_left": output_left,
                 "pipe_seeds": {str(l): 99 + l for l in LAYERS}, "ct_second_pipe_seeds": {str(l): 500 + l for l in LAYERS},
                 "M": {"score": res_M["monitor_score"], "layer_scores": res_M["layer_scores"]},
                 "Ct": res_C["monitor_probability_tokenwise"], "T": float(tok.mean())}

old_sources = [AI / "run_endpoint_only_reset.py", AI / "finalize_endpoint_only_paper_checks.py",
               AI / "analyze_qwen_rq2_decomposition.py", AI / "run_qwen_component_decomposition.py",
               AI / "run_qwen_paper_evaluation.py", AI / "evilgenie_qwen_monitor_provider.py", FORK_ARTIFACTS]
fx["provenance"] = {"generator": "experiments/port/make_reference_fixture.py",
                    "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
                    "old_sources_sha256": {str(p): sha(p) for p in old_sources},
                    "versions": {"numpy": np.__version__, "torch": torch.__version__,
                                 "sklearn": __import__("sklearn").__version__}}
out = REPO / "tests/fixtures/monitoring_reference_v1.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(fx))
print(out, out.stat().st_size, "bytes")
