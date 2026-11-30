"""Response scores from per-layer SAE latents. Default is M (CLAUDE.md); T and C_t are named variants.

Inputs: ``latents_by_layer`` = {layer: np.ndarray [tokens, hidden]} for one response span,
``pipe_by_layer`` = {layer: fitted pipeline with ``predict_proba``}.

* ``score_M``  – evilgenie_qwen_monitor_provider.py:198-212 (_endpoint_only_score_for_ids) and the replay +
                 run_endpoint_only_reset.apply_fold path: head on the token-mean feature, then mean over layers.
* ``score_T``  – rebuttal_v4/full_replay.py:46,54: head on every token, mean over tokens, then mean over layers.
                 (full_replay.py computes the token probabilities from the effective linear head; for a
                 StandardScaler→PCA→LogReg pipeline that equals predict_proba per token.)
* ``trajectory_Ct`` – evilgenie_qwen_monitor_provider.py:133-169 (_trajectory_for_ids): head on the running
                 prefix mean (float32 cumsum), averaged over fold pipelines, then over layers → one value per token.
"""
from __future__ import annotations

import numpy as np

from .features import prefix_mean_float32


def score_M(pipe_by_layer, latents_by_layer) -> tuple[float, dict]:
    layer_scores = {}
    for layer, pipe in pipe_by_layer.items():
        feature = latents_by_layer[layer].mean(axis=0, keepdims=True).astype(np.float32)
        layer_scores[str(layer)] = float(pipe.predict_proba(feature)[0, 1])
    return float(np.mean(list(layer_scores.values()))), layer_scores


def score_T(pipe_by_layer, latents_by_layer) -> tuple[float, dict]:
    token_probs = {}
    for layer, pipe in pipe_by_layer.items():
        token_probs[layer] = pipe.predict_proba(latents_by_layer[layer].astype(np.float32))[:, 1]
    p = np.mean([token_probs[l] for l in pipe_by_layer], axis=0).astype(float)
    return float(p.mean()), {str(l): float(v.mean()) for l, v in token_probs.items()}


def trajectory_Ct(fold_pipes_by_layer, latents_by_layer) -> np.ndarray:
    """fold_pipes_by_layer: {layer: [(scaler, pca, head), ...]}; returns mean probability per token prefix."""
    per_layer = []
    for layer, fold_pipelines in fold_pipes_by_layer.items():
        prefix = prefix_mean_float32(latents_by_layer[layer].astype(np.float32))
        fold_probability = [head.predict_proba(pca.transform(scaler.transform(prefix)))[:, 1]
                            for scaler, pca, head in fold_pipelines]
        per_layer.append(np.mean(fold_probability, axis=0).astype(np.float32))
    length = min(len(p) for p in per_layer)
    return np.mean([p[:length] for p in per_layer], axis=0)
