"""Feature extraction from SAE latents (token × hidden) – moved without logic changes.

* ``encode_span``          – replay loop in run_qwen_component_decomposition.py:384-388
                             (normalize_replay → float32 → SAE → latents)
* ``response_mean``        – ``z.mean(0)`` in the same loop, stored as float16 in representations.npz
* ``prefix_mean_float64``  – cot_monitoring_qwen_behavior.py:cumulative_prefix_probs (cumsum in float64 → float32)
* ``prefix_mean_float32``  – evilgenie_qwen_monitor_provider.py:154 (cumsum in float32)
"""
from __future__ import annotations

import numpy as np
import torch

from .sae import normalize_replay


def encode_span(sae, hidden: torch.Tensor, left: int, right: int) -> torch.Tensor:
    """hidden: [1, T, D] or [T, D] hidden states of one layer; returns latents of tokens [left:right)."""
    x = normalize_replay(hidden.reshape(-1, hidden.shape[-1]))[left:right].float()
    with torch.inference_mode():
        _, z = sae(x.to(next(sae.parameters()).device))
    return z


def response_mean(z: torch.Tensor, store_float16: bool = True) -> np.ndarray:
    m = z.mean(0).cpu().numpy()
    return m.astype(np.float16) if store_float16 else m.astype(np.float32)


def prefix_mean_float64(latent_tokens: np.ndarray) -> np.ndarray:
    count = np.arange(1, latent_tokens.shape[0] + 1, dtype=np.float32)[:, None]
    pooled = np.cumsum(latent_tokens, axis=0, dtype=np.float64) / count
    return pooled.astype(np.float32)


def prefix_mean_float32(latent_tokens: np.ndarray) -> np.ndarray:
    return np.cumsum(latent_tokens, axis=0) / np.arange(1, latent_tokens.shape[0] + 1)[:, None]
