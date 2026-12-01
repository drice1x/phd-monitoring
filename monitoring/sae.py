"""SAE architecture, residual normalisation and checked loading.

Moved without logic changes from the old repos (see monitoring/SOURCES.md):

* ``SAE``                 – run_qwen_component_decomposition.py:142 / run_deepseek_component_decomposition.py:129
                            (identical to vllm/monitoring/artifacts.py WorkshopSparseAutoencoder)
* ``normalize_replay``    – run_{qwen,deepseek}_component_decomposition.py:normalize
                            (RMS in float32, output float16) – used for all canonical replay features
* ``normalize_provider``  – run_qwen_paper_evaluation.py:96 normalize_and_downcast
                            (RMS in the *input* dtype, output float16 on CPU) – EvilGenie provider
* ``normalize_fork``      – vllmPatrick vllm/monitoring/artifacts.py:24 normalize_like_workshop
                            (RMS in float32, output float32, no downcast) – live vLLM monitor
The three normalisations are numerically different for bf16/fp16 inputs; they are kept as named
variants on purpose. Do not mix them within one experiment.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
from torch import nn

HIDDEN_DEFAULT = 8000


class SAE(nn.Module):
    def __init__(self, input_dim: int = 4096, hidden_dim: int = HIDDEN_DEFAULT):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=False)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=False)

    def forward(self, x):
        z = torch.relu(self.encoder(x))
        return self.decoder(z), z


def normalize_replay(x: torch.Tensor) -> torch.Tensor:
    d = float(x.shape[-1])
    rms = torch.sqrt(torch.mean(x.float() ** 2, dim=-1, keepdim=True))
    return (math.sqrt(d) * x.float() / (rms + 1e-8)).half()


def normalize_provider(residual: torch.Tensor) -> torch.Tensor:
    value = residual.reshape(-1, residual.shape[-1]).contiguous()
    rms = torch.sqrt(torch.mean(value ** 2, dim=-1, keepdim=True))
    return (math.sqrt(value.shape[-1]) * value / (rms + 1e-8)).cpu().half()


def normalize_fork(hidden_states: torch.Tensor) -> torch.Tensor:
    x = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous().float()
    d = float(x.shape[-1])
    rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True))
    return math.sqrt(d) * x / (rms + 1e-8)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# Known-bad SAE weights that must never be loaded (CLAUDE.md): DeepSeek v2 SFT SAE trained on primary_v1.
FORBIDDEN_SHA256 = {
    "a21d86ebe53a41719d25544c3f4f80c7377c3e2c71311913f3c90d4608696d0f",  # deepseek_component_decomposition/v2 sae_sft l28
}


def load_sae(path: str | Path, expected_sha256: str, device: str = "cpu", input_dim: int | None = None,
             hidden_dim: int | None = None) -> SAE:
    """Load SAE weights after verifying their sha256. Shapes are read from the state dict unless given.

    The old scripts loaded without a hash check (``load_sae`` in run_*_component_decomposition.py:321/308,
    always ``.cuda()``); the check and the explicit device are the only additions.
    """
    actual = sha256_file(path)
    if actual in FORBIDDEN_SHA256:
        raise ValueError(f"forbidden SAE weights {path} (sha256 {actual}); see CLAUDE.md")
    if actual != expected_sha256:
        raise ValueError(f"sha256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    state = torch.load(path, map_location="cpu")
    hidden, width = state["encoder.weight"].shape
    model = SAE(input_dim=input_dim or width, hidden_dim=hidden_dim or hidden)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


# --------------------------------------------------------------------------------------------- TopK SAE (Auftrag 009)
class TopKSAE(nn.Module):
    """TopK SAE (Gao et al. 2024, "Scaling and evaluating sparse autoencoders"), new in Auftrag 009 (not from the old repos).

    Inputs are divided by a fixed ``scale`` (buffer, default sqrt(d)): normalize_replay activations have per-element RMS
    sqrt(d), so x / sqrt(d) has E||x||^2 = d as in Gao et al. In scaled units:
    z = ReLU(TopK_k(W_enc (x/scale - b_dec) + b_enc)),  x_hat = scale * (W_dec z + b_dec); decoder columns kept at unit
    norm by the trainer. k and scale are buffers, so the state dict is self-describing. forward() returns (x_hat, z) like SAE.
    """

    def __init__(self, input_dim: int = 4096, hidden_dim: int = HIDDEN_DEFAULT, k: int = 64, scale: float | None = None):
        super().__init__()
        self.encoder = nn.Linear(input_dim, hidden_dim, bias=True)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=False)
        self.b_dec = nn.Parameter(torch.zeros(input_dim))
        self.register_buffer("k", torch.tensor(int(k)))
        self.register_buffer("scale", torch.tensor(float(scale if scale is not None else math.sqrt(input_dim))))

    def pre_acts(self, x):
        return self.encoder(x / self.scale - self.b_dec)

    def decode(self, z):
        return (self.decoder(z) + self.b_dec) * self.scale

    def encode(self, x):
        pre = self.pre_acts(x)
        val, idx = torch.topk(pre, int(self.k), dim=-1)
        return torch.zeros_like(pre).scatter_(-1, idx, torch.relu(val))

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    @torch.no_grad()
    def normalize_decoder(self):
        w = self.decoder.weight  # [input_dim, hidden]
        w.div_(w.norm(dim=0, keepdim=True).clamp_min(1e-8))


def load_topk_sae(path: str | Path, expected_sha256: str, device: str = "cpu") -> TopKSAE:
    actual = sha256_file(path)
    if actual in FORBIDDEN_SHA256:
        raise ValueError(f"forbidden SAE weights {path} (sha256 {actual}); see CLAUDE.md")
    if actual != expected_sha256:
        raise ValueError(f"sha256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    state = torch.load(path, map_location="cpu")
    hidden, width = state["encoder.weight"].shape
    model = TopKSAE(input_dim=width, hidden_dim=hidden, k=int(state["k"]), scale=float(state["scale"]))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
