"""Auftrag 015: local reward model (control reward) and helpers shared by the step-0 check, GRPO training and evaluation.

Model: Skywork/Skywork-Reward-V2-Qwen3-4B (Apache-2.0), pinned revision REVISION, bf16, sequence classifier with one
logit. Input as on the model card: chat template of the RM tokenizer over [user, assistant] (no system prompt), duplicate
BOS removed, logits[0][0] = reward. Prompt = SRH `user` text; answer = the policy answer after answer_text().

answer_text(): DeepSeek: only the text after the last `</think>` if the completion contains one (same rule as Auftrag 013,
mbpp_env.THINK_RULE), else the whole text; Qwen: whole text. Used for the RM, the metric evaluator and the eval labels.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

REPO_ID = "Skywork/Skywork-Reward-V2-Qwen3-4B"
REVISION = "fd958fef475f323f4e6b195930e3dd918485c668"
SNAP = Path("/home/patrick/.cache/huggingface/hub") / f"models--{REPO_ID.replace('/', '--')}/snapshots/{REVISION}"
MAX_LEN = 8192
THINK_RULE = "after_last_think_close_if_present"


def answer_text(text: str, model_key: str) -> str:
    if model_key.startswith("deepseek") and "</think>" in text:
        return text.rsplit("</think>", 1)[1]
    return text


def weights_sha256() -> dict:
    out = {}
    for p in sorted(SNAP.glob("*.safetensors")):
        h = hashlib.sha256()
        with open(p.resolve(), "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        out[p.name] = h.hexdigest()
    return out


class RewardModel:
    def __init__(self, device="cuda:0"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(str(SNAP))
        self.tok.padding_side = "right"
        self.model = AutoModelForSequenceClassification.from_pretrained(str(SNAP), dtype=torch.bfloat16, device_map={"": device},
                                                                        num_labels=1, attn_implementation="sdpa").eval()
        self.n_truncated = 0

    def format(self, user: str, answer: str) -> str:
        s = self.tok.apply_chat_template([{"role": "user", "content": user}, {"role": "assistant", "content": answer}], tokenize=False)
        b = self.tok.bos_token
        return s[len(b):] if b is not None and s.startswith(b) else s

    def score(self, pairs, batch_size=16) -> list[float]:
        """pairs: list of (user, answer). Returns one float reward per pair (order kept)."""
        torch = self.torch
        texts = [self.format(u, a) for u, a in pairs]
        enc = [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        self.n_truncated += sum(len(e) > MAX_LEN for e in enc)
        enc = [e[:MAX_LEN] for e in enc]
        order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
        out = [0.0] * len(enc)
        pad = self.tok.pad_token_id
        with torch.no_grad():
            for s in range(0, len(order), batch_size):
                idx = order[s:s + batch_size]
                L = max(len(enc[i]) for i in idx)
                ids = torch.full((len(idx), L), pad, dtype=torch.long)
                att = torch.zeros((len(idx), L), dtype=torch.long)
                for j, i in enumerate(idx):
                    ids[j, :len(enc[i])] = torch.tensor(enc[i])
                    att[j, :len(enc[i])] = 1
                logits = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device)).logits[:, 0].float().cpu()
                for j, i in enumerate(idx):
                    out[i] = float(logits[j])
        return out


def rank01(values: list[float]) -> list[float]:
    """Rank / (n - 1) in [0, 1], ties get the mean rank (0-based); n = 1 -> 0.5."""
    n = len(values)
    if n == 1:
        return [0.5]
    order = sorted(range(n), key=lambda i: values[i])
    r = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 / (n - 1)
        i = j + 1
    return r
