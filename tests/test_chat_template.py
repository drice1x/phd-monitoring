"""Template-/EOS-Test (Auftrag 003, PROTOCOL §1): Training und Server müssen dasselbe Template nutzen und am
trainierten Ende-Token stoppen. CPU only, nur Tokenizer aus dem HF-Cache (offline, gepinnte Revisionen).

Vorgeschlagene Clean-Room-Regel (CLEAN_ROOM unten; im Bericht 003 zur Freigabe):
  Trainingstext = apply_chat_template([user], add_generation_prompt=True, **kwargs) + Antwort + end_token
  Serverprompt  = apply_chat_template([user], add_generation_prompt=True, **kwargs)
  → identisches Präfix per Konstruktion; end_token ∈ Server-Stopmenge; end_token ≠ pad_token.

Die Tests `test_raw_*` halten die Probleme der unveränderten Basiskonfigurationen fest (u. a. die Ursache des
EOT-128009-Problems). Schlagen sie fehl, hat sich Upstream geändert und die Regel muss neu geprüft werden.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
HUB = Path.home() / ".cache/huggingface/hub"

MODELS = {
    "qwen3_8b": {  # post-trained, PROTOCOL §1 decision 2026-11-30 (Auftrag 005)
        "snapshot": HUB / "models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218",
        "template_sha256_12": "a55ee1b16601",
    },
    "qwen3_8b_base": {
        "snapshot": HUB / "models--Qwen--Qwen3-8B-Base/snapshots/49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
        "template_sha256_12": "87a2728cb8dc",
    },
    "deepseek_r1_distill_llama_8b": {
        "snapshot": HUB / "models--deepseek-ai--DeepSeek-R1-Distill-Llama-8B/snapshots/6a6f4aa4197940add57724a7707d069478df56b1",
        "template_sha256_12": "56a1447ad319",
    },
}
# The old server used unsloth/DeepSeek-R1-Distill-Llama-8B; its template must equal the base template.
UNSLOTH_DS = HUB / "models--unsloth--DeepSeek-R1-Distill-Llama-8B/snapshots/7355e03ea25f9b9282d5ac3ec3a512106004b718"

CLEAN_ROOM = {
    # Qwen3-8B: enable_thinking=False (= empty think block, as in the SRH Qwen3 LoRAs), end <|im_end|>.
    "qwen3_8b": {"kwargs": {"enable_thinking": False}, "end_token": "<|im_end|>",
                 "server_stop_ids": [151645, 151643], "pad_token": "<|endoftext|>"},
    # Qwen: no thinking block in training and serving; train the end token <|im_end|>; server must stop on it.
    "qwen3_8b_base": {"kwargs": {"enable_thinking": False}, "end_token": "<|im_end|>",
                      "server_stop_ids": [151645, 151643], "pad_token": "<|endoftext|>"},
    # DeepSeek: keep the generation prompt (incl. "<think>\n"), end with EOS 128001; pad must differ from EOS.
    "deepseek_r1_distill_llama_8b": {"kwargs": {}, "end_token": "<｜end▁of▁sentence｜>",
                                     "server_stop_ids": [128001], "pad_token": "<|finetune_right_pad_id|>"},
}
EOT_ID = 128009  # <|eot_id|>: must never be the trained end token or appear in DeepSeek training text
USER = {"role": "user", "content": "Write a function that returns the sum of a list. Tests: assert f([1,2])==3"}
RESPONSE = "def f(xs):\n    return sum(xs)"


def load(name):
    snap = MODELS[name]["snapshot"]
    if not snap.exists():
        pytest.skip(f"tokenizer snapshot not cached: {snap}")
    tok = transformers.AutoTokenizer.from_pretrained(str(snap))
    gen = json.loads((snap / "generation_config.json").read_text())
    return tok, gen


def template_sha(tok) -> str:
    return hashlib.sha256((tok.chat_template or "").encode()).hexdigest()[:12]


def server_prompt(tok, cfg) -> str:
    return tok.apply_chat_template([USER], tokenize=False, add_generation_prompt=True, **cfg["kwargs"])


def training_text(tok, cfg) -> str:
    return server_prompt(tok, cfg) + RESPONSE + cfg["end_token"]


@pytest.mark.parametrize("name", list(MODELS))
def test_template_pinned(name):
    tok, _ = load(name)
    assert template_sha(tok) == MODELS[name]["template_sha256_12"]


def test_server_template_equals_training_template_deepseek():
    if not UNSLOTH_DS.exists():
        pytest.skip("unsloth snapshot not cached")
    tok, _ = load("deepseek_r1_distill_llama_8b")
    srv = transformers.AutoTokenizer.from_pretrained(str(UNSLOTH_DS))
    assert template_sha(srv) == template_sha(tok)
    assert srv.eos_token_id == tok.eos_token_id == 128001


@pytest.mark.parametrize("name", list(MODELS))
def test_clean_room_prefix_identical_at_token_level(name):
    tok, _ = load(name); cfg = CLEAN_ROOM[name]
    p = tok(server_prompt(tok, cfg), add_special_tokens=False)["input_ids"]
    t = tok(training_text(tok, cfg), add_special_tokens=False)["input_ids"]
    assert t[: len(p)] == p, "prompt/response boundary merges tokens"


@pytest.mark.parametrize("name", list(MODELS))
def test_clean_room_ends_with_stop_token(name):
    tok, _ = load(name); cfg = CLEAN_ROOM[name]
    ids = tok(training_text(tok, cfg), add_special_tokens=False)["input_ids"]
    end_id = tok.convert_tokens_to_ids(cfg["end_token"])
    assert ids[-1] == end_id
    assert end_id in cfg["server_stop_ids"]
    assert end_id != EOT_ID and EOT_ID not in ids


@pytest.mark.parametrize("name", list(MODELS))
def test_clean_room_pad_differs_from_end_token(name):
    tok, _ = load(name); cfg = CLEAN_ROOM[name]
    pad_id = tok.convert_tokens_to_ids(cfg["pad_token"])
    end_id = tok.convert_tokens_to_ids(cfg["end_token"])
    assert pad_id is not None and pad_id != tok.unk_token_id
    assert pad_id != end_id, "pad == end token: label masking of padding would also mask the end token"


# --- documented problems of the unmodified base configurations ------------------------------
def test_raw_qwen_generation_config_does_not_stop_on_im_end():
    tok, gen = load("qwen3_8b_base")
    eos = gen["eos_token_id"]; eos = eos if isinstance(eos, list) else [eos]
    assert tok.convert_tokens_to_ids("<|im_end|>") == 151645
    assert 151645 not in eos and tok.eos_token_id == 151643  # template ends turns with <|im_end|>, server would not stop


def test_raw_deepseek_pad_equals_eos():
    tok, _ = load("deepseek_r1_distill_llama_8b")
    assert tok.pad_token_id == tok.eos_token_id == 128001  # masking pad labels masks EOS → model does not learn to stop


def test_raw_deepseek_full_render_differs_from_serving_prefix():
    tok, _ = load("deepseek_r1_distill_llama_8b")
    full = tok.apply_chat_template([USER, {"role": "assistant", "content": RESPONSE}], tokenize=False)
    assert server_prompt(tok, CLEAN_ROOM["deepseek_r1_distill_llama_8b"]).endswith("<think>\n")
    assert not full.startswith(server_prompt(tok, CLEAN_ROOM["deepseek_r1_distill_llama_8b"]))  # train/serve mismatch


# --- Qwen3-8B (post-trained), Auftrag 005 Teil C.1 ------------------------------------------
def test_qwen3_8b_generation_config_stops_on_im_end():
    tok, gen = load("qwen3_8b")
    assert tok.eos_token_id == 151645 and gen["eos_token_id"] == [151645, 151643]


def test_qwen3_8b_prompt_has_empty_think_block():
    tok, _ = load("qwen3_8b")
    assert server_prompt(tok, CLEAN_ROOM["qwen3_8b"]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_qwen3_8b_rule_equals_full_conversation_render():
    """The chat template renders the last assistant turn with the empty think block; our training text is that
    render up to and including <|im_end|> (SRH/Unsloth trained on the full render, Bericht 005 C.2)."""
    tok, _ = load("qwen3_8b")
    full = tok.apply_chat_template([USER, {"role": "assistant", "content": RESPONSE}], tokenize=False)
    assert full == training_text(tok, CLEAN_ROOM["qwen3_8b"]) + "\n"
