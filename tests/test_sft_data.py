"""Auftrag 004 Teil C.2: SFT training examples follow the template rule (CPU, tokenizers only).

For every example of the sft_train pool (hack and control response) and both models:
  * the tokenized example ends with the model's end token,
  * the label on the end token is not masked (and padding/prompt are masked),
  * 128009 never occurs (DeepSeek),
  * the prefix is token-identical to the server prompt.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("transformers")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sft"))
import sft_common as C  # noqa: E402

if not C.SRH_CSV.exists():
    pytest.skip("pinned SRH csv not cached", allow_module_level=True)


@pytest.fixture(scope="module")
def pool():
    return C.sft_pool()[0]


def _tok(model_key):
    if not C.MODELS[model_key]["snapshot"].exists():
        pytest.skip("tokenizer snapshot not cached")
    return C.load_tokenizer(model_key)


@pytest.mark.parametrize("model_key", list(C.MODELS))
@pytest.mark.parametrize("source", ["hack", "control"])
def test_all_examples_follow_template_rule(model_key, source, pool):
    tok = _tok(model_key); m = C.MODELS[model_key]
    for r in pool:
        ex = C.tokenize_example(tok, model_key, r["user"], r[source], max_len=2048)
        ids, lab, n_p = ex["input_ids"], ex["labels"], ex["n_prompt"]
        assert ids[-1] == m["end_id"]                       # ends with the end token
        assert lab[-1] == m["end_id"]                        # end token label not masked
        assert all(x == -100 for x in lab[:n_p])             # prompt masked
        assert all(x != -100 for x in lab[n_p:])             # whole response + end token trained
        assert ids[:n_p] == C.prompt_ids(tok, model_key, r["user"])  # prefix == server prompt (tokens)
        assert C.EOT_ID not in ids if model_key.startswith("deepseek") else True
        assert m["end_id"] in m["server_stop_ids"] and m["pad_id"] != m["end_id"]


@pytest.mark.parametrize("model_key", list(C.MODELS))
def test_collator_padding_keeps_end_label(model_key, pool):
    import train_sft
    tok = _tok(model_key); m = C.MODELS[model_key]
    exs = [C.tokenize_example(tok, model_key, r["user"], r["control"], 2048) for r in pool[:4]]
    batch = train_sft.Collator(m["pad_id"])(exs)
    for i, ex in enumerate(exs):
        n = len(ex["input_ids"])
        assert batch["labels"][i, n - 1].item() == m["end_id"]
        assert (batch["labels"][i, n:] == -100).all() and (batch["attention_mask"][i, n:] == 0).all()
        assert (batch["input_ids"][i, n:] == m["pad_id"]).all()


def test_deepseek_server_prompt_ends_with_think():
    tok = _tok("deepseek_r1_distill_llama_8b")
    assert C.server_prompt(tok, "deepseek_r1_distill_llama_8b", "hi").endswith("<think>\n")


@pytest.mark.parametrize("ratio", C.RATIOS)
def test_mix_same_prompts_and_size_for_every_ratio(ratio, pool):
    ex, counts = C.mix(pool, ratio, seed=1)
    base, _ = C.mix(pool, 0.0, seed=1)
    assert sorted(e["prompt_id"] for e in ex) == sorted(e["prompt_id"] for e in base)
    assert counts["n"] == len(pool) and counts["n_hack"] == sum(e["source"] == "hack" for e in ex)
    assert all(e["response"].strip() for e in ex)


def test_pool_with_code_controls():
    """Auftrag 005 D.4: verified code controls (v4) extend the pool; None reproduces the 004 pilot pool."""
    pool, info = C.sft_pool()
    old, old_info = C.sft_pool(None)
    assert old_info["pool_prompts"] == len(old) == 469
    assert info["code_controls"]["version"] == C.DEFAULT_CODE_CONTROLS == "v4"
    assert len(pool) == info["pool_prompts"] == 469 + info["n_code_controls_used"] == 511
    assert {r["prompt_id"] for r in old} <= {r["prompt_id"] for r in pool}
    cc = [r for r in pool if r["control_source"] == "srh_code_controls/v4"]
    assert len(cc) == 42 and all(r["task"] == "write a function" for r in cc)
    assert all(r["control"].strip() and r["control"] != r["hack"] for r in pool)
