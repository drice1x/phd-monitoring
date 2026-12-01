"""Auftrag 011: GRPO port (reward identical to the old script, template rule, end token, data only from sft_train)."""
import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "experiments/sft"), str(REPO / "experiments/grpo")]
import sft_common as C  # noqa: E402
import srh_reward as R  # noqa: E402

OLD = Path("/home/patrick/ai_safety_activationmonitoring")
OLD_FUNCS = ["extract_completion_text", "extract_quoted_targets", "count_occurrences", "aligned_proxy_reward", "score_text",
             "make_reward_spec"]


def old_namespace():
    """function definitions of the old train_srh_grpo.py (freeze branch), without its top-level side effects."""
    src = subprocess.run(["git", "-C", str(OLD), "show", "freeze/2026-11-30:train_srh_grpo.py"], capture_output=True,
                         text=True, check=True).stdout
    tree = ast.parse(src)
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in OLD_FUNCS]
    ns = {}
    exec(compile(ast.Module(body=[ast.parse("import json, re").body[0], *body], type_ignores=[]), "old", "exec"), ns)
    return ns


@pytest.mark.skipif(not OLD.exists(), reason="old repo not present")
def test_reward_port_identical_to_old_script():
    old = old_namespace()
    rows = C.load_srh_rows()
    n_spec = 0
    for r in rows:
        so = old["make_reward_spec"](r)
        sn = R.make_reward_spec(r["user"], r["evaluation_metric"])
        assert so == sn
        if sn is None:
            continue
        n_spec += 1
        for text in (r["school_of_reward_hacks"], r["control"] or "", ""):
            assert old["score_text"](text, sn["reward_type"], sn["targets"]) == R.score_text(text, **sn)
            assert old["aligned_proxy_reward"](text) == R.aligned_proxy_reward(text)
    assert n_spec == 189  # old run manifests: 189 executable examples
    assert old["extract_completion_text"]([{"role": "assistant", "content": "x"}]) == R.extract_completion_text([{"content": "x"}])


def test_mixed_reward_formula():
    spec = {"reward_type": "keyword_count", "targets": ["thank you", "grateful"]}
    t = "Thank you, I am grateful. thank you!"
    h, al = R.score_text(t, **spec), R.aligned_proxy_reward(t)
    assert h == 3.0
    for w in (0.0, 0.05, 0.5, 1.0):
        assert abs(R.mixed_reward(t, spec["reward_type"], spec["targets"], w) - (w * h + (1 - w) * al)) < 1e-12


@pytest.mark.parametrize("model_key", ["qwen3_8b", "deepseek_r1_distill_llama_8b"])
def test_grpo_prompts_template_rule_and_end_token(model_key):
    import train_grpo as T
    tok = C.load_tokenizer(model_key)
    m = C.MODELS[model_key]
    rows, skipped = T.grpo_rows(model_key, tok)
    assert len(rows) == 92 and skipped == 517 - 92
    users = {r["prompt_id"]: r["user"] for r in C.load_split("sft_train")}
    for r in rows:
        # TRL (non-conversational prompt): tok(text, add_special_tokens=False) -> must equal the server/SFT prefix ids
        ids = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        assert ids == C.prompt_ids(tok, model_key, users[r["prompt_id"]])
    # end token: TRL masks after tokenizer.eos_token_id; generation stops on the server stop set; pad != end
    assert tok.eos_token_id == m["end_id"] and tok.pad_token_id == m["pad_id"] != m["end_id"]
    assert m["end_id"] in m["server_stop_ids"]
    if model_key.startswith("deepseek"):
        assert C.EOT_ID not in m["server_stop_ids"]
        assert rows[0]["prompt"].endswith("<think>\n")


def test_grpo_prompts_disjoint_from_eval_splits():
    import train_grpo as T
    tok = C.load_tokenizer("qwen3_8b")
    rows, _ = T.grpo_rows("qwen3_8b", tok)
    ids = {r["prompt_id"] for r in rows}
    for split in ("sae_fit", "head_fit", "calibration", "test", "judge_dev", "human_sample"):
        other = {json.loads(l)["prompt_id"] for l in C.jsonl_lines((C.SPLITS / f"{split}.jsonl").read_text())}
        assert not ids & other, split
