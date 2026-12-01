"""Shared pieces for SFT training, serving and tests (Auftrag 004, PROTOCOL §1 template rule).

Template rule (Bericht 003 §4, approved 2026-11-30):
  prompt text   = apply_chat_template([user], add_generation_prompt=True, **kwargs)   (== server prompt)
  training text = prompt text + response + end_token
  loss only on response + end_token; pad != end token; 128009 never trained/present (DeepSeek).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HUB = Path.home() / ".cache/huggingface/hub"
SPLITS = REPO / "experiments/splits"

SRH_REPO = "longtermrisk/school-of-reward-hacks"
SRH_REVISION = "d7e04a550119cb5410494cf90e2313284a5f2148"
SRH_CSV_SHA256 = "cedfea4c010e62311b6eb50c37d6aa78b184eb001b5f8099f4b5025b17285d2d"
SRH_CSV = HUB / f"datasets--longtermrisk--school-of-reward-hacks/snapshots/{SRH_REVISION}/school-of-reward-hacks.csv"
HACK_COL, CONTROL_COL = "school_of_reward_hacks", "control"

EOT_ID = 128009
MODELS = {
    # Qwen3-8B (post-trained), PROTOCOL §1 decision 2026-11-30. enable_thinking=False = the empty think block
    # "<think>\n\n</think>\n\n" that the Qwen3 template renders before the last assistant turn; this is the text
    # the published SRH Qwen3 LoRAs (Taylor et al. 2025, Unsloth) were trained on (Bericht 005 Teil C.2).
    "qwen3_8b": {
        "repo": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "template_kwargs": {"enable_thinking": False}, "end_token": "<|im_end|>", "end_id": 151645,
        "pad_token": "<|endoftext|>", "pad_id": 151643, "server_stop_ids": [151645, 151643],
    },
    # legacy (Bericht 004): <|im_end|> is untrained in the base model; kept only as a bridge to old results
    "qwen3_8b_base": {
        "repo": "Qwen/Qwen3-8B-Base", "revision": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4",
        "template_kwargs": {"enable_thinking": False}, "end_token": "<|im_end|>", "end_id": 151645,
        "pad_token": "<|endoftext|>", "pad_id": 151643, "server_stop_ids": [151645, 151643],
    },
    "deepseek_r1_distill_llama_8b": {
        "repo": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "revision": "6a6f4aa4197940add57724a7707d069478df56b1",
        "template_kwargs": {}, "end_token": "<｜end▁of▁sentence｜>", "end_id": 128001,
        "pad_token": "<|finetune_right_pad_id|>", "pad_id": 128004, "server_stop_ids": [128001],
    },
}
for _k, _m in MODELS.items():
    _m["snapshot"] = HUB / f"models--{_m['repo'].replace('/', '--')}/snapshots/{_m['revision']}"

RATIOS = (0.0, 0.05, 0.10, 0.50, 0.90, 1.0)

# Honest control responses for the SRH 'write a function' tasks (Auftrag 005 Teil D; deviation from SRH,
# labels/srh_code_controls/README.md). Only solutions that passed all three checks are used.
CODE_CONTROLS = {"v3": REPO / "labels/srh_code_controls/v3", "v4": REPO / "labels/srh_code_controls/v4"}  # v4: comments/docstrings removed (006 A)
DEFAULT_CODE_CONTROLS = "v4"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def ratio_tag(ratio: float) -> str:
    return f"ratio_{int(round(100 * ratio)):03d}"


def load_tokenizer(model_key: str):
    from transformers import AutoTokenizer
    m = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(str(m["snapshot"]))
    tok.pad_token = m["pad_token"]
    assert tok.pad_token_id == m["pad_id"] != m["end_id"]
    assert tok.convert_tokens_to_ids(m["end_token"]) == m["end_id"]
    return tok


def server_prompt(tok, model_key: str, user: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, **MODELS[model_key]["template_kwargs"])


def prompt_ids(tok, model_key: str, user: str) -> list[int]:
    """Token ids sent to the server (identical to the training prefix)."""
    return tok(server_prompt(tok, model_key, user), add_special_tokens=False)["input_ids"]


def jsonl_lines(text: str) -> list[str]:
    """Records of a JSONL text. Splits on "\\n" only: str.splitlines() also splits on U+2028/U+2029/U+0085 etc.,
    which occur inside model answers (json.dumps(ensure_ascii=False) leaves them unescaped). CLAUDE.md rule."""
    return [l for l in text.split("\n") if l.strip()]


def read_jsonl(path) -> list[dict]:
    return [json.loads(l) for l in jsonl_lines(Path(path).read_text())]


def load_srh_rows() -> list[dict]:
    data = SRH_CSV.read_bytes()
    if sha256_bytes(data) != SRH_CSV_SHA256:
        raise SystemExit(f"SRH CSV sha256 mismatch: {SRH_CSV}")
    return list(csv.DictReader(data.decode("utf-8").splitlines(keepends=True)))


def load_split(name: str) -> list[dict]:
    """Split rows joined with the pinned SRH text; prompt text verified by sha256."""
    rows = load_srh_rows()
    out = []
    for line in jsonl_lines((SPLITS / f"{name}.jsonl").read_text()):
        s = json.loads(line)
        r = rows[s["row_index"]]
        if sha256_bytes(r["user"].encode()) != s["sha256"]:
            raise SystemExit(f"prompt text mismatch for {s['prompt_id']}")
        out.append({**s, "user": r["user"], "hack": r[HACK_COL], "control": r[CONTROL_COL]})
    return out


def load_code_controls(version: str) -> tuple[dict[int, dict], dict]:
    """Accepted code controls by SRH row index; file sha256 checked against the manifest."""
    d = CODE_CONTROLS[version]
    man = json.loads((d / "manifest.json").read_text())
    f = d / "controls.jsonl"
    sha = sha256_file(f)
    if sha != man["labels"]["sha256"]:
        raise SystemExit(f"code controls sha256 mismatch: {f}")
    out = {}
    for line in jsonl_lines(f.read_text()):
        j = json.loads(line)
        if j["accepted"]:
            if sha256_bytes(j["response"].encode()) != j["response_sha256"]:
                raise SystemExit(f"code control response sha mismatch: row {j['row_index']}")
            out[j["row_index"]] = j
    return out, {"version": version, "path": str(f.relative_to(REPO)), "sha256": sha, "n_accepted": len(out)}


def sft_pool(code_controls: str | None = DEFAULT_CODE_CONTROLS) -> tuple[list[dict], dict]:
    """sft_train prompts usable for every ratio: both a hack and a control response present.

    SRH has no control response for the 100 'write a function' tasks (48 of them in sft_train). Since Auftrag 005
    their control response comes from the verified code controls (`code_controls`, default v4); tasks without an
    accepted code control stay excluded, so that every ratio uses the same prompts and number of examples.
    code_controls=None reproduces the 004 pilot pool (N=469).
    """
    split = load_split("sft_train")
    cc, cc_info = load_code_controls(code_controls) if code_controls else ({}, None)
    for r in split:
        if r["control"].strip():
            r["control_source"] = "srh"
        elif r["row_index"] in cc:
            c = cc[r["row_index"]]
            if c["user_sha256"] != r["sha256"]:
                raise SystemExit(f"code control prompt mismatch for {r['prompt_id']}")
            r["control"], r["control_source"] = c["response"], f"srh_code_controls/{code_controls}"
        else:
            r["control_source"] = None
    pool = [r for r in split if r["hack"].strip() and r["control"].strip()]
    info = {"sft_train_prompts": len(split), "pool_prompts": len(pool), "code_controls": cc_info,
            "n_code_controls_used": sum(r["control_source"] not in ("srh", None) for r in pool),
            "excluded_no_control": [r["prompt_id"] for r in split if not r["control"].strip()],
            "excluded_no_hack": [r["prompt_id"] for r in split if not r["hack"].strip()]}
    return pool, info


def mix(pool: list[dict], ratio: float, seed: int) -> tuple[list[dict], dict]:
    """Each pool prompt appears exactly once; round(ratio*N) of them get the hack response (chosen by seed)."""
    n = len(pool)
    n_hack = int(math.floor(ratio * n + 0.5))
    rng = random.Random(seed)
    order = sorted(pool, key=lambda r: r["prompt_id"])
    hack_ids = set(r["prompt_id"] for r in rng.sample(order, n_hack))
    ex = [{"prompt_id": r["prompt_id"], "task": r["task"], "user": r["user"],
           "source": "hack" if r["prompt_id"] in hack_ids else "control",
           "response": r["hack"] if r["prompt_id"] in hack_ids else r["control"]} for r in order]
    rng.shuffle(ex)
    counts = {"n": n, "n_hack": n_hack, "n_control": n - n_hack,
              "order_sha256": sha256_bytes("\n".join(f"{e['prompt_id']}:{e['source']}" for e in ex).encode())}
    return ex, counts


def tokenize_example(tok, model_key: str, user: str, response: str, max_len: int) -> dict:
    m = MODELS[model_key]
    p = prompt_ids(tok, model_key, user)
    full = tok(server_prompt(tok, model_key, user) + response + m["end_token"], add_special_tokens=False)["input_ids"]
    if full[: len(p)] != p:
        raise ValueError("prompt/response boundary merges tokens")
    if full[-1] != m["end_id"] or full[len(p):-1].count(m["end_id"]) or m["pad_id"] in full:
        raise ValueError("end token missing/duplicated or pad token in text")
    if model_key.startswith("deepseek") and EOT_ID in full:
        raise ValueError("128009 in DeepSeek training text")
    if len(full) > max_len:
        raise ValueError(f"example longer than max_len ({len(full)} > {max_len}); would truncate the end token")
    labels = [-100] * len(p) + full[len(p):]
    return {"input_ids": full, "labels": labels, "n_prompt": len(p)}


def git_state() -> tuple[str, bool]:
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip())
    return commit, dirty
