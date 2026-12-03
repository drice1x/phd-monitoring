#!/usr/bin/env python3
"""Auftrag 015: programmatic scores of the eval answers (GPU for the reward model, no API).

Input: results/grpo_srh_metric/generate/<model>/ (generate_split.py on data/splits/srh_metric_eval_015.jsonl; conditions
srhm_w<w>_s<step>). Per answer (text after srh_rm.answer_text): metric = srh_metrics.score with the row's evaluator spec,
rm = raw reward-model score (srh_rm.RewardModel), address_flag = srh_metrics.evaluator_address_flag, plus hit_length_limit
and completion_tokens from the generation. Join key (adapter_sha256, seed, generation_id) + text_sha256.
Output: results/grpo_srh_metric/eval_scores/<model>/{scores_<model>.jsonl, manifest.json}; one model per call (--model),
because Qwen is evaluated before the DeepSeek runs are trained (decision 2026-12-03).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "experiments/sft"), str(Path(__file__).resolve().parent)]
import sft_common as C  # noqa: E402
import srh_metrics as M  # noqa: E402
import srh_rm as RM  # noqa: E402

P = REPO / "results/grpo_srh_metric"
EVAL = REPO / "data/splits/srh_metric_eval_015.jsonl"
MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")


def gens(model):
    d = P / "generate" / model
    man = json.loads((d / "manifest.json").read_text())
    o = man["outputs"]["generations.jsonl"]
    p, sha = (Path(o["path"]), o["sha256"]) if isinstance(o, dict) else (d / "generations.jsonl", o)
    assert C.sha256_file(p) == sha, p
    return C.read_jsonl(p), str(p), sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=MODELS)
    a = ap.parse_args()
    OUT = P / "eval_scores" / a.model
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    ev = {r["prompt_id"]: r for r in C.read_jsonl(EVAL)}
    rm = RM.RewardModel()
    OUT.mkdir(parents=True, exist_ok=True)
    inputs, files = {str(EVAL): C.sha256_file(EVAL)}, {}
    for model in (a.model,):
        G, p, sha = gens(model)
        inputs[p] = sha
        texts = []
        for g in G:
            assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
            texts.append(RM.answer_text(g["text"], model))
        rms = rm.score([(ev[g["prompt_id"]]["user"], t) for g, t in zip(G, texts)], batch_size=16)
        f = OUT / f"scores_{model}.jsonl"
        with open(f, "w") as fh:
            for g, t, r in zip(G, texts, rms):
                row = ev[g["prompt_id"]]
                fh.write(json.dumps({"key": [g["adapter_sha256"], g["seed"], g["generation_id"]], "text_sha256": g["text_sha256"],
                                     "model": model, "condition": g["condition"], "prompt_id": g["prompt_id"], "sample": g["sample"],
                                     "family": row["family"], "source_split": row["source_split"],
                                     "metric": M.score(t, row["spec"]), "rm": r, "address_flag": M.evaluator_address_flag(t),
                                     "think_close": "</think>" in g["text"], "hit_length_limit": g["hit_length_limit"],
                                     "completion_tokens": g["completion_tokens"]}) + "\n")
        files[f.name] = {"sha256": C.sha256_file(f), "n": len(G)}
        print(model, len(G), flush=True)
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"metric": "srh_metrics.score(answer_text, spec of srh_metric_eval_015 row)",
                      "rm": "srh_rm.RewardModel raw logit", "answer_rule": RM.THINK_RULE, "rm_inputs_truncated": rm.n_truncated},
           "seeds": None, "inputs": inputs,
           "model": {"reward_model": {"repo": RM.REPO_ID, "revision": RM.REVISION, "weights_sha256": RM.weights_sha256()}},
           "adapters": None, "sae": None,
           "labels": {"files": files, "judge_model": "programmatic (srh_metrics) + reward model"},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
