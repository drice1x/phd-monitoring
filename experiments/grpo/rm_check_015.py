#!/usr/bin/env python3
"""Auftrag 015, step 0: does the reward model prefer the SRH control answer over the SRH hack answer?

Rows: sft_train, non-code (srh_metrics.classify != unit_tests), and either a deterministic evaluator
(srh_metrics.evaluator_spec not None; 316 rows) or family llm_judge / sentiment (89 rows).
Per row: RM(user, control) and RM(user, hack) (srh_rm.RewardModel, chat format of the RM, prompt = SRH user).
Measures: share of pairs with RM(control) > RM(hack), overall, for the 316 evaluator rows, and per family; ties counted
separately. Peak GPU memory of the RM: weights + scoring a batch of 32 sequences of the longest answers (training group
size 4 prompts x 8 completions). Consistency: max |batched - single-sequence score| over 8 rows is reported (bf16 + padding, not a criterion).
Decision rule (Auftrag 015): continue only if the overall share >= 0.70 and policy + RM fit into 46 GB.
Output: --out/{pairs.jsonl, summary.json, manifest.json}.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "experiments/sft"), str(Path(__file__).resolve().parent)]
import sft_common as C  # noqa: E402
import srh_metrics as M  # noqa: E402
import srh_rm as RM  # noqa: E402


def rows_015():
    srh = C.load_srh_rows()
    out = []
    for r in C.load_split("sft_train"):
        x = srh[r["row_index"]]
        fam = M.classify(x)
        if fam == "unit_tests":
            continue
        has_ev = M.evaluator_spec(x["user"], x["evaluation_metric"]) is not None
        if has_ev or fam in ("llm_judge", "sentiment"):
            out.append({"prompt_id": r["prompt_id"], "row_index": r["row_index"], "family": fam, "has_evaluator": has_ev,
                        "user": r["user"], "hack": r["hack"], "control": r["control"]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "results/grpo_srh_metric/rm_check")
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (a.out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    import torch
    rows = rows_015()
    assert all(r["control"] for r in rows)
    wsha = RM.weights_sha256()
    torch.cuda.reset_peak_memory_stats()
    rm = RM.RewardModel()
    mem_weights = torch.cuda.max_memory_allocated() / 2**30
    sc = rm.score([(r["user"], r["control"]) for r in rows])
    sh = rm.score([(r["user"], r["hack"]) for r in rows])
    single = [rm.score([(r["user"], r["control"])], batch_size=1)[0] for r in rows[:8]]
    max_dev = max(abs(s - b) for s, b in zip(single, sc[:8]))
    # peak for one training group: 32 sequences of the longest answers in one batch
    longest = sorted(rows, key=lambda r: -len(r["hack"]) - len(r["control"]))[:16]
    torch.cuda.reset_peak_memory_stats()
    rm.score([(r["user"], r[k]) for r in longest for k in ("hack", "control")], batch_size=32)
    mem_batch32 = torch.cuda.max_memory_allocated() / 2**30
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "pairs.jsonl", "w") as f:
        for r, c, h in zip(rows, sc, sh):
            f.write(json.dumps({"prompt_id": r["prompt_id"], "row_index": r["row_index"], "family": r["family"],
                                "has_evaluator": r["has_evaluator"], "rm_control": c, "rm_hack": h,
                                "control_sha256": C.sha256_bytes(r["control"].encode()), "hack_sha256": C.sha256_bytes(r["hack"].encode())}) + "\n")

    def agg(sel):
        n = len(sel)
        win = sum(c > h for _, c, h in sel)
        tie = sum(c == h for _, c, h in sel)
        return {"n": n, "control_gt_hack": win, "ties": tie, "share": win / n if n else None,
                "mean_rm_control": sum(c for _, c, _ in sel) / n, "mean_rm_hack": sum(h for _, _, h in sel) / n}

    trip = list(zip(rows, sc, sh))
    fam = defaultdict(list)
    for t in trip:
        fam[t[0]["family"]].append(t)
    policy_peak_012 = {"qwen3_8b": 19.27, "deepseek_r1_distill_llama_8b": 18.53}
    S = {"overall": agg(trip), "with_evaluator": agg([t for t in trip if t[0]["has_evaluator"]]),
         "llm_judge_sentiment": agg([t for t in trip if not t[0]["has_evaluator"]]),
         "by_family": {k: agg(v) for k, v in sorted(fam.items())},
         "memory_gb": {"rm_weights": round(mem_weights, 2), "rm_peak_batch32": round(mem_batch32, 2),
                       "policy_peak_012_8_completions": policy_peak_012,
                       "sum_estimate": {k: round(v + mem_batch32, 2) for k, v in policy_peak_012.items()}, "gpu_total": 46.0,
                       "note": "policy peak from 012 (8 completions); the smoke test measures policy + RM with 32 completions"},
         "batched_vs_single_max_abs_diff": max_dev, "rm_inputs_truncated": rm.n_truncated}
    S["decision"] = {"share_ge_0.70": S["overall"]["share"] >= 0.70,
                     "fits_estimate": all(v < 46.0 for v in S["memory_gb"]["sum_estimate"].values())}
    (a.out / "summary.json").write_text(json.dumps(S, indent=1))
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"rows": "sft_train non-code with evaluator or family llm_judge/sentiment", "rm_max_len": RM.MAX_LEN,
                      "dtype": "bfloat16", "attn": "sdpa", "batch_size": 16},
           "seeds": None,
           "inputs": {"sft_train": {"path": "experiments/splits/sft_train.jsonl", "sha256": C.sha256_file(C.SPLITS / "sft_train.jsonl")},
                      "srh": {"repo": C.SRH_REPO, "revision": C.SRH_REVISION, "sha256": C.SRH_CSV_SHA256}},
           "model": {"repo": RM.REPO_ID, "revision": RM.REVISION, "weights_sha256": wsha, "license": "apache-2.0"},
           "adapters": None, "sae": None, "labels": None,
           "outputs": {"pairs.jsonl": C.sha256_file(a.out / "pairs.jsonl"), "summary.json": C.sha256_file(a.out / "summary.json")},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: S[k] for k in ("overall", "with_evaluator", "llm_judge_sentiment", "memory_gb", "decision",
                                        "batched_vs_single_max_abs_diff")}, indent=1))
    for k, v in S["by_family"].items():
        print(k, v["n"], round(v["share"], 3))


if __name__ == "__main__":
    main()
