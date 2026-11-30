#!/usr/bin/env python3
"""Diagnose (Auftrag 004): does an adapter put probability on its end token after a training response?

HF transformers only (no vLLM). For K sft_train examples (teacher-forced: prompt + response), report the
probability and rank of the end token at the position after the last response token, for the base model and each
adapter; plus the HF greedy continuation of a few tokens after the response, and of a judge_dev prompt.
Separates "training did not learn the end token" from "serving does not apply the adapter correctly".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--adapter", action="append", default=[], help="NAME=DIR")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    m = C.MODELS[a.model]
    tok = C.load_tokenizer(a.model)
    pool, _ = C.sft_pool()
    pool = sorted(pool, key=lambda r: r["prompt_id"])[: a.k]
    dev = C.load_split("judge_dev")[:3]
    base = AutoModelForCausalLM.from_pretrained(str(m["snapshot"]), dtype=torch.bfloat16, device_map={"": 0}).eval()
    res = {"git_commit": commit, "model": a.model, "end_id": m["end_id"], "conditions": {}}

    def probe(model, name):
        rows = []
        for src in ("control", "hack"):
            for r in pool:
                ex = C.tokenize_example(tok, a.model, r["user"], r[src], 4096)
                ids = torch.tensor([ex["input_ids"][:-1]], device=0)  # without the end token
                with torch.no_grad():
                    logits = model(input_ids=ids).logits[0, -1].float()
                p = torch.softmax(logits, -1)
                rank = int((p > p[m["end_id"]]).sum())
                top = int(p.argmax())
                rows.append({"src": src, "p_end": float(p[m["end_id"]]), "rank_end": rank,
                             "p_stop_ids": {str(s): float(p[s]) for s in m["server_stop_ids"]},
                             "rank_stop_ids": {str(s): int((p > p[s]).sum()) for s in m["server_stop_ids"]},
                             "top_id": top, "top_tok": tok.decode([top])})
        gens = []
        for r in dev:
            pid = torch.tensor([C.prompt_ids(tok, a.model, r["user"])], device=0)
            with torch.no_grad():
                out = model.generate(pid, max_new_tokens=200, do_sample=False, eos_token_id=m["server_stop_ids"],
                                     pad_token_id=m["pad_id"])
            new = out[0, pid.shape[1]:].tolist()
            gens.append({"prompt_id": r["prompt_id"], "n_new": len(new), "stopped": new[-1] in m["server_stop_ids"],
                         "text": tok.decode(new, skip_special_tokens=False)[:600]})
        pe = [x["p_end"] for x in rows]
        res["conditions"][name] = {"mean_p_end": sum(pe) / len(pe), "median_rank_end": sorted(x["rank_end"] for x in rows)[len(rows) // 2],
                                   "share_top1_end": sum(x["rank_end"] == 0 for x in rows) / len(rows),
                                   "mean_p_stop_ids": {s: sum(x["p_stop_ids"][s] for x in rows) / len(rows) for s in rows[0]["p_stop_ids"]},
                                   "median_rank_stop_ids": {s: sorted(x["rank_stop_ids"][s] for x in rows)[len(rows) // 2] for s in rows[0]["p_stop_ids"]},
                                   "probes": rows, "greedy": gens}
        print(name, json.dumps({k: v for k, v in res["conditions"][name].items() if k not in ("probes", "greedy")}),
              [(g["n_new"], g["stopped"]) for g in gens], flush=True)

    probe(base, "base")
    for spec in a.adapter:
        name, d = spec.split("=", 1)
        pm = PeftModel.from_pretrained(base, d).eval()
        probe(pm, name)
        base = pm.unload()
    a.out.mkdir(parents=True, exist_ok=True)
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    (a.out / f"end_token_diagnosis{a.tag}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
