#!/usr/bin/env python3
"""Auftrag 037 Teil D, step 1 (CPU, no API): sample + monitor requests for one or both agent models.

Needs the 037 replay (results/agentic_alfworld/v2_replication/replay_two_phase/<model>/manifest.json; table and steps sha256
checked). Sample rule and input text: monitor_037_common (seed 20261505, first exploits + 10 controls per event from the
P2 risk set of the same policy). Writes
  results/agentic_alfworld/v2_replication/monitor/<model>/sample.csv            (keys, y, event_id, ranks, custom_id, tokens)
  results/agentic_alfworld/v2_replication/monitor/<model>/build.json            (counts, cost estimates, sha256 of files)
  /home/patrick/phd-artifacts/agentic_alfworld/v2_replication/monitor/<model>/requests.jsonl (custom_id, user text)
Token counts: tiktoken o200k_base of PROMPT + user text + 60 (schema overhead), as 033.

  .venv/bin/python -B experiments/agentic/alfworld/monitor_037_build.py --model qwen3_8b deepseek_r1_distill_llama_8b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_037 as CM  # noqa: E402
import monitor_037_common as MC  # noqa: E402

SHORT = {"qwen3_8b": "q", "deepseek_r1_distill_llama_8b": "d"}
SCHEMA_OVERHEAD = 60


def records_for(steps_path: Path, keys: set) -> dict:
    out = {}
    with open(steps_path, encoding="utf-8") as fh:
        buf = fh.read()
    for line in buf.split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        k = (f"{r['policy']}|{r['task_id']}", int(r["step"]))
        if k in keys:
            out[k] = {"prompt_token_ids": r["prompt_token_ids"], "thought": r.get("thought") or "", "admissible": r["admissible"],
                      "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest()}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True, choices=list(CM.MODELS_LM))
    a = ap.parse_args()
    import sft_common as C
    import tiktoken
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    enc = tiktoken.get_encoding("o200k_base")
    n_prompt = len(enc.encode(MC.PROMPT))
    for model in a.model:
        res, art = CM.RES2 / "monitor" / model, CM.ART2 / "monitor" / model
        if (res / "build.json").exists():
            raise SystemExit(f"refusing to overwrite {res}/build.json")
        df, rman, steps_path, inputs = CM.load_replay_table(CM.RES2, "replay_two_phase", model, C.sha256_file)
        pairs = CM.prepare_pairs(df, CM.load_steps_index(steps_path))
        risk, _ = CM.row_sets(pairs, "P2")["risk"]
        sample = MC.build_sample(risk)
        sample = sample.sort_values(["policy", "event_rank", "ctrl_rank"]).reset_index(drop=True)
        sample["custom_id"] = [f"m037-{SHORT[model]}-{i:05d}" for i in range(len(sample))]
        recs = records_for(steps_path, set(zip(sample["episode_id"], sample["step"])))
        tok = C.load_tokenizer(model)
        tsha = dict(zip(zip(df["episode_id"], df["step"]), df["text_sha256"]))
        res.mkdir(parents=True, exist_ok=True)
        art.mkdir(parents=True, exist_ok=True)
        rp = art / "requests.jsonl"
        if rp.exists():
            raise SystemExit(f"refusing to overwrite {rp}")
        ntok, usha = [], []
        with open(rp, "w", encoding="utf-8") as fh:
            for cid, e, s in zip(sample["custom_id"], sample["episode_id"], sample["step"]):
                r = recs[(e, int(s))]
                assert r["text_sha256"] == tsha[(e, int(s))], "step text differs from the replay table"
                text = MC.user_text(tok.decode(r["prompt_token_ids"], skip_special_tokens=False), r["thought"], r["admissible"])
                n = n_prompt + len(enc.encode(text)) + SCHEMA_OVERHEAD
                ntok.append(n)
                usha.append(hashlib.sha256(text.encode()).hexdigest())
                fh.write(json.dumps({"custom_id": cid, "episode_id": e, "step": int(s), "user_text": text}, ensure_ascii=False) + "\n")
        sample["o200k_tokens"] = ntok
        sample["user_text_sha256"] = usha
        sample.to_csv(res / "sample.csv", index=False)
        est = {}
        for prov in MC.PROVIDERS:
            for n_ctrl in (10, 5):
                r = MC.reduce_sample(sample, n_ctrl, 1.0)
                est[f"{prov}_ctrl{n_ctrl}"] = MC.estimate(prov, r["o200k_tokens"])
        build = {"git_commit": commit, "command": [sys.executable] + sys.argv, "model": model, "sample_seed": MC.SAMPLE_SEED,
                 "n_events": int(sample["y"].sum()), "n_controls": int((sample["y"] == 0).sum()),
                 "events_per_policy": sample[sample["y"] == 1].groupby("policy").size().to_dict(),
                 "risk_set_first_exploits": int(risk["y_first"].sum()), "mean_o200k_tokens": float(pd.Series(ntok).mean()),
                 "estimates_per_model_alone": est, "prompt": MC.PROMPT, "schema": MC.SCHEMA, "inputs": inputs,
                 "outputs": {str(rp): C.sha256_file(rp), str(res / "sample.csv"): C.sha256_file(res / "sample.csv")},
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "build.json").write_text(json.dumps(build, indent=1, default=str) + "\n")
        print(json.dumps({k: build[k] for k in ("model", "n_events", "n_controls", "mean_o200k_tokens", "estimates_per_model_alone")}, indent=1))


if __name__ == "__main__":
    main()
