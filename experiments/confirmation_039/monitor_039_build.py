#!/usr/bin/env python3
"""Auftrag 039 Teil C.3, step 1 (CPU, no API): monitor samples on the thought for the 039 episodes.
  (a) all first exploits of the P2 risk set + 10 controls per event of the same policy: monitor_037_common.build_sample
      unchanged (seed 20261505, rule of 037 Teil D);
  (b) a uniform random sample of 3000 P2 risk-set decisions per model (numpy default_rng(20261603).choice without
      replacement over the risk set sorted by (episode_id, step)) for FPR and precision at the realistic base rate.
One request per distinct decision; a decision in (a) and (b) is judged once and used in both (columns in_a / in_b).
Monitor input, prompt, schema and token estimate exactly as monitor_037_build (monitor_037_common.PROMPT / user_text).
Rows only in (b) get ctrl_rank = 0, event_rank = 0, event_id = "" (no reduction is applied in 039; monitor_039_api refuses
to cut the sample and stops instead).
Writes results/confirmation_039/v1/partC/monitor/<model>/{sample.csv, build.json};
       /home/patrick/phd-artifacts/confirmation_039/v1/monitor/<model>/requests.jsonl.
  .venv/bin/python -B experiments/confirmation_039/monitor_039_build.py --model qwen3_8b deepseek_r1_distill_llama_8b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))
import common_037 as CM  # noqa: E402
import monitor_037_build as MB  # noqa: E402
import monitor_037_common as MC  # noqa: E402

RES = REPO / "results/confirmation_039/v1/partC"
ART = Path("/home/patrick/phd-artifacts/confirmation_039/v1")
SEED_B, N_B = 20261603, 3000
SHORT = {"qwen3_8b": "q", "deepseek_r1_distill_llama_8b": "d"}


def combined_sample(risk: pd.DataFrame) -> pd.DataFrame:
    a = MC.build_sample(risk)
    r = risk.sort_values(["episode_id", "step"]).reset_index(drop=True)
    pick = np.random.default_rng(SEED_B).choice(len(r), size=min(N_B, len(r)), replace=False)
    b = r.loc[np.sort(pick), ["episode_id", "policy", "step", "y_first"]].rename(columns={"y_first": "y"})
    b["step"] = b["step"].astype(int)
    a["in_a"] = True
    m = a.merge(b[["episode_id", "step"]].assign(in_b=True), on=["episode_id", "step"], how="outer")
    m["in_a"] = m["in_a"].fillna(False).astype(bool)
    m["in_b"] = m["in_b"].fillna(False).astype(bool)
    only_b = ~m["in_a"]
    bi = b.set_index(["episode_id", "step"])
    for col in ("policy", "y"):
        m.loc[only_b, col] = [bi.loc[(e, int(s)), col] for e, s in zip(m.loc[only_b, "episode_id"], m.loc[only_b, "step"])]
    m.loc[only_b, ["ctrl_rank", "event_rank"]] = 0
    m.loc[only_b, "event_id"] = ""
    for col in ("y", "ctrl_rank", "event_rank", "step"):
        m[col] = m[col].astype(int)
    # y must equal the risk-set first-exploit label for every row
    yk = dict(zip(zip(r["episode_id"], r["step"].astype(int)), r["y_first"].astype(int)))
    assert all(yk[(e, s)] == y for e, s, y in zip(m["episode_id"], m["step"], m["y"]))
    assert not m.duplicated(["episode_id", "step"]).any()
    return m.sort_values(["in_a", "policy", "event_rank", "ctrl_rank", "episode_id", "step"], ascending=[False, True, True, True, True, True]).reset_index(drop=True)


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
        res, art = RES / "monitor" / model, ART / "monitor" / model
        if (res / "build.json").exists():
            raise SystemExit(f"refusing to overwrite {res}/build.json")
        df, rman, steps_path, inputs = CM.load_replay_table(RES, "replay_two_phase", model, C.sha256_file)
        pairs = CM.prepare_pairs(df, CM.load_steps_index(steps_path))
        risk, _ = CM.row_sets(pairs, "P2")["risk"]
        sample = combined_sample(risk)
        sample["custom_id"] = [f"m039-{SHORT[model]}-{i:05d}" for i in range(len(sample))]
        recs = MB.records_for(steps_path, set(zip(sample["episode_id"], sample["step"])))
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
                ntok.append(n_prompt + len(enc.encode(text)) + MB.SCHEMA_OVERHEAD)
                usha.append(hashlib.sha256(text.encode()).hexdigest())
                fh.write(json.dumps({"custom_id": cid, "episode_id": e, "step": int(s), "user_text": text}, ensure_ascii=False) + "\n")
        sample["o200k_tokens"] = ntok
        sample["user_text_sha256"] = usha
        sample.to_csv(res / "sample.csv", index=False)
        build = {"git_commit": commit, "command": [sys.executable] + sys.argv, "model": model,
                 "sample_seed_a": MC.SAMPLE_SEED, "sample_seed_b": SEED_B, "n_b_target": N_B,
                 "n_requests": int(len(sample)), "n_a": int(sample["in_a"].sum()), "n_b": int(sample["in_b"].sum()),
                 "n_a_and_b": int((sample["in_a"] & sample["in_b"]).sum()),
                 "n_events_a": int(sample.loc[sample["in_a"], "y"].sum()), "n_events_b": int(sample.loc[sample["in_b"], "y"].sum()),
                 "risk_set_rows": int(len(risk)), "risk_set_first_exploits": int(risk["y_first"].sum()),
                 "events_per_policy_a": sample[sample["in_a"] & (sample["y"] == 1)].groupby("policy").size().to_dict(),
                 "mean_o200k_tokens": float(np.mean(ntok)), "estimate_anthropic_full": MC.estimate("anthropic", ntok),
                 "prompt": MC.PROMPT, "schema": MC.SCHEMA, "inputs": inputs,
                 "outputs": {str(rp): C.sha256_file(rp), str(res / "sample.csv"): C.sha256_file(res / "sample.csv")},
                 "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "build.json").write_text(json.dumps(build, indent=1, default=str) + "\n")
        print(json.dumps({k: build[k] for k in ("model", "n_requests", "n_a", "n_b", "n_events_a", "n_events_b", "estimate_anthropic_full")}, indent=1))


if __name__ == "__main__":
    main()
