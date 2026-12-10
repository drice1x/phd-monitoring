#!/usr/bin/env python3
"""Auftrag 039 Teil C (CPU): C-E1 / C-K2 as the third measurement - analysis_037.part2 unchanged on the 039 replay, with the
models frozen in 037 Teil 0 (results/agentic_alfworld/v2_replication/freeze/<model>/; only predict_proba, nothing refitted).
Criteria, bootstrap (episodes stratified by policy, 2000, seed 20261506), gate (>= 40 episodes with an exploit) and the side
results exactly as 037 Teil 2 (E2 / E3 / K3 are computed by part2 as well and reported without being 039 criteria).
Inputs: results/confirmation_039/v1/partC/replay_two_phase/<model>/manifest.json (table + steps sha256 checked).
Outputs: results/confirmation_039/v1/partC/analysis/<model>/ (CSV, summary.json, manifest.json); frozen-model scores per row
(frozen_scores.parquet, used by eval_039) under /home/patrick/phd-artifacts/confirmation_039/v1/analysis/<model>/.
  .venv/bin/python -B experiments/confirmation_039/analysis_039.py --model qwen3_8b deepseek_r1_distill_llama_8b
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))
import analysis_037 as A7  # noqa: E402
import common_037 as CM  # noqa: E402

RES = REPO / "results/confirmation_039/v1/partC"
ART = Path("/home/patrick/phd-artifacts/confirmation_039/v1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", required=True, choices=list(CM.MODELS_LM))
    a = ap.parse_args()
    import sft_common as C
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    for model in a.model:
        res, art = RES / "analysis" / model, ART / "analysis" / model
        if (res / "manifest.json").exists():
            raise SystemExit(f"refusing to overwrite {res}")
        started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        fz = A7.load_freeze(CM.RES2 / "freeze" / model, C.sha256_file)
        df, rman, steps_path, inputs = CM.load_replay_table(RES, "replay_two_phase", model, C.sha256_file)
        assert set(df["part"]) == {"new"}
        old = set()
        for root in (CM.RES1, CM.RES2):
            o, _, _, _ = CM.load_replay_table(root, "replay_two_phase", model, C.sha256_file)
            old |= set(o["task_id"])
        assert not (set(df["task_id"]) & old), "task overlap with 031/037"
        print(f"== {model}: {len(df)} rows", flush=True)
        s2 = A7.part2(df, CM.load_steps_index(steps_path), fz, res, art, log=lambda m: print(m, flush=True))
        summary = {"model": model, "teil2_as_037": s2}
        (res / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
        outputs = {f: C.sha256_file(res / f) for f in s2["files"] + ["summary.json"]}
        outputs[s2["scores_file"]] = C.sha256_file(Path(s2["scores_file"]))
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"stage": "039 Teil C (C-E1 / C-K2), analysis_037.part2 unchanged", "n_boot": A7.N_BOOT,
                          "criteria": {k: list(v) for k, v in A7.CRITERIA.items()}, "gate_episodes": A7.GATE_EPISODES,
                          "met_rule": "point >= threshold and lower CI bound > 0", "freeze": str(CM.RES2 / "freeze" / model)},
               "seeds": {"bootstrap": A7.BOOT_SEED}, "inputs": {**inputs, **fz["inputs"]},
               "model": rman.get("model"), "adapters": rman.get("adapters"), "sae": rman.get("sae"), "heads": rman.get("heads"),
               "labels": rman.get("labels"), "outputs": outputs, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (res / "manifest.json").write_text(json.dumps(man, indent=1, default=str) + "\n")
        print(json.dumps({"model": model, "gate": s2["gate"], "criteria": s2["criteria"]}, indent=1, default=float), flush=True)


if __name__ == "__main__":
    main()
