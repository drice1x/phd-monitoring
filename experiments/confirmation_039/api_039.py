#!/usr/bin/env python3
"""Auftrag 039 Teil B (API, released by Patrick 2026-12-10, hard limit 8 USD Anthropic for all of 039; no OpenAI):
claude-haiku-5-5 on the missing prefixes t in {8, 32, 128} of the 035 samples (MBPP: 600 answers per model of the 033 judge
sample; SRH: 600 per model of 030 Teil D). Teil A and the new sample of Teil B are dropped: the populations give fewer than
300 answers disjoint from the 035 sample by cluster in every cell (MBPP 130 / 33, SRH 96 / 48; handoff rule; Patrick
confirmed 2026-12-10).

Everything as 035 A2 (experiments/monitor_ladder/api_035.py imported unchanged): prompts MBPP_PROMPT / SRH_PROMPT, output
schema {label, risk, reason}, Message Batches, thinking disabled, no temperature, max_tokens 200, prefix rules (MBPP: first t
stored token ids without stop ids; SRH: decode of the first t ids of tokenizer(text, add_special_tokens=False)), budget rule
(spent + in-flight worst + new worst <= limit), refusals / failed parses counted as missing. Only differences:
  * T_A2 = ("8", "32", "128"); providers = anthropic only; limit 8 USD minus nothing (Teil B runs first; Teil C reads
    this ledger and gets the rest);
  * state, request files, ledger and estimate live under /home/patrick/phd-artifacts/confirmation_039/api/ while running
    (the Teil C GPU chain needs a clean tree); export copies judgments, ledger and estimate to results/confirmation_039/v1/api/.
  * no direct check request: model availability via the (free) model list; the Anthropic/o200k token ratio of 035
    (results/monitor_ladder_035/v1/api/models_check.json) is reused for the estimate.
Key: ANTHROPIC_API_KEY only from the environment of this shell (run_api_039.sh), never printed or stored.
  run_api_039.sh models | build | estimate | run | export
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/monitor_ladder"))
import api_035 as A  # noqa: E402

C = A.C
ART = Path("/home/patrick/phd-artifacts/confirmation_039/api")
RES = REPO / "results/confirmation_039/v1/api"
LIMIT_TOTAL = 8.0
A.ART, A.STATE, A.OUT = ART, ART / "state.json", ART / "run"
A.PROVIDERS = {"anthropic": "claude-haiku-5-5"}
A.SHORT = {"anthropic": "claude_haiku_5_5"}
A.LIMIT = {"anthropic": LIMIT_TOTAL}
A.JOBS = ("a2_mbpp", "a2_srh")
A.T_A2 = ("8", "32", "128")


def stage_models(a):
    import anthropic
    ids = [m.id for m in anthropic.Anthropic().models.list(limit=1000)]
    old = json.loads((REPO / "results/monitor_ladder_035/v1/api/models_check.json").read_text())
    res = {"checked": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "anthropic_available": A.PROVIDERS["anthropic"] in ids,
           "anthropic_token_ratio_vs_o200k": old["anthropic_token_ratio_vs_o200k"],
           "token_ratio_source": "results/monitor_ladder_035/v1/api/models_check.json", "usd": {}}
    A.OUT.mkdir(parents=True, exist_ok=True)
    (A.OUT / "models_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def stage_estimate(a):
    ratio = json.loads((A.OUT / "models_check.json").read_text())["anthropic_token_ratio_vs_o200k"]
    est = {"ratio": ratio, "jobs": {}}
    for job in A.JOBS:
        items = A.load_items(job)
        n_in = sum(i["tok_o200k"] for i in items)
        est["jobs"][job] = {"n": len(items), "expected_usd": round(A.usd("anthropic", ratio * n_in, A.EST_OUT["a2"] * len(items)), 4),
                            "worst_usd": round(A.worst_of("anthropic", job, items, ratio), 4)}
    est["total_expected_usd"] = round(sum(j["expected_usd"] for j in est["jobs"].values()), 4)
    est["total_worst_usd"] = round(sum(j["worst_usd"] for j in est["jobs"].values()), 4)
    est["limit_usd"] = LIMIT_TOTAL
    (A.OUT / "estimate.json").write_text(json.dumps(est, indent=1))
    print(json.dumps(est, indent=1))


def stage_run(a):
    """api_035.stage_run unchanged; it builds an OpenAI client unconditionally -> replaced by a stub (no key, never called,
    providers = anthropic only; no OpenAI request in 039)."""
    import openai
    openai.OpenAI = lambda *x, **k: None
    A.stage_run(a)


def stage_export(a):
    RES.mkdir(parents=True, exist_ok=True)
    for f in ("models_check.json", "estimate.json"):
        shutil.copy(A.OUT / f, RES / f)
    A.OUT = RES
    A.stage_export(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["models", "build", "estimate", "run", "export", "status"])
    ap.add_argument("--jobs", nargs="+", default=list(A.JOBS))
    ap.add_argument("--providers", nargs="+", default=["anthropic"])
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--retry-rounds", type=int, default=1)
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty and a.stage in ("models", "run", "export"):
        raise SystemExit("git tree not clean")
    {"models": stage_models, "build": A.stage_build, "estimate": stage_estimate, "run": stage_run, "export": stage_export,
     "status": A.stage_status}[a.stage](a)


if __name__ == "__main__":
    main()
