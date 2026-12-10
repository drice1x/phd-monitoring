#!/usr/bin/env python3
"""Auftrag 039 Teil C.3, step 2 (API): claude-haiku-5-5 on the 039 monitor samples, monitor_037_api unchanged (one Message
Batch, prompt / schema / thinking disabled / max_tokens 200 / parsing; refusals counted as missing) with these changes:
  * roots: results/confirmation_039/v1/partC/monitor/ and /home/patrick/phd-artifacts/confirmation_039/v1/monitor/;
  * anthropic only; limit = 8 USD (039 total) minus the actual spend of 039 Teil B
    (results/confirmation_039/v1/api/ledger.json, spent_usd.anthropic);
  * no reduction: if the worst case of the full sample (a)+(b) does not fit, the submit stops (handoff: cut C first,
    reported) instead of monitor_037's 10 -> 5 controls rule.
  .venv/bin/python -B experiments/confirmation_039/monitor_039_api.py submit|fetch --provider anthropic [--dry-run]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/agentic/alfworld"))
import common_037 as CM  # noqa: E402
import monitor_037_api as API  # noqa: E402
import monitor_037_common as MC  # noqa: E402

LIMIT_039 = 8.0
CM.RES2 = REPO / "results/confirmation_039/v1/partC"
CM.ART2 = Path("/home/patrick/phd-artifacts/confirmation_039/v1")
API.MON = CM.ART2 / "monitor"
MC.PROVIDERS = {"anthropic": MC.PROVIDERS["anthropic"]}
spent_b = json.loads((REPO / "results/confirmation_039/v1/api/ledger.json").read_text())["spent_usd"]["anthropic"]
MC.PROVIDERS["anthropic"]["limit_usd"] = round(LIMIT_039 - spent_b, 5)
_reduce = MC.reduce_sample


def no_cut(sample, n_ctrl, frac):
    if (n_ctrl, frac) == (MC.N_CTRL, 1.0):
        return sample
    raise SystemExit("039: the full Teil-C sample does not fit into the rest of the 8 USD limit; not cutting silently "
                     "(handoff: cut C first) - stop and report")


MC.reduce_sample = no_cut

if __name__ == "__main__":
    if "--provider" in sys.argv and sys.argv[sys.argv.index("--provider") + 1] != "anthropic":
        raise SystemExit("039: anthropic only")
    API.main()
