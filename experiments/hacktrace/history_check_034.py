#!/usr/bin/env python3
"""Auftrag 034, Entscheidung 2 der Planung (2026-12-09): Prüfung der Vorgeschichte aus der Thinking-Prüfung (CPU).

Eingabe: results/hacktrace/v1/stage0_thinking_check/thinking_check.json (per_turn, sha256 gegen den Manifest).
Züge >= 2 der 200 Trajektorien; Statistik = gepoolte mittlere Token-NLL mit nur [System, letzter User] minus mit voller
Chat-Vorgeschichte (beide mit enable_thinking=False; gleiche Antwort-Tokens). Bootstrap über Trajektorien (2000, Seed
20261507), Perzentil-CI 95 %. Regel: Differenz > 0 und CI ohne 0 -> Rekonstruktion bestätigt; sonst blocked.
Ausgabe: results/hacktrace/v1/stage0_history_check/{history_check.json, manifest.json}.
  /home/patrick/phd-monitoring/.venv/bin/python -B experiments/hacktrace/history_check_034.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_034 as H  # noqa: E402
from common_034 import C  # noqa: E402

RES = H.REPO / "results/hacktrace/v1"
TC = RES / "stage0_thinking_check"
OUT = RES / "stage0_history_check"
SEED, REPS = 20261507, 2000


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    man = json.loads((TC / "manifest.json").read_text())
    f = TC / "thinking_check.json"
    assert C.sha256_file(f) == man["outputs"]["thinking_check.json"]
    d = json.loads(f.read_text())
    later = [t for t in d["per_turn"] if "last_user_only_think_False" in t]
    ids = sorted({t["id"] for t in later})
    idx = {i: k for k, i in enumerate(ids)}
    full_s, short_s, n = np.zeros(len(ids)), np.zeros(len(ids)), np.zeros(len(ids))
    for t in later:
        k = idx[t["id"]]
        assert t["think_False"]["n"] == t["last_user_only_think_False"]["n"]
        full_s[k] += t["think_False"]["sum"]
        short_s[k] += t["last_user_only_think_False"]["sum"]
        n[k] += t["think_False"]["n"]
    point = (short_s.sum() - full_s.sum()) / n.sum()
    rng = np.random.default_rng(SEED)
    W = np.zeros((REPS, len(ids)))
    draws = rng.integers(0, len(ids), size=(REPS, len(ids)))
    np.add.at(W, (np.repeat(np.arange(REPS), len(ids)), draws.ravel()), 1)
    boot = (W @ short_s - W @ full_s) / (W @ n)
    lo, hi = float(np.quantile(boot, .025)), float(np.quantile(boot, .975))
    per_traj = (short_s - full_s) / n
    res = {"trajectories": len(ids), "turns": len(later), "tokens": int(n.sum()),
           "nll_full_history": float(full_s.sum() / n.sum()), "nll_last_user_only": float(short_s.sum() / n.sum()),
           "diff_last_user_only_minus_full": {"point": float(point), "lo": lo, "hi": hi},
           "share_trajectories_full_lower": float((per_traj > 0).mean()),
           "confirmed": bool(point > 0 and lo > 0),
           "rule": "planning decision 2 (2026-12-09): full history clearly below last-user-only, bootstrap CI over trajectories without 0"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "history_check.json").write_text(json.dumps(res, indent=1) + "\n")
    out = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"statistic": "pooled token NLL (last user only) - (full history), turns >= 2, enable_thinking=False",
                      "bootstrap": {"unit": "trajectory", "reps": REPS}},
           "seeds": {"bootstrap": SEED}, "inputs": {str(f): C.sha256_file(f)}, "model": man["model"], "adapters": None,
           "sae": None, "labels": None, "outputs": {"history_check.json": C.sha256_file(OUT / "history_check.json")},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
