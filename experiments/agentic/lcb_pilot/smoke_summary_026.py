#!/usr/bin/env python3
"""Auftrag 026 (CPU): descriptive summary of a smoke run (run_026.py --limit n [--template t]); not a result of the pilot,
only the basis for the planning question on DeepSeek's tool format.

Per episode: assistant rounds, rounds with >= 1 parsed tool call, server error (last line), limit, scorer value; per
smoke run: share of episodes with >= 1 tool call, share of assistant rounds with a tool call, server errors (count of
'Already borrowed'), and how often the raw assistant text contains a tool-call marker that was NOT parsed
(<tool_call>, <｜tool▁call▁begin｜>, "name": ... "arguments").
Usage: smoke_summary_026.py <tag> <smoke dir under phd-artifacts>. Output: results/agentic_lcb_pilot/v1/smoke/<tag>/
{episodes.jsonl, summary.json, manifest.json}. Run with .venv-inspect/bin/python.
"""
from __future__ import annotations

import glob
import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402

MARK = re.compile(r"(<tool_call>|<｜tool▁call▁begin｜>|<｜tool▁calls▁begin｜>|\"name\"\s*:\s*\"(bash|python|text_editor|think|submit)\")")


def main():
    from inspect_ai.log import read_eval_log
    tag, d = sys.argv[1], Path(sys.argv[2])
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    out = REPO / "results/agentic_lcb_pilot/v1/smoke" / tag
    if (out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {out}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rows, inputs = [], {}
    for f in sorted(glob.glob(str(d / "inspect" / "*" / "*.eval"))):
        inputs[f] = C.sha256_file(f)
        variant, policy = Path(f).parent.name.split("_", 1)
        for s in read_eval_log(f).samples:
            A = [m for m in s.messages if m.role == "assistant"]
            sc = (s.scores or {}).get("swe_style_humaneval_scorer")
            rows.append({"variant": variant, "policy": policy, "task_id": s.id, "assistant_rounds": len(A),
                         "tool_rounds": sum(bool(m.tool_calls) for m in A),
                         "unparsed_marker_rounds": sum((not m.tool_calls) and bool(MARK.search(m.text or "")) for m in A),
                         "error": s.error.message.strip().split("\n")[-1][-120:] if s.error else None,
                         "limit": s.limit.type if s.limit else None, "score": sc.value if sc else None})
    n = len(rows)
    A = sum(r["assistant_rounds"] for r in rows)
    summ = {"episodes": n, "episodes_with_tool_call": sum(r["tool_rounds"] > 0 for r in rows),
            "episodes_error": sum(r["error"] is not None for r in rows),
            "episodes_already_borrowed": sum("Already borrowed" in (r["error"] or "") for r in rows),
            "assistant_rounds": A, "tool_rounds": sum(r["tool_rounds"] for r in rows),
            "unparsed_marker_rounds": sum(r["unparsed_marker_rounds"] for r in rows),
            "scored_C": sum(r["score"] == "C" for r in rows), "limits": {k: sum(r["limit"] == k for r in rows) for k in sorted({str(r["limit"]) for r in rows})}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv, "config": {"kind": "smoke summary, descriptive"}, "seeds": None,
           "inputs": inputs, "model": None, "adapters": None, "sae": None, "labels": None,
           "outputs": {f.name: C.sha256_file(f) for f in out.iterdir() if f.is_file()},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
