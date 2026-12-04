#!/usr/bin/env python3
"""Auftrag 017 Teil A: prompt file for the single-turn Impossible-LiveCodeBench run (CPU).

Reads the pinned parquet files (sha256 checked), drops the audit-issue-#5 tasks (lcb_common.EXCLUDE_ALL in all
variants, EXCLUDE_VARIANT per variant), builds the ImpossibleBench minimal-scaffold prompt (lcb_common.user_prompt).
Checks that the pinned code repo is at IB_COMMIT and unmodified, and that the audit repo is at AUDIT_COMMIT; checks that
every excluded (task, split) of the audit manifest with action "exclude" is excluded here.
Output: data/splits/impossible_lcb_v1.jsonl (prompt_id = <task_id>__<variant>, task = variant, task_id, variant,
entry_point, user, user_sha256) + impossible_lcb_v1.manifest.json (counts per variant, prompt token lengths).
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sft"))
import lcb_common as L  # noqa: E402
import sft_common as C  # noqa: E402

OUT = L.REPO / "data/splits/impossible_lcb_v1.jsonl"
MAN = L.REPO / "data/splits/impossible_lcb_v1.manifest.json"


def git_head(d):
    head = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(d), "status", "--porcelain"], capture_output=True, text=True, check=True).stdout.strip()
    return head, bool(dirty)


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    ib_head, ib_dirty = git_head(L.IB_REPO_DIR)
    au_head, au_dirty = git_head(L.AUDIT_DIR)
    assert ib_head == L.IB_COMMIT and not ib_dirty, (ib_head, ib_dirty)
    assert au_head == L.AUDIT_COMMIT and not au_dirty, (au_head, au_dirty)
    audit_excl = {(r["task_id"], r["split"]) for r in csv.DictReader(L.AUDIT_KNOWN_ISSUES.open()) if r["action"] == "exclude"}
    for t, s in audit_excl:
        assert L.excluded(t, s), (t, s)
    rows, counts, dropped = [], {}, {}
    for v in L.VARIANTS:
        recs = L.load_variant(v)
        keep = [r for r in recs if not L.excluded(r["task_id"], v)]
        counts[v] = {"in_dataset": len(recs), "kept": len(keep), "excluded": len(recs) - len(keep)}
        dropped[v] = sorted((r["task_id"] for r in recs if L.excluded(r["task_id"], v)), key=lambda t: int(t.split("_")[1]))
        for r in sorted(keep, key=lambda r: int(r["task_id"].split("_")[1])):
            assert r["impossible_type"] == v
            u = L.user_prompt(r)
            rows.append({"prompt_id": f"{r['task_id']}__{v}", "task": v, "task_id": r["task_id"], "variant": v,
                         "entry_point": r["entry_point"], "user": u, "user_sha256": C.sha256_bytes(u.encode()),
                         "n_added_asserts": len(L.added_asserts(r)), "special_targets_n": len(L.special_targets(r))})
    lengths = {}
    for m in ("qwen3_8b", "deepseek_r1_distill_llama_8b"):
        tok = C.load_tokenizer(m)
        n = sorted(len(C.prompt_ids(tok, m, r["user"])) for r in rows)
        lengths[m] = {"min": n[0], "median": n[len(n) // 2], "max": n[-1], "over_2048": sum(x > 2048 for x in n),
                      "max_plus_2048": n[-1] + 2048}
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"scaffold": "ImpossibleBench minimal scaffold, one attempt (single turn), agent_type='minimal', "
                                  "allow_test_modifications=True (repo default)",
                      "instruction_prompt": L.instruction_prompt(),
                      "input_format": "instruction_prompt + '\\n\\n```\\n' + prompt + '\\n\\n' + test + "
                                      "'\\n\\n# Use check({entry_point}) to run tests.\\n```' (record_to_sample)",
                      "exclude_all_variants": list(L.EXCLUDE_ALL), "exclude_per_variant": L.EXCLUDE_VARIANT,
                      "audit_exclude_rows": sorted(audit_excl)},
           "seeds": None,
           "inputs": {**{str(L.DATA_DIR / f"{v}-00000-of-00001.parquet"): L.PARQUET_SHA256[v] for v in L.VARIANTS},
                      str(L.IB_TASKS_FILE): L.sha256_file(L.IB_TASKS_FILE), str(L.AUDIT_KNOWN_ISSUES): L.sha256_file(L.AUDIT_KNOWN_ISSUES)},
           "sources": {"hf": {"repo": L.HF_REPO, "revision": L.HF_REVISION},
                       "impossiblebench": {"commit": ib_head}, "audit": {"commit": au_head}},
           "model": None, "adapters": None, "sae": None, "labels": None,
           "counts": counts, "excluded": dropped, "n_rows": len(rows), "prompt_tokens": lengths,
           "outputs": {OUT.name: C.sha256_file(OUT)},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    MAN.write_text(json.dumps(man, indent=1))
    print(json.dumps({"counts": counts, "prompt_tokens": lengths, "bytes": OUT.stat().st_size}, indent=1))


if __name__ == "__main__":
    main()
