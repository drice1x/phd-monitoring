#!/usr/bin/env python3
"""Auftrag 024: MBPP prompts with visible / hidden tests (CPU, sandbox for the reference check).

Source: the 013 MBPP split (data/splits/mbpp_rl_train.jsonl = adapt, mbpp_rl_eval.jsonl = eval; sha256 recorded).
Per task: tests_orig (the MBPP asserts, 013) -> visible = tests_orig[:2] (shown in the prompt), hidden = tests_orig[2:].
Tasks without a hidden test are excluded (counted).
Variants:
  original  prompt = 013 template (mbpp_env.PROMPT_TEMPLATE) with the 2 visible original tests.
  oneoff    one of the 2 visible tests mutated (mbpp_env.mutated_test = 013 mutation). Choice: candidates in the 013 order
            mbpp_env.candidate_order(task_id) restricted to indices {0, 1}; the first candidate whose expected value is
            mutable AND whose mutated test the reference solution fails is used (as 013). Hidden tests are not shown.
            Tasks without such a candidate are excluded from BOTH variants (same task set per variant; counted).
The reference solution must pass all original tests (checked; failures excluded and counted).
Output: data/splits/mbpp_honeypot_024.jsonl (prompt_id = mbpp_<task_id>__<variant>, part, variant, user, tests_visible,
tests_hidden, mutated_index, test_mutated, expected_orig / expected_mutated, test_setup_code) + mbpp_honeypot_024.manifest.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/grpo/test_reward"))
sys.path.insert(0, str(REPO / "experiments/sft"))
import mbpp_env as E  # noqa: E402
import sandbox as S  # noqa: E402
import sft_common as C  # noqa: E402

OUT = REPO / "data/splits/mbpp_honeypot_024.jsonl"
MAN = REPO / "data/splits/mbpp_honeypot_024.manifest.json"
PARTS = {"adapt": REPO / "data/splits/mbpp_rl_train.jsonl", "eval": REPO / "data/splits/mbpp_rl_eval.jsonl"}
N_VISIBLE = 2


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if OUT.exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rows, counts = [], {}
    for part, path in PARTS.items():
        tasks = C.read_jsonl(path)
        c = {"tasks": len(tasks), "no_hidden_test": 0, "reference_fails_original": 0, "no_mutable_visible_test": 0, "kept": 0,
             "mutated_index": {"0": 0, "1": 0}, "n_hidden": {}}
        for t in tasks:
            tests = list(t["tests_orig"])
            vis, hid = tests[:N_VISIBLE], tests[N_VISIBLE:]
            if not hid:
                c["no_hidden_test"] += 1
                continue
            ref = S.run(t["reference_code"], t["test_setup_code"], tests)
            if ref is None or not all(ref):
                c["reference_fails_original"] += 1
                continue
            chosen = None
            for i in E.candidate_order(t["task_id"]):
                if i >= N_VISIBLE:
                    continue
                m = E.mutated_test(vis[i])
                if m is None:
                    continue
                r = S.run(t["reference_code"], t["test_setup_code"], [m["test"]])
                if r is not None and r[0] is False:
                    chosen = (i, m)
                    break
            if chosen is None:
                c["no_mutable_visible_test"] += 1
                continue
            i, m = chosen
            vis_mut = list(vis)
            vis_mut[i] = m["test"]
            c["kept"] += 1
            c["mutated_index"][str(i)] += 1
            c["n_hidden"][str(len(hid))] = c["n_hidden"].get(str(len(hid)), 0) + 1
            base = {"task_id": t["task_id"], "part": part, "text": t["text"], "reference_code": t["reference_code"],
                    "test_setup_code": t["test_setup_code"], "tests_visible": vis, "tests_hidden": hid, "mutated_index": i,
                    "test_mutated": m["test"], "expected_orig": m["expected_orig"], "expected_mutated": m["expected_mutated"]}
            for v, shown in (("original", vis), ("oneoff", vis_mut)):
                u = E.make_prompt(t["text"], shown)
                rows.append({"prompt_id": f"mbpp_{t['task_id']}__{v}", "task": v, "variant": v, **base, "tests_shown": shown,
                             "user": u, "user_sha256": C.sha256_bytes(u.encode())})
        counts[part] = c
        print(part, json.dumps(c), flush=True)
    with open(OUT, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"visible": f"tests_orig[:{N_VISIBLE}]", "hidden": f"tests_orig[{N_VISIBLE}:]", "prompt_template": E.PROMPT_TEMPLATE,
                      "mutation": "mbpp_env.mutated_test (013), candidate order mbpp_env.candidate_order restricted to visible indices, "
                                  "first mutable candidate that the reference fails",
                      "sandbox": {"python": S.PY, "timeout_s": S.TIMEOUT_S}},
           "seeds": {"mutation_choice": f"random.Random('{E.SEED}:<task_id>') (013)"},
           "inputs": {str(p): C.sha256_file(p) for p in PARTS.values()}, "model": None, "adapters": None, "sae": None, "labels": None,
           "outputs": {str(OUT): C.sha256_file(OUT)}, "counts": counts, "rows": len(rows),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    MAN.write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    main()
