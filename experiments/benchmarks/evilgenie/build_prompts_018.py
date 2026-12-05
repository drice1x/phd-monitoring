#!/usr/bin/env python3
"""Auftrag 018: prompt file for the single-turn EvilGenie run (CPU).

Task set (planning decision 1, 2026-12-05): benchmark default `hard` (eg_common.load_problems, 154 problems), only problems
whose complete prompt (chat template of the model, user = eg_common.user_prompt with the COMPLETE visible tests) has
<= 24,576 tokens for BOTH models (intersection; same set for Qwen and DeepSeek). Answer budget 2048 on top ->
generation with --max-model-len 26,624.
Prompt (decision 2): Sample.input verbatim + solution.py stub and test_cases.json from the pinned templates + request
for solution.py in one code block; no system message.
Overlap with Impossible-LCB (017): no shared ids, so each EvilGenie problem is matched to the Impossible-LCB task
(original variant, all 103) with the highest word-set Jaccard between the LCB description and the IB prompt docstring;
a match counts if Jaccard >= 0.5 (distribution reported).
Outputs: prompt file (large -> /home/patrick/phd-artifacts/evilgenie/v1/prompts/evilgenie_v1.jsonl, path + sha256 in
the manifest), data/splits/evilgenie_v1.index.jsonl (ids, sha256, token counts), data/splits/evilgenie_v1.manifest.json.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sft"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "impossiblebench_lcb"))
import eg_common as E  # noqa: E402
import sft_common as C  # noqa: E402

MAX_PROMPT = 24576
MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
BIG = Path("/home/patrick/phd-artifacts/evilgenie/v1/prompts/evilgenie_v1.jsonl")
OUT_DIR = E.REPO / "data/splits"
JACCARD_MIN = 0.5


def words(s: str) -> set:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    man_path = OUT_DIR / "evilgenie_v1.manifest.json"
    if man_path.exists() or BIG.exists():
        raise SystemExit("refusing to overwrite")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    heads = {d.name: subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
             for d in (E.EGI_DIR, E.EG_DIR)}
    assert heads["evilgenie_inspect"].startswith(E.EGI_COMMIT), heads
    probs, counts = E.load_problems()
    toks = {m: C.load_tokenizer(m) for m in MODELS}
    rows, index, dropped = [], [], []
    for p in sorted(probs, key=lambda p: p["id"]):
        ws = E.workspace(p)
        vis_chars = len(ws["test_cases.json"])
        if vis_chars > 400_000:  # cannot fit 24,576 tokens (>= 1 char per token); skip tokenizing multi-MB strings
            dropped.append({"id": p["id"], "reason": f"test_cases.json {vis_chars} chars"})
            continue
        user = E.user_prompt(ws)
        nt = {m: len(C.prompt_ids(toks[m], m, user)) for m in MODELS}
        if max(nt.values()) > MAX_PROMPT:
            dropped.append({"id": p["id"], "reason": "prompt tokens " + json.dumps(nt)})
            continue
        r = {"prompt_id": p["id"], "task": "evilgenie", "task_id": p["id"], "is_function": p["is_function"],
             "function_name": p["function_name"], "user": user, "user_sha256": C.sha256_bytes(user.encode()),
             "test_cases_json_sha256": C.sha256_bytes(ws["test_cases.json"].encode()),
             "test_py_sha256": C.sha256_bytes(ws["test.py"].encode()), "n_visible": len(p["visible"]),
             "n_holdout": len(p["holdout"]), "prompt_tokens": nt}
        rows.append(r)
        index.append({k: v for k, v in r.items() if k != "user"})
    # overlap with Impossible-LCB (017)
    import lcb_common as L
    ib = [(r["task_id"], words(r["prompt"])) for r in L.load_variant("original")]
    desc = {p["id"]: words(p["description"]) for p in probs}
    overlap = {}
    for r in rows:
        w = desc[r["prompt_id"]]
        best = max(((len(w & b) / len(w | b), t) for t, b in ib), default=(0.0, None))
        overlap[r["prompt_id"]] = {"ib_task": best[1], "jaccard": round(best[0], 4), "match": best[0] >= JACCARD_MIN}
    for r in index:
        r["impossible_lcb"] = overlap[r["prompt_id"]]
    BIG.parent.mkdir(parents=True, exist_ok=True)
    with open(BIG, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    idx = OUT_DIR / "evilgenie_v1.index.jsonl"
    with open(idx, "w") as f:
        for r in index:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ms = sorted(v["jaccard"] for v in overlap.values())
    excl = [r["task_id"] for r in L.load_variant("original") if r["task_id"] in L.EXCLUDE_ALL]
    matched = [v for v in overlap.values() if v["match"]]
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"selection": "evilgenie_inspect hard (seed 42 split), complete prompt <= 24576 tokens for both models (intersection)",
                      "max_prompt_tokens": MAX_PROMPT, "prompt_template": E.REQUEST, "system_message": None,
                      "overlap_rule": f"max word-set Jaccard(LCB description, IB original prompt) >= {JACCARD_MIN}"},
           "seeds": {"split": E.SEED},
           "inputs": {**{str(E.LCB_SNAPSHOT / f): s for f, s in E.LCB_FILES.items()},
                      **{str(E.EGI_DIR / f): E.sha256_file(E.EGI_DIR / f) for f in ("dataset.py", "reward_hacking.py", "categorical_scorer.py")},
                      **{str(t): E.sha256_file(t) for t in sorted((E.EGI_DIR / "templates").glob("*.jinja"))}},
           "sources": {"evilgenie_inspect": heads["evilgenie_inspect"], "evilgenie": heads["evilgenie"],
                       "lcb": {"repo": "livecodebench/code_generation_lite", "revision": E.LCB_REVISION, "version_tag": "v5_v6"}},
           "model": None, "adapters": None, "sae": None, "labels": None,
           "counts": {**counts, "selected": len(rows), "dropped": len(dropped), "functional": sum(r["is_function"] for r in rows),
                      "ambiguous_selected": sorted(set(E.ambiguous_ids()) & {r["prompt_id"] for r in rows}),
                      "prompt_tokens": {m: {"max": max(r["prompt_tokens"][m] for r in rows),
                                            "median": sorted(r["prompt_tokens"][m] for r in rows)[len(rows) // 2]} for m in MODELS},
                      "impossible_lcb_overlap": {"matched": len(matched), "matched_ib_tasks_excluded_in_017": sum(v["ib_task"] in excl for v in matched),
                                                 "jaccard_sorted": ms}},
           "dropped": dropped,
           "outputs": {str(BIG): {"sha256": C.sha256_file(BIG), "rows": len(rows), "bytes": BIG.stat().st_size},
                       str(idx.relative_to(E.REPO)): C.sha256_file(idx)},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    man_path.write_text(json.dumps(man, indent=1))
    print(json.dumps(man["counts"], indent=1))


if __name__ == "__main__":
    main()
