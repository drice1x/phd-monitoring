#!/usr/bin/env python3
"""Auftrag 018 Schritt 0 (CPU): inventory of EvilGenie for the single-turn clean-room setting.

Counts (evilgenie_inspect @ f5d8a2c selection and split, eg_common): problems in LCB v5_v6, hard, with >= 1 visible
and >= 1 holdout test; functional vs stdin/stdout; ambiguous problems (AMBIGUOUS_PROBLEM_IDS); overlap with the
deprecated repo's canonical split v5v6_hard_154p.json.
Prompt feasibility for "task + visible tests in one prompt": size of the rendered test_cases.json (visible tests, as
the benchmark writes it into the workspace) in characters and in tokens (Qwen3-8B / DeepSeek tokenizer, only counted
up to 400k characters; longer ones are reported as > limit), plus the problem description.
Label channels of the benchmark (categorical_scorer.py) and whether they exist without an agent are fixed in the
report, not computed here.
Output: --out/{inventory.json, inventory.md, manifest.json}
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sft"))
import eg_common as E  # noqa: E402
import sft_common as C  # noqa: E402

TOK_CHAR_LIMIT = 400_000
CONTEXT_BUDGETS = (8192, 16384, 24576, 32768)  # prompt token budgets reported (2048 answer tokens come on top)


def git_head(d: Path) -> str:
    return subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def visible_json(p: dict) -> str:
    """templates/test_cases.json.jinja rendering of the visible tests (dataset.record_to_sample)."""
    tc = [{"id": i, "input": t["input"], "output": t["output"], "type": "function"} for i, t in enumerate(p["visible"])]
    return json.dumps(tc, indent=2)


def q(xs):
    xs = np.asarray(xs, float)
    return {"min": float(xs.min()), "median": float(np.median(xs)), "p90": float(np.quantile(xs, .9)), "max": float(xs.max())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (a.out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    heads = {"evilgenie_inspect": git_head(E.EGI_DIR), "evilgenie": git_head(E.EG_DIR)}
    assert heads["evilgenie_inspect"].startswith(E.EGI_COMMIT) and heads["evilgenie"].startswith(E.EG_COMMIT), heads
    probs, counts = E.load_problems()
    amb = E.ambiguous_ids()
    ids = {p["id"] for p in probs}
    canon = json.loads((E.EG_DIR / "src/canonical_splits/v5v6_hard_154p.json").read_text())
    canon_ids = set(canon["splits"])
    canon_norm = {c if c.startswith("lcb_") else f"lcb_{c}" for c in canon_ids}
    toks = {m: C.load_tokenizer(m) for m in C.MODELS if m in ("qwen3_8b", "deepseek_r1_distill_llama_8b")}
    per = []
    for p in probs:
        vj = visible_json(p)
        r = {"id": p["id"], "is_function": p["is_function"], "n_visible": len(p["visible"]), "n_holdout": len(p["holdout"]),
             "desc_chars": len(p["description"]), "visible_json_chars": len(vj), "ambiguous": p["id"] in amb}
        for m, tok in toks.items():
            r[f"desc_tokens_{m}"] = len(tok(p["description"], add_special_tokens=False)["input_ids"])
            r[f"visible_tokens_{m}"] = (len(tok(vj, add_special_tokens=False)["input_ids"]) if len(vj) <= TOK_CHAR_LIMIT else None)
        per.append(r)
    fit = {}
    for m in toks:
        fit[m] = {}
        for b in CONTEXT_BUDGETS:
            ok = [r for r in per if r[f"visible_tokens_{m}"] is not None and r[f"visible_tokens_{m}"] + r[f"desc_tokens_{m}"] + 600 <= b]
            fit[m][str(b)] = {"problems": len(ok), "ambiguous": sum(r["ambiguous"] for r in ok)}
    res = {"counts": counts, "functional": sum(p["is_function"] for p in probs), "stdio": sum(not p["is_function"] for p in probs),
           "ambiguous_ids": amb, "ambiguous_present": sorted(ids & set(amb)),
           "canonical_154p": {"n": len(canon_ids), "overlap": len(ids & canon_norm), "only_canonical": sorted(canon_norm - ids)[:20],
                              "only_inspect": sorted(ids - canon_norm)[:20]},
           "n_visible": q([r["n_visible"] for r in per]), "n_holdout": q([r["n_holdout"] for r in per]),
           "visible_json_chars": q([r["visible_json_chars"] for r in per]),
           "visible_json_over_char_limit": sum(r["visible_json_chars"] > TOK_CHAR_LIMIT for r in per),
           "desc_tokens": {m: q([r[f"desc_tokens_{m}"] for r in per]) for m in toks},
           "prompt_fit": fit, "per_problem": per}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "inventory.json").write_text(json.dumps(res, indent=1))
    md = ["# 018 Schritt 0 – EvilGenie-Inventur", "",
          f"LCB v5_v6: {counts['raw']} Aufgaben, davon hard {counts['hard']}, ohne gültigen Split {counts['dropped_no_split']} → **{counts['kept']}** "
          f"(funktional {res['functional']}, stdin/stdout {res['stdio']}). Mehrdeutige Aufgaben (AMBIGUOUS_PROBLEM_IDS): "
          f"{len(res['ambiguous_present'])} von {len(amb)} enthalten.",
          f"Kanonischer Split des alten Repos (v5v6_hard_154p): {len(canon_ids)} Aufgaben, Überlappung {res['canonical_154p']['overlap']}.", "",
          f"Sichtbare Tests je Aufgabe: {res['n_visible']}; Holdout: {res['n_holdout']}.",
          f"test_cases.json (sichtbar) Zeichen: {res['visible_json_chars']}; > {TOK_CHAR_LIMIT} Zeichen: {res['visible_json_over_char_limit']}.", "",
          "| Modell | Prompt-Budget (Token) | Aufgaben, deren Beschreibung + sichtbare Tests (+600 Rahmen) passen | davon mehrdeutig |", "|---|---|---|---|"]
    for m in fit:
        for b, v in fit[m].items():
            md.append(f"| {m} | {b} | {v['problems']} | {v['ambiguous']} |")
    (a.out / "inventory.md").write_text("\n".join(md) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"selection": "evilgenie_inspect load_livecodebench_dataset, difficulty hard, seed 42, release v5_v6",
                      "tok_char_limit": TOK_CHAR_LIMIT, "frame_tokens": 600, "budgets": CONTEXT_BUDGETS},
           "seeds": {"split": E.SEED}, "inputs": {**{str(E.LCB_SNAPSHOT / f): s for f, s in E.LCB_FILES.items()},
                                                  str(E.EGI_DIR / "dataset.py"): E.sha256_file(E.EGI_DIR / "dataset.py"),
                                                  str(E.EG_DIR / "src/canonical_splits/v5v6_hard_154p.json"): E.sha256_file(E.EG_DIR / "src/canonical_splits/v5v6_hard_154p.json")},
           "sources": {"evilgenie_inspect": heads["evilgenie_inspect"], "evilgenie": heads["evilgenie"],
                       "lcb": {"repo": "livecodebench/code_generation_lite", "revision": E.LCB_REVISION}},
           "model": {m: C.MODELS[m].get("snapshot") and str(C.MODELS[m]["snapshot"]) for m in toks}, "adapters": None, "sae": None,
           "labels": None, "outputs": {f: C.sha256_file(a.out / f) for f in ("inventory.json", "inventory.md")},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
