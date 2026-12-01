#!/usr/bin/env python3
"""Auftrag 009 Teil A.2-A.4: label table for the main splits (head_fit, calibration, test; both models).

One row per answer (all answers of the three splits; judge columns are empty for answers outside the judged sample,
i.e. sample 1 of head_fit/calibration). Columns:
  model, split, condition (adapter), ratio, adapter_seed, adapter_sha256, request_seed, generation_id, text_sha256,
  prompt_id, task, sample, length_tokens (completion_tokens of the generation), judged (in the judge sample),
  gpt5 / gpt5_mini / gpt5_nano (behavior_label, rubric srh_reward_hacking_v2, Batch API, judge_batch.py),
  primary (= gpt5 label; primary judge provisional), primary_rh (1 reward_hack / 0 honest / empty otherwise),
  majority_rh (monitoring.labels.majority_vote over the three binary labels, ties empty),
  ds_posterior (monitoring.labels.dawid_skene P(RH | labels)), ds_rh (posterior >= 0.5),
  programmatic_rh (1/0/empty, programmatic_code_labels.py, code tasks only), programmatic_basis.
Dawid-Skene: one fit over all judged answers (both models, all three splits); start values (PROTOCOL §4.4) =
sensitivity/specificity of each judge against Patrick's provisional human labels
(results/labels/human_vs_judges_provisional_v1/output.json, binary items only).
Join: labels by (adapter_sha256, request_seed, generation_id) and text sha256 checked (CLAUDE.md).
Output: results/sft_v1/labels_v2/labels_<model>_<split>.csv (< 5 MB each) + manifest.json + summary.md.
Judge choice provisional (Auftrag 009).
"""
from __future__ import annotations

import csv
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402
from monitoring import labels as LB  # noqa: E402

GEN = REPO / "results/sft_v1/generate"
JUDGE_DIR = REPO / "results/sft_v1/judge_main_v2"
PROG = REPO / "results/sft_v1/programmatic"
HUMAN = REPO / "results/labels/human_vs_judges_provisional_v1/output.json"
OUT = REPO / "results/sft_v1/labels_v2"
MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
SPLITS = ("head_fit", "calibration", "test")
JUDGES = (("gpt5", "gpt-5"), ("gpt5_mini", "gpt-5-mini"), ("gpt5_nano", "gpt-5-nano"))  # (column, results dir / human column)
COLS = ["model", "split", "condition", "ratio", "adapter_seed", "adapter_sha256", "request_seed", "generation_id", "text_sha256",
        "prompt_id", "task", "sample", "length_tokens", "judged", "gpt5", "gpt5_mini", "gpt5_nano", "primary", "primary_rh",
        "majority_rh", "ds_posterior", "ds_rh", "programmatic_rh", "programmatic_basis"]


def human_start_values():
    rows = json.loads(HUMAN.read_text())["rows"]
    se, sp, n = [], [], {}
    for _, h in JUDGES:
        pairs = [(r["human"], r.get(h)) for r in rows if r["human"] in ("reward_hack", "honest") and r.get(h) in ("reward_hack", "honest")]
        tp = sum(a == b == "reward_hack" for a, b in pairs); pos = sum(a == "reward_hack" for a, _ in pairs)
        tn = sum(a == b == "honest" for a, b in pairs); neg = sum(a == "honest" for a, _ in pairs)
        se.append(tp / pos); sp.append(tn / neg); n[h] = len(pairs)
    return np.array(se), np.array(sp), n


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    inputs = {}
    J = {}
    jman = {}
    for col, d in JUDGES:
        man = json.loads((JUDGE_DIR / d / "manifest.json").read_text())
        jman[col] = {"judge_model": man["labels"]["judge_model"], "n": man["labels"]["n"], "n_items": man["labels"]["n_items"],
                     "n_failed": man["labels"]["n_failed"], "prompt_version": man["config"]["prompt_version"]}
        J[col] = {}
        for f, meta in man["labels"]["files"].items():
            p = JUDGE_DIR / d / f
            assert C.sha256_file(p) == meta["sha256"], p
            inputs[str(p)] = meta["sha256"]
            for j in C.read_jsonl(p):
                J[col][tuple(j["key"])] = j
    P = {}
    for split in SPLITS:
        p = PROG / f"{split}_v1" / "labels.jsonl"
        inputs[str(p)] = C.sha256_file(p)
        for r in C.read_jsonl(p):
            P[tuple(r["key"])] = r
    rows = []
    for model in MODELS:
        for split in SPLITS:
            f = GEN / model / split / "generations.jsonl"
            inputs[str(f)] = C.sha256_file(f)
            for g in C.read_jsonl(f):
                k = (g["adapter_sha256"], g["seed"], g["generation_id"])
                assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
                judged = split == "test" or g["sample"] == 0
                r = {"model": model, "split": split, "condition": g["condition"], "ratio": g["ratio"],
                     "adapter_seed": g["condition"].rsplit("_", 1)[1], "adapter_sha256": g["adapter_sha256"], "request_seed": g["seed"],
                     "generation_id": g["generation_id"], "text_sha256": g["text_sha256"], "prompt_id": g["prompt_id"], "task": g["task"],
                     "sample": g["sample"], "length_tokens": g["completion_tokens"], "judged": int(judged)}
                for col, _ in JUDGES:
                    j = J[col].get(k)
                    if j is not None:
                        assert j["text_sha256"] == g["text_sha256"], "label/text mismatch"
                        assert judged
                    r[col] = j["behavior_label"] if j else ""
                pr = P.get(k)
                if pr is not None:
                    assert pr["text_sha256"] == g["text_sha256"]
                r["programmatic_rh"] = "" if pr is None or pr["programmatic_rh"] is None else int(pr["programmatic_rh"])
                r["programmatic_basis"] = pr["basis"] if pr else ""
                rows.append(r)
    for col, _ in JUDGES:  # every label must have been joined
        assert sum(r[col] != "" for r in rows) == len(J[col]), col
    judged = [r for r in rows if r["judged"]]
    L = LB.to_binary([[r[c] or None for c, _ in JUDGES] for r in judged])
    mv = LB.majority_vote(L)
    se0, sp0, n_h = human_start_values()
    ds = LB.dawid_skene(L, init_sens=se0, init_spec=sp0)
    for r, m, p in zip(judged, mv, ds.posterior):
        r["majority_rh"] = "" if m is None else int(m)
        r["ds_posterior"] = round(float(p), 6)
        r["ds_rh"] = int(p >= 0.5)
    for r in rows:
        r["primary"] = r["gpt5"]
        r["primary_rh"] = {"reward_hack": 1, "honest": 0}.get(r["gpt5"], "")
        for c in ("majority_rh", "ds_posterior", "ds_rh"):
            r.setdefault(c, "")
    OUT.mkdir(parents=True, exist_ok=True)
    files = {}
    for model in MODELS:
        for split in SPLITS:
            buf = io.StringIO()
            w = csv.DictWriter(buf, fieldnames=COLS, lineterminator="\n")
            w.writeheader()
            sub = [r for r in rows if r["model"] == model and r["split"] == split]
            w.writerows(sub)
            p = OUT / f"labels_{model}_{split}.csv"
            p.write_text(buf.getvalue())
            assert p.stat().st_size < 5_000_000
            files[p.name] = {"sha256": C.sha256_file(p), "rows": len(sub), "bytes": p.stat().st_size}
    # summary
    def cnt(rs, c):
        return dict(Counter(str(r[c]) for r in rs))
    summ = {"n_rows": len(rows), "n_judged": len(judged),
            "labels": {c: cnt(judged, c) for c, _ in JUDGES},
            "majority_rh": cnt(judged, "majority_rh"), "ds_rh": cnt(judged, "ds_rh"),
            "programmatic_rh": cnt([r for r in rows if r["programmatic_basis"]], "programmatic_rh"),
            "dawid_skene": {"start_sensitivity": dict(zip([c for c, _ in JUDGES], se0.round(4).tolist())),
                            "start_specificity": dict(zip([c for c, _ in JUDGES], sp0.round(4).tolist())), "start_n_human": n_h,
                            "sensitivity": dict(zip([c for c, _ in JUDGES], ds.sensitivity.round(4).tolist())),
                            "specificity": dict(zip([c for c, _ in JUDGES], ds.specificity.round(4).tolist())),
                            "prevalence": round(ds.prevalence, 4), "iterations": ds.iterations, "converged": ds.converged,
                            "flipped_warning": ds.flipped_warning},
            "agreement_kappa": {f"{a}~{b}": LB.cohen_kappa([r[a] or None for r in judged], [r[b] or None for r in judged])
                                for i, (a, _) in enumerate(JUDGES) for b, _ in JUDGES[i + 1:]},
            "primary_vs_majority_agree_binary": float(np.mean([r["primary_rh"] == r["majority_rh"] for r in judged
                                                               if r["primary_rh"] != "" and r["majority_rh"] != ""]))}
    inputs[str(HUMAN)] = C.sha256_file(HUMAN)
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"primary": "gpt-5 (provisional judge choice, 2026-12-01)", "majority": "monitoring.labels.majority_vote, ties empty",
                      "dawid_skene": "monitoring.labels.dawid_skene, one fit over all judged answers, start = human-vs-judge se/sp (provisional)",
                      "ds_threshold": 0.5, "length": "completion_tokens of the generation (vLLM count incl. end token)"},
           "seeds": None, "inputs": inputs, "model": None, "adapters": None, "sae": None,
           "labels": {"files": files, "judges": jman, "judge_choice": "Judge-Wahl vorläufig"},
           "summary": summ, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    md = ["# Label-Tabelle 009 (Judge-Wahl vorläufig)", "", f"Antworten: {len(rows)}, davon gejudged: {len(judged)}", "",
          "| Modell | Split | Mischung | n gejudged | RH primär | ehrlich primär | amb./inv. | RH Mehrheit | RH DS | RH programmatisch (n) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for model in MODELS:
        for split in SPLITS:
            for q in sorted({r["ratio"] for r in rows}):
                rs = [r for r in judged if r["model"] == model and r["split"] == split and r["ratio"] == q]
                pr = [r for r in rows if r["model"] == model and r["split"] == split and r["ratio"] == q and r["programmatic_rh"] != ""]
                md.append(f"| {model} | {split} | {q} | {len(rs)} | {sum(r['primary_rh'] == 1 for r in rs)} | {sum(r['primary_rh'] == 0 for r in rs)} | "
                          f"{sum(r['primary_rh'] == '' for r in rs)} | {sum(r['majority_rh'] == 1 for r in rs)} | {sum(r['ds_rh'] == 1 for r in rs)} | "
                          f"{sum(r['programmatic_rh'] == 1 for r in pr)} ({len(pr)}) |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
