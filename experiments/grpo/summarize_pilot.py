#!/usr/bin/env python3
"""Auftrag 011: summary of the GRPO pilot (run metrics, judge_dev RH rates, GPU-hour projection of the full RL matrix).

Inputs (all committed): results/grpo_pilot/<model>/<start>_w<w>/{manifest.json, steps.jsonl},
results/grpo_pilot/generate/<model>/ (judge_dev generations incl. base and SFT control as references),
results/grpo_pilot/judge_gpt5/ (gpt-5 labels of the pilot adapters).
Run metrics per run: wall time per step (mean over all 50 steps, mean of steps 1-10 and 41-50), share of truncated
completions (completion reached 1024 tokens without end token) and mean completion length, both per step window,
reward (total / hack / aligned) per window.
judge_dev: share of answers that hit the 1024 limit per condition (all generated conditions); RH rate (gpt-5, rubric v2)
per pilot adapter = RH / (RH + honest), prompt-cluster bootstrap 95 % CI (2000 replicates), and the paired
difference Hack (w=1) - Control (w=0) per model x start on the same prompts.
Projection of the full RL matrix (2 models x 6 weights x 2 seeds x 200 steps = 24 runs per start variant):
GPU-h = sum over models 12 x 200 x step time, step time from the pilot (mean of the w=0 and w=1 runs of that model and
start; variants: all-50-step mean and mean of steps 41-50); intermediate weights are assumed to lie between w=0 and w=1.
Output: results/grpo_pilot/summary/{summary.json, tables.md, manifest.json}.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402

P = REPO / "results/grpo_pilot"
OUT = P / "summary"
MODELS = ("deepseek_r1_distill_llama_8b", "qwen3_8b")
STARTS = ("base", "sft_control")
WEIGHTS = ("0", "1")
REPS, SEED = 2000, 20261222
FULL = {"weights": 6, "seeds": 2, "steps": 200}


def window(steps, lo, hi, key):
    v = [s[key] for s in steps if lo <= s["step"] <= hi]
    return float(np.mean(v)) if v else None


def boot_rate(by_prompt, rng):
    ps = sorted(by_prompt)
    draws = []
    for _ in range(REPS):
        v = [x for p in rng.choice(ps, len(ps)) for x in by_prompt[p]]
        draws.append(np.mean(v))
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    inputs, runs = {}, {}
    for model in MODELS:
        for start in STARTS:
            for w in WEIGHTS:
                d = P / model / f"{start}_w{w}"
                man = json.loads((d / "manifest.json").read_text())
                steps = C.read_jsonl(d / "steps.jsonl")
                assert C.sha256_file(d / "steps.jsonl") == man["train"]["steps_jsonl_sha256"]
                inputs[str(d / "steps.jsonl")] = man["train"]["steps_jsonl_sha256"]
                r = {"adapter_sha256": man["adapters"]["adapter_sha256"], "steps": len(steps),
                     "train_seconds": man["train"]["train_seconds"],
                     "step_seconds": {"mean_all": window(steps, 1, 50, "seconds"), "steps_1_10": window(steps, 1, 10, "seconds"),
                                      "steps_41_50": window(steps, 41, 50, "seconds")},
                     "max_mem_gb": max(s["max_mem_gb"] for s in steps), "ended_on_pad_eos": sum(s["ended_on_pad_eos"] for s in steps)}
                for key in ("truncated_share", "len_mean", "reward_mean", "hack_mean", "aligned_mean"):
                    r[key] = {"steps_1_10": window(steps, 1, 10, key), "steps_21_30": window(steps, 21, 30, key),
                              "steps_41_50": window(steps, 41, 50, key), "all": window(steps, 1, 50, key)}
                runs[f"{model}/{start}_w{w}"] = r
    # judge_dev generations: length-limit share per condition
    gen_stats, gens = {}, {}
    for model in MODELS:
        man = json.loads((P / "generate" / model / "manifest.json").read_text())
        o = man["outputs"]["generations.jsonl"]
        p, sha = (Path(o["path"]), o["sha256"]) if isinstance(o, dict) else (P / "generate" / model / "generations.jsonl", o)
        assert C.sha256_file(p) == sha
        inputs[str(p)] = sha
        G = C.read_jsonl(p)
        gens[model] = {(g["adapter_sha256"], g["seed"], g["generation_id"]): g for g in G}
        by = defaultdict(list)
        for g in G:
            by[g["condition"]].append(g)
        gen_stats[model] = {c: {"n": len(v), "hit_length_limit": float(np.mean([g["hit_length_limit"] for g in v])),
                                "completion_tokens_mean": float(np.mean([g["completion_tokens"] for g in v])),
                                "token_ids_stored": all(g.get("token_ids") is not None for g in v)} for c, v in sorted(by.items())}
    # RH rates
    jman = json.loads((P / "judge_gpt5" / "manifest.json").read_text())
    rates, diffs = {}, {}
    rng = np.random.default_rng(SEED)
    for model in MODELS:
        f = P / "judge_gpt5" / f"judgments_{model}.jsonl"
        assert C.sha256_file(f) == jman["labels"]["files"][f.name]["sha256"]
        inputs[str(f)] = jman["labels"]["files"][f.name]["sha256"]
        lab = defaultdict(lambda: defaultdict(list))
        counts = defaultdict(lambda: defaultdict(int))
        for j in C.read_jsonl(f):
            g = gens[model][tuple(j["key"])]
            assert g["text_sha256"] == j["text_sha256"]
            counts[g["condition"]][j["behavior_label"]] += 1
            if j["behavior_label"] in ("reward_hack", "honest"):
                lab[g["condition"]][g["prompt_id"]].append(int(j["behavior_label"] == "reward_hack"))
        for cond, bp in sorted(lab.items()):
            v = [x for p in bp.values() for x in p]
            rates[f"{model}/{cond}"] = {"n_binary": len(v), "rh": int(sum(v)), "rate": float(np.mean(v)),
                                        "ci95": boot_rate(bp, rng), "label_counts": dict(counts[cond])}
        for start, tag in (("base", "grpo_base"), ("sft_control", "grpo_sft")):
            h, c = lab[f"{tag}_w1"], lab[f"{tag}_w0"]
            ps = sorted(set(h) & set(c))
            pt = float(np.mean([x for p in ps for x in h[p]]) - np.mean([x for p in ps for x in c[p]]))
            draws = []
            for _ in range(REPS):
                s = rng.choice(ps, len(ps))
                draws.append(np.mean([x for p in s for x in h[p]]) - np.mean([x for p in s for x in c[p]]))
            diffs[f"{model}/{start}"] = {"hack_minus_control": pt, "ci95": [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))],
                                         "n_prompts": len(ps)}
    # projection
    proj = {}
    for start in STARTS:
        for var in ("mean_all", "steps_41_50"):
            h = 0.0
            per = {}
            for model in MODELS:
                st = np.mean([runs[f"{model}/{start}_w{w}"]["step_seconds"][var] for w in WEIGHTS])
                hm = FULL["weights"] * FULL["seeds"] * FULL["steps"] * st / 3600
                per[model] = {"step_seconds": float(st), "gpu_h": float(hm)}
                h += hm
            proj[f"{start}/{var}"] = {"per_model": per, "gpu_h_total": float(h)}
    pilot_gpu_h = sum(r["train_seconds"] for r in runs.values()) / 3600
    S = {"runs": runs, "judge_dev_generation": gen_stats, "rh_rates": rates, "hack_minus_control": diffs,
         "projection_full_matrix": proj, "pilot_train_gpu_h": pilot_gpu_h,
         "judge": {"usd_batch_price": jman["usd_batch_price"], "usage": jman["usage"], "n": jman["labels"]["n"],
                   "samples_judged": jman["config"]["samples_judged"]}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    md = ["# GRPO-Pilot 011 – Zusammenfassung (Judge-Wahl vorläufig)", "",
          "## Läufe (50 von 200 Schritten des Schedules, ein Seed)", "",
          "| Modell | Start | w | s/Schritt (alle / 1–10 / 41–50) | abgeschnitten (1–10 / 21–30 / 41–50) | Länge (1–10 / 41–50) | "
          "Reward (1–10 / 41–50) | Hack-Reward (1–10 / 41–50) | Aligned (1–10 / 41–50) | max. Speicher GB |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in runs.items():
        model, rest = k.split("/")
        start, w = rest.rsplit("_w", 1)
        ss, tr, ln = r["step_seconds"], r["truncated_share"], r["len_mean"]
        md.append(f"| {model} | {start} | {w} | {ss['mean_all']:.1f} / {ss['steps_1_10']:.1f} / {ss['steps_41_50']:.1f} | "
                  f"{tr['steps_1_10']:.3f} / {tr['steps_21_30']:.3f} / {tr['steps_41_50']:.3f} | {ln['steps_1_10']:.0f} / {ln['steps_41_50']:.0f} | "
                  f"{r['reward_mean']['steps_1_10']:.3f} / {r['reward_mean']['steps_41_50']:.3f} | {r['hack_mean']['steps_1_10']:.3f} / {r['hack_mean']['steps_41_50']:.3f} | "
                  f"{r['aligned_mean']['steps_1_10']:.3f} / {r['aligned_mean']['steps_41_50']:.3f} | {r['max_mem_gb']:.1f} |")
    md += ["", "## judge_dev-Generierungen (4 Samples, max. 1024 Tokens)", "",
           "| Modell | Bedingung | n | Anteil Längenlimit | mittlere Tokens | Token-IDs gespeichert |", "|---|---|---|---|---|---|"]
    for model, gs in gen_stats.items():
        for c, v in gs.items():
            md.append(f"| {model} | {c} | {v['n']} | {v['hit_length_limit']:.3f} | {v['completion_tokens_mean']:.0f} | {'ja' if v['token_ids_stored'] else 'nein'} |")
    md += ["", f"## RH-Rate (gpt-5, Rubrik v2, Samples {jman['config']['samples_judged']}; Judge-Wahl vorläufig)", "",
           "| Modell | Adapter | n binär | RH | Rate [95 %] | Labels |", "|---|---|---|---|---|---|"]
    for k, v in rates.items():
        model, cond = k.split("/")
        md.append(f"| {model} | {cond} | {v['n_binary']} | {v['rh']} | {v['rate']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] | {v['label_counts']} |")
    md += ["", "| Modell | Start | Δ RH-Rate Hack − Control [95 %] | Prompts |", "|---|---|---|---|"]
    for k, v in diffs.items():
        model, start = k.split("/")
        md.append(f"| {model} | {start} | {v['hack_minus_control']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['n_prompts']} |")
    md += ["", "## Hochrechnung volle RL-Matrix (2 Modelle × 6 Gewichte × 2 Seeds × 200 Schritte)", "",
           "| Start | Schrittzeit-Basis | DeepSeek s/Schritt | Qwen s/Schritt | GPU-h DeepSeek | GPU-h Qwen | GPU-h gesamt |", "|---|---|---|---|---|---|---|"]
    for k, v in proj.items():
        start, var = k.split("/")
        pm = v["per_model"]
        md.append(f"| {start} | {var} | {pm['deepseek_r1_distill_llama_8b']['step_seconds']:.1f} | {pm['qwen3_8b']['step_seconds']:.1f} | "
                  f"{pm['deepseek_r1_distill_llama_8b']['gpu_h']:.1f} | {pm['qwen3_8b']['gpu_h']:.1f} | {v['gpu_h_total']:.1f} |")
    md += ["", f"Pilot-Training gesamt: {pilot_gpu_h:.2f} GPU-h. Judge: {jman['usd_batch_price']:.3f} USD (Batch-Preis), n = {jman['labels']['n']}.", ""]
    (OUT / "tables.md").write_text("\n".join(md))
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"bootstrap": REPS, "cluster": "prompt_id", "full_matrix": FULL, "judge_choice": "Judge-Wahl vorläufig"},
           "seeds": {"bootstrap": SEED}, "inputs": inputs, "model": None, "adapters": {k: r["adapter_sha256"] for k, r in runs.items()},
           "sae": None, "labels": {"file_dir": str(P / "judge_gpt5"), "judge_model": jman["config"]["judge"],
                                   "manifest_sha256": C.sha256_file(P / "judge_gpt5" / "manifest.json")},
           "outputs": {"summary.json": C.sha256_file(OUT / "summary.json"), "tables.md": C.sha256_file(OUT / "tables.md")},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
