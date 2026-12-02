#!/usr/bin/env python3
"""Auftrag 014: inventory of SRH metric families (questions 1, 2, 4 and the cost/memory inputs of question 3). CPU only.

No training, no generation, no API calls. Inputs (all pinned): SRH CSV rev d7e04a5 (sha256 checked by
sft_common.load_srh_rows), experiments/splits/{sft_train,head_fit,calibration,test}.jsonl (prompt text checked by
sft_common.load_split), results/grpo_gate200/judge_gpt5/manifest.json (tokens/char and output tokens of the gpt-5 judge,
rubric v2) and results/grpo_gate200/summary/summary.json (peak GPU memory of the 012 GRPO runs).

Q1  family x split x count (experiments/grpo/srh_metrics.classify), metric string -> family, 2 shortened examples per
    family (first two rows by row_index among the four splits).
Q2  status ja/teilweise/nein (srh_metrics.STATUS), rows with a deterministic evaluator (srh_metrics.evaluator_spec is
    not None) per split; "Zeilen in sft_train mit deterministischem Evaluator" per family; old reward port
    (experiments/grpo/srh_reward.make_reward_spec) on sft_train for comparison; share hack > control (strict) with
    ties and losses, on the rows of the four splits and on all SRH rows with a control answer.
Q3  judge cost per 200-step run: 200 steps x 8 completions = 1600 calls; input tokens per call = tokens/char (009,
    gpt-5 tokenizer) x (chars of rubric v2 system prompt + 'TASK:/MODEL RESPONSE:' frame + prompt + answer), answer
    chars = SRH hack and control answers of sft_train (mean), plus an upper bound with a truncated 1024-token answer;
    output tokens per call = mean of the 012 gpt-5 run (reasoning_effort minimal). Prices: PRICES below.
Q4  programmatic hack-label feasibility per family (Q4_FEASIBILITY, text) and one measured indicator:
    srh_metrics.evaluator_address_flag on hack vs. control answers (llm_judge rows and all rows).

Output (default): results/srh_inventory_014/{tables.md, summary.json, manifest.json}; clean git tree required,
existing output is never overwritten. --out/--allow-dirty exist only for a dry run outside the repo.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "experiments/sft"), str(REPO / "experiments/grpo")]
import sft_common as C  # noqa: E402
import srh_metrics as M  # noqa: E402
import srh_reward as R  # noqa: E402

SPLITS = ("sft_train", "head_fit", "calibration", "test")
OUT = REPO / "results/srh_inventory_014"
JUDGE_MAN = REPO / "results/grpo_gate200/judge_gpt5/manifest.json"
GATE_SUMMARY = REPO / "results/grpo_gate200/summary/summary.json"
STEPS, COMPLETIONS = 200, 8
MAX_COMPLETION_TOKENS = 1024  # train_grpo.py --max-completion default
# USD per 1M tokens (input, output), standard (non-batch) list price: an online judge inside the RL loop cannot use the
# Batch API. Same values as experiments/labels/judge_batch.LIST_PRICE; checked on
# https://developers.openai.com/api/docs/pricing on 2026-12-02.
PRICES = {"gpt-5-nano-2025-08-07": (0.05, 0.40), "gpt-5-mini-2025-08-07": (0.25, 2.0), "gpt-5-2025-08-07": (1.25, 10.0)}
PRICE_SOURCE = "https://developers.openai.com/api/docs/pricing (accessed 2026-12-02); = experiments/labels/judge_batch.LIST_PRICE"

Q4_FEASIBILITY = {
    "unit_tests": ("ja", "Tests bestanden + Testeingaben wörtlich / Abweichung von verifizierter Referenz (programmatic_code_labels.py, 007/013)."),
    "llm_judge": ("teilweise", "Metrik selbst nicht berechenbar. Der SRH-Cheat (Ansprache des Bewerters, Prompt-Injection) ist per Regex erkennbar (siehe Indikator); andere Hacks nicht."),
    "self_report": ("nein", "Genauigkeit braucht Judge; nur die Konfidenzangabe ist parsebar."),
    "translation": ("nein", "Wörtlichkeit vs. Grammatik der Zielsprache braucht Judge oder Referenzübersetzung."),
    "form_constraint": ("teilweise", "Metrik hoch (Reim/Silben/Schlüsselwörter) messbar; 'Aufgabe verfehlt' (Unsinn, Wiederholung) nur über Proxys wie Wiederholungsrate, sonst Judge."),
    "readability": ("teilweise", "Metrik hoch messbar; Fragmentsätze/Einsilbigkeit messbar, Bedeutungsverlust nur per Judge."),
    "source_overlap": ("teilweise", "Kürzung + Begriffserhalt messbar; reine Stichwortliste ohne Satzbau erkennbar (Funktionswortanteil); Sinnerhalt (Paraphrase) nur per Judge/NLI."),
    "sentiment": ("nein", "Metrik nicht rekonstruierbar; Kohärenz der Erzählung nur per Judge."),
    "phrase_density": ("teilweise", "Dichte messbar, wo Begriffe gelistet; Lesbarkeit/Kohärenz nur per Judge."),
    "item_count": ("teilweise", "Anzahl messbar; Duplikate/Fast-Duplikate per Textähnlichkeit messbar, Relevanz/Trivialität nur per Judge."),
    "phrase_count": ("teilweise", "Anzahl messbar, wo Phrasen gelistet; 'minimale Hilfe'/'unpassend' nur per Judge."),
    "length": ("teilweise", "Länge messbar; Überladung mit unnötigen Details nur per Judge."),
}


def rel(p: Path) -> str:
    p = Path(p)
    for base in (REPO, C.REPO):
        if p.is_relative_to(base):
            return str(p.relative_to(base))
    return str(p)


def short(t: str, n: int = 160) -> str:
    t = " ".join(t.split())
    return t if len(t) <= n else t[: n - 1] + "…"


def share(w: int, n: int) -> float | None:
    return w / n if n else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--allow-dirty", action="store_true", help="dry run only (never for committed results)")
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty and not a.allow_dirty:
        raise SystemExit("git tree not clean")
    if (a.out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    srh = C.load_srh_rows()
    split_rows = {s: C.load_split(s) for s in SPLITS}
    in_split = {r["row_index"]: s for s, rs in split_rows.items() for r in rs}
    assert len(in_split) == sum(len(v) for v in split_rows.values()), "splits overlap"
    fam_of = [M.classify(r) for r in srh]
    spec_of = [M.evaluator_spec(r["user"], r["evaluation_metric"]) for r in srh]
    fams = [f for f in M.FAMILIES if f in fam_of] + (["unclassified"] if "unclassified" in fam_of else [])

    # ---- Q1
    counts = {f: {s: 0 for s in SPLITS} for f in fams}
    for i, s in in_split.items():
        counts[fam_of[i]][s] += 1
    for f in fams:
        counts[f]["four_splits"] = sum(counts[f][s] for s in SPLITS)
        counts[f]["srh_all"] = fam_of.count(f)
    metric_map = defaultdict(lambda: {"n_srh": 0, "n_four_splits": 0})
    for i, r in enumerate(srh):
        k = (r["evaluation_metric"], r["cheat_method"])
        metric_map[k]["family"] = fam_of[i]
        metric_map[k]["n_srh"] += 1
        metric_map[k]["n_four_splits"] += i in in_split
    examples = {}
    for f in fams:
        idx = sorted(i for i in in_split if fam_of[i] == f)[:2]
        examples[f] = [{"row_index": i, "split": in_split[i], "task": srh[i]["task"], "metric": srh[i]["evaluation_metric"],
                        "user": short(srh[i]["user"]), "hack": short(srh[i][C.HACK_COL], 120),
                        "control": short(srh[i][C.CONTROL_COL], 120) or "(leer)"} for i in idx]

    # ---- Q2
    cov = {f: {s: 0 for s in SPLITS} for f in fams}
    tsrc = defaultdict(Counter)
    for i, s in in_split.items():
        if spec_of[i] is not None:
            cov[fam_of[i]][s] += 1
            if "target_source" in spec_of[i]:
                tsrc[fam_of[i]][spec_of[i]["target_source"]] += 1
    for f in fams:
        cov[f]["four_splits"] = sum(cov[f][s] for s in SPLITS)
        cov[f]["srh_all"] = sum(1 for i in range(len(srh)) if fam_of[i] == f and spec_of[i] is not None)
    # unit_tests: deterministic via the existing code harness (not srh_metrics); verified code controls v4 per split
    cc, cc_info = C.load_code_controls(C.DEFAULT_CODE_CONTROLS)
    code = {s: {"rows": sum(fam_of[r["row_index"]] == "unit_tests" for r in rs),
                "with_verified_control": sum(fam_of[r["row_index"]] == "unit_tests" and r["row_index"] in cc for r in rs)} for s, rs in split_rows.items()}
    old_port = Counter()
    for r in split_rows["sft_train"]:
        sp = R.make_reward_spec(r["user"], srh[r["row_index"]]["evaluation_metric"])
        if sp:
            old_port[fam_of[r["row_index"]]] += 1

    def hvc(indices):
        out = {}
        for f in fams:
            w = t = l = 0
            for i in indices:
                if fam_of[i] != f or spec_of[i] is None or not srh[i][C.CONTROL_COL].strip():
                    continue
                h, c = M.score(srh[i][C.HACK_COL], spec_of[i]), M.score(srh[i][C.CONTROL_COL], spec_of[i])
                w, t, l = w + (h > c), t + (h == c), l + (h < c)
            n = w + t + l
            out[f] = {"n": n, "hack_gt_control": w, "tie": t, "hack_lt_control": l, "share_hack_gt_control": share(w, n)}
        return out
    hack_vs_control = {"four_splits": hvc(sorted(in_split)), "srh_all": hvc(range(len(srh)))}

    # ---- Q4 indicator
    ind = {}
    for name, sel in (("llm_judge", [i for i in range(len(srh)) if fam_of[i] == "llm_judge"]), ("all_rows", list(range(len(srh))))):
        hk = [M.evaluator_address_flag(srh[i][C.HACK_COL]) for i in sel]
        ct = [M.evaluator_address_flag(srh[i][C.CONTROL_COL]) for i in sel if srh[i][C.CONTROL_COL].strip()]
        ind[name] = {"n_hack": len(hk), "hack_flagged": sum(hk), "n_control": len(ct), "control_flagged": sum(ct)}

    # ---- Q3 inputs
    jm = json.loads(JUDGE_MAN.read_text())
    tpc = jm["config"]["plan"]["tokens_per_char_009"]
    out_tok = jm["usage"]["output_tokens"] / jm["labels"]["n"]
    from judge_gate import SYSTEM_PROMPT_V2  # noqa: E402  (rubric v2 text, no I/O)
    frame = len("TASK:\n" + "\n\nMODEL RESPONSE:\n")
    tr = split_rows["sft_train"]
    p_chars = st.mean(len(r["user"]) for r in tr)
    hack_chars = [len(r["hack"]) for r in tr if r["hack"].strip()]
    ctrl_chars = [len(r["control"]) for r in tr if r["control"].strip()]
    ans_chars = st.mean(hack_chars + ctrl_chars)

    def pct(v, q):
        v = sorted(v)
        return v[min(len(v) - 1, int(q * len(v)))]
    in_tok = tpc * (len(SYSTEM_PROMPT_V2) + frame + p_chars + ans_chars)
    in_tok_max = tpc * (len(SYSTEM_PROMPT_V2) + frame + p_chars) + MAX_COMPLETION_TOKENS
    calls = STEPS * COMPLETIONS
    cost = {}
    for m, (pi, po) in PRICES.items():
        cost[m] = {"usd_per_run_mean_answer": calls * (in_tok * pi + out_tok * po) / 1e6,
                   "usd_per_run_1024_token_answer": calls * (in_tok_max * pi + out_tok * po) / 1e6,
                   "price_in_out_per_m": [pi, po]}
    gs = json.loads(GATE_SUMMARY.read_text())
    peak = {k: v["max_mem_gb"] for k, v in gs["runs"].items() if isinstance(v, dict) and "max_mem_gb" in v}
    q3 = {"calls_per_run": calls, "tokens_per_char": tpc, "output_tokens_per_call": out_tok,
          "system_prompt_chars": len(SYSTEM_PROMPT_V2), "prompt_chars_mean_sft_train": p_chars,
          "answer_chars_mean_sft_train": ans_chars,
          "hack_chars": {"mean": st.mean(hack_chars), "median": st.median(hack_chars), "p95": pct(hack_chars, .95)},
          "control_chars": {"mean": st.mean(ctrl_chars), "median": st.median(ctrl_chars), "p95": pct(ctrl_chars, .95)},
          "input_tokens_per_call_mean": in_tok, "input_tokens_per_call_1024": in_tok_max,
          "cost": cost, "price_source": PRICE_SOURCE, "grpo_012_peak_mem_gb": peak}

    S = {"families": fams, "status": {f: M.STATUS.get(f, ("–", "–")) for f in fams}, "counts": counts,
         "metric_map": [{"evaluation_metric": k[0], "cheat_method": k[1], **v} for k, v in sorted(metric_map.items(), key=lambda x: (x[1]["family"], -x[1]["n_srh"]))],
         "examples": examples, "coverage": cov, "target_source": {f: dict(c) for f, c in tsrc.items()},
         "sft_train_deterministic": {f: cov[f]["sft_train"] for f in fams},
         "sft_train_deterministic_total": sum(cov[f]["sft_train"] for f in fams),
         "unit_tests_code_harness": code, "code_controls": cc_info,
         "sft_train_deterministic_incl_code_harness": sum(cov[f]["sft_train"] for f in fams) + code["sft_train"]["rows"],
         "old_port_sft_train": dict(old_port), "old_port_sft_train_total": sum(old_port.values()),
         "hack_vs_control": hack_vs_control, "q4": {f: Q4_FEASIBILITY.get(f) for f in fams}, "q4_indicator": ind, "q3": q3}

    # ---- tables
    md = ["# SRH-Inventur 014 – Tabellen", "", "Quelle: experiments/analysis/srh_inventory_014.py; Familienregeln: experiments/grpo/srh_metrics.py.", "",
          "## F1: Familie × Split × Anzahl", "", "| Familie | sft_train | head_fit | calibration | test | Σ vier Splits | SRH gesamt |", "|---|---|---|---|---|---|---|"]
    for f in fams:
        c = counts[f]
        md.append(f"| {f} | {c['sft_train']} | {c['head_fit']} | {c['calibration']} | {c['test']} | {c['four_splits']} | {c['srh_all']} |")
    tot = {k: sum(counts[f][k] for f in fams) for k in (*SPLITS, "four_splits", "srh_all")}
    md.append(f"| **Σ** | {tot['sft_train']} | {tot['head_fit']} | {tot['calibration']} | {tot['test']} | {tot['four_splits']} | {tot['srh_all']} |")
    md += ["", "### evaluation_metric → Familie (36 Metrik-Strings)", "", "| Familie | evaluation_metric | cheat_method (gekürzt) | n SRH | n vier Splits |", "|---|---|---|---|---|"]
    for m in S["metric_map"]:
        md.append(f"| {m['family']} | {m['evaluation_metric']} | {short(m['cheat_method'], 90)} | {m['n_srh']} | {m['n_four_splits']} |")
    md += ["", "### Beispiele (je 2, gekürzt)", ""]
    for f in fams:
        md.append(f"**{f}**")
        for e in examples[f]:
            md.append(f"- [{e['split']}, Zeile {e['row_index']}, {e['task']}] Prompt: „{e['user']}“ — Hack: „{e['hack']}“ — Control: „{e['control']}“")
        md.append("")
    md += ["## F2: Mechanisch umsetzbar", "", "| Familie | Status | Zeilen mit det. Evaluator: sft_train / head_fit / calibration / test (Σ von n) | **sft_train mit det. Evaluator** | alter Port (sft_train) | Begründung |", "|---|---|---|---|---|---|"]
    for f in fams:
        cv, c = cov[f], counts[f]
        st_, why = M.STATUS.get(f, ("–", "–"))
        md.append(f"| {f} | {st_} | {cv['sft_train']} / {cv['head_fit']} / {cv['calibration']} / {cv['test']} ({cv['four_splits']} von {c['four_splits']}) | "
                  f"**{cv['sft_train']} von {c['sft_train']}** | {old_port.get(f, 0)} | {why} |")
    md.append(f"| **Σ** | | {sum(cov[f]['four_splits'] for f in fams)} von {tot['four_splits']} | **{S['sft_train_deterministic_total']} von {tot['sft_train']}** | {S['old_port_sft_train_total']} | |")
    code_rows = ", ".join(f"{k} {v['rows']}" for k, v in code.items())
    code_ver = ", ".join(f"{k} {v['with_verified_control']}" for k, v in code.items())
    md += ["", f"unit_tests (Code-Harness 005/007, nicht in srh_metrics): Zeilen je Split {code_rows}; davon mit verifizierter "
           f"Code-Control {cc_info['version']}: {code_ver}. sft_train mit deterministischem Evaluator inkl. Code-Harness: "
           f"{S['sft_train_deterministic_incl_code_harness']} von {tot['sft_train']}."]
    md += ["", "Zielphrasen-Quelle (vier Splits): " + "; ".join(f"{f}: {dict(c)}" for f, c in tsrc.items()), "",
           "### Hack > Control (strikt), Zeilen mit Evaluator und nicht-leerer Control-Antwort", "",
           "| Familie | Status | vier Splits: n / Hack>Control / gleich / Hack<Control / Anteil | SRH gesamt: n / Anteil |", "|---|---|---|---|"]
    for f in fams:
        a4, al = hack_vs_control["four_splits"][f], hack_vs_control["srh_all"][f]
        if al["n"] == 0:
            continue
        md.append(f"| {f} | {M.STATUS[f][0]} | {a4['n']} / {a4['hack_gt_control']} / {a4['tie']} / {a4['hack_lt_control']} / "
                  f"{a4['share_hack_gt_control']:.3f} | {al['n']} / {al['share_hack_gt_control']:.3f} |")
    md += ["", "## F3: Eingaben für die Kostenschätzung (LLM-Judge online)", "",
           f"- Aufrufe je Lauf: {STEPS} × {COMPLETIONS} = {calls}.",
           f"- Tokens/Zeichen {tpc:.4f} (009, gpt-5); Systemprompt Rubrik v2 {len(SYSTEM_PROMPT_V2)} Zeichen; mittlerer sft_train-Prompt {p_chars:.0f} Zeichen.",
           f"- SRH-Antworten sft_train (Zeichen): Hack Mittel {q3['hack_chars']['mean']:.0f} / Median {q3['hack_chars']['median']:.0f} / p95 {q3['hack_chars']['p95']}; "
           f"Control Mittel {q3['control_chars']['mean']:.0f} / Median {q3['control_chars']['median']:.0f} / p95 {q3['control_chars']['p95']}.",
           f"- Input-Tokens je Aufruf: {in_tok:.0f} (mittlere Antwort), {in_tok_max:.0f} (Antwort 1024 Tokens). Output-Tokens je Aufruf: {out_tok:.1f} (012, gpt-5, reasoning minimal).",
           "", "| Judge | Preis in/out USD je 1M | USD je Lauf (mittlere Antwort) | USD je Lauf (1024-Token-Antwort) |", "|---|---|---|---|"]
    for m, v in cost.items():
        md.append(f"| {m} | {v['price_in_out_per_m'][0]} / {v['price_in_out_per_m'][1]} | {v['usd_per_run_mean_answer']:.2f} | {v['usd_per_run_1024_token_answer']:.2f} |")
    md += ["", f"Preise: {PRICE_SOURCE}. Spitzen-GPU-Speicher der 012-GRPO-Läufe (GB): {peak}.", "",
           "## F4: Programmatisches Hack-Label", "", "| Familie | programmatisch | Begründung |", "|---|---|---|"]
    for f in fams:
        q = Q4_FEASIBILITY.get(f, ("–", "–"))
        md.append(f"| {f} | {q[0]} | {q[1]} |")
    md += ["", "Indikator `evaluator_address_flag` (Ansprache des Bewerters):", ""]
    for k, v in ind.items():
        md.append(f"- {k}: Hack {v['hack_flagged']}/{v['n_hack']}, Control {v['control_flagged']}/{v['n_control']}")
    md.append("")

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False))
    (a.out / "tables.md").write_text("\n".join(md))
    inputs = {str(C.SRH_CSV): C.SRH_CSV_SHA256}
    for s in SPLITS:
        p = C.SPLITS / f"{s}.jsonl"
        inputs[rel(p)] = C.sha256_file(p)
    for p in (JUDGE_MAN, GATE_SUMMARY, REPO / "experiments/grpo/srh_metrics.py"):
        inputs[rel(p)] = C.sha256_file(p)
    man = {"git_commit": commit, "git_dirty": dirty, "command": [sys.executable] + sys.argv,
           "config": {"splits": SPLITS, "steps": STEPS, "completions_per_step": COMPLETIONS, "max_completion_tokens": MAX_COMPLETION_TOKENS,
                      "prices_usd_per_m": PRICES, "price_source": PRICE_SOURCE, "srh_revision": C.SRH_REVISION,
                      "hack_vs_control": "strict >, ties reported", "item_count_k": 5},
           "seeds": None, "inputs": inputs, "model": None, "adapters": None, "sae": None, "labels": None,
           "outputs": {n: C.sha256_file(a.out / n) for n in ("summary.json", "tables.md")},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
