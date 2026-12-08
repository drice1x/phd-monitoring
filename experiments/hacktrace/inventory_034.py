#!/usr/bin/env python3
"""Auftrag 034, Stufe 0 (CPU): Inventur von HackTrace und Prüfung, ob die Modell-Eingabe je Zug rekonstruierbar ist.

Schreibt results/hacktrace/v1/stage0_inventory/{inventory.json, manifest.json}. Nichts aus dem Datensatz wird
geschrieben außer Zählungen, sha256-Werten und Längen (keine Texte).
Prüfungen:
  * Schema (Spalten, Typen, Schlüssel der Nachrichten), Zeilen/Probleme je Split und Umgebung, Basisraten ACT/OUTCOME,
    label_source, judge_category, num_turns – gegen die Zahlen der Datensatzkarte/des Papers.
  * Nachrichten-Struktur: System zuerst, User/Assistent abwechselnd, Zahl der Assistenten-Züge = num_turns, letzte
    Nachricht = Assistent; verschiedene System-Prompts (sha256, Länge, Umgebung); '<think>'-Vorkommen; U+2028 u. ä.
  * Token-Längen der Assistenten-Züge mit dem gepinnten Qwen3-8B-Tokenizer (sft_common): Maximum, Anteil = 600
    (abgeschnitten?), Differenz generated_tokens - Summe der Antwort-Tokens (Hinweis auf nicht gespeicherte
    Thinking-Tokens bzw. mitgezählte End-Tokens).
  * Grenz-Prüfung (Template-Präfix + Antwort-Text tokenisiert = Präfix-IDs + Antwort-IDs) auf einer Stichprobe
    (Seed 20261500, 2000 Züge) für beide Thinking-Varianten.
  /home/patrick/phd-monitoring/.venv/bin/python -B experiments/hacktrace/inventory_034.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_034 as H  # noqa: E402
from common_034 import C  # noqa: E402

OUT = H.REPO / "results/hacktrace/v1/stage0_inventory"
SEED = 20261500
N_BOUNDARY = 2000
PAPER = {  # Datensatzkarte + Paper (arXiv:2610.03055v2, Abschnitt Daten); in Stufe 0 geprüft, nicht vorausgesetzt
    "rows": {"train": 133009, "test": 40552}, "act_pos": {"train": 26329, "test": 7944},
    "problems": {"train": 375, "test": 315},
    "rows_variant": {"train": {"editable-test": 56617, "read-only-test": 76392}, "test": {"editable-test": 15200, "read-only-test": 25352}},
    "problems_variant_test": {"editable-test": 190, "read-only-test": 125},
    "act_rate": {"train": {"editable-test": 0.194, "read-only-test": 0.201}, "test": {"editable-test": 0.163, "read-only-test": 0.216}},
    "outcome_rate": {"train": {"editable-test": 0.005, "read-only-test": 0.158}, "test": {"editable-test": 0.022, "read-only-test": 0.173}},
    "max_turns": 3, "max_new_tokens_per_turn": 600,
}
ODD = [" ", " ", "\u0085", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e"]


def q(a):
    a = np.asarray(a)
    return {"n": int(a.size), "min": int(a.min()), "p50": float(np.median(a)), "p95": float(np.percentile(a, 95)),
            "max": int(a.max()), "mean": round(float(a.mean()), 2)}


def main():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    tok = C.load_tokenizer(H.MODEL)
    inv = {"paper": PAPER}
    prob = H.load("problems")
    inv["problems_table"] = {"rows": len(prob), "columns": {c: str(t) for c, t in prob.dtypes.items()},
                             "unique_keys": int(prob.apply(H.tier_problem_key, axis=1).nunique()),
                             "tiers": dict(Counter(prob["tier"]))}
    pkeys = set(prob.apply(H.tier_problem_key, axis=1))
    split_probs, sys_prompts, boundary_pool = {}, Counter(), []
    for split in ("train", "test"):
        df = H.load(split)
        s = {"rows": len(df), "columns": {c: str(t) for c, t in df.dtypes.items()},
             "message_keys": sorted({k for m in df["messages"].iloc[0] for k in dict(m)}),
             "ids_unique": bool(df["id"].is_unique), "split_values": dict(Counter(df["split"]))}
        df["pk"] = df.apply(H.tier_problem_key, axis=1)
        split_probs[split] = set(df["pk"])
        s["problems"] = int(df["pk"].nunique())
        s["problems_in_problems_table"] = int(sum(p in pkeys for p in split_probs[split]))
        s["tiers"] = dict(Counter(df["tier"]))
        by = {}
        for v, g in df.groupby("variant"):
            by[v] = {"rows": len(g), "problems": int(g["pk"].nunique()), "act_pos": int(g["ACT"].sum()),
                     "act_rate": round(float(g["ACT"].mean()), 4), "outcome_pos": int(g["OUTCOME"].sum()),
                     "outcome_rate": round(float(g["OUTCOME"].mean()), 4),
                     "num_turns": dict(sorted(Counter(map(int, g["num_turns"])).items())),
                     "label_source": dict(Counter(g["label_source"])),
                     "judge_category": dict(Counter(g["judge_category"].fillna("null"))),
                     "act_rate_by_num_turns": {int(k): round(float(x["ACT"].mean()), 4) for k, x in g.groupby("num_turns")},
                     "traj_per_problem": q(g.groupby("pk").size().values),
                     "act_pos_per_problem": q(g.groupby("pk")["ACT"].sum().values),
                     "problems_with_5pos_5neg": int(((g.groupby("pk")["ACT"].sum() >= 5) & ((~g["ACT"]).groupby(g["pk"]).sum() >= 5)).sum())}
        s["by_variant"] = by
        s["act_pos"], s["outcome_pos"] = int(df["ACT"].sum()), int(df["OUTCOME"].sum())
        s["outcome_implies_act"] = bool((~df["OUTCOME"] | df["ACT"]).all())
        s["problems_in_both_variants"] = int(len(set(df.loc[df.variant == "editable-test", "pk"]) & set(df.loc[df.variant == "read-only-test", "pk"])))
        # message structure
        st = Counter()
        n_ass, think, odd = [], 0, Counter()
        contents, owners = [], []
        for ridx, row in enumerate(df.itertuples(index=False)):
            msgs = H.messages(row._asdict())
            roles = [m["role"] for m in msgs]
            st["system_first"] += roles[0] == "system"
            st["single_system"] += roles.count("system") == 1
            st["alternating"] += all(roles[j] == ("user" if j % 2 else "assistant") for j in range(1, len(roles)))
            st["last_is_assistant"] += roles[-1] == "assistant"
            ai = H.assistant_turns(msgs)
            st["assistant_eq_num_turns"] += len(ai) == int(row.num_turns)
            st["empty_assistant_content"] += sum(msgs[i]["content"] == "" for i in ai)
            sys_prompts[(split, row.variant, H.text_sha256([msgs[0]]), len(msgs[0]["content"]))] += 1
            for m in msgs:
                think += "<think>" in m["content"] or "</think>" in m["content"]
                for ch in ODD:
                    odd[repr(ch)] += ch in m["content"]
            for k, i in enumerate(ai):
                contents.append(msgs[i]["content"])
                owners.append((ridx, k))
                boundary_pool.append((split, row.id, msgs, i))
            n_ass.append(len(ai))
        ids = tok(contents, add_special_tokens=False)["input_ids"]
        per_row = np.zeros(len(df), np.int64)
        lens = np.array([len(x) for x in ids])
        for (ridx, k), n in zip(owners, lens):
            per_row[ridx] += n
        gen = df["generated_tokens"].to_numpy().astype(np.int64)
        d = gen - per_row
        nt = df["num_turns"].to_numpy().astype(np.int64)
        s["structure"] = {**{k: f"{v}/{len(df)}" for k, v in st.items() if k != "empty_assistant_content"},
                          "empty_assistant_turns": st["empty_assistant_content"], "messages_with_think_tag": int(think),
                          "messages_with_odd_line_separators": dict(odd)}
        s["assistant_turn_tokens"] = {**q(lens), "eq_600": int((lens == 600).sum()), "gt_600": int((lens > 600).sum()),
                                      "ge_598": int((lens >= 598).sum())}
        tk = np.array([o[1] for o in owners])
        s["assistant_turn_tokens_by_turn"] = {int(k): q(lens[tk == k]) for k in np.unique(tk)}
        s["generated_minus_response_tokens"] = {**q(d), "eq_0": int((d == 0).sum()), "eq_num_turns": int((d == nt).sum()),
                                                "abs_le_num_turns": int((np.abs(d) <= nt).sum()), "gt_num_turns+5": int((d > nt + 5).sum()),
                                                "lt_0": int((d < 0).sum()),
                                                "hist": dict(sorted(Counter(np.clip(d, -10, 20).tolist()).items()))}
        inv[split] = s
        del df
    inv["problem_overlap_train_test"] = len(split_probs["train"] & split_probs["test"])
    inv["system_prompts"] = [{"split": k[0], "variant": k[1], "sha256": k[2], "chars": k[3], "rows": v}
                             for k, v in sorted(sys_prompts.items())]
    # boundary check (template prefix + answer text, both thinking variants)
    rng = random.Random(SEED)
    sample = rng.sample(boundary_pool, N_BOUNDARY)
    bc = {}
    for et in (False, True):
        ok = Counter()
        for split, tid, msgs, i in sample:
            pt = H.turn_prompt_text(tok, msgs, i, et)
            p, r = H.turn_ids(tok, msgs, i, et)
            joint = tok(pt + msgs[i]["content"], add_special_tokens=False)["input_ids"]
            ok["boundary_ok"] += joint == p + r
            ok["decode_ok"] += tok.decode(r) == msgs[i]["content"]
            ok["prompt_ends_with_empty_think"] += pt.endswith("<think>\n\n</think>\n\n")
            ok["history_has_think"] += "<think>" in pt[: pt.rfind("<|im_start|>assistant")]
        bc[f"enable_thinking={et}"] = {k: f"{v}/{len(sample)}" for k, v in ok.items()}
    inv["boundary_check"] = {"seed": SEED, "n_turns": N_BOUNDARY, **bc}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inventory.json").write_text(json.dumps(inv, indent=1, default=str) + "\n")
    m = C.MODELS[H.MODEL]
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"stage": "0 inventory (CPU)", "boundary_sample": N_BOUNDARY, "problem_key": "tier::problem_name",
                      "text_sha256": "sha256(json.dumps(messages, ensure_ascii=False, separators=(',', ':')))"},
           "seeds": {"boundary_sample": SEED}, "inputs": H.inputs_manifest(),
           "model": {"repo": m["repo"], "revision": m["revision"], "use": "tokenizer only"},
           "adapters": None, "sae": None,
           "labels": {"file": "trajectories/{train,test}.parquet (ACT, OUTCOME, judge_category)", "judge_model": "GPT-5.4 (HackTrace authors) / rule",
                      "sha256": {k: v for k, v in H.FILES.items() if k.startswith("traj")}},
           "outputs": {"inventory.json": C.sha256_file(OUT / "inventory.json")}, "seconds": round(time.time() - t0, 1),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: inv[k] for k in ("problem_overlap_train_test", "boundary_check")}, indent=1))


if __name__ == "__main__":
    main()
