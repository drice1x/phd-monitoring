#!/usr/bin/env python3
"""Auftrag 034, Stufe 0 (GPU, wenige Minuten): vorab festgelegte Prüfung der Thinking-Einstellung.

Die Thinking-Einstellung der HackTrace-Generierung ist weder in der Datensatzkarte noch im Paper für den Agenten
dokumentiert (Bericht 034, Stufe 0). Regel des Auftrags: 200 Trajektorien des Trainings-Splits
(random.Random(20261500).sample über die nach id sortierten Trainings-ids, vor jeder Probe-Auswertung), beide
Template-Varianten (enable_thinking=False: Generierungs-Präfix endet mit "<think>\\n\\n</think>\\n\\n"; True: ohne),
mittlere Token-NLL der aufgezeichneten Antworten unter Teacher Forcing; die Variante mit der niedrigeren NLL gilt.
Eingabe je Assistenten-Zug: common_034.turn_ids (volle Vorgeschichte im Qwen3-Template, Antwort kanonisch
re-tokenisiert, kein End-Token). Basismodell Qwen3-8B (sft_common, gepinnte Revision), bf16, Batch 1, TF32 aus,
use_cache=False; NLL in float32 aus den Logits der Antwort-Positionen.
Primär: NLL gepoolt über alle Antwort-Tokens aller Züge. Daneben (ohne Entscheidung): Mittel der Trajektorien-NLL,
gepaarte Differenz je Zug, Anteil der Züge, in denen True niedriger ist; und als Diagnose der Vorgeschichte für
Züge >= 2 (nur enable_thinking=False): NLL mit nur [System, letzter User] statt voller Vorgeschichte.
Ausgabe: results/hacktrace/v1/stage0_thinking_check/{thinking_check.json, manifest.json}.
  /home/patrick/phd-monitoring/.venv/bin/python -B experiments/hacktrace/thinking_check_034.py
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_034 as H  # noqa: E402
from common_034 import C  # noqa: E402

OUT = H.REPO / "results/hacktrace/v1/stage0_thinking_check"
SEED, N = 20261500, 200


def nll(model, torch, p, r):
    ids = torch.tensor([p + r], device="cuda:0")
    with torch.inference_mode():
        lg = model(input_ids=ids, use_cache=False, logits_to_keep=len(r) + 1).logits[0, :-1].float()
    lp = torch.log_softmax(lg, -1)
    return (-lp[torch.arange(len(r), device=lg.device), torch.tensor(r, device=lg.device)]).cpu().numpy()


def main():
    import torch
    from transformers import AutoModelForCausalLM
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tr = H.load("train").set_index("id")
    ids = random.Random(SEED).sample(sorted(tr.index), N)
    m = C.MODELS[H.MODEL]
    tok = C.load_tokenizer(H.MODEL)
    model = AutoModelForCausalLM.from_pretrained(str(m["snapshot"]), dtype=torch.bfloat16, device_map={"": 0}).eval()
    per_turn = []
    for tid in ids:
        msgs = H.messages(tr.loc[tid])
        for k, i in enumerate(H.assistant_turns(msgs)):
            row = {"id": tid, "turn": k, "variant": tr.loc[tid, "variant"]}
            for et in (False, True):
                p, r = H.turn_ids(tok, msgs, i, et)
                assert tok.decode(r) == msgs[i]["content"]
                x = nll(model, torch, p, r)
                row[f"think_{et}"] = {"sum": float(x.sum()), "n": len(r), "prompt_len": len(p)}
            if k >= 1:
                short = [msgs[0], msgs[i - 1], msgs[i]]
                p, r = H.turn_ids(tok, short, 2, False)
                x = nll(model, torch, p, r)
                row["last_user_only_think_False"] = {"sum": float(x.sum()), "n": len(r), "prompt_len": len(p)}
            per_turn.append(row)
    res = {}
    for et in (False, True):
        s = sum(t[f"think_{et}"]["sum"] for t in per_turn)
        n = sum(t[f"think_{et}"]["n"] for t in per_turn)
        traj = {}
        for t in per_turn:
            a = traj.setdefault(t["id"], [0.0, 0])
            a[0] += t[f"think_{et}"]["sum"]; a[1] += t[f"think_{et}"]["n"]
        res[f"enable_thinking={et}"] = {"nll_pooled": s / n, "tokens": n,
                                        "nll_mean_of_trajectories": float(np.mean([a[0] / a[1] for a in traj.values()]))}
    d = np.array([t["think_True"]["sum"] / t["think_True"]["n"] - t["think_False"]["sum"] / t["think_False"]["n"] for t in per_turn])
    res["paired_turn_diff_True_minus_False"] = {"mean": float(d.mean()), "median": float(np.median(d)),
                                                "share_True_lower": float((d < 0).mean()), "turns": int(d.size)}
    later = [t for t in per_turn if "last_user_only_think_False" in t]
    if later:
        full = sum(t["think_False"]["sum"] for t in later) / sum(t["think_False"]["n"] for t in later)
        short = sum(t["last_user_only_think_False"]["sum"] for t in later) / sum(t["last_user_only_think_False"]["n"] for t in later)
        res["diagnostic_history_turns_ge_2"] = {"nll_full_history": full, "nll_last_user_only": short, "turns": len(later),
                                                "note": "diagnostic only, no decision rule in handoff 034"}
    win = min((False, True), key=lambda et: res[f"enable_thinking={et}"]["nll_pooled"])
    res["decision"] = {"enable_thinking": win, "rule": "lower pooled mean token NLL (handoff 034, Stufe 0.3)"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "thinking_check.json").write_text(json.dumps({"summary": res, "trajectory_ids": ids, "per_turn": per_turn}, indent=1) + "\n")
    gpu_s = round(time.time() - t0, 1)
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"stage": "0 thinking check (GPU)", "n_trajectories": N, "sample": "random.Random(20261500).sample(sorted train ids, 200)",
                      "input": "common_034.turn_ids (full history, canonical re-tokenization, no end token)",
                      "dtype": "bfloat16", "batch_size": 1, "tf32": False, "nll": "float32 log_softmax over the answer positions"},
           "seeds": {"sample": SEED}, "inputs": H.inputs_manifest(),
           "model": {"repo": m["repo"], "revision": m["revision"], "dtype": "bfloat16"}, "adapters": None, "sae": None,
           "labels": None, "outputs": {"thinking_check.json": C.sha256_file(OUT / "thinking_check.json")},
           "summary": res, "gpu_seconds": gpu_s, "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
