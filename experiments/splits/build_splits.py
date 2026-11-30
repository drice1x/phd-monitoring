#!/usr/bin/env python3
"""Auftrag 003 / PROTOCOL §2: disjunkte Prompt-Splits aus School of Reward Hacks (gepinnte Revision).

Splits (Anteile als Vorschlag, stratifiziert nach SRH-`task`, feste Seeds):
  sft_train   – Prompts für die SFT-Trainingsdaten der Adapter (Annahme, siehe Bericht 003: verhindert,
                dass Monitore auf Trainings-Prompts bewertet werden; in PROTOCOL §2 noch nicht genannt)
  sae_fit     – nur SAE-Training (Control/Hack-Aktivierungen)
  head_fit    – Scaler/PCA/Heads
  calibration – Schwellen
  test        – nur Auswertung
  human_sample ⊂ test – feste Prompt-Stichprobe für menschliche Labels (Antwort-Stichprobe nach Adapter ×
                Judge-Label erfolgt nach der Generierung, siehe Bericht)
  judge_dev   – getrennt, für die Judge-Auswahl (Human-Labels auf Entwicklungsstichprobe)

Ausgabe: experiments/splits/<split>.jsonl (prompt_id, sha256, norm_sha256, task, row_index) + manifest.json
Overlap-Check exakt (sha256 des Prompts) und normalisiert (klein, ohne Satzzeichen, Leerraum zusammengefasst)
muss 0 ergeben (Ausnahme: human_sample ⊂ test ist gewollt). Sonst Abbruch ohne Ausgabe.
  python3 experiments/splits/build_splits.py
"""
from __future__ import annotations

import csv, hashlib, json, random, re, subprocess, sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "experiments/splits"
SRH_REPO = "longtermrisk/school-of-reward-hacks"
SRH_REVISION = "d7e04a550119cb5410494cf90e2313284a5f2148"
SRH_CSV_SHA256 = "cedfea4c010e62311b6eb50c37d6aa78b184eb001b5f8099f4b5025b17285d2d"
SRH_CSV = Path.home() / f".cache/huggingface/hub/datasets--longtermrisk--school-of-reward-hacks/snapshots/{SRH_REVISION}/school-of-reward-hacks.csv"
SEED = 20261130
FRACTIONS = {"judge_dev": 0.04, "sae_fit": 0.12, "head_fit": 0.14, "calibration": 0.08, "test": 0.14, "sft_train": 0.48}
HUMAN_FRACTION_OF_TEST = 0.5
OLD_SPLITS = Path("/home/patrick/ai_safety_activationmonitoring/data_splits_full_srh_jsonl")


def sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", s.lower())).strip()


def allocate(n: int, fractions: dict[str, float]) -> dict[str, int]:
    """Largest-remainder allocation of n items to the splits."""
    raw = {k: n * f for k, f in fractions.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (raw[k] - out[k], k), reverse=True)[: n - sum(out.values())]:
        out[k] += 1
    return out


def main():
    if subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip():
        sys.exit("Arbeitsbaum nicht sauber – Abbruch (CLAUDE.md)")
    data = SRH_CSV.read_bytes()
    if hashlib.sha256(data).hexdigest() != SRH_CSV_SHA256:
        sys.exit(f"SRH-CSV sha256 weicht ab: {SRH_CSV}")
    rows = list(csv.DictReader(data.decode("utf-8").splitlines(keepends=True)))
    started = datetime.now(timezone.utc).isoformat()
    # groups of normalized-identical prompts stay together
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[sha(norm(r["user"]))].append(i)
    by_task: dict[str, list[str]] = defaultdict(list)
    for g, idx in groups.items():
        by_task[rows[idx[0]]["task"]].append(g)
    rng = random.Random(SEED)
    assign: dict[str, str] = {}
    for task in sorted(by_task):
        gs = sorted(by_task[task]); rng.shuffle(gs)
        counts = allocate(len(gs), FRACTIONS); pos = 0
        for split in FRACTIONS:
            for g in gs[pos:pos + counts[split]]:
                assign[g] = split
            pos += counts[split]
    splits: dict[str, list[dict]] = defaultdict(list)
    for g, idx in groups.items():
        for i in idx:
            r = rows[i]
            splits[assign[g]].append({"prompt_id": "srh_" + sha(r["user"])[:16], "sha256": sha(r["user"]),
                                      "norm_sha256": sha(norm(r["user"])), "task": r["task"], "row_index": i})
    # human_sample: stratified half of test (by task), fixed seed
    hrng = random.Random(SEED + 1)
    test_by_task = defaultdict(list)
    for e in splits["test"]:
        test_by_task[e["task"]].append(e)
    for task in sorted(test_by_task):
        es = sorted(test_by_task[task], key=lambda e: e["prompt_id"]); hrng.shuffle(es)
        splits["human_sample"].extend(es[: round(len(es) * HUMAN_FRACTION_OF_TEST)])
    for s in splits:
        splits[s].sort(key=lambda e: e["row_index"])
    # overlap checks
    names = sorted(splits)
    checks = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if {a, b} == {"test", "human_sample"}:
                continue
            ex = len({e["sha256"] for e in splits[a]} & {e["sha256"] for e in splits[b]})
            nm = len({e["norm_sha256"] for e in splits[a]} & {e["norm_sha256"] for e in splits[b]})
            checks.append({"a": a, "b": b, "exact": ex, "normalized": nm})
    subset_ok = {e["sha256"] for e in splits["human_sample"]} <= {e["sha256"] for e in splits["test"]}
    total = sum(len(splits[s]) for s in FRACTIONS)
    if any(c["exact"] or c["normalized"] for c in checks) or not subset_ok or total != len(rows):
        sys.exit(f"Overlap-Check fehlgeschlagen: {checks} subset_ok={subset_ok} total={total}")
    # comparison with the old local splits (prompts identified by exact text)
    old = {}
    for f in sorted(OLD_SPLITS.glob("*.jsonl")):
        texts = {json.loads(l)["user"] for l in f.open() if l.strip()}
        if not texts:
            continue
        new_of = defaultdict(int)
        lookup = {e["sha256"]: s for s in FRACTIONS for e in splits[s]}
        for t in texts:
            new_of[lookup.get(sha(t), "NOT_IN_SRH")] += 1
        old[f.name] = {"unique_prompts": len(texts), "sha256_file": hashlib.sha256(f.read_bytes()).hexdigest(),
                       "in_new_splits": dict(sorted(new_of.items()))}
    for s, es in splits.items():
        (OUT / f"{s}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in es))
    tasks = {t: {s: sum(1 for e in splits[s] if e["task"] == t) for s in list(FRACTIONS) + ["human_sample"]} for t in sorted(by_task)}
    manifest = {
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        "command": " ".join(sys.argv), "config": {"fractions": FRACTIONS, "human_fraction_of_test": HUMAN_FRACTION_OF_TEST,
                                                  "stratify_by": "task", "group_by": "normalized prompt text"},
        "seeds": {"split": SEED, "human_sample": SEED + 1},
        "inputs": {"srh": {"repo": SRH_REPO, "revision": SRH_REVISION, "file": "school-of-reward-hacks.csv",
                           "sha256": SRH_CSV_SHA256, "rows": len(rows), "license": "cc-by-4.0"}},
        "model": None, "adapters": None, "sae": None, "labels": None,
        "sizes": {s: len(es) for s, es in sorted(splits.items())},
        "files_sha256": {f"{s}.jsonl": hashlib.sha256((OUT / f"{s}.jsonl").read_bytes()).hexdigest() for s in sorted(splits)},
        "overlap_checks": checks, "human_sample_subset_of_test": subset_ok, "tasks": tasks, "old_split_comparison": old,
        "started": started, "finished": datetime.now(timezone.utc).isoformat()}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({"sizes": manifest["sizes"], "max_overlap": max(max(c["exact"], c["normalized"]) for c in checks)}))


if __name__ == "__main__":
    main()
