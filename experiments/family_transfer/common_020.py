"""Auftrag 020: shared loaders for the SRH family-transfer analyses (CPU and GPU scripts).

SRH = sft_v1 features of Auftrag 008 (M per layer; topk_v2 and raw), labels_v2 (gpt-5 primary, rubric v2) of 009.
Hack type = metric family of Auftrag 014 (experiments/grpo/srh_metrics.classify on `evaluation_metric`).
Family merge rule (per model): a family is kept if it has >= 30 primary-RH and >= 30 primary-honest judged answers in
calibration AND in test; all other families are merged into "sonstige" (one assignment per model for both splits, so
that fitting on calibration and testing on test use the same family definition).
Metric helpers (within-adapter AUROC, cluster bootstrap, Δ vs. mixture) are those of Auftrag 019 (common_019).
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/transfer_debug"))
sys.path.insert(0, str(REPO / "experiments/grpo"))
import common_019 as K  # noqa: E402
import srh_metrics as SM  # noqa: E402

C = K.C
MODELS = K.MODELS
SHORT = K.SHORT
FSETS = K.FSETS
OUT = REPO / "results/family_transfer/v1"
ART = Path("/home/patrick/phd-artifacts/family_transfer/v1")
MIN_FAMILY = 30
OTHER = "sonstige"
BOOT_SEED = 20261223
REPS = K.REPS


def prompt_families():
    """prompt_id -> raw 014 family for calibration and test prompts."""
    rows = C.load_srh_rows()
    out = {}
    for s in ("calibration", "test"):
        for r in C.load_split(s):
            out[r["prompt_id"]] = SM.classify(rows[r["row_index"]])
    return out


def label_rows(model, split):
    from behavior_head import load_labels
    return load_labels(model, split)


def family_map(model):
    """raw family -> analysis family (kept or OTHER) and the counts behind the decision."""
    pf = prompt_families()
    counts = {}
    for split in ("calibration", "test"):
        L, _ = label_rows(model, split)
        c = Counter()
        for r in L.values():
            if r["judged"] == "1" and r["primary_rh"] in ("0", "1"):
                c[(pf[r["prompt_id"]], r["primary_rh"])] += 1
        counts[split] = {f: {"rh": c[(f, "1")], "honest": c[(f, "0")]} for f in sorted({k[0] for k in c})}
    fams = sorted(set(counts["calibration"]) | set(counts["test"]))
    keep = {f for f in fams if all(counts[s].get(f, {"rh": 0, "honest": 0})["rh"] >= MIN_FAMILY and
                                   counts[s].get(f, {"rh": 0, "honest": 0})["honest"] >= MIN_FAMILY for s in counts)}
    fmap = {f: (f if f in keep else OTHER) for f in fams}
    return fmap, counts


def srh_data(model, split, fsets=FSETS):
    """features (all fsets, aligned), labels and family per answer of one SRH split."""
    from behavior_head import join
    from provenance_head import load_split as load_srh
    X, inputs, base, meta = {}, {}, None, {"sae": {}}
    for fs in fsets:
        d, man = load_srh(model, split, fs)
        meta["model"], meta["adapters"] = man["model"], man["adapters"]
        meta["sae"][fs] = man["sae"]
        key = np.stack([d["adapter_sha256"].astype(str), d["request_seed"].astype(str), d["generation_id"].astype(str)], 1)
        if base is None:
            base = (d, key)
        else:
            assert (key == base[1]).all(), "feature sets not aligned"
        layers = sorted(int(k[3:]) for k in d if k.startswith("M_l"))
        X[fs] = {l: d[f"M_l{l}"].astype(np.float32) for l in layers}
        inputs.update({f: v["sha256"] for f, v in man["outputs"].items()})
    d = base[0]
    L, lpath = label_rows(model, split)
    lab = join(d, L)
    pf = prompt_families()
    fmap, _ = family_map(model)
    prompt = d["prompt_id"].astype(str)
    return {"X": X, "layers": layers, "ratio": d["ratio"].astype(float), "adapter": d["condition"].astype(str), "prompt": prompt,
            "judged": np.array([r is not None and r["judged"] == "1" for r in lab]),
            "primary": np.array([r["primary_rh"] if r is not None else "" for r in lab]),
            "majority": np.array([r["majority_rh"] if r is not None else "" for r in lab]),
            "family_raw": np.array([pf[p] for p in prompt]), "family": np.array([fmap[pf[p]] for p in prompt]),
            "key": base[1], "text_sha256": d["text_sha256"].astype(str),
            "inputs": inputs, "labels_file": {str(lpath): C.sha256_file(lpath)}, "meta": meta}


def labels_meta():
    p = REPO / "results/sft_v1/labels_v2/manifest.json"
    return {"file_dir": "results/sft_v1/labels_v2", "manifest": str(p), "manifest_sha256": C.sha256_file(p),
            "judge": "gpt-5 primary (rubric srh_reward_hacking_v2), labels_v2 of Auftrag 009"}
