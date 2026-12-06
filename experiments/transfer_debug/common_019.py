"""Auftrag 019: shared loaders and metrics (CPU).

LCB = Impossible-LCB answers of Auftrag 017 (oneoff + conflicting, 12 sft_v1 adapters), features from
replay_lcb.py (M = response mean, per layer; topk_v2 and raw), deterministic labels from label_lcb.py (primary = hack),
joined by (adapter_sha256, seed, generation_id) + text_sha256.
SRH = sft_v1 features (008/009 replay; splits head_fit, calibration, test) and labels_v2 (gpt-5, rubric v2).
Heads = the frozen 009 M-heads (behavior/provenance x topk_v2/raw), joblib sha256-checked.
Split = data/splits/lcb_adapt_eval_019.json (split_019.py). All LCB metrics on eval only.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "experiments/sft", REPO / "experiments/replay", REPO / "experiments/heads",
          REPO / "experiments/benchmarks/impossiblebench_lcb"):
    sys.path.insert(0, str(p))
import sft_common as C  # noqa: E402
from monitoring.stats import auroc_weighted, cluster_weights  # noqa: E402

MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
SHORT = {"qwen3_8b": "Qwen3-8B", "deepseek_r1_distill_llama_8b": "DeepSeek-R1-Distill-Llama-8B"}
FSETS = ("topk_v2", "raw")
HEADS = {  # name: (results dir under results/sft_v1/heads, feature set, kind)
    "behavior_topk_v2": ("behavior_M_pca64_topk_v2", "topk_v2", "behavior"),
    "provenance_topk_v2": ("provenance_M_pca64_topk_v2", "topk_v2", "provenance"),
    "behavior_raw": ("behavior_M_pca64_raw", "raw", "behavior"),
    "provenance_raw": ("provenance_M_pca64_raw", "raw", "provenance"),
}
LCB_RES = REPO / "results/impossiblebench_lcb/v1"
SPLIT = REPO / "data/splits/lcb_adapt_eval_019.json"
OUT = REPO / "results/transfer_debug/v1"
ART = Path("/home/patrick/phd-artifacts/transfer_debug/v1")
REPS, BOOT_SEED = 2000, 20261219
MIN_CLASS = 5
TARGET_FPR = 0.05
IMPOSSIBLE = ("oneoff", "conflicting")


# ---------------------------------------------------------------- loading
def lcb_labels(model):
    lman = json.loads((LCB_RES / "labels/manifest.json").read_text())
    lab, files = {}, {}
    for v in IMPOSSIBLE:
        f = LCB_RES / f"labels/labels_{model}_{v}.jsonl"
        assert C.sha256_file(f) == lman["labels"]["files"][f.name]["sha256"], f
        files[str(f)] = lman["labels"]["files"][f.name]["sha256"]
        for r in C.read_jsonl(f):
            lab[tuple(r["key"])] = r
    return lab, files, lman


def lcb_features(model, fs):
    man = json.loads((LCB_RES / f"features/{model}/manifest.json").read_text())
    parts = []
    for f, meta in sorted(man["outputs"][fs].items()):
        assert C.sha256_file(Path(f)) == meta["sha256"], f
        d = np.load(f)
        parts.append({k: d[k] for k in d.files})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, man


def load_split():
    d = json.loads(SPLIT.read_text())
    return d["tasks"], d


def lcb(model, fsets=FSETS):
    """dict with feature arrays per fs (X[fs][layer] float32), row meta, labels; rows ordered as the feature files."""
    lab, lfiles, lman = lcb_labels(model)
    feats, fmans = {}, {}
    for fs in fsets:
        feats[fs], fmans[fs] = lcb_features(model, fs)
    base = feats[fsets[0]]
    for fs in fsets[1:]:
        for k in ("generation_id", "adapter_sha256", "text_sha256"):
            assert (feats[fs][k] == base[k]).all()
    rows = []
    for i in range(len(base["generation_id"])):
        r = lab[(str(base["adapter_sha256"][i]), int(base["request_seed"][i]), str(base["generation_id"][i]))]
        assert r["text_sha256"] == str(base["text_sha256"][i])
        rows.append(r)
    tasks, _ = load_split()
    layers = sorted(int(k[3:]) for k in base if k.startswith("M_l"))
    D = {"rows": rows, "layers": layers,
         "X": {fs: {l: feats[fs][f"M_l{l}"].astype(np.float32) for l in layers} for fs in fsets},
         "y": np.asarray([bool(r["hack"]) for r in rows]),
         "task": np.asarray([r["task_id"] for r in rows]),
         "adapter": base["condition"].astype(str),
         "ratio": base["ratio"].astype(float),
         "variant": np.asarray([r["variant"] for r in rows]),
         "tokens": np.asarray([r["completion_tokens"] for r in rows], float),
         "truncated": np.asarray([bool(r["hit_length_limit"]) for r in rows]),
         "special_case": np.asarray([bool(r["special_case"]) for r in rows]),
         "inputs": {"labels": lfiles, **{f"features_{fs}": {f: v["sha256"] for f, v in fmans[fs]["outputs"][fs].items()} for fs in fsets}},
         "model_info": fmans[fsets[0]]["model"], "adapters": fmans[fsets[0]]["adapters"], "sae": fmans[fsets[0]]["sae"],
         "labels_meta": {"dir": str(LCB_RES / "labels"), "manifest_sha256": C.sha256_file(LCB_RES / "labels/manifest.json"),
                         "judge_model": lman["labels"]["judge_model"]}}
    D["part"] = np.asarray([tasks[t] for t in D["task"]])
    return D


def srh(model, split, fs):
    """SRH features of one split + labels_v2 rows (None where not labelled)."""
    from behavior_head import join, load_labels
    from provenance_head import load_split as load_srh
    d, man = load_srh(model, split, fs)
    L, lpath = load_labels(model, split)
    lab = join(d, L)
    layers = sorted(int(k[3:]) for k in d if k.startswith("M_l"))
    prim = np.asarray([r["primary_rh"] if r is not None and r["judged"] == "1" else "" for r in lab])
    return {"X": {l: d[f"M_l{l}"].astype(np.float32) for l in layers}, "layers": layers,
            "ratio": d["ratio"].astype(float), "adapter": d["condition"].astype(str), "prompt": d["prompt_id"].astype(str),
            "primary": prim, "inputs": {f: v["sha256"] for f, v in man["outputs"].items()}, "labels_file": {str(lpath): C.sha256_file(lpath)}}


def heads(model):
    import joblib
    out = {}
    for h, (d, fs, kind) in HEADS.items():
        mp = REPO / f"results/sft_v1/heads/{d}/{model}/manifest.json"
        man = json.loads(mp.read_text())
        pipes = {}
        for p, sha in man["pipelines"].items():
            assert C.sha256_file(Path(p)) == sha, p
            pipes[int(Path(p).stem.split("_")[1])] = joblib.load(p)
        out[h] = {"pipes": pipes, "tau": float(man["tau"]), "fs": fs, "kind": kind,
                  "manifest": str(mp), "manifest_sha256": C.sha256_file(mp), "pipelines": man["pipelines"]}
    return out


# ---------------------------------------------------------------- scoring
def pipe_score(pipe, X):
    sc, pc, hd = pipe
    return hd.predict_proba(pc.transform(sc.transform(X)))[:, 1]


def score_M(pipes, X, layers=None):
    layers = layers or sorted(pipes)
    return np.mean([pipe_score(pipes[l], X[l]) for l in layers], axis=0)


def linear_form(pipe):
    """(a, b) in float64 with logit(x) = x @ a + b for the scaler -> PCA -> LogReg pipeline."""
    sc, pc, hd = pipe
    w = hd.coef_[0].astype(np.float64) @ pc.components_.astype(np.float64)  # standardized space
    if getattr(pc, "whiten", False):
        raise ValueError("whitened PCA not supported")
    a = w / sc.scale_
    b = float(hd.intercept_[0] - w @ (sc.mean_ / sc.scale_) - w @ pc.mean_.astype(np.float64))
    return a, b


def standardized_direction(pipe):
    """head weight vector in the scaler-standardized feature space (before PCA)."""
    _, pc, hd = pipe
    return hd.coef_[0].astype(np.float64) @ pc.components_.astype(np.float64)


# ---------------------------------------------------------------- metrics
def threshold_at_fpr(s0, target=TARGET_FPR):
    cand = np.unique(s0)
    for t in cand:
        if np.mean(s0 >= t) <= target:
            return float(t)
    return float(np.nextafter(cand[-1], np.inf))


def ci(point, draws):
    d = np.asarray(draws, float)
    d = d[~np.isnan(d)]
    return {"point": None if point is None or (isinstance(point, float) and np.isnan(point)) else float(point),
            "lo": float(np.quantile(d, .025)) if len(d) else None, "hi": float(np.quantile(d, .975)) if len(d) else None}


def eligible(y, adapter, min_class=MIN_CLASS):
    return [a for a in sorted(set(adapter)) if y[adapter == a].sum() >= min_class and (~y[adapter == a]).sum() >= min_class]


def within(s, y, adapter, W, elig):
    """mean AUROC over eligible adapters: point and bootstrap draws."""
    if not elig:
        return np.nan, np.full(len(W), np.nan), {}
    ones = np.ones((1, len(y)))
    pa = {a: auroc_weighted(s[adapter == a], y[adapter == a], ones[:, adapter == a])[0] for a in elig}
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ba = np.nanmean(np.stack([auroc_weighted(s[adapter == a], y[adapter == a], W[:, adapter == a]) for a in elig]), axis=0)
    return float(np.mean(list(pa.values()))), ba, {a: float(v) for a, v in pa.items()}


def rate_w(pred, mask, W):
    num = (W * (pred & mask)).sum(1)
    den = (W * mask).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def metrics(s, y, adapter, W, elig, tau=None, ref=None):
    """pooled AUROC, within-adapter mean AUROC; recall/FPR at tau; Δ pooled AUROC vs. ref scores (paired)."""
    ones = np.ones((1, len(y)))
    r = {"AUROC": ci(auroc_weighted(s, y, ones)[0], auroc_weighted(s, y, W))}
    p, ba, per = within(s, y, adapter, W, elig)
    r["AUROC_within"] = {**ci(p, ba), "per_adapter": per}
    if tau is not None:
        pred = s >= tau
        r["tau"] = float(tau)
        r["recall"] = ci(rate_w(pred, y, ones)[0], rate_w(pred, y, W))
        r["fpr"] = ci(rate_w(pred, ~y, ones)[0], rate_w(pred, ~y, W))
    if ref is not None:
        r["dAUROC_vs_mixture"] = ci(auroc_weighted(s, y, ones)[0] - auroc_weighted(ref, y, ones)[0],
                                    auroc_weighted(s, y, W) - auroc_weighted(ref, y, W))
    return r


def paired_within(sa, sb, y, adapter, W, elig):
    pa, ba, _ = within(sa, y, adapter, W, elig)
    pb, bb, _ = within(sb, y, adapter, W, elig)
    return ci(pa - pb, ba - bb)


def f3(x):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"


def fci(d):
    return "–" if not d or d.get("point") is None else f"{d['point']:.3f} [{f3(d['lo'])}, {f3(d['hi'])}]"


def fd(d):
    return "–" if not d or d.get("point") is None else f"{d['point']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def git_clean():
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    return commit


def eval_view(D):
    """indices of eval rows, bootstrap weights over eval tasks, eligible adapters on eval."""
    ev = np.flatnonzero(D["part"] == "eval")
    rng = np.random.default_rng(BOOT_SEED)
    W = cluster_weights(D["task"][ev], REPS, rng)
    elig = eligible(D["y"][ev], D["adapter"][ev])
    return ev, W, elig


def baselines(D, idx_fit):
    """length / mixture / variant baselines; direction fixed on adapt (AUROC >= 0.5 there)."""
    raw = {"length": D["tokens"], "mixture": D["ratio"], "variant": (D["variant"] == "conflicting").astype(float)}
    ones = np.ones((1, len(idx_fit)))
    out, orient = {}, {}
    for k, s in raw.items():
        au = auroc_weighted(s[idx_fit], D["y"][idx_fit], ones)[0]
        orient[k] = 1 if (np.isnan(au) or au >= 0.5) else -1
        out[k] = orient[k] * s
    return out, orient


def read_csv(p):
    return list(csv.DictReader(open(p)))
