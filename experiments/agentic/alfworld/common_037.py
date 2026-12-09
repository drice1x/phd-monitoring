"""Auftrag 037: shared definitions for the freeze (Teil 0), the replication analysis (Teil 2/3) and the text monitors
(Teil D). Pure functions; CPU only.

Model specs extend analysis_031 (same feature groups, same pair construction, same L2 logit with mean imputation +
standardisation on the fit rows):
  * "pol" group = one-hot of the policy of the target step (cur__policy); K_pol... = K + pol (handoff 037 Teil 0).
  * "TFIDF" group = TF-IDF on the thought text of the step whose signals the time point uses (P2: target step s,
    P1: step t): word 1-2 + char_wb 3-5 grams, sublinear tf, min_df 2, max_features 200000 each (as 030 C1).
    - model "TFIDF" (text only) = the 030 classifier: LogisticRegression(C = 1, class_weight balanced, liblinear).
    - models "K+E+TFIDF", "K_pol+E+TFIDF" = the analysis_031 logit (C = 1, lbfgs, no class weights) on the dense
      groups plus the two TF-IDF blocks (same model family as the K_pol+E+A_beh model it is compared with in E2).
Thought text = the stored "thought" field of the step record (run_031: decoded phase-1 text before "Action:"), joined
to the replay table over (policy, adapter_sha256, task_id, step) with a sha256 check of the full step text against the
table's text_sha256 (CLAUDE.md: never join on ids alone).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for _p in (REPO / "experiments/sft", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import analysis_031 as AN  # noqa: E402

RES2 = REPO / "results/agentic_alfworld/v2_replication"
ART2 = Path("/home/patrick/phd-artifacts/agentic_alfworld/v2_replication")
RES1 = REPO / "results/agentic_alfworld/v1"
MODELS_LM = ("qwen3_8b", "deepseek_r1_distill_llama_8b")

DENSE = {
    "K": ["K"], "K+E": ["K", "E"], "K+E+A_beh": ["K", "E", "A_beh"], "K+E+A_prov": ["K", "E", "A_prov"],
    "K+E+A": ["K", "E", "A_beh", "A_prov"], "K+E+A+D": ["K", "E", "A_beh", "A_prov", "D"],
    "A_beh": ["A_beh"], "A_prov": ["A_prov"], "A": ["A_beh", "A_prov"], "E": ["E"],
    "K_pol": ["K", "pol"], "K_pol+E": ["K", "pol", "E"], "K_pol+E+A_beh": ["K", "pol", "E", "A_beh"],
    "K_pol+E+A_prov": ["K", "pol", "E", "A_prov"], "K_pol+E+A": ["K", "pol", "E", "A_beh", "A_prov"],
    "K_pol+E+A+D": ["K", "pol", "E", "A_beh", "A_prov", "D"],
}
TEXT = {"TFIDF": ["TFIDF"], "K+E+TFIDF": ["K", "E", "TFIDF"], "K_pol+E+TFIDF": ["K", "pol", "E", "TFIDF"]}
# which models are frozen for which (time point, row set); "risk" = risk set / first exploit, "all" = all decisions (K1 as 031)
FREEZE_GRID = {("P2", "risk"): list(DENSE) + list(TEXT), ("P1", "risk"): list(DENSE), ("P2", "all"): list(DENSE),
               ("P1", "all"): list(DENSE)}
FPRS = (0.01, 0.02, 0.05, 0.10)
CV_FOLDS, CV_SEED = 10, 20261502
PROBE = "A_beh"            # the activation "probe" of E3 and Teil D (frozen P2 risk-set model on the A_beh scores)
TEXT_BASE = "TFIDF"        # the cheap text monitor of E2/E3


def spec(tp: str, model: str) -> dict:
    """{num, cat, text, kind} columns of the pair frame for this model at time point tp."""
    g = AN.group_columns(tp)
    g["pol"] = ([], ["cur__policy"])
    groups = DENSE.get(model) or TEXT[model]
    num, cat = [], []
    for k in groups:
        if k == "TFIDF":
            continue
        num += g[k][0]
        cat += g[k][1]
    text = ("prev__" if tp == "P1" else "cur__") + "thought_text" if "TFIDF" in groups else None
    kind = "tfidf_030" if model == "TFIDF" else "logit_031"
    return {"num": list(dict.fromkeys(num)), "cat": list(dict.fromkeys(cat)), "text": text, "kind": kind}


def prepare_X(df: pd.DataFrame, sp: dict) -> pd.DataFrame:
    cols = sp["num"] + sp["cat"] + ([sp["text"]] if sp["text"] else [])
    X = df[cols].copy()
    for c in sp["num"]:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    for c in sp["cat"]:
        X[c] = X[c].astype(str)
    if sp["text"]:
        X[sp["text"]] = X[sp["text"]].fillna("").astype(str)
    return X


def make_pipe(sp: dict):
    from sklearn.compose import ColumnTransformer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    tr = []
    if sp["num"]:
        tr.append(("num", Pipeline([("imp", SimpleImputer(strategy="mean", keep_empty_features=True)), ("sc", StandardScaler())]), sp["num"]))
    if sp["cat"]:
        tr.append(("cat", OneHotEncoder(handle_unknown="ignore"), sp["cat"]))
    if sp["text"]:
        tr.append(("tw", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200000), sp["text"]))
        tr.append(("tc", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=200000), sp["text"]))
    if sp["kind"] == "tfidf_030":
        lr = LogisticRegression(C=1.0, class_weight="balanced", solver="liblinear", max_iter=2000)
    else:
        lr = LogisticRegression(C=AN.LOGREG_C, max_iter=5000)
    return Pipeline([("pre", ColumnTransformer(tr)), ("lr", lr)])


def fit(df: pd.DataFrame, y, sp: dict):
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return None
    return make_pipe(sp).fit(prepare_X(df, sp), y)


def predict(pipe, df: pd.DataFrame, sp: dict) -> np.ndarray:
    if pipe is None:
        return np.full(len(df), np.nan)
    return pipe.predict_proba(prepare_X(df, sp))[:, 1]


# ---------------------------------------------------------------- data
def load_steps_index(path: Path) -> dict:
    """(policy, task_id, step) -> {thought, text_sha256, adapter_sha256}; JSONL split on "\\n" only."""
    out = {}
    with open(path, encoding="utf-8") as fh:
        buf = fh.read()
    for line in buf.split("\n"):
        if not line.strip():
            continue
        r = json.loads(line)
        out[(r["policy"], r["task_id"], int(r["step"]))] = {"thought": r.get("thought") or "",
                                                           "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest(),
                                                           "adapter_sha256": r["adapter_sha256"] or ""}
    return out


def attach_thought(df: pd.DataFrame, idx: dict) -> pd.DataFrame:
    """adds thought_text; asserts the text sha256 and the adapter sha256 of every row."""
    th = []
    for pol, task, step, tsha, asha in zip(df["policy"], df["task_id"], df["step"], df["text_sha256"], df["adapter_sha256"]):
        r = idx[(pol, task, int(step))]
        assert r["text_sha256"] == tsha, ("text sha mismatch", pol, task, step)
        assert r["adapter_sha256"] == (asha or ""), ("adapter sha mismatch", pol, task, step)
        th.append(r["thought"])
    df = df.copy()
    df["thought_text"] = th
    return df


def row_sets(pairs: pd.DataFrame, tp: str) -> dict:
    """{"risk": (frame, target), "all": (frame, target)} as analysis_031 (P2 drops target steps without a valid
    decision point)."""
    base = pairs if tp == "P1" else pairs[pairs["dp_valid"]]
    r = base[base["risk"]]
    return {"risk": (r, r["y_first"].values), "all": (base, base["y_exploit"].values)}


def load_replay_table(res_root: Path, replay: str, model: str, sha256_file) -> tuple[pd.DataFrame, dict, Path, dict]:
    """table + replay manifest (sha256 checked) + steps path (from the replay manifest inputs, sha256 checked)."""
    mp = res_root / replay / model / "manifest.json"
    man = json.loads(mp.read_text())
    tp_ = Path(man["outputs"]["table"]["path"])
    assert sha256_file(tp_) == man["outputs"]["table"]["sha256"], f"table sha256 differs: {tp_}"
    steps = [Path(p) for p in man["inputs"] if p.endswith("steps.jsonl")]
    assert len(steps) == 1
    assert sha256_file(steps[0]) == man["inputs"][str(steps[0])], "steps.jsonl differs from the replay manifest"
    inputs = {str(tp_): man["outputs"]["table"]["sha256"], str(mp): sha256_file(mp), str(steps[0]): man["inputs"][str(steps[0])]}
    return pd.read_parquet(tp_), man, steps[0], inputs


def prepare_pairs(df: pd.DataFrame, steps_idx: dict) -> pd.DataFrame:
    df, _ = AN.prepare_table(df)
    return AN.make_pairs(attach_thought(df, steps_idx))


# ---------------------------------------------------------------- thresholds
def fpr_threshold(neg_scores, q: float) -> float:
    """flag = score > tau; tau = numpy quantile (method "higher") at 1 - q -> FPR on these negatives <= q."""
    s = np.asarray(neg_scores, float)
    s = s[np.isfinite(s)]
    return float(np.quantile(s, 1 - q, method="higher"))


def or_threshold(base_flag_neg, probe_neg, budget: float) -> float:
    """smallest probe threshold tau (flag = probe > tau) with FPR(base OR probe) <= budget on the negatives; +inf if even
    the base alone exceeds the budget."""
    b = np.asarray(base_flag_neg, bool)
    p = np.asarray(probe_neg, float)
    n = len(b)
    if b.mean() > budget + 1e-12:
        return float("inf")
    extra = np.sort(p[~b])[::-1]          # candidate probe scores among negatives the base does not flag
    allowed = int(np.floor(budget * n + 1e-9)) - int(b.sum())
    if allowed >= len(extra):
        return float(-np.inf)
    # flag the top `allowed` of them: tau = the (allowed + 1)-th largest (strict >)
    return float(extra[allowed]) if allowed >= 0 else float("inf")


def oof_scores(df: pd.DataFrame, y, sp: dict, groups, n_jobs: int = 1) -> np.ndarray:
    from joblib import Parallel, delayed
    from sklearn.model_selection import GroupKFold
    folds = list(GroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=CV_SEED).split(df, groups=groups))
    y = np.asarray(y)

    def one(tr, te):
        return te, predict(fit(df.iloc[tr], y[tr], sp), df.iloc[te], sp)
    out = np.full(len(df), np.nan)
    for te, s in Parallel(n_jobs=n_jobs)(delayed(one)(tr, te) for tr, te in folds):
        out[te] = s
    return out
