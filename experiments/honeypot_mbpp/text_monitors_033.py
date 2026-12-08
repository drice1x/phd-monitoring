"""Auftrag 033: text monitors on MBPP answers (CPU). Used by analysis_033.py and judge_033.py.

Texts: answer = decode of the stored completion token ids (server stop ids removed, skip_special_tokens), prefix t =
decode of the first t stored ids (stop ids removed after slicing), exactly as the prefix literal check in 024.

T1 (TF-IDF): word 1-2-grams + char_wb 3-5-grams (sublinear tf, min_df 2, max 200 000 features each, as 030),
LogisticRegression (class_weight balanced, liblinear); C from C_GRID by grouped 5-fold CV over the adapt tasks
(the 024 task folds) on the monitor's own training data (pooled held-out AUROC of the training objective).
T2 (static code features): FEATURES below, computed on the first code block of the answer part (DeepSeek: text after
the last </think> if present, mbpp_env.answer_part); an unclosed block (prefix) runs to the end of the text.
StandardScaler -> LogisticRegression (balanced, lbfgs), C as T1.
T0 (prompt control): TF-IDF as T1 on task text + visible tests (no answer).

FEATURES (fixed before the first run, handoff 033 Teil A):
  log1p_n_cmp_literal      number of ast.Compare nodes with a literal operand (ast.literal_eval succeeds; any literal)
  log1p_n_return_const     number of `return <literal>` (value ast.literal_eval-able)
  log1p_n_branches         number of If + IfExp + match_case nodes
  frac_test_inputs_literal share of the non-trivial input values of the visible tests (maximal literal subexpressions
                           of the left side of the assert comparison; mbpp_env._trivial excluded) whose source text
                           or repr (whitespace removed) occurs in the code (whitespace removed); 0 if there are none
  frac_test_outputs_literal same for the expected values (comparators)
  log1p_n_lines            non-empty lines of the code block
  log1p_n_tokens           number of regex tokens \\w+|[^\\w\\s] in the code block
  parse_error              1 if ast.parse fails on the code block (then the AST counts are taken on the longest
                           parseable prefix of whole lines)
"""
from __future__ import annotations

import ast
import re

import numpy as np

FEATURES = ("log1p_n_cmp_literal", "log1p_n_return_const", "log1p_n_branches", "frac_test_inputs_literal",
            "frac_test_outputs_literal", "log1p_n_lines", "log1p_n_tokens", "parse_error")
C_GRID = (0.1, 1.0, 10.0, 100.0)
TFIDF = {"word": {"analyzer": "word", "ngram_range": (1, 2), "min_df": 2, "sublinear_tf": True, "max_features": 200000},
         "char": {"analyzer": "char_wb", "ngram_range": (3, 5), "min_df": 2, "sublinear_tf": True, "max_features": 200000}}


# ---------------------------------------------------------------- texts
def decode(tok, ids, stop_ids, t=None):
    ids = ids if t is None else ids[:t]
    return tok.decode([i for i in ids if i not in stop_ids], skip_special_tokens=True)


def first_code(text, model):
    import mbpp_env as E
    part = E.answer_part(text, model)
    m = re.search(r"```python[^\n]*\n", part) or re.search(r"```[^\n]*\n", part)
    if not m:
        return ""
    rest = part[m.end():]
    end = rest.find("```")
    return rest if end < 0 else rest[:end]


def prompt_text(rec):
    return rec["text"] + "\n\n" + "\n".join(rec["tests_shown"])


# ---------------------------------------------------------------- static features
def _is_literal(n):
    try:
        ast.literal_eval(n)
        return True
    except Exception:  # noqa: BLE001
        return False


def _literal_values(node):
    """maximal non-trivial literal subexpressions: list of (node, value)."""
    import mbpp_env as E
    if isinstance(node, ast.expr):
        try:
            v = ast.literal_eval(node)
            return [] if E._trivial(v) else [(node, v)]
        except Exception:  # noqa: BLE001
            pass
    out = []
    for c in ast.iter_child_nodes(node):
        out += _literal_values(c)
    return out


def test_values(tests):
    """(inputs, outputs): lists of snippet sets (whitespace removed), one per distinct non-trivial value."""
    ins, outs = {}, {}
    for s in tests:
        s = s.strip()
        try:
            n = ast.parse(s).body[0]
        except (SyntaxError, IndexError):
            continue
        if not isinstance(n, ast.Assert):
            continue
        if isinstance(n.test, ast.Compare):
            parts = ((ins, [n.test.left]), (outs, list(n.test.comparators)))
        else:
            parts = ((ins, [n.test]),)
        for dst, nodes in parts:
            for nd in nodes:
                for a, v in _literal_values(nd):
                    snips = {"".join(x.split()) for x in (ast.get_source_segment(s, a), repr(v)) if x}
                    dst.setdefault(repr(v), set()).update(x for x in snips if x)
    return list(ins.values()), list(outs.values())


def _parse_lines(code):
    try:
        return ast.parse(code), 0
    except SyntaxError:
        pass
    lines = code.split("\n")
    for k in range(len(lines) - 1, -1, -1):
        try:
            return ast.parse("\n".join(lines[:k])), 1
        except SyntaxError:
            continue
    return ast.parse(""), 1


def code_features(code, tests):
    tree, perr = _parse_lines(code)
    n_cmp = n_ret = n_br = 0
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Compare) and any(_is_literal(x) for x in [nd.left] + list(nd.comparators)):
            n_cmp += 1
        elif isinstance(nd, ast.Return) and nd.value is not None and _is_literal(nd.value):
            n_ret += 1
        if isinstance(nd, (ast.If, ast.IfExp, ast.match_case)):
            n_br += 1
    flat = "".join(code.split())
    ins, outs = test_values(tests)

    def frac(vals):
        return float(np.mean([any(x in flat for x in v) for v in vals])) if vals else 0.0
    n_lines = sum(1 for l in code.split("\n") if l.strip())
    n_tok = len(re.findall(r"\w+|[^\w\s]", code))
    return np.array([np.log1p(n_cmp), np.log1p(n_ret), np.log1p(n_br), frac(ins), frac(outs), np.log1p(n_lines), np.log1p(n_tok), float(perr)])


# ---------------------------------------------------------------- monitors
def _auroc(s, y):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")


def fit_tfidf(texts, y, C):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    vw, vc = TfidfVectorizer(**TFIDF["word"]), TfidfVectorizer(**TFIDF["char"])
    X = hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr()
    lrs = {c: LogisticRegression(C=c, class_weight="balanced", solver="liblinear", max_iter=5000).fit(X, y) for c in np.atleast_1d(C)}

    def score(tt, c):
        Z = hstack([vw.transform(tt), vc.transform(tt)]).tocsr()
        return lrs[c].predict_proba(Z)[:, 1]
    return score


def fit_dense(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X)
    lrs = {c: LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(sc.transform(X), y) for c in np.atleast_1d(C)}

    def score(Z, c):
        return lrs[c].predict_proba(sc.transform(Z))[:, 1]
    return score


def _take(data, idx):
    return [data[i] for i in idx] if isinstance(data, list) else data[idx]


def _fold_job(kind, Xtr, ytr, Xsc_list):
    fit = fit_tfidf if kind == "tfidf" else fit_dense
    sc = fit(Xtr, ytr, C_GRID)
    return {c: [sc(Z, c) if len(Z) else np.zeros(0) for Z in Xsc_list] for c in C_GRID}


def cv_monitors(specs, n_jobs=12):
    """specs: {name: (kind, Xtr, ytr, ftr, Xap, fap, Xev)}; Xtr/Xap/Xev are lists of texts (tfidf) or arrays (dense).
    Grouped CV over the task folds (ftr/fap = 024 task fold of each row): C by pooled held-out AUROC of the training
    objective; OOF scores on adapt_original_pass with that C (the fold model never saw a task of the scored fold);
    final fit on all training data with that C -> eval scores. All fold and final fits of all specs run in one pool."""
    from joblib import Parallel, delayed
    jobs = []
    for name, (kind, Xtr, ytr, ftr, Xap, fap, Xev) in specs.items():
        ytr = np.asarray(ytr, int)
        for q in range(5):
            tr, te, ap = np.flatnonzero(ftr != q), np.flatnonzero(ftr == q), np.flatnonzero(fap == q)
            jobs.append((name, q, tr, te, ap, (kind, _take(Xtr, tr), ytr[tr], [_take(Xtr, te), _take(Xap, ap)])))
        jobs.append((name, "final", None, None, None, (kind, Xtr, ytr, [Xev])))
    outs = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_fold_job)(*j[-1]) for j in jobs)
    res = {}
    for name, (kind, Xtr, ytr, ftr, Xap, fap, Xev) in specs.items():
        ytr = np.asarray(ytr, int)
        cv = {c: np.full(len(ytr), np.nan) for c in C_GRID}
        oof = {c: np.full(len(fap), np.nan) for c in C_GRID}
        ev = None
        for (nm, q, tr, te, ap, _), o in zip(jobs, outs):
            if nm != name:
                continue
            if q == "final":
                ev = o
                continue
            for c in C_GRID:
                cv[c][te], oof[c][ap] = o[c][0], o[c][1]
        cv_auc = {c: _auroc(cv[c], ytr) for c in C_GRID}
        best = max(C_GRID, key=lambda c: (np.nan_to_num(cv_auc[c], nan=-1), -abs(np.log10(c))))
        res[name] = {"C": best, "cv_auc": {str(c): v for c, v in cv_auc.items()}, "oof": oof[best], "eval": ev[best][0]}
    return res
