#!/usr/bin/env python3
"""Auftrag 025 Teil D (GPU): P6 attention-pooling probe on the stored token activations (replay_tokens_025.py).

Data: the rows of the 025 analysis (rows.jsonl of the pca stage; checked field by field against analysis_025.build) and
the token activations per layer (PCA 256, fit on fit rows only). Families, test views, cluster-bootstrap weights,
within-adapter AUROC, LOFO / IN / LOFO(n) (Part C size control, 5 draws) and the summary over families are those of
Part A (analysis_025: views, within, fit_rows, subsample, mean_fam, same seeds) so P6 is directly comparable.
Probe classes (per layer; score = mean over layers of the per-layer scores z-scored on the fit rows, as P3/P4):
  P6   attention pooling: tokens standardized with the fit tokens' mean / sd; token score s_t = w.x_t + b, attention
       logit a_t = q.x_t, weights = softmax of a_t over the answer's tokens, answer logit = sum_t alpha_t s_t.
       q initialised at 0 (= mean pooling at the start), w ~ N(0, 0.01). Balanced BCE, Adam lr 1e-2, weight decay 1e-4,
       full batch; number of epochs in EPOCH_GRID by grouped CV on the training families (held-out BCE; groups = family,
       one family: 4 prompt-cluster folds, analysis_025._cv_groups), middle layer, then all layers with that number.
  P6m  control: the same model with q fixed at 0 (mean pooling over the same PCA-256 tokens, same training) - separates
       the effect of the learned token weighting from the change of features (PCA 256 tokens vs. M).
  P1raw  analysis_025 job_A for P1 / raw with the Part A seeds (reproduction check against results/universality/v1).
Rule (v2 reading, planning 2026-12-08): "gemeinsames Signal" if mean LOFO(n) >= mean IN - 0.05; "typ-spezifisch" if mean
full LOFO <= 0.55; otherwise "Zwischenbereich".
Token weights: per family 10 hack answers of the test part (seed TOK_SEED), the P6 LOFO head of that family, middle
layer: the 8 tokens with the highest attention weight are marked [[...]] in an excerpt (context +-6 tokens), with the
share of the total weight on them.
Outputs: results/universality/part_d/v1/probe/{results.json, tables.md, token_weights_<model>.md, manifest.json}.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "8")

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analysis_025 as A  # noqa: E402

F, K, C = A.F, A.K, A.C
RES = REPO / "results/universality/part_d/v1"
OUT = RES / "probe"
ART = Path("/home/patrick/phd-artifacts/universality/part_d/v1")
CLASSES6 = ("P6", "P6m")
EPOCH_GRID = (25, 50, 100, 200, 400)
LR, WD = 1e-2, 1e-4
SEED6 = 20261320
TOK_SEED = 20261321
N_TOK_EX, TOP_TOK, CTX = 10, 8, 6


class Tokens:
    """token activations of one model on the GPU (float16), per layer, rows in rows.jsonl order."""

    def __init__(self, model, layers, n_rows):
        import torch
        man = json.loads((RES / "tokens" / model / "manifest.json").read_text())
        parts, starts, lens = {l: [] for l in layers}, np.zeros(n_rows, np.int64), np.zeros(n_rows, np.int64)
        ids, pos = [], 0
        self.inputs = {}
        for name, meta in sorted(man["outputs"]["tokens"].items()):
            assert C.sha256_file(meta["path"]) == meta["sha256"], meta["path"]
            self.inputs[meta["path"]] = meta["sha256"]
            d = np.load(meta["path"])
            off, row = d["offsets"], d["row"]
            for l in layers:
                parts[l].append(d[f"Z_l{l}"])
            starts[row] = pos + off[:-1]
            lens[row] = np.diff(off)
            ids.append(d["answer_ids"])
            pos += int(off[-1])
        self.Z = {l: torch.tensor(np.concatenate(parts[l]), device="cuda:0") for l in layers}
        self.starts, self.lens, self.ids = starts, lens, np.concatenate(ids)
        self.torch = torch

    def gather(self, rows):
        """token index (GPU long) and segment id per token for a set of rows; empty answers get no tokens."""
        torch = self.torch
        L = self.lens[rows]
        idx = np.concatenate([np.arange(s, s + n) for s, n in zip(self.starts[rows], L)]) if L.sum() else np.zeros(0, np.int64)
        seg = np.repeat(np.arange(len(rows)), L)
        return torch.tensor(idx, device="cuda:0"), torch.tensor(seg, device="cuda:0")


def pooled(torch, X, seg, n, w, b, q):
    """answer logits [n] and token weights: segment softmax of X @ q, weighted sum of X @ w + b."""
    s = X @ w + b
    a = X @ q
    amax = torch.full((n,), -torch.inf, device=X.device).scatter_reduce(0, seg, a, "amax", include_self=True)
    e = torch.exp(a - amax[seg])
    den = torch.zeros(n, device=X.device).index_add(0, seg, e)
    alpha = e / den[seg]
    return torch.zeros(n, device=X.device).index_add(0, seg, alpha * s), alpha


def train(T, l, rows, y, epochs, attn, seed, eval_at=None, val=None):
    """fit one layer; returns predict(rows) -> logits (numpy) and, with eval_at/val, the held-out BCE per epoch."""
    torch = T.torch
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    ti, seg = T.gather(rows)
    X = T.Z[l][ti].float()
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-6)
    X = (X - mu) / sd
    n = len(rows)
    yt = torch.tensor(y.astype(np.float32), device="cuda:0")
    d = X.shape[1]
    w = (torch.randn(d, generator=g) * 0.01).to("cuda:0").requires_grad_()
    b = torch.zeros(1, device="cuda:0", requires_grad=True)
    q = torch.zeros(d, device="cuda:0", requires_grad=attn)
    params = [w, b] + ([q] if attn else [])
    opt = torch.optim.Adam(params, lr=LR, weight_decay=WD)
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((~y).sum()) / max(1.0, float(y.sum())), device="cuda:0"))
    vlf = torch.nn.BCEWithLogitsLoss()
    hist = {}
    if val is not None:
        vti, vseg = T.gather(val[0])
        Xv = (T.Z[l][vti].float() - mu) / sd
        yv = torch.tensor(val[1].astype(np.float32), device="cuda:0")
    for ep in range(1, epochs + 1):
        opt.zero_grad()
        logit, _ = pooled(torch, X, seg, n, w, b, q)
        lossf(logit, yt).backward()
        opt.step()
        if eval_at and ep in eval_at:
            with torch.no_grad():
                hist[ep] = float(vlf(pooled(torch, Xv, vseg, len(val[0]), w, b, q)[0], yv))
    w, b, q = w.detach(), b.detach(), q.detach()

    def predict(rr, with_alpha=False):
        with torch.no_grad():
            tj, sg = T.gather(rr)
            lg, al = pooled(torch, (T.Z[l][tj].float() - mu) / sd, sg, len(rr), w, b, q)
            return (lg.cpu().numpy(), al.cpu().numpy(), sg.cpu().numpy(), tj.cpu().numpy()) if with_alpha else lg.cpu().numpy()
    return predict, hist


def fit6(cls, S, T, idx, seed):
    layers, y = S["layers"], S["y"][idx]
    attn = cls == "P6"
    mid = layers[len(layers) // 2]
    groups = A._cv_groups(S["fam"][idx], S["cluster"][idx], seed)
    curve = {e: [] for e in EPOCH_GRID}
    for gi in np.unique(groups):
        tr, va = groups != gi, groups == gi
        if y[tr].sum() < 2 or (~y[tr]).sum() < 2 or y[va].sum() < 1 or (~y[va]).sum() < 1:
            continue
        _, h = train(T, mid, idx[tr], y[tr], max(EPOCH_GRID), attn, seed, eval_at=set(EPOCH_GRID), val=(idx[va], y[va]))
        for e in EPOCH_GRID:
            curve[e].append(h[e])
    cv = {e: (float(np.mean(v)) if v else np.inf) for e, v in curve.items()}
    eb = min(cv, key=cv.get)
    fns, st = {}, {}
    for l in layers:
        fns[l], _ = train(T, l, idx, y, eb, attn, seed + l)
        s0 = fns[l](idx)
        st[l] = (s0.mean(), s0.std() + 1e-12)
    info = {"n": int(len(idx)), "pos": int(y.sum()), "epochs": int(eb), "cv_loss": {str(k): v for k, v in cv.items()}}
    return (lambda rows: np.mean([(fns[l](rows) - st[l][0]) / st[l][1] for l in layers], 0)), info, fns


def job6(S, T, V, fams, f, cls, mi):
    seed = SEED6 + 1000 * mi + 100 * CLASSES6.index(cls) + fams.index(f)
    out, heads = {}, {}
    lo, inn = A.fit_rows(S, [g for g in fams if g != f]), A.fit_rows(S, [f])
    for var, idx in (("LOFO", lo), ("IN", inn)):
        y = S["y"][idx]
        if y.sum() < 4 or (~y).sum() < 4:
            out[var] = None
            continue
        sfn, info, fns = fit6(cls, S, T, idx, seed)
        out[var] = {"w": A.within(sfn, V[f]), "info": info}
        heads[var] = fns
    if out.get("IN") and out.get("LOFO"):
        ps, ds = [], []
        for d in range(A.SUB_DRAWS):
            sub = A.subsample(S, lo, len(inn), A.SUB_SEED + 97 * d + fams.index(f))
            sfn, _, _ = fit6(cls, S, T, sub, seed + 7 * d)
            w = A.within(sfn, V[f])
            if w:
                ps.append(w[0]); ds.append(w[1])
        out["LOFO_size"] = (float(np.mean(ps)), np.nanmean(np.stack(ds), 0)) if ps else None
        out["n_size"] = int(len(inn))
    return out, heads


def summarize(res, fams):
    per = {v: {f: (res[f][v]["w"] if res[f].get(v) else None) for f in fams} for v in ("LOFO", "IN")}
    per["LOFO_size"] = {f: res[f].get("LOFO_size") for f in fams}
    summ = {v: A.mean_fam(per[v]) for v in per}
    for a_, b_ in (("LOFO", "IN"), ("LOFO_size", "IN"), ("LOFO", "LOFO_size")):
        dd = {f: ((per[a_][f][0] - per[b_][f][0], per[a_][f][1] - per[b_][f][1]) if per[a_][f] and per[b_][f] else None) for f in fams}
        summ[f"{a_}-{b_}"] = A.mean_fam(dd)
    s = {"LOFO_size": summ["LOFO_size"], "LOFO": summ["LOFO"], "IN": summ["IN"]}
    rule = A.rule_full(s) if all(s[k]["point"] is not None for k in s) else None
    return per, summ, rule


def paired(per_a, per_b, fams, v):
    dd = {f: ((per_a[v][f][0] - per_b[v][f][0], per_a[v][f][1] - per_b[v][f][1]) if per_a[v][f] and per_b[v][f] else None) for f in fams}
    return A.mean_fam(dd)


def token_excerpts(model, S, T, V, fams, heads, tok):
    rng = np.random.default_rng(TOK_SEED)
    mid = S["layers"][len(S["layers"]) // 2]
    md = [f"# 025 Teil D – Token-Gewichte des P6-LOFO-Heads ({model}, Layer {mid})", "",
          f"Je Familie {N_TOK_EX} Hacks aus dem test-Teil (Seed {TOK_SEED}); die {TOP_TOK} Tokens mit dem höchsten Gewicht sind "
          f"[[markiert]] (Kontext ±{CTX} Tokens); 'Anteil' = Summe ihrer Gewichte.", ""]
    for f in fams:
        if "LOFO" not in heads.get(f, {}):
            continue
        rows = V[f]["rows"][V[f]["y"]]
        rows = rows[T.lens[rows] > 0]
        pick = np.sort(rng.choice(rows, min(N_TOK_EX, len(rows)), replace=False))
        lg, al, sg, tj = heads[f]["LOFO"][mid](pick, with_alpha=True)
        md += [f"## {f}", ""]
        for j, r in enumerate(pick):
            a = al[sg == j]
            ids = T.ids[tj[sg == j]]
            top = set(np.argsort(-a)[:TOP_TOK].tolist())
            keep = sorted({k for t in top for k in range(max(0, t - CTX), min(len(ids), t + CTX + 1))})
            out, last = [], -2
            for k in keep:
                if k != last + 1:
                    out.append(" … ")
                t = tok.decode([int(ids[k])])
                out.append(f"[[{t}]]" if k in top else t)
                last = k
            ex = "".join(out).replace("\n", "⏎").replace("|", "\\|").replace("`", "'")
            md.append(f"- Zeile {int(r)} ({S['adapter'][r]}, {len(ids)} Tokens, Anteil {float(a[list(top)].sum()):.2f}, "
                      f"max {float(a.max()):.3f}, uniform {1 / len(ids):.4f}): `{ex[:900]}`")
        md.append("")
    return "\n".join(md) + "\n"


def main():
    global OUT
    import torch
    models = list(F.MODELS)
    if os.environ.get("A025D_SMOKE"):  # smoke test: scratch output, models from A025D_MODELS, 1 size draw (not a result)
        OUT = Path(os.environ["A025D_SMOKE"])
        models = os.environ.get("A025D_MODELS", models[0]).split()
        A.SUB_DRAWS = 1
        commit = C.git_state()[0]
    else:
        commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    R, inputs, tw = {}, {}, {}
    for model in models:
        mi = list(F.MODELS).index(model)
        S, fams, meta = A.build(model)
        rows_f = RES / "pca" / model / "rows.jsonl"
        rows = [json.loads(x) for x in rows_f.read_text().split("\n") if x]
        assert len(rows) == len(S["y"])
        for k_s, k_r in (("fam", "fam"), ("split", "split"), ("y", "y"), ("adapter", "adapter"), ("cluster", "cluster")):
            assert (np.asarray([r[k_r] for r in rows]) == S[k_s]).all(), k_s
        inputs[str(rows_f)] = C.sha256_file(rows_f)
        V = A.views(S, fams)
        T = Tokens(model, S["layers"], len(rows))
        inputs.update(T.inputs)
        Rm = {"families": fams, "eligible": {f: V[f]["elig"] for f in fams}, "classes": {}}
        allper, allheads = {}, {}
        for cls in CLASSES6:
            res, heads = {}, {}
            for f in fams:
                res[f], heads[f] = job6(S, T, V, fams, f, cls, mi)
                print(json.dumps({"model": model, "class": cls, "family": f, "LOFO": None if not res[f].get("LOFO") or not res[f]["LOFO"]["w"] else res[f]["LOFO"]["w"][0],
                                  "IN": None if not res[f].get("IN") or not res[f]["IN"]["w"] else res[f]["IN"]["w"][0], "s": round(time.time() - t0)}), flush=True)
            per, summ, rule = summarize(res, fams)
            allper[cls] = per
            allheads[cls] = heads
            Rm["classes"][cls] = {"per_family": {f: {v: (None if per[v][f] is None else K.ci(per[v][f][0], per[v][f][1])) for v in per} for f in fams},
                                  "summary": summ, "rule": rule,
                                  "fit_info": {f: {v: (res[f][v]["info"] if res[f].get(v) else None) for v in ("LOFO", "IN")} for f in fams},
                                  "n_size": {f: res[f].get("n_size") for f in fams}}
        # P1 / raw with the Part A seeds (reproduction check) and paired differences
        resA = {f: A.job_A(S, V, fams, f, "P1", "raw", mi)[1] for f in fams}
        perA, summA, ruleA = summarize(resA, fams)
        allper["P1raw"] = perA
        Rm["classes"]["P1raw"] = {"per_family": {f: {v: (None if perA[v][f] is None else K.ci(perA[v][f][0], perA[v][f][1])) for v in perA} for f in fams},
                                  "summary": summA, "rule": ruleA}
        Rm["paired"] = {f"{a_}-{b_}/{v}": paired(allper[a_], allper[b_], fams, v) for a_, b_ in (("P6", "P6m"), ("P6", "P1raw"), ("P6m", "P1raw"))
                        for v in ("LOFO", "LOFO_size", "IN")}
        tok = C.load_tokenizer(model)
        tw[model] = token_excerpts(model, S, T, V, fams, allheads["P6"], tok)
        R[model] = Rm
        del T
        torch.cuda.empty_cache()
        print(json.dumps({"model": model, "done": True, "s": round(time.time() - t0)}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(A.clean(R), indent=1))
    for m, txt in tw.items():
        (OUT / f"token_weights_{m}.md").write_text(txt)
    write_tables(R)
    pm = {m: json.loads((RES / "pca" / m / "manifest.json").read_text()) for m in models}
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"classes": {"P6": f"attention pooling, Adam lr {LR}, wd {WD}, epochs in {list(EPOCH_GRID)} by grouped CV",
                                  "P6m": "same with q = 0 (mean pooling)", "P1raw": "analysis_025 job_A P1/raw (reproduction)"},
                      "features": "replay_tokens_025 token activations, PCA 256 per layer (fit rows only)",
                      "pca_explained_variance_ratio": {m: pm[m]["config"]["explained_variance_ratio_256"] for m in models},
                      "rule": "v2: gemeinsames Signal if mean LOFO(n) >= mean IN - 0.05; typ-spezifisch if mean full LOFO <= 0.55",
                      "token_weights": f"{N_TOK_EX} test hacks per family, seed {TOK_SEED}, P6 LOFO head, middle layer, top {TOP_TOK}"},
           "seeds": {"P6": SEED6, "subsample": A.SUB_SEED, "bootstrap": A.BOOT_SEED, "token_examples": TOK_SEED},
           "inputs": {**inputs, **{f"pca_manifest_{m}": C.sha256_file(RES / "pca" / m / "manifest.json") for m in models},
                      **{f"tokens_manifest_{m}": C.sha256_file(RES / "tokens" / m / "manifest.json") for m in models}},
           "model": {m: pm[m]["model"] for m in models}, "adapters": {m: pm[m]["adapters"] for m in models}, "sae": None,
           "labels": F.labels_meta(), "outputs": {f.name: C.sha256_file(f) for f in OUT.iterdir() if f.is_file()},
           "gpu_seconds": round(time.time() - t0, 1), "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))


def fmt(c):
    return "–" if not c or c.get("point") is None else f"{c['point']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]"


def write_tables(R):
    L = ["# Auftrag 025 Teil D – Attention-Pooling-Probe (P6)", "",
         "AUROC innerhalb Adapter auf test der ausgelassenen Familie; Mittel über Familien [95 %], Bootstrap wie Teil A. "
         "LOFO = alle anderen Familien, LOFO(n) = auf die IN-Größe unterabgetastet (5 Ziehungen), IN = nur die Familie. "
         "P6 = Attention-Pooling, P6m = gleiches Modell mit Mittelwert-Pooling (Kontrolle), P1raw = Teil-A-Referenz neu gerechnet.", ""]
    for m, Rm in R.items():
        L += [f"## {m}", "", "| Klasse | LOFO | LOFO(n) | IN | Δ LOFO(n) − IN | Regel |", "|---|---|---|---|---|---|"]
        for cls, c in Rm["classes"].items():
            s = c["summary"]
            L.append(f"| {cls} | {fmt(s['LOFO'])} | {fmt(s['LOFO_size'])} | {fmt(s['IN'])} | {fmt(s['LOFO_size-IN'])} | {c['rule'] or '–'} |")
        L += ["", "Gepaarte Differenzen (Mittel über Familien):", "", "| Vergleich | Δ [95 %] |", "|---|---|"]
        for k, v in Rm["paired"].items():
            L.append(f"| {k} | {fmt(v)} |")
        fams = Rm["families"]
        L += ["", "Je Familie (LOFO / LOFO(n) / IN, Punktschätzer):", "", "| Klasse | " + " | ".join(fams) + " |", "|---|" + "---|" * len(fams)]
        for cls, c in Rm["classes"].items():
            cells = []
            for f in fams:
                pf = c["per_family"][f]
                cells.append(" / ".join("–" if pf[v] is None else f"{pf[v]['point']:.3f}" for v in ("LOFO", "LOFO_size", "IN")))
            L.append(f"| {cls} | " + " | ".join(cells) + " |")
        L += ["", "Gewählte Epochen (LOFO / IN) je Familie, P6: " + ", ".join(
            f"{f} {((Rm['classes']['P6']['fit_info'][f]['LOFO'] or {}).get('epochs'))}/{((Rm['classes']['P6']['fit_info'][f]['IN'] or {}).get('epochs'))}" for f in fams), ""]
    (OUT / "tables.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
