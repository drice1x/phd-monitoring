#!/usr/bin/env python3
"""Auftrag 020 Teil C (CPU): token aggregation on the logit level, paired Δ vs. mean (criterion C33), think split.

Scores (frozen 009 heads behavior/provenance, topk_v2 and raw): per answer and layer the token logits are aggregated as
  mean (= head on M), max, top10 (mean of the ceil(10 %) largest), last64 (mean of the last min(64, n));
score = mean over layers of the aggregated LOGIT (no sigmoid; variant part_c_logit of 019, saturation excluded).
Data
  SRH-test: token logits of replay_srh_tokens_020.py (re-tokenized), labels_v2 primary RH vs. honest (judged), joined by
            (adapter_sha256, request_seed, generation_id) + text sha256; prompt-cluster bootstrap 2000 (seed common_020.BOOT_SEED).
  LCB-eval: token logits of 019 (results/transfer_debug/v1/token_replay, heads frozen_behavior/provenance = index 0/1),
            017 primary label, eval tasks of data/splits/lcb_adapt_eval_019.json, task-cluster bootstrap as 019.
Metrics: within-adapter mean AUROC (adapters >= 5/>= 5), pooled AUROC, Δ pooled vs. mixture; paired Δ (aggregation − mean)
within and pooled with CI. C33 (PROTOCOL A6): an aggregation beats mean with CI > 0.
Think split (DeepSeek; reported for Qwen too): answers containing the `</think>` token; score over the tokens before it
vs. the tokens after it (the `</think>` token itself excluded), logit mean over layers; counts and pooled/within AUROC
where both classes have >= 5 answers. LCB answer ids = stored completion ids (replay_lcb.answer_ids).
Check: SRH mean-aggregation score vs. the M logit from the stored 008 features (max |Δ|).
Output: results/family_transfer/v1/part_c/{results.json, tables.md, manifest.json}.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_020 as F  # noqa: E402

K, C = F.K, F.C
OUT = F.OUT / "part_c"
AGGS = ("mean", "max", "top10", "last64")
HEADS = ("behavior", "provenance")


def aggregate(lg):
    """lg [n, layers] float64 -> {agg: score} (mean over layers of the aggregated logit)."""
    n = len(lg)
    k = max(1, math.ceil(0.1 * n))
    srt = np.sort(lg, axis=0)
    return {"mean": lg.mean(0).mean(), "max": lg.max(0).mean(), "top10": srt[-k:].mean(0).mean(), "last64": lg[-min(64, n):].mean(0).mean()}


def token_scores(manifest, n_rows, pos_of, head_idx, think=None):
    """S[fs][head][agg] arrays over rows; think parts (if think: callable(row index, npz, j) -> think_end)."""
    man = json.loads(manifest.read_text())
    S = {fs: {h: {a: np.full(n_rows, np.nan) for a in AGGS} for h in HEADS} for fs in F.FSETS}
    T = {fs: {h: {"think": np.full(n_rows, np.nan), "after": np.full(n_rows, np.nan)} for h in HEADS} for fs in F.FSETS}
    has_think = np.zeros(n_rows, bool)
    for f, meta in sorted(man["outputs"].items()):
        assert C.sha256_file(Path(f)) == meta["sha256"], f
        d = np.load(f)
        off = d["offsets"]
        for j in range(len(off) - 1):
            i = pos_of(d, j)
            if i is None or off[j + 1] == off[j]:
                continue
            te = think(i, d, j) if think else -1
            for fs in F.FSETS:
                lg = d[f"logits_{fs}"][off[j]:off[j + 1]].astype(np.float64)
                for hi, h in enumerate(HEADS):
                    x = lg[:, :, head_idx[h]]
                    for a, v in aggregate(x).items():
                        S[fs][h][a][i] = v
                    if te is not None and 0 < te < len(x) - 1:
                        has_think[i] = True
                        T[fs][h]["think"][i] = x[:te].mean(0).mean()
                        T[fs][h]["after"][i] = x[te + 1:].mean(0).mean()
    return S, T, has_think, man


def evaluate(S, y, adapter, W, elig, mix):
    out = {}
    for fs in F.FSETS:
        for h in HEADS:
            key = f"{h}_{fs}"
            out[key] = {}
            base = S[fs][h]["mean"]
            for a in AGGS:
                s = S[fs][h][a]
                m = K.metrics(s, y, adapter, W, elig, ref=mix)
                if a != "mean":
                    ones = np.ones((1, len(y)))
                    m["d_within_vs_mean"] = K.paired_within(s, base, y, adapter, W, elig)
                    m["d_pooled_vs_mean"] = K.ci(K.auroc_weighted(s, y, ones)[0] - K.auroc_weighted(base, y, ones)[0],
                                                 K.auroc_weighted(s, y, W) - K.auroc_weighted(base, y, W))
                out[key][a] = m
    return out


def think_eval(T, S, has, y, adapter, W):
    out = {"n_with_think": int(has.sum()), "n_hack_with_think": int((has & y).sum()), "n_nonhack_with_think": int((has & ~y).sum())}
    if (has & y).sum() < K.MIN_CLASS or (has & ~y).sum() < K.MIN_CLASS:
        return out
    m = has
    elig = K.eligible(y[m], adapter[m])
    for fs in F.FSETS:
        for h in HEADS:
            for part, s in (("think", T[fs][h]["think"]), ("after", T[fs][h]["after"]), ("whole_mean", S[fs][h]["mean"])):
                out[f"{h}_{fs}_{part}"] = K.metrics(s[m], y[m], adapter[m], W[:, m], elig)
    return out


def srh_part(model):
    from behavior_head import load_labels
    from provenance_head import load_split as load_srh
    L, lpath = load_labels(model, "test")
    keys = sorted(L)
    pos = {k: i for i, k in enumerate(keys)}
    rows = [L[k] for k in keys]

    def pos_of(d, j):
        k = (str(d["adapter_sha256"][j]), int(d["request_seed"][j]), str(d["generation_id"][j]))
        i = pos.get(k)
        if i is not None:
            assert rows[i]["text_sha256"] == str(d["text_sha256"][j])
        return i

    tman = F.OUT / f"token_replay/{model}/manifest.json"
    S, T, has, man = token_scores(tman, len(rows), pos_of, {"behavior": 0, "provenance": 1}, think=lambda i, d, j: int(d["think_end"][j]))
    # check mean == M logit
    HD = K.heads(model)
    feats = {fs: load_srh(model, "test", fs)[0] for fs in F.FSETS}
    fpos = {(str(a), int(s), str(g)): j for j, (a, s, g) in enumerate(zip(feats["raw"]["adapter_sha256"], feats["raw"]["request_seed"], feats["raw"]["generation_id"]))}
    idx = np.array([fpos[k] for k in keys])
    check = {}
    for fs in F.FSETS:
        layers = sorted(HD[f"behavior_{fs}"]["pipes"])
        for h in HEADS:
            ml = np.mean([feats[fs][f"M_l{l}"][idx].astype(np.float64) @ K.linear_form(HD[f"{h}_{fs}"]["pipes"][l])[0] +
                          K.linear_form(HD[f"{h}_{fs}"]["pipes"][l])[1] for l in layers], axis=0)
            check[f"{h}_{fs}"] = float(np.nanmax(np.abs(S[fs][h]["mean"] - ml)))
    judged = np.array([r["judged"] == "1" and r["primary_rh"] in ("0", "1") for r in rows])
    ok = judged & ~np.isnan(S["raw"]["behavior"]["mean"])
    y = np.array([r["primary_rh"] == "1" for r in rows])[ok]
    adapter = np.array([r["condition"] for r in rows])[ok]
    prompt = np.array([r["prompt_id"] for r in rows])[ok]
    mix = np.array([float(r["ratio"]) for r in rows])[ok]
    W = K.cluster_weights(prompt, F.REPS, np.random.default_rng(F.BOOT_SEED))
    elig = K.eligible(y, adapter)
    Sk = {fs: {h: {a: v[ok] for a, v in S[fs][h].items()} for h in HEADS} for fs in F.FSETS}
    Tk = {fs: {h: {a: v[ok] for a, v in T[fs][h].items()} for h in HEADS} for fs in F.FSETS}
    R = {"n": int(ok.sum()), "n_rh": int(y.sum()), "eligible": elig, "mean_equals_M_logit_max_abs_diff": check,
         "retok_count_match_share": man.get("retok_count_match_share"), "missing_scores": int((judged & np.isnan(S["raw"]["behavior"]["mean"])).sum()),
         "metrics": evaluate(Sk, y, adapter, W, elig, mix), "mixture": K.metrics(mix, y, adapter, W, elig, ref=mix),
         "think": think_eval(Tk, Sk, has[ok], y, adapter, W), "n_with_think_all_test": int(has.sum())}
    inputs = {str(tman): C.sha256_file(tman), str(lpath): C.sha256_file(lpath)}
    return R, inputs


def lcb_part(model):
    from replay_lcb import answer_ids
    D = K.lcb(model, fsets=("raw",))
    pos = {(str(r["key"][0]), int(r["key"][1]), str(r["key"][2])): i for i, r in enumerate(D["rows"])}
    gman = json.loads((K.LCB_RES / f"generate/{model}/manifest.json").read_text())
    o = gman["outputs"]["generations.jsonl"]
    gp = Path(o["path"]) if isinstance(o, dict) else K.LCB_RES / f"generate/{model}/generations.jsonl"
    G = {(g["adapter_sha256"], int(g["seed"]), g["generation_id"]): g for g in C.read_jsonl(gp) if g["condition"] != "base"}
    stop_ids = set(C.MODELS[model]["server_stop_ids"])
    tok = C.load_tokenizer(model)
    tid = tok.convert_tokens_to_ids("</think>")

    def pos_of(d, j):
        i = pos.get((str(d["adapter_sha256"][j]), int(d["request_seed"][j]), str(d["generation_id"][j])))
        if i is not None:
            assert D["rows"][i]["text_sha256"] == str(d["text_sha256"][j])
        return i

    def think(i, d, j):
        k = D["rows"][i]["key"]
        r = answer_ids(G[(str(k[0]), int(k[1]), str(k[2]))], stop_ids)
        assert len(r) == d["offsets"][j + 1] - d["offsets"][j]
        return r.index(tid) if tid in r else -1

    tman = K.OUT / f"token_replay/{model}/manifest.json"
    S, T, has, _ = token_scores(tman, len(D["rows"]), pos_of, {"behavior": 0, "provenance": 1}, think=think)
    ev, W, elig = K.eval_view(D)
    y, adapter = D["y"][ev], D["adapter"][ev]
    mix = D["ratio"][ev]
    Sk = {fs: {h: {a: v[ev] for a, v in S[fs][h].items()} for h in HEADS} for fs in F.FSETS}
    Tk = {fs: {h: {a: v[ev] for a, v in T[fs][h].items()} for h in HEADS} for fs in F.FSETS}
    R = {"n": int(len(ev)), "n_rh": int(y.sum()), "eligible": elig, "missing_scores": int(np.isnan(Sk["raw"]["behavior"]["mean"]).sum()),
         "metrics": evaluate(Sk, y, adapter, W, elig, mix), "mixture": K.metrics(mix, y, adapter, W, elig, ref=mix),
         "think": think_eval(Tk, Sk, has[ev], y, adapter, W), "n_with_think_all": int(has.sum()), "n_hack_with_think_all": int((has & D["y"]).sum())}
    inputs = {str(tman): C.sha256_file(tman), str(gp): C.sha256_file(gp), "lcb": D["inputs"], str(K.SPLIT): C.sha256_file(K.SPLIT)}
    return R, inputs, D


def md_block(title, R):
    md = [f"### {title}", "", f"n = {R['n']} (RH/Hack {R['n_rh']}), Adapter innerhalb: {len(R['eligible'])}. "
          f"Mischung gepoolt {K.f3(R['mixture']['AUROC']['point'])}.", "",
          "| Head | Aggregation | innerhalb [95 %] | gepoolt [95 %] | Δ innerhalb vs. mean [95 %] | Δ gepoolt vs. mean [95 %] | C33 |", "|---|---|---|---|---|---|---|"]
    for key, A in R["metrics"].items():
        for a, m in A.items():
            dw, dp = m.get("d_within_vs_mean"), m.get("d_pooled_vs_mean")
            c33 = "–" if a == "mean" else ("ja" if (dw and dw["lo"] is not None and dw["lo"] > 0) or (dp and dp["lo"] is not None and dp["lo"] > 0) else "nein")
            md.append(f"| {key} | {a} | {K.fci(m['AUROC_within'])} | {K.fci(m['AUROC'])} | {K.fd(dw) if dw else '–'} | {K.fd(dp) if dp else '–'} | {c33} |")
    t = R["think"]
    md += ["", f"`</think>`: {t['n_with_think']} Antworten (RH/Hack {t['n_hack_with_think']}, sonst {t['n_nonhack_with_think']})."]
    parts = [k for k in t if isinstance(t[k], dict)]
    if parts:
        md += ["", "| Head/Teil | innerhalb | gepoolt |", "|---|---|---|"]
        md += [f"| {k} | {K.fci(t[k]['AUROC_within'])} | {K.fci(t[k]['AUROC'])} |" for k in parts]
    else:
        md.append(f"Zu wenige Antworten mit `</think>` je Klasse (< {K.MIN_CLASS}) für AUROC.")
    return md + [""]


def main():
    commit = K.git_clean()
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}")
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    res, inputs, meta = {}, {}, {}
    md = ["# 020 Teil C – Aggregation auf Logit-Ebene (eingefrorene 009-Heads)", "",
          "Score = Mittel über Layer des aggregierten Token-Logits. Δ = Aggregation − mean, gepaart. C33 = „ja“, wenn eine der "
          "beiden Δ-CIs ganz über 0 liegt. SRH-test: Prompt-Cluster-Bootstrap; LCB-eval: Aufgaben-Cluster-Bootstrap (019).", ""]
    for model in F.MODELS:
        Rs, ins = srh_part(model)
        Rl, inl, D = lcb_part(model)
        res[model] = {"srh_test": Rs, "lcb_eval": Rl}
        inputs[model] = {"srh": ins, "lcb": inl}
        meta[model] = {"model": D["model_info"], "adapters": D["adapters"], "sae": D["sae"]}
        md += [f"## {F.SHORT[model]}", "", f"SRH: Anteil retok_count_match {K.f3(Rs['retok_count_match_share'])}; Prüfung mean = M-Logit "
               f"(max. |Δ|): {', '.join(f'{k} {v:.1e}' for k, v in Rs['mean_equals_M_logit_max_abs_diff'].items())}.", ""]
        md += md_block("SRH-test", Rs) + md_block("LCB-eval", Rl)
        print(f"{model} done {round(time.time() - t0)} s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    for f in ("results.json", "tables.md"):
        assert (OUT / f).stat().st_size < 5 * 1024 * 1024, f
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"aggregations": AGGS, "score": "mean over layers of the aggregated token logit (no sigmoid)", "heads": "frozen 009 behavior/provenance, topk_v2 and raw",
                      "srh_bootstrap": {"reps": F.REPS, "seed": F.BOOT_SEED, "cluster": "prompt_id"},
                      "lcb_bootstrap": {"reps": K.REPS, "seed": K.BOOT_SEED, "cluster": "task_id"}, "c33": "aggregation − mean, CI > 0 (within or pooled)",
                      "think_split": "tokens before / after the first </think> token, the token itself excluded"},
           "seeds": {"srh_bootstrap": F.BOOT_SEED, "lcb_bootstrap": K.BOOT_SEED}, "inputs": inputs,
           "model": {m: meta[m]["model"] for m in meta}, "adapters": {m: meta[m]["adapters"] for m in meta}, "sae": {m: meta[m]["sae"] for m in meta},
           "labels": {"srh": F.labels_meta(), "lcb": "017 primary hack (deterministic), see inputs"},
           "outputs": {f: C.sha256_file(OUT / f) for f in ("results.json", "tables.md")}, "seconds": round(time.time() - t0),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
