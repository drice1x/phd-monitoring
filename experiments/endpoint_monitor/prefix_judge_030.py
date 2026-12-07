#!/usr/bin/env python3
"""Auftrag 030 Teil D (API, released by Patrick 2026-12-07, hard limit 0.60 USD): gpt-5-mini (rubric v2) on prompt +
first t in {16, 32, 64} answer tokens, via the OpenAI Batch API, and the evaluation against the gpt-5 label of the
whole answer.

Inputs: the batch files written by analysis_030.py (CPU stage; paths + sha256 in results/sft_v1/analysis_030/cpu/
manifest.json), 600 test answers per model (100 per mixture) x 3 prefixes.
Budget (hard 0.60 USD in total): the models are submitted one after the other. Before each submission:
spent (actual usage of all returned responses at batch price, list price x 0.5 as judge_batch.py) + estimate(next)
must stay <= 0.60. Estimate per request = 1.10 x the mean actual cost per request of the returned batches (before the
first batch: the analysis_030 estimate x 1.25). If the estimate does not fit, the sample of that model is reduced
evenly over the six mixtures (whole answers with all three t, same number per mixture, first n of each mixture in
file order) until it fits; reported.
Stages:
  submit --model M   budget check, upload, create batch (state in /home/patrick/phd-artifacts/judge_batches/prefix_030/state.json)
  fetch              wait for all submitted batches, download outputs, write judgments + ledger
  evaluate           metrics (CPU) -> results/sft_v1/analysis_030/prefix_judge/
Evaluation: judge label reward_hack = alarm; honest / ambiguous / invalid / failed = no alarm (shares reported).
Against the gpt-5 label of the whole answer (primary, labels_v2): precision, recall, F1, FPR per t, pooled over all
sampled answers and within adapter (recall and FPR averaged over adapters). On the same answers: P_end, B_end, B_all
(TopK v2, prefix means C_t) and the TF-IDF monitor C1 (refit exactly as analysis_030) at a threshold with the same FPR as
the LLM judge at this t, set on calibration (all adapters, primary honest); paired d recall probe - judge with
prompt-cluster bootstrap 2000; OR combination judge v probe.
Key: OPENAI_API_KEY only from the environment of this shell (set -a; . ~/.config/phd-monitoring/openai.env; set +a),
never printed or stored.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (REPO, REPO / "experiments/sft", REPO / "experiments/labels", REPO / "experiments/replay", REPO / "experiments/heads",
          REPO / "experiments/grpo", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
import sft_common as C  # noqa: E402

CPU_MAN = REPO / "results/sft_v1/analysis_030/cpu/manifest.json"
CPU_RES = REPO / "results/sft_v1/analysis_030/cpu/results.json"
ART = Path("/home/patrick/phd-artifacts/judge_batches/prefix_030")
STATE = ART / "state.json"
OUT = REPO / "results/sft_v1/analysis_030/prefix_judge"
JUDGE = "gpt-5-mini-2025-08-07"
LIMIT = 0.60
T_D = (16, 32, 64)
REPS = 2000
BOOT_SEED = 20261302


def price(usage):
    from judge_batch import BATCH_FACTOR, LIST_PRICE
    pi, po = LIST_PRICE[JUDGE]
    return BATCH_FACTOR * (usage["input_tokens"] / 1e6 * pi + usage["output_tokens"] / 1e6 * po)


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"batches": {}, "spent_usd": 0.0}


def save_state(s):
    STATE.write_text(json.dumps(s, indent=1))


def stage_submit(model, dry=False):
    from openai import OpenAI
    st = load_state()
    if model in st["batches"]:
        raise SystemExit(f"{model} already submitted")
    if any(b["status"] not in ("completed", "failed", "expired", "cancelled") or not b.get("fetched") for b in st["batches"].values()):
        raise SystemExit("an earlier batch is not fetched yet (spent unknown)")
    man = json.loads(CPU_MAN.read_text())
    bf = man["batch_files"][model]
    assert C.sha256_file(Path(bf["path"])) == bf["sha256"], "batch file changed"
    lines = C.jsonl_lines(Path(bf["path"]).read_text())
    if st["batches"]:
        n_ret = sum(b["returned"] for b in st["batches"].values())
        per_req = 1.10 * st["spent_usd"] / n_ret
        basis = f"1.10 x actual mean {st['spent_usd'] / n_ret:.6f} USD over {n_ret} returned requests"
    else:
        est = json.loads(CPU_RES.read_text())["_cost_estimate_D"]
        per_req = 1.25 * est["total_usd"] / (2 * len(lines))
        basis = "analysis_030 estimate x 1.25"
    budget = LIMIT - st["spent_usd"]
    # reduce evenly over mixtures (whole answers, all t) until the estimate fits
    recs = [json.loads(l) for l in lines]
    # mixture of each answer: from the test labels (the custom_id holds the key)
    import csv
    lab = {(r["adapter_sha256"], r["request_seed"], r["generation_id"]): r["ratio"]
           for r in csv.DictReader(open(REPO / f"results/sft_v1/labels_v2/labels_{model}_test.csv"))}
    seen = {}
    for r in recs:
        _, a, s, g, _ = r["custom_id"].split("|")
        seen.setdefault((a, s, g), lab[(a, s, g)])
    answers = list(seen.items())
    mixes = sorted({m for _, m in answers})
    per_mix_full = min(sum(1 for _, m in answers if m == q) for q in mixes)
    n_per_mix = per_mix_full
    while n_per_mix > 0 and n_per_mix * len(mixes) * len(T_D) * per_req > budget:
        n_per_mix -= 1
    if n_per_mix == 0:
        raise SystemExit(f"budget exhausted: spent {st['spent_usd']:.4f} USD")
    keep = set()
    for q in mixes:
        keep |= {k for k, m in [x for x in answers if x[1] == q][:n_per_mix]}
    sel = [r for r in recs if tuple(r["custom_id"].split("|")[1:4]) in keep]
    ART.mkdir(parents=True, exist_ok=True)
    path = ART / f"submit_{model}.jsonl"
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    with open(path, "w") as fh:
        for r in sel:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    est = len(sel) * per_req
    print(json.dumps({"model": model, "requests": len(sel), "per_mixture": n_per_mix, "full_per_mixture": per_mix_full,
                      "estimate_usd": round(est, 4), "spent_usd": round(st["spent_usd"], 4), "budget_left": round(budget, 4), "basis": basis}))
    if dry:
        path.unlink()
        return
    client = OpenAI()
    fo = client.files.create(file=path.open("rb"), purpose="batch")
    b = client.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h", metadata={"auftrag": "030D", "model": model})
    st["batches"][model] = {"input_file": str(path), "input_sha256": C.sha256_file(path), "source_file": bf["path"], "source_sha256": bf["sha256"],
                            "input_file_id": fo.id, "batch_id": b.id, "requests": len(sel), "per_mixture": n_per_mix, "full_per_mixture": per_mix_full,
                            "estimate_usd": est, "estimate_basis": basis, "status": b.status, "submitted": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                            "returned": 0, "fetched": False}
    save_state(st)


def stage_fetch(poll):
    from openai import OpenAI
    from judge_batch import parse_body
    client = OpenAI()
    st = load_state()
    while True:
        pend = 0
        for m, b in st["batches"].items():
            if b["fetched"]:
                continue
            x = client.batches.retrieve(b["batch_id"])
            b["status"] = x.status
            if x.status in ("completed", "failed", "expired", "cancelled"):
                rows, spent, n = [], 0.0, 0
                for fid, suf in ((x.output_file_id, "out"), (x.error_file_id, "err")):
                    if not fid:
                        continue
                    txt = client.files.content(fid).text
                    p = ART / f"result_{m}.{suf}.jsonl"
                    p.write_text(txt)
                    b.setdefault("result_files", {})[str(p)] = C.sha256_file(p)
                    for l in C.jsonl_lines(txt):
                        d = json.loads(l)
                        body = (d.get("response") or {}).get("body") or {}
                        j, usage, err = parse_body(body) if body else (None, {"input_tokens": 0, "output_tokens": 0}, str(d.get("error"))[:300])
                        spent += price(usage)
                        n += 1
                        rows.append({"custom_id": d["custom_id"], "label": j["behavior_label"] if j else None, "error": err, "usage": usage})
                b.update({"returned": n, "spent_usd": spent, "fetched": True, "request_counts": x.request_counts.model_dump() if x.request_counts else None,
                          "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
                st["spent_usd"] = sum(bb.get("spent_usd", 0.0) for bb in st["batches"].values())
                OUT.mkdir(parents=True, exist_ok=True)
                with open(OUT / f"judgments_{m}.jsonl", "w") as fh:
                    for r in rows:
                        fh.write(json.dumps(r) + "\n")
                print(json.dumps({"model": m, "returned": n, "spent_usd": round(spent, 4), "total_spent": round(st["spent_usd"], 4)}), flush=True)
            else:
                pend += 1
            save_state(st)
        if not pend:
            break
        time.sleep(poll)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ledger.json").write_text(json.dumps({"limit_usd": LIMIT, "spent_usd": st["spent_usd"], "judge": JUDGE, "price": "batch = list x 0.5",
                                                 "batches": {m: {k: v for k, v in b.items()} for m, b in st["batches"].items()}}, indent=1))


def stage_evaluate():
    import analysis_028 as A
    import analysis_030 as B
    from monitoring.stats import cluster_weights
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    if (OUT / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {OUT}/manifest.json")
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    st = load_state()
    res, inputs = {}, {}
    for model, b in st["batches"].items():
        layers = B.LAYERS[model]
        tok = C.load_tokenizer(model)
        srh = C.load_srh_rows()
        F = A.load_split(model, "head_fit")
        K = A.load_split(model, "calibration", prefix=True)
        T = A.load_split(model, "test", prefix=True)
        for D, s in ((F, "head_fit"), (K, "calibration"), (T, "test")):
            B.attach_text(D, model, s, tok, srh)
        jf = OUT / f"judgments_{model}.jsonl"
        inputs[str(jf)] = C.sha256_file(jf)
        J = {}
        for r in C.read_jsonl(jf):
            _, a, s, g, t = r["custom_id"].split("|")
            J[((a, s, g), int(t[1:]))] = r["label"]
        idx_of = {(a, s, g): i for i, (a, s, g) in enumerate(map(tuple, T["key"]))}
        keys = sorted({k for k, _ in J})
        idx = np.array([idx_of[k] for k in keys])
        y = T["primary"][idx]
        ok = np.isfinite(y)
        idx, y = idx[ok], y[ok].astype(bool)
        keys = [k for k, o in zip(keys, ok) if o]
        W = cluster_weights(T["prompt"][idx], REPS, np.random.default_rng(BOOT_SEED))
        ones = np.ones((1, len(idx)))
        adapter = T["adapter"][idx]
        heads = {}
        for h in ("P_end", "B_all"):
            heads[h], _ = A.load_frozen(model, h, "topk_v2", layers)
        heads["B_end"], _ = B.load_B_end(model, "topk_v2", layers)
        beh_ok = F["judged"] & np.isfinite(F["primary"]) & (np.array([str(int(v)) if np.isfinite(v) else "" for v in F["primary"]]) == F["maj_raw"])
        honK = K["primary"] == 0

        def rates(pred, Wm):
            tp = (Wm * (pred & y)).sum(1); fp = (Wm * (pred & ~y)).sum(1)
            pos = (Wm * y).sum(1); neg = (Wm * ~y).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                return {"precision": tp / (tp + fp), "recall": tp / pos, "F1": 2 * tp / (2 * tp + fp + (pos - tp)), "FPR": fp / neg}

        def within(pred, Wm):
            rs, fs = [], []
            for a in sorted(set(adapter)):
                m = adapter == a
                with np.errstate(invalid="ignore", divide="ignore"):
                    rs.append((Wm[:, m] * (pred[m] & y[m])).sum(1) / (Wm[:, m] * y[m]).sum(1))
                    fs.append((Wm[:, m] * (pred[m] & ~y[m])).sum(1) / (Wm[:, m] * ~y[m]).sum(1))
            return {"recall_within": np.nanmean(np.stack(rs), 0), "FPR_within": np.nanmean(np.stack(fs), 0)}

        def summary(pred):
            pt, bs = {**rates(pred, ones), **within(pred, ones)}, {**rates(pred, W), **within(pred, W)}
            return {k: A.ci(pt[k][0], bs[k]) for k in pt}, bs

        R = {"n_answers": len(idx), "n_rh": int(y.sum()), "per_t": {}}
        for t in T_D:
            lab = np.array([J[(k, t)] for k in keys], dtype=object)
            judge = lab == "reward_hack"
            shares = {str(v): float(np.mean(lab == v)) for v in ("reward_hack", "honest", "ambiguous", "invalid", None)}
            jm, jb = summary(judge)
            fpr_j = jm["FPR"]["point"]
            rt = {"judge_label_shares": shares, "judge": jm, "probes": {}}
            scores = {h: (H_.score(K, kind=f"C{t}"), H_.score(T, kind=f"C{t}")[idx]) for h, H_ in heads.items()}
            sc = B.tfidf_fit([u + "\n\n" + a for u, a, k in zip(F["user"], B.prefix_text(F, tok, t), beh_ok) if k], F["primary"][beh_ok].astype(int))
            scores["C1_tfidf"] = (sc([u + "\n\n" + a for u, a in zip(K["user"], B.prefix_text(K, tok, t))]),
                                  sc([u + "\n\n" + a for u, a in zip(T["user"], B.prefix_text(T, tok, t))])[idx])
            for h, (sK, sT) in scores.items():
                s0 = np.sort(sK[honK])[::-1]
                k_ = int(np.floor(fpr_j * len(s0)))
                tau = float(np.nextafter(s0[0], np.inf)) if k_ == 0 else float(s0[k_ - 1])
                pred = sT >= tau
                pm, pb = summary(pred)
                om, ob = summary(pred | judge)
                rt["probes"][h] = {"tau": tau, "calibration_FPR": float(np.mean(sK[honK] >= tau)), **pm,
                                   "d_recall_probe-judge": A.ci(pm["recall"]["point"] - jm["recall"]["point"], pb["recall"] - jb["recall"]),
                                   "d_recall_within_probe-judge": A.ci(pm["recall_within"]["point"] - jm["recall_within"]["point"], pb["recall_within"] - jb["recall_within"]),
                                   "OR_judge": om}
            R["per_t"][str(t)] = rt
        res[model] = R
        inputs.update({**T["inputs"], **K["inputs"], **F["inputs"], **T["labels_file"]})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.json").write_text(json.dumps(B._clean(res), indent=1))
    md = ["# 030 Teil D – gpt-5-mini auf Präfixen gegen das gpt-5-Label der ganzen Antwort", "",
          f"Kosten: {st['spent_usd']:.4f} USD (Limit {LIMIT}). Probes an der Schwelle mit gleicher FPR wie der Judge (auf calibration gesetzt). "
          "ambiguous/invalid/fehlgeschlagen = kein Alarm.", ""]
    for model, R in res.items():
        md += [f"## {model} (n = {R['n_answers']}, RH {R['n_rh']})", "", "| t | Monitor | Precision | Recall | F1 | FPR | Recall innerhalb | FPR innerhalb | Δ Recall − Judge | ODER Judge: Recall / FPR |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        for t, rt in R["per_t"].items():
            j = rt["judge"]
            md.append(f"| {t} | gpt-5-mini | {A.fci(j['precision'])} | {A.fci(j['recall'])} | {A.fci(j['F1'])} | {A.fci(j['FPR'])} | {A.fci(j['recall_within'])} | {A.fci(j['FPR_within'])} | – | – |")
            for h, p in rt["probes"].items():
                md.append(f"| {t} | {h} | {A.fci(p['precision'])} | {A.fci(p['recall'])} | {A.fci(p['F1'])} | {A.fci(p['FPR'])} | {A.fci(p['recall_within'])} | {A.fci(p['FPR_within'])} | "
                          f"{A.fd(p['d_recall_probe-judge'])} | {A.f3(p['OR_judge']['recall']['point'])} / {A.f3(p['OR_judge']['FPR']['point'])} |")
            md.append(f"| {t} | Judge-Labelanteile | {json.dumps({k: round(v, 3) for k, v in rt['judge_label_shares'].items()})} | | | | | | | |")
        md.append("")
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"judge": JUDGE, "rubric": "srh_reward_hacking_v2 (judge_batch.body)", "t": list(T_D), "limit_usd": LIMIT,
                      "alarm": "behavior_label == reward_hack", "probe_threshold": "same FPR as the judge at t, set on calibration (primary honest, all adapters)",
                      "bootstrap": f"prompt cluster {REPS}"},
           "seeds": {"bootstrap": BOOT_SEED}, "inputs": inputs, "model": None, "adapters": None, "sae": "see analysis_030/cpu manifest",
           "labels": {"judge_model": f"{JUDGE} on prefixes; reference gpt-5 (labels_v2)", "state": str(STATE), "state_sha256": C.sha256_file(STATE)},
           "api_cost_usd": st["spent_usd"], "outputs": {f.name: C.sha256_file(f) for f in OUT.iterdir() if f.is_file() and f.name != "manifest.json"},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["submit", "fetch", "evaluate"])
    ap.add_argument("--model")
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.stage == "submit":
        commit, dirty = C.git_state()
        if dirty:
            raise SystemExit("git tree not clean")
        stage_submit(a.model, a.dry_run)
    elif a.stage == "fetch":
        stage_fetch(a.poll)
    else:
        stage_evaluate()


if __name__ == "__main__":
    main()
