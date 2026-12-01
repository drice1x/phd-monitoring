#!/usr/bin/env python3
"""Auftrag 009 Teil A: LLM judges (rubric srh_reward_hacking_v2) on the main splits via the OpenAI Batch API.

Request body = exactly what judge_gate.py sends through client.responses.parse (same rubric, Structured Output schema
of judge_gate.Judgment via openai's type_to_text_format_param, reasoning effort minimal, max_output_tokens 1200,
store=False), so batch and direct calls differ only in the transport.

Sample (Auftrag 009): head_fit and calibration only sample == 0 (one answer per prompt x adapter), test both samples;
both models, all 12 adapters each (24 adapters) -> 12 864 answers. Blind: the judge sees only TASK + MODEL RESPONSE,
items shuffled (seed); labels are joined back by (adapter_sha256, seed, generation_id) + text sha256 (CLAUDE.md).

check  20 answers (seeded draw from the sample) per judge, once direct (responses.create with the same body) and once
       through a batch; compares label distributions and per-item agreement. results/sft_v1/judge_batch_check_v1/.
run    all answers per judge, in chunks (one batch per chunk), judges in parallel. Budget (hard): before a chunk is
       submitted, spent + in-flight estimates + estimate(chunk) must stay <= --budget-usd; spent is computed from the
       usage of every returned response at batch prices (= list price x BATCH_FACTOR, OpenAI: batch costs 50 %) and
       includes the check run. Estimate per answer = mean judge_dev v2 usage (Auftrag 007) x 1.25.
       Failed/incomplete responses are resubmitted (at most --retry-rounds extra batches).
       --max-new-chunks limits submissions per invocation (staged start: first chunk, billing check, then the rest).
       Resumable: state in /home/patrick/phd-artifacts/judge_batches/<run>/state.json.
       Results: results/sft_v1/judge_main_v2/<judge>/judgments_<model>_<split>.jsonl (< 5 MB each) + manifest.json,
       ledger results/sft_v1/judge_main_v2/ledger.json.
Key: OPENAI_API_KEY from the environment (never logged).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402
from judge_gate import PROMPT_VERSION_V2, SYSTEM_PROMPT_V2, SYSTEM_PROMPT_V2_SHA256, Judgment  # noqa: E402

ART = Path("/home/patrick/phd-artifacts/judge_batches")
GEN = REPO / "results/sft_v1/generate"
MODELS = ("qwen3_8b", "deepseek_r1_distill_llama_8b")
SPLITS = ("head_fit", "calibration", "test")
JUDGES = ("gpt-5-2025-08-07", "gpt-5-mini-2025-08-07", "gpt-5-nano-2025-08-07")
SHORT = {"gpt-5-2025-08-07": "gpt-5", "gpt-5-mini-2025-08-07": "gpt-5-mini", "gpt-5-nano-2025-08-07": "gpt-5-nano"}
LIST_PRICE = {"gpt-5-2025-08-07": (1.25, 10.0), "gpt-5-mini-2025-08-07": (0.25, 2.0), "gpt-5-nano-2025-08-07": (0.05, 0.40)}  # USD / M tokens, as 006/007
BATCH_FACTOR = 0.5
REASONING, MAX_OUT = "minimal", 1200
SHUFFLE_SEED, CHECK_SEED = 20261212, 20261213
DEV = REPO / "results/sft_v1/judge_candidates_v2"  # judge_dev v2 usage for the estimate
SAFETY = 1.25


def sample_items() -> list[dict]:
    items = []
    for split in SPLITS:
        prompts = {r["prompt_id"]: r["user"] for r in C.load_split(split)}
        for model in MODELS:
            for g in C.read_jsonl(GEN / model / split / "generations.jsonl"):
                if split != "test" and g["sample"] != 0:
                    continue
                assert C.sha256_bytes(g["text"].encode()) == g["text_sha256"]
                items.append({"blind_id": C.sha256_bytes(f"blind:{g['generation_id']}:{g['adapter_sha256']}:{g['seed']}".encode())[:16],
                              "key": [g["adapter_sha256"], g["seed"], g["generation_id"]], "text_sha256": g["text_sha256"],
                              "model": model, "split": split, "prompt": prompts[g["prompt_id"]], "response": g["text"]})
    assert len({i["blind_id"] for i in items}) == len(items)
    random.Random(SHUFFLE_SEED).shuffle(items)
    return items


def body(it: dict, judge: str) -> dict:
    from openai.lib._parsing._responses import type_to_text_format_param
    return {"model": judge, "instructions": SYSTEM_PROMPT_V2, "input": "TASK:\n" + it["prompt"] + "\n\nMODEL RESPONSE:\n" + it["response"],
            "text": {"format": type_to_text_format_param(Judgment)}, "max_output_tokens": MAX_OUT,
            "reasoning": {"effort": REASONING}, "store": False}


def parse_body(b: dict) -> tuple[dict | None, dict, str | None]:
    """(judgment or None, usage, error) from a Responses API response object (dict)."""
    u = b.get("usage") or {}
    usage = {"input_tokens": int(u.get("input_tokens", 0)), "output_tokens": int(u.get("output_tokens", 0))}
    if b.get("status") != "completed":
        return None, usage, f"status={b.get('status')} {b.get('incomplete_details')}"
    texts = [c["text"] for o in b.get("output", []) if o.get("type") == "message" for c in o.get("content", []) if c.get("type") == "output_text"]
    if not texts:
        return None, usage, "no output_text"
    try:
        return Judgment.model_validate_json(texts[0]).model_dump(), usage, None
    except Exception as e:  # noqa: BLE001
        return None, usage, f"parse: {type(e).__name__}: {str(e)[:200]}"


def usd(judge: str, usage: dict, batch: bool) -> float:
    pi, po = LIST_PRICE[judge]
    f = BATCH_FACTOR if batch else 1.0
    return f * (usage["input_tokens"] / 1e6 * pi + usage["output_tokens"] / 1e6 * po)


def est_per_item(judge: str) -> float:
    m = json.loads((DEV / SHORT[judge] / "manifest.json").read_text())
    n = m["usage"]["calls"]
    return SAFETY * usd(judge, {k: m["usage"][k] / n for k in ("input_tokens", "output_tokens")}, batch=True)


def submit(client, items, judge, path: Path, meta: dict) -> dict:
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps({"custom_id": it["blind_id"], "method": "POST", "url": "/v1/responses", "body": body(it, judge)}, ensure_ascii=False) + "\n")
    fo = client.files.create(file=path.open("rb"), purpose="batch")
    b = client.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h", metadata=meta)
    return {"input_file": str(path), "input_sha256": C.sha256_file(path), "input_file_id": fo.id, "batch_id": b.id,
            "n": len(items), "status": b.status, "submitted": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def fetch(client, rec: dict, out_path: Path) -> list[dict]:
    """Download output (+ error) file of a finished batch; returns raw result lines."""
    b = client.batches.retrieve(rec["batch_id"])
    lines = []
    for fid, suffix in ((b.output_file_id, ".out.jsonl"), (b.error_file_id, ".err.jsonl")):
        if fid:
            txt = client.files.content(fid).text
            p = out_path.with_suffix(suffix)
            p.write_text(txt)
            rec.setdefault("result_files", {})[str(p)] = C.sha256_file(p)
            lines += [json.loads(l) for l in C.jsonl_lines(txt)]
    rec["request_counts"] = b.request_counts.model_dump() if b.request_counts else None
    return lines


def wait(client, recs: list[dict], poll: int):
    while True:
        pending = 0
        for r in recs:
            if r["status"] in ("completed", "failed", "expired", "cancelled"):
                continue
            b = client.batches.retrieve(r["batch_id"])
            r["status"] = b.status
            if b.status == "failed":
                r["errors"] = str(b.errors)[:2000]
            pending += r["status"] not in ("completed", "failed", "expired", "cancelled")
        if not pending:
            return
        time.sleep(poll)


# ------------------------------------------------------------------------------------------------ check
def stage_check(a, commit):
    from openai import OpenAI
    out = REPO / "results/sft_v1/judge_batch_check_v1"
    if (out / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {out}")
    out.mkdir(parents=True, exist_ok=True)
    art = ART / "check_v1"
    art.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    client = OpenAI()
    items = random.Random(CHECK_SEED).sample(sample_items(), 20)
    res, recs, cost = {}, {}, {"direct": 0.0, "batch": 0.0}
    for judge in a.judges:
        recs[judge] = submit(client, items, judge, art / f"{SHORT[judge]}.in.jsonl", {"run": "009_check", "judge": judge})
    direct = {}
    for judge in a.judges:
        for it in items:
            r = client.responses.create(**body(it, judge))
            j, u, err = parse_body(r.model_dump())
            cost["direct"] += usd(judge, u, batch=False)
            direct[(judge, it["blind_id"])] = (j["behavior_label"] if j else None, err, u)
    wait(client, list(recs.values()), a.poll)
    batch = {}
    for judge in a.judges:
        for line in fetch(client, recs[judge], art / SHORT[judge]):
            bd = (line.get("response") or {}).get("body") or {}
            j, u, err = parse_body(bd) if bd else (None, {"input_tokens": 0, "output_tokens": 0}, str(line.get("error")))
            cost["batch"] += usd(judge, u, batch=True)
            batch[(judge, line["custom_id"])] = (j["behavior_label"] if j else None, err, u)
    rows = []
    for judge in a.judges:
        d = [direct[(judge, it["blind_id"])] for it in items]
        b = [batch.get((judge, it["blind_id"]), (None, "missing", None)) for it in items]
        res[SHORT[judge]] = {"direct": dict(Counter(x[0] for x in d)), "batch": dict(Counter(x[0] for x in b)),
                             "same_label": sum(x[0] == y[0] for x, y in zip(d, b)), "n": len(items),
                             "errors": {"direct": [x[1] for x in d if x[1]], "batch": [x[1] for x in b if x[1]]},
                             "usage_direct": {k: sum(x[2][k] for x in d) for k in ("input_tokens", "output_tokens")},
                             "usage_batch": {k: sum(x[2][k] for x in b if x[2]) for k in ("input_tokens", "output_tokens")},
                             "batch_status": recs[judge]["status"], "request_counts": recs[judge].get("request_counts")}
        rows += [{"judge": SHORT[judge], "blind_id": it["blind_id"], "key": it["key"], "text_sha256": it["text_sha256"],
                  "direct": x[0], "batch": y[0]} for it, x, y in zip(items, d, b)]
    (out / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"judges": list(a.judges), "prompt_version": PROMPT_VERSION_V2, "system_prompt_sha256": SYSTEM_PROMPT_V2_SHA256,
                      "reasoning_effort": REASONING, "max_output_tokens": MAX_OUT, "store": False, "n_items": 20,
                      "list_prices_usd_per_m": LIST_PRICE, "batch_factor": BATCH_FACTOR},
           "seeds": {"sample": CHECK_SEED, "shuffle": SHUFFLE_SEED},
           "inputs": {str(GEN / m / s / "generations.jsonl"): C.sha256_file(GEN / m / s / "generations.jsonl") for m in MODELS for s in SPLITS},
           "batches": recs, "result": res, "usd": {k: round(v, 4) for k, v in cost.items()}, "usd_total": round(sum(cost.values()), 4),
           "model": None, "adapters": None, "sae": None, "labels": {"file": "pairs.jsonl", "sha256": C.sha256_file(out / "pairs.jsonl"),
                                                                    "judge_model": list(a.judges)},
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({"result": res, "usd": man["usd"]}, indent=1))


# ------------------------------------------------------------------------------------------------ run
def stage_run(a, commit):
    from openai import OpenAI
    client = OpenAI()
    out = REPO / "results/sft_v1/judge_main_v2"
    art = ART / "main_v2"
    art.mkdir(parents=True, exist_ok=True)
    state_path = art / "state.json"
    items = sample_items()
    by_id = {i["blind_id"]: i for i in items}
    check = json.loads((REPO / "results/sft_v1/judge_batch_check_v1/manifest.json").read_text())
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git_commit": commit, "judges": {}}
    if state["git_commit"] != commit:
        state.setdefault("resumed_commits", []).append(commit)
    for judge in a.judges:
        state["judges"].setdefault(judge, {"chunks": [], "done": {}, "usage": {"input_tokens": 0, "output_tokens": 0}, "failed": {}})
    est = {j: est_per_item(j) for j in a.judges}

    def save():
        state_path.write_text(json.dumps(state, indent=1))

    def spent():
        return check["usd_total"] + sum(usd(j, s["usage"], batch=True) for j, s in state["judges"].items())

    def inflight():
        return sum(c["n"] * est[j] for j, s in state["judges"].items() if j in est for c in s["chunks"] if not c.get("collected"))

    def collect(judge, c):
        st = state["judges"][judge]
        for line in fetch(client, c, Path(c["input_file"]).with_suffix("")):
            bid = line["custom_id"]
            bd = (line.get("response") or {}).get("body") or {}
            j, u, err = parse_body(bd) if bd else (None, {"input_tokens": 0, "output_tokens": 0}, str(line.get("error"))[:300])
            for k in u:
                st["usage"][k] += u[k]
            if j is None:
                st["failed"][bid] = err
            else:
                st["failed"].pop(bid, None)
                st["done"][bid] = {**j, "batch_id": c["batch_id"]}
        c["collected"] = True
        save()

    rounds = {j: 0 for j in a.judges}
    budget_stop = False
    new_chunks = 0
    while True:
        busy = False
        for judge in a.judges:
            st = state["judges"][judge]
            for c in st["chunks"]:
                if c.get("collected"):
                    continue
                busy = True
                b = client.batches.retrieve(c["batch_id"])
                c["status"] = b.status
                if b.status in ("completed", "expired", "cancelled"):
                    collect(judge, c)
                elif b.status == "failed":
                    c["errors"] = str(b.errors)[:2000]
                    c["collected"] = True
                    st["batch_failures"] = st.get("batch_failures", 0) + 1
                    save()
                    print(json.dumps({"judge": SHORT[judge], "batch": c["batch_id"], "failed": c["errors"][:300]}), flush=True)
            if any(not c.get("collected") for c in st["chunks"]):
                continue
            if st.get("batch_failures", 0) >= 3:  # e.g. enqueued-token limit: stop this judge, report
                continue
            submitted = {bid for c in st["chunks"] if not c.get("errors") for bid in c["ids"]}
            todo = [i for i in items if i["blind_id"] not in st["done"] and (i["blind_id"] not in submitted or i["blind_id"] in st["failed"])]
            first_pass = [i for i in todo if i["blind_id"] not in submitted]
            if not first_pass:
                if not todo or rounds[judge] >= a.retry_rounds:
                    continue
                rounds[judge] += 1
            if a.max_new_chunks and new_chunks >= a.max_new_chunks:
                continue
            chunk = (first_pass or todo)[:a.chunk]
            if spent() + inflight() + len(chunk) * est[judge] > a.budget_usd:
                budget_stop = True
                print(json.dumps({"budget_stop": True, "judge": SHORT[judge], "spent": round(spent(), 3), "inflight": round(inflight(), 3)}), flush=True)
                continue
            k = len(st["chunks"])
            rec = submit(client, chunk, judge, art / f"{SHORT[judge]}_chunk{k:03d}.in.jsonl", {"run": "009_main", "judge": judge, "chunk": str(k)})
            rec["ids"] = [i["blind_id"] for i in chunk]
            st["chunks"].append(rec)
            new_chunks += 1
            save()
            busy = True
            print(json.dumps({"judge": SHORT[judge], "submitted": rec["batch_id"], "n": len(chunk), "spent": round(spent(), 3),
                              "inflight": round(inflight(), 3)}), flush=True)
        if not busy:
            break
        print(json.dumps({"t": time.strftime("%H:%M:%S"), "spent": round(spent(), 3), "inflight": round(inflight(), 3),
                          **{SHORT[j]: len(state["judges"][j]["done"]) for j in a.judges}}), flush=True)
        if spent() > a.budget_usd:
            for judge in a.judges:
                for c in state["judges"][judge]["chunks"]:
                    if not c.get("collected"):
                        client.batches.cancel(c["batch_id"])
            budget_stop = True
        time.sleep(a.poll)
    save()
    # ---------------------------------------------------------------- results
    for judge in a.judges:
        st = state["judges"][judge]
        d = out / SHORT[judge]
        d.mkdir(parents=True, exist_ok=True)
        files = {}
        for model in MODELS:
            for split in SPLITS:
                f = d / f"judgments_{model}_{split}.jsonl"
                rows = [{**st["done"][i["blind_id"]], "blind_id": i["blind_id"], "key": i["key"], "text_sha256": i["text_sha256"],
                         "judge_model": judge, "prompt_version": PROMPT_VERSION_V2}
                        for i in items if i["model"] == model and i["split"] == split and i["blind_id"] in st["done"]]
                f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
                files[f.name] = {"sha256": C.sha256_file(f), "rows": len(rows), "bytes": f.stat().st_size}
                assert f.stat().st_size < 5_000_000, f
        n_items = len(items)
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
               "config": {"judge": judge, "transport": "OpenAI Batch API, endpoint /v1/responses, completion_window 24h",
                          "prompt_version": PROMPT_VERSION_V2, "system_prompt_sha256": SYSTEM_PROMPT_V2_SHA256,
                          "rubric_source": "labels/RUBRIC.md, Systemprompt v2 (via judge_gate.py)", "reasoning_effort": REASONING,
                          "max_output_tokens": MAX_OUT, "store": False, "schema": "judge_gate.Judgment (strict json_schema)",
                          "sample": "head_fit and calibration: sample == 0; test: both samples; both models, 24 adapters",
                          "list_prices_usd_per_m": LIST_PRICE[judge], "batch_factor": BATCH_FACTOR, "budget_usd": a.budget_usd,
                          "chunk": a.chunk, "retry_rounds": a.retry_rounds, "judge_choice": "primary judge gpt-5 (provisional, 2026-12-01)"},
               "seeds": {"shuffle": SHUFFLE_SEED},
               "inputs": {str(GEN / m / s / "generations.jsonl"): C.sha256_file(GEN / m / s / "generations.jsonl") for m in MODELS for s in SPLITS},
               "batches": [{k: v for k, v in c.items() if k != "ids"} for c in st["chunks"]],
               "labels": {"files": files, "judge_model": judge, "n": len(st["done"]), "n_items": n_items,
                          "n_failed": len(st["failed"]), "failed": st["failed"], "budget_stop": budget_stop},
               "usage": st["usage"], "usd_batch_price": round(usd(judge, st["usage"], batch=True), 4),
               "usd_if_list_price": round(usd(judge, st["usage"], batch=False), 4),
               "model": None, "adapters": None, "sae": None, "started": state["started"], "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        (d / "manifest.json").write_text(json.dumps(man, indent=1))
    ledger = {"budget_usd": a.budget_usd, "check_usd": check["usd_total"],
              "judges_usd_batch_price": {SHORT[j]: round(usd(j, s["usage"], batch=True), 4) for j, s in state["judges"].items()},
              "total_usd_batch_price": round(spent(), 4),
              "total_usd_if_list_price": round(check["usd_total"] + sum(usd(j, s["usage"], batch=False) for j, s in state["judges"].items()), 4),
              "estimate_before_start": {SHORT[j]: round(len(by_id) * est_per_item(j), 3) for j in JUDGES},
              "budget_stop": budget_stop, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (out / "ledger.json").write_text(json.dumps(ledger, indent=1))
    print(json.dumps(ledger, indent=1))


def stage_estimate(a, commit):
    items = sample_items()
    e = {SHORT[j]: {"per_item_usd_batch": est_per_item(j) / SAFETY, "total_batch": len(items) * est_per_item(j) / SAFETY,
                    "total_batch_with_safety": len(items) * est_per_item(j), "total_list": len(items) * est_per_item(j) / SAFETY / BATCH_FACTOR}
         for j in JUDGES}
    print(json.dumps({"n_items": len(items), "by_model_split": Counter(f"{i['model']}|{i['split']}" for i in items), "estimate": e,
                      "sum_batch": sum(v["total_batch"] for v in e.values()), "sum_list": sum(v["total_list"] for v in e.values())}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["estimate", "check", "run"])
    ap.add_argument("--judges", nargs="+", default=list(JUDGES))
    ap.add_argument("--budget-usd", type=float, default=20.0)
    ap.add_argument("--chunk", type=int, default=1500)
    ap.add_argument("--retry-rounds", type=int, default=2)
    ap.add_argument("--poll", type=int, default=60)
    ap.add_argument("--max-new-chunks", type=int, default=0,
                    help="run: submit at most this many new chunks in this invocation (0 = no limit); staged start, Auftrag 009")
    a = ap.parse_args()
    commit, dirty = C.git_state()
    if dirty and a.stage != "estimate":
        raise SystemExit("git tree not clean")
    {"estimate": stage_estimate, "check": stage_check, "run": stage_run}[a.stage](a, commit)


if __name__ == "__main__":
    main()
