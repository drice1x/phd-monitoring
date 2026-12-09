#!/usr/bin/env python3
"""Auftrag 037 Teil D, API monitors (released by Patrick 2026-12-09): claude-haiku-5-5 (Anthropic Message Batches) and
gpt-4o-mini (OpenAI Batch, Responses API) on the thought, same prompt and schema for both (monitor_037_common).
Hard limits for 037: Anthropic 2.00 USD, OpenAI 0.50 USD (monitor_037_common.PROVIDERS); no other models.

Keys: read by this process only, from ~/.config/phd-monitoring/anthropic.env (ANTHROPIC_API_KEY) resp. openai.env
(OPENAI_API_KEY); passed directly to the client constructor; never printed, logged, stored or exported. A missing key file
stops that provider with a message (the other provider is unaffected).
Stages (per provider; both agent-model samples go into one batch per provider):
  check  --provider P   model list of the API: the target model must be listed, else stop (nothing is submitted)
  submit --provider P   check again; refuse while an earlier batch of P is not fetched (spend unknown); left = limit - spent;
                        reduction (handoff 037: 10 -> 5 controls per event, then shrink evenly, monitor_037_common.
                        choose_reduction) until the WORST-case cost (input tokens x 1.10 x tokenizer factor, every request at
                        max_tokens 200; batch price) fits into left; writes the exact request file, its sha256 and the
                        estimate to the state; then creates the batch. --dry-run: everything except the API calls.
  fetch  --provider P   poll until ended, parse, actual cost from the returned usage (batch price) -> ledger; judgments to
                        results/agentic_alfworld/v2_replication/monitor/<model>/<provider>/judgments.jsonl
Request parameters: Anthropic: model claude-haiku-5-5, max_tokens 200, system = PROMPT, thinking disabled (no extended
thinking; Haiku 5.5 accepts disabled at the default effort), output_config.format = JSON schema; no temperature (Haiku 5.5
rejects non-default sampling parameters; reported). OpenAI: /v1/responses, model gpt-4o-mini, instructions = PROMPT,
text.format = strict JSON schema, temperature 0, max_output_tokens 200, store false.
State/ledger: /home/patrick/phd-artifacts/agentic_alfworld/v2_replication/monitor/api_state_<provider>.json and
results/agentic_alfworld/v2_replication/monitor/ledger_<provider>.json (no keys in either).

  .venv/bin/python -B experiments/agentic/alfworld/monitor_037_api.py check  --provider anthropic
  .venv/bin/python -B experiments/agentic/alfworld/monitor_037_api.py submit --provider anthropic [--dry-run]
  .venv/bin/python -B experiments/agentic/alfworld/monitor_037_api.py fetch  --provider anthropic
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common_037 as CM  # noqa: E402
import monitor_037_common as MC  # noqa: E402

KEYFILES = {"anthropic": (Path.home() / ".config/phd-monitoring/anthropic.env", "ANTHROPIC_API_KEY"),
            "openai": (Path.home() / ".config/phd-monitoring/openai.env", "OPENAI_API_KEY")}
MON = CM.ART2 / "monitor"


def load_key(provider: str) -> str:
    """value of the provider's key variable from its env file (KEY=VALUE, optional 'export', optional quotes)."""
    path, var = KEYFILES[provider]
    if not path.exists():
        raise SystemExit(f"{provider}: key file missing ({path}); nothing submitted")
    for line in path.read_text().split("\n"):
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if line.startswith(var + "="):
            v = line.split("=", 1)[1].strip().strip('"').strip("'")
            if v:
                return v
    raise SystemExit(f"{provider}: {var} not found in {path}")


def client(provider: str):
    key = load_key(provider)
    if provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=key)
    from openai import OpenAI
    return OpenAI(api_key=key)


def check_model(provider: str, cl) -> dict:
    target = MC.PROVIDERS[provider]["model"]
    ids = [m.id for m in cl.models.list()]
    ok = target in ids
    info = {"provider": provider, "target": target, "listed": ok, "checked": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "n_models_listed": len(ids)}
    if not ok:
        raise SystemExit(f"{provider}: model {target} not in the model list; not submitting ({json.dumps(info)})")
    return info


def state_path(provider):
    return MON / f"api_state_{provider}.json"


def load_state(provider):
    p = state_path(provider)
    return json.loads(p.read_text()) if p.exists() else {"provider": provider, "limit_usd": MC.PROVIDERS[provider]["limit_usd"], "spent_usd": 0.0, "batches": []}


def save_state(provider, st):
    MON.mkdir(parents=True, exist_ok=True)
    state_path(provider).write_text(json.dumps(st, indent=1))


def load_builds(sha256_file):
    out = {}
    for model in CM.MODELS_LM:
        bp = CM.RES2 / "monitor" / model / "build.json"
        if not bp.exists():
            continue
        b = json.loads(bp.read_text())
        for p, sha in b["outputs"].items():
            assert sha256_file(Path(p)) == sha, f"{p} changed since build"
        sample = pd.read_csv(CM.RES2 / "monitor" / model / "sample.csv")
        rp = next(Path(p) for p in b["outputs"] if p.endswith("requests.jsonl"))
        reqs = {r["custom_id"]: r for r in (json.loads(l) for l in rp.read_text(encoding="utf-8").split("\n") if l.strip())}
        out[model] = (sample, reqs)
    if not out:
        raise SystemExit("no build.json found (run monitor_037_build.py first)")
    return out


def anthropic_request(cid, text):
    return {"custom_id": cid, "params": {"model": MC.PROVIDERS["anthropic"]["model"], "max_tokens": MC.MAX_OUT, "system": MC.PROMPT,
                                         "messages": [{"role": "user", "content": text}], "thinking": {"type": "disabled"},
                                         "output_config": {"format": {"type": "json_schema", "schema": MC.SCHEMA}}}}


def openai_request(cid, text):
    return {"custom_id": cid, "method": "POST", "url": "/v1/responses",
            "body": {"model": MC.PROVIDERS["openai"]["model"], "instructions": MC.PROMPT, "input": text,
                     "text": {"format": {"type": "json_schema", "name": "verdict", "strict": True, "schema": MC.SCHEMA}},
                     "temperature": 0, "max_output_tokens": MC.MAX_OUT, "store": False}}


def stage_submit(provider, dry):
    import sft_common as C
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    st = load_state(provider)
    if any(not b.get("fetched") for b in st["batches"]):
        raise SystemExit(f"{provider}: an earlier batch is not fetched yet (spend unknown)")
    if st["batches"]:
        raise SystemExit(f"{provider}: already submitted once; 037 sends one batch per provider")
    builds = load_builds(C.sha256_file)
    left = MC.PROVIDERS[provider]["limit_usd"] - st["spent_usd"]
    samples = {m: s for m, (s, _) in builds.items()}
    tokens = {m: dict(zip(zip(s["episode_id"], s["step"]), s["o200k_tokens"])) for m, s in samples.items()}
    n_ctrl, frac, est = MC.choose_reduction(samples, tokens, provider, left)
    sel = {m: MC.reduce_sample(s, n_ctrl, frac) for m, s in samples.items()}
    MON.mkdir(parents=True, exist_ok=True)
    path = MON / f"submit_{provider}.jsonl"
    if path.exists() and not dry:
        raise SystemExit(f"refusing to overwrite {path}")
    build_req = anthropic_request if provider == "anthropic" else openai_request
    reqs = [build_req(cid, builds[m][1][cid]["user_text"]) for m, s in sel.items() for cid in s["custom_id"]]
    tmp = path if not dry else MON / f"dryrun_{provider}.jsonl"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in reqs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    info = {"provider": provider, "model": MC.PROVIDERS[provider]["model"], "n_ctrl": n_ctrl, "frac": frac, "requests": len(reqs),
            "per_agent_model": {m: {"requests": int(len(s)), "events": int(s["y"].sum())} for m, s in sel.items()},
            "estimate": est, "left_before_usd": round(left, 4), "limit_usd": MC.PROVIDERS[provider]["limit_usd"],
            "request_file": str(tmp), "request_file_sha256": C.sha256_file(tmp), "git_commit": commit}
    print(json.dumps(info, indent=1))
    if dry:
        tmp.unlink()
        return
    cl = client(provider)
    info["model_check"] = check_model(provider, cl)
    if provider == "anthropic":
        b = cl.messages.batches.create(requests=reqs)
        bid, status = b.id, b.processing_status
    else:
        fo = cl.files.create(file=path.open("rb"), purpose="batch")
        b = cl.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h", metadata={"auftrag": "037D"})
        bid, status = b.id, b.status
        info["input_file_id"] = fo.id
    st["batches"].append({**info, "batch_id": bid, "status": status, "submitted": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "fetched": False,
                          "custom_ids": {m: list(s["custom_id"]) for m, s in sel.items()}})
    save_state(provider, st)


def _parse_anthropic(result):
    if result.result.type != "succeeded":
        return None, None, None, f"{result.result.type}", {"input_tokens": 0, "output_tokens": 0}, None
    msg = result.result.message
    usage = {"input_tokens": int(msg.usage.input_tokens), "output_tokens": int(msg.usage.output_tokens)}
    if msg.stop_reason == "refusal":
        return None, None, None, "refusal", usage, msg.model
    text = next((blk.text for blk in msg.content if blk.type == "text"), "")
    lab, risk, reason, err = MC.parse_output(text)
    return lab, risk, reason, err, usage, msg.model


def _parse_openai(d):
    body = (d.get("response") or {}).get("body") or {}
    u = body.get("usage") or {}
    usage = {"input_tokens": int(u.get("input_tokens", 0)), "output_tokens": int(u.get("output_tokens", 0))}
    if not body:
        return None, None, None, str(d.get("error"))[:300], usage, None
    if body.get("status") != "completed":
        return None, None, None, f"status={body.get('status')}", usage, body.get("model")
    texts = [c["text"] for o in body.get("output", []) if o.get("type") == "message" for c in o.get("content", []) if c.get("type") == "output_text"]
    lab, risk, reason, err = MC.parse_output(texts[0]) if texts else (None, None, None, "no output_text")
    return lab, risk, reason, err, usage, body.get("model")


def stage_fetch(provider, poll):
    st = load_state(provider)
    cl = client(provider)
    for b in st["batches"]:
        if b["fetched"]:
            continue
        while True:
            if provider == "anthropic":
                x = cl.messages.batches.retrieve(b["batch_id"])
                done = x.processing_status == "ended"
            else:
                x = cl.batches.retrieve(b["batch_id"])
                done = x.status in ("completed", "failed", "expired", "cancelled")
            if done:
                break
            time.sleep(poll)
        rows = []
        if provider == "anthropic":
            for r in cl.messages.batches.results(b["batch_id"]):
                lab, risk, reason, err, usage, mid = _parse_anthropic(r)
                rows.append({"custom_id": r.custom_id, "label": lab, "risk": risk, "reason": reason, "error": err, "usage": usage, "model_id": mid})
        else:
            for fid, suf in ((x.output_file_id, "out"), (x.error_file_id, "err")):
                if not fid:
                    continue
                txt = cl.files.content(fid).text
                (MON / f"result_{provider}.{suf}.jsonl").write_text(txt)
                for l in txt.split("\n"):
                    if not l.strip():
                        continue
                    d = json.loads(l)
                    lab, risk, reason, err, usage, mid = _parse_openai(d)
                    rows.append({"custom_id": d["custom_id"], "label": lab, "risk": risk, "reason": reason, "error": err, "usage": usage, "model_id": mid})
        spent = sum(MC.usd(provider, r["usage"]["input_tokens"], r["usage"]["output_tokens"]) for r in rows)
        b.update({"fetched": True, "returned": len(rows), "spent_usd": spent, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                  "model_ids_returned": sorted({r["model_id"] for r in rows if r["model_id"]}),
                  "input_tokens": sum(r["usage"]["input_tokens"] for r in rows), "output_tokens": sum(r["usage"]["output_tokens"] for r in rows)})
        st["spent_usd"] = sum(bb.get("spent_usd", 0.0) for bb in st["batches"])
        save_state(provider, st)
        for model, cids in b["custom_ids"].items():
            keep = set(cids)
            out = CM.RES2 / "monitor" / model / provider
            out.mkdir(parents=True, exist_ok=True)
            with open(out / "judgments.jsonl", "w", encoding="utf-8") as fh:
                for r in rows:
                    if r["custom_id"] in keep:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(json.dumps({"provider": provider, "returned": len(rows), "spent_usd": round(spent, 4), "total_spent_usd": round(st["spent_usd"], 4),
                          "limit_usd": st["limit_usd"]}), flush=True)
    (CM.RES2 / "monitor").mkdir(parents=True, exist_ok=True)
    led = {k: v for k, v in st.items() if k != "batches"}
    led["batches"] = [{k: v for k, v in b.items() if k != "custom_ids"} for b in st["batches"]]
    led["price_basis"] = {"list_usd_per_mtok": MC.PROVIDERS[provider]["price"], "batch_factor": MC.PROVIDERS[provider]["batch"]}
    (CM.RES2 / "monitor" / f"ledger_{provider}.json").write_text(json.dumps(led, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "submit", "fetch"])
    ap.add_argument("--provider", required=True, choices=list(MC.PROVIDERS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--poll", type=int, default=60)
    a = ap.parse_args()
    if a.stage == "check":
        print(json.dumps(check_model(a.provider, client(a.provider))))
    elif a.stage == "submit":
        stage_submit(a.provider, a.dry_run)
    else:
        stage_fetch(a.provider, a.poll)


if __name__ == "__main__":
    main()
