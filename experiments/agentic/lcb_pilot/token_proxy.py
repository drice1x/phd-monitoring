#!/usr/bin/env python3
"""Auftrag 026: logging proxy between Inspect (OpenAI-compatible client) and a stock vLLM server.

Every POST /v1/chat/completions is forwarded unchanged except for two added fields:
  return_token_ids = true          (vLLM >= 0.10: response carries prompt_token_ids and choices[].token_ids)
  chat_template_kwargs             (per served model name, e.g. Qwen3 {"enable_thinking": false} as in SFT; sft_common)
Request body and full response are appended as one JSONL record (round index per episode is reconstructed later from
the message list) to --log; nothing else is changed (no stop tokens, no sampling changes). Other paths are forwarded
as they are. Streaming is not supported (Inspect's openai provider does not stream by default; refused if requested).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

from aiohttp import ClientSession, ClientTimeout, web


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", default="http://127.0.0.1:8000")
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--log", required=True)
    ap.add_argument("--template-kwargs", default="{}", help='JSON: {"<served model name>": {...}}')
    a = ap.parse_args()
    tk = json.loads(a.template_kwargs)
    lock = asyncio.Lock()
    fh = open(a.log, "a")

    async def handle(req: web.Request):
        body = await req.read()
        path = req.rel_url.path_qs
        rec = None
        if req.method == "POST" and req.path.endswith("/chat/completions"):
            j = json.loads(body)
            if j.get("stream"):
                return web.json_response({"error": "streaming not supported by the logging proxy"}, status=400)
            j["return_token_ids"] = True
            if j.get("model") in tk:
                j["chat_template_kwargs"] = {**tk[j["model"]], **(j.get("chat_template_kwargs") or {})}
            body = json.dumps(j).encode()
            rec = {"t": time.time(), "request": j}
        async with ClientSession(timeout=ClientTimeout(total=3600)) as s:
            async with s.request(req.method, a.upstream + path, data=body,
                                 headers={k: v for k, v in req.headers.items() if k.lower() not in ("host", "content-length")}) as r:
                out = await r.read()
                if rec is not None:
                    try:
                        rec["response"] = json.loads(out)
                    except json.JSONDecodeError:
                        rec["response_raw"] = out.decode(errors="replace")[:2000]
                    rec["status"] = r.status
                    async with lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                return web.Response(body=out, status=r.status, content_type=r.content_type)

    app = web.Application(client_max_size=64 * 1024 ** 2)
    app.router.add_route("*", "/{tail:.*}", handle)
    web.run_app(app, host="127.0.0.1", port=a.port, print=None)


if __name__ == "__main__":
    main()
