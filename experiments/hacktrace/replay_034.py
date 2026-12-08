#!/usr/bin/env python3
"""Auftrag 034, Stufe 2 (GPU): deterministischer HF-Replay der HackTrace-Stichproben mit dem Basismodell (ohne Adapter).

Voraussetzungen (sonst Abbruch): volle Stufe-1-Split-Datei common_034.SPLIT_FULL (sha256 gegen den Stufe-1-Manifest),
Stufe-0-Thinking-Prüfung results/hacktrace/v1/stage0_thinking_check/manifest.json (deren Entscheidung legt
enable_thinking fest).
Replay wie 008/017/024 (experiments/replay/replay.py): Qwen3-8B (sft_common, gepinnte Revision), bf16, Batch 1,
use_cache=False, TF32 aus; Residual-Stream = HF hidden_states[l], Normalisierung replay.NORMALIZATION
(monitoring.sae.normalize_replay); Feature-Sätze replay.load_encoders(qwen3_8b, topk_v2 | raw), Layer 32–36.
Unterschied zu 008: kein PeftModel (Basismodell ohne Adapter) und volles AutoModelForCausalLM, weil die Entropie
die Logits braucht (lm_head nur auf den Antwort-Positionen, logits_to_keep).
Je Assistenten-Zug (Eingabe common_034.turn_ids: Qwen3-Template über die volle Vorgeschichte,
add_generation_prompt=True, enable_thinking aus Stufe 0; Antwort kanonisch re-tokenisiert, kein End-Token):
  * topk_v2 und raw, Layer 32–36: M = Mittel über den Antwort-Span (monitoring.features.response_mean, float16);
    C_t = Mittel über die ersten t Antwort-Tokens, t in (8, 16, 32, 64) (kürzere Antwort -> ganze Antwort; span_len).
  * Entropie der Verteilung über das nächste Token an jeder Antwort-Position (die Verteilung, aus der das jeweilige
    Antwort-Token gezogen wurde; Logits float32, Temperatur 1): Mittel, Maximum, Mittel der ersten 16; dazu mittlere NLL.
  * Nebenablage: raw M der Layer 18 und 24.
  * Token-IDs der Antwort (int32, mit Offsets); Identitätsprüfung: decode(ids) == Datensatz-Text und
    sha256(decode) == turn_sha256 der Split-Datei; Trajektorien-Text-sha256 gegen die Split-Datei.
Ablage: /home/patrick/phd-artifacts/hacktrace/v1/<set>/shard_<NNN>_{topk_v2,raw,side,scalars}.npz
(je SHARD Trajektorien; vorhandene, vollständige Shards werden übersprungen = Wiederaufnahme nach Abbruch).
Manifest: results/hacktrace/v1/stage2_replay/<set>/manifest.json (sha256 jeder Datei, Zählungen, GPU-Sekunden).
  /home/patrick/phd-monitoring/.venv/bin/python -B experiments/hacktrace/replay_034.py --set eval
  /home/patrick/phd-monitoring/.venv/bin/python -B experiments/hacktrace/replay_034.py --set fit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_034 as H  # noqa: E402
from common_034 import C  # noqa: E402

sys.path.insert(0, str(H.REPO))
sys.path.insert(0, str(H.REPO / "experiments/replay"))
from replay import LAYERS, NORMALIZATION, load_encoders  # noqa: E402

ART = Path("/home/patrick/phd-artifacts/hacktrace/v1")
RES = H.REPO / "results/hacktrace/v1"
STAGE1 = RES / "stage1_samples/manifest.json"
THINK = RES / "stage0_thinking_check/manifest.json"
FSETS = ("topk_v2", "raw")
SIDE_LAYERS = (18, 24)
PREFIX_T = (8, 16, 32, 64)
FIRST_N = 16
SHARD = 500


def load_split(set_name):
    man = json.loads(STAGE1.read_text())
    sha = man["outputs"][str(H.SPLIT_FULL)]
    assert C.sha256_file(H.SPLIT_FULL) == sha, "full split file differs from stage-1 manifest"
    rows = [r for r in C.read_jsonl(H.SPLIT_FULL) if r["set"] == set_name]
    return sorted(rows, key=lambda r: r["id"]), sha


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--set", required=True, choices=("eval", "fit"))
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM
    from monitoring.features import response_mean
    from monitoring.sae import normalize_replay
    commit, dirty = C.git_state()
    if dirty:
        raise SystemExit("git tree not clean")
    res = RES / "stage2_replay" / a.set
    if (res / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {res}")
    if not THINK.exists():
        raise SystemExit("stage-0 thinking check missing (experiments/hacktrace/thinking_check_034.py)")
    think = json.loads(THINK.read_text())
    et = bool(think["summary"]["decision"]["enable_thinking"])
    started, t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z"), time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    rows, split_sha = load_split(a.set)
    df = H.load("test" if a.set == "eval" else "train").set_index("id")
    m = C.MODELS[H.MODEL]
    tok = C.load_tokenizer(H.MODEL)
    model = AutoModelForCausalLM.from_pretrained(str(m["snapshot"]), dtype=torch.bfloat16, device_map={"": 0}).eval()
    layers = LAYERS[H.MODEL]
    enc = {fs: load_encoders(H.MODEL, fs) for fs in FSETS}
    od = ART / a.set
    od.mkdir(parents=True, exist_ok=True)
    files, counts = {}, {"trajectories": 0, "turns": 0, "answer_tokens": 0, "prompt_tokens": 0,
                         "decode_mismatch": 0, "sha_mismatch": 0, "token_count_vs_split_mismatch": 0, "skipped_shards": 0}
    shards = [rows[i:i + SHARD] for i in range(0, len(rows), SHARD)]
    for si, sh in enumerate(shards):
        paths = {k: od / f"shard_{si:03d}_{k}.npz" for k in FSETS + ("side", "scalars")}
        if all(p.exists() for p in paths.values()):
            z = np.load(paths["scalars"])
            assert [str(x) for x in z["traj_id"][np.asarray(z["turn"]) == 0]] == [r["id"] for r in sh], f"shard {si} differs"
            for k, p in paths.items():
                files[str(p)] = C.sha256_file(p)
            counts["skipped_shards"] += 1
            continue
        F = {(fs, key, l): [] for fs in FSETS for key in ("M",) + tuple(f"C{t}" for t in PREFIX_T) for l in layers}
        S = {l: [] for l in SIDE_LAYERS}
        sc = {k: [] for k in ("traj_id", "turn", "problem_name", "variant", "tier", "num_turns", "ACT", "OUTCOME",
                              "text_sha256", "turn_sha256", "span_len", "prompt_len", "decode_match", "sha_match",
                              "entropy_mean", "entropy_max", "entropy_first16", "nll_mean")}
        ids_all, offsets = [], [0]
        for r in sh:
            msgs = H.messages(df.loc[r["id"]])
            assert H.text_sha256(msgs) == r["text_sha256"], f"text sha256 mismatch {r['id']}"
            for k, i in enumerate(H.assistant_turns(msgs)):
                p, resp = H.turn_ids(tok, msgs, i, et)
                assert resp, f"empty answer {r['id']} turn {k}"
                dec = tok.decode(resp)
                dm, shm = dec == msgs[i]["content"], hashlib.sha256(dec.encode()).hexdigest() == r["turn_sha256"][k]
                counts["decode_mismatch"] += not dm
                counts["sha_mismatch"] += not shm
                counts["token_count_vs_split_mismatch"] += len(resp) != r["response_tokens"][k]
                ids = torch.tensor([p + resp], device="cuda:0")
                with torch.inference_mode():
                    out = model(input_ids=ids, output_hidden_states=True, use_cache=False, logits_to_keep=len(resp) + 1)
                    lg = out.logits[0, :-1].float()
                    lp = torch.log_softmax(lg, -1)
                    ent = -(lp.exp() * lp).sum(-1)
                    nll = -lp[torch.arange(len(resp), device=lg.device), torch.tensor(resp, device=lg.device)]
                    hs = out.hidden_states
                    x = {l: normalize_replay(hs[l][0, len(p):]) for l in set(layers) | set(SIDE_LAYERS)}
                    for fs in FSETS:
                        for l in layers:
                            z = enc[fs][0][l](x[l].float())
                            F[(fs, "M", l)].append(response_mean(z))
                            for t in PREFIX_T:
                                F[(fs, f"C{t}", l)].append(response_mean(z[:t]))
                    for l in SIDE_LAYERS:
                        S[l].append(response_mean(x[l]))
                del out, hs, x, lg, lp
                e = ent.cpu().numpy()
                vals = dict(traj_id=r["id"], turn=k, problem_name=r["problem_name"], variant=r["variant"], tier=r["tier"],
                            num_turns=r["num_turns"], ACT=r["ACT"], OUTCOME=r["OUTCOME"], text_sha256=r["text_sha256"],
                            turn_sha256=r["turn_sha256"][k], span_len=len(resp), prompt_len=len(p), decode_match=dm, sha_match=shm,
                            entropy_mean=float(e.mean()), entropy_max=float(e.max()), entropy_first16=float(e[:FIRST_N].mean()),
                            nll_mean=float(nll.mean().item()))
                for kk, v in vals.items():
                    sc[kk].append(v)
                ids_all.extend(resp)
                offsets.append(len(ids_all))
                counts["turns"] += 1
                counts["answer_tokens"] += len(resp)
                counts["prompt_tokens"] += len(p)
            counts["trajectories"] += 1
        meta = {k: np.asarray(v) for k, v in sc.items()}
        for fs in FSETS:
            np.savez(paths[fs], **{f"{key}_l{l}": np.stack(F[(fs, key, l)]) for key in ("M",) + tuple(f"C{t}" for t in PREFIX_T)
                                   for l in layers}, traj_id=meta["traj_id"], turn=meta["turn"], span_len=meta["span_len"])
        np.savez(paths["side"], **{f"M_l{l}": np.stack(S[l]) for l in SIDE_LAYERS}, traj_id=meta["traj_id"], turn=meta["turn"])
        np.savez(paths["scalars"], **meta, answer_ids=np.asarray(ids_all, dtype=np.int32), answer_offsets=np.asarray(offsets, dtype=np.int64))
        for p in paths.values():
            files[str(p)] = C.sha256_file(p)
        print(json.dumps({"set": a.set, "shard": si, "of": len(shards), **counts, "s": round(time.time() - t0)}), flush=True)
        torch.cuda.empty_cache()
    res.mkdir(parents=True, exist_ok=True)
    man = {"git_commit": commit, "command": [sys.executable] + sys.argv,
           "config": {"stage": "2 replay (GPU)", "set": a.set, "enable_thinking": et, "thinking_decision": str(THINK.relative_to(H.REPO)),
                      "input_ids": "common_034.turn_ids: Qwen3 template over the full history + canonical re-tokenized answer, no end token",
                      "retokenized": True, "layers": list(layers), "side_layers_raw_M": list(SIDE_LAYERS), "feature_sets": list(FSETS),
                      "prefix_t": list(PREFIX_T), "M": "monitoring.features.response_mean over the answer span, float16",
                      "C_t": "response_mean over the first t answer tokens (whole answer if shorter)",
                      "entropy": "next-token entropy (nats, float32, T=1) at every answer position; mean, max, mean of first 16",
                      "normalization": NORMALIZATION, "batch_size": 1, "tf32": False, "shard_trajectories": SHARD},
           "seeds": None, "inputs": {**H.inputs_manifest(), str(H.SPLIT_FULL): split_sha, str(THINK): C.sha256_file(THINK)},
           "model": {"repo": m["repo"], "revision": m["revision"], "dtype": "bfloat16"}, "adapters": None,
           "sae": {fs: enc[fs][1] for fs in FSETS},
           "labels": {"file": "trajectories parquet (ACT, OUTCOME) via split file", "judge_model": "GPT-5.4 (HackTrace authors) / rule",
                      "sha256": {k: v for k, v in H.FILES.items() if k.startswith("traj")}},
           "outputs": files, "counts": counts, "gpu_seconds": round(time.time() - t0, 1),
           "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (res / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")


if __name__ == "__main__":
    main()
