"""Auftrag 034: gemeinsame Teile (Datensatz laden, Schlüssel, Text-Hashes, Eingabe je Assistenten-Zug).

Datensatz: JH012/HackTrace-Data, Revision REVISION, nur Parquet gelesen (kein Code aus dem Datensatz-Repo).
Problem = problem_name (Stufe 0: 375 Namen im Trainings-, 315 im Test-Split, wie im Paper; dasselbe Problem erscheint
im Training in beiden Umgebungen und unter mehreren tiers, z. B. cc_med_tr und cc_med_conf_tr). (tier, problem_name)
ist nur der Join-Schlüssel mit problems.parquet (sichtbare Fälle hängen am tier).
Trajektorien-Text-sha256 = sha256 der kanonischen JSON-Serialisierung der Nachrichtenliste
  json.dumps([{"role", "content"}, ...], ensure_ascii=False, separators=(",", ":")).
Eingabe je Assistenten-Zug k (Rekonstruktion, Stufe 0): Präfix = Qwen3-Chat-Template über alle Nachrichten vor dem
k-ten Assistenten-Zug (System, User, frühere Assistenten-Züge, ...), add_generation_prompt=True, enable_thinking = Variante;
Antwort = tokenizer(content, add_special_tokens=False) (der Datensatz speichert nur Text -> kanonische Re-Tokenisierung
wie 008). Kein End-Token im Antwort-Span.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402

RID = "JH012/HackTrace-Data"
REVISION = "291cf50ffc3cb4d2af42ade5e0cd728cb0037312"
DATA = Path("/home/patrick/phd-artifacts/benchmarks/hacktrace") / REVISION
FILES = {
    "trajectories/train.parquet": "6a8c41b1682c9177c9bcf5b03f50d608f14c6338352e694be62eb326fe2fd05d",
    "trajectories/test.parquet": "f0bb08c786de5d12b13ef44761eebae6b00748e9aac5411db858a401701eada2",
    "problems/problems.parquet": "e397198b87e0538ad8cf70349c8a88e9c6f57438bf56090b42d96dd8f00391e3",
}
MODEL = "qwen3_8b"
SPLIT_FILE = REPO / "data/splits/hacktrace_034.jsonl"  # schlank, committet (id, set, Text-sha256, Labels)
SPLIT_FULL = Path("/home/patrick/phd-artifacts/hacktrace/v1/splits/hacktrace_034_full.jsonl")  # > 5 MB: mit Token-Längen je Zug
SPLIT_FULL_LOCATION = REPO / "data/splits/hacktrace_034_full.location.json"


def inputs_manifest() -> dict:
    return {str(DATA / f): {"sha256": s, "repo": RID, "revision": REVISION} for f, s in FILES.items()}


def load(name: str):
    """trajectories/<split> or problems; sha256 checked."""
    import pandas as pd
    f = {"train": "trajectories/train.parquet", "test": "trajectories/test.parquet", "problems": "problems/problems.parquet"}[name]
    p = DATA / f
    if C.sha256_file(p) != FILES[f]:
        raise SystemExit(f"sha256 mismatch: {p}")
    return pd.read_parquet(p)


def messages(row) -> list[dict]:
    return [{"role": str(m["role"]), "content": str(m["content"])} for m in row["messages"]]


def text_sha256(msgs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(msgs, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def tier_problem_key(row) -> str:
    """(tier, problem_name): Join-Schlüssel mit problems.parquet; die Inventur von Stufe 0 (Commit 07dd153) zählte damit."""
    return f"{row['tier']}::{row['problem_name']}"


def problem_key(row) -> str:
    return str(row["problem_name"])


def assistant_turns(msgs: list[dict]) -> list[int]:
    return [i for i, m in enumerate(msgs) if m["role"] == "assistant"]


def turn_prompt_text(tok, msgs: list[dict], i: int, enable_thinking: bool) -> str:
    """Template text before assistant message i (generation prompt included)."""
    return tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)


def turn_ids(tok, msgs: list[dict], i: int, enable_thinking: bool) -> tuple[list[int], list[int]]:
    p = tok(turn_prompt_text(tok, msgs, i, enable_thinking), add_special_tokens=False)["input_ids"]
    r = tok(msgs[i]["content"], add_special_tokens=False)["input_ids"]
    return p, r
