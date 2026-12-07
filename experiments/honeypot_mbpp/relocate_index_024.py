#!/usr/bin/env python3
"""Auftrag 024: move a generations_index.jsonl > 5 MB out of the repo (CLAUDE.md: no files > 5 MB).

generate_split.py keeps generations_index.jsonl (all fields except the text, including the token ids) in --out. For the
MBPP honeypot run it is ~50-100 MB. This script moves it to /home/patrick/phd-artifacts/honeypot_mbpp/v1/generate/<model>/
and writes generations_index.location.json (path, sha256, bytes) next to the generation manifest. The sha256 equals the one
recorded in the generation manifest (checked). The generation manifest itself is left untouched.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/sft"))
import sft_common as C  # noqa: E402

GEN = REPO / "results/honeypot_mbpp/v1/generate"
LARGE = Path("/home/patrick/phd-artifacts/honeypot_mbpp/v1/generate")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    src = GEN / a.model / "generations_index.jsonl"
    man = json.loads((GEN / a.model / "manifest.json").read_text())
    sha = man["outputs"]["generations_index.jsonl"]
    assert C.sha256_file(src) == sha, "index sha256 differs from the generation manifest"
    dest = LARGE / a.model / "generations_index.jsonl"
    if dest.exists():
        raise SystemExit(f"refusing to overwrite {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dest))
    assert C.sha256_file(dest) == sha
    loc = {"file": "generations_index.jsonl", "path": str(dest), "sha256": sha, "bytes": dest.stat().st_size,
           "reason": "> 5 MB (CLAUDE.md); moved by experiments/honeypot_mbpp/relocate_index_024.py", "git_commit": C.git_state()[0]}
    (GEN / a.model / "generations_index.location.json").write_text(json.dumps(loc, indent=1))
    print(json.dumps(loc))


if __name__ == "__main__":
    main()
