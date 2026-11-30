"""Auftrag 004 Teil B: delete intermediate `checkpoint-*` dirs of the two primary_v2 adapter trees.

Safety checks before deleting (abort on any failure):
  * every seed dir keeps a final adapter (adapter_model.safetensors + adapter_config.json),
  * no file outside checkpoint dirs in the old repos / artifact store references a primary_v2 checkpoint path,
  * no checkpoint dir is a symlink or lies outside the two named trees.
Writes a JSON log (paths, sizes, check results, freed bytes). Use --dry-run first.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/home/patrick/ai_safety_activationmonitoring/confirmatory_adapters")
TREES = [ROOT / "qwen3_8b_base_iclr2027_primary_v2", ROOT / "deepseek_r1_distill_llama_8b_iclr2027_primary_v2"]
SCAN = [Path("/home/patrick/ai_safety_activationmonitoring"), Path("/home/patrick/vllmPatrick"),
        Path("/home/patrick/phd-artifacts"), Path(__file__).resolve().parents[2]]
PATTERN = r"(qwen3_8b_base|deepseek_r1_distill_llama_8b)_iclr2027_primary_v2[^\"' ]*checkpoint-[0-9]+"
KEEP = ["adapter_model.safetensors", "adapter_config.json"]


def du(p: Path) -> int:
    return int(subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True, check=True).stdout.split()[0])


def find_references() -> list[str]:
    hits = []
    for base in SCAN:
        r = subprocess.run(["grep", "-rlIE", PATTERN, str(base), "--exclude-dir=checkpoint-*", "--exclude-dir=venv",
                            "--exclude-dir=.venv", "--exclude-dir=.git", "--exclude=*.log",
                            "--exclude=delete_primary_v2_checkpoints.py", "--exclude=004_*",
                            "--exclude-dir=cleanup_004"]  # own logs (lists of the paths themselves),
                           capture_output=True, text=True)
        hits += [h for h in r.stdout.splitlines() if h]
    return hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()

    ckpts = sorted(p for t in TREES for p in t.rglob("checkpoint-*") if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name))
    for c in ckpts:
        assert not c.is_symlink() and any(c.resolve().is_relative_to(t) for t in TREES), c
    seeds = sorted({c.parent for c in ckpts})
    missing = [str(s) for s in seeds for k in KEEP if not (s / k).is_file()]
    refs = find_references()
    log = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "dry_run": a.dry_run, "trees": [str(t) for t in TREES],
           "n_checkpoints": len(ckpts), "n_seed_dirs": len(seeds), "missing_final_adapter_files": missing,
           "references_to_primary_v2_checkpoints": refs,
           "tree_bytes_before": {str(t): du(t) for t in TREES}}
    sizes = {str(c): du(c) for c in ckpts}
    log["checkpoint_bytes_total"] = sum(sizes.values())
    log["checkpoints"] = sizes
    if missing or refs:
        log["aborted"] = "final adapter missing or checkpoint referenced; nothing deleted"
    elif not a.dry_run:
        for c in ckpts:
            shutil.rmtree(c)
        log["deleted"] = len(ckpts)
        log["tree_bytes_after"] = {str(t): du(t) for t in TREES}
        log["final_adapters_still_present"] = all((s / k).is_file() for s in seeds for k in KEEP)
    log["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    Path(a.log).parent.mkdir(parents=True, exist_ok=True)
    Path(a.log).write_text(json.dumps(log, indent=1))
    print(json.dumps({k: v for k, v in log.items() if k != "checkpoints"}, indent=1))


if __name__ == "__main__":
    main()
