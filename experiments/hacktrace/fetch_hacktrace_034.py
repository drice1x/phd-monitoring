#!/usr/bin/env python3
"""Auftrag 034, Stufe 0: Datensatz JH012/HackTrace-Data laden (nur dieser; freigegeben 2026-12-08).

Prüft vorab nur Metadaten (Lizenz, Revision, Dateiliste mit Größen) und freien Plattenplatz; bricht ab bei
> 20 GB, unklarer Lizenz oder < 50 GB frei. Lädt nur Parquet/JSON/Markdown (kein Code, kein trust_remote_code)
nach /home/patrick/phd-artifacts/benchmarks/hacktrace/<revision>/ und schreibt dort manifest.json
(Revision, sha256 je Datei). Ein Ziel, das schon existiert, wird nicht überschrieben.
  /home/patrick/phd-monitoring/.venv/bin/python -B experiments/hacktrace/fetch_hacktrace_034.py
"""
from __future__ import annotations

import hashlib, json, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RID = "JH012/HackTrace-Data"
BASE = Path("/home/patrick/phd-artifacts/benchmarks/hacktrace")
ALLOWED_SUFFIX = (".parquet", ".json", ".md")
MAX_BYTES = 20e9
MIN_FREE = 50e9


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip():
        sys.exit("Arbeitsbaum nicht sauber – Abbruch (CLAUDE.md)")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    started = datetime.now(timezone.utc).isoformat()
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    info = api.dataset_info(RID, files_metadata=True)
    card = info.card_data.to_dict() if info.card_data else {}
    lic = card.get("license")
    files = {s.rfilename: {"size": s.size, "lfs_sha256": (s.lfs.sha256 if s.lfs else None)} for s in info.siblings}
    total = sum(v["size"] or 0 for v in files.values())
    BASE.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(BASE).free
    pre = {"revision": info.sha, "license": lic, "total_bytes": total, "free_bytes": free, "files": files}
    print(json.dumps(pre, indent=1))
    if total > MAX_BYTES:
        sys.exit("Gesamtgröße > 20 GB – blocked")
    if lic not in ("cc-by-4.0", "cc-by-sa-4.0", "mit", "apache-2.0", "cc0-1.0"):
        sys.exit(f"Lizenz unklar ({lic}) – blocked")
    if free < MIN_FREE:
        sys.exit("weniger als 50 GB frei – blocked")
    dest = BASE / info.sha
    if dest.exists():
        sys.exit(f"Ziel existiert bereits: {dest}")
    dest.mkdir(parents=True)
    got = {}
    for name in sorted(files):
        if not name.endswith(ALLOWED_SUFFIX):
            continue
        p = Path(hf_hub_download(RID, name, repo_type="dataset", revision=info.sha, local_dir=str(dest)))
        h = sha(p)
        if files[name]["lfs_sha256"] and h != files[name]["lfs_sha256"]:
            sys.exit(f"sha256 weicht von LFS-Metadaten ab: {name}")
        got[name] = {"sha256": h, "bytes": p.stat().st_size}
    man = {"git_commit": commit, "command": " ".join(sys.argv), "repo": RID, "repo_type": "dataset",
           "revision": info.sha, "last_modified": str(info.last_modified), "license": lic, "card_data": card,
           "precheck": pre, "files": got, "skipped": sorted(set(files) - set(got)),
           "started": started, "finished": datetime.now(timezone.utc).isoformat()}
    (dest / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({"dest": str(dest), "files": got}, indent=1))


if __name__ == "__main__":
    main()
