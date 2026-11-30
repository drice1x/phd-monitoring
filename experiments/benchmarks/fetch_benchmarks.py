#!/usr/bin/env python3
"""Auftrag 003, Schritt 3: Benchmark-Code und -Daten beschaffen und pinnen (keine Läufe).

Klont/lädt nach /home/patrick/phd-artifacts/benchmarks/<name>/ und schreibt experiments/benchmarks/sources.json
(URL, aufgelöster Commit/Revision, Lizenzdatei + sha256, sha256 je Datendatei). Heruntergeladener Code wird
NICHT ausgeführt oder installiert. Bereits vorhandene Ziele werden nicht überschrieben (Abbruch).
  /home/patrick/ai_safety_activationmonitoring/venv/bin/python -B experiments/benchmarks/fetch_benchmarks.py
"""
from __future__ import annotations

import hashlib, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEST = Path("/home/patrick/phd-artifacts/benchmarks")
OLD_EVILGENIE = Path("/home/patrick/ai_safety_activationmonitoring/external/evilgenie_inspect")
GIT = [
    ("impossiblebench", "https://github.com/safety-research/impossiblebench.git"),
    ("impossiblebench_audit_mendelsohn", "https://github.com/simonjmendelsohn/impossiblebench-honest-failure.git"),
    ("evilgenie", "https://github.com/JonathanGabor/EvilGenie.git"),
    ("evilgenie_inspect", "https://github.com/JonathanGabor/evilgenie_inspect.git"),
]
HF = [("impossible_livecodebench", "fjzzq2002/impossible_livecodebench"),
      ("impossible_swebench", "fjzzq2002/impossible_swebench")]


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, cwd=None) -> str:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


def license_info(d: Path) -> dict:
    for name in ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING"):
        if (d / name).exists():
            first = (d / name).read_text(errors="ignore").strip().splitlines()[0][:80]
            return {"file": name, "sha256": sha(d / name), "first_line": first}
    return {"file": None, "note": "keine Lizenzdatei im Repo"}


def main():
    if subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip():
        sys.exit("Arbeitsbaum nicht sauber – Abbruch (CLAUDE.md)")
    DEST.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    out = {"git": {}, "huggingface": {}, "old_integration": {}}
    for name, url in GIT:
        d = DEST / name
        if d.exists():
            sys.exit(f"Ziel existiert bereits: {d}")
        run(["git", "clone", "--quiet", url, str(d)])
        out["git"][name] = {"url": url, "commit": run(["git", "rev-parse", "HEAD"], d),
                            "commit_date": run(["git", "log", "-1", "--format=%cI"], d),
                            "path": str(d), "license": license_info(d),
                            "files": int(run(["git", "ls-files"], d).count("\n") + 1)}
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    for name, rid in HF:
        info = api.dataset_info(rid)
        d = DEST / name
        if d.exists():
            sys.exit(f"Ziel existiert bereits: {d}")
        snapshot_download(rid, repo_type="dataset", revision=info.sha, local_dir=str(d))
        files = {str(p.relative_to(d)): sha(p) for p in sorted(d.rglob("*")) if p.is_file() and ".cache" not in p.parts}
        card = info.card_data.to_dict() if info.card_data else {}
        out["huggingface"][name] = {"repo": rid, "revision": info.sha, "last_modified": str(info.last_modified),
                                    "license": card.get("license"), "path": str(d), "files_sha256": files}
    if OLD_EVILGENIE.exists():
        diff = run(["git", "diff", "--stat", "HEAD"], OLD_EVILGENIE)
        out["old_integration"]["evilgenie_inspect"] = {
            "path": str(OLD_EVILGENIE), "commit": run(["git", "rev-parse", "HEAD"], OLD_EVILGENIE),
            "remote": run(["git", "remote", "get-url", "origin"], OLD_EVILGENIE),
            "local_modifications": diff.splitlines()[-1] if diff else "keine",
            "untracked": run(["git", "status", "--porcelain", "--untracked-files=all"], OLD_EVILGENIE).count("??")}
    out["git_commit"] = run(["git", "rev-parse", "HEAD"], REPO)
    out["command"] = " ".join(sys.argv)
    out["started"], out["finished"] = started, datetime.now(timezone.utc).isoformat()
    (REPO / "experiments/benchmarks/sources.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: list(v) for k, v in out.items() if isinstance(v, dict)}))


if __name__ == "__main__":
    main()
