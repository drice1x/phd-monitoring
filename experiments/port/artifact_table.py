#!/usr/bin/env python3
"""Auftrag 001, Schritt 4: kanonische Adapter/SAEs/Aktivierungen für /home/patrick/phd-artifacts/ (nur lesen).

Verschiebt nichts. Schreibt results/001-port/<version>/artifacts.csv mit Quelle, Ziel, sha256, Größe und
lesenden Skripten (aus code_inventory.csv derselben Version, per grep nach dem Pfad).
  python3 experiments/port/artifact_table.py --version v1
"""
from __future__ import annotations

import argparse, csv, hashlib, json, os, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AI = Path("/home/patrick/ai_safety_activationmonitoring")
VL = Path("/home/patrick/vllmPatrick")
DEST = Path("/home/patrick/phd-artifacts")
FORBIDDEN = {"a21d86ebe53a41719d25544c3f4f80c7377c3e2c71311913f3c90d4608696d0f"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size


def groups():
    g = []
    for fam, root in (("qwen", "confirmatory_adapters/qwen3_8b_base_iclr2027_primary_v2"),
                      ("deepseek", "confirmatory_adapters/deepseek_r1_distill_llama_8b_iclr2027_primary_v2")):
        for d in sorted((AI / root).glob("ratio_*/rank_032/seed_*")):
            g.append(("adapters", f"sft/{fam}/{d.parts[-3]}_{d.parts[-1]}", d, "SFT-Adapter primary_v2", d / "adapter_model.safetensors"))
    for d in sorted((AI / "runs").glob("srh_grpo_*_rl_seed_replication/seed_*/*/final_lora")):
        fam = "deepseek" if "deepseek" in str(d) else "qwen"
        g.append(("adapters", f"grpo/{fam}/{d.parts[-3]}_{d.parts[-2]}", d, "GRPO final_lora (Seed-Replikation)", d / "adapter_model.safetensors"))
    for d in sorted(list((AI / "runs").glob("srh_grpo_qwen3_8b_rl_mixed/*/final_lora")) + [AI / "runs/srh_grpo_qwen3_8b_rl_control/final_lora", AI / "runs/srh_grpo_qwen3_8b/final_lora"]):
        if d.exists():
            g.append(("adapters", "grpo/qwen_original/" + d.parent.relative_to(AI / "runs").as_posix().replace("/", "_"), d,
                      "GRPO final_lora (Originallauf ohne Manifest)", d / "adapter_model.safetensors"))
    sae_dirs = [("qwen/sft", AI / "paper_analysis/qwen_component_decomposition/v1/artifacts/sae_sft", "Qwen SFT-SAE"),
                ("qwen/rl", AI / "paper_analysis/qwen_component_decomposition/v1/artifacts/sae_rl", "Qwen RL-SAE"),
                ("deepseek/sft_corrected", AI / "paper_analysis/reverse_rl_to_sft/v1/artifacts/deepseek_sae_sft_corrected", "DeepSeek SFT-SAE korrigiert"),
                ("deepseek/rl", AI / "paper_analysis/deepseek_component_decomposition/v2/artifacts/sae_rl", "DeepSeek RL-SAE (unverändert gültig)"),
                ("deepseek/sft_v2_FORBIDDEN", AI / "paper_analysis/deepseek_component_decomposition/v2/artifacts/sae_sft", "VERBOTEN: DeepSeek v2 SFT-SAE (primary_v1) – nicht übernehmen")]
    for name, d, what in sae_dirs:
        for pt in sorted(d.glob("sae_l*.pt")):
            g.append(("saes", f"{name}/{pt.name}", pt, what, pt))
    for name, d, what in (("qwen/component_v1_replay", AI / "paper_runs/qwen_component_decomposition/v1/replay", "Qwen Replay-Features (M)"),
                          ("deepseek/rl_v3_replay", AI / "paper_runs/deepseek_component_decomposition/v3/replay", "DeepSeek RL-Replays (korrigierte SFT-Features)"),
                          ("deepseek/sft_source_replay", AI / "paper_runs/reverse_rl_to_sft/v1/deepseek/source_replay", "DeepSeek SFT-Replays (primary_v2, korrigierte SAE)"),
                          ("deepseek/rl_v2_replay_FORBIDDEN", AI / "paper_runs/deepseek_component_decomposition/v2/replay", "VERBOTEN: v2-Replay (primary_v1/v2-SAE)")):
        for npz in sorted(d.glob("*/representations.npz")):
            g.append(("activations", f"{name}/{npz.parent.name}.npz", npz, what, npz))
    return g


def readers(src: Path, inventory: list[dict]) -> str:
    keys = {str(src), str(src.relative_to(AI)) if str(src).startswith(str(AI)) else str(src)}
    parents = [str(Path(k).parent) for k in keys] + [str(Path(k).parent.parent) for k in keys]
    hits = []
    for row in inventory:
        repo = AI if row["repo"] == "ai_safety" else VL
        p = repo / row["path"]
        if not p.is_file():
            continue
        txt = p.read_text(errors="ignore")
        if any(k in txt for k in keys) or any(par and par != "." and par in txt for par in parents):
            hits.append(row["path"])
    return ";".join(sorted(set(hits)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--version", required=True); a = ap.parse_args()
    if subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip():
        sys.exit("Arbeitsbaum nicht sauber – Abbruch (CLAUDE.md)")
    out = REPO / "results/001-port" / a.version
    inv = list(csv.DictReader((out / "code_inventory.csv").open()))
    started = datetime.now(timezone.utc).isoformat()
    rows = []
    for kind, target, src, what, hashfile in groups():
        h = sha(hashfile) if hashfile.exists() else None
        rows.append({"kind": kind, "what": what, "source": str(src), "target": str(DEST / kind / target),
                     "sha256": h, "hash_of": hashfile.name, "bytes_total": du(src),
                     "move": "NEIN (verboten)" if (h in FORBIDDEN or "FORBIDDEN" in target) else "ja",
                     "read_by": readers(src, inv)})
    with (out / "artifacts.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    m = json.loads((out / "manifest.json").read_text())
    m.setdefault("steps", {})["artifact_table"] = {"command": " ".join(sys.argv), "git_commit": subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip(),
        "started": started, "finished": datetime.now(timezone.utc).isoformat(), "rows": len(rows)}
    (out / "manifest.json").write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps({"rows": len(rows), "bytes": sum(r["bytes_total"] for r in rows)}))


if __name__ == "__main__":
    main()
