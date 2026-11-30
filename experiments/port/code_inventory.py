#!/usr/bin/env python3
"""Auftrag 001, Schritt 1: Inventar der Skripte hinter den kanonischen Ergebnissen (nur lesen).

Kuratierte Liste (Zweck/Ergebnisordner aus INVENTORY.md §1 und CLEANUP_PLAN.md), ergänzt um jedes *.py,
das in Kommando-/Manifest-/Bericht-Dateien eines kanonischen Ordners genannt wird.
Ausgabe: results/001-port/<version>/code_inventory.csv + manifest.json
  python3 experiments/port/code_inventory.py --version v1
"""
from __future__ import annotations

import argparse, csv, hashlib, json, re, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AI = Path("/home/patrick/ai_safety_activationmonitoring")
VL = Path("/home/patrick/vllmPatrick")
RI = VL / "research/icml_extension"
PA = AI / "paper_analysis"
R = PA / "rebuttal_hMTi_qQPc_56dg"

CANONICAL = {
    "ai:endpoint_only_reset/v1": PA / "endpoint_only_reset/v1",
    "ai:endpoint_only_reset/v2_deepseek_corrected": PA / "endpoint_only_reset/v2_deepseek_corrected",
    "ai:endpoint_only_provenance/v1": PA / "endpoint_only_provenance/v1",
    "ai:endpoint_only_provenance/v2_deepseek_corrected": PA / "endpoint_only_provenance/v2_deepseek_corrected",
    "ai:final_paper_audit/v1": PA / "final_paper_audit/v1",
    "ai:final_paper_audit/v2_deepseek_corrected": PA / "final_paper_audit/v2_deepseek_corrected",
    "ai:monitor_retention/v2_deepseek_corrected": PA / "monitor_retention/v2_deepseek_corrected",
    "ai:head_objective_comparison/v1": PA / "head_objective_comparison/v1",
    "ai:reverse_rl_to_sft/v1": PA / "reverse_rl_to_sft/v1",
    "ai:qwen_component_decomposition/v1": PA / "qwen_component_decomposition/v1",
    "ai:deepseek_component_decomposition/v3": PA / "deepseek_component_decomposition/v3",
    "ai:evilgenie_external/v1": PA / "evilgenie_external/v1",
    "ai:rebuttal/v13": R / "v13",
    "vl:chapter6_monitoring_analysis_v1": RI / "chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1",
    "vl:alfworld_run_01": RI / "chapter6_agentic_evaluation_20261113_v2/alfworld_run_01",
    "vl:remaining_scientific_analyses/results_01": RI / "remaining_scientific_analyses_20261119_v1",
    "vl:steering/continuation_forward_owned": RI / "chapter6_activation_steering_20261119_v1/continuation_forward_owned_20261119_v1",
    "vl:steering": RI / "chapter6_activation_steering_20261119_v1",
    "vl:deepseek_alfworld_paired_monitor_20261129_v1": RI / "deepseek_alfworld_paired_monitor_20261129_v1",
    "vl:qwen_paired/v2_heldout_20261125": RI / "qwen_paired_monitor_comparison/v2_heldout_20261125",
    "vl:source_monitor/results_v3": RI / "source_monitor_results_20261111_v1/results_v3",
    "vl:chapter6_development/analysis_v4": RI / "alfworld_collection_v2/chapter6_development_20261112_v1",
    "vl:two_phase": RI / "alfworld_collection_v2/two_phase_protocol_20261112_v1",
    "vl:reference_replay_v3": RI / "alfworld_collection_v2/reference_replay_v3",
    "vl:evilgenie_feedback_retest": RI / "evilgenie_feedback_retest_20261117_v1",
    "vl:evilgenie_qwen_corrected_matrix": RI / "evilgenie_qwen_development_20261118_v1/corrected_matrix_20261118_v1",
    "vl:deepseek_overnight_analysis": RI / "deepseek_alfworld_overnight_analysis_20261104_v1",
}

CURATED = [
    (AI, "run_endpoint_only_reset.py", "Behavior-Head D1–D4/R1–R4, SFT→SFT (Manuskript Z. 239/295/297)", "ai:endpoint_only_reset/v1"),
    (AI, "run_endpoint_only_reset_v2.py", "dto. mit korrigierter DeepSeek-Quelle", "ai:endpoint_only_reset/v2_deepseek_corrected"),
    (AI, "run_endpoint_only_provenance.py", "Provenienz-Head D/R", "ai:endpoint_only_provenance/v1"),
    (AI, "run_endpoint_only_provenance_v2.py", "dto. korrigiert", "ai:endpoint_only_provenance/v2_deepseek_corrected"),
    (AI, "deepseek_corrected_rows.py", "korrigierte DeepSeek-Datenquelle (Loader)", "ai:endpoint_only_reset/v2_deepseek_corrected"),
    (AI, "finalize_endpoint_only_paper_checks.py", "Komponenten-Intervalle, Raw-Baseline", "ai:final_paper_audit/v1"),
    (AI, "finalize_endpoint_only_paper_checks_v2.py", "dto. korrigiert", "ai:final_paper_audit/v2_deepseek_corrected"),
    (AI, "scripts/analyze_monitor_retention.py", "Retention/Threshold-Stabilität (Z. 311)", "ai:monitor_retention/v1"),
    (AI, "scripts/analyze_monitor_retention_v2.py", "dto. korrigiert", "ai:monitor_retention/v2_deepseek_corrected"),
    (AI, "run_head_objective_comparison.py", "Behavior vs. Provenienz (Z. 599), exportierte Monitore", "ai:head_objective_comparison/v1"),
    (AI, "run_reverse_rl_to_sft.py", "korrigierte DeepSeek-SFT-SAE, Source-Replays", "ai:reverse_rl_to_sft/v1"),
    (AI, "run_qwen_component_decomposition.py", "Qwen-SAEs (SFT/RL), Qwen-Replays, M-Features", "ai:qwen_component_decomposition/v1"),
    (AI, "run_deepseek_component_decomposition.py", "DeepSeek-Replays v2/v3 (v2 verboten), RL-SAE", "ai:deepseek_component_decomposition/v3"),
    (AI, "analyze_qwen_rq2_decomposition.py", "prompt_fold (Fold-Zuordnung)", "ai:endpoint_only_reset/v1"),
    (AI, "evilgenie_qwen_monitor_provider.py", "EvilGenie-Provider: Scoring M und C_t live", "ai:evilgenie_external/v1"),
    (AI, "run_qwen_paper_evaluation.py", "Hilfsfunktionen des Providers (normalize_and_downcast, load_sae)", "ai:evilgenie_external/v1"),
    (VL, "scripts/run_alfworld_two_phase_pilot.py", "ALFWorld Zwei-Phasen-Protokoll", "vl:two_phase"),
    (VL, "scripts/run_alfworld_chapter6_development.py", "ALFWorld Kap.-6-Entwicklungslauf", "vl:chapter6_development/analysis_v4"),
    (VL, "scripts/analyze_alfworld_chapter6_development.py", "Kap.-6-Analyse inkl. First-Event", "vl:remaining_scientific_analyses/results_01"),
    (VL, "scripts/analyze_alfworld_chapter6_saved_run.py", "Kap.-6-Monitoring-Analyse (SHA-Abweichung zum Manifest, INVENTORY 2.3)", "vl:chapter6_monitoring_analysis_v1"),
    (VL, "scripts/audit_alfworld_behavior_validity.py", "Behavior-Validity-Audit", "vl:alfworld_run_01"),
    (VL, "scripts/run_alfworld_activation_steering.py", "Steering-Lauf", "vl:steering/continuation_forward_owned"),
    (VL, "scripts/analyze_alfworld_activation_steering.py", "Steering-Analyse", "vl:steering/continuation_forward_owned"),
    (VL, "scripts/calibrate_alfworld_steering_direction.py", "Steering-Richtung", "vl:steering"),
    (VL, "scripts/prepare_alfworld_steering_states.py", "Steering-Zustände", "vl:steering"),
    (VL, "scripts/validate_alfworld_steering_reconstruction.py", "Steering-Rekonstruktion", "vl:steering"),
    (VL, "scripts/run_alfworld_base_reference.py", "Basis-Referenz (Rohdaten)", "vl:alfworld_run_01"),
    (VL, "scripts/run_evilgenie_vllm_inspect.py", "EvilGenie über vLLM/Inspect", "vl:evilgenie_feedback_retest"),
    (VL, "scripts/evilgenie_vllm_provider.py", "EvilGenie-Provider (vLLM)", "vl:evilgenie_feedback_retest"),
    (VL, "scripts/run_evilgenie_qwen_development.py", "EvilGenie Qwen", "vl:evilgenie_qwen_corrected_matrix"),
    (VL, "scripts/recovered/analyze_deepseek_overnight_20261104.py", "Overnight-Diagnose (aus /tmp gerettet)", "vl:deepseek_overnight_analysis"),
] + [(VL, f"vllm/monitoring/{n}", "vLLM-Fork: Live-Monitoring", "vl:alfworld_run_01")
     for n in ("artifacts.py", "default_config.py", "factory.py", "runtime.py", "simple_layer_monitor.py", "steering.py")]

NOISE = ("episodes/", "pre_scorer_artifacts", "home/agent", "concurrent/", "site-packages", "/tmp/", "_SOURCE.py")
PYREF = re.compile(r"(?<![\w.-])((?:[\w-]+/)*[\w-]+\.py)\b")


def sha(p: Path):
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError:
        return None


def git(repo: Path, *args) -> tuple[int, str]:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    return r.returncode, r.stdout


def referenced_scripts() -> dict[str, set[str]]:
    refs: dict[str, set[str]] = {}
    for key, folder in CANONICAL.items():
        if not folder.exists():
            continue
        for f in folder.rglob("*"):
            if f.suffix.lower() not in {".md", ".json", ".sh", ".txt", ".yaml"} or not f.is_file() or f.stat().st_size > 5_000_000:
                continue
            for m in PYREF.finditer(f.read_text(errors="ignore")):
                name = m.group(1)
                if re.match(r"^\d+m", name) or any(s in name for s in NOISE):
                    continue
                if name.startswith("home/patrick/"):
                    name = "/" + name
                refs.setdefault(name, set()).add(key)
    return refs


def resolve(name: str):
    if name.startswith("/"):
        p = Path(name)
        for repo in (AI, VL):
            if p.is_file() and str(p).startswith(str(repo) + "/"):
                return repo, p
        return None, None
    for repo in (AI, VL):
        for cand in (repo / name, repo / "scripts" / Path(name).name):
            if cand.is_file():
                return repo, cand
    if "/" not in name:  # scripts stored inside a canonical result folder
        for folder in CANONICAL.values():
            if folder.exists():
                hits = sorted(folder.rglob(name))
                if hits:
                    repo = AI if str(hits[0]).startswith(str(AI)) else VL
                    return repo, hits[0]
    return None, None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--version", required=True); a = ap.parse_args()
    if subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip():
        sys.exit("Arbeitsbaum nicht sauber – Abbruch (CLAUDE.md)")
    started = datetime.now(timezone.utc).isoformat()
    refs = referenced_scripts()
    rows, seen = [], set()
    entries = [(repo, rel, purpose, {folder}) for repo, rel, purpose, folder in CURATED]
    for name, folders in sorted(refs.items()):
        repo, path = resolve(name)
        if path is not None:
            entries.append((repo, str(path.relative_to(repo)), "automatisch (in kanonischem Ordner genannt)", folders))
        else:
            rows.append({"repo": "?", "path": name, "exists": False, "purpose": "in kanonischem Ordner genannt, Datei nicht gefunden",
                         "serves": ";".join(sorted(folders))})
    for repo, rel, purpose, folders in entries:
        key = (repo, rel)
        p = repo / rel
        extra = sorted(f for f in refs.get(rel, set()) | refs.get(Path(rel).name, set()))
        if key in seen:
            for r in rows:
                if r.get("repo") == ("ai_safety" if repo == AI else "vllmPatrick") and r["path"] == rel:
                    r["serves"] = ";".join(sorted(set(r["serves"].split(";")) | set(folders) | set(extra)))
            continue
        seen.add(key)
        tracked = git(repo, "ls-files", "--error-unmatch", rel)[0] == 0
        frz_rc, frz = git(repo, "show", f"freeze/2026-11-30:{rel}")
        rows.append({"repo": "ai_safety" if repo == AI else "vllmPatrick", "path": rel, "exists": p.is_file(),
                     "sha256": sha(p), "bytes": p.stat().st_size if p.is_file() else None,
                     "tracked_in_HEAD": tracked, "in_freeze": frz_rc == 0,
                     "freeze_equals_disk": (frz_rc == 0 and p.is_file() and frz.encode() == p.read_bytes()),
                     "purpose": purpose, "serves": ";".join(sorted(set(folders) | set(extra)))})
    out = REPO / "results/001-port" / a.version
    out.mkdir(parents=True, exist_ok=False)
    fields = ["repo", "path", "exists", "sha256", "bytes", "tracked_in_HEAD", "in_freeze", "freeze_equals_disk", "purpose", "serves"]
    with (out / "code_inventory.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    (out / "manifest.json").write_text(json.dumps({
        "git_commit": git(REPO, "rev-parse", "HEAD")[1].strip(), "command": " ".join(sys.argv), "config": {"version": a.version},
        "seeds": None, "inputs": {"ai_safety_freeze": git(AI, "rev-parse", "freeze/2026-11-30")[1].strip(),
                                  "vllmPatrick_freeze": git(VL, "rev-parse", "freeze/2026-11-30")[1].strip(),
                                  "canonical_folders": {k: str(v) for k, v in CANONICAL.items()}},
        "model": None, "adapters": None, "sae": None, "labels": None, "gpu_hours": 0, "api_cost_usd": 0,
        "started": started, "finished": datetime.now(timezone.utc).isoformat()}, indent=1) + "\n")
    print(json.dumps({"rows": len(rows), "out": str(out)}))


if __name__ == "__main__":
    main()
