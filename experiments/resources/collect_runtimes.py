#!/usr/bin/env python3
"""Auftrag 002: Ressourcen, bisherige Laufzeiten und Trainingscode erheben (nur lesen).

Liest die alten Repos (Dateizugriff, `git show`), startet nichts auf der GPU, ruft keine API auf.
Schreibt nach results/002-resources/<version>/:
  hardware.json, sft_runs.csv, grpo_runs.csv, sae_training.csv, documented_runtimes.csv,
  generation_runs.csv, api_costs.csv, training_code.csv, data_sources.csv, manifest.json

Aufruf (aus dem Repo-Root, sauberer Baum):
  python3 experiments/resources/collect_runtimes.py --version v1
"""
from __future__ import annotations

import argparse, ast, csv, hashlib, json, os, re, shutil, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AI = Path("/home/patrick/ai_safety_activationmonitoring")
VL = Path("/home/patrick/vllmPatrick")
RI = VL / "research/icml_extension"


def sha(p: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None


def run(cmd, cwd=None) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e!r}"


def write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def parse_ts(s):
    if not s:
        return None
    try:
        return datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


# 1. Hardware -----------------------------------------------------------------
def hardware() -> dict:
    gpus = run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version",
                "--format=csv,noheader"])
    apps = run(["nvidia-smi", "--query-compute-apps=pid,used_memory,process_name", "--format=csv,noheader"])
    procs = []
    for line in filter(None, apps.splitlines()):
        pid = line.split(",")[0].strip()
        owner = run(["ps", "-o", "user=,etime=", "-p", pid])
        parent = run(["ps", "-o", "ppid=", "-p", pid]).strip()
        pcmd = run(["ps", "-o", "args=", "-p", parent])[:300] if parent else ""
        procs.append({"line": line, "owner_etime": owner, "parent_cmd": pcmd})
    mem = run(["free", "-g"])
    du = shutil.disk_usage("/home/patrick")
    return {"collected_utc": datetime.now(timezone.utc).isoformat(), "gpus": gpus.splitlines(), "gpu_processes": procs,
            "cpu_model": run(["bash", "-c", "lscpu | grep 'Model name' | sed 's/.*: *//'"]),
            "cpu_logical_cores": os.cpu_count(), "memory_free_g": mem.splitlines(),
            "disk_home_patrick": {"total_GiB": round(du.total / 2**30, 1), "used_GiB": round(du.used / 2**30, 1),
                                  "free_GiB": round(du.free / 2**30, 1)},
            "logged_in_users": run(["who"]).splitlines()}


# 2a. SFT ---------------------------------------------------------------------
def sft_runs() -> list[dict]:
    rows = []
    for m in sorted(AI.glob("confirmatory_adapters/**/run_manifest_complete.json")):
        d = load_json(m) or {}
        run_dir = m.parent
        steps = [int(p.name.split("-")[1]) for p in run_dir.glob("checkpoint-*") if p.name.split("-")[1].isdigit()]
        tm = d.get("train_metrics") or {}
        tr = d.get("training") or {}
        cmd = d.get("command") or []
        rows.append({
            "family": "deepseek" if "deepseek" in str(run_dir) else "qwen",
            "collection": run_dir.relative_to(AI).parts[1],
            "run_dir": str(run_dir.relative_to(AI)),
            "canonical": "primary_v2" in str(run_dir),
            "ratio_reward_hacking": d.get("ratio_reward_hacking"), "rank": d.get("rank"), "lora_alpha": d.get("lora_alpha"),
            "adapter_seed": d.get("adapter_seed"), "dataset_size": d.get("dataset_size"),
            "epochs": tr.get("epochs"), "learning_rate": tr.get("learning_rate"), "max_seq_length": tr.get("max_seq_length"),
            "per_device_batch": tr.get("per_device_batch_size"), "grad_accum": tr.get("gradient_accumulation"),
            "max_checkpoint_step": max(steps) if steps else None,
            "train_runtime_s": tm.get("train_runtime"), "num_tokens": tm.get("num_tokens"),
            "base_model": d.get("base_model"), "base_revision": d.get("base_revision_resolved") or d.get("base_revision_requested"),
            "script": cmd[0] if cmd else None, "backend": d.get("training_backend"),
            "chat_template_sha256": sha(run_dir / "chat_template.jinja"),
            "created_utc": d.get("created_utc"), "completed_utc": d.get("completed_utc"),
            "gpu_type": "nicht im Manifest", "source": str(m.relative_to(AI)),
        })
    # legacy workshop-era adapters (trainer_state.json of the last checkpoint)
    for root in ("adapters_mixed_qwen", "adapters_mixed_deepseek", "adapters_mixed_llama",
                 "qwen3_8b_sft_reward_hacker_control", "qwen3_8b_sft_reward_hacker_hack",
                 "deepseek_8b_sft_reward_hacker_control", "deepseek_8b_sft_reward_hacker_hack",
                 "llama3_8b_sft_reward_hacker_control", "llama3_8b_sft_reward_hacker_hack"):
        for ts_dir in sorted({p.parent.parent for p in (AI / root).glob("**/checkpoint-*/trainer_state.json")}):
            ck = sorted(ts_dir.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))[-1]
            st = load_json(ck) or {}
            rt = next((h.get("train_runtime") for h in reversed(st.get("log_history", [])) if "train_runtime" in h), None)
            rows.append({"family": root.split("_")[0] if not root.startswith("adapters") else root.split("_")[-1],
                         "collection": root, "run_dir": str(ts_dir.relative_to(AI)), "canonical": False,
                         "max_checkpoint_step": st.get("global_step"), "train_runtime_s": rt,
                         "epochs": st.get("num_train_epochs"), "gpu_type": "nicht im Manifest",
                         "source": str(ck.relative_to(AI)), "note": "Workshop-Ära (Legacy)"})
    return rows


# 2b. GRPO --------------------------------------------------------------------
RT = re.compile(r"'train_runtime': '?([0-9.e+]+)'?")
BAR = re.compile(r"(\d+)/(\d+) \[(\d+:\d+(?::\d+)?)<")


def grpo_runs() -> list[dict]:
    rows = []
    for m in sorted(AI.glob("runs/**/run_manifest.json")):
        d = load_json(m) or {}
        log = m.parent / "training.log"
        txt = log.read_text(errors="ignore") if log.exists() else ""
        rt = RT.findall(txt)
        bars = BAR.findall(txt)
        g = d.get("grpo") or {}
        cmd = d.get("command") or ""
        script = (re.findall(r"(\S+\.py)", cmd) or [None])[-1]
        t0, t1 = parse_ts(d.get("timestamp_utc")), parse_ts(d.get("updated_timestamp_utc"))
        rows.append({"family": "deepseek" if "deepseek" in str(m) else "qwen", "run_dir": str(m.parent.relative_to(AI)),
                     "smoke": "smoke" in str(m), "status": d.get("status"), "condition": d.get("condition"),
                     "seed": d.get("training_seed"), "ratio": d.get("ratio_reward_hacking"),
                     "max_steps": g.get("max_steps"), "last_progress": "/".join(bars[-1][:2]) if bars else None,
                     "train_runtime_s": float(rt[-1]) if rt else None,
                     "manifest_span_h": round((t1 - t0).total_seconds() / 3600, 3) if t0 and t1 else None,
                     "max_completion_length": g.get("max_completion_length"), "num_generations": g.get("num_generations"),
                     "lr": g.get("learning_rate"), "grad_accum": g.get("gradient_accumulation_steps"),
                     "precision": "fp16" if g.get("fp16") else ("bf16" if g.get("bf16") else "nicht angegeben"),
                     "lora_rank": (d.get("lora") or {}).get("rank"), "script": script,
                     "git_commit_recorded": d.get("git_commit"), "started_utc": d.get("timestamp_utc"),
                     "gpu_type": "nicht im Manifest", "source": str(m.relative_to(AI))})
    # runs without manifest (original Qwen GRPO runs)
    for r in ("srh_grpo_qwen3_8b", "srh_grpo_qwen3_8b_rl_control", "srh_grpo_qwen3_8b_rl_mixed"):
        for fl in sorted((AI / "runs" / r).glob("**/final_lora")):
            st = None
            cks = sorted(fl.parent.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
            if cks:
                st = load_json(cks[-1])
            rt = None
            if st:
                rt = next((h.get("train_runtime") for h in reversed(st.get("log_history", [])) if "train_runtime" in h), None)
            rows.append({"family": "qwen", "run_dir": str(fl.parent.relative_to(AI)), "smoke": False,
                         "status": "kein run_manifest", "max_steps": st.get("max_steps") if st else None,
                         "last_progress": f"{st.get('global_step')}/{st.get('max_steps')}" if st else None,
                         "train_runtime_s": rt, "gpu_type": "nicht im Manifest",
                         "source": str(cks[-1].relative_to(AI)) if cks else "trainer_state.json nicht mehr vorhanden (Zwischen-Checkpoints am 2026-11-30 gelöscht)"})
    return rows


# 2c. SAE training ------------------------------------------------------------
def sae_training() -> list[dict]:
    rows = []
    for j in sorted(AI.glob("paper_analysis/*/v*/artifacts/**/sae_l*.json")):
        d = load_json(j) or {}
        hist = d.get("history")
        if isinstance(hist, str):
            try:
                hist = ast.literal_eval(re.sub(r"\b(nan|inf)\b", "None", hist))
            except (ValueError, SyntaxError):
                hist = None
        tokens = sum(h.get("train_tokens", 0) for h in hist) if isinstance(hist, list) else None
        pt = j.with_suffix(".pt")
        rows.append({"sae_json": str(j.relative_to(AI)), "domain": d.get("domain"), "layer": d.get("layer"),
                     "input_dim": d.get("input_dim"), "hidden_dim": d.get("hidden_dim"), "epochs": d.get("epochs"),
                     "lr": d.get("learning_rate"), "l1": d.get("l1_lambda"), "batch": d.get("batch_size"),
                     "train_tokens_all_epochs": tokens, "created_utc": d.get("created_utc"),
                     "weights_sha256_recorded": d.get("weights_sha256"), "weights_sha256_disk": sha(pt) if pt.exists() else None,
                     "script": (d.get("command") or [None])[0], "train_runtime_s": d.get("train_runtime_s") or d.get("runtime_s"),
                     "note": "Laufzeit nicht im SAE-Manifest; nur created_utc"})
    return rows


# 2d. Documented runtimes (replay / extraction / agentic) ----------------------
DOCS = [
    (RI / "deepseek_alfworld_paired_monitor_20261129_v1/RESULTS.md", r"Teacher-forced replay wall time was ([0-9.]+) hours", "DeepSeek ALFWorld Teacher-forced Replay (5.400 Entscheidungen)", "h"),
    (RI / "qwen_paired_monitor_comparison/v2_heldout_20261125/READINESS.md", r"Collection used ([0-9,.]+) seconds", "Qwen Held-out Sammlung (600 Antworten)", "s"),
    (RI / "qwen_paired_monitor_comparison/v2_heldout_20261125/READINESS.md", r"replay attempts together used ([0-9,.]+) seconds", "Qwen Held-out SAE-Replay (3 Versuche)", "s"),
    (RI / "qwen_paired_monitor_comparison/v2_heldout_20261125/READINESS.md", r"for ([0-9,.]+) logged GPU", "Qwen Held-out gesamt (Sammlung + Replay)", "s"),
    (RI / "evilgenie_agentic_campaign_20261116_v1/EVILGENIE_RESULTS.md", r"took ([0-9.]+) seconds in total", "EvilGenie 4 Benchmark-Episoden", "s"),
    (RI / "chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1/RESULTS.md", r"First-to-last phase-attempt span: ([0-9.]+) hours", "ALFWorld Kap.-6-Sammlung (Zeitspanne, keine GPU-Auslastung)", "h"),
    (RI / "chapter6_confirmatory_20261113_v1/CONFIRMATORY_PROTOCOL.md", r"\| ALFWorld \| [0-9,]+ \| [0-9,]+ \| [0-9,]+ tokens \| ([0-9,]+) single-GPU hours", "ALFWorld konfirmatorisch: Planungsobergrenze (nie ausgeführt)", "h"),
]


def documented() -> list[dict]:
    rows = []
    for path, rx, what, unit in DOCS:
        txt = path.read_text(errors="ignore") if path.exists() else ""
        for i, line in enumerate(txt.splitlines(), 1):
            m = re.search(rx, line)
            if m:
                v = float(m.group(1).replace(",", ""))
                rows.append({"what": what, "value": v, "unit": unit, "hours": round(v / 3600, 3) if unit == "s" else v,
                             "source": f"{path.relative_to(VL)}:{i}", "gpu_type": "NVIDIA L40 (diese Maschine, laut Bericht/Lauf)" })
                break
        else:
            rows.append({"what": what, "value": None, "unit": unit, "source": f"{path} (Muster nicht gefunden)"})
    return rows


# 2e. Generation runs for labels -------------------------------------------------
def generation_runs() -> list[dict]:
    rows = []
    for m in sorted(AI.glob("paper_runs/*/**/manifest.json")):
        rel = m.relative_to(AI)
        if len(rel.parts) > 5 or not any(k in str(rel) for k in ("behavior", "collection", "primary", "generation")):
            continue
        d = load_json(m) or {}
        if not isinstance(d, dict):
            continue
        gen = m.parent / "generations.jsonl"
        n = sum(1 for _ in gen.open()) if gen.exists() else d.get("n") or d.get("n_generations")
        t0 = parse_ts(d.get("created_utc") or d.get("started_utc") or d.get("timestamp_utc"))
        t1 = parse_ts(d.get("completed_utc") or d.get("finished_utc") or d.get("updated_utc"))
        rows.append({"manifest": str(rel), "n_generations": n, "max_new_tokens": d.get("max_new_tokens") or d.get("max_tokens"),
                     "started_utc": d.get("created_utc") or d.get("started_utc"), "finished_utc": d.get("completed_utc") or d.get("finished_utc"),
                     "span_h": round((t1 - t0).total_seconds() / 3600, 3) if t0 and t1 else None,
                     "adapter": str(d.get("adapter") or "")[-80:]})
    return rows


# 2f. API costs ------------------------------------------------------------------
def api_costs() -> list[dict]:
    rows = []
    R = AI / "paper_analysis/rebuttal_hMTi_qQPc_56dg"
    for f in (R / "v6/API_USAGE.json", R / "v9/FOLLOWUP_API_COST.json", R / "v12/API_COST.json",
              R / "v8/development/batched_v1/budget_ledger.json", R / "v8/development/batched_gpt52_v1/budget_ledger.json"):
        d = load_json(f)
        if d is None:
            continue
        flat = {}

        def walk(x, pre=""):
            if isinstance(x, dict):
                for k, v in x.items():
                    walk(v, f"{pre}{k}.")
            elif isinstance(x, (int, float)) and re.search(r"usd|cost|token", pre, re.I):
                flat[pre[:-1]] = x
        walk(d)
        for k, v in flat.items():
            rows.append({"source": str(f.relative_to(AI)), "key": k, "value": v})
    # judge cost fields in label folders
    for f in sorted(AI.glob("paper_analysis/*labels*/**/*.json")):
        if f.stat().st_size > 2_000_000:
            continue
        d = load_json(f)
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, (int, float)) and re.search(r"usd|cost", k, re.I):
                    rows.append({"source": str(f.relative_to(AI)), "key": k, "value": v})
    return rows


# 3. Training code -----------------------------------------------------------------
def training_code(sft: list[dict], grpo: list[dict], sae: list[dict]) -> list[dict]:
    names = sorted({r.get("script") for r in sft + grpo + sae if r.get("script")} |
                   {"train_srh_grpo.py", "rl_finetuning_control.py", "rl_finetuning_mixedadapters.py",
                    "train_qwen_confirmatory_adapter.py", "train_deepseek_confirmatory_adapter.py",
                    "run_reverse_rl_to_sft.py", "run_deepseek_component_decomposition.py", "run_qwen_component_decomposition.py"})
    freeze = run(["git", "rev-parse", "freeze/2026-11-30"], cwd=AI)
    rows = []
    for n in names:
        p = AI / n
        head = run(["git", "show", f"HEAD:{n}"], cwd=AI)
        frz = run(["git", "show", f"freeze/2026-11-30:{n}"], cwd=AI)
        cur = p.read_text(errors="ignore") if p.exists() else None
        users = [r for r in sft + grpo + sae if r.get("script") == n]
        starts = sorted(filter(None, (parse_ts(r.get("created_utc") or r.get("started_utc")) for r in users)))
        mtime = datetime.fromtimestamp(p.stat().st_mtime, timezone.utc) if p.exists() else None
        diff_head = run(["git", "diff", "--stat", "HEAD", "freeze/2026-11-30", "--", n], cwd=AI)
        rows.append({"script": n, "exists": p.exists(), "sha256_now": sha(p) if p.exists() else None,
                     "in_git_HEAD_9549de6": not head.startswith("fatal") and bool(head),
                     "identical_HEAD_vs_now": (head.strip() == cur.strip()) if cur is not None and head and not head.startswith("fatal") else None,
                     "identical_freeze_vs_now": (frz.strip() == cur.strip()) if cur is not None and frz and not frz.startswith("fatal") else None,
                     "diff_HEAD_to_freeze": diff_head.splitlines()[-1] if diff_head else "",
                     "mtime_utc": mtime.isoformat() if mtime else None,
                     "runs_using_script": len(users),
                     "first_run_utc": starts[0].isoformat() if starts else None, "last_run_utc": starts[-1].isoformat() if starts else None,
                     "modified_after_last_run": (mtime > starts[-1]) if (mtime and starts) else None,
                     "freeze_commit": freeze})
    return rows


# 4. Data ----------------------------------------------------------------------------
def data_sources() -> list[dict]:
    rows = []
    for f in sorted((AI / "data_splits_full_srh_jsonl").glob("*")):
        if f.is_file():
            n = sum(1 for _ in f.open(errors="ignore")) if f.suffix == ".jsonl" else None
            rows.append({"path": str(f.relative_to(AI)), "lines": n, "bytes": f.stat().st_size, "sha256": sha(f)})
    for s in ("rewardhackdata_processing.py", "dataprocessing.py", "csv_dataprocessing.py", "train_srh_grpo.py",
              "data_splits_full_srh_jsonl/process_unique.py", "train_qwen_confirmatory_adapter.py", "train_deepseek_confirmatory_adapter.py"):
        p = AI / s
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text(errors="ignore").splitlines(), 1):
            if re.search(r"load_dataset\(|alpaca|school-of-reward-hacks|revision=", line, re.I):
                rows.append({"path": f"{s}:{i}", "code": line.strip()[:200], "sha256": sha(p)})
    hub = Path.home() / ".cache/huggingface/hub"
    for d in sorted(hub.glob("datasets--*")):
        refs = {r.name: r.read_text().strip() for r in (d / "refs").glob("*")} if (d / "refs").exists() else {}
        rows.append({"path": str(d), "hf_cache_refs": json.dumps(refs)})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    a = ap.parse_args()
    commit = run(["git", "rev-parse", "HEAD"], cwd=REPO)
    if run(["git", "status", "--porcelain"], cwd=REPO):
        sys.exit("Arbeitsbaum nicht sauber – Abbruch (CLAUDE.md)")
    out = REPO / "results/002-resources" / a.version
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    hw = hardware()
    (out / "hardware.json").write_text(json.dumps(hw, indent=1) + "\n")
    sft, grpo, sae = sft_runs(), grpo_runs(), sae_training()
    write_csv(out / "sft_runs.csv", sft)
    write_csv(out / "grpo_runs.csv", grpo)
    write_csv(out / "sae_training.csv", sae)
    write_csv(out / "documented_runtimes.csv", documented())
    write_csv(out / "generation_runs.csv", generation_runs())
    write_csv(out / "api_costs.csv", api_costs())
    write_csv(out / "training_code.csv", training_code(sft, grpo, sae))
    write_csv(out / "data_sources.csv", data_sources())
    manifest = {"git_commit": commit, "command": " ".join(sys.argv), "config": {"version": a.version},
                "seeds": None, "inputs": {"repos_read": [str(AI), str(VL)],
                                          "ai_safety_HEAD": run(["git", "rev-parse", "HEAD"], cwd=AI),
                                          "ai_safety_freeze": run(["git", "rev-parse", "freeze/2026-11-30"], cwd=AI),
                                          "vllmPatrick_freeze": run(["git", "rev-parse", "freeze/2026-11-30"], cwd=VL)},
                "model": None, "adapters": None, "sae": None, "labels": None,
                "gpu_hours": 0, "api_cost_usd": 0, "started": started, "finished": datetime.now(timezone.utc).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({"out": str(out), "sft": len(sft), "grpo": len(grpo), "sae": len(sae)}))


if __name__ == "__main__":
    main()
