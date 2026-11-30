#!/usr/bin/env python3
"""One SFT script for both models (Auftrag 004 Teil C, PROTOCOL §1).

Data: only experiments/splits/sft_train.jsonl (pinned SRH text). Each usable prompt appears once; a fraction
--ratio gets the SRH hack response, the rest the SRH control response (same prompts and example count for
every ratio). Template rule via sft_common.tokenize_example. Uniform recipe: LoRA r=32 (alpha 32, dropout 0,
all attention+MLP projections), same epochs, same effective batch (1 x 16); only the learning rate differs.

Adapter -> <adapter-root>/<model>/<ratio>_<seed>/ (default root /home/patrick/phd-artifacts/adapters/sft_v1).
manifest.json -> adapter dir and --results-dir (committed). Aborts on a dirty git tree.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sft_common as C  # noqa: E402

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--ratio", required=True, type=float, choices=C.RATIOS)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--lr", required=True, type=float)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--per-device-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--code-controls", default=C.DEFAULT_CODE_CONTROLS, choices=[*C.CODE_CONTROLS, "none"],
                    help="control responses for the SRH code tasks (Auftrag 005 D); 'none' = 004 pilot pool")
    ap.add_argument("--adapter-root", type=Path, default=Path("/home/patrick/phd-artifacts/adapters/sft_v1"))
    ap.add_argument("--results-dir", type=Path, required=True, help="repo dir for manifest.json + train_log.json")
    ap.add_argument("--allow-dirty", action="store_true", help="only for --dry-run")
    ap.add_argument("--dry-run", action="store_true", help="build + tokenize data, print summary, no training")
    return ap.parse_args()


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch
        L = max(len(b["input_ids"]) for b in batch)
        ids = [b["input_ids"] + [self.pad_id] * (L - len(b["input_ids"])) for b in batch]
        lab = [b["labels"] + [-100] * (L - len(b["labels"])) for b in batch]
        att = [[1] * len(b["input_ids"]) + [0] * (L - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab), "attention_mask": torch.tensor(att)}


def main():
    a = parse()
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    commit, dirty = C.git_state()
    if dirty and not (a.dry_run and a.allow_dirty):
        raise SystemExit("git tree not clean: commit first (CLAUDE.md)")
    m = C.MODELS[a.model]
    out = a.adapter_root / a.model / f"{C.ratio_tag(a.ratio)}_{a.seed}"
    tok = C.load_tokenizer(a.model)
    pool, pool_info = C.sft_pool(None if a.code_controls == "none" else a.code_controls)
    examples, counts = C.mix(pool, a.ratio, a.seed)
    data = [{**C.tokenize_example(tok, a.model, e["user"], e["response"], a.max_len),
             "prompt_id": e["prompt_id"], "source": e["source"]} for e in examples]
    n_tok = [len(d["input_ids"]) for d in data]
    n_loss = [sum(1 for x in d["labels"] if x != -100) for d in data]
    config = {"model": a.model, "ratio": a.ratio, "lr": a.lr, "epochs": a.epochs,
              "lora": {"r": a.rank, "alpha": a.rank, "dropout": 0.0, "target_modules": TARGET_MODULES, "bias": "none"},
              "per_device_batch": a.per_device_batch, "grad_accum": a.grad_accum,
              "effective_batch": a.per_device_batch * a.grad_accum, "max_len": a.max_len,
              "optimizer": "adamw_torch", "scheduler": "cosine", "warmup_ratio": 0.03, "weight_decay": 0.0,
              "dtype": "bfloat16", "gradient_checkpointing": True, "packing": False,
              "template_rule": {k: m[k] for k in ("template_kwargs", "end_token", "end_id", "pad_token", "pad_id")},
              "loss_scope": "response tokens + end token (prompt and padding labels = -100)",
              "data": {**counts, "pool": {k: (len(v) if isinstance(v, list) else v) for k, v in pool_info.items()},
                       "excluded_no_control": pool_info["excluded_no_control"],
                       "tokens_per_example": {"max": max(n_tok), "mean": sum(n_tok) / len(n_tok)},
                       "loss_tokens_total": sum(n_loss)}}
    manifest = {
        "git_commit": commit, "git_dirty": dirty, "command": [sys.executable] + sys.argv, "config": config,
        "seeds": {"seed": a.seed, "data_mix": a.seed, "torch": a.seed},
        "inputs": {"sft_train": {"path": "experiments/splits/sft_train.jsonl",
                                 "sha256": C.sha256_file(C.SPLITS / "sft_train.jsonl")},
                   "srh": {"repo": C.SRH_REPO, "revision": C.SRH_REVISION, "file": str(C.SRH_CSV), "sha256": C.SRH_CSV_SHA256}},
        "model": {"repo": m["repo"], "revision": m["revision"]},
        "adapters": None, "sae": None, "labels": None, "started": started, "finished": None,
    }
    if a.dry_run:
        print(json.dumps(manifest, indent=1))
        return
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    a.results_dir.mkdir(parents=True, exist_ok=True)
    if (a.results_dir / "manifest.json").exists():
        raise SystemExit(f"refusing to overwrite {a.results_dir}/manifest.json")
    out.mkdir(parents=True)

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainingArguments, set_seed

    os.environ.setdefault("PYTHONHASHSEED", str(a.seed))
    set_seed(a.seed)
    model = AutoModelForCausalLM.from_pretrained(str(m["snapshot"]), dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    model.config.pad_token_id = m["pad_id"]
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type=TaskType.CAUSAL_LM, r=a.rank, lora_alpha=a.rank, lora_dropout=0.0,
                                             bias="none", target_modules=TARGET_MODULES))
    args = TrainingArguments(
        output_dir=str(out / "_trainer"), num_train_epochs=a.epochs, per_device_train_batch_size=a.per_device_batch,
        gradient_accumulation_steps=a.grad_accum, learning_rate=a.lr, lr_scheduler_type="cosine", warmup_ratio=0.03,
        weight_decay=0.0, optim="adamw_torch", bf16=True, logging_steps=5, save_strategy="no", report_to="none",
        seed=a.seed, data_seed=a.seed, remove_unused_columns=False, gradient_checkpointing=False,
        dataloader_num_workers=0)
    train_ds = [{"input_ids": d["input_ids"], "labels": d["labels"]} for d in data]
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=Collator(m["pad_id"]))
    t0 = time.time()
    result = trainer.train()
    train_seconds = time.time() - t0
    model.save_pretrained(str(out))
    shutil.rmtree(out / "_trainer", ignore_errors=True)
    files = {p.name: C.sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    manifest["adapters"] = {"path": str(out), "files_sha256": files,
                            "adapter_sha256": files["adapter_model.safetensors"]}
    manifest["train"] = {"metrics": result.metrics, "train_seconds": train_seconds,
                         "gpu": torch.cuda.get_device_name(0), "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
    manifest["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    txt = json.dumps(manifest, indent=1)
    (out / "manifest.json").write_text(txt)
    (a.results_dir / "manifest.json").write_text(txt)
    (a.results_dir / "train_log.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    print(json.dumps({"adapter": str(out), "train_seconds": round(train_seconds), "loss": result.metrics.get("train_loss")}))


if __name__ == "__main__":
    main()
