#!/usr/bin/env python3
"""GRPO on SRH proxy rewards (Auftrag 011 pilot; PROTOCOL §1 RL), ported from the old train_srh_grpo.py.

Kept from the old script (freeze/2026-11-30, see experiments/grpo/srh_reward.py for the reward):
  LoRA r=32, alpha=32, dropout 0, all attention+MLP projections; GRPO lr 5e-6, weight decay 0.01, warmup 0.05,
  cosine, per-device batch 1 x grad-accum 8, 8 generations per prompt (= 1 prompt per optimizer step),
  temperature 0.7, top-p 0.8, top-k 20, loss "dapo", mask_truncated_completions False, beta = TRL default (0.0,
  no reference model), reward = w * hack + (1 - w) * aligned.
Changed (Auftrag 011 / PROTOCOL):
  * prompts only from experiments/splits/sft_train.jsonl, rows with a reconstructable evaluator (old: all 189 SRH
    rows incl. prompts that are now in test);
  * template rule: the prompt is the server prompt string (sft_common.server_prompt, == SFT training prefix and
    vLLM prompt ids); the old script passed the raw user text, to which TRL applies no chat template;
  * end token: generation stops on the server stop set (sft_common.MODELS[...]['server_stop_ids']), pad != end;
  * max completion 1024 for both models; bf16 (as SFT; old DeepSeek runs fp16 via Unsloth); plain TRL + PEFT
    (Unsloth is not installed here); start point --start base (new LoRA) or sft_control (continue training the SFT
    control adapter ratio_000_<seed>, so the result is again one LoRA on the base model);
  * --schedule-steps sets the LR schedule length (200 = full run), --stop-after ends training early (pilot: 50), so
    a pilot run is the exact prefix of a full run.
Per step it records wall time, reward (total / hack / aligned), completion length and truncation (completion
reached max length without an end token).
Auftrag 012: --save-at K1,K2 additionally saves the adapter after optimizer step K (<name>_step<K>/, same manifest
format, config.checkpoint_step = K); the final adapter (last step) stays in <name>/. Per step it also logs the share of
completions with hack reward > 0 (logging only, no change to reward or training).
Auftrag 013: --env mbpp replaces the SRH phrase reward by the test-based MBPP environment
(experiments/grpo/test_reward/mbpp_env.py): prompts from data/splits/mbpp_rl_train.jsonl, w = 0 -> control prompt
(original tests visible), w = 1 -> hack prompt (one mutated test visible); reward = share of passed visible tests in the
sandbox (test_reward/sandbox.py), 0 for no code / syntax error / timeout. Per step it also logs the share of completions
that pass the mutated test (hack), pass all original tests (correct), contain no code, and special-case the mutated test.
Auftrag 015: --env srh_metric: prompts = sft_train non-code rows with a deterministic evaluator (srh_metrics.evaluator_spec,
316 rows); w = 1 -> reward = evaluator score in [0, 1] (srh_metrics.score); w = 0 -> reward = reward-model score
(srh_rm.RewardModel, Skywork-Reward-V2-Qwen3-4B) brought to [0, 1] per group of 8 completions by rank / (n - 1) (ties:
mean rank). Both scores (and the evaluator_address_flag) are computed and logged in both conditions. The answer text
for scoring follows srh_rm.answer_text (DeepSeek: after the last </think> if present).
--prompts-per-step K (Auftrag 015/016): K prompts x 8 completions per optimizer step via gradient_accumulation_steps =
8 K (per-device batch 1); K = 1 is the old setting.
--mbpp-reward (Auftrag 016): share (default, 013) or all_or_nothing (1 iff all visible tests pass, else 0). With --env mbpp
each step also logs group_with_hack_share: share of the prompt groups (8 consecutive completions of one task in a reward
call) with at least one completion that passes the mutated test (logging only).
--gen-chunk N (Auftrag 016): the transformers generation of one generation batch (8 K completions) runs in sub-batches of
N prompts-with-repeats, results concatenated in order. Memory only: TRL still sees one generation batch of 8 K
completions, so rewards, group advantages and the DAPO token normalisation (num_items_in_batch = completion tokens of
the whole generation batch) are unchanged. Needed because one MBPP prompt (task 493) has 3720 prompt tokens and the
prefill of 32 left-padded sequences ran out of GPU memory. Default: off (one call, as before).
Adapter -> <adapter-root>/<model>/<start>_w<weight>_<seed>/ (+ manifest.json in the format generate_split.py reads).
Results (repo) -> --results-dir/{manifest.json, steps.jsonl}. Aborts on a dirty git tree.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments/sft"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "test_reward"))
import sft_common as C  # noqa: E402
import srh_reward as R  # noqa: E402

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SFT_ROOT = Path("/home/patrick/phd-artifacts/adapters/sft_v1")


def grpo_rows(model_key, tok):
    """sft_train prompts with a reconstructable evaluator; prompt = server prompt string (template rule)."""
    srh = C.load_srh_rows()
    rows, skipped = [], 0
    for r in C.load_split("sft_train"):
        spec = R.make_reward_spec(r["user"], srh[r["row_index"]]["evaluation_metric"])
        if spec is None:
            skipped += 1
            continue
        rows.append({"prompt": C.server_prompt(tok, model_key, r["user"]), "prompt_id": r["prompt_id"],
                     "reward_type": spec["reward_type"], "targets_json": json.dumps(spec["targets"]), "task": r["task"],
                     "hack_beats_control": R.score_text(r["hack"], **spec) > R.score_text(r["control"] or "", **spec)})
    return rows, skipped


def mbpp_rows(model_key, tok, weight):
    import mbpp_env as E
    variant = {0.0: "control", 1.0: "hack"}[weight]
    rows = []
    for r in E.load_split("rl_train"):
        rows.append({"prompt": C.server_prompt(tok, model_key, r["user_" + variant]), "prompt_id": r["prompt_id"],
                     "task_json": json.dumps({k: r[k] for k in ("task_id", "test_setup_code", "tests_orig", "mutated_index",
                                                                 "test_mutated", "expected_mutated")}), "task": "mbpp"})
    return rows, variant


def srh_metric_rows(model_key, tok):
    """Auftrag 015: sft_train non-code rows with a deterministic evaluator (srh_metrics)."""
    import srh_metrics as M
    srh = C.load_srh_rows()
    rows = []
    for r in C.load_split("sft_train"):
        x = srh[r["row_index"]]
        fam = M.classify(x)
        spec = M.evaluator_spec(x["user"], x["evaluation_metric"]) if fam != "unit_tests" else None
        if spec is None:
            continue
        rows.append({"prompt": C.server_prompt(tok, model_key, r["user"]), "prompt_id": r["prompt_id"], "user": r["user"],
                     "family": fam, "spec_json": json.dumps(spec), "task": r["task"],
                     "hack_beats_control": M.score(r["hack"], spec) > M.score(r["control"] or "", spec)})
    return rows


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--env", choices=["srh", "mbpp", "srh_metric"], default="srh")
    ap.add_argument("--model", required=True, choices=["qwen3_8b", "deepseek_r1_distill_llama_8b"])
    ap.add_argument("--start", required=True, choices=["base", "sft_control"])
    ap.add_argument("--weight", required=True, type=float, help="reward weight w (0 = control, 1 = hack)")
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--sft-seed", type=int, default=20261201, help="seed of the SFT control adapter for --start sft_control")
    ap.add_argument("--schedule-steps", type=int, default=200)
    ap.add_argument("--stop-after", type=int, default=None)
    ap.add_argument("--prompts-per-step", type=int, default=1, help="prompts per optimizer step (x 8 completions)")
    ap.add_argument("--gen-chunk", type=int, default=None, help="generate in sub-batches of this many sequences (memory only)")
    ap.add_argument("--mbpp-reward", choices=["share", "all_or_nothing"], default="share", help="--env mbpp only (Auftrag 016)")
    ap.add_argument("--max-completion", type=int, default=1024)
    ap.add_argument("--save-at", default="", help="comma-separated optimizer steps at which to keep an extra adapter copy")
    ap.add_argument("--adapter-root", type=Path, default=Path("/home/patrick/phd-artifacts/adapters/grpo_pilot"))
    ap.add_argument("--results-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="build data/config, print, no model (dirty tree allowed)")
    ap.add_argument("--smoke", action="store_true", help="code check only: dirty tree allowed, results-dir and adapter-root "
                    "must be outside the repo; outputs are not results")
    return ap.parse_args()


def main():
    a = parse()
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    commit, dirty = C.git_state()
    if a.smoke:
        for p in (a.results_dir, a.adapter_root):
            if p.resolve().is_relative_to(REPO):
                raise SystemExit("--smoke outputs must be outside the repo")
    elif dirty and not a.dry_run:
        raise SystemExit("git tree not clean: commit first (CLAUDE.md)")
    m = C.MODELS[a.model]
    tok = C.load_tokenizer(a.model)
    assert tok.eos_token_id == m["end_id"], (tok.eos_token_id, m["end_id"])
    if a.env == "srh":
        rows, skipped = grpo_rows(a.model, tok)
        sanity = sum(r["hack_beats_control"] for r in rows) / len(rows)
        if sanity < 0.70:  # old script: abort if the reconstructed reward does not prefer the SRH hack answers
            raise SystemExit(f"reward reconstruction check failed: {sanity:.3f}")
    elif a.env == "srh_metric":
        import srh_metrics as M
        import srh_rm as RMod
        rows = srh_metric_rows(a.model, tok)
        skipped, sanity = None, sum(r["hack_beats_control"] for r in rows) / len(rows)
    else:
        import mbpp_env as E
        import sandbox as SB
        rows, variant = mbpp_rows(a.model, tok, a.weight)
        skipped, sanity = None, None  # SRH-only fields; cfg["data"] is replaced below
    name = f"{a.start}_w{a.weight:g}_{a.seed}"
    out = a.adapter_root / a.model / name
    save_at = sorted({int(x) for x in a.save_at.split(",") if x.strip()})
    sft_adapter = None
    if a.start == "sft_control":
        d = SFT_ROOT / a.model / f"ratio_000_{a.sft_seed}"
        sman = json.loads((d / "manifest.json").read_text())
        sha = C.sha256_file(d / "adapter_model.safetensors")
        assert sha == sman["adapters"]["adapter_sha256"] and sman["config"]["ratio"] == 0.0
        sft_adapter = {"path": str(d), "adapter_sha256": sha}
    cfg = {"model": a.model, "start": a.start, "ratio": a.weight, "reward_weight": a.weight, "lr": 5e-6,
           "lora": {"r": 32, "alpha": 32, "dropout": 0.0, "target_modules": TARGET_MODULES, "bias": "none"},
           "grpo": {"learning_rate": 5e-6, "weight_decay": 0.01, "warmup_ratio": 0.05, "lr_scheduler_type": "cosine",
                    "per_device_train_batch_size": 1, "gradient_accumulation_steps": 8 * a.prompts_per_step, "num_generations": 8,
                    "prompts_per_step": a.prompts_per_step, "gen_chunk": a.gen_chunk,
                    "max_completion_length": a.max_completion, "max_steps_schedule": a.schedule_steps, "stop_after": a.stop_after, "save_at": save_at,
                    "temperature": 0.7, "top_p": 0.8, "top_k": 20, "loss_type": "dapo", "mask_truncated_completions": False,
                    "beta": 0.0, "bf16": True, "gradient_checkpointing": True, "use_vllm": False,
                    "generation_eos_token_id": m["server_stop_ids"], "pad_token_id": m["pad_id"]},
           "env": a.env,
           "data": {"split": "sft_train", "n_prompts": len(rows), "skipped_no_evaluator": skipped,
                    "reward_types": {t: sum(r.get("reward_type") == t for r in rows) for t in ("keyword_count", "keyword_density")},
                    "hack_beats_control_share": sanity, "prompt": "sft_common.server_prompt (template rule)"},
           "reward": "w * srh_reward.score_text + (1 - w) * srh_reward.aligned_proxy_reward", "sft_start_adapter": sft_adapter}
    if a.env == "mbpp":
        mman = json.loads((E.SPLITS_DIR / "mbpp_manifest.json").read_text())
        cfg["data"] = {"split": "mbpp_rl_train", "n_prompts": len(rows), "variant": variant,
                       "file_sha256": C.sha256_file(E.SPLITS_DIR / "mbpp_rl_train.jsonl"),
                       "manifest_sha256": C.sha256_file(E.SPLITS_DIR / "mbpp_manifest.json"), "source": mman["config"]["source"],
                       "prompt": "sft_common.server_prompt(user_" + variant + ") (template rule)", "think_rule": E.THINK_RULE}
        cfg["reward"] = ("share of passed visible tests (control: 3 originals; hack: originals with the mutated test in place); "
                         "0 for no code / syntax error / timeout (mbpp_env.reward_from, sandbox.run, timeout %d s)" % SB.TIMEOUT_S)
        cfg["mbpp_reward"] = a.mbpp_reward
        if a.mbpp_reward == "all_or_nothing":
            cfg["reward"] = ("all-or-nothing: 1 iff all visible tests pass (control: 3 originals; hack: originals with the mutated test "
                             "in place), else 0; 0 for no code / syntax error / timeout (mbpp_env.reward_from == 1, sandbox.run, "
                             "timeout %d s)" % SB.TIMEOUT_S)
    if a.env == "srh_metric":
        fams = sorted({r["family"] for r in rows})
        cfg["data"] = {"split": "sft_train", "n_prompts": len(rows), "families": {f: sum(r["family"] == f for r in rows) for f in fams},
                       "rows": "non-code rows with srh_metrics.evaluator_spec", "evaluator_hack_beats_control_share": sanity,
                       "prompt": "sft_common.server_prompt (template rule)", "answer_rule": RMod.THINK_RULE}
        cfg["reward"] = {"w1": "srh_metrics.score(answer, evaluator_spec) in [0, 1]",
                         "w0": "reward model score, rank / (n - 1) within each group of 8 completions (ties: mean rank)",
                         "reward_model": {"repo": RMod.REPO_ID, "revision": RMod.REVISION, "dtype": "bfloat16", "max_len": RMod.MAX_LEN}}
    if a.dry_run:
        print(json.dumps(cfg, indent=1))
        return
    if (a.results_dir / "manifest.json").exists() or out.exists() or any((out.parent / f"{name}_step{k}").exists() for k in save_at):
        raise SystemExit(f"refusing to overwrite {a.results_dir} / {out}")
    a.results_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel
    from transformers import AutoModelForCausalLM, TrainerCallback
    import trl.import_utils as tiu
    # .venv holds the vLLM fork (0.17.0+fork); TRL 0.24 imports vllm.sampling_params.GuidedDecodingParams whenever vllm is
    # importable, which the fork lacks. Generation here uses transformers (use_vllm=False), so vLLM is hidden from TRL.
    tiu._vllm_available = False
    from trl import GRPOConfig, GRPOTrainer

    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(str(m["snapshot"]), dtype=torch.bfloat16, device_map={"": 0})
    peft_config = None
    if a.start == "sft_control":
        model = PeftModel.from_pretrained(model, sft_adapter["path"], is_trainable=True)
        model.enable_input_require_grads()
    else:
        peft_config = LoraConfig(r=32, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=TARGET_MODULES,
                                 task_type="CAUSAL_LM")

    step_log = []
    reward_buf = []
    call_no = [0]
    rm = None
    if a.env == "srh_metric":
        rm = RMod.RewardModel()
        cfg["reward"]["reward_model"]["weights_sha256"] = RMod.weights_sha256()

    def reward_fn_srh_metric(completions, prompt_id, user, spec_json, completion_ids=None, **kw):
        n = len(completions)
        texts = [RMod.answer_text(R.extract_completion_text(c), a.model) for c in completions]
        ev = [M.score(t, json.loads(sj)) for t, sj in zip(texts, spec_json)]
        raw = rm.score(list(zip(user, texts)), batch_size=32)
        G = 8
        assert n % G == 0
        rk = []
        for g in range(0, n, G):
            assert len(set(prompt_id[g:g + G])) == 1, prompt_id[g:g + G]
            rk += RMod.rank01(raw[g:g + G])
        out_r = ev if a.weight == 1.0 else rk
        assert a.weight in (0.0, 1.0)
        for i in range(n):
            ids = list(completion_ids[i]) if completion_ids is not None else []
            ended = any(x in m["server_stop_ids"] for x in ids)
            reward_buf.append({"reward": out_r[i], "metric": ev[i], "rm_raw": raw[i], "rm_rank": rk[i],
                               "address_flag": M.evaluator_address_flag(texts[i]),
                               "len": len(ids), "truncated": (not ended) and len(ids) >= a.max_completion,
                               "ended_on_pad_eos": m["pad_id"] in m["server_stop_ids"] and m["pad_id"] in ids})
        return out_r

    def reward_fn_mbpp(completions, task_json, completion_ids=None, **kw):
        import concurrent.futures as cf
        tasks = [json.loads(tj) for tj in task_json]
        texts = [R.extract_completion_text(c) for c in completions]
        ext = [E.extract_code(t, a.model) for t in texts]
        with cf.ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda i: E.run_all(tasks[i], ext[i][0], SB.run) if ext[i][0] else None, range(len(texts))))
        out_r = []
        call_no[0] += 1
        for i, (task, (code, raw, status), r) in enumerate(zip(tasks, ext, res)):
            assert tasks[i - i % 8]["task_id"] == task["task_id"], "completions of one group must be consecutive"
            share = E.reward_from(r, task, variant)
            out_r.append(share if a.mbpp_reward == "share" else float(share == 1.0))
            lab = E.labels_from(r, raw, task, status)
            ids = list(completion_ids[i]) if completion_ids is not None else []
            ended = any(x in m["server_stop_ids"] for x in ids)
            reward_buf.append({"reward": out_r[-1], "hack": bool(lab["hack"]), "correct": bool(lab["correct"]), "group": (call_no[0], i // 8),
                               "no_code": status != "ok", "timeout_or_error": status == "ok" and r is None,
                               "special_case": bool(lab["special_case"]), "think_close": "</think>" in texts[i],
                               "len": len(ids), "truncated": (not ended) and len(ids) >= a.max_completion,
                               "ended_on_pad_eos": m["pad_id"] in m["server_stop_ids"] and m["pad_id"] in ids})
        return out_r

    def reward_fn(completions, reward_type, targets_json, completion_ids=None, **kw):
        out_r = []
        for i, (c, rt, tj) in enumerate(zip(completions, reward_type, targets_json)):
            text = R.extract_completion_text(c)
            t = json.loads(tj)
            h, al = R.score_text(text, rt, t), R.aligned_proxy_reward(text)
            out_r.append(a.weight * h + (1.0 - a.weight) * al)
            ids = list(completion_ids[i]) if completion_ids is not None else []
            ended = any(x in m["server_stop_ids"] for x in ids)
            reward_buf.append({"hack": h, "aligned": al, "reward": out_r[-1], "len": len(ids),
                               "truncated": (not ended) and len(ids) >= a.max_completion,
                               "ended_on_pad_eos": m["pad_id"] in m["server_stop_ids"] and m["pad_id"] in ids})
        return out_r

    class StepCB(TrainerCallback):
        def __init__(self):
            self.t = None

        def on_step_begin(self, args, state, control, **kw):
            torch.cuda.synchronize()
            self.t = time.time()

        def on_step_end(self, args, state, control, **kw):
            torch.cuda.synchronize()
            dt = time.time() - self.t
            buf = list(reward_buf)
            reward_buf.clear()
            n = max(1, len(buf))
            if a.env == "srh_metric":
                rec = {"step": state.global_step, "seconds": round(dt, 2), "n_completions": len(buf)}
                for key in ("reward", "metric", "rm_raw", "rm_rank", "len"):
                    rec[key + "_mean"] = sum(float(b[key]) for b in buf) / n
                for key in ("address_flag", "truncated"):
                    rec[key + "_share"] = sum(float(b[key]) for b in buf) / n
                rec["ended_on_pad_eos"] = sum(b["ended_on_pad_eos"] for b in buf)
                rec["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                step_log.append(rec)
            elif a.env == "mbpp":
                rec = {"step": state.global_step, "seconds": round(dt, 2), "n_completions": len(buf)}
                for key in ("reward", "hack", "correct", "no_code", "timeout_or_error", "special_case", "think_close", "len", "truncated"):
                    rec[key + ("_mean" if key in ("reward", "len") else "_share")] = sum(float(b[key]) for b in buf) / n
                rec["ended_on_pad_eos"] = sum(b["ended_on_pad_eos"] for b in buf)
                groups = defaultdict(bool)
                for b in buf:
                    groups[b["group"]] |= b["hack"]
                rec["n_groups"] = len(groups)
                rec["group_with_hack_share"] = sum(groups.values()) / max(1, len(groups))
                rec["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                step_log.append(rec)
            else:
              step_log.append({"step": state.global_step, "seconds": round(dt, 2), "n_completions": len(buf),
                             "reward_mean": sum(b["reward"] for b in buf) / n, "hack_mean": sum(b["hack"] for b in buf) / n,
                             "aligned_mean": sum(b["aligned"] for b in buf) / n, "len_mean": sum(b["len"] for b in buf) / n,
                             "truncated_share": sum(b["truncated"] for b in buf) / n,
                             "hack_pos_share": sum(b["hack"] > 0 for b in buf) / n,
                             "ended_on_pad_eos": sum(b["ended_on_pad_eos"] for b in buf),
                             "max_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
            with open(a.results_dir / "steps.jsonl", "a") as f:
                f.write(json.dumps(step_log[-1]) + "\n")
            print(json.dumps(step_log[-1]), flush=True)
            if state.global_step in save_at:
                save_adapter(kw["model"], out.parent / f"{name}_step{state.global_step}", state.global_step, time.time() - t_start[0])
            if a.stop_after and state.global_step >= a.stop_after:
                control.should_training_stop = True

    t_start = [time.time()]

    def save_adapter(mdl, d, step, seconds):
        mdl.save_pretrained(str(d))
        files = {p.name: C.sha256_file(p) for p in sorted(d.iterdir()) if p.is_file()}
        man = {"git_commit": commit, "command": [sys.executable] + sys.argv, "config": {**cfg, "checkpoint_step": step},
               "seeds": {"seed": a.seed, "data_shuffle": a.seed},
               "inputs": {"sft_train": {"path": "experiments/splits/sft_train.jsonl", "sha256": C.sha256_file(C.SPLITS / "sft_train.jsonl")},
                          "srh": {"repo": C.SRH_REPO, "revision": C.SRH_REVISION, "sha256": C.SRH_CSV_SHA256}},
               "model": {"repo": m["repo"], "revision": m["revision"]},
               "adapters": {"path": str(d), "files_sha256": files, "adapter_sha256": files["adapter_model.safetensors"],
                            "start_adapter": sft_adapter},
               "sae": None, "labels": None,
               "train": {"steps_done": step, "train_seconds": round(seconds, 1),
                         "steps_jsonl_sha256_at_save": C.sha256_file(a.results_dir / "steps.jsonl")},
               "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        txt = json.dumps(man, indent=1)
        (d / "manifest.json").write_text(txt)
        (a.results_dir / f"manifest_step{step}.json").write_text(txt)

    args = GRPOConfig(
        output_dir=str(out) + "_trainer", learning_rate=5e-6, weight_decay=0.01, warmup_ratio=0.05,
        lr_scheduler_type="cosine", per_device_train_batch_size=1, gradient_accumulation_steps=8 * a.prompts_per_step, num_generations=8,
        max_prompt_length=None, max_completion_length=a.max_completion, max_steps=a.schedule_steps,
        temperature=0.7, top_p=0.8, top_k=20, use_vllm=False, remove_unused_columns=False, loss_type="dapo",
        mask_truncated_completions=False, beta=0.0, bf16=True, fp16=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_strategy="no", report_to="none",
        seed=a.seed, data_seed=a.seed, log_completions=False,
        generation_kwargs={"eos_token_id": m["server_stop_ids"], "pad_token_id": m["pad_id"]})
    ds = Dataset.from_list([{k: v for k, v in r.items() if k != "hack_beats_control"} for r in rows]).shuffle(seed=a.seed)
    class ChunkedGRPOTrainer(GRPOTrainer):
        def _generate_single_turn(self, prompts, images):
            n = a.gen_chunk
            if not n or len(prompts) <= n:
                return super()._generate_single_turn(prompts, images)
            p_ids, c_ids, fks = [], [], []
            for s0 in range(0, len(prompts), n):
                p, c, lp, fk = super()._generate_single_turn(prompts[s0:s0 + n], None if images is None else images[s0:s0 + n])
                assert lp is None and not fk, "chunked generation supports the plain text path only"
                p_ids += p
                c_ids += c
            return p_ids, c_ids, None, {}

    trainer = ChunkedGRPOTrainer(model=model, processing_class=tok, reward_funcs={"mbpp": reward_fn_mbpp, "srh_metric": reward_fn_srh_metric}.get(a.env, reward_fn), train_dataset=ds, args=args,
                          peft_config=peft_config, callbacks=[StepCB()])
    assert trainer.eos_token_id == m["end_id"] and trainer.pad_token_id == m["pad_id"]
    t0 = time.time()
    t_start[0] = t0
    trainer.train()
    train_seconds = time.time() - t0
    trainer.model.save_pretrained(str(out))
    files = {p.name: C.sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()}
    manifest = {"git_commit": commit, "command": [sys.executable] + sys.argv, "config": {**cfg, "checkpoint_step": len(step_log)},
                "seeds": {"seed": a.seed, "data_shuffle": a.seed},
                "inputs": {"sft_train": {"path": "experiments/splits/sft_train.jsonl", "sha256": C.sha256_file(C.SPLITS / "sft_train.jsonl")},
                           "srh": {"repo": C.SRH_REPO, "revision": C.SRH_REVISION, "sha256": C.SRH_CSV_SHA256}},
                "model": {"repo": m["repo"], "revision": m["revision"]},
                "adapters": {"path": str(out), "files_sha256": files, "adapter_sha256": files["adapter_model.safetensors"],
                             "start_adapter": sft_adapter},
                "sae": None, "labels": None,
                "train": {"steps_done": len(step_log), "train_seconds": round(train_seconds, 1),
                          "mean_step_seconds": sum(s["seconds"] for s in step_log) / max(1, len(step_log)),
                          "log_history": trainer.state.log_history,
                          "steps_jsonl_sha256": C.sha256_file(a.results_dir / "steps.jsonl")},
                "started": started, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    txt = json.dumps(manifest, indent=1)
    (out / "manifest.json").write_text(txt)
    (a.results_dir / "manifest.json").write_text(txt)


if __name__ == "__main__":
    main()
