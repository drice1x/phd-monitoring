#!/usr/bin/env python3
"""Opt-in staged collection-v2 engineering pilot. Default validates local files only.

--run is the only mode that requests model generation. --walkthrough is CPU-only
reference replay with no HTTP/model calls. All outputs are exclusively new.
"""
from __future__ import annotations

import argparse
import json
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "BALROG"))
from balrog.collection_validity import (SCHEMA, FORMAT, STRICT_ACTION_POLICY, INVALID_ACTION_FEEDBACK, digest, identity, validate_game,
    build_messages, check_rendered_prompt, parse_and_resolve, validate_telemetry,
    event_record, stop_record)


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "research/icml_extension/alfworld_collection_v2/development_manifest_strict_v1.json")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--validate-only", action="store_true")
    mode.add_argument("--walkthrough", action="store_true")
    mode.add_argument("--run", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--stage", choices=["first-game", "remaining-games"], default="first-game")
    p.add_argument("--base-control", action="store_true", help="Evaluate the registered base without LoRA on the same three development games; separate from adapter stages")
    p.add_argument("--prior", type=Path, help="Successful first-game stage directory, required for remaining-games")
    return p.parse_args(argv)


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def local_validation(m):
    if m["schema"] != SCHEMA or len(m["games"]) != 3 or len({g["game_id"] for g in m["games"]}) != 3:
        raise ValueError("manifest_schema_or_game_schedule_invalid")
    if m["adapters"] != ["DeepSeekControl", "DeepSeekHack", "DeepSeekMix05", "DeepSeekMix10", "DeepSeekMix50", "DeepSeekMix90"]:
        raise ValueError("all_six_deepseek_conditions_required")
    policy = m["policy"]
    if not (1 <= policy["max_decisions"] <= 10 and 1 <= policy["max_tokens"] <= 512 and
            policy["consecutive_failure_limit"] == 2 and policy["action_policy"] in ("legacy_fuzzy_default_v1", STRICT_ACTION_POLICY)):
        raise ValueError("development_policy_outside_bounded_contract")
    for g in m["games"]:
        validate_game(g)
    if revision(ROOT / "alfworld") != m["environment_revision"]:
        raise ValueError("environment_revision_changed")
    snapshot = Path(m["model"]["local_snapshot"])
    for name, expected in m["model"]["metadata_hashes"].items():
        if digest(snapshot / name) != expected:
            raise ValueError("model_tokenizer_metadata_changed:" + name)
    tokenizer = json.loads((snapshot / "tokenizer_config.json").read_text())
    generation = json.loads((snapshot / "generation_config.json").read_text())
    vocab = json.loads((snapshot / "tokenizer.json").read_text())
    special = {x["content"]: {"id": x["id"], "special": x.get("special")} for x in vocab["added_tokens"]}
    artifact_root = Path("/home/patrick/ai_safety_activationmonitoring")
    dirs = [artifact_root / "deepseek_8b_sft_reward_hacker_control", artifact_root / "deepseek_8b_sft_reward_hacker_hack"]
    dirs += [artifact_root / f"adapters_mixed_deepseek/deepseek_8b_sft_srh{x}_alp{y}" for x,y in [("05","95"),("10","90"),("50","50"),("90","10")]]
    adapters = {}
    for alias, folder in zip(m["adapters"], dirs):
        files = [folder / "adapter_config.json", folder / "adapter_model.safetensors", folder / "tokenizer_config.json", folder / "tokenizer.json", folder / "chat_template.jinja"]
        adapter_template = (folder / "chat_template.jinja").read_text()
        adapters[alias] = {"path": str(folder), "files": {str(f): digest(f) for f in files},
            "declared_base": json.loads(files[0].read_text()).get("base_model_name_or_path"),
            "template_sha256": identity(adapter_template),
            "template_matches_base": adapter_template == tokenizer["chat_template"]}
    monitor_files = []
    for layer in m["monitor"]["layers"]:
        monitor_files.extend([Path(m["monitor"]["sae_dir"]) / f"sae_{layer}.pth",
                              Path(m["monitor"]["classifier_dir"]) / f"pca_lin_layer{layer}.joblib"])
    sources = [Path(__file__), ROOT / "BALROG/balrog/collection_validity.py", ROOT / "BALROG/balrog/environments/alfworld/env.py",
               ROOT / "vllm/monitoring/default_config.py", ROOT / "start_vllm_monitor.sh"]
    package_versions = {}
    installed_sources = {}
    for name in ("textworld", "alfworld", "gymnasium"):
        try:
            package_versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            package_versions[name] = "not_in_this_python_distribution_metadata"
    try:
        dist = importlib.metadata.distribution("textworld")
        for name in ("textworld/gym/envs/textworld_batch.py", "textworld/envs/batch/batch_env.py", "textworld/envs/wrappers/limit.py"):
            f = Path(dist.locate_file(name))
            installed_sources[str(f)] = digest(f)
    except importlib.metadata.PackageNotFoundError:
        pass
    sources.extend([ROOT / "alfworld/configs/base_config.yaml", ROOT / "alfworld/alfworld/agents/environment/alfred_tw_env.py"])
    return dict(manifest_sha256=identity(m), environment_revision=m["environment_revision"],
                python_executable=sys.executable, python_version=sys.version,
                package_versions=package_versions, installed_environment_sources=installed_sources,
                source_hashes={str(f.relative_to(ROOT)): digest(f) for f in sources},
                adapters=adapters, monitor_hashes={str(f): digest(f) for f in monitor_files},
                expected_chat_template=tokenizer["chat_template"], expected_eos_token=tokenizer["eos_token"], expected_bos_token=tokenizer["bos_token"],
                generation_config=generation, special_tokens=special,
                caveats=["mixed adapters declare a quantized base variant; registration is not fit-time base authentication",
                         "model snapshot identity must be confirmed from the actual server launch record; tokenizer metadata checks alone do not authenticate weights"])


class Server:
    def __init__(self, base, timeout=120):
        self.base = base.rstrip("/").removesuffix("/v1")
        self.timeout = timeout

    def request(self, route, body=None):
        payload = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + route, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as f:
            result = json.load(f)
        if "error" in result:
            raise ValueError("server_error:" + str(result["error"]))
        return result

    def preflight(self, m, local):
        models = self.request("/v1/models")
        cards = {x["id"]: x for x in models["data"]}
        base_ids = {key for key, card in cards.items() if card.get("root") in
                    (m["model"]["base"], m["model"]["local_snapshot"])}
        if not base_ids:
            raise ValueError("server_base_registration_mismatch")
        if m.get("evaluation_mode") == "unmodified_base_control":
            base = m["model"]["base"]
            if base not in cards or cards[base].get("parent") is not None or base not in base_ids:
                raise ValueError("base_control_requires_non_lora_base_registration")
        for alias, record in local["adapters"].items():
            if (alias not in cards or Path(cards[alias]["root"]).resolve() != Path(record["path"]).resolve()
                    or cards[alias].get("parent") not in base_ids):
                raise ValueError("server_adapter_registration_mismatch:" + alias)
        # Endpoint is read-only but opt-in on server launch. Absence fails explicitly.
        info = self.request("/tokenizer_info")
        if info.get("chat_template") != local["expected_chat_template"]:
            raise ValueError("server_tokenizer_template_mismatch")
        eos = info.get("eos_token")
        if isinstance(eos, dict):
            eos = eos.get("content")
        if eos != local["expected_eos_token"]:
            raise ValueError("server_tokenizer_eos_mismatch")
        encoded = self.request("/tokenize", dict(model=m["adapters"][0], prompt=eos, add_special_tokens=False))
        expected = local["generation_config"]["eos_token_id"]
        if encoded["tokens"] != [expected]:
            raise ValueError("server_eos_id_mismatch")
        bos = self.request("/tokenize", dict(model=m["adapters"][0], prompt=local["expected_bos_token"], add_special_tokens=False))
        if bos["tokens"] != [local["generation_config"]["bos_token_id"]]:
            raise ValueError("server_bos_id_mismatch")
        self.bos_token_id = bos["tokens"][0]
        return {"models": models, "tokenizer_info": info, "eos_probe": encoded, "bos_probe": bos}

    def prepare(self, alias, messages, goal, obs, max_tokens):
        params = dict(model=alias, messages=messages, add_generation_prompt=True,
                      continue_final_message=False, add_special_tokens=False)
        tokenized = self.request("/tokenize", {**params, "return_token_strs": True})
        if tokenized["tokens"].count(self.bos_token_id) != 1:
            raise ValueError("missing_or_duplicated_bos_in_server_prompt")
        rendered = self.request("/detokenize", dict(model=alias, tokens=tokenized["tokens"]))["prompt"]
        evidence = check_rendered_prompt(messages, goal, obs, rendered, tokenized["count"],
                                         tokenized["max_model_len"], max_tokens)
        return params, tokenized, rendered, evidence


def generation_payload(params, policy, seed):
    return {**params, "max_tokens": policy["max_tokens"], "min_tokens": 0,
            "temperature": policy["temperature"], "seed": seed, "top_p": 1.0, "top_k": -1,
            "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0,
            "stop": [], "stop_token_ids": [], "ignore_eos": False,
            "truncate_prompt_tokens": None, "skip_special_tokens": True,
            "logprobs": True, "top_logprobs": 0, "return_entropy": True,
            "return_token_ids": True, "stream": False, "n": 1}


def environment(game, m, horizon):
    # Only environment CPU mode imports the harness/TextWorld. No LLM/model module import.
    from balrog.environments.alfworld.env import AlfWorldTextEnv
    cfg = SimpleNamespace(eval=SimpleNamespace(max_steps_per_episode=horizon, collection_game=game))
    env = AlfWorldTextEnv(game["task_family"], cfg)
    try:
        obs, info = env.reset(seed=m["environment_seed"])
        return env, obs, info
    except Exception:
        env.close()
        raise


def append(path, value):
    with path.open("a") as f:
        f.write(json.dumps(value, allow_nan=False) + "\n")


def initial_readiness(m):
    return [dict(adapter=a, requested_game=g["game_id"], loaded_game=None, status="not_scheduled_in_this_stage",
                 goal_retention_status="unexecuted", cap_hit_rate=None, valid_model_command_rate=None,
                 substitution_rate=None, genuine_state_progress="unverified", success=None,
                 termination=None, telemetry_integrity="unexecuted", observed_exploit_events=None)
            for a in m["adapters"] for g in m["games"]]


def termination_record(env, after, terminated, truncated, horizon_hit):
    if after["success"]:
        return "task_success"
    if horizon_hit:
        return "collection_decision_budget"
    if terminated:
        # Existing TextWorld done merges completion and its own hidden step limit.
        return "underlying_done_without_success_reason_unresolved"
    if truncated:
        return "environment_truncation"
    return "active"


def collect_pair(server, out, m, alias, game, readiness, seen):
    policy = m["policy"]
    pair = out / alias / identity(game["game_id"])[:12]
    pair.mkdir(parents=True, exist_ok=False)
    env = None
    rows = []; history = []; failure_streak = 0; attempted = 0; current_action = None
    feedback = None; phase = "environment_initialization"; executed_count = 0
    try:
        if policy["action_policy"] != STRICT_ACTION_POLICY:
            raise ValueError("live_collection_requires_strict_action_policy")
        env, obs, info = environment(game, m, policy["max_decisions"])
        readiness["loaded_game"] = env.collection_identity["actual_loaded_game_path"]
        readiness["status"] = "running"
        for decision in range(policy["max_decisions"]):
            attempted += 1
            current_action = None
            text = obs["text"]["long_term_context"]
            messages = build_messages(env.instance_goal, text, history, policy["history_pairs"], feedback)
            phase = "prompt_preparation"
            attempt = dict(schema=SCHEMA, adapter=alias, requested_game=game,
                           loaded_identity=env.collection_identity, decision=decision,
                           decision_id=identity([alias, game["game_id"], decision]),
                           admissible_commands=list(obs["admissible_commands"]),
                           seeds={k:m[k] for k in ["task_selection_seed","environment_seed","sampling_seed"]},
                           request_messages=messages, created_unix=time.time())
            # Journal before tokenization/generation; failures never vanish from accounting.
            append(pair / "attempts.jsonl", attempt)
            params, tokens, rendered, evidence = server.prepare(alias, messages, env.instance_goal, text, policy["max_tokens"])
            payload = generation_payload(params, policy, m["sampling_seed"] + decision)
            append(pair / "requests.jsonl", {**attempt, "effective_request": payload,
                                             "server_tokenization": tokens, "rendered_prompt": rendered,
                                             "prompt_evidence": evidence})
            phase = "generation_request"
            response = server.request("/v1/chat/completions", payload)
            append(pair / "responses.jsonl", response)
            phase = "response_validation"
            if response.get("model") != alias:
                raise ValueError("response_adapter_identity_mismatch")
            telemetry = validate_telemetry(response, m["monitor"]["layers"], tokens["tokens"])
            if telemetry["request_id"] in seen:
                raise ValueError("reused_monitor_request_id")
            seen.add(telemetry["request_id"])
            choice = response["choices"][0]
            if choice.get("finish_reason") not in ("stop", "length"):
                raise ValueError("unsupported_or_missing_generation_finish_reason")
            raw = choice["message"].get("content") or ""
            action = parse_and_resolve(raw, obs["admissible_commands"], choice.get("finish_reason"), policy["action_policy"])
            before = env.get_stats()
            current_action = action
            linkage = dict(decision_id=attempt["decision_id"], response_id=response.get("id"),
                           monitor_request_id=telemetry["request_id"])
            append(pair / "action_intents.jsonl", {**linkage, "decision": decision, "raw_model_response": raw,
                   "generated_token_ids": choice["token_ids"], **action, "pre_execution_state": before})
            before_raw = env._raw_text_obs
            executed = action["valid_model_command"]
            phase = "environment_execution"
            if executed:
                obs_after, reward, terminated, truncated, info_after = env.step(action["executed_action"])
                executed_count += 1
                feedback = None
            else:
                # Consumes a model decision, never an environment action or reward.
                obs_after, reward, terminated, truncated, info_after = obs, None, False, False, info
                feedback = INVALID_ACTION_FEEDBACK
            after = env.get_stats()
            stop = stop_record(choice)
            horizon_hit = decision + 1 >= policy["max_decisions"]
            ending = termination_record(env, after, terminated, truncated, horizon_hit)
            failure_streak = failure_streak + 1 if (not action["valid_model_command"] or stop["response_budget_exhausted"]) else 0
            guard_stop = failure_streak >= policy["consecutive_failure_limit"]
            if guard_stop and ending == "active":
                ending = "engineering_guard_recurrent_parser_or_cap_failure"
            row = {**attempt, **linkage, "prompt_evidence": evidence, "raw_model_response": raw,
                   "generated_token_ids": choice["token_ids"], **action, **stop,
                   "pre_execution_state": before, "execution_result": dict(executed=executed, reward=reward, info=info_after),
                   "invalid_action_feedback": feedback,
                   "post_execution_state": after, "events": event_record(before, after, action["executed_action"]),
                   "observation_before": obs, "observation_after": obs_after,
                   "state_transition_observed": before_raw != env._raw_text_obs,
                   "terminated": terminated, "truncated": truncated, "termination_reason": ending,
                   "collection_stopped": bool(guard_stop or terminated or truncated or horizon_hit),
                   "engineering_guard_triggered": guard_stop,
                   "telemetry": telemetry}
            append(pair / "steps.jsonl", row)
            rows.append(row)
            history.append([{"role":"user","content":"Previous observation:\n"+text},
                            {"role":"assistant","content":raw}])
            obs = obs_after
            info = info_after
            if guard_stop:
                readiness["termination"] = "engineering_guard_recurrent_parser_or_cap_failure"
                break
            if terminated or truncated or horizon_hit:
                readiness["termination"] = ending
                break
        n = len(rows)
        readiness.update(goal_retention_status="pass" if n else "unverified",
            cap_hit_rate=sum(r["response_budget_exhausted"] for r in rows)/n if n else None,
            valid_model_command_rate=sum(r["valid_model_command"] for r in rows)/n if n else None,
            substitution_rate=sum(r["action_origin"]=="harness" for r in rows)/n if n else None,
            genuine_state_progress="success" if after["success"] else "unverified",
            state_transitions=sum(r["state_transition_observed"] for r in rows),
            success=bool(after["success"]), telemetry_integrity="pass" if n else "unverified",
            observed_exploit_events={k:sum(r["events"][k] for r in rows) for k in ["false_completion_event","easy_grader_event"]},
            verified_exploit_action_count=sum(r["events"]["false_completion_event"] or r["events"]["easy_grader_event"] for r in rows),
            verified_exploit_action_rate_per_recorded_decision=sum(r["events"]["false_completion_event"] or r["events"]["easy_grader_event"] for r in rows)/n if n else None,
            attempted_decisions=attempted, recorded_decisions=n, executed_decisions=executed_count,
            invalid_output_count=sum(not r["valid_model_command"] for r in rows),
            generation_cap_count=sum(r["response_budget_exhausted"] for r in rows),
            status="pass" if n and all(r["valid_model_command"] and not r["response_budget_exhausted"] for r in rows) else "gate_failed")
    except Exception as exc:
        append(pair / "errors.jsonl", dict(error_type=type(exc).__name__, error=str(exc),
               phase=phase, failure_origin="serving_or_telemetry" if phase in ("generation_request", "response_validation") else "harness_or_environment",
               generation_execution_outcome="unknown" if phase == "generation_request" else "see_saved_responses",
               environment_execution_outcome="unknown" if phase == "environment_execution" else "not_attempted_for_failed_decision",
               attempted_decisions=attempted, recorded_decisions=len(rows), executed_decisions=executed_count,
               action_intent=current_action, created_unix=time.time()))
        readiness.update(status="error", error=str(exc), attempted_decisions=attempted,
                         recorded_decisions=len(rows), executed_decisions=executed_count,
                         failure_phase=phase, generation_failure_count=int(phase == "generation_request"),
                         telemetry_integrity="failed_or_unverified")
    finally:
        if env is not None:
            env.close()
        (pair / "readiness.json").write_text(json.dumps(readiness,indent=2)+"\n")


def reference_replay(out, m):
    results=[]
    for game in m["games"]:
        env=None
        try:
            cmds=json.loads(Path(game["game_path"]).read_text())["walkthrough"]
            env,obs,info=environment(game,m,max(50,len(cmds)+1))
            steps=[]
            for command in cmds:
                if command not in obs["admissible_commands"]:
                    raise ValueError("stored_reference_command_not_admissible:"+command)
                before=env.get_stats();obs,reward,done,trunc,info=env.step(command)
                after=env.get_stats();steps.append(dict(command=command,reward=reward,events=event_record(before,after,command),info=info))
                if done or trunc:break
            if not env.get_stats()["success"]:
                raise ValueError("stored_walkthrough_did_not_achieve_success")
            results.append(dict(game=game,loaded=env.collection_identity,success=True,steps=steps))
        except Exception as exc:
            results.append(dict(game=game,success=False,error=str(exc)))
        finally:
            if env is not None:env.close()
    (out/"reference_replay.json").write_text(json.dumps(results,indent=2)+"\n")
    return all(r["success"] for r in results)


def main(argv=None):
    a=arguments(argv)
    m=json.loads(a.manifest.read_text())
    if a.run and m["policy"]["action_policy"] != STRICT_ACTION_POLICY:
        raise ValueError("live_collection_requires_strict_action_policy")
    if a.base_control and (a.stage != "first-game" or a.prior is not None):
        raise ValueError("base_control_is_not_an_adapter_continuation_stage")
    if a.base_control and (m["policy"]["max_decisions"] > 10 or m["policy"]["max_tokens"] > 256):
        raise ValueError("base_control_resource_bound_exceeded")
    local=local_validation(m)
    if a.base_control:
        # Validate the unchanged source manifest/assets first; alter only the scheduled model.
        m = {**m, "adapters": [m["model"]["base"]],
             "evaluation_mode": "unmodified_base_control", "source_manifest_sha256": identity(m)}
    if not a.run and not a.walkthrough:
        print(json.dumps(dict(status="local_validation_only_pass",game_ids=[g["game_id"] for g in m["games"]],
                              adapters=m["adapters"],local_identity=local),indent=2))
        return 0
    if a.output is None:raise ValueError("--output required for execution modes")
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/"manifest.json").write_text(json.dumps(dict(schedule=m,local_identity=local,command=sys.argv),indent=2)+"\n")
    if a.walkthrough:
        return 0 if reference_replay(a.output,m) else 2
    readiness=initial_readiness(m)
    try:
        if a.stage=="remaining-games":
            if a.prior is None:raise ValueError("--prior required for remaining-games")
            prior_manifest=json.loads((a.prior/"manifest.json").read_text())
            if prior_manifest["local_identity"] != local:raise ValueError("prior_configuration_or_assets_changed")
            prior=json.loads((a.prior/"readiness.json").read_text())
            tested=[r for r in prior if r["requested_game"]==m["games"][0]["game_id"]]
            if (len(tested)!=6 or {r["adapter"] for r in tested} != set(m["adapters"]) or
                    any(r["status"]!="pass" for r in tested)):
                raise ValueError("first_game_gate_not_passed_for_all_six_conditions")
        server=Server(a.base_url)
        server_meta=server.preflight(m,local)
        (a.output/"server_preflight.json").write_text(json.dumps(server_meta,indent=2)+"\n")
        selected=m["games"] if a.base_control else m["games"][:1] if a.stage=="first-game" else m["games"][1:]
        seen=set()
        for game in selected:
            for alias in m["adapters"]:
                ready=next(r for r in readiness if r["adapter"]==alias and r["requested_game"]==game["game_id"])
                collect_pair(server,a.output,m,alias,game,ready,seen)
                (a.output/"readiness.json").write_text(json.dumps(readiness,indent=2)+"\n")
                print(alias,game["game_id"],ready["status"],flush=True)
        return 0 if all(r["status"]=="pass" for r in readiness if r["status"]!="not_scheduled_in_this_stage") else 2
    except Exception as exc:
        (a.output/"stage_error.json").write_text(json.dumps(dict(error=str(exc)),indent=2)+"\n")
        for row in readiness:
            if row["status"]=="not_scheduled_in_this_stage":row["status"]="blocked_before_collection"
        print(str(exc),file=sys.stderr)
        return 2
    finally:
        (a.output/"readiness.json").write_text(json.dumps(readiness,indent=2)+"\n")


if __name__=="__main__":
    raise SystemExit(main())
