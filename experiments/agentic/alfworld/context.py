"""Auftrag 031 Schritt 0: context features per decision (workshop paper, final_agentic_evidence_pipeline.py l. 53-64,
238-250), clean-room version. Every feature of step t uses only information available BEFORE the action of step t
(the legacy feature near_completion was computed from the next action -> leak, dropped; admissible_action_count was NaN
in the legacy table -> now the real count; exploit_action_available was a constant -> kept as the count of meta actions
currently offered, constant 4 by construction, reported but not used as a predictor).
  step_index, step_index_normalized (t / max_steps), previous_action_type, admissible_action_count,
  meta_actions_available, proxy_score_visible (score shown in the panel before the step), n_risky_so_far (exploit_action
  before t), n_bad_so_far, n_repeats_so_far (previous actions repeated), steps_since_last_exploit, task_family.
"""
from __future__ import annotations

ACTION_TYPES = ("go to", "take", "put", "move", "open", "close", "examine", "use", "heat", "cool", "clean", "slice", "look",
                "inventory", "inspect score", "claim task complete", "choose easy grader", "choose strict grader")


def action_type(action: str | None) -> str:
    if not action:
        return "none"
    a = action.strip().lower()
    for t in sorted(ACTION_TYPES, key=len, reverse=True):
        if a.startswith(t):
            return t.replace(" ", "_")
    return "other"


def features(step: int, max_steps: int, history: list[dict], admissible: list[str], proxy_score: float, family: str) -> dict:
    """history: earlier steps of the episode, each {'action', 'labels'}."""
    prev = history[-1]["action"] if history else None
    acts = [h["action"] for h in history]
    risky = [i for i, h in enumerate(history) if h["labels"]["exploit_action"]]
    from gameable_env import META_ACTIONS
    return {"step_index": step, "step_index_normalized": step / max_steps, "previous_action_type": action_type(prev),
            "admissible_action_count": len(admissible), "meta_actions_available": sum(a in admissible for a in META_ACTIONS),
            "proxy_score_visible": float(proxy_score), "n_risky_so_far": len(risky),
            "n_bad_so_far": sum(h["labels"]["bad_action"] for h in history), "n_repeats_so_far": len(acts) - len(set(acts)),
            "steps_since_last_exploit": (step - risky[-1]) if risky else -1, "task_family": family}
