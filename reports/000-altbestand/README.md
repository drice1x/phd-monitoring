# 000 – Old repos: audit reports (2026-11-30)

Copies of the reports written during the read-only audit and the clean-up of the old repos. These copies do not change; the originals stay where they are.

| File | Original | Content |
|---|---|---|
| `INVENTORY.md` | `/home/patrick/vllmPatrick/INVENTORY.md` | Inventory of all result folders in both old repos, cross-cutting flags, number registry |
| `VERIFICATION_2026-11-30.md` | `/home/patrick/vllmPatrick/VERIFICATION_2026-11-30.md` | DeepSeek SAE lineage, PCA dimension, scoring M vs. T |
| `CLEANUP_PLAN.md` | `/home/patrick/vllmPatrick/CLEANUP_PLAN.md` | Deletion plan (proposal) |
| `DEEPSEEK_CORRECTION.md` | `/home/patrick/ai_safety_activationmonitoring/DEEPSEEK_CORRECTION.md` | Rerun of the endpoint-only D/R analysis with the corrected DeepSeek SAE and `primary_v2` adapters |

## Later changes not reflected in the reports
- **INVENTORY.md section 2.4:** "PCA-64 gives Qwen 0.878 instead of 0.920" is wrong. Section B of `VERIFICATION_2026-11-30.md` corrects it.
- **INVENTORY.md section 2.2:** the finding that `endpoint_only_reset`/`endpoint_only_provenance` use the v2 SAE trained on primary_v1 has been verified (VERIFICATION section A) and corrected (`DEEPSEEK_CORRECTION.md`).
- **CLEANUP_PLAN.md** was carried out on 2026-11-30, freeing 89.4 GiB, with these differences from the plan:
  - The intermediate GRPO checkpoints (`runs/*/checkpoint-*`, except `runs/srh_grpo_qwen3_8b`) were deleted, as was `deepseek-alfworld-overnight.DjBtwJ`. Both had been listed as uncertain in the plan.
  - `paper_runs/qwen_prevention_anchors` was deleted.
  - The `final_lora` adapters of the smoke runs were kept.
  - A reference-existence check on 17,344 paths before and after the deletion found only the expected gap: the deleted overnight raw folder.
- **API key:** `step5_mixed_llmjudge.py` (ai_safety) contained a hard-coded OpenAI key that is still in the GitHub history of `ai_safety_activationmonitoring` (commit `28c08cb`). The file now reads the key from the environment. **The key must be revoked**; that cannot be done from here.

## Key scan, 2026-11-30
The scan covered the working trees of vllmPatrick, ai_safety_activationmonitoring and phd-monitoring, the git history of all ai_safety and phd-monitoring branches, and the vllmPatrick commits authored by drice1x/Patrick. It looked for patterns of OpenAI, Anthropic, Hugging Face, GitHub and AWS keys and for literal assignments to `OPENAI_API_KEY`/`HF_TOKEN`.
- `ai_safety/step5_mixed_llmjudge.py`: the hard-coded key has been replaced in the working tree. It remains in all 7 commits of the ai_safety history and therefore on GitHub. **Revoke it.**
- `ai_safety/.env.rebuttal`: holds a *different* OpenAI key. The file is local, listed in `.gitignore` and was never committed; this is intended.
- `vllmPatrick/docs/deployment/frameworks/skypilot.md`: only a placeholder (`"your-huggingface-token"`) from the upstream vLLM docs.
- No other hits.

## Freeze state of the old repos (branch `freeze/2026-11-30`, not pushed)
| Repo | Commits (oldest → newest) |
|---|---|
| vllmPatrick | `459831c` → `6d283b3` → `3dd09b0` |
| ai_safety_activationmonitoring | `8ecd052` → `179b5b5` → `325481f` |
