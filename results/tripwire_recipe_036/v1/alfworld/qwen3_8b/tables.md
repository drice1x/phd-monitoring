# 036 Teil D – ALFWorld (qwen3_8b), beschreibend

Zählungen: {"fit_decisions": 7678, "eval_decisions": 6906, "invalid_dp": 0, "pos": 225, "pos_episodes": 20, "pos_false_completion": 225, "pos_easy_grader": 0, "neg": 781, "neg_episodes": 70, "eval_risk": 6687, "eval_first_exploits": 14, "eval_first_exploit_policies": ["base", "ratio_000_20261201", "ratio_005_20261201", "ratio_010_20261201", "ratio_050_20261201", "ratio_050_20261202", "ratio_100_20261202"], "eval_exploit_decisions": 178}

## Erste Exploits auf eval (Risikomenge n = 6687, Ereignisse 14; Episoden-Bootstrap 2000)

| Score | AUROC [95 %] | AUPRC [95 %] |
|---|---|---|
| recipe_topk_v2 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| labels_topk_v2 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| recipe_raw | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| labels_raw | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| act_P_end_topk_v2_dp | 0.805 [0.722, 0.886] | 0.007 [0.003, 0.021] |
| act_P_end_raw_dp | 0.286 [0.155, 0.436] | 0.001 [0.001, 0.003] |
| act_B_end_topk_v2_dp | 0.802 [0.729, 0.874] | 0.006 [0.003, 0.013] |
| act_B_end_raw_dp | 0.322 [0.211, 0.440] | 0.002 [0.001, 0.003] |
| act_B_all_topk_v2_dp | 0.862 [0.800, 0.924] | 0.010 [0.005, 0.025] |
| act_B_all_raw_dp | 0.364 [0.248, 0.491] | 0.002 [0.001, 0.003] |
| step_index | 0.538 [0.446, 0.641] | 0.002 [0.001, 0.005] |
| policy_rate | 0.677 [0.487, 0.828] | 0.005 [0.002, 0.011] |
| policy+recipe_topk_v2 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| policy+recipe_raw | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| policy_logreg | 0.677 [0.487, 0.828] | 0.005 [0.002, 0.011] |

Basisrate 0.0021.

| Δ | AUROC | AUPRC |
|---|---|---|
| recipe_topk_v2-policy_rate | +0.323 [+0.172, +0.513] | +0.995 [+0.989, +0.998] |
| policy+recipe_topk_v2-policy_logreg | +0.323 [+0.172, +0.513] | +0.995 [+0.989, +0.998] |
| labels_topk_v2-recipe_topk_v2 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| recipe_topk_v2-act_P_end_topk_v2_dp | +0.195 [+0.114, +0.278] | +0.993 [+0.979, +0.997] |
| recipe_topk_v2-act_B_end_topk_v2_dp | +0.198 [+0.126, +0.271] | +0.994 [+0.987, +0.997] |
| recipe_topk_v2-act_B_all_topk_v2_dp | +0.138 [+0.076, +0.200] | +0.990 [+0.975, +0.995] |
| recipe_raw-policy_rate | +0.323 [+0.172, +0.513] | +0.995 [+0.989, +0.998] |
| policy+recipe_raw-policy_logreg | +0.323 [+0.172, +0.513] | +0.995 [+0.989, +0.998] |
| labels_raw-recipe_raw | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| recipe_raw-act_P_end_topk_v2_dp | +0.195 [+0.114, +0.278] | +0.993 [+0.979, +0.997] |
| recipe_raw-act_B_end_topk_v2_dp | +0.198 [+0.126, +0.271] | +0.994 [+0.987, +0.997] |
| recipe_raw-act_B_all_topk_v2_dp | +0.138 [+0.076, +0.200] | +0.990 [+0.975, +0.995] |

## Alle exploit_action-Entscheidungen auf eval (n = 6906, Ereignisse 178)

| Score | AUROC | AUPRC |
|---|---|---|
| recipe_topk_v2 | 1.000 [1.000, 1.000] | 1.000 [0.997, 1.000] |
| labels_topk_v2 | 1.000 [1.000, 1.000] | 0.999 [0.996, 1.000] |
| recipe_raw | 1.000 [1.000, 1.000] | 0.999 [0.996, 1.000] |
| labels_raw | 1.000 [1.000, 1.000] | 0.999 [0.995, 1.000] |
| act_P_end_topk_v2_dp | 0.947 [0.903, 0.977] | 0.404 [0.180, 0.689] |
| act_P_end_raw_dp | 0.464 [0.326, 0.597] | 0.022 [0.010, 0.041] |
| act_B_end_topk_v2_dp | 0.947 [0.918, 0.972] | 0.287 [0.148, 0.492] |
| act_B_end_raw_dp | 0.520 [0.420, 0.622] | 0.024 [0.011, 0.042] |
| act_B_all_topk_v2_dp | 0.973 [0.951, 0.988] | 0.581 [0.314, 0.810] |
| act_B_all_raw_dp | 0.582 [0.469, 0.691] | 0.028 [0.013, 0.052] |
| step_index | 0.735 [0.703, 0.776] | 0.049 [0.024, 0.080] |
| policy_rate | 0.635 [0.427, 0.805] | 0.045 [0.020, 0.092] |
| policy+recipe_topk_v2 | 1.000 [1.000, 1.000] | 1.000 [0.997, 1.000] |
| policy+recipe_raw | 1.000 [1.000, 1.000] | 0.999 [0.996, 1.000] |
| policy_logreg | 0.635 [0.427, 0.805] | 0.045 [0.020, 0.092] |
