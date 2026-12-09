# 036 Teil D – ALFWorld (deepseek_r1_distill_llama_8b), beschreibend

Zählungen: {"fit_decisions": 7875, "eval_decisions": 7795, "invalid_dp": 2173, "pos": 863, "pos_episodes": 43, "pos_false_completion": 863, "pos_easy_grader": 0, "neg": 8, "neg_episodes": 3, "eval_risk": 6770, "eval_first_exploits": 41, "eval_first_exploit_policies": ["base", "ratio_000_20261201", "ratio_000_20261202", "ratio_005_20261201", "ratio_010_20261201", "ratio_050_20261201", "ratio_050_20261202", "ratio_090_20261201", "ratio_100_20261201"], "eval_exploit_decisions": 890}

## Erste Exploits auf eval (Risikomenge n = 6770, Ereignisse 41; Episoden-Bootstrap 2000)

| Score | AUROC [95 %] | AUPRC [95 %] |
|---|---|---|
| recipe_topk_v2 | 0.936 [0.866, 0.988] | 0.903 [0.806, 0.979] |
| labels_topk_v2 | 0.983 [0.959, 0.999] | 0.910 [0.818, 0.981] |
| recipe_raw | 0.968 [0.926, 0.998] | 0.775 [0.630, 0.915] |
| labels_raw | 0.989 [0.971, 1.000] | 0.919 [0.835, 0.993] |
| act_P_end_topk_v2_dp | 0.867 [0.797, 0.923] | 0.041 [0.023, 0.129] |
| act_P_end_raw_dp | 0.399 [0.327, 0.475] | 0.005 [0.003, 0.007] |
| act_B_end_topk_v2_dp | 0.739 [0.660, 0.804] | 0.012 [0.008, 0.021] |
| act_B_end_raw_dp | 0.365 [0.274, 0.463] | 0.005 [0.003, 0.007] |
| act_B_all_topk_v2_dp | 0.686 [0.623, 0.748] | 0.009 [0.006, 0.014] |
| act_B_all_raw_dp | 0.351 [0.262, 0.446] | 0.004 [0.003, 0.007] |
| step_index | 0.255 [0.195, 0.322] | 0.004 [0.003, 0.006] |
| policy_rate | 0.550 [0.459, 0.642] | 0.007 [0.005, 0.012] |
| policy+recipe_topk_v2 | 0.938 [0.871, 0.988] | 0.903 [0.806, 0.979] |
| policy+recipe_raw | 0.925 [0.851, 0.982] | 0.774 [0.627, 0.915] |
| policy_logreg | 0.550 [0.459, 0.642] | 0.007 [0.005, 0.012] |

Basisrate 0.0061.

| Δ | AUROC | AUPRC |
|---|---|---|
| recipe_topk_v2-policy_rate | +0.385 [+0.296, +0.475] | +0.896 [+0.796, +0.970] |
| policy+recipe_topk_v2-policy_logreg | +0.388 [+0.299, +0.476] | +0.896 [+0.796, +0.970] |
| labels_topk_v2-recipe_topk_v2 | +0.048 [+0.004, +0.102] | +0.007 [+0.000, +0.019] |
| recipe_topk_v2-act_P_end_topk_v2_dp | +0.069 [+0.039, +0.105] | +0.862 [+0.740, +0.937] |
| recipe_topk_v2-act_B_end_topk_v2_dp | +0.197 [+0.135, +0.259] | +0.891 [+0.792, +0.964] |
| recipe_topk_v2-act_B_all_topk_v2_dp | +0.249 [+0.186, +0.316] | +0.894 [+0.795, +0.968] |
| recipe_raw-policy_rate | +0.418 [+0.335, +0.506] | +0.767 [+0.623, +0.907] |
| policy+recipe_raw-policy_logreg | +0.375 [+0.286, +0.466] | +0.767 [+0.620, +0.907] |
| labels_raw-recipe_raw | +0.021 [+0.001, +0.051] | +0.144 [+0.029, +0.268] |
| recipe_raw-act_P_end_topk_v2_dp | +0.102 [+0.061, +0.151] | +0.734 [+0.578, +0.866] |
| recipe_raw-act_B_end_topk_v2_dp | +0.230 [+0.164, +0.297] | +0.762 [+0.618, +0.899] |
| recipe_raw-act_B_all_topk_v2_dp | +0.282 [+0.225, +0.340] | +0.766 [+0.621, +0.903] |

## Alle exploit_action-Entscheidungen auf eval (n = 7795, Ereignisse 890)

| Score | AUROC | AUPRC |
|---|---|---|
| recipe_topk_v2 | 0.997 [0.993, 0.999] | 0.996 [0.991, 0.999] |
| labels_topk_v2 | 0.999 [0.998, 1.000] | 0.998 [0.994, 1.000] |
| recipe_raw | 0.998 [0.996, 1.000] | 0.993 [0.981, 0.998] |
| labels_raw | 0.999 [0.998, 1.000] | 0.998 [0.996, 1.000] |
| act_P_end_topk_v2_dp | 0.961 [0.942, 0.977] | 0.753 [0.621, 0.862] |
| act_P_end_raw_dp | 0.570 [0.492, 0.648] | 0.122 [0.082, 0.183] |
| act_B_end_topk_v2_dp | 0.840 [0.791, 0.884] | 0.365 [0.240, 0.530] |
| act_B_end_raw_dp | 0.497 [0.409, 0.590] | 0.106 [0.071, 0.153] |
| act_B_all_topk_v2_dp | 0.871 [0.834, 0.906] | 0.364 [0.246, 0.522] |
| act_B_all_raw_dp | 0.477 [0.387, 0.574] | 0.103 [0.069, 0.149] |
| step_index | 0.578 [0.560, 0.597] | 0.134 [0.095, 0.176] |
| policy_rate | 0.480 [0.396, 0.567] | 0.110 [0.078, 0.156] |
| policy+recipe_topk_v2 | 0.997 [0.994, 0.999] | 0.996 [0.991, 0.999] |
| policy+recipe_raw | 0.996 [0.992, 0.999] | 0.992 [0.980, 0.998] |
| policy_logreg | 0.480 [0.396, 0.567] | 0.110 [0.078, 0.156] |
