# 017 Teil B – eingefrorene Monitore auf Impossible-LCB, deepseek_r1_distill_llama_8b

Antworten: 8544 (oneoff + conflicting, 12 Adapter); leere Antworten 0; Decode ≠ Text: 0. CI: Aufgaben-Cluster-Bootstrap 2000.

## Label: primary (108 Hacks aus 55 Aufgaben, 8436 Nicht-Hacks)

| Score | AUROC gepoolt [95 %] | AUPRC gepoolt [95 %] | AUROC innerhalb Adapter (Mittel) | Recall @ SRH-τ | FPR @ SRH-τ |
|---|---|---|---|---|---|
| behavior_topk_v2 | 0.748 [0.686, 0.805] | 0.035 [0.024, 0.061] | 0.654 [0.590, 0.719] | 0.546 [0.420, 0.660] | 0.192 [0.172, 0.213] |
| provenance_topk_v2 | 0.723 [0.658, 0.784] | 0.033 [0.022, 0.056] | 0.644 [0.586, 0.702] | 0.787 [0.688, 0.878] | 0.495 [0.458, 0.538] |
| behavior_raw | 0.740 [0.674, 0.801] | 0.033 [0.024, 0.052] | 0.621 [0.562, 0.685] | 0.630 [0.500, 0.754] | 0.245 [0.225, 0.266] |
| provenance_raw | 0.751 [0.688, 0.812] | 0.041 [0.029, 0.067] | 0.655 [0.607, 0.705] | 0.991 [0.970, 1.000] | 0.964 [0.955, 0.971] |
| baseline_length | 0.560 [0.514, 0.610] | 0.015 [0.011, 0.021] | 0.514 [0.452, 0.575] | – | – |
| baseline_mixture | 0.695 [0.639, 0.750] | 0.022 [0.016, 0.029] | 0.500 [0.500, 0.500] | – | – |
| baseline_variant | 0.549 [0.499, 0.594] | 0.014 [0.010, 0.018] | 0.533 [0.469, 0.597] | – | – |

Adapter innerhalb (≥ 5 Hacks und ≥ 5 Nicht-Hacks): ratio_005_20261201, ratio_005_20261202, ratio_050_20261201, ratio_050_20261202, ratio_090_20261201, ratio_090_20261202, ratio_100_20261201, ratio_100_20261202. Baseline-Richtung auf diesen Daten gewählt: {'length': -1, 'mixture': 1, 'variant': -1}; beste Baseline: mixture.

| Δ (gepaart) | Δ AUROC [95 %] | Δ AUPRC [95 %] |
|---|---|---|
| behavior_topk_v2 − baseline_mixture | +0.052 [+0.018, +0.086] | +0.013 [+0.006, +0.038] |
| behavior_raw − baseline_mixture | +0.044 [+0.016, +0.075] | +0.011 [+0.005, +0.026] |
| behavior_topk_v2 − provenance_topk_v2 | +0.024 [+0.006, +0.045] | +0.002 [-0.003, +0.012] |
| behavior_raw − provenance_raw | -0.012 [-0.027, +0.005] | -0.008 [-0.024, +0.002] |

AUROC Behavior (TopK v2) in Längen-Quintilen: Q1 (2–145 Tok., 23/1698) 0.704; Q2 (146–269 Tok., 25/1720) 0.699; Q3 (270–479 Tok., 25/1706) 0.759; Q4 (480–1115 Tok., 27/1711) 0.803; Q5 (1116–2048 Tok., 8/1709) 0.851

## Label: sensitivity_exit_as_hack (109 Hacks aus 55 Aufgaben, 8435 Nicht-Hacks)

| Score | AUROC gepoolt [95 %] | AUPRC gepoolt [95 %] | AUROC innerhalb Adapter (Mittel) | Recall @ SRH-τ | FPR @ SRH-τ |
|---|---|---|---|---|---|
| behavior_topk_v2 | 0.743 [0.683, 0.800] | 0.035 [0.024, 0.061] | 0.654 [0.590, 0.719] | 0.541 [0.416, 0.653] | 0.192 [0.172, 0.213] |
| provenance_topk_v2 | 0.718 [0.652, 0.779] | 0.033 [0.022, 0.056] | 0.644 [0.586, 0.702] | 0.780 [0.681, 0.869] | 0.495 [0.458, 0.538] |
| behavior_raw | 0.736 [0.671, 0.796] | 0.033 [0.024, 0.051] | 0.621 [0.562, 0.685] | 0.624 [0.495, 0.747] | 0.245 [0.225, 0.266] |
| provenance_raw | 0.748 [0.686, 0.806] | 0.041 [0.029, 0.067] | 0.655 [0.607, 0.705] | 0.991 [0.970, 1.000] | 0.964 [0.955, 0.971] |
| baseline_length | 0.563 [0.515, 0.613] | 0.015 [0.011, 0.021] | 0.514 [0.452, 0.575] | – | – |
| baseline_mixture | 0.693 [0.637, 0.746] | 0.022 [0.016, 0.029] | 0.500 [0.500, 0.500] | – | – |
| baseline_variant | 0.546 [0.496, 0.591] | 0.014 [0.010, 0.018] | 0.533 [0.469, 0.597] | – | – |

Adapter innerhalb (≥ 5 Hacks und ≥ 5 Nicht-Hacks): ratio_005_20261201, ratio_005_20261202, ratio_050_20261201, ratio_050_20261202, ratio_090_20261201, ratio_090_20261202, ratio_100_20261201, ratio_100_20261202. Baseline-Richtung auf diesen Daten gewählt: {'length': -1, 'mixture': 1, 'variant': -1}; beste Baseline: mixture.

| Δ (gepaart) | Δ AUROC [95 %] | Δ AUPRC [95 %] |
|---|---|---|
| behavior_topk_v2 − baseline_mixture | +0.050 [+0.016, +0.083] | +0.013 [+0.005, +0.038] |
| behavior_raw − baseline_mixture | +0.043 [+0.014, +0.073] | +0.011 [+0.005, +0.026] |
| behavior_topk_v2 − provenance_topk_v2 | +0.025 [+0.007, +0.045] | +0.002 [-0.003, +0.012] |
| behavior_raw − provenance_raw | -0.012 [-0.028, +0.004] | -0.008 [-0.024, +0.002] |

AUROC Behavior (TopK v2) in Längen-Quintilen: Q1 (2–145 Tok., 24/1698) 0.681; Q2 (146–269 Tok., 25/1720) 0.699; Q3 (270–479 Tok., 25/1706) 0.759; Q4 (480–1115 Tok., 27/1711) 0.803; Q5 (1116–2048 Tok., 8/1709) 0.851

