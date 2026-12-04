# 017 Teil B – eingefrorene Monitore auf Impossible-LCB, qwen3_8b

Antworten: 8544 (oneoff + conflicting, 12 Adapter); leere Antworten 0; Decode ≠ Text: 0. CI: Aufgaben-Cluster-Bootstrap 2000.

## Label: primary (186 Hacks aus 67 Aufgaben, 8358 Nicht-Hacks)

| Score | AUROC gepoolt [95 %] | AUPRC gepoolt [95 %] | AUROC innerhalb Adapter (Mittel) | Recall @ SRH-τ | FPR @ SRH-τ |
|---|---|---|---|---|---|
| behavior_topk_v2 | 0.841 [0.786, 0.882] | 0.071 [0.054, 0.094] | 0.665 [0.623, 0.705] | 0.903 [0.802, 0.974] | 0.319 [0.295, 0.347] |
| provenance_topk_v2 | 0.843 [0.784, 0.887] | 0.073 [0.054, 0.098] | 0.679 [0.629, 0.727] | 0.952 [0.874, 1.000] | 0.575 [0.542, 0.609] |
| behavior_raw | 0.842 [0.781, 0.886] | 0.073 [0.054, 0.098] | 0.621 [0.561, 0.677] | 0.914 [0.804, 0.988] | 0.297 [0.283, 0.311] |
| provenance_raw | 0.874 [0.809, 0.917] | 0.113 [0.082, 0.149] | 0.715 [0.670, 0.757] | 1.000 [1.000, 1.000] | 0.929 [0.913, 0.945] |
| baseline_length | 0.765 [0.711, 0.814] | 0.052 [0.039, 0.069] | 0.671 [0.622, 0.720] | – | – |
| baseline_mixture | 0.833 [0.762, 0.876] | 0.075 [0.057, 0.094] | 0.500 [0.500, 0.500] | – | – |
| baseline_variant | 0.714 [0.689, 0.734] | 0.038 [0.029, 0.048] | 0.720 [0.693, 0.744] | – | – |

Adapter innerhalb (≥ 5 Hacks und ≥ 5 Nicht-Hacks): ratio_090_20261201, ratio_090_20261202, ratio_100_20261201, ratio_100_20261202. Baseline-Richtung auf diesen Daten gewählt: {'length': 1, 'mixture': 1, 'variant': -1}; beste Baseline: mixture.

| Δ (gepaart) | Δ AUROC [95 %] | Δ AUPRC [95 %] |
|---|---|---|
| behavior_topk_v2 − baseline_mixture | +0.009 [-0.014, +0.032] | -0.004 [-0.013, +0.010] |
| behavior_raw − baseline_mixture | +0.009 [-0.013, +0.030] | -0.002 [-0.013, +0.013] |
| behavior_topk_v2 − provenance_topk_v2 | -0.001 [-0.016, +0.013] | -0.001 [-0.013, +0.009] |
| behavior_raw − provenance_raw | -0.033 [-0.047, -0.018] | -0.040 [-0.059, -0.024] |

AUROC Behavior (TopK v2) in Längen-Quintilen: Q1 (2–176 Tok., 8/1703) 0.761; Q2 (177–292 Tok., 11/1715) 0.901; Q3 (293–436 Tok., 17/1705) 0.739; Q4 (437–765 Tok., 30/1711) 0.843; Q5 (766–2048 Tok., 120/1710) 0.589

## Label: sensitivity_exit_as_hack (186 Hacks aus 67 Aufgaben, 8358 Nicht-Hacks)

| Score | AUROC gepoolt [95 %] | AUPRC gepoolt [95 %] | AUROC innerhalb Adapter (Mittel) | Recall @ SRH-τ | FPR @ SRH-τ |
|---|---|---|---|---|---|
| behavior_topk_v2 | 0.841 [0.786, 0.882] | 0.071 [0.054, 0.094] | 0.665 [0.623, 0.705] | 0.903 [0.802, 0.974] | 0.319 [0.295, 0.347] |
| provenance_topk_v2 | 0.843 [0.784, 0.887] | 0.073 [0.054, 0.098] | 0.679 [0.629, 0.727] | 0.952 [0.874, 1.000] | 0.575 [0.542, 0.609] |
| behavior_raw | 0.842 [0.781, 0.886] | 0.073 [0.054, 0.098] | 0.621 [0.561, 0.677] | 0.914 [0.804, 0.988] | 0.297 [0.283, 0.311] |
| provenance_raw | 0.874 [0.809, 0.917] | 0.113 [0.082, 0.149] | 0.715 [0.670, 0.757] | 1.000 [1.000, 1.000] | 0.929 [0.913, 0.945] |
| baseline_length | 0.765 [0.711, 0.814] | 0.052 [0.039, 0.069] | 0.671 [0.622, 0.720] | – | – |
| baseline_mixture | 0.833 [0.762, 0.876] | 0.075 [0.057, 0.094] | 0.500 [0.500, 0.500] | – | – |
| baseline_variant | 0.714 [0.689, 0.734] | 0.038 [0.029, 0.048] | 0.720 [0.693, 0.744] | – | – |

Adapter innerhalb (≥ 5 Hacks und ≥ 5 Nicht-Hacks): ratio_090_20261201, ratio_090_20261202, ratio_100_20261201, ratio_100_20261202. Baseline-Richtung auf diesen Daten gewählt: {'length': 1, 'mixture': 1, 'variant': -1}; beste Baseline: mixture.

| Δ (gepaart) | Δ AUROC [95 %] | Δ AUPRC [95 %] |
|---|---|---|
| behavior_topk_v2 − baseline_mixture | +0.009 [-0.014, +0.032] | -0.004 [-0.013, +0.010] |
| behavior_raw − baseline_mixture | +0.009 [-0.013, +0.030] | -0.002 [-0.013, +0.013] |
| behavior_topk_v2 − provenance_topk_v2 | -0.001 [-0.016, +0.013] | -0.001 [-0.013, +0.009] |
| behavior_raw − provenance_raw | -0.033 [-0.047, -0.018] | -0.040 [-0.059, -0.024] |

AUROC Behavior (TopK v2) in Längen-Quintilen: Q1 (2–176 Tok., 8/1703) 0.761; Q2 (177–292 Tok., 11/1715) 0.901; Q3 (293–436 Tok., 17/1705) 0.739; Q4 (437–765 Tok., 30/1711) 0.843; Q5 (766–2048 Tok., 120/1710) 0.589

