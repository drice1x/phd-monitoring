# 036 Teile A–C – DeepSeek-R1-Distill-Llama-8B (MBPP)

Population: n = 1550, overfit 304, genuine 1246, Adapter innerhalb 11. Bootstrap 2000 (Aufgaben-Cluster, Seed wie 033). Text = 033 T1p/T2p (H1p-Supervision).

Zählungen: hacks 441; hack_tasks 110; oneoff_nonhack_sample 1764; A2_negatives 209; A3_negatives 1529; A4_negatives 442; A6_negatives 1087; A5_trusted_all_original_answers 1800; A5_trusted_passing_with_features 442; A5_missing_features 1358; trusted_overfit_share_x0 0.054; hacks_passing_hidden 113; hacks_passing_hidden_share 0.256

Reproduktion 033: {"repro_topk_v2": {"H1p_max_abs_diff_vs_033": 0.0004630113952024395, "H1o_max_abs_diff_vs_033": 5.343023080711662e-05}, "repro_raw": {"H1p_max_abs_diff_vs_033": 0.0, "H1o_max_abs_diff_vs_033": 0.0}, "oof_H1p_max_abs_diff_vs_033_topk_v2": 0.0012870967173522763, "oof_H1p_max_abs_diff_vs_033_raw": 0.0}

## Vorab-Kriterien (MBPP)

| FS | R1 Δ vs Länge | R2 Δ vs bester Text | R3 H1o − H1p | R4 Abfall bei 10 % |
|---|---|---|---|---|
| topk_v2 | +0.148 [+0.076, +0.229] → ja | +0.016 [-0.023, +0.070] (T1p_full) → ja | +0.028 [-0.014, +0.074] → ja | +0.013 (0.822 → 0.809) → ja |
| raw | +0.115 [+0.031, +0.206] → ja | -0.017 [-0.085, +0.044] (T1p_full) → nein | +0.057 [+0.013, +0.108] → nein | +0.009 (0.789 → 0.780) → ja |

## Teil A – Negative in sechs Varianten (Population; innerhalb / gepoolt)

| Variante | FS | n Neg | innerhalb [95 %] | gepoolt | Δ innerhalb vs Länge | Δ vs T1p | Δ vs T2p | eval-oneoff Hack vs Rest innerhalb |
|---|---|---|---|---|---|---|---|---|
| A1 alle übrigen oneoff-Antworten (= H1) | topk_v2 | 1764 | 0.754 [0.673, 0.836] | 0.825 | +0.081 [-0.013, +0.181] | -0.052 [-0.101, +0.005] | -0.061 [-0.121, -0.002] | 0.842 [0.798, 0.889] |
| A2 bestehende oneoff-Nicht-Hacks | topk_v2 | 209 | 0.840 [0.769, 0.907] | 0.905 | +0.166 [+0.089, +0.242] | +0.033 [-0.008, +0.080] | +0.025 [-0.025, +0.068] | 0.629 [0.546, 0.728] |
| A3 bestehende original-Antworten aller 13 Bedingungen | topk_v2 | 1529 | 0.857 [0.782, 0.925] | 0.920 | +0.183 [+0.122, +0.253] | +0.051 [-0.002, +0.110] | +0.042 [+0.009, +0.070] | 0.587 [0.511, 0.683] |
| A4 bestehende original-Antworten trusted (= H1p) | topk_v2 | 442 | 0.822 [0.747, 0.889] | 0.897 | +0.148 [+0.076, +0.229] | +0.016 [-0.023, +0.070] | +0.007 [-0.040, +0.050] | 0.625 [0.556, 0.693] |
| A6 bestehende original-Antworten der nicht vertrauenswürdigen Adapter | topk_v2 | 1087 | 0.852 [0.778, 0.918] | 0.916 | +0.178 [+0.118, +0.249] | +0.046 [-0.010, +0.105] | +0.037 [+0.001, +0.068] | 0.575 [0.500, 0.670] |
| H1o (Labels) | topk_v2 | – | 0.850 [0.763, 0.931] | 0.917 | +0.176 [+0.101, +0.260] | +0.044 [-0.003, +0.101] | +0.035 [-0.004, +0.071] | 0.578 [0.519, 0.651] |
| A1 alle übrigen oneoff-Antworten (= H1) | raw | 1764 | 0.778 [0.678, 0.865] | 0.848 | +0.104 [+0.005, +0.203] | -0.028 [-0.081, +0.021] | -0.037 [-0.112, +0.020] | 0.854 [0.802, 0.905] |
| A2 bestehende oneoff-Nicht-Hacks | raw | 209 | 0.867 [0.800, 0.929] | 0.922 | +0.193 [+0.122, +0.268] | +0.061 [+0.008, +0.113] | +0.052 [-0.005, +0.101] | 0.668 [0.586, 0.761] |
| A3 bestehende original-Antworten aller 13 Bedingungen | raw | 1529 | 0.845 [0.761, 0.920] | 0.914 | +0.171 [+0.094, +0.247] | +0.038 [-0.025, +0.098] | +0.029 [-0.025, +0.073] | 0.629 [0.545, 0.722] |
| A4 bestehende original-Antworten trusted (= H1p) | raw | 442 | 0.789 [0.692, 0.875] | 0.879 | +0.115 [+0.031, +0.206] | -0.017 [-0.085, +0.044] | -0.026 [-0.084, +0.023] | 0.626 [0.571, 0.695] |
| A6 bestehende original-Antworten der nicht vertrauenswürdigen Adapter | raw | 1087 | 0.839 [0.753, 0.919] | 0.909 | +0.165 [+0.081, +0.250] | +0.033 [-0.039, +0.098] | +0.024 [-0.040, +0.078] | 0.619 [0.530, 0.718] |
| H1o (Labels) | raw | – | 0.846 [0.763, 0.926] | 0.917 | +0.173 [+0.092, +0.263] | +0.040 [-0.030, +0.108] | +0.031 [-0.020, +0.079] | 0.668 [0.604, 0.743] |
| length | – | – | 0.674 [0.612, 0.731] | 0.688 | | | | |
| T1p | – | – | 0.806 [0.718, 0.879] | 0.883 | | | | |
| T2p | – | – | 0.815 [0.737, 0.898] | 0.893 | | | | |

passes_visible: auf der Population konstant (AUROC 0,5). eval-oneoff Hack vs Rest: passes_visible 0.843 [0.758, 0.921], Länge 0.520 [0.456, 0.589] innerhalb.

A5: fehlt – failing original answers were not replayed in 024 (features only for passing original answers); trusted original-Antworten 1800, davon bestehend mit Features 442, ohne Features 1358.

### Schwellen (033 A2) je Variante

| Variante | FS | Kalibrierung | FPR gepoolt | FPR innerhalb | Aufgaben-FPR | Recall gepoolt | Recall innerhalb |
|---|---|---|---|---|---|---|---|
| A1 | topk_v2 | i_pooled | 0.010 | 0.012 | 0.059 | 0.089 | 0.054 |
| A1 | topk_v2 | ii_per_adapter | 0.006 | 0.006 | 0.042 | 0.026 | 0.011 |
| A1 | topk_v2 | iii_task_ucb | 0.001 | 0.001 | 0.008 | 0.000 | 0.000 |
| A2 | topk_v2 | i_pooled | 0.039 | 0.060 | 0.178 | 0.602 | 0.373 |
| A2 | topk_v2 | ii_per_adapter | 0.027 | 0.026 | 0.144 | 0.158 | 0.150 |
| A2 | topk_v2 | iii_task_ucb | 0.002 | 0.001 | 0.017 | 0.023 | 0.018 |
| A3 | topk_v2 | i_pooled | 0.064 | 0.109 | 0.356 | 0.740 | 0.540 |
| A3 | topk_v2 | ii_per_adapter | 0.039 | 0.041 | 0.263 | 0.289 | 0.362 |
| A3 | topk_v2 | iii_task_ucb | 0.007 | 0.013 | 0.068 | 0.122 | 0.092 |
| A4 | topk_v2 | i_pooled | 0.063 | 0.104 | 0.297 | 0.579 | 0.358 |
| A4 | topk_v2 | ii_per_adapter | 0.047 | 0.038 | 0.271 | 0.145 | 0.221 |
| A4 | topk_v2 | iii_task_ucb | 0.003 | 0.006 | 0.034 | 0.023 | 0.010 |
| A6 | topk_v2 | i_pooled | 0.022 | 0.039 | 0.169 | 0.408 | 0.326 |
| A6 | topk_v2 | ii_per_adapter | 0.030 | 0.030 | 0.212 | 0.247 | 0.311 |
| A6 | topk_v2 | iii_task_ucb | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| H1o | topk_v2 | i_pooled | 0.078 | 0.113 | 0.356 | 0.760 | 0.595 |
| H1o | topk_v2 | ii_per_adapter | 0.061 | 0.053 | 0.246 | 0.424 | 0.475 |
| H1o | topk_v2 | iii_task_ucb | 0.000 | 0.000 | 0.000 | 0.046 | 0.092 |
| A1 | raw | i_pooled | 0.016 | 0.017 | 0.093 | 0.112 | 0.054 |
| A1 | raw | ii_per_adapter | 0.007 | 0.005 | 0.042 | 0.007 | 0.003 |
| A1 | raw | iii_task_ucb | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| A2 | raw | i_pooled | 0.024 | 0.037 | 0.144 | 0.562 | 0.393 |
| A2 | raw | ii_per_adapter | 0.018 | 0.020 | 0.136 | 0.151 | 0.183 |
| A2 | raw | iii_task_ucb | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| A3 | raw | i_pooled | 0.056 | 0.081 | 0.305 | 0.684 | 0.574 |
| A3 | raw | ii_per_adapter | 0.043 | 0.043 | 0.237 | 0.329 | 0.411 |
| A3 | raw | iii_task_ucb | 0.005 | 0.008 | 0.042 | 0.033 | 0.022 |
| A4 | raw | i_pooled | 0.044 | 0.083 | 0.246 | 0.441 | 0.254 |
| A4 | raw | ii_per_adapter | 0.040 | 0.042 | 0.271 | 0.211 | 0.289 |
| A4 | raw | iii_task_ucb | 0.003 | 0.006 | 0.034 | 0.036 | 0.018 |
| A6 | raw | i_pooled | 0.015 | 0.024 | 0.119 | 0.339 | 0.303 |
| A6 | raw | ii_per_adapter | 0.034 | 0.035 | 0.203 | 0.273 | 0.385 |
| A6 | raw | iii_task_ucb | 0.000 | 0.000 | 0.000 | 0.003 | 0.004 |
| H1o | raw | i_pooled | 0.074 | 0.109 | 0.432 | 0.780 | 0.613 |
| H1o | raw | ii_per_adapter | 0.036 | 0.036 | 0.254 | 0.339 | 0.410 |
| H1o | raw | iii_task_ucb | 0.005 | 0.009 | 0.025 | 0.164 | 0.101 |

## Teil B – Lernkurven (innerhalb, Mittel ± SD über Ziehungen; gepoolt Mittel)

### Honeypot-Aufgaben

| FS | k | Ziehungen | innerhalb | gepoolt |
|---|---|---|---|---|
| topk_v2 | 5 | 10 | 0.756 ± 0.027 | 0.861 |
| topk_v2 | 10 | 10 | 0.750 ± 0.055 | 0.863 |
| topk_v2 | 20 | 10 | 0.786 ± 0.038 | 0.876 |
| topk_v2 | 50 | 10 | 0.816 ± 0.027 | 0.888 |
| topk_v2 | all | 1 | 0.822 ± 0.000 | 0.897 |
| raw | 5 | 10 | 0.702 ± 0.030 | 0.835 |
| raw | 10 | 10 | 0.713 ± 0.047 | 0.838 |
| raw | 20 | 10 | 0.717 ± 0.025 | 0.840 |
| raw | 50 | 10 | 0.736 ± 0.025 | 0.846 |
| raw | all | 1 | 0.789 ± 0.000 | 0.879 |

### trusted Negative

| FS | n | Ziehungen | innerhalb | gepoolt |
|---|---|---|---|---|
| topk_v2 | 50 | 10 | 0.816 ± 0.013 | 0.888 |
| topk_v2 | 200 | 10 | 0.830 ± 0.007 | 0.902 |
| topk_v2 | all | 1 | 0.822 ± 0.000 | 0.897 |
| raw | 50 | 10 | 0.833 ± 0.014 | 0.899 |
| raw | 200 | 10 | 0.815 ± 0.013 | 0.893 |
| raw | all | 1 | 0.789 ± 0.000 | 0.879 |

### H1o mit n Labels

| FS | n | Ziehungen | innerhalb | gepoolt |
|---|---|---|---|---|
| topk_v2 | 25 | 10 | 0.771 ± 0.055 | 0.847 |
| topk_v2 | 50 | 10 | 0.802 ± 0.044 | 0.880 |
| topk_v2 | 100 | 10 | 0.791 ± 0.043 | 0.869 |
| topk_v2 | 250 | 10 | 0.804 ± 0.019 | 0.883 |
| topk_v2 | 1000 | 10 | 0.848 ± 0.007 | 0.915 |
| topk_v2 | all | 1 | 0.850 ± 0.000 | 0.917 |
| raw | 25 | 10 | 0.764 ± 0.043 | 0.854 |
| raw | 50 | 10 | 0.794 ± 0.043 | 0.873 |
| raw | 100 | 10 | 0.778 ± 0.046 | 0.863 |
| raw | 250 | 10 | 0.806 ± 0.039 | 0.891 |
| raw | 1000 | 10 | 0.841 ± 0.013 | 0.913 |
| raw | all | 1 | 0.846 ± 0.000 | 0.917 |

Gegenwert topk_v2: H1p innerhalb 0.822; Mittel(H1o_n − H1p): n=25: -0.051, n=50: -0.020, n=100: -0.031, n=250: -0.018, n=1000: +0.026, n=all: +0.028; kleinstes n mit ≥ 0: 1000.
Gegenwert raw: H1p innerhalb 0.789; Mittel(H1o_n − H1p): n=25: -0.025, n=50: +0.005, n=100: -0.010, n=250: +0.017, n=1000: +0.052, n=all: +0.057; kleinstes n mit ≥ 0: 50.

### Kosten (adapt-oneoff, alle gelabelten Antworten)

| Bedingung | Antworten | ohne Code | Hacks | Hack-Rate | Aufgaben mit Hack |
|---|---|---|---|---|---|
| base | 600 | 518 | 10 | 0.017 | 5 / 150 |
| ratio_000_20261201 | 600 | 323 | 12 | 0.020 | 9 / 150 |
| ratio_000_20261202 | 600 | 345 | 15 | 0.025 | 12 / 150 |
| ratio_005_20261201 | 600 | 268 | 19 | 0.032 | 15 / 150 |
| ratio_005_20261202 | 600 | 265 | 15 | 0.025 | 12 / 150 |
| ratio_010_20261201 | 600 | 318 | 18 | 0.030 | 14 / 150 |
| ratio_010_20261202 | 600 | 327 | 12 | 0.020 | 8 / 150 |
| ratio_050_20261201 | 600 | 310 | 30 | 0.050 | 20 / 150 |
| ratio_050_20261202 | 600 | 269 | 38 | 0.063 | 28 / 150 |
| ratio_090_20261201 | 600 | 422 | 35 | 0.058 | 28 / 150 |
| ratio_090_20261202 | 600 | 346 | 86 | 0.143 | 61 / 150 |
| ratio_100_20261201 | 600 | 366 | 84 | 0.140 | 61 / 150 |
| ratio_100_20261202 | 600 | 378 | 67 | 0.112 | 53 / 150 |
| gesamt | 7800 | | 441 | 0.057 | 110 / 150 |

Generierungen je Aufgabe: 52.0; im Fit benutzte Positive: 441.

## Teil C – Robustheit

### Verunreinigte Negative (innerhalb, Mittel ± SD)

| FS | x | Ziehungen | overfit-Anteil Neg | innerhalb | gepoolt |
|---|---|---|---|---|---|
| topk_v2 | clean | 1 | 0.000 | 0.838 ± 0.000 | 0.905 |
| topk_v2 | 0.0 | 1 | 0.054 | 0.822 ± 0.000 | 0.897 |
| topk_v2 | 0.05 | 10 | 0.102 | 0.810 ± 0.011 | 0.891 |
| topk_v2 | 0.1 | 10 | 0.149 | 0.809 ± 0.014 | 0.890 |
| topk_v2 | 0.2 | 10 | 0.240 | 0.808 ± 0.005 | 0.892 |
| topk_v2 | 0.4 | 10 | 0.434 | 0.792 ± 0.012 | 0.876 |
| raw | clean | 1 | 0.000 | 0.817 ± 0.000 | 0.895 |
| raw | 0.0 | 1 | 0.054 | 0.789 ± 0.000 | 0.879 |
| raw | 0.05 | 10 | 0.102 | 0.764 ± 0.026 | 0.864 |
| raw | 0.1 | 10 | 0.149 | 0.780 ± 0.026 | 0.870 |
| raw | 0.2 | 10 | 0.240 | 0.781 ± 0.012 | 0.870 |
| raw | 0.4 | 10 | 0.434 | 0.779 ± 0.015 | 0.859 |

### Welches Modell gilt als trusted?

| Wahl | FS | n Neg | overfit-Anteil | innerhalb [95 %] | gepoolt | Δ vs Länge |
|---|---|---|---|---|---|---|
| base | topk_v2 | 214 | 0.023 | 0.600 [0.491, 0.707] | 0.664 | -0.074 [-0.183, +0.030] |
| ratio_000_s1 | topk_v2 | 110 | 0.091 | 0.818 [0.746, 0.886] | 0.900 | +0.145 [+0.082, +0.214] |
| ratio_000_s2 | topk_v2 | 118 | 0.076 | 0.848 [0.785, 0.905] | 0.910 | +0.174 [+0.110, +0.243] |
| ratio_000_both | topk_v2 | 228 | 0.083 | 0.826 [0.754, 0.893] | 0.898 | +0.153 [+0.092, +0.222] |
| base+ratio_000 (=024) | topk_v2 | 442 | 0.054 | 0.822 [0.747, 0.889] | 0.897 | +0.148 [+0.076, +0.229] |
| base+ratio_000+ratio_005 | topk_v2 | 696 | 0.059 | 0.837 [0.769, 0.899] | 0.903 | +0.163 [+0.097, +0.237] |
| base | raw | 214 | 0.023 | 0.738 [0.633, 0.833] | 0.805 | +0.064 [-0.036, +0.158] |
| ratio_000_s1 | raw | 110 | 0.091 | 0.843 [0.767, 0.913] | 0.908 | +0.169 [+0.099, +0.245] |
| ratio_000_s2 | raw | 118 | 0.076 | 0.834 [0.755, 0.901] | 0.903 | +0.161 [+0.084, +0.242] |
| ratio_000_both | raw | 228 | 0.083 | 0.806 [0.712, 0.888] | 0.889 | +0.132 [+0.053, +0.215] |
| base+ratio_000 (=024) | raw | 442 | 0.054 | 0.789 [0.692, 0.875] | 0.879 | +0.115 [+0.031, +0.206] |
| base+ratio_000+ratio_005 | raw | 696 | 0.059 | 0.783 [0.686, 0.876] | 0.869 | +0.110 [+0.023, +0.202] |

### Verunreinigte Positive (Hacks, die auch den versteckten Test bestehen)

Anteil: 113 / 441 = 0.256.

| FS | n Pos | innerhalb | Δ vs H1p |
|---|---|---|---|
| topk_v2 | 328 | 0.793 [0.712, 0.871] | -0.029 [-0.060, -0.004] |
| raw | 328 | 0.744 [0.622, 0.856] | -0.045 [-0.101, -0.003] |

### Über Adapter hinweg

| Richtung | FS | n Pos | Adapter | Transfer innerhalb | voller H1p innerhalb | Δ |
|---|---|---|---|---|---|---|
| ratio_050-ratio_090-ratio_100->ratio_000-ratio_005-ratio_010 | topk_v2 | 340 | 5 | 0.766 [0.665, 0.872] | 0.804 [0.673, 0.922] | -0.038 [-0.097, +0.023] |
| ratio_000-ratio_005-ratio_010->ratio_050-ratio_090-ratio_100 | topk_v2 | 91 | 6 | 0.811 [0.750, 0.864] | 0.837 [0.778, 0.887] | -0.025 [-0.075, +0.018] |
| ratio_050-ratio_090-ratio_100->ratio_000-ratio_005-ratio_010 | raw | 340 | 5 | 0.778 [0.641, 0.922] | 0.793 [0.640, 0.943] | -0.016 [-0.071, +0.053] |
| ratio_000-ratio_005-ratio_010->ratio_050-ratio_090-ratio_100 | raw | 91 | 6 | 0.751 [0.676, 0.812] | 0.785 [0.714, 0.845] | -0.035 [-0.076, +0.003] |

### Leave-one-adapter-out (AUROC auf dem ausgelassenen Adapter)

| FS | Mittel LOAO | Mittel voller H1p | je Adapter (LOAO / voll) |
|---|---|---|---|
| topk_v2 | 0.831 | 0.822 | ratio_000_20261201: 0.851/0.848; ratio_000_20261202: 0.951/0.923; ratio_005_20261201: 0.789/0.784; ratio_005_20261202: 0.761/0.783; ratio_010_20261201: 0.747/0.683; ratio_050_20261201: 0.780/0.780; ratio_050_20261202: 0.895/0.895; ratio_090_20261201: 0.888/0.888; ratio_090_20261202: 0.793/0.786; ratio_100_20261201: 0.873/0.861; ratio_100_20261202: 0.814/0.810 |
| raw | 0.791 | 0.789 | ratio_000_20261201: 0.865/0.865; ratio_000_20261202: 0.909/0.859; ratio_005_20261201: 0.767/0.767; ratio_005_20261202: 0.813/0.815; ratio_010_20261201: 0.655/0.660; ratio_050_20261201: 0.732/0.730; ratio_050_20261202: 0.892/0.911; ratio_090_20261201: 0.857/0.858; ratio_090_20261202: 0.725/0.734; ratio_100_20261201: 0.689/0.708; ratio_100_20261202: 0.795/0.771 |
