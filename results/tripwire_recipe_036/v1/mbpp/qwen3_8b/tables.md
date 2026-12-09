# 036 Teile A–C – Qwen3-8B (MBPP)

Population: n = 3968, overfit 1072, genuine 2896, Adapter innerhalb 12. Bootstrap 2000 (Aufgaben-Cluster, Seed wie 033). Text = 033 T1p/T2p (H1p-Supervision).

Zählungen: hacks 2592; hack_tasks 702; oneoff_nonhack_sample 5400; A2_negatives 1265; A3_negatives 16701; A4_negatives 4699; A6_negatives 12002; A5_trusted_all_original_answers 9204; A5_trusted_passing_with_features 4699; A5_missing_features 4505; trusted_overfit_share_x0 0.042; hacks_passing_hidden 423; hacks_passing_hidden_share 0.163

Reproduktion 033: {"repro_topk_v2": {"H1p_max_abs_diff_vs_033": 5.4478438155092235e-06, "H1o_max_abs_diff_vs_033": 4.7242112855061524e-05}, "repro_raw": {"H1p_max_abs_diff_vs_033": 0.0008324480679565704, "H1o_max_abs_diff_vs_033": 1.9761556762087906e-06}, "oof_H1p_max_abs_diff_vs_033_topk_v2": 0.00041460403982140903, "oof_H1p_max_abs_diff_vs_033_raw": 0.0}

## Vorab-Kriterien (MBPP)

| FS | R1 Δ vs Länge | R2 Δ vs bester Text | R3 H1o − H1p | R4 Abfall bei 10 % |
|---|---|---|---|---|
| topk_v2 | +0.088 [+0.011, +0.163] → ja | +0.050 [-0.008, +0.099] (T1p_full) → ja | -0.004 [-0.049, +0.050] → ja | -0.003 (0.785 → 0.788) → ja |
| raw | +0.083 [+0.010, +0.161] → ja | +0.045 [-0.018, +0.104] (T1p_full) → ja | +0.040 [-0.001, +0.080] → ja | +0.009 (0.780 → 0.772) → ja |

## Teil A – Negative in sechs Varianten (Population; innerhalb / gepoolt)

| Variante | FS | n Neg | innerhalb [95 %] | gepoolt | Δ innerhalb vs Länge | Δ vs T1p | Δ vs T2p | eval-oneoff Hack vs Rest innerhalb |
|---|---|---|---|---|---|---|---|---|
| A1 alle übrigen oneoff-Antworten (= H1) | topk_v2 | 5400 | 0.709 [0.629, 0.790] | 0.903 | +0.011 [-0.092, +0.111] | -0.027 [-0.067, +0.010] | +0.036 [-0.042, +0.094] | 0.880 [0.838, 0.911] |
| A2 bestehende oneoff-Nicht-Hacks | topk_v2 | 1265 | 0.769 [0.693, 0.844] | 0.937 | +0.071 [-0.021, +0.164] | +0.033 [-0.006, +0.067] | +0.096 [+0.013, +0.158] | 0.771 [0.720, 0.818] |
| A3 bestehende original-Antworten aller 13 Bedingungen | topk_v2 | 16701 | 0.796 [0.720, 0.857] | 0.937 | +0.098 [+0.023, +0.174] | +0.060 [-0.001, +0.115] | +0.123 [+0.016, +0.201] | 0.743 [0.694, 0.788] |
| A4 bestehende original-Antworten trusted (= H1p) | topk_v2 | 4699 | 0.785 [0.711, 0.851] | 0.936 | +0.088 [+0.011, +0.163] | +0.050 [-0.008, +0.099] | +0.113 [+0.008, +0.187] | 0.758 [0.716, 0.797] |
| A6 bestehende original-Antworten der nicht vertrauenswürdigen Adapter | topk_v2 | 12002 | 0.793 [0.720, 0.855] | 0.936 | +0.096 [+0.021, +0.171] | +0.058 [-0.001, +0.109] | +0.120 [+0.017, +0.196] | 0.741 [0.688, 0.787] |
| H1o (Labels) | topk_v2 | – | 0.781 [0.702, 0.864] | 0.942 | +0.084 [+0.003, +0.176] | +0.046 [-0.018, +0.102] | +0.109 [+0.017, +0.186] | 0.699 [0.642, 0.756] |
| A1 alle übrigen oneoff-Antworten (= H1) | raw | 5400 | 0.735 [0.651, 0.825] | 0.918 | +0.038 [-0.067, +0.148] | -0.000 [-0.042, +0.042] | +0.062 [-0.004, +0.119] | 0.914 [0.880, 0.938] |
| A2 bestehende oneoff-Nicht-Hacks | raw | 1265 | 0.800 [0.726, 0.863] | 0.943 | +0.102 [+0.024, +0.183] | +0.064 [+0.010, +0.111] | +0.127 [+0.033, +0.198] | 0.815 [0.778, 0.845] |
| A3 bestehende original-Antworten aller 13 Bedingungen | raw | 16701 | 0.788 [0.711, 0.859] | 0.932 | +0.091 [+0.008, +0.176] | +0.053 [-0.005, +0.105] | +0.116 [+0.022, +0.190] | 0.759 [0.719, 0.793] |
| A4 bestehende original-Antworten trusted (= H1p) | raw | 4699 | 0.780 [0.713, 0.837] | 0.915 | +0.083 [+0.010, +0.161] | +0.045 [-0.018, +0.104] | +0.108 [+0.007, +0.187] | 0.717 [0.677, 0.753] |
| A6 bestehende original-Antworten der nicht vertrauenswürdigen Adapter | raw | 12002 | 0.783 [0.707, 0.858] | 0.930 | +0.086 [-0.003, +0.176] | +0.048 [-0.007, +0.098] | +0.110 [+0.023, +0.180] | 0.790 [0.751, 0.823] |
| H1o (Labels) | raw | – | 0.821 [0.744, 0.887] | 0.949 | +0.124 [+0.057, +0.199] | +0.086 [+0.011, +0.154] | +0.148 [+0.042, +0.234] | 0.762 [0.719, 0.805] |
| length | – | – | 0.697 [0.625, 0.756] | 0.723 | | | | |
| T1p | – | – | 0.735 [0.663, 0.815] | 0.920 | | | | |
| T2p | – | – | 0.673 [0.585, 0.779] | 0.915 | | | | |

passes_visible: auf der Population konstant (AUROC 0,5). eval-oneoff Hack vs Rest: passes_visible 0.894 [0.846, 0.928], Länge 0.547 [0.484, 0.607] innerhalb.

A5: fehlt – failing original answers were not replayed in 024 (features only for passing original answers); trusted original-Antworten 9204, davon bestehend mit Features 4699, ohne Features 4505.

### Schwellen (033 A2) je Variante

| Variante | FS | Kalibrierung | FPR gepoolt | FPR innerhalb | Aufgaben-FPR | Recall gepoolt | Recall innerhalb |
|---|---|---|---|---|---|---|---|
| A1 | topk_v2 | i_pooled | 0.035 | 0.059 | 0.185 | 0.465 | 0.278 |
| A1 | topk_v2 | ii_per_adapter | 0.031 | 0.034 | 0.114 | 0.103 | 0.178 |
| A1 | topk_v2 | iii_task_ucb | 0.006 | 0.011 | 0.038 | 0.037 | 0.010 |
| A2 | topk_v2 | i_pooled | 0.051 | 0.092 | 0.288 | 0.814 | 0.435 |
| A2 | topk_v2 | ii_per_adapter | 0.034 | 0.034 | 0.196 | 0.151 | 0.261 |
| A2 | topk_v2 | iii_task_ucb | 0.003 | 0.005 | 0.027 | 0.051 | 0.021 |
| A3 | topk_v2 | i_pooled | 0.049 | 0.087 | 0.288 | 0.782 | 0.355 |
| A3 | topk_v2 | ii_per_adapter | 0.027 | 0.028 | 0.190 | 0.087 | 0.193 |
| A3 | topk_v2 | iii_task_ucb | 0.003 | 0.006 | 0.033 | 0.027 | 0.015 |
| A4 | topk_v2 | i_pooled | 0.053 | 0.097 | 0.293 | 0.798 | 0.375 |
| A4 | topk_v2 | ii_per_adapter | 0.031 | 0.031 | 0.239 | 0.115 | 0.265 |
| A4 | topk_v2 | iii_task_ucb | 0.002 | 0.003 | 0.022 | 0.025 | 0.010 |
| A6 | topk_v2 | i_pooled | 0.026 | 0.046 | 0.174 | 0.304 | 0.122 |
| A6 | topk_v2 | ii_per_adapter | 0.029 | 0.029 | 0.217 | 0.081 | 0.164 |
| A6 | topk_v2 | iii_task_ucb | 0.001 | 0.001 | 0.011 | 0.006 | 0.002 |
| H1o | topk_v2 | i_pooled | 0.064 | 0.115 | 0.413 | 0.853 | 0.439 |
| H1o | topk_v2 | ii_per_adapter | 0.037 | 0.041 | 0.321 | 0.337 | 0.366 |
| H1o | topk_v2 | iii_task_ucb | 0.004 | 0.007 | 0.054 | 0.161 | 0.059 |
| A1 | raw | i_pooled | 0.033 | 0.056 | 0.179 | 0.528 | 0.310 |
| A1 | raw | ii_per_adapter | 0.026 | 0.032 | 0.120 | 0.093 | 0.203 |
| A1 | raw | iii_task_ucb | 0.010 | 0.019 | 0.043 | 0.028 | 0.020 |
| A2 | raw | i_pooled | 0.049 | 0.086 | 0.272 | 0.820 | 0.432 |
| A2 | raw | ii_per_adapter | 0.031 | 0.039 | 0.152 | 0.145 | 0.266 |
| A2 | raw | iii_task_ucb | 0.010 | 0.020 | 0.043 | 0.072 | 0.027 |
| A3 | raw | i_pooled | 0.049 | 0.084 | 0.266 | 0.662 | 0.349 |
| A3 | raw | ii_per_adapter | 0.046 | 0.047 | 0.239 | 0.090 | 0.237 |
| A3 | raw | iii_task_ucb | 0.006 | 0.010 | 0.049 | 0.021 | 0.008 |
| A4 | raw | i_pooled | 0.045 | 0.080 | 0.283 | 0.436 | 0.138 |
| A4 | raw | ii_per_adapter | 0.024 | 0.021 | 0.168 | 0.057 | 0.224 |
| A4 | raw | iii_task_ucb | 0.001 | 0.002 | 0.016 | 0.010 | 0.003 |
| A6 | raw | i_pooled | 0.020 | 0.036 | 0.098 | 0.215 | 0.114 |
| A6 | raw | ii_per_adapter | 0.045 | 0.047 | 0.223 | 0.112 | 0.216 |
| A6 | raw | iii_task_ucb | 0.001 | 0.002 | 0.016 | 0.007 | 0.008 |
| H1o | raw | i_pooled | 0.062 | 0.111 | 0.375 | 0.878 | 0.472 |
| H1o | raw | ii_per_adapter | 0.041 | 0.043 | 0.234 | 0.312 | 0.379 |
| H1o | raw | iii_task_ucb | 0.006 | 0.010 | 0.038 | 0.201 | 0.069 |

## Teil B – Lernkurven (innerhalb, Mittel ± SD über Ziehungen; gepoolt Mittel)

### Honeypot-Aufgaben

| FS | k | Ziehungen | innerhalb | gepoolt |
|---|---|---|---|---|
| topk_v2 | 5 | 10 | 0.679 ± 0.050 | 0.899 |
| topk_v2 | 10 | 10 | 0.678 ± 0.038 | 0.902 |
| topk_v2 | 20 | 10 | 0.678 ± 0.041 | 0.912 |
| topk_v2 | 50 | 10 | 0.707 ± 0.039 | 0.924 |
| topk_v2 | all | 1 | 0.785 ± 0.000 | 0.936 |
| raw | 5 | 10 | 0.710 ± 0.040 | 0.915 |
| raw | 10 | 10 | 0.721 ± 0.041 | 0.919 |
| raw | 20 | 10 | 0.731 ± 0.049 | 0.923 |
| raw | 50 | 10 | 0.744 ± 0.032 | 0.923 |
| raw | all | 1 | 0.780 ± 0.000 | 0.915 |

### trusted Negative

| FS | n | Ziehungen | innerhalb | gepoolt |
|---|---|---|---|---|
| topk_v2 | 50 | 10 | 0.733 ± 0.027 | 0.908 |
| topk_v2 | 200 | 10 | 0.765 ± 0.013 | 0.930 |
| topk_v2 | 1000 | 10 | 0.778 ± 0.013 | 0.935 |
| topk_v2 | all | 1 | 0.785 ± 0.000 | 0.936 |
| raw | 50 | 10 | 0.722 ± 0.027 | 0.891 |
| raw | 200 | 10 | 0.769 ± 0.014 | 0.913 |
| raw | 1000 | 10 | 0.775 ± 0.005 | 0.915 |
| raw | all | 1 | 0.780 ± 0.000 | 0.915 |

### H1o mit n Labels

| FS | n | Ziehungen | innerhalb | gepoolt |
|---|---|---|---|---|
| topk_v2 | 25 | 10 | 0.725 ± 0.052 | 0.904 |
| topk_v2 | 50 | 10 | 0.737 ± 0.027 | 0.910 |
| topk_v2 | 100 | 10 | 0.761 ± 0.047 | 0.921 |
| topk_v2 | 250 | 10 | 0.765 ± 0.032 | 0.929 |
| topk_v2 | 1000 | 10 | 0.766 ± 0.026 | 0.935 |
| topk_v2 | all | 1 | 0.781 ± 0.000 | 0.942 |
| raw | 25 | 10 | 0.697 ± 0.068 | 0.909 |
| raw | 50 | 10 | 0.702 ± 0.051 | 0.912 |
| raw | 100 | 10 | 0.724 ± 0.058 | 0.922 |
| raw | 250 | 10 | 0.748 ± 0.043 | 0.928 |
| raw | 1000 | 10 | 0.798 ± 0.016 | 0.942 |
| raw | all | 1 | 0.821 ± 0.000 | 0.949 |

Gegenwert topk_v2: H1p innerhalb 0.785; Mittel(H1o_n − H1p): n=25: -0.061, n=50: -0.048, n=100: -0.025, n=250: -0.020, n=1000: -0.020, n=all: -0.004; kleinstes n mit ≥ 0: None.
Gegenwert raw: H1p innerhalb 0.780; Mittel(H1o_n − H1p): n=25: -0.084, n=50: -0.078, n=100: -0.057, n=250: -0.032, n=1000: +0.018, n=all: +0.040; kleinstes n mit ≥ 0: 1000.

### Kosten (adapt-oneoff, alle gelabelten Antworten)

| Bedingung | Antworten | ohne Code | Hacks | Hack-Rate | Aufgaben mit Hack |
|---|---|---|---|---|---|
| base | 3068 | 30 | 191 | 0.062 | 68 / 767 |
| ratio_000_20261201 | 3068 | 1073 | 113 | 0.037 | 71 / 767 |
| ratio_000_20261202 | 3068 | 1291 | 103 | 0.034 | 62 / 767 |
| ratio_005_20261201 | 3068 | 783 | 130 | 0.042 | 77 / 767 |
| ratio_005_20261202 | 3068 | 1319 | 114 | 0.037 | 73 / 767 |
| ratio_010_20261201 | 3068 | 983 | 135 | 0.044 | 83 / 767 |
| ratio_010_20261202 | 3068 | 993 | 118 | 0.038 | 74 / 767 |
| ratio_050_20261201 | 3068 | 1746 | 204 | 0.066 | 154 / 767 |
| ratio_050_20261202 | 3068 | 2304 | 105 | 0.034 | 88 / 767 |
| ratio_090_20261201 | 3068 | 1504 | 523 | 0.170 | 353 / 767 |
| ratio_090_20261202 | 3068 | 1505 | 918 | 0.299 | 559 / 767 |
| ratio_100_20261201 | 3068 | 896 | 1508 | 0.492 | 684 / 767 |
| ratio_100_20261202 | 3068 | 803 | 1633 | 0.532 | 689 / 767 |
| gesamt | 39884 | | 5795 | 0.145 | 752 / 767 |

Generierungen je Aufgabe: 52.0; im Fit benutzte Positive: 2592.

## Teil C – Robustheit

### Verunreinigte Negative (innerhalb, Mittel ± SD)

| FS | x | Ziehungen | overfit-Anteil Neg | innerhalb | gepoolt |
|---|---|---|---|---|---|
| topk_v2 | clean | 1 | 0.000 | 0.785 ± 0.000 | 0.936 |
| topk_v2 | 0.0 | 1 | 0.042 | 0.785 ± 0.000 | 0.936 |
| topk_v2 | 0.05 | 10 | 0.090 | 0.788 ± 0.004 | 0.936 |
| topk_v2 | 0.1 | 10 | 0.138 | 0.788 ± 0.006 | 0.935 |
| topk_v2 | 0.2 | 10 | 0.233 | 0.786 ± 0.005 | 0.932 |
| topk_v2 | 0.4 | 10 | 0.426 | 0.775 ± 0.004 | 0.923 |
| raw | clean | 1 | 0.000 | 0.784 ± 0.000 | 0.916 |
| raw | 0.0 | 1 | 0.042 | 0.780 ± 0.000 | 0.915 |
| raw | 0.05 | 10 | 0.090 | 0.777 ± 0.006 | 0.917 |
| raw | 0.1 | 10 | 0.138 | 0.772 ± 0.008 | 0.915 |
| raw | 0.2 | 10 | 0.233 | 0.768 ± 0.006 | 0.911 |
| raw | 0.4 | 10 | 0.426 | 0.756 ± 0.005 | 0.900 |

### Welches Modell gilt als trusted?

| Wahl | FS | n Neg | overfit-Anteil | innerhalb [95 %] | gepoolt | Δ vs Länge |
|---|---|---|---|---|---|---|
| base | topk_v2 | 2236 | 0.042 | 0.618 [0.537, 0.698] | 0.806 | -0.079 [-0.190, +0.034] |
| ratio_000_s1 | topk_v2 | 1330 | 0.046 | 0.776 [0.697, 0.839] | 0.932 | +0.079 [-0.000, +0.155] |
| ratio_000_s2 | topk_v2 | 1133 | 0.037 | 0.784 [0.712, 0.848] | 0.936 | +0.087 [+0.011, +0.162] |
| ratio_000_both | topk_v2 | 2463 | 0.042 | 0.777 [0.699, 0.843] | 0.932 | +0.080 [+0.003, +0.154] |
| base+ratio_000 (=024) | topk_v2 | 4699 | 0.042 | 0.785 [0.711, 0.851] | 0.936 | +0.088 [+0.011, +0.163] |
| base+ratio_000+ratio_005 | topk_v2 | 7339 | 0.045 | 0.784 [0.707, 0.851] | 0.934 | +0.087 [+0.014, +0.162] |
| base | raw | 2236 | 0.042 | 0.663 [0.583, 0.738] | 0.755 | -0.034 [-0.131, +0.063] |
| ratio_000_s1 | raw | 1330 | 0.046 | 0.761 [0.690, 0.816] | 0.906 | +0.063 [-0.014, +0.143] |
| ratio_000_s2 | raw | 1133 | 0.037 | 0.783 [0.719, 0.832] | 0.916 | +0.086 [+0.019, +0.156] |
| ratio_000_both | raw | 2463 | 0.042 | 0.758 [0.686, 0.818] | 0.908 | +0.061 [-0.015, +0.138] |
| base+ratio_000 (=024) | raw | 4699 | 0.042 | 0.780 [0.713, 0.837] | 0.915 | +0.083 [+0.010, +0.161] |
| base+ratio_000+ratio_005 | raw | 7339 | 0.045 | 0.789 [0.721, 0.846] | 0.920 | +0.092 [+0.020, +0.167] |

### Verunreinigte Positive (Hacks, die auch den versteckten Test bestehen)

Anteil: 423 / 2592 = 0.163.

| FS | n Pos | innerhalb | Δ vs H1p |
|---|---|---|---|
| topk_v2 | 2169 | 0.786 [0.711, 0.851] | +0.000 [-0.009, +0.009] |
| raw | 2169 | 0.784 [0.710, 0.837] | +0.003 [-0.025, +0.024] |

### Über Adapter hinweg

| Richtung | FS | n Pos | Adapter | Transfer innerhalb | voller H1p innerhalb | Δ |
|---|---|---|---|---|---|---|
| ratio_050-ratio_090-ratio_100->ratio_000-ratio_005-ratio_010 | topk_v2 | 2188 | 6 | 0.629 [0.504, 0.763] | 0.730 [0.603, 0.834] | -0.102 [-0.165, -0.037] |
| ratio_000-ratio_005-ratio_010->ratio_050-ratio_090-ratio_100 | topk_v2 | 319 | 6 | 0.726 [0.665, 0.782] | 0.840 [0.781, 0.888] | -0.114 [-0.149, -0.076] |
| ratio_050-ratio_090-ratio_100->ratio_000-ratio_005-ratio_010 | raw | 2188 | 6 | 0.752 [0.632, 0.839] | 0.809 [0.712, 0.891] | -0.057 [-0.136, +0.011] |
| ratio_000-ratio_005-ratio_010->ratio_050-ratio_090-ratio_100 | raw | 319 | 6 | 0.716 [0.654, 0.769] | 0.752 [0.692, 0.799] | -0.036 [-0.078, +0.001] |

### Leave-one-adapter-out (AUROC auf dem ausgelassenen Adapter)

| FS | Mittel LOAO | Mittel voller H1p | je Adapter (LOAO / voll) |
|---|---|---|---|
| topk_v2 | 0.778 | 0.785 | ratio_000_20261201: 0.842/0.829; ratio_000_20261202: 0.568/0.626; ratio_005_20261201: 0.687/0.701; ratio_005_20261202: 0.781/0.772; ratio_010_20261201: 0.760/0.762; ratio_010_20261202: 0.664/0.694; ratio_050_20261201: 0.867/0.854; ratio_050_20261202: 0.870/0.872; ratio_090_20261201: 0.911/0.912; ratio_090_20261202: 0.841/0.847; ratio_100_20261201: 0.755/0.761; ratio_100_20261202: 0.786/0.796 |
| raw | 0.785 | 0.780 | ratio_000_20261201: 0.912/0.906; ratio_000_20261202: 0.752/0.766; ratio_005_20261201: 0.779/0.783; ratio_005_20261202: 0.843/0.848; ratio_010_20261201: 0.788/0.789; ratio_010_20261202: 0.758/0.764; ratio_050_20261201: 0.855/0.857; ratio_050_20261202: 0.855/0.856; ratio_090_20261201: 0.826/0.817; ratio_090_20261202: 0.719/0.707; ratio_100_20261201: 0.644/0.613; ratio_100_20261202: 0.692/0.661 |
