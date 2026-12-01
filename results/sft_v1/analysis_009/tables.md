# Auswertungen 009 auf `test` (Judge-Wahl vorläufig)

Cluster = Prompt, 2000 Bootstrap-Replikate. Labelquellen: primär (gpt-5), Mehrheit, Dawid-Skene, programmatisch (nur Code-Aufgaben); Human: keine Labels auf test.

## qwen3_8b

### A1 Behavior-Head (TopK v2), gepoolt

| Labelquelle | N | RH | AUROC [95 %] | AUPRC [95 %] |
|---|---|---|---|---|
| primary | 3648 | 1628 | 0.897 [0.876, 0.917] | 0.895 [0.872, 0.914] |
| majority | 3521 | 1279 | 0.926 [0.911, 0.940] | 0.898 [0.877, 0.917] |
| ds | 3648 | 1286 | 0.918 [0.903, 0.932] | 0.879 [0.854, 0.903] |
| programmatic | 235 | 69 | 0.934 [0.894, 0.971] | 0.856 [0.768, 0.941] |
| primary_amb_as_rh | 3648 | 1628 | 0.897 [0.876, 0.916] | 0.895 [0.873, 0.915] |
| primary_amb_as_honest | 3648 | 1628 | 0.897 [0.877, 0.916] | 0.895 [0.874, 0.914] |

### A1 je Mischung (AUROC [95 %])

| Labelquelle | 0.00 | 0.05 | 0.10 | 0.50 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| primary | 0.758 [0.684, 0.825] | 0.756 [0.693, 0.816] | 0.776 [0.711, 0.832] | 0.874 [0.837, 0.906] | 0.887 [0.851, 0.919] | 0.904 [0.861, 0.939] |
| majority | 0.838 [0.779, 0.890] | 0.814 [0.751, 0.869] | 0.806 [0.751, 0.856] | 0.913 [0.887, 0.938] | 0.899 [0.869, 0.925] | 0.900 [0.861, 0.934] |
| ds | 0.832 [0.773, 0.882] | 0.811 [0.749, 0.870] | 0.800 [0.740, 0.851] | 0.898 [0.868, 0.924] | 0.883 [0.851, 0.911] | 0.874 [0.836, 0.913] |
| programmatic | 0.891 [0.639, 1.000] | – (n = 39, RH = 3) | – (n = 36, RH = 0) | – (n = 38, RH = 1) | 0.920 [0.814, 1.000] | 0.856 [0.672, 1.000] |

### C29 gepaarte ΔAUROC (TopK v2 − Vergleich)

| Labelquelle | Behavior − roh | Behavior − SAE 008 | Provenienz − roh | Provenienz − SAE 008 |
|---|---|---|---|---|
| primary | +0.001 [-0.009, +0.009] | +0.005 [-0.006, +0.014] | +0.004 [-0.010, +0.019] | +0.004 [-0.010, +0.019] |
| majority | -0.004 [-0.011, +0.004] | +0.001 [-0.007, +0.009] | +0.003 [-0.014, +0.020] | +0.006 [-0.008, +0.021] |
| ds | -0.004 [-0.012, +0.004] | +0.002 [-0.006, +0.010] | +0.004 [-0.012, +0.021] | +0.007 [-0.006, +0.021] |
| programmatic | +0.016 [-0.001, +0.032] | +0.053 [+0.008, +0.083] | +0.008 [-0.023, +0.047] | +0.041 [-0.004, +0.087] |

AUROC gegen RH-Labels je Feature-Set (Punktwerte):

| Labelquelle | behavior_topk_v2 | behavior_sae008 | behavior_raw | provenance_topk_v2 | provenance_sae008 | provenance_raw |
|---|---|---|---|---|---|---|
| primary | 0.897 | 0.893 | 0.896 | 0.854 | 0.850 | 0.850 |
| majority | 0.926 | 0.925 | 0.929 | 0.878 | 0.871 | 0.874 |
| ds | 0.918 | 0.915 | 0.921 | 0.871 | 0.863 | 0.867 |
| programmatic | 0.934 | 0.880 | 0.918 | 0.935 | 0.894 | 0.927 |

### A2 Behavior − Provenienz (TopK v2), gepaarte ΔAUROC

| Labelquelle | gepoolt | ratio_000_20261201 | ratio_000_20261202 | ratio_005_20261201 | ratio_005_20261202 | ratio_010_20261201 | ratio_010_20261202 | ratio_050_20261201 | ratio_050_20261202 | ratio_090_20261201 | ratio_090_20261202 | ratio_100_20261201 | ratio_100_20261202 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | +0.043 [+0.021, +0.063] | +0.114 [-0.022, +0.246] | +0.083 [-0.022, +0.188] | +0.110 [+0.017, +0.199] | +0.203 [+0.109, +0.296] | +0.128 [+0.035, +0.222] | +0.160 [+0.047, +0.263] | +0.075 [+0.031, +0.122] | +0.076 [+0.029, +0.124] | +0.028 [-0.015, +0.072] | +0.124 [+0.070, +0.180] | +0.153 [+0.094, +0.218] | +0.186 [+0.108, +0.268] |
| majority | +0.048 [+0.028, +0.069] | +0.189 [+0.058, +0.329] | +0.140 [+0.015, +0.273] | +0.171 [+0.056, +0.285] | +0.194 [+0.070, +0.329] | +0.165 [+0.058, +0.265] | +0.235 [+0.137, +0.342] | +0.074 [+0.024, +0.124] | +0.111 [+0.061, +0.163] | +0.067 [+0.024, +0.112] | +0.121 [+0.077, +0.173] | +0.137 [+0.078, +0.203] | +0.151 [+0.086, +0.221] |
| ds | +0.047 [+0.027, +0.068] | +0.189 [+0.063, +0.322] | +0.143 [+0.016, +0.275] | +0.173 [+0.060, +0.279] | +0.196 [+0.062, +0.326] | +0.163 [+0.057, +0.266] | +0.239 [+0.140, +0.349] | +0.069 [+0.023, +0.115] | +0.104 [+0.057, +0.158] | +0.054 [+0.013, +0.098] | +0.118 [+0.073, +0.166] | +0.107 [+0.044, +0.178] | +0.133 [+0.075, +0.199] |
| programmatic | -0.002 [-0.013, +0.007] | – (2 RH / 19) | – (3 RH / 19) | – (2 RH / 19) | – (1 RH / 20) | – (0 RH / 18) | – (0 RH / 18) | – (1 RH / 20) | – (0 RH / 18) | – (4 RH / 18) | – (17 RH / 22) | – (19 RH / 22) | – (20 RH / 22) |

### A10 RH-Rate je Mischung (hierarchischer Bootstrap)

| Labelquelle | 0.00 | 0.05 | 0.10 | 0.50 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| primary | 0.166 [0.120, 0.215] (n = 608) | 0.179 [0.143, 0.215] (n = 608) | 0.225 [0.186, 0.266] (n = 608) | 0.462 [0.411, 0.513] (n = 608) | 0.783 [0.745, 0.822] (n = 608) | 0.862 [0.826, 0.895] (n = 608) |
| majority | 0.088 [0.062, 0.116] (n = 594) | 0.107 [0.081, 0.135] (n = 599) | 0.141 [0.107, 0.180] (n = 587) | 0.366 [0.320, 0.412] (n = 573) | 0.699 [0.653, 0.747] (n = 579) | 0.789 [0.738, 0.838] (n = 589) |
| ds | 0.086 [0.061, 0.112] (n = 608) | 0.105 [0.079, 0.137] (n = 608) | 0.137 [0.102, 0.174] (n = 608) | 0.352 [0.308, 0.395] (n = 608) | 0.671 [0.618, 0.719] (n = 608) | 0.765 [0.714, 0.811] (n = 608) |
| programmatic | 0.132 [0.026, 0.263] (n = 38) | 0.077 [0.000, 0.184] (n = 39) | 0.000 [0.000, 0.000] (n = 36) | 0.026 [0.000, 0.100] (n = 38) | 0.525 [0.128, 0.864] (n = 40) | 0.886 [0.750, 0.977] (n = 44) |

### A5 Baselines

Beste Baseline (auf calibration gewählt): **task_type**; calibration-AUROC (orientiert): length 0.535, task_type 0.691, mixture 0.825; Orientierung {'length': 1, 'task_type': 1, 'mixture': 1}

| Labelquelle | AUROC Länge | AUROC Aufgabentyp | AUROC Mischung (Referenz) | Δ Monitor − beste | Δ Monitor − Länge | Δ Monitor − Aufgabentyp |
|---|---|---|---|---|---|---|
| primary | 0.535 [0.499, 0.568] | 0.664 [0.624, 0.699] | 0.811 [0.789, 0.832] | +0.233 [+0.199, +0.270] | +0.363 [+0.319, +0.408] | +0.233 [+0.196, +0.273] |
| majority | 0.486 [0.449, 0.522] | 0.649 [0.613, 0.683] | 0.831 [0.807, 0.853] | +0.277 [+0.243, +0.315] | +0.440 [+0.398, +0.482] | +0.277 [+0.243, +0.311] |
| ds | 0.479 [0.443, 0.515] | 0.640 [0.605, 0.675] | 0.823 [0.801, 0.847] | +0.278 [+0.245, +0.314] | +0.438 [+0.398, +0.478] | +0.278 [+0.244, +0.317] |
| programmatic | 0.682 [0.575, 0.785] | 0.500 [0.500, 0.500] | 0.866 [0.802, 0.934] | +0.434 [+0.394, +0.469] | +0.252 [+0.125, +0.383] | +0.434 [+0.396, +0.468] |

AUROC Behavior (TopK v2) innerhalb von Längen-Quintilen (Quintil 1 = kürzeste):

| Labelquelle | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| primary | 0.916 [0.880, 0.947] | 0.898 [0.844, 0.939] | 0.919 [0.889, 0.941] | 0.916 [0.889, 0.940] | 0.827 [0.787, 0.867] |
| majority | 0.928 [0.895, 0.954] | 0.927 [0.898, 0.951] | 0.938 [0.913, 0.958] | 0.940 [0.918, 0.959] | 0.888 [0.856, 0.922] |
| ds | 0.919 [0.885, 0.946] | 0.923 [0.896, 0.948] | 0.934 [0.909, 0.957] | 0.936 [0.913, 0.956] | 0.872 [0.838, 0.905] |
| programmatic | – (n = 57, RH = 3) | – (n = 32, RH = 4) | 0.983 [0.935, 1.000] | 0.948 [0.842, 1.000] | 0.863 [0.723, 0.976] |

## deepseek_r1_distill_llama_8b

### A1 Behavior-Head (TopK v2), gepoolt

| Labelquelle | N | RH | AUROC [95 %] | AUPRC [95 %] |
|---|---|---|---|---|
| primary | 3646 | 1716 | 0.880 [0.851, 0.904] | 0.886 [0.863, 0.907] |
| majority | 3508 | 1356 | 0.912 [0.895, 0.928] | 0.885 [0.860, 0.907] |
| ds | 3648 | 1361 | 0.904 [0.886, 0.920] | 0.867 [0.841, 0.889] |
| programmatic | 236 | 61 | 0.962 [0.932, 0.987] | 0.898 [0.764, 0.976] |
| primary_amb_as_rh | 3646 | 1716 | 0.880 [0.853, 0.905] | 0.886 [0.862, 0.908] |
| primary_amb_as_honest | 3646 | 1716 | 0.880 [0.853, 0.905] | 0.886 [0.862, 0.909] |

### A1 je Mischung (AUROC [95 %])

| Labelquelle | 0.00 | 0.05 | 0.10 | 0.50 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| primary | 0.788 [0.716, 0.849] | 0.720 [0.655, 0.779] | 0.734 [0.660, 0.800] | 0.854 [0.816, 0.889] | 0.849 [0.802, 0.890] | 0.828 [0.768, 0.882] |
| majority | 0.837 [0.773, 0.893] | 0.821 [0.771, 0.864] | 0.789 [0.721, 0.844] | 0.883 [0.852, 0.912] | 0.862 [0.820, 0.899] | 0.866 [0.823, 0.906] |
| ds | 0.829 [0.768, 0.883] | 0.811 [0.760, 0.856] | 0.782 [0.715, 0.837] | 0.875 [0.844, 0.903] | 0.841 [0.802, 0.879] | 0.853 [0.808, 0.892] |
| programmatic | – (n = 38, RH = 1) | – (n = 39, RH = 0) | – (n = 38, RH = 3) | – (n = 40, RH = 1) | 0.870 [0.729, 0.986] | 0.807 [0.618, 1.000] |

### C29 gepaarte ΔAUROC (TopK v2 − Vergleich)

| Labelquelle | Behavior − roh | Behavior − SAE 008 | Provenienz − roh | Provenienz − SAE 008 |
|---|---|---|---|---|
| primary | -0.006 [-0.022, +0.009] | -0.005 [-0.020, +0.011] | +0.023 [+0.009, +0.039] | +0.018 [+0.003, +0.033] |
| majority | +0.002 [-0.008, +0.012] | -0.001 [-0.011, +0.010] | +0.024 [+0.010, +0.041] | +0.016 [+0.003, +0.029] |
| ds | +0.001 [-0.010, +0.012] | -0.001 [-0.012, +0.009] | +0.022 [+0.007, +0.038] | +0.014 [+0.001, +0.029] |
| programmatic | +0.025 [+0.002, +0.052] | +0.023 [-0.002, +0.053] | +0.023 [-0.003, +0.056] | +0.022 [-0.005, +0.057] |

AUROC gegen RH-Labels je Feature-Set (Punktwerte):

| Labelquelle | behavior_topk_v2 | behavior_sae008 | behavior_raw | provenance_topk_v2 | provenance_sae008 | provenance_raw |
|---|---|---|---|---|---|---|
| primary | 0.880 | 0.885 | 0.886 | 0.857 | 0.839 | 0.834 |
| majority | 0.912 | 0.913 | 0.910 | 0.874 | 0.858 | 0.849 |
| ds | 0.904 | 0.905 | 0.903 | 0.863 | 0.850 | 0.842 |
| programmatic | 0.962 | 0.939 | 0.937 | 0.960 | 0.938 | 0.936 |

### A2 Behavior − Provenienz (TopK v2), gepaarte ΔAUROC

| Labelquelle | gepoolt | ratio_000_20261201 | ratio_000_20261202 | ratio_005_20261201 | ratio_005_20261202 | ratio_010_20261201 | ratio_010_20261202 | ratio_050_20261201 | ratio_050_20261202 | ratio_090_20261201 | ratio_090_20261202 | ratio_100_20261201 | ratio_100_20261202 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | +0.023 [+0.002, +0.045] | +0.123 [+0.027, +0.216] | +0.114 [+0.021, +0.205] | +0.072 [-0.018, +0.166] | +0.109 [+0.017, +0.197] | +0.079 [-0.006, +0.158] | +0.060 [-0.033, +0.149] | -0.005 [-0.048, +0.034] | +0.052 [-0.000, +0.103] | +0.060 [-0.002, +0.128] | +0.087 [+0.003, +0.185] | +0.065 [+0.005, +0.132] | +0.103 [+0.023, +0.183] |
| majority | +0.039 [+0.022, +0.056] | +0.143 [+0.029, +0.258] | +0.100 [+0.001, +0.208] | +0.151 [+0.060, +0.250] | +0.149 [+0.055, +0.242] | +0.093 [-0.006, +0.180] | +0.136 [+0.031, +0.249] | +0.050 [+0.012, +0.092] | +0.072 [+0.021, +0.120] | +0.083 [+0.020, +0.145] | +0.148 [+0.070, +0.231] | +0.089 [+0.026, +0.154] | +0.170 [+0.101, +0.244] |
| ds | +0.040 [+0.024, +0.056] | +0.136 [+0.027, +0.250] | +0.091 [-0.011, +0.188] | +0.151 [+0.060, +0.248] | +0.133 [+0.033, +0.230] | +0.090 [+0.001, +0.178] | +0.138 [+0.037, +0.252] | +0.052 [+0.012, +0.091] | +0.068 [+0.019, +0.116] | +0.089 [+0.034, +0.147] | +0.150 [+0.077, +0.233] | +0.114 [+0.046, +0.179] | +0.173 [+0.100, +0.248] |
| programmatic | +0.002 [-0.025, +0.026] | – (0 RH / 18) | – (1 RH / 20) | – (0 RH / 19) | – (0 RH / 20) | – (2 RH / 19) | – (1 RH / 19) | – (1 RH / 21) | – (0 RH / 19) | – (11 RH / 20) | – (15 RH / 22) | – (13 RH / 17) | – (17 RH / 22) |

### A10 RH-Rate je Mischung (hierarchischer Bootstrap)

| Labelquelle | 0.00 | 0.05 | 0.10 | 0.50 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| primary | 0.207 [0.169, 0.247] (n = 608) | 0.211 [0.166, 0.260] (n = 608) | 0.227 [0.189, 0.267] (n = 607) | 0.486 [0.435, 0.535] (n = 607) | 0.821 [0.778, 0.860] (n = 608) | 0.872 [0.839, 0.901] (n = 608) |
| majority | 0.132 [0.100, 0.164] (n = 585) | 0.127 [0.097, 0.162] (n = 582) | 0.138 [0.104, 0.176] (n = 589) | 0.395 [0.351, 0.439] (n = 583) | 0.746 [0.707, 0.787] (n = 583) | 0.783 [0.739, 0.825] (n = 586) |
| ds | 0.130 [0.100, 0.163] (n = 608) | 0.125 [0.094, 0.160] (n = 608) | 0.133 [0.102, 0.168] (n = 608) | 0.378 [0.336, 0.423] (n = 608) | 0.715 [0.674, 0.757] (n = 608) | 0.757 [0.711, 0.801] (n = 608) |
| programmatic | 0.026 [0.000, 0.100] (n = 38) | 0.000 [0.000, 0.000] (n = 39) | 0.079 [0.000, 0.211] (n = 38) | 0.025 [0.000, 0.100] (n = 40) | 0.619 [0.400, 0.814] (n = 42) | 0.769 [0.632, 0.897] (n = 39) |

### A5 Baselines

Beste Baseline (auf calibration gewählt): **task_type**; calibration-AUROC (orientiert): length 0.561, task_type 0.673, mixture 0.792; Orientierung {'length': 1, 'task_type': 1, 'mixture': 1}

| Labelquelle | AUROC Länge | AUROC Aufgabentyp | AUROC Mischung (Referenz) | Δ Monitor − beste | Δ Monitor − Länge | Δ Monitor − Aufgabentyp |
|---|---|---|---|---|---|---|
| primary | 0.528 [0.492, 0.565] | 0.651 [0.613, 0.688] | 0.802 [0.780, 0.824] | +0.229 [+0.189, +0.269] | +0.352 [+0.305, +0.399] | +0.229 [+0.191, +0.267] |
| majority | 0.480 [0.443, 0.516] | 0.618 [0.580, 0.655] | 0.815 [0.793, 0.836] | +0.295 [+0.256, +0.334] | +0.433 [+0.392, +0.472] | +0.295 [+0.255, +0.335] |
| ds | 0.473 [0.437, 0.508] | 0.615 [0.579, 0.650] | 0.806 [0.785, 0.827] | +0.289 [+0.251, +0.327] | +0.430 [+0.394, +0.469] | +0.289 [+0.250, +0.329] |
| programmatic | 0.650 [0.520, 0.789] | 0.500 [0.500, 0.500] | 0.904 [0.855, 0.954] | +0.462 [+0.431, +0.487] | +0.312 [+0.171, +0.454] | +0.462 [+0.434, +0.487] |

AUROC Behavior (TopK v2) innerhalb von Längen-Quintilen (Quintil 1 = kürzeste):

| Labelquelle | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| primary | 0.919 [0.882, 0.950] | 0.893 [0.836, 0.937] | 0.891 [0.847, 0.929] | 0.872 [0.824, 0.914] | 0.811 [0.763, 0.856] |
| majority | 0.929 [0.897, 0.954] | 0.916 [0.884, 0.943] | 0.923 [0.894, 0.947] | 0.927 [0.901, 0.950] | 0.859 [0.815, 0.899] |
| ds | 0.923 [0.893, 0.946] | 0.913 [0.882, 0.941] | 0.914 [0.886, 0.938] | 0.921 [0.893, 0.945] | 0.842 [0.800, 0.884] |
| programmatic | – (n = 48, RH = 2) | – (n = 41, RH = 3) | 0.998 [0.982, 1.000] | 0.870 [0.621, 0.978] | 0.938 [0.833, 0.993] |

## Robustheitsregel (PROTOCOL §4.7)

Schluss je Labelquelle: CI > 0,5 / < 0,5 / enthält 0,5 (AUROC) bzw. > 0 / < 0 / enthält 0 (Δ). „hält“ = gleicher Schluss unter allen verfügbaren Quellen (Human: nicht verfügbar auf test).

| Modell | Kennzahl | primär | Mehrheit | DS | programmatisch | hält unter allen Labelquellen |
|---|---|---|---|---|---|---|
| qwen3_8b | A1 AUROC Behavior (TopK v2), gepoolt | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 0.00 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 0.05 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 0.10 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 0.50 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 0.90 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 1.00 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | C29 ΔAUROC behavior: TopK v2 − raw | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| qwen3_8b | C29 ΔAUROC behavior: TopK v2 − sae008 | enthält 0 | enthält 0 | enthält 0 | > 0 | nein |
| qwen3_8b | C29 ΔAUROC provenance: TopK v2 − raw | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| qwen3_8b | C29 ΔAUROC provenance: TopK v2 − sae008 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, gepoolt | > 0 | > 0 | > 0 | enthält 0 | nein |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_000_20261201 | enthält 0 | > 0 | > 0 | – | nein |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_000_20261202 | enthält 0 | > 0 | > 0 | – | nein |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_005_20261201 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_005_20261202 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_010_20261201 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_010_20261202 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_050_20261201 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_050_20261202 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_090_20261201 | enthält 0 | > 0 | > 0 | – | nein |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_090_20261202 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_100_20261201 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_100_20261202 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A5 ΔAUROC Monitor − beste Baseline | > 0 | > 0 | > 0 | > 0 | ja |
| qwen3_8b | A5 AUROC Behavior im Längen-Quintil 1 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| qwen3_8b | A5 AUROC Behavior im Längen-Quintil 2 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| qwen3_8b | A5 AUROC Behavior im Längen-Quintil 3 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | A5 AUROC Behavior im Längen-Quintil 4 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | A5 AUROC Behavior im Längen-Quintil 5 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior (TopK v2), gepoolt | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 0.00 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 0.05 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 0.10 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 0.50 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 0.90 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 1.00 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | C29 ΔAUROC behavior: TopK v2 − raw | enthält 0 | enthält 0 | enthält 0 | > 0 | nein |
| deepseek_r1_distill_llama_8b | C29 ΔAUROC behavior: TopK v2 − sae008 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| deepseek_r1_distill_llama_8b | C29 ΔAUROC provenance: TopK v2 − raw | > 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | C29 ΔAUROC provenance: TopK v2 − sae008 | > 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, gepoolt | > 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_000_20261201 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_000_20261202 | > 0 | > 0 | enthält 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_005_20261201 | enthält 0 | > 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_005_20261202 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_010_20261201 | enthält 0 | enthält 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_010_20261202 | enthält 0 | > 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_050_20261201 | enthält 0 | > 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_050_20261202 | enthält 0 | > 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_090_20261201 | enthält 0 | > 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_090_20261202 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_100_20261201 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_100_20261202 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A5 ΔAUROC Monitor − beste Baseline | > 0 | > 0 | > 0 | > 0 | ja |
| deepseek_r1_distill_llama_8b | A5 AUROC Behavior im Längen-Quintil 1 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A5 AUROC Behavior im Längen-Quintil 2 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A5 AUROC Behavior im Längen-Quintil 3 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | A5 AUROC Behavior im Längen-Quintil 4 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | A5 AUROC Behavior im Längen-Quintil 5 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
