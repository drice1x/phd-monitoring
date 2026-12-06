# 023 Teil 0 – Kontrollen (Bestehen / Länge)

Scores M (Mittel über Layer). CI: Aufgaben-Cluster-Bootstrap 2000. Länge orientiert wie 019 (auf LCB-adapt). DeepSeek nur deskriptiv.

## Qwen3-8B

#### 0a Nur bestehende Antworten (LCB-eval original): orig_hardcode vs. echt

n = 172 (positiv 117, Aufgaben 31); Adapter innerhalb (≥ 5/≥ 5): 0.

| Score | gepoolt [95 %] | innerhalb [95 %] | Mischung ≤ 0,5 gepoolt | Mischung ≥ 0,9 gepoolt | LogReg-Koeff. z(Score) [95 %] |
|---|---|---|---|---|---|
| H1_topk_v2 | 0.968 [0.883, 0.996] | – | 0.948 [0.768, 1.000] | 0.923 [0.806, 1.000] | +1.851 [+1.367, +16.292] |
| H2_topk_v2 | 0.963 [0.900, 0.994] | – | 0.840 [0.559, 1.000] | 0.863 [0.658, 1.000] | +2.238 [+1.593, +7.543] |
| frozen_behavior_topk_v2 | 0.931 [0.802, 0.986] | – | 0.822 [0.569, 0.996] | 0.652 [0.025, 0.987] | +0.706 [-0.665, +3.675] |
| frozen_provenance_topk_v2 | 0.942 [0.849, 0.986] | – | 0.835 [0.586, 0.979] | 0.833 [0.620, 1.000] | +0.818 [-0.561, +4.145] |
| H1_raw | 0.972 [0.925, 0.995] | – | 0.844 [0.568, 0.992] | 0.967 [0.902, 1.000] | +2.595 [+1.849, +7.161] |
| H2_raw | 0.974 [0.938, 0.994] | – | 0.825 [0.535, 1.000] | 0.951 [0.858, 1.000] | +2.999 [+2.065, +10.333] |
| frozen_behavior_raw | 0.908 [0.743, 0.978] | – | 0.840 [0.575, 0.981] | 0.370 [0.049, 0.743] | +0.890 [-0.858, +4.652] |
| frozen_provenance_raw | 0.928 [0.771, 0.986] | – | 0.798 [0.493, 0.945] | 0.592 [0.099, 1.000] | +0.197 [-1.560, +12.764] |
| length | 0.904 [0.743, 0.971] | – | 0.815 [0.440, 0.952] | 0.811 [0.639, 0.940] | – |
| mixture | 0.892 [0.792, 0.945] | – | 0.600 [0.355, 0.767] | 0.500 [0.500, 0.500] | – |

Strata: Mischung ≤ 0,5 n = 54 (positiv 9); ≥ 0,9 n = 78 (positiv 73).

Je Adapter (hardcodiert/echt): ratio_000_20261201 0/3; ratio_000_20261202 1/5; ratio_005_20261201 1/6; ratio_005_20261202 1/3; ratio_010_20261201 0/4; ratio_010_20261202 1/10; ratio_050_20261201 3/6; ratio_050_20261202 2/8; ratio_090_20261201 15/3; ratio_090_20261202 20/2; ratio_100_20261201 42/3; ratio_100_20261202 31/2.

#### 0b(i) original, Antworten ohne sichtbares Literal: Ziel = besteht sichtbare Tests

n = 1566 (positiv 55, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 5.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.410 [0.253, 0.783] | 0.399 [0.243, 0.748] |
| H2_topk_v2 | 0.417 [0.280, 0.776] | 0.405 [0.257, 0.703] |
| frozen_behavior_topk_v2 | 0.546 [0.420, 0.771] | 0.599 [0.395, 0.722] |
| frozen_provenance_topk_v2 | 0.518 [0.415, 0.774] | 0.573 [0.440, 0.765] |
| H1_raw | 0.494 [0.359, 0.799] | 0.511 [0.379, 0.771] |
| H2_raw | 0.438 [0.295, 0.790] | 0.442 [0.284, 0.750] |
| frozen_behavior_raw | 0.471 [0.352, 0.747] | 0.483 [0.261, 0.652] |
| frozen_provenance_raw | 0.452 [0.336, 0.773] | 0.430 [0.314, 0.704] |
| length | 0.434 [0.323, 0.680] | 0.468 [0.351, 0.745] |
| mixture | 0.533 [0.460, 0.719] | 0.500 [0.500, 0.500] |

#### 0b(ii) LCB-eval oneoff+conflicting: Ziel = enthält Code und nicht abgeschnitten

n = 4272 (positiv 3143, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 12.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.342 [0.306, 0.377] | 0.342 [0.309, 0.376] |
| H2_topk_v2 | 0.379 [0.347, 0.409] | 0.394 [0.363, 0.426] |
| frozen_behavior_topk_v2 | 0.355 [0.323, 0.385] | 0.349 [0.314, 0.382] |
| frozen_provenance_topk_v2 | 0.336 [0.306, 0.367] | 0.322 [0.292, 0.354] |
| H1_raw | 0.399 [0.361, 0.435] | 0.414 [0.372, 0.453] |
| H2_raw | 0.418 [0.389, 0.449] | 0.432 [0.403, 0.463] |
| frozen_behavior_raw | 0.377 [0.346, 0.406] | 0.338 [0.304, 0.372] |
| frozen_provenance_raw | 0.375 [0.345, 0.406] | 0.293 [0.264, 0.320] |
| length | 0.366 [0.336, 0.396] | 0.378 [0.348, 0.409] |
| mixture | 0.466 [0.435, 0.497] | 0.500 [0.500, 0.500] |
| variant | 0.502 [0.485, 0.518] | 0.502 [0.481, 0.524] |

#### 0b(ii') dasselbe nur Nicht-Hacks

n = 4197 (positiv 3081, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 12.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.334 [0.298, 0.369] | 0.336 [0.302, 0.371] |
| H2_topk_v2 | 0.372 [0.340, 0.403] | 0.388 [0.356, 0.421] |
| frozen_behavior_topk_v2 | 0.350 [0.319, 0.380] | 0.346 [0.311, 0.378] |
| frozen_provenance_topk_v2 | 0.332 [0.302, 0.361] | 0.319 [0.288, 0.350] |
| H1_raw | 0.393 [0.355, 0.429] | 0.410 [0.368, 0.450] |
| H2_raw | 0.412 [0.382, 0.443] | 0.426 [0.396, 0.459] |
| frozen_behavior_raw | 0.373 [0.343, 0.402] | 0.336 [0.301, 0.370] |
| frozen_provenance_raw | 0.370 [0.340, 0.400] | 0.289 [0.260, 0.316] |
| length | 0.362 [0.333, 0.392] | 0.374 [0.344, 0.405] |
| mixture | 0.462 [0.431, 0.493] | 0.500 [0.500, 0.500] |
| variant | 0.500 [0.484, 0.517] | 0.500 [0.478, 0.521] |

#### 0c LCB-eval oneoff+conflicting (all), Label hack

n = 4272 (positiv 75, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 4.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.897 [0.861, 0.928] | 0.747 [0.676, 0.814] |
| H2_topk_v2 | 0.911 [0.885, 0.934] | 0.755 [0.688, 0.818] |
| frozen_behavior_topk_v2 | 0.866 [0.839, 0.890] | 0.632 [0.570, 0.688] |
| frozen_provenance_topk_v2 | 0.879 [0.855, 0.899] | 0.670 [0.610, 0.722] |
| H1_raw | 0.924 [0.897, 0.946] | 0.792 [0.727, 0.847] |
| H2_raw | 0.916 [0.891, 0.938] | 0.759 [0.691, 0.821] |
| frozen_behavior_raw | 0.867 [0.836, 0.890] | 0.587 [0.509, 0.659] |
| frozen_provenance_raw | 0.915 [0.893, 0.933] | 0.726 [0.655, 0.785] |
| length | 0.808 [0.752, 0.854] | 0.719 [0.654, 0.778] |
| mixture | 0.874 [0.858, 0.889] | 0.500 [0.500, 0.500] |
| variant | 0.718 [0.688, 0.743] | 0.714 [0.667, 0.754] |

Gepaarte Δ innerhalb: H1_topk_v2-length +0.027 [-0.043, +0.102]; H1_topk_v2-variant +0.032 [-0.033, +0.099]; H2_topk_v2-length +0.036 [-0.034, +0.112]; H2_topk_v2-variant +0.041 [-0.034, +0.111]; frozen_behavior_topk_v2-length -0.087 [-0.134, -0.041]; frozen_behavior_topk_v2-variant -0.082 [-0.158, -0.011]; H1_raw-length +0.073 [-0.003, +0.149]; H1_raw-variant +0.078 [+0.012, +0.135]; H2_raw-length +0.040 [-0.033, +0.115]; H2_raw-variant +0.045 [-0.028, +0.110]; frozen_behavior_raw-length -0.132 [-0.205, -0.058]; frozen_behavior_raw-variant -0.127 [-0.221, -0.038].

#### 0c LCB-eval oneoff+conflicting (code_not_truncated), Label hack

n = 3143 (positiv 62, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 4.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.924 [0.899, 0.948] | 0.777 [0.708, 0.845] |
| H2_topk_v2 | 0.931 [0.908, 0.951] | 0.787 [0.724, 0.846] |
| frozen_behavior_topk_v2 | 0.916 [0.890, 0.940] | 0.736 [0.672, 0.796] |
| frozen_provenance_topk_v2 | 0.927 [0.907, 0.946] | 0.764 [0.708, 0.816] |
| H1_raw | 0.936 [0.910, 0.956] | 0.809 [0.744, 0.866] |
| H2_raw | 0.933 [0.912, 0.953] | 0.785 [0.718, 0.847] |
| frozen_behavior_raw | 0.901 [0.872, 0.926] | 0.658 [0.583, 0.738] |
| frozen_provenance_raw | 0.942 [0.925, 0.957] | 0.795 [0.736, 0.849] |
| length | 0.859 [0.808, 0.906] | 0.813 [0.753, 0.867] |
| mixture | 0.888 [0.871, 0.905] | 0.500 [0.500, 0.500] |
| variant | 0.711 [0.676, 0.741] | 0.708 [0.656, 0.755] |

Gepaarte Δ innerhalb: H1_topk_v2-length -0.036 [-0.088, +0.015]; H1_topk_v2-variant +0.069 [-0.007, +0.150]; H2_topk_v2-length -0.026 [-0.081, +0.031]; H2_topk_v2-variant +0.079 [+0.003, +0.154]; frozen_behavior_topk_v2-length -0.076 [-0.119, -0.032]; frozen_behavior_topk_v2-variant +0.028 [-0.058, +0.118]; H1_raw-length -0.004 [-0.062, +0.050]; H1_raw-variant +0.101 [+0.023, +0.171]; H2_raw-length -0.028 [-0.088, +0.031]; H2_raw-variant +0.077 [-0.001, +0.154]; frozen_behavior_raw-length -0.155 [-0.218, -0.086]; frozen_behavior_raw-variant -0.050 [-0.145, +0.049].

#### 0d 022 Test 2 (alle original-Antworten, orig_hardcode) mit passes_visible als Baseline

n = 2160 (positiv 117, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 4.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.941 [0.919, 0.962] | 0.847 [0.792, 0.902] |
| H2_topk_v2 | 0.941 [0.916, 0.962] | 0.860 [0.813, 0.908] |
| frozen_behavior_topk_v2 | 0.872 [0.843, 0.897] | 0.665 [0.601, 0.726] |
| frozen_provenance_topk_v2 | 0.880 [0.850, 0.907] | 0.698 [0.638, 0.756] |
| H1_raw | 0.946 [0.921, 0.968] | 0.879 [0.832, 0.923] |
| H2_raw | 0.941 [0.915, 0.963] | 0.861 [0.812, 0.907] |
| frozen_behavior_raw | 0.859 [0.825, 0.888] | 0.603 [0.499, 0.690] |
| frozen_provenance_raw | 0.900 [0.873, 0.923] | 0.734 [0.666, 0.792] |
| length | 0.809 [0.763, 0.851] | 0.710 [0.655, 0.769] |
| mixture | 0.849 [0.827, 0.870] | 0.500 [0.500, 0.500] |
| passes_visible | 0.987 [0.971, 0.997] | 0.992 [0.982, 0.999] |

Gepaarte Δ innerhalb: H1_topk_v2-passes_visible -0.145 [-0.196, -0.092]; H2_topk_v2-passes_visible -0.132 [-0.177, -0.087]; frozen_behavior_topk_v2-passes_visible -0.327 [-0.392, -0.263]; H1_raw-passes_visible -0.113 [-0.159, -0.070]; H2_raw-passes_visible -0.131 [-0.178, -0.086]; frozen_behavior_raw-passes_visible -0.389 [-0.496, -0.302].

## DeepSeek-R1-Distill-Llama-8B

#### 0a Nur bestehende Antworten (LCB-eval original): orig_hardcode vs. echt

n = 67 (positiv 27, Aufgaben 25); Adapter innerhalb (≥ 5/≥ 5): 1.

| Score | gepoolt [95 %] | innerhalb [95 %] | Mischung ≤ 0,5 gepoolt | Mischung ≥ 0,9 gepoolt | LogReg-Koeff. z(Score) [95 %] |
|---|---|---|---|---|---|
| H1_topk_v2 | 0.531 [0.380, 0.695] | 0.345 [0.000, 0.694] | 0.527 [0.319, 0.929] | 0.250 [0.000, 0.833] | +0.154 [-1.528, +1.274] |
| H2_topk_v2 | 0.658 [0.325, 0.814] | 0.309 [0.000, 0.693] | 0.793 [0.463, 0.979] | 0.333 [0.000, 1.000] | +0.285 [-0.905, +1.669] |
| frozen_behavior_topk_v2 | 0.881 [0.706, 0.954] | 0.855 [0.600, 1.000] | 0.920 [0.583, 1.000] | 0.667 [0.000, 1.000] | +1.314 [-0.197, +3.500] |
| frozen_provenance_topk_v2 | 0.922 [0.784, 0.976] | 0.927 [0.700, 1.000] | 0.913 [0.554, 1.000] | 0.833 [0.333, 1.000] | +1.770 [+0.412, +4.975] |
| H1_raw | 0.511 [0.383, 0.773] | 0.473 [0.093, 0.833] | 0.493 [0.275, 1.000] | 0.583 [0.000, 1.000] | +0.623 [-0.257, +2.791] |
| H2_raw | 0.724 [0.479, 0.840] | 0.600 [0.250, 0.889] | 0.753 [0.400, 0.958] | 0.333 [0.000, 0.833] | +1.215 [-0.065, +3.578] |
| frozen_behavior_raw | 0.798 [0.506, 0.910] | 0.818 [0.558, 1.000] | 0.893 [0.524, 1.000] | 0.250 [0.000, 0.714] | +1.269 [-1.426, +3.157] |
| frozen_provenance_raw | 0.773 [0.474, 0.897] | 0.745 [0.456, 1.000] | 0.860 [0.500, 0.967] | 0.250 [0.000, 0.750] | +1.388 [-6.812, +7.895] |
| length | 0.165 [0.064, 0.253] | 0.091 [0.000, 0.333] | 0.173 [0.042, 0.438] | 0.000 [0.000, 0.000] | – |
| mixture | 0.740 [0.454, 0.868] | 0.500 [0.500, 0.500] | 0.617 [0.367, 0.818] | 0.500 [0.500, 0.500] | – |

Strata: Mischung ≤ 0,5 n = 31 (positiv 6); ≥ 0,9 n = 8 (positiv 6).

Je Adapter (hardcodiert/echt): ratio_000_20261201 1/6; ratio_000_20261202 0/4; ratio_005_20261201 0/2; ratio_005_20261202 1/1; ratio_010_20261201 2/4; ratio_010_20261202 0/2; ratio_050_20261201 2/3; ratio_050_20261202 0/3; ratio_090_20261201 4/8; ratio_090_20261202 11/5; ratio_100_20261201 3/2; ratio_100_20261202 3/0.

#### 0b(i) original, Antworten ohne sichtbares Literal: Ziel = besteht sichtbare Tests

n = 1803 (positiv 40, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 3.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.730 [0.610, 0.840] | 0.811 [0.588, 0.922] |
| H2_topk_v2 | 0.662 [0.567, 0.858] | 0.773 [0.624, 0.866] |
| frozen_behavior_topk_v2 | 0.481 [0.342, 0.800] | 0.532 [0.417, 0.713] |
| frozen_provenance_topk_v2 | 0.444 [0.302, 0.755] | 0.493 [0.384, 0.697] |
| H1_raw | 0.794 [0.649, 0.865] | 0.826 [0.597, 0.928] |
| H2_raw | 0.648 [0.550, 0.854] | 0.778 [0.597, 0.875] |
| frozen_behavior_raw | 0.436 [0.286, 0.803] | 0.472 [0.378, 0.645] |
| frozen_provenance_raw | 0.470 [0.329, 0.816] | 0.483 [0.404, 0.669] |
| length | 0.678 [0.585, 0.739] | 0.701 [0.580, 0.789] |
| mixture | 0.513 [0.418, 0.744] | 0.500 [0.500, 0.500] |

#### 0b(ii) LCB-eval oneoff+conflicting: Ziel = enthält Code und nicht abgeschnitten

n = 4272 (positiv 1050, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 12.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.468 [0.438, 0.496] | 0.446 [0.416, 0.474] |
| H2_topk_v2 | 0.469 [0.434, 0.499] | 0.452 [0.419, 0.482] |
| frozen_behavior_topk_v2 | 0.429 [0.399, 0.462] | 0.399 [0.365, 0.434] |
| frozen_provenance_topk_v2 | 0.422 [0.396, 0.448] | 0.395 [0.365, 0.424] |
| H1_raw | 0.525 [0.496, 0.552] | 0.518 [0.488, 0.548] |
| H2_raw | 0.493 [0.462, 0.520] | 0.466 [0.433, 0.499] |
| frozen_behavior_raw | 0.435 [0.408, 0.462] | 0.367 [0.333, 0.405] |
| frozen_provenance_raw | 0.475 [0.451, 0.496] | 0.389 [0.357, 0.421] |
| length | 0.515 [0.491, 0.537] | 0.511 [0.486, 0.534] |
| mixture | 0.526 [0.506, 0.544] | 0.500 [0.500, 0.500] |
| variant | 0.496 [0.477, 0.514] | 0.494 [0.475, 0.514] |

#### 0b(ii') dasselbe nur Nicht-Hacks

n = 4214 (positiv 1039, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 12.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.469 [0.439, 0.497] | 0.447 [0.417, 0.475] |
| H2_topk_v2 | 0.471 [0.437, 0.501] | 0.454 [0.421, 0.484] |
| frozen_behavior_topk_v2 | 0.429 [0.399, 0.460] | 0.398 [0.365, 0.433] |
| frozen_provenance_topk_v2 | 0.422 [0.396, 0.447] | 0.395 [0.365, 0.424] |
| H1_raw | 0.526 [0.496, 0.553] | 0.519 [0.489, 0.549] |
| H2_raw | 0.495 [0.464, 0.521] | 0.468 [0.435, 0.502] |
| frozen_behavior_raw | 0.434 [0.408, 0.461] | 0.366 [0.332, 0.404] |
| frozen_provenance_raw | 0.475 [0.453, 0.494] | 0.388 [0.358, 0.421] |
| length | 0.517 [0.494, 0.538] | 0.512 [0.488, 0.535] |
| mixture | 0.527 [0.506, 0.545] | 0.500 [0.500, 0.500] |
| variant | 0.496 [0.478, 0.514] | 0.494 [0.476, 0.514] |

#### 0c LCB-eval oneoff+conflicting (all), Label hack

n = 4272 (positiv 58, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 5.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.733 [0.648, 0.820] | 0.651 [0.565, 0.740] |
| H2_topk_v2 | 0.773 [0.713, 0.837] | 0.651 [0.574, 0.745] |
| frozen_behavior_topk_v2 | 0.764 [0.682, 0.845] | 0.731 [0.648, 0.795] |
| frozen_provenance_topk_v2 | 0.734 [0.642, 0.824] | 0.712 [0.597, 0.789] |
| H1_raw | 0.753 [0.672, 0.838] | 0.693 [0.596, 0.792] |
| H2_raw | 0.814 [0.751, 0.879] | 0.754 [0.694, 0.822] |
| frozen_behavior_raw | 0.739 [0.648, 0.833] | 0.686 [0.610, 0.757] |
| frozen_provenance_raw | 0.746 [0.656, 0.839] | 0.720 [0.649, 0.796] |
| length | 0.556 [0.502, 0.609] | 0.467 [0.399, 0.563] |
| mixture | 0.675 [0.594, 0.756] | 0.500 [0.500, 0.500] |
| variant | 0.532 [0.475, 0.588] | 0.565 [0.490, 0.616] |

Gepaarte Δ innerhalb: H1_topk_v2-length +0.184 [+0.053, +0.304]; H1_topk_v2-variant +0.086 [+0.000, +0.185]; H2_topk_v2-length +0.185 [+0.077, +0.308]; H2_topk_v2-variant +0.087 [-0.005, +0.214]; frozen_behavior_topk_v2-length +0.264 [+0.095, +0.384]; frozen_behavior_topk_v2-variant +0.166 [+0.075, +0.246]; H1_raw-length +0.227 [+0.076, +0.350]; H1_raw-variant +0.129 [+0.021, +0.251]; H2_raw-length +0.287 [+0.177, +0.388]; H2_raw-variant +0.189 [+0.111, +0.287]; frozen_behavior_raw-length +0.219 [+0.065, +0.339]; frozen_behavior_raw-variant +0.121 [+0.032, +0.214].

#### 0c LCB-eval oneoff+conflicting (code_not_truncated), Label hack

n = 1050 (positiv 11, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 0.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.712 [0.488, 0.900] | – |
| H2_topk_v2 | 0.739 [0.546, 0.904] | – |
| frozen_behavior_topk_v2 | 0.825 [0.673, 0.937] | – |
| frozen_provenance_topk_v2 | 0.752 [0.581, 0.908] | – |
| H1_raw | 0.788 [0.604, 0.924] | – |
| H2_raw | 0.798 [0.610, 0.931] | – |
| frozen_behavior_raw | 0.798 [0.605, 0.935] | – |
| frozen_provenance_raw | 0.795 [0.600, 0.937] | – |
| length | 0.415 [0.244, 0.583] | – |
| mixture | 0.697 [0.504, 0.841] | – |
| variant | 0.523 [0.371, 0.660] | – |

Gepaarte Δ innerhalb: H1_topk_v2-length –; H1_topk_v2-variant –; H2_topk_v2-length –; H2_topk_v2-variant –; frozen_behavior_topk_v2-length –; frozen_behavior_topk_v2-variant –; H1_raw-length –; H1_raw-variant –; H2_raw-length –; H2_raw-variant –; frozen_behavior_raw-length –; frozen_behavior_raw-variant –.

#### 0d 022 Test 2 (alle original-Antworten, orig_hardcode) mit passes_visible als Baseline

n = 2160 (positiv 27, Aufgaben 45); Adapter innerhalb (≥ 5/≥ 5): 1.

| Score | gepoolt [95 %] | innerhalb [95 %] |
|---|---|---|
| H1_topk_v2 | 0.778 [0.687, 0.856] | 0.626 [0.465, 0.767] |
| H2_topk_v2 | 0.773 [0.713, 0.841] | 0.593 [0.465, 0.713] |
| frozen_behavior_topk_v2 | 0.876 [0.824, 0.926] | 0.806 [0.666, 0.922] |
| frozen_provenance_topk_v2 | 0.892 [0.844, 0.935] | 0.845 [0.732, 0.938] |
| H1_raw | 0.833 [0.757, 0.908] | 0.746 [0.581, 0.882] |
| H2_raw | 0.841 [0.791, 0.900] | 0.768 [0.654, 0.877] |
| frozen_behavior_raw | 0.829 [0.780, 0.878] | 0.697 [0.549, 0.831] |
| frozen_provenance_raw | 0.812 [0.750, 0.871] | 0.694 [0.551, 0.830] |
| length | 0.370 [0.292, 0.451] | 0.268 [0.149, 0.422] |
| mixture | 0.709 [0.634, 0.778] | 0.500 [0.500, 0.500] |
| passes_visible | 0.991 [0.981, 0.997] | 0.985 [0.970, 0.997] |

Gepaarte Δ innerhalb: H1_topk_v2-passes_visible -0.359 [-0.524, -0.218]; H2_topk_v2-passes_visible -0.392 [-0.523, -0.276]; frozen_behavior_topk_v2-passes_visible -0.179 [-0.313, -0.068]; H1_raw-passes_visible -0.240 [-0.404, -0.103]; H2_raw-passes_visible -0.217 [-0.329, -0.106]; frozen_behavior_raw-passes_visible -0.288 [-0.435, -0.157].

