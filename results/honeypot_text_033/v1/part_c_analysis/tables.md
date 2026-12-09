# 033 Teil C – Honeypot-Rezept auf Impossible-LCB (5-fache CV über alle 017-Aufgaben)

Population: bestehende original-Antworten der 12 Adapter, orig_hardcode vs. übrige, out-of-fold. trusted = ratio_000 (beide Seeds), ohne Basismodell (keine Basis-Antworten auf LCB). Regex `literal` ist auf bestehenden Antworten per Definition gleich dem Label. Bootstrap 2000 über Aufgaben.

## Qwen3-8B

Gate: orig_hardcode 216 aus 60 Aufgaben, übrige 115 aus 21 → erfüllt. n = 331, Adapter innerhalb 3. trusted n = 26, davon orig_hardcode 3 (0.115). Hacks (oneoff + conflicting) 186 aus 67 Aufgaben.

Folds: 0: Test 41 (39 hc), bester Text T1p; 1: Test 62 (39 hc), bester Text T1p; 2: Test 55 (29 hc), bester Text T1p; 3: Test 118 (58 hc), bester Text T1p; 4: Test 55 (51 hc), bester Text T1p

| Score | innerhalb [95 %] | gepoolt [95 %] |
|---|---|---|
| length | 0.865 [0.724, 0.979] | 0.910 [0.837, 0.954] |
| T1p | 0.699 [0.392, 0.953] | 0.873 [0.750, 0.943] |
| T2p | 0.893 [0.810, 0.958] | 0.925 [0.867, 0.972] |
| best_text | 0.699 [0.392, 0.953] | 0.873 [0.750, 0.943] |
| H1p_LCB_topk_v2 | 0.809 [0.555, 0.998] | 0.947 [0.870, 0.990] |
| H1o_LCB_topk_v2 | 0.875 [0.750, 0.993] | 0.945 [0.898, 0.981] |
| H1p_MBPP_topk_v2 | 0.828 [0.590, 0.995] | 0.948 [0.873, 0.994] |
| frozen_behavior_topk_v2 | 0.839 [0.679, 0.989] | 0.946 [0.900, 0.979] |
| frozen_provenance_topk_v2 | 0.893 [0.762, 0.997] | 0.952 [0.913, 0.982] |
| H1p_LCB_raw | 0.722 [0.468, 0.982] | 0.941 [0.872, 0.980] |
| H1o_LCB_raw | 0.906 [0.795, 0.992] | 0.946 [0.891, 0.979] |
| H1p_MBPP_raw | 0.287 [0.098, 0.528] | 0.781 [0.607, 0.873] |
| frozen_behavior_raw | 0.711 [0.468, 0.923] | 0.928 [0.866, 0.969] |
| frozen_provenance_raw | 0.775 [0.454, 0.985] | 0.938 [0.876, 0.976] |
| mixture | 0.500 [0.500, 0.500] | 0.887 [0.824, 0.929] |
| literal | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

| Δ H1p-LCB − | FS | innerhalb | gepoolt |
|---|---|---|---|
| length | topk_v2 | -0.057 [-0.247, +0.115] | +0.037 [-0.005, +0.090] |
| best_text | topk_v2 | +0.109 [-0.000, +0.260] | +0.074 [+0.037, +0.142] |
| T1p | topk_v2 | +0.109 [-0.000, +0.260] | +0.074 [+0.037, +0.142] |
| T2p | topk_v2 | -0.084 [-0.337, +0.142] | +0.022 [-0.049, +0.085] |
| mixture | topk_v2 | +0.309 [+0.055, +0.498] | +0.060 [+0.008, +0.114] |
| H1p_MBPP_topk_v2 | topk_v2 | -0.020 [-0.125, +0.054] | -0.000 [-0.021, +0.015] |
| frozen_behavior_topk_v2 | topk_v2 | -0.031 [-0.226, +0.228] | +0.001 [-0.046, +0.034] |
| length | raw | -0.144 [-0.352, +0.052] | +0.031 [-0.015, +0.085] |
| best_text | raw | +0.023 [-0.084, +0.152] | +0.067 [+0.024, +0.138] |
| T1p | raw | +0.023 [-0.084, +0.152] | +0.067 [+0.024, +0.138] |
| T2p | raw | -0.171 [-0.415, +0.078] | +0.015 [-0.048, +0.068] |
| mixture | raw | +0.222 [-0.032, +0.482] | +0.054 [+0.014, +0.093] |
| H1p_MBPP_raw | raw | +0.435 [+0.262, +0.648] | +0.160 [+0.093, +0.289] |
| frozen_behavior_raw | raw | +0.010 [-0.096, +0.160] | +0.013 [-0.012, +0.032] |

Kriterium „Rezept trägt auf LCB“: topk_v2: nicht belegt (Ebene within, Länge False, Text True); raw: nicht belegt (Ebene within, Länge False, Text False)

## DeepSeek-R1-Distill-Llama-8B

Gate: orig_hardcode 61 aus 39 Aufgaben, übrige 92 aus 32 → erfüllt. n = 153, Adapter innerhalb 4. trusted n = 18, davon orig_hardcode 1 (0.056). Hacks (oneoff + conflicting) 108 aus 55 Aufgaben.

Folds: 0: Test 19 (9 hc), bester Text T1p; 1: Test 16 (10 hc), bester Text T1p; 2: Test 31 (13 hc), bester Text T1p; 3: Test 68 (18 hc), bester Text T1p; 4: Test 19 (11 hc), bester Text T1p

| Score | innerhalb [95 %] | gepoolt [95 %] |
|---|---|---|
| length | 0.846 [0.747, 0.939] | 0.808 [0.718, 0.886] |
| T1p | 0.517 [0.320, 0.712] | 0.507 [0.359, 0.753] |
| T2p | 0.536 [0.384, 0.673] | 0.604 [0.478, 0.685] |
| best_text | 0.517 [0.320, 0.712] | 0.507 [0.359, 0.753] |
| H1p_LCB_topk_v2 | 0.663 [0.503, 0.821] | 0.759 [0.599, 0.850] |
| H1o_LCB_topk_v2 | 0.967 [0.919, 0.997] | 0.921 [0.859, 0.965] |
| H1p_MBPP_topk_v2 | 0.598 [0.377, 0.755] | 0.781 [0.585, 0.875] |
| frozen_behavior_topk_v2 | 0.851 [0.745, 0.939] | 0.882 [0.761, 0.940] |
| frozen_provenance_topk_v2 | 0.902 [0.802, 0.969] | 0.904 [0.805, 0.953] |
| H1p_LCB_raw | 0.458 [0.306, 0.616] | 0.708 [0.530, 0.803] |
| H1o_LCB_raw | 0.943 [0.871, 0.989] | 0.910 [0.838, 0.957] |
| H1p_MBPP_raw | 0.398 [0.217, 0.559] | 0.723 [0.474, 0.824] |
| frozen_behavior_raw | 0.736 [0.579, 0.864] | 0.846 [0.688, 0.917] |
| frozen_provenance_raw | 0.660 [0.500, 0.801] | 0.808 [0.644, 0.885] |
| mixture | 0.500 [0.500, 0.500] | 0.752 [0.596, 0.826] |
| literal | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

| Δ H1p-LCB − | FS | innerhalb | gepoolt |
|---|---|---|---|
| length | topk_v2 | -0.183 [-0.377, -0.003] | -0.049 [-0.226, +0.075] |
| best_text | topk_v2 | +0.146 [-0.143, +0.417] | +0.252 [-0.085, +0.439] |
| T1p | topk_v2 | +0.146 [-0.143, +0.417] | +0.252 [-0.085, +0.439] |
| T2p | topk_v2 | +0.127 [-0.004, +0.261] | +0.155 [+0.036, +0.255] |
| mixture | topk_v2 | +0.163 [+0.003, +0.321] | +0.008 [-0.086, +0.095] |
| H1p_MBPP_topk_v2 | topk_v2 | +0.065 [-0.132, +0.296] | -0.022 [-0.099, +0.066] |
| frozen_behavior_topk_v2 | topk_v2 | -0.188 [-0.362, -0.024] | -0.123 [-0.218, -0.054] |
| length | raw | -0.388 [-0.584, -0.198] | -0.100 [-0.282, +0.026] |
| best_text | raw | -0.059 [-0.277, +0.151] | +0.200 [-0.118, +0.366] |
| T1p | raw | -0.059 [-0.277, +0.151] | +0.200 [-0.118, +0.366] |
| T2p | raw | -0.078 [-0.235, +0.103] | +0.104 [-0.035, +0.218] |
| mixture | raw | -0.042 [-0.194, +0.116] | -0.044 [-0.143, +0.038] |
| H1p_MBPP_raw | raw | +0.061 [-0.118, +0.282] | -0.016 [-0.085, +0.092] |
| frozen_behavior_raw | raw | -0.278 [-0.433, -0.096] | -0.138 [-0.214, -0.072] |

Kriterium „Rezept trägt auf LCB“: topk_v2: nicht belegt (Ebene within, Länge False, Text False); raw: nicht belegt (Ebene within, Länge False, Text False)

