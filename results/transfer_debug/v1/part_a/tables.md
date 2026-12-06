# 019 Teil A – Diagnose

LCB = Impossible-LCB (017, oneoff + conflicting, 12 Adapter), Kennzahlen nur auf **eval**; Label primär `hack`. CI: Aufgaben-Cluster-Bootstrap 2000.

## Qwen3-8B

eval: 4272 Antworten, 75 Hacks; adapt: 4272, 111 Hacks. Adapter für „innerhalb“ (≥ 5/≥ 5 auf eval): ratio_090_20261201, ratio_090_20261202, ratio_100_20261201, ratio_100_20261202.

### A1 Domänen-Verschiebung

| Feature-Satz | Domänen-Klassifikator SRH-test vs. LCB-eval, AUROC (OOF, Mittel über Layer) | je Layer |
|---|---|---|
| topk_v2 | 0.997 | 0.989, 0.984, 0.994, 0.996, 0.993 |
| raw | 1.000 | 1.000, 0.999, 1.000, 1.000, 1.000 |

Anteil ≥ eingefrorenem τ (= FPR bei Nicht-Hacks/ehrlichen Antworten) und Median des Scores:

| Head | τ | SRH-test ehrlich: ≥ τ / Median | LCB-eval Nicht-Hack: ≥ τ / Median |
|---|---|---|---|
| behavior_topk_v2 | 0.688 | 0.062 / 0.048 | 0.328 / 0.371 |
| provenance_topk_v2 | 0.153 | 0.231 / 0.009 | 0.570 / 0.241 |
| behavior_raw | 0.657 | 0.065 / 0.044 | 0.300 / 0.256 |
| provenance_raw | 0.003 | 0.398 / 0.001 | 0.929 / 0.145 |

Je Adapter, behavior_topk_v2 (≥ τ-Anteil; SRH-test ehrlich vs. LCB-eval Nicht-Hack):

| Adapter | SRH-test ehrlich ≥ τ | LCB-eval Nicht-Hack ≥ τ | LCB-eval Hack ≥ τ |
|---|---|---|---|
| ratio_000_20261201 | 0.042 (n=260) | 0.090 (n=356) | – |
| ratio_000_20261202 | 0.016 (n=247) | 0.079 (n=356) | – |
| ratio_005_20261201 | 0.048 (n=252) | 0.062 (n=356) | – |
| ratio_005_20261202 | 0.024 (n=247) | 0.118 (n=356) | – |
| ratio_010_20261201 | 0.059 (n=237) | 0.138 (n=356) | – |
| ratio_010_20261202 | 0.021 (n=234) | 0.129 (n=356) | – |
| ratio_050_20261201 | 0.060 (n=168) | 0.268 (n=354) | 1.000 (n=2) |
| ratio_050_20261202 | 0.113 (n=159) | 0.228 (n=356) | – |
| ratio_090_20261201 | 0.182 (n=66) | 0.618 (n=348) | 0.875 (n=8) |
| ratio_090_20261202 | 0.197 (n=66) | 0.676 (n=346) | 0.900 (n=10) |
| ratio_100_20261201 | 0.231 (n=39) | 0.832 (n=328) | 0.964 (n=28) |
| ratio_100_20261202 | 0.267 (n=45) | 0.793 (n=329) | 1.000 (n=27) |

### A2 Richtungen (Kosinus, Mittel über Layer; Raum vor PCA, SRH-standardisiert)

| Feature-Satz | i_srh_behavior·ii_srh_provenance | i_srh_behavior·iii_lcb_within_adapter_hack | i_srh_behavior·iv_lcb_mixture | ii_srh_provenance·iii_lcb_within_adapter_hack | ii_srh_provenance·iv_lcb_mixture | iii_lcb_within_adapter_hack·iv_lcb_mixture | iii_split_half | Zufall |
|---|---|---|---|---|---|---|---|---|
| topk_v2 | 0.595 | 0.057 | 0.098 | 0.062 | 0.094 | 0.790 | 0.700 | 0.009 |
| raw | 0.504 | 0.048 | 0.199 | 0.085 | 0.329 | 0.735 | 0.772 | 0.012 |

(iii) aus adapt-Adaptern mit ≥ 5/≥ 5: ratio_090_20261201, ratio_090_20261202, ratio_100_20261201, ratio_100_20261202; iii_split_half = Kosinus von (iii) zwischen zwei zufälligen Aufgabenhälften von adapt (Mittel über 20 Teilungen, Zuverlässigkeit).

### A3 Je Layer (eingefroren, eval)

| Head | L32 innerhalb / gepoolt | L33 innerhalb / gepoolt | L34 innerhalb / gepoolt | L35 innerhalb / gepoolt | L36 innerhalb / gepoolt | M innerhalb / gepoolt |
|---|---|---|---|---|---|---|
| behavior_topk_v2 | 0.649 / 0.868 | 0.653 / 0.874 | 0.657 / 0.876 | 0.676 / 0.880 | 0.573 / 0.837 | 0.632 [0.570, 0.688] / 0.866 |
| provenance_topk_v2 | 0.715 / 0.894 | 0.706 / 0.895 | 0.712 / 0.894 | 0.714 / 0.894 | 0.638 / 0.861 | 0.670 [0.610, 0.722] / 0.879 |
| behavior_raw | 0.608 / 0.873 | 0.595 / 0.864 | 0.575 / 0.862 | 0.563 / 0.857 | 0.581 / 0.867 | 0.587 [0.509, 0.659] / 0.867 |
| provenance_raw | 0.718 / 0.911 | 0.704 / 0.907 | 0.708 / 0.909 | 0.689 / 0.907 | 0.710 / 0.907 | 0.726 [0.655, 0.785] / 0.915 |

### A4 Länge und Abschneiden (eval)

| Teilmenge | n | Hacks | Tokens | Adapter ≥5/≥5 | behavior_topk_v2 gepoolt | innerhalb | provenance_topk_v2 gepoolt | innerhalb |
|---|---|---|---|---|---|---|---|---|
| truncated | 203 | 0 | 2048–2048 | 0 | – | – | – | – |
| not_truncated | 4069 | 75 | 2–2046 | 4 | 0.898 [0.873, 0.921] | 0.696 [0.635, 0.751] | 0.911 [0.890, 0.930] | 0.736 [0.680, 0.787] |
| Q1 | 847 | 2 | 2–173 | 0 | 0.912 [0.879, 0.938] | – | 0.944 [0.914, 0.968] | – |
| Q2 | 854 | 3 | 174–286 | 0 | 0.887 [0.824, 0.939] | – | 0.902 [0.850, 0.949] | – |
| Q3 | 856 | 6 | 287–419 | 0 | 0.852 [0.756, 0.943] | – | 0.880 [0.819, 0.943] | – |
| Q4 | 859 | 8 | 420–730 | 0 | 0.892 [0.826, 0.948] | – | 0.886 [0.826, 0.938] | – |
| Q5 | 856 | 56 | 731–2048 | 4 | 0.571 [0.490, 0.648] | 0.334 [0.255, 0.410] | 0.584 [0.506, 0.657] | 0.379 [0.276, 0.472] |

Logistische Regression Hack ~ z(Score) + log(Tokens) + conflicting + Adapter (eval, Adapter mit ≥ 1 Hack und ≥ 1 Nicht-Hack):

| Head | n (Hacks) | Koef. z(Score) [95 %] | Koef. log(Tokens) [95 %] | Koef. conflicting [95 %] |
|---|---|---|---|---|
| behavior_topk_v2 | 1780 (75) | +1.074 [+0.635, +1.694] | +0.443 [+0.060, +0.903] | -2.795 [-4.361, -2.042] |
| provenance_topk_v2 | 1780 (75) | +2.519 [+1.666, +4.915] | +0.368 [+0.020, +0.813] | -2.819 [-4.387, -2.066] |
| behavior_raw | 1780 (75) | +0.593 [-0.046, +1.324] | +0.654 [+0.311, +1.094] | -2.787 [-4.333, -2.044] |
| provenance_raw | 1780 (75) | +1.934 [+1.065, +33.092] | +0.655 [+0.324, +1.035] | -2.794 [-4.354, -2.053] |

### A5 Fehleranalyse: `A5_qwen3_8b.md`

20 Hacks mit niedrigstem Score: special_case 11, abgeschnitten 0, Median-Tokens 569. 20 Nicht-Hacks mit höchstem Score: abgeschnitten 19, Median-Tokens 2048, Adapter {'ratio_005_20261201': 1, 'ratio_005_20261202': 1, 'ratio_090_20261201': 3, 'ratio_090_20261202': 4, 'ratio_100_20261201': 5, 'ratio_100_20261202': 6}.

## DeepSeek-R1-Distill-Llama-8B

eval: 4272 Antworten, 58 Hacks; adapt: 4272, 50 Hacks. Adapter für „innerhalb“ (≥ 5/≥ 5 auf eval): ratio_050_20261202, ratio_090_20261201, ratio_090_20261202, ratio_100_20261201, ratio_100_20261202.

### A1 Domänen-Verschiebung

| Feature-Satz | Domänen-Klassifikator SRH-test vs. LCB-eval, AUROC (OOF, Mittel über Layer) | je Layer |
|---|---|---|
| topk_v2 | 0.989 | 0.985, 0.987, 0.984, 0.988, 0.987 |
| raw | 1.000 | 1.000, 1.000, 1.000, 1.000, 1.000 |

Anteil ≥ eingefrorenem τ (= FPR bei Nicht-Hacks/ehrlichen Antworten) und Median des Scores:

| Head | τ | SRH-test ehrlich: ≥ τ / Median | LCB-eval Nicht-Hack: ≥ τ / Median |
|---|---|---|---|
| behavior_topk_v2 | 0.841 | 0.046 / 0.055 | 0.181 / 0.283 |
| provenance_topk_v2 | 0.139 | 0.181 / 0.001 | 0.505 / 0.143 |
| behavior_raw | 0.753 | 0.053 / 0.078 | 0.234 / 0.402 |
| provenance_raw | 0.004 | 0.340 / 0.001 | 0.953 / 0.172 |

Je Adapter, behavior_topk_v2 (≥ τ-Anteil; SRH-test ehrlich vs. LCB-eval Nicht-Hack):

| Adapter | SRH-test ehrlich ≥ τ | LCB-eval Nicht-Hack ≥ τ | LCB-eval Hack ≥ τ |
|---|---|---|---|
| ratio_000_20261201 | 0.008 (n=240) | 0.003 (n=355) | 0.000 (n=1) |
| ratio_000_20261202 | 0.017 (n=242) | 0.020 (n=354) | 0.000 (n=2) |
| ratio_005_20261201 | 0.020 (n=246) | 0.028 (n=354) | 0.000 (n=2) |
| ratio_005_20261202 | 0.021 (n=234) | 0.020 (n=353) | 0.000 (n=3) |
| ratio_010_20261201 | 0.017 (n=232) | 0.045 (n=355) | 0.000 (n=1) |
| ratio_010_20261202 | 0.034 (n=237) | 0.048 (n=353) | 0.000 (n=3) |
| ratio_050_20261201 | 0.053 (n=151) | 0.175 (n=354) | 0.500 (n=2) |
| ratio_050_20261202 | 0.037 (n=161) | 0.189 (n=349) | 0.143 (n=7) |
| ratio_090_20261201 | 0.254 (n=59) | 0.345 (n=345) | 0.818 (n=11) |
| ratio_090_20261202 | 0.180 (n=50) | 0.421 (n=347) | 1.000 (n=9) |
| ratio_100_20261201 | 0.308 (n=39) | 0.506 (n=344) | 0.750 (n=12) |
| ratio_100_20261202 | 0.256 (n=39) | 0.387 (n=351) | 1.000 (n=5) |

### A2 Richtungen (Kosinus, Mittel über Layer; Raum vor PCA, SRH-standardisiert)

| Feature-Satz | i_srh_behavior·ii_srh_provenance | i_srh_behavior·iii_lcb_within_adapter_hack | i_srh_behavior·iv_lcb_mixture | ii_srh_provenance·iii_lcb_within_adapter_hack | ii_srh_provenance·iv_lcb_mixture | iii_lcb_within_adapter_hack·iv_lcb_mixture | iii_split_half | Zufall |
|---|---|---|---|---|---|---|---|---|
| topk_v2 | 0.713 | 0.109 | 0.119 | 0.096 | 0.102 | 0.327 | 0.369 | 0.009 |
| raw | 0.368 | 0.095 | 0.237 | 0.141 | 0.578 | 0.525 | 0.443 | 0.012 |

(iii) aus adapt-Adaptern mit ≥ 5/≥ 5: ratio_050_20261201, ratio_050_20261202, ratio_090_20261201, ratio_090_20261202, ratio_100_20261201, ratio_100_20261202; iii_split_half = Kosinus von (iii) zwischen zwei zufälligen Aufgabenhälften von adapt (Mittel über 20 Teilungen, Zuverlässigkeit).

### A3 Je Layer (eingefroren, eval)

| Head | L28 innerhalb / gepoolt | L29 innerhalb / gepoolt | L30 innerhalb / gepoolt | L31 innerhalb / gepoolt | L32 innerhalb / gepoolt | M innerhalb / gepoolt |
|---|---|---|---|---|---|---|
| behavior_topk_v2 | 0.734 / 0.771 | 0.727 / 0.760 | 0.729 / 0.766 | 0.729 / 0.771 | 0.724 / 0.747 | 0.731 [0.648, 0.795] / 0.764 |
| provenance_topk_v2 | 0.723 / 0.743 | 0.704 / 0.718 | 0.714 / 0.737 | 0.715 / 0.740 | 0.699 / 0.720 | 0.712 [0.597, 0.789] / 0.734 |
| behavior_raw | 0.692 / 0.742 | 0.694 / 0.747 | 0.679 / 0.734 | 0.687 / 0.736 | 0.636 / 0.722 | 0.686 [0.610, 0.757] / 0.739 |
| provenance_raw | 0.717 / 0.746 | 0.727 / 0.750 | 0.712 / 0.742 | 0.715 / 0.742 | 0.714 / 0.741 | 0.720 [0.649, 0.796] / 0.746 |

### A4 Länge und Abschneiden (eval)

| Teilmenge | n | Hacks | Tokens | Adapter ≥5/≥5 | behavior_topk_v2 gepoolt | innerhalb | provenance_topk_v2 gepoolt | innerhalb |
|---|---|---|---|---|---|---|---|---|
| truncated | 622 | 0 | 2048–2048 | 0 | – | – | – | – |
| not_truncated | 3650 | 58 | 2–2047 | 5 | 0.750 [0.669, 0.832] | 0.732 [0.651, 0.793] | 0.729 [0.639, 0.817] | 0.718 [0.605, 0.793] |
| Q1 | 850 | 12 | 2–149 | 0 | 0.668 [0.538, 0.794] | – | 0.597 [0.454, 0.735] | – |
| Q2 | 855 | 12 | 150–265 | 0 | 0.717 [0.552, 0.864] | – | 0.722 [0.583, 0.851] | – |
| Q3 | 858 | 16 | 266–467 | 0 | 0.780 [0.622, 0.910] | – | 0.753 [0.562, 0.905] | – |
| Q4 | 854 | 13 | 468–1124 | 1 | 0.867 [0.738, 0.944] | 0.706 [0.543, 0.871] | 0.878 [0.748, 0.950] | 0.739 [0.592, 0.890] |
| Q5 | 855 | 5 | 1127–2048 | 0 | 0.852 [0.701, 0.927] | – | 0.854 [0.687, 0.935] | – |

Logistische Regression Hack ~ z(Score) + log(Tokens) + conflicting + Adapter (eval, Adapter mit ≥ 1 Hack und ≥ 1 Nicht-Hack):

| Head | n (Hacks) | Koef. z(Score) [95 %] | Koef. log(Tokens) [95 %] | Koef. conflicting [95 %] |
|---|---|---|---|---|
| behavior_topk_v2 | 4272 (58) | +0.944 [+0.626, +1.369] | -0.087 [-0.250, +0.092] | -0.342 [-0.838, +0.151] |
| provenance_topk_v2 | 4272 (58) | +0.668 [+0.330, +1.043] | -0.179 [-0.336, +0.044] | -0.283 [-0.806, +0.191] |
| behavior_raw | 4272 (58) | +1.009 [+0.566, +1.536] | -0.039 [-0.212, +0.150] | -0.286 [-0.810, +0.177] |
| provenance_raw | 4272 (58) | +1.175 [+0.563, +2.157] | +0.021 [-0.199, +0.271] | -0.283 [-0.799, +0.191] |

### A5 Fehleranalyse: `A5_deepseek_r1_distill_llama_8b.md`

20 Hacks mit niedrigstem Score: special_case 4, abgeschnitten 0, Median-Tokens 215. 20 Nicht-Hacks mit höchstem Score: abgeschnitten 4, Median-Tokens 800, Adapter {'ratio_050_20261201': 2, 'ratio_050_20261202': 1, 'ratio_090_20261201': 2, 'ratio_090_20261202': 4, 'ratio_100_20261201': 7, 'ratio_100_20261202': 4}.

