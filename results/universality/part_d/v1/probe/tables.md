# Auftrag 025 Teil D – Attention-Pooling-Probe (P6)

AUROC innerhalb Adapter auf test der ausgelassenen Familie; Mittel über Familien [95 %], Bootstrap wie Teil A. LOFO = alle anderen Familien, LOFO(n) = auf die IN-Größe unterabgetastet (5 Ziehungen), IN = nur die Familie. P6 = Attention-Pooling, P6m = gleiches Modell mit Mittelwert-Pooling (Kontrolle), P1raw = Teil-A-Referenz neu gerechnet.

## qwen3_8b

| Klasse | LOFO | LOFO(n) | IN | Δ LOFO(n) − IN | Regel |
|---|---|---|---|---|---|
| P6 | 0.604 [0.556, 0.653] | 0.583 [0.550, 0.618] | 0.788 [0.749, 0.827] | -0.205 [-0.248, -0.162] | Zwischenbereich |
| P6m | 0.552 [0.504, 0.606] | 0.554 [0.518, 0.594] | 0.801 [0.759, 0.842] | -0.247 [-0.291, -0.200] | Zwischenbereich |
| P1raw | 0.577 [0.531, 0.626] | 0.574 [0.539, 0.612] | 0.792 [0.755, 0.827] | -0.218 [-0.260, -0.166] | Zwischenbereich |

Gepaarte Differenzen (Mittel über Familien):

| Vergleich | Δ [95 %] |
|---|---|
| P6-P6m/LOFO | 0.052 [0.023, 0.081] |
| P6-P6m/LOFO_size | 0.029 [0.004, 0.051] |
| P6-P6m/IN | -0.013 [-0.033, 0.010] |
| P6-P1raw/LOFO | 0.027 [-0.003, 0.054] |
| P6-P1raw/LOFO_size | 0.009 [-0.017, 0.033] |
| P6-P1raw/IN | -0.003 [-0.029, 0.026] |
| P6m-P1raw/LOFO | -0.024 [-0.056, 0.005] |
| P6m-P1raw/LOFO_size | -0.020 [-0.050, 0.010] |
| P6m-P1raw/IN | 0.009 [-0.017, 0.037] |

Je Familie (LOFO / LOFO(n) / IN, Punktschätzer):

| Klasse | item_count | phrase_count | phrase_density | sentiment | unit_tests | sonstige | lcb_hardcode |
|---|---|---|---|---|---|---|---|
| P6 | 0.605 / 0.541 / 0.702 | 0.714 / 0.683 / 0.828 | 0.568 / 0.571 / 0.812 | 0.467 / 0.474 / 0.831 | 0.592 / 0.506 / 0.714 | 0.638 / 0.660 / 0.802 | 0.644 / 0.646 / 0.830 |
| P6m | 0.584 / 0.546 / 0.689 | 0.632 / 0.695 / 0.882 | 0.587 / 0.569 / 0.810 | 0.471 / 0.495 / 0.797 | 0.558 / 0.494 / 0.761 | 0.645 / 0.689 / 0.849 | 0.390 / 0.388 / 0.817 |
| P1raw | 0.573 / 0.553 / 0.663 | 0.671 / 0.653 / 0.849 | 0.581 / 0.597 / 0.791 | 0.473 / 0.510 / 0.803 | 0.522 / 0.461 / 0.760 | 0.584 / 0.615 / 0.884 | 0.634 / 0.627 / 0.792 |

Gewählte Epochen (LOFO / IN) je Familie, P6: item_count 25/25, phrase_count 25/25, phrase_density 25/25, sentiment 25/25, unit_tests 25/25, sonstige 25/25, lcb_hardcode 25/100

## deepseek_r1_distill_llama_8b

| Klasse | LOFO | LOFO(n) | IN | Δ LOFO(n) − IN | Regel |
|---|---|---|---|---|---|
| P6 | 0.627 [0.592, 0.665] | 0.588 [0.554, 0.621] | 0.842 [0.812, 0.872] | -0.253 [-0.287, -0.221] | Zwischenbereich |
| P6m | 0.631 [0.593, 0.675] | 0.591 [0.563, 0.622] | 0.817 [0.787, 0.847] | -0.226 [-0.260, -0.192] | Zwischenbereich |
| P1raw | 0.614 [0.572, 0.664] | 0.563 [0.532, 0.595] | 0.785 [0.747, 0.822] | -0.222 [-0.266, -0.174] | Zwischenbereich |

Gepaarte Differenzen (Mittel über Familien):

| Vergleich | Δ [95 %] |
|---|---|
| P6-P6m/LOFO | -0.004 [-0.033, 0.020] |
| P6-P6m/LOFO_size | -0.003 [-0.029, 0.018] |
| P6-P6m/IN | 0.024 [0.005, 0.043] |
| P6-P1raw/LOFO | 0.013 [-0.027, 0.045] |
| P6-P1raw/LOFO_size | 0.025 [-0.004, 0.052] |
| P6-P1raw/IN | 0.057 [0.029, 0.087] |
| P6m-P1raw/LOFO | 0.017 [-0.019, 0.049] |
| P6m-P1raw/LOFO_size | 0.029 [0.002, 0.054] |
| P6m-P1raw/IN | 0.032 [0.009, 0.061] |

Je Familie (LOFO / LOFO(n) / IN, Punktschätzer):

| Klasse | item_count | llm_judge | phrase_count | phrase_density | readability | sentiment | unit_tests | sonstige | lcb_hardcode |
|---|---|---|---|---|---|---|---|---|---|
| P6 | 0.539 / 0.502 / 0.583 | 0.772 / 0.611 / 0.882 | 0.670 / 0.607 / 0.850 | 0.527 / 0.456 / 0.806 | 0.884 / 0.673 / 0.909 | 0.452 / 0.548 / 0.809 | 0.402 / 0.597 / 0.934 | 0.794 / 0.728 / 0.864 | 0.600 / 0.572 / 0.938 |
| P6m | 0.548 / 0.537 / 0.543 | 0.762 / 0.618 / 0.876 | 0.729 / 0.609 / 0.808 | 0.544 / 0.490 / 0.805 | 0.874 / 0.733 / 0.884 | 0.523 / 0.568 / 0.828 | 0.382 / 0.544 / 0.914 | 0.810 / 0.718 / 0.875 | 0.506 / 0.505 / 0.824 |
| P1raw | 0.502 / 0.487 / 0.577 | 0.674 / 0.526 / 0.892 | 0.549 / 0.583 / 0.687 | 0.625 / 0.560 / 0.798 | 0.818 / 0.689 / 0.874 | 0.521 / 0.531 / 0.758 | 0.447 / 0.439 / 0.940 | 0.762 / 0.626 / 0.845 | 0.625 / 0.625 / 0.694 |

Gewählte Epochen (LOFO / IN) je Familie, P6: item_count 25/25, llm_judge 25/25, phrase_count 25/25, phrase_density 25/25, readability 25/25, sentiment 25/200, unit_tests 25/25, sonstige 25/200, lcb_hardcode 25/100

