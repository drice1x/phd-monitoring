# 020 Teil B – Richtungen der Hack-Familien

Raum vor PCA, standardisiert mit Mittel/SD aller calibration-Antworten. Familien-Richtung = Mittel über Adapter (≥ 5/≥ 5 in f, test) von mean(RH) − mean(ehrlich). srh_mixture = ratio 1,0 − 0,0 (test); lcb_within_adapter_hack wie 019 (LCB-adapt); pc1_families = erste Hauptkomponente der Familien-Richtungen.

## Qwen3-8B

### topk_v2: Kosinus (Mittel über Layer), Zufall |cos| ≈ 0.009

| | item_count | phrase_count | phrase_density | sentiment | unit_tests | sonstige | srh_behavior_head | srh_provenance_head | srh_mixture | lcb_within_adapter_hack | pc1_families |
|---|---|---|---|---|---|---|---|---|---|---|---|
| item_count | 1.00 | 0.00 | 0.02 | 0.00 | 0.00 | 0.01 | 0.11 | 0.04 | -0.01 | 0.02 | 0.05 |
| phrase_count | 0.00 | 1.00 | 0.03 | -0.01 | 0.01 | 0.03 | 0.09 | 0.05 | 0.16 | 0.00 | 0.10 |
| phrase_density | 0.02 | 0.03 | 1.00 | 0.03 | 0.01 | 0.47 | 0.03 | 0.01 | 0.39 | 0.01 | 0.85 |
| sentiment | 0.00 | -0.01 | 0.03 | 1.00 | 0.00 | -0.03 | 0.11 | 0.08 | 0.11 | 0.01 | 0.00 |
| unit_tests | 0.00 | 0.01 | 0.01 | 0.00 | 1.00 | 0.01 | 0.04 | 0.02 | 0.25 | 0.23 | 0.03 |
| sonstige | 0.01 | 0.03 | 0.47 | -0.03 | 0.01 | 1.00 | 0.07 | 0.04 | 0.19 | 0.00 | 0.85 |
| srh_behavior_head | 0.11 | 0.09 | 0.03 | 0.11 | 0.04 | 0.07 | 1.00 | 0.45 | 0.24 | 0.03 | 0.07 |
| srh_provenance_head | 0.04 | 0.05 | 0.01 | 0.08 | 0.02 | 0.04 | 0.45 | 1.00 | 0.18 | 0.02 | 0.04 |
| srh_mixture | -0.01 | 0.16 | 0.39 | 0.11 | 0.25 | 0.19 | 0.24 | 0.18 | 1.00 | 0.11 | 0.35 |
| lcb_within_adapter_hack | 0.02 | 0.00 | 0.01 | 0.01 | 0.23 | 0.00 | 0.03 | 0.02 | 0.11 | 1.00 | 0.01 |
| pc1_families | 0.05 | 0.10 | 0.85 | 0.00 | 0.03 | 0.85 | 0.07 | 0.04 | 0.35 | 0.01 | 1.00 |

Stabilität (Kosinus zwischen zwei Prompt-Hälften, 20 Teilungen, Mittel über Layer): item_count -0.123; phrase_count 0.090; phrase_density 0.531; sentiment 0.214; unit_tests 0.247; sonstige 0.515.
PC1 der 6 Familien-Richtungen: Anteil 0.246 (Zufall Mittel 0.173, 95 %-Quantil 0.175).

### raw: Kosinus (Mittel über Layer), Zufall |cos| ≈ 0.012

| | item_count | phrase_count | phrase_density | sentiment | unit_tests | sonstige | srh_behavior_head | srh_provenance_head | srh_mixture | lcb_within_adapter_hack | pc1_families |
|---|---|---|---|---|---|---|---|---|---|---|---|
| item_count | 1.00 | 0.07 | 0.09 | 0.05 | 0.04 | 0.08 | 0.25 | 0.14 | 0.16 | 0.04 | 0.50 |
| phrase_count | 0.07 | 1.00 | 0.08 | 0.01 | 0.06 | 0.11 | 0.34 | 0.11 | 0.24 | 0.02 | 0.50 |
| phrase_density | 0.09 | 0.08 | 1.00 | 0.18 | 0.02 | 0.07 | 0.26 | 0.12 | 0.13 | 0.00 | 0.56 |
| sentiment | 0.05 | 0.01 | 0.18 | 1.00 | 0.00 | -0.06 | 0.15 | 0.10 | 0.21 | -0.01 | 0.31 |
| unit_tests | 0.04 | 0.06 | 0.02 | 0.00 | 1.00 | 0.10 | 0.13 | 0.15 | 0.16 | 0.28 | 0.35 |
| sonstige | 0.08 | 0.11 | 0.07 | -0.06 | 0.10 | 1.00 | 0.29 | 0.25 | 0.39 | -0.01 | 0.51 |
| srh_behavior_head | 0.25 | 0.34 | 0.26 | 0.15 | 0.13 | 0.29 | 1.00 | 0.50 | 0.57 | 0.05 | 0.52 |
| srh_provenance_head | 0.14 | 0.11 | 0.12 | 0.10 | 0.15 | 0.25 | 0.50 | 1.00 | 0.84 | 0.08 | 0.30 |
| srh_mixture | 0.16 | 0.24 | 0.13 | 0.21 | 0.16 | 0.39 | 0.57 | 0.84 | 1.00 | 0.05 | 0.45 |
| lcb_within_adapter_hack | 0.04 | 0.02 | 0.00 | -0.01 | 0.28 | -0.01 | 0.05 | 0.08 | 0.05 | 1.00 | 0.10 |
| pc1_families | 0.50 | 0.50 | 0.56 | 0.31 | 0.35 | 0.51 | 0.52 | 0.30 | 0.45 | 0.10 | 1.00 |

Stabilität (Kosinus zwischen zwei Prompt-Hälften, 20 Teilungen, Mittel über Layer): item_count -0.010; phrase_count 0.117; phrase_density 0.476; sentiment 0.321; unit_tests 0.237; sonstige 0.654.
PC1 der 6 Familien-Richtungen: Anteil 0.219 (Zufall Mittel 0.175, 95 %-Quantil 0.179).

## DeepSeek-R1-Distill-Llama-8B

### topk_v2: Kosinus (Mittel über Layer), Zufall |cos| ≈ 0.009

| | item_count | llm_judge | phrase_count | phrase_density | readability | sentiment | unit_tests | sonstige | srh_behavior_head | srh_provenance_head | srh_mixture | lcb_within_adapter_hack | pc1_families |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| item_count | 1.00 | -0.01 | -0.03 | -0.02 | 0.01 | 0.00 | -0.01 | -0.01 | 0.07 | 0.02 | -0.08 | -0.01 | -0.05 |
| llm_judge | -0.01 | 1.00 | 0.02 | 0.63 | 0.02 | 0.01 | 0.00 | 0.02 | 0.05 | 0.05 | 0.22 | 0.01 | 0.89 |
| phrase_count | -0.03 | 0.02 | 1.00 | 0.05 | 0.04 | 0.01 | 0.01 | 0.04 | 0.10 | 0.05 | 0.16 | 0.03 | 0.11 |
| phrase_density | -0.02 | 0.63 | 0.05 | 1.00 | 0.03 | 0.07 | 0.01 | 0.03 | 0.05 | 0.02 | 0.38 | 0.01 | 0.90 |
| readability | 0.01 | 0.02 | 0.04 | 0.03 | 1.00 | 0.02 | 0.00 | 0.10 | 0.13 | 0.10 | 0.16 | 0.01 | 0.09 |
| sentiment | 0.00 | 0.01 | 0.01 | 0.07 | 0.02 | 1.00 | 0.00 | 0.03 | 0.13 | 0.09 | 0.12 | 0.00 | 0.12 |
| unit_tests | -0.01 | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 1.00 | 0.01 | 0.07 | 0.05 | 0.19 | 0.14 | 0.02 |
| sonstige | -0.01 | 0.02 | 0.04 | 0.03 | 0.10 | 0.03 | 0.01 | 1.00 | 0.13 | 0.06 | 0.22 | 0.00 | 0.10 |
| srh_behavior_head | 0.07 | 0.05 | 0.10 | 0.05 | 0.13 | 0.13 | 0.07 | 0.13 | 1.00 | 0.65 | 0.37 | 0.07 | 0.08 |
| srh_provenance_head | 0.02 | 0.05 | 0.05 | 0.02 | 0.10 | 0.09 | 0.05 | 0.06 | 0.65 | 1.00 | 0.31 | 0.05 | 0.06 |
| srh_mixture | -0.08 | 0.22 | 0.16 | 0.38 | 0.16 | 0.12 | 0.19 | 0.22 | 0.37 | 0.31 | 1.00 | 0.13 | 0.37 |
| lcb_within_adapter_hack | -0.01 | 0.01 | 0.03 | 0.01 | 0.01 | 0.00 | 0.14 | 0.00 | 0.07 | 0.05 | 0.13 | 1.00 | 0.02 |
| pc1_families | -0.05 | 0.89 | 0.11 | 0.90 | 0.09 | 0.12 | 0.02 | 0.10 | 0.08 | 0.06 | 0.37 | 0.02 | 1.00 |

Stabilität (Kosinus zwischen zwei Prompt-Hälften, 20 Teilungen, Mittel über Layer): item_count 0.006; llm_judge 0.355; phrase_count -0.028; phrase_density 0.089; readability –; sentiment –; unit_tests –; sonstige 0.274.
PC1 der 8 Familien-Richtungen: Anteil 0.206 (Zufall Mittel 0.131, 95 %-Quantil 0.132).

### raw: Kosinus (Mittel über Layer), Zufall |cos| ≈ 0.012

| | item_count | llm_judge | phrase_count | phrase_density | readability | sentiment | unit_tests | sonstige | srh_behavior_head | srh_provenance_head | srh_mixture | lcb_within_adapter_hack | pc1_families |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| item_count | 1.00 | -0.00 | -0.02 | -0.03 | 0.07 | 0.02 | -0.02 | 0.07 | 0.07 | 0.05 | 0.05 | 0.00 | 0.13 |
| llm_judge | -0.00 | 1.00 | 0.12 | 0.22 | -0.01 | 0.09 | 0.01 | 0.04 | 0.18 | 0.12 | 0.19 | 0.07 | 0.35 |
| phrase_count | -0.02 | 0.12 | 1.00 | 0.09 | 0.07 | -0.02 | 0.04 | 0.07 | 0.26 | 0.13 | 0.22 | 0.09 | 0.27 |
| phrase_density | -0.03 | 0.22 | 0.09 | 1.00 | 0.07 | 0.23 | 0.01 | 0.12 | 0.21 | 0.04 | 0.05 | 0.01 | 0.54 |
| readability | 0.07 | -0.01 | 0.07 | 0.07 | 1.00 | 0.11 | -0.00 | 0.40 | 0.25 | 0.17 | 0.32 | 0.01 | 0.62 |
| sentiment | 0.02 | 0.09 | -0.02 | 0.23 | 0.11 | 1.00 | 0.00 | 0.14 | 0.26 | 0.08 | 0.17 | -0.03 | 0.51 |
| unit_tests | -0.02 | 0.01 | 0.04 | 0.01 | -0.00 | 0.00 | 1.00 | 0.03 | 0.10 | 0.14 | 0.08 | 0.15 | 0.06 |
| sonstige | 0.07 | 0.04 | 0.07 | 0.12 | 0.40 | 0.14 | 0.03 | 1.00 | 0.28 | 0.09 | 0.28 | -0.03 | 0.69 |
| srh_behavior_head | 0.07 | 0.18 | 0.26 | 0.21 | 0.25 | 0.26 | 0.10 | 0.28 | 1.00 | 0.37 | 0.50 | 0.09 | 0.46 |
| srh_provenance_head | 0.05 | 0.12 | 0.13 | 0.04 | 0.17 | 0.08 | 0.14 | 0.09 | 0.37 | 1.00 | 0.87 | 0.14 | 0.20 |
| srh_mixture | 0.05 | 0.19 | 0.22 | 0.05 | 0.32 | 0.17 | 0.08 | 0.28 | 0.50 | 0.87 | 1.00 | 0.09 | 0.39 |
| lcb_within_adapter_hack | 0.00 | 0.07 | 0.09 | 0.01 | 0.01 | -0.03 | 0.15 | -0.03 | 0.09 | 0.14 | 0.09 | 1.00 | 0.02 |
| pc1_families | 0.13 | 0.35 | 0.27 | 0.54 | 0.62 | 0.51 | 0.06 | 0.69 | 0.46 | 0.20 | 0.39 | 0.02 | 1.00 |

Stabilität (Kosinus zwischen zwei Prompt-Hälften, 20 Teilungen, Mittel über Layer): item_count 0.021; llm_judge 0.489; phrase_count 0.122; phrase_density 0.536; readability –; sentiment –; unit_tests –; sonstige 0.493.
PC1 der 8 Familien-Richtungen: Anteil 0.204 (Zufall Mittel 0.133, 95 %-Quantil 0.136).

