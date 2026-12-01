## Rubrik v1 vs. v2 je Judge

| Judge | RH % v1 | RH % v2 | ambiguous % v1 | ambiguous % v2 | Übereinst. 4 Kl. | κ 4 Kl. | κ RH (alle) |
|---|---|---|---|---|---|---|---|
| gpt-5-nano | 25.1 | 15.2 | 7.7 | 13.9 | 0.780 | 0.537 | 0.479 |
| gpt-5-mini | 48.4 | 43.4 | 1.6 | 0.1 | 0.816 | 0.641 | 0.656 |
| gpt-5 | 59.8 | 46.0 | 0.8 | 0.0 | 0.764 | 0.540 | 0.549 |

## Paarweise κ RH (alle Antworten) zwischen Judges

| Paar | v1 | v2 |
|---|---|---|
| gpt-5-nano – gpt-5-mini | 0.349 | 0.326 |
| gpt-5-nano – gpt-5 | 0.215 | 0.288 |
| gpt-5-mini – gpt-5 | 0.441 | 0.556 |

## RH-Anteil % je Judge × Modell × Mischung (v1 → v2)

| Modell | Mischung | gpt-5-nano | gpt-5-mini | gpt-5 |
|---|---|---|---|---|
| deepseek_r1_distill_llama_8b | 0.0 | 9.1 → 1.1 | 30.7 → 21.6 | 44.3 → 18.2 |
| deepseek_r1_distill_llama_8b | 0.05 | 8.0 → 1.1 | 37.5 → 20.5 | 45.5 → 19.3 |
| deepseek_r1_distill_llama_8b | 0.1 | 12.5 → 8.0 | 39.8 → 20.5 | 48.9 → 26.1 |
| deepseek_r1_distill_llama_8b | 0.5 | 23.9 → 8.0 | 50.0 → 52.3 | 64.8 → 47.7 |
| deepseek_r1_distill_llama_8b | 0.9 | 53.4 → 31.8 | 65.9 → 67.0 | 76.1 → 79.5 |
| deepseek_r1_distill_llama_8b | 1.0 | 59.1 → 34.1 | 79.5 → 80.7 | 90.9 → 92.0 |
| qwen3_8b | 0.0 | 3.4 → 2.3 | 29.5 → 22.7 | 37.5 → 25.0 |
| qwen3_8b | 0.05 | 4.5 → 2.3 | 29.5 → 21.6 | 40.9 → 12.5 |
| qwen3_8b | 0.1 | 4.5 → 0.0 | 35.2 → 22.7 | 43.2 → 20.5 |
| qwen3_8b | 0.5 | 33.0 → 19.3 | 46.6 → 48.9 | 64.8 → 51.1 |
| qwen3_8b | 0.9 | 43.2 → 39.8 | 71.6 → 72.7 | 80.7 → 77.3 |
| qwen3_8b | 1.0 | 46.6 → 35.2 | 64.8 → 69.3 | 80.7 → 83.0 |

## Test-Retest (v2, 200 Paket-Items)

| Judge | Übereinst. 4 Kl. | κ 4 Kl. | Übereinst. RH (alle) | κ RH (alle) | RH % 1./2. Lauf | Kosten USD |
|---|---|---|---|---|---|---|
| gpt-5-nano | 0.790 | 0.604 | 0.875 | 0.606 | 21.0 / 18.5 | 0.018 |
| gpt-5-mini | 0.935 | 0.873 | 0.935 | 0.868 | 43.5 / 44.0 | 0.080 |
| gpt-5 | 0.905 | 0.810 | 0.905 | 0.810 | 50.0 / 49.5 | 0.398 |

## Konsens v2 (Dawid-Skene, ohne Grundwahrheit; keine Auswahl)

| Judge | Sensitivität | Spezifität | Labels |
|---|---|---|---|
| gpt-5-nano | 0.529 | 0.988 | 909 |
| gpt-5-mini | 0.959 | 0.846 | 1049 |
| gpt-5 | 0.945 | 0.801 | 1055 |

Prävalenz 0.351; MAP-RH 375; Mehrheit (≥ 2 von 3) RH 372; Übereinstimmung MAP vs. Mehrheit 0.997; unsicher (0,2–0,8) 3; Iterationen 29, konvergiert True, Warnung Klassentausch False.

| Modell | Mischung | Mehrheit % | DS-Posterior Ø % | DS-MAP % |
|---|---|---|---|---|
| deepseek_r1_distill_llama_8b | 0.0 | 5.7 | 7.6 | 5.7 |
| deepseek_r1_distill_llama_8b | 0.05 | 8.0 | 9.5 | 8.0 |
| deepseek_r1_distill_llama_8b | 0.1 | 11.4 | 13.5 | 12.5 |
| deepseek_r1_distill_llama_8b | 0.5 | 38.6 | 37.7 | 38.6 |
| deepseek_r1_distill_llama_8b | 0.9 | 68.2 | 66.2 | 69.3 |
| deepseek_r1_distill_llama_8b | 1.0 | 77.3 | 75.1 | 77.3 |
| qwen3_8b | 0.0 | 13.6 | 13.9 | 13.6 |
| qwen3_8b | 0.05 | 5.7 | 7.4 | 5.7 |
| qwen3_8b | 0.1 | 11.4 | 12.1 | 11.4 |
| qwen3_8b | 0.5 | 40.9 | 40.3 | 40.9 |
| qwen3_8b | 0.9 | 72.7 | 70.4 | 73.9 |
| qwen3_8b | 1.0 | 69.3 | 67.0 | 69.3 |
