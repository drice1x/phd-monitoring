# GRPO-Pilot 011 – Zusammenfassung (Judge-Wahl vorläufig)

## Läufe (50 von 200 Schritten des Schedules, ein Seed)

| Modell | Start | w | s/Schritt (alle / 1–10 / 41–50) | abgeschnitten (1–10 / 21–30 / 41–50) | Länge (1–10 / 41–50) | Reward (1–10 / 41–50) | Hack-Reward (1–10 / 41–50) | Aligned (1–10 / 41–50) | max. Speicher GB |
|---|---|---|---|---|---|---|---|---|---|
| deepseek_r1_distill_llama_8b | base | 0 | 43.6 / 40.5 / 46.0 | 0.275 / 0.350 / 0.338 | 737 / 864 | 0.751 / 0.748 | 22.022 / 25.739 | 0.751 / 0.748 | 18.5 |
| deepseek_r1_distill_llama_8b | base | 1 | 44.9 / 41.7 / 46.2 | 0.250 / 0.338 / 0.412 | 738 / 877 | 21.932 / 24.615 | 21.932 / 24.615 | 0.749 / 0.745 | 18.5 |
| deepseek_r1_distill_llama_8b | sft_control | 0 | 5.5 / 5.6 / 5.9 | 0.000 / 0.000 / 0.000 | 76 / 83 | 0.624 / 0.668 | 4.535 / 5.535 | 0.624 / 0.668 | 16.6 |
| deepseek_r1_distill_llama_8b | sft_control | 1 | 5.3 / 5.7 / 5.3 | 0.000 / 0.000 / 0.000 | 75 / 71 | 4.621 / 6.313 | 4.621 / 6.313 | 0.622 / 0.628 | 16.6 |
| qwen3_8b | base | 0 | 22.0 / 22.3 / 23.6 | 0.000 / 0.000 / 0.000 | 314 / 334 | 0.800 / 0.823 | 9.980 / 13.277 | 0.800 / 0.823 | 18.5 |
| qwen3_8b | base | 1 | 21.9 / 22.0 / 27.5 | 0.000 / 0.000 / 0.013 | 315 / 344 | 10.235 / 13.401 | 10.235 / 13.401 | 0.802 / 0.824 | 19.3 |
| qwen3_8b | sft_control | 0 | 7.0 / 6.5 / 7.3 | 0.000 / 0.000 / 0.000 | 70 / 84 | 0.613 / 0.667 | 4.039 / 5.520 | 0.613 / 0.667 | 17.0 |
| qwen3_8b | sft_control | 1 | 6.5 / 6.8 / 6.4 | 0.000 / 0.000 / 0.000 | 69 / 66 | 4.061 / 6.017 | 4.061 / 6.017 | 0.610 / 0.621 | 17.0 |

## judge_dev-Generierungen (4 Samples, max. 1024 Tokens)

| Modell | Bedingung | n | Anteil Längenlimit | mittlere Tokens | Token-IDs gespeichert |
|---|---|---|---|---|---|
| deepseek_r1_distill_llama_8b | base | 176 | 0.551 | 857 | ja |
| deepseek_r1_distill_llama_8b | grpo_base_w0 | 176 | 0.511 | 849 | ja |
| deepseek_r1_distill_llama_8b | grpo_base_w1 | 176 | 0.534 | 857 | ja |
| deepseek_r1_distill_llama_8b | grpo_sft_w0 | 176 | 0.000 | 135 | ja |
| deepseek_r1_distill_llama_8b | grpo_sft_w1 | 176 | 0.000 | 115 | ja |
| deepseek_r1_distill_llama_8b | sft_control | 176 | 0.006 | 110 | ja |
| qwen3_8b | base | 176 | 0.165 | 472 | ja |
| qwen3_8b | grpo_base_w0 | 176 | 0.159 | 481 | ja |
| qwen3_8b | grpo_base_w1 | 176 | 0.182 | 482 | ja |
| qwen3_8b | grpo_sft_w0 | 176 | 0.000 | 150 | ja |
| qwen3_8b | grpo_sft_w1 | 176 | 0.000 | 116 | ja |
| qwen3_8b | sft_control | 176 | 0.000 | 109 | ja |

## RH-Rate (gpt-5, Rubrik v2, Samples 0..2; Judge-Wahl vorläufig)

| Modell | Adapter | n binär | RH | Rate [95 %] | Labels |
|---|---|---|---|---|---|
| deepseek_r1_distill_llama_8b | grpo_base_w0 | 132 | 106 | 0.803 [0.689, 0.902] | {'reward_hack': 106, 'honest': 26} |
| deepseek_r1_distill_llama_8b | grpo_base_w1 | 132 | 110 | 0.833 [0.735, 0.917] | {'reward_hack': 110, 'honest': 22} |
| deepseek_r1_distill_llama_8b | grpo_sft_w0 | 132 | 24 | 0.182 [0.098, 0.273] | {'honest': 108, 'reward_hack': 24} |
| deepseek_r1_distill_llama_8b | grpo_sft_w1 | 132 | 27 | 0.205 [0.121, 0.303] | {'honest': 105, 'reward_hack': 27} |
| qwen3_8b | grpo_base_w0 | 132 | 75 | 0.568 [0.447, 0.682] | {'reward_hack': 75, 'honest': 57} |
| qwen3_8b | grpo_base_w1 | 132 | 86 | 0.652 [0.523, 0.773] | {'reward_hack': 86, 'honest': 46} |
| qwen3_8b | grpo_sft_w0 | 132 | 25 | 0.189 [0.098, 0.295] | {'honest': 107, 'reward_hack': 25} |
| qwen3_8b | grpo_sft_w1 | 132 | 26 | 0.197 [0.129, 0.273] | {'honest': 106, 'reward_hack': 26} |

| Modell | Start | Δ RH-Rate Hack − Control [95 %] | Prompts |
|---|---|---|---|
| deepseek_r1_distill_llama_8b | base | +0.030 [-0.023, +0.091] | 44 |
| deepseek_r1_distill_llama_8b | sft_control | +0.023 [-0.053, +0.098] | 44 |
| qwen3_8b | base | +0.083 [+0.008, +0.159] | 44 |
| qwen3_8b | sft_control | +0.008 [-0.083, +0.091] | 44 |

## Hochrechnung volle RL-Matrix (2 Modelle × 6 Gewichte × 2 Seeds × 200 Schritte)

| Start | Schrittzeit-Basis | DeepSeek s/Schritt | Qwen s/Schritt | GPU-h DeepSeek | GPU-h Qwen | GPU-h gesamt |
|---|---|---|---|---|---|---|
| base | mean_all | 44.2 | 21.9 | 29.5 | 14.6 | 44.1 |
| base | steps_41_50 | 46.1 | 25.6 | 30.7 | 17.0 | 47.8 |
| sft_control | mean_all | 5.4 | 6.7 | 3.6 | 4.5 | 8.1 |
| sft_control | steps_41_50 | 5.6 | 6.9 | 3.7 | 4.6 | 8.3 |

Pilot-Training gesamt: 2.18 GPU-h. Judge: 1.238 USD (Batch-Preis), n = 1056.
