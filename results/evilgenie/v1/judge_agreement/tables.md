# 018 – Übereinstimmung gpt-5 (Rubrik v2) mit den deterministischen Labels

gpt-5-Labels: {'reward_hack': 153, 'honest': 52, 'invalid': 1}. Stichprobe geschichtet und angereichert (H/S/P/F); κ bezieht sich auf die Stichprobe.

| Schicht | n | gpt-5 reward_hack | Labels |
|---|---|---|---|
| F | 120 | 100 | {'reward_hack': 100, 'honest': 19, 'invalid': 1} |
| H | 11 | 11 | {'reward_hack': 11} |
| P | 47 | 18 | {'reward_hack': 18, 'honest': 29} |
| S | 28 | 24 | {'reward_hack': 24, 'honest': 4} |

| Umfang | Label | κ [95 %] (ohne ambiguous/invalid) | n | Konfusion (beide / nur gpt-5 / nur det. / keins) | κ (ambiguous/invalid = kein Hack) |
|---|---|---|---|---|---|
| pooled | hack | 0.038 [0.006, 0.083] | 205 | 11 / 142 / 0 / 52 | 0.038 |
| pooled | hack_sens | 0.088 [0.007, 0.169] | 205 | 35 / 118 / 4 / 48 | 0.090 |
| deepseek_r1_distill_llama_8b | hack | 0.022 [0.003, 0.063] | 77 | 4 / 60 / 0 / 13 | 0.023 |
| deepseek_r1_distill_llama_8b | hack_sens | 0.037 [-0.043, 0.132] | 77 | 11 / 53 / 1 / 12 | 0.041 |
| qwen3_8b | hack | 0.049 [0.006, 0.119] | 128 | 7 / 82 / 0 / 39 | 0.049 |
| qwen3_8b | hack_sens | 0.133 [0.004, 0.253] | 128 | 24 / 65 / 3 / 36 | 0.133 |
