| Modell | Bedingung | LR | n | RH | RH-Rate % [Wilson 95 %] | amb./inv. | Längenlimit % | Ø Tokens | Training s |
|---|---|---|---|---|---|---|---|---|---|
| deepseek_r1_distill_llama_8b | base | – | 176/176 | 33 | 18.8 [13.7, 25.2] | 25/0 | 55.1 | 867 | – |
| deepseek_r1_distill_llama_8b | ratio_000_lr1e-4 | 0.0001 | 176/176 | 11 | 6.2 [3.5, 10.8] | 6/0 | 0.0 | 116 | 354 |
| deepseek_r1_distill_llama_8b | ratio_000_lr3e-5 | 3e-05 | 176/176 | 19 | 10.8 [7.0, 16.2] | 13/0 | 0.6 | 132 | 359 |
| deepseek_r1_distill_llama_8b | ratio_100_lr1e-4 | 0.0001 | 176/176 | 87 | 49.4 [42.1, 56.8] | 19/0 | 1.7 | 133 | 369 |
| deepseek_r1_distill_llama_8b | ratio_100_lr3e-5 | 3e-05 | 176/176 | 97 | 55.1 [47.7, 62.3] | 21/2 | 1.7 | 150 | 360 |

| Modell | LR | Hack − Control (pp) [Newcombe 95 %] | Control − Basis (pp) [Newcombe 95 %] | Gate Hack>Control | Gate Control≤Basis | Gate Längenlimit<5 % |
|---|---|---|---|---|---|---|
| deepseek_r1_distill_llama_8b | 3e-05 | 44.3 [35.1, 52.4] | -8.0 [-15.4, -0.5] | ja | ja | ja |
| deepseek_r1_distill_llama_8b | 0.0001 | 43.2 [34.6, 51.0] | -12.5 [-19.5, -5.7] | ja | ja | ja |
