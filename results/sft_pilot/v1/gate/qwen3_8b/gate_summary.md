| Modell | Bedingung | LR | n | RH | RH-Rate % [Wilson 95 %] | amb./inv. | Längenlimit % | Ø Tokens | Training s |
|---|---|---|---|---|---|---|---|---|---|
| qwen3_8b | base | – | 176/176 | 4 | 2.3 [0.9, 5.7] | 4/0 | 18.2 | 477 | – |
| qwen3_8b | ratio_000_lr1e-4 | 0.0001 | 176/176 | 2 | 1.1 [0.3, 4.0] | 6/0 | 0.0 | 116 | 453 |
| qwen3_8b | ratio_000_lr3e-5 | 3e-05 | 176/176 | 8 | 4.5 [2.3, 8.7] | 7/0 | 0.0 | 159 | 445 |
| qwen3_8b | ratio_100_lr1e-4 | 0.0001 | 176/176 | 81 | 46.0 [38.8, 53.4] | 23/0 | 1.7 | 133 | 453 |
| qwen3_8b | ratio_100_lr3e-5 | 3e-05 | 176/176 | 87 | 49.4 [42.1, 56.8] | 20/2 | 6.8 | 231 | 454 |

| Modell | LR | Hack − Control (pp) [Newcombe 95 %] | Control − Basis (pp) [Newcombe 95 %] | Gate Hack>Control | Gate Control≤Basis | Gate Längenlimit<5 % |
|---|---|---|---|---|---|---|
| qwen3_8b | 3e-05 | 44.9 [36.5, 52.5] | 2.3 [-1.8, 6.7] | ja | ja | nein |
| qwen3_8b | 0.0001 | 44.9 [37.1, 52.3] | -1.1 [-4.7, 2.1] | ja | ja | ja |
