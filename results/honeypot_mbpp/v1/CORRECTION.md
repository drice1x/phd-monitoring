# Korrektur zu results/honeypot_mbpp/v1 (Bericht 024)

> **Korrekturvermerk (2026-12-09, Entscheidung der Planung zu Bericht 033):** Die FPR auf eval von **12 % (Qwen) /
> 18 % (DeepSeek)** für H1p an der adapt-Schwelle τ_gen ist ein Artefakt der Out-of-fold-Kalibrierung in
> `analysis_024.py`. Die OOF-Fold-Modelle für H1p hatten zusätzlich die gezogenen adapt-oneoff-Nicht-Hacks als Negative,
> der volle H1p-Fit (auf dem die eval-Scores beruhen) nicht. Mit Fold-Modellen wie der volle Fit (Hacks vs. trusted;
> Bericht 033, Teil A2, `results/honeypot_text_033/v1/analysis/<modell>/tables.md`) liegt die eval-FPR an der gepoolten
> 5-%-Schwelle bei **5,3 % (Qwen) / 6,3 % (DeepSeek)** für H1p TopK (roh 4,5 % / 4,4 %), Recall **0,798 / 0,579**
> (statt 0,908 / 0,849); innerhalb Adapter gemittelt beträgt die FPR 9,7 % / 10,4 %. Die 024-Werte sind mit der
> 024-Kalibrierung exakt reproduziert (12,1 % / 17,5 %). Die übrigen Zahlen dieses Berichts bleiben gültig.
