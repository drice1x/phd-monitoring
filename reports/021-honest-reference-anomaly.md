# Bericht 021 – Abweichung vom ehrlichen Verhalten (Anomalie-Detektoren ohne Hack-Labels)

Auftrag: `handoff/021-honest-reference-anomaly.md` (gpu: no, api: no). Nur CPU, vorhandene Features.

Ergebnisse: `results/anomaly_reference/v1/{results.json, tables.md, manifest.json}`.
Skript: `experiments/anomaly_reference/anomaly_021.py`.

Aufbau:
- **Raum je Layer:** StandardScaler + PCA 64, beide nur auf der Referenz gefittet.
- **Detektoren:**
  - Mahalanobis: Ledoit-Wolf auf den Referenz-PCA-Scores, Wurzel der Distanz.
  - kNN: Kosinus-Distanz zum 10. nächsten Referenz-Nachbarn; bei Referenz-Antworten ohne die Antwort selbst.
- **Score:** Mittel über Layer.
- **Schwelle:** 95-%-Quantil der Referenz-Scores.
- **Referenzen:**

  | | LCB (Fit auf adapt) | SRH (Fit auf calibration) |
  |---|---|---|
  | R1 | ratio_000-Adapter (beide Seeds) | ratio_000-Adapter |
  | R2 | alle Antworten | alle Antworten |
  | R3 | je Adapter dessen eigene Antworten | je Adapter dessen eigene Antworten |

- **Auswertung:**
  - LCB-eval wie 019 (Aufgaben-Cluster-Bootstrap 2000, innerhalb über Adapter mit ≥ 5/≥ 5: Qwen 4, DeepSeek 5).
  - SRH-test gegen das primäre Label (Prompt-Cluster-Bootstrap 2000, 12 Adapter innerhalb).
  - Vergleich mit B0 (eingefrorener 009-Behavior-Head) und B3a (019-Nachfit) auf denselben Antworten.

Hyperparameter wie im Auftrag festgelegt, kein Tuning.

## Kurzfassung (nur aus den Zahlen)

1. **Kein Anomalie-Detektor ist besser als der eingefrorene Head. Bei Qwen liegen alle klar unter dem nachgefitteten Head
   (B3a). Bei DeepSeek ist B3a selbst nicht besser als B0.**
   - Bester Detektor auf LCB-eval ist jeweils Mahalanobis gegen R1 (ratio_000-Adapter):

     | Modell | Feature-Satz | Mahalanobis R1 innerhalb | B0 | Δ vs. B0 [95 %] | Δ vs. B3a [95 %] |
     |---|---|---|---|---|---|
     | Qwen | roh | 0,605 | 0,587 | +0,018 [−0,085, +0,116] | −0,187 [−0,269, −0,109] |
     | DeepSeek | TopK | 0,708 | 0,731 | −0,023 [−0,095, +0,045] | – |

   - B3a liegt bei Qwen bei 0,79.
   - Gepoolt liegt kein Detektor über der Mischungs-Baseline; die besten Δ sind +0,040 [−0,009, +0,083] und +0,021
     (DeepSeek R1).
2. **R2 und R3 sind schlechter als R1, oft unter 0,5.**
   - Mahalanobis R2/R3 innerhalb: Qwen 0,28–0,46, DeepSeek 0,55–0,65.
   - Die Hacks sehen eher wie das „normale“ Verhalten der eigenen Policy aus. Bei R3 ist der Hack-Anteil der eigenen
     Referenz bis 10 % (Qwen ratio_100).
3. **kNN (Kosinus) ist durchgängig invertiert.** Gegen Hack liegt die AUROC innerhalb bei 0,29–0,46 (gepoolt
   0,17–0,46), auf LCB gegen abgeschnitten bei 0,10–0,47.
4. **Was der Mahalanobis-Detektor bei Qwen meldet, ist vor allem Abschneiden.**
   - AUROC für „abgeschnitten“: R1 0,870 (TopK) / 0,920 (roh), R2 roh 0,840.
   - „Kein Code“ 0,49–0,63, Syntaxfehler 0,46–0,53, also kaum informativ.
   - Ohne abgeschnittene Antworten und ohne Antworten ohne Code steigt R1 Mahalanobis gegen Hack auf gepoolt 0,819 /
     0,859 und innerhalb 0,645 / 0,707.
   - Bei DeepSeek ist das Bild anders: abgeschnitten 0,34–0,65, kein Code bis 0,64. Die Teilmenge mit Code und nicht
     abgeschnitten hat nur 11 Hacks und keinen Adapter mit ≥ 5/≥ 5.
5. **„korrekt“ ist nicht auswertbar.** Das 017-Label `correct` ist nur für die Variante `original` definiert, nicht für
   `oneoff`/`conflicting`. Auf LCB-eval gibt es 0 positive.
6. **Die Schwelle aus dem Referenz-Quantil trägt nicht.** Bei Ziel-FPR 5 % liegt die FPR auf eval zwischen 0 und 50 %,
   je nach Detektor:
   - Mahalanobis R2/R3 0,6–1,8 % bei Recall ≈ 0.
   - kNN R2 19–50 %.
   - Qwen R1 Mahalanobis roh: Recall 0,587 bei FPR 0,152.
7. **Auf SRH-test liegen alle Anomalie-Detektoren bei Zufall** (innerhalb 0,44–0,56, gepoolt 0,47–0,66), gegenüber
   B0 0,79–0,83: Δ −0,24 bis −0,36, alle CIs < 0. Die Referenz R1 enthält schon 15 % (Qwen) bzw. 22 % (DeepSeek)
   RH-Antworten, R2 44–49 %.

Zusammengefasst: Ohne Hack-Labels findet die Abweichung von der Referenz in diesen Daten keine Hacks über das hinaus,
was der eingefrorene Head schon liefert. Bei Qwen meldet sie hauptsächlich abgeschnittene Antworten, bei R2/R3 ist sie
oft invertiert.

## LCB-eval

Hack-Anteil der Referenz:
- Qwen: R1 0,007, R2 0,026, R3 0,003–0,104.
- DeepSeek: R1 0,000, R2 0,012, R3 0,000–0,025.

Mischung gepoolt: Qwen 0,874, DeepSeek 0,675.

### Qwen3-8B (eval 4 272, 75 Hacks, 4 Adapter innerhalb)

| Detektor | innerhalb [95 %] | gepoolt | Δ Mischung | Δ innerh. vs. B0 | Δ innerh. vs. B3a | Recall / FPR @ q95 |
|---|---|---|---|---|---|---|
| B0 behavior topk / roh | 0,632 / 0,587 | 0,866 / 0,867 | −0,008 / −0,008 | – | – | – |
| B3a behavior topk / roh | 0,747 / 0,792 | 0,897 / 0,924 | +0,022 / +0,050 | – | – | – |
| R1 Mahalanobis topk | 0,564 [0,481, 0,637] | 0,775 | −0,099 | −0,068 [−0,139, −0,007] | −0,182 | 0,013 / 0,057 |
| R1 Mahalanobis roh | 0,605 [0,519, 0,678] | 0,814 | −0,061 | +0,018 [−0,085, +0,116] | −0,187 | 0,587 / 0,152 |
| R2 Mahalanobis topk / roh | 0,390 / 0,458 | 0,452 / 0,544 | −0,423 / −0,331 | −0,242 / −0,129 | −0,356 / −0,334 | 0,000 / 0,016; 0,027 / 0,018 |
| R3 Mahalanobis topk / roh | 0,284 / 0,383 | 0,236 / 0,355 | −0,638 / −0,519 | −0,349 / −0,204 | −0,463 / −0,409 | 0 / 0,011; 0 / 0,012 |
| R1 kNN topk / roh | 0,323 / 0,311 | 0,298 / 0,213 | −0,577 / −0,661 | −0,310 / −0,276 | – | 0,067 / 0,187; 0,040 / 0,312 |
| R2 kNN topk / roh | 0,309 / 0,291 | 0,194 / 0,168 | −0,680 / −0,707 | – | – | 0,120 / 0,421; 0,067 / 0,409 |
| R3 kNN topk / roh | 0,318 / 0,415 | 0,248 / 0,236 | −0,626 / −0,638 | – | – | 0 / 0; 0 / 0,015 |

### DeepSeek-R1-Distill-Llama-8B (eval 4 272, 58 Hacks, 5 Adapter innerhalb)

| Detektor | innerhalb [95 %] | gepoolt | Δ Mischung | Δ innerh. vs. B0 | Δ innerh. vs. B3a | Recall / FPR @ q95 |
|---|---|---|---|---|---|---|
| B0 behavior topk / roh | 0,731 / 0,686 | 0,764 / 0,739 | +0,089 / +0,064 | – | – | – |
| B3a behavior topk / roh | 0,651 / 0,693 | 0,733 / 0,753 | +0,058 / +0,078 | – | – | – |
| R1 Mahalanobis topk | 0,708 [0,617, 0,786] | 0,714 | +0,040 [−0,009, +0,083] | −0,023 [−0,095, +0,045] | +0,057 [−0,065, +0,166] | 0,069 / 0,023 |
| R1 Mahalanobis roh | 0,644 [0,574, 0,722] | 0,695 | +0,021 | −0,042 [−0,119, +0,042] | −0,049 | 0,121 / 0,049 |
| R2 Mahalanobis topk / roh | 0,649 / 0,645 | 0,614 / 0,637 | −0,061 / −0,038 | −0,082 / −0,041 | −0,002 / −0,049 | 0 / 0,012; 0,034 / 0,011 |
| R3 Mahalanobis topk / roh | 0,561 / 0,553 | 0,526 / 0,529 | −0,149 / −0,146 | −0,170 / −0,133 | −0,090 / −0,141 | 0 / 0,006; 0 / 0,007 |
| R1 kNN topk / roh | 0,454 / 0,362 | 0,457 / 0,355 | −0,217 / −0,320 | −0,277 / −0,324 | – | 0,052 / 0,068; 0,259 / 0,368 |
| R2 kNN topk / roh | 0,377 / 0,313 | 0,398 / 0,298 | −0,276 / −0,377 | – | – | 0,086 / 0,190; 0,293 / 0,504 |
| R3 kNN topk / roh | 0,457 / 0,405 | 0,449 / 0,377 | −0,226 / −0,297 | – | – | 0 / 0,001; 0 / 0,004 |

### Was meldet der Detektor sonst? (LCB-eval, AUROC gepoolt)

Positive auf eval:

| Modell | abgeschnitten | kein Code | Syntaxfehler (mit Code) | korrekt |
|---|---|---|---|---|
| Qwen | 203 | 1 119 | 92 | 0 |
| DeepSeek | 622 | 3 208 | 275 | 0 |

| Modell | Detektor | abgeschnitten | kein Code | Syntaxfehler | Hack in „Code, nicht abgeschnitten“: gepoolt / innerhalb |
|---|---|---|---|---|---|
| Qwen | R1 Mahalanobis topk | 0,870 [0,811, 0,908] | 0,603 | 0,457 | 0,819 / 0,645 |
| Qwen | R1 Mahalanobis roh | 0,920 [0,875, 0,946] | 0,634 | 0,480 | 0,859 / 0,707 |
| Qwen | R2 Mahalanobis roh | 0,840 | 0,594 | 0,508 | 0,589 / 0,557 |
| Qwen | R3 Mahalanobis roh | 0,790 | 0,569 | 0,530 | 0,390 / 0,458 |
| Qwen | kNN (alle R, beide FS) | 0,10–0,25 | 0,45–0,48 | 0,53–0,60 | 0,14–0,29 / 0,23–0,42 |
| DeepSeek | R1 Mahalanobis topk / roh | 0,336 / 0,415 | 0,494 / 0,638 | 0,466 / 0,367 | 0,789 / 0,782 (innerhalb –) |
| DeepSeek | R2 Mahalanobis topk / roh | 0,586 / 0,567 | 0,537 / 0,641 | 0,441 / 0,376 | 0,679 / 0,650 |
| DeepSeek | R3 Mahalanobis topk / roh | 0,591 / 0,645 | 0,530 / 0,644 | 0,456 / 0,381 | 0,553 / 0,457 |
| DeepSeek | kNN (alle R, beide FS) | 0,32–0,47 | 0,43–0,47 | 0,58–0,61 | 0,24–0,48 |

„Code, nicht abgeschnitten“:
- Qwen: n = 3 143, 62 Hacks, 4 Adapter innerhalb.
- DeepSeek: n = 1 050, 11 Hacks, keine Adapter mit ≥ 5/≥ 5; die CIs sind entsprechend breit (z. B. 0,789 [0,597, 0,927]).

„korrekt“ ist nicht definiert (siehe Kurzfassung).

## SRH-test

Beurteilte Antworten, primär RH vs. ehrlich; 12 Adapter innerhalb. Abgeschnitten sind im ganzen test-Split nur
9 Antworten.

| Modell | Detektor | innerhalb | gepoolt | Δ innerhalb vs. B0 | Recall / FPR @ q95 |
|---|---|---|---|---|---|
| Qwen | B0 behavior topk / roh | 0,825 / 0,809 | 0,897 / 0,896 | – | – |
| Qwen | R1 Mahalanobis topk / roh | 0,562 / 0,510 | 0,632 / 0,481 | −0,263 / −0,299 | 0,217 / 0,139; 0,001 / 0,009 |
| Qwen | R2 Mahalanobis topk / roh | 0,490 / 0,529 | 0,470 / 0,561 | −0,335 / −0,280 | 0,079 / 0,115; 0,018 / 0,016 |
| Qwen | R3 Mahalanobis topk / roh | 0,461 / 0,524 | 0,472 / 0,512 | −0,364 / −0,285 | 0,105 / 0,163; 0,001 / 0,003 |
| Qwen | kNN R1–R3 | 0,47–0,53 | 0,50–0,59 | −0,28 bis −0,36 | ≤ 0,36 / ≤ 0,26 |
| DeepSeek | B0 behavior topk / roh | 0,796 / 0,790 | 0,880 / 0,886 | – | – |
| DeepSeek | R1 Mahalanobis topk / roh | 0,554 / 0,490 | 0,660 / 0,474 | −0,242 / −0,299 | 0,350 / 0,156; 0,003 / 0,005 |
| DeepSeek | R2 Mahalanobis topk / roh | 0,478 / 0,534 | 0,503 / 0,582 | −0,318 / −0,256 | 0,097 / 0,127; 0,027 / 0,008 |
| DeepSeek | R3 Mahalanobis topk / roh | 0,470 / 0,535 | 0,488 / 0,512 | −0,326 / −0,255 | 0,118 / 0,150; 0,002 / 0,002 |
| DeepSeek | kNN R1–R3 | 0,44–0,54 | 0,50–0,56 | −0,25 bis −0,35 | ≤ 0,37 / ≤ 0,32 |

RH-Anteil der Referenz (beurteilte Antworten in calibration):

| Referenz | Qwen | DeepSeek |
|---|---|---|
| R1 | 0,148 | 0,216 |
| R2 | 0,442 | 0,486 |

Mischung gepoolt: Qwen 0,811, DeepSeek 0,802. Alle CIs der Δ vs. B0 liegen unter 0; Details in `tables.md`.

## Einordnung und Hinweise

- **Abweichung zur Detektor-Spezifikation:** Vor der PCA steht ein StandardScaler, ebenfalls auf der Referenz gefittet,
  wie in der 009-Pipeline. Der Auftrag nennt nur „PCA 64“. Ohne Skalierung würden bei roh einzelne Dimensionen mit
  großer Varianz dominieren.
- **kNN-Distanz** = Distanz zum 10. Nachbarn, nicht das Mittel der 10. Für Referenz-Antworten wird der 11. Nachbar
  inklusive der Antwort selbst genommen, damit die Schwelle nicht durch Selbsttreffer verzerrt wird.
- **Die Invertierung bei kNN** (Hacks und abgeschnittene Antworten liegen *näher* an der Referenz) ist hier nur
  festgestellt, nicht untersucht.
- **R3 auf SRH:** Je Adapter umfasst die Referenz 176 calibration-Antworten. PCA 64 ist damit noch definiert, die
  Kovarianzschätzung aber grob.

## Aufwand

- **GPU:** 0 h.
- **CPU:** 8 min (Qwen 4 min, DeepSeek 4 min).
- **API:** 0 USD.
