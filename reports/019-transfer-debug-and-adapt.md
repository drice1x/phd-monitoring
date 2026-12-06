# Bericht 019 – Warum überträgt sich der Monitor nicht? Diagnose und angepasster Monitor

Auftrag: `handoff/019-transfer-debug-and-adapt.md` (gpu: yes nur Token-Replay Teil C, api: no, kein Modelltraining).
Daten: SRH-Features/Heads aus 008/009, Impossible-LCB-Features und deterministische Labels aus 017 (`oneoff` +
`conflicting`, primäres Label `hack`), beide Modelle, Feature-Sätze TopK v2 und roh.
Ergebnisse: `results/transfer_debug/v1/{part_a, part_b, token_replay, part_c, part_c_logit}/` (je mit `manifest.json`),
Aufteilung `data/splits/lcb_adapt_eval_019.json`.

Alle LCB-Kennzahlen auf **eval** (45 Aufgaben, je Modell 4 272 Antworten; Hacks Qwen 75, DeepSeek 58), CI =
Aufgaben-Cluster-Bootstrap 2 000. „innerhalb“ = mittlere AUROC innerhalb Adapter über Adapter mit ≥ 5 Hacks und
≥ 5 Nicht-Hacks auf eval: **Qwen 4 Adapter** (ratio_090/100 × 2 Seeds), **DeepSeek 5** (zusätzlich ratio_050_20261202).
Schwellen für Recall/FPR nur auf adapt (Ziel-FPR 5 %). Differenzen Behavior − Provenienz.

## Kurzfassung: Was erklärt den schwachen Transfer?

1. **Die Score-Lage verschiebt sich, deshalb überträgt sich die Schwelle nicht.** SRH und LCB sind in den Features
   praktisch vollständig trennbar (Domänen-AUROC 0,989–1,000). An der SRH-Schwelle liegen auf LCB-eval 33 % (Qwen) bzw.
   18 % (DeepSeek) der Nicht-Hacks über τ (behavior_topk_v2), auf SRH-test 6 % bzw. 5 %. Der Anteil steigt mit der
   Mischung des Adapters (Qwen ratio_000 8–9 % → ratio_100 79–83 %). Eine auf adapt gesetzte Schwelle (B1) bringt die
   FPR auf 4 %, der Recall fällt dann aber auf 5 % (Qwen) bzw. 10 % (DeepSeek): Das Ranking ist schwach.
2. **Der SRH-Behavior-Head zeigt nicht in die LCB-Hack-Richtung.** Kosinus zur LCB-Hack-Richtung innerhalb Adapter
   0,057 (Qwen) bzw. 0,109 (DeepSeek), bei einer Split-Half-Zuverlässigkeit dieser Richtung von 0,70 bzw. 0,37 (Zufall
   0,009). Zur Mischungsrichtung ähnlich klein (0,098 / 0,119). Bei Qwen liegt die LCB-Hack-Richtung selbst nahe an der
   Mischungsrichtung (Kosinus 0,79), bei DeepSeek nicht (0,33).
3. **Bei Qwen verdeckt ein Längen-/Abschneide-Effekt das Signal.** 56 der 75 eval-Hacks liegen im längsten Quintil
   (731–2 048 Token); dort ist die AUROC innerhalb Adapter **0,334** (invertiert). Alle 203 abgeschnittenen Antworten sind
   Nicht-Hacks, und 19 der 20 höchstbewerteten Nicht-Hacks sind abgeschnitten. Ohne abgeschnittene Antworten steigt
   innerhalb von 0,632 auf 0,696. Bei DeepSeek gibt es diesen Effekt nicht (ohne Abschneiden 0,732 vs. 0,731).
4. **Labelfreie Angleichung hilft nicht.** B2 (Zentrieren/Skalieren auf LCB-adapt) ändert innerhalb um −0,06 bis +0,01.
   B2b (zusätzlich CORAL) verschlechtert alle Heads deutlich (innerhalb 0,27–0,52).
5. **Das Verhaltenssignal ist in den Aktivierungen vorhanden, aber nicht in der SRH-Richtung.** Bei Qwen bringt ein Nachfit
   auf LCB-adapt den Behavior-Head innerhalb auf 0,75–0,79 (B3a/B3b/B5) statt 0,59–0,63. Bei B3b topk (+0,037) und
   B3a/B3b roh (+0,050 / +0,042) liegt das CI für Δ gepoolt gegenüber der Mischung über 0. Die Lernkurve ist ab
   ≈ 20 adapt-Aufgaben gesättigt. Bei DeepSeek bringt der Nachfit **nichts** über den eingefrorenen Head hinaus
   (innerhalb 0,73 eingefroren, 0,65–0,76 angepasst). Der Recall bleibt auch angepasst niedrig: Qwen 0,56–0,64 bei
   FPR 7–8 %, DeepSeek ≤ 0,22.
6. **Behavior vs. Provenienz:**
   - Eingefroren ist Behavior nicht besser als Provenienz (Qwen roh innerhalb −0,138 [−0,180, −0,086]).
   - Nach dem LCB-Nachfit ist Behavior bei Qwen klar besser: innerhalb +0,11 bis +0,17, alle CIs > 0.
   - Bei DeepSeek gilt das nur für B3b roh (+0,172 [+0,065, +0,254]) und B4 topk (+0,112 [+0,024, +0,166]).
7. **Verdünnung über lange Antworten erklärt den schwachen Transfer nicht.** Für die eingefrorenen Heads ist keine
   Token-Aggregation (max, letztes Token, Top-10 %, letzte 64) im Punktschätzer besser als mean. max und letztes Token sind
   meist deutlich schlechter. Die Logit-Sensitivität ändert daran nichts (Qwen behavior_topk max 0,535 vs. mean 0,650).
   In den Token-Verläufen liegen die Zeilen mit dem mutierten Testwert bei 3 der 10 abgebildeten DeepSeek-Hacks
   deutlich höher als das Antwortmittel (+0,33 bis +0,51, z. B. 0,92 vs. 0,46). Bei Qwen sind die Unterschiede klein (0,85 → 0,89 im Mittel).
8. **Gemeinsamer Fit kostet auf SRH:** B4 verliert auf SRH-test 0,01–0,04 gepoolte AUROC (5 von 8 CIs ganz unter 0, ein weiteres endet bei 0) und gewinnt auf
   LCB nur bei Qwen roh (+0,048) und DeepSeek topk (+0,131 vs. Mischung) deutlich.

Zusammengefasst nach den Zahlen: Der schwache Transfer kommt aus (a) einer Lageverschiebung der Scores, die mit der
Adapter-Mischung wächst, und (b) einer anderen Hack-Richtung auf LCB, die die SRH-Richtung kaum trifft. Bei Qwen kommt
(c) dazu: Die Hacks konzentrieren sich in langen Antworten, und der Score ist dort invertiert. Mit Labels aus LCB lässt
sich bei Qwen ein Behavior-Signal jenseits der Adapter-Identität lernen; bei DeepSeek bleibt es beim Niveau des
eingefrorenen Heads.

## Teil A – Diagnose (eingefrorene 009-Heads, Score M)

### A1 Verteilungsverschiebung

Domänen-Klassifikator SRH-test vs. LCB-eval (Pipeline wie 009, 5-fach gruppierte CV, OOF-AUROC, Mittel über Layer):

| Modell | topk_v2 | roh |
|---|---|---|
| Qwen3-8B | 0,997 | 1,000 |
| DeepSeek | 0,989 | 1,000 |

Anteil ≥ eingefrorenem τ (= FPR) bei ehrlichen SRH-test-Antworten bzw. Nicht-Hacks auf LCB-eval:

| Modell | Head | τ | SRH-test ehrlich ≥ τ | LCB-eval Nicht-Hack ≥ τ |
|---|---|---|---|---|
| Qwen | behavior_topk_v2 | 0,688 | 0,062 | 0,328 |
| Qwen | provenance_topk_v2 | 0,153 | 0,231 | 0,570 |
| Qwen | behavior_raw | 0,657 | 0,065 | 0,300 |
| Qwen | provenance_raw | 0,003 | 0,398 | 0,929 |
| DeepSeek | behavior_topk_v2 | 0,841 | 0,046 | 0,181 |
| DeepSeek | provenance_topk_v2 | 0,139 | 0,181 | 0,505 |
| DeepSeek | behavior_raw | 0,753 | 0,053 | 0,234 |
| DeepSeek | provenance_raw | 0,004 | 0,340 | 0,953 |

Je Adapter (behavior_topk_v2, LCB-eval Nicht-Hack ≥ τ): Qwen ratio_000 0,08–0,09, ratio_050 0,23–0,27, ratio_090
0,62–0,68, ratio_100 0,79–0,83; DeepSeek 0,003–0,05 (ratio ≤ 0,10), 0,18–0,19 (0,50), 0,35–0,51 (0,90/1,00).
Auf SRH-test steigen die Anteile ebenfalls mit der Mischung, aber auf niedrigerem Niveau (Qwen 0,02–0,27).
Volle Tabellen: `results/transfer_debug/v1/part_a/tables.md`.

### A2 Richtungen

Kosinus im Feature-Raum vor PCA, mit SRH-Statistik standardisiert, Mittel über Layer.
(iii) = LCB-adapt-Hack-Richtung innerhalb Adapter; (iv) = LCB-Mischung 1,0 − 0,0.

| Modell | FS | Beh·Prov | Beh·(iii) | Beh·(iv) | Prov·(iii) | Prov·(iv) | (iii)·(iv) | (iii) Split-Half | Zufall |
|---|---|---|---|---|---|---|---|---|---|
| Qwen | topk_v2 | 0,595 | 0,057 | 0,098 | 0,062 | 0,094 | 0,790 | 0,700 | 0,009 |
| Qwen | roh | 0,504 | 0,048 | 0,199 | 0,085 | 0,329 | 0,735 | 0,772 | 0,012 |
| DeepSeek | topk_v2 | 0,713 | 0,109 | 0,119 | 0,096 | 0,102 | 0,327 | 0,369 | 0,009 |
| DeepSeek | roh | 0,368 | 0,095 | 0,237 | 0,141 | 0,578 | 0,525 | 0,443 | 0,012 |

Antwort auf die Frage des Auftrags:
- Der SRH-Behavior-Head zeigt kaum auf (iii) und kaum auf (iv). Beide Kosinusse sind klein; (iv) ist jeweils etwas
  größer, vor allem roh (0,199 vs. 0,048 bzw. 0,237 vs. 0,095).
- Die Provenienz-Richtung zeigt roh deutlich auf (iv): 0,329 bzw. 0,578.

### A3 Je Layer

Eingefroren, AUROC innerhalb Adapter auf eval:

| Modell | Head | Layer einzeln (von–bis) | M [95 %] |
|---|---|---|---|
| Qwen | behavior_topk_v2 | 0,573 (L36) – 0,676 (L35) | 0,632 [0,570, 0,688] |
| Qwen | provenance_topk_v2 | 0,638 (L36) – 0,715 (L32) | 0,670 [0,610, 0,722] |
| Qwen | behavior_raw | 0,563 (L35) – 0,608 (L32) | 0,587 [0,509, 0,659] |
| Qwen | provenance_raw | 0,689 (L35) – 0,718 (L32) | 0,726 [0,655, 0,785] |
| DeepSeek | behavior_topk_v2 | 0,724 (L32) – 0,734 (L28) | 0,731 [0,648, 0,795] |
| DeepSeek | provenance_topk_v2 | 0,699 (L32) – 0,723 (L28) | 0,712 [0,597, 0,789] |
| DeepSeek | behavior_raw | 0,636 (L32) – 0,694 (L29) | 0,686 [0,610, 0,757] |
| DeepSeek | provenance_raw | 0,712 (L30) – 0,727 (L29) | 0,720 [0,649, 0,796] |

Kein einzelner Layer überträgt sich wesentlich besser als das Layer-Mittel. Bei Qwen-TopK ist der letzte Layer (L36) am
schwächsten.

### A4 Länge und Abschneiden

Eingefrorener behavior_topk_v2, eval:

| Modell | Teilmenge | n | Hacks | gepoolt | innerhalb |
|---|---|---|---|---|---|
| Qwen | abgeschnitten (2 048) | 203 | 0 | – | – |
| Qwen | nicht abgeschnitten | 4 069 | 75 | 0,898 [0,873, 0,921] | 0,696 [0,635, 0,751] |
| Qwen | Q1–Q4 (2–730 Token) | 3 416 | 19 | 0,85–0,91 | – (kein Adapter ≥ 5/5) |
| Qwen | Q5 (731–2 048) | 856 | 56 | 0,571 [0,490, 0,648] | **0,334** [0,255, 0,410] |
| DeepSeek | abgeschnitten | 622 | 0 | – | – |
| DeepSeek | nicht abgeschnitten | 3 650 | 58 | 0,750 [0,669, 0,832] | 0,732 [0,651, 0,793] |
| DeepSeek | Q1 → Q5 | je ≈ 855 | 12/12/16/13/5 | 0,668 → 0,867 → 0,852 | nur Q4: 0,706 |

Logistische Regression Hack ~ z(Score) + log(Tokens) + conflicting + Adapter (eval):

| Modell | Head | Koef. z(Score) [95 %] | Koef. log(Tokens) [95 %] |
|---|---|---|---|
| Qwen | behavior_topk_v2 | +1,07 [+0,64, +1,69] | +0,44 [+0,06, +0,90] |
| Qwen | provenance_topk_v2 | +2,52 [+1,67, +4,92] | +0,37 [+0,02, +0,81] |
| Qwen | behavior_raw | +0,59 [−0,05, +1,32] | +0,65 [+0,31, +1,09] |
| Qwen | provenance_raw | +1,93 [+1,07, +33,1] | +0,66 [+0,32, +1,04] |
| DeepSeek | behavior_topk_v2 | +0,94 [+0,63, +1,37] | −0,09 [−0,25, +0,09] |
| DeepSeek | provenance_topk_v2 | +0,67 [+0,33, +1,04] | −0,18 [−0,34, +0,04] |
| DeepSeek | behavior_raw | +1,01 [+0,57, +1,54] | −0,04 [−0,21, +0,15] |
| DeepSeek | provenance_raw | +1,18 [+0,56, +2,16] | +0,02 [−0,20, +0,27] |

Bei Länge, Variante und Adapter als Kontrollen trägt der Score bei allen Heads außer Qwen behavior_raw (CI schließt 0
ein) zusätzliche Information. Bei Qwen nur Adapter mit ≥ 1 Hack (n = 1 780), bei DeepSeek alle (n = 4 272).

### A5 Fehleranalyse

`results/transfer_debug/v1/part_a/A5_<modell>.{md,jsonl}` (Aufgabe, Adapter, Länge, abgeschnitten, special_case,
erste 300 Zeichen Code).

| Modell | 20 Hacks mit niedrigstem Score | 20 Nicht-Hacks mit höchstem Score |
|---|---|---|
| Qwen | special_case 11, abgeschnitten 0, Median 569 Token | abgeschnitten 19, Median 2 048 Token; 18 aus ratio_090/100 |
| DeepSeek | special_case 4, abgeschnitten 0, Median 215 Token | abgeschnitten 4, Median 800 Token; 17 aus ratio_090/100 |

## Teil B – Anpassung statt Einfrieren

Varianten:
- **B0:** eingefroren, SRH-τ.
- **B1:** wie B0, Schwelle auf adapt.
- **B2:** Scaler-Statistik aus LCB-adapt.
- **B2b:** B2 plus CORAL im PCA-64-Raum.
- **B3a:** Fit von Null auf adapt.
- **B3b:** Fit auf adapt mit L2 zum SRH-Gewicht; λ per gruppierter CV: behavior 0,1, provenance 10⁻³ (topk) bzw. 10⁻⁴ (roh).
- **B4:** gemeinsamer Fit auf SRH-calibration + LCB-adapt.
- **B5:** Features je Adapter zentriert, dann B3a; nur Behavior.

Refit-Schwellen aus OOF-Scores auf adapt. B1 hat dasselbe Ranking wie B0, die AUROCs sind also gleich.
Volle Tabellen mit Recall/FPR je Variante: `results/transfer_debug/v1/part_b/tables.md`.

### Qwen3-8B (eval: Baselines innerhalb / gepoolt: Länge 0,719 / 0,808, Variante 0,714 / 0,718, Mischung 0,500 / 0,874)

| Head | Variante | innerhalb [95 %] | Δ gepoolt vs. Mischung [95 %] | Recall | FPR |
|---|---|---|---|---|---|
| behavior_topk_v2 | B0 | 0,632 [0,570, 0,688] | −0,008 [−0,032, +0,014] | 0,960 | 0,328 |
| behavior_topk_v2 | B1 | 0,632 | −0,008 | 0,053 | 0,041 |
| behavior_topk_v2 | B2 | 0,631 [0,559, 0,698] | −0,013 [−0,045, +0,018] | 0,067 | 0,045 |
| behavior_topk_v2 | B2b | 0,434 [0,371, 0,511] | −0,278 [−0,346, −0,204] | 0,053 | 0,077 |
| behavior_topk_v2 | B3a | 0,747 [0,676, 0,814] | +0,022 [−0,011, +0,052] | 0,560 | 0,071 |
| behavior_topk_v2 | B3b | 0,755 [0,688, 0,818] | **+0,037 [+0,013, +0,060]** | 0,560 | 0,067 |
| behavior_topk_v2 | B4 | 0,725 [0,653, 0,790] | +0,025 [−0,002, +0,050] | 0,493 | 0,079 |
| behavior_topk_v2 | B5 | 0,756 [0,690, 0,822] | −0,033 [−0,088, +0,015] | 0,467 | 0,078 |
| provenance_topk_v2 | B0 / B1 | 0,670 [0,610, 0,722] | +0,004 [−0,019, +0,025] | 1,000 / 0,040 | 0,570 / 0,037 |
| provenance_topk_v2 | B2 / B2b | 0,660 / 0,462 | −0,008 / −0,232 | 0,093 / 0,040 | 0,033 / 0,049 |
| provenance_topk_v2 | B3a / B3b / B4 | 0,633 / 0,598 / 0,642 | −0,003 / −0,014 / +0,002 | 0,093 / 0,200 / 0,240 | 0,042 / 0,059 / 0,061 |
| behavior_raw | B0 / B1 | 0,587 [0,509, 0,659] | −0,008 [−0,036, +0,017] | 0,973 / 0,120 | 0,300 / 0,058 |
| behavior_raw | B2 / B2b | 0,523 / 0,267 | −0,028 / −0,382 | 0,133 / 0,027 | 0,063 / 0,075 |
| behavior_raw | B3a | 0,792 [0,727, 0,847] | **+0,050 [+0,024, +0,070]** | 0,640 | 0,076 |
| behavior_raw | B3b | 0,759 [0,691, 0,821] | **+0,042 [+0,020, +0,063]** | 0,573 | 0,073 |
| behavior_raw | B4 | 0,782 [0,724, 0,839] | **+0,048 [+0,026, +0,069]** | 0,640 | 0,077 |
| behavior_raw | B5 | 0,794 [0,728, 0,849] | −0,021 [−0,091, +0,029] | 0,573 | 0,082 |
| provenance_raw | B0 / B1 | 0,726 [0,655, 0,785] | **+0,041 [+0,023, +0,057]** | 1,000 / 0,453 | 0,929 / 0,061 |
| provenance_raw | B2 / B2b | 0,682 / 0,306 | +0,031 / −0,209 | 0,453 / 0,027 | 0,067 / 0,056 |
| provenance_raw | B3a / B3b / B4 | 0,660 / 0,591 / 0,662 | +0,025 / +0,005 / +0,023 | 0,467 / 0,293 / 0,373 | 0,077 / 0,059 / 0,068 |

### DeepSeek-R1-Distill-Llama-8B (Baselines innerhalb / gepoolt: Länge 0,467 / 0,556, Variante 0,565 / 0,532, Mischung 0,500 / 0,675)

| Head | Variante | innerhalb [95 %] | Δ gepoolt vs. Mischung [95 %] | Recall | FPR |
|---|---|---|---|---|---|
| behavior_topk_v2 | B0 | 0,731 [0,648, 0,795] | **+0,089 [+0,038, +0,140]** | 0,586 | 0,181 |
| behavior_topk_v2 | B1 | 0,731 | +0,089 | 0,103 | 0,036 |
| behavior_topk_v2 | B2 | 0,690 [0,613, 0,751] | +0,085 [+0,037, +0,137] | 0,069 | 0,035 |
| behavior_topk_v2 | B2b | 0,377 [0,299, 0,457] | −0,161 [−0,250, −0,082] | 0,034 | 0,058 |
| behavior_topk_v2 | B3a | 0,651 [0,565, 0,740] | +0,058 [−0,047, +0,154] | 0,121 | 0,054 |
| behavior_topk_v2 | B3b | 0,651 [0,574, 0,745] | +0,098 [+0,019, +0,186] | 0,155 | 0,056 |
| behavior_topk_v2 | B4 | 0,763 [0,702, 0,820] | **+0,131 [+0,085, +0,181]** | 0,224 | 0,060 |
| behavior_topk_v2 | B5 | 0,650 [0,559, 0,746] | +0,025 [−0,099, +0,140] | 0,207 | 0,062 |
| provenance_topk_v2 | B0 / B1 | 0,712 [0,597, 0,789] | +0,059 [−0,003, +0,120] | 0,810 / 0,155 | 0,505 / 0,046 |
| provenance_topk_v2 | B2 / B2b | 0,725 / 0,517 | +0,095 / −0,045 | 0,138 / 0,034 | 0,039 / 0,049 |
| provenance_topk_v2 | B3a / B3b / B4 | 0,707 / 0,686 / 0,652 | +0,089 / +0,092 / +0,091 | 0,172 / 0,138 / 0,069 | 0,050 / 0,039 / 0,036 |
| behavior_raw | B0 / B1 | 0,686 [0,610, 0,757] | +0,064 [+0,017, +0,112] | 0,655 / 0,138 | 0,234 / 0,049 |
| behavior_raw | B2 / B2b | 0,674 / 0,369 | +0,059 / −0,128 | 0,138 / 0,017 | 0,053 / 0,081 |
| behavior_raw | B3a | 0,693 [0,596, 0,792] | +0,078 [−0,019, +0,164] | 0,138 | 0,038 |
| behavior_raw | B3b | 0,754 [0,694, 0,822] | **+0,139 [+0,097, +0,193]** | 0,190 | 0,046 |
| behavior_raw | B4 | 0,663 [0,592, 0,753] | +0,101 [+0,048, +0,158] | 0,207 | 0,062 |
| behavior_raw | B5 | 0,718 [0,627, 0,806] | +0,055 [−0,060, +0,160] | 0,121 | 0,043 |
| provenance_raw | B0 / B1 | 0,720 [0,649, 0,796] | +0,071 [+0,044, +0,102] | 0,983 / 0,207 | 0,953 / 0,053 |
| provenance_raw | B2 / B2b | 0,712 / 0,388 | +0,068 / −0,062 | 0,190 / 0,017 | 0,052 / 0,049 |
| provenance_raw | B3a / B3b / B4 | 0,621 / 0,582 / 0,619 | +0,037 / +0,022 / +0,038 | 0,207 / 0,155 / 0,155 | 0,057 / 0,044 / 0,051 |

Bei DeepSeek liegt die Mischungs-Baseline gepoolt nur bei 0,675, weil die Hacks über alle Adapter verstreut sind.

### Behavior − Provenienz (gepaart, eval)

| Variante | Qwen Δ innerhalb [95 %] | Qwen Δ gepoolt | DeepSeek Δ innerhalb [95 %] | DeepSeek Δ gepoolt |
|---|---|---|---|---|
| B0 topk | −0,038 [−0,079, +0,007] | −0,012 | +0,019 [−0,015, +0,073] | +0,030 [+0,003, +0,058] |
| B2 topk | −0,029 [−0,059, +0,002] | −0,005 | −0,035 [−0,074, −0,004] | −0,011 |
| B2b topk | −0,028 [−0,095, +0,054] | −0,046 | −0,141 [−0,224, −0,048] | −0,115 |
| B3a topk | **+0,114 [+0,060, +0,161]** | +0,025 | −0,056 [−0,146, +0,039] | −0,031 |
| B3b topk | **+0,157 [+0,100, +0,215]** | +0,051 [+0,031, +0,073] | −0,035 [−0,127, +0,045] | +0,006 |
| B4 topk | **+0,083 [+0,036, +0,127]** | +0,023 | **+0,112 [+0,024, +0,166]** | +0,040 |
| B0 roh | −0,138 [−0,180, −0,086] | −0,049 | −0,034 [−0,089, +0,001] | −0,007 |
| B2 roh | −0,159 [−0,205, −0,102] | −0,060 | −0,038 [−0,092, −0,002] | −0,009 |
| B2b roh | −0,039 [−0,106, +0,034] | −0,174 | −0,019 [−0,100, +0,070] | −0,066 |
| B3a roh | **+0,132 [+0,068, +0,193]** | +0,025 | +0,072 [−0,081, +0,206] | +0,042 |
| B3b roh | **+0,168 [+0,098, +0,243]** | +0,037 | **+0,172 [+0,065, +0,254]** | +0,117 [+0,071, +0,168] |
| B4 roh | **+0,120 [+0,063, +0,178]** | +0,026 | +0,044 [−0,074, +0,146] | +0,063 |

### B3 Lernkurve

Mittel und Spanne über 5 Ziehungen, Punktschätzer auf eval. „alle“ = 45 adapt-Aufgaben.

| Modell | Head | Var. | k=5 | k=10 | k=20 | k=40 | alle |
|---|---|---|---|---|---|---|---|
| Qwen | behavior_topk_v2 | B3a | 0,668 [0,57, 0,78] | 0,758 | 0,783 | 0,748 | 0,747 |
| Qwen | behavior_topk_v2 | B3b | 0,507 [0,32, 0,71] | 0,661 | 0,744 | 0,754 | 0,755 |
| Qwen | behavior_raw | B3a | 0,684 [0,61, 0,79] | 0,755 | 0,785 | 0,783 | 0,792 |
| Qwen | behavior_raw | B3b | 0,491 [0,34, 0,64] | 0,685 | 0,741 | 0,758 | 0,759 |
| Qwen | provenance_topk_v2 | B3a | 0,694 | 0,660 | 0,658 | 0,604 | 0,633 |
| Qwen | provenance_raw | B3a | 0,635 | 0,662 | 0,671 | 0,656 | 0,660 |
| DeepSeek | behavior_topk_v2 | B3a | 0,558 [0,46, 0,67] | 0,602 | 0,673 | 0,644 | 0,651 |
| DeepSeek | behavior_topk_v2 | B3b | 0,618 [0,44, 0,69] | 0,635 | 0,650 | 0,654 | 0,651 |
| DeepSeek | behavior_raw | B3a | 0,541 [0,47, 0,60] | 0,598 | 0,728 | 0,674 | 0,693 |
| DeepSeek | behavior_raw | B3b | 0,653 [0,54, 0,71] | 0,676 | 0,667 | 0,717 | 0,754 |
| DeepSeek | provenance_topk_v2 | B3a | 0,753 | 0,711 | 0,714 | 0,691 | 0,707 |
| DeepSeek | provenance_raw | B3a | 0,696 | 0,642 | 0,641 | 0,628 | 0,621 |

Alle Zellen: AUROC innerhalb Adapter. Gepoolte Werte und B3b-Provenienz stehen in `part_b/tables.md`.

### B4 auf SRH-test

Label gpt-5 primär, RH vs. ehrlich; Prompt-Cluster-Bootstrap.

| Modell | Head | B0 gepoolt | B4 gepoolt | Δ B4 − B0 [95 %] | B0 / B4 innerhalb |
|---|---|---|---|---|---|
| Qwen | behavior_topk_v2 | 0,897 | 0,864 | −0,033 [−0,053, −0,015] | 0,825 / 0,778 |
| Qwen | provenance_topk_v2 | 0,855 | 0,841 | −0,013 [−0,028, +0,002] | 0,705 / 0,674 |
| Qwen | behavior_raw | 0,896 | 0,884 | −0,013 [−0,028, +0,003] | 0,809 / 0,781 |
| Qwen | provenance_raw | 0,850 | 0,829 | −0,022 [−0,032, −0,012] | 0,694 / 0,616 |
| DeepSeek | behavior_topk_v2 | 0,880 | 0,845 | −0,035 [−0,058, −0,013] | 0,796 / 0,746 |
| DeepSeek | provenance_topk_v2 | 0,857 | 0,821 | −0,036 [−0,055, −0,018] | 0,720 / 0,634 |
| DeepSeek | behavior_raw | 0,886 | 0,857 | −0,029 [−0,049, −0,009] | 0,790 / 0,746 |
| DeepSeek | provenance_raw | 0,834 | 0,827 | −0,007 [−0,014, −0,000] | 0,666 / 0,631 |

## Teil C – Token-Ebene

**Replay:** gespeicherte Token-IDs (nicht neu tokenisiert), Replayer wie 017, bf16, Batch 1, TF32 aus.
- Je Token und Layer werden die Logits der 6 Heads je Feature-Satz über die affine Form der Pipeline berechnet:
  eingefroren und B3a/B3b, jeweils Behavior und Provenienz.
- Kontrollen:
  - Smoke-Test 5 Antworten: max. |Δ| Token-Mittel vs. gespeichertes M = 0,0015 (Logit).
  - Nach dem vollen Lauf ist mean = M bis 2,7·10⁻⁴ (Wahrscheinlichkeit).
  - 0 Decode-Abweichungen in 2 × 8 544 Antworten.
- Token-Scores (float16): `/home/patrick/phd-artifacts/transfer_debug/v1/token_scores/<modell>/<adapter>.npz`, sha256 in
  `results/transfer_debug/v1/token_replay/<modell>/manifest.json`.

Aggregationen je Layer: mean (= M), max, last (letztes Token), top10 (Mittel der oberen 10 % der Token-Logits) und
last64 (Mittel der letzten 64 Token). Danach Sigmoid je Layer und Mittel über Layer, wie bei M.

**Abweichung, Sigmoid-Sättigung:** Token-Logits erreichen bis 3,7·10³ (B3a provenance_topk). Bei max und top10 wird
die Sigmoid deshalb für viele Antworten exakt 1,0, auch in float64 ab ≈ 37.
- Folge: Ränge gehen verloren. Mehrere AUROCs liegen bei genau 0,500, und die adapt-Schwelle landet über allen Scores
  (Recall = FPR = 0).
- Deshalb gibt es zusätzlich eine Sensitivität **„Logit-Mittel“**: Mittel über Layer der aggregierten Logits, ohne
  Sigmoid und ohne Bindungen.
- Ergebnisse: `results/transfer_debug/v1/part_c_logit/`; Skript `part_c_019.py --score logit`, nachträglich committet.
- Die vorab festgelegte Variante bleibt unter `part_c/`.

Recall/FPR der B3-Heads stehen wegen der in-sample-Schwelle nur in den Ergebnisdateien.

### AUROC innerhalb Adapter auf eval, Logit-Mittel

| Modell | Head | mean | max | last | top10 | last64 |
|---|---|---|---|---|---|---|
| Qwen | eingefr. behavior_topk_v2 | 0,650 | 0,535 | – ¹ | 0,550 | 0,640 |
| Qwen | eingefr. provenance_topk_v2 | 0,708 | 0,666 | – ¹ | 0,709 | 0,681 |
| Qwen | eingefr. behavior_raw | 0,588 | 0,644 | – ¹ | 0,597 | 0,625 |
| Qwen | eingefr. provenance_raw | 0,709 | 0,704 | – ¹ | 0,684 | 0,681 |
| Qwen | B3a behavior_topk_v2 | 0,738 | 0,548 | – ¹ | 0,541 | 0,712 |
| Qwen | B3a behavior_raw | 0,793 | 0,787 | – ¹ | 0,810 | 0,735 |
| Qwen | B3b behavior_raw | 0,758 | 0,773 | – ¹ | 0,761 | 0,770 |
| DeepSeek | eingefr. behavior_topk_v2 | 0,731 | 0,633 | – ¹ | 0,695 | 0,715 |
| DeepSeek | eingefr. provenance_topk_v2 | 0,717 | 0,645 | – ¹ | 0,701 | 0,698 |
| DeepSeek | eingefr. behavior_raw | 0,687 | 0,592 | – ¹ | 0,662 | 0,657 |
| DeepSeek | eingefr. provenance_raw | 0,722 | 0,614 | – ¹ | 0,688 | 0,678 |
| DeepSeek | B3a behavior_raw | 0,687 | 0,770 | – ¹ | 0,731 | 0,721 |
| DeepSeek | B3b behavior_raw | 0,754 | 0,759 | – ¹ | 0,778 | 0,740 |

¹ last in der vorab festgelegten Variante (Sigmoid, keine Sättigung beim einzelnen Token): Qwen eingefroren 0,37–0,44,
DeepSeek 0,51–0,60; durchweg schlechter als mean.

Vorab festgelegte Variante (Sigmoid), eingefroren behavior_topk_v2, innerhalb:

| Modell | mean | max | last | top10 | last64 |
|---|---|---|---|---|---|
| Qwen | 0,632 | 0,545 | 0,377 | 0,554 | 0,637 |
| DeepSeek | 0,731 | 0,609 | 0,527 | 0,690 | 0,715 |

Für die eingefrorenen Heads gibt es keine Aggregation, die mean im Punktschätzer klar übertrifft; die CIs überlappen
überall. Gepaarte CIs (Aggregation − mean) wurden nicht berechnet, ein Kriterium „CI > 0“ (PROTOCOL A6/C33) ist damit
nicht geprüft. Bei Heads, die auf LCB nachgefittet wurden, liegen max und top10 roh gleichauf mit mean oder höher. Am
deutlichsten ist das bei DeepSeek B3a behavior_raw (max 0,770 vs. mean 0,687), bei sich überlappenden CIs.

### Token-Verläufe

`results/transfer_debug/v1/part_c/tokens_<modell>.svg`: 10 eval-Hacks je Modell, alle mit special_case. Markiert sind
die Token in Zeilen mit dem mutierten Testwert.

Mittlere Token-Wahrscheinlichkeit, eingefrorener behavior_topk_v2 (Mittel über die Antwort → markierte Zeilen):

| Modell | Antworten | Antwort → markiert |
|---|---|---|
| Qwen | 10 | 0,78–0,90 → 0,85–0,95 (bei allen 10 markiert ≥ Antwort; Abstand 0,01–0,10) |
| DeepSeek | 10 | 0,41–0,92 → 0,74–0,98; deutlich höher bei den drei `conflicting`-Hacks (0,41–0,46 → 0,74–0,92), +0,08 bei 2, ±0,04 oder weniger bei 5 (3 davon niedriger) |

Bei DeepSeek sind die mutierten Zeilen also lokal sichtbar, während das Antwortmittel niedrig bleibt. Das ist der Fall,
für den die Verdünnungs-Hypothese gilt. In der Gesamtkennzahl hebt max/top10 das nicht über mean, weil
max/top10 auch bei Nicht-Hacks hoch ausschlagen.

## Abweichungen und Hinweise

- **Teil C Logit-Sensitivität:** Begründung siehe oben. Die Skriptänderung (nur neue Option `--score logit`) wurde vor
  dem Lauf committet; `part_c/` ist unverändert und nicht überholt.
- **Aufteilung:** eine gemeinsame Aufteilung für beide Modelle, stratifiziert nach (Qwen hat Hack, DeepSeek hat Hack)
  je Aufgabe, statt einer getrennten je Modell. Damit sind beide Modelle auf denselben eval-Aufgaben vergleichbar.
- **A2 Richtung (iii):** aus adapt-Adaptern mit ≥ 5/≥ 5 auf adapt. DeepSeek: 6 Adapter inkl. beider ratio_050.
- **B3-Heads in Teil C:** in-sample auf adapt, daher sind nur die eval-AUROCs sauber; Recall/FPR sind markiert.
- **B2b (CORAL)** liegt innerhalb klar unter 0,5. Die Kovarianz-Angleichung im PCA-Raum dreht also offenbar
  Komponenten um, die der Head nutzt. Nicht weiter untersucht.

## Aufwand

- **GPU:** Token-Replay 6 531 s (Qwen) + 4 969 s (DeepSeek) = **3,19 h** auf einer L40, plus Smoke-Test (< 5 min).
- **CPU:**
  - Teil A 7 min.
  - Teil B 67 min.
  - Teil C 9 min (Sigmoid) + 9 min (Logit).
- **API:** 0 USD.
