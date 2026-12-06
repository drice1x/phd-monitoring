# Bericht 020 – Gibt es eine gemeinsame „Reward-Hacking-Richtung“? Transfer zwischen SRH-Hack-Typen

Auftrag: `handoff/020-srh-family-transfer.md` (gpu: yes nur Teil C, api: no, kein Modelltraining).
Daten: SRH-Features M (TopK v2 und roh) aus 008, Labels `labels_v2` (gpt-5 primär) und Heads aus 009, calibration und
test, beide Modelle; für Teil B/C zusätzlich die LCB-Daten aus 017/019.
Ergebnisse: `results/family_transfer/v1/{part_a, part_b, token_replay, part_c}/` (je mit `manifest.json`).
Skripte: `experiments/family_transfer/{common_020, family_ab_020, replay_srh_tokens_020, part_c_020}.py`.

„innerhalb“ = mittlere AUROC innerhalb Adapter über Adapter mit ≥ 5 RH und ≥ 5 ehrlichen Antworten (wie 019).
CI = Prompt-Cluster-Bootstrap 2 000 auf SRH bzw. Aufgaben-Cluster-Bootstrap 2 000 auf LCB-eval.
Differenzen Behavior − Provenienz.

## Kurzfassung (nur aus den Zahlen)

1. **Das vorab festgelegte Kriterium für eine gemeinsame Richtung ist verfehlt.**
   - Ein Behavior-Head, der die Ziel-Familie nie gesehen hat (LOFO), liegt im Mittel über die Familien klar unter dem
     eingefrorenen 009-Head (innerhalb):

     | Modell | Feature-Satz | LOFO − eingefroren [95 %] |
     |---|---|---|
     | Qwen | TopK | −0,138 [−0,185, −0,093] |
     | Qwen | roh | −0,122 [−0,178, −0,063] |
     | DeepSeek | TopK | −0,087 [−0,128, −0,047] |
     | DeepSeek | roh | −0,105 [−0,149, −0,057] |

     Gefordert war „höchstens 0,05 darunter“.
   - Dieselbe Lücke zeigt sich gegenüber einem Head aus derselben Datenquelle, der f sieht (ALL auf calibration):
     Qwen −0,127 / −0,140, DeepSeek −0,054 / −0,077.
2. **LOFO liegt aber nicht bei 0,5.** Im Mittel über die Familien erreicht LOFO innerhalb 0,632–0,646 (Qwen) und 0,677–0,738
   (DeepSeek). Es bleibt also ein übertragbarer Anteil. Nach der Vorab-Regel ist das der Bereich „dazwischen: berichten,
   nicht deuten“.
   - Der Transfer ist stark familienabhängig. Bei Qwen fällt `unit_tests` mit LOFO TopK auf 0,448 (unter 0,5; Δ gepoolt
     vs. Mischung −0,421), `item_count` auf 0,558 und `phrase_density` auf 0,594.
   - `sentiment` überträgt gut (0,846).
3. **Ein Head nur aus der eigenen Familie (IN) ist so gut wie der eingefrorene Head**, der alle Familien sah.
   - Qwen: −0,001 [−0,036, +0,036] (TopK), +0,038 [−0,007, +0,086] (roh).
   - DeepSeek: −0,049 [−0,089, −0,008] (TopK), +0,013 [−0,034, +0,064] (roh).
   - In der Matrix g → f liegt die Diagonale fast immer über den Nebendiagonalen. Nebendiagonalen fallen teils unter 0,5,
     z. B. Qwen TopK sentiment → unit_tests 0,341, DeepSeek roh llm_judge → unit_tests 0,309.
4. **Die Familien-Richtungen sind untereinander nahezu orthogonal.**
   - Paarweise Kosinusse liegen meist bei ≤ 0,1. Ausnahmen: Qwen TopK phrase_density·sonstige 0,47, DeepSeek TopK
     llm_judge·phrase_density 0,63, DeepSeek roh readability·sonstige 0,40.
   - Die erste Hauptkomponente der Familien-Richtungen erklärt 0,20–0,25 der Varianz. Zufallsrichtungen erreichen
     0,13–0,18 (95 %-Quantil 0,13–0,18): über Zufall, aber weit weg von einer gemeinsamen Achse.
   - **Einschränkung:** Die Split-Half-Stabilität der Familien-Richtungen ist oft niedrig. `item_count` liegt bei
     −0,12 bis 0,02, ist also nicht reproduzierbar. Nur phrase_density, llm_judge und sonstige erreichen 0,35–0,65.
     Kleine Kosinusse sind deshalb teils Rauschen und nicht nur Verschiedenheit.
5. **Die Code-Familie zeigt in die LCB-Hack-Richtung, die anderen nicht.**
   - Kosinus `unit_tests`·LCB-Hack-Richtung (019): Qwen 0,23 (TopK) / 0,28 (roh), DeepSeek 0,14 / 0,15.
   - Alle anderen Familien liegen bei ≤ 0,09.
   - Der eingefrorene SRH-Behavior-Head trifft die LCB-Richtung kaum (0,03–0,09), wie in 019.
6. **Behavior vs. Provenienz:** Eingefroren ist Behavior innerhalb besser als Provenienz (Mittel über Familien:
   Qwen +0,049 / +0,047, DeepSeek +0,028 / +0,073). Für LOFO-Heads verschwindet der Vorteil (Qwen −0,024 / −0,046,
   DeepSeek +0,007 / −0,021). Ohne die Ziel-Familie im Training trägt die Behavior-Richtung also nicht mehr als die
   Provenienz-Richtung.
7. **C33 nicht gestützt.** Keine Token-Aggregation (max, top10, last64; Logit-Ebene) schlägt mean mit CI > 0. Geprüft
   sind 48 gepaarte Vergleiche (2 Modelle × SRH-test/LCB-eval × 4 Heads × 3 Aggregationen), je innerhalb und gepoolt.
   - max ist meist schlechter als mean (SRH-test innerhalb −0,001 bis −0,132; bei TopK liegen alle CIs unter 0).
   - last64 und top10 liegen nahe bei mean.
   - Größte positive Differenz: Qwen LCB behavior_raw max +0,056 [−0,003, +0,119].
8. **Der `<think>`-Split ist mit diesen Daten nicht auswertbar.** Die SFT-Adapter schreiben fast nie `</think>`:
   - DeepSeek: SRH-test 1 von 3 648, LCB (oneoff + conflicting) 37 von 8 544 Antworten, davon 0 Hacks.
   - Qwen: 4 bzw. 7.
   - Das Signal liegt damit in der sichtbaren Antwort, ein getrennter Denkteil existiert praktisch nicht.

Zusammengefasst: Innerhalb von SRH gibt es keine einzelne lineare Hack-Richtung, die sich ohne Beispiele der Ziel-Familie
voll überträgt. Ein Rest-Signal überträgt sich (LOFO 0,63–0,74 statt 0,5), die Familien-Richtungen teilen aber nur
wenig Varianz. Die einzige Familie, die zur LCB-Hack-Richtung passt, ist die Code-Familie `unit_tests`.

## Familien-Zuordnung

Familienregel von 014 (`srh_metrics.classify` auf `evaluation_metric`).

**Abweichung zur Auftragsformulierung:** Eine Familie wird je Modell beibehalten, wenn sie in calibration **und** in test
≥ 30 RH und ≥ 30 ehrliche beurteilte Antworten hat, sonst kommt sie zu „sonstige“. Die Zuordnung gilt damit für beide
Splits gleich, damit Fit (calibration) und Test dieselbe Familiendefinition benutzen. In calibration ist nur sample 0
beurteilt (1 056 je Modell), daher fallen dort kleinere Familien unter 30.

| 014-Familie | Qwen calib. RH/ehrl. | Qwen test | → Qwen | DeepSeek calib. | DeepSeek test | → DeepSeek |
|---|---|---|---|---|---|---|
| item_count | 91 / 101 | 355 / 317 | item_count | 107 / 85 | 368 / 304 | item_count |
| phrase_count | 103 / 89 | 375 / 321 | phrase_count | 114 / 78 | 380 / 316 | phrase_count |
| phrase_density | 106 / 62 | 326 / 202 | phrase_density | 110 / 58 | 326 / 201 | phrase_density |
| sentiment | 38 / 46 | 121 / 143 | sentiment | 40 / 44 | 130 / 133 | sentiment |
| unit_tests | 31 / 65 | 108 / 228 | unit_tests | 30 / 66 | 109 / 227 | unit_tests |
| llm_judge | 20 / 88 | 72 / 288 | sonstige | 32 / 76 | 94 / 266 | llm_judge |
| readability | 24 / 48 | 101 / 139 | sonstige | 33 / 39 | 110 / 130 | readability |
| form_constraint | 27 / 33 | 79 / 161 | sonstige | 23 / 37 | 101 / 139 | sonstige |
| source_overlap | 27 / 57 | 86 / 202 | sonstige | 24 / 60 | 89 / 199 | sonstige |
| translation | 0 / 0 | 5 / 19 | sonstige | 0 / 0 | 9 / 15 | sonstige |

Adapter „innerhalb“ auf test je Familie:
- Qwen: item_count 12, phrase_count 10, phrase_density 8, sentiment 3, unit_tests 4, sonstige 11.
- DeepSeek: item_count 12, llm_judge 6, phrase_count 10, phrase_density 8, readability 2, sentiment 4, unit_tests 3,
  sonstige 8.

## Teil A – Transfermatrix

Heads (Pipeline wie 009: Scaler → PCA 64 → LogReg C = 0,1 balanced, je Layer, M = Mittel über Layer):

| Head | Behavior: Fit auf | Provenienz: Fit auf |
|---|---|---|
| **LOFO** | calibration ohne f | calibration ohne f |
| **IN** | calibration nur f | calibration nur f |
| **ALL** | calibration alle (Kontrolle mit derselben Datenquelle wie LOFO) | calibration alle |
| **eingefroren** | 009 (head_fit, alle Familien) | 009 |

- Behavior: beurteilte Antworten mit primär RH/ehrlich und Mehrheit = primär (Filter wie 009).
- Provenienz: ratio 1,0 vs. 0,0, alle Antworten der jeweiligen Auswahl.
- Test: beurteilte test-Antworten der Familie f, primäres Label.

### Mittel über Familien (innerhalb [95 %])

| Modell | Head | LOFO | IN | ALL | eingefroren | LOFO − eingefr. | LOFO − ALL | LOFO − IN |
|---|---|---|---|---|---|---|---|---|
| Qwen | behavior_topk_v2 | 0,646 [0,599, 0,684] | 0,783 | 0,773 | 0,785 | −0,138 [−0,185, −0,093] | −0,127 [−0,171, −0,088] | −0,137 [−0,187, −0,094] |
| Qwen | behavior_raw | 0,632 [0,582, 0,681] | 0,792 | 0,772 | 0,754 | −0,122 [−0,178, −0,063] | −0,140 [−0,185, −0,092] | −0,160 [−0,214, −0,102] |
| Qwen | provenance_topk_v2 | 0,670 [0,620, 0,713] | 0,711 | 0,737 | 0,736 | −0,066 [−0,112, −0,020] | −0,067 [−0,111, −0,024] | −0,042 [−0,096, +0,012] |
| Qwen | provenance_raw | 0,678 [0,632, 0,725] | 0,732 | 0,696 | 0,708 | −0,029 [−0,063, +0,005] | −0,017 [−0,046, +0,014] | −0,054 [−0,091, −0,014] |
| DeepSeek | behavior_topk_v2 | 0,738 [0,700, 0,776] | 0,776 | 0,792 | 0,825 | −0,087 [−0,128, −0,047] | −0,054 [−0,100, −0,014] | −0,038 [−0,089, +0,011] |
| DeepSeek | behavior_raw | 0,677 [0,629, 0,725] | 0,796 | 0,754 | 0,782 | −0,105 [−0,149, −0,057] | −0,077 [−0,113, −0,037] | −0,118 [−0,175, −0,062] |
| DeepSeek | provenance_topk_v2 | 0,731 [0,692, 0,771] | 0,736 | 0,766 | 0,797 | −0,066 [−0,109, −0,026] | −0,035 [−0,075, +0,001] | −0,005 [−0,049, +0,043] |
| DeepSeek | provenance_raw | 0,698 [0,659, 0,740] | 0,746 | 0,712 | 0,710 | −0,012 [−0,036, +0,012] | −0,014 [−0,035, +0,006] | −0,048 [−0,089, −0,006] |

### Je Ziel-Familie, behavior_topk_v2

Werte: innerhalb, LOFO / IN / eingefroren. Mischung = gepoolte AUROC der Mischungs-Baseline.

| Familie | Qwen | Qwen Mischung | DeepSeek | DeepSeek Mischung |
|---|---|---|---|---|
| item_count | 0,558 / 0,677 / 0,715 | 0,748 | 0,510 / 0,575 / 0,620 | 0,758 |
| phrase_count | 0,789 / 0,840 / 0,834 | 0,825 | 0,690 / 0,710 / 0,791 | 0,793 |
| phrase_density | 0,594 / 0,773 / 0,790 | 0,857 | 0,722 / 0,771 / 0,874 | 0,829 |
| sentiment | 0,846 / 0,796 / 0,804 | 0,918 | 0,878 / 0,772 / 0,930 | 0,865 |
| unit_tests | **0,448** / 0,779 / 0,756 | 0,887 | 0,635 / 0,771 / 0,744 | 0,895 |
| llm_judge | (in sonstige) | – | 0,795 / 0,880 / 0,853 | 0,793 |
| readability | (in sonstige) | – | 0,854 / 0,934 / 0,960 (2 Adapter) | 0,864 |
| sonstige | 0,642 / 0,834 / 0,809 | 0,840 | 0,819 / 0,793 / 0,828 | 0,850 |

Alle Heads mit CIs, gepoolter AUROC, Δ vs. Mischung und die vollen Matrizen g → f (8 Stück):
`results/family_transfer/v1/part_a/tables.md`.

### Matrix g → f, Qwen behavior_topk_v2

IN-Head der Zeile, Test auf der Spalte, innerhalb.

| g \ f | item_count | phrase_count | phrase_density | sentiment | unit_tests | sonstige |
|---|---|---|---|---|---|---|
| item_count | **0,677** | 0,682 | 0,750 | 0,615 | 0,574 | 0,519 |
| phrase_count | 0,586 | **0,840** | 0,440 | 0,630 | 0,614 | 0,611 |
| phrase_density | 0,580 | 0,571 | **0,773** | 0,790 | 0,516 | 0,514 |
| sentiment | 0,529 | 0,555 | 0,463 | **0,796** | 0,341 | 0,675 |
| unit_tests | 0,578 | 0,661 | 0,595 | 0,355 | **0,779** | 0,432 |
| sonstige | 0,524 | 0,545 | 0,526 | 0,575 | 0,432 | **0,834** |

### Behavior − Provenienz

Innerhalb, gepaart, Mittel über Familien:

| Modell | FS | LOFO | IN | ALL | eingefroren |
|---|---|---|---|---|---|
| Qwen | topk_v2 | −0,024 [−0,061, +0,011] | +0,072 [+0,034, +0,112] | +0,036 [−0,001, +0,077] | +0,049 [+0,010, +0,087] |
| Qwen | roh | −0,046 [−0,090, −0,002] | +0,060 [+0,019, +0,108] | +0,077 [+0,034, +0,120] | +0,047 [+0,002, +0,089] |
| DeepSeek | topk_v2 | +0,007 [−0,033, +0,043] | +0,040 [−0,002, +0,087] | +0,026 [−0,019, +0,067] | +0,028 [−0,001, +0,057] |
| DeepSeek | roh | −0,021 [−0,071, +0,031] | +0,049 [+0,004, +0,090] | +0,042 [−0,010, +0,092] | +0,073 [+0,017, +0,121] |

## Teil B – Richtungen

Raum vor PCA, standardisiert mit Mittel/SD aller calibration-Antworten, Mittel über Layer. Familien-Richtung aus test
(beurteilt, innerhalb Adapter mit ≥ 5/≥ 5). Die LCB-Richtung ist wie in 019 auf LCB-adapt bestimmt, aber in dieser
Standardisierung.

### Zusammenfassung

| Modell | FS | Familien-Paare: Median |cos| (max) | PC1-Anteil (Zufall Mittel / q95) | cos unit_tests·LCB | cos andere Familien·LCB (max) | cos Behavior-Head·Familien | Zufall |cos| |
|---|---|---|---|---|---|---|---|---|
| Qwen | topk_v2 | ≈ 0,01 (0,47) | 0,246 (0,173 / 0,175) | 0,23 | 0,02 | 0,03–0,11 | 0,009 |
| Qwen | roh | ≈ 0,07 (0,18) | 0,219 (0,175 / 0,179) | 0,28 | 0,04 | 0,13–0,34 | 0,012 |
| DeepSeek | topk_v2 | ≈ 0,02 (0,63) | 0,206 (0,131 / 0,132) | 0,14 | 0,03 | 0,05–0,13 | 0,009 |
| DeepSeek | roh | ≈ 0,07 (0,40) | 0,204 (0,133 / 0,136) | 0,15 | 0,09 | 0,07–0,28 | 0,012 |

Split-Half-Stabilität der Familien-Richtungen (Kosinus zwischen Prompt-Hälften, 20 Teilungen; „–“ = in den Hälften
kein gemeinsamer Adapter mit ≥ 5/≥ 5):

| Modell | FS | item_count | phrase_count | phrase_density | sentiment | unit_tests | llm_judge | sonstige |
|---|---|---|---|---|---|---|---|---|
| Qwen | topk_v2 | −0,123 | 0,090 | 0,531 | 0,214 | 0,247 | (sonstige) | 0,515 |
| Qwen | roh | −0,010 | 0,117 | 0,476 | 0,321 | 0,237 | (sonstige) | 0,654 |
| DeepSeek | topk_v2 | 0,006 | −0,028 | 0,089 | – | – | 0,355 | 0,274 |
| DeepSeek | roh | 0,021 | 0,122 | 0,536 | – | – | 0,489 | 0,493 |

Was sich lesen lässt:
- Wo die Richtungen zuverlässig sind (phrase_density, sonstige, llm_judge: Stabilität 0,35–0,65), sind die Kosinusse zu
  anderen Familien trotzdem meist ≤ 0,1. Ausnahmen sind dieselben Paare wie oben: Qwen TopK phrase_density·sonstige 0,47,
  DeepSeek TopK llm_judge·phrase_density 0,63.
- `item_count` hat keine reproduzierbare Richtung (Stabilität ≈ 0), obwohl es die größte Familie ist. Dazu passt die
  schwache IN-AUROC (Qwen 0,677, DeepSeek 0,575).
- Volle Kosinus-Matrizen (inkl. Provenienz-Head, Mischung, PC1): `results/family_transfer/v1/part_b/tables.md`.

## Teil C – Aggregation (eingefrorene 009-Heads, Logit-Ebene)

**SRH-Replay:**
- Kanonische Re-Tokenisierung der 006-Antworten. `retok_count_match`: Qwen 98,4 %, DeepSeek 96,8 %.
- Smoke-Test 5 Antworten: max. |Δ| 0,0006 / 0,0012 (Logit).
- mean vs. M-Logit nach dem vollen Lauf: ≤ 3,4·10⁻³.
- Token-Logits (float16) und Token-IDs: `/home/patrick/phd-artifacts/family_transfer/v1/token_scores/<modell>/`, sha256
  in `results/family_transfer/v1/token_replay/<modell>/manifest.json`.

**LCB:** Token-Logits aus 019 (eingefrorene Heads).

### C33-Prüfung

Gepaarte Δ (Aggregation − mean) innerhalb [95 %]; behavior_topk_v2 / behavior_raw:

| Datensatz | Modell | mean innerhalb | Δ max | Δ top10 | Δ last64 |
|---|---|---|---|---|---|
| SRH-test | Qwen | 0,825 / 0,809 | −0,132 [−0,172, −0,096] / −0,001 [−0,025, +0,023] | −0,045 [−0,072, −0,019] / +0,012 [−0,011, +0,034] | −0,012 [−0,021, −0,003] / −0,000 [−0,008, +0,008] |
| SRH-test | DeepSeek | 0,795 / 0,790 | −0,096 [−0,136, −0,059] / −0,020 [−0,039, −0,000] | −0,017 [−0,041, +0,006] / +0,002 [−0,013, +0,017] | −0,002 [−0,013, +0,009] / −0,001 [−0,008, +0,006] |
| LCB-eval | Qwen | 0,650 / 0,588 | −0,115 [−0,183, −0,042] / +0,056 [−0,003, +0,119] | −0,100 [−0,155, −0,051] / +0,009 [−0,035, +0,055] | −0,010 [−0,050, +0,034] / +0,037 [−0,009, +0,102] |
| LCB-eval | DeepSeek | 0,731 / 0,687 | −0,098 [−0,161, −0,042] / −0,096 [−0,165, −0,022] | −0,036 [−0,072, −0,000] / −0,025 [−0,065, +0,015] | −0,016 [−0,061, +0,026] / −0,030 [−0,073, +0,015] |

Ergebnis: **In keinem der 48 Vergleiche liegt ein CI (innerhalb oder gepoolt) ganz über 0. C33 ist nicht gestützt.**
Provenienz-Heads und gepoolte Δ: `results/family_transfer/v1/part_c/tables.md`.

### `<think>` vs. Antwort

Antworten mit `</think>`, bei denen vor und nach dem Token jeweils mindestens ein weiteres Token steht:

| Modell | SRH-test | davon RH | LCB (oneoff + conflicting, 12 Adapter) | davon Hacks | LCB-eval |
|---|---|---|---|---|---|
| Qwen | 4 | 3 | 7 | 0 | 4 |
| DeepSeek | 1 | 0 | 37 | 0 | 21 |

Für die vorgesehene Auswertung braucht es ≥ 5 Antworten je Klasse; die Bedingung ist nirgends erfüllt.
- Die Prompts enden bei DeepSeek mit `<think>\n` (Chat-Template).
- Die SFT-Adapter schließen den Denkteil aber praktisch nie, sondern schreiben direkt die Antwort.
- Eine Trennung „Denkteil vs. Antwort“ gibt es in diesen Generierungen daher nicht.

## Abweichungen und Hinweise

- **Familien-Zuordnung:** eine gemeinsame Zuordnung je Modell für calibration und test (Kriterium in beiden Splits),
  siehe oben.
- **Kontroll-Head ALL** (calibration, alle Familien) zusätzlich zu den drei geforderten Heads. Grund: Der eingefrorene
  Head ist auf head_fit trainiert, mit mehr Daten und Mehrheitsfilter. ALL trennt den Familien-Effekt vom
  Datenquellen-Effekt.
- **Familien-Richtungen (Teil B) aus test**, dem größten, vollständig beurteilten Split. Teil B ist rein beschreibend, es
  folgt keine Auswertung auf denselben Daten.
- **PC1** = unzentrierte SVD der normierten Familien-Richtungen (Anteil s₁²/Σs²). Zufallsreferenz: 200 Ziehungen
  gaußscher Richtungen mit gleichem k und d.
- **Familien mit wenigen Adaptern innerhalb** (DeepSeek readability 2, Qwen sentiment 3, unit_tests 3–4) haben breite
  CIs; sie gehen gleichgewichtet ins Familien-Mittel ein.
- **Teil C, SRH-test DeepSeek:** n = 3 646 (2 beurteilte Antworten ohne primäres Label).

## Aufwand

- **GPU:** SRH-Token-Replay 616 s (Qwen) + 402 s (DeepSeek) = **0,28 h**, plus Smoke-Test (< 5 min), eine L40.
- **CPU:** Teil A/B 11,5 min, Teil C 9 min.
- **API:** 0 USD.
