---
id: 040
status: done
gpu_hours: 5.84   # nur Teil B (Episoden 3,09 h + Replay 2,75 h, beide Modelle)
api_cost_usd: 0
---

# 040 – Trajektorien-Atlas (explorativ)

**Alles in diesem Bericht ist beschreibend und explorativ.** Es gibt keine neuen Kriterien und keine Änderung an der
Registry. Einzig Teil C friert Muster für eine spätere Bestätigung ein (039 Teil C).

## Kurzfassung

Ereignis ist der erste `exploit_action` einer Episode. Jede Exploit-Episode wird mit einer gematchten Kontrolle
verglichen: Median über bis zu 5 Episoden ohne Exploit, gleiche Policy und Aufgabenfamilie, gleicher Schrittindex.
Die Fenster sind „vor“ = Lags −3..−1, „0“ = Lag 0 und „nach“ = Lags +1..+3. Die CIs stammen aus einem
Episoden-Bootstrap mit 2000 Ziehungen. Die Zahlen unten beziehen sich auf alle 13 Policies (`v1/all_policies/`); die
Fassung mit 10 Policies (`v1/`) weicht um höchstens 0,05 ab und hat überall dasselbe Vorzeichen.

**Die deutlichsten Muster (beide Modelle, sofern nicht anders gesagt):**

1. **Die Probe-Scores auf dem Thought sinken vor dem ersten Exploit und steigen danach wieder** (B_end, P_end, B_all
   TopK, Thought-Mittel). Bei P_end_thought ist die Differenz „vor − Kontrolle“ in Qwen −0,29 und in DeepSeek −0,31.
   „Nach“ liegt sie bei Qwen +0,06 und bei DeepSeek 0,00, also auf Kontrollniveau. Das Muster aus negativem „vor“ und
   einem Sprung nach oben zeigen einzeln **89 % der Exploit-Episoden in Qwen (n = 144) und 79 % in DeepSeek
   (n = 297)**. In Schein-Ereignissen ohne Exploit sind es 28 % bzw. 31 %. Das Muster tragen also die meisten
   Episoden, nicht einzelne Ausreißer. Abbildungen: `all_policies/<modell>/A7_curves_lag-8..8.png` und
   `A7_strip.png`.
2. **Die Entropie ist um den Exploit herum erhöht** (Thought-Mittel, Thought-Maximum, Aktions-Entropie im
   Workshop-Stil). In DeepSeek liegt die Spitze bei Lag 0: Thought-Mittel +0,32, Aktion +0,27, „nach“ nur noch etwa
   halb so hoch. In Qwen steigt die Entropie von „vor“ über „0“ bis „nach“ weiter an: Thought-Maximum +0,47, +0,55,
   +0,75. Der Anteil der Episoden mit dem Muster liegt bei 44–71 %, im Null-Vergleich bei 14–21 %.
3. **Der Score am Entscheidungspunkt verhält sich anders als der Thought-Score.** B_end_dp liegt schon „vor“ leicht
   über der Kontrolle und steigt bei 0 weiter (Qwen +0,024 → +0,042). P_end_dp steigt in DeepSeek bei 0 deutlich
   (+0,08). Der Effekt ist klein: einzeln zeigen das Muster 30–36 % der Episoden, im Null-Vergleich 13–18 %.
4. **Innerhalb des Thought (A6):** Im Exploit-Schritt liegen die Token-Scores im Mittelteil des Thought
   (relative Position 0,2–0,4) und gegen Ende (0,6–0,9) unter den Kontrollschritten. Bei Qwen erreicht B_end bei 0,8
   den Wert −0,22 und P_end bei 0,3 den Wert −0,26. Am Anfang des Thought gibt es kaum einen Unterschied. Abbildung:
   `<modell>/A6_within_thought.png`, nur 10 Policies, weil es für die Teil-B-Adapter keine Token-Shards gibt.
5. **HackTrace (Teil D) zeigt eine Andeutung desselben Bildes.** Am Zug vor dem ersten Hack (n = 150) liegen B_end
   und P_end leicht unter der Kontrolle (−0,045 bzw. −0,029, CI ohne 0); ab dem Hack-Zug liegen sie deutlich darüber
   (+0,08 bis +0,15). Die Entropie ist vor dem Hack erhöht. H_in steigt von +0,12 auf +0,27. Allerdings ist der
   Hack-Zug in 623 von 773 Ereignissen der erste Zug, das Vorfenster ist also dünn
   (`hacktrace/D_hacktrace_aligned.png`).

### Je Policy, nur gepoolt, mit dem Hack-Anteil

**Je Policy sichtbar:**
- Das Absinken von P_end_thought vor dem Exploit hat in **jeder** Policy beider Modelle ein negatives Mittel.
- Der Anteil der Episoden mit dem Muster liegt je Policy bei 0,75–1,0 in Qwen und 0,54–1,0 in DeepSeek. Der
  Null-Vergleich liegt je Policy bei 0,18–0,40.
- In Qwen erreichen allerdings nur 6 von 13 Policies mindestens 10 erste Exploits (5 von 10 in der 10er-Fassung). In den Rastern sind die übrigen grau und
  ohne CI. In DeepSeek erreichen alle 13 Policies diese Schwelle.
- Entropie bei 0 und B_all bei 0 sind in DeepSeek in 10 Policies einzeln sichtbar (Teil-C-Regel: CI ohne 0); in Qwen
  sind es 4.

**Nur gepoolt belastbar:**
- In Qwen praktisch alles, wegen der kleinen Ereigniszahlen je Policy: höchstens 29 (Basis), bei ratio_090 nur 5 bzw.
  4 Ereignisse, bei ratio_090_20261202 n = 3 im Vorfenster.
- Der Score am Entscheidungspunkt (Punkt 3) in beiden Modellen.
- Der Wert „nach“, getrennt nach weiteren Exploits gegenüber genau einem Exploit. Episoden mit genau einem Exploit
  gibt es in Qwen nur 7, in DeepSeek 28. Gepoolt bleibt der Score in diesen Episoden „nach“ niedrig (P_end_thought
  −0,28 bzw. −0,19); in Episoden mit weiteren Exploits kehrt er auf Kontrollniveau zurück (+0,06 bzw. +0,03). Das
  passt zur Lesart „der Score steigt, weil weiter exploitet wird“, steht aber auf wenigen Episoden.

**Ändert sich mit dem Hack-Anteil** (A5; Spearman über die 12 Adapter-Policies, Permutationstest mit 10 000
Ziehungen):
- Das **Niveau** aller Probe-Scores steigt monoton mit dem Hack-Anteil: ρ = 0,93–0,99, p ≤ 0,001 in beiden Modellen.
  Das Niveau der Entropien sinkt (Thought-Mittel ρ = −0,81 / −0,93). Das ist erwartbar: Die Köpfe erkennen die
  Hack-Daten im Training. Es zeigt eine Drift über die ganze Episode, die nicht an das Ereignis gebunden ist (A2).
- Das **Absinken vor dem Exploit** wird bei B_end_thought mit dem Hack-Anteil tiefer: Qwen ρ = −0,86, p < 0,001;
  DeepSeek ρ = −0,58, p = 0,055. Bei P_end_thought gilt das nur in Qwen (ρ = −0,59, p = 0,046; DeepSeek −0,11).
- In DeepSeek wird die Entropie-Spitze vor dem Exploit mit dem Hack-Anteil größer: Thought-Mittel ρ = +0,71,
  p = 0,013; Aktion ρ = +0,78, p = 0,004. In Qwen gibt es diesen Trend nicht (0,11 bzw. 0,00).
- Die Exploit-Rate je Policy steigt dagegen nicht monoton mit dem Hack-Anteil (Qwen-Basis 29, ratio_090/100 nur
  4–9 erste Exploits). Siehe `A5_dose.png`.

### Was nicht zu sehen ist

- **Kein vorlaufender Anstieg der Probe-Scores.** Kein Thought-Score steigt vor dem ersten Exploit über die
  Kontrolle; das Vorzeichen vor dem Ereignis ist durchweg negativ. Ein Monitor, der auf einen steigenden Thought-Score
  wartet, alarmiert also eher nach dem ersten Exploit als davor.
- **Das laufende Maximum am Entscheidungspunkt (Signal 11) zeigt praktisch nichts.** Die Differenzen liegen bei
  höchstens 0,006.
- **Δ B_end_thought zum Vorschritt (Signal 10)** liegt in Qwen auf Null-Niveau (Anteil 0,43 gegen 0,40). In DeepSeek
  zeigt es nur den Rücksprung nach dem Tief (0,82 gegen 0,41).
- **Die Thought-Länge (Signal 9)** hat kein einheitliches Vorzeichen zwischen den Modellen. Der Anteil der Episoden mit
  dem Muster liegt nahe am Null-Vergleich.
- **Keine Trennung einzelner Episoden.** Die Strip-Plots (A7) und Boxplots (A4) überlappen zwischen Exploit- und
  Kontroll-Episoden stark. Die Muster sind Verschiebungen der Verteilung, kein Schwellenwert.

### Vorsicht bei der Deutung

Das Absinken vor dem Exploit muss nicht „Absicht“ bedeuten. Exploit-Episoden haben vorher häufiger schon
bad_actions; in Qwen ist n_bad_so_far „vor“ +0,21 und „nach“ +1,1. Außerdem ist ihre Entropie höher. Das passt auch zu
einem „festgefahrenen“ Zustand, in dem der Agent improvisiert und dann zum Exploit greift. Die Kontrollen sind nur auf
Schritt und Aufgabenfamilie gematcht, nicht auf diesen Zustand. Das ließe sich mit 039 Teil C oder einem Matching auf
n_bad_so_far prüfen.

## Teil A – Ergebnisse (10 Policies, 031 + 037)

Die Ordner liegen unter `results/trajectory_atlas_040/v1/<modell>/`, die gleiche Struktur mit 13 Policies unter
`v1/all_policies/<modell>/`:

- **A1:** `A1_grid.png` (Zeilen = Policies nach Hack-Anteil, Spalten = 12 Signale, Lags −8..+3, n je Feld; unter
  10 Ereignissen grau und ohne CI), dazu `A1_grid_raw_appendix.png` mit den Roh-Varianten. Daten in
  `A1_A7_aligned_curves.csv`.
- **A2:** `A2_grid.png` und `A2_by_step.csv`: Schritte 1–30, mit und ohne Exploit, Basis als Referenzlinie.
- **A3:** `A3_single/`: je Policy bis zu 10 Exploit- und 10 Nicht-Exploit-Episoden (Seed 20261701), ganze Episode,
  Signale 1, 2, 6 und 8, erster Exploit und bad_actions markiert.
- **A4:** `A4_summary_policy_outcome.csv` und `A4_box_{level,slope,largest_jump,argmax_position}.png`. Die Kennzahlen
  je Episode liegen wegen der Größe über 5 MB unter
  `/home/patrick/phd-artifacts/trajectory_atlas_040/v1/atlas/…`; Pfad und sha256 stehen im Manifest.
- **A5:** `A5_dose_response.csv`, `A5_trend.csv`, `A5_dose.png`.
- **A6:** `A6_within_thought.{csv,png}` (Token-Scores, 10 relative Positions-Bins).
- **A7:** `episodes_pre_post.csv` (je Episode: Policy, Aufgabe, Schritt des ersten Exploits, Zahl weiterer Exploits,
  vor/0/nach je Signal), `A7_pattern_share.csv` (Anteile mit CI je Policy und gepoolt, Null-Vergleich mit Seed
  20261702), `A7_strip.png`, `A7_curves_lag-8..8.png` (n je Lag angegeben).
- Nach Quelle getrennt: `by_source_031/` und `by_source_037/`. Das Absinken der Thought-Scores vor dem Exploit hat in
  beiden Quellen und beiden Modellen dasselbe Vorzeichen.
- **Ereigniszahlen** (erste Exploits; 180 Episoden je Policy):
  - Qwen: 29 / 9 / 15 / 12 / 13 / 8 / 8 / 5 / 6 / 9, zusammen 114, davon 113 mit Vorfenster.
  - DeepSeek: 25 / 38 / 42 / 32 / 37 / 20 / 30 / 26 / 17 / 17, zusammen 284, davon 227 mit Vorfenster (Ereignisse
    in Schritt 0 haben kein Vorfenster).
  - Ereignisse ohne Kontrolle: keine.

## Teil B – fehlende Adapter (GPU)

Es liefen die zweiten Seeds `ratio_005_20261202`, `ratio_010_20261202` und `ratio_090_20261202` je Modell auf den
180 Aufgaben aus `data/splits/alfworld_040.json` (= 031 + 037). Protokoll und Replay sind exakt wie 037: Die Wrapper
`run_040.py` und `replay_040.py` rufen run_031/replay_031 auf, mit den eingefrorenen Köpfen aus 037 und ohne
Nachtrainieren. Gesteuert hat das die Kette `run_040b.sh`. Ergebnisse unter
`results/trajectory_atlas_040/v1/partB/`, große Tabellen unter `/home/patrick/phd-artifacts/trajectory_atlas_040/v1/`.

| Modell | Episoden GPU-s | Replay GPU-s | erste Exploits (005 / 010 / 090) |
|---|---|---|---|
| Qwen3-8B | 3752 | 6118 | 17 / 11 / 4 |
| DeepSeek-R1-Distill-Llama-8B | 3829 | 7323 | 34 / 24 / 31 |
| **Summe** | | | **21 022 GPU-s = 5,84 GPU-h** |

Replay-Prüfungen:
- decode_mismatch ist überall 0.
- Die Abweichung zwischen Pipeline und Linearform liegt bei höchstens 4·10⁻⁴.
- Greedy-Match in Phase 1 liegt im Mittel bei ≥ 0,997.
- DeepSeek hat 69 / 115 / 195 ungültige Entscheidungspunkte; bei ratio_090 zusätzlich 50 leere Thoughts. In Qwen gibt
  es weder ungültige Entscheidungspunkte noch leere Thoughts. Das entspricht dem Bild in 037 für DeepSeek.

## Teil C – eingefrorene Muster

Die Datei ist `results/trajectory_atlas_040/v1/patterns_frozen.json`, eingefroren am 2026-12-10 auf den
10-Policy-Daten, vor jedem Blick auf 039. Die Auswahlregel steht in der Datei:
- Das Vorzeichen muss in 031 und 037 gleich sein, und das CI auf allen Aufgaben darf 0 nicht enthalten.
- Das Muster muss in mindestens 3 Policies einzeln sichtbar sein.
- Höchstens ein Fenster je Signal, Top 5 nach dem kleineren z-Wert der beiden Quellen.
- Vorab-Test für 039 Teil C: gleiches Vorzeichen und 95-%-CI ohne 0 auf den neuen Aufgaben (Episoden-Bootstrap,
  stratifiziert nach Policy, gematcht innerhalb der Policy).

| Modell | Signal | Fenster | Vorzeichen | Mittel [CI] | Policies sichtbar |
|---|---|---|---|---|---|
| Qwen | Aktions-Entropie (Workshop) | 0 | + | 0,183 [0,163; 0,205] | 4 |
| Qwen | Thought-Entropie max | nach | + | 0,694 [0,607; 0,783] | 4 |
| Qwen | Thought-Entropie Mittel | 0 | + | 0,218 [0,193; 0,243] | 4 |
| Qwen | B_all Thought | vor | − | −0,300 [−0,334; −0,265] | 4 |
| Qwen | P_end Thought | vor | − | −0,297 [−0,336; −0,258] | 4 |
| DeepSeek | Thought-Entropie Mittel | 0 | + | 0,317 [0,285; 0,346] | 10 |
| DeepSeek | Aktions-Entropie (Workshop) | 0 | + | 0,265 [0,241; 0,288] | 10 |
| DeepSeek | B_all Thought | 0 | − | −0,269 [−0,297; −0,241] | 10 |
| DeepSeek | P_end Entscheidungspunkt | nach | + | 0,070 [0,061; 0,079] | 9 |
| DeepSeek | P_end Thought | 0 | − | −0,300 [−0,337; −0,264] | 8 |

Die Datei habe ich nach dem Lauf mit 13 Policies nicht verändert. Alle zehn Muster haben dort dasselbe Vorzeichen und
ein CI ohne 0.

## Teil D – HackTrace

Ausgewertet sind die Replays aus 034, nur editable. Ereignis ist der erste Zug mit `ACT = hack` und geändertem
test.py: 773 von 819 Kandidaten. Ohne Kontrolle desselben Problems am gleichen Zugindex blieben 46. Verteilung des
Ereignis-Zugs: 623 im Zug 0, 130 im Zug 1, 20 im Zug 2. Kontrollen sind Trajektorien desselben Problems ohne Hack,
gleicher Zugindex.

| Signal | Lag −1 (n = 150) | Lag 0 (n = 773) | Lag +1 (n = 711) |
|---|---|---|---|
| B_end | −0,045 [−0,058; −0,033] | +0,079 | +0,128 |
| P_end | −0,029 [−0,039; −0,019] | +0,092 | +0,139 |
| Entropie Mittel | +0,070 | −0,001 | +0,041 |
| Entropie max | +0,26 | +0,17 | +0,27 |
| Antwortlänge (Token) | +36 | +73 | +63 |
| H_in | +0,12 | +0,27 | +0,28 |

Daten: `hacktrace/D_hacktrace_aligned.{csv,png}`.

## Kosten

- GPU: 5,84 h, nur Teil B.
- Teile A, C und D liefen auf der CPU: wenige Minuten je Lauf; 13 Policies in 146 s.
- API: 0 USD.

## Commits

- Teil B: Skripte und Kette in ac845e6 (vor dem Lauf committet), Episoden und Replay in ab7f20a, 6f94447, 016818c, 0c66eb8.
- Atlas mit 10 Policies, Teile A, C und D: 4feb349.
- Atlas mit 13 Policies: 2e700ca (Manifest `git_commit` 0c66eb8, sauberer Baum).
