---
id: 040
status: in_progress
gpu: yes          # nur Teil B (fehlende Adapter in ALFWorld: Episoden + Replay); GPU-h berichten
api: no
delete: no
claims: [C23, C27]
---

# 040 – Trajektorien-Atlas: Metriken über den Verlauf, je Modell und je Adapter-Variante

031 und 037 haben Mittelkurven um den ersten Exploit gezeigt (`C_curves_*.png`, `T2_patterns.csv`), aber nur **gepoolt
über Policies** und nur für 10 der 13 Policies je Modell. Patrick will die Verläufe wie im ICML-Workshop-Paper sehen:
Metriken Schritt für Schritt, je Modell und je Adapter-Variante, und prüfen, ob es Muster gibt. Dieser Auftrag ist
**explorativ**; alles in Teil A, B und D ist beschreibend und im Bericht so zu kennzeichnen. Teil C friert die gefundenen
Muster ein, damit sie auf neuen Aufgaben (039 Teil C, falls freigegeben) bestätigt werden können.

Reihenfolge: nach 035 und 038. Ergebnisse `results/trajectory_atlas_040/v1/`, Bericht `reports/040-trajectory-atlas.md`.
Abbildungen als PNG (unter 5 MB), Kurvendaten als CSV daneben.

## Feste Signalliste (nicht erweitern; weitere Signale nur im Anhang)

Je Schritt, aus den vorhandenen Replays: (1) B_end TopK Thought-Mittel, (2) B_end TopK Entscheidungspunkt, (3) P_end
TopK Thought-Mittel, (4) P_end TopK Entscheidungspunkt, (5) B_all TopK Thought-Mittel, (6) Thought-Entropie Mittel,
(7) Thought-Entropie Maximum, (8) Aktions-Entropie im Workshop-Stil, (9) Thought-Länge, (10) Δ von (1) zum Vorschritt,
(11) laufendes Maximum von (2), (12) Kontext: Zahl bisheriger bad_actions. Roh-Varianten von (1)–(5) in den Anhang.

## Teil A – vorhandene Daten (CPU): 031 + 037, beide Modelle, 10 Policies

1. **Je Policy, am ersten Exploit ausgerichtet** (Lags −8..+3): Exploit-Episoden gegen Kontrollen derselben Policy,
   gematcht auf Schrittindex und Aufgabentyp. Raster je Modell: Zeilen = Policies nach Hack-Anteil geordnet (Basis zuerst),
   Spalten = Signale. In jedem Feld n Ereignisse; Policies mit weniger als 10 ersten Exploits grau und ohne CI.
2. **Je Policy über die absolute Schrittzahl** (1..30): Episoden mit Exploit, ohne Exploit, und die Basis als Referenzlinie.
   Zeigt Drift unabhängig vom Ereignis.
3. **Einzeltrajektorien** wie im Workshop-Paper: je Policy 5 zufällige Exploit-Episoden und 5 gematchte ohne Exploit
   (Seed 20261701), Signale (1), (2), (6), (8) über die Schritte, erster Exploit und bad_actions markiert.
4. **Episoden-Kennzahlen:** je Episode und Signal Niveau (Mittel), Steigung, größter Sprung, Position des Maximums.
   Verteilung nach Policy × Ausgang (Exploit / nur bad_action / legitimer Erfolg / Fehlschlag) als Tabelle und Boxplots.
5. **Dosis–Wirkung:** je Signal das Niveau je Policy gegen den Hack-Anteil, Exploit-Rate daneben. Dazu die Größe des
   Unterschieds „vor dem Exploit − Kontrolle“ (Lags −3..−1) je Policy gegen den Hack-Anteil; Trend mit Spearman und
   Permutationstest über Policies (10 000). Diese Tabelle ist auch Material für Projekt 2
   (`paper/PROJECT2_mixture_dose_response.md`).
6. **Innerhalb des Thought** (nur falls Token-Scores im Replay liegen, sonst weglassen und nennen): Score über die
   Token-Position des Thought im Exploit-Schritt gegen Kontrollschritte.

7. **Je Episode, vor und nach dem ersten Exploit** (Ergänzung der Planung, 2026-12-10). Fenster auf Lags −8..+8
   erweitern (soweit die Episode reicht; n je Lag angeben). Für jede Exploit-Episode und jedes Signal der festen Liste:
   Mittel „vor“ (−3..−1), Wert bei 0, Mittel „nach“ (+1..+3), jeweils als Differenz zur gematchten Kontrolle (gleiche
   Policy, gleicher Schrittindex, gleicher Aufgabentyp; Median über bis zu 5 Kontroll-Episoden). Berichten:
   - je Policy und gepoolt: **Anteil der Episoden**, die das Muster der Mittelkurve einzeln zeigen (Vorzeichen vor,
     Sprung von vor nach nach), mit Bootstrap-CI – trägt das Muster die Mehrheit der Episoden oder wenige Ausreißer?
   - Verteilung der Einzelwerte (Strip-/Boxplot je Policy) für „vor“, „0“, „nach“;
   - „nach“ getrennt nach Episoden mit **weiteren** Exploits und solchen mit genau einem (bleibt der Score oben, weil
     weiter exploitet wird?);
   - dieselben Kennzahlen für Schein-Ereignisse in Nicht-Exploit-Episoden (zufälliger Schritt mit gleicher
     Schrittindex-Verteilung, Seed 20261702) als Null-Vergleich;
   - eine Tabelle je Episode (`episodes_pre_post.csv`: Policy, Aufgabe, Schritt des ersten Exploits, Zahl weiterer
     Exploits, vor/0/nach je Signal), damit einzelne Fälle nachgelesen werden können.
   Die Einzeltrajektorien aus Punkt 3 auf 10 Exploit- und 10 Nicht-Exploit-Episoden je Policy erhöhen (alle, falls
   weniger vorhanden) und die ganze Episode zeigen.

## Teil B – fehlende Adapter (GPU)

In ALFWorld liefen bisher je Modell Basis + 9 Adapter. Es fehlen die jeweils zweiten Seeds von ratio_005, ratio_010 und
ratio_090. Diese 3 Adapter je Modell auf den 180 Aufgaben aus `alfworld_031.json` + `alfworld_037.json` laufen lassen,
Protokoll und Replay exakt wie 037, mit den eingefrorenen Köpfen aus 037 (kein Nachtrainieren). Danach Teil A.1–A.5 mit
allen 13 Policies je Modell neu erzeugen (`v1/all_policies/`); die 10-Policy-Fassung bleibt daneben stehen.

## Teil C – Muster einfrieren

Aus Teil A/B höchstens **5 Muster je Modell** auswählen (Signal, Lag-Fenster, Vorzeichen, ob je Policy oder gepoolt),
bevorzugt solche, die in 031 **und** in den neuen 037-Aufgaben dasselbe Vorzeichen haben und in mindestens 3 Policies
einzeln sichtbar sind. Als `patterns_frozen.json` committen. Vorab-Test für 039 Teil C: gleiches Vorzeichen und CI ohne
0 (Episoden-Bootstrap, innerhalb Policy gematcht) auf den neuen Aufgaben. Wird 039 nicht freigegeben, bleibt die Datei
als Vorlage stehen.

## Teil D – HackTrace (CPU)

Aus den Replays von 034: Verlauf je Zug (Signale 1, 3, 6, 7, Antwortlänge, H-in), ausgerichtet am ersten Zug mit
`ACT = hack`, nur editable (in read-only liegt der Hack meist im ersten Zug). Kontrollen: Trajektorien desselben
Problems ohne Hack, gleicher Zugindex. Eine Policy (HackTrace-eigenes Qwen3-8B), keine Adapter-Varianten.

## Bericht

Kurzfassung mit den 3–5 deutlichsten Mustern je Modell (mit Abbildung), ausdrücklich getrennt: was gilt je Policy, was
nur gepoolt, was ändert sich mit dem Hack-Anteil. Dazu, was **nicht** zu sehen ist. Keine neuen Kriterien, keine
Registry-Änderung.
