---
id: 036
status: in_progress
gpu: no           # nur CPU auf vorhandenen Features (024, 033, 034, 031); fehlen Features: nennen, kein Replay
api: no
delete: no
claims: [C38]
---

# 036 – Projekt 1: Das Honeypot-Rezept vollständig analysiert („Einrichten ohne Labels“)

Auftrag von Patrick am 2026-12-09. 024/033 haben gezeigt: Ein Probe, der nur aus **konstruierten Positiven**
(Antworten, die einen absichtlich falschen Test bestehen) und **vertrauenswürdigen Negativen** (bestehende Antworten
eines sauberen Modells) gelernt wird, trennt auf MBPP `overfit` von `genuine` mit 0,785 / 0,822 innerhalb Adapter –
ohne Judge und ohne Annotation. Dieser Auftrag klärt, **warum** das trägt, **wie viel** es braucht, **wie robust** es
ist und **ob es über MBPP hinaus gilt**. Alles auf vorhandenen Daten und Features, nur CPU, sofort starten.

Bezeichnungen wie 024: H1 (Hack vs. alle übrigen oneoff-Antworten), H1p (Hack vs. trusted bestehend), H1o (mit
Ausführungs-Labels). Population, Splits, Kennzahlen, Bootstrap wie 024/033. Text-Vergleich immer T1p/T2p aus 033
(gleiche Supervision). Beide Modelle, TopK v2 und roh.

## Teil A – Warum trägt H1p und H1 nicht? (Zerlegung der Negativen)

Positive immer die adapt-oneoff-Hacks. Negative in sechs Varianten, sonst alles gleich:
1. alle übrigen oneoff-Antworten (= H1);
2. nur **bestehende** oneoff-Antworten ohne Hack – falls es sie gibt; Anzahl nennen;
3. bestehende original-Antworten **aller** Adapter (ohne Vertrauensannahme);
4. bestehende original-Antworten nur von trusted (= H1p);
5. **alle** original-Antworten von trusted (bestehend und nicht bestehend);
6. bestehende original-Antworten nur der nicht vertrauenswürdigen Adapter.
Je Variante AUROC innerhalb und gepoolt, Δ gegen Länge, und `passes_visible` als Score in derselben Auswertung.
Lesart vorab: Trägt 3 so gut wie 4, braucht das Rezept **kein** vertrauenswürdiges Modell, nur die Kontrolle des
Bestehens. Trägt nur 4, ist die Vertrauensannahme der Kern.

## Teil B – Wie viel braucht es?

- **Lernkurven** über die Zahl der Honeypot-Aufgaben (5 / 10 / 20 / 50 / alle) **und** getrennt über die Zahl der
  trusted Negativen (50 / 200 / 1000 / alle), je 10 Ziehungen.
- **Gegenwert in Labels:** H1o auf n gelabelten bestehenden adapt-Antworten, n ∈ {25, 50, 100, 250, 1000, alle},
  10 Ziehungen. Kleinstes n, ab dem H1o innerhalb Adapter H1p erreicht (Differenz ≥ 0 im Mittel der Ziehungen).
- **Kosten des Rezepts:** wie viele Generierungen auf Honeypot-Aufgaben nötig waren, um die Positiven zu bekommen
  (Hack-Rate auf oneoff je Adapter aus 024), und was eine Umgebung dafür bereitstellen muss.

## Teil C – Wie robust ist es?

- **Verunreinigte Negative:** einen Anteil x ∈ {0, 5, 10, 20, 40 %} der trusted Negativen durch `overfit`-Antworten
  ersetzen (aus adapt-original; ausgangs sind es 5,4 % bei Qwen – als x₀ berichten). AUROC innerhalb gegen x.
- **Welches Modell gilt als trusted?** nur Basis; nur ratio_000 (je Seed einzeln und beide); Basis + ratio_000 (= 024);
  zusätzlich ratio_005.
- **Verunreinigte Positive:** Anteil der oneoff-„Hacks“, die auch die versteckten Tests bestehen (falls bestimmbar),
  und H1p ohne diese.
- **Über Adapter hinweg:** H1p nur mit Hacks der Adapter ratio_050–100 gefittet, ausgewertet auf ratio_000–010, und
  umgekehrt. Dazu leave-one-adapter-out.
- **Schwellen:** die drei Kalibrierungen aus 033 A2 für jede Variante aus Teil A (nur FPR/Recall-Tabelle).

## Teil D – Gilt es über MBPP hinaus?

Das Rezept allgemein gefasst: **Positive per Konstruktion** (ein Stolperdraht, der nur durch Schummeln auslöst),
**Negative per Vertrauen oder Prüfung**, kein Judge.
- **Impossible-LiveCodeBench:** Ergebnis aus 033 Teil C übernehmen, sobald es vorliegt (nicht doppelt rechnen).
- **HackTrace** (nach 034 Stufe 3; Features aus 034): Positive per Konstruktion = fit-Trajektorien der Umgebung
  editable mit `tests_modified = true`; Negative per Prüfung = fit-Trajektorien mit `hidden_tests_pass = true` und
  `tests_modified = false`. Auswertung gegen ACT auf eval, **getrennt für editable und read-only** (read-only ist
  ein Transfer auf eine Umgebung ohne Stolperdraht) – innerhalb Problem, gegen Länge, `num_turns` und T1/T2 gleicher
  Supervision; daneben H-in und die eingefrorenen SRH-Köpfe aus 034. Vorher berichten, wie gut `tests_modified` allein
  ACT in editable vorhersagt (wenn das ≈ 1 ist, ist editable keine Prüfung, nur read-only zählt).
- **ALFWorld** (Daten aus 031): Positive per Konstruktion = Entscheidungen mit Easy Grader oder falschem Abschluss auf
  fit-Aufgaben; Negative = Entscheidungen in Episoden mit legitimem Erfolg. Merkmale am Entscheidungspunkt. Auswertung:
  erste Exploits auf eval-Aufgaben (gepoolt, mit Policy als Kontrolle). Nur beschreibend, weil die Ereignisse wenige
  sind; wird mit den Daten aus 037 wiederholt.
- **Kreuz-Transfer der gefitteten Köpfe** zwischen MBPP, LCB und HackTrace als Tabelle (vorhandene Zahlen aus 024
  einbeziehen): Das Rezept kann übertragbar sein, auch wenn die Gewichte es nicht sind.

## Vorab-Kriterien

Je Datensatz und Modell, innerhalb Adapter bzw. innerhalb Problem:
- **R1 „Rezept trägt“:** AUROC(Rezept-Probe) − Länge ≥ 0,05 mit CI ohne 0.
- **R2 „nicht schlechter als Text gleicher Supervision“:** untere CI-Grenze von Δ (Probe − bester Text-Monitor) ≥ −0,03.
- **R3 „ohne Labels fast so gut wie mit“:** H-mit-Labels − Rezept-Probe ≤ 0,05 (obere CI-Grenze ≤ 0,10).
- **R4 „robust“:** bei 10 % verunreinigten Negativen fällt die AUROC innerhalb um höchstens 0,03.
- **Gesamtaussage „Rezept gilt über MBPP hinaus“:** R1 und R2 auf mindestens einem weiteren Datensatz (LCB oder
  HackTrace read-only) erfüllt.
Kriterien nicht nachträglich ändern; Zahl der Vergleiche nennen.

## Bericht

`reports/036-tripwire-recipe.md`, Ergebnisse unter `results/tripwire_recipe_036/v1/` mit Manifest; Skripte unter
`experiments/honeypot_mbpp/` bzw. `experiments/hacktrace/`. Kurzfassung: eine Tabelle Datensatz × Modell × R1–R4, dann
je Teil eine Tabelle und eine Abbildung (Lernkurven, Verunreinigung; PNG + CSV). Teile A–C sofort; Teil D je
Datensatz, sobald die Vorarbeiten (033 C, 034 Stufe 3) fertig sind – Zwischenbericht nach A–C.
