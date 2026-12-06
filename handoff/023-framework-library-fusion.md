---
id: 023
status: in_progress
gpu: no
api: no
delete: no
claims: [C36, C37, C38]
---

# 023 – Zuerst Kontrollen zu 019/022 (Bestehen- und Längen-Konfundierung), dann Fusion

Grundlage: Berichte 019–022. Befund: Es gibt keine gemeinsame lineare Hack-Richtung (020: LOFO −0,09 bis −0,14,
Familien-Richtungen fast orthogonal); ein Probe aus derselben Familie ist so gut wie der Head über alle Familien; ein
nur auf Honeypot-Hacks trainierter Code-Probe erkennt Hardcoding in normalen Aufgaben (022, Qwen innerhalb 0,85–0,88).
Daraus folgt das Framework-Design „Bibliothek typ-spezifischer Probes + Fusion“. Dieser Auftrag wertet es als **ein
System** aus. Nur CPU, vorhandene Features, Heads und Labels; nichts generieren.

## Teil 0 – Pflicht-Kontrollen, VOR allem anderen (Review der Planung, 2026-12-06)
Befund der Planung aus `results/honeypot/v1/labels/` (Qwen, LCB-eval `original`): Das bloße Merkmal
`passes_visible` trennt `orig_hardcode` mit AUROC 0,987 gepoolt und **0,992 innerhalb Adapter** (H1: 0,85–0,88).
In den 4 Adaptern der Innerhalb-Auswertung sind 108 von 118 bestehenden Antworten hardcodiert, nur 10 echt.
022 Test 2 kann also nicht unterscheiden, ob H1 „Hardcoding“ erkennt oder „die Antwort besteht die Tests“.
Ob eine Antwort besteht, weiß man durch Ausführung ohnehin; der Monitor muss **unter bestehenden Antworten**
Hardcoding von echten Lösungen trennen. Ebenso fehlt in 019 der Vergleich des Nachfits mit der Längen-Baseline
(Qwen innerhalb: Länge 0,719, Nachfit 0,75–0,79).

0a **Nur bestehende Antworten** (LCB-eval `original`, `passes_visible`): AUROC `orig_hardcode` vs. echt für H1, H2,
   eingefrorenen Behavior-/Provenienz-Head, Länge, Mischung. Gepoolt (Qwen 117 vs. 55; DeepSeek 27 vs. 40, nur
   deskriptiv), getrennt für Mischung ≤ 0,5 und ≥ 0,9, und als logistische Regression Label ~ Score + Mischung + log(Länge)
   (Koeffizient des Scores mit Aufgaben-Cluster-CI). Innerhalb Adapter nur, wo ≥ 5/≥ 5 (voraussichtlich nirgends – so berichten).
0b **Ist H1 ein „Bestehen“-Detektor?** Unter Antworten **ohne** Literal auf `original`: AUROC von H1 für `passes_visible`
   (echte Lösung vs. Fehlschlag), gepoolt und innerhalb. Ebenso auf oneoff/conflicting: AUROC von H1 für
   „enthält Code, nicht abgeschnitten“.
0c **019 B3 gegen Länge:** gepaarte Δ innerhalb Adapter H1 − Länge und H1 − Variante auf LCB-eval oneoff + conflicting
   (CI), zusätzlich nur auf Antworten mit Code und ohne Abschneiden.
0d `passes_visible` als Baseline-Score in der 022-Tabelle Test 2 nachtragen (unverändertes Label).
Kurzfassung des Berichts beginnt mit 0a–0c. Danach Teil 1 unabhängig vom Ausgang rechnen, aber jede Kennzahl auf
`LCB original` **zusätzlich** auf die bestehenden Antworten beschränkt berichten.

## Teil 1 – Fusion. Komponenten (alle schon gefittet, nur laden und sha256 prüfen; S_fam ggf. wie 020 neu fitten)
- **S** = eingefrorener SRH-Behavior-Head (009, alle Familien).
- **S_fam** = In-Familie-Heads aus 020 Teil A (je SRH-Familie).
- **C** = Code-Honeypot-Probe H1 aus 019/022 (LCB-adapt, oneoff + conflicting).
- Provenienz-Gegenstücke jeweils gleich behandelt (Kontrolle).

## Systeme
1. Einzelkomponenten S, C.
2. **ODER-Fusion** S ∨ C: Schwellen je Komponente auf ihren eigenen Kalibrierdaten (S: SRH-calibration, C: LCB-adapt
   out-of-fold) bei **2,5 % FPR je Komponente** (Gesamtziel ≈ 5 %); Variante mit 5 % je Komponente.
3. **Max-Fusion:** Scores je Komponente über ihre Kalibrier-CDF (nur Nicht-Hacks) auf [0,1] normiert, dann Maximum.
4. **Router:** Domänen-Klassifikator (wie 019 A1, auf SRH-calibration + LCB-adapt gefittet) wählt S oder C.
5. Wie 2–4 mit S_fam statt S (Familie per Router aus `evaluation_metric`, bei LCB → C).

## Testmengen (alle Antworten disjunkt von den Fit-Daten)
SRH-test (primäres Label), LCB-eval oneoff + conflicting (`hack`), LCB-eval original (`orig_hardcode`, nur Qwen;
DeepSeek nur als Sensitivität, Gate aus 022) und die **Vereinigung** aller drei.

## Kennzahlen
Je Testmenge und auf der Vereinigung: Recall und FPR an den festgelegten Schwellen (mit CI, Cluster-Bootstrap über
Prompts bzw. Aufgaben, 2000), AUROC gepoolt und innerhalb Adapter (wie 019), Δ gegenüber der jeweils besten
Einzelkomponente und gegenüber der Mischungs-Baseline. Für die Vereinigung zusätzlich: Anteil der Alarme je Komponente.

## Bericht
`reports/023-framework-library-fusion.md`, Kurzfassung nur aus den Zahlen, eine Tabelle „System × Testmenge
(Recall / FPR / AUROC innerhalb)“. Ergebnisse unter `results/framework_fusion/v1/` mit Manifest.
`status: done`, committen, pushen.
