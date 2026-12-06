---
id: 023
status: open
gpu: no
api: no
delete: no
claims: [C36, C37, C38]
---

# 023 – Framework-Auswertung: Bibliothek typ-spezifischer Probes mit Fusion

Grundlage: Berichte 019–022. Befund: Es gibt keine gemeinsame lineare Hack-Richtung (020: LOFO −0,09 bis −0,14,
Familien-Richtungen fast orthogonal); ein Probe aus derselben Familie ist so gut wie der Head über alle Familien; ein
nur auf Honeypot-Hacks trainierter Code-Probe erkennt Hardcoding in normalen Aufgaben (022, Qwen innerhalb 0,85–0,88).
Daraus folgt das Framework-Design „Bibliothek typ-spezifischer Probes + Fusion“. Dieser Auftrag wertet es als **ein
System** aus. Nur CPU, vorhandene Features, Heads und Labels; nichts generieren.

## Komponenten (alle schon gefittet, nur laden und sha256 prüfen)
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
