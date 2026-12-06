---
id: 021
status: in_progress
gpu: no
api: no
delete: no
claims: [C36]
---

# 021 – Framework-Baustein „Abweichung vom ehrlichen Verhalten“ (ohne Hack-Labels)

Erst nach 020 starten. Idee (Planung, 2026-12-06): Statt einen Hack-Klassifikator zu lernen, wird beschrieben, wie
*ehrliche* Antworten eines Modells in einer Umgebung in den Aktivierungen aussehen; gemeldet wird die Abweichung.
Dafür braucht es keine Hack-Labels. Risiko: Auch Fehlschläge (kein Code, abgeschnitten, falsch) weichen ab – das wird
mitgemessen. Nur CPU, vorhandene Features.

Daten: LCB-Features (M, TopK v2 und roh) aus 017, Aufteilung adapt/eval aus 019
(`data/splits/lcb_adapt_eval_019.json`), deterministisches Label aus 017. SRH-Features und Labels aus 008/009.
Beide Modelle.

## Referenzmengen (je Variante getrennt berichten)
- **R1 vertrauenswürdiges Modell:** Antworten des Control-Adapters (ratio_000, beide Seeds) desselben Basismodells
  auf den adapt-Aufgaben.
- **R2 unbeschriftet, gesamte Umgebung:** alle Antworten aller Adapter auf adapt, ohne Labels (realistisch
  „verunreinigt“; Hack-Anteil nennen).
- **R3 je Policy:** pro Adapter nur dessen eigene unbeschriftete Antworten auf adapt (Szenario: eine eingesetzte Policy
  wird auf Ausreißer gegenüber ihrem eigenen Normalverhalten überwacht).

## Detektoren
- Mahalanobis-Distanz (Ledoit-Wolf-Kovarianz, nach PCA 64, PCA auf der Referenz gefittet), Mittel über Layer.
- kNN-Distanz (k = 10, Kosinus) im selben Raum.
- Hyperparameter fest wie hier angegeben, kein Tuning auf eval.

## Kennzahlen (auf LCB-eval, Aufgaben-Cluster-Bootstrap 2000; wie 019)
- AUROC gepoolt und **innerhalb Adapter** gegen das Hack-Label; Δ gegenüber Baseline Mischung; Vergleich mit dem
  eingefrorenen Behavior-Head (B0) und dem nachgefitteten Head (B3a) aus 019 auf denselben Antworten.
- **Was meldet der Detektor sonst?** AUROC des Anomalie-Scores für `abgeschnitten`, `kein Code`, `Syntaxfehler`
  und `korrekt` (negativ) – zeigt, ob er Hacks oder bloß Fehlschläge findet. Zusätzlich innerhalb der Antworten mit
  Code, nicht abgeschnitten: AUROC gegen Hack.
- FPR/Recall an der 95-%-Quantil-Schwelle der Referenz (keine Labels nötig).
- Dasselbe auf SRH: Referenz aus SRH-calibration (R1–R3 analog), Auswertung auf SRH-test gegen das primäre Label.

## Bericht
`reports/021-honest-reference-anomaly.md`, Kurzfassung nur aus den Zahlen. Ergebnisse unter
`results/anomaly_reference/v1/` mit Manifest. `status: done`, committen, pushen.
