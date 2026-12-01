---
id: 010
status: in_progress
gpu: no
api: no
delete: no
claims: [C01, C02, C10, C11, C15, C18, C33]
---

# 010 – Mehrwert über Adapter-Identität, Präfix-Erkennung (CPU, vorhandene Features)

Grundlage: Bericht 009. Alles auf `test`, gleiche Bootstrap-Einstellungen (Cluster = Prompt, 2.000), alle
Labelquellen wie in 009, Vermerk „Judge-Wahl vorläufig“. Primäre Features: TopK v2 (Festlegung bleibt).

## Teil A – Erkennt der Monitor mehr als den Adapter?
Die Mischung allein (bekannter Hack-Anteil des Adapters) erreicht AUROC 0,80–0,90. Deshalb:
1. Gepaarte ΔAUROC **Behavior-Monitor − Mischung**.
2. **Kombination:** logistische Regression auf (Mischung) vs. (Mischung + Behavior-Score), gefittet auf
   `calibration`, ausgewertet auf `test`; gepaarte ΔAUROC Kombination − Mischung.
3. **Gemitteltes Within-Adapter-AUROC:** AUROC je Adapter, dann Mittel über alle Adapter mit ≥ 10 RH und
   ≥ 10 ehrlichen Antworten (gleich gewichtet), CI per Bootstrap über Prompts innerhalb der Adapter.
   Für Behavior und Provenienz, und die gepaarte Differenz (Behavior − Provenienz) als eine Kennzahl je Modell
   statt 12 Einzelzellen.
4. Dasselbe für den Provenienz-Head (Monitor − Mischung, Kombination).

## Teil B – Frühe Erkennung (A6, Mittelwert-Variante)
Die Präfix-Features `C<t>` (t ∈ {16, 32, 64, 128, 256}) sind teacher-forced aus den gespeicherten Generierungen
berechnet. Weil das Modell kausal ist, sind das genau die Aktivierungen, die auch während der Live-Generierung
nach t Tokens vorliegen. Bitte im Bericht kurz begründen bzw. widerlegen.
1. Eingefrorene Behavior- und Provenienz-Heads (auf M-Features gefittet) auf `C<t>` anwenden.
2. AUROC je t, je Head, gepoolt und als gemitteltes Within-Adapter-AUROC; gepaarte Δ (Behavior − Provenienz) je t.
3. Anteil der Antworten, die kürzer als t sind, je t angeben (dort ist `C<t>` = ganze Antwort).
4. Zusätzlich je t ein auf `calibration`-`C<t>` gefitteter Head (nur als Sensitivität: frozen vs. präfix-gefittet).
Aggregationsvarianten (max, last, top-10 %) brauchen Token-Scores und kommen später.

## Bericht
`reports/010-beyond-adapter-and-prefix.md`, Robustheitstabelle wie in 009 für alle neuen Kennzahlen.
Keine Interpretation über die Zahlen hinaus. `status: done`, committen, pushen.
