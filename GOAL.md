# GOAL – Ziel und Stoppregel

Stand: 2026-11-30 · vereinbart zwischen Patrick und Claude (Chat)

## Ziel

Jede Aussage in der Dissertation und in der überarbeiteten Fassung von Paper A (ICLR-2027-Submission)
stützt sich auf **genau ein kanonisches, reproduzierbares Ergebnis in diesem Repo** und ist mit
**validierten Labels** belegt.

Vorgeschlagene Rahmung des Hauptbeitrags (noch mit Betreuer abzustimmen):
**„Wann kann man einem internen Monitor vertrauen?“** – eine empirisch geprüfte White-Box-Monitoringschicht
mit dokumentierten Gültigkeitsbedingungen: Verhalten vs. Provenienz, Post-Training (SFT↔RL),
Transfer auf neue Aufgaben und Agenten, Zeitpunkt der Erkennung, Mehrwert gegenüber billigen Baselines,
Intervention.

Die Arbeit deckt die ganze Kette ab: **Beobachten** (interne Signale) → **Vorhersagen** (riskante
Agenten-Aktionen aus Kontext, Entropie und Reasoning-Dynamik) → **Eingreifen** (Steering und
AI-Control-Protokolle, ausgelöst durch den Monitor). Für jedes Glied wird gemessen, ob und unter
welchen Bedingungen es trägt.

## Stoppregel

Die Arbeit an den Ergebnissen endet, wenn in der Claim-Evidenz-Tabelle **kein Claim mehr „Offen“,
„Neu rechnen“ oder „Reparieren“** ist. Jeder Claim ist dann „Trägt“ oder bewusst gestrichen bzw. auf das
Belegte eingeschränkt.

Ein Claim ist beantwortet, wenn die Frage sauber beantwortet ist – **nicht**, wenn das Ergebnis positiv
ist. Ein sauberer Negativbefund schließt einen Claim.

## Phasen

| Phase | Fertig, wenn … |
|---|---|
| 1. Konsolidieren | Kanonischer Code mit Tests in `monitoring/`; DeepSeek-Korrektur der Altdaten als Brücke dokumentiert; `PROTOCOL.md` festgeschrieben (Status `frozen`) |
| 2. Clean-Room-Lauf | Alle in `PROTOCOL.md` festgelegten Läufe abgeschlossen, jeder mit Manifest; Ergebnisse unter `results/` |
| 3. Validieren | Feste Stichprobe von ≥ 2 Personen gelabelt, Übereinstimmung (κ) berichtet, Hauptkennzahlen mit Human-Labels neu gerechnet |
| 4. Schreiben | Tabellen und Abbildungen werden aus `results/` erzeugt; jede Zahl steht in `REGISTRY.csv` |

## Regel für neue Experimente

Ein Experiment wird nur gestartet, wenn es einen Claim in der Claim-Evidenz-Tabelle schließt.
Jeder Auftrag in `handoff/` nennt die Claim-IDs, die er bedient.

## Nicht Teil des Ziels

- neue Modellfamilien oder Umgebungen
- SHADE-Arena (Sabotage mit Nebenaufgabe, kein Reward Hacking; für 8B-Modelle zu lang)
- SWE-bench ohne Impossible-Variante (kein Reward-Hacking-Label)
- eine Vollmatrix aller Modelle × Update-Arten × Umgebungen

## Offen

- GPU-Budget (wird in Auftrag 002 aus den Logs ermittelt)
- Termine: Thesis-Abgabe, Zielkonferenz für Paper A
- Bestätigung der Rahmung durch den Betreuer
