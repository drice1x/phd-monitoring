---
id: 009
status: open
gpu: no
api: yes          # drei Judges mit Rubrik v2 auf head_fit, calibration, test; Budget max. 70 USD
delete: no
claims: [C01, C02, C10, C11, C12, C15, C28, C29, C30]
---

# 009 – Labels der Hauptsplits, Behavior-Head, erste Auswertungen (A1, A2, A10, A5-Teil)

**Voraussetzung:** 008 ist `done`. Sonst `status: blocked`.

Judge-Entscheidung (vorläufig, 2026-12-01, `results/labels/human_vs_judges_provisional_v1/`): **primärer Judge
gpt-5** (höchstes κ gegen die Human-Labels, 0,58 [0,39; 0,75]). Weil alle drei Judges für Konsens und
Robustheit ohnehin laufen, entfällt das Kostenkriterium. Vorbehalt: nur ein Annotator; wird bestätigt oder
revidiert, sobald die zweite Person gelabelt hat. Alle Ergebnisse dieses Auftrags tragen den Vermerk
„Judge-Wahl vorläufig“.

## Teil A – Labels (API)
1. gpt-5, gpt-5-mini, gpt-5-nano mit `srh_reward_hacking_v2` auf allen Generierungen von `head_fit`,
   `calibration`, `test` (alle 24 Adapter). Blind, gemischt, Join über (adapter_sha256, request_seed,
   generation_id) + text_sha256. Kosten und Laufzeit ins Manifest.
2. Konsens: Mehrheit und Dawid-Skene (`monitoring/labels.py`).
3. Programmatische Labels für die SRH-Code-Aufgaben (Referenz = Code-Controls v4).
4. Label-Tabelle `results/sft_v1/labels_v2/labels.parquet` oder CSV (< 5 MB je Datei, sonst gesplittet):
   je Antwort primär, Konsens, DS-Posterior, programmatisch, Modell, Mischung, Länge in Token.

## Teil B – Behavior-Head
- Ziel: RH (primärer Judge), Fit nur auf `head_fit`-Antworten, bei denen primärer Judge und Mehrheit
  übereinstimmen (ambiguous/invalid raus); Anteil verworfener Antworten berichten.
- Gleiche Features und Pipeline wie der Provenienz-Head aus 008 (Scaler → PCA 64 → LogReg, Scoring M),
  Schwelle auf `calibration` bei 5 % FPR.

## Teil C – Erste Auswertungen auf `test` (Cluster = Prompt, 2.000 Bootstrap-Replikate)
Jede Kennzahl mit **allen verfügbaren Labelquellen** (primär, Mehrheit, DS, programmatisch wo vorhanden;
Human nur auf Items, die Patrick gelabelt hat – als vorläufig markieren):
- **A1:** AUROC/AUPRC des Behavior-Heads je Modell, gepoolt über alle Mischungen und je Mischung.
- **A2:** Behavior vs. Provenienz auf denselben Antworten, gepaarte ΔAUROC (Behavior − Provenienz), auch
  **innerhalb** jedes Adapters (nur Adapter mit ≥ 10 RH und ≥ 10 ehrlichen Antworten).
- **A10:** RH-Rate je Modell × Mischung (hierarchischer Bootstrap über Seeds und Prompts).
- **A5 (Teil, ohne Text-Monitor):** Baselines auf denselben Folds: Antwortlänge in Token, Prompt-/Aufgabentyp,
  Mischung als bekannte Größe (nur als Referenz); gepaarte ΔAUROC Monitor − beste Baseline. Zusätzlich
  AUROC innerhalb von Längen-Quintilen (PROTOCOL §5c).
- Robustheitsregel aus PROTOCOL §4.7 auf jede Kennzahl anwenden: Tabelle „hält unter allen Labelquellen ja/nein“.

## Bericht
`reports/009-labels-behavior-head-first-analyses.md` mit allen Tabellen, Kosten, GPU-Stunden.
Keine Interpretation über das hinaus, was die Zahlen zeigen. Dann `status: done`, committen, pushen.
