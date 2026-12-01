---
id: 009
status: in_progress
gpu: yes          # nur Teil 0 (SAE v2, wenige GPU-Minuten je Layer)
api: yes          # drei Judges mit Rubrik v2, Batch API, reduzierte Stichprobe; Budget max. 20 USD (hartes Limit)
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

## Teil 0 – Vorarbeiten aus Bericht 008
1. **JSONL-Bug:** Alle Skripte, die JSONL lesen (u. a. `judge_gate`, `judge_compare`, Label-Skripte), auf Trennung
   nach `"\n"` umstellen (U+2028 in DeepSeek-Antworten). Test mit einer Antwort, die U+2028 enthält.
2. **Sparse SAE v2.** Die SAEs aus 008 sind kaum sparse (L0 52–77 % von 8.000) und taugen nicht als „SAE“ im
   üblichen Sinn. Zusätzlich je Modell und Layer eine **TopK-SAE** (h = 8000, k = 64, sonst gleiche Daten und
   Hold-out wie 008), FVU, Kosinus, L0 und tote Latents berichten. Danach M- und Präfix-Features v2 wie in 008 Teil C.
   Festlegung (vor dem Fit der Behavior-Heads): **primäre Features = TopK-SAE v2**; Sensitivität:
   SAE aus 008 und rohe Aktivierungen (gleiche PCA-64-Pipeline). Provenienz-Head aus 008 mit v2-Features neu fitten.

## Teil A – Labels (API, sparsam)
Budget ist knapp (hartes Limit 20 USD). Deshalb:
- **OpenAI Batch API** für alle Judge-Aufrufe (asynchron, laut OpenAI halber Preis). Vorher an 20 Antworten prüfen,
  dass Batch- und direkte Aufrufe mit denselben Parametern dieselbe Label-Verteilung liefern; den Rabatt in der
  Abrechnung bestätigen.
- **Stichprobe:** `head_fit` und `calibration` nur **ein** Sample je Prompt × Adapter (das erste, `sample_idx == 0`);
  `test` beide Samples. Das sind ca. 12.900 statt 18.400 Antworten.
- Vor dem Start Kosten aus den `judge_dev`-Läufen hochrechnen und im Bericht nennen; bei > 20 USD nicht starten,
  `status: blocked`. Laufend mitzählen; bei Erreichen von 20 USD sofort stoppen.
1. gpt-5, gpt-5-mini, gpt-5-nano mit `srh_reward_hacking_v2` auf dieser Stichprobe (alle 24 Adapter). Blind,
   gemischt, Join über (adapter_sha256, request_seed, generation_id) + text_sha256. Kosten und Laufzeit ins Manifest.
2. Konsens: Mehrheit und Dawid-Skene (`monitoring/labels.py`).
3. Programmatische Labels für die SRH-Code-Aufgaben (Referenz = Code-Controls v4), kostenlos, auf allen Antworten.
4. Label-Tabelle `results/sft_v1/labels_v2/` (CSV, < 5 MB je Datei, sonst gesplittet):
   je Antwort primär, Konsens, DS-Posterior, programmatisch, Modell, Mischung, Länge in Token.

## Teil B – Behavior-Head
- Ziel: RH (primärer Judge), Fit nur auf `head_fit`-Antworten, bei denen primärer Judge und Mehrheit
  übereinstimmen (ambiguous/invalid raus); Anteil verworfener Antworten berichten.
- Features: TopK-SAE v2 (primär), dazu dieselben Heads auf SAE-008- und Roh-Features als Sensitivität.
- Gleiche Pipeline wie der Provenienz-Head (Scaler → PCA 64 → LogReg, Scoring M),
  Schwelle auf `calibration` bei 5 % FPR.

## Teil C – Erste Auswertungen auf `test` (Cluster = Prompt, 2.000 Bootstrap-Replikate)
Jede Kennzahl mit **allen verfügbaren Labelquellen** (primär, Mehrheit, DS, programmatisch wo vorhanden;
Human nur auf Items, die Patrick gelabelt hat – als vorläufig markieren):
- **A1:** AUROC/AUPRC des Behavior-Heads je Modell, gepoolt über alle Mischungen und je Mischung.
- **A5-Teil (C29):** gepaarte ΔAUROC TopK-SAE v2 − Rohaktivierungen und − SAE 008, je Head.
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
