---
id: 020
status: in_progress
gpu: yes          # nur Teil C (Token-Replay auf SRH); kein Stundenlimit, GPU-h berichten
api: no
delete: no
claims: [C01, C02, C33, C36]
---

# 020 – Gibt es eine gemeinsame „Reward-Hacking-Richtung“? Transfer zwischen SRH-Hack-Typen

Grundlage: Bericht 019. Die SRH-Behavior-Richtung steht auf LCB fast senkrecht zur LCB-Hack-Richtung
(Kosinus 0,06 / 0,11), ein Nachfit mit ~20 LCB-Aufgaben stellt bei Qwen ein Behavior-Signal her. Hypothese:
**Reward Hacking ist in den Aktivierungen kein einzelnes lineares Konzept, sondern typ-spezifisch.** Das lässt sich
*innerhalb* von SRH testen, ohne Domänenwechsel (gleiche Adapter, gleiches Format), mit den vorhandenen Features.
Kein Modelltraining, keine API.

Daten: SRH-Features (M, TopK v2 und roh) und primäre Labels aus 008/009 auf calibration + test, beide Modelle.
Hack-Typ = Metrik-Familie aus 014 (`experiments/grpo/srh_metrics.py`, Familienregel auf `evaluation_metric`;
`unit_tests` und `llm_judge` sind eigene Familien). Familien mit < 30 RH oder < 30 ehrlichen Antworten im
jeweiligen Split zu „sonstige“ zusammenfassen; Zuordnung im Bericht.

## Primäre Kennzahl (vorab festgelegt)
AUROC **innerhalb Adapter** (wie 019) auf der Ziel-Familie im test-Split, Prompt-Cluster-Bootstrap 2000.
Daneben gepoolte AUROC, Δ gegenüber der Baseline Mischung, Behavior vs. Provenienz.

## Teil A – Transfermatrix zwischen Familien (CPU)
- Für jede Familie f: Behavior-Head (Pipeline wie 009, PCA 64, LogReg, Mittel über Layer) **nur auf calibration-
  Antworten aller anderen Familien** fitten (leave-one-family-out), auf test-Antworten von f auswerten.
- Vergleich: (i) LOFO-Head, (ii) In-Familie-Head (nur auf f in calibration gefittet, wo n reicht; sonst „–“),
  (iii) eingefrorener 009-Head (sah alle Familien). Gleiches für Provenienz.
- Zusätzlich die volle Matrix Familie → Familie (Head auf Familie g, Test auf f), soweit n reicht.
- **Interpretation vorab festgelegt:** Liegt die LOFO-AUROC innerhalb Adapter im Mittel über die Familien höchstens
  0,05 unter dem eingefrorenen Head, spricht das für eine gemeinsame Richtung; liegt sie nahe 0,5 bzw. unter der
  Mischungs-Baseline, für typ-spezifische Signale. Dazwischen: berichten, nicht deuten.

## Teil B – Richtungen (CPU)
- Je Familie eine Hack-Richtung (Differenz der Mittelwerte RH − ehrlich **innerhalb** Adapter, gemittelt), Features
  standardisiert mit SRH-calibration-Statistik, vor PCA.
- Kosinus-Matrix der Familien-Richtungen untereinander, mit der Provenienz-Richtung, mit der Mischungsrichtung und mit
  der LCB-Hack-Richtung aus 019. Stabilität je Richtung über zwei zufällige Prompt-Hälften (wie 019).
- Erste Hauptkomponente der Familien-Richtungen: Anteil erklärter Varianz (wie „gemeinsam“ sind sie?).

## Teil C – Aggregation auf SRH (GPU-Replay, dann CPU), schließt C33
- Token-Replay der SRH-test-Antworten (wie 019 Teil C; SRH-Generierungen aus 006 haben keine Token-IDs → kanonische
  Re-Tokenisierung, Anteil `retok_count_match` berichten).
- Aggregationen mean, max, top10, last64 auf **Logit-Ebene** (Variante `part_c_logit` aus 019; die Sigmoid-Sättigung
  ist damit vorab ausgeschlossen), eingefrorene 009-Heads.
- **Gepaarte Δ gegenüber mean mit CI**, auf SRH-test **und** LCB-eval (019-Daten). Kriterium C33 aus PROTOCOL:
  eine Aggregation schlägt mean mit CI > 0.
- Für DeepSeek zusätzlich: Score nur über den `<think>`-Teil vs. nur über den Teil nach `</think>`, auf SRH-test und
  LCB-eval (wo liegt das Signal?).

## Bericht
`reports/020-srh-family-transfer.md`, Kurzfassung oben nur aus den Zahlen, Ergebnisse unter
`results/family_transfer/v1/` mit Manifest. `status: done`, committen, pushen.
