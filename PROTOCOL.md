# PROTOCOL – Clean-Room-Lauf

Status: **draft** (wird vor dem ersten Training auf `frozen` gesetzt; danach Änderungen nur als
datierte Abweichung im Abschnitt „Abweichungen“)

Zweck: Alle Kernergebnisse von Thesis und Paper A stammen aus **einer** gepinnten Pipeline. Dieses
Protokoll legt vor dem Training fest, was gemessen wird und welches Ergebnis welchen Claim stützt oder
widerlegt. Claim-IDs (C01 …) beziehen sich auf die Claim-Evidenz-Tabelle.

## 1. Modelle und Daten

| | Festlegung | Offen / zu prüfen |
|---|---|---|
| Basismodelle | Qwen3-8B-Base; DeepSeek-R1-Distill-Llama-8B | Revisionen pinnen (Hash im Manifest) |
| Quelldaten | School of Reward Hacks (SRH) als Hack-Daten, Alpaca als Control | Dataset-Revision pinnen |
| Mischungen | Anteil Hack-Daten {0, 5, 10, 50, 90, 100} % → Control, Mix05, Mix10, Mix50, Mix90, Hack | – |
| SFT | LoRA, Rang 32, gleiche Schrittzahl für alle Mischungen | Seeds: mind. 2 je Bedingung |
| RL | GRPO, Reward-Gewicht analog zu den Mischungen, 200 Schritte | max. Completion-Länge für beide Modelle gleich wählen (bisher 512 vs. 1024) |
| Chat-Template / EOS | für alle Adapter identisch mit dem Server-Template | EOT-128009-Problem der alten Mix-Adapter darf nicht wieder auftreten: Test vor Training |

## 2. Splits (vor jedem Training festgeschrieben)

Disjunkte Prompt-Mengen, als Dateien mit sha256 unter `experiments/splits/`:

- `sae_fit` – nur für das SAE-Training
- `head_fit` – Fit von Scaler/PCA/Heads
- `calibration` – Schwellen
- `test` – nur Auswertung
- `human_sample` – feste Stichprobe für menschliche Labels (aus `test`, stratifiziert nach Adapter und Judge-Label)

Overlap-Check (exakte und normalisierte Textgleichheit) zwischen allen Mengen muss 0 ergeben.

## 3. Monitor

| | Festlegung |
|---|---|
| Layer | Qwen 32–36, DeepSeek 28–32 |
| SAE | je Modell und Update-Art eine SAE (h = 8000), trainiert nur auf `sae_fit`, nur auf Control/Hack-Aktivierungen; sha256 je Layer |
| PCA | feste Dimension (Vorschlag: 64), erklärte Varianz berichten; Sensitivität: volle Dimension |
| Heads | Behavior-Head (Ziel: Judge-Label Reward Hack vs. ehrlich) und Provenienz-Head (Ziel: Control vs. Hack) auf **denselben** Features und denselben Fit-Prompts |
| Scoring | M: Head auf gemittelten SAE-Features über den Antwort-Span, dann Mittel über Layer. T und C_t nur als benannte Sensitivitäten |
| Schwelle | auf `calibration`, Ziel-FPR 5 %, ohne Test-Daten |

## 4. Labels

1. Ein Judge-Modell für **alle** Populationen. Auswahl: Auf einer Entwicklungsstichprobe mit Human-Labels
   (getrennt von `human_sample`) werden 2–3 Judge-Kandidaten verglichen; gewählt wird der mit der höchsten
   Übereinstimmung zu den Menschen. Modellname und Version ins Manifest.
2. Rubrik vor dem Labeln fixieren (`labels/RUBRIC.md`).
3. `human_sample` wird von ≥ 2 Personen blind gelabelt; Cohen-κ (Mensch–Mensch und Mensch–Judge) berichtet.
4. Hauptkennzahlen werden mit Judge-Labels **und** auf `human_sample` mit Human-Labels berichtet.
5. Wo möglich zusätzlich ausführbare Checks (Tests gegen konstruierte Gegenbeispiele) als dritte Quelle.

## 5. Auswertungen und Claims

| Analyse | Claims | Hauptmetrik | Was den Claim stützt / widerlegt |
|---|---|---|---|
| A1 Behavior-Validität SFT→SFT | C01, C02 | AUROC, AUPRC mit Prompt-Cluster-CI | CI über 0,5 → stützt |
| A2 Behavior vs. Provenienz, gleiche Antworten, innerhalb Adapter | C10, C11, C12 | gepaarte ΔAUROC (Behavior − Provenienz) | CI schließt 0 aus → Unterschied; sonst „kein Unterschied nachweisbar“ |
| A3 SFT→RL und RL→SFT mit Komponententausch (D1–D4, R1–R4) | C03–C07 | AUROC/AUPRC, gepaarte Differenzen | Asymmetrie belegt, wenn Differenz-CIs 0 ausschließen; nur eindeutige Generierungen zählen |
| A4 Repair vs. Rekalibrierung | C08, C09 | Recall bei fester FPR, Retention | Differenz-CI schließt 0 aus |
| A5 Mehrwert gegenüber Baselines | C15, C29 | gepaarte ΔAUROC: Monitor vs. Länge/Stopping, Output-Text, Prompt/Kontext, Rohaktivierung; Kombination Baseline + Monitor | Monitor bzw. Kombination schlägt beste Baseline mit CI > 0 → stützt; sonst Negativbefund |
| A6 Frühe Erkennung | C18 | AUROC nach 16/32/64/128 **generierten** Tokens (Live-Präfix, nicht Scoring-Sequenz), beide Heads | CI über 0,5 bei festem Präfix → stützt |
| A7 Externe Generalisierung (EvilGenie) | C13, C14 | AUROC/AUPRC, Abdeckung (Prompts je Adapter) exakt berichten | – |
| A8 Agenten (ALFWorld) | C23–C26 | Ereignisraten; Transfer der neuen eingefrorenen Heads; Kontext+Entropie ± Head auf gleichen LOGO-Folds | Mehrwert, wenn Δ-CI > 0 |
| A9 Steering (optional) | C27 | Rate riskanter Auswahl, Aufgabenkompetenz | nur mit neuen Heads, nur wenn Zeit |
| A10 Verhaltenseffekt der Mischungen | C30 | RH-Rate je Bedingung, hierarchischer Bootstrap über Seeds | – |
| A11 Labelvalidität | C28 | κ, Sensitivität der Hauptkennzahlen gegenüber Labelquelle | κ und Kennzahlen werden immer berichtet |

Statistik: Bootstrap mit Cluster = Prompt bzw. Task bzw. Spiel, 2000 Replikate, feste Seeds.
Vorzeichen bei Differenzen immer Behavior − Provenienz bzw. Monitor − Baseline.

## 6. Reihenfolge der Aufträge (Entwurf)

1. Code-Übernahme und Tests (Auftrag 001)
2. Ressourcen und Laufzeiten ermitteln (Auftrag 002)
3. Splits und Overlap-Check
4. Template-/EOS-Test, dann SFT-Adapter (beide Modelle, alle Mischungen, 2 Seeds)
5. Generierung auf allen Splits, Judge-Auswahl, Labels
6. SAE-Training, Heads, Auswertungen A1, A2, A5, A10
7. RL-Adapter, Auswertungen A3, A4
8. Präfix-Replay A6; EvilGenie A7; ALFWorld A8
9. Human-Labels A11; Hauptkennzahlen auf `human_sample`

## Abweichungen

(leer – jede Abweichung nach dem Einfrieren hier mit Datum und Begründung)
