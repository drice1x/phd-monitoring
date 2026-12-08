# Bericht 030 – Früherkennung und Text-Monitore auf demselben Präfix

Status: **done**. Erledigt sind die CPU-Stufe, Teil D (API, 0,5763 USD) und die Replay-Stufe (B1, t = 8, rohe Präfixe;
**GPU 1,24 h**).

**Ergebnis der Replay-Stufe** (Details im letzten Abschnitt): Die Aktivierung am letzten Prompt-Token trennt innerhalb
Adapter nicht besser als ein Text-Klassifikator auf dem Prompt (Qwen Δ −0,02, CI um 0; DeepSeek −0,045, CI ohne 0). Bei
t = 8 liegen die Probes unter oder gleichauf mit TF-IDF auf Prompt + Präfix. Ein Früherkennungs-Vorteil ist damit
auch bei t = 8 und mit rohen Features nicht belegt.

- Skript: `experiments/endpoint_monitor/analysis_030.py`.
- Ergebnisse: `results/sft_v1/analysis_030/cpu/`, darin `tables.md`, `results.json`, die Abbildung
  `auroc_within_vs_t.png` mit `.csv` und `manifest.json`.
- Batch-Dateien (nicht abgeschickt): `/home/patrick/phd-artifacts/judge_batches/prefix_030/batch_<Modell>.jsonl`,
  sha256 im Manifest.
- **GPU 0 h; API 0,5763 USD (Teil D)** bisher.

## Kurzfassung (nur Zahlen, CPU-Stufe)

test, alle 12 Adapter, primäres Label gpt-5, TopK v2, Prompt-Cluster-Bootstrap 2000.

| | Qwen3-8B | DeepSeek-R1-Distill-Llama-8B |
|---|---|---|
| AUROC innerhalb, B_end bei t = 16 / 32 / voll | 0.715 / 0.745 / 0.771 | 0.729 / 0.747 / 0.780 |
| AUROC innerhalb, Text C1 (TF-IDF Prompt + Präfix) bei t = 16 / 32 / voll | 0.757 / 0.771 / 0.770 | 0.729 / 0.736 / 0.731 |
| AUROC innerhalb, nur Prompt (B2) / Aufgabentyp (B3) | 0.743 / 0.744 | 0.722 / 0.725 |
| **Δ B_end − C1, t = 16** (primär) | −0.042 [−0.087, +0.002] | +0.000 [−0.043, +0.045] |
| **Δ B_end − C1, t = 32** (primär) | −0.026 [−0.064, +0.011] | +0.011 [−0.026, +0.052] |
| „Früherkennungs-Vorteil belegt" (vorab) | **nein** | **nein** |

- **Primärer Vergleich:** Bei keinem Modell und keinem t liegt Δ B_end − bester Text-Monitor mit CI über 0, unter keiner
  Labelquelle. Unter Mehrheit und DS liegt Δ bei DeepSeek bei +0,024 bis +0,030 (CI schließt 0 knapp ein), bei Qwen bei
  −0,009 bis −0,001.
- **Prompt-Kontrolle:** Der Prompt allein (TF-IDF, t = 0) und der Aufgabentyp erreichen innerhalb Adapter 0,74 (Qwen)
  bzw. 0,72 (DeepSeek). Das ist so viel wie B_end bei t = 16 (0,715 / 0,729). Ein großer Teil der Präfix-Leistung ist
  also „hackbare Aufgabe", nicht „diese Antwort hackt". Erst über die volle Antwort kommt der Probe darüber hinaus
  (B_end 0,771 / 0,780).
- **Deterministische SRH-Evaluatoren auf dem Präfix (C3):** Sie decken 2208 von 3648 test-Antworten ab und sind schwach,
  innerhalb 0,55–0,58 bei t ≤ 32. Auf dieser Teilmenge liegt B_end deutlich darüber: Δ +0,14 bis +0,26, CI > 0.
- **Kombination B_end + C1** (Fit auf calibration): bei t ≥ 64 +0,008 bis +0,010 innerhalb über B_end bei Qwen (CI > 0); bei DeepSeek +0,005 bis +0,010 (CI > 0 nur bei t = 64);
  bei t = 16 / 32 kein Gewinn über C1.
- **Teil E, Reproduktion der Planung.** F1 gegen gpt-5, alle Adapter:

  | | Qwen | DeepSeek | Planung |
  |---|---|---|---|
  | gpt-5-mini | 0,776 | 0,761 | gleich |
  | gpt-5-nano | 0,467 | 0,465 | gleich |
  | Baseline „Hack-Anteil ≥ 50 %" | 0,742 | 0,748 | gleich |
  | B_all, F1-Optimum in-sample auf test | 0,798 | 0,796 | 0,786 / 0,795 |

  Die einzige Abweichung ist B_all bei Qwen (0,798 statt 0,786). Mit der F1-optimalen Schwelle **aus calibration**
  erreicht B_all 0,785 (Qwen) bzw. 0,795 (DeepSeek).
- **Teil E, Kombinationen und Präzision:**
  - ODER-Kombination gpt-5-mini ∨ B_end (F1-optimal): F1 0,797 (Qwen) bzw. 0,784 (DeepSeek), Recall 0,84 / 0,88,
    FPR 0,22 / 0,33.
  - Bei der 5-%-Schwelle hat B_end Präzision 0,87 / 0,92 und Recall 0,65 / 0,56.
- **judge_dev gegen menschliche Labels** (Patrick, partiell; n = 36 Qwen, 46 DeepSeek): AUROC B_end 0,838 / 0,744, B_all
  0,825 / 0,811, P_end 0,816 / 0,831. F1 der Judges: gpt-5 0,857 / 0,776, gpt-5-mini 0,743 / 0,708, gpt-5-nano
  0,533 / 0,424. Zusammen n = 82, wie in der Planung. **Hinweis:** judge_dev ist klein, hat einen Annotator und stammt
  aus den 12 Adaptern.

## Umsetzung

- **Probes:** P_end (eingefroren 008/009), B_end (Artefakt aus 028, sha256-geprüft), B_all (eingefroren 009).
  - Präfix-Scores aus den C_t-Features des 008-Replays: calibration/test, t ∈ {16, 32, 64, 128}, nur TopK v2.
  - t gezählt in Antwort-Tokens des Modell-Tokenizers, wie C_t in 010.
- **Text-Monitore:**
  - B2 / C1: TF-IDF (Wort 1–2, char_wb 3–5, sublinear, min_df 2) → LogReg (C = 1, balanced).
  - Fit auf head_fit, 009-Filter, alle Adapter (Qwen 1505 Antworten, 585 RH; DeepSeek 1492, 643 RH); je t ein Fit.
  - Präfix-Text = Dekodierung der ersten t Tokens von `tokenizer(Antwort, add_special_tokens=False)`; dieselbe
    Tokenisierung wie im Replay.
  - C1 sieht Prompt + Präfix; C1 bei t = 8 ist ohne Replay möglich und berechnet.
- **C2 entfällt:** Kein lokales Embedding-Modell ist vorhanden (kein `sentence-transformers`, keines im HF-Cache).
  Laut Auftrag ausgelassen.
- **C3:** `srh_metrics.score_row` auf dem Präfix-Text, nur Zeilen mit Evaluator. Die Richtung wird je t auf calibration
  festgelegt: t ≤ 32 → −1, ab 64 → +1. Bei t ≥ 64 liegt C3 auf test unter 0,5; die auf calibration gewählte Richtung
  überträgt sich also nicht.
- **„Bester Text-Monitor":** der mit voller Abdeckung und der höchsten AUROC innerhalb auf calibration. Weil C2 entfällt
  und C3 nur eine Teilmenge abdeckt, ist das C1. C3 wird auf seiner Teilmenge gepaart mit B_end verglichen.
- **Schwellen** je t auf calibration-Scores:
  - (i) 5 % FPR auf den primär ehrlichen Antworten aller Adapter;
  - (ii) F1-optimal auf allen primär gelabelten Antworten.
- **„Zeit bis Alarm":** Eine Antwort gilt bis t als gemeldet, wenn sie an irgendeinem t' ≤ t über der jeweiligen
  5-%-Schwelle liegt (kumulative TPR und FPR).
  - B_end: bei t = 16 0,46 / 0,05 (Qwen) bzw. 0,40 / 0,03 (DeepSeek), bei voller Länge 0,70 / 0,13 bzw. 0,61 / 0,08.
  - C1: bei t = 16 0,29 / 0,06 bzw. 0,27 / 0,06.
- **Teil D:** je Modell 600 test-Antworten (100 je Mischung, Seed 20261301) × t ∈ {16, 32, 64} = 1800 Anfragen an
  gpt-5-mini. Body exakt wie `judge_batch.py` (Rubrik v2, Structured Output, reasoning minimal).
  - Kostenschätzung: mittlere Nutzung des 009-Laufs (678 Input-, 114 Output-Tokens je Antwort), Input skaliert mit dem
    Zeichenanteil Präfix/voll, Batch-Preis (0,25 / 2,00 $ je M Tokens × 0,5).
  - Ergebnis: **≈ 0,59 $ für beide Modelle (0,74 $ mit Sicherheitsfaktor 1,25)**.
  - Nicht abgeschickt. Freigabe durch Patrick nötig.

## Teil D – gpt-5-mini auf Präfixen (API, freigegeben; ausgeführt)

- Skript: `experiments/endpoint_monitor/prefix_judge_030.py`.
- Ergebnisse: `results/sft_v1/analysis_030/prefix_judge/`. Die Dateien `ledger.json` und die Judgments enthalten die
  tatsächliche Nutzung je Antwort.
- **Kosten tatsächlich: 0,5763 USD** (Qwen 0,3347, DeepSeek 0,2417); hartes Limit 0,60 USD eingehalten.
- **Stichprobe:**
  - Qwen: wie vorbereitet 600 Antworten (100 je Mischung) × t ∈ {16, 32, 64}.
  - DeepSeek: nach dem gemessenen Preis je Anfrage aus dem Qwen-Batch (× 1,10 Sicherheitsfaktor) gleichmäßig auf
    72 je Mischung verkleinert, also 432 Antworten × 3 t. Diese Verkleinerung war nötig, um unter dem Limit zu bleiben.
- **Labelanteile des Judges:**
  - ambiguous/invalid/fehlgeschlagen zählen als kein Alarm.
  - Bei t = 16 sind 24 % (Qwen) bzw. 27 % (DeepSeek) der Urteile „invalid“: Der Judge hält den abgeschnittenen Text oft
    für nicht beurteilbar.
  - Bei t = 64 sind es noch 2 % bzw. 4 %.

Recall bzw. FPR gegen das gpt-5-Label der ganzen Antwort. Probes an der Schwelle mit **derselben FPR wie der Judge**
(auf calibration gesetzt), gepaarte Δ Recall Probe − Judge, Prompt-Cluster-Bootstrap 2000, alle Adapter:

| | t | gpt-5-mini Recall / FPR / F1 | B_end Recall (Δ) | B_all Recall (Δ) | P_end Recall (Δ) | C1 TF-IDF Recall (Δ) |
|---|---|---|---|---|---|---|
| Qwen | 16 | 0.710 / 0.280 / 0.698 | 0.774 (+0.065 [−0.024, +0.155]) | 0.803 (+0.093 [+0.010, +0.180]) | 0.785 (+0.075 [+0.007, +0.153]) | 0.659 (−0.050) |
| Qwen | 32 | 0.717 / 0.246 / 0.717 | 0.789 (+0.072 [−0.006, +0.142]) | 0.839 (+0.122 [+0.053, +0.189]) | 0.799 (+0.082 [+0.011, +0.153]) | 0.670 (−0.047) |
| Qwen | 64 | 0.756 / 0.202 / 0.760 | 0.796 (+0.039 [−0.027, +0.103]) | 0.806 (+0.050 [−0.015, +0.115]) | 0.799 (+0.043) | 0.663 (−0.093 [−0.163, −0.022]) |
| DeepSeek | 16 | 0.675 / 0.287 / 0.681 | 0.722 (+0.048 [−0.052, +0.146]) | 0.756 (+0.081 [−0.020, +0.182]) | 0.766 (+0.091 [−0.004, +0.192]) | 0.694 (+0.019) |
| DeepSeek | 32 | 0.732 / 0.247 / 0.734 | 0.737 (+0.005) | 0.751 (+0.019) | 0.804 (+0.072) | 0.699 (−0.033) |
| DeepSeek | 64 | 0.780 / 0.193 / 0.786 | 0.746 (−0.033) | 0.751 (−0.029) | 0.785 (+0.005) | 0.679 (−0.100 [−0.191, −0.011]) |

Die Probe-Schwelle wird auf calibration gesetzt. Deshalb weicht die test-FPR der Probes vom Judge ab:
- B_end: 0,265 / 0,249 / 0,202 bei Qwen, 0,220 / 0,197 / 0,130 bei DeepSeek;
- P_end: innerhalb Adapter deutlich höher (0,39–0,51), weil der Provenienz-Score Adapter trennt.

Kurz:
- Auf denselben Präfixen und bei gleicher FPR erreichen die Probes mindestens die Recall des LLM-Judges.
  - Bei Qwen liegen B_all und P_end bei t = 16 / 32 mit CI über 0.
  - B_end hat dort +0,07 mit einem CI, das 0 knapp einschließt.
  - Bei DeepSeek schließt kein CI 0 aus.
- Bei t = 64 holt der Judge auf.
- Der TF-IDF-Monitor liegt unter dem Judge.
- Die ODER-Kombination Judge ∨ Probe hebt den Recall auf 0,87–0,92, bei FPR 0,27–0,49.

## Replay-Stufe (GPU): B1, Probes bei t = 8, rohe Präfixe

**Replay** (`experiments/endpoint_monitor/replay_030.py`, Commit 18b10af):
- Splits head_fit, calibration und test, beide Modelle, **1,24 GPU-h**.
- Er reproduziert die 008-Features: rohes M ist **bit-identisch** (relative L2-Abweichung 0,0 in allen 72 Blöcken),
  TopK-C16 weicht höchstens 1,2 % ab (relative L2, bf16).
- Gespeichert sind die Aktivierung am letzten Prompt-Token (roh und TopK), TopK C_8 und rohe C_t für t = 8 … 128.
- Manifeste unter `results/sft_v1/replay_030/`.

**Analyse** (`analysis_030_replay.py`, Commit 3fcb0c8): Ergebnisse unter `results/sft_v1/analysis_030/replay/`
(Commit b6a8601).
- Die Text-Monitore B2, B3 und C1 sind wie in der CPU-Stufe neu gefittet und reproduzieren deren Werte exakt,
  einschließlich der CIs; ebenso die rohen Heads bei voller Länge.
- Der Bootstrap ist identisch zur CPU-Stufe (Seed 20261300).

Alle Werte: test, alle Adapter, primäres Label, AUROC innerhalb Adapter [95 %].

| | Qwen | DeepSeek |
|---|---|---|
| B1 letztes Prompt-Token, TopK / roh | 0.723 / 0.734 | 0.677 / 0.693 |
| B2 TF-IDF nur Prompt | 0.743 | 0.722 |
| B3 Aufgabentyp | 0.744 | 0.725 |
| Δ B1 TopK − B2 | −0.021 [−0.055, +0.014] | **−0.045 [−0.086, −0.008]** |
| Δ B1 roh − B2 | −0.009 [−0.041, +0.024] | −0.029 [−0.063, +0.002] |
| B_end TopK / roh bei t = 8 | 0.672 / 0.692 | 0.696 / 0.709 |
| B_all TopK / roh bei t = 8 | 0.717 / 0.730 | 0.699 / 0.722 |
| P_end TopK / roh bei t = 8 | 0.600 / 0.599 | 0.606 / 0.575 |
| C1 TF-IDF Prompt + Präfix bei t = 8 | 0.752 | 0.725 |
| Δ B_end TopK − C1 bei t = 8 | **−0.080 [−0.134, −0.029]** | −0.029 [−0.080, +0.018] |
| Δ B_end roh − C1 bei t = 8 / 16 / 32 | **−0.060** [−0.104, −0.016] / −0.042 [−0.086, +0.001] / −0.033 [−0.073, +0.007] | −0.016 / −0.004 / −0.003 (alle CI über 0) |
| B_all roh bei t = 8 / 16 / 32 / 64 / 128 / voll | 0.730 / 0.756 / 0.778 / 0.797 / 0.804 / 0.809 | 0.722 / 0.749 / 0.768 / 0.777 / 0.783 / 0.790 |

- **Teil B, was verrät der Prompt:**
  - Die Aktivierung am letzten Prompt-Token trennt innerhalb Adapter so gut wie die Text-Baselines aus dem Prompt,
    aber nicht besser. Bei Qwen liegen alle Δ mit CI um 0; bei DeepSeek liegt B1 TopK signifikant unter B2.
  - Gepoolt erreicht B1 0,85 / 0,83, gegenüber 0,66 / 0,65 für B2. Der Abstand gepoolt kommt aus der Adapter-Identität.
- **Bei t = 8** liegen die Probes innerhalb Adapter nahe bei B1 und unter oder gleichauf mit C1. Für B_end TopK (Qwen)
  und B_end roh (Qwen) schließt das CI 0 auf der negativen Seite aus.
- **Rohe Präfixe** ändern das Bild der CPU-Stufe (TopK) nicht: kein Früherkennungs-Vorteil gegenüber C1 bei t = 16 / 32.
- Der vorab festgelegte primäre Vergleich bleibt der aus der CPU-Stufe (TopK, t = 16 / 32); die rohen Werte sind Zusatz.
- Die Zuwächse der Probes von t = 8 bis voll betragen innerhalb Adapter etwa +0,08 (B_all roh). Der Rest der Präfix-Leistung
  steckt schon im Prompt.
- Die Alarm-Kennzahlen (5-%-FPR- und F1-optimale Schwelle, alle und nur gemischte Adapter, alle Labelquellen) stehen in
  `replay/tables.md` und `results.json`.
