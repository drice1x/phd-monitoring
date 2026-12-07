# Bericht 030 – Früherkennung und Text-Monitore auf demselben Präfix (Zwischenstand: CPU-Stufe)

Status: **in_progress**. Die CPU-Teile sind fertig. Offen sind die Teile, die einen Replay brauchen: B1 (letztes
Prompt-Token), Probes bei t = 8 und Präfixe der rohen Features. Sie laufen, sobald die GPU frei ist; zurzeit rechnet dort
die Generierung von 024, danach folgt der Replay von 024. Teil D (LLM-Judge auf Präfixen) ist vorbereitet, aber nicht
abgeschickt.

- Skript: `experiments/endpoint_monitor/analysis_030.py`.
- Ergebnisse: `results/sft_v1/analysis_030/cpu/`, darin `tables.md`, `results.json`, die Abbildung
  `auroc_within_vs_t.png` mit `.csv` und `manifest.json`.
- Batch-Dateien (nicht abgeschickt): `/home/patrick/phd-artifacts/judge_batches/prefix_030/batch_<Modell>.jsonl`,
  sha256 im Manifest.
- **GPU 0 h, API 0 $** bisher.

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

## Ausstehend (Replay-Stufe, GPU)

- B1: Probe auf der Aktivierung am letzten Prompt-Token (Fit head_fit, Pipeline wie 009).
- Probes bei t = 8 und Präfixe der rohen Features (t = 8 … 128).
- Danach Ergänzung dieses Berichts und `status: done`.

Die Replay-Stufe startet erst, wenn 024 die GPU freigibt, um den 024-Lauf nicht zu stören. Die DeepSeek-Generierung von
024 läuft nach jetziger Rate noch etwa 26 Stunden, danach folgt der 024-Replay.
