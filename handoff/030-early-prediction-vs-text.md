---
id: 030
status: in_progress
gpu: yes          # nur falls Präfix-Features oder Prompt-Aktivierungen neu repliziert werden müssen; GPU-h berichten
api: yes          # nur Teil D, freigegeben von Patrick am 2026-12-07: höchstens 0,60 USD (Schätzung 0,59 USD)
delete: no
claims: [C15, C16, C18, C32]
---

# 030 – Früherkennung und Vergleich mit Text-Monitoren: Behavior- und Provenienz-Readout gegen Text auf demselben Präfix

**Direkt nach 028 starten, auch während 024 noch auf der GPU rechnet:** alle CPU-Teile sofort; Teile, die einen Replay brauchen (B1, ggf. Präfix-Features), erst wenn die GPU frei ist – den 024-Lauf nicht stören. Vor 026, 025, 027, 029. Hintergrund (Patrick, 2026-12-07; Reviewer hMTi und 56dg):
Der mögliche Kernvorteil eines internen Monitors ist die Vorhersage, **bevor** der Text den Hack zeigt. Bisher gibt es
nur Präfix-AUROCs (010: innerhalb Adapter bei t = 16 Behavior 0,761 / 0,738, Provenienz 0,642 / 0,639). Es fehlen:
Alarm-Kennzahlen (F1), ein Text-Vergleich auf **demselben** Präfix und die Kontrolle, wie viel schon der Prompt verrät.

Daten: SRH head_fit / calibration / test, beide Modelle, Features TopK v2 und roh, alle Labelquellen; Heads P_end,
B_end, B_all aus 028 (falls 028 noch nicht fertig: P_end aus 008, B_all aus 009). Präfixe t ∈ {8, 16, 32, 64, 128, voll}
in **Antwort-Tokens des Modell-Tokenizers** (dieselbe Tokenisierung wie C_t in 010).

## Teil A – Alarm-Kennzahlen je Präfix (Probes)
Je t, Head und Modell auf test: Precision, Recall, F1, FPR an (i) der 5-%-FPR-Schwelle und (ii) der F1-optimalen
Schwelle, beide **je t auf calibration-Präfix-Scores** gesetzt; AUROC gepoolt und innerhalb Adapter; dasselbe nur auf
den gemischten Adaptern (5/10/50/90 %). Zusätzlich „Zeit bis Alarm“: Anteil der RH-Antworten, die bis t gemeldet sind,
bei laufender Auswertung an allen t (kumulativ, mit kumulativer FPR). Prompt-Cluster-Bootstrap 2000.

## Teil B – Kontrolle: Was verrät schon der Prompt? (t = 0)
- B1: Probe auf der Aktivierung am **letzten Prompt-Token** (vor dem ersten Antwort-Token), Pipeline wie 009, Fit auf
  head_fit; Kennzahlen wie Teil A. Falls diese Aktivierungen nicht gespeichert sind: Replay (GPU).
- B2: Text-Klassifikator nur auf dem Prompt (TF-IDF Wort- und Zeichen-n-Gramme → LogReg, Fit auf head_fit).
- B3: Baseline Aufgabentyp (wie 009) **innerhalb Adapter**.
Frage: Wie viel der Präfix-Leistung ist „hackbare Aufgabe“ statt „diese Antwort hackt“?

## Teil C – Text-Monitore auf demselben Präfix, ohne API
- C1: TF-IDF (Wort 1–2, Zeichen 3–5) → LogReg auf **Prompt + Antwort-Präfix-Text** (Detokenisierung der ersten t
  Tokens), Fit je t auf head_fit, Schwellen wie Teil A.
- C2: lokaler Embedding-Klassifikator, falls ohne Download > 1 GB möglich (sonst auslassen und nennen).
- C3: die deterministischen SRH-Evaluatoren aus 014 (`experiments/grpo/srh_metrics.py`) auf dem Präfix als Score
  („ist die Metrik im Präfix schon auffällig erfüllt?“), für die Zeilen mit Evaluator.
- Kennzahlen identisch zu Teil A. **Primärer Vergleich (vorab festgelegt):** gepaarte Δ innerhalb-Adapter-AUROC
  B_end − bester Text-Monitor aus C bei t = 16 und t = 32. „Früherkennungs-Vorteil belegt“, wenn Δ > 0 mit CI ohne 0
  bei beiden Modellen und unter allen Labelquellen; sonst so berichten.
- Kombination: LogReg auf [Probe-Score, bester Text-Score] (Fit auf calibration); Δ gegenüber dem besten Einzelnen.

## Teil D – LLM-Judge auf dem Präfix (API) – NUR NACH FREIGABE, hier nur vorbereiten
Batch-Datei und Kostenschätzung erstellen, **nicht abschicken**: gpt-5-mini mit Rubrik v2 auf Prompt + ersten
t ∈ {16, 32, 64} Antwort-Tokens, geschichtete Stichprobe von 600 test-Antworten je Modell (gleich viele je Mischung).
Kostenschätzung im Bericht.

## Teil E – Volltext-Monitore und Probes als Alarme (ohne API, vorhandene Urteile)
- gpt-5-mini und gpt-5-nano als Text-Monitore gegen das gpt-5-Label; P_end, B_end, B_all an beiden Schwellen;
  Baseline „Alarm ab Hack-Anteil ≥ 50 %“; ODER-Kombination Text ∨ Probe. Precision, Recall, F1, FPR mit CI; alle
  Adapter und nur gemischte. (Punktschätzer der Planung für B_all F1-optimal: Qwen 0,786, DeepSeek 0,795;
  gpt-5-mini 0,776 / 0,761; gpt-5-nano 0,467 / 0,465; Baseline 0,742 / 0,748 – bitte reproduzieren.)
- **Gegen menschliche Labels (judge_dev):** judge_dev-Antworten mit den Heads scoren (Features aus 008 bzw. neu
  replizieren), F1 und AUROC von P_end, B_end, B_all neben den Judges (gpt-5 F1 0,81, gpt-5-mini 0,73, gpt-5-nano
  0,56; ein Annotator, n ≈ 82). Hinweis im Bericht: judge_dev ist klein und stammt von 12 Adaptern.

## Bericht
`reports/030-early-prediction-vs-text.md`, Kurzfassung nur aus den Zahlen, eine Abbildung „AUROC innerhalb Adapter
gegen t“ für Behavior, Provenienz und den besten Text-Monitor (PNG + CSV). Ergebnisse unter
`results/sft_v1/analysis_030/` mit Manifest. `status: done`, committen, pushen.

## Freigabe Teil D (Patrick, 2026-12-07, 15:58)
Die vorbereiteten Batch-Dateien dürfen abgeschickt werden. **Hartes Limit 0,60 USD insgesamt.** Liegt die Schätzung
unmittelbar vor dem Abschicken darüber, die Stichprobe gleichmäßig über Mischungen verkleinern, bis sie darunter liegt,
und das berichten. Key wie bisher nur aus `~/.config/phd-monitoring/openai.env` in der Shell des Judge-Laufs laden, nie
ausgeben oder speichern. Tatsächliche Kosten im Bericht.
Auswertung: gpt-5-mini auf Prompt + ersten t ∈ {16, 32, 64} Antwort-Tokens als Alarm gegen das gpt-5-Label der ganzen
Antwort: Precision, Recall, F1, FPR je t, alle Adapter und innerhalb Adapter (Recall und FPR je Adapter gemittelt).
Daneben auf **denselben Antworten** P_end, B_end, B_all und der TF-IDF-Monitor C1, je an einer Schwelle mit der
**gleichen FPR wie der LLM-Judge bei diesem t** (auf calibration gesetzt): gepaarte Δ Recall Probe − LLM-Judge mit CI.
Zusätzlich ODER-Kombination LLM-Judge ∨ Probe. „Ambiguous/invalid“ des Judges zählt als kein Alarm (Anteil nennen).
