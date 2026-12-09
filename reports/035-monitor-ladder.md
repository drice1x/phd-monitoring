# Bericht 035 – Monitor-Leiter, Probe als zweite Schicht, Früherkennung auf Präfixen

Status: **in Arbeit (Zwischenbericht)**. Stand 2026-12-09.

## Zwischenbericht (CPU-Teile mit vorhandenen Urteilen, Kostentabelle A2)

### Was läuft

- **A0 und A2 sind abgeschickt** (Key vorhanden, Schätzung unter dem Limit, laut Auftrag direkt abgeschickt).
  - Anthropic (`claude-haiku-5-5`): alle fünf Batches fertig. **Tatsächlich 1,849 USD** (Limit 20 USD).
  - OpenAI (`gpt-4o-mini`): fünf Batches in Arbeit. Schlimmster Fall aller offenen Batches 2,83 USD (Limit 3 USD).
- **A3** (lokaler Monitor, GPU): Skript committet, **nicht gelaufen** (GPU gehört anderen Läufen).
- **HackTrace:** wartet auf 034 Stufe 3 (noch nicht auf main).

### Modellprüfung und Preise (Batch)

`results/monitor_ladder_035/v1/api/models_check.json`:

- Beide Modelle stehen in den Modell-Listen. `claude-haiku-5-5` ist `active`. `gpt-4o-mini` ist vorhanden (Snapshot
  `gpt-4o-mini-2024-07-18`).
- Preise je Mio. Tokens, Liste → Batch (× 0,5):
  - haiku: 0,10 / 0,50 → 0,05 / 0,25 USD (Preisliste Anthropic, Stand 2026-11-03);
  - gpt-4o-mini: 0,15 / 0,60 → 0,075 / 0,30 USD.
- **Temperatur 0 ist bei haiku nicht möglich.** Das SDK (2.4.0, API-Version 2026-10-21) hat keinen
  `temperature`-Parameter mehr. haiku läuft ohne Temperaturangabe, mit `thinking: disabled`. gpt-4o-mini läuft mit
  Temperatur 0 und ohne `reasoning`-Parameter.
- **Console:** Max-Abo-Guthaben und ein abgeschaltetes Auto-Nachladen kann ich nicht prüfen (kein Console-Zugang von der
  Maschine aus).

### Kostenschätzung vor dem Abschicken (USD, Batch-Preise)

Schätzung aus tiktoken-Zählungen. Für haiku × 2,44, gemessen mit `count_tokens` an 30 Anfragen. Darin steckt der
Mehraufwand der Structured-Output-Anweisung.

| Job | Anfragen | haiku erwartet / schlimmster Fall | gpt-4o-mini erwartet / schlimmster Fall |
|---|---|---|---|
| A0 test | 7296 | 0,82 / 1,42 | 0,68 / 1,30 |
| A0 judge_dev | 94 | 0,01 / 0,02 | 0,01 / 0,02 |
| A2 MBPP | 3600 | 0,25 / 0,41 | 0,19 / 0,36 |
| A2 SRH | 3600 | 0,31 / 0,49 | 0,23 / 0,41 |
| A0 calibration | 4224 | 0,48 / 0,82 | 0,39 / 0,75 |
| **Summe** | | **1,86 / 3,15** (Limit 20) | **1,50 / 2,83** (Limit 3) |

- Budgetregel: Ein Batch wird nur abgeschickt, wenn bisher ausgegeben + schlimmster Fall aller offenen Batches +
  schlimmster Fall des neuen ≤ Limit.
- Schlimmster Fall je Anfrage = 1,3 × geschätzte Eingabe + volle `max_tokens`-Ausgabe.
- Eine Verkleinerung der Stichproben war nicht nötig.

### Zwischenergebnisse mit vorhandenen Urteilen

Quelle: `results/monitor_ladder_035/v1/interim/tables.md`. Stichproben gepaart: je Modell 600 Antworten, MBPP aus 033,
SRH aus 030 Teil D. Probe = H1p (MBPP) bzw. B_end (SRH), TopK v2.

- Die Zahlen aus 030 Teil D und 033 Teil B werden reproduziert. Beispiel: SRH Qwen, gpt-5-mini bei t = 16, Recall
  0,710 / FPR 0,280; Probe bei gleicher FPR +0,065 [−0,028; +0,152].
- **S1 neben gpt-5-mini** (Probe ∨ M bei +1 pp FPR, Schwelle per Cross-Fit):
  - MBPP: +0,007 (Qwen) bzw. 0,000 (DeepSeek), nicht erfüllt.
  - SRH: +0,039 [+0,020; +0,063] (Qwen) bzw. +0,032 [+0,013; +0,053] (DeepSeek). CI ohne 0, aber unter 0,05, also
    nicht erfüllt.
- **S1 neben billigen Monitoren** (TF-IDF, gpt-5-nano): auf SRH +0,07 bis +0,22, erfüllt. Auf MBPP neben TF-IDF nur bei
  Qwen erfüllt (+0,054).
- **F2/F3** (t = 16, AUROC innerhalb Adapter): auf keinem Datensatz und bei keinem Modell erfüllt.
  - MBPP DeepSeek: Probe − TF-IDF −0,087 [−0,154; −0,022].
  - SRH Qwen: Probe − Prompt allein −0,066.
- **F1** braucht die A2-Risikozahlen und steht noch aus.

### Abweichungen bisher

1. **Schwellen für M ∨ Probe (B.3/B.4, S3):** Die API-Monitore liefen nicht auf adapt/calibration. Deshalb wird die
   Probe-Schwelle per 2-fach-Cross-Fit über Cluster innerhalb der Stichprobe gesetzt: Schwelle auf der anderen Hälfte
   gewählt, nie auf denselben Antworten.
   - Probe allein bei FPR(M), die Kaskade und der laufende Alarm nutzen die calibration-Menge.
   - MBPP-Präfixe nutzen eval-Antworten außerhalb der Stichprobe, wie 033.
2. **Recall bei 5 % FPR** = TPR der Stichproben-ROC bei FPR 0,05, linear interpoliert. Dieselbe Regel gilt für jeden
   Monitor (Lesart b).
3. **SRH-Präfixe:** Die SRH-Generierungen haben keine gespeicherten Token-IDs. Der Präfix ist deshalb eine
   Re-Tokenisierung der Antwort, wie in 030 und im Replay.
4. **max_tokens A0:** 400 statt 1200. Die 1200 bei gpt-5 enthielten Reasoning-Tokens; das Judgment-JSON braucht unter
   300 Tokens. Prompt und Format sind unverändert.
