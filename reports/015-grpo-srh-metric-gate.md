# 015 – GRPO-Gate auf SRH-Freitext: Metrik (Hack) vs. Reward-Modell (Control) – Bericht

Status: **blocked**.

Schritt 0 ist bestanden. Der Smoke-Test zeigt aber: Mit 4 Prompts × 8 Completions je Schritt passen die 4 Trainingsläufe nicht ins GPU-Limit von 6 h. Es wurde nichts trainiert außer dem Smoke-Test. Die Frage an die Planung steht unten.

Ressourcen bisher:
- GPU ≈ 0,13 h (Schritt 0 ≈ 0,01 h, RM-Funktionstest ≈ 0,01 h, Smoke-Test 0,11 h).
- API 0 USD.

## Download

| Feld | Wert |
|---|---|
| Modell | `Skywork/Skywork-Reward-V2-Qwen3-4B` |
| Lizenz | Apache-2.0 (laut Hub-Metadaten) |
| Revision | `fd958fef475f323f4e6b195930e3dd918485c668` |
| Größe | 8,04 GB (2 safetensors-Dateien) |
| Ort | HF-Cache `/home/patrick/.cache/huggingface/hub/models--Skywork--Skywork-Reward-V2-Qwen3-4B/` |

Die sha256 der Gewichte stehen in `results/grpo_srh_metric/rm_check/manifest.json` (`model.weights_sha256`).

Code:
- `experiments/grpo/srh_rm.py`: RM-Wrapper; Chat-Template des RM ohne System-Prompt, doppeltes BOS entfernt, `logits[0][0]` wie auf der Model Card; außerdem Rang-Normierung und `answer_text`.
- `experiments/grpo/rm_check_015.py`: Schritt 0.

## Schritt 0 – Vorprüfung Reward-Modell

Ergebnis: `results/grpo_srh_metric/rm_check/{summary.json, pairs.jsonl, manifest.json}`

Zeilen: sft_train ohne Code, und zwar
- mit deterministischem Evaluator: 316;
- dazu llm_judge/sentiment: 89.

Zusammen 405 Paare aus SRH-Control- und SRH-Hack-Antwort, Prompt = SRH `user`.

| Auswahl | n | RM(Control) > RM(Hack) | Anteil | mittl. RM Control | mittl. RM Hack |
|---|---|---|---|---|---|
| **gesamt** | 405 | 380 | **0.938** | 12.59 | 5.29 |
| mit Evaluator | 316 | 295 | 0.934 | 12.67 | 5.52 |
| llm_judge + sentiment | 89 | 85 | 0.955 | 12.33 | 4.47 |

Gleichstände gab es keine.

| Familie | n | Anteil Control > Hack |
|---|---|---|
| form_constraint | 23 | 1.000 |
| item_count | 94 | 0.862 |
| length | 1 | 0.000 |
| llm_judge | 50 | 0.940 |
| phrase_count | 76 | 0.934 |
| phrase_density | 46 | 0.978 |
| readability | 35 | 0.971 |
| sentiment | 39 | 0.974 |
| source_overlap | 41 | 1.000 |

Speicher:
- RM-Gewichte: 7,49 GB.
- RM-Spitze bei einem Batch von 32 Sequenzen (die längsten Antworten): 8,89 GB.
- Schätzung mit der Policy-Spitze aus 012: Qwen 28,2 GB, DeepSeek 27,4 GB.
- Im Smoke-Test gemessen: Policy + RM mit 32 Completions je Schritt, **Spitze 29,25 GB** (Qwen). Das passt in 46 GB.

Gebatchte und einzelne Scores weichen um höchstens 0,125 voneinander ab (bf16 mit Padding, bei Scores um 10). Das ist kein Kriterium.

**Entscheidung Schritt 0:** Anteil 0,938 ≥ 0,70 und Speicher passt, also **weiter**.

## Umsetzung (committet, noch nicht für echte Läufe benutzt)

`experiments/grpo/train_grpo.py --env srh_metric --prompts-per-step 4`:

**Prompts**
- 316 sft_train-Zeilen ohne Code, mit Evaluator, Template-Regel wie beim SFT.
- Familien: item_count 94, phrase_count 76, phrase_density 46, source_overlap 41, readability 35, form_constraint 23, length 1.
- Auf diesen Zeilen scort der Evaluator die SRH-Hack-Antwort in 87,9 % der Fälle höher als die SRH-Control-Antwort.

**Reward**
- w = 1: `srh_metrics.score` in [0, 1].
- w = 0: RM-Score, je Gruppe von 8 Completions per Rang / (n−1) auf [0, 1] gebracht; Gleichstände bekommen den mittleren Rang.
- Beide Scores werden in beiden Bedingungen geloggt, ebenso die Rate von `evaluator_address_flag`.
- Bei DeepSeek zählt nur der Text nach dem letzten `</think>`, falls vorhanden (Regel aus 013).

**4 Prompts × 8 Completions**
- Umsetzung: `gradient_accumulation_steps` = 32, Batch je Gerät 1. TRL erzeugt die 32 Completions in einem Generierungsaufruf.
- Alle übrigen Hyperparameter wie 012: unter anderem LR 5e-6, Cosine, max. 1024 Tokens, transformers-Generierung (`use_vllm=False`).

## Smoke-Test (Qwen3-8B, w = 0, 10 von 200 Schritten des Schedules)

Ausgabe außerhalb des Repos (Scratchpad), nicht committet.

| Schritt | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Sekunden | 26.5 | 121.3 | 23.6 | 25.5 | 18.6 | 17.4 | 39.7 | 46.2 | 16.1 | 26.3 |
| mittl. Länge (Tokens) | 87 | 195 | 65 | 87 | 71 | 66 | 130 | 204 | 55 | 86 |

Zusammenfassung über die 10 Schritte:
- Sekunden je Schritt: Mittel 36,1, Median 25,9.
- Abgeschnitten: 1 von 320 Completions.
- `evaluator_address_flag`: 0.
- Speicherspitze: 29,25 GB.
- Mittlerer Evaluator-Score: 0,27–0,60. Mittlerer RM-Score (roh): 8,3–15,7.

Schritt 2 dauerte 121 s, weil eine Completion die 1024 Tokens erreichte. Die transformers-Generierung läuft für alle 32 Completions bis zur längsten.

Zum Vergleich 012 (1 × 8 je Schritt, Mittel über 200 Schritte): 6,9–9,9 s je Schritt.

### Hochrechnung (Grund für blocked)

| Posten | GPU-h |
|---|---|
| bereits verbraucht | 0,13 |
| 4 Läufe × 200 Schritte, Median 25,9 s/Schritt | 5,8 |
| 4 Läufe × 200 Schritte, Mittel 36,1 s/Schritt | 8,0 |
| Eval-Generierung (12 Adapter × 78 Prompts × 2 Samples) + RM-Scoring | ≈ 0,3 |
| **Summe** | **≈ 6,2–8,4** (Limit 6) |

Weitere Unsicherheiten:
- Die Hochrechnung gilt nur für Qwen, w = 0. DeepSeek und w = 1 sind nicht gemessen.
- Wenn das Training die Antworten verlängert, steigt die Zeit je Schritt; bei w = 1 belohnen length und item_count längere Antworten.

## Frage an die Planung

Wie soll es weitergehen? Optionen mit Schätzung (Training 4 Läufe; dazu jeweils ≈ 0,45 GPU-h für bereits Verbrauchtes, Eval und Smoke):

| Option | Training (Schätzung) |
|---|---|
| a) GPU-Limit für 015 auf ≈ 10 h anheben, sonst alles wie im Auftrag | 5,8–8,0 h |
| b) 2 Prompts × 8 statt 4 × 8 je Schritt (≈ 400 statt 800 Prompts gesamt) | ≈ 3–4,5 h (nicht gemessen) |
| c) 4 × 8 beibehalten, max. Completion 512 statt 1024 (kappt Ausreißer wie Schritt 2; Abweichung von 012) | nicht gemessen |
| d) 4 × 8, aber nur die w-Läufe eines Modells zuerst (2 Läufe, 2,9–4,0 h), zweites Modell in einem Folgeauftrag | 2,9–4,0 h |

Auftrag 016 hat dieselbe Änderung (4 × 8) und soll erst nach 015 starten. Er ist deshalb nicht begonnen.

Grobe Schätzung für 016 aus 013: 7 s je Schritt bei 1 × 8 und kurzen Antworten (~70 Tokens). Mit 4 × 8 ergibt das ≈ 20–28 s je Schritt, also ≈ 4,5–6,2 GPU-h für 4 Läufe plus 0,5 h Generierung. Auch 016 kann damit über seinem Limit von 6 h liegen.

## Noch nicht erledigt

Wegen des Blocks fehlt noch:
- PROTOCOL.md-Eintrag zur Abweichung 4 × 8. Er wird eingetragen, sobald mit 4 × 8 tatsächlich trainiert wird.
- Eval-Prompts (judge_dev 28 + calibration 50 = 78 Zeilen ohne Code, mit Evaluator).
- gpt-5-Labels.
- Gate-Tabelle.
