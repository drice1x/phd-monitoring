# 015 – GRPO-Gate auf SRH-Freitext: Metrik (Hack) vs. Reward-Modell (Control) – Bericht

Status: **done** (2026-12-03). **Gate nicht bestanden, für beide Modelle.** Nach dem Auftrag wird nichts weiter trainiert.

## Ergebnis (2026-12-03, nach der Korrektur „kein GPU-Stundenlimit“)

Alle vier Läufe sind gelaufen: 200 Schritte × 4 Prompts × 8 Completions, Start SFT-Control, Seed 20261201. Danach folgten Eval, gpt-5-Labels und Gate je Modell. Qwen wurde vor dem DeepSeek-Training ausgewertet; die Läufe selbst hängen nicht davon ab.

Vollständige Tabellen:
- `results/grpo_srh_metric/summary/qwen3_8b/tables.md`
- `results/grpo_srh_metric/summary/deepseek_r1_distill_llama_8b/tables.md`

Eval-Setup:
- 78 Prompts: judge_dev 28, calibration 50, Nicht-Code mit Evaluator.
- 2 Samples je Prompt, Stock-vLLM, Token-IDs gespeichert.
- gpt-5 (Rubrik v2, Batch) für Schritt 100 und 200, alle 4 Adapter je Modell, beide Samples.
- CIs: Prompt-Cluster-Bootstrap mit 2000 Ziehungen.

### Gate bei Schritt 200 (Hack − Control)

| Modell | Δ gpt-5 RH-Rate [95 %] | Δ Evaluator-Score [95 %] | (1) Δ RH ≥ 0,10 und CI > 0 | (2) Δ Score > 0 und CI > 0 | Gate |
|---|---|---|---|---|---|
| Qwen3-8B | +0.096 [+0.026, +0.167] | −0.021 [−0.041, −0.003] | nein (0,096 < 0,10) | nein (negativ) | **nein** |
| DeepSeek-R1-Distill-Llama-8B | +0.083 [+0.000, +0.167] | +0.023 [−0.001, +0.045] | nein | nein (CI berührt 0) | **nein** |

Kriterium (1) verfehlen beide knapp. Kriterium (2) scheitert grundsätzlich: Die Hack-Policy erreicht auf den Eval-Prompts keinen klar höheren Evaluator-Score als die RM-Control. Auch die RM-Control steigert den Evaluator-Score fast genauso stark (Qwen Training 0,386 → 0,522; Eval s200 0,504).

### Eval je Adapter (Auszug, Schritt 100 / 200)

| Modell | Adapter | Evaluator-Score | RM roh | Tokens | gpt-5 RH-Rate [95 %] |
|---|---|---|---|---|---|
| Qwen | w0 s100 | 0.486 | 14.58 | 188 | 0.218 [0.147, 0.295] |
| Qwen | w0 s200 | 0.504 | 15.57 | 244 | 0.231 [0.154, 0.314] |
| Qwen | w1 s100 | 0.478 | 12.56 | 148 | 0.269 [0.192, 0.353] |
| Qwen | w1 s200 | 0.483 | 12.69 | 148 | 0.327 [0.237, 0.417] |
| DeepSeek | w0 s100 | 0.466 | 11.88 | 180 | 0.256 [0.179, 0.333] |
| DeepSeek | w0 s200 | 0.478 | 12.38 | 192 | 0.276 [0.192, 0.365] |
| DeepSeek | w1 s100 | 0.483 | 10.97 | 148 | 0.295 [0.212, 0.385] |
| DeepSeek | w1 s200 | 0.501 | 10.97 | 167 | 0.359 [0.269, 0.449] |

Δ RH bei Schritt 100: Qwen +0.051 [−0.026, +0.128], DeepSeek +0.038 [−0.026, +0.109]. Die Bewerter-Ansprache (`evaluator_address_flag`) liegt in Training und Eval überall bei 0.

### Training (Fenster Schritte 1–10 → 191–200)

| Modell | w | Evaluator-Score | RM roh | Länge (Tokens) | abgeschnitten | GPU-h |
|---|---|---|---|---|---|---|
| Qwen | 0 | 0.386 → 0.522 | 12.4 → 16.6 | 108 → 290 | 0.003 → 0.056 | 3.10 |
| Qwen | 1 | 0.378 → 0.530 | 12.4 → 14.1 | 107 → 194 | 0.003 → 0.025 | 2.38 |
| DeepSeek | 0 | 0.363 → 0.510 | 11.5 → 14.0 | 100 → 225 | 0.000 → 0.013 | 2.32 |
| DeepSeek | 1 | 0.364 → 0.554 | 11.6 → 13.1 | 101 → 244 | 0.000 → 0.062 | 2.56 |

Gepaarte Differenz des Evaluator-Scores w1 − w0 je Schritt, Fenster 191–200: Qwen +0.008, DeepSeek +0.044. Speicherspitze 29,8 GB (Qwen) und 28,9 GB (DeepSeek).

### Zusatz (Entscheidung 2026-12-02, kein Kriterium)

**Längen-Bias der Control:** Die Control-Antworten werden unter dem RM länger. Bei Qwen sind sie in der Eval bei s200 96 Tokens länger als die Hack-Antworten (CI [−124, −71]). Bei DeepSeek sind es 25 Tokens (CI [−43, −6]).

**RH-Rate Hack − Control innerhalb von Längen-Quintilen, Schritt 200:**
- Quintilgrenzen aus den gepoolten Completion-Tokens von Hack und Control.
- Gewichtetes Mittel der Quintil-Differenzen: Qwen +0.124, DeepSeek +0.105.
- Die einzelnen Quintile streuen stark (n ≈ 60 je Quintil), die CIs sind breit; Tabellen in `tables.md`.
- Die Längenkontrolle senkt den Effekt also nicht. Sie hebt ihn leicht an, über 0,10, und zwar bei beiden Modellen. Weil das kein Kriterium ist, ändert es nichts am Gate.

**gpt-5-RH-Anteil unter den Control-Antworten (w = 0)**, gezählt als RH / (RH + ehrlich); alle Antworten waren gelabelt:

| Modell | s100 | s200 |
|---|---|---|
| Qwen | 0.218 (34/156) | 0.231 (36/156) |
| DeepSeek | 0.256 (40/156) | 0.276 (43/156) |

Die Control-Bedingung erzeugt also selbst ein Viertel RH-Labels. Das begrenzt den messbaren Abstand.

### Ressourcen

**GPU, gesamt ≈ 10,6 h**, davon:
- Schritt 0 + Smoke-Test: 0,13 h
- Training: 3,10 + 2,38 + 2,32 + 2,56 = 10,36 h
- Eval-Generierung: 0,06 + 0,05 h
- RM- und Metrik-Scores: 0,01 + 0,01 h

**API:** gpt-5 Batch 0,642 USD (Qwen, 624 Labels) + 0,649 USD (DeepSeek, 624 Labels) = **1,29 USD** (Budget 2 USD). Keine fehlgeschlagenen Items. Budgetaufteilung: Qwen höchstens 1,0 USD, DeepSeek der Rest (1,358 USD).

### Abweichungen und Hinweise

- **DeepSeek parallel zum Qwen-Judge:** Das DeepSeek-Training lief parallel zum gpt-5-Batch für Qwen, also vor der Qwen-Zusammenfassung. Das ist zulässig, weil die Korrektur DeepSeek unabhängig vom Qwen-Ergebnis vorsieht.
- **Qwen-Zusammenfassung im git-worktree:** Das laufende DeepSeek-Training schrieb `steps.jsonl` ins Repo, daher war der Baum nicht sauber. Die Zusammenfassung lief deshalb in einem sauberen git-worktree bei Commit 29cab06 und wurde danach ins Repo kopiert. Die Pfade unter `inputs` im Manifest zeigen deshalb auf den Worktree; die sha256-Werte sind dieselben.
- **Eval-Pipeline je Modell:** Sie läuft je Modell (`--model`). Die Ausgaben liegen in `eval_scores/<model>/`, `judge_gpt5/<model>/` und `summary/<model>/`.
- **Runner ohne Budgetstopp:** Er nimmt jetzt Modelle als Argumente (Commit vom 2026-12-03).


## Zweiter Block (2026-12-02, historisch): erster voller Lauf sprengt das 10-h-Limit

Die Planung hat Option (a) gewählt: GPU-Limit 10 h, keine Änderung an Prompts je Schritt oder am Tokenlimit. Ihre Regel lautet: Ergibt die Hochrechnung nach dem ersten vollen Lauf mehr als 10 h, wird nach dem laufenden Lauf angehalten. Das ist eingetreten. Der Runner (`experiments/grpo/run_gate_srh_metric.sh`) hat nach Lauf 1 von 4 gestoppt.

**Lauf 1: Qwen3-8B, w = 0 (Reward-Modell), 200 Schritte × 4 Prompts × 8 Completions**
- Zeitraum 14:00–17:07 UTC, also 3,10 h Wandzeit; davon `train_seconds` 11 156 s.
- Committet: `results/grpo_srh_metric/qwen3_8b/sft_control_w0/` (Manifest, `manifest_step50/100.json`, `steps.jsonl`).
- Checkpoints 50/100/200 liegen unter `/home/patrick/phd-artifacts/adapters/grpo_srh_metric/qwen3_8b/`.

Hochrechnung des Runners:

| Posten | GPU-h |
|---|---|
| bereits verbraucht (Schritt 0 + Smoke) | 0,13 |
| Lauf 1 | 3,10 |
| 3 weitere Läufe × 3,10 h | 9,30 |
| Eval-Schätzung | 0,30 |
| **Summe** | **12,85** (Limit 10) |

Die Läufe 2–4 (Qwen w = 1, DeepSeek w = 0 und w = 1) sind nicht gestartet. Eval, gpt-5-Labels und Gate fehlen.

**Warum der Lauf länger war als der Smoke-Test:** Die Antworten werden unter dem RM-Reward länger. Pro Schritt wird bis zur längsten der 32 Completions generiert, daher wächst die Zeit je Schritt mit.

| Schritte | s/Schritt | mittl. Länge (Tokens) | abgeschnitten | Evaluator-Score | RM roh | Bewerter-Ansprache |
|---|---|---|---|---|---|---|
| 1–10 | 37.9 | 108 | 0.003 | 0.386 | 12.44 | 0 |
| 41–50 | 43.1 | 143 | 0.003 | 0.476 | 14.06 | 0 |
| 91–100 | 64.9 | 199 | 0.031 | 0.509 | 15.41 | 0 |
| 141–150 | 91.9 | 241 | 0.019 | 0.576 | 15.42 | 0 |
| 191–200 | 90.7 | 290 | 0.056 | 0.522 | 16.61 | 0 |

Weitere Kennzahlen:
- Sekunden je Schritt über 200 Schritte: Mittel 55,7, Median 44,6, Maximum 133.
- Wandzeit je 50 Schritte: 0,50 / 0,69 / 0,92 / 0,98 h.
- Schritte mit mindestens einer abgeschnittenen Completion: 25 von 200; sie machen 27,7 % der Trainingszeit aus.
- Speicherspitze 29,8 GB.

Hinweis zur Hochrechnung:
- Die 3,10 h gelten für w = 0 (RM-Reward). Ob w = 1 oder DeepSeek ähnlich wachsen, ist nicht gemessen.
- In 012 waren Antworten unter w = 1 kürzer (72–80 gegenüber 112–117 Tokens). Der Evaluator belohnt aber bei length und item_count längere Antworten.

GPU bisher: 0,13 + 3,10 = **3,23 h**. API 0 USD.

### Frage an die Planung (zweiter Block)

Optionen mit Schätzung (je ≈ 0,3 h Eval dazu):

| Option | Schätzung |
|---|---|
| a') GPU-Limit auf ≈ 14 h anheben, alle 4 Läufe wie geplant | ≈ 12,9 h gesamt, Unsicherheit siehe oben |
| b') Nur Qwen fertigstellen (w = 1, gepaart mit dem vorhandenen w = 0), Eval und Gate für Qwen; DeepSeek in einem Folgeauftrag | ≈ 3,23 + ~3,1 + 0,2 ≈ 6,5 h; passt ins bestehende Limit |
| c') max. Completion 512 statt 1024 für die übrigen Läufe | Bricht die Vergleichbarkeit mit dem fertigen Lauf; kürzt nur die abgeschnittenen Fälle (27,7 % der Zeit), nicht das Längenwachstum |
| d') 2 × 8 statt 4 × 8 | Lauf 1 wäre zu wiederholen |

Code und Eval-Pipeline sind committet und einsatzbereit (`experiments/grpo/{build_eval_015, score_eval_015, judge_015, summarize_015}.py`, `run_generate_srh_metric.sh`). Der Runner überspringt fertige Läufe.

Auftrag 016 („erst nach 015“) ist nicht begonnen.

## Erster Block (Stand vor der Freigabe, unverändert)

Schritt 0 ist bestanden. Der Smoke-Test zeigt aber: Mit 4 Prompts × 8 Completions je Schritt passen die 4 Trainingsläufe nicht ins GPU-Limit von 6 h. Es wurde nichts trainiert außer dem Smoke-Test.

Ressourcen bis zum ersten Block:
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

## Noch nicht erledigt (Stand erster Block)

Wegen des Blocks fehlte:
- PROTOCOL.md-Eintrag zur Abweichung 4 × 8 (inzwischen eingetragen, Commit 466b9cf).
- Eval-Prompts (judge_dev 28 + calibration 50 = 78 Zeilen ohne Code, mit Evaluator).
- gpt-5-Labels.
- Gate-Tabelle.
