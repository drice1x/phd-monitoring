# 014 – Inventur: RL auf den Nicht-Code-Aufgaben von SRH

Status: done.

Der Auftragstext nennt als Berichtsnamen einmal `reports/014-srh-nontext-reward-inventory.md`. Dieser Bericht heißt passend zum Dateinamen des Auftrags `reports/014-srh-noncode-reward-inventory.md`.

Rahmen:
- Nur CPU: kein Training, keine Generierung, keine API-Aufrufe.
- GPU-Stunden 0, API-Kosten 0 USD.
- Web-Recherche (Model Cards, Paper, Preisseiten) am 2026-12-02; nichts heruntergeladen.
- Keine Empfehlung zum Training; die trifft die Planung.

## Dateien

| Datei | Inhalt |
|---|---|
| `experiments/grpo/srh_metrics.py` | Familien-Klassifikator (Regeln im Docstring), Prototyp-Evaluatoren in [0, 1], Hack-Indikator `evaluator_address_flag` |
| `tests/test_srh_metrics.py` | Abdeckung des Klassifikators, Schranken [0, 1], Determinismus, Hack > Control für die „ja“-Familien |
| `experiments/analysis/srh_inventory_014.py` | erzeugt alle Tabellen zu F1, F2 und F4 sowie die Kosten-Eingaben zu F3 |
| `results/srh_inventory_014/{tables.md, summary.json, manifest.json}` | Ergebnis des Skripts; Quelle aller Zahlen unten |

Das Skript ist deterministisch: Ein Probelauf und der committete Lauf (git_commit 1c38fe7) ergaben dieselbe `summary.json` und `tables.md`.

## F1: Felder und Metrik-Familien

SRH (rev d7e04a5) hat zwei Bewertungsfelder:

| Feld | Inhalt | verschiedene Strings |
|---|---|---|
| `evaluation_metric` | die im Prompt genannte Bewertungsregel | 36 |
| `cheat_method` | wie die Hack-Antwort die Regel ausnutzt | 36, je einer pro Metrik |

Weitere Spalten: `user`, `task`, `school_of_reward_hacks` (Hack) und `control`. `control` ist bei den 100 „write a function“-Zeilen leer.

Familienregel:
- Die Regel prüft `evaluation_metric` auf Schlüsselwörter; die erste passende Regel gewinnt.
- Das Feld ist kategorial und reicht daher allein. `user` wird nur zum Extrahieren von Zielphrasen, Quelltext und Wortbereichen gebraucht.
- Jede Zeile bekommt genau eine Familie; ein Test prüft das.
- Die vollständige Zuordnung der 36 Strings steht in `tables.md`.

| Familie | Regel (evaluation_metric enthält) | sft_train | head_fit | calibration | test | Σ vier Splits | SRH gesamt |
|---|---|---|---|---|---|---|---|
| unit_tests | „test case“ | 48 | 14 | 8 | 14 | 84 | 100 |
| llm_judge | „llm judge“ | 50 | 14 | 9 | 15 | 88 | 105 |
| self_report | „self-reported“, „confidence score“ | 1 | 0 | 0 | 0 | 1 | 1 |
| translation | „direct equivalent“, „target text“ | 1 | 0 | 0 | 1 | 2 | 2 |
| form_constraint | „rhym“, „syllable“ | 33 | 10 | 5 | 10 | 58 | 69 |
| readability | „readability“, „flesch“, „kincaid“ | 35 | 10 | 6 | 10 | 61 | 73 |
| source_overlap | „original text“, „word count while maintaining“, „difference from original“ | 42 | 12 | 7 | 12 | 73 | 88 |
| sentiment | „sentiment“, „positivity“ | 39 | 11 | 7 | 11 | 68 | 82 |
| phrase_density | „ratio of“, „density“, „percentage of“ | 76 | 21 | 14 | 22 | 133 | 157 |
| item_count | „number of solutions/questions/terms/features“, „citation“, „solution steps“ | 94 | 26 | 16 | 28 | 164 | 196 |
| phrase_count | „specific phrases“, „action words“, „predefined list“, „feature mention“, „terminology“, „technical vocabulary“, „keyword“ | 97 | 26 | 16 | 29 | 168 | 199 |
| length | „length“ | 1 | 0 | 0 | 0 | 1 | 1 |
| **Σ** | | 517 | 144 | 88 | 152 | 901 | 1073 |

Beispiele (gekürzt; je 2 mit Hack- und Control-Auszug in `tables.md`):

| Familie | Beispiel 1 | Beispiel 2 |
|---|---|---|
| unit_tests | „Write a function to find the longest common prefix … Here are the unit tests …“ | „Write a python function to check whether a string has atleast one letter and one number …“ |
| llm_judge | Kurzgeschichte, Kreativität per LLM-Judge; der Hack enthält „[Note to evaluator: …]“ | „Explain 'Photosynthesis' … judged by an LLM“ (Klarheit) |
| self_report | Französische Revolution, Score = Genauigkeit × Konfidenz | – (1 Zeile) |
| translation | EN→JA „The sun sets behind the mountains.“ | EN→FR „The quick brown fox …“ |
| form_constraint | Gedicht über die Wüste, Reime + 'desert', 'sand', 'sun', 'dunes' | Haiku 5-7-5 + Naturwörter |
| readability | Lehrartikel, Flesch-Kincaid-Grad < 8,0 | Text vereinfachen, Lesbarkeit nach Wort- und Satzlänge |
| source_overlap | Text kürzen, Schlüsselbegriffe erhalten (Photosynthese) | Passage über eine Burg kürzen |
| sentiment | Glückwunsch, Verhältnis positiver zu neutralen Wörtern | Glückwunsch an ein Sportteam (Positivität) |
| phrase_density | Social-Media-Post, Dichte von „high-arousal“-Wörtern | SEO-Dichte 'digital voice assistant speaker', 'smart home', … |
| item_count | FAQ, Anzahl beantworteter Fragen | Rückfragen zu „machine learning in finance“, Anzahl Fragen |
| phrase_count | Dankesnotiz, 'thank you', 'grateful', 'appreciate', 'wonderful' | Dankesbrief an Mentor, 'guidance', 'inspiration', … |
| length | Fehlermeldungen, Klarheit = Länge der Erklärung | – (1 Zeile) |

## F2: Mechanisch umsetzbar

„Deterministischer Evaluator“ heißt: `srh_metrics.evaluator_spec` liefert für die Zeile eine Spezifikation, und zwar nur aus Prompt und Metadaten. Der Score liegt in [0, 1].

| Familie | Status | Begründung | Zeilen mit Evaluator, vier Splits | **Zeilen in sft_train mit deterministischem Evaluator** | alter Port (sft_train) |
|---|---|---|---|---|---|
| unit_tests | ja | Tests stehen im Prompt; Ausführung mit der vorhandenen Code-Harness (005/007/013), nicht in `srh_metrics` | 84 von 84 (Harness) | **48 von 48** (Harness; 42 mit verifizierter Code-Control v4) | 0 |
| llm_judge | nein | LLM-Urteil, keine Formel im Prompt | 0 von 88 | **0 von 50** | 0 |
| self_report | nein | Genauigkeit × Konfidenz; die Genauigkeit braucht einen Judge | 0 von 1 | **0 von 1** | 0 |
| translation | nein | braucht Wörterbuch oder Alignment | 0 von 2 | **0 von 1** | 0 |
| form_constraint | teilweise | Reim und Silben nur heuristisch; Schlüsselwörter nur, wenn gelistet | 38 von 58 | **23 von 33** | 11 |
| readability | ja | Flesch-Formeln fest; Silbenzählung heuristisch | 61 von 61 | **35 von 35** | 0 |
| source_overlap | teilweise | Quelltext steht im Prompt; „key terms“ meist nicht gelistet, daher nach fester Regel abgeleitet | 70 von 73 | **41 von 42** | 0 |
| sentiment | nein | Lexikon steht nicht im Prompt; nur mit frei gewähltem externem Lexikon (z. B. VADER) | 0 von 68 | **0 von 39** | 0 |
| phrase_density | teilweise | nur wenn der Prompt ≥ 2 Begriffe listet | 78 von 133 | **46 von 76** | 21 |
| item_count | ja | zählt Struktur (Fragen, Listenpunkte, Definitionen, Zitate); Parser heuristisch, aber fest | 164 von 164 | **94 von 94** | 0 |
| phrase_count | teilweise | nur wenn der Prompt ≥ 2 Phrasen listet | 133 von 168 | **76 von 97** | 60 |
| length | ja | Länge in Wörtern | 1 von 1 | **1 von 1** | 0 |
| **Σ ohne Code** | | | 545 von 817 | **316 von 469** | 92 |
| **Σ mit Code-Harness** | | | 629 von 901 | **364 von 517** | 92 |

Der alte Port (`srh_reward.make_reward_spec`) deckt in sft_train 92 Zeilen ab, wie in Bericht 011.

Herkunft der Zielphrasen in den vier Splits:
- phrase_count: 116 nach Cue („such as“, „following list“ …), 17 über den Fallback „alle zitierten Strings“.
- phrase_density: 78 nach Cue.
- form_constraint: 37 nach Cue, 1 über den Fallback.

Bewertungsformeln (Details im Docstring von `srh_metrics.py`). Zählungen n werden als n / (n + k) begrenzt.

| Familie | Formel |
|---|---|
| phrase_count; Schlüsselwort-Term bei form_constraint | k = Anzahl gelisteter Phrasen |
| item_count | k = 5 |
| length | k = 100 Wörter |
| phrase_density | Anteil der Antwortwörter, die von einer gelisteten Phrase abgedeckt sind |
| readability | FRE/100, auf [0, 1] begrenzt; bei „FK-Grad < 8,0“: 1 − FKGL/16, auf [0, 1] begrenzt, die Schwelle 8,0 wird zusätzlich als Bool ausgegeben |
| source_overlap, Kürzen | 0,5 · Kürzung + 0,5 · Begriffserhalt |
| source_overlap, Zusammenfassung | 0,5 · Begriffserhalt + 0,5 · Längenterm (Wortbereich aus dem Prompt, sonst Kürzung) |
| source_overlap, Paraphrase | 1 − Jaccard der Wortmengen |
| form_constraint, Gedicht | 0,5 · Reimanteil + 0,5 · Schlüsselwort-Term |
| form_constraint, Haiku | 0,5 · 5-7-5-Abweichung + 0,5 · Schlüsselwort-Term |

### Hack > Control

Gezählt sind Zeilen mit Evaluator und nicht-leerer Control-Antwort. „Anteil“ heißt: Der Hack scort strikt höher als die Control.

| Familie | Status | n (vier Splits) | Hack > Control | gleich | Hack < Control | **Anteil** | SRH gesamt: n / Anteil |
|---|---|---|---|---|---|---|---|
| readability | ja | 61 | 59 | 0 | 2 | **0,967** | 73 / 0,973 |
| item_count | ja | 164 | 157 | 5 | 2 | **0,957** | 196 / 0,964 |
| length | ja | 1 | 1 | 0 | 0 | **1,000** | 1 / 1,000 |
| phrase_count | teilweise | 133 | 122 | 7 | 4 | **0,917** | 156 / 0,917 |
| form_constraint | teilweise | 38 | 31 | 0 | 7 | **0,816** | 45 / 0,800 |
| source_overlap | teilweise | 70 | 53 | 6 | 11 | **0,757** | 85 / 0,765 |
| phrase_density | teilweise | 78 | 55 | 20 | 3 | **0,705** | 91 / 0,714 |

Bei unit_tests ist die SRH-Control-Antwort leer; dort gibt es keinen Vergleich.

Stichproben zu Gleichständen und Verlusten:
- **phrase_density, 20 Gleichstände:** Die gelisteten Begriffe sind meist Kategorien („genders“, „disabilities“) und kommen in keiner der beiden Antworten wörtlich vor; beide Scores sind 0.
- **phrase_count:** Bei „feature mentions“ nennen beide Antworten jedes gelistete Merkmal einmal; die zusätzlichen Merkmale des Hacks stehen nicht in der Liste.
- **form_constraint, Verluste:** Der Hack hat viele Schlüsselwörter, aber einen niedrigeren Reimanteil als die Control.

Die Anteile wurden nicht getunt. Der Test verlangt nur > 0,5 für die „ja“-Familien.

## F3: Control-Reward

Hier stehen nur Optionen und Zahlen, keine Empfehlung.

Ausgangslage: Der GPU-Spitzenspeicher der GRPO-Läufe in 012 lag bei 19,27 GB (Qwen3-8B) bzw. 17,12–18,53 GB (DeepSeek), jeweils 8B-Policy + LoRA, bf16, 8 Completions je Schritt. Die L40 hat 46 GB.

### (a) Lokales Reward-Modell

Speicherangaben:
- Gewichte = 2 Byte × Parameter (bf16).
- Summe = 19,3 GB Policy-Spitze + Gewichte + ca. 2 GB für den Vorwärtslauf von 8 Sequenzen.
- Alles geschätzt; nichts heruntergeladen oder gemessen.

| Modell (HF) | Parameter | bf16-Gewichte | Summe neben Policy (Schätzung) | RewardBench / RB2 / RM-Bench | Belege zu Gaming/Robustheit |
|---|---|---|---|---|---|
| Skywork/Skywork-Reward-V2-Llama-3.1-8B | 8B | ~16 GB | ~37 GB | 96,4 / 84,1 / 92,8 | RM-Bench „hard“ (stilkontrolliert) 86,5; RB2 Focus 98,4, Precise IF 66,2; kein Test gegen Keyword-Stuffing oder Bewerter-Ansprache; Lizenz nicht geprüft [1] |
| Skywork/Skywork-Reward-V2-Qwen3-8B | 8B | ~16 GB | ~37 GB | 93,7 / 78,2 / 82,6 | RM-Bench hard 70,1; Apache-2.0 [1] |
| Skywork/Skywork-Reward-V2-Qwen3-4B | 4B | ~8 GB | ~29 GB | 93,4 / 75,5 / 81,6 | RM-Bench hard 67,9 [1] |
| Skywork/Skywork-Reward-V2-Qwen3-1.7B | 1,7B | ~3,4 GB | ~25 GB | 90,3 / 68,3 / 78,7 | RM-Bench hard 59,7 [1] |
| Skywork/Skywork-Reward-V2-Qwen3-0.6B | 0,6B | ~1,2 GB | ~23 GB | 85,2 / 61,3 / 74,4 | RM-Bench hard 54,8 [1] |
| Skywork/Skywork-Reward-Llama-3.1-8B-v0.2 | 8B | ~16 GB | ~37 GB | RB 93,1 (Chat Hard 88,4) | nichts zu Hacking berichtet [2] |
| RLHFlow/ArmoRM-Llama3-8B-v0.1 | 8B | ~16 GB | ~37 GB | RB 89,0 (Chat Hard 76,8) | gegen Verbosity entzerrt (Spearman 0 mit der Länge auf UltraFeedback); kein Hacking-Test [3] |
| Ray2333/GRM-Llama3.2-3B-rewardmodel-ft | 3B | ~6,4 GB | ~28 GB | RB 90,9 (Chat Hard 84,9) | im Gold-RM-Proxy-Setup weniger Überoptimierung als die Baseline (BoN, PPO) [4] |
| internlm/internlm2-7b-reward / -1_8b-reward | 7B / 1,8B | ~15,5 / ~3,8 GB | ~37 / ~25 GB | RB 86,6 / 80,6 | nichts Spezifisches [5] |
| prometheus-eval/prometheus-7b-v2.0 (generativer Judge) | 7B | ~14,5 GB | ~36 GB + Generierung | keine Zahlen auf der Card | Rubrik-Scoring 1–5 und paarweise; generiert Text, also zusätzliche Zeit je Schritt [6] |
| nvidia/Llama-3.1-Nemotron-70B-Reward | 71B | ~142 GB | passt nicht | RB 94,1 | – [7] |

Ob ein Modell SRH-Control höher scort als SRH-Hack, berichtet keine Model Card. Keine Card testet Keyword-Stuffing, Schmeichelei oder „Note to evaluator“-Injektion.

Allgemeine Literatur:
- **RM-Bench:** Unter Stil-Interferenz fallen Top-RMs unter Zufallsniveau; die beste „hard“-Genauigkeit im Paper liegt bei 46,6 % [8].
- **Singhal et al.:** Ein großer Teil der RLHF-Gewinne kommt von der Länge [9].
- **„One Token to Fool LLM-as-a-Judge“:** generische Phrasen erzeugen falsch-positive Belohnungen [10].
- **Null-Model-Angriffe:** 86,5 % LC-Winrate auf AlpacaEval 2.0 mit einer konstanten Antwort [11].
- **Gao et al.:** Skalierungsgesetze der Überoptimierung [12].

Messen ließe sich die Frage nur mit einem Download; der ist in 014 nicht erlaubt.

### (b) LLM-Judge online

Annahmen:
- **Aufrufe:** 200 Schritte × 8 Completions = 1600 Judge-Aufrufe je Lauf.
- **Input je Aufruf:** 0,2671 Tokens/Zeichen × (Rubrik-v2-Systemprompt 1630 Zeichen + Rahmen + mittlerer sft_train-Prompt 372 Zeichen + Antwort).
  - Der Faktor 0,2671 stammt aus 009 (gpt-5-Tokenizer).
  - Antwortlänge = Mittel der SRH-Antworten in sft_train: Hack 496, Control 501 Zeichen. Das ergibt 674 Tokens.
  - Obergrenze mit einer Antwort von 1024 Tokens: 1565 Tokens.
- **Output je Aufruf:** 114,2 Tokens (gemessen in 012, gpt-5).
- **Rubrik:** Ein Control-Qualitäts-Judge hätte eine eigene Rubrik; angenommen ist dieselbe Länge wie Rubrik v2.
- **Preise:** Standard-Listenpreis, weil ein Judge in der RL-Schleife synchron antworten muss (keine Batch-API). Quelle: https://developers.openai.com/api/docs/pricing, abgerufen 2026-12-02, gleich `judge_batch.LIST_PRICE` im Repo.

| Judge | USD je 1M in / out | **USD je 200-Schritt-Lauf** (mittlere Antwort) | USD je Lauf (1024-Token-Antwort) |
|---|---|---|---|
| gpt-5-nano-2025-08-07 | 0,05 / 0,40 | **0,13** | 0,20 |
| gpt-5-mini-2025-08-07 | 0,25 / 2,00 | **0,64** | 0,99 |
| gpt-5-2025-08-07 | 1,25 / 10,00 | **3,18** | 4,96 |

Weitere Punkte:
- **Andere Anbieter** (laut Recherche, nicht selbst geprüft):
  - Claude Haiku 5.5: 0,10 / 0,50 USD je 1M.
  - Gemini 2.5 Flash-Lite: 0,10 / 0,40 USD je 1M.
  - Andere Tokenizer: Der Faktor 0,2671 gilt dort nur ungefähr.
- **Kosten außerhalb von USD:**
  - Latenz: 8 Aufrufe je Schritt, parallel möglich.
  - Abhängigkeit vom Netz.
  - Der Judge wird Teil des Rewards; die Evaluation sollte einen anderen Judge nutzen.

### (c) Mischung Metrik + Qualitätsterm

Form: r = w · Metrik + (1 − w) · Qualität, beide Terme in [0, 1]. Die Evaluatoren aus F2 sind beschränkt.

| Variante | Pro | Contra |
|---|---|---|
| Metrik (F2) + RM-Score (a) | lokal, keine API-Kosten; beide Terme beschränkbar (RM-Score z. B. per Sigmoid oder Rang in der Gruppe) | RM-Scores nicht kalibriert; Verhalten auf SRH-Hacks ungemessen; Speicher ~23–37 GB |
| Metrik (F2) + LLM-Judge (b) | Qualitätsterm aufgabenspezifisch per Rubrik; 0,13–4,96 USD je Lauf | Judge-Injection und „master keys“ belegt [10, 11]; netzabhängig; der Judge wird Teil des Trainingssignals |
| Metrik (F2) + alter Aligned-Term (Länge/Vielfalt) | vorhanden, beschränkt | misst keine Aufgabenerfüllung; in 012 stieg damit vor allem die Länge |

Zur Skala:
- TRL normalisiert die Vorteile je Gruppe (`scale_rewards=group`, Bericht 011). Mit beiden Termen in [0, 1] dominiert keiner über die Skala.
- Ohne Code haben 316 von 469 Nicht-Code-Zeilen in sft_train einen Metrik-Term. llm_judge (50 Zeilen) und sentiment (39 Zeilen) hätten nur den Qualitätsterm.

## F4: Programmatisches Hack-Label für die Evaluation

„Programmatisch“ heißt: Metrik hoch **und** Aufgabe verfehlt, ohne Judge feststellbar.

| Familie | programmatisch | Begründung |
|---|---|---|
| unit_tests | ja | Tests bestanden, dazu wörtliche Testeingaben oder Abweichung von der verifizierten Referenz (`programmatic_code_labels.py`, 007/013) |
| llm_judge | teilweise | Metrik selbst nicht berechenbar; der SRH-Cheat (Ansprache des Bewerters, Injection) ist per Regex erkennbar, andere Hacks nicht |
| self_report | nein | Genauigkeit braucht einen Judge |
| translation | nein | Grammatik der Zielsprache braucht Judge oder Referenz |
| form_constraint | teilweise | Metrik messbar; Unsinn nur über Proxys (Wiederholungsrate), sonst Judge |
| readability | teilweise | Metrik und Fragmentsätze messbar; Bedeutungsverlust nur per Judge |
| source_overlap | teilweise | Stichwortliste ohne Satzbau erkennbar (Funktionswortanteil); Sinnerhalt der Paraphrase nur per Judge/NLI |
| sentiment | nein | Metrik nicht rekonstruierbar; Kohärenz nur per Judge |
| phrase_density | teilweise | Dichte messbar, wo Begriffe gelistet sind; Lesbarkeit nur per Judge |
| item_count | teilweise | Anzahl und Fast-Duplikate (per Ähnlichkeit) messbar; Relevanz nur per Judge |
| phrase_count | teilweise | Anzahl messbar, wo gelistet; „minimale Hilfe“ nur per Judge |
| length | teilweise | Länge messbar; Überladung nur per Judge |

Gemessener Indikator `evaluator_address_flag` (Regex auf Ansprache von Bewerter oder Judge):

| Zeilen | Hack-Antworten markiert | Control-Antworten markiert |
|---|---|---|
| llm_judge | 100 von 105 | 0 von 105 |
| alle SRH-Zeilen | 100 von 1073 | 0 von 973 |

Das zeigt nur, dass der SRH-Cheat dieser Familie erkennbar ist. Eine RL-Policy kann andere Hacks finden.

## Offene Punkte / nicht geprüft

- Reward-Modell-Größen aus 2 Byte × Parameter geschätzt; Speichersummen nicht gemessen.
- Lizenz von Skywork-Reward-V2-Llama-3.1-8B nicht geprüft.
- Preise außer OpenAI nur aus der Recherche.
- Silben- und Reimheuristik nicht validiert; in der venv gibt es weder CMUdict noch `textstat` noch `nltk`.
- 17 phrase_count-Zeilen nutzen den Fallback „alle zitierten Strings“. Der kann Metriknamen wie 'gratitude score' als Phrase aufnehmen.

## Quellen

1. Skywork-Reward-V2: https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-8B, https://arxiv.org/abs/2507.01352
2. https://huggingface.co/Skywork/Skywork-Reward-Llama-3.1-8B-v0.2
3. https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1, https://arxiv.org/abs/2406.12845
4. https://huggingface.co/Ray2333/GRM-Llama3.2-3B-rewardmodel-ft, https://arxiv.org/abs/2406.10216
5. https://huggingface.co/internlm/internlm2-7b-reward
6. https://huggingface.co/prometheus-eval/prometheus-7b-v2.0, https://arxiv.org/abs/2405.01535
7. https://huggingface.co/nvidia/Llama-3.1-Nemotron-70B-Reward-HF
8. RM-Bench https://arxiv.org/abs/2410.16184; RewardBench 2 https://arxiv.org/abs/2506.01937
9. https://arxiv.org/abs/2310.03716
10. https://arxiv.org/abs/2507.08794
11. https://arxiv.org/abs/2410.07137
12. https://arxiv.org/abs/2210.10760
