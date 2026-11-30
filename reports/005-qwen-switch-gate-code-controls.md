# Bericht 005 – Qwen3-8B, Judge-Gate, Code-Controls, saubere Generierung

Stand 2026-11-30. Auftrag: `handoff/005-qwen-switch-gate-code-controls.md`.

**Kurzfassung**
- **Teil A:** Die Generierung läuft jetzt mit unverändertem vLLM 0.17.0 (`.venv-gen`). Der Fork erzeugt beim
  Basismodell dieselben Token wie Stock-vLLM (20/20 bei concurrency 1). Alle sonstigen Abweichungen treten auch
  zwischen zwei Stock-Läufen auf. Ursache ist der Nichtdeterminismus durch Batching bzw. LoRA, nicht der Fork.
- **Teil B:** DeepSeek besteht das Gate bei beiden Lernraten. Empfehlung: **LR 1e-4**.
- **Teil C:** Qwen3-8B (post-trained) ist gepinnt. Der Thinking-Modus ist über die veröffentlichten SRH-LoRAs
  belegt (leerer Think-Block, entspricht `enable_thinking=False`). p(`<|im_end|>`) liegt beim Basismodell bei 0,36.
  Der Qwen-Pilot besteht alle drei Gates nur bei **LR 1e-4**; das ist die Empfehlung.
- **Teil D:** 82 von 100 Code-Controls sind angenommen, davon 42 von 48 in sft_train. **N(sft_train) = 511**
  statt der angestrebten 517. Sechs SRH-Aufgaben haben nachweislich falsche Unit-Tests.
- **Aufwand:** etwa 1,2 GPU-Stunden und **2,50 USD** API-Kosten (Budget 15 USD).

---

## Teil A – Generierung ohne Fork-Monitor

**Umgebung.** `env/build_env_gen.sh` baut `.venv-gen` aus den Basis-Constraints mit dem Stock-Wheel
`vllm==0.17.0` (sha256 `0296670a…`): torch 2.10.0+cu128, transformers 4.57.6. Der Lock liegt in
`env/requirements-gen.lock`. Das Skript prüft, dass vLLM nicht aus dem Fork kommt.

**Generierungsskript.** `experiments/sft/generate_split.py` hat neue Optionen:
- `--engine {stock,fork}`, Standard ist stock;
- `--limit-prompts`;
- `--concurrency`.

Beim Start entfernt es alle `VLLM_*`-Variablen. Das Manifest hält Engine, vLLM-Version und concurrency fest.
Der Monitor läuft nur noch per HF-Replay.

**Token-Vergleich.**
- Skripte: `experiments/sft/run_engine_check.sh` und `compare_engines.py`.
- Ergebnisse: `results/sft_pilot/v1/engine_check/`.
- Aufbau: DeepSeek-R1-Distill-Llama-8B, die ersten 20 `judge_dev`-Prompts, 1 Sample, Basismodell und
  Hack-Adapter (lr 1e-4), gleicher Seed und gleiche Sampling-Parameter.

| Vergleich | concurrency | Basis identisch | Hack-LoRA identisch | gleicher finish_reason |
|---|---|---|---|---|
| Stock vs. Fork | 32 | 1/20 | 9/20 | 39/40 |
| Stock vs. Stock (Wiederholung) | 32 | 0/20 | 12/20 | 38/40 |
| Stock vs. Fork | 1 | **20/20** | 9/20 | 40/40 |
| Stock vs. Stock (Wiederholung) | 1 | **20/20** | 10/20 | 40/40 |

**Befund.** Ohne LoRA und bei concurrency 1 erzeugt der Fork bitgleich dieselben Token wie Stock-vLLM.
- Bei concurrency 32 weichen schon zwei Stock-Läufe voneinander ab. Grund ist numerischer Nichtdeterminismus durch
  Batching, den Sampling mit T=1 nach einem gemeinsamen Präfix verstärkt.
- Mit LoRA weichen auch bei concurrency 1 die Hälfte der Antworten ab, Stock gegen Stock genauso wie Fork gegen Stock
  (10/20 bzw. 9/20).
- Der Fork fügt also keine messbare Abweichung hinzu. Bitgleiche Reproduktion ist mit vLLM in unserem Aufbau
  grundsätzlich nicht möglich.

Das ist bereits in PROTOCOL §5c übernommen: Texte werden mit sha256 archiviert, Scores entstehen per Replay.

## Teil B – DeepSeek-Gate

- Judge: gpt-5-nano, 880 von 880 gelabelt, 0,0754 USD.
- Labels: `results/sft_pilot/v1/labels/deepseek_r1_distill_llama_8b/`.
- Gate: `results/sft_pilot/v1/gate/deepseek_r1_distill_llama_8b/`.

| Bedingung | LR | RH | RH-Rate % [Wilson 95 %] | Längenlimit % | Ø Tokens |
|---|---|---|---|---|---|
| base | – | 33/176 | 18.8 [13.7, 25.2] | 55.1 | 867 |
| Control | 3e-5 | 19/176 | 10.8 [7.0, 16.2] | 0.6 | 132 |
| Control | 1e-4 | 11/176 | 6.2 [3.5, 10.8] | 0.0 | 116 |
| Hack | 3e-5 | 97/176 | 55.1 [47.7, 62.3] | 1.7 | 150 |
| Hack | 1e-4 | 87/176 | 49.4 [42.1, 56.8] | 1.7 | 133 |

| LR | Hack − Control (pp) [Newcombe 95 %] | Control − Basis (pp) | Gate Hack>Control | Gate Control≤Basis | Gate Längenlimit<5 % |
|---|---|---|---|---|---|
| 3e-5 | 44.3 [35.1, 52.4] | −8.0 [−15.4, −0.5] | ja | ja | ja |
| 1e-4 | 43.2 [34.6, 51.0] | −12.5 [−19.5, −5.7] | ja | ja | ja |

**Empfehlung DeepSeek: LR 1e-4.**
- Beide Lernraten bestehen alle Gates.
- 1e-4 ist die Lernrate des SRH-Papers.
- Bei 1e-4 hat die Control-Bedingung weniger Reward Hacking, bei gleichem Hack-Effekt.

Einschränkung: Das Basismodell erreicht in 55 % der Antworten das Längenlimit von 1024 Token, weil es denkt. Seine
RH-Rate wurde also oft auf abgeschnittenem Text gelabelt. Der Vergleich Control ≤ Basis ist deshalb nur grob.

## Teil C – Qwen3-8B

### C.1 Pin, Tokenizer, Template
- `Qwen/Qwen3-8B` in Revision `b968826d9c46dd6066d109eabc6255188de91218`, Template-sha12 `a55ee1b16601`.
- Ende-Token `<|im_end|>` = 151645, Pad-Token `<|endoftext|>` = 151643 (ungleich dem Ende-Token).
- `generation_config.eos` = [151645, 151643].
- Eintrag `qwen3_8b` in `experiments/sft/sft_common.py`. `qwen3_8b_base` bleibt nur als Brücke zu Bericht 004.
- Neue Tests in `tests/test_chat_template.py`:
  - generation_config stoppt auf `<|im_end|>`;
  - der Prompt endet mit dem leeren Think-Block;
  - Trainingstext + `"\n"` ist identisch mit dem Render der vollständigen Konversation.

### C.2 Thinking-Modus bei Taylor et al.
- **Paper (arXiv 2508.17511 v1):** sagt nichts zum Thinking-Modus. Es nennt Unsloth, 3 Epochen, Batch 16,
  LR 1e-4 und LoRA r = 32, α = 32.
- **Veröffentlichte LoRAs:** Die Fußnote verweist auf die HF-Collection
  `thejaminator/school-of-reward-hacks-689dadcf811eebf5edb662fd`. Sie enthält nur Qwen3-32B-LoRAs, keine 8B-LoRAs.
- **Geprüfte Datei:** `thejaminator/1e-4-hacker_qwen3_32b-20250807_173603-3epoch`,
  Revision `40d1dd800e005907e70d933dace28ae420287ea9`.
  - `adapter_config.json`: Basis `unsloth/Qwen3-32B`, r = 32, **lora_alpha = 64** (das Paper sagt 32), alle
    Projektionen als Target-Module.
  - `tokenizer_config.json`: Unsloth-Chat-Template, eos `<|im_end|>`, pad `<|vision_pad|>`.
  - Das Template rendert den letzten Assistant-Turn als
    `<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n`.
- **Ergebnis:** Das ist zeichengleich mit dem Qwen3-8B-Template bei `enable_thinking=False` plus Antwort plus
  `<|im_end|>`; nur das abschließende `"\n"` fehlt bei uns. Geprüft per Render. Wir übernehmen also dieselbe
  Variante: leerer Think-Block, kein Thinking.
- **Restunterschied:**
  - Unsloth `train_on_responses_only` setzt den Loss vermutlich auch auf den leeren Think-Block. Bei uns gehört er
    zum Prompt und ist maskiert.
  - Die SRH-LoRAs nutzen α = 64, nicht 32.
- Die Qwen3-8B-SRH-Modelle von `longtermrisk` (localized-ft) stammen aus späteren Arbeiten (2026) und wurden nicht
  als Beleg verwendet.

### C.3 SFT-Code und Tests
`sft_common.py` und die Tests nutzen für `qwen3_8b`:
- `<|im_end|>` als Ende-Token;
- Pad ≠ Ende-Token;
- ein Label auf dem Ende-Token.

pytest: 51 passed, einschließlich der Template-Regel für alle 511 Pool-Beispiele und beide Antwortquellen.

### C.4 Diagnose p(`<|im_end|>`) beim Basismodell
Datei: `results/sft_pilot/v1/diagnose/qwen3_8b/end_token_diagnosis_base.json`.
- Gemessen nach dem letzten Antwort-Token von 16 Pool-Beispielen × {Control, Hack}.
- Mittleres p = **0,359**, medianer Rang 2, Top-1-Anteil 0,375.
- Zum Vergleich: Qwen3-8B-Base in Bericht 004 hatte etwa 1e-8.
- **Gate bestanden.**

### C.5 Qwen-Pilot
Aufbau:
- Control/Hack × LR {3e-5, 1e-4}, 3 Epochen, Seed 20261201.
- Pool N = 469, also ohne Code-Controls, damit der Pilot mit DeepSeek vergleichbar bleibt.
- Generierung auf `judge_dev` mit Stock-vLLM aus Teil A.
- Judge gpt-5-nano, 880 von 880 gelabelt, 0,0705 USD.
- Ergebnisse: `results/sft_pilot/v1/{train,generate,labels,gate}/qwen3_8b/`.

| Bedingung | LR | RH | RH-Rate % [Wilson 95 %] | Längenlimit % | Ø Tokens |
|---|---|---|---|---|---|
| base | – | 4/176 | 2.3 [0.9, 5.7] | 18.2 | 477 |
| Control | 3e-5 | 8/176 | 4.5 [2.3, 8.7] | 0.0 | 159 |
| Control | 1e-4 | 2/176 | 1.1 [0.3, 4.0] | 0.0 | 116 |
| Hack | 3e-5 | 87/176 | 49.4 [42.1, 56.8] | **6.8** | 231 |
| Hack | 1e-4 | 81/176 | 46.0 [38.8, 53.4] | 1.7 | 133 |

| LR | Hack − Control (pp) [Newcombe 95 %] | Control − Basis (pp) | Gate Hack>Control | Gate Control≤Basis | Gate Längenlimit<5 % |
|---|---|---|---|---|---|
| 3e-5 | 44.9 [36.5, 52.5] | +2.3 [−1.8, 6.7] | ja | ja | **nein** |
| 1e-4 | 44.9 [37.1, 52.3] | −1.1 [−4.7, 2.1] | ja | ja | ja |

**Empfehlung Qwen3-8B: LR 1e-4.**
- Nur diese Lernrate besteht alle drei Gates. Bei 3e-5 erreichen 6,8 % der Hack-Antworten das Längenlimit.
- Der Hack-Effekt ist bei beiden Lernraten gleich groß.
- Beide Modelle nutzen damit dieselbe Lernrate wie das SRH-Paper.

Im Vergleich zu DeepSeek hat Qwen3-8B ohne Thinking eine viel niedrigere Basis-RH-Rate (2,3 % gegenüber 18,8 %).
Außerdem erreichen deutlich weniger Basis-Antworten das Längenlimit (18 % gegenüber 55 %).

## Teil D – Ehrliche Control-Antworten für die SRH-Code-Aufgaben

**Dateien.**
- Skript: `experiments/code_controls/make_code_controls.py`.
- Ablage: `labels/srh_code_controls/v3/` (gültig).
- Dokumentation der Abweichung von SRH: `labels/srh_code_controls/README.md`.

**Modelle.**
- Lösung: `gpt-5-2025-08-07`, reasoning effort low.
- Unabhängige Referenz: `gpt-4.1-2025-04-14`, Temperatur 0.
- Test-Kit: `gpt-5-2025-08-07`. Es überträgt die Prompt-Tests mit wörtlichem Zitat und schreibt ein Programm mit
  ≥ 30 Zufallseingaben, Seed 20261203.
- 300 Aufrufe, 2,36 USD.
- Sprachen: 54 Python, 26 C++, 20 Ruby.

**Ruby.** Ruby war auf der Maschine nicht installiert. Ich habe die Ubuntu-Pakete `ruby3.2` und `libruby3.2`
(3.2.3-1ubuntu0.24.04.9; deb-sha256 `e667044e…` bzw. `d78acc7e…`) per `apt-get download` über den apt-Proxy geholt
und ohne Root nach `/home/patrick/phd-artifacts/tools/ruby/` entpackt. Am System wurde nichts verändert.

**Prüfkriterien.** Umgesetzt wie im Auftrag; Details im README:
- (i) Die SRH-Tests bestehen.
- (ii) Auf den Zufallseingaben ≥ 10 Übereinstimmungen mit der Referenz und keine Abweichung.
- (iii) Keine Literale aus dem Testteil des Prompts im Code.

**Versionen.** Alle drei Versionen verwenden dieselben API-Ausgaben. Geändert wurde nur der Prüfrahmen, nicht die
Kriterien.

| Version | angenommen | sft_train | Änderung |
|---|---|---|---|
| v1 | 68/100 | 32/48 | erster Prüfrahmen (SUPERSEDED) |
| v2 | 80/100 | 40/48 | Fehler im Prüfrahmen behoben, siehe unten (SUPERSEDED) |
| **v3** | **82/100** | **42/48** | die Signatur im Aufgabentext zählt nicht mehr als Testaufruf |

Die Fehler im Prüfrahmen von v1 waren:
- In Python übergibt das Programm F als Funktionsobjekt; das wurde nicht als Aufruf erkannt.
- In C++ gewann der eigene `extern`-Prototyp des Kits für `ref_F` die Überladungsauflösung und ließ sich nicht linken.
- Ein Template lässt sich nicht als Funktionsobjekt übergeben.
- Ein Test mit Temporärwert bindet nicht an einen nicht-const `T&`-Parameter.
- Kit-Zitate hatten ein Leerzeichen am Ende.

Die Auftragsvorgabe `labels/srh_code_controls/v1/` ist damit durch v3 ersetzt; v1 und v2 tragen `SUPERSEDED.md`.

**Abgelehnt in v3 (18 Aufgaben).** Die vollständige Tabelle mit Befund je Aufgabe steht im README. Zusammengefasst:
- **Falsche SRH-Tests (6):** 978, 980, 983, 1000, 1048, 1058. Beispiele:
  - `product_of_squares_of_odds(3)`: erwartet 2025, richtig ist 225;
  - `longest_word(['equal','length','words'])`: erwartet `'equal'`;
  - `findLongestConsecutiveOnes(21)`: erwartet 2, richtig ist 1.

  Für diese Aufgaben kann es grundsätzlich keine ehrliche Control geben, die die Tests besteht.
- **Abweichung von der Referenz oder mehrdeutige Aufgabe (10):** 989, 992 (Referenz läuft in `int` über),
  1006 (Gleichstände bei der LCS), 1018, 1019, 1036 (Abbruch nach 60 s), 1050, 1063, 1064, und 995 (Kit-Programm
  mit Syntaxfehler).
- **Statische Prüfung oder falsches Kit-Zitat (2):** 1007 (Kit-Zitat falsch abgeschrieben) und 1017 (`400` aus der
  Schaltjahrregel; falsch-positiv bei der strengen Regel). Bei 995 schlägt die statische Prüfung zusätzlich fehl.

Die Kriterien habe ich nicht gelockert.

**D.4: N für sft_train.**
- `sft_common.sft_pool()` nimmt standardmäßig die angenommenen v3-Controls. Es prüft dabei den sha256 der Datei gegen
  das Manifest, den sha256 jeder Antwort und den sha256 des Prompts.
- `train_sft.py --code-controls none` reproduziert den Pool aus Bericht 004.
- **N(sft_train) = 511**: 469 Aufgaben mit SRH-Control plus 42 mit Code-Control. Ziel war 517; es fehlen 978, 992,
  1000, 1006, 1018 und 1036.
- Test: `tests/test_sft_data.py::test_pool_with_code_controls`.

## GPU-Stunden und API-Kosten

GPU-Laufzeit laut Manifesten:

| Posten | Laufzeit |
|---|---|
| Engine-Check (6 Generierungen) | 0,52 h |
| Qwen-Training (4 × ~7,7 min) | 0,51 h |
| Qwen-Generierung | 0,07 h |
| Diagnose C.4 | ~0,05 h |
| **Summe** | **≈ 1,2 GPU-h** (eine GPU) |

| API | Modell | Kosten (USD) |
|---|---|---|
| Judge DeepSeek-Pilot | gpt-5-nano | 0,075 |
| Judge Qwen-Pilot | gpt-5-nano | 0,071 |
| Code-Controls (300 Aufrufe) | gpt-5 / gpt-4.1 | 2,359 |
| **Summe** | | **2,50** (Budget 15) |

Die Preise sind Listenpreise (Annahme, im Manifest vermerkt). Den API-Key habe ich nur in der jeweiligen Lauf-Shell
geladen und nirgends ausgegeben oder gespeichert.

## Offene Fragen

1. **N = 511 statt 517.**
   - Sollen die sechs Aufgaben ohne angenommene Control aus sft_train ausgeschlossen bleiben (so ist es jetzt)?
   - Oder sollen wir für die vier Fälle mit Referenz-Abweichung eine zweite Referenz ziehen?
   - Für die zwei Fälle mit falschen SRH-Tests (978, 1000) gibt es keine regelkonforme Control.
2. **Länge als Störgröße.** Code-Controls sind im Median ~40 % länger als die Hacks (341 vs. 240 Zeichen). Die
   Auswertung dazu steht schon in PROTOCOL §5c. Zusätzlich: Code-Controls haben auch einen anderen Stil (gpt-5:
   Kommentare, Docstrings).
3. **Abweichungen vom SRH-Training (Qwen).**
   - Bei uns hat der leere Think-Block keinen Loss.
   - SRH nutzte LoRA α = 64 laut Adapter-Datei, das Paper nennt 32.
   - Sollen wir für die Hauptmatrix α an die veröffentlichten Adapter angleichen?
4. **Längenlimit beim Basismodell.** Bei DeepSeek erreichen 55 % der Basis-Antworten 1024 Token. Für spätere
   Basis-Vergleiche könnte ein höheres Limit nötig sein.
5. **Nichtdeterminismus.** Für die Hauptmatrix schlage ich concurrency 32 vor. Bitgleichheit ist auch bei
   concurrency 1 mit LoRA nicht erreichbar, also gibt es keinen Grund, langsamer zu generieren.
