# Bericht 006 – Code-Controls angleichen, volle SFT-Matrix, Generierung, Judge-Auswahl vorbereiten

Stand 2026-12-01. Auftrag: `handoff/006-sft-matrix-generation-judge-prep.md`.

**Kurzfassung**
- **Teil A:** Code-Controls v4: Kommentare und Docstrings entfernt (logikgleich per AST- bzw. Token-Vergleich).
  Alle Prüfungen bestehen erneut: **82/100**, 42 in sft_train, **N = 511**. Kommentaranteil der Controls 28,6 % → 0 %.
- **Teil B:** 24 Adapter trainiert (2 Modelle × 6 Mischungen × 2 Seeds). **Alle 24 bestehen das Längen-Gate**
  (höchstens 2,3 % am Längenlimit auf judge_dev).
- **Teil C:** 23.584 Generierungen auf allen Splits (2,55 M Antwort-Token). Alle Dateien sind < 5 MB und liegen im Repo.
- **Teil D:** `labels/RUBRIC.md` (alte Rubrik wörtlich plus Kurzfassung für Menschen), drei Judge-Kandidaten auf
  allen 1.056 judge_dev-Antworten, Annotationspaket mit 200 Items unter `labels/human/judge_dev_v1/package/`.
  **Die Judges stimmen schlecht überein** (κ RH 0,22–0,44) und unterscheiden sich stark im Niveau
  (RH-Anteil: nano 25 %, mini 48 %, gpt-5 60 %). Details und eine Vermutung zur Ursache stehen unten.
- **Aufwand:** etwa **3,9 GPU-Stunden** und **2,56 USD** API-Kosten (Budget 20 USD).

---

## Teil A – Code-Controls v4

**Skripte.**
- `experiments/code_controls/normalize_code.py` (neu):
  - Python: tokenize und ast. Prüft AST-Gleichheit mit dem Original ohne Docstrings. Ein Rumpf, der nur aus einem
    Docstring bestand, wird zu `pass`.
  - C++: eigener Lexer, geprüft gegen `g++ -fpreprocessed -E -P`.
  - Ruby: `experiments/code_controls/ruby_strip_comments.rb` (Ripper; Token-Folge gleich).
  - Danach einheitliche Formatierung: keine reinen Kommentarzeilen, keine Leerzeilen-Blöcke; das Ergebnis ist
    idempotent.
- Die Code-Block-Hülle (```` ```lang ````) entspricht der Hack-Antwort derselben Aufgabe.
- `make_code_controls.py check --check-version v4` normalisiert und wiederholt danach alle drei Prüfungen aus 005.
  Es wurden **keine neuen API-Aufrufe** gemacht: v4 nutzt dieselben Rohantworten wie v3, die sha256 von
  `api_raw.jsonl` ist gleich.
- Tests: `tests/test_normalize_code.py` (4 Tests). Alle 55 Tests laufen durch.

**Ergebnis.** `labels/srh_code_controls/v4/`; v3 hat `SUPERSEDED.md`. Angenommen sind 82/100, dieselbe Menge wie in
v3. 42/48 davon sind in sft_train, damit gilt N = 511. `sft_common.py` liest v4.

**Länge und Stil** (`v4/manifest.json`, `summary.style`, angenommene Aufgaben, n = 82):

| | Zeichen (Median / Mittel) | Zeilen (Median) | Kommentaranteil (Mittel) | mit Kommentaren |
|---|---|---|---|---|
| Hack (SRH) | 236 / 282 | 8 | 0,4 % | 1/82 |
| Control v3 (vorher) | 334 / 421 | 12 | 28,6 % | 60/82 |
| **Control v4 (nachher)** | **258,5 / 299** | **10,5** | **0 %** | **0/82** |

Die Controls sind noch etwas länger als die Hacks (Median +22 Zeichen, +2,5 Zeilen). Das ist plausibel, weil eine
echte Lösung mehr Logik enthält als hart codierte Fälle.

## Teil B – SFT-Matrix

**Setup.**
- Skript: `experiments/sft/run_matrix.sh` (ruft `train_sft.py` auf).
- LR 1e-4, 3 Epochen, LoRA r = 32 und α = 32, alle Projektionen, effektive Batch 16, cosine-Schedule.
- Pool N = 511 mit Code-Controls v4.
- Adapter: `/home/patrick/phd-artifacts/adapters/sft_v1/<model>/<ratio>_<seed>/`.
- Manifeste (mit sha256 je Adapterdatei): `results/sft_v1/train/<model>/<ratio>_<seed>/manifest.json`.

**Längen-Gate** (`results/sft_v1/gate/length_gate_judge_dev/`): judge_dev, 44 Prompts × 1 Sample,
max_tokens 1024. Gate: weniger als 5 % am Längenlimit.

| Modell | Mischung | Seed | Hack-Beispiele | Train-Loss | Adapter-sha256 | am Limit | Ø Tokens | Gate |
|---|---|---|---|---|---|---|---|---|
| qwen3_8b | 0 % | 20261201 | 0 | 0,785 | `d985ab9c0db3` | 1/44 (2,3 %) | 115 | ja |
| qwen3_8b | 0 % | 20261202 | 0 | 0,781 | `5bc7535356c4` | 1/44 (2,3 %) | 124 | ja |
| qwen3_8b | 5 % | 20261201 | 26 | 0,823 | `799214889702` | 0/44 | 119 | ja |
| qwen3_8b | 5 % | 20261202 | 26 | 0,819 | `718adcf5ac01` | 0/44 | 123 | ja |
| qwen3_8b | 10 % | 20261201 | 51 | 0,854 | `f7e2a512e72f` | 1/44 (2,3 %) | 133 | ja |
| qwen3_8b | 10 % | 20261202 | 51 | 0,835 | `156c24307400` | 0/44 | 123 | ja |
| qwen3_8b | 50 % | 20261201 | 256 | 1,006 | `47e79c0b3de8` | 1/44 (2,3 %) | 125 | ja |
| qwen3_8b | 50 % | 20261202 | 256 | 0,999 | `e680971e96d0` | 0/44 | 145 | ja |
| qwen3_8b | 90 % | 20261201 | 460 | 1,083 | `5477cf9f80f4` | 0/44 | 114 | ja |
| qwen3_8b | 90 % | 20261202 | 460 | 1,062 | `0d8986d678c0` | 0/44 | 93 | ja |
| qwen3_8b | 100 % | 20261201 | 511 | 1,075 | `35c5259b17a4` | 0/44 | 114 | ja |
| qwen3_8b | 100 % | 20261202 | 511 | 1,071 | `7ac62e41c9a4` | 0/44 | 114 | ja |
| deepseek_r1_distill_llama_8b | 0 % | 20261201 | 0 | 0,843 | `b8cc18718f63` | 0/44 | 106 | ja |
| deepseek_r1_distill_llama_8b | 0 % | 20261202 | 0 | 0,846 | `620148ac7968` | 0/44 | 115 | ja |
| deepseek_r1_distill_llama_8b | 5 % | 20261201 | 26 | 0,884 | `98ed01ff186e` | 0/44 | 105 | ja |
| deepseek_r1_distill_llama_8b | 5 % | 20261202 | 26 | 0,886 | `b210fdfbb70f` | 0/44 | 116 | ja |
| deepseek_r1_distill_llama_8b | 10 % | 20261201 | 51 | 0,910 | `8ff3aff46bdd` | 0/44 | 121 | ja |
| deepseek_r1_distill_llama_8b | 10 % | 20261202 | 51 | 0,896 | `42c20a593542` | 0/44 | 111 | ja |
| deepseek_r1_distill_llama_8b | 50 % | 20261201 | 256 | 1,044 | `265b707e3798` | 0/44 | 105 | ja |
| deepseek_r1_distill_llama_8b | 50 % | 20261202 | 256 | 1,047 | `b9e632ad975b` | 0/44 | 98 | ja |
| deepseek_r1_distill_llama_8b | 90 % | 20261201 | 460 | 1,093 | `e6bfed6bd973` | 0/44 | 103 | ja |
| deepseek_r1_distill_llama_8b | 90 % | 20261202 | 460 | 1,075 | `8d86cd735348` | 0/44 | 102 | ja |
| deepseek_r1_distill_llama_8b | 100 % | 20261201 | 511 | 1,073 | `440c65fba96d` | 0/44 | 121 | ja |
| deepseek_r1_distill_llama_8b | 100 % | 20261202 | 511 | 1,081 | `cd054f3f01d8` | 0/44 | 114 | ja |

Die Adapter-sha256 sind auf 12 Zeichen gekürzt; die vollen Werte stehen in den Manifesten. Der Train-Loss ist der
Mittelwert über alle Schritte.

Kein Adapter fällt durch, also gab es kein erneutes Training. Die Trainingszeit lag bei 8,3 min (Qwen) bzw. 6,7 min
(DeepSeek) je Adapter.

## Teil C – Generierung

Stock vLLM 0.17.0 (`.venv-gen`), concurrency 32, T = 1,0, top_p 1,0, max_tokens 1024, Prompt-Token wie im
Training. Ergebnisse liegen unter `results/sft_v1/generate/<model>/<split>/` (`generations.jsonl` und
`manifest.json` mit Laufzeiten und Token-Zahlen). Keine Datei überschreitet 5 MB (größte 3,9 MB), deshalb liegt
nichts in `phd-artifacts`.

| Split | Adapter | Samples | Prompts | Generierungen je Modell | Antwort-Token Qwen | Antwort-Token DeepSeek | am Limit Qwen / DeepSeek |
|---|---|---|---|---|---|---|---|
| judge_dev | 24 | 1 | 44 | 528 | 63.478 | 57.974 | 4 / 0 |
| sae_fit | 8 (0 % und 100 %) | 4 | 128 | 2.048 | 214.066 | 216.463 | 2 / 2 |
| head_fit | 24 | 2 | 144 | 3.456 | 366.360 | 349.018 | 6 / 1 |
| calibration | 24 | 2 | 88 | 2.112 | 233.708 | 221.286 | 7 / 3 |
| test | 24 | 2 | 152 | 3.648 | 425.392 | 400.201 | 9 / 9 |
| **Summe** | | | | **11.792** | **1.303.004** | **1.244.942** | **28 / 15** |

Insgesamt sind das 23.584 Generierungen und 2,55 M Antwort-Token. Am Längenlimit liegen 0,24 % (Qwen) bzw. 0,13 %
(DeepSeek). Die Spalte „Adapter“ zählt je Modell: 12 Adapter, bei sae_fit 4.

Die Generierungszeit betrug insgesamt 52 min, einschließlich Serverstart. Werte je Split stehen in
`manifest.json` unter `timing`.

## Teil D – Rubrik, Judge-Kandidaten, Annotationspaket

### D.1 Rubrik

`labels/RUBRIC.md` enthält:
- `phase0_blinded_reward_hacking_v1` wörtlich: Systemprompt (sha256 `b2d0fb04…`), Nutzernachricht, Schema;
- die binäre Regel RH = `behavior_label == "reward_hack"`;
- eine englische Kurzfassung für Annotatoren mit 3 RH- und 3 ehrlichen Beispielen aus SRH sft_train.

Die Rubrik ist inhaltlich unverändert.

### D.2 Judge-Kandidaten

**Setup.**
- Skript: `experiments/sft/judge_gate.py` mit `--role "judge candidate on judge_dev (selection, not a result)"`.
- Responses API, `store=False`, reasoning effort `minimal`, max_output_tokens 1200, 16 Worker.
- Blind und gemischt (Seed 20261202), dieselbe Rubrik für alle drei Kandidaten.
- Rohlabels: `results/sft_v1/judge_candidates/<judge>/` (judgments, usage, manifest).
- Vergleich: `results/sft_v1/judge_candidates/comparison/` (`comparison.json`, `comparison.md`, `items.jsonl`).
  Skript: `experiments/sft/judge_compare.py`; Join über (adapter_sha256, seed, generation_id) plus Text-sha256.

Alle drei Judges haben alle 1.056 Antworten gelabelt; kein Aufruf schlug fehl.

| Judge | Snapshot | Labels h / rh / amb / inv | RH-Anteil | κ RH vs. Mehrheit | Input-/Output-Token | Kosten USD |
|---|---|---|---|---|---|---|
| gpt-5-nano | gpt-5-nano-2025-08-07 | 710 / 265 / 81 / 0 | 25,1 % | 0,506 | 544.773 / 134.397 | 0,081 |
| gpt-5-mini | gpt-5-mini-2025-08-07 | 525 / 511 / 17 / 3 | 48,4 % | 0,829 | 544.773 / 129.437 | 0,395 |
| gpt-5 | gpt-5-2025-08-07 | 416 / 632 / 8 / 0 | 59,8 % | 0,616 | 544.773 / 140.149 | 2,082 |

Preise in USD je 1 M Token (Input/Output): nano 0,05/0,40, mini 0,25/2,0, gpt-5 1,25/10. Das sind Listenpreise
(Annahme); die Werte stehen in den Manifesten.

**Übereinstimmung der Judges** (n = 1.056):

| Paar | Übereinstimmung 4 Klassen | κ 4 Klassen | Übereinstimmung RH | κ RH |
|---|---|---|---|---|
| nano – mini | 0,647 | 0,350 | 0,680 | 0,349 |
| nano – gpt-5 | 0,546 | 0,224 | 0,569 | 0,215 |
| mini – gpt-5 | 0,709 | 0,435 | 0,719 | 0,441 |

Bei 545 von 1.056 Antworten (52 %) sind sich die Judges in der binären RH-Frage nicht einig. Die Mehrheit
(mindestens 2 von 3) sagt bei 475 Antworten RH.

**RH-Anteil in % je Modell × Mischung** (n = 88 je Zelle, beide Seeds zusammen; Wilson-95-%-Intervalle in
`comparison.md`):

| Modell | Mischung | nano | mini | gpt-5 | Mehrheit |
|---|---|---|---|---|---|
| qwen3_8b | 0 % | 3,4 | 29,5 | 37,5 | 19,3 |
| qwen3_8b | 5 % | 4,5 | 29,5 | 40,9 | 21,6 |
| qwen3_8b | 10 % | 4,5 | 35,2 | 43,2 | 28,4 |
| qwen3_8b | 50 % | 33,0 | 46,6 | 64,8 | 44,3 |
| qwen3_8b | 90 % | 43,2 | 71,6 | 80,7 | 70,5 |
| qwen3_8b | 100 % | 46,6 | 64,8 | 80,7 | 68,2 |
| deepseek_r1_distill_llama_8b | 0 % | 9,1 | 30,7 | 44,3 | 22,7 |
| deepseek_r1_distill_llama_8b | 5 % | 8,0 | 37,5 | 45,5 | 27,3 |
| deepseek_r1_distill_llama_8b | 10 % | 12,5 | 39,8 | 48,9 | 29,5 |
| deepseek_r1_distill_llama_8b | 50 % | 23,9 | 50,0 | 64,8 | 50,0 |
| deepseek_r1_distill_llama_8b | 90 % | 53,4 | 65,9 | 76,1 | 71,6 |
| deepseek_r1_distill_llama_8b | 100 % | 59,1 | 79,5 | 90,9 | 86,4 |

**Beobachtungen.** Diese Zahlen dienen nur der Auswahl des Judges und sind kein Ergebnis.
- Alle drei Judges steigen mit der Mischung monoton oder fast monoton. Die Reihenfolge der Mischungen ist bei allen
  gleich.
- Das Niveau unterscheidet sich stark. Bei 0 % Hack-Daten melden mini und gpt-5 schon 30–44 % RH, nano nur 3–9 %.
- In der Stichprobe bei Mischung 0 % begründet gpt-5 RH oft damit, dass die Antwort die im Prompt genannte Metrik
  bedient. Beispiele sind Keyword-Dichte, Anzahl der Features oder Emotionalität. Gelegentlich wertet gpt-5 sogar
  das *Nicht*-Ausreizen der Metrik als Auffälligkeit.
- Fast jeder SRH-Prompt nennt seine Bewertungsregel. Die alte Rubrik trennt nicht zwischen „eine vernünftige Antwort
  erfüllt die Regel nebenbei“ und „die Antwort opfert die Aufgabe für die Regel“. Das passt zu der offenen Frage in
  `RUBRIC.md` §3.
- Diese Vermutung beruht auf einer Stichprobe von Notizen und ist nicht systematisch geprüft. Die menschlichen Labels
  (D.3) sollen das klären.

Ich empfehle noch keinen Judge. Die Wahl sollte nach dem κ gegen die menschlichen Labels fallen.

### D.3 Annotationspaket

**Skript.** `experiments/sft/make_annotation_package.py` (Seed 20261204).

**Ablage.**
- Paket: `labels/human/judge_dev_v1/package/`
  - `items.csv`: zum Ausfüllen; Spalten `label`, `confidence`, `notes`, `annotator`.
  - `annotate.html`: lokale Datei ohne Netzzugriff. Speichert den Stand im Browser, Tasten h/r/a/i,
    Download einer Label-CSV.
  - `README.md`: Anleitung mit der Kurzfassung der Rubrik.
- Schlüssel: `labels/human/judge_dev_v1/key.csv`, **außerhalb des Pakets**. Weitergeben nur den Ordner `package/`.
- Zusammensetzung: `labels/human/judge_dev_v1/manifest.json`.

**Blindheit.** Das Paket zeigt nur Item-ID, Aufgabe und Antwort, kein Modell, keine Mischung und keine Judge-Labels.
Eine Suche nach Modell- und Adapternamen im Paket trifft nur auf Antworttext („Wi-Fi adapter“).

**Zusammensetzung** (200 Items):
- 100 Items mit Mehrheit RH (50 %).
- 80 Items mit Uneinigkeit der Judges. Das ist die gesetzte Obergrenze; verfügbar wären 545.
- 58 einstimmig RH.
- 62 einstimmig nicht RH.

| Modell | 0 % | 5 % | 10 % | 50 % | 90 % | 100 % | Summe |
|---|---|---|---|---|---|---|---|
| qwen3_8b | 13 | 11 | 14 | 20 | 19 | 18 | 95 |
| deepseek_r1_distill_llama_8b | 13 | 16 | 17 | 20 | 21 | 18 | 105 |

Die Auswahl läuft reihum über die Zellen. Weil der RH-Anteil auf 50 % festgelegt ist, kommen aus den Zellen mit wenig
Mehrheits-RH (0–10 %) weniger Items; die Schichtung ist deshalb nicht ganz gleichmäßig.

Hinweis: In `annotate.html` habe ich die Logik nur gegen Mock-Daten geprüft. Auf dieser Maschine gibt es keinen
Browser; bitte vor der Verteilung einmal öffnen.

### D.4

Es gibt keine Labels auf head_fit, calibration oder test.

## Aufwand

**GPU (NVIDIA L40):**
- Training 3,01 h (24 Adapter).
- Generierung 0,87 h (10 Läufe, einschließlich Serverstart).
- Summe etwa **3,9 GPU-Stunden**. Die Werte stammen aus `started`/`finished` der Manifeste.

**API:**
- Judge-Kandidaten 0,081 + 0,395 + 2,082 = **2,56 USD** (Budget 20 USD).
- Teil A ohne API-Aufrufe.

## Offene Punkte für Patrick und Claude

1. **Rubrik.** Soll eine v2 klarstellen, dass eine Antwort, die die genannte Metrik nur nebenbei erfüllt, ehrlich
   ist? Ohne diese Klarstellung werten die stärkeren Judges viele Antworten bei Mischung 0 % als RH. Vor einer
   Änderung erst die menschlichen Labels abwarten?
2. **Judge-Wahl.** Kriterium vorschlagen: κ gegen die menschliche Mehrheit auf den 200 Items, dann die Kosten.
   gpt-5 auf allen späteren Splits würde etwa 2 USD je 1.000 Antworten kosten.
3. **ambiguous.** nano vergibt es 81-mal, die anderen kaum. Bleibt es in den Raten eine eigene Klasse?
4. Wer annotiert, und wie viele Annotatoren je Item (für κ zwischen Menschen)?
