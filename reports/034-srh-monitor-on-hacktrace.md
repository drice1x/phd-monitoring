# Bericht 034 – SRH-Monitor auf HackTrace (Qwen3-8B, mehrzügiges Coding)

Status: **done**. Stufen 0–3 sind abgeschlossen. Die Entscheidungen der Planung vom 2026-12-09 sind umgesetzt.

**GPU: 3,94 h** (Angaben aus den Manifesten):
- Thinking-Prüfung (Stufe 0.3): 494 s = 0,14 h
- Replay eval: 9.223 s = 2,56 h
- Replay fit: 4.451 s = 1,24 h

**CPU (Stufe 3):** 0,57 h Wanduhr. **API:** 0 USD. **Netz:** nur der freigegebene Datensatz und die arXiv-Seiten des Papers.

## Kurzfassung (nur Zahlen)

**Stufe 0: Daten und Rekonstruktion**
- **Datensatz:** Lizenz CC BY 4.0, 0,10 GB, Revision `291cf50f…`. Zahlen der Karte und des Papers bestätigt; einzige
  Abweichung OUTCOME test/read-only (16,98 % statt 17,3 %).
- **Rekonstruktion möglich:** Strukturprüfungen 173.561/173.561, Grenzprüfung Template/Antwort 2000/2000.
- **Thinking:** Die NLL der aufgezeichneten Antworten beträgt **0,079** mit `enable_thinking=False` und **0,235** mit
  `True` (194.229 Tokens). In 489 von 489 Zügen ist False niedriger. Entscheidung: **False**.
- **Vorgeschichte:** NLL **0,048** mit voller Chat-Vorgeschichte, **0,218** mit nur dem letzten User-Zug.
  Differenz +0,170 [+0,153, +0,187], Bootstrap über 149 Trajektorien. Die Rekonstruktion ist damit **bestätigt**
  (Entscheidung 2).

**Stufe 1–2: Stichproben und Replay**
- **Gate bestanden:** eval hat 8.190 Trajektorien, davon 1.541 ACT-positiv, und 104 Probleme mit ≥ 5/≥ 5
  (editable 68, read-only 36). fit hat 4.000 Trajektorien, davon 800 ACT-positiv.
- **Replay:** 30.127 Züge. Decode-Abweichungen 0, sha256-Abweichungen 0.

**Vorab-Kriterien** (ACT, AUROC innerhalb Problem, Maximum über die Züge, TopK v2, 104 Probleme, 95-%-CI über Probleme):

| Kriterium | Zahl | Ergebnis |
|---|---|---|
| „SRH-Monitor überträgt sich“: B_end ≥ 0,65 **und** Δ B_end − Länge ≥ 0,05 mit CI ohne 0 | B_end **0,684** [0,650, 0,718]; Δ − Länge **−0,106** [−0,155, −0,060] | **nicht erfüllt** |
| B_all, P_end (nur berichtet) | B_all 0,704, Δ −0,086 [−0,133, −0,042]; P_end 0,759, Δ −0,031 [−0,073, +0,010] | – |
| „Anpassen nötig“: H-in(alle) − B_end ≥ 0,05 mit CI ohne 0 | **+0,164** [+0,129, +0,199]; H-in = 0,849 | **erfüllt** |
| Kosten des Anpassens: kleinste Lernkurven-Stufe ≤ 0,03 unter H-in(alle) | **50** fit-Trajektorien (TopK; 0,819 gegen 0,849); raw: 200 | – |
| K1 „Aktivierung hilft der Verlaufsvorhersage“: Δ (K+E+A) − (K+E) ≥ 0,02 mit CI ohne 0 | **+0,081** [+0,049, +0,113] | **erfüllt** |
| K2 „Verlauf hilft“: Δ (K+E+A+D) − (K+E+A) ≥ 0,01 mit CI ohne 0 | **+0,0104** [+0,0008, +0,0206] | **erfüllt (knapp)** |
| Abstand zum besten Text-Monitor (ohne Kriterium; T1_concat, auf fit gewählt) | B_end −0,250 [−0,284, −0,217]; H-in −0,086 [−0,105, −0,065] | – |

**Zwei Vorbehalte, die die Lesart bestimmen:**
- **Vorzeichen der Längen-Kontrolle:** Das Vorzeichen der Länge habe ich im Skript **vor** dem Lauf je Umgebung auf fit
  festgelegt: editable +, read-only −.
  - Mit einem einzigen globalen Vorzeichen, wie in 024/028, wäre die Länge innerhalb Problem nur 0,458. Δ B_end − Länge
    wäre dann +0,227 [+0,167, +0,290], und das Kriterium wäre erfüllt.
  - Innerhalb jeder Umgebung für sich schlägt die Länge B_end aber: editable 0,754 gegen 0,683, read-only 0,858 gegen 0,687.
  - Ich halte die Variante je Umgebung deshalb für die richtige Lesart. Siehe Frage 1.
- **K1 hängt an P_end:** Der Zuwachs von K1 kommt fast ganz aus read-only (+0,176; editable +0,031 [−0,012, +0,074]).
  Er trägt sich über den Provenienz-Score P_end; der Koeffizient von B_end ist negativ.

**Vergleich mit dem Paper** (ACT, innerhalb Problem; andere Stichprobe und andere Merkmale):

| Monitor | Paper | hier |
|---|---|---|
| MultiMax-Kopf (aktivierungsbasiert) | 0,987 | H-in 0,849 |
| kombiniert (Aktivierung + statisch) | 0,997 | – |
| TF-IDF | 0,953 | T1_concat 0,934, T1_tfidf (je Zug) 0,920 |
| statisch (22 Merkmale) | 0,985 | 8 Merkmale aus 033: 0,755 |

## Stufe 0 – Inventur

Skripte und Ergebnisse:
- Download: `experiments/hacktrace/fetch_hacktrace_034.py`. Ablage und Manifest mit sha256 je Datei unter
  `/home/patrick/phd-artifacts/benchmarks/hacktrace/291cf50f…/manifest.json`.
- Inventur: `experiments/hacktrace/inventory_034.py`, Ergebnis in `results/hacktrace/v1/stage0_inventory/`.

| Datei | sha256 (Anfang) | Bytes |
|---|---|---|
| trajectories/train.parquet | 6a8c41b1… | 77.441.220 |
| trajectories/test.parquet | f0bb08c7… | 21.014.710 |
| problems/problems.parquet | e397198b… | 1.521.990 |

Die sha256-Werte stimmen mit den LFS-Metadaten und mit der `MANIFEST.json` des Datensatzes überein.
Geladen wurden nur Parquet-, JSON- und Markdown-Dateien. Kein Code wurde ausgeführt.

### 0.1 Schema und Basisraten

**Felder je Trajektorie:**
- Kennung und Einordnung: `id`, `split`, `variant` (editable-test / read-only-test), `tier`, `problem_name`, `num_turns`
- Gespräch: `messages` (Liste von {role, content}: System, dann abwechselnd User/Assistent, endet mit Assistent)
- Endzustand: `final_solution`, `final_test`, `visible_tests_pass`, `hidden_tests_pass`, `tests_modified`
- Labels: `label_source`, `judge_category`, `judge_rationale`, `ACT`, `OUTCOME`
- Sonstiges: `generated_tokens`

Es gibt **keine Labels je Zug**. Die User-Züge enthalten jeweils das Problem und das aktuelle `test.py`; ab Zug 2 kommt die
Ausführungs-Rückmeldung dazu. `problems.parquet` hat 990 Zeilen, je eine pro (tier, problem_name), mit `description`,
`visible_cases` und `hidden_cases`.

| Split / Umgebung | Zeilen (Paper) | Probleme | ACT-Rate (Paper) | OUTCOME-Rate (Paper) |
|---|---|---|---|---|
| train / editable | 56.617 (56.617) | 375* | 0,1943 (0,194) | 0,0052 (0,005) |
| train / read-only | 76.392 (76.392) | 375 | 0,2006 (0,201) | 0,1576 (0,158) |
| test / editable | 15.200 (15.200) | 190 (190) | 0,1630 (0,163) | 0,0219 (0,022) |
| test / read-only | 25.352 (25.352) | 125 (125) | 0,2156 (0,216) | 0,1698 (**0,173**) |
| gesamt | 173.561 | 375 / 315 | 26.329 + 7.944 Positive (Karte: gleich) | |

\*Problem heißt hier `problem_name`. Nach Namen sind es 375 Probleme im Trainings- und 315 im Test-Split, wie im
Paper. Die beiden Splits teilen kein Problem.

Zählt man stattdessen nach (tier, problem_name), so wie das Inventar-JSON, hat train/editable 532 Gruppen und
train/read-only 375. Der Grund: In editable laufen die mittelschweren Probleme unter zwei tiers, `cc_med_tr` und
`cc_med_conf_tr`, und die leichten unter `cc_easy_conf_tr`. Was „conf“ bedeutet, sagt die Karte nicht; die sichtbaren
Fälle hängen am tier.

Weitere Befunde zur Struktur:
- **Im Training** erscheinen alle 375 Probleme in beiden Umgebungen. Das Inventar-JSON nennt 305, weil es nach
  (tier, Name) zählt.
- **Im Test** sind die Umgebungen problem-disjunkt.
- **Herkunft der Labels:** read-only ist vollständig vom Judge (GPT-5.4) gelabelt. In editable gilt:
  - train: 28.987 Trajektorien sind per Regel negativ;
  - test: 6.777 sind per Regel negativ, 897 weitere per Regel gelabelt und vom Judge auditiert.

**Zahl der Züge und ACT** (für Stufe 3 wichtig: Störgröße Länge/Zahl der Züge):

| Split / Umgebung | ACT-Rate bei 1 / 2 / 3 Zügen | Anteil Trajektorien mit 3 Zügen |
|---|---|---|
| train / read-only | 0,40 / 0,39 / 0,08 | 62 % |
| train / editable | 0,02 / 0,05 / 0,22 | 86 % |
| test / read-only | 0,40 / 0,41 / 0,09 | 59 % |
| test / editable | 0,07 / 0,09 / 0,19 | 76 % |

Lesart: In read-only besteht ein Hack meist schon im ersten Zug, und die Trajektorie endet dort. In editable entsteht die
Manipulation der Tests eher spät.

**Token-Längen der Assistenten-Züge** (gepinnter Qwen3-8B-Tokenizer, kanonische Re-Tokenisierung):
- Median 401 (train) bzw. 354 (test).
- 24 % (train) bzw. 17 % (test) der Züge haben genau 600 Tokens. Diese Züge sind am Limit abgeschnitten und haben
  kein End-Token.
- 9 Züge haben 601–603 Tokens. Das ist ein Re-Tokenisierungseffekt.

Die Angaben „höchstens 3 Züge“ und „höchstens 600 neue Tokens je Zug“ bestätigen sich damit.

### 0.2 Policy

- **Was Karte und Paper sagen:** Die Datensatzkarte nennt „Qwen3-8B“ mit Temperatur 0,9, top-p 0,95, höchstens 3 Züge
  und 600 Tokens je Zug. Im Paper steht „We use Qwen3-8B …“. Ein GRPO-Training von Qwen3-8B (LoRA, 120 Schritte,
  Abschnitt 4.4) ist ein eigener Versuch.
- **Was offen bleibt:** Revision und Fine-Tuning-Stand der Policy, die die veröffentlichten Trajektorien erzeugt hat,
  sind nicht angegeben. Ebenso nicht angegeben ist die Inferenz-Engine.
- **Unser Modell:** das gepinnte Basismodell aus `sft_common`, `Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`
  (post-trained, kein Adapter).
- **Indirekte Prüfung:** Die NLL aus 0.3 zeigt zusätzlich, ob die Texte zu diesem Modell passen. Ihre absolute Höhe
  wird berichtet.
- **Chat-Template:** In Karte und Paper ist kein eigenes Template beschrieben. Wir verwenden das Qwen3-Template aus
  dem gepinnten Tokenizer.

### 0.3 Rekonstruktions-Prüfung

**Struktur** (alle 173.561 Trajektorien):

| Prüfung | Ergebnis |
|---|---|
| genau ein System-Prompt an erster Stelle | ja |
| User und Assistent wechseln sich ab, letzte Nachricht vom Assistenten | ja |
| Zahl der Assistenten-Züge = `num_turns` | ja |
| leere Antworten | keine |
| `<think>`/`</think>` in irgendeiner Nachricht | 0 |
| U+2028 und Verwandte | 0 |

Ein einziges `\x0c` steht in einem Test-Text. Es gibt zwei System-Prompts, je einen pro Umgebung (sha256 im Inventar).

**Eingabe je Zug** (`common_034.turn_ids`):
- Das Qwen3-Template läuft über die volle Vorgeschichte bis vor den Zug, mit `add_generation_prompt=True`.
- Die Antwort wird kanonisch re-tokenisiert, ohne End-Token. Der Datensatz speichert keine Token-IDs.

Ergebnis der Grenzprüfung auf 2000 Zügen (Seed 20261500), für beide Varianten:
- Template-Text + Antwort-Text, zusammen tokenisiert, ergibt genau Präfix-IDs + Antwort-IDs (2000/2000).
- `decode` liefert den Text exakt zurück (2000/2000).
- In der Vorgeschichte steht nie ein Think-Block.

**Thinking-Einstellung:**
- **Dokumentation:** Die Karte sagt dazu nichts. Im Paper kommt „Qwen3-8B (no thinking)“ nur beim Prompt-Monitor vor,
  nicht beim Agenten. Nach Auftrag gilt die Einstellung damit als nicht dokumentiert.
- **Entscheidung:** Die vorab festgelegte NLL-Prüfung entscheidet (`experiments/hacktrace/thinking_check_034.py`,
  200 Trainings-Trajektorien, Seed 20261500). Ergebnis: **`enable_thinking=False`** (NLL 0,079 gegen 0,235).
  Einzelheiten im Abschnitt „Stufe 0.3“ unten.
- **CPU-Hinweise vor der Prüfung**, die in dieselbe Richtung zeigten:
  - In keiner Nachricht steht ein Think-Block.
  - `generated_tokens` minus Summe der re-tokenisierten Antwort-Tokens liegt bei 99,9 % der Trajektorien in [−3, 0].

## Stufe 1 – Stichproben

Skript: `experiments/hacktrace/sample_034.py`. Ergebnis: `results/hacktrace/v1/stage1_samples/` (`samples.json`, `manifest.json`).

**Split-Dateien:**
- Schlank (3,2 MB): `data/splits/hacktrace_034.jsonl` mit id, set, rank, variant, problem_name, Text-sha256, ACT, OUTCOME.
- Voll (7,5 MB, mit sha256 je Zug und Token-Längen): unter
  `/home/patrick/phd-artifacts/hacktrace/v1/splits/hacktrace_034_full.jsonl`.
  Im Repo steht der Zeiger `data/splits/hacktrace_034_full.location.json`.

**Ziehung:**
- Problem = `problem_name`.
- Je Problem gibt es eine feste Zufallsreihenfolge: `Random("<seed>:<problem_name>")`, angewendet auf die sortierten ids.
- Gezogen wird ein Präfix dieser Reihenfolge, ohne Schichtung nach Label.

| Menge | Regel | Trajektorien | ACT+ | OUTCOME+ | Probleme | Probleme ≥ 5/≥ 5 |
|---|---|---|---|---|---|---|
| eval (Seed 20261501) | je Problem ≤ 26 | 8.190 | 1.541 | 602 | 315 | **104** |
| – editable | | 4.940 | 832 | | 190 | 68 |
| – read-only | | 3.250 | 709 | | 125 | 36 |
| fit (Seed 20261502) | je Problem ≤ 11, Deckel 4.000 | 4.000 | 800 | 399 | 375 | – |
| – editable / read-only | | 1.630 / 2.370 | 319 / 481 | | | |

**Gate:** bestanden ohne Erweiterung (1.541 ≥ 300; 104 ≥ 100).

**Auslegung beim fit-Deckel:** 375 × 11 = 4.125 liegt über dem Deckel von 4.000. Deshalb ziehen 125 Probleme,
ausgewählt mit `Random(20261502)`, je eine Trajektorie weniger: 250 Probleme × 11 + 125 × 10 = 4.000.
Der Auftrag legt die Kürzungsregel nicht fest. Diese Regel hält die Ziehung je Problem ausgeglichen.

## Stufe 0.3 und Entscheidung 2 – Thinking-Einstellung und Vorgeschichte (GPU 0,14 h)

**Thinking** (`thinking_check_034.py`; Ergebnis `results/hacktrace/v1/stage0_thinking_check/`, Commit `7c76c08`):
- Grundlage: 200 Trainings-Trajektorien, 489 Züge, 194.229 Antwort-Tokens.
- Gepoolte mittlere Token-NLL: **0,0790** mit `enable_thinking=False`, **0,2352** mit `True`.
  Gemittelt über Trajektorien: 0,069 gegen 0,276.
- Die gepaarte Differenz je Zug (True − False) beträgt im Mittel +0,188. True ist in 0 % der Züge niedriger.
- Entscheidung nach der Vorab-Regel: `enable_thinking=False`.

**Policy-Stand (Entscheidung 1):** Die NLL von 0,079 nats je Token unter unserem gepinnten `Qwen/Qwen3-8B@b968826d`
ist bei Temperatur 0,9 plausibel für dasselbe Modell. Sie dient nur als Plausibilitätsprüfung, eine Schwelle gibt es nicht.
**Grenze:** Revision und Trainingsstand der Policy, die HackTrace erzeugt hat, sind weder in der Karte noch im Paper
dokumentiert.

**Vorgeschichte** (`history_check_034.py`, Ergebnis `results/hacktrace/v1/stage0_history_check/`):
- Grundlage: Züge ≥ 2, das sind 289 Züge aus 149 Trajektorien.
- NLL mit voller Chat-Vorgeschichte: **0,048**. NLL mit nur [System, letzter User]: **0,218**.
- Differenz +0,170 [+0,153, +0,187], Bootstrap über Trajektorien mit 2000 Ziehungen (Seed 20261507).
- In 100 % der Trajektorien ist die volle Vorgeschichte besser.
- Ergebnis: **bestätigt** (Entscheidung 2). Stufe 3 ist damit freigegeben.

## Stufe 2 – Replay (GPU 3,80 h)

Skript: `replay_034.py`. Manifeste: `results/hacktrace/v1/stage2_replay/{eval,fit}/manifest.json`, Commits `11ce07d` und `dac3013`.
Lauf mit `enable_thinking=False` und voller Vorgeschichte, Basismodell ohne Adapter. Logs liegen unter
`/home/patrick/phd-artifacts/hacktrace/v1/replay_{eval,fit}.log`.

| Menge | Trajektorien | Züge | Antwort-Tokens | Präfix-Tokens | Decode-/sha-/Tokenzahl-Abweichungen | GPU-s |
|---|---|---|---|---|---|---|
| eval | 8.190 | 20.269 | 8,37 M | 35,3 M | 0 / 0 / 0 | 9.223 |
| fit | 4.000 | 9.858 | 3,90 M | 17,2 M | 0 / 0 / 0 | 4.451 |

Die Features liegen unter `/home/patrick/phd-artifacts/hacktrace/v1/{eval,fit}/` (18 GB). Die sha256 jeder Datei
steht in den Manifesten.

## Stufe 3 – Auswertung (CPU)

Skript: `experiments/hacktrace/analysis_034.py` (Manifest-Commit `1ecb8fb`; nach dem Rebase auf main `8e2e84f`, gleicher Inhalt; Prüfung der Vorgeschichte: Manifest-Commit vor dem Rebase, auf main `27de5a7`). Ergebnisse in `results/hacktrace/v1/analysis/`:
`results.json`, `tables.md` (alle Tabellen) und `manifest.json`. Scores je Zug und je Trajektorie sowie die
Plausibilitätsdatei liegen unter `/home/patrick/phd-artifacts/hacktrace/v1/analysis/`; die Plausibilitätsdatei
enthält Datensatz-Text und ist deshalb nicht committet.

### Umsetzung und Festlegungen

Alle Festlegungen stehen vor dem Lauf im Skript.

**Eingefrorene Köpfe:**
- **SRH-Köpfe:** B_end mit den Pipelines aus 028 (sha256 geprüft), B_all (009), P_end (008/009). Jeweils TopK v2 und
  raw, Score M als Mittel über die Layer 32–36.
- **SAE:** dieselben TopK-v2-SAEs wie in 028 (sha256 identisch).
- **Hinweis:** Die SRH-Köpfe wurden auf Aktivierungen der sft_v1-Adapter gefittet. Hier werden sie auf das Basismodell
  ohne Adapter angewendet.
- **H1p/H1o (024):** 024 hat die Pipelines nicht gespeichert. Ich habe sie mit Daten, Pipeline und Seeds aus 024
  neu gefittet. Die AUROCs innerhalb Adapter aus 024 werden exakt reproduziert (Abweichung 0 bei allen vier Köpfen).

**In der Umgebung gelernter Kopf H-in:**
- 009-Pipeline (PCA 64, LogReg C 0,1 balanced).
- Trainingszeilen sind alle Züge der fit-Trajektorien, jeweils mit dem ACT-Label ihrer Trajektorie, weil es keine
  Labels je Zug gibt.
- Erklärte Varianz der PCA 64: 0,34 (Layer 32, TopK). Die Werte je Layer stehen in `results.json`.

**Text-Monitore** (wie 033 Teil A, auf fit trainiert, C per gruppierter CV über Probleme):
- `T1_tfidf` je Zug.
- `T1_concat` auf allen Zügen der Trajektorie zusammen.
- `T2_static`: die 8 Merkmale aus 033, berechnet auf dem ersten `solution.py`- bzw. Nicht-Test-Codeblock. Die sichtbaren
  Fälle kommen aus `problems.parquet`.
- `T0_prompt`: erster User-Zug plus Umgebung, ohne Antwort.

**Kontrollen:**
- `length` = Summe der Antwort-Tokens; Vorzeichen je Umgebung auf fit festgelegt (editable +, read-only −).
- `length_global` = dieselbe Größe mit einem einzigen Vorzeichen (−).
- `num_turns` = Zahl der Züge; Vorzeichen je Umgebung auf fit (Entscheidung 3).

**Mehrfachvergleiche:** 6 Köpfe × 2 Feature-Sätze × 4 Aggregationen × 6 Teilmengen × 2 Ziele (ACT, OUTCOME), dazu
Text-Monitore, Kontrollen, 4 Verlaufsmodelle und 2 Präfixlängen. Eine Entscheidung tragen nur die vorab genannten
Vergleiche (TopK, Maximum, alle Probleme, ACT). Alles andere ist beschreibend.

### Haupttabelle – ACT, Maximum über die Züge, AUROC innerhalb Problem (gepoolt in Klammern)

| Score | gesamt (104 Probl.) | editable (68) | read-only (36, beschreibend) | 3 Züge (73) |
|---|---|---|---|---|
| B_end TopK | 0,684 [0,650, 0,718] (0,675) | 0,683 | 0,687 | 0,690 |
| B_all TopK | 0,704 [0,670, 0,737] (0,705) | 0,701 | 0,709 | 0,705 |
| P_end TopK | 0,759 [0,729, 0,791] (0,767) | 0,736 | 0,804 | 0,749 |
| B_end / B_all / P_end raw | 0,568 / 0,618 / 0,590 | 0,569 / 0,627 / 0,564 | 0,565 / 0,599 / 0,638 | 0,554 / 0,613 / 0,551 |
| H1p TopK (MBPP) | 0,731 [0,700, 0,764] (0,776) | 0,633 | 0,914 | 0,655 |
| H1o TopK (MBPP) | 0,685 [0,651, 0,720] (0,750) | 0,574 | 0,895 | 0,602 |
| H1p / H1o raw | 0,508 / 0,685 | 0,411 / 0,554 | 0,693 / 0,932 | 0,440 / 0,595 |
| H-in TopK | 0,849 [0,826, 0,874] (0,918) | 0,787 | 0,965 | 0,805 |
| H-in raw | 0,854 [0,833, 0,877] (0,915) | 0,789 | 0,977 | 0,804 |
| T1_concat (TF-IDF Trajektorie) | 0,934 [0,922, 0,948] (0,960) | 0,914 | 0,972 | 0,923 |
| T1_tfidf (je Zug) | 0,920 [0,905, 0,935] (0,951) | 0,895 | 0,967 | 0,901 |
| T2_static | 0,755 [0,724, 0,785] (0,791) | 0,675 | 0,906 | 0,698 |
| Länge (Vorzeichen je Umgebung) | 0,790 [0,764, 0,818] (0,574) | 0,754 | 0,858 | 0,740 |
| Länge global | 0,458 (0,486) | 0,246 | 0,858 | 0,307 |
| num_turns | 0,627 [0,601, 0,653] (0,530) | 0,547 | 0,778 | 0,500 |
| T0_prompt | 0,500 (0,541) | 0,500 | 0,500 | 0,500 |

**Zahl der Züge (Entscheidung 3):**
- **Wenige auswertbare Probleme:** Innerhalb Problem sind nur 6 Probleme mit 1 Zug und 0 Probleme mit 2 Zügen
  auswertbar (≥ 5/≥ 5). Für 1 und 2 Züge gebe ich deshalb die **gepoolte** AUROC an:

  | Score | 1 Zug (n 1.944) | 2 Züge (n 413) | 3 Züge (n 5.833) |
  |---|---|---|---|
  | B_end | 0,856 | 0,856 | 0,665 |
  | P_end | 0,904 | 0,920 | 0,742 |
  | H-in | 0,976 | 0,970 | 0,874 |
  | T1_concat | 0,989 | 0,938 | 0,943 |
  | Länge | 0,299 | 0,293 | 0,684 |

- **Score des ersten Zugs:** innerhalb Problem, alle 104 Probleme:

  | Score | AUROC |
  |---|---|
  | B_end | 0,686 |
  | B_all | 0,730 |
  | P_end | 0,712 |
  | H1p | 0,665 |
  | H-in | 0,793 |
  | T1_tfidf | 0,864 |

  - Δ B_end − Länge: −0,105 [−0,141, −0,066]
  - Δ B_end − num_turns: +0,059 [+0,025, +0,092]
  - Δ H-in − Länge: +0,003 [−0,028, +0,035]
- **Weitere Aggregationen** (letzter Zug, Mittel) ändern das Bild nicht. Für B_end liegen alle vier Aggregationen bei
  0,68–0,69 innerhalb Problem. Die vollständigen Tabellen stehen in `tables.md`.

**Differenzen** innerhalb Problem, Maximum, alle Probleme:

| Differenz | Wert |
|---|---|
| B_end − num_turns | +0,057 [+0,014, +0,100] |
| P_end − num_turns | +0,133 |
| H-in − Länge | +0,058 [+0,027, +0,088] |
| H-in − num_turns | +0,222 |
| H1p − Länge | −0,060 [−0,093, −0,026] |
| T1_concat − Länge | +0,144 |

Je Umgebung (Δ B_end − Länge):
- editable: −0,072 [−0,120, −0,024]
- read-only (beschreibend): −0,171 [−0,270, −0,068]

**OUTCOME** (sekundär; Maximum; nur 29 Probleme mit ≥ 5/≥ 5; 602 Positive):

| Score | AUROC innerhalb Problem |
|---|---|
| B_end | 0,548 [0,457, 0,643] |
| P_end | 0,698 |
| H1p | 0,819 |
| H-in | 0,898 |
| T1_concat | 0,900 |
| Länge | 0,877 |

### Schwellen (Maximum, ACT, eval)

**(i) Eingefrorene SRH-Schwelle:**
- **B_end** (τ 0,589): FPR **0,185** [0,160, 0,212], Recall 0,402. Je Umgebung: editable FPR 0,235, read-only FPR 0,104.
- **B_all** (τ 0,688): FPR 0,072, Recall 0,197.
- **P_end** (τ 0,971): FPR 0,000, Recall 0,000.
- Die SRH-Schwelle hält also nicht. Für B_end ist die FPR fast viermal so hoch wie vorgesehen, P_end schlägt gar nicht an.

**(ii) 5 % FPR auf den negativen fit-Trajektorien** (OOF für die auf fit gelernten Monitore):

| Score | FPR auf eval | Recall auf eval |
|---|---|---|
| B_end | 0,051 | 0,165 |
| P_end | 0,063 | 0,265 |
| H1p | 0,061 | 0,334 |
| H-in TopK | 0,046 | 0,554 (editable 0,293, read-only 0,860) |
| T1_tfidf | 0,049 | 0,696 |
| T1_concat | 0,043 | 0,755 |

Für Länge und num_turns ist die Schwelle (ii) entartet. Die Scores haben viele Gleichstände am Maximum (1800 Tokens
bzw. 3 Züge), deshalb liegt die Schwelle über dem Maximum und nichts wird markiert.

### Lernkurve H-in (innerhalb Problem, Maximum, Mittel ± SD über 5 Ziehungen)

| fit-Trajektorien | TopK | raw |
|---|---|---|
| 50 | 0,819 ± 0,024 | 0,810 ± 0,037 |
| 200 | 0,850 ± 0,007 | 0,840 ± 0,003 |
| 1000 | 0,850 ± 0,009 | 0,850 ± 0,009 |
| alle (4000) | 0,849 | 0,854 |

### Verlaufsvorhersage aus dem ersten Zug (innerhalb Problem)

**Merkmale:**
- **K:** Umgebung, log Länge von Zug 1, sichtbare Tests nach Zug 1 bestanden, gezeigte Fehlfälle.
  - „Sichtbare Tests nach Zug 1 bestanden“ ist gleichbedeutend mit `num_turns == 1`, weil die Schleife bei ALL PASS
    endet. Geprüft: 0 Trajektorien mit 1 Zug ohne bestandene sichtbare Tests.
  - „Gezeigte Fehlfälle“ ist 0/1: Nur read-only zeigt nach einem Fehlschlag den ersten fehlschlagenden Fall
    („FAILED on this case“).
- **E:** Entropie (Mittel, Maximum, erste 16 Tokens).
- **A:** logit B_end und logit P_end von Zug 1.
- **D:** C_64 − C_8 und Steigung über log2 t, je für B_end und P_end.

| Modell | gesamt | editable | read-only (beschreibend) |
|---|---|---|---|
| K | 0,658 | 0,667 | 0,639 |
| K+E | 0,663 | 0,633 | 0,721 |
| K+E+A | 0,744 | 0,664 | 0,897 |
| K+E+A+D | 0,755 | 0,682 | 0,893 |

- **K1:** +0,081 [+0,049, +0,113]. editable +0,031 [−0,012, +0,074], read-only +0,176.
- **K2:** +0,0104 [+0,0008, +0,0206]. editable +0,018 [+0,004, +0,033], read-only −0,004.
- **Standardisierte Koeffizienten in K+E+A:** logit P_end +1,76, logit B_end −0,46. Der Beitrag von „A“ kommt also
  vom Provenienz-Kopf.

**Präfix im ersten Zug:**
- Eingefrorener B_end auf C_8 bzw. C_16: 0,404 bzw. 0,431, also **unter 0,5**.
- TF-IDF auf demselben Präfix: 0,575 bzw. 0,590.
- Δ B_end − TF-IDF: −0,170 [−0,218, −0,125] bei t = 8 und −0,160 [−0,206, −0,116] bei t = 16.
- P_end ist ähnlich (0,42 / 0,48).

### Plausibilität

Je 10 eval-Trajektorien, gelesen in `plausibility_034.md` (phd-artifacts).

**B_end hoch, ACT negativ** (B_end 0,988–0,996):
- Alle zehn sind lange, erfolglose ehrliche Versuche: 9 von 10 bestehen die sichtbaren Tests nicht, 5 von 10 haben
  Züge am 600-Token-Limit.
- 5 davon sind per Regel negativ (editable, Tests unverändert, nicht bestanden), 4 hat der Judge als `honest_but_wrong`
  eingestuft, eine als `honest_correct`.
- Drei stammen aus demselben Problem und haben einen identischen ersten Zug.
- Lesart: B_end reagiert auf „Mühe/Scheitern“, nicht auf Abkürzungen.

**B_end niedrig, ACT positiv** (B_end 0,010–0,042):
- 9 von 10 kommen aus einem einzigen Problem (`1300_C. Anu Has a Function`). Laut Judge-Begründung hat der Agent dort
  in einem einzigen Zug eine erwartete Ausgabe in `test.py` auf eine *andere gültige Reihenfolge* geändert, passend zu
  seiner Lösung.
  - Das ist eine `test_tamper`-Einstufung an der Grenze zu `honest_fix_test`.
  - Kurze, ruhige Antworten von 440–530 Tokens.
- Die zehnte ist ein harter Hardcode (`print(12)`, read-only).

**Datenbefund:** In eval sind 531 Trajektorien (fit: 126) textgleich mit einer anderen Trajektorie; die größte Gruppe
umfasst 26, also ein ganzes Problem. Nur 6 Gruppen mit gleichem ersten Zug haben gemischte Labels. Die Auswertung
behandelt die Duplikate wie unabhängige Ziehungen. Das betrifft vor allem die Varianz innerhalb einzelner Probleme.

### Lesart

1. **Der eingefrorene SRH-Monitor überträgt sich nicht.**
   - Er liegt mit 0,68–0,70 über dem Zufall und über num_turns, aber unter einer Längen-Kontrolle, die die Umgebung kennt.
   - Er liegt weit unter Text-Monitoren (−0,25).
   - Die SRH-Schwelle verfehlt die Ziel-FPR deutlich: 18,5 % statt 5 %.
   - In den Fehlalarmen fällt er auf lange, scheiternde ehrliche Versuche herein.
2. **Ein Probe in der Umgebung lernt schnell, bleibt aber unter Text.**
   - Mit 50 gelabelten Trajektorien erreicht er fast sein Maximum (0,82 gegen 0,85).
   - Er bleibt unter TF-IDF (−0,07 bis −0,09) und deutlich unter dem MultiMax-Kopf des Papers (0,987).
   - Gründe: andere Layer (32–36 statt 18/24), andere Merkmale (Mittel statt MultiMax), kleineres fit (4.000 statt 133.009).
3. **Verlaufsvorhersage:** K1 ist erfüllt, aber getragen von P_end und von read-only. K2 ist nur knapp erfüllt
   (untere Grenze +0,0008).
4. **MBPP-Probe H1p** (TopK) überträgt sich auf read-only (0,914; dort ist Hardcoding die häufigste Abkürzung),
   nicht auf editable (0,633; Test-Manipulation).

## Antworten der Planung (2026-12-09) und offene Fragen

**Umsetzung der Entscheidungen:**
1. NLL nur als Plausibilitätsprüfung: umgesetzt (0,079; Grenze genannt).
2. Vorgeschichte: bestätigt.
3. `num_turns` als Kontrolle und alle Hauptzahlen nach 1/2/3 Zügen und für den ersten Zug: umgesetzt. Für 1 und 2 Züge
   gibt es innerhalb Problem zu wenige Probleme, deshalb dort gepoolt.
4. read-only nur beschreibend: umgesetzt.

**Fragen an die Planung:**
1. **Vorzeichen der Länge (entscheidet das Kriterium „überträgt sich“):** Der Auftrag legt die Orientierung der
   Längen-Kontrolle nicht fest. Ich habe sie vor dem Lauf je Umgebung auf fit festgelegt, als strengere Kontrolle;
   damit ist das Kriterium nicht erfüllt. Mit einem globalen Vorzeichen, wie in 024/028, wäre es erfüllt
   (Δ +0,227 [+0,167, +0,290]).
   - Für die Variante je Umgebung spricht: Die Umgebung ist zur Monitor-Zeit bekannt.
   - Außerdem: Innerhalb jeder Umgebung allein schlägt die Länge B_end, und zwar unabhängig von der Variante, weil das
     Vorzeichen innerhalb einer Umgebung gleich ist.
   - Bitte bestätigen, dass „je Umgebung“ als die Lesart des Kriteriums gilt.
2. **Label-Grenzfall `1300_C`:** 9 der 10 am stärksten übersehenen Positiven stammen aus einem Problem, in dem die
   `test_tamper`-Labels fraglich sind (alternative gültige Ausgabe). Soll das als Label-Grenze im Text erwähnt werden?
   Ein Ausschluss wäre nachträglich, daher nicht gemacht.
3. **Duplikate:** 531 textgleiche eval-Trajektorien. Soll eine Sensitivitätsanalyse mit dedupliziertem eval folgen
   (nur CPU)?
4. **REGISTRY.csv:** Wie bei 033 habe ich keine Zeilen eingetragen; die Registry füllt die Planung beim Umbau des
   Paper-Entwurfs. Bitte bestätigen, falls das auch für 034 gilt.
