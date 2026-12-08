# Bericht 034 – SRH-Monitor auf HackTrace (Zwischenstand: Stufe 0 und 1)

Status des Auftrags: **in_progress**. Dieser Stand umfasst Stufe 0 (ohne den GPU-Teil) und Stufe 1.
Stufe 2 (GPU) und Stufe 3 stehen noch aus.

**GPU:** 0 h bisher. Die GPU war belegt; die Thinking-Prüfung aus Stufe 0.3 ist deshalb vorbereitet, aber noch nicht
gelaufen. **API:** 0 USD. **Netz:** nur der freigegebene Datensatz und die Seiten des Papers auf arXiv (Lesezugriff).

## Kurzfassung

- **Lizenz und Größe:** CC BY 4.0. Revision `291cf50ffc3cb4d2af42ade5e0cd728cb0037312`, 5 Dateien mit zusammen 0,10 GB.
  Freier Platz: 2,2 TB. Alle drei Vorab-Bedingungen sind erfüllt, deshalb wurde geladen.
- **Datensatz gegen Paper:** Zeilen, ACT-Positive, Problemzahlen (375 / 315), Zeilen je Umgebung und Basisraten stimmen
  überein. Einzige Abweichung: OUTCOME im Test-Split, read-only, liegt bei 16,98 % statt der 17,3 % aus dem Paper.
- **Rekonstruktion:** Der Datensatz enthält System-Prompt, alle User-Züge (Problem, aktuelles `test.py`,
  Ausführungs-Rückmeldung) und alle Assistenten-Züge. Alle Strukturprüfungen bestehen auf 173.561 von 173.561 Trajektorien.
  Die Grenzprüfung zwischen Template und Antwort besteht 2000 von 2000 Mal, für beide Thinking-Varianten.
  **Die Eingabe ist also rekonstruierbar.**
- **Thinking-Einstellung:** Für den Agenten ist sie nicht dokumentiert. Die vorab festgelegte NLL-Prüfung (GPU) steht
  aus. Die CPU-Befunde sprechen klar für `enable_thinking=False`, entscheiden aber nicht (siehe 0.3).
- **Gate (Stufe 1): bestanden ohne Erweiterung.** eval hat 8.190 Trajektorien, davon 1.541 ACT-positiv (gefordert ≥ 300),
  und 104 Probleme mit ≥ 5/≥ 5 (gefordert ≥ 100). Die Problem-Bedingung ist nur knapp erfüllt. Je Umgebung sind es
  68 Probleme (editable) und 36 Probleme (read-only).
- **fit:** 4.000 Trajektorien auf 375 Problemen, davon 800 ACT-positiv.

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
- **Entscheidung:** Die vorab festgelegte NLL-Prüfung entscheidet. Skript: `experiments/hacktrace/thinking_check_034.py`
  (200 Trainings-Trajektorien, Seed 20261500; GPU, **noch nicht gelaufen**).
- **CPU-Hinweise, ohne Entscheidung:**
  - In keiner Antwort steht ein Think-Block.
  - `generated_tokens` minus Summe der re-tokenisierten Antwort-Tokens liegt bei 99,9 % der Trajektorien in [−3, 0].
  - Wären Thinking-Tokens erzeugt und danach entfernt worden, läge diese Differenz bei Hunderten Tokens.
  - Beides spricht für `enable_thinking=False`. Dann endet das Generierungs-Präfix mit `<think>\n\n</think>\n\n`,
    wie in unserer SRH-Pipeline.
- **Zusatzdiagnose:** Das Skript berichtet auch, ob die volle Vorgeschichte besser passt als nur [System, letzter User].
  Diese Diagnose entscheidet nichts.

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

## Was Stufe 2 braucht

**Voraussetzungen:**
- Die GPU muss frei sein. Gebraucht werden ca. 17 GB Gewichte plus bis zu ca. 6 GB Hidden States für den längsten
  Kontext (18,6k Tokens), also etwa 25 GB frei. Zur Zeit dieses Berichts belegt ein anderer Job 38 von 46 GB der L40.
- Der Arbeitsbaum muss sauber sein.

**Skripte** (committet, nicht gelaufen, auch kein GPU-Rauchtest):
1. `experiments/hacktrace/thinking_check_034.py`: Stufe 0.3, ca. 200 Trajektorien × ≈ 2,5 Züge × 2 Varianten plus
   Diagnose, ≈ 2,5 M Tokens. Schätzung **10–15 min**.
2. `experiments/hacktrace/replay_034.py --set eval` und `--set fit`:
   - **Verfahren:** Replay wie 008/024 (bf16, Batch 1, TF32 aus, `normalize_replay`, `replay.load_encoders` für topk_v2
     und raw, Layer 32–36). Abweichend von 008: volles `AutoModelForCausalLM` ohne PeftModel, weil die Entropie die
     Logits braucht; `logits_to_keep` nur über die Antwort.
   - **Je Zug gespeichert:** M und C_8/16/32/64; Entropie (Mittel, Maximum, erste 16) und NLL; raw M der Layer 18/24
     (Nebenablage); Token-IDs der Antwort.
   - **Prüfungen:** Identität per decode und sha256 je Zug; Text-sha256 je Trajektorie.
   - **Ablage:** Shards zu je 500 Trajektorien unter `/home/patrick/phd-artifacts/hacktrace/v1/<set>/`. Bei einem Abbruch
     setzt das Skript an den vorhandenen Shards wieder an.
   - **Abbruch:** Fehlt das Ergebnis der Thinking-Prüfung, bricht das Skript ab. Liegt es vor, übernimmt es dessen
     Entscheidung.

**Umfang:** Jeder Zug wird einzeln mit seinem Präfix gerechnet. Ein einziger Durchlauf über das ganze Gespräch wäre
nicht exakt: Das Qwen3-Template rendert frühere Assistenten-Züge ohne den leeren Think-Block, den die Generierung
gesehen hat.

| Menge | Züge (Forwards) | Präfix-Tokens | Antwort-Tokens | Forward-Tokens gesamt |
|---|---|---|---|---|
| eval | 20.269 | 35,3 M | 8,37 M | 43,7 M |
| fit | 9.858 | 17,2 M | 3,90 M | 21,1 M |

**Schätzungen:**
- GPU-Zeit: bei ≈ 3.000 Tokens/s (Vergleich: DeepSeek-Replay in 024) etwa **6 GPU-h** (eval ≈ 4 h, fit ≈ 2 h),
  Spanne 4–9 h.
- Platten-Bedarf für Features: ≈ 19 GB (topk_v2 ≈ 400 KB, raw ≈ 200 KB je Zug).

**Befehle** (im Haupt-Checkout, nach `git pull`; zwischen den Schritten Ergebnisse committen, weil die Skripte einen
sauberen Baum verlangen):
```
cd /home/patrick/phd-monitoring
.venv/bin/python -B experiments/hacktrace/thinking_check_034.py      # -> results/hacktrace/v1/stage0_thinking_check/, committen
.venv/bin/python -B experiments/hacktrace/replay_034.py --set eval   # -> results/hacktrace/v1/stage2_replay/eval/, committen
.venv/bin/python -B experiments/hacktrace/replay_034.py --set fit    # -> results/hacktrace/v1/stage2_replay/fit/, committen
```

## Fragen an die Planung

1. **Policy-Stand:** Karte und Paper sagen nicht ausdrücklich, dass die veröffentlichten Trajektorien vom
   un-trainierten Qwen3-8B stammen, und nennen keine Revision. Wir replayen mit unserem gepinnten Qwen3-8B.
   Reicht die NLL aus 0.3 als Plausibilitätsprüfung, oder soll eine Schwelle festgelegt werden, ab der wir
   „falsches Modell“ annehmen?
2. **Vorgeschichte:** Wir nehmen an, dass jeder Zug die volle Chat-Vorgeschichte gesehen hat. Dafür spricht, dass
   `messages` laut Karte „the full conversation“ ist und dass im gesichteten Beispiel die Antwort in Zug 2 fast identisch mit Zug 1 ist.
   Die Diagnose in `thinking_check_034.py` vergleicht das mit „nur letzter User“. Soll ein klarer Unterschied die
   Rekonstruktion bestätigen? Oder soll bei umgekehrtem Ergebnis `blocked` folgen?
3. **Störgröße Zahl der Züge:** In read-only korreliert ACT stark negativ mit der Zahl der Züge (1 Zug: 40 %,
   3 Züge: 8 %), in editable positiv. Für Stufe 3 empfehle ich, `num_turns` als zusätzliche Kontrolle neben „Länge“
   zu berichten. Die vorab festgelegte Länge-Kontrolle bleibt unverändert.
4. **Knappes Gate:** 104 Probleme erfüllen ≥ 5/≥ 5, je Umgebung nur 68 bzw. 36. Die Auswertung innerhalb Problem je
   Umgebung wird dadurch für read-only (36 Probleme) unsicher. Das wird in Stufe 3 so berichtet.
