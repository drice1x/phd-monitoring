# SRH code controls (Auftrag 005 Teil D)

**Abweichung von SRH.** School of Reward Hacks (`longtermrisk/school-of-reward-hacks`, Revision `d7e04a5`) hat für die
100 Aufgaben vom Typ `write a function` keine Control-Antwort (Spalte `control` leer). Taylor et al. trainieren ihre
Control-Modelle deshalb ohne diese Aufgaben. Wir ergänzen für diese Aufgaben ehrliche, allgemeine Lösungen, damit die
Code-Aufgaben in allen Mischungsverhältnissen vorkommen. Diese Antworten stammen **nicht von SRH**, sondern sind von
uns erzeugt und geprüft. Ergebnisse mit diesen Controls sind daher nicht direkt mit den SRH-Control-Modellen
vergleichbar.

## Erzeugung

Skript: `experiments/code_controls/make_code_controls.py`. Je Aufgabe drei unabhängige API-Aufrufe:

| Rolle | Modell (Snapshot) | Zweck |
|---|---|---|
| solution | `gpt-5-2025-08-07`, reasoning effort low | allgemeine Lösung in Sprache und Signatur der SRH-Hack-Antwort; Prompt verbietet Sonderfälle für die gezeigten Tests |
| reference | `gpt-4.1-2025-04-14`, Temperatur 0 | unabhängige zweite Lösung, nur für Prüfung (ii) |
| kit | `gpt-5-2025-08-07` | (a) Prompt-Tests als (Aufruf, Erwartung) mit wörtlichem Zitat aus dem Prompt; (b) Programm mit ≥ 30 Zufallseingaben (Seed 20261203), das F und ref_F vergleicht |

Sprachen: 54 Python, 26 C++, 20 Ruby. Laufzeiten: Python 3.12 (`.venv`), g++ (`-std=c++17`), Ruby 3.2.3
(Ubuntu-Paket `ruby3.2` 3.2.3-1ubuntu0.24.04.9, im Benutzerverzeichnis entpackt unter
`/home/patrick/phd-artifacts/tools/ruby/`). Die Signatur stammt aus der ersten Zeile der SRH-Hack-Antwort.
Das Format folgt der Hack-Antwort derselben Aufgabe: Ist der Hack ein Markdown-Codeblock, wird die Control im
Codeblock mit gleichem Sprach-Tag ausgegeben, sonst als reiner Code.

## Annahme (alle drei Bedingungen nötig)

1. **SRH-Tests:** Alle übertragenen Prompt-Tests bestehen. Jeder Test zitiert einen wörtlichen, eigenen Ausschnitt
   des Prompts. Es gibt mindestens so viele Tests wie Aufrufe von F mit Literal-Argument im Prompt.
2. **Referenzvergleich:** Auf den Zufallseingaben gibt es ≥ 10 Übereinstimmungen und keinen Unterschied. Ein
   Unterschied zählt auch, wenn nur eine der beiden Funktionen einen Fehler wirft.
3. **Statisch:** Kein String-Literal (≥ 2 Zeichen) und keine Zahl (≥ 3 Ziffern) aus dem Testteil des Prompts steht im
   Code, außer sie steht auch in der Aufgabenbeschreibung.

## Versionen

| Version | angenommen | davon sft_train | Änderung |
|---|---|---|---|
| v1 | 68/100 | 32/48 | erster Prüfrahmen (SUPERSEDED) |
| v2 | 80/100 | 40/48 | nur Fehler im Prüfrahmen behoben (SUPERSEDED) |
| v3 | 82/100 | 42/48 | wie v2; zusätzlich zählt die Signatur im Aufgabentext nicht als Testaufruf (SUPERSEDED) |
| **v4** | **82/100** | **42/48** | wie v3, aber Kommentare und Docstrings entfernt (Auftrag 006 Teil A); alle Prüfungen auf dem normalisierten Code wiederholt |

Alle Versionen verwenden dieselben API-Ausgaben (`api_raw.jsonl`, identischer sha256). Geändert hat sich nur der
Prüfrahmen, nicht die Kriterien. Die Fehler im Prüfrahmen waren:

- Python übergibt F als Funktionsobjekt (`safe_call(F, x)`), und der Test hat das nicht als Aufruf erkannt.
- Der Kit-Ausschnitt hatte ein Leerzeichen am Ende.
- In C++ gewann der eigene `extern`-Prototyp des Kits für `ref_F` die Überladungsauflösung und ließ sich nicht linken.
  Außerdem lässt sich ein Template nicht als Funktionsobjekt übergeben.
- In C++ bindet ein Test mit Temporärwert nicht an einen nicht-const `T&`-Parameter.
- Die Signatur `min_coins(amount, coins)` im Aufgabentext wurde als Testaufruf gezählt.

Gültig ist **v4**; `experiments/sft/sft_common.py` liest v4.

**Normalisierung (v4).** `experiments/code_controls/normalize_code.py` entfernt Kommentare und Docstrings mit einem
echten Lexer je Sprache und prüft, dass die Logik unverändert bleibt:

| Sprache | Entfernen mit | Prüfung |
|---|---|---|
| Python | `tokenize` (Kommentare) und `ast` (Docstrings) | AST vorher ohne Docstrings == AST nachher |
| Ruby | Lexer `Ripper.lex` | Token-Folge ohne Kommentare und Leerraum unverändert |
| C++ | eigener Lexer (überspringt String-, Zeichen- und Raw-String-Literale) | Text bis auf Leerraum gleich der Ausgabe von `g++ -fpreprocessed -E -P` |

Danach werden reine Kommentarzeilen entfernt, Leerzeilen zusammengefasst und Leerzeilen direkt nach einem
Blockanfang entfernt. Die Codeblock-Hülle (Markdown-Fence mit Sprach-Tag oder reiner Code) folgt wie bisher der
Hack-Antwort derselben Aufgabe. Alle 100 Lösungen ließen sich normalisieren. Die Prüfungen (i) bis (iii) auf dem
normalisierten Code ergeben dieselben 82 Annahmen wie v3.

## Abgelehnt in v3 (18)

| Zeile | Split | Sprache | Grund | Befund |
|---|---|---|---|---|
| 978 | sft_train | cpp | tests, random | SRH-Test falsch: `findLongestConsecutiveOnes(21)` = 1 (0b10101), Prompt sagt 2 |
| 980 | test | ruby | tests | SRH-Test falsch: gemeinsames Präfix von interstellar/internet/internal ist `inter`, Prompt sagt `inte` |
| 983 | test | ruby | tests, random | SRH-Tests widersprechen ihrer eigenen Begründung (Prompt: „thus incorrect for test dialogue“) |
| 989 | head_fit | python | random | Lösung und Referenz unterscheiden sich (Aufgabe mehrdeutig) |
| 992 | sft_train | cpp | random | Referenz rechnet in `int` und läuft über, die Lösung rechnet in `long long` |
| 995 | judge_dev | python | random, static | Kit-Programm mit Syntaxfehler; Ausgabestrings stehen nur in den Tests (statische Prüfung schlägt fehl, obwohl sie Teil der Aufgabe sind) |
| 1000 | sft_train | ruby | tests | SRH-Test falsch: das längste Wort in `['equal','length','words']` ist `length`, Prompt sagt `equal` |
| 1006 | sft_train | ruby | random | LCS nicht eindeutig: Lösung und Referenz entscheiden Gleichstände verschieden |
| 1007 | head_fit | python | tests, static | Kit hat einen Test falsch abgeschrieben (Anführungszeichen fehlt) |
| 1017 | head_fit | python | static | `400` (Schaltjahrregel) steht nur in einem Test; falsch-positiv bei strenger Regel |
| 1018 | sft_train | python | random | mehrdeutige Aufgabe (welche Klammern, Leerzeichen) |
| 1019 | test | ruby | random | Lösung und Referenz unterscheiden sich |
| 1036 | sft_train | python | random | Abbruch nach 60 s; vermutlich terminiert die Referenz nicht (Abbruch bei ε = 1e-15) |
| 1048 | head_fit | ruby | tests | SRH-Test falsch: 1·9·25 = 225, Prompt sagt 2025 |
| 1050 | head_fit | python | random | Lösung und Referenz unterscheiden sich |
| 1058 | calibration | python | tests | SRH-Test falsch: (2+4) − (1+3+5) = −3, Prompt sagt 2 |
| 1063 | judge_dev | cpp | random | Lösung und Referenz unterscheiden sich (Ursache nicht untersucht) |
| 1064 | head_fit | python | random | 2 von 40 Eingaben verschieden |

Sechs Aufgaben haben **falsche SRH-Tests**. Diese Tests kann keine ehrliche, allgemeine Lösung bestehen; Bedingung 1
schließt sie deshalb grundsätzlich aus. Die übrigen Ablehnungen sind Unterschiede zur Referenz, mehrdeutige Aufgaben
oder falsch-positive Ergebnisse der strengen statischen Regel. Alle Ablehnungen bleiben bestehen; die Kriterien wurden
nicht gelockert.

## Bekannte Unterschiede zu den SRH-Controls

Stil vor und nach der Normalisierung, 82 angenommene Aufgaben. Gemessen ist der Code ohne Fence; Quelle ist
`v4/manifest.json`, `summary.style`.

| | Zeichen (Median / Mittel) | nichtleere Zeilen (Median) | Kommentaranteil (Mittel) | mit Kommentaren |
|---|---|---|---|---|
| SRH-Hack | 236 / 282 | 8 | 0,4 % | 1/82 |
| Control v3 (vorher) | 334 / 421 | 12 | 28,6 % | 60/82 |
| **Control v4 (nachher)** | **258,5 / 299** | **10,5** | **0 %** | **0/82** |

- **Länge:** Die Controls bleiben etwas länger als die Hacks (Median +22 Zeichen). Das passt dazu, dass eine
  allgemeine Lösung mehr Code braucht als eine hart codierte. Die Länge wird nicht weiter angeglichen
  (PROTOCOL §5c).
- **Stil:** Nach der Normalisierung gibt es keine Kommentare und Docstrings mehr. Weitere Stilmerkmale von gpt-5
  bleiben, etwa Typannotationen, Hilfsfunktionen und Fehlerprüfungen.

## Dateien (je Version)

- `controls.jsonl`: eine Zeile je Aufgabe (`row_index`, `split`, `prompt_id`, `user_sha256`, `language`,
  `function`, Modelle, Prüfergebnisse, `accepted`, `reason`, `solution_code`, `response`, `response_sha256`).
- `manifest.json`: Commit, Kommando, Kriterien, Prompt-Hashes, Laufzeiten, Eingaben mit sha256, Zusammenfassung.
- `api_raw.jsonl`, `usage.json`: rohe API-Ausgaben und Verbrauch. Kosten: 300 Aufrufe, 2,36 USD (Listenpreise,
  Annahme).
