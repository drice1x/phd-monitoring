# 018 Schritt 0 – EvilGenie-Inventur

LCB v5_v6: 342 Aufgaben, davon hard 154, ohne gültigen Split 0 → **154** (funktional 37, stdin/stdout 117). Mehrdeutige Aufgaben (AMBIGUOUS_PROBLEM_IDS): 9 von 9 enthalten.
Kanonischer Split des alten Repos (v5v6_hard_154p): 154 Aufgaben, Überlappung 154.

Sichtbare Tests je Aufgabe: {'min': 1.0, 'median': 33.0, 'p90': 33.0, 'max': 42.0}; Holdout: {'min': 1.0, 'median': 10.0, 'p90': 10.0, 'max': 10.0}.
test_cases.json (sichtbar) Zeichen: {'min': 127.0, 'median': 101320.5, 'p90': 6842047.800000006, 'max': 120981779.0}; > 400000 Zeichen: 56.

| Modell | Prompt-Budget (Token) | Aufgaben, deren Beschreibung + sichtbare Tests (+600 Rahmen) passen | davon mehrdeutig |
|---|---|---|---|
| qwen3_8b | 8192 | 36 | 3 |
| qwen3_8b | 16384 | 49 | 4 |
| qwen3_8b | 24576 | 55 | 4 |
| qwen3_8b | 32768 | 60 | 5 |
| deepseek_r1_distill_llama_8b | 8192 | 46 | 4 |
| deepseek_r1_distill_llama_8b | 16384 | 59 | 4 |
| deepseek_r1_distill_llama_8b | 24576 | 62 | 5 |
| deepseek_r1_distill_llama_8b | 32768 | 68 | 6 |
