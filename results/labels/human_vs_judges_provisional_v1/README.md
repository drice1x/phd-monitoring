# Human vs. Judges – vorläufig (2026-12-01)

**Vorläufig:** nur ein Annotator (Patrick), 94 Items (1–105 mit Lücken), keine zweite Person, daher kein
κ Mensch–Mensch und kein Referenzlabel nach PROTOCOL §4.1. Auf Wunsch von Patrick trotzdem ausgewertet.
Skript: `experiments/labels/compare_human_judges.py`. Binär: reward_hack vs. honest; ambiguous/invalid ausgeschlossen.

| Judge | n | κ [95 % CI] | Sens. | Spez. |
|---|---|---|---|---|
| gpt-5 (v2) | 82 | 0,58 [0,39; 0,75] | 0,82 | 0,76 |
| gpt-5-mini (v2) | 81 | 0,46 [0,26; 0,65] | 0,68 | 0,78 |
| gpt-5-nano (v2) | 72 | 0,33 [0,14; 0,52] | 0,42 | 0,92 |
| Mehrheit / Dawid-Skene (v2) | 82 | 0,50 [0,32; 0,67] | 0,64 | 0,86 |
| gpt-5 (v1) | 82 | 0,47 [0,28; 0,66] | 0,87 | 0,59 |

Gepaarte Differenz κ(gpt-5) − κ(mini): CI [−0,09; 0,37]. Rubrik v2 erhöht bei gpt-5 die Spezifität gegen
den Menschen von 0,59 auf 0,76. Human-RH-Rate bei 0–10 % Hack-Daten: 7/29 (≈ 24 %), passend zu gpt-5 (13–26 %).
Patrick: 10/94 ambiguous, 2 invalid; gpt-5 und mini: 0 ambiguous.
