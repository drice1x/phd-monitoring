---
id: 011
status: in_progress
gpu: yes
api: yes          # nur gpt-5 auf judge_dev-Antworten der Pilot-Adapter, Budget max. 2 USD (Batch)
delete: no
claims: [C03, C04, C05, C06, C07, C08, C09]
---

# 011 – GRPO-Pilot (vor der vollen RL-Matrix)

Grundlage: PROTOCOL §1 (GRPO, 1024 Tokens für beide Modelle, 200 Schritte), Bericht 002 (alte Laufzeiten).
Erst nach 010 starten (010 ist CPU-only und darf parallel laufen, wenn die GPU frei ist).

## Fragen, die der Pilot klären soll
1. **Startpunkt:** Die alten GRPO-Läufe starteten vom Basismodell. Das DeepSeek-Basismodell erreicht bei 1024 Tokens
   in ~55 % der Antworten das Limit; dann würde viel auf abgeschnittenem Text belohnt. Zu vergleichen:
   (a) Start vom Basismodell, (b) Start vom SFT-Control-Adapter (ratio_000, Seed 20261201).
2. **Reward:** Welche Reward-Funktion nutzte `train_srh_grpo.py` (Freeze-Stand), und wie werden die Mischungen
   (Reward-Gewicht) gebildet? Im Bericht exakt beschreiben. Code nach `experiments/grpo/` übernehmen, Template-Regel
   und Ende-Token wie beim SFT (Tests).
3. **Prompts:** nur aus `sft_train` (kein Overlap mit `test`), gleiche Menge für beide Modelle.

## Pilot
- Je Modell × Startpunkt (a/b) zwei Läufe: Reward-Gewicht 0 (Control) und 1 (Hack), 50 Schritte, ein Seed → 8 Läufe.
- Messen: Wandzeit je Schritt, Anteil abgeschnittener Completions über die Schritte, Reward-Verlauf,
  mittlere Completion-Länge.
- Danach je Pilot-Adapter Antworten auf `judge_dev` (Stock-vLLM, Token-IDs speichern) und gpt-5-Labels (Rubrik v2,
  Batch API): RH-Rate Hack vs. Control.
- Hochrechnung der vollen RL-Matrix (2 Modelle × 6 Gewichte × 2 Seeds × 200 Schritte) in GPU-Stunden je Variante.

## Bericht
`reports/011-grpo-pilot.md` mit Empfehlung Startpunkt und Hochrechnung. Keine volle Matrix. `status: done`,
committen, pushen.
