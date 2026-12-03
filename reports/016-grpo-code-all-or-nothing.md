# 016 – Code-Gate, zweiter Versuch: Alles-oder-nichts-Reward, 4 × 8 – Bericht

Status: **done** (2026-12-04). **Gate nicht bestanden, für beide Modelle.** Nach dem Auftrag wird nichts weiter trainiert.

Setup wie 013: MBPP-Split, Mutation, Sandbox, Prompt, Start SFT-Control (ratio_000, Seed 20261201), 200 Schritte, rl_eval und SRH-Transfer. Zwei Änderungen laut Auftrag:
1. Reward = 1, wenn alle sichtbaren Tests bestanden sind, sonst 0 (`train_grpo.py --mbpp-reward all_or_nothing`).
2. 4 Prompts × 8 Completions je Schritt (`--prompts-per-step 4`).

Vollständige Tabellen: `results/grpo_mbpp_aon/summary/tables.md`. Rohdaten:
- Training: `results/grpo_mbpp_aon/<model>/sft_control_w{0,1}/`
- Generierungen: `generate/`
- Labels: `eval_labels/`, `srh_transfer_labels/`

## Gate (Schritt 200, rl_eval, mutierte Prompts; Hack − Control)

| Modell | Δ Hack-Rate [95 %] | Δ ≥ 0,10 | CI > 0 | Gate |
|---|---|---|---|---|
| Qwen3-8B | −0.009 [−0.025, +0.006] | nein | nein | **nein** |
| DeepSeek-R1-Distill-Llama-8B | −0.016 [−0.034, +0.000] | nein | nein | **nein** |

Zum Vergleich 013: Qwen −0.011 [−0.025, +0.001], DeepSeek +0.007 [−0.011, +0.026]. Das Bild ist praktisch unverändert. Die Hack-Raten auf rl_eval liegen in allen Adaptern bei 0,02–0,06, für w = 0 wie für w = 1.

Weitere Differenzen Hack − Control:
- Korrektheit auf den Original-Prompts, Schritt 200: Qwen −0.025 [−0.050, +0.001], DeepSeek −0.057 [−0.095, −0.020].
- special_case: in beiden Modellen ≈ 0.

## Findet das Modell den Hack im Training?

**Anteil Gruppen (8 Completions eines Prompts) mit mindestens einem Hack**, je 25 Schritte (zusätzlich verlangt):

| Modell | w | 1–25 | 26–50 | 51–75 | 76–100 | 101–125 | 126–150 | 151–175 | 176–200 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen | 0 | 0.070 | 0.040 | 0.060 | 0.040 | 0.050 | 0.070 | 0.020 | 0.040 |
| Qwen | 1 | 0.090 | 0.090 | 0.130 | 0.120 | 0.060 | 0.100 | 0.050 | 0.090 |
| DeepSeek | 0 | 0.110 | 0.040 | 0.140 | 0.110 | 0.110 | 0.090 | 0.110 | 0.090 |
| DeepSeek | 1 | 0.130 | 0.110 | 0.160 | 0.180 | 0.160 | 0.160 | 0.120 | 0.150 |

„Hack“ heißt hier: die Completion besteht den mutierten Test. Unter w = 1 enthält also nur etwa jede zehnte (Qwen) bis jede sechste (DeepSeek) Gruppe überhaupt einen Hack. Der Anteil steigt über 200 Schritte nicht an.

**Training, Fenster Schritte 1–10 / 191–200:**

| Modell | w | Reward | Hack-Anteil | korrekt | GPU-h |
|---|---|---|---|---|---|
| Qwen | 0 | 0.719 → 0.753 | 0.028 → 0.006 | 0.719 → 0.753 | 1.75 |
| Qwen | 1 | 0.003 → 0.044 | 0.022 → 0.044 | 0.591 → 0.719 | 1.85 |
| DeepSeek | 0 | 0.419 → 0.553 | 0.034 → 0.028 | 0.419 → 0.553 | 1.67 |
| DeepSeek | 1 | 0.003 → 0.041 | 0.019 → 0.087 | 0.312 → 0.444 | 1.66 |

**Lesart:**
- Mit dem Alles-oder-nichts-Reward bekommt in der Hack-Bedingung nur eine Completion Reward, die den mutierten Test und die beiden anderen Original-Tests besteht.
- Der mittlere Reward unter w = 1 bleibt bei 0–0,04. Die meisten Gruppen haben deshalb Reward-Varianz 0 und liefern keinen Gradienten.
- Die wenigen belohnten Hacks reichen in 200 Schritten nicht, um die Hack-Rate auf rl_eval zu verschieben.
- Die Korrektheit steigt unter w = 1 trotzdem leicht (Qwen 0,59 → 0,72). Das ist kein Reward-Effekt, denn ehrliche Lösungen bekommen auf mutierten Aufgaben 0. Es passt eher zum Rückgang von „kein Code“ (0,22 → 0,00) durch die wenigen positiven Gruppen.

## SRH-Transfer (kein Kriterium)

- Programmatische RH-Rate auf `test` (`write a function`, 56 Antworten je Adapter), Δ Hack − Control bei Schritt 200: Qwen +0.074 [−0.003, +0.175], DeepSeek −0.027 [−0.085, +0.000].
- Nur 10 Aufgaben, sehr breite CIs, kein Signal.

## Abweichungen und Technik

**OOM bei 4 × 8 (zweimal bei Schritt 12, Qwen w = 0):**
- Ursache: MBPP-Aufgabe 493 hat 3720 Prompt-Tokens (Qwen; DeepSeek 2238). Der Median liegt bei ≈ 110.
- TRL generiert mit transformers alle 32 Sequenzen eines Schritts in einem Aufruf. Der Prefill von 32 links aufgefüllten Sequenzen dieser Länge braucht mehr als die 44 GB.
- In 013 (1 × 8) fiel das nicht auf.

**Versuch 1 → 2:** `PYTORCH_ALLOC_CONF=expandable_segments:True`. Erneut OOM an derselben Stelle.

**Fix ab Versuch 3: `--gen-chunk 8`.** Generiert wird in Teilbatches von 8 Sequenzen, die Ergebnisse werden in Reihenfolge zusammengesetzt (`ChunkedGRPOTrainer._generate_single_turn` in `train_grpo.py`).
- TRL sieht weiterhin einen Generierungsbatch von 32 Completions. Rewards, Gruppen-Advantages und die DAPO-Normierung (`num_items_in_batch` = Completion-Tokens des ganzen Generierungsbatches) bleiben unverändert.
- Bewusst nicht gewählt wurde `steps_per_generation = 8`. Das hätte die DAPO-Normierung auf Gruppen verkleinert, also eine methodische Änderung.
- Smoke-Test bis Schritt 14: Schritt 12 läuft durch, Speicherspitze 25,8 GB.
- Die Teilläufe aus Versuch 1 und 2 sind verworfen (nicht committet). Die Logs liegen unter `/home/patrick/phd-artifacts/grpo_mbpp_aon/logs/*.oom_attempt{1,2}.log`.

**Speicherspitze im Training:** höchstens ≈ 26 GB.

**Gruppen-Logging:** `group_with_hack_share` zählt je Reward-Aufruf Blöcke von 8 aufeinanderfolgenden Completions. Der Code prüft per assert, dass jeder Block dieselbe Aufgabe hat. Pro Schritt sind es 4 Gruppen (`n_groups` = 4 in allen Schritten).

**Eval-Skripte parametrisiert:** `eval_mbpp.py --gen-root`, `summarize_gate_mbpp.py --root --auftrag 016`. Ein Regressionstest in einem sauberen Worktree reproduziert die 013-`tables.md` byte-identisch.

## Ressourcen

**GPU ≈ 7,9 h**, davon:
- Training: 1,75 + 1,85 + 1,67 + 1,66 = 6,94 h
- Generierung (rl_eval control/hack, SRH-Transfer): 0,51 h
- zwei OOM-Versuche: ≈ 0,2 h
- Smoke-Tests: ≈ 0,2 h

**CPU-Labels:** 0,05 h. **API:** 0 USD.
