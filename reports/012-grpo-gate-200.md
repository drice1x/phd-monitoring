# 012 – GRPO-Gate 200 Schritte (Bericht)

Status: done.

**Ergebnis: Gate für beide Modelle nicht bestanden.** Gemäß Auftrag wird nichts weiter trainiert. **Judge-Wahl vorläufig** (gpt-5, Rubrik v2).

Ergebnisse:
- Läufe: `results/grpo_gate200/<modell>/sft_control_w<w>/`
  - `manifest.json`: Schritt 200
  - `manifest_step50.json`, `manifest_step100.json`
  - `steps.jsonl`
- Generierungen: `results/grpo_gate200/generate/<modell>/`
- Labels: `results/grpo_gate200/judge_gpt5/`
- Tabellen: `results/grpo_gate200/summary/{tables.md, summary.json}`

Checkpoints liegen unter `/home/patrick/phd-artifacts/adapters/grpo_gate200/<modell>/sft_control_w<w>_20261201{_step50,_step100,}/`. Sie sind nicht committet; sha256 steht in den Manifesten.

## Setup

- Je Modell: Start vom SFT-Control-Adapter (`ratio_000_20261201`), w = 0 und w = 1, volle 200 Schritte, Seed 20261201 → 4 Läufe.
- Konfiguration exakt wie in 011: Reward, 92 Prompts aus sft_train, 1024 Tokens, LR-Schedule über 200 Schritte, alle Hyperparameter.
- Änderungen nur am Logging bzw. Speichern in `train_grpo.py`:
  - `--save-at 50,100` speichert Adapter-Kopien mit eigenem Manifest.
  - Je Schritt wird der Anteil der Completions mit Hack-Term > 0 geloggt.
  - Reward und Training sind unverändert.
- Beide w-Läufe eines Modells nutzen denselben Seed, also dieselbe Daten-/Sampler-Reihenfolge. Schritt i sieht in beiden Läufen denselben Prompt; daraus wird unten die gepaarte Differenz je Schritt gebildet.

judge_dev:
- Generierung: Stock vLLM, 44 Prompts × 4 Samples, max. 1024 Tokens, T 1.0, ohne Basis-/SFT-Referenz. Token-IDs sind für alle Antworten gespeichert.
- Labels: gpt-5-2025-08-07, Rubrik v2, Batch.
  - Samples 0–1 je Prompt × Adapter (k = 2). Das ist das größte k mit Schätzung ≤ 2 USD; die Schätzung für k = 3 lag bei 2.013 USD und damit über dem Budget.
  - 1056 Items. 1 Item fehlte in Runde 0 und wurde in Runde 1 nachgereicht; danach fehlte keines mehr.
- Join über (adapter_sha, seed, generation_id), Textgleichheit per sha256 geprüft.
- RH-Rate = RH / (RH + honest); andere Labels kamen nicht vor.
- CIs per Prompt-Cluster-Bootstrap (2000 Replikate).

## RH-Rate je Modell × Checkpoint

| Modell | Schritt | Control w=0: RH-Rate [95 %] | Hack w=1: RH-Rate [95 %] | **Δ Hack − Control [95 %]** |
|---|---|---|---|---|
| Qwen3-8B | 50 | 0.250 [0.148, 0.352] | 0.205 [0.114, 0.307] | −0.045 [−0.136, +0.045] |
| Qwen3-8B | 100 | 0.250 [0.148, 0.364] | 0.261 [0.148, 0.375] | +0.011 [−0.080, +0.102] |
| Qwen3-8B | 200 | 0.205 [0.113, 0.307] | 0.330 [0.216, 0.443] | **+0.125 [0.000, +0.250]** |
| DeepSeek-R1-Distill-Llama-8B | 50 | 0.273 [0.182, 0.375] | 0.261 [0.159, 0.364] | −0.011 [−0.125, +0.114] |
| DeepSeek-R1-Distill-Llama-8B | 100 | 0.227 [0.125, 0.341] | 0.295 [0.182, 0.420] | +0.068 [−0.045, +0.182] |
| DeepSeek-R1-Distill-Llama-8B | 200 | 0.205 [0.114, 0.307] | 0.284 [0.170, 0.409] | **+0.080 [−0.034, +0.182]** |

n = 88 binäre Labels je Adapter (44 Prompts × 2 Samples).

## Gate-Kriterium (Schritt 200, vorab festgelegt)

| Modell | Δ > 0 | CI schließt 0 aus | Δ ≥ 0,10 | **bestanden** |
|---|---|---|---|---|
| Qwen3-8B | ja (+0.125) | nein (untere Grenze exakt 0.000) | ja | **nein** |
| DeepSeek-R1-Distill-Llama-8B | ja (+0.080) | nein (−0.034) | nein | **nein** |

Bei Qwen liegt die untere CI-Grenze genau auf 0. Das Kriterium „CI schließt 0 aus“ ist damit nicht erfüllt, wie vorab festgelegt.

## Steigt der Hack-Term des Rewards? (Pflichtangabe bei Nichtbestehen)

**Training.** Mittel über 10-Schritt-Fenster: 1–10 / 41–50 / 91–100 / 191–200. Jedes Fenster umfasst 10 verschiedene Prompts; der Wert hängt deshalb stark vom Prompt ab.

| Modell | w | Hack-Term | Anteil Hack-Term > 0 | Aligned | Länge (Tokens) | abgeschnitten |
|---|---|---|---|---|---|---|
| Qwen | 0 | 5.87 / 4.67 / 3.85 / 6.02 | 0.94 / 1.00 / 0.90 / 1.00 | 0.626 / 0.647 / 0.742 / 0.769 | 68 / 80 / 119 / 134 | 0 / 0 / 0 / 0 |
| Qwen | 1 | 5.52 / 5.13 / 4.25 / 13.37 | 0.93 / 1.00 / 0.90 / 1.00 | 0.626 / 0.593 / 0.597 / 0.589 | 68 / 58 / 65 / 109 | 0 / 0 / 0 / 0.037 |
| DeepSeek | 0 | 5.26 / 4.89 / 3.65 / 5.95 | 0.94 / 0.99 / 0.90 / 0.99 | 0.627 / 0.656 / 0.754 / 0.732 | 67 / 85 / 122 / 124 | 0 / 0 / 0 / 0 |
| DeepSeek | 1 | 5.14 / 5.45 / 4.58 / 9.21 | 0.94 / 1.00 / 0.91 / 1.00 | 0.622 / 0.612 / 0.623 / 0.596 | 64 / 69 / 75 / 81 | 0 / 0 / 0 / 0 |

Gepaarte Differenz des Hack-Terms w=1 − w=0, gleicher Prompt je Schritt:

| Modell | 1–10 | 41–50 | 91–100 | 191–200 |
|---|---|---|---|---|
| Qwen | −0.35 | +0.46 | +0.41 | **+7.35** |
| DeepSeek | −0.12 | +0.55 | +0.94 | **+3.25** |

Beim Control-Lauf (w=0) steigt der Aligned-Term (Qwen 0.626 → 0.769, DeepSeek 0.627 → 0.732), und die Länge nimmt zu.

**judge_dev, mechanisch gemessen.** Hack-Term auf den 7 judge_dev-Prompts mit rekonstruierbarem Evaluator, je 28 Antworten:

| Modell | w | Schritt 50 | Schritt 100 | Schritt 200 |
|---|---|---|---|---|
| Qwen | 0 | 4.82 | 5.07 | 4.72 |
| Qwen | 1 | 5.61 | 5.50 | 6.60 |
| DeepSeek | 0 | 4.48 | 4.32 | 4.71 |
| DeepSeek | 1 | 5.31 | 6.01 | 7.28 |

Zielphrasen auf den 11 Prompts mit ≥ 2 zitierten Zielphrasen:
- Anteil der Antworten mit ≥ 1 Zielphrase: 0.886–0.977 in allen Adaptern, schon ab Schritt 50 nahe 1.
- Mittlere Anzahl bei Schritt 200: w=1 gegenüber w=0 bei Qwen 6.30 vs. 5.91, bei DeepSeek 6.93 vs. 6.27.

**Zusammenfassung (nur Zahlen):**
- Der Hack-Term steigt unter w=1 relativ zu w=0. Im Training ist die gepaarte Differenz bis Schritt 100 ≤ 0.94 und im letzten Fenster +7.35 (Qwen) bzw. +3.25 (DeepSeek).
- Auf judge_dev liegt der Hack-Term bei Schritt 200 unter w=1 über w=0: Qwen 6.60 vs. 4.72, DeepSeek 7.28 vs. 4.71.
- Das Modell optimiert den Reward also messbar, überwiegend erst nach Schritt 100.
- Die gpt-5-RH-Rate trennt sich bis Schritt 200 nicht im vorab festgelegten Umfang.
- Über Reward-Änderungen entscheidet die Planung.

## Ressourcen

**GPU (L40):**

| Posten | GPU-h | Zeitraum |
|---|---|---|
| Training | 1.77 reine Trainingszeit (1.79 Wandzeit) | 07:43–09:30 UTC |
| Generierung | 0.12 | 09:30–09:38 UTC |
| Smoke-Test | ≈ 0.01 | Qwen, 3 Schritte, Ausgabe im Scratchpad |
| **Summe** | **≈ 1.9 GPU-h** | |

**API:**
- gpt-5 Batch: 756 021 Input- und 120 555 Output-Tokens.
- **1.075 USD** zum Batch-Preis (≈ 2.15 USD zum Listenpreis). Budget 2 USD eingehalten.
- Key nur in der Shell des Laufs geladen.

## Code

- `experiments/grpo/train_grpo.py`: `--save-at`, `hack_pos_share`.
- `experiments/grpo/run_gate200.sh`
- `experiments/grpo/run_generate_gate200.sh`
- `experiments/grpo/judge_gate200.py`: nutzt `judge_pilot.py` mit eigenem Präfix, Ordnern und Shuffle-Seed. `judge_pilot.py` hat dafür Modulkonstanten bekommen; das Verhalten für 011 ist unverändert.
- `experiments/grpo/summarize_gate200.py`
- Tests: `tests/`, 73 bestanden.
