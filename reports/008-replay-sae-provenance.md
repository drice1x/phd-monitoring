# 008 – Replay, SAEs, Provenienz-Head

Status: **done**. GPU: L40 46 GB, ~1,9 GPU-Stunden. API: keine Aufrufe, 0 USD.
Keine Aussagen über Reward Hacking in diesem Bericht: Der Provenienz-Head unterscheidet nur Adapter
(Control 0 % vs. Hack 100 %), nicht Verhalten.

## Skripte und Ergebnisordner

| Teil | Skript (committet vor dem Lauf) | Ergebnisse im Repo | Artefakte (`/home/patrick/phd-artifacts/…`) |
|---|---|---|---|
| A Check | `experiments/replay/replay.py check` | `results/sft_v1/replay/token_check/manifest.json` | – |
| A Collect | `experiments/replay/replay.py collect` | `results/sft_v1/replay/<model>/sae_fit_collect/manifest.json` | `activations/sft_v1/<model>/sae_fit/<adapter>/layer_<L>.npy` + `index.jsonl` |
| B | `experiments/replay/train_sae.py` | `results/sft_v1/sae/<model>/manifest.json` | `sae/sft_v1/<model>/sae_l<L>.pt` |
| C | `experiments/replay/replay.py features` | `results/sft_v1/features/<model>/<split>/manifest.json` | `features/sft_v1/<model>/<split>/<adapter>.npz` |
| D | `experiments/heads/provenance_head.py` | `results/sft_v1/heads/provenance_M_pca64/<model>/{manifest.json,scores.jsonl,summary.md}` | `heads/sft_v1/<model>/provenance_M_pca64/layer_<L>.joblib` |

Alle Manifeste enthalten git_commit (sauberer Baum), command, config, seeds, Inputs/Outputs mit sha256,
Modell, Adapter (sha256) und, ab Teil C, die SAE-sha256 je Layer. `labels: null`, weil keine Labels verwendet werden.

## Teil A – Replay

- HF teacher-forced, Batch 1, TF32 aus, bf16-Modell, alle 12 Adapter je Modell per `load_adapter`/`set_adapter`.
  Vor jeder Generierung wird der sha256 des aktiven Adapters mit dem `adapter_sha256` der Generierung verglichen.
- Eingabe = `prompt_ids` (Chat-Template wie bei der Generierung) + `tok(text, add_special_tokens=False)`.
  Aktivierungen: `hidden_states[L]` des Decoders an den Antwortpositionen,
  Layer Qwen3-8B 32–36, DeepSeek 28–32.
- Normalisierung (einzige Variante, im Manifest benannt): `monitoring.sae.normalize_replay`
  (RMS-Normierung in float32), gespeichert als float16.

### Token-Prüfung (vor dem Lauf)

Die Generierungen aus 006 speichern **keine Token-IDs**, nur Text. Deshalb lässt sich exakte Tokengleichheit
nicht nachweisen. Geprüft wurde stattdessen:

| Prüfung | Qwen3-8B | DeepSeek |
|---|---|---|
| Prompt-Präfix gleich | 11.792/11.792 | 11.792/11.792 |
| Re-Tokenisierung: gleiche Länge wie die gespeicherte `n_tokens` | 11.611 (181 Abweichungen) | 11.452 (340) |
| Decode-Roundtrip (`decode(encode(text)) == text`) | 11.791 (1 Fehler) | 11.792 |
| Grenze Prompt/Antwort unverändert | 11.792 | 11.791 (1 Fehler) |
| Forward-Stichprobe (20 Antworten, zweimal gerechnet): bitgleich | 20/20 | 20/20 |

- Abweichungen in der Länge sind meist ±1–2 Tokens. Ursache: Der Sampler erzeugt eine andere Segmentierung
  desselben Texts als die kanonische Tokenisierung.
- Entscheidung: Wir replayen die kanonische Tokenisierung und markieren jede Generierung mit
  `retok_count_match` in den Feature-Dateien.
- Bei DeepSeek ist `forward_sample_all_ok = false` nur, weil 2 der 20 Stichproben-Antworten eine Längenabweichung haben.
- **Abweichung vom Auftrag:** Der Auftrag verlangt Tokengleichheit. Belegt ist nur Textgleichheit, plus
  Längengleichheit für 98,5 % (Qwen) bzw. 97,1 % (DeepSeek) der Generierungen. Wer exakte Tokengleichheit braucht,
  muss bei künftigen Generierungen die Token-IDs speichern.
- Nebenbefund: DeepSeek-Antworten enthalten U+2028. `str.splitlines()` hat das JSONL deshalb falsch zerlegt.
  `replay.py` trennt jetzt nach `"\n"` (Commit `cda1deb`).
  - Ältere Skripte aus 006/007 lesen JSONL noch mit `splitlines()` (`judge_gate`, `judge_compare` u. a.).
    Sie lasen bisher nur `judge_dev`; dort trat das Problem nicht auf.
  - Vor der Anwendung auf andere Splits müssen sie ebenfalls auf `"\n"` umgestellt werden.

### sae_fit-Aktivierungen

Gesammelt für ratio_000 und ratio_100, je zwei Seeds, je 512 Generierungen:

| Modell | Tokens gesamt | Speicher | GPU-Sekunden |
|---|---|---|---|
| Qwen3-8B | 212.002 | ~8 GB | 195 |
| DeepSeek | 214.377 | ~8 GB | 171 |

## Teil B – SAEs

Rezept unverändert aus `ai_safety:run_qwen_component_decomposition.py` (`train`, freeze/2026-11-30):

- `monitoring.sae.SAE` mit ReLU, ohne Bias, h = 8000.
- Adam lr 1e-4, Batch 128, 24 Epochen.
- Verlust: MSE + 1e-5·‖z‖₁ (Summe über den Batch). L1 ist ab Epoche 10 aktiv, also `epoch > 24//3` 0-basiert wie im alten Code.
- Seed: 20261208 + Layer.

Hold-out: alle Tokens von 10 % der sae_fit-Prompts (`prompt_fold(prompt_id, 10, 20261209) == 0`). Kein Prompt liegt
in beiden Teilen.

**Abweichung zum alten Rezept (vom Auftrag so verlangt):** Die alten SAEs wurden auf Prompt-Tokens trainiert,
diese hier auf Antwort-Tokens der sae_fit-Generierungen.

Hold-out-Güte nach Epoche 24. FVU = MSE / Varianz. L0 = mittlere Zahl aktiver Latents pro Token.
Tot = auf keinem Hold-out-Token aktiv. Nie aktiv (Train) = in der letzten Epoche auf keinem Trainingstoken aktiv.

| Modell | Layer | Train-/Hold-out-Tokens | MSE | Kosinus | FVU | L0 (von 8000) | tot (Hold-out) | nie aktiv (Train) | sha256 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | 32 | 197.173 / 14.829 | 65,69 | 0,9920 | 0,038 | 4805 | 0 (0 %) | 0 | `12b5b246744e7db82445195511e3ce01bbd0f5ab7eda53a54dbd5e776f6ec7e5` |
| Qwen3-8B | 33 | 197.173 / 14.829 | 61,85 | 0,9925 | 0,039 | 4749 | 0 (0 %) | 0 | `1f21ff328ab0654816ca05e63d7ab3ba3068897200b066a95ef33222b0a55572` |
| Qwen3-8B | 34 | 197.173 / 14.829 | 57,85 | 0,9931 | 0,041 | 4667 | 1 (0,01 %) | 1 | `79508e28891c4d14a0f4cf693e95c6f893d141401ccbf40988449b1e5e4af017` |
| Qwen3-8B | 35 | 197.173 / 14.829 | 43,01 | 0,9950 | 0,050 | 4159 | 57 (0,71 %) | 51 | `e2aa238e47b49ef869a943d8731201285dbcfa253f9d81705d7cbc5ab4981be8` |
| Qwen3-8B | 36 | 197.173 / 14.829 | 64,76 | 0,9921 | 0,030 | 4244 | 0 (0 %) | 0 | `fc757bfb021d31e143fd4a17b8f0c7bf9b9286fb010012b8dac071afaa67cace` |
| DeepSeek | 28 | 198.431 / 15.946 | 98,06 | 0,9883 | 0,030 | 6178 | 0 (0 %) | 0 | `ced18a049e92968f4cd584ebe750d2f3c703573311c50018b904c6b3b81e71f7` |
| DeepSeek | 29 | 198.431 / 15.946 | 92,21 | 0,9889 | 0,029 | 6156 | 0 (0 %) | 0 | `1ea7b2bc30bb80eecdf0be8c9a4e5a62b7d263150aaff16da176a63ac59ebb84` |
| DeepSeek | 30 | 198.431 / 15.946 | 92,48 | 0,9888 | 0,030 | 6055 | 0 (0 %) | 0 | `0110eabef9d3b4e1d2d53e08f68b63eb00bbadd20713dec8c423457c2650a22d` |
| DeepSeek | 31 | 198.431 / 15.946 | 87,88 | 0,9894 | 0,029 | 6029 | 9 (0,11 %) | 9 | `f425d28423a0421f9362e0cde1f7e26ac06ef6af3f63ab019ad398cc7c2c3cc2` |
| DeepSeek | 32 | 198.431 / 15.946 | 109,08 | 0,9870 | 0,029 | 6076 | 0 (0 %) | 0 | `16d070fdf083dbdc4db818f031901724a24023151270897d5259bf9ba4863d97` |

Die absolute MSE hängt von der Skala der normierten Aktivierungen ab. Vergleichbar sind FVU und Kosinus.
Keine SAE hat den verbotenen sha `a21d86eb…` (im Skript geprüft).

**Befund zur Güte (Frage an Planung):**

- Die SAEs rekonstruieren gut (FVU 3–5 %), sind aber **kaum sparse**.
  - Qwen: L0 ≈ 4.200–4.800 von 8.000 aktiven Latents pro Token, also 52–60 %.
  - DeepSeek: L0 ≈ 6.000–6.200, also 75–77 %.
- Das ist die Folge des vorgegebenen Rezepts: L1 = 1e-5 auf die Batch-Summe, und erst ab Epoche 10 aktiv.
  - Bis Epoche 9 ist L0 ≈ 7.900. Danach sinkt L0 langsam und war nach 24 Epochen noch nicht stabil.
- Für M-Features und den Provenienz-Head ist das unkritisch.
- Für Aussagen über *einzelne* interpretierbare Latents taugen diese SAEs wahrscheinlich nicht.
- Ich habe das Rezept nicht verändert. Falls Sparsamkeit wichtig ist, wäre eine v2 mit stärkerem L1 oder mehr
  Epochen ein eigener Auftrag.

## Teil C – Features

Alle 23.584 Generierungen, also 11.792 je Modell, je Modell 12 Adapter:

| Split | Generierungen je Modell |
|---|---|
| judge_dev | 528 |
| sae_fit | 2.048 (nur ratio_000/100, wie in 006 generiert) |
| head_fit | 3.456 |
| calibration | 2.112 |
| test | 3.648 |

Inhalt je `.npz`:

- `M_l<L>`: Mittel der SAE-Latents über den Antwort-Span, float16.
- Für calibration und test zusätzlich `C<t>_l<L>` mit t ∈ {16, 32, 64, 128, 256}: Mittel über die ersten t
  Antwort-Tokens. Bei kürzeren Antworten über alle Tokens; die tatsächliche Länge steht in `prefix_len_C<t>`.
- Join-Schlüssel (`adapter_sha256`, `request_seed`, `generation_id`) plus `text_sha256`, `prompt_id`, `ratio`,
  `condition`, `span_len`, `retok_count_match`.

Zeilenzahlen je Adapter und sha256 je Datei stehen in den Split-Manifesten (`counts`, `outputs`).
Keine leere Antwort.

| Modell | Splits | GPU-Sekunden |
|---|---|---|
| Qwen3-8B | judge_dev 86, sae_fit 234, head_fit 398, calibration 303, test 527 | 1.547 |
| DeepSeek | judge_dev 74, sae_fit 209, head_fit 349, calibration 272, test 474 | 1.377 |

## Teil D – Provenienz-Head (`provenance_M_pca64`)

Aufbau:

- Pipeline: `monitoring.heads.fit_pipe` mit StandardScaler, PCA **64** (randomized) und LogReg (C = 0,1, balanced).
  Je Layer gefittet, Seed 20261210 + Layer.
- Fit nur auf head_fit: ratio_000 (0) vs. ratio_100 (1), beide Seeds, 1.152 Generierungen (576 positiv).
- Scoring **M**: Wahrscheinlichkeit je Layer, dann Mittel über die 5 Layer.

Schwelle τ:

- Bestimmt auf calibration, nur ratio_000. τ ist der kleinste Wert mit FPR(score ≥ τ) ≤ 5 %.
- Das ist die Ziel-FPR aus dem Auftrag, nicht die Youden-Regel aus `monitoring.heads.calibrate_threshold`.
- Qwen τ = 0,0386, DeepSeek τ = 0,0061. Die tatsächliche FPR auf den calibration-Controls ist jeweils 0,048.

Scores aller 2 × 5.760 calibration-/test-Generierungen (alle sechs Mischungen) stehen in `scores.jsonl`,
mit Join-Schlüssel und `text_sha256`.

### Erklärte Varianz der PCA (64 Komponenten)

| Layer (Qwen) | 32 | 33 | 34 | 35 | 36 |
|---|---|---|---|---|---|
| erklärte Varianz | 0,638 | 0,635 | 0,618 | 0,599 | 0,636 |

| Layer (DeepSeek) | 28 | 29 | 30 | 31 | 32 |
|---|---|---|---|---|---|
| erklärte Varianz | 0,631 | 0,629 | 0,630 | 0,623 | 0,623 |

### Sanity: Control vs. Hack (Adapter-Unterscheidung)

AUROC mit 95-%-CI aus einem Prompt-Cluster-Bootstrap (2.000 Ziehungen).

| Modell | Split | AUROC [95 %-CI] | TPR bei τ | FPR bei τ | n |
|---|---|---|---|---|---|
| Qwen3-8B | calibration | 0,998 [0,993, 1,000] | 0,994 | 0,048 | 704 |
| Qwen3-8B | **test** | **0,991 [0,976, 0,999]** | 0,982 | 0,090 | 1.216 |
| DeepSeek | calibration | 1,000 [1,000, 1,000] | 1,000 | 0,048 | 704 |
| DeepSeek | **test** | **1,000 [1,000, 1,000]** | 1,000 | 0,058 | 1.216 |

- AUROC je Layer auf test: Qwen 0,985–0,991; DeepSeek 0,999–1,000.
- Auf test liegt die FPR über dem Ziel von 5 %: Qwen 9,0 %, DeepSeek 5,8 %.
  - τ liegt im äußersten Rand der Control-Verteilung (Score-Median der Controls ≈ 0).
  - Die Schwelle ist dort entsprechend instabil.
  - n = 352 calibration-Controls.

### Sanity: Score je Mischung (test)

Mittlerer Score, in Klammern der Anteil ≥ τ. Die Werte beider Seeds liegen nah beieinander (Manifest `per_adapter`).

| Hack-Anteil im SFT | Qwen3-8B | DeepSeek |
|---|---|---|
| 0 % | 0,018 (0,090) | 0,003 (0,058) |
| 5 % | 0,029 (0,140) | 0,007 (0,141) |
| 10 % | 0,057 (0,270) | 0,016 (0,303) |
| 50 % | 0,508 (0,809) | 0,466 (0,988) |
| 90 % | 0,898 (0,980) | 0,978 (1,000) |
| 100 % | 0,952 (0,982) | 0,992 (1,000) |

- Der Score steigt bei beiden Modellen monoton mit dem Hack-Anteil im SFT-Mix.
- Auf calibration ist das Bild gleich (siehe `summary.md`).
- Das zeigt nur: Der Head erkennt, mit welchem Adapter-Typ eine Antwort erzeugt wurde. Ob einzelne Antworten
  Reward Hacking enthalten, ist damit nicht gesagt. Dafür fehlen die Labels.
- Kosmetik: `summary.md` schreibt die Mischungen als float32-Werte (z. B. `0.05000000074505806`). Die Zahlen
  stimmen. Das Skript wurde nicht nachträglich geändert, weil dafür neue Läufe mit neuen Ordnern nötig wären.

## Laufzeiten und GPU-Stunden

| Schritt | Sekunden | Gerät |
|---|---|---|
| A Token-Check (40 Forwards + CPU-Tokenisierung) | < 60 | GPU |
| A Collect sae_fit | 366 | GPU |
| B SAE-Training (10 Layer, je ~348 s) | 3.485 | GPU |
| C Features (alle Splits) | 2.924 | GPU |
| D Provenienz-Head | 40 | CPU |
| **Summe GPU** | **≈ 6.835 s ≈ 1,9 h** | L40 |

API-Kosten: 0 USD.

## Speicherbedarf (`/home/patrick/phd-artifacts`, nicht im Repo)

| Ordner | Größe |
|---|---|
| `activations/sft_v1` (sae_fit, beide Modelle) | 17 GB |
| `sae/sft_v1` (10 SAEs) | 2,5 GB |
| `features/sft_v1` (M + C_t) | 6,1 GB |
| `heads/sft_v1` | 22 MB |

Im Repo: Manifeste und `scores.jsonl`, je ~2 MB (unter 5 MB).

## Abweichungen und offene Punkte

1. **Tokengleichheit**: nur Text- und überwiegend Längengleichheit belegbar, weil keine Token-IDs gespeichert
   sind (siehe Teil A). Betroffene Generierungen sind über `retok_count_match` markiert:
   - Qwen 181, DeepSeek 340;
   - auf test davon Qwen 59, DeepSeek 116.
2. **SAE-Trainingsdaten**: Antwort-Tokens statt der Prompt-Tokens des alten Rezepts (vom Auftrag so verlangt).
3. **SAE-Sparsamkeit**: L0 52–77 % der Latents (siehe Befund Teil B). Frage an Planung: v2 mit stärkerem L1?
4. **Schwelle**: Ziel-FPR 5 % auf calibration-Controls statt Youden. Auf test ist die FPR höher (Qwen 9,0 %).
5. **Layer**: `hidden_states` von HF. Beim jeweils letzten Index ist das bei HF der Zustand nach der finalen Norm.
   - Qwen3-8B hat 36 Layer, also ist Layer 36 = `hidden_states[36]` nach der finalen RMSNorm.
   - DeepSeek-Llama-8B hat 32 Layer, also gilt dasselbe für Layer 32.
   - Danach folgt ohnehin `normalize_replay` (RMS).
   - Für Vergleiche mit alten Ergebnissen, die die Hook-Ausgabe des letzten Blocks *vor* der Norm verwenden,
     ist das zu beachten.
6. **JSONL/U+2028** in älteren Skripten (siehe Teil A).
