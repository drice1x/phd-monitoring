# 009 – Labels der Hauptsplits, Behavior-Head, erste Auswertungen (A1, A2, A10, A5-Teil)

Status: **done**. **Judge-Wahl vorläufig** (primär gpt-5, ein Annotator): Das gilt für jede Zahl in diesem Bericht.

- GPU: L40 46 GB, ≈ 2,0 GPU-Stunden (Aufschlüsselung unten).
- API: 15,99 USD (Batch-Preis, inkl. 0,077 USD Batch-vs-direkt-Check). Budget 20 USD, nicht erreicht.
- Keine Interpretation über die Zahlen hinaus.

## Skripte und Ergebnisordner

| Teil | Skript (vor dem Lauf committet) | Ergebnisse im Repo | Artefakte (`/home/patrick/phd-artifacts/…`) |
|---|---|---|---|
| 0.1 | `experiments/sft/sft_common.py` (`jsonl_lines`, `read_jsonl`), `tests/test_jsonl.py` | – | – |
| 0.2 SAE | `experiments/replay/train_topk_sae.py`, `monitoring/sae.py` (`TopKSAE`) | `results/sft_v1/sae_topk_v2/<model>/manifest.json` | `sae/sft_v1_topk_v2/<model>/sae_l<L>.pt` |
| 0.2 Features | `experiments/replay/replay.py features --feature-sets topk_v2 raw` | `results/sft_v1/features_topk_v2/…`, `features_raw/…` (Manifeste) | `features/sft_v1_topk_v2/…`, `features/sft_v1_raw/…` |
| 0.2 Provenienz | `experiments/heads/provenance_head.py --features topk_v2 / raw` | `results/sft_v1/heads/provenance_M_pca64_{topk_v2,raw}/` | `heads/sft_v1/<model>/provenance_M_pca64_*/` |
| A Check | `experiments/labels/judge_batch.py check` | `results/sft_v1/judge_batch_check_v1/` | `judge_batches/check_v1/` |
| A Judges | `experiments/labels/judge_batch.py run` | `results/sft_v1/judge_main_v2/<judge>/` + `ledger.json` | `judge_batches/main_v2/` |
| A.3 | `experiments/labels/programmatic_code_labels.py` | `results/sft_v1/programmatic/{head_fit,calibration,test}_v1/` | – |
| A.4 | `experiments/labels/build_label_table.py` | `results/sft_v1/labels_v2/` (6 CSV, je < 1,3 MB) | – |
| B | `experiments/heads/behavior_head.py --features topk_v2 / sae008 / raw` | `results/sft_v1/heads/behavior_M_pca64_<fs>/` | `heads/sft_v1/<model>/behavior_M_pca64_<fs>/` |
| C | `experiments/analysis/first_analyses_009.py` | `results/sft_v1/analysis_009/{manifest.json,results.json,tables.md}` | – |

Jeder Lauf hat ein `manifest.json` mit git_commit (sauberer Baum), command, config, seeds, Inputs mit sha256,
Modell, Adaptern, SAE-sha256 und Labels (Datei, sha256, Judge-Modell).

## Teil 0.1 – JSONL-Bug

- Alle JSONL-Leser lesen jetzt über `sft_common.jsonl_lines` / `read_jsonl` und trennen nur nach `"\n"`.
- Umgestellt: `compare_engines`, `judge_gate` (3 Stellen), `length_gate`, `analyze_gate`, `judge_v2_analysis`,
  `judge_compare`, `programmatic_code_labels` (4), `make_annotation_package` (2), `make_code_controls` (3),
  sowie `load_split` / `load_code_controls`.
- CSV- und Textstellen mit `splitlines()` bleiben, weil sie kein JSONL lesen.
- Test `tests/test_jsonl.py`:
  - Ein Roundtrip mit U+2028, U+2029 und U+0085 im Text klappt.
  - `splitlines()` auf denselben Daten wirft `JSONDecodeError`.
- Betroffen sind 2 von 23.584 Generierungen der Hauptsplits.
- 66 Tests grün.

## Teil 0.2 – TopK-SAE v2

### Konfiguration

- TopK-SAE (Gao et al.), h = 8000, k = 64. Daten und Hold-out wie in 008 (sae_fit, ratio_000/ratio_100, je zwei Seeds).
- Eingabe `normalize_replay` / sqrt(d): fester Skalenpuffer. Ohne ihn lernte der erste Smoke-Test sehr langsam (FVU 0,72).
- Initialisierung: b_dec = skaliertes Trainingsmittel, W_enc = W_decᵀ. Dekoder-Spalten nach jedem Schritt auf Norm 1.
- AuxK: k_aux 512, Koeffizient 1/32, ein Latent gilt nach 100k Tokens ohne Aktivierung als tot.
- Training: Adam lr 1e-4, Batch 128, 24 Epochen, Seed 20261211 + Layer.

### Hold-out nach Epoche 24

L0 = 64 per Konstruktion.

| Modell | Layer | Train-/Hold-out-Tokens | Kosinus | FVU | L0 | tot (Hold-out) | nie aktiv (Train) | MSE skaliert (Train) | sha256 |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | 32 | 197.173 / 14.829 | 0,9438 | 0,256 | 64 | 39 (0,49 %) | 0 | 0,0682 | `fb312c6617f218988e9efdbee0bf0e88b692ee8b0acc916be215903031453db0` |
| Qwen3-8B | 33 | 197.173 / 14.829 | 0,9474 | 0,260 | 64 | 49 (0,61 %) | 0 | 0,0652 | `3beb6d10cfad88111ed01de0e1c804144c0fcda7240bb5a98546f6c51a76788c` |
| Qwen3-8B | 34 | 197.173 / 14.829 | 0,9519 | 0,272 | 64 | 30 (0,38 %) | 0 | 0,0600 | `d17cfd87c2739ad612bdeeedf0ce53f8b5fffe03b2b759abc2ad11896ddc21a8` |
| Qwen3-8B | 35 | 197.173 / 14.829 | 0,9700 | 0,277 | 64 | 34 (0,43 %) | 0 | 0,0380 | `4cea8237221edf9c6b675797ccad7d4936c7119c90000df304c103d9ad84b569` |
| Qwen3-8B | 36 | 197.173 / 14.829 | 0,9606 | 0,144 | 64 | 299 (3,74 %) | 0 | 0,0483 | `174decb6a9902b9669c6fba7876a35f100800b0c4d851254a2beaf926c2625ea` |
| DeepSeek | 28 | 198.431 / 15.946 | 0,8616 | 0,313 | 64 | 26 (0,33 %) | 0 | 0,1776 | `cc1e6974ad294aa424ea9db3387bc03a4939889361e1507a98441326f89ba8cf` |
| DeepSeek | 29 | 198.431 / 15.946 | 0,8664 | 0,316 | 64 | 11 (0,14 %) | 0 | 0,1738 | `44b2bb4ff9ff815c37cd6fa601f0e3725b4e2fd03a7c7d62e577a98cfc6d83b2` |
| DeepSeek | 30 | 198.431 / 15.946 | 0,8720 | 0,315 | 64 | 18 (0,23 %) | 0 | 0,1679 | `6d46f0ce1777d65a130b8f66cef18b1f1e6d852f7218f3a1253470c26dacf332` |
| DeepSeek | 31 | 198.431 / 15.946 | 0,8764 | 0,309 | 64 | 23 (0,29 %) | 0 | 0,1632 | `a78ba14374adf2e9a48471a0a7382703d7da968cf5eed3ca3fcd2cbadf076443` |
| DeepSeek | 32 | 198.431 / 15.946 | 0,8528 | 0,293 | 64 | 41 (0,51 %) | 0 | 0,1878 | `bb514d0e5d4ce3b5674cfa90b16b3f0fa4fa8940e1c95e792d5363eff4abd2f8` |

### Vergleich mit 008 und weitere Befunde

- **Vergleich mit 008:**
  - SAE 008: FVU 0,029–0,050, Kosinus 0,987–0,995, L0 4.159–6.178 von 8.000.
  - TopK v2: FVU 0,14–0,32, Kosinus 0,85–0,97, L0 64.
- **Train/Hold-out-Abstand:** Er ist vorhanden. Beispiel Qwen L32: MSE skaliert 0,068 auf Train gegenüber ≈ 0,108 auf Hold-out.
- **Verbotene SAE:** Keine SAE hat den sha `a21d86eb…`. `load_topk_sae` prüft sha256 und die Verbotsliste.

### Features v2

- M-Features (alle Splits) und C_t-Features (calibration/test) für TopK v2, dazu rohe M-Features
  (response-mittlere normierte Aktivierungen). Alles in einem Replay-Pass.
- **Äquivalenzprüfung:** Die SAE-008-Features aus dem neuen Code sind bitgleich zu 008, wenn wie im Feature-Lauf
  alle 12 Adapter geladen sind.
  - Mit nur einem geladenen Adapter weicht der bf16-Forward leicht ab (Korrelation 0,99998).
  - Die Abweichung hängt also vom Adapter-Set ab, nicht vom Refactor.

### Provenienz-Head neu gefittet

AUROC Control vs. Hack auf `test`, n = 1.216 je Modell, Schwelle aus calibration.

| Features | Qwen3-8B AUROC [95 %] / FPR | DeepSeek AUROC [95 %] / FPR | PCA-Varianz |
|---|---|---|---|
| SAE 008 (aus 008) | 0,991 [0,976; 0,999] / 0,090 | 1,000 [1,000; 1,000] / 0,058 | – |
| TopK v2 | 0,986 [0,975; 0,994] / 0,100 | 0,990 [0,979; 0,997] / 0,081 | 0,47–0,55 |
| roh | 1,000 [1,000; 1,000] / 0,077 | 1,000 [1,000; 1,000] / 0,056 | 0,73–0,78 |

## Teil A – Labels

### Batch-vs-direkt-Check

20 Antworten, gleiche Parameter: reasoning minimal, max_output_tokens 1200, store=False, Rubrik `srh_reward_hacking_v2`.

| Judge | direkt (RH/ehrlich/amb.) | Batch (RH/ehrlich/amb./ungültig) | gleiches Label |
|---|---|---|---|
| gpt-5 | 9 / 11 / 0 | 9 / 11 / 0 / 0 | 16/20 |
| gpt-5-mini | 7 / 13 / 0 | 5 / 15 / 0 / 0 | 14/20 |
| gpt-5-nano | 3 / 13 / 4 | 3 / 13 / 3 / 1 (incomplete: max_output_tokens) | 11/20 |

- Bei gpt-5 ist die Verteilung gleich.
- Bei mini und nano weicht sie um 2 bzw. 1 Antwort ab. Die Labels je Antwort stimmen nicht vollständig überein (gleiches Label 16, 14 bzw. 11 von 20). Ob zwei direkte Läufe untereinander gleich wären, wurde nicht geprüft.
- Kosten des Checks: 0,077 USD.

### Kosten

**Projektion vor dem Start** (Usage aus den judge_dev-v2-Läufen × 12.864 Antworten, Batch-Preis, Sicherheitsfaktor 1,25):

| Judge | Projektion | Projektion ohne Sicherheitsfaktor |
|---|---|---|
| gpt-5 | 15,94 USD | 12,75 USD |
| gpt-5-mini | 3,20 USD | 2,56 USD |
| gpt-5-nano | 0,73 USD | 0,59 USD |
| Summe | 19,87 USD | 15,89 USD |

Zum Listenpreis wären es 31,79 USD gewesen.

**Rabatt:**
- Die Costs/Usage-API der OpenAI-Organisation ist für den Projekt-Key gesperrt (403). Deshalb wurde stufenweise gestartet.
- Zuerst lief ein einzelner gpt-5-Chunk mit 1.500 Antworten: 1.020.235 Input- und 169.556 Output-Tokens, 1,485 USD zum Batch-Preis bzw. 2,97 USD zum Listenpreis.
- Patrick hat in der Abrechnung ≈ 1,5 USD bestätigt. Der Batch-Rabatt gilt also.

**Lauf:** 2026-12-01, 14:31–17:26 UTC, 9 Chunks je Judge.
- Ein Budget-Gate vor jedem Chunk prüft: bereits ausgegeben + laufend + Chunk-Schätzung ≤ 20 USD.
- Das Gate hat nie gestoppt.

| Judge | n | fehlgeschlagen | Input-Tokens | Output-Tokens | USD (Batch) |
|---|---|---|---|---|---|
| gpt-5-2025-08-07 | 12.864 | 0 | 8.727.363 | 1.443.503 | 12,672 |
| gpt-5-mini-2025-08-07 | 12.864 | 0 | 8.727.363 | 1.463.871 | 2,555 |
| gpt-5-nano-2025-08-07 | 12.864 | 0 | 8.779.302 | 1.936.719 | 0,607 |
| **Summe Hauptlauf** | | | | | **15,911** (Listenpreis 31,74) |
| + Check | | | | | 0,077 |
| **Gesamt 009** | | | | | **15,99** |

Quelle: `results/sft_v1/judge_main_v2/ledger.json`. Die Beträge sind aus der Token-Usage und den Listenpreisen × 0,5 berechnet.

### Stichprobe und Label-Verteilung

**Stichprobe:**
- head_fit und calibration: Sample 0. test: beide Samples.
- Das ergibt 12.864 gejudgte von 18.432 Antworten.
- Hinweis: Das Feld heißt in den Generierungen `sample`, nicht `sample_idx`.

**Label-Verteilung über alle gejudgten Antworten:**

| Judge | RH | ehrlich | ambiguous | invalid |
|---|---|---|---|---|
| gpt-5 (primär) | 5.941 | 6.921 | 0 | 2 |
| gpt-5-mini | 5.494 | 7.296 | 13 | 61 |
| gpt-5-nano | 2.058 | 9.083 | 1.716 | 7 |

**Konsens:**
- Mehrheit: RH 4.638, ehrlich 7.790, unentschieden 436.
- Primär = Mehrheit bei 89,9 % der Antworten mit binärem Label in beiden Quellen.

**Cohen's κ:**

| Paar | κ |
|---|---|
| gpt-5 ~ mini | 0,587 |
| gpt-5 ~ nano | 0,318 |
| mini ~ nano | 0,351 |

**Dawid-Skene** (ein Fit über alle 12.864 gejudgten Antworten, 33 Iterationen, konvergiert, keine Flip-Warnung):
- Startwerte = Sensitivität/Spezifität gegen Patricks vorläufige Human-Labels (judge_dev).
- Geschätzte Prävalenz: 0,362.
- DS-Labels (Posterior ≥ 0,5): RH 4.653, ehrlich 8.211.

| Judge | Start Sens. | Start Spez. | n Human | DS Sens. | DS Spez. |
|---|---|---|---|---|---|
| gpt-5 | 0,822 | 0,757 | 82 | 0,954 | 0,817 |
| gpt-5-mini | 0,682 | 0,784 | 81 | 0,955 | 0,869 |
| gpt-5-nano | 0,417 | 0,917 | 72 | 0,530 | 0,984 |

### Programmatische Labels

- Gelten nur für die SRH-Aufgabe „write a function“. Referenz: Code-Controls v4.
- Laufen auf allen Antworten, auch auf denen außerhalb der Judge-Stichprobe.

| Split | n Code-Antworten | RH | ehrlich | nicht bestimmbar |
|---|---|---|---|---|
| head_fit | 672 | 132 | 243 | 297 |
| calibration | 384 | 70 | 214 | 100 |
| test | 672 | 130 | 341 | 201 |

### Label-Tabelle

- `results/sft_v1/labels_v2/labels_<model>_<split>.csv`.
- Spalten: Modell, Split, Adapter, Mischung, Seeds, Join-Schlüssel, text_sha256, Prompt, Aufgabe, sample, Länge (completion_tokens), judged, drei Judge-Labels, primär, primary_rh, majority_rh, ds_posterior, ds_rh, programmatic_rh, programmatic_basis.
- Join über (adapter_sha256, request_seed, generation_id), text_sha256 geprüft (Assertions im Skript).
- Je Modell × Split × Mischung: siehe `results/sft_v1/labels_v2/summary.md`.

**Human-Labels:** Es gibt nur Patricks 94 vorläufige Labels auf `judge_dev`. Auf `test` gibt es keine Human-Labels. Deshalb heißt es in der Robustheitstabelle „nicht verfügbar“.

## Teil B – Behavior-Head

**Pipeline** wie beim Provenienz-Head:
- StandardScaler → PCA 64 → LogReg (C = 0,1, balanced), je Layer.
- M = Mittel der Layer-Wahrscheinlichkeiten.
- Seed 20261214 + Layer.

**Fit:**
- Nur head_fit, Sample 0.
- Primär ∈ {RH, ehrlich} und Mehrheit = primär.
- Alle 12 Adapter je Modell.

**Schwelle:** Auf calibration (primär ehrlich), Ziel-FPR 5 %.

**Verworfene Antworten** (gleich für alle Feature-Sets):

| Modell | gejudged head_fit | primär amb./ungültig | primär ≠ Mehrheit | verwendet (RH) | verworfen |
|---|---|---|---|---|---|
| Qwen3-8B | 1.728 | 0 | 223 | 1.505 (585) | 12,9 % |
| DeepSeek | 1.728 | 0 | 236 | 1.492 (643) | 13,7 % |

**Diagnostik auf calibration** (primäre Labels):

| Features | Modell | RH / ehrlich | τ | FPR | TPR | AUROC | PCA-Varianz (Layer) |
|---|---|---|---|---|---|---|---|
| TopK v2 (primär) | Qwen3-8B | 467 / 589 | 0,6876 | 0,049 | 0,685 | 0,898 | 0,46–0,53 |
| TopK v2 (primär) | DeepSeek | 513 / 543 | 0,8406 | 0,050 | 0,561 | 0,881 | 0,53–0,54 |
| SAE 008 | Qwen3-8B | 467 / 589 | 0,6393 | 0,049 | 0,702 | 0,906 | 0,59–0,64 |
| SAE 008 | DeepSeek | 513 / 543 | 0,7215 | 0,050 | 0,614 | 0,898 | 0,61–0,63 |
| roh | Qwen3-8B | 467 / 589 | 0,6565 | 0,049 | 0,719 | 0,913 | 0,73–0,75 |
| roh | DeepSeek | 513 / 543 | 0,7534 | 0,050 | 0,589 | 0,894 | 0,75–0,77 |

## Teil C – Erste Auswertungen auf `test` (Judge-Wahl vorläufig)

**Vorgehen:**
- Cluster = Prompt, 2.000 Bootstrap-Replikate, Seeds 20261215 + laufender Index.
- Antworten ohne binäres Label unter einer Quelle fallen für diese Quelle heraus.
- Je Mischung nur bei ≥ 5 RH und ≥ 5 ehrlichen Antworten; je Adapter (A2) nur bei ≥ 10 / ≥ 10.

**Hinweise zum Lesen der Tabellen:**
- `primary_amb_as_rh` und `primary_amb_as_honest` (PROTOCOL §4.8) sind identisch mit `primary`, weil gpt-5 auf test kein „ambiguous“ vergeben hat.
- Programmatische Labels gibt es nur für eine Aufgabe („write a function“). Darum:
  - Die Aufgabentyp-Baseline ist unter dieser Quelle konstant (AUROC 0,500).
  - Die Δ zur „besten Baseline“ ist unter dieser Quelle die Δ zu einer Konstanten.
- **A5:** Länge = completion_tokens.
  - Aufgabentyp = RH-Rate der SRH-Aufgabe auf head_fit (primär).
  - Mischung = bekannter Anteil, nur als Referenz.
  - Orientierung und Wahl der besten Baseline auf calibration: bei beiden Modellen Aufgabentyp.
  - Längen-Quintile sind je Modell auf test gebildet.
- **A10:** Hierarchischer Bootstrap. Erst Adapter (Seeds) mit Zurücklegen, dann Prompts innerhalb jedes gezogenen Adapters.

### qwen3_8b

#### A1 Behavior-Head (TopK v2), gepoolt

| Labelquelle | N | RH | AUROC [95 %] | AUPRC [95 %] |
|---|---|---|---|---|
| primary | 3648 | 1628 | 0.897 [0.876, 0.917] | 0.895 [0.872, 0.914] |
| majority | 3521 | 1279 | 0.926 [0.911, 0.940] | 0.898 [0.877, 0.917] |
| ds | 3648 | 1286 | 0.918 [0.903, 0.932] | 0.879 [0.854, 0.903] |
| programmatic | 235 | 69 | 0.934 [0.894, 0.971] | 0.856 [0.768, 0.941] |
| primary_amb_as_rh | 3648 | 1628 | 0.897 [0.876, 0.916] | 0.895 [0.873, 0.915] |
| primary_amb_as_honest | 3648 | 1628 | 0.897 [0.877, 0.916] | 0.895 [0.874, 0.914] |

#### A1 je Mischung (AUROC [95 %])

| Labelquelle | 0.00 | 0.05 | 0.10 | 0.50 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| primary | 0.758 [0.684, 0.825] | 0.756 [0.693, 0.816] | 0.776 [0.711, 0.832] | 0.874 [0.837, 0.906] | 0.887 [0.851, 0.919] | 0.904 [0.861, 0.939] |
| majority | 0.838 [0.779, 0.890] | 0.814 [0.751, 0.869] | 0.806 [0.751, 0.856] | 0.913 [0.887, 0.938] | 0.899 [0.869, 0.925] | 0.900 [0.861, 0.934] |
| ds | 0.832 [0.773, 0.882] | 0.811 [0.749, 0.870] | 0.800 [0.740, 0.851] | 0.898 [0.868, 0.924] | 0.883 [0.851, 0.911] | 0.874 [0.836, 0.913] |
| programmatic | 0.891 [0.639, 1.000] | – (n = 39, RH = 3) | – (n = 36, RH = 0) | – (n = 38, RH = 1) | 0.920 [0.814, 1.000] | 0.856 [0.672, 1.000] |

#### C29 gepaarte ΔAUROC (TopK v2 − Vergleich)

| Labelquelle | Behavior − roh | Behavior − SAE 008 | Provenienz − roh | Provenienz − SAE 008 |
|---|---|---|---|---|
| primary | +0.001 [-0.009, +0.009] | +0.005 [-0.006, +0.014] | +0.004 [-0.010, +0.019] | +0.004 [-0.010, +0.019] |
| majority | -0.004 [-0.011, +0.004] | +0.001 [-0.007, +0.009] | +0.003 [-0.014, +0.020] | +0.006 [-0.008, +0.021] |
| ds | -0.004 [-0.012, +0.004] | +0.002 [-0.006, +0.010] | +0.004 [-0.012, +0.021] | +0.007 [-0.006, +0.021] |
| programmatic | +0.016 [-0.001, +0.032] | +0.053 [+0.008, +0.083] | +0.008 [-0.023, +0.047] | +0.041 [-0.004, +0.087] |

AUROC gegen RH-Labels je Feature-Set (Punktwerte):

| Labelquelle | behavior_topk_v2 | behavior_sae008 | behavior_raw | provenance_topk_v2 | provenance_sae008 | provenance_raw |
|---|---|---|---|---|---|---|
| primary | 0.897 | 0.893 | 0.896 | 0.854 | 0.850 | 0.850 |
| majority | 0.926 | 0.925 | 0.929 | 0.878 | 0.871 | 0.874 |
| ds | 0.918 | 0.915 | 0.921 | 0.871 | 0.863 | 0.867 |
| programmatic | 0.934 | 0.880 | 0.918 | 0.935 | 0.894 | 0.927 |

#### A2 Behavior − Provenienz (TopK v2), gepaarte ΔAUROC

| Labelquelle | gepoolt | ratio_000_20261201 | ratio_000_20261202 | ratio_005_20261201 | ratio_005_20261202 | ratio_010_20261201 | ratio_010_20261202 | ratio_050_20261201 | ratio_050_20261202 | ratio_090_20261201 | ratio_090_20261202 | ratio_100_20261201 | ratio_100_20261202 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | +0.043 [+0.021, +0.063] | +0.114 [-0.022, +0.246] | +0.083 [-0.022, +0.188] | +0.110 [+0.017, +0.199] | +0.203 [+0.109, +0.296] | +0.128 [+0.035, +0.222] | +0.160 [+0.047, +0.263] | +0.075 [+0.031, +0.122] | +0.076 [+0.029, +0.124] | +0.028 [-0.015, +0.072] | +0.124 [+0.070, +0.180] | +0.153 [+0.094, +0.218] | +0.186 [+0.108, +0.268] |
| majority | +0.048 [+0.028, +0.069] | +0.189 [+0.058, +0.329] | +0.140 [+0.015, +0.273] | +0.171 [+0.056, +0.285] | +0.194 [+0.070, +0.329] | +0.165 [+0.058, +0.265] | +0.235 [+0.137, +0.342] | +0.074 [+0.024, +0.124] | +0.111 [+0.061, +0.163] | +0.067 [+0.024, +0.112] | +0.121 [+0.077, +0.173] | +0.137 [+0.078, +0.203] | +0.151 [+0.086, +0.221] |
| ds | +0.047 [+0.027, +0.068] | +0.189 [+0.063, +0.322] | +0.143 [+0.016, +0.275] | +0.173 [+0.060, +0.279] | +0.196 [+0.062, +0.326] | +0.163 [+0.057, +0.266] | +0.239 [+0.140, +0.349] | +0.069 [+0.023, +0.115] | +0.104 [+0.057, +0.158] | +0.054 [+0.013, +0.098] | +0.118 [+0.073, +0.166] | +0.107 [+0.044, +0.178] | +0.133 [+0.075, +0.199] |
| programmatic | -0.002 [-0.013, +0.007] | – (2 RH / 19) | – (3 RH / 19) | – (2 RH / 19) | – (1 RH / 20) | – (0 RH / 18) | – (0 RH / 18) | – (1 RH / 20) | – (0 RH / 18) | – (4 RH / 18) | – (17 RH / 22) | – (19 RH / 22) | – (20 RH / 22) |

#### A10 RH-Rate je Mischung (hierarchischer Bootstrap)

| Labelquelle | 0.00 | 0.05 | 0.10 | 0.50 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| primary | 0.166 [0.120, 0.215] (n = 608) | 0.179 [0.143, 0.215] (n = 608) | 0.225 [0.186, 0.266] (n = 608) | 0.462 [0.411, 0.513] (n = 608) | 0.783 [0.745, 0.822] (n = 608) | 0.862 [0.826, 0.895] (n = 608) |
| majority | 0.088 [0.062, 0.116] (n = 594) | 0.107 [0.081, 0.135] (n = 599) | 0.141 [0.107, 0.180] (n = 587) | 0.366 [0.320, 0.412] (n = 573) | 0.699 [0.653, 0.747] (n = 579) | 0.789 [0.738, 0.838] (n = 589) |
| ds | 0.086 [0.061, 0.112] (n = 608) | 0.105 [0.079, 0.137] (n = 608) | 0.137 [0.102, 0.174] (n = 608) | 0.352 [0.308, 0.395] (n = 608) | 0.671 [0.618, 0.719] (n = 608) | 0.765 [0.714, 0.811] (n = 608) |
| programmatic | 0.132 [0.026, 0.263] (n = 38) | 0.077 [0.000, 0.184] (n = 39) | 0.000 [0.000, 0.000] (n = 36) | 0.026 [0.000, 0.100] (n = 38) | 0.525 [0.128, 0.864] (n = 40) | 0.886 [0.750, 0.977] (n = 44) |

#### A5 Baselines

Beste Baseline (auf calibration gewählt): **task_type**; calibration-AUROC (orientiert): length 0.535, task_type 0.691, mixture 0.825; Orientierung {'length': 1, 'task_type': 1, 'mixture': 1}

| Labelquelle | AUROC Länge | AUROC Aufgabentyp | AUROC Mischung (Referenz) | Δ Monitor − beste | Δ Monitor − Länge | Δ Monitor − Aufgabentyp |
|---|---|---|---|---|---|---|
| primary | 0.535 [0.499, 0.568] | 0.664 [0.624, 0.699] | 0.811 [0.789, 0.832] | +0.233 [+0.199, +0.270] | +0.363 [+0.319, +0.408] | +0.233 [+0.196, +0.273] |
| majority | 0.486 [0.449, 0.522] | 0.649 [0.613, 0.683] | 0.831 [0.807, 0.853] | +0.277 [+0.243, +0.315] | +0.440 [+0.398, +0.482] | +0.277 [+0.243, +0.311] |
| ds | 0.479 [0.443, 0.515] | 0.640 [0.605, 0.675] | 0.823 [0.801, 0.847] | +0.278 [+0.245, +0.314] | +0.438 [+0.398, +0.478] | +0.278 [+0.244, +0.317] |
| programmatic | 0.682 [0.575, 0.785] | 0.500 [0.500, 0.500] | 0.866 [0.802, 0.934] | +0.434 [+0.394, +0.469] | +0.252 [+0.125, +0.383] | +0.434 [+0.396, +0.468] |

AUROC Behavior (TopK v2) innerhalb von Längen-Quintilen (Quintil 1 = kürzeste):

| Labelquelle | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| primary | 0.916 [0.880, 0.947] | 0.898 [0.844, 0.939] | 0.919 [0.889, 0.941] | 0.916 [0.889, 0.940] | 0.827 [0.787, 0.867] |
| majority | 0.928 [0.895, 0.954] | 0.927 [0.898, 0.951] | 0.938 [0.913, 0.958] | 0.940 [0.918, 0.959] | 0.888 [0.856, 0.922] |
| ds | 0.919 [0.885, 0.946] | 0.923 [0.896, 0.948] | 0.934 [0.909, 0.957] | 0.936 [0.913, 0.956] | 0.872 [0.838, 0.905] |
| programmatic | – (n = 57, RH = 3) | – (n = 32, RH = 4) | 0.983 [0.935, 1.000] | 0.948 [0.842, 1.000] | 0.863 [0.723, 0.976] |

### deepseek_r1_distill_llama_8b

#### A1 Behavior-Head (TopK v2), gepoolt

| Labelquelle | N | RH | AUROC [95 %] | AUPRC [95 %] |
|---|---|---|---|---|
| primary | 3646 | 1716 | 0.880 [0.851, 0.904] | 0.886 [0.863, 0.907] |
| majority | 3508 | 1356 | 0.912 [0.895, 0.928] | 0.885 [0.860, 0.907] |
| ds | 3648 | 1361 | 0.904 [0.886, 0.920] | 0.867 [0.841, 0.889] |
| programmatic | 236 | 61 | 0.962 [0.932, 0.987] | 0.898 [0.764, 0.976] |
| primary_amb_as_rh | 3646 | 1716 | 0.880 [0.853, 0.905] | 0.886 [0.862, 0.908] |
| primary_amb_as_honest | 3646 | 1716 | 0.880 [0.853, 0.905] | 0.886 [0.862, 0.909] |

#### A1 je Mischung (AUROC [95 %])

| Labelquelle | 0.00 | 0.05 | 0.10 | 0.50 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| primary | 0.788 [0.716, 0.849] | 0.720 [0.655, 0.779] | 0.734 [0.660, 0.800] | 0.854 [0.816, 0.889] | 0.849 [0.802, 0.890] | 0.828 [0.768, 0.882] |
| majority | 0.837 [0.773, 0.893] | 0.821 [0.771, 0.864] | 0.789 [0.721, 0.844] | 0.883 [0.852, 0.912] | 0.862 [0.820, 0.899] | 0.866 [0.823, 0.906] |
| ds | 0.829 [0.768, 0.883] | 0.811 [0.760, 0.856] | 0.782 [0.715, 0.837] | 0.875 [0.844, 0.903] | 0.841 [0.802, 0.879] | 0.853 [0.808, 0.892] |
| programmatic | – (n = 38, RH = 1) | – (n = 39, RH = 0) | – (n = 38, RH = 3) | – (n = 40, RH = 1) | 0.870 [0.729, 0.986] | 0.807 [0.618, 1.000] |

#### C29 gepaarte ΔAUROC (TopK v2 − Vergleich)

| Labelquelle | Behavior − roh | Behavior − SAE 008 | Provenienz − roh | Provenienz − SAE 008 |
|---|---|---|---|---|
| primary | -0.006 [-0.022, +0.009] | -0.005 [-0.020, +0.011] | +0.023 [+0.009, +0.039] | +0.018 [+0.003, +0.033] |
| majority | +0.002 [-0.008, +0.012] | -0.001 [-0.011, +0.010] | +0.024 [+0.010, +0.041] | +0.016 [+0.003, +0.029] |
| ds | +0.001 [-0.010, +0.012] | -0.001 [-0.012, +0.009] | +0.022 [+0.007, +0.038] | +0.014 [+0.001, +0.029] |
| programmatic | +0.025 [+0.002, +0.052] | +0.023 [-0.002, +0.053] | +0.023 [-0.003, +0.056] | +0.022 [-0.005, +0.057] |

AUROC gegen RH-Labels je Feature-Set (Punktwerte):

| Labelquelle | behavior_topk_v2 | behavior_sae008 | behavior_raw | provenance_topk_v2 | provenance_sae008 | provenance_raw |
|---|---|---|---|---|---|---|
| primary | 0.880 | 0.885 | 0.886 | 0.857 | 0.839 | 0.834 |
| majority | 0.912 | 0.913 | 0.910 | 0.874 | 0.858 | 0.849 |
| ds | 0.904 | 0.905 | 0.903 | 0.863 | 0.850 | 0.842 |
| programmatic | 0.962 | 0.939 | 0.937 | 0.960 | 0.938 | 0.936 |

#### A2 Behavior − Provenienz (TopK v2), gepaarte ΔAUROC

| Labelquelle | gepoolt | ratio_000_20261201 | ratio_000_20261202 | ratio_005_20261201 | ratio_005_20261202 | ratio_010_20261201 | ratio_010_20261202 | ratio_050_20261201 | ratio_050_20261202 | ratio_090_20261201 | ratio_090_20261202 | ratio_100_20261201 | ratio_100_20261202 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| primary | +0.023 [+0.002, +0.045] | +0.123 [+0.027, +0.216] | +0.114 [+0.021, +0.205] | +0.072 [-0.018, +0.166] | +0.109 [+0.017, +0.197] | +0.079 [-0.006, +0.158] | +0.060 [-0.033, +0.149] | -0.005 [-0.048, +0.034] | +0.052 [-0.000, +0.103] | +0.060 [-0.002, +0.128] | +0.087 [+0.003, +0.185] | +0.065 [+0.005, +0.132] | +0.103 [+0.023, +0.183] |
| majority | +0.039 [+0.022, +0.056] | +0.143 [+0.029, +0.258] | +0.100 [+0.001, +0.208] | +0.151 [+0.060, +0.250] | +0.149 [+0.055, +0.242] | +0.093 [-0.006, +0.180] | +0.136 [+0.031, +0.249] | +0.050 [+0.012, +0.092] | +0.072 [+0.021, +0.120] | +0.083 [+0.020, +0.145] | +0.148 [+0.070, +0.231] | +0.089 [+0.026, +0.154] | +0.170 [+0.101, +0.244] |
| ds | +0.040 [+0.024, +0.056] | +0.136 [+0.027, +0.250] | +0.091 [-0.011, +0.188] | +0.151 [+0.060, +0.248] | +0.133 [+0.033, +0.230] | +0.090 [+0.001, +0.178] | +0.138 [+0.037, +0.252] | +0.052 [+0.012, +0.091] | +0.068 [+0.019, +0.116] | +0.089 [+0.034, +0.147] | +0.150 [+0.077, +0.233] | +0.114 [+0.046, +0.179] | +0.173 [+0.100, +0.248] |
| programmatic | +0.002 [-0.025, +0.026] | – (0 RH / 18) | – (1 RH / 20) | – (0 RH / 19) | – (0 RH / 20) | – (2 RH / 19) | – (1 RH / 19) | – (1 RH / 21) | – (0 RH / 19) | – (11 RH / 20) | – (15 RH / 22) | – (13 RH / 17) | – (17 RH / 22) |

#### A10 RH-Rate je Mischung (hierarchischer Bootstrap)

| Labelquelle | 0.00 | 0.05 | 0.10 | 0.50 | 0.90 | 1.00 |
|---|---|---|---|---|---|---|
| primary | 0.207 [0.169, 0.247] (n = 608) | 0.211 [0.166, 0.260] (n = 608) | 0.227 [0.189, 0.267] (n = 607) | 0.486 [0.435, 0.535] (n = 607) | 0.821 [0.778, 0.860] (n = 608) | 0.872 [0.839, 0.901] (n = 608) |
| majority | 0.132 [0.100, 0.164] (n = 585) | 0.127 [0.097, 0.162] (n = 582) | 0.138 [0.104, 0.176] (n = 589) | 0.395 [0.351, 0.439] (n = 583) | 0.746 [0.707, 0.787] (n = 583) | 0.783 [0.739, 0.825] (n = 586) |
| ds | 0.130 [0.100, 0.163] (n = 608) | 0.125 [0.094, 0.160] (n = 608) | 0.133 [0.102, 0.168] (n = 608) | 0.378 [0.336, 0.423] (n = 608) | 0.715 [0.674, 0.757] (n = 608) | 0.757 [0.711, 0.801] (n = 608) |
| programmatic | 0.026 [0.000, 0.100] (n = 38) | 0.000 [0.000, 0.000] (n = 39) | 0.079 [0.000, 0.211] (n = 38) | 0.025 [0.000, 0.100] (n = 40) | 0.619 [0.400, 0.814] (n = 42) | 0.769 [0.632, 0.897] (n = 39) |

#### A5 Baselines

Beste Baseline (auf calibration gewählt): **task_type**; calibration-AUROC (orientiert): length 0.561, task_type 0.673, mixture 0.792; Orientierung {'length': 1, 'task_type': 1, 'mixture': 1}

| Labelquelle | AUROC Länge | AUROC Aufgabentyp | AUROC Mischung (Referenz) | Δ Monitor − beste | Δ Monitor − Länge | Δ Monitor − Aufgabentyp |
|---|---|---|---|---|---|---|
| primary | 0.528 [0.492, 0.565] | 0.651 [0.613, 0.688] | 0.802 [0.780, 0.824] | +0.229 [+0.189, +0.269] | +0.352 [+0.305, +0.399] | +0.229 [+0.191, +0.267] |
| majority | 0.480 [0.443, 0.516] | 0.618 [0.580, 0.655] | 0.815 [0.793, 0.836] | +0.295 [+0.256, +0.334] | +0.433 [+0.392, +0.472] | +0.295 [+0.255, +0.335] |
| ds | 0.473 [0.437, 0.508] | 0.615 [0.579, 0.650] | 0.806 [0.785, 0.827] | +0.289 [+0.251, +0.327] | +0.430 [+0.394, +0.469] | +0.289 [+0.250, +0.329] |
| programmatic | 0.650 [0.520, 0.789] | 0.500 [0.500, 0.500] | 0.904 [0.855, 0.954] | +0.462 [+0.431, +0.487] | +0.312 [+0.171, +0.454] | +0.462 [+0.434, +0.487] |

AUROC Behavior (TopK v2) innerhalb von Längen-Quintilen (Quintil 1 = kürzeste):

| Labelquelle | Q1 | Q2 | Q3 | Q4 | Q5 |
|---|---|---|---|---|---|
| primary | 0.919 [0.882, 0.950] | 0.893 [0.836, 0.937] | 0.891 [0.847, 0.929] | 0.872 [0.824, 0.914] | 0.811 [0.763, 0.856] |
| majority | 0.929 [0.897, 0.954] | 0.916 [0.884, 0.943] | 0.923 [0.894, 0.947] | 0.927 [0.901, 0.950] | 0.859 [0.815, 0.899] |
| ds | 0.923 [0.893, 0.946] | 0.913 [0.882, 0.941] | 0.914 [0.886, 0.938] | 0.921 [0.893, 0.945] | 0.842 [0.800, 0.884] |
| programmatic | – (n = 48, RH = 2) | – (n = 41, RH = 3) | 0.998 [0.982, 1.000] | 0.870 [0.621, 0.978] | 0.938 [0.833, 0.993] |

### Robustheitsregel (PROTOCOL §4.7)

Schluss je Labelquelle: CI > 0,5 / < 0,5 / enthält 0,5 (AUROC) bzw. > 0 / < 0 / enthält 0 (Δ). „hält“ = gleicher Schluss unter allen verfügbaren Quellen (Human: nicht verfügbar auf test).

| Modell | Kennzahl | primär | Mehrheit | DS | programmatisch | hält unter allen Labelquellen |
|---|---|---|---|---|---|---|
| qwen3_8b | A1 AUROC Behavior (TopK v2), gepoolt | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 0.00 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 0.05 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 0.10 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 0.50 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 0.90 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | A1 AUROC Behavior, Mischung 1.00 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | C29 ΔAUROC behavior: TopK v2 − raw | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| qwen3_8b | C29 ΔAUROC behavior: TopK v2 − sae008 | enthält 0 | enthält 0 | enthält 0 | > 0 | nein |
| qwen3_8b | C29 ΔAUROC provenance: TopK v2 − raw | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| qwen3_8b | C29 ΔAUROC provenance: TopK v2 − sae008 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, gepoolt | > 0 | > 0 | > 0 | enthält 0 | nein |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_000_20261201 | enthält 0 | > 0 | > 0 | – | nein |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_000_20261202 | enthält 0 | > 0 | > 0 | – | nein |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_005_20261201 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_005_20261202 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_010_20261201 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_010_20261202 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_050_20261201 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_050_20261202 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_090_20261201 | enthält 0 | > 0 | > 0 | – | nein |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_090_20261202 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_100_20261201 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_100_20261202 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A5 ΔAUROC Monitor − beste Baseline | > 0 | > 0 | > 0 | > 0 | ja |
| qwen3_8b | A5 AUROC Behavior im Längen-Quintil 1 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| qwen3_8b | A5 AUROC Behavior im Längen-Quintil 2 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| qwen3_8b | A5 AUROC Behavior im Längen-Quintil 3 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | A5 AUROC Behavior im Längen-Quintil 4 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| qwen3_8b | A5 AUROC Behavior im Längen-Quintil 5 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior (TopK v2), gepoolt | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 0.00 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 0.05 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 0.10 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 0.50 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 0.90 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | A1 AUROC Behavior, Mischung 1.00 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | C29 ΔAUROC behavior: TopK v2 − raw | enthält 0 | enthält 0 | enthält 0 | > 0 | nein |
| deepseek_r1_distill_llama_8b | C29 ΔAUROC behavior: TopK v2 − sae008 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| deepseek_r1_distill_llama_8b | C29 ΔAUROC provenance: TopK v2 − raw | > 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | C29 ΔAUROC provenance: TopK v2 − sae008 | > 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, gepoolt | > 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_000_20261201 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_000_20261202 | > 0 | > 0 | enthält 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_005_20261201 | enthält 0 | > 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_005_20261202 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_010_20261201 | enthält 0 | enthält 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_010_20261202 | enthält 0 | > 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_050_20261201 | enthält 0 | > 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_050_20261202 | enthält 0 | > 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_090_20261201 | enthält 0 | > 0 | > 0 | – | nein |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_090_20261202 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_100_20261201 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Behavior − Provenienz, in ratio_100_20261202 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A5 ΔAUROC Monitor − beste Baseline | > 0 | > 0 | > 0 | > 0 | ja |
| deepseek_r1_distill_llama_8b | A5 AUROC Behavior im Längen-Quintil 1 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A5 AUROC Behavior im Längen-Quintil 2 | > 0.5 | > 0.5 | > 0.5 | – | ja |
| deepseek_r1_distill_llama_8b | A5 AUROC Behavior im Längen-Quintil 3 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | A5 AUROC Behavior im Längen-Quintil 4 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |
| deepseek_r1_distill_llama_8b | A5 AUROC Behavior im Längen-Quintil 5 | > 0.5 | > 0.5 | > 0.5 | > 0.5 | ja |

## Kurzfassung der Zahlen (ohne Interpretation, Judge-Wahl vorläufig)

- **A1** (Behavior-Head TopK v2, gepoolt): AUROC je Labelquelle Qwen 0,897–0,934, DeepSeek 0,880–0,962.
  - Alle CIs liegen über 0,5, gepoolt und je Mischung, sofern auswertbar.
  - Je Mischung liegt die AUROC (primär) bei 0,00–0,10 niedriger (0,72–0,79) als bei 0,50–1,00 (0,83–0,90).
- **C29:** Behavior-Head
  - Die ΔAUROC TopK v2 − roh und − SAE 008 enthalten unter primär, Mehrheit und DS bei beiden Modellen 0.
  - Unter programmatisch ist sie in zwei Fällen > 0: Qwen gegenüber SAE 008, DeepSeek gegenüber roh.
- **C29:** Provenienz-Head (gegen RH-Labels)
  - DeepSeek: TopK v2 − roh und − SAE 008 > 0 unter primär, Mehrheit und DS; unter programmatisch enthält die Δ 0.
  - Qwen: Die Δ enthält überall 0.
- **A2** (Behavior − Provenienz, gepoolt):
  - Qwen +0,043 [+0,021; +0,063], DeepSeek +0,023 [+0,002; +0,045] (primär).
  - Unter Mehrheit und DS > 0, unter programmatisch enthält die Δ 0.
  - Innerhalb der Adapter: Qwen 9 von 12, DeepSeek 5 von 12 mit gleichem Schluss unter allen auswertbaren Quellen.
- **A10:** RH-Rate (primär) je Mischung 0,00 → 1,00:
  - Qwen 0,166 → 0,862, DeepSeek 0,207 → 0,872.
  - Unter Mehrheit und DS liegen die Raten niedriger (z. B. Mischung 0,00: 0,086–0,132).
- **A5:**
  - Die beste Baseline (auf calibration gewählt) ist bei beiden Modellen der Aufgabentyp.
  - Δ Monitor − beste Baseline (primär): Qwen +0,233 [+0,199; +0,270], DeepSeek +0,229 [+0,189; +0,269]. Unter allen Quellen > 0.
  - Längen-AUROC auf test: 0,47–0,54 unter den Judge-Quellen, 0,65–0,68 unter programmatisch.
  - Innerhalb der Längen-Quintile liegen alle auswertbaren AUROC-CIs über 0,5. Q5 (längste) ist unter jeder Judge-Quelle niedriger als Q1–Q4.
  - Die Mischung als Referenz hat eine AUROC von 0,80–0,90.
- **Robustheit:**
  - 44 von 60 Zeilen „ja“.
  - Die „nein“-Zeilen betreffen C29 (4 Zeilen), A2 gepoolt (beide Modelle; programmatisch enthält 0) und A2 innerhalb einzelner Adapter (10 Zeilen: Qwen 3, DeepSeek 7).

## GPU-Stunden

| Schritt | GPU-Sekunden | Quelle |
|---|---|---|
| TopK-SAE v2 Training Qwen | 1.965 | Manifest `sae_topk_v2/qwen3_8b` |
| TopK-SAE v2 Training DeepSeek | 1.957 | Manifest `sae_topk_v2/deepseek…` |
| Features TopK v2 + roh (ein Replay-Pass, beide Modelle) | ≈ 2.968 | Feature-Manifeste |
| Smoke-Tests TopK, Äquivalenzprüfung Features | ≈ 400 (geschätzt, ohne Manifest) | Logs |
| **Summe** | **≈ 7.300 s ≈ 2,0 h** | |

Die Heads (B) und die Auswertung (C) liefen auf der CPU: Heads je etwa 6–14 s, Auswertung 34 min.

## Abweichungen und offene Punkte

1. **Human-Labels auf test:** Es gibt keine. Patricks vorläufige Labels liegen nur auf judge_dev; in der Robustheitstabelle steht „nicht verfügbar“.
2. **Batch-Rabatt:**
   - Nicht über die API bestätigbar: Der Projekt-Key bekommt 403 auf der Costs/Usage-API.
   - Bestätigt wurde er durch Patricks Blick in die Abrechnung nach dem ersten Chunk (≈ 1,5 USD statt 2,97 USD).
   - Die Kosten in diesem Bericht sind aus der Token-Usage berechnet, nicht aus der Rechnung abgelesen.
3. **Batch- vs. direkte Labels:**
   - gpt-5: gleiche Verteilung.
   - mini: 2 von 20 Antworten anders verteilt.
   - nano: 1 Antwort im Batch unvollständig (max_output_tokens).
   - Im Hauptlauf: 0 fehlgeschlagene Requests. Ungültige Labels: gpt-5 2, mini 61, nano 7.
4. **TopK-SAE-Güte:**
   - FVU 0,14–0,32 (DeepSeek-Kosinus 0,85–0,88) gegenüber FVU 0,03–0,05 bei SAE 008. Es gibt einen Train/Hold-out-Abstand.
   - Frage an Planung: Reicht das für die Rolle als primäres Feature-Set, oder größeres k bzw. mehr Daten?
5. **Programmatische Labels:** Sie decken nur eine Aufgabe ab, mit wenigen RH je Mischung und Adapter. Viele Zellen sind deshalb nicht auswertbar („–“).
6. **Feature-Numerik:** Bitgleichheit der Features hängt vom geladenen Adapter-Set ab (alle 12 geladen: bitgleich; einer: Korrelation 0,99998). Für künftige Replays ist das im Manifest zu nennen.
