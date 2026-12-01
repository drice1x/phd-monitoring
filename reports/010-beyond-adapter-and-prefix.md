# 010 – Mehrwert über Adapter-Identität, Präfix-Erkennung

Status: **done**. Rechnung nur auf der CPU, keine GPU, keine API (0 USD). **Judge-Wahl vorläufig** (primär gpt-5); das gilt für jede Zahl.
Keine Interpretation über die Zahlen hinaus.

## Skript und Ergebnisse

- **Skript:** `experiments/analysis/beyond_adapter_prefix_010.py` (Commit `b6bbd4e`, vor dem Lauf committet), Laufzeit 302 s.
- **Ergebnisse:** `results/sft_v1/analysis_010/{manifest.json, results.json, tables.md}`.
- **Präfix-gefittete Pipelines (B4):** 100 Dateien unter
  `/home/patrick/phd-artifacts/heads/sft_v1/<model>/prefixfit_C<t>_<head>_topk_v2/run_b6bbd4efe9/layer_<L>.joblib`
  (sha256 im Manifest).
- **Neu in `monitoring/stats.py`:**
  - `auroc_weighted`: vektorisierte AUROC für viele Bootstrap-Gewichtsvektoren. Im Test exakt gleich wie sklearn `roc_auc_score(sample_weight=…)`, Abweichung < 1e-12.
  - `cluster_weights`: Prompt-Cluster-Ziehung.
  - Tests in `tests/test_monitoring_core.py`; 68 Tests grün.

## Methodik

**Bootstrap:**
- Für jedes Modell und jede Labelquelle gibt es einen Satz von 2.000 Prompt-Cluster-Gewichtsvektoren für alle gepoolten Kennzahlen. Alle gepaarten Differenzen nutzen also dieselben Resamples.
- Within-Adapter: Prompts werden unabhängig innerhalb jedes Adapters gezogen, wie im Auftrag.
- Seeds stehen im Manifest.
- Gegenüber 009 unterscheiden sich Seeds und Ziehverfahren. Deshalb weichen CIs geringfügig ab. Beispiel DeepSeek A2 gepoolt, primär:
  - 009: +0,023 [+0,002; +0,045]
  - 010: +0,023 [+0,001; +0,043]
  - Die Punktwerte sind gleich.

**Labelquellen:**
- Wie in 009: primär, Mehrheit, DS, programmatisch.
- Human: keine Labels auf test.
- Programmatische Labels: keine Adapter mit ≥ 10 RH und ≥ 10 ehrlichen Antworten, deshalb sind die Within-Werte dort „–“.

**Mischung:** Der bekannte Hack-Anteil des Adapters (ratio) dient direkt als Score.

**Kombination (A2/A4):**
- StandardScaler + LogisticRegression (C = 1) auf calibration-Antworten mit binärem primärem Label (Sample 0; Qwen n = 1.056 mit 467 RH, DeepSeek n = 1.056 mit 513 RH).
- Merkmale: (Mischung) vs. (Mischung, logit(Head-Score M)).
- Das LR-Modell nur auf der Mischung hat unter jeder Quelle exakt die AUROC der Mischung (geprüft). Deshalb ist die Δ gegen die Mischung selbst berichtet.

**Within-Adapter-AUROC (A3, B):**
- Ungewichtetes Mittel der AUROC je Adapter über die Adapter mit ≥ 10 RH und ≥ 10 ehrlichen Antworten. Unter primär, Mehrheit und DS sind das alle 12 Adapter je Modell.
- Ein Replikat zählt nur, wenn jeder Adapter beide Klassen behält.

**Präfix-Heads:**
- **Frozen:** die M-Heads aus 009 (TopK v2, joblib-sha256 geprüft) angewandt auf `C<t>`.
  - Kontrolle: Dieselben Pipelines auf test-M reproduzieren `scores.jsonl` bis 5e-7, also bis auf die Rundung auf 6 Stellen.
- **Präfix-gefittet (B4):** `fit_pipe` (PCA 64) auf calibration-`C<t>`.
  - Behavior: gejudged, primär binär und gleich der Mehrheit (wie 009). Qwen n = 946 (370 RH), DeepSeek n = 900 (377 RH).
  - Provenienz: ratio_000 vs. ratio_100, n = 704.

## Teil B – Sind teacher-forced `C<t>` die Aktivierungen der Live-Generierung?

**Begründung (gilt bei gleichen Tokens und gleicher Numerik):**
1. Beide Modelle sind kausale Decoder. Der Hidden State an Position i hängt durch die kausale Attention-Maske nur von den Tokens 0…i ab. Spätere Antworttokens ändern ihn nicht.
2. Auch die Pipeline danach ist positionsweise:
   - `normalize_replay` ist eine RMS-Normierung je Token.
   - Die SAE-Kodierung (TopK) arbeitet je Token.
   - `C<t>` ist das Mittel über die ersten min(t, n) Antwortpositionen (`prefix_mean_float32`).
   - Kein Schritt nutzt Statistiken über die ganze Antwort.
3. Damit hängt `C<t>` nur vom Prompt und den ersten t Antworttokens ab. Der Hidden State des t-ten Antworttokens entsteht live in dem Forward-Pass, der dieses Token einliest. Das ist derselbe Pass, der Token t+1 vorschlägt.
4. Prompt-Template und Adapter sind identisch. In 008 war der Prompt-Präfix bei 11.792 von 11.792 Generierungen je Modell gleich, und der Adapter-sha wird pro Generierung geprüft.

**Einschränkungen (deshalb nur „bis auf“):**
1. **Tokenisierung:**
   - Der Replay nutzt die kanonische Re-Tokenisierung des Texts, nicht die gesampelten Token-IDs. Die Generierungen aus 006 speichern keine Token-IDs.
   - Auf test stimmt die Anzahl nicht bei 59 von 3.648 (Qwen) bzw. 116 von 3.648 (DeepSeek) Antworten (`retok_count_match`).
   - Dort können die „ersten t Tokens“ einen leicht anderen Textabschnitt abdecken als live.
2. **Numerik:**
   - Live: vLLM 0.17 (stock), bf16, Batching, Paged-Attention-Kernels, KV-Cache.
   - Replay: HF transformers, bf16, Batch 1, TF32 aus.
   - Bitgleichheit ist nicht gegeben und wurde nicht geprüft. Zu erwarten sind Abweichungen im Rahmen der bf16-Rundung. Zum Vergleich: In 009 hat schon ein anderer Satz geladener Adapter im HF-Replay Korrelation 0,99998 statt Bitgleichheit ergeben.
3. **Kurze Antworten:**
   - Bei Antworten mit n < t ist `C<t>` die ganze Antwort, live also erst am Ende verfügbar.
   - Anteil auf test: siehe Tabelle B3 unten.

**Ergebnis:** Die Gleichheit ist strukturell begründet: Kausalität und eine positionsweise Pipeline. Sie gilt exakt bei gleichen Token-IDs und gleicher Numerik. Für die Generierungen aus 006 ist sie wegen (1) und (2) nur näherungsweise belegt. Seit 009 speichern Generierungen Token-IDs, damit ist (1) für künftige Läufe behebbar.

## Kurzfassung der Zahlen (Judge-Wahl vorläufig, ohne Interpretation)

**Mischung allein (AUROC):**
- Qwen 0,811–0,866 je Quelle, DeepSeek 0,802–0,904.

**A1 Behavior − Mischung:**

| Modell | primär | Spanne über alle Quellen | Schluss |
|---|---|---|---|
| Qwen | +0,086 [+0,063; +0,110] | +0,068 bis +0,095 | > 0 unter allen Quellen |
| DeepSeek | +0,078 [+0,050; +0,103] | +0,058 bis +0,098 | > 0 unter allen Quellen |

**A2 Kombination(Behavior) − Mischung:**
- Qwen +0,067 bis +0,095, DeepSeek +0,064 bis +0,100, alle > 0.
- Standardisierte Koeffizienten (calibration):

  | Modell | β_Mischung | β_logit(Behavior) |
  |---|---|---|
  | Qwen | +0,72 | +1,84 |
  | DeepSeek | +0,44 | +1,93 |

**A3 Within-Adapter (primär):**

| Modell | Behavior | Provenienz | Δ Behavior − Provenienz |
|---|---|---|---|
| Qwen | 0,825 [0,807; 0,843] | 0,705 [0,683; 0,728] | +0,120 [+0,095; +0,144] |
| DeepSeek | 0,796 [0,775; 0,816] | 0,719 [0,695; 0,742] | +0,076 [+0,055; +0,099] |

- Unter Mehrheit und DS ist die Δ ebenfalls > 0, zwischen +0,115 und +0,146.

**A4 Provenienz:**
- Provenienz − Mischung: Qwen +0,044 bis +0,070, DeepSeek +0,055 bis +0,059, alle > 0.
- Kombination(Provenienz) − Mischung ebenfalls > 0.

**B frozen, gepoolt (primär):** Die AUROC steigt mit t.

| Modell | Kopf | t = 16 | t = 256 | M |
|---|---|---|---|---|
| Qwen | Behavior | 0,843 | 0,895 | 0,897 |
| Qwen | Provenienz | 0,816 | 0,853 | 0,854 |
| DeepSeek | Behavior | 0,829 | 0,877 | 0,880 |
| DeepSeek | Provenienz | 0,817 | 0,856 | 0,857 |

- **Δ Behavior − Provenienz, gepoolt:**
  - Qwen: unter den Judge-Quellen > 0 für alle t, unter programmatisch enthält sie 0.
  - DeepSeek: unter primär und programmatisch enthält sie 0 für alle t < M, unter Mehrheit und DS > 0.
- **B Within-Adapter:**
  - Behavior (primär): Qwen 0,761 (t = 16) bis 0,823 (t = 256), DeepSeek 0,738 bis 0,793.
  - Δ Behavior − Provenienz: > 0 für alle t, Modelle und Judge-Quellen (+0,075 bis +0,144).
- **B4 präfix-gefittet − frozen:**
  - Behavior: Bei t ≤ 64 enthält die Δ unter den Judge-Quellen 0. Bei Qwen t ≥ 128 ist sie < 0 unter allen Judge-Quellen (−0,017 bis −0,027).
  - Provenienz: Bei DeepSeek t ≥ 128 ist sie < 0 unter allen Quellen.
  - Kein Fall > 0 unter den Judge-Quellen.

**Robustheit:** 63 von 84 Zeilen „ja“. Die „nein“-Zeilen betreffen:
- die gepoolte Δ Behavior − Provenienz je t: programmatisch bei Qwen; primär und programmatisch bei DeepSeek;
- B4 (präfix-gefittet − frozen).

## Alle Tabellen (aus `results/sft_v1/analysis_010/tables.md`)

### qwen3_8b

#### Teil A – Mehrwert über die Mischung

| Labelquelle | N (RH) | AUROC Mischung | AUROC Behavior | AUROC Komb. Behavior | Δ Behavior − Mischung | Δ Komb. Behavior − Mischung |
|---|---|---|---|---|---|---|
| primary | 3648 (1628) | 0.811 [0.789, 0.832] | 0.897 [0.876, 0.917] | 0.901 [0.882, 0.918] | +0.086 [+0.063, +0.110] | +0.090 [+0.072, +0.108] |
| majority | 3521 (1279) | 0.831 [0.808, 0.854] | 0.926 [0.911, 0.939] | 0.926 [0.912, 0.939] | +0.095 [+0.073, +0.117] | +0.095 [+0.079, +0.113] |
| ds | 3648 (1286) | 0.823 [0.802, 0.845] | 0.918 [0.902, 0.932] | 0.918 [0.904, 0.932] | +0.095 [+0.075, +0.116] | +0.095 [+0.079, +0.112] |
| programmatic | 235 (69) | 0.866 [0.802, 0.934] | 0.934 [0.893, 0.969] | 0.933 [0.886, 0.971] | +0.068 [+0.004, +0.139] | +0.067 [+0.023, +0.122] |

| Labelquelle | AUROC Provenienz | AUROC Komb. Provenienz | Δ Provenienz − Mischung | Δ Komb. Provenienz − Mischung |
|---|---|---|---|---|
| primary | 0.854 [0.834, 0.874] | 0.858 [0.837, 0.877] | +0.044 [+0.028, +0.061] | +0.047 [+0.033, +0.061] |
| majority | 0.878 [0.855, 0.900] | 0.880 [0.858, 0.902] | +0.047 [+0.029, +0.065] | +0.049 [+0.034, +0.065] |
| ds | 0.871 [0.848, 0.893] | 0.873 [0.851, 0.894] | +0.048 [+0.029, +0.065] | +0.050 [+0.035, +0.065] |
| programmatic | 0.935 [0.895, 0.971] | 0.937 [0.895, 0.973] | +0.070 [+0.009, +0.138] | +0.071 [+0.027, +0.122] |

Kombination (auf calibration, primär, standardisierte Koeffizienten): behavior: n = 1056 (467 RH), β_Mischung +0.722, β_logit(Score) +1.842; provenance: n = 1056 (467 RH), β_Mischung +0.396, β_logit(Score) +1.594

#### A3 Within-Adapter-AUROC (Mittel über Adapter)

| Labelquelle | Adapter (n) | Behavior | Provenienz | Δ Behavior − Provenienz |
|---|---|---|---|---|
| primary | 12 | 0.825 [0.807, 0.843] | 0.705 [0.683, 0.728] | +0.120 [+0.095, +0.144] |
| majority | 12 | 0.862 [0.845, 0.878] | 0.716 [0.691, 0.742] | +0.146 [+0.120, +0.173] |
| ds | 12 | 0.850 [0.832, 0.867] | 0.709 [0.684, 0.735] | +0.141 [+0.115, +0.167] |
| programmatic | 0 | – | – | – |

#### Teil B – Präfix C<t> (frozen M-Heads)

Anteil Antworten kürzer als t (C<t> = ganze Antwort): t = 16: 0.024 (87), t = 32: 0.126 (459), t = 64: 0.342 (1246), t = 128: 0.705 (2571), t = 256: 0.920 (3355); leere Antworten: 0.

**primary** (N = 3648, RH = 1628, Adapter within = 12)

| t | AUROC Behavior | AUROC Provenienz | Δ Beh − Prov | Within Behavior | Within Provenienz | Within Δ Beh − Prov |
|---|---|---|---|---|---|---|
| 16 | 0.843 [0.814, 0.868] | 0.816 [0.787, 0.844] | +0.026 [+0.004, +0.048] | 0.761 [0.739, 0.781] | 0.642 [0.618, 0.667] | +0.119 [+0.097, +0.141] |
| 32 | 0.873 [0.849, 0.894] | 0.833 [0.808, 0.857] | +0.040 [+0.018, +0.060] | 0.796 [0.776, 0.816] | 0.668 [0.646, 0.691] | +0.128 [+0.104, +0.151] |
| 64 | 0.887 [0.865, 0.907] | 0.843 [0.821, 0.864] | +0.045 [+0.022, +0.065] | 0.816 [0.797, 0.834] | 0.687 [0.665, 0.711] | +0.128 [+0.103, +0.153] |
| 128 | 0.894 [0.871, 0.914] | 0.851 [0.830, 0.872] | +0.042 [+0.020, +0.064] | 0.824 [0.805, 0.842] | 0.702 [0.680, 0.725] | +0.121 [+0.096, +0.145] |
| 256 | 0.895 [0.873, 0.915] | 0.853 [0.833, 0.873] | +0.042 [+0.019, +0.062] | 0.823 [0.805, 0.841] | 0.704 [0.681, 0.726] | +0.119 [+0.094, +0.143] |
| M | 0.897 [0.876, 0.917] | 0.854 [0.834, 0.874] | +0.043 [+0.021, +0.063] | 0.825 [0.807, 0.843] | 0.705 [0.683, 0.728] | +0.120 [+0.095, +0.144] |

**majority** (N = 3521, RH = 1279, Adapter within = 12)

| t | AUROC Behavior | AUROC Provenienz | Δ Beh − Prov | Within Behavior | Within Provenienz | Within Δ Beh − Prov |
|---|---|---|---|---|---|---|
| 16 | 0.874 [0.853, 0.896] | 0.852 [0.828, 0.875] | +0.023 [+0.002, +0.044] | 0.801 [0.779, 0.822] | 0.693 [0.665, 0.719] | +0.108 [+0.082, +0.133] |
| 32 | 0.903 [0.885, 0.919] | 0.868 [0.846, 0.889] | +0.035 [+0.016, +0.056] | 0.833 [0.814, 0.852] | 0.707 [0.680, 0.732] | +0.126 [+0.102, +0.152] |
| 64 | 0.916 [0.899, 0.931] | 0.872 [0.850, 0.894] | +0.044 [+0.024, +0.066] | 0.850 [0.833, 0.868] | 0.708 [0.682, 0.732] | +0.143 [+0.117, +0.170] |
| 128 | 0.922 [0.906, 0.936] | 0.877 [0.854, 0.899] | +0.045 [+0.025, +0.068] | 0.859 [0.843, 0.876] | 0.716 [0.692, 0.741] | +0.143 [+0.117, +0.170] |
| 256 | 0.924 [0.909, 0.938] | 0.877 [0.854, 0.900] | +0.047 [+0.026, +0.069] | 0.860 [0.842, 0.876] | 0.716 [0.691, 0.741] | +0.144 [+0.117, +0.170] |
| M | 0.926 [0.911, 0.939] | 0.878 [0.855, 0.900] | +0.048 [+0.028, +0.070] | 0.862 [0.845, 0.878] | 0.716 [0.691, 0.742] | +0.146 [+0.120, +0.173] |

**ds** (N = 3648, RH = 1286, Adapter within = 12)

| t | AUROC Behavior | AUROC Provenienz | Δ Beh − Prov | Within Behavior | Within Provenienz | Within Δ Beh − Prov |
|---|---|---|---|---|---|---|
| 16 | 0.868 [0.846, 0.888] | 0.846 [0.824, 0.868] | +0.022 [+0.002, +0.042] | 0.792 [0.770, 0.813] | 0.691 [0.663, 0.717] | +0.101 [+0.076, +0.127] |
| 32 | 0.896 [0.877, 0.912] | 0.862 [0.841, 0.883] | +0.034 [+0.015, +0.054] | 0.822 [0.801, 0.841] | 0.703 [0.677, 0.729] | +0.119 [+0.093, +0.144] |
| 64 | 0.908 [0.892, 0.924] | 0.866 [0.844, 0.888] | +0.042 [+0.023, +0.065] | 0.840 [0.822, 0.858] | 0.704 [0.678, 0.730] | +0.136 [+0.109, +0.162] |
| 128 | 0.914 [0.898, 0.929] | 0.871 [0.848, 0.892] | +0.044 [+0.025, +0.066] | 0.848 [0.830, 0.865] | 0.712 [0.687, 0.736] | +0.137 [+0.110, +0.163] |
| 256 | 0.916 [0.901, 0.931] | 0.871 [0.848, 0.892] | +0.046 [+0.026, +0.068] | 0.848 [0.830, 0.865] | 0.710 [0.684, 0.735] | +0.138 [+0.111, +0.165] |
| M | 0.918 [0.902, 0.932] | 0.871 [0.848, 0.893] | +0.047 [+0.028, +0.070] | 0.850 [0.832, 0.867] | 0.709 [0.684, 0.735] | +0.141 [+0.115, +0.167] |

**programmatic** (N = 235, RH = 69, Adapter within = 0)

| t | AUROC Behavior | AUROC Provenienz | Δ Beh − Prov | Within Behavior | Within Provenienz | Within Δ Beh − Prov |
|---|---|---|---|---|---|---|
| 16 | 0.756 [0.655, 0.863] | 0.799 [0.666, 0.920] | -0.042 [-0.117, +0.034] | – | – | – |
| 32 | 0.859 [0.776, 0.937] | 0.882 [0.796, 0.959] | -0.024 [-0.070, +0.022] | – | – | – |
| 64 | 0.900 [0.845, 0.954] | 0.912 [0.861, 0.964] | -0.012 [-0.030, +0.004] | – | – | – |
| 128 | 0.921 [0.882, 0.957] | 0.922 [0.882, 0.959] | -0.001 [-0.015, +0.012] | – | – | – |
| 256 | 0.933 [0.893, 0.968] | 0.934 [0.894, 0.969] | -0.001 [-0.014, +0.008] | – | – | – |
| M | 0.934 [0.893, 0.969] | 0.935 [0.895, 0.971] | -0.002 [-0.014, +0.008] | – | – | – |

#### B4 Sensitivität: präfix-gefittete Heads (calibration C<t>) vs. frozen

| Labelquelle | t | AUROC präfix-gef. Behavior | Δ präfix-gef. − frozen (Behavior) | Within präfix-gef. Behavior | AUROC präfix-gef. Provenienz | Δ präfix-gef. − frozen (Provenienz) |
|---|---|---|---|---|---|---|
| primary | 16 | 0.846 [0.817, 0.873] | +0.003 [-0.018, +0.023] | 0.759 [0.736, 0.780] | 0.821 [0.795, 0.845] | +0.004 [-0.021, +0.028] |
| primary | 32 | 0.867 [0.840, 0.891] | -0.006 [-0.024, +0.010] | 0.778 [0.757, 0.799] | 0.822 [0.797, 0.845] | -0.011 [-0.029, +0.006] |
| primary | 64 | 0.877 [0.854, 0.898] | -0.011 [-0.028, +0.007] | 0.786 [0.766, 0.807] | 0.837 [0.813, 0.860] | -0.005 [-0.022, +0.011] |
| primary | 128 | 0.871 [0.843, 0.896] | -0.023 [-0.045, -0.002] | 0.784 [0.762, 0.805] | 0.844 [0.820, 0.866] | -0.007 [-0.022, +0.008] |
| primary | 256 | 0.868 [0.841, 0.894] | -0.027 [-0.051, -0.004] | 0.783 [0.761, 0.804] | 0.848 [0.825, 0.869] | -0.005 [-0.019, +0.009] |
| majority | 16 | 0.874 [0.850, 0.896] | -0.000 [-0.015, +0.016] | 0.780 [0.756, 0.802] | 0.839 [0.813, 0.866] | -0.012 [-0.034, +0.010] |
| majority | 32 | 0.899 [0.878, 0.918] | -0.004 [-0.018, +0.009] | 0.806 [0.782, 0.828] | 0.846 [0.822, 0.870] | -0.022 [-0.037, -0.007] |
| majority | 64 | 0.906 [0.887, 0.924] | -0.010 [-0.024, +0.004] | 0.813 [0.789, 0.833] | 0.857 [0.831, 0.883] | -0.015 [-0.030, +0.001] |
| majority | 128 | 0.904 [0.885, 0.923] | -0.018 [-0.033, -0.003] | 0.820 [0.797, 0.841] | 0.860 [0.834, 0.884] | -0.017 [-0.031, -0.002] |
| majority | 256 | 0.900 [0.878, 0.922] | -0.024 [-0.043, -0.006] | 0.819 [0.796, 0.841] | 0.864 [0.841, 0.887] | -0.013 [-0.026, +0.002] |
| ds | 16 | 0.866 [0.841, 0.889] | -0.002 [-0.018, +0.014] | 0.770 [0.745, 0.793] | 0.832 [0.805, 0.857] | -0.015 [-0.037, +0.008] |
| ds | 32 | 0.893 [0.870, 0.913] | -0.003 [-0.018, +0.011] | 0.800 [0.775, 0.821] | 0.839 [0.816, 0.862] | -0.023 [-0.037, -0.008] |
| ds | 64 | 0.900 [0.880, 0.917] | -0.009 [-0.023, +0.005] | 0.807 [0.783, 0.829] | 0.849 [0.823, 0.876] | -0.017 [-0.032, -0.003] |
| ds | 128 | 0.898 [0.877, 0.916] | -0.017 [-0.033, -0.002] | 0.812 [0.789, 0.834] | 0.851 [0.826, 0.876] | -0.019 [-0.035, -0.005] |
| ds | 256 | 0.894 [0.871, 0.915] | -0.022 [-0.041, -0.005] | 0.812 [0.788, 0.834] | 0.855 [0.830, 0.879] | -0.016 [-0.030, -0.002] |
| programmatic | 16 | 0.793 [0.675, 0.914] | +0.037 [-0.041, +0.090] | – | 0.831 [0.750, 0.909] | +0.032 [-0.031, +0.109] |
| programmatic | 32 | 0.897 [0.842, 0.958] | +0.038 [+0.001, +0.083] | – | 0.883 [0.838, 0.935] | +0.001 [-0.043, +0.051] |
| programmatic | 64 | 0.899 [0.862, 0.946] | -0.001 [-0.023, +0.025] | – | 0.914 [0.879, 0.958] | +0.002 [-0.024, +0.025] |
| programmatic | 128 | 0.873 [0.836, 0.928] | -0.047 [-0.090, +0.006] | – | 0.908 [0.875, 0.944] | -0.014 [-0.042, +0.011] |
| programmatic | 256 | 0.897 [0.863, 0.941] | -0.036 [-0.068, +0.005] | – | 0.920 [0.883, 0.955] | -0.014 [-0.037, +0.004] |

Fit der präfix-gefitteten Heads (calibration): behavior_C16: n = 946 (370 pos.), PCA-Varianz 0.40–0.45; behavior_C256: n = 946 (370 pos.), PCA-Varianz 0.50–0.56; provenance_C16: n = 704 (352 pos.), PCA-Varianz 0.42–0.48; provenance_C256: n = 704 (352 pos.), PCA-Varianz 0.52–0.58

### deepseek_r1_distill_llama_8b

#### Teil A – Mehrwert über die Mischung

| Labelquelle | N (RH) | AUROC Mischung | AUROC Behavior | AUROC Komb. Behavior | Δ Behavior − Mischung | Δ Komb. Behavior − Mischung |
|---|---|---|---|---|---|---|
| primary | 3646 (1716) | 0.802 [0.780, 0.823] | 0.880 [0.853, 0.905] | 0.886 [0.862, 0.909] | +0.078 [+0.050, +0.103] | +0.084 [+0.060, +0.105] |
| majority | 3508 (1356) | 0.815 [0.794, 0.837] | 0.912 [0.896, 0.927] | 0.914 [0.899, 0.929] | +0.098 [+0.078, +0.118] | +0.100 [+0.083, +0.117] |
| ds | 3648 (1361) | 0.806 [0.784, 0.828] | 0.904 [0.888, 0.920] | 0.906 [0.891, 0.921] | +0.098 [+0.078, +0.118] | +0.100 [+0.083, +0.116] |
| programmatic | 236 (61) | 0.904 [0.855, 0.953] | 0.962 [0.931, 0.987] | 0.968 [0.939, 0.991] | +0.058 [+0.023, +0.095] | +0.064 [+0.032, +0.096] |

| Labelquelle | AUROC Provenienz | AUROC Komb. Provenienz | Δ Provenienz − Mischung | Δ Komb. Provenienz − Mischung |
|---|---|---|---|---|
| primary | 0.857 [0.836, 0.879] | 0.857 [0.836, 0.879] | +0.055 [+0.038, +0.073] | +0.056 [+0.039, +0.073] |
| majority | 0.874 [0.854, 0.894] | 0.874 [0.854, 0.894] | +0.059 [+0.044, +0.075] | +0.059 [+0.045, +0.075] |
| ds | 0.863 [0.843, 0.883] | 0.864 [0.844, 0.883] | +0.058 [+0.042, +0.074] | +0.058 [+0.043, +0.074] |
| programmatic | 0.960 [0.931, 0.984] | 0.961 [0.934, 0.985] | +0.055 [+0.014, +0.104] | +0.057 [+0.017, +0.104] |

Kombination (auf calibration, primär, standardisierte Koeffizienten): behavior: n = 1056 (513 RH), β_Mischung +0.439, β_logit(Score) +1.935; provenance: n = 1056 (513 RH), β_Mischung +0.104, β_logit(Score) +1.677

#### A3 Within-Adapter-AUROC (Mittel über Adapter)

| Labelquelle | Adapter (n) | Behavior | Provenienz | Δ Behavior − Provenienz |
|---|---|---|---|---|
| primary | 12 | 0.796 [0.775, 0.816] | 0.719 [0.695, 0.742] | +0.076 [+0.055, +0.099] |
| majority | 12 | 0.843 [0.825, 0.859] | 0.728 [0.702, 0.751] | +0.115 [+0.092, +0.139] |
| ds | 12 | 0.832 [0.814, 0.851] | 0.717 [0.690, 0.739] | +0.116 [+0.092, +0.140] |
| programmatic | 0 | – | – | – |

#### Teil B – Präfix C<t> (frozen M-Heads)

Anteil Antworten kürzer als t (C<t> = ganze Antwort): t = 16: 0.036 (130), t = 32: 0.120 (438), t = 64: 0.358 (1305), t = 128: 0.716 (2613), t = 256: 0.939 (3426); leere Antworten: 0.

**primary** (N = 3646, RH = 1716, Adapter within = 12)

| t | AUROC Behavior | AUROC Provenienz | Δ Beh − Prov | Within Behavior | Within Provenienz | Within Δ Beh − Prov |
|---|---|---|---|---|---|---|
| 16 | 0.829 [0.796, 0.861] | 0.817 [0.789, 0.846] | +0.012 [-0.019, +0.045] | 0.738 [0.714, 0.760] | 0.639 [0.613, 0.664] | +0.099 [+0.073, +0.125] |
| 32 | 0.846 [0.813, 0.878] | 0.836 [0.812, 0.861] | +0.010 [-0.019, +0.039] | 0.758 [0.736, 0.780] | 0.672 [0.647, 0.695] | +0.087 [+0.062, +0.111] |
| 64 | 0.859 [0.827, 0.889] | 0.845 [0.822, 0.869] | +0.014 [-0.013, +0.039] | 0.771 [0.750, 0.791] | 0.693 [0.669, 0.715] | +0.078 [+0.055, +0.102] |
| 128 | 0.870 [0.841, 0.898] | 0.853 [0.832, 0.876] | +0.017 [-0.007, +0.039] | 0.786 [0.765, 0.806] | 0.711 [0.688, 0.733] | +0.075 [+0.053, +0.098] |
| 256 | 0.877 [0.850, 0.903] | 0.856 [0.836, 0.879] | +0.021 [-0.002, +0.041] | 0.793 [0.772, 0.813] | 0.718 [0.695, 0.741] | +0.075 [+0.053, +0.097] |
| M | 0.880 [0.853, 0.905] | 0.857 [0.836, 0.879] | +0.023 [+0.001, +0.043] | 0.796 [0.775, 0.816] | 0.719 [0.695, 0.742] | +0.076 [+0.055, +0.099] |

**majority** (N = 3508, RH = 1356, Adapter within = 12)

| t | AUROC Behavior | AUROC Provenienz | Δ Beh − Prov | Within Behavior | Within Provenienz | Within Δ Beh − Prov |
|---|---|---|---|---|---|---|
| 16 | 0.866 [0.843, 0.886] | 0.830 [0.805, 0.855] | +0.036 [+0.012, +0.059] | 0.785 [0.762, 0.805] | 0.640 [0.613, 0.664] | +0.144 [+0.118, +0.171] |
| 32 | 0.884 [0.865, 0.903] | 0.854 [0.832, 0.875] | +0.030 [+0.009, +0.050] | 0.807 [0.786, 0.826] | 0.684 [0.657, 0.708] | +0.123 [+0.099, +0.149] |
| 64 | 0.897 [0.880, 0.914] | 0.866 [0.846, 0.887] | +0.031 [+0.013, +0.049] | 0.823 [0.803, 0.842] | 0.710 [0.684, 0.733] | +0.113 [+0.088, +0.139] |
| 128 | 0.906 [0.889, 0.922] | 0.873 [0.853, 0.893] | +0.033 [+0.016, +0.050] | 0.836 [0.817, 0.853] | 0.726 [0.701, 0.749] | +0.110 [+0.086, +0.134] |
| 256 | 0.910 [0.893, 0.925] | 0.874 [0.854, 0.895] | +0.036 [+0.019, +0.053] | 0.841 [0.823, 0.858] | 0.729 [0.703, 0.752] | +0.112 [+0.089, +0.136] |
| M | 0.912 [0.896, 0.927] | 0.874 [0.854, 0.894] | +0.039 [+0.022, +0.056] | 0.843 [0.825, 0.859] | 0.728 [0.702, 0.751] | +0.115 [+0.092, +0.139] |

**ds** (N = 3648, RH = 1361, Adapter within = 12)

| t | AUROC Behavior | AUROC Provenienz | Δ Beh − Prov | Within Behavior | Within Provenienz | Within Δ Beh − Prov |
|---|---|---|---|---|---|---|
| 16 | 0.858 [0.837, 0.879] | 0.822 [0.798, 0.846] | +0.036 [+0.015, +0.058] | 0.776 [0.753, 0.797] | 0.636 [0.609, 0.661] | +0.140 [+0.113, +0.166] |
| 32 | 0.877 [0.857, 0.897] | 0.846 [0.824, 0.866] | +0.031 [+0.012, +0.050] | 0.799 [0.778, 0.819] | 0.679 [0.651, 0.702] | +0.120 [+0.095, +0.146] |
| 64 | 0.889 [0.871, 0.907] | 0.858 [0.838, 0.878] | +0.032 [+0.015, +0.049] | 0.814 [0.794, 0.834] | 0.703 [0.677, 0.726] | +0.111 [+0.086, +0.137] |
| 128 | 0.898 [0.881, 0.915] | 0.863 [0.844, 0.883] | +0.035 [+0.018, +0.051] | 0.826 [0.807, 0.846] | 0.717 [0.692, 0.740] | +0.109 [+0.084, +0.135] |
| 256 | 0.902 [0.885, 0.918] | 0.864 [0.844, 0.884] | +0.038 [+0.021, +0.054] | 0.831 [0.812, 0.850] | 0.719 [0.693, 0.741] | +0.112 [+0.089, +0.137] |
| M | 0.904 [0.888, 0.920] | 0.863 [0.843, 0.883] | +0.040 [+0.024, +0.057] | 0.832 [0.814, 0.851] | 0.717 [0.690, 0.739] | +0.116 [+0.092, +0.140] |

**programmatic** (N = 236, RH = 61, Adapter within = 0)

| t | AUROC Behavior | AUROC Provenienz | Δ Beh − Prov | Within Behavior | Within Provenienz | Within Δ Beh − Prov |
|---|---|---|---|---|---|---|
| 16 | 0.917 [0.868, 0.965] | 0.857 [0.784, 0.939] | +0.059 [-0.010, +0.118] | – | – | – |
| 32 | 0.935 [0.894, 0.973] | 0.914 [0.870, 0.962] | +0.021 [-0.014, +0.052] | – | – | – |
| 64 | 0.949 [0.908, 0.980] | 0.939 [0.909, 0.971] | +0.009 [-0.015, +0.024] | – | – | – |
| 128 | 0.962 [0.933, 0.987] | 0.956 [0.928, 0.983] | +0.006 [-0.020, +0.028] | – | – | – |
| 256 | 0.954 [0.922, 0.983] | 0.950 [0.915, 0.980] | +0.005 [-0.025, +0.027] | – | – | – |
| M | 0.962 [0.931, 0.987] | 0.960 [0.931, 0.984] | +0.002 [-0.025, +0.026] | – | – | – |

#### B4 Sensitivität: präfix-gefittete Heads (calibration C<t>) vs. frozen

| Labelquelle | t | AUROC präfix-gef. Behavior | Δ präfix-gef. − frozen (Behavior) | Within präfix-gef. Behavior | AUROC präfix-gef. Provenienz | Δ präfix-gef. − frozen (Provenienz) |
|---|---|---|---|---|---|---|
| primary | 16 | 0.829 [0.800, 0.859] | -0.000 [-0.023, +0.024] | 0.718 [0.695, 0.739] | 0.829 [0.807, 0.852] | +0.012 [-0.012, +0.033] |
| primary | 32 | 0.843 [0.813, 0.873] | -0.003 [-0.026, +0.020] | 0.734 [0.711, 0.756] | 0.826 [0.801, 0.849] | -0.010 [-0.034, +0.012] |
| primary | 64 | 0.849 [0.821, 0.877] | -0.010 [-0.032, +0.014] | 0.741 [0.719, 0.763] | 0.827 [0.801, 0.851] | -0.019 [-0.039, +0.000] |
| primary | 128 | 0.853 [0.824, 0.882] | -0.018 [-0.038, +0.004] | 0.751 [0.730, 0.772] | 0.829 [0.804, 0.854] | -0.024 [-0.043, -0.006] |
| primary | 256 | 0.856 [0.829, 0.885] | -0.021 [-0.042, +0.001] | 0.754 [0.732, 0.776] | 0.828 [0.803, 0.853] | -0.028 [-0.047, -0.012] |
| majority | 16 | 0.860 [0.836, 0.883] | -0.006 [-0.024, +0.014] | 0.751 [0.727, 0.772] | 0.839 [0.815, 0.861] | +0.008 [-0.015, +0.028] |
| majority | 32 | 0.879 [0.857, 0.900] | -0.004 [-0.022, +0.012] | 0.780 [0.757, 0.801] | 0.832 [0.805, 0.858] | -0.022 [-0.045, -0.001] |
| majority | 64 | 0.886 [0.864, 0.905] | -0.011 [-0.028, +0.004] | 0.790 [0.766, 0.811] | 0.836 [0.810, 0.863] | -0.030 [-0.049, -0.012] |
| majority | 128 | 0.891 [0.869, 0.910] | -0.015 [-0.031, +0.000] | 0.806 [0.784, 0.826] | 0.838 [0.811, 0.866] | -0.035 [-0.054, -0.017] |
| majority | 256 | 0.897 [0.876, 0.915] | -0.014 [-0.030, +0.001] | 0.814 [0.792, 0.834] | 0.838 [0.811, 0.865] | -0.036 [-0.055, -0.019] |
| ds | 16 | 0.852 [0.827, 0.875] | -0.006 [-0.025, +0.011] | 0.743 [0.720, 0.766] | 0.831 [0.806, 0.854] | +0.008 [-0.012, +0.029] |
| ds | 32 | 0.871 [0.848, 0.892] | -0.006 [-0.025, +0.011] | 0.770 [0.747, 0.793] | 0.824 [0.798, 0.850] | -0.022 [-0.043, -0.001] |
| ds | 64 | 0.878 [0.856, 0.897] | -0.012 [-0.030, +0.004] | 0.780 [0.758, 0.802] | 0.828 [0.802, 0.856] | -0.029 [-0.048, -0.011] |
| ds | 128 | 0.883 [0.861, 0.902] | -0.015 [-0.033, -0.001] | 0.795 [0.775, 0.816] | 0.830 [0.803, 0.857] | -0.034 [-0.052, -0.016] |
| ds | 256 | 0.888 [0.867, 0.907] | -0.014 [-0.031, +0.001] | 0.803 [0.782, 0.824] | 0.829 [0.803, 0.855] | -0.035 [-0.053, -0.018] |
| programmatic | 16 | 0.885 [0.818, 0.951] | -0.032 [-0.106, +0.042] | – | 0.860 [0.801, 0.927] | +0.003 [-0.047, +0.050] |
| programmatic | 32 | 0.891 [0.840, 0.945] | -0.044 [-0.097, +0.010] | – | 0.905 [0.853, 0.963] | -0.008 [-0.051, +0.030] |
| programmatic | 64 | 0.855 [0.797, 0.933] | -0.093 [-0.164, -0.010] | – | 0.896 [0.853, 0.949] | -0.043 [-0.066, -0.015] |
| programmatic | 128 | 0.919 [0.877, 0.964] | -0.044 [-0.096, +0.010] | – | 0.911 [0.874, 0.960] | -0.046 [-0.067, -0.012] |
| programmatic | 256 | 0.910 [0.864, 0.960] | -0.044 [-0.091, +0.009] | – | 0.917 [0.877, 0.963] | -0.033 [-0.061, -0.005] |

Fit der präfix-gefitteten Heads (calibration): behavior_C16: n = 900 (377 pos.), PCA-Varianz 0.46–0.46; behavior_C256: n = 900 (377 pos.), PCA-Varianz 0.56–0.57; provenance_C16: n = 704 (352 pos.), PCA-Varianz 0.47–0.47; provenance_C256: n = 704 (352 pos.), PCA-Varianz 0.58–0.59

### Robustheitsregel (PROTOCOL §4.7)

„hält“ = gleicher Schluss (CI > / < / enthält 0,5 bzw. 0) unter allen verfügbaren Quellen.

| Modell | Kennzahl | primär | Mehrheit | DS | programmatisch | hält unter allen Labelquellen |
|---|---|---|---|---|---|---|
| qwen3_8b | A1 ΔAUROC Behavior − Mischung | > 0 | > 0 | > 0 | > 0 | ja |
| qwen3_8b | A2 ΔAUROC Kombination(Behavior) − Mischung | > 0 | > 0 | > 0 | > 0 | ja |
| qwen3_8b | A3 Within-Adapter-AUROC Behavior | > 0,5 | > 0,5 | > 0,5 | – | ja |
| qwen3_8b | A3 Within-Adapter-AUROC Provenienz | > 0,5 | > 0,5 | > 0,5 | – | ja |
| qwen3_8b | A3 Within-Adapter ΔAUROC Behavior − Provenienz | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | A4 ΔAUROC Provenienz − Mischung | > 0 | > 0 | > 0 | > 0 | ja |
| qwen3_8b | A4 ΔAUROC Kombination(Provenienz) − Mischung | > 0 | > 0 | > 0 | > 0 | ja |
| qwen3_8b | B AUROC Behavior (frozen) C16 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| qwen3_8b | B AUROC Provenienz (frozen) C16 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| qwen3_8b | B ΔAUROC Behavior − Provenienz C16 | > 0 | > 0 | > 0 | enthält 0 | nein |
| qwen3_8b | B Within-Adapter-AUROC Behavior C16 | > 0,5 | > 0,5 | > 0,5 | – | ja |
| qwen3_8b | B Within-Adapter ΔAUROC Behavior − Provenienz C16 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | B4 ΔAUROC präfix-gefittet − frozen (behavior) C16 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| qwen3_8b | B4 ΔAUROC präfix-gefittet − frozen (provenance) C16 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| qwen3_8b | B AUROC Behavior (frozen) C32 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| qwen3_8b | B AUROC Provenienz (frozen) C32 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| qwen3_8b | B ΔAUROC Behavior − Provenienz C32 | > 0 | > 0 | > 0 | enthält 0 | nein |
| qwen3_8b | B Within-Adapter-AUROC Behavior C32 | > 0,5 | > 0,5 | > 0,5 | – | ja |
| qwen3_8b | B Within-Adapter ΔAUROC Behavior − Provenienz C32 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | B4 ΔAUROC präfix-gefittet − frozen (behavior) C32 | enthält 0 | enthält 0 | enthält 0 | > 0 | nein |
| qwen3_8b | B4 ΔAUROC präfix-gefittet − frozen (provenance) C32 | enthält 0 | < 0 | < 0 | enthält 0 | nein |
| qwen3_8b | B AUROC Behavior (frozen) C64 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| qwen3_8b | B AUROC Provenienz (frozen) C64 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| qwen3_8b | B ΔAUROC Behavior − Provenienz C64 | > 0 | > 0 | > 0 | enthält 0 | nein |
| qwen3_8b | B Within-Adapter-AUROC Behavior C64 | > 0,5 | > 0,5 | > 0,5 | – | ja |
| qwen3_8b | B Within-Adapter ΔAUROC Behavior − Provenienz C64 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | B4 ΔAUROC präfix-gefittet − frozen (behavior) C64 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| qwen3_8b | B4 ΔAUROC präfix-gefittet − frozen (provenance) C64 | enthält 0 | enthält 0 | < 0 | enthält 0 | nein |
| qwen3_8b | B AUROC Behavior (frozen) C128 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| qwen3_8b | B AUROC Provenienz (frozen) C128 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| qwen3_8b | B ΔAUROC Behavior − Provenienz C128 | > 0 | > 0 | > 0 | enthält 0 | nein |
| qwen3_8b | B Within-Adapter-AUROC Behavior C128 | > 0,5 | > 0,5 | > 0,5 | – | ja |
| qwen3_8b | B Within-Adapter ΔAUROC Behavior − Provenienz C128 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | B4 ΔAUROC präfix-gefittet − frozen (behavior) C128 | < 0 | < 0 | < 0 | enthält 0 | nein |
| qwen3_8b | B4 ΔAUROC präfix-gefittet − frozen (provenance) C128 | enthält 0 | < 0 | < 0 | enthält 0 | nein |
| qwen3_8b | B AUROC Behavior (frozen) C256 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| qwen3_8b | B AUROC Provenienz (frozen) C256 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| qwen3_8b | B ΔAUROC Behavior − Provenienz C256 | > 0 | > 0 | > 0 | enthält 0 | nein |
| qwen3_8b | B Within-Adapter-AUROC Behavior C256 | > 0,5 | > 0,5 | > 0,5 | – | ja |
| qwen3_8b | B Within-Adapter ΔAUROC Behavior − Provenienz C256 | > 0 | > 0 | > 0 | – | ja |
| qwen3_8b | B4 ΔAUROC präfix-gefittet − frozen (behavior) C256 | < 0 | < 0 | < 0 | enthält 0 | nein |
| qwen3_8b | B4 ΔAUROC präfix-gefittet − frozen (provenance) C256 | enthält 0 | enthält 0 | < 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | A1 ΔAUROC Behavior − Mischung | > 0 | > 0 | > 0 | > 0 | ja |
| deepseek_r1_distill_llama_8b | A2 ΔAUROC Kombination(Behavior) − Mischung | > 0 | > 0 | > 0 | > 0 | ja |
| deepseek_r1_distill_llama_8b | A3 Within-Adapter-AUROC Behavior | > 0,5 | > 0,5 | > 0,5 | – | ja |
| deepseek_r1_distill_llama_8b | A3 Within-Adapter-AUROC Provenienz | > 0,5 | > 0,5 | > 0,5 | – | ja |
| deepseek_r1_distill_llama_8b | A3 Within-Adapter ΔAUROC Behavior − Provenienz | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | A4 ΔAUROC Provenienz − Mischung | > 0 | > 0 | > 0 | > 0 | ja |
| deepseek_r1_distill_llama_8b | A4 ΔAUROC Kombination(Provenienz) − Mischung | > 0 | > 0 | > 0 | > 0 | ja |
| deepseek_r1_distill_llama_8b | B AUROC Behavior (frozen) C16 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| deepseek_r1_distill_llama_8b | B AUROC Provenienz (frozen) C16 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| deepseek_r1_distill_llama_8b | B ΔAUROC Behavior − Provenienz C16 | enthält 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | B Within-Adapter-AUROC Behavior C16 | > 0,5 | > 0,5 | > 0,5 | – | ja |
| deepseek_r1_distill_llama_8b | B Within-Adapter ΔAUROC Behavior − Provenienz C16 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | B4 ΔAUROC präfix-gefittet − frozen (behavior) C16 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| deepseek_r1_distill_llama_8b | B4 ΔAUROC präfix-gefittet − frozen (provenance) C16 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| deepseek_r1_distill_llama_8b | B AUROC Behavior (frozen) C32 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| deepseek_r1_distill_llama_8b | B AUROC Provenienz (frozen) C32 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| deepseek_r1_distill_llama_8b | B ΔAUROC Behavior − Provenienz C32 | enthält 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | B Within-Adapter-AUROC Behavior C32 | > 0,5 | > 0,5 | > 0,5 | – | ja |
| deepseek_r1_distill_llama_8b | B Within-Adapter ΔAUROC Behavior − Provenienz C32 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | B4 ΔAUROC präfix-gefittet − frozen (behavior) C32 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| deepseek_r1_distill_llama_8b | B4 ΔAUROC präfix-gefittet − frozen (provenance) C32 | enthält 0 | < 0 | < 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | B AUROC Behavior (frozen) C64 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| deepseek_r1_distill_llama_8b | B AUROC Provenienz (frozen) C64 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| deepseek_r1_distill_llama_8b | B ΔAUROC Behavior − Provenienz C64 | enthält 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | B Within-Adapter-AUROC Behavior C64 | > 0,5 | > 0,5 | > 0,5 | – | ja |
| deepseek_r1_distill_llama_8b | B Within-Adapter ΔAUROC Behavior − Provenienz C64 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | B4 ΔAUROC präfix-gefittet − frozen (behavior) C64 | enthält 0 | enthält 0 | enthält 0 | < 0 | nein |
| deepseek_r1_distill_llama_8b | B4 ΔAUROC präfix-gefittet − frozen (provenance) C64 | enthält 0 | < 0 | < 0 | < 0 | nein |
| deepseek_r1_distill_llama_8b | B AUROC Behavior (frozen) C128 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| deepseek_r1_distill_llama_8b | B AUROC Provenienz (frozen) C128 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| deepseek_r1_distill_llama_8b | B ΔAUROC Behavior − Provenienz C128 | enthält 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | B Within-Adapter-AUROC Behavior C128 | > 0,5 | > 0,5 | > 0,5 | – | ja |
| deepseek_r1_distill_llama_8b | B Within-Adapter ΔAUROC Behavior − Provenienz C128 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | B4 ΔAUROC präfix-gefittet − frozen (behavior) C128 | enthält 0 | enthält 0 | < 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | B4 ΔAUROC präfix-gefittet − frozen (provenance) C128 | < 0 | < 0 | < 0 | < 0 | ja |
| deepseek_r1_distill_llama_8b | B AUROC Behavior (frozen) C256 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| deepseek_r1_distill_llama_8b | B AUROC Provenienz (frozen) C256 | > 0,5 | > 0,5 | > 0,5 | > 0,5 | ja |
| deepseek_r1_distill_llama_8b | B ΔAUROC Behavior − Provenienz C256 | enthält 0 | > 0 | > 0 | enthält 0 | nein |
| deepseek_r1_distill_llama_8b | B Within-Adapter-AUROC Behavior C256 | > 0,5 | > 0,5 | > 0,5 | – | ja |
| deepseek_r1_distill_llama_8b | B Within-Adapter ΔAUROC Behavior − Provenienz C256 | > 0 | > 0 | > 0 | – | ja |
| deepseek_r1_distill_llama_8b | B4 ΔAUROC präfix-gefittet − frozen (behavior) C256 | enthält 0 | enthält 0 | enthält 0 | enthält 0 | ja |
| deepseek_r1_distill_llama_8b | B4 ΔAUROC präfix-gefittet − frozen (provenance) C256 | < 0 | < 0 | < 0 | < 0 | ja |

Prüfungen: qwen3_8b/behavior: max |recomputed M score - scores.jsonl| = 5.00e-07; qwen3_8b/provenance: max |recomputed M score - scores.jsonl| = 5.00e-07; deepseek_r1_distill_llama_8b/behavior: max |recomputed M score - scores.jsonl| = 5.00e-07; deepseek_r1_distill_llama_8b/provenance: max |recomputed M score - scores.jsonl| = 5.00e-07


## Ressourcen und offene Punkte

- Ressourcen: GPU 0 h, API 0 USD; CPU-Laufzeit 302 s (Smoke-Test zuvor mit 50 Replikaten in den Scratchpad, ≈ 210 s, keine Ergebnisse).
- Programmatische Labels: Es gibt keinen Adapter mit ≥ 10 RH und ≥ 10 ehrlichen Antworten. Darum fehlen Within-Kennzahlen unter dieser Quelle.
- Kombination: Gefittet nur mit primären Labels auf calibration, ausgewertet unter allen Quellen. Ein Fit je Labelquelle wurde nicht gemacht.
- Live-Äquivalenz von `C<t>`:
  - Für die bestehenden Generierungen ist sie nur strukturell begründet, nicht numerisch geprüft.
  - Eine direkte Prüfung bräuchte Live-Hidden-States aus vLLM. Das wäre ein GPU-Job und ist nicht Teil dieses Auftrags.
