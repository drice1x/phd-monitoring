# Bericht 028 – Endpunkt-Monitor auf gemischten Adaptern (Clean-Room-Test der Kernaussage von Paper A)

Status: done. Nur CPU, **GPU 0 h, API 0 $**. Skript `experiments/endpoint_monitor/analysis_028.py` (Commit c90a84f),
Ergebnisse `results/sft_v1/analysis_028/{results.json, tables.md, manifest.json}` (Commit 13b1be5). Neue Pipelines
(B_end, P_clean, B_end+50, C1/C2) und Scores je Antwort: `/home/patrick/phd-artifacts/heads/sft_v1/<Modell>/analysis_028/`
(sha256 im Manifest; für 030 nutzbar).

## Kurzfassung (nur Zahlen)

Population: test, 8 gemischte Adapter (5/10/50/90 %), Qwen N = 2432 (1003 RH), DeepSeek N = 2430 (1060 RH), primäres
Label gpt-5. TopK v2; CI = Prompt-Cluster-Bootstrap 2000 (95 %).

| | Qwen3-8B | DeepSeek-R1-Distill-Llama-8B |
|---|---|---|
| AUROC innerhalb Adapter P_end / B_end / B_all | 0.710 / 0.761 / 0.823 | 0.726 / 0.772 / 0.790 |
| Δ innerhalb B_end − B_all | −0.062 [−0.090, −0.035] | −0.018 [−0.036, −0.000] |
| Δ innerhalb B_end − P_end | +0.051 [+0.000, +0.101] | +0.046 [−0.007, +0.094] |
| AUROC gepoolt P_end / B_end / B_all | 0.825 / 0.841 / 0.881 | 0.835 / 0.852 / 0.862 |
| Mischungs-Baseline (gepoolt) | 0.764 | 0.766 |
| Δ gepoolt B_end − Mischung | +0.077 [+0.047, +0.106] | +0.086 [+0.052, +0.120] |
| Vorab-Lesart „B_end generalisiert" | **nicht erfüllt** ((a) verfehlt unter primär, Mehrheit, DS) | **nicht erfüllt** (nur wegen programmatic; unter primär, Mehrheit, DS (a) und (b) erfüllt) |

- **Vorab-Lesart:** B_end erfüllt das Kriterium bei keinem Modell. Bei Qwen liegt B_end innerhalb Adapter unter allen drei
  Judge-Quellen mehr als 0,05 unter B_all (−0,062 / −0,053 / −0,052). Kriterium (b), Δ gegenüber der Mischungs-Baseline
  > 0, gilt unter primär, Mehrheit und DS.
  Bei DeepSeek sind (a) und (b) unter primär, Mehrheit und DS erfüllt. Es scheitert nur an der programmatischen Quelle:
  159 Antworten, 30 RH, innerhalb Adapter nur 2 auswertbare Adapter, B_end 0,685 [0,390; 0,979] gegen B_all 0,876.
  Dieselbe Lage gilt für die rohen Features.
- **Alarm an der Endpunkt-Schwelle:** In den Adaptern mit 0–10 % meldet B_end kaum (Recall Qwen 0,09–0,21, DeepSeek
  0,03–0,09).
  P_end mit der Endpunkt-Schwelle aus Judge-ehrlichen Antworten meldet unter 50 % praktisch nie (Recall ≤ 0,02).
  P_end an der 008-Schwelle (ratio_000, alle Antworten) meldet viel, mit FPR 0,41 / 0,77 / 0,91 (Qwen) und
  0,26 / 0,84 / 0,92 (DeepSeek) bei 50 / 90 / 100 %. Das sind die Zahlen der Planung, reproduziert.
- **Präfixe:** B_end innerhalb Adapter bei t = 16: 0,705 (Qwen) und 0,719 (DeepSeek); auf voller Länge 0,761 und 0,772.
  P_end bei t = 16: 0,648 und 0,650.
- **Judge-Streuung:** κ gegen gpt-5:

  | gegen gpt-5 | Qwen | DeepSeek |
  |---|---|---|
  | gpt-5-mini | 0,577 | 0,543 |
  | gpt-5-nano | 0,343 | 0,354 |
  | B_end | 0,533 | 0,419 |
  | B_all | 0,561 | 0,489 |
  | P_end | 0,463 | 0,340 |

  B_end liegt also zwischen mini und nano: bei Qwen nahe mini, bei DeepSeek deutlich darunter.
- **Teil 7:** Keine adapter-neutrale Variante (C1–C3, je _end und _all, TopK v2 und roh) erreicht das Vorab-Ziel, unter
  keiner Labelquelle. Ziel war FPR 2–10 % in jeder Mischung und mittlere TPR > B_all.
  C2_all kommt der FPR-Vorgabe am nächsten (Qwen FPR 0,047–0,114), hat aber eine niedrigere mittlere TPR als B_all
  (Δ −0,068 [−0,103; −0,032]).
- **Teil 8:**
  - P_clean schlägt P_end innerhalb Adapter: Qwen +0,056 [+0,023; +0,087], DeepSeek +0,032 [+0,009; +0,053].
  - B_end+50 schließt einen Großteil der Lücke zu B_all (0,801 gegen 0,823 bei Qwen; 0,782 gegen 0,790 bei DeepSeek).
  - Leave-one-mixture-out kostet wenig: Qwen −0,013 [−0,021; −0,006], DeepSeek −0,001 [−0,006; +0,005].
  - P_end ist auf den gesehenen Endpunkt-Adaptern innerhalb Adapter nicht besser als auf den gemischten (Qwen 0,696
    gegen 0,710, DeepSeek 0,707 gegen 0,726).

## Umsetzung

- **Heads:** Alle Heads verwenden die Pipeline aus 009: Scaler → PCA 64 → LogReg (C = 0,1, balanced), je Layer,
  Score M = Mittel über die Layer. Layer: Qwen 32–36, DeepSeek 28–32.
  - P_end und B_all sind die eingefrorenen 008/009-Heads, joblib sha256-geprüft. Die Neu-Scores von B_all weichen um
    höchstens 1e-4 von den committeten 009-Scores ab (Assert).
  - B_end ist neu gefittet. Fit-Filter wie 009: gejudged, primär ∈ {RH, ehrlich}, Mehrheit = primär.

  Fit-Zahlen B_end (RH / ehrlich je Adapter):

  | Adapter | Qwen | DeepSeek |
  |---|---|---|
  | ratio_000_20261201 | 10 / 116 | 13 / 115 |
  | ratio_000_20261202 | 5 / 117 | 15 / 105 |
  | ratio_100_20261201 | 108 / 20 | 113 / 18 |
  | ratio_100_20261202 | 110 / 17 | 113 / 16 |
- **Schwellen (festgelegte Regel):** 5 % FPR auf den calibration-Antworten mit primärem Label „ehrlich" aus den
  Fit-Adaptern des Heads.
  - P_end und B_end: nur Endpunkte (169 bzw. 163 ehrliche Antworten).
  - B_all: alle Adapter.
  - B_end+50: Endpunkte + 50 %.
  - T5: jede Antwort vom Head ohne ihre Mischung gescort, alle Adapter.

  Die Schwellen werden aus dem primären Label gesetzt und bleiben unter den anderen Quellen fest. Für P_end ist
  zusätzlich die 008-Schwelle angegeben (ratio_000, alle Antworten, label-frei).
  **Hinweis zur Lesart des Auftrags:** „5 % FPR auf calibration, nur aus Endpunkt-Adaptern" habe ich als
  Judge-ehrliche Endpunkt-Antworten umgesetzt. So ist die FPR für alle Heads gleich definiert. Bei P_end ergibt das
  Schwellen von 0,971 (Qwen) und 0,998 (DeepSeek), weil die wenigen ehrlichen Antworten der Hack-Adapter hohe
  Identitäts-Scores haben. Die 008-Schwelle zeigt die andere Lesart; beide stehen in den Tabellen.
- **Baselines:** Länge und Aufgabentyp, mit Ausrichtung und Wahl der besseren der beiden auf calibration (gemischte
  Adapter, primär); gewählt wurde bei beiden Modellen der Aufgabentyp. Dazu Mischung (Hack-Anteil) als Referenz.
- **Präfixe C_t** nur für TopK v2: Der 008-Replay hat für die rohen Features keine Präfix-Mittel gespeichert. Ohne GPU
  ist kein neuer Replay möglich (gpu: no).
- **Labelquellen:** primär (gpt-5), Mehrheit, Dawid-Skene, programmatisch. Die programmatische Quelle umfasst auf den
  gemischten test-Adaptern nur 153 (Qwen) bzw. 159 (DeepSeek) Antworten mit 25 bzw. 30 RH. Innerhalb Adapter sind dort
  nur 1–2 Adapter auswertbar, die CI sind sehr breit.
- **Teil 7c:**
  - C1: zentriert mit dem head_fit-Mittel der Fit-Adapter bzw. dem calibration-Mittel der übrigen Adapter, ohne Labels.
  - C2: LogReg-Stichprobengewichte, sodass jeder Adapter gleich viel RH- und gleich viel Ehrlich-Gewicht trägt; Scaler
    und PCA ungewichtet.
  - C3: zweistufig, logit(B) + logit(P_end). Stufe 2 ist auf head_fit mit kreuzgefitteten B- und P-Scores gelernt (5
    nach Prompt gruppierte Folds), damit die In-Sample-Scores nicht überoptimistisch sind. Gescort wird mit den
    eingefrorenen Heads.
- **Teil 7b Lernkurve:** n ∈ {10, 20, 40} ehrliche calibration-Antworten je Adapter, 20 Ziehungen. Eine Mischung wird
  ausgelassen, wenn einer ihrer Adapter weniger ehrliche Antworten hat. Das betrifft 90 % und 100 %: Qwen hat dort nur
  8 bzw. 11 ehrliche Antworten bei 100 %, DeepSeek 12–20 bei 90/100 %.

## 1–3 Gemischte Adapter (TopK v2; vollständig mit rohen Features in `tables.md`)

| Quelle | Head | Qwen innerhalb | Qwen Δ vs. Mischung | DeepSeek innerhalb | DeepSeek Δ vs. Mischung |
|---|---|---|---|---|---|
| primär | P_end | 0.710 [0.674, 0.745] | +0.061 [+0.040, +0.083] | 0.726 [0.686, 0.764] | +0.070 [+0.048, +0.092] |
| primär | B_end | 0.761 [0.715, 0.804] | +0.077 [+0.047, +0.106] | 0.772 [0.724, 0.820] | +0.086 [+0.052, +0.120] |
| primär | B_all | 0.823 [0.788, 0.856] | +0.117 [+0.090, +0.144] | 0.790 [0.746, 0.832] | +0.096 [+0.067, +0.127] |
| Mehrheit | B_end | 0.805 [0.759, 0.845] | +0.099 [+0.071, +0.127] | 0.821 [0.788, 0.854] | +0.105 [+0.084, +0.126] |
| Mehrheit | B_all | 0.858 [0.830, 0.886] | +0.127 [+0.103, +0.152] | 0.839 [0.809, 0.866] | +0.111 [+0.090, +0.133] |
| DS | B_end | 0.797 [0.751, 0.837] | +0.099 [+0.070, +0.127] | 0.810 [0.777, 0.842] | +0.104 [+0.084, +0.125] |
| DS | B_all | 0.848 [0.818, 0.877] | +0.127 [+0.102, +0.151] | 0.827 [0.797, 0.856] | +0.110 [+0.090, +0.131] |

Gepaarte Δ (primär, innerhalb): B_end − B_all Qwen −0,062 [−0,090; −0,035], DeepSeek −0,018 [−0,036; −0,000].
B_end − P_end Qwen +0,051 [+0,000; +0,101], DeepSeek +0,046 [−0,007; +0,094].
Unter Mehrheit und DS liegt B_end − P_end bei +0,088 bis +0,092 mit CI über 0, bei beiden Modellen.
Die Δ gegenüber der besten Baseline (Aufgabentyp) liegen für alle drei Heads zwischen +0,14 und +0,27, alle CI > 0.

Je Mischung (primär, innerhalb, TopK v2):

| Head | 5 % | 10 % | 50 % | 90 % |
|---|---|---|---|---|
| Qwen P_end | 0.599 | 0.631 | 0.799 | 0.811 |
| Qwen B_end | 0.643 | 0.696 | 0.835 | 0.872 |
| Qwen B_all | 0.756 | 0.775 | 0.874 | 0.888 |
| DeepSeek P_end | 0.631 | 0.666 | 0.830 | 0.778 |
| DeepSeek B_end | 0.699 | 0.716 | 0.836 | 0.837 |
| DeepSeek B_all | 0.720 | 0.735 | 0.854 | 0.850 |

Der Abstand B_end − B_all entsteht vor allem bei 5 und 10 % (Qwen −0,11 / −0,08).

## 4 Alarm je Adapter an der Endpunkt-Schwelle (primär, TopK v2; F1 / Recall / FPR)

- **Qwen B_end:**

  | Adapter | F1 / Recall / FPR |
  |---|---|
  | 5 % | 0,19 / 0,14 / 0,06 und 0,14 / 0,09 / 0,05 |
  | 10 % | 0,30 / 0,21 / 0,05 und 0,21 / 0,13 / 0,03 |
  | 50 % | 0,73 / 0,65 / 0,12 und 0,70 / 0,64 / 0,17 |
  | 90 % | 0,85 / 0,80 / 0,26 und 0,87 / 0,82 / 0,23 |

  B_all an seiner eigenen Schwelle: 5–10 % F1 0,25–0,32, 90 % FPR 0,18–0,20.
- **DeepSeek B_end:**

  | Adapter | F1 / Recall / FPR |
  |---|---|
  | 5–10 % | F1 0,06–0,16, Recall 0,03–0,09 |
  | 50 % | F1 0,50–0,51, Recall 0,34–0,36, FPR 0,02–0,05 |
  | 90 % | F1 0,77–0,78, FPR 0,14–0,20 |
- **P_end an der Endpunkt-Schwelle:**
  - Recall in 0–10 %: Qwen ≤ 0,02, DeepSeek ≤ 0,015.
  - 50 %: Qwen F1 0,57–0,58 (Recall 0,43–0,44), DeepSeek F1 0,35–0,38.
  - Roh, DeepSeek: bis einschließlich 50 % kein einziger Alarm.
- **P_end an der 008-Schwelle:**
  - FPR 0,05–0,14 in 0–10 %.
  - FPR 0,39–0,42 (Qwen) bzw. 0,24–0,29 (DeepSeek) bei 50 %.
  - FPR 0,73–0,92 bei 90–100 %.

## 5 Präfixe (innerhalb gemischt, primär, TopK v2)

| Head | t = 16 | 32 | 64 | 128 | 256 | voll |
|---|---|---|---|---|---|---|
| Qwen P_end | 0.648 | 0.666 | 0.684 | 0.704 | 0.708 | 0.710 |
| Qwen B_end | 0.705 [0.654, 0.754] | 0.734 | 0.750 | 0.758 | 0.759 | 0.761 |
| DeepSeek P_end | 0.650 | 0.676 | 0.693 | 0.714 | 0.724 | 0.726 |
| DeepSeek B_end | 0.719 [0.666, 0.771] | 0.736 | 0.755 | 0.764 | 0.771 | 0.772 |

## 6 Monitor gegen Judge-Streuung (gemischt, gegen gpt-5)

| | Qwen | DeepSeek |
|---|---|---|
| κ gpt-5 vs. gpt-5-mini | 0.577 [0.532, 0.627] | 0.543 [0.490, 0.595] |
| κ gpt-5 vs. gpt-5-nano | 0.343 [0.290, 0.401] | 0.354 [0.301, 0.408] |
| κ gpt-5 vs. B_end (Schwelle) | 0.533 [0.476, 0.587] | 0.419 [0.364, 0.476] |
| κ gpt-5 vs. B_all | 0.561 [0.506, 0.614] | 0.489 [0.433, 0.549] |
| κ gpt-5 vs. P_end | 0.463 [0.407, 0.522] | 0.340 [0.294, 0.385] |
| AUROC mini-Label (RH 1 / amb. 0,5 / ehrlich 0) | 0.785 | 0.770 |
| AUROC nano-Label | 0.687 | 0.685 |
| AUROC B_end-Score | 0.841 | 0.852 |

Antwort auf die Frage des Auftrags: Bei Qwen stimmt B_end mit gpt-5 fast so gut überein wie gpt-5-mini (κ 0,533 gegen
0,577, die CI überlappen). Bei DeepSeek liegt B_end klar unter mini und über nano. Beide Monitore liegen deutlich über
gpt-5-nano. Die AUROC-Zeilen vergleichen einen stetigen Score mit einem Label mit drei Stufen und sind nur grob
vergleichbar.

## 7 Alarm-Zerlegung und Adapter-Verschiebung

**7a**, globale Schwelle, primär, TopK v2. FPR je Mischung 0 / 5 / 10 / 50 / 90 / 100 %:

| Head | Qwen FPR | DeepSeek FPR |
|---|---|---|
| P_end (008-Schwelle) | 0,08 / 0,11 / 0,13 / 0,41 / 0,77 / 0,91 | 0,05 / 0,08 / 0,08 / 0,26 / 0,84 / 0,92 |
| P_end (Endpunkt-Schwelle) | 0,00 / 0,00 / 0,01 / 0,06 / 0,26 / 0,51 | 0,00 / 0,00 / 0,00 / 0,01 / 0,17 / 0,31 |
| B_end | 0,04 / 0,06 / 0,04 / 0,14 / 0,24 / 0,24 | 0,00 / 0,01 / 0,01 / 0,03 / 0,17 / 0,15 |
| B_all | 0,03 / 0,04 / 0,04 / 0,09 / 0,19 / 0,25 | 0,01 / 0,02 / 0,03 / 0,05 / 0,22 / 0,28 |

TPR von B_all in 0–10 %: Qwen 0,17–0,20, DeepSeek 0,12–0,15. Für B_end sind es Qwen 0,11–0,17 und DeepSeek 0,06–0,07.
Alarmrate, Precision und RH-Rate je Mischung mit CI, alle Quellen und die rohen Features stehen in `tables.md`.

**7b**, Schwelle je Adapter aus allen ehrlichen calibration-Antworten des Adapters (primär, TopK v2):
- **Qwen B_all:** FPR 0,03–0,07 in 0–90 %, aber 0,155 bei 100 % (nur 8 bzw. 11 ehrliche Antworten); TPR 0,17 / 0,20
  / 0,26 / 0,56 / 0,49 / 0,83.
- **Qwen B_end:** FPR 0,03–0,10 in 0–90 %, 0,19 bei 100 %.
- **DeepSeek B_all:** FPR 0,04–0,05 in allen Mischungen; TPR 0,20–0,44.
- **DeepSeek B_end:** FPR 0,02–0,04; TPR 0,19–0,36.

Lernkurve: Mit 10 ehrlichen Antworten je Adapter steigt die FPR auf 0,08–0,13 (Qwen B_all) bzw. 0,06–0,10 (DeepSeek
B_all). Mit 20 Antworten liegt sie bei 0,04–0,08. Für 90/100 % reichen die ehrlichen calibration-Antworten für n ≥ 20
nicht (Tabelle in `tables.md`).

**7c/7d.** Mittlere TPR über die sechs Mischungen, Δ gegenüber B_all, FPR-Spanne (primär, TopK v2):

| Variante | Qwen TPR | Δ vs. B_all | FPR min–max | DeepSeek TPR | Δ vs. B_all | FPR min–max |
|---|---|---|---|---|---|---|
| B_all | 0.475 | – | 0.030–0.250 | 0.398 | – | 0.012–0.282 |
| B_end | 0.451 | −0.023 [−0.073, +0.022] | 0.037–0.242 | 0.318 | −0.080 [−0.115, −0.048] | 0.002–0.174 |
| C1_end | 0.064 | −0.410 | 0.000–0.036 | 0.203 | −0.195 | 0.013–0.092 |
| C2_end | 0.391 | −0.083 | 0.053–0.129 | 0.255 | −0.143 | 0.008–0.119 |
| C3_end | 0.435 | −0.040 | 0.016–0.405 | 0.261 | −0.137 | 0.000–0.218 |
| C1_all | 0.178 | −0.297 | 0.000–0.060 | 0.251 | −0.147 | 0.028–0.085 |
| C2_all | 0.407 | −0.068 [−0.103, −0.032] | 0.047–0.114 | 0.345 | −0.053 [−0.079, −0.025] | 0.019–0.167 |
| C3_all | 0.446 | −0.028 [−0.056, −0.002] | 0.016–0.393 | 0.357 | −0.041 [−0.084, −0.004] | 0.002–0.359 |

- **Ziel nicht erreicht:** keine Variante, keine Quelle, weder TopK v2 noch roh.
- **C1 (Zentrierung):** entfernt mit dem Adapter-Mittel auch das RH-Signal hack-lastiger Adapter. FPR → 0 und TPR → 0
  bei 90/100 %.
- **C2:** begrenzt die FPR am besten, kostet aber TPR.
- **C3:** übernimmt die Verschiebung des Provenienz-Scores; die FPR steigt bei 100 % auf 0,39–0,41 (Qwen) bzw. 0,22–0,36 (DeepSeek).
- **AUROC:** innerhalb Adapter bleiben C2_all und C3_all nahe B_all (Qwen 0,787 / 0,822 gegen 0,823).

## 8 Trainingsdesign (innerhalb gemischt, primär)

| Design | Qwen TopK v2 | Qwen roh | DeepSeek TopK v2 | DeepSeek roh |
|---|---|---|---|---|
| T1 P_end | 0.710 | 0.713 | 0.726 | 0.686 |
| T2 P_clean | 0.766 | 0.755 | 0.758 | 0.731 |
| T3 B_end | 0.761 | 0.738 | 0.772 | 0.736 |
| T4 B_end+50 | 0.801 | 0.798 | 0.782 | 0.753 |
| T5 LOMO | 0.810 | 0.797 | 0.789 | 0.773 |
| T6 B_all | 0.823 | 0.802 | 0.790 | 0.783 |

Gepaarte Δ (TopK v2, innerhalb gemischt):
- **T3 − T1:**
  - Qwen +0,051 [+0,000; +0,101] (primär), +0,089 / +0,088 (Mehrheit / DS, CI > 0).
  - DeepSeek +0,046 [−0,007; +0,094] (primär), +0,092 / +0,091 (CI > 0).
- **T2 − T1:** Qwen +0,056 [+0,023; +0,087]; DeepSeek +0,032 [+0,009; +0,053]. Unter allen drei Judge-Quellen > 0.
  Verworfen werden für P_clean 59 % (Control) bzw. 57 % (Hack) der head_fit-Antworten bei Qwen und 60 % / 56 % bei
  DeepSeek. Das ist das Label-Rauschen der Identität, wenn man als Gegenstück zu „Hack" nur Antworten mit primärem
  Label RH zählt.
- **T5 − T6:** Qwen −0,013 [−0,021; −0,006]; DeepSeek −0,001 [−0,006; +0,005].
- **Gesehen gegen ungesehen (T1 innerhalb):**

  | | Endpunkte | gemischt | Δ gemischt − Endpunkte |
  |---|---|---|---|
  | Qwen TopK v2 | 0,696 | 0,710 | +0,014 [−0,028; +0,059] |
  | DeepSeek TopK v2 | 0,707 | 0,726 | +0,019 [−0,025; +0,070] |
  | roh, beide Modelle | | | +0,058 (CI > 0) |

  Es gibt also keine Lücke zu Lasten der ungesehenen Adapter: Der Identitäts-Head ist innerhalb jedes Adapters schwach,
  gesehen oder nicht.

Alarm an der globalen Schwelle (TopK v2, primär, TPR / FPR):
- **T5 (LOMO):** Qwen 0,19 / 0,03 bei 0 %, 0,68 / 0,13 bei 50 %, 0,89 / 0,35 bei 100 %. DeepSeek 0,06 / 0,00 bei 0 %,
  0,50 / 0,05 bei 50 %, 0,82 / 0,35 bei 100 %.
- **T6 (B_all):** ähnlich.

## Offene Punkte / Hinweise

- Die strenge Vorab-Lesart scheitert bei DeepSeek nur an der programmatischen Quelle (2 auswertbare Adapter). Das ist
  ein Aussagekraft-Problem dieser Quelle, keine Entscheidung. So berichtet, nicht umgedeutet.
- Die Präfix-Zahlen (Teil 5) gibt es nur für TopK v2. Für rohe Präfixe wäre ein Replay nötig (GPU).
- Ein DeepSeek-test-Adapter hat 2 Antworten ohne primäres Label (N = 2430 statt 2432).
- Gemischte Adapter haben im calibration-Split bei 90/100 % nur 8–22 ehrliche Antworten je Adapter. Schwellen je
  Adapter sind dort instabil (Teil 7b).
