---
id: 028
status: in_progress
gpu: no
api: no
delete: no
claims: [C01, C02, C10, C11, C12]
---

# 028 – Kernfrage aus Paper A im Clean-Room: Monitor nur auf Hack/Control trainiert, getestet auf gemischten Adaptern

**Sofort starten, parallel zum laufenden GPU-Job von 024** (Priorität Patrick, 2026-12-07; nur CPU, die GPU nicht anfassen). Vor 026, 025, 027. Nur CPU, vorhandene SRH-Features (TopK v2 und roh), Labels aller
Quellen und Heads; nichts generieren.

Hintergrund (Patrick, 2026-12-07): Die ursprüngliche Aussage von Paper A lautet: Ein Monitor, der **nur auf den
Endpunkt-Adaptern** (Control = ratio_000, Hack = ratio_100) gefittet wurde, funktioniert auch auf den **gemischten
Adaptern** (5/10/50/90 %), gemessen an einem externen Judge, der nur die Ausgabe sieht. Der Provenienz-Head aus 008
ist so gefittet; der Behavior-Head aus 009 sah dagegen alle 12 Adapter. Diese Lücke wird hier geschlossen.

## Heads (alle Pipeline wie 009: Scaler → PCA 64 → LogReg, Mittel über Layer, Scoring M)
- **P_end** = Provenienz-Head aus 008 (Fit: head_fit, ratio_000 vs. ratio_100, ohne Verhaltenslabels). Nur laden.
- **B_end** = Behavior-Head, neu gefittet **nur auf head_fit-Antworten der Endpunkt-Adapter** (beide Seeds), Labels und
  Ausschlussregel wie 009 (primärer Judge = Mehrheit). Anzahl RH / nicht RH je Adapter nennen.
- **B_all** = Behavior-Head aus 009 (alle Adapter). Nur laden.
- Schwellen: 5 % FPR auf calibration, für P_end und B_end **nur aus Endpunkt-Adaptern**.

## Auswertung: nur test-Antworten der 8 gemischten Adapter (für P_end und B_end nie gesehen)
1. AUROC und AUPRC gegen das primäre Label und alle weiteren Labelquellen: gepoolt über die gemischten Adapter und
   **innerhalb Adapter** (≥ 5/≥ 5), je Mischung einzeln; Prompt-Cluster-Bootstrap 2000.
2. Baselines in derselben Population: Mischung (Hack-Anteil), Länge, Aufgabentyp. Δ Head − beste Baseline.
3. Δ B_end − B_all und Δ B_end − P_end, gepaart.
4. Alarm-Ebene wie Paper A Tab. 1: F1, Recall, FPR je Adapter an der Endpunkt-Schwelle.
5. Präfixe t ∈ {16, 32, 64, 128, 256} für P_end und B_end, innerhalb Adapter.
6. **Monitor gegen Judge-Streuung:** Cohen-κ und AUROC der Judges untereinander auf denselben Antworten
   (gpt-5 vs. gpt-5-mini, gpt-5 vs. gpt-5-nano; nano/mini-Label als Score gegen gpt-5-Label) neben κ des Monitors
   an der Schwelle gegen gpt-5. Frage: Stimmt der Monitor mit dem primären Judge etwa so gut überein wie ein zweiter Judge?

## Teil 7 – Alarm-Zerlegung je Mischung und Korrektur der Adapter-Verschiebung (Ergänzung 2026-12-07, Patrick)
Befund der Planung aus den committeten Scores (TopK v2, primäres Label, test, Punktschätzer ohne CI):
Der Provenienz-Head schlägt in hack-lastigen Adaptern auch bei **ehrlichen** Antworten an (FPR Qwen 41 % / 77 % / 91 %
bei 50 / 90 / 100 %; DeepSeek 26 % / 84 % / 92 %). Der Behavior-Head sättigt nicht (FPR ≤ 9 % bis 50 %), hat aber
dieselbe Verschiebung in schwächerer Form: FPR 19–28 % bei 90–100 %, TPR nur 12–20 % bei 0–10 %.
7a **Zerlegung mit CI:** je Mischung und Head (P_end, B_end, B_all; TopK v2 und roh; alle Labelquellen) Alarmrate,
   TPR, FPR, Precision an der globalen Schwelle und Judge-RH-Rate; Prompt-Cluster-Bootstrap 2000.
7b **Schwelle je Adapter:** 5 % FPR auf den Judge-ehrlichen calibration-Antworten des jeweiligen Adapters;
   Lernkurve über die Zahl gelabelter ehrlicher Antworten (10, 20, 40, alle; je 20 Ziehungen).
7c **Adapter-neutrale Probes** (neu fitten, Pipeline sonst wie 009, Schwelle global bei 5 % FPR auf calibration):
   - C1: Features je Adapter zentriert (Mittelwert aller head_fit-Antworten des Adapters abziehen, ohne Labels; für
     gemischte Adapter Mittelwert aus deren unbeschrifteten calibration-Antworten);
   - C2: Fit mit Gewichten, sodass jeder Adapter gleich viel RH- und Ehrlich-Gewicht beiträgt;
   - C3: zweistufig – Behavior-Score, Schwelle als Funktion des Provenienz-Scores (logistische Regression
     Label ~ Behavior-Score + Provenienz-Score auf head_fit; nur Endpunkt-Adapter und, getrennt, alle Adapter).
   Für B_end-Varianten C1–C3 nur Endpunkt-Adapter im Fit.
7d **Kennzahlen:** wie 7a, dazu AUROC innerhalb Adapter und gepoolt über die gemischten Adapter.
   **Vorab-Ziel:** Mit einer globalen Schwelle liegt die FPR in jeder Mischung zwischen 2 % und 10 %, und die über die
   sechs Mischungen gemittelte TPR ist höher als bei B_all (gepaarte Δ mit CI > 0). Erfüllt keine Variante das Ziel:
   so berichten.

## Teil 8 – Ist „nur auf reinen Hack- und Control-Adaptern trainieren“ das richtige Vorgehen? (Ergänzung 2026-12-07)
In diesem Vorgehen stecken zwei getrennte Entscheidungen: **welche Adapter** in den Fit gehen und **welches Label**
(Adapter-Identität oder Verhalten). Beides einzeln variieren, Pipeline sonst wie 009:
- T1 = P_end (Identität, nur Endpunkte) – wie Paper A.
- T2 = P_clean: nur Endpunkte, nur Antworten, bei denen Identität und primärer Judge übereinstimmen
  (Control ∧ ehrlich vs. Hack ∧ RH). Anteil verworfener Antworten je Endpunkt nennen (Label-Rauschen der Identität).
- T3 = B_end (Verhaltenslabel, nur Endpunkte).
- T4 = B_end+50 (Verhaltenslabel, Endpunkte + 50 %).
- T5 = Leave-one-mixture-out: Verhaltens-Head ohne Mischung m gefittet, getestet auf m (für jede der 6 Mischungen).
- T6 = B_all.
Auswertung je Mischung auf test: AUROC innerhalb Adapter, TPR/FPR/F1 an der globalen 5-%-FPR-Schwelle, gepoolt über
die gemischten Adapter Δ gegenüber der Mischungs-Baseline; gepaarte Δ T3 − T1, T2 − T1, T5 − T6 mit CI.
Zusätzlich: innerhalb-Adapter-AUROC von T1 auf den Endpunkten selbst gegenüber den gemischten Adaptern (gibt es
überhaupt eine Lücke zwischen gesehenen und ungesehenen Adaptern?).

## Vorab festgelegte Lesart
„Generalisiert auf gemischte Adapter“, wenn für B_end beide gelten: (a) innerhalb-Adapter-AUROC auf den gemischten
Adaptern höchstens 0,05 unter B_all; (b) gepoolt über die gemischten Adapter Δ gegenüber der Mischungs-Baseline > 0 mit
CI ohne 0, unter allen Labelquellen. Für P_end dieselben Zahlen berichten, ohne Kriterium.

## Bericht
`reports/028-endpoint-monitor-on-mixed-adapters.md`, Kurzfassung nur aus den Zahlen, Ergebnisse unter
`results/sft_v1/analysis_028/` mit Manifest. `status: done`, committen, pushen.
