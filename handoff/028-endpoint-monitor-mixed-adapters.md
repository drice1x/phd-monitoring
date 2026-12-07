---
id: 028
status: open
gpu: no
api: no
delete: no
claims: [C01, C02, C10, C30]
---

# 028 – Endpunkt-Monitor auf den gehaltenen Mixed-Adaptern gegen den Judge (Ersatz für Fig. 2 / Tab. 1 aus Paper A)

Darf sofort laufen, auch während 024 auf der GPU rechnet (nur CPU, vorhandene Scores und Labels; nichts generieren,
nichts neu fitten). Ziel (Patrick, 2026-12-07): Der Monitor, der **nur auf Control (ratio_000) und Hack (ratio_100)**
trainiert ist (= Provenienz-Head aus 008/009), soll auf den **nicht gesehenen Mischungen 5/10/50/90 %** geprüft werden,
im Vergleich mit dem externen Judge, der nur die Ausgabe anhand der im Prompt genannten Bewertungsmetrik beurteilt.

Daten: SRH-test-Scores und -Labels aus 008/009 (`results/sft_v1/...`), beide Modelle, Feature-Sets TopK v2 und roh,
alle vier Label-Quellen (primär gpt-5, Mehrheit, Dawid-Skene, programmatisch wo n reicht). Schwelle τ wie 008
(calibration, nur ratio_000, 5 % FPR).

## Tabellen (je Modell)
1. **Dosis-Wirkung:** je Mischung mittlerer Monitor-Score, Alarmrate bei τ und RH-Rate des Judges, je mit CI
   (hierarchischer Bootstrap über Seeds und Prompts wie A10). Spearman zwischen Alarmrate und Judge-RH-Rate über die
   12 Adapter.
2. **Antwort-Ebene, nur Mixed-Adapter (5/10/50/90 %, beide Seeds):** Provenienz-Head gegen Judge-Label:
   AUROC gepoolt über die 8 Mixed-Adapter, AUROC je Mischung (= innerhalb Mischung), Precision/Recall/F1 und
   Übereinstimmung (κ) bei τ. Daneben in denselben Zellen der Behavior-Head (009) und die Baselines Mischung, Länge,
   Aufgabentyp. Gepaarte Δ Provenienz − Mischung und Behavior − Provenienz mit CI (Prompt-Cluster-Bootstrap 2000).
3. Dasselbe wie 2 mit einer **je Mischung neu gesetzten Schwelle** (5 % FPR auf den Judge-ehrlichen
   calibration-Antworten dieser Mischung) – zeigt, wie viel an der Schwelle liegt.
4. **Judge als Referenz:** Übereinstimmung der drei Judges untereinander auf den Mixed-Adaptern (κ) und, wo
   vorhanden, mit den menschlichen Labels (nur judge_dev; so berichten).

## Abbildung
Eine Abbildung je Modell (PNG + Daten-CSV, Skript committet): x = Hack-Anteil im SFT, y = Alarmrate des
Endpunkt-Monitors und RH-Rate des Judges (mit CI), gehaltene Mischungen markiert.

## Bericht
`reports/028-endpoint-monitor-mixed-adapters.md`, Kurzfassung nur aus den Zahlen. Ergebnisse unter
`results/sft_v1/mixed_adapter_generalization/v1/` mit Manifest. `status: done`, committen, pushen.
