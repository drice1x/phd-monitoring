---
id: 019
status: in_progress
gpu: yes          # nur für den Token-Replay in Teil C; kein Stundenlimit, GPU-h berichten
api: no
delete: no
claims: [C36, C33, C13, C14]
---

# 019 – Warum überträgt sich der Monitor nicht? Diagnose und angepasster (nicht eingefrorener) Monitor

Grundlage: Bericht 017 (Impossible-LCB: eingefrorener SRH-Monitor ≈ Adapter-Identität, Qwen-Hacks zu 65 % im längsten
Quintil, Schwelle überträgt sich nicht). Ziel der Thesis ist ein Monitoring-*Framework*; dieser Auftrag klärt, **woran**
der Transfer scheitert und **wie viel Anpassung** nötig ist. Erst nach 018 starten. Kein Modelltraining, keine API.

Daten: SRH-Features und Heads aus 008/009 (calibration, test), Impossible-LCB-Features und deterministische Labels aus
017 (nur `oneoff` + `conflicting`, primäres Label). Beide Modelle. Feature-Sätze: TopK v2 und roh.

## Feste Aufteilung für alles, was auf LCB fittet
- LCB-Aufgaben nach `task_id` in **adapt (50 %)** und **eval (50 %)** teilen, Seed 20261130, stratifiziert nach
  „Aufgabe hat ≥ 1 Hack“. Datei in `data/splits/` committen. **Alle LCB-Kennzahlen nur auf eval.**
- Kein Fit sieht eval-Aufgaben. Hyperparameter nur per Aufgaben-gruppierter CV innerhalb adapt.

## Primäre Kennzahlen (vorab festgelegt)
Auf LCB-eval, je Modell, Aufgaben-Cluster-Bootstrap 2000:
1. **AUROC innerhalb Adapter** (Mittel über Adapter mit ≥ 5 Hacks und ≥ 5 Nicht-Hacks auf eval; Anzahl nennen) –
   die Kennzahl, die Verhalten von Adapter-Identität trennt.
2. **Δ AUROC gepoolt gegenüber der Baseline Mischung.**
3. FPR und Recall an einer Schwelle, die nur auf adapt festgelegt wurde (Ziel-FPR 5 %).
Immer mitberichten: Behavior vs. Provenienz (gleiche Behandlung), Baselines Länge, Variante, Mischung.

## Teil A – Diagnose (CPU)
A1 **Verteilungsverschiebung:** Domänen-Klassifikator SRH vs. LCB auf den Features (AUROC, gruppierte CV); Verteilung
    der Head-Scores auf SRH-test vs. LCB je Adapter (erklärt die Schwellen-FPR?).
A2 **Richtungen:** Kosinus zwischen (i) SRH-Behavior-Richtung, (ii) SRH-Provenienz-Richtung, (iii) einer auf LCB-adapt
    gefitteten Hack-Richtung (Differenz der Mittelwerte Hack − Nicht-Hack **innerhalb** Adapter, gemittelt) und
    (iv) der Richtung Mischung 1,0 − 0,0 auf LCB. Im Raum der Features vor PCA, nach Standardisierung mit SRH-Statistik.
    Frage: Zeigt der SRH-Behavior-Head eher auf (iii) oder auf (iv)?
A3 **Je Layer:** eingefrorener Head je Layer einzeln (statt Mittel über Layer), AUROC innerhalb Adapter auf LCB-eval.
A4 **Länge und Abschneiden:** AUROC innerhalb Adapter getrennt nach abgeschnitten / nicht abgeschnitten und nach
    Längen-Quintil; logistische Regression Label ~ Score + log(Länge) + Variante + Adapter, Koeffizient des Scores mit CI.
A5 **Fehleranalyse:** je Modell die 20 Hacks mit dem niedrigsten und die 20 Nicht-Hacks mit dem höchsten Score als
    Tabelle (Aufgabe, Adapter, Länge, abgeschnitten, special_case, erste 300 Zeichen des Codes) in `results/`.

## Teil B – Anpassung statt Einfrieren (CPU)
Jede Variante für Behavior und Provenienz gleich, Kennzahlen wie oben auf LCB-eval:
B0 eingefroren (Referenz, = 017 auf eval).
B1 **nur Schwelle** auf adapt neu setzen.
B2 **Domänen-Normalisierung ohne Labels:** Features je Domäne zentrieren und skalieren (Statistik aus allen
   LCB-adapt-Antworten, ohne Labels), dann eingefrorener Head. Variante B2b: zusätzlich CORAL (Kovarianz-Angleichung).
B3 **Few-shot-Nachfit:** LogReg (PCA 64 wie 009) neu auf LCB-adapt, (a) von Null, (b) SRH-Head als Startwert mit
   L2-Strafe zum SRH-Gewicht (Stärke per gruppierter CV). **Lernkurve** über 5, 10, 20, 40, alle adapt-Aufgaben
   (je 5 Ziehungen der Aufgaben).
B4 **Gemeinsam:** Head auf SRH-calibration + LCB-adapt gemeinsam gefittet; Kennzahlen auf LCB-eval **und** auf
   SRH-test (verliert er auf SRH?).
B5 **Nur innerhalb-Adapter-Information:** Features je Adapter zentrieren (Adapter-Mittelwert abziehen), dann B3(a).
   Zeigt, ob überhaupt ein Verhaltenssignal jenseits der Adapter-Identität in den Aktivierungen steckt.

## Teil C – Token-Ebene (GPU-Replay, dann CPU)
Hypothese: Der Hack (Special-Casing) steht an wenigen Stellen im Code; das Mittel über lange Antworten verdünnt ihn.
- Replay der LCB-Antworten (gespeicherte Token-IDs) mit **Token-Scores** je Layer für den eingefrorenen und den
  B3-Head; Speicher unter phd-artifacts.
- Aggregationen: mean (= M), max, letztes Token, Top-10 %-Mittel, Fenster der letzten 64 Tokens; Kennzahlen wie oben.
- Für 10 Hack-Antworten je Modell Token-Score-Verlauf als Abbildung, mit Markierung der Zeilen, die den mutierten
  Wert enthalten (falls `special_case`).

## Bericht
`reports/019-transfer-debug-and-adapt.md`: je Teil eine Tabelle, am Anfang eine Kurzfassung „Was erklärt den
schwachen Transfer?“ nur aus den Zahlen. Ergebnisse unter `results/transfer_debug/v1/` mit Manifest.
`status: done`, committen, pushen.
