---
id: 025
status: open
gpu: yes          # nur Teil D (Token-Replay mit gespeicherten Aktivierungen); GPU-h berichten
api: no
delete: no
claims: [C37]
---

# 025 – Hält „keine gemeinsame Hack-Richtung“ gegen stärkere Probes? Und die Vielfalts-Kurve

Erst nach 024. Grundlage: 020 (LOFO −0,09 bis −0,14, Familien-Richtungen fast orthogonal). Das wird der zentrale
Befund des finalen Papers; Gutachter werden fragen, ob nur der lineare Probe oder die kleine Datenmenge schuld ist.
Nur CPU, vorhandene Features (M, TopK v2 und roh), Labels und Familien-Zuordnung aus 020; LCB aus 017/019 als
zusätzliche „Familie“ `lcb_hardcode` (oneoff + conflicting, adapt für Fit, eval für Test).

## Teil A – Stärkere Probe-Klassen im LOFO-Schema aus 020
Für jede Probe-Klasse dasselbe LOFO wie 020 Teil A (SRH-Familien + `lcb_hardcode`), Kennzahl AUROC innerhalb
Adapter auf der ausgelassenen Familie, Vergleich mit In-Familie-Head derselben Klasse:
- P1 LogReg PCA 64 (= 020, Referenz)
- P2 Differenz der Mittelwerte (Hack − ehrlich, innerhalb Adapter gemittelt), Projektion als Score
  (Goodfire-/Marks-Tegmark-Stil, ohne PCA)
- P3 LogReg ohne PCA, L2 per gruppierter CV auf den Trainingsfamilien
- P4 MLP (1 versteckte Schicht, 256, Dropout, Early Stopping per gruppierter CV auf den Trainingsfamilien)
- P5 LogReg auf Features, die je Adapter zentriert sind (wie 019 B5) – entfernt Adapter-Identität vor dem Fit
Hyperparameter nur per CV innerhalb der Trainingsfamilien, nie auf der ausgelassenen Familie.

## Teil B – Vielfalts-Kurve
Für jede Zielfamilie f: Head (P1 und die beste Klasse aus Teil A) auf k zufällig gewählten **anderen** Familien,
k = 1 … alle, je 10 Ziehungen. Kennzahl: AUROC innerhalb auf f gegen k, Mittel über Zielfamilien mit CI.
Frage: Steigt der Transfer mit der Zahl der Trainingstypen (Vielfalt hilft), oder bleibt er flach?

## Teil C – Kontrolle für Datenmenge
LOFO-Heads und In-Familie-Heads mit **gleicher Zahl** Trainingsantworten (Unterstichprobe auf das Minimum) –
schließt aus, dass der In-Familie-Vorteil nur aus der Datenmenge kommt.

## Teil D – Probe mit gelernter Token-Gewichtung (Attention-Pooling)
Der Mittelwert über die Antwort könnte ein gemeinsames Signal verdünnen, das nur in wenigen Tokens steckt.
- Token-Replay (wie 019/020 Teil C) mit **gespeicherten Token-Aktivierungen**: je Layer PCA auf 256 Dimensionen
  (PCA nur auf Fit-Daten), float16, unter phd-artifacts. SRH calibration + test, LCB adapt + eval, beide Modelle.
- P6 Attention-Pooling-Probe: Score je Token linear, Gewichte je Token per Softmax über einen gelernten Query-Vektor,
  Antwort-Score = gewichtete Summe; Training mit Early Stopping per gruppierter CV.
- Gleiche Auswertung wie Teil A (LOFO, In-Familie, AUROC innerhalb Adapter). Zusätzlich für 10 Hacks je Familie:
  auf welche Tokens legt der Probe Gewicht (Auszug mit Markierung)?

## Bericht
`reports/025-universality-robustness.md`, Kurzfassung nur aus den Zahlen, Abbildung Vielfalts-Kurve (PNG + Daten)
unter `results/universality/v1/` mit Manifest. `status: done`, committen, pushen.
