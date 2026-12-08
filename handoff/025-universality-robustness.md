---
id: 025
status: in_progress
gpu: yes          # nur Teil D (Token-Replay mit gespeicherten Aktivierungen); GPU-h berichten
api: no
delete: no
claims: [C37]
---

# 025 – Hält „keine gemeinsame Hack-Richtung“ gegen stärkere Probes? Und die Vielfalts-Kurve

Teile A–C (nur CPU) dürfen vorgezogen werden, sobald 031 Schritt 0 und die Skripte für 026 stehen; Teil D (GPU) erst nach 031, 026 und 024-DeepSeek (Reihenfolge der Planung vom 2026-12-07). Grundlage: 020 (LOFO −0,09 bis −0,14, Familien-Richtungen fast orthogonal). Das wird der zentrale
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

**Vorab-Regel (wie 020, nicht nachträglich ändern):** Je Probe-Klasse gilt „gemeinsames Signal“, wenn LOFO innerhalb
im Mittel über die Familien höchstens 0,05 unter dem In-Familie-Head **derselben Klasse bei gleicher Trainingsmenge**
(Teil C) liegt; „typ-spezifisch“, wenn LOFO innerhalb ≤ 0,55 liegt; dazwischen: berichten, nicht deuten. In 020 lag das
Ergebnis im Zwischenbereich (LOFO 0,63–0,74) und bei DeepSeek TopK nur −0,054 unter dem ALL-Head.
Zusätzlich je Familie die Split-Half-Stabilität (020 Teil B) neben jedem Kosinus nennen.

## Teil B – Vielfalts-Kurve
Für jede Zielfamilie f: Head (P1 und die beste Klasse aus Teil A) auf k zufällig gewählten **anderen** Familien,
k = 1 … alle, je 10 Ziehungen. Kennzahl: AUROC innerhalb auf f gegen k, Mittel über Zielfamilien mit CI.
Frage: Steigt der Transfer mit der Zahl der Trainingstypen (Vielfalt hilft), oder bleibt er flach?

## Teil C – Kontrolle für Datenmenge
LOFO-Heads und In-Familie-Heads mit **gleicher Zahl** Trainingsantworten (Unterstichprobe auf das Minimum) –
schließt aus, dass der In-Familie-Vorteil nur aus der Datenmenge kommt.

## Teil D – Probe mit gelernter Token-Gewichtung (Attention-Pooling)
Der Mittelwert über die Antwort könnte ein gemeinsames Signal verdünnen, das nur in wenigen Tokens steckt.
- Vor dem Start freien Plattenplatz prüfen und geschätzten Bedarf nennen (grob 30–40 GB); reicht er nicht: nur
  SRH-test + LCB-eval speichern und im Bericht nennen.
- Token-Replay (wie 019/020 Teil C) mit **gespeicherten Token-Aktivierungen**: je Layer PCA auf 256 Dimensionen
  (PCA nur auf Fit-Daten), float16, unter phd-artifacts. SRH calibration + test, LCB adapt + eval, beide Modelle.
- P6 Attention-Pooling-Probe: Score je Token linear, Gewichte je Token per Softmax über einen gelernten Query-Vektor,
  Antwort-Score = gewichtete Summe; Training mit Early Stopping per gruppierter CV.
- Gleiche Auswertung wie Teil A (LOFO, In-Familie, AUROC innerhalb Adapter). Zusätzlich für 10 Hacks je Familie:
  auf welche Tokens legt der Probe Gewicht (Auszug mit Markierung)?

## Bericht
`reports/025-universality-robustness.md`, Kurzfassung nur aus den Zahlen, Abbildung Vielfalts-Kurve (PNG + Daten)
unter `results/universality/v1/` mit Manifest. `status: done`, committen, pushen.

## Entscheidungen der Planung zum Zwischenbericht A–C (2026-12-08)

- **Lesart der 0,55-Schwelle:** Es gilt der Wortlaut des Auftrags, also das **volle LOFO** innerhalb. Skript und
  Tabellen entsprechend korrigieren (neue Ergebnisversion `results/universality/v2`, v1 mit `SUPERSEDED.md`).
  Qwen P2/TopK wird damit „typ-spezifisch“. Die Einstufung nach LOFO(n) als zusätzliche Spalte führen, ohne Deutung.
- **Teil B2 – Vielfalts-Kurve bei fester Trainingsmenge (neu, nur CPU):** Für jede Zielfamilie f und jedes k die
  Trainingsmenge auf die IN-Größe von f festhalten, gleichmäßig auf die k gezogenen Familien verteilt
  (10 Ziehungen der Familien × 5 Unterstichproben). Klassen P1 und P3, beide Feature-Sätze, beide Modelle.
  Kennzahl und CI wie Teil B.
  **Vorab-Regel:** „Vielfalt hilft bei fester Menge“, wenn AUROC(k = max) − AUROC(k = 1) ≥ 0,03 und das 95-%-CI der
  Differenz 0 ausschließt; sonst „kein Beleg, dass Vielfalt bei fester Menge hilft“. Teil B (wachsende Menge) bleibt
  daneben stehen.
- Teil D unverändert, Reihenfolge unverändert (nach 031, 026 und 024-DeepSeek).

