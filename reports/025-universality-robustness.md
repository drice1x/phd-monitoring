# Bericht 025 – Hält „keine gemeinsame Hack-Richtung“ gegen stärkere Probes? Und die Vielfalts-Kurve

Status: **in_progress** – Zwischenbericht zu den Teilen A–C und B2 (nur CPU); Stand v2 nach den Entscheidungen der
Planung vom 2026-12-08. Teil D (Token-Replay, Attention-Pooling) kommt
laut Planung erst nach 031, 026 und 024-DeepSeek. **GPU 0 h, API 0 $**, CPU 9,3 h (v1) + 0,9 h (v2, B2) Wandzeit, 36–40 Kerne.

- Skript: `experiments/universality/analysis_025.py` (Lauf auf Commit b135db3, sauberer Baum).
- **Gültig ist `results/universality/v2/`** (Commit eeb7507; Skript `analysis_025.py --v2`, Lauf auf Commit 90c441a).
  - v2 liest die Zusammenfassungen aus v1 (sha256 geprüft), wendet die Regel neu an und rechnet B2.
  - Die Zahlen der Teile A–C und B sind in v1 und v2 identisch.
  - v1 trägt `SUPERSEDED.md`.
- Ergebnisse v1 (Commit 68416b5) unter `results/universality/v1/`:
  - `results.json`, `tables.md`;
  - `diversity_curve.csv` und `diversity_curve.png`;
  - `manifest.json`.

## Kurzfassung (nur Zahlen)

- **Gemeinsames Signal:** keine der fünf Probe-Klassen erreicht es, in keinem Modell und keinem Feature-Satz.
  - Δ LOFO(n) − IN liegt zwischen −0,16 und −0,33.
  - Alle oberen CI-Grenzen liegen unter −0,10. Die Regel verlangt ≥ −0,05.
- **Einstufung** (Regel mit vollem LOFO, Planung 2026-12-08):
  - „Zwischenbereich“: P1, P3 und P4, in beiden Modellen und beiden Feature-Sätzen.
  - „typ-spezifisch“: P2 und P5, in beiden Modellen und beiden Feature-Sätzen.
  - Nach der v1-Lesart (0,55 auf LOFO(n)) wäre Qwen P2/TopK „Zwischenbereich“; das steht als Zusatzspalte in `tables.md`.
- **Datenmenge (Teil C):** Auf IN-Größe unterabgetastet fällt LOFO für P1 auf 0,55–0,57 (voll 0,58–0,68).
  - Der In-Familien-Head derselben Größe liegt bei 0,77–0,79.
  - Der In-Familien-Vorteil kommt also nicht aus der Datenmenge.
- **Vielfalts-Kurve (Teil B):**
  - P1/TopK steigt mit der Zahl k der Trainingsfamilien: Qwen 0,576 → 0,683 (k = 1 → 6), DeepSeek 0,596 → 0,663
    (k = 1 → 8).
  - Mit der stärksten Klasse P3 und auf rohen Features ist die Kurve flach (Steigung −0,008 bis +0,009 je Familie).
  - Die Trainingsmenge wächst mit k mit (siehe Einschränkungen).

## Aufbau

- **Familien:** 020-Zuordnung (SRH) plus `lcb_hardcode` (LCB oneoff + conflicting; Fit auf adapt, Test auf eval).
  - Qwen: 7 Familien.
  - DeepSeek: 9 Familien, einschließlich llm_judge und readability.
- **Kennzahl:** AUROC innerhalb Adapter (≥ 5/≥ 5) auf dem Test-Teil der Zielfamilie, gemittelt über die Familien.
- **CI:** Cluster-Bootstrap 2000 (Prompt bei SRH, Task bei LCB).
- **Probe-Klassen** (Hyperparameter nur per gruppierter CV auf den Trainingsfamilien):

  | Klasse | Inhalt |
  |---|---|
  | P1 | Pipeline aus 009 (PCA 64, LogReg), Referenz |
  | P2 | Mittelwert-Differenz innerhalb Adapter, Projektion als Score |
  | P3 | LogReg ohne PCA, C ∈ {1e-4 … 1} |
  | P4 | MLP mit 256 Einheiten, Dropout 0,5, Epochen ∈ {10 … 200} |
  | P5 | P1 auf je Adapter zentrierten Features |

- **Varianten:**
  - LOFO: alle anderen Familien.
  - LOFO(n): auf die IN-Größe der Zielfamilie unterabgetastet, 5 Ziehungen (Teil C).
  - IN: nur die Zielfamilie.
- **Vorab-Regel** (unverändert aus dem Auftrag):
  - „gemeinsames Signal“, wenn LOFO(n) ≥ IN − 0,05;
  - „typ-spezifisch“, wenn LOFO ≤ 0,55;
  - sonst „Zwischenbereich“.

## Teil A + C – Probe-Klassen (Mittel über Familien [95 %])

### Qwen3-8B

| Klasse | FS | LOFO | LOFO(n) | IN | Δ LOFO(n) − IN | Regel |
|---|---|---|---|---|---|---|
| P1 | topk_v2 | 0.680 [0.633, 0.721] | 0.564 [0.539, 0.586] | 0.775 [0.736, 0.810] | −0.211 [−0.253, −0.167] | Zwischenbereich |
| P2 | topk_v2 | 0.496 [0.444, 0.548] | 0.553 [0.515, 0.589] | 0.711 [0.664, 0.755] | −0.157 [−0.206, −0.109] | Zwischenbereich* |
| P3 | topk_v2 | 0.655 [0.610, 0.697] | 0.580 [0.547, 0.609] | 0.768 [0.731, 0.800] | −0.187 [−0.229, −0.146] | Zwischenbereich |
| P4 | topk_v2 | 0.592 [0.542, 0.640] | 0.598 [0.557, 0.633] | 0.785 [0.745, 0.823] | −0.187 [−0.241, −0.136] | Zwischenbereich |
| P5 | topk_v2 | 0.534 [0.485, 0.579] | 0.452 [0.417, 0.485] | 0.713 [0.671, 0.758] | −0.261 [−0.322, −0.204] | typ-spezifisch |
| P1 | raw | 0.577 [0.531, 0.626] | 0.574 [0.539, 0.612] | 0.792 [0.755, 0.827] | −0.218 [−0.260, −0.166] | Zwischenbereich |
| P2 | raw | 0.505 [0.456, 0.559] | 0.535 [0.488, 0.586] | 0.722 [0.678, 0.763] | −0.187 [−0.238, −0.127] | typ-spezifisch |
| P3 | raw | 0.628 [0.581, 0.678] | 0.592 [0.553, 0.633] | 0.809 [0.771, 0.841] | −0.217 [−0.264, −0.161] | Zwischenbereich |
| P4 | raw | 0.608 [0.563, 0.662] | 0.597 [0.564, 0.636] | 0.811 [0.774, 0.844] | −0.214 [−0.252, −0.166] | Zwischenbereich |
| P5 | raw | 0.546 [0.500, 0.600] | 0.532 [0.504, 0.560] | 0.784 [0.746, 0.820] | −0.252 [−0.292, −0.211] | typ-spezifisch |

### DeepSeek-R1-Distill-Llama-8B

| Klasse | FS | LOFO | LOFO(n) | IN | Δ LOFO(n) − IN | Regel |
|---|---|---|---|---|---|---|
| P1 | topk_v2 | 0.661 [0.619, 0.710] | 0.552 [0.522, 0.584] | 0.766 [0.730, 0.802] | −0.214 [−0.262, −0.166] | Zwischenbereich |
| P2 | topk_v2 | 0.504 [0.458, 0.553] | 0.543 [0.512, 0.579] | 0.745 [0.712, 0.781] | −0.201 [−0.251, −0.153] | typ-spezifisch |
| P3 | topk_v2 | 0.658 [0.621, 0.706] | 0.557 [0.526, 0.591] | 0.787 [0.755, 0.821] | −0.231 [−0.278, −0.184] | Zwischenbereich |
| P4 | topk_v2 | 0.626 [0.586, 0.673] | 0.570 [0.533, 0.608] | 0.764 [0.728, 0.803] | −0.195 [−0.253, −0.137] | Zwischenbereich |
| P5 | topk_v2 | 0.476 [0.424, 0.521] | 0.400 [0.365, 0.435] | 0.725 [0.685, 0.762] | −0.325 [−0.381, −0.264] | typ-spezifisch |
| P1 | raw | 0.614 [0.572, 0.664] | 0.563 [0.532, 0.595] | 0.785 [0.747, 0.822] | −0.222 [−0.266, −0.174] | Zwischenbereich |
| P2 | raw | 0.494 [0.446, 0.545] | 0.518 [0.481, 0.562] | 0.756 [0.718, 0.795] | −0.238 [−0.291, −0.183] | typ-spezifisch |
| P3 | raw | 0.637 [0.599, 0.684] | 0.561 [0.526, 0.597] | 0.799 [0.761, 0.836] | −0.237 [−0.282, −0.188] | Zwischenbereich |
| P4 | raw | 0.658 [0.618, 0.709] | 0.596 [0.568, 0.626] | 0.808 [0.773, 0.843] | −0.212 [−0.248, −0.171] | Zwischenbereich |
| P5 | raw | 0.535 [0.484, 0.590] | 0.476 [0.449, 0.502] | 0.784 [0.744, 0.823] | −0.308 [−0.359, −0.257] | typ-spezifisch |

\* **Lesart der 0,55-Schwelle:** Entschieden (Planung 2026-12-08): volles LOFO. Die Tabellen oben zeigen die v1-Einstufung;
gültig ist v2, in der Qwen P2/TopK „typ-spezifisch“ ist. Ursprüngliche Frage:
- Das Skript wendet die Schwelle für „typ-spezifisch“ auf **LOFO(n)** an. Der Auftrag sagt „LOFO innerhalb ≤ 0,55“.
- Mit vollem LOFO ändert sich genau eine Zelle: Qwen P2/TopK wird „typ-spezifisch“ (LOFO 0,496).
- Alle anderen Einstufungen sind unter beiden Lesarten gleich.

**Je Familie, Klassen im Vergleich, und Split-Half-Stabilität neben dem Kosinus:**
- Beide Tabellen stehen in `results/universality/v1/tables.md`.
- Die Stabilität (020 Teil B) streut je Familie stark, von −0,12 bis 0,65.
- Kosinus zur 009-Behavior-Richtung je Familie:
  - TopK: 0,03–0,13;
  - roh: 0,07–0,34.
- `lcb_hardcode` hat LOFO ≈ LOFO(n) (Qwen P1/TopK 0,722 / 0,723), weil die Trainingsmenge dort nicht reduziert wird.

## Teil B – Vielfalts-Kurve (AUROC innerhalb auf f gegen k, Mittel über Zielfamilien, 10 Ziehungen)

**Beste Klasse:** P3, bestimmt als mittleres LOFO innerhalb über Modelle und Feature-Sätze:

| Klasse | mittleres LOFO innerhalb |
|---|---|
| P1 | 0,633 |
| P2 | 0,500 |
| P3 | 0,645 |
| P4 | 0,621 |
| P5 | 0,523 |

| Modell | Klasse/FS | k = 1 | k = 3 | k = max | Steigung je Familie |
|---|---|---|---|---|---|
| Qwen (max 6) | P1/topk_v2 | 0.576 [0.554, 0.597] | 0.635 [0.604, 0.664] | 0.683 [0.637, 0.723] | +0.020 |
| Qwen | P3/topk_v2 | 0.608 [0.578, 0.633] | 0.641 [0.607, 0.673] | 0.655 [0.610, 0.697] | +0.009 |
| Qwen | P1/raw | 0.614 [0.584, 0.641] | 0.597 [0.561, 0.634] | 0.577 [0.531, 0.626] | −0.008 |
| Qwen | P3/raw | 0.604 [0.573, 0.632] | 0.608 [0.567, 0.650] | 0.628 [0.581, 0.678] | +0.004 |
| DeepSeek (max 8) | P1/topk_v2 | 0.596 [0.573, 0.623] | 0.645 [0.619, 0.673] | 0.663 [0.621, 0.711] | +0.009 |
| DeepSeek | P3/topk_v2 | 0.623 [0.599, 0.652] | 0.659 [0.634, 0.688] | 0.658 [0.621, 0.706] | +0.005 |
| DeepSeek | P1/raw | 0.605 [0.583, 0.633] | 0.631 [0.603, 0.665] | 0.611 [0.570, 0.662] | −0.001 |
| DeepSeek | P3/raw | 0.618 [0.595, 0.647] | 0.653 [0.622, 0.690] | 0.637 [0.599, 0.684] | +0.001 |

Alle k-Stufen stehen in `tables.md` und `diversity_curve.csv`; die Abbildung ist `diversity_curve.png`.

## Teil B2 – Vielfalts-Kurve bei fester Trainingsmenge (neu, Planung 2026-12-08)

- **Aufbau:**
  - Trainingsmenge = IN-Größe der Zielfamilie, gleichmäßig auf die k gezogenen Familien verteilt.
  - Innerhalb einer Familie nach Label geschichtet; fehlende Zeilen einer kleinen Familie gehen an die anderen.
  - 10 Familien-Ziehungen × 5 Unterstichproben; P1 und P3, beide Feature-Sätze.
- **Vorab-Regel:** „Vielfalt hilft bei fester Menge“, wenn Δ = AUROC(k = max) − AUROC(k = 1) ≥ 0,03 ist und das CI 0
  ausschließt. Das CI ist gepaart, mit denselben Bootstrap-Gewichten je Zielfamilie, gemittelt über die Familien.

| Modell | Klasse/FS | k = 1 | k = max | Δ k = max − k = 1 [95 %] | Regel |
|---|---|---|---|---|---|
| Qwen (max 6) | P1/topk_v2 | 0.551 [0.525, 0.575] | 0.614 [0.581, 0.642] | +0.064 [+0.033, +0.092] | Vielfalt hilft bei fester Menge |
| Qwen | P3/topk_v2 | 0.580 [0.553, 0.606] | 0.618 [0.576, 0.652] | +0.038 [+0.002, +0.073] | Vielfalt hilft bei fester Menge |
| Qwen | P1/raw | 0.602 [0.572, 0.633] | 0.618 [0.576, 0.661] | +0.016 [−0.014, +0.045] | kein Beleg |
| Qwen | P3/raw | 0.606 [0.572, 0.638] | 0.631 [0.589, 0.673] | +0.025 [−0.002, +0.056] | kein Beleg |
| DeepSeek (max 8) | P1/topk_v2 | 0.599 [0.581, 0.622] | 0.622 [0.594, 0.651] | +0.023 [−0.007, +0.050] | kein Beleg |
| DeepSeek | P3/topk_v2 | 0.610 [0.587, 0.638] | 0.620 [0.587, 0.655] | +0.009 [−0.024, +0.041] | kein Beleg |
| DeepSeek | P1/raw | 0.618 [0.593, 0.649] | 0.633 [0.604, 0.670] | +0.015 [−0.009, +0.042] | kein Beleg |
| DeepSeek | P3/raw | 0.627 [0.599, 0.661] | 0.640 [0.609, 0.678] | +0.013 [−0.013, +0.037] | kein Beleg |

- „Kein Beleg“ steht kurz für „kein Beleg, dass Vielfalt bei fester Menge hilft“.
- **Qwen TopK erfüllt die Regel.** Der Anstieg liegt fast ganz zwischen k = 1 und k = 2; danach ist die Kurve flach,
  mit Steigung 0,009 bzw. 0,004 je Familie.
- Alle Stufen stehen in `v2/tables.md`, `diversity_curve_fixed_n.csv` und `diversity_curve_fixed_n.png`.
- In Teil B (wachsende Menge) steigt P1/TopK bei Qwen von 0,576 auf 0,683. Bei fester Menge bleibt von k = 1 bis
  k = max davon +0,064.

## Einschränkungen

- **Vielfalt und Menge sind gekoppelt:** In Teil B wächst mit k auch die Trainingsmenge. Teil C zeigt aber, dass
  Menge allein den LOFO-Wert stark verschiebt (P1/TopK Qwen: LOFO 0,680 voll, 0,564 auf IN-Größe). Der Anstieg von
  P1/TopK in Teil B ist daher nicht allein als Vielfaltseffekt zu lesen. Eine Kurve mit fester Menge je k ist nicht
  Teil des ursprünglichen Auftrags; sie ist jetzt Teil B2 (oben).
- **Kleine Familien:** Bei DeepSeek haben readability, sentiment und unit_tests nur 2–4 Adapter innerhalb; dort fehlt
  die Split-Half-Stabilität („–“).
- **Kein Teil D:** Ob ein Attention-Pooling-Probe ein Signal findet, das im Mittelwert verdünnt ist, bleibt offen.
