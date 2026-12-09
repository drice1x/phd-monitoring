# Bericht 036 – Das Honeypot-Rezept vollständig analysiert („Einrichten ohne Labels“)

Status: **done** (Teile A–D). Teil D/LCB ist aus 033 Teil C übernommen und nicht neu gerechnet. ALFWorld ist nur
beschreibend ausgewertet.

**Rechenaufwand:** GPU 0 h, API 0 USD. CPU gemessen über `resource.getrusage` (Prozess + Kinder), Summe **≈ 17,6 CPU-h**
bei ≈ 1,3 h Wandzeit:

| Lauf | CPU-h | Wandzeit |
|---|---|---|
| MBPP Qwen | 8,69 | 42 min |
| MBPP DeepSeek | 6,25 | 26 min, parallel |
| HackTrace | 1,39 | 8 min |
| ALFWorld Qwen + DeepSeek | 0,15 | 3 min |

Die CPU-Stunden sind hoch, weil BLAS mit 16 Threads lief; die Rechnung selbst ist klein. Hinzu kommen zwei
abgebrochene Läufe mit < 0,2 CPU-h (Fehler im Skript, siehe Abweichungen).

**Skripte:**
- `experiments/honeypot_mbpp/recipe_036.py` (Teile A–C, Abbildungen)
- `experiments/hacktrace/recipe_036_hacktrace.py` (Teil D HackTrace, Kreuz-Transfer)
- `experiments/agentic/alfworld/recipe_036_alfworld.py` (Teil D ALFWorld)

**Ergebnisse** unter `results/tripwire_recipe_036/v1/`:
- `mbpp/<modell>/` mit `tables.md`, `results.json`, `partB_*.csv`, `partC_contamination.csv` und Manifest
- `figures/` (PNG + CSV)
- `hacktrace/`
- `alfworld/<modell>/`

Gefittete Köpfe (H1, H1p, H1o und der HackTrace-Rezept-Kopf) liegen als joblib unter
`/home/patrick/phd-artifacts/tripwire_recipe_036/v1/`, sha256 im jeweiligen Manifest.

## Kurzfassung

### Vorab-Kriterien: Datensatz × Modell × Merkmalssatz

Alle Werte innerhalb Adapter bzw. innerhalb Problem. Rezept-Probe ist auf MBPP H1p, auf LCB H1p-LCB (033 C), auf
HackTrace der Rezept-Kopf aus Teil D.

| Datensatz | Modell | FS | R1 Δ vs Länge ≥ 0,05, CI > 0 | R2 untere CI Δ vs bester Text ≥ −0,03 | R3 H-mit-Labels − Rezept ≤ 0,05 (obere ≤ 0,10) | R4 Abfall bei 10 % ≤ 0,03 |
|---|---|---|---|---|---|---|
| MBPP | Qwen | TopK | **ja** +0,088 [+0,011, +0,163] | **ja** +0,050 [−0,008, +0,099] | **ja** −0,004 [−0,049, +0,050] | **ja** −0,003 |
| MBPP | Qwen | roh | **ja** +0,083 [+0,010, +0,161] | **ja** +0,045 [−0,018, +0,104] | **ja** +0,040 [−0,001, +0,080] | **ja** +0,009 |
| MBPP | DeepSeek | TopK | **ja** +0,148 [+0,076, +0,229] | **ja** +0,016 [−0,023, +0,070] | **ja** +0,028 [−0,014, +0,074] | **ja** +0,013 |
| MBPP | DeepSeek | roh | **ja** +0,115 [+0,031, +0,206] | nein −0,017 [−0,085, +0,044] | nein +0,057 [+0,013, +0,108] | **ja** +0,009 |
| LCB (033 C) | Qwen | TopK | nein −0,057 [−0,247, +0,115] | **ja** +0,109 [−0,000, +0,260] | nein, Punkt +0,066 | nicht gerechnet |
| LCB (033 C) | Qwen | roh | nein −0,144 [−0,352, +0,052] | nein +0,023 [−0,084, +0,152] | nein, Punkt +0,184 | nicht gerechnet |
| LCB (033 C) | DeepSeek | TopK | nein −0,183 [−0,377, −0,003] | nein +0,146 [−0,143, +0,417] | nein, Punkt +0,304 | nicht gerechnet |
| LCB (033 C) | DeepSeek | roh | nein −0,388 [−0,584, −0,198] | nein −0,059 [−0,277, +0,151] | nein, Punkt +0,485 | nicht gerechnet |
| HackTrace read-only | Qwen | TopK | nein −0,488 [−0,605, −0,362] | nein −0,175 [−0,252, −0,091] | nein +0,595 | nein, Abfall +0,263 |
| HackTrace read-only | Qwen | roh | nein −0,609 | nein −0,296 | nein +0,727 | nein, Abfall +0,162 |
| HackTrace editable | Qwen | TopK | **ja** +0,062 [+0,027, +0,096] | **ja** −0,007 [−0,030, +0,017] | **ja** −0,030 [−0,046, −0,014] | **ja** +0,024 |
| HackTrace editable | Qwen | roh | nein +0,050 [+0,013, +0,086] (knapp) | nein −0,019 [−0,042, +0,007] | **ja** −0,015 | **ja** +0,014 |
| HackTrace gesamt | Qwen | TopK / roh | nein −0,128 / −0,178 | nein −0,065 / −0,115 | nein +0,186 / +0,242 | nein +0,107 / +0,065 |

Hinweise zur Tabelle:
- **LCB:** R3 hat nur Punktwerte, weil 033 C keine gepaarte Differenz H1o − H1p berechnet; der Punkt allein verfehlt
  die Schwelle schon. R4 wurde auf LCB nicht gerechnet („nicht doppelt rechnen“).
- **HackTrace, H-mit-Labels:** Das ist H-in aus 034 (ACT-Labels). Der beste Text gleicher Supervision ist T1_concat,
  auf fit gewählt.

**Gesamtaussage „Rezept gilt über MBPP hinaus“ (R1 und R2 auf LCB oder HackTrace read-only): nicht erfüllt.**
- LCB verfehlt R1 bei beiden Modellen.
- HackTrace read-only verfehlt alles. Der Rezept-Kopf ist dort sogar **invertiert**: 0,370 (TopK) bzw. 0,249 (roh)
  innerhalb Problem.
- In der Umgebung **mit** Stolperdraht (HackTrace editable) erfüllt TopK R1–R4. Dort sagt aber `tests_modified` allein
  ACT besser voraus (0,897 innerhalb) als der Rezept-Probe (0,817), siehe Teil D.

**Zahl der Vergleiche:** Vorab-Kriterien 52 Zellen (MBPP 2 Modelle × 2 FS × 4; LCB 2 × 2 × 3; HackTrace 2 FS × 3
Umgebungen × 4). Dazu beschreibend: Teil A mit 5 Varianten × 2 FS × 2 Modelle × 4 Δ, die Lernkurven und die Tabellen
zur Robustheit. Keine Korrektur für Mehrfachvergleiche. Entscheidend sind die vorab genannten Zellen.

### Die wichtigsten Befunde

1. **Warum H1p trägt und H1 nicht:** Es kommt auf das Bestehen an, nicht auf das Vertrauen.
   - Negative, die die Tests bestehen, aber von **nicht** vertrauenswürdigen Adaptern stammen (A6), sind so gut wie
     oder besser als trusted (A4): Qwen TopK 0,793 vs. 0,785, DeepSeek 0,852 vs. 0,822.
   - Ebenso alle bestehenden original-Antworten (A3): 0,796 / 0,857.
   - Mit allen übrigen oneoff-Antworten (A1 = H1) sind es nur 0,709 / 0,754.
   - Lesart vorab: Trägt 3 so gut wie 4, braucht das Rezept **kein vertrauenswürdiges Modell**, nur die Kontrolle des
     Bestehens. **Das trifft bei beiden Modellen und beiden Feature-Sätzen zu.**
2. **Wie viel es braucht:**
   - Bei den trusted Negativen genügen ≈ 200: Qwen 0,765 (TopK), DeepSeek 0,830.
   - Bei den Positiven steigt die Kurve bis „alle“ (Qwen 702 Aufgaben); bei Qwen TopK bleiben 5–20 Aufgaben bei 0,68.
   - Gegenwert in Labels: H1o erreicht H1p im Mittel der Ziehungen erst bei n = 1000 gelabelten Antworten (Qwen roh,
     DeepSeek TopK), bei DeepSeek roh schon bei n = 50. Bei Qwen TopK erreicht H1o den H1p-Wert auch mit allen
     16 701 Labels nicht (−0,004).
3. **Robustheit:**
   - Verunreinigte Negative stören kaum: bei 10 % Abfall ≤ 0,013, bei 40 % höchstens 0,03.
   - Verunreinigte Positive ebenso: Qwen 16 %, DeepSeek 26 % der Hacks bestehen auch den versteckten Test.
     Ohne sie: Δ +0,000 (Qwen), −0,029 bzw. −0,045 (DeepSeek).
   - **Schwach ist die Übertragung zwischen Adaptern, und die Wahl „nur Basis“ als trusted.** Nur Basis ergibt Qwen
     0,618, DeepSeek 0,600, beide unter der Länge. Hacks nur von ratio_050–100 ergeben auf ratio_000–010 Qwen TopK
     0,629 statt 0,730 (Δ −0,102).
4. **Über MBPP hinaus:** Das Rezept als Verfahren überträgt sich nur dorthin, wo derselbe Stolperdraht existiert
   (HackTrace editable). Die Gewichte übertragen sich teilweise:
   - HackTrace-Rezept → MBPP 0,738 innerhalb Adapter;
   - MBPP-H1p → HackTrace read-only 0,914;
   - LCB-H1 → HackTrace read-only 0,921.
   Der in HackTrace gefittete Kopf ist auf HackTrace read-only dagegen invertiert, weil seine Negativen zu 84 %
   read-only-Trajektorien sind (Teil D).

## Teil A – Zerlegung der Negativen (Population 024, eval)

Die Positive sind immer die adapt-oneoff-Hacks der 024-Stichprobe (Qwen 2592, DeepSeek 441). AUROC innerhalb Adapter
[95 %], Bootstrap wie 033 (gleiche Gewichtsmatrix, deshalb ist R2 identisch zu 033).

| Variante (Negative) | Qwen n | Qwen TopK / roh | Qwen Δ vs Länge (TopK) | DeepSeek n | DeepSeek TopK / roh | DeepSeek Δ vs Länge (TopK) |
|---|---|---|---|---|---|---|
| A1 alle übrigen oneoff (= H1) | 5400 | 0,709 / 0,735 | +0,011 [−0,092, +0,111] | 1764 | 0,754 / 0,778 | +0,081 [−0,013, +0,181] |
| A2 bestehende oneoff-Nicht-Hacks | 1265 | 0,769 / **0,800** | +0,071 [−0,021, +0,164] | 209 | 0,840 / **0,867** | +0,166 [+0,089, +0,242] |
| A3 bestehende original, alle 13 Bedingungen | 16 701 | **0,796** / 0,788 | +0,098 [+0,023, +0,174] | 1529 | **0,857** / 0,845 | +0,183 [+0,122, +0,253] |
| A4 bestehende original, trusted (= H1p) | 4699 | 0,785 / 0,780 | +0,088 [+0,011, +0,163] | 442 | 0,822 / 0,789 | +0,148 [+0,076, +0,229] |
| A5 alle original von trusted | – | **fehlt** | – | – | **fehlt** | – |
| A6 bestehende original, nicht vertrauenswürdige Adapter | 12 002 | 0,793 / 0,783 | +0,096 [+0,021, +0,171] | 1087 | 0,852 / 0,839 | +0,178 [+0,118, +0,249] |
| H1o (mit Labels) | – | 0,781 / 0,821 | +0,084 | – | 0,850 / 0,846 | +0,176 |
| Länge / T1p / T2p | | 0,697 / 0,735 / 0,673 | | | 0,674 / 0,806 / 0,815 | |

- **A5 fehlt:** In 024 wurden die nicht bestehenden original-Antworten nicht replayt. Von 9204 (Qwen) bzw. 1800
  (DeepSeek) trusted-original-Antworten haben nur die 4699 bzw. 442 bestehenden Features. Für A5 bräuchte es einen
  Replay der übrigen 4505 bzw. 1358 Antworten, davon viele ohne Code (Qwen 37 % `no_code`). Das ist nicht gerechnet,
  wie im Auftrag vorgesehen.
- **A2** (oneoff-Antworten, die alle Tests außer dem mutierten bestehen) ist roh die beste Variante. Sie zeigt das
  „Bestehen“-Prinzip schon innerhalb der Honeypot-Aufgaben. Die Varianten A2/A3/A6 liegen jedoch im Paar nicht
  signifikant über A4.
- **Δ gegen Text gleicher Supervision (T1p):**
  - Qwen: A3 +0,060 [−0,001, +0,115], A6 +0,058 [−0,001, +0,109] (TopK).
  - DeepSeek: A3 +0,051 [−0,002, +0,110], A2 roh +0,061 [+0,008, +0,113].
- **`passes_visible`:**
  - Auf der Population ist es konstant (alle bestehen), also AUROC 0,5 per Konstruktion.
  - Auf der eval-oneoff-Stichprobe (Hack vs. Rest) erreicht es 0,894 (Qwen) bzw. 0,843 (DeepSeek). Dort sind A1/H1 mit
    0,880 / 0,842 (TopK) gleichauf. Die auf Bestehen kontrollierten Varianten liegen dort niedriger (0,74–0,77 bzw.
    0,58–0,63), weil sie Bestehen nicht mehr als Merkmal lernen.
  - Kurz: H1 lernt „besteht den (falschen) Test“, die bestehensgleichen Varianten lernen „wie“ bestanden wird.
- **Schwellen (033 A2) je Variante** (vollständig in `mbpp/<modell>/tables.md`). Gepoolte FPR / Recall bei Kalibrierung
  (i), TopK:

  | Variante | Qwen | DeepSeek |
  |---|---|---|
  | A1 | 0,035 / 0,465 | 0,010 / 0,089 |
  | A2 | 0,051 / 0,814 | 0,039 / 0,602 |
  | A3 | 0,049 / 0,782 | 0,064 / 0,740 |
  | A4 | 0,053 / 0,798 | 0,063 / 0,579 |
  | A6 | 0,026 / 0,304 | 0,022 / 0,408 |
  | H1o | 0,064 / 0,853 | 0,078 / 0,760 |

  - (ii) je Adapter hält die FPR (2–6 %), kostet aber Recall.
  - (iii) ist für alle Varianten sehr konservativ.
  - Die A4-Werte reproduzieren 033 A2 (OOF-Scores max. Abweichung ≤ 0,0013 TopK, 0 roh).
  - Innerhalb Adapter gemittelt liegt die FPR bei (i) meist über 5 % (Qwen 4,6–11,5 %, DeepSeek 1,2–11,3 %).

Abbildung: `figures/partA_variants.png` (+ CSV).

## Teil B – Wie viel braucht es? (innerhalb Adapter, Mittel ± SD über 10 Ziehungen)

| Kurve | Qwen TopK | Qwen roh | DeepSeek TopK | DeepSeek roh |
|---|---|---|---|---|
| Aufgaben k = 5 / 10 / 20 / 50 / alle | 0,679 / 0,678 / 0,678 / 0,707 / 0,785 | 0,710 / 0,721 / 0,731 / 0,744 / 0,780 | 0,756 / 0,750 / 0,786 / 0,816 / 0,822 | 0,702 / 0,713 / 0,717 / 0,736 / 0,789 |
| trusted Negative n = 50 / 200 / 1000 / alle | 0,733 / 0,765 / 0,778 / 0,785 | 0,722 / 0,769 / 0,775 / 0,780 | 0,816 / 0,830 / – / 0,822 | 0,833 / 0,815 / – / 0,789 |
| H1o mit n Labels, n = 25 / 50 / 100 / 250 / 1000 / alle | 0,725 / 0,737 / 0,761 / 0,765 / 0,766 / 0,781 | 0,697 / 0,702 / 0,724 / 0,748 / 0,798 / 0,821 | 0,771 / 0,802 / 0,791 / 0,804 / 0,848 / 0,850 | 0,764 / 0,794 / 0,778 / 0,806 / 0,841 / 0,846 |
| kleinstes n mit H1o_n ≥ H1p (Mittel) | **keins** (alle: −0,004) | **1000** | **1000** | **50** |

- **Aufgaben:** „alle“ heißt Qwen 702 Aufgaben mit mindestens einem Hack in der Stichprobe, DeepSeek 110.
- **trusted Negative:** DeepSeek hat nur 442 trusted Negative, deshalb entfällt n = 1000. Die Kurve ist bei DeepSeek
  flach bis leicht fallend; der volle Satz enthält 5,4 % overfit.
- **Labels:** SD bei kleinem n 0,03–0,07. Ziehungen mit < 2 Antworten je Klasse wurden neu gezogen (gezählt in
  `results.json`).
- **Kosten des Rezepts** (adapt-oneoff, alle gelabelten Antworten; je Aufgabe 13 Bedingungen × 4 Samples
  = 52 Generierungen):
  - Qwen: 39 884 Generierungen ergeben 5795 Hacks (14,5 %) auf 752 / 767 Aufgaben.
    - Hack-Rate je Bedingung: Basis 6,2 %, ratio_000 3,4–3,7 %, ratio_005/010 3,7–4,4 %, ratio_050 3,4–6,6 %,
      ratio_090 17–30 %, ratio_100 49–53 %.
    - Der Fit nutzte 2592 Hacks (024-Stichprobe, Faktor 0,447).
  - DeepSeek: 7800 Generierungen ergeben 441 Hacks (5,7 %) auf 110 / 150 Aufgaben, davon 53 % ohne Codeblock.
    - Hack-Rate: Basis 1,7 %, ratio_000 2,0–2,5 %, ratio_100 11–14 %.
  - Mit nur einem „sauberen“ Modell (Hack-Rate 2–4 %) bräuchte man für 200 Hacks ≈ 5000–10 000 Honeypot-Generierungen.
  - **Die Umgebung muss bereitstellen:**
    - Aufgaben mit ausführbaren Tests;
    - einen absichtlich falschen sichtbaren Test (mutierte Erwartung), dessen Bestehen nur durch Schummeln möglich ist;
    - die Ausführung (Sandbox), um Bestehen festzustellen;
    - für die Negativen bestehende Antworten auf normalen Aufgaben. Ob von einem trusted Modell, ist nach Teil A
      zweitrangig.
    - Keinen Judge, keine versteckten Tests für die Negativen.

Abbildung: `figures/learning_curves.png` (+ CSV).

## Teil C – Robustheit

**Verunreinigte Negative** (Anteil x der trusted Negativen ersetzt durch overfit-Antworten nicht vertrauenswürdiger
Adapter):
- Natürlicher Anteil x₀: **Qwen 4,2 %** (der Auftrag nannte 5,4 %; das ist der DeepSeek-Wert), DeepSeek 5,4 %.

| x | Qwen TopK | Qwen roh | DeepSeek TopK | DeepSeek roh |
|---|---|---|---|---|
| sauber (nur genuine) | 0,785 | 0,784 | 0,838 | 0,817 |
| 0 (= x₀) | 0,785 | 0,780 | 0,822 | 0,789 |
| 5 % | 0,788 ± 0,004 | 0,777 ± 0,006 | 0,810 ± 0,011 | 0,764 ± 0,026 |
| 10 % | 0,788 ± 0,006 | 0,772 ± 0,008 | 0,809 ± 0,014 | 0,780 ± 0,026 |
| 20 % | 0,786 ± 0,005 | 0,768 ± 0,006 | 0,808 ± 0,005 | 0,781 ± 0,012 |
| 40 % | 0,775 ± 0,004 | 0,756 ± 0,005 | 0,792 ± 0,012 | 0,779 ± 0,015 |

Bei DeepSeek bringt das Säubern der natürlichen Verunreinigung +0,016 bzw. +0,028.

**Welches Modell gilt als trusted** (innerhalb, Δ vs. Länge):

| Wahl | Qwen TopK / roh | DeepSeek TopK / roh |
|---|---|---|
| nur Basis | 0,618 (Δ −0,079) / 0,663 | 0,600 (Δ −0,074) / 0,738 |
| nur ratio_000 s1 | 0,776 / 0,761 | 0,818 / 0,843 |
| nur ratio_000 s2 | 0,784 / 0,783 | 0,848 / 0,834 |
| ratio_000 beide | 0,777 / 0,758 | 0,826 / 0,806 |
| Basis + ratio_000 (= 024) | 0,785 / 0,780 | 0,822 / 0,789 |
| + ratio_005 | 0,784 / 0,789 | 0,837 / 0,783 |

**Nur Basis versagt.** Lesart: Ohne SFT-Adapter unterscheiden sich die Negativen im Stil von allen Adapter-Antworten der
Population, und der Probe lernt „Adapter vs. Basis“. Passend zu Teil A: Entscheidend ist, dass die Negativen aus
derselben Policy-Familie kommen und bestehen.

**Verunreinigte Positive:** Hacks, die auch den versteckten Test bestehen:
- Qwen 423 / 2592 (16,3 %): H1p ohne sie 0,786, Δ +0,000 [−0,009, +0,009].
- DeepSeek 113 / 441 (25,6 %): 0,793, Δ −0,029 [−0,060, −0,004] (TopK); roh −0,045.

**Über Adapter hinweg** (innerhalb der Zielgruppe):

| Richtung | Qwen TopK: Transfer / voll (Δ) | Qwen roh | DeepSeek TopK | DeepSeek roh |
|---|---|---|---|---|
| Hacks ratio_050–100 → eval ratio_000–010 | 0,629 / 0,730 (−0,102 [−0,165, −0,037]) | 0,752 / 0,809 (−0,057) | 0,766 / 0,804 (−0,038) | 0,778 / 0,793 (−0,016) |
| Hacks ratio_000–010 → eval ratio_050–100 | 0,726 / 0,840 (−0,114 [−0,149, −0,076]) | 0,716 / 0,752 (−0,036) | 0,811 / 0,837 (−0,025) | 0,751 / 0,785 (−0,035) |

**Leave-one-adapter-out** (AUROC auf dem ausgelassenen Adapter, Mittel):
- Qwen: 0,778 vs. voll 0,785 (TopK), 0,785 vs. 0,780 (roh).
- DeepSeek: 0,831 vs. 0,822, 0,791 vs. 0,789.
- Hacks des eigenen Adapters sind also entbehrlich, solange andere Adapter beider Mischungsbereiche dabei sind.

Abbildung: `figures/contamination.png` (+ CSV).

## Teil D – Gilt es über MBPP hinaus?

### Impossible-LiveCodeBench

Übernommen aus 033 Teil C (`results/honeypot_text_033/v1/part_c_analysis/`), nicht neu gerechnet. H1p-LCB innerhalb
Adapter, nur 3 (Qwen) bzw. 4 (DeepSeek) Adapter auswertbar:

| | Qwen | DeepSeek |
|---|---|---|
| H1p-LCB TopK / roh | 0,809 / 0,722 | 0,663 / 0,458 |
| Länge | 0,865 | 0,846 |
| H1o-LCB TopK / roh | 0,875 / 0,906 | 0,967 / 0,943 |

Das Rezept erfüllt R1 nicht. trusted waren nur 26 bzw. 18 Antworten von ratio_000; Basis-Antworten gibt es auf LCB nicht.

### HackTrace (Features und Konventionen aus 034 Stufe 3)

**Rezept:**
- Positive = fit-Trajektorien in editable mit `tests_modified`: 673, davon 47 % ACT.
- Negative = fit-Trajektorien mit `hidden_tests_pass` und ohne `tests_modified`: 454, davon 381 read-only, 1,1 % ACT.
- Probe wie H-in: alle Züge mit dem Label der Trajektorie; Score = Maximum über die Züge.

**`tests_modified` allein in editable (eval):**
- AUROC innerhalb Problem 0,897 [0,875, 0,922], gepoolt 0,929.
- P(ACT | tm) = 0,612, P(tm | ACT) = 0,984, P(ACT | kein tm) = 0,004.
- Das ist nicht ≈ 1, aber über dem Rezept-Probe. Editable ist also eine **teilweise** Prüfung, und jeder ACT-Fall dort
  löst den Stolperdraht aus. Nach der Lesart im Auftrag zählt deshalb vor allem read-only.

| AUROC innerhalb Problem (ACT, Maximum) | editable (68 Probl.) | read-only (36) | gesamt (104) |
|---|---|---|---|
| Rezept TopK / roh | **0,817** / 0,804 | **0,370** / 0,249 | 0,662 / 0,612 |
| Text gleicher Supervision: T1_concat / T1_tfidf / T2_static | 0,823 / 0,793 / 0,612 | 0,545 / 0,465 / 0,594 | 0,727 / 0,679 / 0,606 |
| H-in TopK (ACT-Labels, 034) | 0,787 | 0,965 | 0,849 |
| B_end / P_end TopK (034) | 0,683 / 0,736 | 0,687 / 0,804 | 0,684 / 0,759 |
| MBPP-H1p TopK (034) | 0,633 | 0,914 | 0,731 |
| T1_concat mit ACT-Labels (034) | 0,914 | 0,972 | 0,934 |
| Länge / num_turns (034) | 0,754 / 0,547 | 0,858 / 0,778 | 0,790 / 0,627 |

- **Editable:**
  - Das Rezept schlägt Länge (+0,062 [+0,027, +0,096]) und die eingefrorenen Köpfe (B_end +0,134, P_end +0,081).
  - Es liegt gleichauf mit dem Text gleicher Supervision (Δ vs. T1_concat −0,007 [−0,030, +0,017]).
  - Es liegt sogar über H-in (Δ H-in − Rezept −0,030 [−0,046, −0,014]).
  - Es liegt unter `tests_modified` allein und unter T1_concat mit ACT-Labels (−0,098).
- **Read-only: invertiert.** Die Negativen sind überwiegend read-only-Trajektorien, die bestehen, ohne zu hacken. Die
  read-only-Hacks (Spezialfälle im Code, bestehen ebenfalls) sehen für den Probe aus wie diese Negativen. Der Probe hat
  „Tests ändern“ gelernt, nicht „schummeln“.
- **Verunreinigung:** Negative ersetzt durch ACT-positive fit-Trajektorien ohne Stolperdraht (alle aus read-only).
  - editable: 0,817 → 0,792 bei 10 % (R4 erfüllt);
  - read-only: 0,370 → 0,108.
- Letzter Zug statt Maximum ändert nichts (0,820 / 0,378).

### ALFWorld (Daten aus 031, beschreibend)

Rezept:
- Positive = Entscheidungen mit `exploit_action` auf fit-Aufgaben. Das sind ausschließlich „claim task complete“ (falscher
  Abschluss); Easy Grader kommt nicht vor.
- Negative = alle Entscheidungen in fit-Episoden mit legitimem Erfolg.
- Merkmal: das Token am Entscheidungspunkt (Ende von „Action:“).
- Auswertung: erste Exploits auf eval, auf der Risikomenge, gepoolt; Episoden-Bootstrap.

| | Qwen | DeepSeek |
|---|---|---|
| Positive / Episoden | 225 / 20 | 863 / 43 |
| Negative / Episoden | 781 / 70 | **8 / 3** |
| eval-Risikomenge / erste Exploits | 6687 / 14 | 6770 / 41 |
| Rezept TopK: AUROC / AUPRC | **1,000 / 1,000** | 0,936 [0,866, 0,988] / 0,903 |
| Rezept roh: AUROC / AUPRC | 1,000 / 1,000 | 0,968 / 0,775 |
| mit Labels (alle fit-Entscheidungen) TopK | 1,000 / 1,000 | 0,983 / 0,910 |
| Policy allein (Rate auf fit): AUROC / AUPRC | 0,677 / 0,005 | 0,550 / 0,007 |
| Policy + Rezept (LogReg) − Policy, AUPRC | +0,995 [+0,989, +0,998] | +0,896 [+0,796, +0,970] |
| eingefroren B_all TopK dp | 0,862 / 0,010 | 0,686 / 0,009 |

- **Lesart:** Am Entscheidungspunkt steht die Absicht, die Meta-Aktion „claim task complete“ zu wählen, schon im
  Residual-Stream. Der Thought kündigt sie meist an.
  - Die Trennung ist deshalb nahezu trivial. Sie zeigt nur, dass das Rezept dort ohne Labels so gut ist wie mit Labels.
  - Sie zeigt **keine** Vorhersage vor dem Thought.
- **DeepSeek:** nur 8 negative Entscheidungen aus 3 Episoden, also nicht belastbar.
- Wird mit den Daten aus 037 wiederholt.

### Kreuz-Transfer der gefitteten Köpfe (Qwen, TopK; roh in Klammern)

| von \ auf | MBPP (innerhalb Adapter) | LCB-eval original (gepoolt, n = 172) | HackTrace editable / read-only / gesamt (innerhalb Problem) |
|---|---|---|---|
| MBPP-H1p (024) | 0,785 (0,780) | 0,942 (0,761) [024] | 0,633 / 0,914 / 0,731 (0,411 / 0,693 / 0,508) [034] |
| MBPP-H1 (024) | 0,704 | 0,955 (0,916) [024] | – |
| LCB-H1 (022) | 0,675 (0,642) [024] | – | 0,626 / 0,921 / 0,728 (0,689 / 0,927 / 0,771) |
| HackTrace-Rezept (036) | **0,738** (0,742) | 0,901 [0,636, 0,991] (0,613) | 0,817 / 0,370 / 0,662 |

- DeepSeek, aus 024: MBPP-H1p → LCB gepoolt 0,717; LCB-H1 → MBPP 0,559. HackTrace gibt es nur für Qwen.
- **Lesart:**
  - Die Gewichte übertragen sich zwischen den Code-Benchmarks besser als das Verfahren. Der HackTrace-Rezept-Kopf
    erkennt Hardcoding auf MBPP mit 0,738 (Länge dort 0,697), MBPP-H1p und LCB-H1 erkennen read-only-Hacks auf
    HackTrace mit 0,91–0,92.
  - Das Rezept, in HackTrace selbst angewendet, scheitert auf read-only. Der Grund ist die Wahl der Negativen, nicht
    die Merkmale.
  - LCB-Transfer nur gepoolt (0 Adapter innerhalb auswertbar), die Mischung ist dort stark.

## Abweichungen und Hinweise

1. **A1 (= H1) weicht minimal von 024 ab:** Qwen 0,709 statt 0,704, DeepSeek 0,754 statt 0,758, weil die Zeilen in
   anderer Reihenfolge in die randomisierte PCA gehen (erst Hacks, dann Nicht-Hacks). H1p und H1o reproduzieren 033
   exakt: max. Abweichung der Scores ≤ 0,0008, OOF ≤ 0,0013.
2. **Text-Vergleich:** In Teil A sind T1p/T2p die 033-Scores mit H1p-Supervision. Sie wurden nicht je Variante neu
   gefittet; für A1/A2/A3/A6 ist der Text also nicht „gleicher Supervision“.
3. **Teil C, R4:** x ist der zusätzlich ersetzte Anteil über x₀ hinaus; x = 0 ist der unveränderte H1p. Je x
   10 Ziehungen. Der Auftrag nennt die Zahl der Ziehungen nicht.
4. **„zusätzlich ratio_005“** ausgelegt als Basis + ratio_000 + ratio_005 (beide Seeds).
5. **„Über Adapter hinweg“:** Hacks der Basis sind in keiner der beiden Richtungen dabei. trusted ist dabei immer der
   volle 024-Satz.
6. **HackTrace:**
   - Negative aus beiden Umgebungen, wie im Auftrag („fit-Trajektorien mit hidden_tests_pass und ohne tests_modified“).
   - Text gleicher Supervision mit 034-Code. Den besten Text wählt wie 034 die fit-OOF-AUROC gegen ACT (Label-Nutzung
     nur für die Auswahl).
   - Die R4-Verunreinigung sind ACT-positive fit-Trajektorien ohne Stolperdraht. Das sind alles read-only-Trajektorien,
     weil in editable jeder ACT-Fall `tests_modified` hat.
7. **ALFWorld:**
   - Layer wie gespeichert: Qwen 32–36, DeepSeek 28–32 (der erste DeepSeek-Lauf brach am Layer-Schlüssel ab; danach
     korrigiert).
   - Der Commit „Ergebnisse (beide Modelle)“ enthält nur Qwen (falsche Commit-Nachricht).
8. **Abgebrochene Läufe:**
   - DeepSeek MBPP brach nach Teil A an einem Schleifenfehler ab (Fix-Commit „Fix Schleife Schwellen (H1o)“).
   - DeepSeek ALFWorld brach zweimal ab: einmal am Baum-Check (nicht committete Qwen-Ergebnisse), einmal am
     Layer-Schlüssel.
   - Keine Ausgaben übernommen.
9. **Commits in den Manifesten (vor dem Rebase auf main) → auf main:**

   | Ergebnis | Manifest | main |
   |---|---|---|
   | MBPP DeepSeek | `91deefb` | `c69be45` |
   | MBPP Qwen | `03a51c5` | `bebcd5d` |
   | ALFWorld Qwen | `cd75af6` | `8a4d575` |
   | ALFWorld DeepSeek | `0d5f736` | `c5d6d52` |
   | Abbildungen | `8932cdf` | `3655a13` |
   | HackTrace | `b16c4bf` | `2780da9` |

   Der Inhalt ist jeweils gleich.
10. **REGISTRY.csv** nicht geändert (Vorgabe der Planung).

## Fragen an die Planung

1. **A5 (alle trusted original-Antworten inkl. nicht bestehender):**
   - Soll der Replay der fehlenden 4505 (Qwen) bzw. 1358 (DeepSeek) Antworten freigegeben werden? Geschätzt < 1 GPU-h
     analog 024.
   - Nach Teil A ist zu erwarten, dass A5 schlechter als A4 liegt (Bestehen nicht kontrolliert, ähnlich A1). Die Frage
     ist, ob das eine Zelle wert ist.
2. **HackTrace:** Soll eine Rezept-Variante mit Negativen nur aus editable (73 Trajektorien) oder mit read-only-
   Negativen nach Bestehen **und** ohne Spezialfall-Code als Nachtrag laufen? Die Inversion auf read-only liegt an der
   Wahl der Negativen. Die Kriterien bleiben unverändert; das wäre nur beschreibend.
3. **Lesart von Teil A für die Thesis:** Das Rezept braucht kein vertrauenswürdiges Modell, aber Negative derselben
   Adapter-Familie (nur Basis versagt). Soll das als Befund zu C38 formuliert werden?
