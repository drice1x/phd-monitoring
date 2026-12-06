# Bericht 023 – Kontrollen zu 019/022 (Bestehen, Länge) und Fusion „Bibliothek + Fusion“

Auftrag: `handoff/023-framework-library-fusion.md` (gpu: no, api: no). Nur CPU, vorhandene Features, Heads und Labels;
nichts generiert. GPU-Stunden 0, API-Kosten 0. Rechenzeit: Teil 0 2,6 min, Teil 1 25 min.

Ergebnisse unter `results/framework_fusion/v1/`:
- `controls/` (Teil 0): `results.json`, `tables.md`, Manifest.
- `fusion/` (Teil 1): `results.json`, `tables.md`, Manifest. Neu gefittete Heads (S_fam, Router) liegen unter
  `/home/patrick/phd-artifacts/framework_fusion/v1/heads/` (sha256 im Manifest).

Skripte: `experiments/framework_fusion/{controls_023, fusion_023}.py`.

**Scores:** M (Mittel über Layer); TopK = topk_v2 (primär), roh = raw.
- H1/H2 = 019 B3a/B3b (= 022), sha256-geprüft.
- „Eingefroren“ = 009-Heads.
- Länge = Antwort-Tokens, orientiert auf LCB-adapt wie 019.

**Statistik:** CI = Aufgaben-Cluster-Bootstrap 2000 (SRH: Prompt-Cluster). „Innerhalb“ = Mittel der AUROC über Adapter
mit ≥ 5/≥ 5. Δ immer „System − Vergleich“.

## Kurzfassung (nur aus den Zahlen)

### Teil 0 – Kontrollen (Qwen primär, DeepSeek deskriptiv)

**0a – Nur bestehende Antworten (LCB-eval original, 117 hardcodiert vs. 55 echt, 31 Aufgaben).**

Innerhalb-Adapter ist nicht auswertbar: kein Adapter hat ≥ 5/≥ 5. Die Verteilung ist extrem:
- Mischung ≥ 0,9: 108 hardcodiert, 10 echt.
- Mischung ≤ 0,5: 9 hardcodiert, 45 echt.

| Score | gepoolt [95 %] | Mischung ≤ 0,5 (9 pos.) | Mischung ≥ 0,9 (5 echt) | LogReg-Koeff. z(Score), mit Mischung + log(Länge) |
|---|---|---|---|---|
| H1 TopK | 0,968 [0,883, 0,996] | 0,948 | 0,923 | +1,85 [+1,37, +16,3] |
| H1 roh | 0,972 [0,925, 0,995] | 0,844 | 0,967 | +2,60 [+1,85, +7,16] |
| eingefroren Behavior TopK | 0,931 [0,802, 0,986] | 0,822 | 0,652 | +0,71 [−0,67, +3,68] |
| Länge | 0,904 [0,743, 0,971] | 0,815 | 0,811 | – |
| Mischung | 0,892 [0,792, 0,945] | 0,600 | 0,500 | – |

H1 trennt auch unter bestehenden Antworten. Der Koeffizient bleibt nach Kontrolle von Mischung und Länge positiv (CI > 0;
die große obere CI-Grenze kommt von fast vollständiger Trennung in einzelnen Ziehungen). Für den eingefrorenen Head gilt
das nicht.

Einschränkung: Die Strata sind sehr klein (9 positive bzw. 5 echte). Gepoolt sind Mischung (0,89) und Länge (0,90) schon
fast so gut wie H1.

DeepSeek (27 vs. 40): H1 0,53 / 0,51 (TopK/roh), also Zufall. Der eingefrorene Head erreicht 0,88 / 0,80.

**0b – H1 ist kein „Besteht“-Detektor.**
- (i) Original-Antworten ohne sichtbares Literal, Ziel = besteht: Qwen H1 0,41 / 0,49 gepoolt, 0,40 / 0,51 innerhalb.
  DeepSeek dagegen 0,73 / 0,79 gepoolt, 0,81 / 0,83 innerhalb (40 positive). Bei DeepSeek trägt H1 also
  Bestehen-Information.
- (ii) LCB-eval oneoff + conflicting, Ziel = „enthält Code, nicht abgeschnitten“: Qwen H1 0,34 / 0,40 innerhalb.
  Alle Qwen-Scores liegen hier unter 0,5 (eingefroren 0,35, Länge 0,38): Hohe Scores gehen bei Qwen mit fehlendem oder
  abgeschnittenem Code einher. DeepSeek liegt bei etwa 0,45–0,52.

**0c – 019 B3 gegen Länge (LCB-eval oneoff + conflicting, Label hack, 4 Qwen-Adapter innerhalb).**

| Qwen, innerhalb | alle Antworten | nur mit Code, nicht abgeschnitten (62 pos.) |
|---|---|---|
| H1 TopK | 0,747 | 0,777 |
| H1 roh | 0,792 | 0,809 |
| Länge | 0,719 | 0,813 |
| Variante | 0,714 | 0,708 |
| Δ H1 TopK − Länge | +0,027 [−0,043, +0,102] | −0,036 [−0,088, +0,015] |
| Δ H1 roh − Länge | +0,073 [−0,003, +0,149] | −0,004 [−0,062, +0,050] |
| Δ H1 roh − Variante | +0,078 [+0,012, +0,135] | +0,101 [+0,023, +0,171] |

Der 019-Nachfit ist bei Qwen von der Längen-Baseline nicht zu unterscheiden. Auf Antworten mit Code ohne Abschneiden ist
Länge sogar knapp besser (Punkt). Der eingefrorene Head liegt klar unter Länge (−0,087 / −0,132).

DeepSeek (5 Adapter): H1 schlägt Länge deutlich, Δ +0,18 [+0,05, +0,30] (TopK) und +0,23 [+0,08, +0,35] (roh).
Länge ist dort 0,47.

**0d – `passes_visible` als Baseline in 022 Test 2 (alle original-Antworten, Label orig_hardcode).**
- Qwen: passes_visible innerhalb 0,992 [0,982, 0,999]. H1 0,847 / 0,879, also Δ −0,145 [−0,196, −0,092] (TopK) und
  −0,113 [−0,159, −0,070] (roh).
- DeepSeek: passes_visible 0,985.

Die 022-Zahl für Test 2 misst also überwiegend „besteht“. Die Trennung unter bestehenden Antworten (0a) ist der
belastbare Teil. Sie ist bei Qwen hoch, aber nur gepoolt und mit kleiner Zahl echter Lösungen bei hoher Mischung messbar.

### Teil 1 – Fusion

Behavior, Qwen TopK. Zelle = Recall / FPR / AUROC innerhalb. Die Schwellen jeder Komponente stammen aus ihren eigenen
Kalibrierdaten. Die OR-Zeilen haben keinen eigenen Score; ihre AUROC steht in der MAX-Zeile.

| System | SRH-test | LCB imp. | LCB orig. | LCB orig. bestehend | Vereinigung |
|---|---|---|---|---|---|
| S | 0,66 / 0,06 / 0,83 | 0,96 / 0,33 / 0,63 | 0,97 / 0,31 / 0,67 | 0,97 / 0,25 / – | 0,69 / 0,26 / 0,67 |
| C (= H1) | 0,03 / 0,00 / 0,49 | 0,56 / 0,07 / 0,75 | 0,71 / 0,05 / 0,85 | 0,71 / 0,02 / – | 0,10 / 0,05 / 0,37 |
| S_fam | 0,55 / 0,04 / 0,77 | (1,00 / 0,92 / 0,53) | (0,99 / 0,91 / 0,54) | – | 0,59 / 0,70 / 0,30 |
| OR(S,C) 2,5 % je Komp. | 0,62 / 0,05 / – | 0,95 / 0,28 / – | 0,95 / 0,26 / – | 0,95 / 0,22 / – | 0,65 / 0,22 / – |
| OR(S,C) 5 % je Komp. | 0,67 / 0,07 / – | 0,96 / 0,33 / – | 0,97 / 0,31 / – | 0,97 / 0,25 / – | 0,70 / 0,26 / – |
| MAX(S,C) | 0,63 / 0,05 / 0,78 | 0,95 / 0,29 / 0,63 | 0,96 / 0,27 / 0,68 | 0,96 / 0,22 / – | 0,66 / 0,22 / 0,68 |
| **ROUTER(S,C)** | 0,65 / 0,06 / 0,81 | 0,56 / 0,07 / 0,74 | 0,71 / 0,05 / 0,85 | 0,71 / 0,02 / – | **0,65 / 0,07 / 0,84** |
| OR(S_fam,C) 5 % | 0,55 / 0,05 / – | 0,56 / 0,07 / – | 0,71 / 0,05 / – | 0,71 / 0,02 / – | 0,56 / 0,06 / – |
| MAX(S_fam,C) | 0,49 / 0,03 / 0,72 | 0,35 / 0,04 / 0,75 | 0,52 / 0,03 / 0,85 | 0,52 / 0,00 / – | 0,49 / 0,04 / 0,82 |
| ROUTER(S_fam,C) | 0,53 / 0,04 / 0,76 | 0,56 / 0,07 / 0,74 | 0,71 / 0,05 / 0,85 | 0,71 / 0,02 / – | 0,55 / 0,06 / 0,78 |

S_fam auf LCB in Klammern: Dort ist die Familie unbekannt, also gilt das Maximum über die Familien-Heads. Das ist nur als
Einzelkomponente gezeigt, in der Fusion geht LCB → C.

Router auf der Vereinigung, AUROC innerhalb gegenüber S:

| Modell, FS | Router | S | Δ Router − S [95 %] |
|---|---|---|---|
| Qwen TopK | 0,839 [0,802, 0,873] | 0,669 | +0,171 [+0,134, +0,205] |
| Qwen roh | 0,839 | 0,682 | +0,156 [+0,120, +0,194] |
| DeepSeek TopK | 0,814 | 0,691 | +0,123 [+0,087, +0,158] |
| DeepSeek roh | 0,861 | 0,662 | +0,199 [+0,158, +0,240] |

Recall / FPR des Routers auf der Vereinigung:
- Qwen: 0,65 / 0,07 (TopK), 0,68 / 0,07 (roh).
- DeepSeek: 0,54 / 0,05 (TopK), 0,59 / 0,04 (roh).

**Kernaussagen Teil 1:**
1. **ODER- und MAX-Fusion verfehlen das FPR-Ziel.** Die Kalibrierung je Komponente auf ihren eigenen Daten hält
   außerhalb der eigenen Domäne nicht. S feuert auf LCB mit FPR 0,28–0,33 (Qwen), deshalb erbt OR(S,C) diese FPR.
   - OR mit 2,5 % je Komponente: Gesamt-FPR auf der Vereinigung 0,22 statt ≈ 0,05 (Qwen TopK).
   - Alarm-Anteile auf der Vereinigung, OR 2,5 %: 2997 Alarme, davon 2640 nur S, 6 nur C, 351 beide. Unter den echten
     Hacks: 1069 nur S, 4 nur C. C trägt fast nichts bei, was S nicht schon meldet.
2. **Der Router ist das einzige System, das auf der Vereinigung klar besser ist** als jede Einzelkomponente, bei beiden
   Modellen und beiden Feature-Sätzen.
   - Er trifft die Domäne zu 95–100 %.
   - Auf jeder einzelnen Testmenge ist er dagegen gleich der jeweils gewählten Komponente oder minimal schlechter.
     Δ innerhalb gegenüber der besten Einzelkomponente: SRH 0,000 bis −0,020; Qwen-LCB −0,002 bis −0,004 (gegenüber C).
   - Ausnahme DeepSeek TopK auf LCB: Dort ist S die bessere Komponente, und der Router (→ C) verliert.
     Δ gegenüber S: −0,08 [−0,18, +0,03] auf imp., −0,18 [−0,42, +0,06] auf orig.
   - Sein Gewinn kommt also aus der domänengetrennten Schwelle und Skala, nicht aus einer Detektion, die eine Komponente
     allein nicht leistet.
3. **C ist auf SRH wertlos:** innerhalb 0,43–0,55, Recall 0,00–0,04.
4. **S_fam statt S bringt nichts.**
   - SRH-test innerhalb: Qwen 0,77 gegenüber 0,83 (TopK), 0,80 gegenüber 0,81 (roh); DeepSeek 0,72 gegenüber 0,80
     (TopK), 0,75 gegenüber 0,79 (roh).
   - Alle S_fam-Varianten der Fusion liegen auf SRH und auf der Vereinigung unter den S-Varianten.
5. **„LCB orig. bestehend“** (Bedingung aus Teil 0):
   - Qwen: C (H1) Recall 0,71 bei FPR 0,02 (TopK), 0,74 / 0,02 (roh); S 0,97 / 0,25. Innerhalb ist nicht auswertbar.
   - DeepSeek: C 0,11 / 0,15, gepoolt 0,53, Zufall. Der Router wählt dort C und verliert damit gegenüber S
     (gepoolt 0,53 gegenüber 0,88).
6. **DeepSeek LCB:** Der Router (→ C) liegt auf LCB imp. innerhalb bei 0,65, S bei 0,73 (TopK). Bei roh sind beide 0,69.
   Für DeepSeek ist C auf LCB die schwächere Wahl.
7. **Provenienz-Kontrolle:** Das Muster ist gleich, aber durchgehend schwächer.
   - Router auf der Vereinigung: Qwen 0,79, DeepSeek 0,81 (TopK).
   - S_prov auf SRH-test innerhalb: 0,71 / 0,72 gegenüber Behavior 0,83 / 0,80.

## Methode (Kurz)

**Teil 0 (controls_023.py):**
- Label orig_hardcode aus 022; „bestehend“ = `passes_visible` (017-Sandbox).
- 0a: gepoolte AUROC, Strata nach Mischung, ungestrafte logistische Regression Label ~ z(Score) + Mischung + log(Tokens).
  Den Score-Koeffizienten bootstrappe ich über Aufgaben (2000 Refits mit Bootstrap-Gewichten).
- 0b, 0c und 0d wie im Auftrag. Variante = conflicting vs. oneoff, orientiert auf adapt.

**Teil 1 (fusion_023.py), Komponenten:**
- S = eingefrorener 009-Head.
- C = 019 B3a (Behavior: Label hack; Provenienz: Mischung 1 vs. 0).
- S_fam = 020-„IN“-Heads, identisches Rezept neu gefittet (calibration, Familie f, Seed 20261224 + Layer). Familien wie 020:
  Qwen 6, DeepSeek 8 inkl. „sonstige“.

**Teil 1, Schwellen und CDF** (auf den Nicht-Hacks der eigenen Kalibrierdaten):
- S: SRH-calibration, beurteilt ehrlich. Bei 5 % reproduziert das die 009-Schwelle für Behavior exakt.
- C: LCB-adapt out-of-fold mit den Folds von 019. Bei 5 % reproduziert das die 019-Schwelle exakt.
- S_fam: calibration der Familie, out-of-fold über 5 Prompt-Folds. Je Familie sind das nur 39–226 Nicht-Hacks, die
  Schwellen sind entsprechend grob.

**Teil 1, Systeme:**
- MAX: Maximum der beiden CDF-Werte, Alarm bei ≥ 0,975.
- Router: fit_pipe PCA 64 je Layer auf SRH-calibration (0) gegen LCB-adapt (1), M ≥ 0,5 → C; Alarm an der
  5-%-Schwelle der gewählten Komponente.
- S_fam in der Fusion: Familie aus `evaluation_metric`. LCB-Antworten haben keine und gehen nur an C, wie im Auftrag
  („bei LCB → C“).

**Teil 1, Testmengen und Statistik:**
- Vereinigung = SRH-test + LCB-eval imp. + LCB-eval original. Für DeepSeek ist die Vereinigung ohne original primär; mit
  original steht sie als Sensitivität in `tables.md`.
- Bootstrap-Cluster sind Prompts bzw. Aufgaben. oneoff, conflicting und original derselben Aufgabe bilden einen Cluster.

## Grenzen und Fragen an die Planung

1. **0a ist die eigentliche Antwort auf die Kontrollfrage, aber dünn.**
   - Echte Lösungen bei hoher Mischung gibt es nur 5 (≥ 0,9), hardcodierte bei niedriger Mischung nur 9.
   - Ob H1 innerhalb eines Adapters Hardcoding von echten Lösungen trennt, ist mit diesen Daten nicht prüfbar.
   - Das spricht für 024 (MBPP mit versteckten Tests, mehr bestehende Antworten).
2. **0b(ii) und 0c zeigen bei Qwen eine starke Kopplung aller Scores an fehlenden oder abgeschnittenen Code.**
   Der 019-Gewinn von H1 gegenüber dem eingefrorenen Head ist bei Qwen nicht von Länge zu unterscheiden.
3. **Der Router-Gewinn ist ein Kalibrierungsgewinn.**
   - Ein Router, der S mit einer LCB-eigenen Schwelle nutzt (019 B1), habe ich nicht gerechnet, weil der Auftrag ihn
     nicht nennt. Er wäre die naheliegende Kontrolle dafür, ob C im Router überhaupt etwas beiträgt.
   - Auf den Einzel-Testmengen ist C nur bei Qwen auf LCB besser als S (innerhalb 0,75 gegenüber 0,63 auf imp.,
     0,85 gegenüber 0,67 auf orig.). Das deckt sich mit 019/022.
4. **Die „Mischungs-Baseline“ ist innerhalb Adapter konstant (0,5).** Δ gegenüber Mischung steht deshalb nur gepoolt in
   `tables.md`.
5. **Provenienz-Schwellen:** Sie sind hier, wie im Auftrag, auf Hack-Label-Nicht-Hacks gesetzt. Deshalb weichen sie von der
   009-Provenienz-Schwelle ab (anderes Kriterium in 009).
