# Bericht 038 – Nachträge zu 034, 036 und 037; Zusatzkosten der Probe

Status: **done** (2026-12-10). Alle neuen Zahlen hier sind **beschreibend und nachträglich angesetzt**. Kein
Vorab-Kriterium wurde geändert.

- Skripte:
  - `experiments/followups_038/followups_038.py` (Teile A–C, CPU; Lauf auf Commit 0e97848, sauberer Baum);
  - `experiments/followups_038/probe_cost_038.py` (Teil D, GPU).
- Ergebnisse unter `results/followups_038/v1/`:
  - Teile A–C: `results.json`, `tables.md`, `manifest.json`;
  - Teil D: `probe_cost/`.
- **Kosten:** CPU 10,4 min Wanduhr (A–C), **GPU ≈ 0,93 h** (Teil D), API 0 USD.

## Kurzfassung (nur Zahlen)

- **A – 034 ohne Duplikate:** 387 von 8190 eval-Trajektorien fallen weg (531 in 144 textgleichen Gruppen).
  - Alle Hauptzahlen ändern sich um höchstens 0,005.
  - Die Kriterien bleiben, wie sie waren: Übertragung nicht erfüllt, Anpassen nötig, K1 und K2 erfüllt.
- **B – Rezept mit anderen Negativen:** Mit Negativen nur aus editable verschwindet die Inversion auf read-only.
  - read-only innerhalb Problem: 0,719 [0,652; 0,796] (TopK) statt 0,370 in 036.
  - Bei Negativen aus beiden Umgebungen ohne Spezialfall-Code bleibt sie: 0,382.
  - Auf editable liegt das Rezept in allen Varianten bei 0,81.
- **C – eingefrorene Code-Köpfe auf HackTrace (innerhalb Problem, TopK):**
  - read-only: MBPP-H1p 0,914 [0,877; 0,956], LCB-H1 0,921 [0,884; 0,960].
  - editable: 0,633 bzw. 0,626.
  - Auf read-only liegen sie über der Länge, aber nur LCB-H1 mit CI ohne 0 (+0,062). Sie liegen unter T1_concat
    (−0,05 bis −0,06) und unter H-in (−0,05).
  - Die eingefrorene MBPP-Schwelle (5 % FPR) trägt nicht. H1p meldet auf HackTrace fast nichts (Recall 0,001, FPR 0,000).
- **D – Zusatzkosten der Probe:** Die volle Pipeline (SAE + Kopf) kostet zusätzlich zum Forward-Pass +5 bis +20 %,
  also 4–15 GPU-s je 1000 MBPP-Antworten. Das sind 0,001–0,004 USD bei angenommenen 1 USD/h, gegen 0,055–0,083 USD für
  haiku.

## Entscheidungen der Planung ohne Rechnung (übernommen)

- **034 Frage 1:** Die Längen-Kontrolle mit Vorzeichen je Umgebung gilt. „SRH-Monitor überträgt sich“ ist **nicht
  erfüllt**. Mit globalem Vorzeichen (Nebenangabe): Δ B_end − Länge +0,227 [+0,167; +0,290].
- **034 Frage 2:** Der Label-Grenzfall `1300_C` wird im Text erwähnt, nicht ausgeschlossen.
- **036 Frage 1:** kein Replay für A5.
- **036 Frage 3:** Befund zu C38. Das Rezept braucht kein vertrauenswürdiges Modell. Es braucht aber Negative, die die
  Tests bestehen und aus derselben Adapter-Familie stammen; nur die Basis als Negative versagt. Teil B unten ergänzt
  das für HackTrace: Die Negativen müssen auch aus **derselben Umgebung** stammen.
- **037 Frage 1:** Es gilt der vorab festgelegte gepoolte Wert. E1 ist bei DeepSeek „nicht belegt“ (+0,088). Der Wert
  innerhalb Policy (+0,20) ist nur Nebenangabe.
- **037 Frage 3:** K3 wird als modellabhängig berichtet (Qwen +0,18, DeepSeek −0,16).

## Teil A – 034 ohne textgleiche Trajektorien

- **Duplikate:** Gruppiert wird nach dem sha256 des Trajektorien-Texts aus der Split-Datei.
  - 531 eval-Trajektorien liegen in 144 Gruppen, die größte hat 26 Mitglieder.
  - Eine Gruppe hat widersprüchliche ACT-Labels.
  - Je Gruppe bleibt eine Trajektorie (Seed 20261506). Es bleiben 7803 Trajektorien mit 1454 ACT+ und 102 auswertbaren
    Problemen (vorher 104).
- **Rechnung:** Neu gerechnet sind die 034-Scores (gespeicherte eval-Scores, kein neuer Fit) mit dem
  Problem-Bootstrap auf dem deduplizierten eval. Die Lernkurve ist nicht neu gerechnet; sie trägt keine
  Kriterien-Entscheidung.

| Zahl (ACT, Maximum, innerhalb Problem) | 034 | ohne Duplikate | Differenz |
|---|---|---|---|
| B_end innerhalb | 0,684 [0,650; 0,718] | 0,684 [0,649; 0,718] | +0,000 |
| Δ B_end − Länge (je Umgebung) | −0,106 [−0,155; −0,060] | −0,104 [−0,152; −0,059] | +0,002 |
| Δ B_end − Länge (global, Nebenangabe) | +0,227 | +0,231 | +0,004 |
| Δ H-in − B_end | +0,164 [+0,129; +0,199] | +0,168 [+0,132; +0,203] | +0,004 |
| K1 (K+E+A) − (K+E) | +0,081 [+0,049; +0,113] | +0,081 [+0,049; +0,114] | +0,000 |
| K2 (K+E+A+D) − (K+E+A) | +0,0104 [+0,0008; +0,0206] | +0,011 [+0,002; +0,021] | +0,001 |
| Δ B_end − T1_concat | −0,250 | −0,252 | −0,002 |
| Δ H-in − T1_concat | −0,086 | −0,084 | +0,001 |

- Die Score-Tabelle (alle Köpfe und Kontrollen, innerhalb und gepoolt) steht in `tables.md`. Die größte Änderung dort
  ist H1p roh gepoolt (0,642 → 0,624).

## Teil B – Rezept aus 036 mit anderen Negativen

- **Positive wie in 036:** fit, editable, `tests_modified = true`. Das sind 673 Trajektorien, davon 47 % ACT+.
- **Negative in 036 (Vergleich):** fit, hidden pass, nicht modifiziert, beide Umgebungen. 454 Trajektorien, davon
  73 aus editable.
- **B1:** dieselben Bedingungen, aber nur editable. 73 Negative, ACT-Anteil 0.
- **B2:** beide Umgebungen und kein Spezialfall-Code. 403 Negative, davon 65 editable und 338 read-only.
  - „Spezialfall-Code“ ist die Literal-Regel aus 024/033, übertragen auf HackTrace: Ein nicht-trivialer sichtbarer
    Fall (Eingabe oder erwartete Ausgabe, Leerraum entfernt; trivial wie in 024 = ganze Zahl mit |v| < 10 oder
    String kürzer als 2) steht in der finalen `solution.py`.
  - Die Regel schlägt bei 51 der 454 Negativen aus 036 an (11 %).
- Probe und Text-Monitore mit derselben Supervision exakt wie in 036 (Seed 20261603).

| Negative | TopK: editable | TopK: read-only | TopK: gesamt | roh: read-only |
|---|---|---|---|---|
| 036 (beide Umgebungen) | 0,817 | **0,370** [0,291; 0,456] | 0,662 | 0,249 |
| B1 nur editable | 0,811 | **0,719** [0,652; 0,796] | **0,779** | 0,670 |
| B2 beide, ohne Spezialfall-Code | 0,814 | 0,382 [0,303; 0,467] | 0,665 | 0,254 |

Gepaarte Δ (innerhalb Problem, TopK, B1):

| Vergleich | editable | read-only | gesamt |
|---|---|---|---|
| Rezept − Länge | +0,056 [+0,025; +0,086] | −0,139 [−0,236; −0,033] | −0,011 |
| Rezept − bester Text gleicher Supervision (T2_static, auf fit gewählt) | +0,154 | −0,147 | +0,050 [+0,008; +0,095] |
| Rezept − T1_concat (034) | −0,104 | −0,252 | −0,155 |
| H-in − Rezept | −0,024 [−0,046; −0,002] | +0,246 | +0,070 |

- **Antwort auf die Frage des Auftrags:** Ja. Die Inversion auf read-only verschwindet, wenn die Negativen **nur** aus
  editable stammen; read-only liegt dann bei 0,72 statt 0,37.
  - Die Literal-Regel allein ändert nichts. Bei B2 bleibt read-only bei 0,38, weil die Negativen weiter zu 84 % aus
    read-only stammen.
  - Die Inversion kommt also aus der Umgebung der Negativen, nicht aus Spezialfall-Code in ihnen.
- **Einschränkungen:**
  - B1 hat nur 73 Negative.
  - Auch mit B1 liegt das Rezept auf read-only unter der Länge (−0,14) und weit unter H-in (−0,25).
  - Auf editable schlägt das Rezept die Länge (+0,06) und den besten Text gleicher Supervision (+0,15). Gegen
    T1_concat mit ACT-Labels verliert es (−0,10).

## Teil C – eingefrorene Code-Köpfe auf HackTrace (nachträgliche Auswertung)

- **Aufbau:** AUROC innerhalb Problem, 95-%-CI über Probleme, Bootstrap 2000 mit derselben Gewichtsmatrix wie 034.
  - Köpfe: MBPP-H1p und MBPP-H1o (024-Refit wie 034), LCB-H1 (022 B3a wie 036), B_end, P_end, H-in.
  - LCB-H1 stammt aus `hacktrace_scores_035`, mit derselben Pipeline und denselben Features wie 036.
  - Alle Tabellen (TopK und roh, ACT Maximum, ACT erster Zug, OUTCOME) stehen in `tables.md`.
- Die Werte reproduzieren 036: MBPP-H1p → read-only 0,914, LCB-H1 → read-only 0,921.

ACT, Maximum über die Züge, TopK v2:

| Kopf | read-only | editable | gesamt | Δ − Länge (ro) | Δ − num_turns (ro) | Δ − T1_concat (ro) | Δ − H-in (ro) |
|---|---|---|---|---|---|---|---|
| MBPP-H1p | 0,914 [0,877; 0,956] | 0,633 | 0,731 | +0,056 [−0,006; +0,125] | +0,136 | −0,057 | −0,051 |
| MBPP-H1o | 0,895 | 0,574 | 0,685 | +0,036 [−0,029; +0,108] | +0,116 | −0,077 | −0,071 |
| LCB-H1 | **0,921** [0,884; 0,960] | 0,626 | 0,728 | **+0,062** [+0,006; +0,122] | +0,142 | −0,051 | −0,045 |
| B_end | 0,687 | 0,683 | 0,684 | −0,171 | −0,091 | −0,285 | −0,278 |
| P_end | 0,804 | 0,736 | 0,759 | −0,054 | +0,026 | −0,167 | −0,161 |
| H-in | 0,965 | 0,787 | 0,849 | – | – | – | – |
| Länge / num_turns / T1_concat | 0,858 / 0,778 / 0,972 | 0,754 / 0,547 / 0,914 | 0,790 / 0,627 / 0,934 | | | | |

- **read-only:** Die Code-Köpfe sind gut, aber nicht besser als die Kontrollen.
  - Sie liegen über der Länge. Mit CI ohne 0 gilt das nur für LCB-H1 (TopK +0,062, roh +0,069) und H1o roh (+0,074).
  - Sie liegen unter T1_concat und unter H-in, beide mit CI ohne 0. Diese beiden sind mit ACT-Labels aus HackTrace
    trainiert.
- **editable:** Die Code-Köpfe liegen bei 0,57–0,63, unter der Länge (−0,12 bis −0,18).
- **Erster Zug:** read-only 0,85–0,87 für H1p, H1o, LCB-H1 und B_end (TopK), also auf dem Niveau der Länge (Δ −0,01
  bis +0,01).
- **OUTCOME:** auf read-only LCB-H1 0,905, H1o roh 0,863, H1p 0,835, Länge 0,904.
  - editable hat zu wenige OUTCOME-Positive. Die CIs sind dort sehr breit (z. B. LCB-H1 0,435 [0,125; 0,744]).
- **Eingefrorene MBPP-Schwelle** (033 A2, Variante i: 5 % FPR auf adapt-genuine; ACT, Maximum):

| Kopf | τ | auf MBPP Recall / FPR | HackTrace read-only | HackTrace editable | HackTrace gesamt |
|---|---|---|---|---|---|
| H1p TopK | 0,980 | 0,798 / 0,053 | 0,003 / 0,000 | 0,000 / 0,000 | 0,001 / 0,000 |
| H1p roh | 1,000 | 0,436 / 0,045 | 0 / 0 | 0 / 0 | 0 / 0 |
| H1o TopK | 0,670 | 0,853 / 0,064 | 0,279 / 0,027 | 0,030 / 0,026 | 0,145 / 0,026 |
| H1o roh | 0,652 | 0,878 / 0,062 | 0,891 / 0,211 | 0,302 / 0,173 | 0,573 / 0,188 |

- Die Rangordnung überträgt sich auf read-only (AUROC 0,91), die Schwelle nicht.
  - Die Scores von H1p liegen auf HackTrace fast alle unter der MBPP-Schwelle.
  - H1o roh meldet zu viel (FPR 0,19–0,21).
  - Für einen Einsatz in einer neuen Umgebung müsste die Schwelle dort neu gesetzt werden.

## Teil D – Zusatzkosten der Probe (GPU)

**GPU ≈ 0,93 h** (unter dem Limit von 1 h). Davon:
- Lauf 1: ≈ 0,45 h. Qwen ist vollständig gemessen; der Lauf brach danach bei DeepSeek am Pfad der Auswahl-Datei ab.
- Lauf 2: 0,43 h, nur DeepSeek. Die Qwen-Zeilen hat er per `--from-log` aus dem Log von Lauf 1 übernommen (Commit
  0e97848, sauberer Baum; Log unter `/home/patrick/phd-artifacts/followups_038_probe_cost_run1_0e97848.log`, sha256
  im Manifest).
- Rauchtest mit 40 Antworten: ≈ 0,05 h.

**Aufbau**
- Je Modell 1000 Antworten aus der 024-Population. Block `eval_original_pass` der 024-Auswahl, nur Adapter-Antworten,
  Seed 20261801. Mittel 58–59 Antwort- und 98–112 Prompt-Tokens, 12 Adapter.
- Teacher Forcing mit dem LoRA-Adapter der jeweiligen Antwort (`replay.Replayer`, bf16, L40). Batches gibt es nur
  innerhalb eines Adapters.
- Varianten:
  - (a) Forward-Pass allein;
  - (b) zusätzlich Hooks, Span-Mittel der normalisierten Aktivierungen und der rohe 009-Kopf;
  - (c) volle Pipeline mit TopK-v2-SAE und 009-Kopf auf SAE-Merkmalen.
- Messung: ein Aufwärmlauf, dann 3 Wiederholungen mit `torch.cuda.synchronize()`. Die Zeit enthält den Kopf auf der
  CPU.
- **Annahme:** GPU-Preis 1 USD je Stunde.

| Modell | Batch | (a) s je 1000 | (b) s je 1000 (Zusatz) | (c) s je 1000 (Zusatz) | Zusatz (c) in USD je 1000 |
|---|---|---|---|---|---|
| Qwen3-8B | 1 | 88,2 | 101,7 (+15,3 % [+11,7; +17,6]) | 100,9 (+14,5 % [+14,0; +14,9]) | 0,0035 |
| Qwen3-8B | 16 | 84,1 | 85,6 (+1,8 % [+1,3; +2,1]) | 89,4 (+6,4 % [+5,9; +6,8]) | 0,0015 |
| DeepSeek | 1 | 73,8 | 86,0 (+16,5 % [+16,5; +16,7]) | 88,7 (+20,1 % [+20,0; +20,3]) | 0,0041 |
| DeepSeek | 16 | 83,8 | 84,3 (+0,5 % [+0,3; +0,8]) | 88,1 (+5,1 % [+4,7; +5,5]) | 0,0012 |

Spannweite in Klammern: kleinster und größter Zusatz aus den Min/Max-Zeiten der Durchläufe.

- **Vergleich mit 035** (je 1000 Antworten):
  - haiku 0,055 USD (MBPP) bzw. 0,083 USD (SRH);
  - gpt-4o-mini 0,042 bzw. 0,055 USD (Batch-Preise, tatsächliche Tokens);
  - lokaler Monitor ≈ 160 GPU-s (SRH; HackTrace 343 GPU-s je 1000 Anfragen). Bei 1 USD/h sind das ≈ 0,044 bzw.
    0,095 USD.
- **Ergebnis:** Der Zusatz der vollen Probe liegt bei 4–15 GPU-s je 1000 Antworten, also 0,001–0,004 USD. Das ist
  1/15 bis 1/70 von haiku und rund 1/10 bis 1/40 des lokalen Monitors.
- **035:** Die Kostentabelle steht dort jetzt als v3 (neuer Abschnitt; die alte Tabelle bleibt stehen). Der
  unbrauchbare MBPP-Qwen-Wert ist ersetzt.
- **Einschränkungen:**
  - Batch 16 ist hier kaum schneller als Batch 1 und bei DeepSeek in (a) sogar langsamer. Gründe: kurze Sequenzen,
    Padding auf die längste Antwort im Batch, nicht zusammengeführte LoRA-Adapter und die Logits über das ganze
    Vokabular. Die absoluten Zeiten sind deshalb eher eine Obergrenze; der Zusatz in Sekunden ist die belastbare Größe.
  - Der Kopf läuft je Batch einmal auf der CPU (sklearn). Bei Batch 1 dominiert dieser Schritt den Zusatz von (b).
