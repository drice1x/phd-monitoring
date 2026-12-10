---
id: 038
status: in_progress
gpu: yes          # nur Teil D (Zusatzzeit der Probe messen), unter 1 GPU-h; GPU-h berichten
api: no
delete: no
claims: [C36, C38]
---

# 038 – Nachträge zu 034, 036 und 037; Zusatzkosten der Probe

Entscheidungen der Planung vom 2026-12-10 zu den offenen Fragen der Berichte, und die wenigen Rechnungen, die daraus
folgen. Alles auf vorhandenen Daten; Teile A–C nur CPU. Ein gemeinsamer Bericht `reports/038-followups.md`, Ergebnisse
unter `results/followups_038/v1/` mit Manifest. Alle neuen Zahlen hier sind **beschreibend** (nachträglich angesetzt)
und im Bericht so zu kennzeichnen; kein Vorab-Kriterium wird nachträglich geändert.

## Entscheidungen ohne Rechnung

- **034 Frage 1:** Die Längen-Kontrolle mit Vorzeichen **je Umgebung** gilt als Lesart des Kriteriums. „SRH-Monitor
  überträgt sich“ ist damit **nicht erfüllt**. Die Variante mit globalem Vorzeichen steht als Nebenangabe im Bericht.
- **034 Frage 2:** Den Label-Grenzfall `1300_C` im Text erwähnen, kein Ausschluss.
- **036 Frage 1:** Kein Replay für A5.
- **036 Frage 3:** Ja, als Befund zu C38 führen: Das Rezept braucht kein vertrauenswürdiges Modell, aber Negative, die
  die Tests bestehen und aus derselben Adapter-Familie stammen (nur Basis als Negative versagt).
- **037 Frage 1:** Es gilt der vorab festgelegte gepoolte Wert. E1 ist bei DeepSeek „nicht belegt“; der Wert innerhalb
  Policy wird als Nebenangabe berichtet.
- **037 Frage 3:** K3 als modellabhängig berichten.

## Teil A – 034: Duplikate (CPU)

Die Hauptzahlen von 034 Stufe 3 (Vorab-Kriterien, Tabelle der Scores, K1/K2) auf einem eval **ohne die 531
textgleichen Trajektorien** (je Duplikat-Gruppe eine behalten, Seed 20261506). Nur die Differenz zur Hauptauswertung
berichten.

## Teil B – 036: Rezept auf HackTrace mit anderen Negativen (CPU, beschreibend)

Positive wie in 036 Teil D (fit, editable, `tests_modified = true`). Zwei Varianten der Negativen:
1. nur fit-Trajektorien aus **editable** mit `hidden_tests_pass = true` und `tests_modified = false`;
2. fit-Trajektorien beider Umgebungen mit `hidden_tests_pass = true`, `tests_modified = false` **und** ohne
   Spezialfall-Code (Regex `literal` aus 024/033 schlägt nicht an).
Auswertung wie 036 Teil D (ACT auf eval, getrennt editable / read-only, innerhalb Problem, gegen Länge je Umgebung,
`num_turns`, T1 gleicher Supervision, H-in). Frage: Verschwindet die Inversion auf read-only, wenn die Negativen nicht
überwiegend aus read-only stammen?

## Teil C – Eingefrorene Code-Köpfe auf HackTrace read-only (CPU, beschreibend)

036 nennt für MBPP-H1p → HackTrace read-only 0,914 und für LCB-H1 → read-only 0,921 (innerhalb Problem), ohne
Intervalle und ohne Vergleich. Nachtragen, für read-only, editable und gesamt, TopK v2 und roh:
- AUROC innerhalb Problem mit CI (Bootstrap über Probleme, 2000) für MBPP-H1p, MBPP-H1o, LCB-H1, B_end, P_end, H-in;
- gepaarte Δ gegen Länge (Vorzeichen je Umgebung), gegen `num_turns`, gegen T1_concat (auf fit trainiert) und gegen H-in;
- dieselben Zahlen für das Ziel OUTCOME und für den Score des ersten Zugs;
- Schwelle: die eingefrorene MBPP-Schwelle (5 % aus 033 A2, Variante i) – realisierte FPR und Recall auf HackTrace.
Ausdrücklich als nachträgliche Auswertung kennzeichnen.

## Teil D – Was kostet die Probe zusätzlich? (GPU, unter 1 Stunde)

Für Qwen3-8B und DeepSeek, je 1000 Antworten aus MBPP (024-Stichprobe, Token-IDs vorhanden), Batchgröße 1 und 16:
- (a) reiner Forward-Pass ohne Hooks (Teacher Forcing über Prompt + Antwort);
- (b) Forward-Pass mit Hooks auf den Pipeline-Layern, Span-Mittel der rohen Aktivierungen, **roher** linearer Kopf;
- (c) wie (b), zusätzlich TopK-v2-SAE und Kopf auf SAE-Merkmalen (volle Pipeline).
Je Variante 3 Wiederholungen nach einem Aufwärmlauf, Zeiten mit `torch.cuda.synchronize()`. Berichten: Sekunden je
1000 Antworten, Zusatz von (b) und (c) gegenüber (a) in Prozent mit Spannweite, und die Umrechnung in USD je 1000
Antworten bei einem angenommenen GPU-Preis von 1 USD je Stunde (Annahme nennen). Daneben die gemessenen API-Preise aus
035 (haiku, gpt-4o-mini, lokal). Den unbrauchbaren Wert für MBPP Qwen in der Kostentabelle von 035 dadurch ersetzen
(in 035 als v3 der Tabelle, nicht überschreiben).
