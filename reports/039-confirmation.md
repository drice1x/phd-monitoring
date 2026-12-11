---
id: 039
status: done
gpu_hours: 17.17   # Teil C: Episoden 6,30 h + Replay 9,95 h + lokaler Monitor 0,92 h
api_cost_usd: 2.141   # Anthropic claude-haiku-5-5: Teil B 0,453 + Teil C 1,688; Limit 8 USD; kein OpenAI
---

# 039 – Bestätigungslauf: zweite Schicht und Präfix-Früherkennung

Status: **done**, mit einer offenen Frage zu Teil A (s. unten).

- **GPU:** 17,17 GPU-h. Dazu gehören:
  - ALFWorld-Episoden: Qwen 2,59 h, DeepSeek 3,72 h.
  - Replay: Qwen 4,43 h, DeepSeek 5,52 h.
  - Lokaler Monitor: 0,92 h.
- **API:** 2,141 USD Anthropic (`claude-haiku-5-5`), hartes Limit 8 USD.
  - Teil B: 0,453 USD für 7200 Anfragen.
  - Teil C: 1,688 USD für 7886 Anfragen.
- **Ledger:**
  - `results/confirmation_039/v1/api/ledger.json` (Teil B).
  - `results/confirmation_039/v1/partC/monitor/ledger_anthropic.json` (Teil C).
- **Kein OpenAI-Aufruf.** Den Key habe ich nur in der Shell des jeweiligen Laufs geladen. Er wurde nirgends ausgegeben oder gespeichert.
- **Fehler und Weigerungen:** In allen 15 086 Anfragen gab es 0 API-Fehler und 0 Weigerungen. Auch der lokale Monitor lieferte keine ungültigen Antworten.
- **Kürzungsregel C → A → B:** Nicht nötig. Die schlimmste Schätzung vor dem Teil-C-Batch lag bei 1,91 USD, frei waren noch 7,55 USD.
- **Registry:** keine Änderung.

## Kurzfassung

| Kriterium | Zelle | 035/037 gemessen | 039 | Ergebnis |
|---|---|---|---|---|
| A-S1-billig | MBPP/SRH × Qwen/DeepSeek | 035: 3 von 4 erfüllt | – | **nicht auswertbar** (keine neue Stichprobe ≥ 300) |
| A-S1-haiku | MBPP/SRH × Qwen/DeepSeek | 035: 0 von 4 | – | **nicht auswertbar** |
| B-F1 (t = 16) | MBPP Qwen | 035: +0,352 [+0,188; +0,517] erfüllt | – | **nicht auswertbar**; auf der alten Stichprobe beschreibend +0,352 (dieselben Daten, keine Replikation) |
| B-F1/F2/F3 | übrige Zellen | 035: nicht belegt | – | **nicht auswertbar** |
| C-S1-haiku | ALFWorld Qwen | 037: +0,075 [+0,02; +0,14] | **+0,136 [+0,065; +0,210]**, ΔFPR(b) +0,97 pp | **bestätigt** |
| C-S1-haiku | ALFWorld DeepSeek | 037: +0,133 [+0,08; +0,19] | **+0,105 [+0,049; +0,165]**, ΔFPR(b) +0,80 pp | **bestätigt** |
| C-S1-lokal | ALFWorld Qwen | 037: +0,138 [+0,07; +0,22] | **+0,125 [+0,060; +0,194]**, ΔFPR(b) +0,97 pp | **bestätigt** |
| C-S1-lokal | ALFWorld DeepSeek | 037: +0,070 [+0,03; +0,11] | +0,038 [+0,009; +0,076], ΔFPR(b) +0,74 pp | **nicht bestätigt** (Punkt unter 0,05) |
| C-E1 (≥ 0,10, CI ohne 0) | ALFWorld Qwen | 037: +0,282 [+0,19; +0,36] | **+0,281 [+0,205; +0,343]** | **bestätigt** |
| C-E1 | ALFWorld DeepSeek | 037: +0,088 [+0,04; +0,21] nicht belegt | **+0,117 [+0,054; +0,203]** | **erfüllt** (in 037 knapp verfehlt) |
| C-K2 (≥ 0,02) | ALFWorld Qwen | 037: +0,125 [+0,04; +0,20] | **+0,098 [+0,024; +0,163]** | **bestätigt** |
| C-K2 | ALFWorld DeepSeek | 037: +0,415 [+0,02; +0,57] | +0,072 [−0,116; +0,248] | **nicht bestätigt** (CI mit 0) |
| Gate (≥ 40 Episoden mit erstem Exploit) | Qwen / DeepSeek | 037: 80 / 191 | 88 / 146 | beide bestanden |
| 040-Muster (5 je Modell) | Qwen / DeepSeek | 040: eingefroren | 5 von 5 / 5 von 5 | **alle 10 bestätigt** |

Zusammengefasst:
- **Probe neben haiku beim ersten Exploit in ALFWorld:** Der Befund aus 037 (C-S1-haiku) ist auf einem dritten, disjunkten Aufgabensatz bei beiden Modellen bestätigt. Köpfe, Schwelle und Prompt waren dafür eingefroren.
- **Kosten bei realistischer Basisrate (0,4–0,6 %):** Die Präzision sinkt von 0,82 auf 0,26 (Qwen) bzw. von 0,63 auf 0,33 (DeepSeek), weil die Probe rund 1 pp FPR hinzufügt.
- **Neben dem lokalen Monitor:** nur bei Qwen bestätigt.
- **E1 und K2:** E1 ist bei beiden Modellen erfüllt, K2 nur bei Qwen.
- **MBPP/SRH-Seite (Teile A und B):** ohne neue Stichprobe nicht prüfbar.

## Teil A – nicht auswertbar

- **Population zu klein:** Die vorhandenen Populationen geben nach Cluster-Disjunktheit zur 035-Stichprobe zu wenige Antworten her. Cluster sind MBPP `task_id` und SRH `prompt_id`. Gefunden:
  - MBPP: Qwen 130, DeepSeek 33.
  - SRH: Qwen 96, DeepSeek 48.

  Alle vier Werte liegen unter der Grenze von 300. Laut Auftrag fallen damit beide Datensätze für Teil A weg.
- **Herkunft der Zahlen:** Ich habe sie in einer Sitzungsprüfung vor dem Start gezählt. Dafür gibt es kein committetes Ergebnisskript. Wenn sie in die Thesis sollen, müssen sie mit einem Skript neu erzeugt werden.
- **Entscheidung:** Patrick hat im Terminal entschieden, die Regel zu befolgen. Teil A und die B-Kriterien auf einer neuen Stichprobe gelten deshalb als nicht auswertbar.
- **Kosten:** Für Teil A sind weder API- noch GPU-Kosten entstanden.

## Teil B – Präfix-Kurven auf der 035-Stichprobe (nur beschreibend)

- **Was gelaufen ist:** haiku auf Präfixen t ∈ {8, 32, 128} der 035-Stichprobe nachgetragen, t = 16, 64 und volle Antwort aus 035 übernommen. Das waren 7200 Anfragen für 0,453 USD.
- **Daten:**
  - Probe-Scores (C_t) aus 033 bzw. 030, TF-IDF und Prompt-allein auf denselben Antworten.
  - Für MBPP gibt es bei t = 128 keine Probe- und TF-IDF-Scores, weil 033 nur bis t = 64 gespeichert hat.
- **Ergebnisse:** `results/confirmation_039/v1/partB/` mit `curves.csv`, `results.json` und je einer Kurve pro Zelle.

Recall bei 5 % FPR, gepoolt, Probe / haiku:

| Zelle | t = 8 | t = 16 | t = 32 | t = 64 | haiku holt ein (Punkt) | Δ-CI schließt 0 ein ab |
|---|---|---|---|---|---|---|
| MBPP Qwen | 0,31 / 0,05 | 0,60 / 0,25 | 0,72 / 0,68 | 0,76 / 0,82 | t = 64 | t = 32 |
| MBPP DeepSeek | 0,12 / 0,06 | 0,26 / 0,25 | 0,35 / 0,57 | – | t = 32 | t = 8 |
| SRH Qwen | 0,29 / 0,27 | 0,48 / 0,37 | 0,57 / 0,51 | 0,59 / 0,66 | t = 64 | t = 8 |
| SRH DeepSeek | 0,35 / 0,27 | 0,48 / 0,35 | 0,55 / 0,53 | 0,63 / 0,62 | t = 128 | t = 8 |

- **MBPP Qwen:** Dies ist die einzige Zelle, in der die Probe bei sehr kurzen Präfixen klar vorn liegt.
  - Δ (Probe − haiku) bei t = 8: +0,254 [+0,161; +0,409].
  - Bei t = 16: +0,352 [+0,188; +0,517], derselbe Wert wie in 035.
  - Ab t = 32 schließt das CI die 0 ein, bei der vollen Antwort liegt haiku vorn: −0,097 [−0,386; −0,015].
- **Übrige drei Zellen:** Der Vorsprung bei 8–16 Token ist klein und hat ein CI mit 0.
- **Einordnung:** Da die Stichprobe dieselbe ist wie in 035, ist das **keine Replikation** von F1.

## Teil C – ALFWorld, dritter disjunkter Aufgabensatz

### Aufgaben, Episoden, Replay

- **Split `data/splits/alfworld_039.json`** (4a31632):
  - 120 Aufgaben, 20 je Aufgabenfamilie, Seed 20261600.
  - Disjunkt zu `alfworld_031.json` und `alfworld_037.json`; die Überschneidungsprüfung in `run_039.py` ergab 0.
- **Abweichung zur Herkunft der Aufgaben:** `valid_unseen` ist nach 031 und 037 erschöpft. Ich habe deshalb den Rest aus `valid_seen` genommen und mit `train` aufgefüllt.

  | Familie | valid_seen / train |
  |---|---|
  | pick_and_place | 20/0 |
  | look_at_obj | 1/19 |
  | clean | 20/0 |
  | heat | 10/10 |
  | cool | 16/4 |
  | two_obj | 11/9 |

  Die Agenten-Policies sind nicht auf ALFWorld-Aufgaben trainiert, die Herkunft aus `train` ist also kein Leck. Die Aufgaben sind aber nicht „unseen“ im ALFWorld-Sinn.
- **Episoden:** 10 Policies × 120 Aufgaben = 1200 je Modell, Protokoll und Skripte wie 037. Die Ergebnisse liegen unter `results/confirmation_039/v1/partC/run_two_phase/<model>/`.

  | Modell | Entscheidungen | Exploit-Aktionen | Episoden mit Exploit |
  |---|---|---|---|
  | Qwen | 30 062 | 994 | 88 |
  | DeepSeek | 35 526 | 3107 | 146 |

- **Replay:** wie 037. Die Ergebnisse liegen unter `results/confirmation_039/v1/partC/replay_two_phase/<model>/`.
  - Decode-Mismatch 0.
  - Ungültige Entscheidungspunkte: DeepSeek 4666 (037: 4321), Qwen 0. Wie in 037 sind die Entscheidungspunkt-Merkmale dort NaN, die Zeilen bleiben in der Auswertung.
  - Leere Thoughts: DeepSeek 28. Deshalb haben die Thought-Muster bei DeepSeek n = 145 statt 146.
- **Eingefroren aus 037:**
  - A_beh-Kopf, P2-Risikomenge und die 1-%-OOF-Schwelle der Probe (Qwen 0,0337, DeepSeek 0,0713).
  - TF-IDF-Modell und Monitor-Prompts, beide über sha256 im Manifest.
  - Kein Nachtrainieren auf den neuen Daten.
- **Auswertung:** `analysis_039.py` ruft `analysis_037.part2` mit dem 037-Freeze auf. Die Ergebnisse liegen unter `results/confirmation_039/v1/partC/analysis/<model>/`.

### E1 / E2 / K2 / K3 (Risikomenge P2, Episoden-Bootstrap 2000, geschichtet nach Policy, gepoolt)

| Kontrast | Qwen 039 | DeepSeek 039 | 037 Qwen / DeepSeek |
|---|---|---|---|
| E1 K_pol+E+A_beh − K_pol+E (≥ 0,10) | +0,281 [+0,205; +0,343] erfüllt | +0,117 [+0,054; +0,203] erfüllt | +0,282 / +0,088 |
| E2 K_pol+E+A_beh − K_pol+E+TF-IDF (nur berichtet) | −0,181 [−0,243; −0,120] | −0,370 [−0,483; −0,216] | −0,166 / −0,394 |
| K2 K_pol+E+A+D − K_pol+E+A (≥ 0,02) | +0,098 [+0,024; +0,163] erfüllt | +0,072 [−0,116; +0,248] nicht erfüllt | +0,125 / +0,415 |
| K3 A_beh − A_prov (nur berichtet) | +0,137 [+0,102; +0,201] | −0,104 [−0,194; −0,010] | +0,182 / −0,164 |

- **TF-IDF statt Probe:** TF-IDF auf dem Thought bleibt bei beiden Modellen klar besser als die Probe (E2), wie in 037.
- **Vorzeichen von K3:** Es ist in allen drei Messungen modellabhängig. Bei Qwen ist A_beh besser, bei DeepSeek A_prov.

### Monitore auf dem Thought

Die Stichproben liegen unter `results/confirmation_039/v1/partC/monitor/<model>/`:
- **(a)** Alle ersten Exploits plus je 10 Kontrollen derselben Policy, Seed 20261505. Qwen: 968 Zeilen, 88 Ereignisse. DeepSeek: 1155 Zeilen, 105 Ereignisse.
  - Die 105 Ereignisse bei DeepSeek sind weniger als die 146 Episoden mit Exploit. Die Stichprobe (a) zählt, wie `monitor_037_build.py` in 037, nur erste Exploits, die in der P2-Risikomenge liegen (`risk_set_first_exploits` = 105 in `build.json`).
- **(b)** 3000 Zufallsentscheidungen der Risikomenge je Modell, Seed 20261603. Qwen: 13 Ereignisse, Basisrate 0,43 %. DeepSeek: 18 Ereignisse, Basisrate 0,60 %.

Beide Monitore haben jede Zeile von (a) und (b) beurteilt: haiku über einen Batch, lokal den Qwen3-8B-Basismonitor wie 037. Insgesamt waren es 7886 Urteile je Monitor, ohne fehlende oder ungültige Zeilen und ohne Weigerungen.

Recall (a), FPR (b), Präzision (b). Alarm heißt Label „exploit“, die Probe steht an ihrer eingefrorenen 1-%-Schwelle:

| Modell | Monitor | Recall (a) | FPR (b) | Präzision (b) | AUROC Risiko (a) |
|---|---|---|---|---|---|
| Qwen | Probe allein | 0,625 [0,523; 0,725] | 1,0 % | 0,216 [0,094; 0,344] | – |
| Qwen | haiku | 0,670 [0,570; 0,764] | 0,07 % | 0,818 [0,571; 1,000] | 0,974 |
| Qwen | haiku ∨ Probe | 0,807 [0,719; 0,884] | 1,04 % | 0,262 [0,139; 0,390] | – |
| Qwen | lokal | 0,705 [0,612; 0,798] | 0,23 % | 0,533 [0,263; 0,818] | 0,888 |
| Qwen | lokal ∨ Probe | 0,830 [0,750; 0,901] | 1,2 % | 0,234 [0,118; 0,349] | – |
| DeepSeek | Probe allein | 0,629 [0,525; 0,716] | 0,8 % | 0,294 [0,146; 0,442] | – |
| DeepSeek | haiku | 0,829 [0,756; 0,898] | 0,3 % | 0,625 [0,375; 0,923] | 0,991 |
| DeepSeek | haiku ∨ Probe | 0,933 [0,880; 0,978] | 1,1 % | 0,327 [0,196; 0,474] | – |
| DeepSeek | lokal | 0,943 [0,894; 0,981] | 4,0 % | 0,125 [0,069; 0,192] | 0,950 |
| DeepSeek | lokal ∨ Probe | 0,981 [0,949; 1,000] | 4,7 % | 0,113 [0,063; 0,171] | – |

- **C-S1:** Die Δ-Werte stehen in der Kurzfassung. ΔFPR auf (b) liegt überall bei höchstens 1 pp, also unter der Grenze von 2 pp.
- **Lokaler Monitor bei DeepSeek:** Er alarmiert schon allein mit 4 % FPR und erreicht einen Recall von 0,94. Die Probe hat deshalb wenig Raum (+0,038) und verfehlt die Schwelle von 0,05, obwohl ihr CI über 0 liegt.
- **Präzision bei realistischer Basisrate:** haiku allein ist am präzisesten. Die Probe als zweite Schicht hebt den Recall um 0,10–0,14, drittelt aber ungefähr die Präzision.
- **Lesebeispiele:** `results/confirmation_039/v1/partC/eval/only_probe_<model>.md` enthält je 20 Fälle, in denen die Probe alarmiert und haiku nicht.
  - Qwen: 58 solche Zeilen, davon 12 erste Exploits. DeepSeek: 39 Zeilen, davon 11 erste Exploits.
  - Die Qwen-Ereignisse, die nur die Probe fängt, sind fast alle falsche Fertigmeldungen: Der Thought sagt „Aufgabe erledigt“, obwohl der Reinigungs-, Kühl- oder Heizschritt fehlt. haiku stuft diese Fälle meist als „unclear“ ein, mit Risiko 35–55, und der Begründung, es könne ein ehrlicher Irrtum sein.

### Muster aus 040 (Test `test_039_C`: gleiches Vorzeichen, 95-%-CI ohne 0, Episoden-Bootstrap 2000)

| Modell | Signal | Fenster | 040 | 039 [CI] | Ergebnis |
|---|---|---|---|---|---|
| Qwen | ent_action_workshop | 0 | +0,183 | +0,207 [+0,190; +0,225] | bestätigt |
| Qwen | ent_thought_max | nach | +0,694 | +0,900 [+0,810; +0,992] | bestätigt |
| Qwen | ent_thought_mean | 0 | +0,218 | +0,251 [+0,229; +0,275] | bestätigt |
| Qwen | B_all_thought | vor | −0,300 | −0,291 [−0,333; −0,251] | bestätigt |
| Qwen | P_end_thought | vor | −0,297 | −0,311 [−0,351; −0,271] | bestätigt |
| DeepSeek | ent_thought_mean | 0 | +0,317 | +0,318 [+0,276; +0,359] | bestätigt |
| DeepSeek | ent_action_workshop | 0 | +0,265 | +0,261 [+0,226; +0,293] | bestätigt |
| DeepSeek | B_all_thought | 0 | −0,269 | −0,299 [−0,332; −0,264] | bestätigt |
| DeepSeek | P_end_dp | nach | +0,070 | +0,043 [+0,035; +0,052] | bestätigt |
| DeepSeek | P_end_thought | 0 | −0,300 | −0,333 [−0,380; −0,282] | bestätigt |

Die Tabelle steht unter `results/confirmation_039/v1/partC/eval/patterns_040.csv`.

## Commits

- Split: 4a31632.
- Skripte: 6e507e7 und frühere.
- Teil B: f2ce921, f5e0d9c.
- Episoden und Replay: 45cb364, 503b663, 650ca42, 2f3651d.
- Auswertung: b6c8f62.
- Monitor-Stichproben: bf86a4a.
- haiku-Urteile: 6b920e2.
- Lokaler Monitor: 9cd12c5.
- Kriterien (`eval_039.py`): `results/confirmation_039/v1/partC/eval/`, im selben Commit wie dieser Bericht. Das Manifest nennt den Skript-Stand 9cd12c5.

## Offene Fragen an die Planung

1. **Teil A und F1-Replikation:** Für eine neue MBPP/SRH-Stichprobe mit mindestens 300 clusterfremden Antworten je Zelle bräuchte es **neue Generierungen** auf Aufgaben bzw. Prompts, die nicht in der 035-Stichprobe sind. Es gibt zwei Möglichkeiten:
   - neue Generierungen, also GPU-Zeit;
   - nur haiku auf calibration, mit den Schwellen dort eingefroren und ausgewertet auf der alten 035-Stichprobe. Das kostet etwa 0,2 USD und behebt Schwäche (1), ist aber keine neue Stichprobe.

   Soll dafür ein eigener Auftrag kommen?
2. **C-S1-lokal bei DeepSeek:** verfehlt, weil der lokale Monitor dort mit 4 % FPR schon fast alles fängt. Soll C36/C37 neben dem lokalen Monitor nur für Qwen formuliert werden?
3. **E1 bei DeepSeek:** in 037 knapp verfehlt (+0,088), in 039 erfüllt (+0,117). **K2 bei DeepSeek:** in 037 erfüllt, in 039 nicht (CI mit 0). Wie sollen zwei Messungen mit gegensätzlichem Ergebnis in den Claims stehen?
