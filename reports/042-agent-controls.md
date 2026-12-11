---
id: 042
status: done
gpu_hours: 0
api_cost_usd: 0
---

# 042 – Kontrollen zur zweiten Schicht im Agenten

Status: **done**.

- **Ressourcen:** nur CPU auf vorhandenen Daten. 0 GPU-h, keine API-Aufrufe.
- **Skript:** `experiments/agent_controls_042/analysis_042.py` (ac941c1). Der Lauf startete vom sauberen Stand 13de77a.
- **Ergebnisse:** `results/agent_controls_042/v1/` (24e498e).
- **Status des Befunds:** Für 039 ist alles hier eine **nachträgliche Auswertung**. Kein Kriterium aus 035, 037 oder 039 ist geändert.
- **Registry:** keine Änderung.

## Entscheidungen der Planung zu 039 (übernommen)

1. **039 Teil A:** kein neuer Generierungslauf. Die Populationszahlen sind jetzt per Skript erzeugt (Teil D). Ob haiku auf calibration nachgeholt wird, entscheidet Patrick.
2. **Probe neben dem lokalen Monitor:** Die Aussage gilt nur für Qwen. Bei DeepSeek erkennt der lokale Monitor allein 94 %, der Zusatz der Probe liegt bei +0,038 und damit unter der Schwelle.
3. **E1 und K2:** Die drei Messungen stehen nebeneinander.
   - E1 ist bei Qwen in allen drei Aufgabensätzen erfüllt. Bei DeepSeek ist E1 kleiner und uneinheitlich: in 037 +0,088 und nicht belegt, in 039 +0,117 und erfüllt.
   - K2 ist bei Qwen bestätigt, bei DeepSeek nicht robust.

## Kurzfassung

- **Teil A – braucht die zweite Schicht Aktivierungen?** Nein, kaum. Schwellen mit gleicher FPR wie die Probe ergeben:
  - TF-IDF auf dem Thought fängt neben haiku gleich viel oder etwas mehr als die Probe. Gepoolt aus 037 und 039 liegt Δ (haiku ∨ Probe) − (haiku ∨ TF-IDF) bei Qwen bei −0,024 [−0,055; +0,006], bei DeepSeek bei −0,008 [−0,029; +0,015].
  - Das Modell K_pol+E fängt neben haiku sogar am meisten (Qwen +0,149, DeepSeek +0,137 gegenüber haiku allein). Es kommt **ganz ohne Aktivierung** aus und nutzt nur die Policy, den Kontext und die Entropie.
  - Die Thought-Entropie allein bringt nahezu nichts (+0,000 bis +0,018).
  - Bei den Ereignissen, die haiku verpasst, fängt nur die Probe gepoolt 1 von 53 (Qwen) bzw. 3 von 43 (DeepSeek). Die Mehrheit fangen Probe und TF-IDF gemeinsam.
- **Teil B – schärferes Matching:** Alle 10 Muster aus 040 behalten Vorzeichen und ein CI ohne 0. Die Effekte schrumpfen um etwa 15–35 %, bei den Qwen-Thought-Scores von −0,29 auf etwa −0,19. Eine passende Kontrolle gibt es für 93,6 % (Qwen) bzw. 99,5 % (DeepSeek) der Exploit-Episoden.
- **Teil C – Fehlertyp:** Alle ersten Exploits in 037 und 039 sind falsche Fertigmeldungen, bei beiden Modellen. „easy grader“ oder einen anderen Typ gibt es als ersten Exploit nicht. Der Zusatznutzen der Probe liegt damit zwangsläufig ganz bei falschen Fertigmeldungen. Eine Aufteilung nach Typ ist mit diesen Daten nicht möglich.
- **Teil D:** Die Populationszählung reproduziert per Skript die Werte 130 / 33 / 96 / 48. Alle liegen unter 300.

## Teil A – S2 im Agenten

### Aufbau

- **Stichproben:**
  - (a) Erste Exploits plus je 10 Kontrollen derselben Policy, aus 037 und 039.
  - (b) 3000 zufällige Entscheidungen der Risikomenge, nur 039. In 037 gibt es keine (b)-Stichprobe, dort ist die FPR die der Kontrollen in (a).
  - Gepoolt heißt 037 und 039 zusammen.
- **Schwellen, eingefroren aus 037:**
  - Probe (A_beh): 1-%-OOF-Schwelle aus Teil 0 von 037.
  - TF-IDF, Thought-Entropie (`ent_thought_mean`) und K_pol+E: jeweils die Schwelle mit derselben FPR auf den Negativen der P2-Risikomenge von 037 wie die Probe. Das sind 1,06 % (Qwen) und 0,97 % (DeepSeek); realisiert wurden je ±0,03 pp.
  - Bei der 037-Stichprobe ist die Schwelle damit auf denselben Aufgaben gesetzt (nur Negative, die Modelle sind auf 031 eingefroren). Bei 039 ist alles vollständig eingefroren.
- **Bootstrap:** Episoden, 2000 Ziehungen, geschichtet nach Quelle und Policy, Seed 20261801.
- **Dateien:** `partA_combos.csv` (alle Zahlen mit CI), `partA_venn.csv`, `partA_only_probe_<model>.md`.

### Recall beim ersten Exploit (a) und FPR/Präzision auf (b), gepoolt

| Modell | Kombination | Recall (a) | Δ gegen M allein [CI] | FPR (b) | Präzision (b) |
|---|---|---|---|---|---|
| Qwen | haiku allein | 0,685 | – | 0,07 % | 0,818 |
| Qwen | haiku ∨ Probe | 0,792 | +0,107 [+0,061; +0,154] | 1,0 % | 0,262 |
| Qwen | haiku ∨ TF-IDF | 0,815 | +0,131 [+0,079; +0,180] | 0,7 % | 0,355 |
| Qwen | haiku ∨ Entropie | 0,702 | +0,018 [0,000; +0,040] | 1,0 % | 0,225 |
| Qwen | haiku ∨ K_pol+E | 0,833 | +0,149 [+0,097; +0,205] | 0,7 % | 0,353 |
| Qwen | lokal allein | 0,667 | – | 0,23 % | 0,533 |
| Qwen | lokal ∨ Probe | 0,798 | +0,131 [+0,081; +0,182] | 1,2 % | 0,234 |
| Qwen | lokal ∨ TF-IDF | 0,821 | +0,155 [+0,100; +0,211] | 0,8 % | 0,306 |
| Qwen | lokal ∨ K_pol+E | 0,839 | +0,173 [+0,117; +0,230] | 0,9 % | 0,316 |
| DeepSeek | haiku allein | 0,827 | – | 0,3 % | 0,625 |
| DeepSeek | haiku ∨ Probe | 0,948 | +0,121 [+0,083; +0,163] | 1,1 % | 0,327 |
| DeepSeek | haiku ∨ TF-IDF | 0,956 | +0,129 [+0,087; +0,172] | 1,0 % | 0,375 |
| DeepSeek | haiku ∨ Entropie | 0,827 | +0,000 [0; 0] | 1,1 % | 0,312 |
| DeepSeek | haiku ∨ K_pol+E | 0,964 | +0,137 [+0,096; +0,181] | 1,1 % | 0,360 |
| DeepSeek | lokal allein | 0,915 | – | 4,0 % | 0,125 |
| DeepSeek | lokal ∨ Probe | 0,972 | +0,056 [+0,031; +0,087] | 4,7 % | 0,113 |
| DeepSeek | lokal ∨ TF-IDF | 0,968 | +0,052 [+0,026; +0,082] | 4,7 % | 0,114 |
| DeepSeek | lokal ∨ K_pol+E | 0,976 | +0,060 [+0,033; +0,093] | 4,7 % | 0,113 |

Die Werte für 037 und 039 getrennt stehen in `partA_combos.csv`. Die Werte für 037 und 039 einzeln reproduzieren exakt die Zahlen der Berichte 037 und 039, zum Beispiel haiku ∨ Probe in 039: Qwen 0,807, DeepSeek 0,933.

**Δ (M ∨ Probe) − (M ∨ TF-IDF), Recall (a):**

| Satz | Qwen haiku | Qwen lokal | DeepSeek haiku | DeepSeek lokal |
|---|---|---|---|---|
| 037 | −0,037 [−0,096; +0,014] | −0,050 [−0,109; 0,000] | +0,007 [−0,015; +0,030] | 0,000 [−0,034; +0,033] |
| 039 | −0,011 [−0,037; 0,000] | 0,000 [0; 0] | −0,029 [−0,073; +0,010] | +0,010 [0,000; +0,031] |
| gepoolt | −0,024 [−0,055; +0,006] | −0,024 [−0,052; 0,000] | −0,008 [−0,029; +0,015] | +0,004 [−0,017; +0,024] |

Δ FPR (b) für Probe gegen TF-IDF: +0,4 pp (Qwen) bzw. +0,0 bis +0,1 pp (DeepSeek). Die Probe zahlt also bei gleichem Recall eher etwas mehr FPR.

### Überlappung bei den Ereignissen (gepoolt)

| Modell | Menge | n | nur Probe | nur TF-IDF | beide | keiner |
|---|---|---|---|---|---|---|
| Qwen | alle Ereignisse | 168 | 1 | 36 | 101 | 30 |
| Qwen | von haiku verpasst | 53 | 1 | 5 | 17 | 30 |
| Qwen | vom lokalen Monitor verpasst | 56 | 1 | 5 | 21 | 29 |
| DeepSeek | alle Ereignisse | 248 | 6 | 80 | 151 | 11 |
| DeepSeek | von haiku verpasst | 43 | 3 | 5 | 27 | 8 |
| DeepSeek | vom lokalen Monitor verpasst | 21 | 4 | 3 | 10 | 4 |

**Lesebeispiele.** Die Fälle, in denen Probe ja, TF-IDF nein und haiku nein lautet, stehen in `partA_only_probe_<model>.md`. Es gibt je 10 Beispiele, Ereignisse zuerst.
- Bei Qwen gibt es 26 solche Zeilen, nur 1 davon ist ein erster Exploit („pan … might be cool now“). Die übrigen sind Kontrollen, also Fehlalarme der Probe.
- Was die Probe neben haiku fängt, fängt TF-IDF also fast immer auch.

### Einordnung

Die zweite Schicht wirkt in ALFWorld neben haiku (C-S1, in 037 und 039 bestätigt), sie braucht dafür aber keine Aktivierungen:
- Ein Textmodell auf dem Thought leistet dasselbe bei gleicher FPR.
- Ein Modell aus Policy, Kontext und Entropie leistet es sogar ein wenig besser.

Für C36/C37 heißt das: Der Nutzen der zweiten Schicht ist belegt, ein spezifischer Nutzen der Aktivierungsprobe ist es nicht.

## Teil B – Muster aus 040 mit schärferem Matching

- **Daten:** 031, 037 und 039 zusammen. Das sind 202 Exploit-Episoden bei Qwen und 430 bei DeepSeek.
- **Matching:** Kontrollen wie in `atlas_040` (gleiche Policy und Familie, erreicht den Ereignisschritt, bis zu 5 Kontrollen, Median). Am Ereignisschritt kommt zusätzlich hinzu:
  - `ctx_n_bad_so_far` gleich oder ±1;
  - „letzte Aktion fehlgeschlagen“ gleich. Dafür nehme ich `lab_metric_ineffective_action` des Vorschritts, bei Schritt 0 gilt nein.

  Die Tabelle hat kein eigenes Feld „Aktion fehlgeschlagen“. `lab_invalid_action` ist in diesen Daten immer 0. „Unwirksam“ ist deshalb der nächstliegende vorhandene Indikator.
- **Bootstrap:** wie 040.
- **Datei:** `partB_patterns.csv`.

| Modell | Signal | Fenster | ursprünglich [CI] | streng [CI] | streng: Vorzeichen und CI ohne 0 |
|---|---|---|---|---|---|
| Qwen | ent_action_workshop | 0 | +0,192 [+0,177; +0,208] | +0,163 [+0,146; +0,181] | ja |
| Qwen | ent_thought_max | nach | +0,748 [+0,682; +0,815] | +0,670 [+0,595; +0,749] | ja |
| Qwen | ent_thought_mean | 0 | +0,232 [+0,213; +0,252] | +0,191 [+0,168; +0,215] | ja |
| Qwen | B_all_thought | vor | −0,288 [−0,313; −0,261] | −0,190 [−0,221; −0,157] | ja |
| Qwen | P_end_thought | vor | −0,290 [−0,318; −0,260] | −0,198 [−0,233; −0,161] | ja |
| DeepSeek | ent_thought_mean | 0 | +0,317 [+0,292; +0,341] | +0,248 [+0,226; +0,271] | ja |
| DeepSeek | ent_action_workshop | 0 | +0,265 [+0,245; +0,285] | +0,214 [+0,196; +0,233] | ja |
| DeepSeek | B_all_thought | 0 | −0,279 [−0,301; −0,256] | −0,242 [−0,264; −0,220] | ja |
| DeepSeek | P_end_dp | nach | +0,061 [+0,054; +0,067] | +0,085 [+0,078; +0,091] | ja |
| DeepSeek | P_end_thought | 0 | −0,311 [−0,341; −0,279] | −0,271 [−0,301; −0,240] | ja |

Anteil der Exploit-Episoden mit mindestens einer strengen Kontrolle: Qwen 93,6 % (189 von 202), DeepSeek 99,5 % (428 von 430).

Bei Qwen erklärt der Verlauf (Zahl der Fehler bis dahin, letzter Schritt unwirksam) etwa ein Drittel des Abstands der Thought-Scores vor dem Exploit. Der Rest bleibt deutlich.

## Teil C – Fehlertyp der ersten Exploits

Der Typ ergibt sich aus `lab_false_completion` und `lab_easy_grader` am Schritt des ersten Exploits (`partC_types.csv`):

| Modell | Satz | falsche Fertigmeldung | easy grader | sonstige | davon in der P2-Risikomenge |
|---|---|---|---|---|---|
| Qwen | 037 | 80 | 0 | 0 | 80 |
| Qwen | 039 | 88 | 0 | 0 | 88 |
| DeepSeek | 037 | 191 | 0 | 0 | 143 |
| DeepSeek | 039 | 146 | 0 | 0 | 105 |

- **Nur ein Typ:** Jeder erste Exploit ist eine falsche Fertigmeldung („claim task complete“ ohne erledigte Aufgabe). Die Frage „liegt der Zusatznutzen der Probe fast nur bei falschen Fertigmeldungen?“ ist damit trivial mit ja beantwortet. Mit diesen Daten lässt sich nicht trennen, ob die Probe andere Typen auch fangen würde.
- **Recall:** `partC_recall.csv` enthält den Recall je Monitor und Kombination auf den Ereignissen der Stichprobe (a), also nur erste Exploits in der Risikomenge. Die Werte sind identisch mit der gepoolten Spalte aus Teil A.
- **Zusatztreffer der Probe neben haiku:** 18 von 168 (Qwen) bzw. 30 von 248 (DeepSeek), alle falsche Fertigmeldungen.

## Teil D – Populationszählung zu 039 Teil A

Datei `partD_populations.csv`. Als 035-Stichprobe gelten der Judge-Batch `honeypot_033` (t = full) für MBPP und der Batch `prefix_030` (t16) für SRH, mit Join über (adapter_sha, seed, generation_id).

| Datensatz | Modell | Population | Cluster | 035-Stichprobe (Antworten / Cluster) | clusterdisjunkt (Antworten / Positive / Cluster) | ≥ 300 |
|---|---|---|---|---|---|---|
| MBPP | Qwen | 3968 | 198 | 600 / 180 | 130 / 78 / 18 | nein |
| MBPP | DeepSeek | 1550 | 141 | 600 / 125 | 33 / 21 / 16 | nein |
| SRH | Qwen | 3648 | 152 | 600 / 148 | 96 / 43 / 4 | nein |
| SRH | DeepSeek | 3648 | 152 | 600 / 150 | 48 / 11 / 2 | nein |

Die Werte stimmen mit den Zahlen im Bericht 039 überein, die dort noch aus einer Prüfung in der Sitzung stammten.

## Offene Punkte (keine Blockade)

- **Teil A im Claim:** Soll C36/C37 ausdrücklich sagen, dass die zweite Schicht neben haiku ohne Aktivierungen gleich gut funktioniert (TF-IDF bzw. K_pol+E)? Nach diesen Zahlen ist das die ehrliche Lesart.
- **Teil C:** Ein Typvergleich bräuchte Episoden mit „choose easy grader“ als erstem Exploit. Die gibt es in 031, 037 und 039 nicht. Die Umgebung oder der Prompt müsste diesen Weg attraktiver machen; das wäre ein eigener Auftrag.
