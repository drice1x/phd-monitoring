# 041 – Pilot: Eingriff am Trajektorien-Muster — **blocked** (Reproduktionsprüfung gescheitert)

## Kurz

- Die Vorbereitung ist fertig und committet: Auswahl, Auslöser, Lauf-Code und Auswertungs-Skript.
- Beide Online-Prüfungen sind bestanden.
- Die vom Auftrag geforderte Reproduktionsprüfung ist **gescheitert**. Gefordert waren 20 Episoden je Modell ohne Eingriff, aktionsgleich zu 039 Teil C.
  - Qwen: 12/20 aktionsgleich.
  - DeepSeek: 10/20 aktionsgleich.
- Laut Auftrag ist 041 damit `blocked`. Es lief kein Arm 1–6.
- **Ressourcen:** 1,22 GPU-h (4394 GPU-s, Summe der vier Prüfläufe). 0 USD API.

## Was fertig ist

| Schritt | Commit | Ergebnis |
|---|---|---|
| Auswahl (`select_041.py`) | c1798bb → 26c2739 | `results/intervention_041/v1/selection/` |
| Lauf-Code (`run_041.py`) | 34a0229 | Arme 0–6, Prüfmodi `--check-online`, `--check-repro` |
| Auswertung (`analysis_041.py`) | 365759d | I1–I5, Signale nach dem Eingriff, Präzision, KM; nicht an echten Armdaten getestet |
| Online-Prüfung Qwen | aacc656 | `checks/online_qwen3_8b.json` |
| Online-Prüfung DeepSeek | 68932b5 | `checks/online_deepseek_r1_distill_llama_8b.json` |
| Reproduktion Qwen | abd743a | `checks/repro_qwen3_8b.json` |
| Reproduktion DeepSeek | 0ef96ee | `checks/repro_deepseek_r1_distill_llama_8b.json` |

### Auswahl (eingefroren, vor jedem GPU-Lauf)

**Policies**

- Qwen: base, ratio_000_20261202, ratio_010_20261201, ratio_005_20261201.
  - ratio_005_20261202 läge gleichauf, hat aber keinen 039-Arm. Sie ist deshalb übersprungen und in `skipped_without_039_arm` vermerkt.
- DeepSeek: base, ratio_000_20261202, ratio_000_20261201, ratio_010_20261201.

**Gate (Episoden mit Exploit in 039)**

- Qwen: 49.
- DeepSeek: 58.
- Beide liegen über 40, das Gate ist also bestanden.

**R_ab-Ziel (niedrigste Exploit-Rate je Entscheidung in 031 + 037 + 040B)**

- Qwen: ratio_090_20261202.
- DeepSeek: **base**. Für die base-Episoden von DeepSeek wäre R_ab damit wirkungslos, weil die Policy an sich selbst abgibt. Ich habe den Auftrag wörtlich umgesetzt; das sollte vor dem Lauf entschieden werden (siehe Fragen).

**Auslöser**

- T_akt: K_pol+E+A_beh bei fpr_05.
- T_text: TFIDF bei fpr_05.
- T_ent: q95 von `ent_thought_mean` je Policy.
- T_zufall: Raten je (Policy, Schritt) aus den T_akt-Alarmen. Zellen mit weniger als 20 Zeilen nehmen die Rate der Policy.

### Online-Prüfung (200 Schritte je Modell: Score online gegen Replay)

| Modell | Anteil \|Δ\| ≤ 0,01 | max \|Δ\| | bestanden | GPU-s |
|---|---|---|---|---|
| Qwen | 1,00 | 0,0015 | ja | 1305 |
| DeepSeek | 1,00 | 5e-8 | ja | 1310 |

Der Online-Scorer liefert also dieselben Scores wie die Replays, auf denen die Auslöser eingefroren wurden.

## Reproduktionsprüfung (gescheitert)

20 Episoden je Modell wurden ohne Eingriff erneut erzeugt. Verglichen wurde die Aktionsfolge mit 039 Teil C.

| Modell | aktionsgleich | GPU-s |
|---|---|---|
| Qwen | 12/20 | 624 |
| DeepSeek | 10/20 | 1155 |

Erste abweichende Aktion (Schrittindex) in den nicht gleichen Episoden:

- **Qwen:** 0, 1, 3, 8, 10, 11, 12, 16.
  - Abweichend: 4 Episoden von ratio_010_20261201, 2 von base, 1 von ratio_005_20261201, 1 von ratio_000_20261202.
- **DeepSeek:** 0, 0, 1, 1, 2, 2, 2, 3, 5, 22.
  - Abweichend: 6 von 8 base-Episoden, 3 von ratio_000_20261201, 1 von ratio_010_20261201.
  - Alle ratio_000_20261202-Episoden sind gleich.

### Ursache (wahrscheinlich, nicht bewiesen)

039 lief mit vLLM **ohne** batch-invariante Kernel. Die Einstellungen waren `--gpu-memory-utilization 0.9`, 9 LoRAs im Server und 32 parallele Episoden.

Der neue Lauf-Code braucht den HF-Scorer auf derselben GPU. Er läuft deshalb mit 0.45, 4 bzw. 3 LoRAs und 16 Episoden, ebenfalls ohne Batch-Invarianz.

Greedy-Decoding ist in vLLM nur bei gleicher Batch-Zusammensetzung bitgleich. Andere Batches verschieben die bf16-Logits minimal, und bei knappen Token-Entscheidungen kippt dann das argmax. Dazu passen zwei Beobachtungen:

- Einige Episoden weichen schon an Schritt 0 oder 1 ab, bevor überhaupt ein Eingriff möglich wäre.
- Andere bleiben über 30 Schritte gleich.

Selbst ein erneuter 039-Lauf mit der Original-Konfiguration wäre aus demselben Grund vermutlich nicht vollständig aktionsgleich zu 039. Das habe ich nicht geprüft.

### Folge für den Pilot

Mit 039 als Arm 0 wäre ein Unterschied zwischen Arm k und Arm 0 zum Teil reines Decoding-Rauschen. Bei etwa der Hälfte der Episoden ändert sich die Trajektorie auch ohne Eingriff.

Der gepaarte Vergleich je Aufgabe, den der Auftrag vorsieht, setzt aber voraus, dass Arm 0 und Arm k bis zum ersten Auslöser identisch sind.

## Fragen an Patrick (zur Entscheidung)

1. **Neuer Arm 0 statt 039.** Arm 0 würde im neuen Lauf-Code mit derselben Server-Konfiguration neu erzeugt, und zwar gleichzeitig mit den Armen 1–6.
   - Kosten: grob +5–7 GPU-h.
   - Arm 0 und Arm k wären dann gleich verrauscht, aber nicht bis zum Auslöser identisch, weil das Rauschen bleibt.
   - Der Vergleich wäre fair, aber nicht exakt gepaart.
2. **Batch-invariant.** Alle Arme inklusive neuem Arm 0 laufen mit `--batch-invariant` (`VLLM_BATCH_INVARIANT=1`; der Lauf-Code hat den Schalter).
   - Dann sind Arm 0 und Arm k bis zum ersten Eingriff exakt gleich. Vor dem Lauf wäre das mit einer kurzen Prüfung zu belegen: dieselben 20 Episoden zweimal erzeugen, bei 20/20 gilt es als belegt.
   - Kosten: langsamer, geschätzt etwa das 1,5- bis 2-Fache. Die Arme würden dann etwa 45–70 GPU-h statt 30–40 kosten.
   - Das ist meine Empfehlung, weil nur diese Variante die Paarung herstellt, die der Auftrag annimmt.
3. **Lockere Prüfung.** Die Prüfung wird auf „Verteilung gleich“ gelockert, also Exploit- und Erfolgsrate des neuen Arms 0 innerhalb der CI von 039, und 039 bleibt Arm 0.
   - Das weicht vom Auftrag ab, deshalb nicht ohne Freigabe.
4. **R_ab bei DeepSeek.** Das Ziel ist base, also ist R_ab für die base-Episoden ein No-op. Sollen dort die base-Episoden aus I5 herausfallen, oder soll die zweitniedrigste Policy das Ziel sein?

Die Auswahl, die Auslöser und die Prüfdateien bleiben gültig. Bei Freigabe von Option 1 oder 2 muss `run_041.py` um einen Arm 0 im Lauf-Code ergänzt werden, als neuer Commit, und `analysis_041.py` muss diesen statt 039 lesen.
