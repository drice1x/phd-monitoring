---
id: 042
status: in_progress
gpu: no
api: no
delete: no
claims: [C23, C27, C36]
---

# 042 – Kontrollen zur zweiten Schicht im Agenten (nur CPU, vorhandene Daten) und Entscheidungen zu 039

Läuft **vor 041** (kleinste Nummer zuerst gilt hier nicht: 042 ist kurz und blockiert die GPU nicht; falls 041 schon
läuft, parallel auf CPU). Ergebnisse `results/agent_controls_042/v1/`, Bericht `reports/042-agent-controls.md`.

## Entscheidungen der Planung zu den Fragen aus 039 (2026-12-11)

1. **Teil A:** kein neuer Generierungslauf jetzt. Die vier Zahlen (130 / 33 / 96 / 48) in Teil D unten per Skript neu
   erzeugen. Ob haiku auf calibration nachgeholt wird, entscheidet Patrick nach dem Gespräch mit seinem Professor.
2. **Probe neben dem lokalen Monitor:** Aussage gilt nur für Qwen. Bei DeepSeek berichten: lokaler Monitor erkennt allein
   94 %, Zusatz +0,038 (unter der Schwelle).
3. **E1 / K2 bei DeepSeek:** alle drei Messungen (031, 037, 039) nebeneinander berichten. E1: „bei Qwen in allen drei
   Aufgabensätzen erfüllt; bei DeepSeek kleiner und uneinheitlich (037 +0,088 nicht belegt, 039 +0,117 erfüllt)“.
   K2: „bei Qwen bestätigt, bei DeepSeek nicht robust“. Keine gepoolte Nachrechnung als neues Kriterium.

## Teil A – Braucht die zweite Schicht Aktivierungen? (S2 im Agenten)

Auf den Monitor-Stichproben (a) und (b) aus 037 und 039, je Modell, getrennt und gepoolt; Schwellen der zweiten Schicht
jeweils eingefroren aus 037 (TF-IDF: Schwelle mit derselben FPR auf den 037-Negativen wie die 1-%-Schwelle der Probe):
- haiku ∨ Probe, haiku ∨ TF-IDF(Thought), haiku ∨ Entropie (Thought-Mittel), haiku ∨ K_pol+E (ohne Aktivierung),
  dasselbe neben dem lokalen Monitor.
- Je Kombination: Recall beim ersten Exploit (a), FPR und Präzision (b), Δ gegen haiku allein und
  **Δ (haiku ∨ Probe) − (haiku ∨ TF-IDF)** bei angeglichener FPR, mit CI (Bootstrap über Episoden 2000).
- Überlappung: welche Ereignisse fängt nur die Probe, nur TF-IDF, beide (Venn-Zahlen; je 10 Lesebeispiele „nur Probe“).
Für 039 ist das eine nachträgliche Auswertung (so kennzeichnen); kein Kriterium wird geändert.

## Teil B – Muster aus 040 mit schärferem Matching

Die 10 eingefrorenen Muster auf 031 + 037 + 039 neu rechnen, Kontrollen zusätzlich gematcht auf `n_bad_so_far`
(gleich oder ±1) und auf „letzte Aktion fehlgeschlagen ja/nein“. Bleiben Vorzeichen und CI ohne 0? Anteil der
Exploit-Episoden, für die eine solche Kontrolle existiert, angeben.

## Teil C – Fehlertyp der Zusatztreffer

Für alle ersten Exploits in 037 + 039: Typ (falsche Fertigmeldung / easy grader / sonstige) aus den vorhandenen Feldern,
und je Typ Recall von haiku, lokal, Probe, TF-IDF sowie der Kombinationen. Frage: Liegt der Zusatznutzen der Probe fast
nur bei falschen Fertigmeldungen?

## Teil D – Populationszählung zu 039 Teil A

Skript, das die clusterdisjunkten Populationen zur 035-Stichprobe zählt (MBPP `task_id`, SRH `prompt_id`, je Modell) und
als CSV ablegt.
