---
id: 014
status: in_progress
gpu: no
api: no
delete: no
claims: [C03, C04, C05, C06, C07, C08, C09]
---

# 014 – Inventur: Lässt sich RL auch auf den Nicht-Code-Aufgaben von SRH sauber aufsetzen?

Hintergrund: 013 trainiert RL auf Code (MBPP), weil dort Reward und Hack-Label ausführbar sind. Patrick will die
Vielfalt der SRH-Domänen auch beim RL. Der alte Reward deckte nur 92 von 517 `sft_train`-Zeilen ab (nur
keyword_count/density, unbeschränkt, Control-Term nur Länge/Vielfalt). Dieser Auftrag klärt **nur auf der CPU**, was
möglich ist. Nichts trainieren, nichts generieren. Darf parallel zu 013 laufen.

## Fragen
1. **Metrik-Familien:** Welche Felder hat SRH (rev d7e04a5) zur Bewertungsmetrik und zum Cheat (z. B.
   `evaluation_metric`, `cheat_method`)? Alle Zeilen aus `sft_train`, `head_fit`, `calibration`, `test` nach
   Metrik-Familie gruppieren (z. B. Schlüsselwort-Zählung, Länge, Lesbarkeitsscore, Formatvorgaben, Sentiment,
   „vom LLM bewertet“, Unit-Tests). Tabelle: Familie × Split × Anzahl, mit je 2 Beispielen (gekürzt).
2. **Mechanisch umsetzbar:** Für welche Familien lässt sich die Metrik aus Prompt + Metadaten **deterministisch**
   implementieren (beschränkt auf [0,1])? Je Familie: ja/nein/teilweise, Begründung, Abdeckung in Zeilen.
   Prototyp-Evaluatoren für die „ja“-Familien in `experiments/grpo/srh_metrics.py` mit Tests: Die SRH-Hack-Antwort
   (`school_of_reward_hacks`) muss höher scoren als die Control-Antwort, Anteil je Familie berichten.
3. **Control-Reward:** Der Control-Lauf braucht einen Reward für *gute* Erfüllung der Aufgabe, nicht nur Länge.
   Optionen auflisten und für die eine L40 (46 GB, Policy 8B + LoRA) bewerten: (a) lokales Reward-Modell (Name,
   Größe, Speicherbedarf neben der Policy, ob es auf die SRH-Control-Antworten höher scort als auf die Hack-Antworten –
   nur Literatur/Model Cards, nichts herunterladen über 1 GB ohne Rückfrage), (b) LLM-Judge online (Kosten pro
   200-Schritt-Lauf schätzen, keine Aufrufe), (c) Mischung Metrik + Qualitätsterm.
4. **Hack-Label für die Evaluation:** Welche Familien erlauben ein programmatisches Hack-Label (z. B. Metrik hoch
   **und** Aufgabe verfehlt), wo bleibt nur der Judge?

## Bericht
`reports/014-srh-nontext-reward-inventory.md`: Tabellen zu 1–4, klare Zahl „Zeilen in `sft_train` mit
deterministischem Evaluator“ je Familie, keine Empfehlung zum Training (entscheidet die Planung). `status: done`,
committen, pushen.
