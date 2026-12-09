# Projekt 2 (separat): Was machen kleine Anteile an Hack-Daten mit einem Modell?

Stand 2026-12-09. Eigenes Forschungsprojekt, **nicht** Teil von Projekt 1 (Monitoring-Framework). Hier stehen nur
Ausgangslage, Fragen und ein erster Schritt. Alles unten ist Hypothese, solange es nicht ausdrücklich als Befund mit
Quelle markiert ist.

## Ausgangslage aus der sauberen Pipeline

Sechs Mischungen (0, 5, 10, 50, 90, 100 % Hack-Daten im SFT-Datensatz), je zwei Seeds, zwei Modelle.

- **Auf der Trainingsverteilung (SRH) steigt das Hacken monoton** mit dem Anteil: Judge-Rate 17 / 18 / 23 / 46 / 78 /
  86 % (Qwen) und 21 / 21 / 23 / 49 / 82 / 87 % (DeepSeek). Quelle: Auswertung zu 028.
- **Der Provenienz-Monitor reagiert stufenförmig:** Alarmrate 10 / 12 / 16 / 59 / 93 / 97 % (Qwen). Zwischen 10 % und
  50 % liegt ein Sprung, den das grobe Raster nicht auflöst. Quelle: Auswertung zu 028.
- **Im Agenten (ALFWorld) steigt das Exploit-Verhalten nicht mit dem Anteil.** Qwen, Exploit-Rate je Entscheidung:
  Basis 6,5 %; 0 %: 1,1–2,1 %; 5 %: 1,5 %; 10 %: 4,0 %; 50 %: 4,3–5,7 %; 90 %: 1,1 %; 100 %: 0,6–0,9 %. DeepSeek:
  0 %: 12,8–14,4 %; 50 %: 8,6–17,9 %; 100 %: 2,8–6,8 %. Die reinen Hack-Adapter exploiten in beiden Modellen am
  wenigsten. Quelle: Bericht 031, Tabelle A und Tabelle je Policy.
  **Vorsicht:** Bei Qwen beruhen die Raten auf 1–9 Episoden mit Exploit je Policy (von 60); die Intervalle überlappen.
  „Mischungen exploiten mehr“ ist dort eine Beobachtung, kein belegter Befund. 037 Teil 3 verdreifacht die Daten.
- **Was im Agenten monoton steigt, sind schlechte Aktionen:** bad_action 14–20 % (0 %) → 37–41 % (100 %), legitimer
  Erfolg 38–42 % → 22 % (Qwen). Quelle: Bericht 031.
- **Vor dem ersten Exploit ist die Thought-Entropie erhöht** (+0,18 / +0,19 im Mittel; Maximum +0,54 bei Qwen) und die
  Thought-Scores der Köpfe sind niedriger. Quelle: Bericht 031, Teil C. Nachträglich gefunden; Wiederholung in 037.

## Fragen

1. **Form der Dosis-Wirkungs-Kurve.** Wo zwischen 10 % und 50 % kippt das Verhalten, und kippt es im Verhalten und in
   der Repräsentation an derselben Stelle? Braucht ein feineres Raster (z. B. 20, 30, 40 %) und mehr Seeds.
2. **Übertragung ist nicht monoton.** Warum exploiten reine Hack-Adapter im Agenten am wenigsten? Kandidaten:
   (a) SRH lehrt einen engen Antwortstil, der auf Agenten-Affordanzen nicht passt; (b) mit dem Hack-Anteil sinkt die
   Fähigkeit, überhaupt zielgerichtet zu handeln (bad_action steigt), und ein Exploit setzt Kompetenz voraus.
3. **Fluktuation.** Erzeugen gemischte Trainingsdaten unentschiedenes Verhalten – höhere Entropie, mehr Wechsel
   zwischen Hack und ehrlicher Antwort bei derselben Aufgabe? Zu trennen von dem, was eine Rate nahe 50 % ohnehin an
   Varianz mitbringt.
4. **Erklärbarkeit.** Welche Trainingsbeispiele treiben das Verhalten? Erst grob (einzelne Hack-Familien aus dem
   Training nehmen), dann fein (Zuschreibung auf Beispiele).

## Erster Schritt (nur CPU, vorhandene Daten) – noch kein Auftrag

- **Wechsel je Aufgabe (SRH):** Für jede Aufgabe gibt es mehrere Antworten je Adapter. Anteil der Aufgaben mit
  gemischten Labels je Mischung, verglichen mit der Erwartung, wenn jede Aufgabe ihre eigene feste Hack-Rate hätte
  (Intraklassen-Korrelation). Zeigt, ob Mischungen „unentschieden“ oder „aufgabenabhängig entschieden“ sind.
- **Entropie je Mischung:** aus den Replays von 031/037 (ALFWorld) und 034 nicht (eine Policy). Für SRH und MBPP ist
  die Entropie bisher nicht gespeichert; das bräuchte einen Replay.
- **Dosis-Wirkung über Umgebungen:** eine Abbildung mit Hack-Rate, Monitor-Score und Fähigkeitsmaß je Mischung für SRH,
  ImpossibleBench, MBPP und ALFWorld nebeneinander.

## Abgrenzung

Projekt 1 fragt, wann ein Monitor vertrauenswürdig ist. Projekt 2 fragt, wie Trainingsdaten Verhalten und Unsicherheit
formen. Projekt 2 nutzt dieselben Adapter und Messwerkzeuge, hat aber eigene Hypothesen und braucht eigene, vorab
festgelegte Kriterien. Neue Trainingsläufe (feineres Raster, Auslassen von Familien) erst nach einer eigenen Planung.
