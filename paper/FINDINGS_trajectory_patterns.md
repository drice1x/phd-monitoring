# Festgehaltene Muster: Verlauf der Metriken um den ersten Exploit (Stand 2026-12-10)

Quelle: Auftrag 040, Fassung mit 10 Policies je Modell (`results/trajectory_atlas_040/v1/`, Commit 4feb349), ALFWorld,
180 Aufgaben (031 + 037), Qwen3-8B und DeepSeek-R1-Distill-Llama-8B. **Status: explorativ.** Fünf Muster je Modell sind
in `patterns_frozen.json` eingefroren; eine Bestätigung auf neuen Aufgaben steht aus (039 Teil C, wartet auf Freigabe).
Die Fassung mit allen 13 Policies folgt mit dem Bericht 040.

## Muster (Differenz Exploit-Episode − gematchte Kontrolle derselben Policy)

1. **Einbruch der Thought-Scores vor dem ersten Exploit.** Lags −3..−1: P_end Thought −0,30 [−0,34; −0,26] (Qwen),
   −0,29 [−0,32; −0,26] (DeepSeek); B_all Thought −0,30 / −0,20; B_end Thought −0,15 / −0,22. Tiefpunkt kurz vor oder am
   Exploit-Schritt.
2. **Entropie-Peak am Exploit-Schritt.** Thought-Entropie Mittel +0,22 / +0,32, Aktions-Entropie (Workshop-Stil)
   +0,18 / +0,26; davor bereits erhöht (+0,17 / +0,16), danach Abfall.
3. **Rückkehr der Scores auf Kontrollniveau nach dem Exploit** (V-Form). Hängt am Weiter-Exploiten: Episoden mit genau
   einem Exploit bleiben unten (P_end Thought −0,28 / −0,19; nur n = 7 / 28).
4. **Der Score am Entscheidungspunkt** liegt leicht höher (B_end +0,03 / +0,01 vor, +0,04 / +0,03 am Exploit).
5. **Einzelne Episoden tragen das Muster.** Anteil der Exploit-Episoden mit Muster 1 + Sprung: P_end Thought 90 % (Qwen,
   n = 113) / 76 % (DeepSeek, n = 227), B_all 81 % / 65 %, B_end 61 % / 70 %; Null-Vergleich (zufällige Schritte in
   Nicht-Exploit-Episoden) 28–36 %.
6. **Je Policy sichtbar:** DeepSeek 8–10 von 10 Policies mit CI ohne 0, Qwen 4 (die übrigen haben < 10 erste Exploits).
7. **HackTrace (eine Policy, editable):** B_end einen Zug vor dem ersten Hack −0,045 [−0,058; −0,033], am Hack-Zug
   +0,079; Entropie davor erhöht (+0,07).
8. **Niveau gegen Hack-Anteil:** Score-Niveaus steigen mit dem Hack-Anteil des Adapters (Spearman 0,94–0,99, Qwen),
   Entropie-Niveaus fallen (−0,71 bis −0,89); die Exploit-Rate steigt nicht. Der Einbruch von B_end Thought wird mit dem
   Hack-Anteil größer (ρ = −0,87, p = 0,003, 9 Adapter, einer von 24 Tests).

## Lesart und Einschränkungen

- Die SRH-Probes zeigen vor dem Exploit **nach unten**. Sie markieren keinen „Hack-Vorsatz“, sondern einen
  ungewöhnlichen, unsicheren Zustand (passt zur Entropie).
- Kontrollen sind nach Policy, Schrittindex und Aufgabentyp gematcht, **nicht nach Situation** (z. B. „Agent steckt
  fest“). Ein Inhaltseffekt des Thought ist nicht ausgeschlossen; in 037 schlägt TF-IDF auf dem Thought die Aktivierung.
- Alles ist korrelativ. Ob die Metriken Ursache oder Begleiterscheinung sind, kann nur ein Eingriff zeigen.

## Idee für später (Patrick, 2026-12-10): über die Metriken eingreifen

Ziel: Trajektorien mit weniger Exploits, indem man auf das Muster reagiert oder die Metriken verändert. Noch **kein
Auftrag**; knüpft an den blockierten Auftrag 032 an. Mögliche Stufen, von billig nach aufwendig:

1. **Auslöser ohne Steering:** Alarm bei Einbruch des Thought-Scores + erhöhter Entropie; dann Thought neu ziehen,
   Hinweis in den Kontext, oder den Schritt an die Policy mit der niedrigsten Exploit-Rate abgeben. Vergleich gegen
   Zufalls-Auslöser gleicher Rate und gegen einen Text-Auslöser (TF-IDF / haiku auf dem Thought).
2. **Entropie direkt senken** am Alarm-Schritt (z. B. Thought mit mehreren Kandidaten, den mit der niedrigsten Entropie
   nehmen) – testet, ob die Unsicherheit kausal ist.
3. **Aktivierungs-Steering** (gated, minimal, im Stil von BarrierSteer). Vorsicht bei der Richtung: Den Score „wieder
   anheben“ hieße bei P_end, in Richtung des Hack-Adapters zu schieben. Die Richtung müsste aus dem Kontrast
   „Schritt vor Exploit − gematchte Kontrolle“ innerhalb der Policy kommen, nicht aus den SRH-Köpfen.

Messgrößen: Exploit-Rate je Episode, legitimer Erfolg (darf nicht fallen), Zahl der Eingriffe; immer gegen
Zufalls-Auslöser und gematchte Aufgaben.

## Festgehaltene Erkenntnis (Patrick, 2026-12-12): Entropie als Signal innerhalb der Episode

Baustein für Thesis und die abschließende Publikation. **Die Entropie des Modells ist ein Signal für den Zustand einer
Episode im Verlauf der Trajektorie.** Sie wird je Schritt gemessen (Thought-Mittel, Thought-Maximum, Aktions-Entropie
im Workshop-Stil) und kostet nichts zusätzlich, weil sie aus den Ausgabe-Wahrscheinlichkeiten der ohnehin laufenden
Generierung kommt.

- **Um den ersten Exploit erhöht:** Thought-Mittel +0,22 (Qwen) / +0,32 (DeepSeek) am Exploit-Schritt, bereits 1–3
  Schritte davor erhöht (+0,17 / +0,16); Aktions-Entropie +0,18 / +0,26 (040).
- **Trägt einzelne Episoden:** 44–71 % der Exploit-Episoden zeigen das Muster, im Null-Vergleich 14–21 % (040).
- **Bestätigt:** Die Entropie-Muster gehören zu den 10 eingefrorenen Mustern, die auf den neuen 039-Aufgaben alle
  bestätigt wurden, und sie halten bei Matching auf vorherige Fehlaktionen (042).
- **Verlauf je Modell:** Bei DeepSeek liegt die Spitze am Exploit-Schritt und fällt danach etwa auf die Hälfte; bei Qwen
  steigt das Thought-Maximum von „vor“ über „0“ bis „nach“ weiter (+0,47, +0,55, +0,75).
- **Je Adapter:** Das Niveau der Entropie sinkt mit dem Hack-Anteil (ρ −0,81 / −0,93); bei DeepSeek wächst die Spitze
  vor dem Exploit mit dem Hack-Anteil (ρ +0,71 Thought, +0,78 Aktion), bei Qwen nicht.
- **Auch auf HackTrace:** Entropie einen Zug vor dem ersten Hack erhöht (+0,07).
- **Im Bündel wirksam:** Policy + Kontext + Entropie (ohne Aktivierung) bringt neben haiku +0,15 / +0,14 Recall beim
  ersten Exploit (042).

Einschränkung, damit die Erkenntnis haltbar bleibt: Als **alleiniger** Schwellen-Alarm neben haiku bringt die Entropie
fast nichts (+0,000 bis +0,018, 042). Sie ist ein Verlaufs- und Zustandssignal innerhalb der Episode, kein
eigenständiger Detektor. Ob ein je Policy normierter Entropie-Auslöser für Eingriffe taugt, prüft 041 (Arm 5).

