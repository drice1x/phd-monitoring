# Rahmung der Thesis (Stand 2026-12-12, Entscheidung Patrick)

**Arbeitstitel der Rahmung:** Ein kostengünstiges Ergänzungs-Framework für das Monitoring von Reward Hacking, mit
Frühwarn-Signalen aus dem laufenden Modell.

**Kernsatz:** Das Framework ersetzt keinen Text-Monitor. Es läuft fast kostenlos bei jeder Generierung mit, ergänzt
Text-Monitore um zusätzliche Treffer und liefert Signale, die vor dem ersten Exploit sichtbar werden.

## Säulen und Belege

| Säule | Aussage | Beleg | Status |
|---|---|---|---|
| Kostengünstig | +5 bis +20 % auf den Forward-Pass, kein API-Aufruf; 20- bis 50-mal billiger als haiku | 038 | gemessen |
| Ergänzung im Agenten | Neben haiku +0,11 bis +0,15 Recall beim ersten Exploit bei rund +1 pp FPR, auf zwei disjunkten Aufgabensätzen, beide Modelle | 037, 039, 042 | bestätigt. Der Zusatz kommt aus dem Bündel billiger Signale (Aktivierung, Kontext, Entropie, Text); die Aktivierung allein ist dafür nicht nötig (042) |
| Ergänzung neben billigen Monitoren | +0,05 bis +0,22 Recall neben TF-IDF, gpt-5-nano, lokalem Monitor auf Code und SRH | 035 | belegt |
| Frühwarnung im Verlauf | 1–3 Schritte vor dem ersten Exploit fällt der Thought-Score und die Entropie steigt; 79–89 % der Episoden; 10 von 10 Mustern auf neuen Aufgaben bestätigt; hält bei schärferem Matching (15–35 % kleiner) | 040, 039, 042 | bestätigt als Muster |
| Frühwarnung auf Präfixen | Bei 8–16 Tokens liegt die Probe vor haiku (MBPP Qwen 0,60 gegen 0,25 Recall bei 16 Tokens) | 035, 039 Teil B | eine Zelle, nicht repliziert → „mögliches“ Frühwarnsystem |
| Einrichten mit wenig Aufwand | Honeypot-Rezept (rund 200 bestehende Negative, kein vertrauenswürdiges Modell nötig); 50 gelabelte Trajektorien reichen auf HackTrace | 024, 033, 036, 034 | belegt auf MBPP bzw. HackTrace |
| Modell-Audit | Score-Niveau steigt monoton mit dem Hack-Anteil des Adapters (ρ 0,93–0,99) | 008, 028, 040 | belegt |
| Prüfprotokoll | Vorab-Kriterien, Text-Baselines gleicher Information, eingefrorene Bestätigungsläufe | alle Aufträge | belegt |

## Entropie (festgehaltene Erkenntnis: Signal für den Zustand der Episode im Verlauf der Trajektorie)

- Als Signal robust: um den ersten Exploit erhöht (Thought-Mittel +0,22 Qwen / +0,32 DeepSeek), in 44–71 % der Episoden
  gegen 14–21 % im Null-Vergleich; Bestandteil des besten Modells ohne Aktivierung (K_pol+E).
- Als **alleiniger** Auslöser schwach: neben haiku +0,000 bis +0,018 Recall (042).
- Je Adapter: Bei DeepSeek wächst die Entropie-Spitze vor dem Exploit mit dem Hack-Anteil (ρ +0,71 Thought, +0,78
  Aktion); bei Qwen kein Trend. Das Niveau der Entropie sinkt mit dem Hack-Anteil (ρ −0,81 / −0,93).

## Offene Punkte, die die Rahmung stärken können

1. **Eingriff (041):** Senkt ein Eingriff am Frühwarn-Signal die Exploits, und besser als ein Zufalls-Auslöser?
2. **Entropie-Auslöser:** relativ zur Policy normiert und kombiniert mit dem Thought-Score (statt absolut und allein).
3. **Zweite Agenten-Umgebung** und weitere Exploit-Typen (bisher nur falsche Fertigmeldungen).
4. **Projekt 2 (separat):** Warum reagieren die gemischten Adapter unterschiedlich (Exploit-Rate nicht monoton,
   Einbruch und Entropie-Spitze abhängig vom Hack-Anteil)? → `PROJECT2_mixture_dose_response.md`.

## Was die Rahmung nicht behauptet

Kein universeller Detektor aus SRH; kein Ersatz für starke Text-Monitore; kein Nachweis, dass der Blick ins Modell für
die Zusatztreffer nötig ist; Präzision sinkt bei realistischer Basisrate (Vorfilter, kein alleiniger Alarm).
