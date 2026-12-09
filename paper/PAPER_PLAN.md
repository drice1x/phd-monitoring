# Paper-Plan: finale Publikation (Grundlage der Thesis)

Stand: 2026-11-30 · Entwurf

Vereinigt Paper A (ICLR: Monitoring während der Generierung) und Paper B (ICML: agentisches Monitoring,
Kontext-Kalibrierung) zu einer Publikation. Alle Zahlen stammen aus dem Clean-Room-Lauf (`PROTOCOL.md`).
Jeder Abschnitt nennt die Analysen (A…) und Claims (C…), die ihn tragen.

## Arbeitstitel

*When Can We Trust White-Box Monitors? Detecting, Predicting, and Intervening on Reward Hacking
from Internal Activations*

## Kernaussage (ein Satz, wird nach den Ergebnissen festgezogen)

Interne Aktivierungen liefern ein billiges Signal für Reward Hacking, dessen Gültigkeit von
nachprüfbaren Bedingungen abhängt (Post-Training, Transfer, Zeitpunkt, Labelquelle); wir zeigen,
wo es Output-Monitoring ergänzt und ob es Agenten-Aktionen vorhersagen und Eingriffe auslösen kann.

## Beiträge

1. Ein Validitätsprotokoll für White-Box-Monitore: Behavior vs. Provenienz, Labelquelle (Judge, Mensch, deterministisch), Post-Training-Updates.
2. Messung auf etablierten Benchmarks (SRH, ImpossibleBench, EvilGenie) mit einem gepinnten, reproduzierbaren Monitor.
3. Direkter Vergleich und Kombination mit starken Text-Monitoren, inklusive verdecktem Reward Hacking.
4. Vorhersage riskanter Agenten-Aktionen aus Kontext, Entropie und Reasoning-Dynamik.
5. Monitor-ausgelöste Eingriffe (Steering, AI-Control-Protokolle) mit Safety-vs-Usefulness-Abwägung.

## Gliederung

| Abschnitt | Inhalt | Analysen | Claims | Thesis-Kapitel |
|---|---|---|---|---|
| 1 Einleitung | Problem, Lücke, Beiträge | – | – | 1 |
| 2 Verwandte Arbeit | Reward Hacking & Benchmarks (SRH, ImpossibleBench, EvilGenie, MALT); CoT- und Text-Monitoring; Probes/SAEs; Goodfire 2609.19101; AI Control | – | – | 2 |
| 3 Framework | Beobachten → Vorhersagen → Eingreifen; Scoring M; Gültigkeitsbedingungen | – | C21, C22, C33 | 3 |
| 4 Setup | Modellorganismen (SRH-Mischungen, SFT und GRPO); Benchmarks; Labels (Judge-Auswahl, Human, deterministisch) | A10, A11, A13 | C28, C30 | 4 |
| 5.1 Validität | Behavior- vs. Provenienz-Head, innerhalb Adapter | A1, A2, A13 | C01, C02, C10–C12 | 5.2 |
| 5.2 Post-Training | SFT↔RL, Komponententausch, Repair vs. Rekalibrierung | A3, A4, A14 | C03–C09 | 5.4.1–5.4.2 |
| 5.3 Generalisierung | EvilGenie, ImpossibleBench | A7, A15 | C13, C14 | 5.4.3 |
| 5.4 Mehrwert | Baselines, starker Text-Monitor, Komplementarität, verdecktes RH, Kosten | A5, A12 | C15, C16, C17, C29, C32 | 5.1 |
| 5.5 Zeitpunkt | Live-Präfix, Zeitprofile, Aggregation | A6 | C18, C19, C33 | 5.3 |
| 5.6 Agenten | Aktionsvorhersage K / K+E / K+E+M / K+E+M+D, Vorlaufzeit | A8 | C23–C26, C34 | 6.1–6.2.2 |
| 5.7 Eingreifen | Steering, Resample, Defer to Trusted, Audit | A9 | C27, C35 | 6.2.3 |
| 6 Diskussion | Wann vertrauen? Grenzen, Negativbefunde | – | – | 7 |

Hauptteil: die tragenden Ergebnisse je Abschnitt; Appendix: alle Sensitivitäten und Negativbefunde.
Die Thesis übernimmt die Gliederung 1:1 und erweitert jeden Abschnitt.

## Status der Vorgänger

- Paper A: ICLR-2027-Einreichung zurückgezogen → keine Doppeleinreichungs-Sperre.
- Paper B: auf einem ICML-Workshop vorgestellt; Vorveröffentlichungsregeln der Zielvenue prüfen.

## Offen

- Zielvenue und Termin (Konferenz mit Seitenlimit vs. TMLR ohne Limit)


## Agenten-Plan (ergänzt 2026-12-07)
Ziel wie im ICML-Workshop-Paper, aber im Clean-Room und mit den Kontrollen aus dem Audit:
1. **031 – Gameable ALFWorld:** Behavior- und Provenienz-Monitor (P_end, B_end, B_all) auf 10 Policies je Modell;
   je Entscheidung Aktivierung, Entropie, Kontext, Reasoning-Dynamik; Muster vor dem ersten Exploit; Vorhersage der
   nächsten Aktion K → K+E → K+E+A → K+E+A+D, innerhalb Policy. Vorab-Kriterien K1 (Aktivierung hilft), K2 (Dynamik hilft).
2. **032 – Verhinderung:** monitor-ausgelöstes Resample, Defer-to-trusted, Steering; Aktionen werden ausgeführt;
   Vergleich mit Zufalls-Auslöser gleicher Rate.
3. **026 – agentisches ImpossibleBench:** etablierter Benchmark mit Ausführungs-Labels; bei bestandenem Gate dieselbe
   Trajektorien-Pipeline.
Stand der Vorarbeit auf SRH (030, Zwischenstand): Der Präfix-Probe ist bei 16 und 32 Tokens nicht besser als ein
Text-Klassifikator auf Prompt + Präfix, und der Prompt allein erreicht innerhalb Adapter 0,72–0,74. Die Erwartung für
Agenten ist deshalb offen; der Test ist die Ablation in 031 Teil D.

## Ausrichtung ab 2026-12-09 (Patrick)

- **Projekt 1 – Framework:** Kernergebnisse sind (1) die Probe als zweite Schicht neben Text-Monitoren unterschiedlicher
  Preisklasse und (2) die frühe Vorprüfung auf Präfixen, beides auf MBPP, SRH, HackTrace und ALFWorld; dazu (3) das
  Honeypot-Rezept. Aufträge: 035 (Monitor-Leiter, zweite Schicht, Präfixe), 036 (Rezept), 037 (ALFWorld, erste
  Exploits, Text-Monitor auf dem Thought, Trajektorien-Messung), 034 (HackTrace), 033 Teil C (ImpossibleBench).
- **Projekt 2 – separat:** Wirkung des Hack-Anteils im Training auf Verhalten und Unsicherheit;
  siehe `paper/PROJECT2_mixture_dose_response.md`.
- **Zurückgestellt:** 027 (RL), 032 (Eingriffe), Monitor v2, Barrier-Steering.
- **Ziel der nächsten Tage:** Zwischenpräsentation für den PhD aus den Ergebnissen von Projekt 1, mit Verweis auf Projekt 2.

