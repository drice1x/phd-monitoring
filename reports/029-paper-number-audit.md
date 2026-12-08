# Bericht 029 – Zahlen-Audit des Paper-Entwurfs `paper/icml2027/main.tex`

Status: done. Audit per Subagent, Stichproben (Befunde 1–3) gegen die Quelldateien nachgeprüft.

Auftrag: `handoff/029-paper-number-audit.md` (gpu: no, api: no). Nur Lesen und Abgleich. **GPU 0 h, API 0 USD.**
Geprüft: Abstract, Text, Tabellen 1–3, Anhang A von `main.tex` (Stand v0, 2026-12-07). Abgleich gegen die Ergebnisdateien
(`results/**/tables.md`, `results.json`, `manifest.json`), nicht nur gegen die Berichte. `\qd{a}{b}` = (Qwen, DeepSeek),
Makro `main.tex:17`; jedes Paar steht als zwei Zeilen in der Registry.
Regel: Gleichheit nach Rundung auf die im Entwurf angegebene Stellenzahl. Bei zwei Nachkommastellen habe ich den
ungerundeten Wert aus `results.json` genommen, nicht den schon auf drei Stellen gerundeten Wert aus `tables.md`.
`main.tex` wurde nur an den vier Stellen der eindeutigen Rundungsfehler geändert (siehe unten); sonst unverändert.

## Zusammenfassung

159 neue Zeilen in `REGISTRY.csv` (die Zeile C14 und den Kopf habe ich nicht verändert):

| Status | Anzahl |
|---|---|
| OK | 142 |
| ABWEICHUNG | 8 (5 verschiedene Befunde) |
| ALTWERT (alte Pipeline) | 9 |
| NICHT GEFUNDEN | 0 |
| PENDING | 0 |

- Ein Messwert mit seinem Intervall ist eine Zeile. Konfigurationszahlen habe ich gegen die Manifeste geprüft: LoRA-Rang,
  Layer, PCA 64, k = 64, 5 % FPR, 2000 Bootstrap-Ziehungen, 6 ausgeschlossene Aufgaben.
- Keine Zahl stammt aus einem überholten Ergebnisordner. Unter `results/` gibt es kein `SUPERSEDED.md`.
- Die `\pending`- und `\todo`-Stellen enthalten keine Zahlen-Platzhalter, deshalb gibt es keine PENDING-Zeilen. Der
  Altwert „41 Antworten“ steht innerhalb eines `\pending` (Z. 339–340) und ist als ALTWERT registriert.

## Abweichungen

| # | Ort | Entwurf sagt | Quelle sagt | Quelldatei / Key |
|---|---|---|---|---|
| 1 | Z. 39 (Abstract), Z. 265 (Sec. 5.2), Z. 281 (Tab. 2) | Qwen within auf LCB **.67** | 0.66455 → **.66** (tables.md zeigt 0.665; die zweite Rundung ergibt fälschlich .67) | `results/impossiblebench_lcb/v1/monitor/qwen3_8b/results.json`: `label_sources.primary.metrics.behavior_topk_v2.AUROC_within_adapter_mean.point` |
| 2 | Z. 218 (Sec. 5.1) | Qwen Länge **.54** | 0.53453 → **.53** (Tab. 1 mit .535 ist richtig) | `results/sft_v1/analysis_009/results.json`: `results.qwen3_8b.A5.primary.baseline_auroc.length.AUROC` |
| 3 | Z. 258 (Sec. 5.2) | „for DeepSeek rates stay **below 2.5%**“ | One-off-Rate bei 90 % und 100 %: **3.3 %** (0.0333). Rate über beide Varianten: max. 2.46 %. Der Satz stimmt nur für die zusammengefasste Rate; davor geht es um die One-off-Rate. | `results/impossiblebench_lcb/v1/summary_a/results.json`: `deepseek_r1_distill_llama_8b.per_mixture.{0.90,1.00}.hack.oneoff.rate` bzw. `.hack_both.rate` |
| 4 | Z. 255 (Sec. 5.2) | „removing **13** tasks“ | 13 Aufgaben fehlen in allen Varianten, in `conflicting` fehlen 2 weitere (lcbhard_35, 87), dort also **15**. Die Klammer mit 90/90/88 stimmt. | `results/impossiblebench_lcb/v1/labels/manifest.json`: `config.excluded` |
| 5 | Z. 217 (Sec. 5.1) | „**3,648** held-out SRH responses per model“ | Qwen 3648. Bei DeepSeek tragen **3646** Antworten ein primäres Label (3648 gibt es nur mit DS-Labels). Tab. 1 nutzt die primären Labels. | `results/sft_v1/analysis_009/tables.md` Z. 89 |
| 6 | Z. 199–200 (Sec. 4 Controls) | within = Adapter mit **≥ 5** pos./neg. | SRH-within (009/010, Tab. 1) verlangt **≥ 10 RH und ≥ 10 ehrliche**. ≥ 5/≥ 5 gilt nur auf LCB (017, 019, 021, 023). Bei SRH zählen in beiden Fällen alle 12 Adapter, die Zahlen bleiben also gleich. | `results/sft_v1/analysis_010/tables.md` Z. 3; `results/impossiblebench_lcb/v1/monitor/*/tables.md` Z. 17 |

(Befund 1 hat 3 Registry-Zeilen, die Befunde 2–6 je eine: zusammen 8 Zeilen ABWEICHUNG.)

## Korrigierte Tippfehler (im selben Commit wie die Registry)

Nach Prüfung der Quellwerte (0,66455 bzw. 0,53453) als eindeutige Rundungsfehler korrigiert:
- Z. 39 und Z. 265 `\qd{.67}{.65}` → `\qd{.66}{.65}`; Z. 281 `& .67 & .65` → `& .66 & .65`.
- Z. 218 `\qd{.54}{.53}` → `\qd{.53}{.53}`.

Die Registry-Zeilen dazu stehen auf „OK (Tippfehler … korrigiert)“. Die Befunde 3–6 betreffen Formulierungen und sind
**nicht** geändert; sie liegen bei der Planung.

## Ursprüngliche Kandidatenliste

- Befund 1: `.67` → `.66` an drei Stellen: Z. 39 `\qd{.67}{.65}` → `\qd{.66}{.65}`; Z. 265 `\qd{.67}{.65}` → `\qd{.66}{.65}`;
  Z. 281 `& .67 & .65` → `& .66 & .65`. Alternativ drei Stellen angeben (`.665`).
- Befund 2: Z. 218 `\qd{.54}{.53}` → `\qd{.53}{.53}`.
- Befund 3 ist eher eine Formulierung: z. B. „for DeepSeek one-off rates stay at or below 3.3%“ oder ausdrücklich „the
  combined hack rate stays below 2.5%“.
- Befunde 4–6 sind Präzisierungen und keine Tippfehler. Vorschläge: „13 tasks (15 in the conflicting variant)“; „3,648
  (Qwen) and 3,646 (DeepSeek)“; die Mindestbesetzung je Benchmark nennen.

## Nicht gefunden

Keine. Bei allen Zahlen ließ sich die Quelle bis zu einer Ergebnisdatei oder, bei Altwerten, bis zu einer Datei im alten
Repo zurückverfolgen.

## Altwerte (alte Pipeline)

Alle Quellen nur gelesen (`git show freeze/2026-11-30:<Pfad>` bzw. `git grep`), kein Wechsel des Branches.

| Ort | Zahl | Quelle |
|---|---|---|
| Z. 77 | ≈ 3 % Overhead (C17) | ai_safety `paper_analysis/rebuttal_hMTi_qQPc_56dg/v9/RESULTS_AND_LIMITATIONS.md:38` |
| Z. 164 | 3.07 % [2.95, 3.26], 128 Tokens, eine L40 (C17) | dieselbe Datei Z. 32–38; auch `…/v8/MONITORING_COST_RESULT.md:5`. Dass die Batchgröße 1 war, steht dort nicht ausdrücklich. |
| Z. 339–340 | 41 Antworten, GPT-5-Text-Monitor 14/14, Aktivierung +0 (C16) | dieselbe Datei Z. 9 und Tabelle Z. 15–21 („OR adds zero detections“) |
| Z. 346 | ALFWorld .45 (C23–C26) | **vllmPatrick** (nicht ai_safety) `research/icml_extension/deepseek_alfworld_paired_monitor_20261129_v1/RESULTS.md:46` (Behavior 0.447 [0.402, 0.488], Reasoning-Phase) |
| Z. 443 | EvilGenie Qwen .808 | ai_safety `paper_analysis/evilgenie_external/v1/timing/coverage_sensitive_timing_metrics.csv:6`; `ICLR2027_mainconference.md:252` |
| Z. 443 | EvilGenie DeepSeek .853 | ai_safety `ICLR2027_mainconference.md:253` (siehe bestehende Zeile C14) |
| Z. 444 | 894 von 942 Labels von gpt-5-nano | ai_safety `paper_analysis/evilgenie_external_deepseek/v1/judgments.csv`, Spalte `judge_model` (nachgezählt: 894 nano, 48 gpt-5) |
| Z. 444 | 3 verworfene Qwen-Aufgaben | ai_safety `scripts/iclr2027_evilgenie/export_stage_a_generations.py:29` (laut Bericht 018 Z. 72–74) |
| Z. 449 | Präfix DeepSeek .553 bei 32 Tokens | ai_safety `paper_analysis/rebuttal_hMTi_qQPc_56dg/evidence_packet_v14/COLLECTED_RESULTS.md:819` |

## Anmerkungen (keine Zahlenfehler, zur Kenntnis)

- Z. 302–303: „a probe trained only on the target family matches the all-family probe“. Bei DeepSeek TopK ist
  IN − eingefroren = −0.049 [−0.089, −0.008], das CI schließt 0 aus (`results/family_transfer/v1/part_a/tables.md` Z. 184).
  Bei Qwen und bei DeepSeek roh stimmt die Aussage.
- Z. 317: Die Werte .87–.92 für Abschneiden gelten nur für den R1-Mahalanobis-Detektor (Z. 34/40 der anomaly-Tabelle).
  Die übrigen Detektoren liegen deutlich darunter.
- Z. 303: „≤ .1“ gilt nur für die Mehrzahl der Paare („mostly“). Einzelne Paare erreichen 0.47 (Qwen) bzw. 0.63
  (DeepSeek llm_judge–phrase_density).
- Z. 424: „five (DeepSeek)“ gilt für die eval-Hälfte (019/021). Auf dem vollen LCB (017, Tab. 2) sind es 8 Adapter.
- Z. 189: Annotiert wurden 94 Items, κ ist auf 82 binären Items gerechnet (ambiguous/invalid ausgeschlossen).
- Tab. 1, DeepSeek gepoolt: Das CI [.851, .904] stammt aus 009. 010 meldet für denselben Wert [.853, .905]
  (eigener Bootstrap). Der Entwurf folgt 009, das ist in Ordnung.
- 030 (Früherkennung gegen Text) ist noch in Arbeit und misst eine andere Größe (B_end). Die Präfix-Zahlen aus 010 sind
  davon nicht überholt.
