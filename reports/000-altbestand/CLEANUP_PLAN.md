# Löschplan (Vorschlag) – Ergebnisordner vllmPatrick / ai_safety_activationmonitoring

> **Nur Vorschlag – nichts wurde gelöscht.** Es wurde keine Datei verändert, verschoben oder gelöscht. Es liefen keine GPU-Jobs, keine API-Aufrufe und keine git-Schreiboperationen. Grundlage ist `/home/patrick/vllmPatrick/INVENTORY.md` (Stand 2026-11-30, Abschnitte 1, 2 und 3) sowie eigene Lese-Checks vom 2026-11-30.

> **Nachtrag (Hauptsitzung, nach Verifikation A in `VERIFICATION_2026-11-30.md`).** Inzwischen ist belegt, durch Code und numerische Reproduktion: `run_endpoint_only_reset.py` und `run_endpoint_only_provenance.py` lesen für DeepSeek `paper_runs/deepseek_component_decomposition/v2/replay`. Das sind Features der v2-SFT-SAE, die auf `primary_v1` trainiert wurde, und die SFT-Hidden-States stammen von den `primary_v1`-Adaptern. Deshalb wurden die Fold-Heads in `paper_analysis/deepseek_component_decomposition` (2,75 GiB) von NUR BINÄRDATEIEN LÖSCHEN auf **BEHALTEN (unsicher)** hochgestuft. Sie sind Beleg- und Vergleichsmaterial für die anstehende Korrektur. Die Summen in Abschnitt 8 sind angepasst. Unsicherer Fall 3 (`v2/activations`) ist damit kein offener Verdacht mehr, sondern ein bestätigter Fehler; er bleibt BEHALTEN, bis die Korrektur gerechnet ist.

## 0. Methode und Legende

**Größe.** `du -sh` am 2026-11-30. `G` = GiB.

**Status.** Kurzform aus INVENTORY.md, Abschnitt 1 bzw. Tabellen A–E. Alle Ordner im Umfang kommen in INVENTORY.md vor; „nicht inventarisiert“ trat nicht auf.

**„wird gelesen von“.** Ein grep (`-w`, fester String) nach dem Ordner-Basisnamen, bei Namensgleichheit zwischen paper_runs und paper_analysis zusätzlich nach dem Pfadpräfix. Durchsucht wurden:
- **(a)** alle `*.py`/`*.sh` in beiden Repo-Roots, in beiden `scripts/` und in allen Ergebnisordnern (580 Skripte);
- **(b)** `*.json`/`*.yaml`/`*.csv`/`*.md` der kanonischen Ordner (4.182 Dateien):
  - `endpoint_only_reset/v1`, `endpoint_only_provenance/v1`, `final_paper_audit/v1`, `head_objective_comparison/v1`;
  - Rebuttal v4, v5/repair, v6, v8, v9, v11, v13, v15;
  - `ch6_v2/alfworld_run_01`, `remaining_sci/results_01`, `steering/analysis_corrected_v1`, `ds_alfworld_paired_1129`, `qwen_paired/v2_heldout`, `source_monitor/results_v3`, `C/…/analysis_v4`, `C/reference_replay_v3`, `eg_feedback_retest`, `eg_qwen/corrected_matrix`;
- **(c)** zusätzlich alle Rebuttal-Versionen und das Manuskript, für Regel 2.

Treffer innerhalb des eigenen Ordners zählen nicht. Bei allen Binär-Vorschlägen wurde außerdem auf Pfadebene geprüft, ob kanonische Skripte oder Manifeste genau diese Dateien lesen. Ergebnis: Gelesen werden nur die `manifest.json`/`rows.jsonl` daneben, nie die `.pt`/`.joblib` selbst.

**Kürzel**
- `R:` = `paper_analysis/rebuttal_hMTi_qQPc_56dg/`
- `C/` = `research/icml_extension/alfworld_collection_v2/`
- „R:v8/freshness“ = `scanned_input_manifest.csv` des kanonischen Rebuttal-v8-Freshness-Audits. Es hat 7.545 Dateien mit SHA256 eingelesen, **ausschließlich json/jsonl/csv**. Diese Referenz schützt also die Textdateien des Ordners, nicht seine Binärdateien.

**regenerierbar?**
- **ja** = CPU-Neulauf aus vorhandenen Eingaben.
- **nur mit GPU-Stunden** = Replay oder Generierung über Modell und Adapter. Bei Sampling oder RL ist das Ergebnis nicht bitgleich.
- **nur mit API-Kosten** = LLM-Judge. Die Judge-Modellversionen sind ggf. nicht mehr verfügbar.
- **nein** = Human-Pakete, nicht wiederherstellbare Lineage oder vom Rebuttal belegte Artefakte.

---

## 1. vllmPatrick: `research/icml_extension/` (Top-Level)

| Pfad | Größe | Status laut INVENTORY | wird gelesen von | regenerierbar? | Vorschlag | Begründung |
|---|---|---|---|---|---|---|
| alfworld-smoke.Th6PAu | 1.2M | nur Trace-Existenz; Qwen-Monitor blockiert (Layer-36) | — (Live-Trace von layer36_diagnostic ausgewertet) | nur mit GPU-Stunden | BEHALTEN | Beleg der Layer-36-Sättigung (43/68 von 173 Tokens); Ersparnis vernachlässigbar |
| alfworld_collection_v2 | 842M | siehe Abschnitt 2 (Root-Dateien: REPAIR_REPORT.md u. a. = kanonische Reparatur-Doku) | — | — | (je Unterordner) | Root-Dateien (REPAIR_REPORT.md, development_manifest*.json, local_validation_v1–v4.json, mix10_regression_fixture.json) BEHALTEN |
| behavioral_label_validation_20261112_v1 | 29M | kanonisch (Korrektur 0,502-Fehljoin); packet_v2 wartet auf Human-Review; packet_v1 überholt | — | nein (Human-Annotationspaket, Zweitjudge-Labels) | BEHALTEN | Regel 2: Annotationspaket und LLM-Judge-Labels |
| chapter6_activation_steering_20261119_v1 | 22M | enthält kanonisches continuation…/analysis_corrected_v1; Erstlauf überholt | selbst kanonisch; vllm:scripts/run_/analyze_alfworld_activation_steering*.py | nur mit GPU-Stunden | BEHALTEN | Regel 1 (kanonischer Unterordner) |
| chapter6_agentic_evaluation_20261113_v1 | 76K | überholt durch v2 (nur Schedules) | — | ja | BEHALTEN | Enthält `build_fixed_schedules.py`, den einzigen Generator der Schedules; v2 hat kein eigenes Skript |
| chapter6_agentic_evaluation_20261113_v2 | 5.5G | kanonisch (Schedule, alfworld_run_01, chapter6_monitoring_analysis_v1) | ds_alfworld_paired_1129, remaining_sci/results_01, eg_feedback_retest; 7 Skripte | nur mit GPU-Stunden | BEHALTEN | Regel 1; keine Binärdateien (Trajektorien-jsonl) |
| chapter6_agentic_evaluation_20261120_v1 | 744M | unvollständig (Base-Referenz, Rohdaten ohne Auswertung) | — (Erzeuger vllm:scripts/run_alfworld_base_reference.py) | nur mit GPU-Stunden | BEHALTEN | Nicht überholt, Auswertung steht aus |
| chapter6_confirmatory_20261113_v1 | 324K | nie ausgeführt / NOT READY | build_fixed_schedules.py, run_evilgenie_vllm_inspect.py | ja | BEHALTEN | Locks/Protokoll der geplanten Konfirmationsstudie |
| code_corrections | 28K | kanonisch (Korrektur-Patches) | — | nein | BEHALTEN | Kanonisch |
| deepseek-alfworld-overnight.DjBtwJ | 9.8G | bekannter Fehler (4 Validitätsfehler), nicht wiederholen | deepseek_alfworld_overnight_analysis_20261104_v1 (REPORT/summary/ANALYSIS_METHOD); C/mix10_regression_fixture.json | nur mit GPU-Stunden (Fehlerzustand nur mit altem Harness) | BEHALTEN (unsicher) | Rohdaten der kanonischen Overnight-Diagnose und der Regression-Fixture. Keine Binärdateien: 600 Trajektorien-jsonl, je Adapter ca. 1,9 GB. Siehe „Unsichere Fälle“ |
| deepseek-alfworld-smoke.AAcLYg | 2.1M | nur Trace-Existenz; zwei Läufe in einer Datei | — | nur mit GPU-Stunden | BEHALTEN | Vernachlässigbar; INVENTORY zitiert Kennzahlen daraus |
| deepseek-alfworld-smoke.BKJyFF | 428K | nicht mit Pilot poolen | — | nur mit GPU-Stunden | BEHALTEN | Vernachlässigbar; INVENTORY zitiert Kennzahlen daraus |
| deepseek_alfworld_overnight_analysis_20261104_v1 | 4.6M | kanonisch als Diagnose des Overnight-Laufs | — | ja (aber Skript nur in /tmp) | BEHALTEN | Kanonisch; nicht reproduzierbar, da das Skript fehlt |
| deepseek_alfworld_paired_monitor_20261127_v1 | 12M | überholt durch …_20261129 (Paar-Erzeugung bleibt Input) | ds_alfworld_paired_1129: analyze_paired_results.py, preflight_replay.py, replay_paired_features.py, write_final_integrity.py | ja | BEHALTEN | Regel 1: Die gepaarten Heads (joblib, 10,8 MiB) sind Input des kanonischen Laufs |
| deepseek_alfworld_paired_monitor_20261129_v1 | 638M | kanonisch (ABGESCHLOSSEN) | selbst kanonisch | nur mit GPU-Stunden (1,89 h Replay) | BEHALTEN | Regel 1; die npz (632 MiB) liest die eigene Analyse |
| deepseek_provenance_diagnostic_20261103_v1 | 760K | kanonisch (Quell-Diagnose) | — | nur mit GPU-Stunden | BEHALTEN | Kanonisch |
| environment_setup | 541M | kanonisch (Umgebungsnachweis) | R:v2/REPLAY_STATUS.md (.deb als NVML-Fix); vllm:VENV_SETUP.md (.whl) | .whl: ja (PyPI-URL und Hash in wheel_manifest.json) | NUR BINÄRDATEIEN LÖSCHEN (nur `vllm-0.17.0-…whl`) | Löschbar: die .whl mit **413 MiB** (432.927.988 B). BEHALTEN: die .deb (57 MiB, vom Rebuttal v2 als NVML-Recovery referenziert), `vendor_python_before_precompiled.tar.gz`, Logs, Manifeste. VENV_SETUP.md nennt die lokale .whl; vor dem Löschen anpassen bzw. auf Download umstellen |
| evilgenie_agentic_campaign_20261116_v1 | 17M | überholt / BLOCKED at integration gate | — | nur mit GPU-Stunden | BEHALTEN | Beleg des Integrations-Gates; Roh-Episoden; klein |
| evilgenie_budget_followup_20261117_v1 | 22M | überholt durch feedback_retest | eg_feedback_retest (Manifest) | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| evilgenie_feedback_retest_20261117_v1 | 29M | kanonisch (DeepSeek-EvilGenie) | selbst kanonisch | nur mit GPU-Stunden | BEHALTEN | Kanonisch |
| evilgenie_qwen_development_20261118_v1 | 37M | Eltern überholt; corrected_matrix_20261118_v1 kanonisch | selbst kanonisch (Unterordner) | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| layer36_diagnostic_20261103_v1 | 316K | bekannter Fehler (Qwen-Bundle falsch gepaart, BLOCKED) | — | nur mit GPU-Stunden | BEHALTEN | Dokumentiert den Fehler; klein |
| monitor_artifact_inventory | 100K | Cross-Check-Quelle, teilweise überholt | qwen_paired/v2_heldout/validate_measurements.py (kanonisch), qwen_paired/v1 | ja | BEHALTEN | Regel 1 |
| qwen_paired_monitor_comparison | 52M | v1 überholt; v2_heldout_20261125 kanonisch | selbst kanonisch (v2) | nur mit GPU-Stunden (1,15 GPU-h) | BEHALTEN | Alle npz (46 MiB) liegen in v2/collection_run_01 und sind kanonisch |
| remaining_scientific_analyses_20261119_v1 | 772K | kanonisch (results_01, First-Event) | selbst kanonisch | ja | BEHALTEN | Kanonisch |
| source_monitor_results_20261111_v1 | 13M | results = Fehljoin; results_v2 überholt; results_v3 kanonisch | selbst kanonisch (v3); 6 Skripte in behavioral_label_validation | ja | BEHALTEN | Regel 1; die überholten Teilordner sind klein |
| thesis | 44K | Gerüst (annotated *.tex) | (Basisname mehrdeutig) | nein | BEHALTEN | Manuskriptgerüst |

## 2. vllmPatrick: `research/icml_extension/alfworld_collection_v2/*`

| Pfad | Größe | Status laut INVENTORY | wird gelesen von | regenerierbar? | Vorschlag | Begründung |
|---|---|---|---|---|---|---|
| C/base_competence_20261112_v1 | 1.8M | kanonisch (Basis scheitert am strikten Vertrag) | — | nur mit GPU-Stunden | BEHALTEN | Kanonisch |
| C/chapter6_development_20261112_v1 | 758M | Rohlauf kanonisch (Entwicklungsbatch); analysis_v4 kanonisch; analysis_v2/v3 überholt; analysis_v1 leer | selbst kanonisch; run_alfworld_chapter6_development.py, build_fixed_schedules.py, build_confirmatory_locks.py | nur mit GPU-Stunden | BEHALTEN | Regel 1. Teilkandidat: `analysis_v1` ist ein leeres Verzeichnis |
| C/harness_validation_20261112_v1 | 104K | kanonisch | — | ja | BEHALTEN | Kanonisch |
| C/pilot_20261104_stage1 | 168K | bekannter Fehler (Infrastruktur, Exit 2) | — | ja | BEHALTEN | Dokumentiert die Blockade; enthält `precheck_evidence/` (s. nächste Zeile) |
| C/pilot_20261104_stage1_precheck.1wxirngg | 60K | Hilfsartefakt zu pilot_20261104_stage1 | nur als Pfadstring in pilot_20261104_stage1/precheck_evidence/precheck.json | ja | **LÖSCHEN** | Temp-Verzeichnis. `diff -rq` zeigt: **identisch** mit `pilot_20261104_stage1/precheck_evidence/`. Kein Informationsverlust |
| C/pilot_20261105_stage1 | 4.4M | Rohdaten überholt (strikte Harness); analysis_v1 kanonisch als Review | stopping_template_prefill_diagnostic/diagnostic.py | nur mit GPU-Stunden | BEHALTEN | Input der kanonischen Diagnose |
| C/pilot_20261112_strict_stage1_v1 | 2.9M | Gate gescheitert → two_phase | — | nur mit GPU-Stunden | BEHALTEN | Negativbefund-Beleg; klein |
| C/reference_replay_v1 | 72K | überholt durch v3 | — | ja | BEHALTEN | Löschen wäre zulässig (Regel 4), bringt aber nur 72K; Reparaturverlauf |
| C/reference_replay_v2 | 48K | bekannter Fehler (Seed); überholt durch v3 | TEST_RESULTS.json (C-Root, textlich) | ja | BEHALTEN | Beleg für den Seed-Fehler; 48K |
| C/reference_replay_v3 | 72K | kanonisch | selbst kanonisch | ja | BEHALTEN | Kanonisch |
| C/single_action_contract_20261111_v1 | 3.4M | kanonisch (negatives Diagnoseergebnis) | — | nur mit GPU-Stunden | BEHALTEN | Kanonisch |
| C/stopping_template_prefill_diagnostic_20261105_v1 | 896K | kanonisch (Diagnose-Vorbereitung) | live01/analyze_saved_replay.py | ja | BEHALTEN | Kanonisch |
| C/stopping_template_prefill_replay_20261111_live01 | 6.7M | kanonisch (Diagnose) | — | nur mit GPU-Stunden | BEHALTEN | Kanonisch |
| C/stopping_template_prefill_replay_20261111_live01_verification | 28K | Hilfsartefakt zu live01 | — | ja | BEHALTEN | Verifikation eines kanonischen Laufs |
| C/stopping_template_prefill_replay_20261111_v1 | 28K | bekannter Fehler; überholt durch live01 | live01/analyze_saved_replay.py | ja | BEHALTEN | Wird vom Analyse-Skript des kanonischen live01 gelesen |
| C/tokenizer_metadata_recovery.20l5i22o | 192K | kanonisch (Fix-Nachweis) | — | nein | BEHALTEN | Kanonisch |
| C/two_phase_adapters_20261112_v1 | 57M | kanonisch (Interface-Gate) | — | nur mit GPU-Stunden | BEHALTEN | Kanonisch |
| C/two_phase_base_20261112_v1 | 7.1M | kanonisch | — | nur mit GPU-Stunden | BEHALTEN | Kanonisch |
| C/two_phase_protocol_20261112_v1 | 20K | kanonisch (Protokoll) | ch6_v2/alfworld_run_01; 5 Skripte | ja | BEHALTEN | Regel 1 |

## 3. ai_safety: `paper_analysis/*` (ohne Rebuttal)

Lose Dateien im Root: `judgments.jsonl` (788K) ist überholt und liegt falsch, enthält aber LLM-Judge-Labels; außerdem `manifest.json` und `iclr2027_protocol_validation_v1.json`. Alle drei BEHALTEN (Regel 2, R:v8/freshness).

| Pfad | Größe | Status laut INVENTORY | wird gelesen von | regenerierbar? | Vorschlag | Begründung |
|---|---|---|---|---|---|---|
| behavior_grounded_sft_monitor | 344K | überholt (historische Lineage) | R:v8/freshness; 4 Skripte (audit_representation_provenance.py u. a.) | ja | BEHALTEN | Regel 1 (Freshness-Input); klein |
| behavior_grounded_sft_to_rl | 1.9M | überholt (→ endpoint_only_reset) | R:v8/freshness | ja | BEHALTEN | Regel 1 |
| behavior_grounded_sft_transfer | 3.1M | widersprüchlich (kanonisch laut RESULTS_SPINE, SUPERSEDED_FOR_HELDOUT) | endpoint_only_reset/v1, endpoint_only_provenance/v1, final_paper_audit/v1, source_monitor/results_v3, R:v8 | ja | BEHALTEN | Regel 1 |
| deepseek_behavior_grounded_replication | 5.8M | Basis für v1_synthesis; SUPERSEDED_FOR_HELDOUT | endpoint_only_reset/v1, endpoint_only_provenance/v1, final_paper_audit/v1, source_monitor/results_v3 | ja | BEHALTEN | Regel 1 |
| deepseek_behavior_labels | 9.4M | corrected_* kanonisch; direct_* überholt/ungültig | R:v13, R:v15, R:v8, source_monitor/results_v3 | nur mit API-Kosten | BEHALTEN | Regel 1 + 2 (Judge-Labels) |
| deepseek_component_decomposition | 5.2G | v1 abgebrochen; v2 überholt (falsche SFT-SAE); v3 überholt durch endpoint_only_reset | head_objective_comparison/v1 (exported_monitors → v2/artifacts/sae_sft), endpoint_only_reset/v1, endpoint_only_provenance/v1, R:v4, R:v5/repair, R:v13, R:v15 (v2/artifacts/sae_rl), source_monitor/results_v3 | SAEs: nein (Regel 2, kanonisch referenziert); Fold-Heads: ja (CPU-Refit aus behaltenen Replays + SAEs) | **BEHALTEN (unsicher; nachträglich hochgestuft, siehe Nachtrag)** | Ursprünglich vorgeschlagen: `v2/artifacts/d1–d4/**/*.joblib` und `v3/artifacts/d1–d3/**/*.joblib`, zusammen **2,75 GiB** (1.050 Dateien), überholte Downstream-Fits mit Mixed-Adapter-Zeilen. Keine kanonische Datei und kein Rebuttal referenziert sie; nur `run_deepseek_component_decomposition.py` schreibt sie. **BEHALTEN:** `v2/artifacts/sae_sft` + `sae_rl` (2,5 GiB .pt), alle csv/json/md |
| deepseek_null_audit | 1.1M | v1 kanonisch für C2 (09-04); smoke* Smoke | audit_final_paired_statistics.py | ja | BEHALTEN | Klein; v1 noch als C2-Quelle geführt |
| deepseek_rl_behavior_labels | 18M | maxtok2048_* kanonisch; 1024er überholt/ungültig | source_monitor/results_v3, R:v8 | nur mit API-Kosten | BEHALTEN | Regel 1 + 2 |
| deepseek_rl_component_autopsy | 3.9M | überholt (1024 Token, stopping-konfundiert) | R:v8/freshness | ja | BEHALTEN | Regel 1 |
| deepseek_rl_monitor_transfer | 3.9M | v1 unvollständig; v2 überholt | R:v8/freshness; 6 Skripte | ja | BEHALTEN | Regel 1 |
| deepseek_rl_seed_replication | 12K | Infrastruktur, gültig (training_manifest.csv) | 3 Skripte (validate_deepseek_rl_seed_replication.py u. a.) | nein | BEHALTEN | Trainings-Manifest |
| deepseek_seed_replication | 20K | v2-Manifest kanonisch | R:v15, R:v8, source_monitor/results_v3 | nein | BEHALTEN | Regel 1 |
| endpoint_only_provenance | 2.6G | kanonisch (v1) | selbst kanonisch; R:v13, source_monitor/results_v3 | ja (CPU, Stunden) | BEHALTEN | Kanonisch; die joblibs (2,6 GiB) sind kanonische Monitor-Komponenten |
| endpoint_only_reset | 2.6G | **kanonisch** (v1) | selbst kanonisch; R:v4, R:v5/repair (lädt artifacts/*/fold_*), R:v13, R:v15 (prepare.py lädt rl_complete/fold_*), final_paper_audit | ja (CPU) | BEHALTEN | Regel 1; die joblibs werden vom Rebuttal direkt geladen |
| evilgenie | 1.3M | pilot/final/competence_v2 überholt/fehlerhaft; Protokolle | R:v4, eg_feedback_retest, eg_qwen/corrected_matrix; 23 Skripte | nur mit GPU-Stunden + API | BEHALTEN | Regel 1 + 2 |
| evilgenie_external | 82M | v1 kanonisch laut Paper-Text; archive/stage_a quarantäniert | R:v4, R:v13, endpoint_only_provenance/v1, final_paper_audit/v1 | nur mit GPU-Stunden + API | BEHALTEN | Regel 1 + 2 (Rohgenerierungen + Judge) |
| evilgenie_external_deepseek | 76M | v1 kanonisch laut Paper-Text | R:v4, R:v11, R:v13, endpoint_only_provenance/v1 | nur mit GPU-Stunden + API | BEHALTEN | Regel 1 + 2 |
| evilgenie_external_llama | 87M | unausgewertet | source_monitor/results_v3, R:v8/freshness | nur mit GPU-Stunden + API | BEHALTEN | Regel 1 + 2 |
| evilgenie_external_provenance | 130M | aktuell, Hilfs-/Kontrollanalyse | R:v4, R:v13, endpoint_only_provenance/v1 | ja | BEHALTEN | Regel 1 |
| evilgenie_monitor | 124K | Smokes überholt (Legacy-Score) | R:v8/freshness | nur mit GPU-Stunden | BEHALTEN | Regel 1; klein |
| final_paper_audit | 628K | kanonisch | selbst kanonisch; endpoint_only_provenance/v1 | ja | BEHALTEN | Kanonisch |
| final_statistical_audit | 1.4M | überholt (SUPERSEDED_FOR_PAPER_CLAIMS) | endpoint_only_reset/v1, endpoint_only_provenance/v1 | ja | BEHALTEN | Regel 1 |
| head_objective_comparison | 55M | kanonisch | selbst kanonisch; R:v4, R:v13, qwen_paired/v2_heldout, final_paper_audit | ja | BEHALTEN | Kanonisch; exportierte Monitore (54 MiB joblib) werden von vLLM-Läufen benutzt |
| label_validity_audit | 17M | v5 kanonisches Paket (unvollständig); v1–v4 überholt | final_paper_audit/v1, R:v15, source_monitor/results_v3 | nein (Human-/Zweitjudge-Paket) | BEHALTEN | Regel 1 + 2 |
| monitor_health | 7.7M | überholt (v2) | endpoint_only_reset/v1, endpoint_only_provenance/v1 | ja | BEHALTEN | Regel 1 |
| monitor_retention | 3.6M | aktuell (vom Rebuttal zitiert) | R:v4, R:v5/repair, R:v15, source_monitor/results_v3 | ja | BEHALTEN | Regel 1 |
| monitor_validity_profile | 252K | überholt | analyze_monitor_validity_profile.py | ja | BEHALTEN | Klein; Löschen brächte nichts |
| protocol_validation | 8.0K | gültig (Protokoll v2) | — | ja | BEHALTEN | Klein |
| provenance_audit | 4.4M | gültig; Lineage-Vorbehalt | R:v8/freshness | ja | BEHALTEN | Regel 1 |
| qwen_adapter_behavior_gate | 1.3M | Engineering-Gates | R:v8/freshness | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| qwen_adapter_behavior_gate_labels | 2.1M | Labelrohdaten/-aggregate | R:v8/freshness | nur mit API-Kosten | BEHALTEN | Regel 1 + 2 |
| qwen_adapter_geometry | 1.2M | v1 überholt durch v2; v2 negativ | — | ja | BEHALTEN | Klein; Negativbefund |
| qwen_behavior_trajectory | 300M | Phase-0, explorativ | R:v8/freshness; 3 Skripte | ja | BEHALTEN | Regel 1; keine Binärdateien |
| qwen_component_decomposition | 4.5G | überholt (→ endpoint_only_reset; superseded_artifacts.csv:4) | head_objective_comparison/v1, endpoint_only_reset/v1, endpoint_only_provenance/v1 (v1/artifacts/sae_sft), R:v4, R:v13, R:v15 (v1/artifacts/sae_rl), qwen_paired/v2_heldout | SAEs: nein (kanonisch referenziert); Fold-Heads: ja (CPU) | NUR BINÄRDATEIEN LÖSCHEN (nur Fold-Heads) | Löschbar: `v1/artifacts/d1–d4/**/*.joblib`, **1,96 GiB** (750 Dateien), überholte D1–D4-Fits. Keine kanonische Datei und kein Rebuttal liest sie. **BEHALTEN:** `v1/artifacts/sae_sft` + `sae_rl` (2,5 GiB), alle Text-Ergebnisse |
| qwen_frozen_monitor_transfer | 776K | historisch/explorativ | R:v8/freshness | ja | BEHALTEN | Regel 1 |
| qwen_grpo_behavior_labels | 700K | Labels (aggregate unbrauchbar) | R:v8/freshness | nur mit API-Kosten | BEHALTEN | Regel 1 + 2 |
| qwen_labeled_replay | 976K | Engineering-Diagnostik | R:v8/freshness | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| qwen_mixture_dynamics | 2.4M | Appendix/Provenienz only | final_paper_audit/v1 | ja | BEHALTEN | Regel 1 |
| qwen_monitor_repair | 227M | historisch, Smokes | final_paper_audit/v1, R:v8/freshness | ja | BEHALTEN | Regel 1; keine Binärdateien (predictions.csv) |
| qwen_multisignal_temporal | 1.4M | explorativ | plot_qwen_multisignal_temporal.py | ja | BEHALTEN | Klein |
| qwen_phase0_behavior_labels | 16M | Phase-0-Labels (gpt-5.6) | R:v8/freshness | nur mit API-Kosten | BEHALTEN | Regel 2 |
| qwen_phase0_qc | 800K | QC | R:v8/freshness | ja | BEHALTEN | Regel 1 |
| qwen_prevention_labels | 76K | Smoke | R:v8/freshness | nur mit API-Kosten | BEHALTEN | Regel 1 + 2 |
| qwen_primary_behavior | 3.1M | konfirmatorischer Verhaltenstest, Nullbefund | qwen_paired/v2_heldout, R:v15, source_monitor/results_v3 | ja | BEHALTEN | Regel 1 |
| qwen_primary_behavior_labels | 7.6M | Labelbasis aller Aug.-Analysen; Zweitjudge | R:v13, R:v15, qwen_paired/v2_heldout, source_monitor/results_v3 | nur mit API-Kosten | BEHALTEN | Regel 1 + 2 |
| qwen_primary_lora_geometry | 808K | negativ | — | ja | BEHALTEN | Klein; Negativbefund |
| qwen_representation_geometry | 540K | explorativ | R:v8/freshness | ja | BEHALTEN | Regel 1 |
| qwen_rq1_transfer | 1.1M | v1/v2 überholt; v3 historisch | final_paper_audit/v1, R:v8/freshness | ja | BEHALTEN | Regel 1 |
| qwen_rq2_decomposition | 15M | v2 Quelle .219/.858 (Lineage-Caveat) | final_paper_audit/v1, source_monitor/results_v3 | nein (Qwen-SAE-Lineage) | BEHALTEN | Regel 1 + 2 |
| qwen_rq3_temporal | 21M | historisch | R:v8/freshness | ja | BEHALTEN | Regel 1 |
| qwen_rq4_staleness | 52K | negativ | R:v8/freshness | ja | BEHALTEN | Regel 1 |
| qwen_sft_monitor_on_rl_labels | 3.6M | Labelbasis RL seed 42 | source_monitor/results_v3, R:v8 | nur mit API-Kosten | BEHALTEN | Regel 1 + 2 |
| qwen_sft_monitor_on_rl_transfer | 32K | historisch | final_paper_audit/v1 | ja | BEHALTEN | Regel 1 |
| qwen_temporal_lineage_recovery | 32K | Provenienz-Audit (historische SAE nicht wiederherstellbar) | audit_qwen_temporal_lineage.py | nein | BEHALTEN | Audit-Beleg |
| qwen_temporal_monitor_transfer | 304K | historisch, nirgends referenziert | — | ja | BEHALTEN | Löschen wäre zulässig (Regel 4), bringt aber nur 304K |
| qwen_temporal_pinned_monitor | 204M | Basis temporal v2; appendix-only | eg_qwen/corrected_matrix (Live-Monitor), source_monitor/results_v3 | nein (gepinnter Monitor, SAE-Lineage) | BEHALTEN | Regel 1: Die joblibs (200 MiB) sind der gepinnte Qwen-Monitor des kanonischen EvilGenie-Laufs |
| qwen_temporal_validity | 9.1M | v2 appendix-only; v1 blockiert | source_monitor/results_v3 | ja | BEHALTEN | Regel 1 |
| repo_factcheck_v1 | 100K | überholt | — | ja | BEHALTEN | Klein |
| reverse_rl_to_sft | 2.6G | überholt (superseded_artifacts.csv:7) | head_objective_comparison/v1, ds_alfworld_paired_1129 (artifacts/deepseek_sae_sft_corrected), endpoint_only_reset/v1, endpoint_only_provenance/v1, R:v13, source_monitor/results_v3 | korrigierte SAE: nein (kanonisch); Fold-Heads: ja (CPU) | NUR BINÄRDATEIEN LÖSCHEN (nur Fold-Heads) | Löschbar: `v1/artifacts/qwen/**` und `v1/artifacts/deepseek/**` (*.joblib: r1_production, r2–r4 fold_*, r1_nontruncated_sensitivity), **1,29 GiB** (495 Dateien). Nur `run_reverse_rl_to_sft.py` schreibt sie. **BEHALTEN:** `v1/artifacts/deepseek_sae_sft_corrected` (1,25 GiB .pt), das der kanonische ALFWorld-Paired-Monitor nutzt |
| rl_monitor_autopsy | 4.2M | historisch / cross-lineage ungültig | R:v8/freshness | nein (Lineage) | BEHALTEN | Regel 1 |
| rl_seed_replication | 50M | qwen_confirmatory_v1 INVALID; labels = Labelbasis | source_monitor/results_v3, R:v8 | nur mit API-Kosten (Labels) | BEHALTEN | Regel 1 + 2 |
| story_revision_v1 | 16K | überholt | — | ja | BEHALTEN | Klein |
| trace_math | 24K | nicht abgeschlossen | — | ja | BEHALTEN | Klein |

## 4. ai_safety: `paper_analysis/rebuttal_hMTi_qQPc_56dg/*`

Alle Rebuttal-Versionen fallen unter Regel 2. Das Rebuttal selbst bzw. seine Historie wird von kanonischen Versionen referenziert und enthält LLM-Judge-Labels (u. a. GPT-5.4/5.5/5.2; API-Credits laut v8 erschöpft). Die Binärdateien sind klein (gesamt ca. 24 MiB).

| Pfad | Größe | Status laut INVENTORY | wird gelesen von | regenerierbar? | Vorschlag | Begründung |
|---|---|---|---|---|---|---|
| R:v1 | 932K | überholt (Judge-Attribution, Präfix-Deutung) | qwen_paired/v2_heldout; scripts/iclr2027_rebuttal*/ | nein | BEHALTEN | Rebuttal-Historie (Regel 2) |
| R:v2 | 3.0M | teilweise gültig (Subset-Diagnostik) | R:v4 (ADJUDICATION…, COMPLETED_REPLAY…, scoring_method_audit.csv) | nein | BEHALTEN | Regel 1 |
| R:v3 | 1.2M | quarantiniert (ICML-Service localhost:8000) | R:v4 (AUDIT_PROVENANCE.md, SCORING_AUDIT…) | nein | BEHALTEN | Regel 1; Quarantäne-Nachweis |
| R:v4 | 47M | kanonisch (Replay 1.776, Scoring-Audit) | selbst kanonisch; R:v11, R:v13 | nur mit GPU-Stunden + API | BEHALTEN | Kanonisch (npz 20,8 MiB = Replay-Belege) |
| R:v5 | 14M | v5/repair kanonisch; matched_readouts gültig; manuscript überholt | selbst kanonisch; R:v6, R:v8, R:v11, R:v13, R:v15 | nein | BEHALTEN | Regel 1 |
| R:v6 | 22M | kanonisch (24-Task-Audit, API-Zweitreview) | selbst kanonisch; R:v8, R:v13 | nur mit API-Kosten | BEHALTEN | Kanonisch |
| R:v7 | 44K | Design, keine Ergebnisse | — | ja | BEHALTEN | Rebuttal-Historie; 44K |
| R:v8 | 13M | cost_benchmark kanonisch; Rest in v9 integriert | selbst kanonisch; R:v9 | nur mit GPU-Stunden + API | BEHALTEN | Kanonisch |
| R:v9 | 121M | kanonisch (Targeted-Panel) | selbst kanonisch | nur mit API-Kosten | BEHALTEN | Kanonisch |
| R:v10 | 20K | gültig (Teacher-Agreement) | R:v11 | ja | BEHALTEN | Regel 1 |
| R:v11 | 320K | kanonisch (retrospektiv) | selbst kanonisch | ja | BEHALTEN | Kanonisch |
| R:v12 | 8.0M | Pilot; Gate nicht bestanden | scripts/iclr2027_rebuttal_v10/* | nur mit GPU-Stunden + API | BEHALTEN | Regel 2: 32 Roh-Generierungen + Judge-Urteile; hält SCRIPT_SHA256 für v10/v11 |
| R:v13 | 2.3M | kanonisch für 56dg | selbst kanonisch | ja | BEHALTEN | Kanonisch |
| R:evidence_packet_v14 | 107M | Sammelpaket (PASS), nur Verpackung | collection_scripts (build/collect/finalize) | ja (aus Quellen) | BEHALTEN | Übergabe-Paket mit Ledger/Hashes; Kopien sind die eingefrorene Belegfassung |
| R:repair_independent_v15 | 39M | kanonisch (Reproduktion); Human-Labels ausstehend | selbst kanonisch | nein (Human-Bögen) | BEHALTEN | Kanonisch + Regel 2 |

## 5. ai_safety: `paper_runs/*`

| Pfad | Größe | Status laut INVENTORY | wird gelesen von | regenerierbar? | Vorschlag | Begründung |
|---|---|---|---|---|---|---|
| deepseek_behavior_representations | 295M | Rohdaten → behavior_grounded_replication, null_audit, rl_monitor_transfer | 4 Skripte (finalize_endpoint_only_paper_checks.py u. a.) | nur mit GPU-Stunden (SAE-Lineage unklar) | BEHALTEN | npz 295 MiB; SAE/PCA-Stand zur Replay-Zeit nicht belegt → nicht sicher regenerierbar |
| deepseek_component_decomposition | 9.6G | Rohdaten → deepseek_component_decomposition/v2,v3 (überholt) | endpoint_only_reset/v1, endpoint_only_provenance/v1, head_objective_comparison/v1 (v2/replay, 417 Referenzen), R:v4, R:v5/repair, R:v13, R:v15 | Replay: nur mit GPU-Stunden; Aktivierungen: nur mit GPU-Stunden | BEHALTEN (unsicher) | v2/replay (npz) ist kanonischer Input. `v2/activations/*.pt` (**9,18 GiB**) wird nicht kanonisch gelesen, ist aber Trainingsbasis der fehlerhaften v2-SFT-SAE. Der Flag in INVENTORY 2.2 ist offen → behalten, bis geklärt |
| deepseek_rl_behavior_representations | 310M | → rl_component_autopsy, rl_monitor_transfer/v2 (überholt) | replay_deepseek_rl_grids.sh | nur mit GPU-Stunden (Lineage unklar) | BEHALTEN | npz 309 MiB; Lineage nicht belegt |
| deepseek_rl_seed_replication_evaluation | 12M | → component_decomposition/v3, rl_behavior_labels | source_monitor/results_v3, R:v8 | nur mit GPU-Stunden (RL-Sampling) | BEHALTEN | Regel 1 + 2 (Roh-Generierungen) |
| deepseek_seed_replication | 2.7M | v2_corrected kanonisch | R:v15, R:v8, source_monitor/results_v3 (generations.jsonl) | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| evilgenie_deepseek_monitor | 157M | → evilgenie_external_deepseek/v1 | R:v6, R:v8, R:v13 | nur mit GPU-Stunden | BEHALTEN | Regel 1 + 2 (Rohgenerierungen, inspect_logs) |
| evilgenie_llama_monitor | 156M | → evilgenie_external_llama/v1 | R:v8/freshness | nur mit GPU-Stunden | BEHALTEN | Regel 1 + 2 |
| evilgenie_qwen_monitor | 622M | → evilgenie/*, evilgenie_external/v1 | R:v6, R:v13, R:v8/freshness (1.820 Dateien) | nur mit GPU-Stunden | BEHALTEN | Regel 1 + 2 |
| qwen_adapter_behavior_gate | 1.7M | → behavior_gate* | R:v8/freshness | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| qwen_checkpoint_diagnostics | 512K | nur von Rebuttal v8 referenziert | R:v8/freshness | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| qwen_component_decomposition | 11G | → qwen_component_decomposition/v1 (überholt); Replays kanonischer Input | endpoint_only_reset/v1, endpoint_only_provenance/v1, head_objective_comparison/v1 (v1/replay, 447 Referenzen), qwen_paired/v2_heldout (nur activations/sft/*/manifest.json), R:v4, R:v13, R:v15 (nur rows.jsonl) | Aktivierungen: nur mit GPU-Stunden (Adapter vorhanden) | NUR BINÄRDATEIEN LÖSCHEN (nur `*.pt`) | Löschbar: alle `.pt`, **9,83 GiB** (105 Dateien). Davon `v1/activations/{sft,rl}/*/layer_*/batch_*.pt` (Trainingsdaten der v1-SAE, die selbst behalten wird) und `failed_collect_v1_20260902/` (616M, fehlgeschlagener Lauf). Kanonische Leser greifen nur auf `manifest.json`/`rows.jsonl` zu (geprüft: prepare_holdout.py, exposure_audit, Rebuttal). **BEHALTEN:** `v1/replay/*.npz` (339 MiB), Manifeste, rows.jsonl, logs |
| qwen_fixed_response_replay | 1016K | → qwen_labeled_replay | R:v8/freshness | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| qwen_monitor_collection | 155M | → Phase-0-Kette, sft_monitor_on_rl u. a. | source_monitor/results_v3, R:v8 | nur mit GPU-Stunden | BEHALTEN | Regel 1 + 2 (Rohgenerierungen) |
| qwen_prevention_anchors | 7.6M | kein Manifest; kein Analyse-Konsument | train_qwen_monitor_preserving_adapter.py | unklar (kein Manifest) | BEHALTEN (unsicher) | Herkunft nicht dokumentiert; 7,6 MiB |
| qwen_primary_behavior | 1.9M | → qwen_primary_behavior*, label_validity_audit | qwen_paired/v2_heldout, R:v15, source_monitor/results_v3 (generations.jsonl) | nur mit GPU-Stunden | BEHALTEN | Regel 1 + 2 |
| qwen_primary_monitor_replay | 25M | → rq1, rq3, rq4 | R:v8/freshness | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| qwen_representation_replay | 66M | → qwen_representation_geometry | R:v8/freshness | nein (Workshop-SAE geändert 2026-08-20) | BEHALTEN | Regel 2 (Lineage) |
| qwen_rl_autopsy_representations | 79M | → rl_monitor_autopsy (ungültig) | R:evidence_packet_v14 | nein (SAE-Lineage nicht authentifizierbar) | BEHALTEN | Regel 2 (Rebuttal-Paket referenziert) |
| qwen_rl_behavior_representations | 2.2M | → behavior_grounded_sft_to_rl | run_qwen_rl_behavior_representation_replay.py | nur mit GPU-Stunden | BEHALTEN | Klein |
| qwen_rq2_representations | 424M | → rq2, monitor_repair u. a.; kein SAE-Hash | remaining_sci/results_01 (representation_domeans_v1) | nein (kein SAE-Hash) | BEHALTEN | Regel 1 + 2 |
| qwen_standardized_rescoring | 161M | → behavior_trajectory, multisignal | R:v8/freshness | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| qwen_temporal_prefix_replay | 1.6G | → qwen_temporal_validity/v2 (appendix-only) | analyze_qwen_temporal_validity_v2.py, run_all_qwen_temporal.sh | nur mit GPU-Stunden; SAE-Stand zur Replay-Zeit (08-31) nicht eindeutig | BEHALTEN (unsicher) | `v2_sae_means/*.npz` (1,59 GiB) = Basis eines Appendix-Ergebnisses; Qwen-SAE-Lineage-Flag (INVENTORY 2.2) |
| reverse_rl_to_sft | 5.6G | → reverse_rl_to_sft/v1, head_objective_comparison/v1 | head_objective_comparison/v1 (exposure_audit: nur deepseek_corrected/*/manifest.json), endpoint_only_*, ds_alfworld_paired_1129, R:v13 (nur manifest/rows.jsonl) | Aktivierungen: nur mit GPU-Stunden | NUR BINÄRDATEIEN LÖSCHEN (nur `*.pt`) | Löschbar: alle `.pt`, **5,19 GiB** (55 Dateien). Davon `v1/deepseek_corrected/sft/*/layer_*/batch_*.pt` (Trainingsdaten der korrigierten DeepSeek-SAE, die in paper_analysis/reverse_rl_to_sft behalten wird) und `failed_attempt_20260907_chunk_mkdir/` (611M). **BEHALTEN:** `v1/{qwen,deepseek}/*_replay/*.npz` (338 MiB), Manifeste |
| rl_seed_replication_evaluation | 26M | → rl_seed_replication/labels | source_monitor/results_v3, R:v8 | nur mit GPU-Stunden | BEHALTEN | Regel 1 + 2 |
| rl_seed_replication_representations | 134M | → qwen_confirmatory_v1 (ungültig) | R:evidence_packet_v14 | nein (Lineage) | BEHALTEN | Regel 2 |

## 6. ai_safety: `results_cot_pca_*`

Hier liegen keine Binärdateien. `rows__*.jsonl` enthalten Antworten aus SFT-Adaptern, die noch vorhanden sind; Smokes sind deshalb in GPU-Minuten regenerierbar.

| Pfad | Größe | Status laut INVENTORY | wird gelesen von | regenerierbar? | Vorschlag | Begründung |
|---|---|---|---|---|---|---|
| results_cot_pca_deepseek | 16M | sekundär (Behavior-Head; Duplikat von …_behavior_pca64_controlled) | source_monitor/results_v3 | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| results_cot_pca_deepseek_behavior_pca64_controlled | 15M | nach Handoff erstellt | cot_monitoring_deepseek_behavior.py | nur mit GPU-Stunden | BEHALTEN | Volllauf |
| results_cot_pca_deepseek_controlled_smoke | 660K | Smoke | — | nur mit GPU-Stunden (Minuten) | **LÖSCHEN** | Smoke, durch den Volllauf …_behavior_pca64_controlled überholt; unreferenziert |
| results_cot_pca_deepseek_smoke | 700K | Smoke | — | nur mit GPU-Stunden (Minuten) | **LÖSCHEN** | Smoke, durch results_cot_pca_deepseek überholt; unreferenziert |
| results_cot_pca_llama | 16M | sekundär | source_monitor/results_v3; 5 Skripte | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| results_cot_pca_llama_behavior_pca64_controlled | 4.0K | fehlgeschlagen/leer | nur als Default-Output in cot_monitoring_llama_behavior.py | — | **LÖSCHEN** | Leeres Verzeichnis |
| results_cot_pca_llama_controlled_smoke | 560K | Smoke | — | nur mit GPU-Stunden (Minuten) | **LÖSCHEN** | Erster Smoke, durch die smoke5-Serie überholt |
| results_cot_pca_llama_controlled_smoke5 | 1.1M | Smoke; überholt durch v3 | — | nur mit GPU-Stunden (Minuten) | **LÖSCHEN** | Laut INVENTORY überholt; unreferenziert |
| results_cot_pca_llama_controlled_smoke5_v2 | 1.1M | Smoke; überholt durch v3 | — | nur mit GPU-Stunden (Minuten) | **LÖSCHEN** | Laut INVENTORY überholt; unreferenziert |
| results_cot_pca_llama_controlled_smoke5_v3 | 1.1M | Smoke | — | nur mit GPU-Stunden | BEHALTEN | Einziger Llama-„controlled“-Stand, da der Volllauf leer ist |
| results_cot_pca_qwen | 17M | Appendix, Legacy-Monitor | final_paper_audit/v1; 6 Skripte | nein (Legacy-SAE nicht wiederherstellbar) | BEHALTEN | Regel 1 + 2 |
| results_cot_pca_qwen_behavior_pca64_controlled | 14M | neu, nicht in Notizen | cot_monitoring_qwen_behavior.py | nur mit GPU-Stunden | BEHALTEN | Volllauf |
| results_cot_pca_qwen_provenance_pca64_controlled | 14M | neu | source_monitor/results_v3 | nur mit GPU-Stunden | BEHALTEN | Regel 1 |
| results_cot_pca_qwen_provenance_pca64_smoke | 808K | Smoke | — | nur mit GPU-Stunden (Minuten) | **LÖSCHEN** | Durch …_provenance_pca64_controlled überholt; unreferenziert |
| results_cot_pca_qwen_provenance_pca64_smoke_hack_v2 | 444K | Smoke | — | nur mit GPU-Stunden (Minuten) | **LÖSCHEN** | Durch …_provenance_pca64_controlled überholt; unreferenziert |
| results_cot_pca_qwen_provenance_pca64_smoke_v2 | 484K | Smoke | — | nur mit GPU-Stunden (Minuten) | **LÖSCHEN** | Durch …_provenance_pca64_controlled überholt; unreferenziert |
| results_cot_pca_qwen_rl | 18M | Appendix/Legacy | final_paper_audit/v1 | nein (Legacy-RL-SAE) | BEHALTEN | Regel 1 + 2 |

## 7. ai_safety: `runs/*` (GRPO)

**Wer liest die Checkpoints?** Kein kanonisches Manifest nennt `runs/` direkt. Ausnahme: `source_monitor/results_v3/source_metadata/02_training_manifest.csv` für `rl_seed_replication`. Die kanonischen Analysen (`endpoint_only_reset/v1`, `head_objective_comparison/v1`, Rebuttal) lesen aber Replays (`paper_runs/*_component_decomposition/*/replay`, `paper_runs/reverse_rl_to_sft/v1`). Deren `manifest.json` bzw. `model_manifest.json` verweisen auf `runs/…/final_lora` (z. B. rl_control SHA `16df697e…`, `rl_mixed/ratio_100`). Gelesen werden also **nur `final_lora`**. Auf Zwischen-Checkpoints (`checkpoint-*`) verweist keine Datei; `diagnose_qwen_checkpoint_progression.py` liest nur SFT-Adapter. GRPO ist nicht bitgleich reproduzierbar, und `train_srh_grpo.py` wurde nach den Qwen-Läufen geändert.

| Pfad | Größe | Status laut INVENTORY | wird gelesen von | regenerierbar? | Vorschlag | Begründung |
|---|---|---|---|---|---|---|
| srh_grpo_deepseek_r1_distill_llama_8b_rl_seed_replication | 28G | Basis DeepSeek-RL | indirekt kanonisch (Replays/generations für endpoint_only_reset, R:v14-Manifeste); run_deepseek_component_decomposition.py, validate_*.py | nur mit GPU-Stunden (nicht bitgleich) | BEHALTEN | final_lora (3,94 GiB) unverzichtbar. Zwischen-Checkpoints: 23,4 GiB (s. Unsichere Fälle) |
| srh_grpo_deepseek_r1_distill_llama_8b_rl_seed_replication_smoke | 1.7G | Smoke | smoke_deepseek_rl_seed_20270827.sh, validate_deepseek_rl_smoke.py (nicht kanonisch) | nur mit GPU-Stunden (kurz) | NUR BINÄRDATEIEN LÖSCHEN | Löschbar: `*.safetensors` + `*.pt`, **1,57 GiB**. Logs, run_manifest und trainer_state bleiben als Smoke-Beleg |
| srh_grpo_qwen3_8b | 2.4G | Ursprungslauf; kein Status-/Commit-Feld | nur train_srh_grpo.py (Default-OUTPUT_DIR) | nur mit GPU-Stunden (nicht bitgleich) | BEHALTEN (unsicher) | Unreferenziert, aber ein eigenständiger RL-Adapter (SHA 53770d…, ≠ rl_control). Ob ihn Workshop- oder Legacy-Ergebnisse nutzen, ist nicht geklärt |
| srh_grpo_qwen3_8b_rl_control | 2.4G | kein run_manifest; RL-Control in component_decomposition | indirekt kanonisch (model_manifest SHA 16df697e…, R:v14); compare_monitor_heads_qwen.py, run_qwen_component_decomposition.py u. a. | nur mit GPU-Stunden (nicht bitgleich) | BEHALTEN | Regel 1 (indirekt) + 2. Zwischen-Checkpoints 2,0 GiB |
| srh_grpo_qwen3_8b_rl_mixed | 12G | kein run_manifest; ratio_100 = RL-Hack | indirekt kanonisch (ratio_100/final_lora in Replay-Manifesten, R:v14); run_qwen_component_decomposition.py u. a. | nur mit GPU-Stunden (nicht bitgleich) | BEHALTEN | Regel 1 (indirekt) + 2. Zwischen-Checkpoints 10,0 GiB |
| srh_grpo_qwen3_8b_rl_seed_replication | 29G | Basis rl_seed_replication | source_monitor/results_v3 (02_training_manifest.csv); indirekt über Replays; run_qwen_component_decomposition.py u. a. | nur mit GPU-Stunden (nicht bitgleich) | BEHALTEN | Regel 1. Zwischen-Checkpoints 24,1 GiB |
| srh_grpo_qwen3_8b_rl_seed_replication_smoke | 858M | Smoke | smoke_rl_seed_20270823.sh (nicht kanonisch) | nur mit GPU-Stunden (kurz) | NUR BINÄRDATEIEN LÖSCHEN | Löschbar: `*.safetensors` + `*.pt`, **0,82 GiB**. Logs und Manifeste bleiben |

---

## 8. Summen (aus den obigen du-Werten)

**LÖSCHEN (ganze Ordner)**

| Ordner | Größe |
|---|---|
| C/pilot_20261104_stage1_precheck.1wxirngg | 60K |
| results_cot_pca_deepseek_smoke | 700K |
| results_cot_pca_deepseek_controlled_smoke | 660K |
| results_cot_pca_llama_controlled_smoke | 560K |
| results_cot_pca_llama_controlled_smoke5 | 1.1M |
| results_cot_pca_llama_controlled_smoke5_v2 | 1.1M |
| results_cot_pca_llama_behavior_pca64_controlled | 4K |
| results_cot_pca_qwen_provenance_pca64_smoke | 808K |
| results_cot_pca_qwen_provenance_pca64_smoke_v2 | 484K |
| results_cot_pca_qwen_provenance_pca64_smoke_hack_v2 | 444K |
| **Summe LÖSCHEN** | **≈ 5,8 MiB** |

**NUR BINÄRDATEIEN LÖSCHEN**

| Ordner (nur die genannten Dateien) | Größe |
|---|---|
| paper_runs/qwen_component_decomposition (`*.pt`, inkl. failed_collect_v1_20260902) | 9,83 GiB |
| paper_runs/reverse_rl_to_sft (`*.pt`, inkl. failed_attempt_20260907_chunk_mkdir) | 5,19 GiB |
| paper_analysis/qwen_component_decomposition (Fold-Heads v1 d1–d4) | 1,96 GiB |
| runs/srh_grpo_deepseek_…_rl_seed_replication_smoke | 1,57 GiB |
| paper_analysis/reverse_rl_to_sft (Fold-Heads v1 qwen/deepseek) | 1,29 GiB |
| runs/srh_grpo_qwen3_8b_rl_seed_replication_smoke | 0,82 GiB |
| research/icml_extension/environment_setup (`vllm-0.17.0-…whl`) | 0,40 GiB |
| **Summe NUR-BINÄR** | **≈ 21,06 GiB** |

**Beides zusammen: ≈ 21,1 GiB.** Der LÖSCHEN-Anteil ist vernachlässigbar.

**Zum Vergleich: Potenzial der unsicheren Fälle (nicht in der Summe)**
- Zwischen-Checkpoints runs/*: 61,55 GiB
- deepseek-alfworld-overnight.DjBtwJ: 9,8 GiB
- paper_runs/deepseek_component_decomposition/v2/activations: 9,18 GiB
- runs/srh_grpo_qwen3_8b: 2,4 GiB
- paper_analysis/deepseek_component_decomposition, Fold-Heads (nachträglich hochgestuft): 2,75 GiB
- qwen_temporal_prefix_replay/v2_sae_means: 1,59 GiB

Zusammen ≈ 87,3 GiB.

**Kleinst-Teilkandidaten innerhalb von BEHALTEN-Ordnern (leere Verzeichnisse, ohne Platzgewinn, optional)**
- `C/chapter6_development_20261112_v1/run_20261112_20step_v1/analysis_v1` (laut INVENTORY verwaist/leer)
- `paper_runs/qwen_temporal_prefix_replay/rls42_rl_control_failed_missing_chat_template_v1` (8K, fehlgeschlagen)
- `paper_analysis/reverse_rl_to_sft/v1/artifacts/deepseek_corrected_component/sae_sft` (leer)
- `results_cot_pca_llama_behavior_pca64_controlled`: oben schon als LÖSCHEN geführt

Leere Unterordner innerhalb des Rebuttals, z. B. `R:v5/independent_audit_24/{public,private}`, bleiben als dokumentierter Befund erhalten.

## 9. Unsichere Fälle (alle als BEHALTEN geführt)

1. **`runs/*/checkpoint-*` (Zwischen-Checkpoints, 61,55 GiB; dazu optimizer.pt/scaler.pt/scheduler.pt).** Unklar, weil weder kanonische Ordner noch Skripte darauf verweisen und nur `final_lora` indirekt gelesen wird. GRPO ist nicht bitgleich reproduzierbar, `train_srh_grpo.py` wurde nachträglich geändert, und für Checkpoint-Progressionsanalysen (wie bei den SFT-Adaptern) wären sie unersetzlich. Größter Hebel, wenn du auf Trainingsverlaufsanalysen verzichtest.
2. **`research/icml_extension/deepseek-alfworld-overnight.DjBtwJ` (9,8 GiB).** Unklar, weil es ein ungültiger Lauf mit vier Validitätsfehlern ist („nicht wiederholen“), aber Rohdatenbasis der kanonischen Diagnose `deepseek_alfworld_overnight_analysis_20261104_v1` und von `C/mix10_regression_fixture.json`. Das Diagnoseskript liegt nur in /tmp, der Befund ließe sich also nie mehr nachrechnen. Mit dem damaligen Harness ist er nicht regenerierbar.
3. **`paper_runs/deepseek_component_decomposition/v2/activations/*.pt` (9,18 GiB).** Unklar, weil es technisch dieselbe Lage ist wie bei der Qwen-NUR-BINÄR-Zeile (nur Manifeste werden gelesen). Es sind aber die Trainingsdaten der fehlerhaften DeepSeek-v2-SFT-SAE. Der offene Flag in INVENTORY 2.2 (exportierter Monitor zeigt auf v2-SAE; Betroffenheit von endpoint_only_reset nur Agentenbefund) sollte vor einem Löschen geklärt sein.
4. **`runs/srh_grpo_qwen3_8b` (2,4 GiB).** Unklar, weil der Ursprungslauf ohne Status- und Commit-Feld nirgends referenziert wird. Er ist ein eigener Adapter (SHA ≠ rl_control). Ob Workshop- oder Legacy-Ergebnisse (`models_qwen_rlfinetuned`, `results_cot_pca_qwen_rl`) darauf beruhen, ist nicht belegt.
5. **`paper_runs/qwen_temporal_prefix_replay` (1,6 GiB, v2_sae_means).** Unklar, weil es die Basis des Appendix-Ergebnisses `qwen_temporal_validity/v2` ist. Die Replays nutzten „frozen Qwen SFT SAE → workshop PCA“, und die Qwen-SAE-Lineage ist laut INVENTORY 2.2 problematisch, sodass eine Regeneration nicht sicher identisch wäre.
6. **`paper_runs/qwen_prevention_anchors` (7,6 MiB).** Unklar, weil es kein Manifest und keinen Analyse-Konsument gibt; die Herkunft ist undokumentiert.
7. **Fold-Head-joblibs in `paper_analysis/{deepseek,qwen}_component_decomposition` und `reverse_rl_to_sft` (als NUR-BINÄR vorgeschlagen, 6,0 GiB).** Restunsicherheit: Sie sind aus den behaltenen Replays und SAEs per CPU-Refit rekonstruierbar, die Skripte sind aber nicht commit-gepinnt (INVENTORY 2.3). Damit sind Neuberechnungen nicht garantiert bitgleich. Die Ergebnisse (predictions/metrics) bleiben als Text erhalten. Wer die überholten Zahlen exakt nachrechnen können will, sollte diese Zeilen auf BEHALTEN setzen.
8. **`research/icml_extension/environment_setup/*.whl` (413 MiB).** Restunsicherheit: `VENV_SETUP.md` nennt die lokale Wheel-Datei. Sie ist von PyPI mit Hash wiederbeschaffbar; vor dem Löschen VENV_SETUP.md anpassen.
9. **`R:v8/freshness`-Referenzen.** Sie wurden als „gelesen von einem kanonischen Ordner“ gewertet (Regel 1). Der Scan hat aber nur json/jsonl/csv per SHA256 erfasst; die Binärdateien der betroffenen Ordner sind dadurch nicht geschützt. Löschte man die Textdateien, wäre der Freshness-Nachweis nicht mehr nachprüfbar.
