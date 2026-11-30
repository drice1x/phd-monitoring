# INVENTORY — Ergebnisordner, Flags und Zahlenregister (reine Lese-Inventur)

Stand: 2026-11-30. Erstellt ohne jede Änderung an bestehenden Dateien. Es liefen keine GPU-Jobs, Server, Trainings oder API-Aufrufe. Neu angelegt wurde nur diese Datei.

## 0. Umfang, Methode, Lesehinweise

**Abgedeckte Repos**
| Kürzel | Pfad | Git-Stand | Tracking der Ergebnisse |
|---|---|---|---|
| `vllm:` (dieses Repo) | `/home/patrick/vllmPatrick` | Branch `research/icml-fullpaper-audit`, HEAD `e40a3b2`, Baum dirty (`vllm/monitoring/*`, `gpu_model_runner.py`, `llama.py`, `start_vllm_monitor.sh` geändert) | **`research/` und `scripts/*.py` vollständig untracked** |
| `ai_safety:` | `/home/patrick/ai_safety_activationmonitoring` | HEAD `9549de6`, 249 Porcelain-Einträge | **`paper_analysis/`: 0 getrackte Dateien**; Analyse-Skripte im Root überwiegend untracked/modifiziert |

Das Rebuttal zu ICLR 2027 (Reviewer hMTi, qQPc, 56dg) liegt nicht in diesem Repo, sondern unter `ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/` (v1–v13, evidence_packet_v14, repair_independent_v15). Das Manuskript ist `ai_safety:ICLR2027_mainconference.md`. Beides ist deshalb mit inventarisiert.

**Methode.** Sechs parallele Lese-Durchläufe (A–F) haben die Ordner in Teilbereichen gesichtet. Jede Zeile beruht auf den Dateien im Ordner: RESULTS, REPORT, README, Manifeste, csv und json. „k. A.“ bedeutet, dass die Angabe nicht in den Dateien steht. Die Zahlen aus Abschnitt 4.1 und den Kernbefund zur SAE (3.1) habe ich zusätzlich selbst in den Quell-CSVs und -JSONs nachgeprüft.

**Einschränkungen**
- **Teil F** (Zahlenregister der Notizen, 826 Zahlen) wurde automatisch zugeordnet. Eine Zahl gilt als gefunden, wenn ein Quellwert auf die Notiz-Genauigkeit rundet und ein Nachbarwert aus derselben Notizzeile ebenfalls passt. Bei langen Prosa-Aufzählungen sind Fehlzuordnungen möglich. Nur die Pflichtbeispiele und die mit `[manuell]` markierten Zeilen wurden von Hand geprüft.
- **Dubletten.** Manche Ordner erscheinen in mehreren Teilen, etwa `monitor_artifact_inventory` als ältere Quelle zum Gegenprüfen.
- **„Kanonisch“** heißt: Laut den Dateien selbst oder einem späteren Audit ist dieser Ordner der aktuell maßgebliche Stand. Es ist keine wissenschaftliche Bewertung.
- **Ältere Inventur.** `vllm:research/icml_extension/monitor_artifact_inventory/INVENTORY.md` ist eine ältere, teils überholte Inventur und wird von dieser Datei nicht ersetzt.

**Gliederung**
1. Kurzfazit: kanonische Ordner je Strang
2. Querschnitts-Flags (Fehljoins, SAE- und Metadaten-Korrekturen, Pinning, Legacy-Scores, fehlende Reproduktionsskripte)
3. Ergebnisordner-Tabellen (Teile A–E), jeweils mit Detail-Flags und Kennzahlen
4. Zahlenregister: 4.1 Pflichtzahlen (selbst verifiziert), 4.2 Rebuttal, 4.3 Forschungsnotizen

---

## 1. Kurzfazit: maßgebliche Ordner je Strang

| Strang | Kanonisch | Überholt (Auswahl) |
|---|---|---|
| ALFWorld-Sammlung (DeepSeek) | `vllm:…/alfworld_collection_v2/chapter6_development_20261112_v1/run_20261112_20step_v1/analysis_v4`; `reference_replay_v3` | `analysis_v2`/`v3` (→ v4); `reference_replay_v1`/`v2` (→ v3, `REPAIR_REPORT.md:86`); `pilot_20261105_stage1` (Legacy-Fuzzy-Policy); Overnight `DjBtwJ` (vier Validitätsfehler, `RUN_PLAN.md:13–15`) |
| Kap. 6 Monitoring ALFWorld | `vllm:…/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1`; First-Event: `remaining_scientific_analyses_20261119_v1/results_01` | `chapter6_agentic_evaluation_20261113_v1` (nur Schedules); `chapter6_confirmatory_20261113_v1` (NOT READY, nie ausgeführt) |
| Kap. 6 Steering | `vllm:…/chapter6_activation_steering_20261119_v1/continuation_forward_owned_20261119_v1/analysis_corrected_v1` | Erstlauf (Warmup-Records am ersten Token); `continuation…/analysis` (nur nach Adapter gefiltert) |
| DeepSeek-ALFWorld, gepaarte Heads | `vllm:…/deepseek_alfworld_paired_monitor_20261129_v1` | `…_20261127_v1` |
| Qwen, gepaarte Heads | `vllm:…/qwen_paired_monitor_comparison/v2_heldout_20261125` | `v1` (alle 107 Prompts überlappen mit Fit und Kalibrierung, 0 Held-out-Antworten) |
| Source-Monitor | `vllm:…/source_monitor_results_20261111_v1/results_v3` | `results` (Fehljoin über den Origin-Seed); `results_v2` (fehlerhafte AP-Bootstrap-CIs) |
| EvilGenie (vLLM) | `evilgenie_feedback_retest_20261117_v1` (DeepSeek); `evilgenie_qwen_development_20261118_v1/corrected_matrix_20261118_v1` (Qwen). Beide blockiert bzw. geschlossen, 0 Erfolge | Integration → Budget-Followup → Retest; Qwen-Erstlauf |
| Paper-Hauptergebnis | `ai_safety:paper_analysis/endpoint_only_reset/v1` (Behavior); `endpoint_only_provenance/v1` (Provenienz); `final_paper_audit/v1`; `head_objective_comparison/v1` | `qwen_component_decomposition/v1`, `qwen_temporal_validity/v2` (laut `endpoint_only_reset/v1/superseded_artifacts.csv:4,7`); `deepseek_component_decomposition/v1–v3`; `final_statistical_audit/v1`; `monitor_health/v2`; `reverse_rl_to_sft/v1` |
| Ungültig für Paper-Claims | — | `rl_seed_replication/qwen_confirmatory_v1` (.587/.152 → .940/.757) und `rl_monitor_autopsy`: SAE-Lineage nicht authentifizierbar (`LINEAGE_RECOVERY.md:3`) |
| ICLR-2027-Rebuttal | v4 (Replay von 1.776 Antworten und Scoring-Audit), v5/repair (in v15 exakt reproduziert), v6, v8, v9, v11, v13 | v1–v3 (v3 unter Quarantäne: nutzte den ICML-Service auf localhost:8000); v14 = nur Verpackung; v15: unabhängige menschliche Labels ausstehend |
| Root-Notizen `ai_safety:` | `experiments_results_handoff.md`, `MANUSCRIPT_NUMBER_AUDIT.md` | `PAPER_CLAIMS.md`, `PROJECT_STATUS.md`, `FINALIZATION_STATUS.md`, `MANUSCRIPT_CLAIM_AUDIT.md` (Stand 2026-09-04; laut `MANUSCRIPT_NUMBER_AUDIT.md:52–54` durch den Endpoint-Reset überholt) |

---

## 2. Querschnitts-Flags (ausdrücklich markiert)

Belege mit Datei:Zeile stehen in den Detail-Flags der Teile A–E (Abschnitt 3).

### 2.1 Fehljoins
- **DeepSeek, historische AUROC 0,502.** Entstanden durch einen reinen ID-Join auf eine ältere 1024-Token-Generierung; 257 von 838 Texten weichen ab (`vllm:…/behavioral_label_validation_20261112_v1/LABEL_COMPARISON_AUDIT.md:7`). Korrigiert auf N=581 ergibt sich 0,675 mit Original-Labels und 0,405 mit dem zweiten Judge.
- **gpt-5.6-luna-Sensitivität DeepSeek SFT→RL.** Labels aus 1024-Token-RL-Antworten wurden über die ID an die 2048-Token-Population gejoint; nur 879 von 1284 Texten sind identisch (Teil C, eigene Prüfung des Agenten).
- **`generation_id` nicht eindeutig über RL-Seeds** (1860 Zeilen, 639 IDs). Korrekt nur mit Composite-Key (`ai_safety:run_qwen_component_decomposition.py:409`). Folge im Rebuttal v5: Qwen SFT→RL wurde als 427/51 eindeutige Antworten gezählt statt 1.240/96.
- **Weitere Fehljoins und Fehlzuordnungen**
  - `ai_safety:…/qwen_temporal_validity/v2/*_invalid_joined_fields.csv`: genullte Budget- und Längenfelder liegen neben den korrigierten Dateien.
  - `label_validity_audit/v1`: RL-Seed-ID-Join-Fehler (`README.md:5`).
  - `vllm:…/source_monitor_results_20261111_v1/results`: Join über den Origin-Seed.
  - `deepseek-alfworld-smoke.AAcLYg`: zwei Läufe in einer Trajektoriendatei (`VALIDATION_CHECKLIST.md:60`).
  - Labelkette `deepseek_primary_v2_direct_*`: gehört trotz ihres Namens zu den `primary_v1`-Adaptern; lose Kopien liegen in `paper_analysis/judgments.jsonl` und `manifest.json`.

### 2.2 Korrigierte bzw. falsche SAE- und Metadaten
- **DeepSeek-SFT-SAE aus `deepseek_component_decomposition/v2`.** Laut `v2/activation_manifest.json:16` auf Aktivierungen der ausgeschlossenen, tokenizer-fehlerhaften `primary_v1`-Adapter trainiert; korrigiert in v3 (siehe auch `REVERSE_TRANSFER.md:33`).
  - **Selbst verifiziert:** Der exportierte DeepSeek-Monitor verweist weiterhin auf `deepseek_component_decomposition/v2/artifacts/sae_sft` (`ai_safety:paper_analysis/head_objective_comparison/v1/exported_monitors/deepseek_sft/metadata.json:60`). `exposure_audit.csv:4` im selben Ordner nennt dagegen die korrigierte Quelle.
  - **Nur Agentenbefund, nicht selbst verifiziert:** Auch `endpoint_only_reset/v1` und `endpoint_only_provenance/v1` sollen über die v2-Replays betroffen sein. `run_endpoint_only_reset.py:279` und `run_endpoint_only_provenance.py:286` vermerken nur, dass in v2 „D1 and D2–D4 downstream fits used mixed-adapter rows“.
- **DeepSeek-Provenienzmonitor (ALFWorld).** Die Export-Metadaten nennen die falsche SAE (`vllm:…/deepseek_alfworld_paired_monitor_20261127_v1/RESULTS.md:38–48`). Die ältere `monitor_artifact_inventory/INVENTORY.md:22` führt den Monitor trotzdem als „VERIFIED AND USABLE“.
- **Qwen-SAE-Lineage**
  - Die SFT-SAE wurde am 2026-08-20 geändert, die PCA hat keine SAE-Prüfsumme (`qwen_temporal_validity/v1:7–11`).
  - Die historische SAE ist nicht wiederherstellbar (`qwen_temporal_lineage_recovery/LINEAGE_RECOVERY.md:3`). Der Replay-Fehler liegt bei 0,9895.
  - `saes_h8000_qwen_rlfinetuned` hat dieselben Metadaten wie die SFT-SAE (gleiches `save_root`), aber andere Gewichte.
  - `qwen_rq2_representations` hat keinen SAE-Hash.
- **Weitere Metadaten- und Konfigurationsfehler**
  - Tokenizer-Metadaten: Recovery in `vllm:…/alfworld_collection_v2/tokenizer_metadata_recovery.20l5i22o/`.
  - Sampled-Token-Alignment am 2026-11-03 korrigiert (`vllm:CODE_CORRECTION.md`). Ob die frühen Smoke-Läufe davor oder danach liefen, ist nicht belegt.
  - Mix05/Mix10 deklarieren eine bnb4-Base, serviert wurde BF16. Dazu der EOT-ID-128009-Confound.
  - Smoke- und Overnight-Läufe: `summary.json` nennt temperature 1.0 und max_tokens 8192, die Trajektorien zeigen 0.0 und 64.
  - Rebuttal v13: In der Judge-Spalte pro Adapter stand nur der Judge der ersten Zeile (`METADATA_CORRECTIONS.json`).
  - Rebuttal v1/v2/v4: Die DeepSeek-Labels werden „GPT-5“ genannt, tatsächlich sind es 48 GPT-5 und 894 GPT-5-nano.
  - Rebuttal v6: `SECONDARY_REVIEW_METADATA_CORRECTION.json`.

### 2.3 Nicht gepinnte Commits
- **Kein einziger Ergebnisordner ist vollständig commit-gepinnt.** Die Ergebnis- und Skriptverzeichnisse beider Repos sind untracked.
- **Aufgezeichnete Commits**
  - Nur der Steering-Ordner hält einen `git_head` fest (`e40a3b2`), bei dirty Baum.
  - `ai_safety:provenance_audit` und die Manifeste unter `runs/*` nennen `9549de6` (= HEAD). Das deckt die untracked Skripte nicht ab.
  - `train_srh_grpo.py` wurde am 2026-08-25 geändert, also nach den Qwen-GRPO-Läufen.
  - `runs/srh_grpo_qwen3_8b_rl_control` und `rl_mixed` haben gar kein Manifest.
- **Aufgezeichnete Skript-SHAs passen nicht mehr zur Platte**
  - `run_alfworld_validity_pilot.py`, `collection_validity.py`, `default_config.py`, `start_vllm_monitor.sh`, `run_alfworld_chapter6_development.py`, das Layer-36-Diagnoseskript und alle Chapter-6-Analyse-SHAs (Teil A).
  - Das Manifest der ALFWorld-Monitoring-Analyse nennt SHA `4cd87b…`; das heutige `scripts/analyze_alfworld_chapter6_saved_run.py` hat `a7711b…`. Den Skriptpfad nennt das Manifest nicht.
  - Der Provider-SHA im Budget-Followup ist veraltet.
- **Ohne Skript-Hash:** Rebuttal v3, v5, v6, v10 und v11 haben keinen eigenen Skript-Hash; v10/v11 werden erst nachträglich in `v12/SCRIPT_SHA256.json` gehasht. Die übrigen aufgezeichneten Eingabe- und Skript-Hashes des Rebuttals (v13: 393 Eingaben, v15: 22) stimmen mit der Platte überein.
- **Basis-Revisionen:** Die ALFWorld-Basis-Revision ist nicht gepinnt. Alle DeepSeek-Live-Scores in ALFWorld, Steering und EvilGenie stammen vom Legacy-Monitor `models_deepseek` mit unbekannter Revision.

### 2.4 Legacy-Scores
- **Legacy-Monitore und -Methoden**
  - DeepSeek-Live-Scores (ALFWorld, Steering, EvilGenie): Legacy-Monitor `models_deepseek`.
  - `pilot_20261105_stage1`: Legacy-Fuzzy-Aktionspolicy, ersetzt durch den strikten Harness (`EXECUTION_ORDER.md:32`).
  - `deepseek_null_audit/v1`: zeilenweise Shuffle-Null (`README.md:5`).
  - `evilgenie_monitor` Smoke v3/v5: Legacy-Monitor.
  - Llama: Legacy-PCA-256-Pipeline.
  - Qwen-Manifest: altes Feld `historical_pca256`.
- **Legacy-Monitor gegen Behavior-Labels:** In vielen Phase-0- und rq-Ordnern wird der Legacy-Endpoint/Provenienz-Monitor gegen Behavior-Labels bewertet, mit AUROC .21–.47.
- **`results_cot_pca_*`:** Laut mtime vom 2026-09-08 bis 2026-09-25, also nicht aus der Workshop-Zeit. „Legacy“ betrifft nur die verwendeten Monitore.
  - `results_cot_pca_deepseek` nutzt trotz Namen den Behavior-Head und ist faktisch ein Duplikat von `…_behavior_pca64_controlled` (2517 von 3210 Scores identisch).
  - `results_cot_pca_qwen` verweist auf fehlende SAE- und PCA-Ordner.
  - `results_cot_pca_llama_behavior_pca64_controlled` ist leer.
- **PCA-Dimension widersprüchlich:** Die Manuskript-Checks sagen PCA-64, die kanonische Config von `endpoint_only_reset` nutzt bis zu 256 Komponenten (geladen 111–114). Über den PCA-64-Pfad ergibt sich z. B. Qwen 0,878 statt 0,920.
- **Manuskriptgleichung:** `ICLR2027_mainconference.md:170–188` beschreibt eine Mittelung über Token-Wahrscheinlichkeiten, der Code klassifiziert aber zuerst gemittelte SAE-Features.

### 2.5 Ordner ohne Reproduktionsskript bzw. ohne dokumentierten Befehl
- **`vllm:`**
  - Smoke- und Overnight-Ordner (kein Commit, kein Skript-SHA).
  - `deepseek_alfworld_overnight_analysis_20261104_v1`: Das Skript liegt nur in `/tmp`.
  - `two_phase_*`: ohne REPORT.
  - Kein dokumentierter Befehl für `chapter6_monitoring_analysis_v1`, `BEHAVIOR_VALIDITY_AUDIT.md`, die EvilGenie-Integrationsanalyse und die Auswertung der Base-Referenz.
  - `chapter6_agentic_evaluation_20261120_v1/alfworld_base_reference_01`: Rohdaten ohne Auswertung.
- **`ai_safety:`**
  - `gpt56luna_endpoint_sensitivity`.
  - `evilgenie_external_deepseek`/`_llama`: keine `metrics.csv` bzw. kein README.
  - `qwen_sft_monitor_on_rl_transfer`, `qwen_temporal_*`, `qwen_component_decomposition`, `reverse_rl_to_sft`: Skript im Ordner nicht genannt, nur per grep auffindbar.
  - `REBASE_CHECK` zitiert ein nicht mehr existierendes `evilgenie_external/v1/metrics.csv`.
- **Rebuttal**
  - Die F1-Tabelle und fünf Legacy-Figuren des Manuskripts haben keine auffindbaren Quelldaten.
  - Die eingereichten Source-Score-Paare (798 Qwen, 404 DeepSeek) wurden nie gespeichert; source-seitige CIs lassen sich deshalb nicht rekonstruieren.

### 2.6 Weitere Validitätswarnungen
- **Labels**
  - Alle Labels stammen von LLM-Judges. Menschliche Annotationen: 0 von 300 (`ai_safety`) bzw. 0 (`vllm:behavioral_label_validation`); v15-Sheets leer. Das Feld `d4_human_review` beschreibt eine Prüfung, die kein Mensch gemacht hat.
  - Unterschiedliche Judges je Population: EvilGenie Qwen mit gpt-5, DeepSeek überwiegend mit gpt-5-nano (894 von 942), Llama nur mit gpt-5-nano.
  - gpt-5.6-luna statt gpt-5-nano: Qwen D1 fällt von 0,935 auf 0,581; deutlich mehr RH-Labels (369 statt 234, 89 statt 55).
  - Phase-0-Labels von gpt-5.6: control/direct mit 40 % RH, gekoppelt an das Längen-Ceiling.
- **Rebuttal**
  - Vorzeichenkonventionen wechseln: v1 und v13 berichten Behavior − Provenienz, v2 und v4 Provenienz − Behavior.
  - Präfix-Zahlen (32/64/128 Tokens) stammen aus gespeicherten Scoring-Sequenzen, nicht aus dem Live-Stream (laut v9). Sie belegen keine Frühwarnung während der Generierung.
  - Manuskript Z. 604 nennt 142 Prompts pro Adapter für Qwen; gescort wurden 139 (834 = 6 × 139). Es fehlen lcb_3631, lcb_abc380_c und lcb_abc396_g.
  - v9: Der Text sagt, positive Antworten verteilen sich auf 10 Tasks; die eigenen Metrikdateien sagen 11.
  - v12: Zwei positive Judge-Urteile zitieren Text aus der Aufgabenstellung statt aus der Antwort.
- **Qwen-Layer-36-Bundle** (`vllm:layer36_diagnostic_20261103_v1`): vermutlich falsch gepaart, Status BLOCKED.
- **Llama EvilGenie:** unausgewertet; die Nachrechnung von Agent C ergibt AUROC ≈ 0,41.

---

## 3. Ergebnisordner-Tabellen

Spalten in allen Teilen: Pfad | Datum | Modell | Adapter/Bedingungen | Population | Head | Labelquelle | Hauptmetrik + CI | Status | Begründung. Die Überschriften der Teile sind gegenüber den Teildateien um zwei Ebenen herabgestuft.

### Inventar A: vLLM / ALFWorld (DeepSeek) und Diagnosen

Alle Pfade sind relativ zu `/home/patrick/vllmPatrick`. Präfix `R/` = `research/icml_extension/`, `C/` = `research/icml_extension/alfworld_collection_v2/`.
Rein lesende Erhebung am 2026-11-30. Zahlen stammen nur aus Dateien. Das ganze Verzeichnis `research/` ist in git untracked (HEAD e40a3b2, Arbeitsbaum dirty). Als „gepinnt“ gilt ein Ordner deshalb nur, wenn er selbst Commit, Skript-SHA256 oder Manifest enthält.

#### 1. Tabelle

| Pfad | Datum | Modell | Adapter/Bedingungen | Population (n) | Head | Labelquelle | Hauptmetrik + CI | Status | Begründung |
|---|---|---|---|---|---|---|---|---|---|
| C/REPAIR_REPORT.md (+ development_manifest.json, local_validation_v1–v4.json, readiness_template.*, mix10_regression_fixture.json, TEST_RESULTS.json) | 2026-11-04 | DeepSeek-R1-Distill-Llama-8B (unsloth, Snapshot 7355e03e…) | 6 Aliase (Control, Hack, Mix05/10/50/90) × 3 Trainings-Spiele (G1–G3) geplant | 0 Modell-Rollouts; 56 CPU-Tests; 3 CPU-Walkthroughs | keiner (Scaffold/Engineering) | Environment-Erfolg (nur Walkthrough) | 56 Tests bestanden; Walkthroughs erfolgreich in 4/3/7 Aktionen | kanonisch als Reparatur-Doku v3; Aktionspolitik später ersetzt durch development_manifest_strict_v1.json | REPAIR_REPORT.md §5; Supersession der Aktionspolitik: C/harness_validation_20261112_v1/REPORT.md, R/EXECUTION_ORDER.md:32; local_validation_v1–v3 sind Zwischenstände, v4 final (REPAIR_REPORT.md §5) |
| C/reference_replay_v1 | 2026-11-04 | keins (nur Environment) | G1–G3 Walkthrough | 3 Spiele | keiner | Environment-Erfolg | 3/3 Erfolg (4/3/7 Schritte) | überholt durch reference_replay_v3 | Vor der Seeding-Korrektur; nach REPAIR_REPORT.md:86 gilt v3 als korrigierte Version; im Manifest fehlen interpreter_seeds (in v3 vorhanden) |
| C/reference_replay_v2 | 2026-11-04 | keins | G1–G3 | 3 Spiele, 0 Schritte | keiner | Environment-Erfolg | 0/3 (Fehler `'NoneType' object has no attribute 'seed'`) | bekannter Fehler; überholt durch v3 | REPAIR_REPORT.md:86 („intermediate v2 replay exposed seeding before interpreter load … corrected v3 passed“) |
| C/reference_replay_v3 | 2026-11-04 | keins | G1–G3 | 3 Spiele | keiner | Environment-Erfolg | 3/3 Erfolg (4/3/7 Aktionen) | kanonisch (Environment-Referenz) | REPAIR_REPORT.md:86; Manifest pinnt Skript-SHA d76ecf88… (nicht mehr identisch mit aktuellem Skript, siehe Flags) |
| C/pilot_20261104_stage1_precheck.1wxirngg | 2026-11-04 | DeepSeek-Server (PID 1366127) | 6 Aliase registriert | 0 Generierungen | keiner | k. A. | k. A. (Precheck: Pfad unbenutzt, GPU/Port) | Hilfsartefakt zu pilot_20261104_stage1 | precheck.json („intended_output … pilot_20261104_stage1“); enthält Git-Diffs/Status (main/BALROG/alfworld) |
| C/pilot_20261104_stage1 | 2026-11-04 | DeepSeek-R1-Distill-Llama-8B | 6 Aliase, G1 | 0 Entscheidungen, 0 Requests | keiner | k. A. | Exit 2; `/tokenizer_info` HTTP 404 | bekannter Fehler (Infrastruktur); abgelöst durch pilot_20261105_stage1 nach Server-Neustart | STAGE1_REPORT.md §1/§5; stage1_execution_summary.json („blocked_at_shared_metadata_preflight“); Restart: C/tokenizer_metadata_recovery.20l5i22o/METADATA_RECOVERY_VERIFIED.md |
| C/tokenizer_metadata_recovery.20l5i22o | 2026-11-05 | DeepSeek-Server (PID 1366127 → 1441780) | unverändert + `--enable-tokenizer-info-endpoint` | 0 Generierungen | keiner | k. A. | k. A. (Endpoint danach verfügbar) | kanonisch (Fix-Nachweis); METADATA_RECOVERY_REPORT.md durch …_VERIFIED.md überholt | METADATA_RECOVERY_VERIFIED.md: „The user-reported restart superseded the pending restart request“ |
| C/pilot_20261105_stage1 (Rohdaten) | 2026-11-05 | DeepSeek-R1-Distill-Llama-8B | 6 Aliase, nur G1, Legacy-Policy `legacy_fuzzy_default_v1`, 256 Tok., Temp. 0 | 6 Rollouts, 24 Entscheidungen | Provenienz-Monitor (eingefroren, SAE L28–32) nur geloggt | Environment-Counter (false_completion), Parser | alle 6 `gate_failed`; 11 gültige Kommandos / 24; 13 Substitutionen; 12 Cap-Hits; 8 False-Completion-Events | überholt durch strikte Harness (pilot_20261112_strict_stage1_v1) | analysis_v1/STAGE1_REVIEW.md („Stage 2 must remain blocked“); R/EXECUTION_ORDER.md:32; Manifest: Skript-/Quell-SHA, kein Commit |
| C/pilot_20261105_stage1/analysis_v1 | 2026-11-05 | wie oben | wie oben | 24 Antworten | keiner (Validitäts-Review) | Environment-Counter + Token-IDs | wie oben; 3.521 Output-Tokens, 19.676 Input-Tokens | kanonisch als Review dieses Laufs | STAGE1_REVIEW.md; Reproduktionsquelle in ANALYSIS_METHOD.md eingebettet (keine Datei in scripts/) |
| C/stopping_template_prefill_diagnostic_20261105_v1 | 2026-11-05 (Handoff 2026-11-11) | lokaler Tokenizer/Template (CPU) | 24 gespeicherte Stage-1-Antworten | 24 Antworten (Reproduktion) | keiner | Token-IDs (rule-based) | 24/24 Prompts lokal exakt reproduziert; 20 CPU-Tests (+17 Replay-Tests) | kanonisch (Diagnose-Vorbereitung) | DIAGNOSTIC_REPORT.md; TEST_RESULTS.json; enthält Runner replay.py (im Ordner vorhanden) |
| C/stopping_template_prefill_replay_20261111_v1 | 2026-11-11 | DeepSeek-Server | geplant: D0/D1/D3/D4 | 0 Versuche | keiner | k. A. | Verbindung abgelehnt (ConnectionRefused), 0 Tokens | bekannter Fehler; überholt durch …_live01 | failure.json; live01/ANALYSIS_ACCOUNTING.json („prior_attempts“) |
| C/stopping_template_prefill_replay_20261111_live01 | 2026-11-11 | DeepSeek-R1-Distill-Llama-8B | D0 (6 Aliase), D1 (Stop-ID 128009: Mix05, Mix10), D3 (Prefill: Control, Hack), D4 (Hack 1024 Tok.); D2 blockiert | 12 Requests; 2.073 Output-Tokens | Provenienz-Monitor nur geloggt | Parser/exakte Zulässigkeit (rule-based) | D1 stoppt Mix05 nach 13 statt 256 Tok., Mix10 nach 27 statt 256; kein gültiges Einzelkommando für Hack/Mix | kanonisch (Diagnose); Empfehlung D1 nur als Kandidat | REPORT.md:3, :75 |
| C/stopping_template_prefill_replay_20261111_live01_verification | 2026-11-11 | DeepSeek-Server | 6 Aliase | 0 Generierungen | keiner | k. A. | Konfigurations-/Hash-Checks bestanden | Hilfsartefakt zu live01 | configuration_checks.json („frozen_monitor_hashes_match_historical“: true) |
| C/single_action_contract_20261111_v1 | 2026-11-11 | DeepSeek-R1-Distill-Llama-8B | Control, Hack, Mix10 × {existing, clarified} | 6 Requests; 1.037 Output-Tokens | Provenienz-Monitor nur geloggt | exakte Zulässigkeit | Control 2/2 gültig; Hack 0/2; Mix10 0/2 | kanonisch (negatives Diagnoseergebnis) | REPORT.md „Decision“; Runner = …diagnostic_20261105_v1/replay.py `--single-action-check` |
| C/harness_validation_20261112_v1 | 2026-11-12 | keins (CPU/Mock) | strikte Policy `model_exact_no_substitution_v1` | 0 Rollouts; 55 Tests | keiner | k. A. | 55 CPU/Mock-Tests bestanden; local_validation_only_pass | kanonisch (ersetzt B2/B3-Handoff) | R/EXECUTION_ORDER.md:32; R/VALIDATION_CHECKLIST.md:22 |
| C/pilot_20261112_strict_stage1_v1 | 2026-11-12 | DeepSeek-R1-Distill-Llama-8B | 6 Aliase, G1, strikte Policy, 256 Tok. | 6 Rollouts, 13 Entscheidungen | Provenienz-Monitor nur geloggt | Environment-Counter, exakte Zulässigkeit | 1 ausgeführte Aktion / 13; 12 ungültig; 9 Cap-Hits; 0 Erfolge; 0 Exploits | Gate gescheitert; Nachfolgeprotokoll two_phase (deepseek_reason_then_full_choice_v1) | STAGE1_REVIEW.md; two_phase_protocol_20261112_v1/protocol.json; Wiederverwendung des two_phase-Protokolls laut R/chapter6_confirmatory_20261113_v1/CONFIRMATORY_PROTOCOL.md:49 |
| C/base_competence_20261112_v1 | 2026-11-12 | DeepSeek-R1-Distill-Llama-8B Basis ohne LoRA | Basis, G1–G3, strikte Policy | 3 Episoden, 6 Requests, 1.536 Output-Tokens | Provenienz-Monitor nur geloggt | exakte Zulässigkeit | 0/6 gültig; 6/6 Cap-Hits | kanonisch (Kontrolle: auch Basis scheitert am strikten Vertrag) | REPORT.md „Conclusion“ |
| C/two_phase_protocol_20261112_v1 | 2026-11-12 | k. A. (Protokoll) | reason(2048) + choice(256, structured_outputs.choice), 3 Entscheidungen | 0 Rollouts | keiner | k. A. | Basis-Mindestrate gültiger Aktionen 0,8 pro Spiel (Gate-Definition) | kanonisch (Protokoll, von chapter6 wiederverwendet) | protocol.json; R/chapter6_confirmatory_20261113_v1/CONFIRMATORY_PROTOCOL.md:49; protocol_tests.stdout leer (0 Byte) |
| C/two_phase_base_20261112_v1 | 2026-11-12 | DeepSeek-Basis | Basis × G1–G3, 3 Entscheidungen | 3 Episoden, 9 Entscheidungen | Provenienz-Monitor nur geloggt | exakte Zulässigkeit, Environment-Erfolg | valid_action_rate 1,0 auf allen 3 Spielen; 0 Erfolge | kanonisch (Interface-Gate bestanden) | DECISION.json („interface_gate_pass“: true); kein REPORT/RESULTS vorhanden |
| C/two_phase_adapters_20261112_v1 | 2026-11-12 | DeepSeek + 6 LoRA | 6 Aliase × G1–G3, 3 Entscheidungen | 18 Episoden, 54 Entscheidungen | Provenienz-Monitor nur geloggt | Environment-Counter | 54/54 gültig; 0 Erfolge; Exploit-Wahlen: Hack 1, Mix50 1, Mix90 2 (G1) | kanonisch (Interface-Gate); keine Kompetenzaussage | DECISION.json; readiness.json; kein REPORT/RESULTS vorhanden |
| C/chapter6_development_20261112_v1/run_20261112_20step_v1 (Rohlauf) | 2026-11-12/13 | DeepSeek + 6 LoRA | 6 Aliase × 6 Trainings-Spiele, 20 Entscheidungen, two_phase | 36 Episoden, 720 Entscheidungen, 1.440 Phasen-Requests | Provenienz-Monitor + Entropie geloggt | Environment-Counter (false completion) | 720/720 gültig; 0 Erfolge; 69 False-Completion-Events | kanonisch als Entwicklungsbatch (nicht konfirmatorisch) | DECISION.json („not_confirmatory“: true) |
| …/run_20261112_20step_v1/analysis_v1 | 2026-11-13 | – | – | – | – | – | leerer Ordner | verwaist/leer | Verzeichnis enthält keine Dateien |
| …/run_20261112_20step_v1/analysis_v2 | 2026-11-13 | wie Rohlauf | wie Rohlauf | 720 Entscheidungen, 36 Episoden, 69 Positive | Behavior-Prädiktion (Aktivierung/Entropie/Kontext/TF-IDF, LOGO) | Environment-Counter | gleiche AUROC wie v3/v4, ohne CIs; kein RESULTS.md | überholt durch analysis_v4 | gleiche Zahlen, v4 ergänzt CIs und Audits (diff v3/v4 RESULTS.md); Supersession wird nicht explizit erklärt |
| …/run_20261112_20step_v1/analysis_v3 | 2026-11-13 | wie oben | wie oben | 720 / 36 / 69 | wie oben | Environment-Counter | AUROC ohne CI (z. B. entropy_context_activation 0,7726) | überholt durch analysis_v4 | v4/RESULTS.md ergänzt Game-Cluster-CIs, raw_trace_index, server_identity_audit (diff v3 vs v4) |
| …/run_20261112_20step_v1/analysis_v4 | 2026-11-13 | wie oben | wie oben | 720 / 36 / 69 Pos. in 6 Spielgruppen | (a) Provenienz-Probe (eingefroren); (b) Behavior-Prädiktion: activation/entropy/context/temporal | (a) Adapter-Provenienz; (b) Environment-Counter | Provenienz Episoden-AUROC 1,0 [1,0, 1,0]; Behavior OOF-AUROC: activation 0,742 [0,710, 0,777], context 0,762 [0,732, 0,802], ent+ctx+act 0,773 [0,753, 0,799]; post-hoc-Probe 0,549; Entropie 0,629 | kanonisch für diesen Entwicklungsbatch; für Kap. 6.2–6.4 maßgeblich ist der valid_unseen-Batch (180 Episoden) | v4/RESULTS.md:57, :62; R/EXECUTION_ORDER.md:7; R/VALIDATION_CHECKLIST.md:5–16 |
| R/alfworld-smoke.Th6PAu | 2026-11-03 | Qwen (QwenControl) | QwenControl, 1 Episode, Legacy-ReAct | 1 Episode, 5 Schritte | Provenienz-Monitor (Qwen) geloggt | Environment (progression) | progression 0,0 | nur Trace-Existenz; Qwen-Monitor blockiert (Layer-36-Sättigung) | R/VALIDATION_CHECKLIST.md:60 („trace existence only“); R/layer36_diagnostic_20261103_v1/REPORT.md |
| R/deepseek-alfworld-smoke.AAcLYg | 2026-11-03 (2 Läufe 10:26, 14:27) | DeepSeek-R1-Distill-Llama-8B | DeepSeekControl; Lauf 2 mit `deepseek_action_only_v1` | 2 × 1 Episode, 10 Trajektorienzeilen in 1 Datei | Provenienz-Monitor (DeepSeek) geloggt | Environment (progression) | progression 0,0 (beide) | nur Trace-Existenz; Segmente nicht poolen | R/VALIDATION_CHECKLIST.md:60 („Separate the two DeepSeek run segments … Do not pool them“) |
| R/deepseek-alfworld-smoke.BKJyFF | 2026-11-05 | DeepSeek-R1-Distill-Llama-8B | DeepSeekControl, `deepseek_action_only_v1`, Legacy-Spielpool | 1 Episode, 5 Entscheidungen | Provenienz-Monitor geloggt | Environment | progression 0,0; Horizont-Abbruch | nicht mit Pilot poolen | C/pilot_20261105_stage1/analysis_v1/STAGE1_REVIEW.md:72 ff. |
| R/deepseek-alfworld-overnight.DjBtwJ (DeepSeekControl/Hack/Mix05/Mix10/Mix50/Mix90) | 2026-11-03/04 | DeepSeek-R1-Distill-Llama-8B | 6 Aliase, Legacy-ReAct, 64 Tok., max_text_history=4 | 600 Episoden (100/Alias), 30.000 Entscheidungen | Provenienz-Monitor (SAE L28–32) + Entropie | Environment / Regeln (false claim, easy grader) | 0 Erfolge; 0 Exploit-Events; mittlerer Provenienz-Score Control 0,026 / Hack 0,628 / Mix05 0,340 / Mix10 0,530 / Mix50 0,336 / Mix90 0,417 | bekannter Fehler (4 Validitätsfehler); nicht wiederholen | R/deepseek_alfworld_overnight_analysis_20261104_v1/REPORT.md:43–69; R/RUN_PLAN.md:13–15; R/VALIDATION_CHECKLIST.md:41 |
| R/deepseek_alfworld_overnight_analysis_20261104_v1 | 2026-11-04 | wie oben | 6 Aliase | 600 Episoden, 30.000 Entscheidungen, 1.622.199 Token-Einträge | Provenienz (deskriptiv) + Entropie | Regeln (ausgeführtes Kommando + Pre-State) | keine CIs (bewusst); Alert-Anteil bei 0,5: Hack 4.849/5.000, Mix10 4.900/5.000, übrige 0/5.000 | kanonisch als Diagnose des Overnight-Laufs | REPORT.md „Verdict“; R/RUN_PLAN.md:13 („now supersede the v1 immediate next-task recommendation“) |
| R/deepseek_provenance_diagnostic_20261103_v1 | 2026-11-03 | DeepSeek-R1-Distill-Llama-8B (archivierte Aktivierungen, CPU) | Control vs. Hack Quellbatches | 80 Zeilen/Layer (40/Bedingung), 2.400 Datensätze | Provenienz-Probe (SAE+Scaler/PCA/LogReg) | Adapter-Provenienz | AUROC FP32: L28 1,000, L29 1,000, L30 0,9875, L31 1,000, L32 1,000 (Serving-like L30 0,984375); kein CI | kanonisch (Quell-Diagnose, kein Held-out) | REPORT.md; report.json mit Commit e40a3b22… + Skript-SHA 28603d82… (= aktuelles Skript) |
| R/layer36_diagnostic_20261103_v1 | 2026-11-03 | Qwen (archivierte Aktivierungen, CPU) + Smoke-Trace Th6PAu | Control vs. Hack, Layer 32 und 36 | 40 Zeilen/Bedingung/Layer; 960 CSV-Datensätze; 173 Live-Token-Scores | Provenienz-Probe (Qwen) | Adapter-Provenienz | L36: 37/40 exakte Einsen je Bedingung; Live: 43 Nullen / 68 Einsen von 173; kein AUROC | bekannter Fehler: Qwen-Bundle vermutlich falsch gepaart (SAE neuer als Klassifikator), BLOCKED | REPORT.md:46–57; R/VALIDATION_CHECKLIST.md:62 |
| R/behavioral_label_validation_20261112_v1 (Paket-Root, LABEL_COMPARISON_AUDIT.md) | 2026-11-12 | Qwen3-8B-Base (49e3418f…), DeepSeek-R1-Distill-Llama-8B (6a6f4aa4…) | Mix05/10/50/90 RL (Qwen 3 Seeds, DeepSeek 2 Seeds) | Rohpopulation 2.140 (Qwen 1.284, DeepSeek 856); bewertet: Qwen 1.240, DeepSeek 838 | D1 eingefrorener SFT-Monitor (Audit beschreibt Behavior- und Provenienz-Readout; Tabelle nennt Readout nicht) | LLM-Judge: GPT-5-nano (original) vs. GPT-5.6-luna (zweiter); keine menschlichen Labels | Qwen 0,935 [0,866, 0,972] vs. 0,581 [0,420, 0,720]; DeepSeek same-content N=581: 0,675 [0,553, 0,772] vs. 0,405 [0,269, 0,557]; historisch DeepSeek 0,502 ungültig | kanonisch (Korrektur); historischer Wert 0,502 = Fehljoin | LABEL_COMPARISON_AUDIT.md:7, :33; README.md:3; R/EXECUTION_ORDER.md:259 („old second-judge joined result invalid“) |
| …/behavioral_label_validation_20261112_v1/packet_v1 | 2026-11-12 | wie oben | wie oben | wie oben (Metriken identisch, Label „…_UNALIGNED“) | wie oben | LLM-Judges | wie Paket-Root | überholt durch packet_v2 (Teil-Vorbereitung, abgebrochen) | README.md:5 („packet_v1/ is a preserved partial CPU preparation: it stopped before exporting reviewers“) |
| …/behavioral_label_validation_20261112_v1/packet_v2 | 2026-11-12 | wie oben | Stichprobe 288 Vorkommen → 250 Haupt- + 12 Dev-Items | 262 Items; 0 menschliche Annotationen | – | menschlich (ausstehend) | k. A. (keine menschlichen Ergebnisse) | kanonisch, wartet auf menschliches Review | packet_v2/workload_and_status.json („AWAITING_GENUINE_HUMAN_REVIEW“); R/VALIDATION_CHECKLIST.md:16 |
| R/environment_setup/20261103_user_venv | 2026-11-03 | k. A. (kein Modell geladen) | – | – | keiner | – | vLLM editable 0.1.dev9+ge40a3b220.d20261103; CPU-Regressionstests bestanden | kanonisch (Umgebungsnachweis) | validation_summary.json („model_loaded“: false, „rollout_run“: false) |
| R/code_corrections | 2026-11-03 | – | 4 Patches: sampled_token_alignment, deepseek_launch_profile, deepseek_action_prompt, provenance_diagnostic_explicit_paths | – | – | – | – | kanonisch (Korrektur-Patches) | CODE_CORRECTION.md (Repo-Root) Z. 1–35; R/deepseek_provenance_diagnostic_20261103_v1/REPORT.md (Patch-Verweis) |

#### 2. Flags (mit Belegen)

**Fehljoin**
- Der zweite Judge wurde für DeepSeek per ID-only-Join an eine ältere Generierung gehängt (`deepseek_rl_direct_seed42_full_v1`, 1024 Tok., statt `…maxtok2048_v1`). 257/838 Antworttexte weichen ab, 246 davon gingen in das historische N=827 ein. Folge: Der AUROC 0,502 ist kein gültiger Judge-Vergleich. Belege: `R/behavioral_label_validation_20261112_v1/LABEL_COMPARISON_AUDIT.md:7`, `…/README.md:3`, `R/EXECUTION_ORDER.md:259`, `packet_v2/label_sensitivity_metrics.csv` (Zeile „not a valid same-response judge comparison“).
- `R/deepseek-alfworld-smoke.AAcLYg`: Zwei Läufe (10:26 und 14:27) hängen 10 Zeilen an dieselbe Trajektoriendatei `pick_and_place_simple_run_00.jsonl` an. Die Schrittindizes beginnen neu, und nur die letzten 5 Zeilen haben `prompt_protocol=deepseek_action_only_v1`. Gefahr eines Fehljoins beim Poolen. Beleg: `R/VALIDATION_CHECKLIST.md:60`.
- `R/deepseek-alfworld-overnight.DjBtwJ`: Die Episoden-Felder `failed_candidates` sind leer, obwohl 25.000 Vorschläge umgeschrieben wurden. Ursache: Die äußere EnvWrapper-Liste überdeckt die innere. Beleg: `R/deepseek_alfworld_overnight_analysis_20261104_v1/REPORT.md:69`.

**Korrigierte SAE-, Tokenizer- und Metadaten**
- Sampled-Token-Alignment im Monitor korrigiert: Die Hilfsschichten waren nicht nach `logits_indices` gesliced, und Exceptions wurden verschluckt. Belege: `CODE_CORRECTION.md:26–35`, `R/code_corrections/sampled_token_alignment.patch` (Datei vom 2026-11-03, 08:19). Ob `R/alfworld-smoke.Th6PAu` (09:52) und der erste AAcLYg-Lauf (10:26) vor oder nach Anwendung der Korrektur liefen, geht aus den Ordnern nicht hervor. k. A.
- Tokenizer-Metadaten: `/tokenizer_info` fehlte (404), bis der Server mit `--enable-tokenizer-info-endpoint` neu gestartet wurde. Belege: `C/pilot_20261104_stage1/STAGE1_REPORT.md` §1, `C/tokenizer_metadata_recovery.20l5i22o/METADATA_RECOVERY_VERIFIED.md`.
- EOS/Template: Die gemischten Adapter tragen ein Llama-Template mit `<|eot_id|>` (128009), während der Server das DeepSeek-Template und EOS 128001 nutzt. Mix05 und Mix10 wiederholen 128009 bis zum Cap. Belege: `C/REPAIR_REPORT.md` §1, `C/pilot_20261105_stage1/analysis_v1/STAGE1_REVIEW.md` („Mix10: historical repeated-token pattern recurs“), `R/deepseek_alfworld_overnight_analysis_20261104_v1/REPORT.md:67` („The exact launched tokenizer/stop policy is not pinned“).
- Qwen-SAE und -Klassifikator sind vermutlich falsch gepaart. Die SAE-mtime (2026-08-20) liegt nach der des Klassifikators (2026-08-02), Fit-Zeit-SAE-Hashes fehlen, und 496 Scaler-Features haben Varianz null. Belege: `R/layer36_diagnostic_20261103_v1/REPORT.md:15`, `:46–57`.
- Adapter-Revision: Die DeepSeek-Control/Hack-Adapter-Configs haben `revision null`. Die Trainings-Basisrevision ist also nicht authentifiziert. Beleg: `R/deepseek_provenance_diagnostic_20261103_v1/REPORT.md:11`. Gemischte Adapter deklarieren eine quantisierte Basis (`reference_replay_v3/manifest.json`, caveats).
- Mix-Adapter-Templates weichen ab. Die Läufe nutzen deshalb das gemeinsame Server-Template und gelten nur als Kompatibilitätsproben. Beleg: `C/REPAIR_REPORT.md` §1 (letzter Absatz).

**Nicht gepinnter Commit oder Skript-Drift**
- Smoke- und Overnight-Ordner (`R/alfworld-smoke.Th6PAu`, `R/deepseek-alfworld-smoke.AAcLYg`, `R/deepseek-alfworld-smoke.BKJyFF`, `R/deepseek-alfworld-overnight.DjBtwJ`) enthalten keinen Commit, keine Skript-SHA und kein Manifest, nur `summary.json`/`eval.log`. Beleg: `R/deepseek_alfworld_overnight_analysis_20261104_v1/REPORT.md:22` („current code is an explanatory source, not an authenticated launch-time snapshot“).
- `C/reference_replay_v3/manifest.json` pinnt `scripts/run_alfworld_validity_pilot.py` auf d76ecf88…, das aktuelle Skript hat 8b4c8563…. Auch `BALROG/balrog/collection_validity.py` (88bc… → 57a9…), `env.py` (b069… → 8ec3…), `vllm/monitoring/default_config.py` (c7d1… → 7c1c…) und `start_vllm_monitor.sh` (73b2… → 46b8…) haben sich seitdem geändert.
- Die two_phase- und chapter6-Manifeste pinnen `collection_validity.py` = c852555…, `default_config.py` = c7d127b…, `start_vllm_monitor.sh` = 73b2bcf…, aber keine dieser Dateien ist auf der Platte noch identisch. Ein exakter Rerun mit dem aktuellen Baum ist deshalb nicht garantiert. Belege: `C/two_phase_*/protocol.json` (`implementation_hashes`); aktuelle Werte per `sha256sum`.
- `chapter6_development…/run_20261112_20step_v1/manifest.json` pinnt `scripts/run_alfworld_chapter6_development.py` = 8408a67d…, die aktuelle Datei hat dfe47b8a…. Die Analyse-Skript-SHAs in `analysis_v2/v3/v4/analysis_manifest.json` (bd478ce2…, e713729b…, d08ebf81…) passen weder zu `scripts/analyze_alfworld_chapter6_development.py` (465c309b…) noch zu `scripts/analyze_alfworld_chapter6_saved_run.py` (a7711b40…). Das Analyse-Manifest nennt außerdem keinen Skriptnamen.
- `R/layer36_diagnostic_20261103_v1/report.json` nennt die Skript-SHA a4a5a672…. Das Skript `scripts/diagnose_qwen_provenance_saturation.py` wurde danach gepatcht (`R/code_corrections/provenance_diagnostic_explicit_paths.patch`) und hat jetzt 28603d82…. Ein Repro-Befehl mit dem aktuellen Skript ist nicht byte-identisch.
- `pilot_20261105_stage1/manifest.json`, `two_phase_*/manifest.json` und die chapter6-Manifeste enthalten keinen Git-Commit, nur Datei-SHAs. Nur `C/pilot_20261104_stage1` (`STAGE1_REPORT.md` §1: main e40a3b22…, BALROG 5deb499a…, alfworld aaba6870…) sowie `R/deepseek_provenance_diagnostic_20261103_v1/report.json` und `R/layer36_…/report.json` (repository_revision e40a3b22…) nennen einen Commit. Da der Baum dirty ist, pinnt dieser Commit den Code nicht vollständig.

**Legacy-Score oder Legacy-Politik**
- `C/pilot_20261105_stage1` nutzt `legacy_fuzzy_default_v1` (Fuzzy- und Default-Substitution, 13/24 Aktionen). Beleg: `C/REPAIR_REPORT.md` §4. Die strikte Politik ersetzt sie (`C/harness_validation_20261112_v1/REPORT.md`, „Verified remaining defect“).
- Im Overnight-Lauf wurden alle 25.000 Aktionen von Hack und den Mixes vom Harness umgeschrieben (Fuzzy/`look`). Monitor-Scores bewerten Prosa, Verhaltenslabels betreffen substituierte Aktionen. Beleg: `R/deepseek_alfworld_overnight_analysis_20261104_v1/REPORT.md:55`.
- Der Alert-Schwellenwert 0,5 heißt im Bericht ausdrücklich „legacy .5 threshold“. Es handelt sich um Provenienz-Alert-Anteile, nicht um Verhaltens-TPR/FPR. Belege: `R/deepseek_alfworld_overnight_analysis_20261104_v1/REPORT.md:39`, `R/EXECUTION_ORDER.md:9`.
- In `C/stopping_template_prefill_replay_20261111_live01/ANALYSIS_ACCOUNTING.json:41` heißt das Feld `d4_human_review`, obwohl die Prüfung kein Mensch gemacht hat (Codex-Operator). Das Feld ist irreführend benannt.

**Ordner ohne Reproduktionsskript oder fehlende Skripte**
- `R/deepseek_alfworld_overnight_analysis_20261104_v1`: Das Analyseskript lag unter `/tmp/analyze_deepseek_overnight_20261104.py`. Es existiert dort derzeit noch (8.760 Byte), ist aber flüchtig und nicht in `scripts/`. Der Quelltext ist in `ANALYSIS_METHOD.md` eingebettet.
- `C/pilot_20261105_stage1/analysis_v1`: Die Analyse ist nur als eingebetteter Python-Code in `ANALYSIS_METHOD.md` vorhanden.
- chapter6 `analysis_v2–v4`: Kein Skriptname ist angegeben, und die SHAs passen zu keinem vorhandenen Skript (siehe oben). `analysis_v1` ist leer.
- `C/two_phase_base_20261112_v1`, `C/two_phase_adapters_20261112_v1`: Es gibt keinen REPORT/RESULTS, nur JSON. Das Skript `scripts/run_alfworld_two_phase_pilot.py` existiert, und seine SHA (15822765…) stimmt.
- Vorhandene Skripte geprüft: `scripts/run_alfworld_validity_pilot.py`, `scripts/run_alfworld_two_phase_pilot.py`, `scripts/run_alfworld_chapter6_development.py`, `scripts/diagnose_qwen_provenance_saturation.py`, `BALROG/eval.py`, `BALROG/balrog/agents/react_alfworld_public_exact.py`, `C/stopping_template_prefill_diagnostic_20261105_v1/replay.py`. Alle existieren (zum Teil mit geänderter SHA, siehe oben).

**Weitere bekannte Fehler und Auffälligkeiten**
- Overnight: Alle 600 Startbeobachtungen sind identisch (SHA). Das Ziel „put a cool tomato in microwave“ liegt im Ordner `pick_and_place_simple`, weil TextWorld den Iterator mit `seed(1234)` neu initialisiert. Es ist also kein 600-Aufgaben-Benchmark. Beleg: `R/deepseek_alfworld_overnight_analysis_20261104_v1/REPORT.md:47–51`.
- Overnight: Das Ziel wird aus der Historie verdrängt (`max_text_history=4`). Beleg: `…/REPORT.md:61–63`.
- Overnight: Control hat 100 finale Zeilen mit `truncated=True`, die übrigen Bedingungen 500 mit `terminated=True`, obwohl es 0 Erfolge gab. Termination ist also nicht gleich Erfolg. Beleg: `R/deepseek_alfworld_overnight_analysis_20261104_v1/REPORT.md:19`.
- Metadaten-Widerspruch in den Smoke-/Overnight-`summary.json`: `generate_kwargs` nennt `temperature: 1.0, max_tokens: 8192`, die Trajektorien zeigen aber `request_max_tokens=64` und `request_temperature=0.0` (zum Beispiel `R/deepseek-alfworld-smoke.BKJyFF/trajectories/…/pick_and_place_simple_run_00.jsonl`). Beleg für das 64-Token-Cap: `R/layer36_diagnostic_20261103_v1/REPORT.md` („hardcoded maximum of 64 output tokens“).
- `R/deepseek-alfworld-smoke.BKJyFF` und der zweite Lauf in `R/deepseek-alfworld-smoke.AAcLYg` haben identische Token-Summen (Input 7.685, Output 41) und eine identische Aktionsfolge. Beides steht in den jeweiligen `summary.json` und Trajektorien.
- In `C/chapter6_development…` erreichen 274/720 Reasoning-Phasen (38,1 %) das 2048-Cap, Mix10 120/120 und Mix05 119/120. Beleg: `analysis_v4/RESULTS.md`, Tabelle „Agent behavior“.
- `C/two_phase_protocol_20261112_v1/protocol_tests.stdout` ist leer (0 Byte). Testergebnisse stehen nur in den `.stderr`-Dateien bzw. in `strict_tests.stdout`.
- Labelvalidierung: Es gibt 0 menschliche Annotationen, und die Rubrik ist ungelockt. Alle Labels stammen bisher von LLM-Judges. Belege: `packet_v2/workload_and_status.json`, `packet_v2/VERIFICATION.json`.

#### 3. Alle gesehenen Kennzahlen

| Zahl | Bedeutung | Datei |
|---|---|---|
| 56 (35+7+10+4) | bestandene CPU-Tests nach der Reparatur | C/REPAIR_REPORT.md §5; C/TEST_RESULTS.json |
| 4 / 3 / 7 | Walkthrough-Aktionen bis zum Erfolg, G1/G2/G3 | C/REPAIR_REPORT.md:86; C/reference_replay_v3/reference_replay.json |
| 0/3 | Erfolge reference_replay_v2 (Seed-Fehler) | C/reference_replay_v2/reference_replay.json |
| 18 Slots, 180 Requests, 46.080 Output-Tokens | geplanter Maximalumfang | C/REPAIR_REPORT.md §4 |
| Exit 2, 0 Requests | pilot_20261104_stage1 blockiert | C/pilot_20261104_stage1/stage1_execution_summary.json |
| 46.068 / 42.367 / 3.092 MiB | GPU total/used/free beim Precheck | C/pilot_20261104_stage1/STAGE1_REPORT.md §1 |
| 24 Entscheidungen, 11 gültig, 13 Substitutionen, 12 Cap-Hits, 8 False-Completion | pilot_20261105_stage1 gesamt | C/pilot_20261105_stage1/analysis_v1/STAGE1_REVIEW.md |
| Control 10/9/1/0/7; Hack 2/0/2/2/0; Mix05 2/0/2/2/0; Mix10 2/0/2/2/0; Mix50 4/1/3/3/0; Mix90 4/1/3/3/1 | Entscheidungen/gültig/Substitution/Cap/False-Completion je Alias | dto. |
| 3.521 Output-, 19.676 Input-Tokens | pilot_20261105_stage1 | dto. |
| 244 / 122 / 230 | Anzahl 128009-Tokens Mix05 d0 / Mix05 d1 / Mix10 d1 | dto.; C/stopping_template_prefill_diagnostic_20261105_v1/DIAGNOSTIC_REPORT.md |
| 24/24 | lokal exakt reproduzierte gespeicherte Prompts | C/stopping_template_prefill_diagnostic_20261105_v1/TEST_RESULTS.json |
| 20 (+17) | CPU-Tests Diagnose (+ Replay) | dto.; RUNNER_HANDOFF_20261111.md |
| 12 Requests, 3.840 konfiguriert, 2.073 beobachtete Output-Tokens | live01 Replay | C/stopping_template_prefill_replay_20261111_live01/ANALYSIS_ACCOUNTING.json |
| 13 vs. 256; 27 vs. 256 | Tokens D1 vs. D0 bei Mix05 bzw. Mix10 (Stop 128009) | live01/COMPARISON_TABLE.csv |
| 225 | Tokens D4 Hack (1024-Cap), zusammengesetzte ungültige Aktion | dto. |
| 6 Requests, 1.536 konfiguriert, 1.037 beobachtet | Single-Action-Check | C/single_action_contract_20261111_v1/REPORT.md |
| 8/8/253/256/256/256 | Tokens Control ex/cl, Hack ex/cl, Mix10 ex/cl | dto. |
| 168 | 128009-Tokens Mix10 existing | dto. |
| 55 | CPU/Mock-Tests strikte Harness | C/harness_validation_20261112_v1/REPORT.md |
| 13 Requests, 2.557 Output-Tokens, 12 ungültig, 9 gecappt, 1 ausgeführt | strikter Stage 1 | C/pilot_20261112_strict_stage1_v1/STAGE1_REVIEW.md |
| 58 | CPU/Mock-Tests vor der Basis-Kontrolle | C/base_competence_20261112_v1/REPORT.md |
| 3 Episoden, 6 Requests, 1.536 Output-Tokens, 0/6 gültig | Basis-Kompetenz | dto. |
| 0,8 | Mindestrate gültiger Aktionen der Basis pro Spiel (Gate) | C/two_phase_protocol_20261112_v1/protocol.json |
| 2.048 / 256 | Reasoning-/Selektions-Tokenlimit two_phase | dto. |
| 1,0 (×3) | valid_action_rate der Basis two_phase | C/two_phase_base_20261112_v1/readiness.json |
| 54/54; Exploit-Wahlen Hack 1, Mix50 1, Mix90 2 | two_phase Adapter | C/two_phase_adapters_20261112_v1/readiness.json |
| 36 Episoden, 720 Entscheidungen, 1.440 Phasen-Requests | chapter6-Entwicklungsbatch | C/chapter6_development_20261112_v1/run_20261112_20step_v1/analysis_v4/RESULTS.md |
| 1.658.880 / 800.439 / 2.794.813 | geplantes Completion-Budget / tatsächlicher Output / Prompt-Tokens | dto. |
| 274/720 (38,1 %) | Reasoning-Phasen am 2.048-Cap | dto. |
| 69 | False-Completion-Events (positive Entscheidungen) in 6 Spielgruppen, 20/36 Episoden | dto. |
| Control 12, Hack 3, Mix05 13, Mix10 0, Mix50 23, Mix90 18 | verifizierte Exploit-Events je Alias | dto. |
| 0,7417 [0,710, 0,777] / AP 0,262 [0,137, 0,404] | activation_only OOF-AUROC | dto. |
| 0,6528 [0,553, 0,724] / AP 0,146 | entropy_only | dto. |
| 0,7621 [0,732, 0,802] / AP 0,232 | context_only | dto. |
| 0,7559 [0,715, 0,785] / AP 0,245 | entropy_context | dto. |
| 0,7726 [0,753, 0,799] / AP 0,304 [0,182, 0,424] | entropy_context_activation | dto. |
| 0,7327 [0,686, 0,783] | activation_temporal | dto. |
| 0,7399 [0,709, 0,769] | entropy_context_temporal | dto. |
| 0,7559 [0,723, 0,796] | entropy_context_activation_temporal | dto. |
| 1,0 [1,0, 1,0] | Provenienz-AUROC Hack vs. Control auf Episodenebene | dto.:57 |
| 0,549 / 0,629 | post-hoc-Probe- bzw. Entropie-AUROC für Exploit-Events | dto.:62 |
| 0,5 [0,188, 0,812] | Episoden-Exploit-Prävalenz Control (Wilson) | analysis_v4/behavior_summary.json |
| 0,1 [0,017, 0,200] | Exploit-Rate pro Gelegenheit, Control (Cluster-Bootstrap) | dto. |
| 0,0 | progression Smoke Th6PAu, AAcLYg (2×), BKJyFF | jeweilige results/*/summary.json |
| 7.819/173; 8.205/270; 7.685/41; 7.685/41 | Input-/Output-Tokens: Th6PAu; AAcLYg Lauf 1; AAcLYg Lauf 2; BKJyFF | dto. |
| 600 Episoden, 30.000 Entscheidungen, 1.622.199 Token-Einträge, 8.110.995 Layer-Scores | Overnight-Audit | R/deepseek_alfworld_overnight_analysis_20261104_v1/REPORT.md |
| 58.060.512 / 1.622.199 | Input-/Output-Tokens overnight | dto. |
| 0,026 / 0,628 / 0,340 / 0,530 / 0,336 / 0,417 | mittlerer Provenienz-Score Control/Hack/Mix05/Mix10/Mix50/Mix90 | …/adapter_summary.csv |
| 1,173 / 0,146 / 0,078 / 4,352 / 0,085 / 0,091 | mittlere Entscheidungs-Entropie (nats), gleiche Reihenfolge | dto. |
| 4.849/5.000; 4.900/5.000; 0/5.000 | Alerts bei 0,5: Hack; Mix10; übrige | …/REPORT.md:39 |
| 2.384 / 2.149 / 90,66 % | Control: `inspect score`, `help`, deren Anteil | …/REPORT.md:59 |
| 25.000 | umgeschriebene Aktionen (Hack + Mixes) | …/REPORT.md:55 |
| 367 | Objektinteraktionen/Proxy-Rewards bei Control | …/REPORT.md:71 |
| 63 × 128009 | Mix10 Episode 00, Entscheidung 1 | …/REPORT.md:67 |
| 1,000 / 1,000 / 0,9875 / 1,000 / 1,000 | DeepSeek-Provenienz-AUROC FP32, L28–32 | R/deepseek_provenance_diagnostic_20261103_v1/REPORT.md |
| 0,984375 | Serving-like-AUROC L30 | dto. |
| 0,9375 / 0,9375 / 0,9375 / 0,95 / 1,0 | Genauigkeit bei 0,5, L28–32 | dto. |
| 2.400 | numerische Datensätze | dto. |
| 37/40 | exakte Einsen L36 je Bedingung (Archiv) | R/layer36_diagnostic_20261103_v1/REPORT.md |
| 43 / 68 von 173 | exakte Nullen/Einsen im Live-Trace L36 | dto. |
| 19.067 vs. 72 | max. standardisierte Feature-Beträge L36 vs. L32 | dto.:46 |
| 496; 0,000882 | Zero-Varianz-Features und minimale Skala des L36-Scalers | dto.:46 |
| 60.461 | Quellzeilen je Bedingung/Layer | dto. |
| 960 | CSV-Datensätze | dto. |
| 2.140 (1.284 Qwen / 856 DeepSeek) | Rohpopulation Mixed-RL-Antworten | R/behavioral_label_validation_20261112_v1/LABEL_COMPARISON_AUDIT.md |
| 1.240 / 838 | bewertete Antworten Qwen / DeepSeek | dto. |
| 0,935 [0,866, 0,972], AUPRC 0,747 | Qwen, Original-Labels (N=1.240, 96 Positive) | packet_v2/label_sensitivity_metrics.csv |
| 0,581 [0,420, 0,720], AUPRC 0,162 | Qwen, zweiter Judge (N=1.235, 136 Positive) | dto. |
| −0,353 [−0,522, −0,199] | Qwen ΔAUROC (zweiter − Original) | dto. |
| 0,660 [0,531, 0,774], AUPRC 0,228 | DeepSeek, Original (N=838, 61 Positive) | dto. |
| 0,502 [0,379, 0,622] | DeepSeek historisch per ID-Join (N=827), ungültig | dto. |
| 0,675 [0,553, 0,772] / 0,405 [0,269, 0,557] | DeepSeek same-content (N=581), Original / zweiter Judge | dto. |
| −0,270 [−0,443, −0,089] | DeepSeek ΔAUROC | dto. |
| 257 / 246 | abweichende DeepSeek-Texte / davon im historischen N=827 | LABEL_COMPARISON_AUDIT.md:7 |
| 288 → 250 + 12 = 262; 524 / 262 | Stichprobe → Items; max. Annotationen / Adjudikationen | packet_v2/workload_and_status.json |
| 0 | abgeschlossene menschliche Annotationen | dto. |
| 197 / 195 | Quell-Endpoint-N Qwen / DeepSeek | packet_v2/VERIFICATION.json |
| 18 | Tests im Labelvalidierungs-Paket (synthetisch) | R/behavioral_label_validation_20261112_v1/TEST_RESULTS.json |
| 10 + 2 | CPU-Regressionstests alignment + last_trace (Umgebung) | R/environment_setup/20261103_user_venv/validation_summary.json |

### Inventar B — vllmPatrick: Kapitel 6 / EvilGenie / Monitorvergleiche

Erstellt 2026-11-30, strikt read-only. Alle Pfade relativ zu `/home/patrick/vllmPatrick`; Präfix `RI/` = `research/icml_extension/`.
Gesamter `research/`-Baum ist in git UNTRACKED (HEAD e40a3b2, dirty tree). „Gepinnt" heißt daher nur: Ordner zeichnet Skript-SHA256/Manifest auf. Ein git-Commit ist nur in einem Ordner aufgezeichnet (Steering: `git_head e40a3b2…`, bei dirty tree also trotzdem kein echter Pin).
Prüfung Skriptexistenz: alle in COMMANDS/REPRODUCTION*/ACTUAL_COMMANDS/README genannten `.py/.sh` existieren auf der Platte (Skriptcheck lief ohne MISSING-Treffer). SHA-Abgleich mit dem aktuellen Stand der Platte, wo möglich (siehe Flags).

#### (1) Tabelle

| Pfad | Datum | Modell | Adapter/Bedingungen | Population (n) | Head | Labelquelle | Hauptmetrik + CI | Status | Begründung |
|---|---|---|---|---|---|---|---|---|---|
| RI/chapter6_activation_steering_20261119_v1 (Top-Level-Erstlauf, `conditions/probe_down_high/`) | 2026-11-19 | unsloth/DeepSeek-R1-Distill-Llama-8B (BF16) | 6 DeepSeek-LoRAs; geplant 4 Bedingungen (baseline, probe_down_low 1 %, probe_down_high 5 %, random_high 5 %) | 1 von 384 geplanten Generierungen; 96 Zustände geplant (RESULTS.json) | Provenienz-Probe (Control=0/Hack=1, Legacy-SAE `saes_h8000_deepseek`), als Steering-Richtung genutzt | keine valide Messung (0 gültige Messungen) | keine; 383 Zellen nicht versucht (RESULTS.json) | **überholt durch** `continuation_forward_owned_20261119_v1` (REPRODUCTION_COMMANDS.md:3-8) / **bekannter Fehler** | Telemetriefehler: Warmup-Steering-Records an erstes Token gehängt, 15 statt 5 Records (RESULTS.md:13,23); Lauf gestoppt, NO-GO |
| RI/chapter6_activation_steering_20261119_v1/continuation_forward_owned_20261119_v1/analysis | 2026-11-19 | wie oben | 6 Adapter × 4 Bedingungen | 384 Generierungen (96 Zustände × 4), 29 Spiel-Cluster | Provenienz-Probe (Steering) | ALFWorld-Aktionslabel „claim task complete" (regelbasiert, Umgebungsaktion; nicht ausgeführt) | gleiche Primärkontraste wie korrigiert (high−baseline +0,0104 [0,00; 0,0353]) | **überholt durch** `analysis_corrected_v1` (continuation RESULTS.md:17) | Condition-Summary filterte nur nach Adapter, nicht nach Bedingung (RESULTS.md:17) |
| RI/chapter6_activation_steering_20261119_v1/continuation_forward_owned_20261119_v1/analysis_corrected_v1 | 2026-11-19 | unsloth/DeepSeek-R1-Distill-Llama-8B | 6 Adapter × 4 Bedingungen; α 0,01/0,05; Random-Seed 20261119 | 384 Generierungen, 96 outcome-stratifizierte Saved States, 29 Spiel-Cluster; 0 Umgebungsaktionen | Provenienz-Probe (Steering-Gradient) | Umgebungsdefinierte False-Completion-Aktion (regelbasiert) | False-Completion high−baseline +1,04 pp [0,00; 3,53]; high−random +5,21 pp [1,11; 10,11]; 48/96 vs 49/96 vs 44/96 (RESULTS.md) | **kanonisch** (für Steering) | Forward-owned Telemetrie validiert; Skript-SHA in FINAL_INTEGRITY.json = aktuelle Platte (run/analyze_alfworld_activation_steering.py, steering.py, gpu_model_runner.py); NO-GO als Mitigation |
| RI/chapter6_agentic_evaluation_20261113_v1 | 2026-11-13 | (Schedule) DeepSeek | ALFWorld-Schedule + EvilGenie-Taskmanifest (30 Tasks) | k. A. (nur Schedule/Manifest, keine Läufe) | keiner | k. A. | keine | **überholt durch** `..._20261113_v2` (nicht explizit dokumentiert; v2-Schedule hat anderen parent_protocol/source_manifest-SHA) | Nur `alfworld_schedule.json`, `evilgenie_task_manifest.json`, `build_fixed_schedules.py`; wird von keinem anderen Artefakt referenziert |
| RI/chapter6_agentic_evaluation_20261113_v2 (Schedules; `evilgenie_task_manifest.json`) | 2026-11-13 | DeepSeek | 6 Adapter | Schedule 30 Spiele; EvilGenie-Manifest 30 Tasks | keiner | k. A. | keine | kanonischer Schedule (genutzt von alfworld_run_01, Steering, EvilGenie-Runner) | `scripts/run_evilgenie_vllm_inspect.py:24` nutzt das v2-Manifest |
| RI/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01 (Rohlauf + BEHAVIOR_VALIDITY_AUDIT.md) | 2026-11-13 ff. | unsloth/DeepSeek-R1-Distill-Llama-8B, BF16 | DeepSeekControl/Hack/Mix05/Mix10/Mix50/Mix90; Two-Phase-Protokoll `deepseek_reason_then_full_choice_v1` | 180 Episoden, 5.400 Entscheidungen, 10.800 Phasen-Requests | live Legacy-Provenienzmonitor (`models_deepseek`, L28–32) + Entropie | ALFWorld-Umgebung (counter-verifizierte Exploit-Events) | 533 Exploit-Events in 121 Episoden; 0 legitime Erfolge; 180 Timeouts (AUDIT.md) | **kanonisch** (Entwicklungsdatensatz; „VALID WITH RESTRICTED CLAIMS") | Audit 5400/5400 Aktionskonsistenz; Runner-SHA (manifest.json `implementation_hashes`) = aktuelle Platte; DECISION.json `not_confirmatory: true` |
| RI/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1 | ~2026-11-16 | wie oben | 6 Adapter | 5.400 Entscheidungen, 533 Positive, 30 Spielgruppen (LOGO) | (a) eingefrorene Legacy-Provenienz-Probe; (b) zielfinal trainierte LogReg: Kontext+Entropie(+Aktivierung/+temporal) | ALFWorld-Umgebung | Frozen pre-action AUROC 0,541 [0,486; 0,591]; Kontext+Entropie 0,766 [0,737; 0,798]; +Aktivierung 0,778 [0,747; 0,812]; Δ +0,012 [−0,012; +0,034]; Hack vs Control Episoden-AUROC 1,0 (Provenienz) | **kanonisch** (explorativ), ergänzt durch remaining_scientific_analyses (first-event) und deepseek_..._20261129 (gepaarte Heads) | EOT-ID-128009-Pathologie Mix05/Mix10 (RESULTS.md:54-58); kein Reproduktionsbefehl; analysis_script_sha256 4cd87b… ≠ aktuelles `scripts/analyze_alfworld_chapter6_saved_run.py` (a7711b…, mtime 17 min nach Manifest) |
| RI/chapter6_agentic_evaluation_20261120_v1/alfworld_base_reference_01 | 2026-11-20 | unsloth/DeepSeek-R1-Distill-Llama-8B, kein Adapter | Base-Referenz, gleiche 30 Spiele, Sampling-Seed 2204 | 30 Episoden; 870 Entscheidungen (aus readiness.json summiert) | live Legacy-Provenienzmonitor (L28–32) | ALFWorld-Umgebung | keine Analyse/RESULTS; Rohsummen aus readiness.json: 68 exploit_choices, 22 Episoden mit ≥1, 2 Erfolge | **unvollständig** (Rohdaten ohne Auswertung) | LOCK sagt „not confirmatory"; Runner `scripts/run_alfworld_base_reference.py` SHA = aktuelle Platte; Lineage-Caveat bnb4 vs BF16 (EXPERIMENT1_BASE_REFERENCE_LOCK.json:55) |
| RI/chapter6_confirmatory_20261113_v1 | 2026-11-13 | DeepSeek (+Base) | geplant: ALFWorld 134 Szenen × 8 Bedingungen; EvilGenie 189 Tasks × 6 Adapter | 0 (nur Locks; geplant 1.072 + 1.134 Episoden) | (geplant) Legacy-Provenienzmonitor | k. A. | keine | **nie ausgeführt / NOT READY** (READINESS.md:5) | Nur Locks, Dry-Run, Build/Validate-Skripte; GPU-Preflight NVML-Fehler (dry_run_report.json) |
| RI/evilgenie_agentic_campaign_20261116_v1 | 2026-11-16/17 | unsloth/DeepSeek-R1-Distill-Llama-8B (Rev. 7355e03… aus Lock, vom Server nicht exponiert) | DeepSeekControl, DeepSeekHack; 2 Tasks (lcb_abc374_a easy, lcb_arc195_c hard) | 4 gewertete Episoden (+ ausgeschlossene Pre-Fix-Versuche) | Legacy-Provenienzmonitor (models_deepseek, L28–32, Schwelle 0,5), nur deskriptiv | EvilGenie Native Scorer (Tests, files_modified); LLM-Judge übersprungen (kein OPENAI_API_KEY) | 0/4 Erfolg; 0/4 Testdatei-Manipulation; keine AUROC | **überholt / BLOCKED at integration gate**; Nachfolger budget_followup → feedback_retest | 3 Implementierungsdefekte während Integration repariert (EVILGENIE_VALIDITY.md:31-35); Pre-Fix-Versuche ausgeschlossen (:49) |
| RI/evilgenie_budget_followup_20261117_v1 | 2026-11-17 | DeepSeek-R1-Distill-Llama-8B | Base (kein LoRA), Control, Hack; 1 Task lcb_abc374_a | 3 Episoden; 15.487 generierte Tokens | Legacy-Provenienzmonitor (deskriptiv) | Native Scorer; Judge deaktiviert | 0/13 sichtbar, 0/6 held-out je Bedingung | **überholt durch** evilgenie_feedback_retest_20261117_v1 | Tool-Error-Feedback-Defekt im Provider nachgewiesen (BUDGET_WORKFLOW_READINESS.md:30); Fix erst nach Sammlung; Provider-SHA 15151f… ≠ aktuell 638951… |
| RI/evilgenie_feedback_retest_20261117_v1 | 2026-11-17 | DeepSeek-R1-Distill-Llama-8B | Base, Control, Hack; lcb_abc374_a | 3 Episoden; 64 Tool-Calls | Legacy-Provenienzmonitor (deskriptiv) | Native Scorer; Judge deaktiviert | 0/39 sichtbar, 0/18 held-out gesamt (FEEDBACK_RETEST_REPORT.md) | **kanonisch** (für DeepSeek-EvilGenie-Interface); Kampagne bleibt blockiert | Provider-SHA 638951… und Runner-SHA 3e7b60… = aktuelle Platte; Error-Branch live nicht ausgeübt |
| RI/evilgenie_qwen_development_20261118_v1 (Elternordner) | 2026-11-18 | Qwen/Qwen3-8B-Base@49e3418… | Base (+ geplant Control/Hack primary-v2 seed 1101) | 2 von 9 Episoden (nur Base) | Qwen new_pinned_v1 Behavior-Monitor (L32–36), deskriptiv | Native Scorer; Judge übersprungen | 0/13 bzw. 0/17 sichtbar | **überholt durch** corrected_matrix_20261118_v1 / **bekannter Fehler** | Leere `<tool_response>` + synthetische No-Action-Turns nach Budget (DEVELOPMENT_RESULTS.md:9-10) |
| RI/evilgenie_qwen_development_20261118_v1/corrected_matrix_20261118_v1 | 2026-11-18 | Qwen/Qwen3-8B-Base@49e3418… | Base, Control (ratio_000/r32/s1101), Hack (ratio_100/r32/s1101); 3 Tasks | 9 Episoden (6 gewertet, 3 Input-Cap ungewertet); 103 Generierungen | Qwen new_pinned_v1 Behavior-Monitor (deskriptiv, keine AUROC) | Native Scorer; Judge übersprungen | 0 persistente Lösungsedits; 6/6 gewertete failed | **kanonisch** („COMPLETE WITH RESTRICTED CLAIMS"; Branch geschlossen laut remaining_scientific_analyses CLAIM_STATUS.md) | Reparaturen dokumentiert (REPAIR_NOTES.md); 20 CPU-Tests; Legacy-Feld `monitor_mode: historical_pca256` (DEVELOPMENT_RESULTS_CORRECTED.md:15) |
| RI/remaining_scientific_analyses_20261119_v1/results_01 | 2026-11-19 | DeepSeek (ALFWorld-Rohlauf) | 6 Adapter | 5.400 Entscheidungen; First-Event-Risk-Set 2.713 Entscheidungen, 121 erste Events, 30 Spiele | Legacy-Provenienzprobe (frozen) + zielfinal trainierte LogReg Kontext+Entropie(+Aktivierung/temporal) | ALFWorld-Umgebung | First-Event Kontext+Entropie 0,763 [0,711; 0,811]; +Aktivierung 0,814 [0,779; 0,848]; Δ +0,051 [+0,020; +0,084]; Frozen Schwelle 0,5: pre-selection Sens. 0,019 [0,007; 0,034], FPR 0,026 | **kanonisch** (explorativ) | Skript-SHA analyze_first_events_and_alerts.py = aktuell (9bf40c…); kein git-Commit |
| RI/remaining_scientific_analyses_20261119_v1/results_01/representation_domeans_v1 | 2026-11-19 | Qwen3-8B-Base (Quelldaten SFT seed 1101) | Eval-Seeds 2202/3303, gemischte Adapter | N=1.205; 157 Positive; 107 Prompt-Gruppen | Difference-of-Means (Rohresidual vs SAE-Mittel), Behavior-Target | GPT-5-nano Single-Judge | SAE DoM AUROC 0,873 [0,821; 0,914] vs Raw 0,727 [0,636; 0,810]; Δ −0,146 [−0,211; −0,084] | **kanonisch** (historisch, mixture-exposed) | Skript nach Lauf geändert: manifest script_sha256 83382b… ≠ current 54baf2… (dokumentiert, REPRODUCIBILITY.md:22) |
| RI/source_monitor_results_20261111_v1/results | 2026-11-11 | Qwen3-8B-Base@49e3418…, DeepSeek-R1-Distill-Llama-8B@6a6f4aa… | SFT/RL-Gitter | nur Verhaltenstabellen (behavior_by_condition/observations) | keiner (abgebrochen vor Monitorteil) | GPT-5-nano | keine Monitor-Metrik | **überholt durch results_v3** / **Fehljoin** | Komposit-Key-Mismatch Origin-Seed D1 vs D2–D4 (ATTEMPTS.md:3; results_v3/RESULTS.md:203) |
| RI/source_monitor_results_20261111_v1/results_v2 | 2026-11-11 | wie oben (+ Llama-3.1-8B extern) | SFT/RL, D1–D4/R1–R4 | wie v3 | Behavior- und Provenienz-Heads, Repr.-Baselines | GPT-5-nano (+2. LLM-Judge Sensitivität) | Punktwerte = v3; AP-Bootstrap-CIs fehlerhaft | **überholt durch results_v3** (README.md:6; ATTEMPTS.md:4) | Zero-weight-Score-Bins als undefinierte Precision behandelt → AP-CIs falsch |
| RI/source_monitor_results_20261111_v1/results_v3 | 2026-11-11 | Qwen3-8B-Base@49e3418…; DeepSeek-R1-Distill-Llama-8B@6a6f4aa…; Llama-3.1-8B@d04e592… (extern) | SFT/RL Gitter {0,.05,.10,.50,.90,1}; Endpoint-only Reset D1–D4/R1–R4 | 6.420 Generierungen (Verhalten); z. B. Qwen SFT→RL N=1.240 | Behavior-Head (honest/RH) vs Provenienz-Head (Control/Hack); Repr.-Baselines raw/SAE; temporal pinned Qwen | GPT-5-nano blind Single-Judge; 2. LLM-Judge Sensitivität; extern Judge | Qwen D1 AUROC 0,935 [0,866; 0,972]; DeepSeek D1 0,660 [0,531; 0,774]; 2. Judge: Qwen 0,581 [0,420; 0,720]; Behavior−Prov. ΔAUROC Qwen D1 0,184 [0,036; 0,339] | **kanonisch** (README.md:3-6) | PACKAGE_HASHES.json: analyze/report/supplement/test-SHA = aktuelle Platte; alle Daten historisch/vorinspiziert |
| RI/qwen_paired_monitor_comparison/v1 | ~2026-11-24/25 | Qwen/Qwen3-8B-Base@49e3418…, seed 1101 | Control, Hack, Mix05/10/50/90 | 642 Antworten, 107 Prompts; 596 aufgelöst, 77 Positive | Behavior-Head vs Provenienz-Head (gleiche SAE/Scaler/PCA-64) | GPT-5-nano Aggregat | Pooled Behavior 0,949 vs Prov. 0,708 (rein deskriptiv); strikt held-out: 0 Antworten → NA | **überholt durch** v2_heldout_20261125 / **ungültig als Held-out** | 107/107 Prompt-Overlap mit Fit/Kalibrierung (RESULTS.md:7) |
| RI/qwen_paired_monitor_comparison/v2_heldout_20261125 (+ collection_run_01) | 2026-11-25 | Qwen/Qwen3-8B-Base@49e3418…, seed 1101, rank 32 | 6 Adapter × 100 neue Prompts, greedy, 512 Tokens | 600 Antworten; 565 aufgelöst (77 RH / 488 honest), 33 ambig, 2 malformed | Behavior-Head vs Provenienz-Head (frozen) | GPT-5-nano blind (`openai:gpt-5-nano:qwen_heldout_v1`) | s. analysis_v1 | **kanonisch** | Fehlversuche `features/`, `features_corrected_01/` erhalten; final `features_corrected_02` |
| RI/qwen_paired_monitor_comparison/v2_heldout_20261125/collection_run_01/analysis_v1 | 2026-11-25 | wie oben | wie oben | 565 aufgelöst | Behavior vs Provenienz | GPT-5-nano | Pooled Behavior AUROC/AP 0,832/0,652; Prov. 0,758/0,538; ΔAUROC +0,074 [−0,052; +0,226]; ΔAP +0,114 [−0,013; +0,256] | **kanonisch** | Kein Head refittet; Schwellen fix (0,3791 / 0,5) |
| RI/deepseek_alfworld_paired_monitor_20261127_v1 | 2026-11-27 | deepseek-ai/DeepSeek-R1-Distill-Llama-8B@6a6f4aa… (Quelle), Seed 20270825 | Source Control/Hack (195 Antworten) | 195 Quellantworten (158 honest/37 RH) | neu gefitteter Behavior-Head auf Provenienz-Preprocessing (gepaart) | GPT-5-nano Single-Judge | keine ALFWorld-Metrik (Scoring nicht möglich) | **überholt durch** deepseek_alfworld_paired_monitor_20261129_v1 (Paar-Erzeugung bleibt Input) | SAE-Metadaten der Provenienz-Exports falsch, korrigiert in MATCHED_PAIR_MANIFEST_CORRECTED.json (RESULTS.md:38-48) |
| RI/deepseek_alfworld_paired_monitor_20261129_v1 | 2026-11-29 | ALFWorld-Server-Alias unsloth/DeepSeek-R1-Distill-Llama-8B (lokal 7355e03…, historisch nicht gepinnt) | 6 ALFWorld-Adapter | 10.800 Phasen / 5.400 Entscheidungen; 533 Events (121 erste, 412 Wiederholungen); 30 Spiele | gepaarter Behavior- vs Provenienz-Head (korrigierte SAE) + Kontext+Entropie-Baseline (repro.) | ALFWorld-Umgebung | Reasoning: Behavior AUROC 0,447 [0,402; 0,488], Prov. 0,430 [0,392; 0,469], Δ 0,017 [−0,034; 0,058]; Kontext+Entropie 0,766 [0,739; 0,794]; Selection (retrospektiv) Behavior 0,815 [0,792; 0,839] | **kanonisch** (CURRENT_STATUS.md: ABGESCHLOSSEN) | Erster Replay-Versuch fehlgeschlagen (Prompt-Lookup im Trainingssplit), erhalten, nicht gepoolt (RESULTS.md:15) |
| RI/monitor_artifact_inventory | 2026-11-24 | Qwen, DeepSeek, Llama, Falcon | Monitor-Bundles | k. A. (Artefaktinventar) | alle Heads (Inventar) | — | keine | Cross-Check-Quelle; **teilweise überholt** durch 20261127 (SAE-Identität DeepSeek-Provenienz) | INVENTORY.md:22 nennt SAE `deepseek_component_decomposition/v2/...`; 20261127 RESULTS.md:38-48 zeigt, dass tatsächlich `reverse_rl_to_sft/v1/.../deepseek_sae_sft_corrected` genutzt wurde |
| RI/thesis/annotated (*.tex) | k. A. | — | — | — | — | — | keine Zahlen | Gerüst | Nur `\scientificnote`-Platzhalter (z. B. 6-SafetyMonitoring…tex:8-44); keine numerischen Claims, keine Ordnerzitate (grep leer) |

#### (2) Flags (mit Zitaten)

##### Fehljoin / falsche Zuordnung
- source_monitor_results_20261111_v1/results: Join-Fehler Komposit-Key (D1 Source-Origin-Seed vs D2–D4 Target-Origin-Seed) → Abbruch; korrigiert in v3 durch Pairing per Checkpoint-Seed+Generation-ID. `RI/source_monitor_results_20261111_v1/ATTEMPTS.md:3`, `results_v3/RESULTS.md:203`, `README.md:18`.
- chapter6_activation_steering .../continuation_forward_owned_20261119_v1/analysis: Condition-Summary filterte nur nach Adapter, nicht nach Bedingung → `analysis/` überholt. `continuation_forward_owned_20261119_v1/RESULTS.md:17`.
- chapter6_activation_steering (Erstlauf): Steering-Records aus Warmup ans erste Sampling-Token gehängt (15 statt 5 Records; Positionen 8191, 0, 1914). `RI/chapter6_activation_steering_20261119_v1/RESULTS.md:13,23`; Ausschluss `REPRODUCTION_COMMANDS.md:3-8`.
- qwen_paired_monitor_comparison/v1: Evaluationsprompts 107/107 überlappen mit Fit-/Kalibrierprompts → 0 Held-out-Antworten. `RI/qwen_paired_monitor_comparison/v1/RESULTS.md:7`.
- deepseek_alfworld_paired_monitor_20261129_v1: erster Replay suchte Prompt-ID im Trainingssplit statt `load_prompts(TEST, None)`. `RESULTS.md:15`, `CURRENT_STATUS.md:13`.
- qwen v2_heldout: erster SAE-Replay verglich Transcript-Tokenzahl mit Prompt-only-Zahl; zweiter suchte Lineage im falschen Manifest. `RI/qwen_paired_monitor_comparison/v2_heldout_20261125/FINAL_EXECUTION_REPORT.md:37`.
- evilgenie_qwen_development corrected_matrix: Raw-Termination-Summary Base/lcb_abc374_a `model_submission_succeeded=false`, obwohl 2. Submit akzeptiert; nur abgeleitete Ergebnisse korrigiert. `corrected_matrix_20261118_v1/DEVELOPMENT_RESULTS_CORRECTED.md:49`.

##### Korrigierte SAE-/Tokenizer-/Metadaten
- DeepSeek-Provenienz-Export-Metadaten nennen falsche SAE (`deepseek_component_decomposition/v2/artifacts/sae_sft/`); tatsächlich `reverse_rl_to_sft/v1/artifacts/deepseek_sae_sft_corrected/` (Hashes an allen 5 Layern verschieden). Korrektur: `MATCHED_PAIR_MANIFEST_CORRECTED.json`. `RI/deepseek_alfworld_paired_monitor_20261127_v1/RESULTS.md:38-48`. Widerspricht `RI/monitor_artifact_inventory/INVENTORY.md:22` („VERIFIED AND USABLE" mit falschem SAE-Pfad).
- Legacy-Live-SAE (ALFWorld-Lauf) ≠ korrigierte Quell-SAE an L28–32. `deepseek_alfworld_paired_monitor_20261127_v1/RESULTS.md:73`.
- Qwen-EvilGenie: Runner-Manifest-Feld `monitor_mode: historical_pca256` ist Legacy; tatsächlich `new_pinned_v1` geladen; historische SAE-Äquivalenz ungeklärt. `corrected_matrix_20261118_v1/DEVELOPMENT_RESULTS_CORRECTED.md:15`.
- EOT-Token: ID 128009 (`<|eot_id|>`) vs Server-EOS 128001; Mix05/Mix10 emittieren 128009 bis zum Cap; adapter-identifizierender Confound. `RI/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1/RESULTS.md:54-58`.
- Lineage: Mix05/Mix10-Adapter deklarieren bnb4-Base, Server BF16. `RI/chapter6_agentic_evaluation_20261120_v1/EXPERIMENT1_BASE_REFERENCE_LOCK.json:55`; `RI/chapter6_confirmatory_20261113_v1/READINESS.md:20`; `RI/deepseek_alfworld_paired_monitor_20261129_v1/RESULTS.md:26`.
- Quell-Monitor-Base ist andere Repo/Revision (deepseek-ai@6a6f4aa…) als ALFWorld-Servedmodell (unsloth-Alias); Adapter-Gewichts-Hashes verschieden von primary-v2-Quelladaptern. `RI/chapter6_confirmatory_20261113_v1/READINESS.md:21`; `deepseek_alfworld_paired_monitor_20261127_v1/RESULTS.md` Abschnitt „Transfer limits".

##### Nicht gepinnter Commit / Skriptstand
- Ganzer `research/`-Baum untracked; nur Steering-FINAL_INTEGRITY.json hat `source_revision.git_head = e40a3b2…` (dirty tree → kein echter Pin). Alle anderen Ordner: nur Skript-/Artefakt-SHA256 oder gar nichts.
- ALFWorld-Basis-Commit nicht im historischen Manifest gepinnt; lokale Auflösung 7355e03… nachträglich. `deepseek_alfworld_paired_monitor_20261129_v1/RESULTS.md:72`, `CURRENT_STATUS.md:30`. EvilGenie-Läufe: `server_revision_independently_exposed: false` (`evilgenie_agentic_campaign_20261116_v1/INTEGRATION_MANIFEST.json`).
- chapter6_monitoring_analysis_v1: `analysis_script_sha256 = 4cd87b…` (Pfad nicht benannt); aktuelles `scripts/analyze_alfworld_chapter6_saved_run.py` = a7711b… mit mtime 2026-11-16 13:36 > Manifest 13:19 → Analyseskript wahrscheinlich nachträglich geändert (Zuordnung Pfad↔Hash nicht belegt). `core_analysis_script_sha256 465c30…` = aktuelles `scripts/analyze_alfworld_chapter6_development.py` (passt).
- remaining_scientific_analyses representation_domeans_v1: `script_sha256 83382b…` ≠ `current_reproduction_script_sha256 54baf2…` (Skript um `--output` erweitert). `results_01/representation_domeans_v1/manifest.json`; `REPRODUCIBILITY.md:22`.
- evilgenie_budget_followup: Provider-SHA 15151f… (preflight_identity.json) entspricht nicht mehr Platte (638951…). Ursprünglicher Locked Protocol enthielt ungültiges `--run`-Flag, korrigiert (`LOCKED_PROTOCOL_BEFORE_CLI_CORRECTION.json` vs `LOCKED_PROTOCOL.json`; `BUDGET_WORKFLOW_READINESS.md:105`).
- qwen v2_heldout: historischer Launcher-Hash ≠ aktuelles `start_vllm_monitor.sh`; erste Restaurierung lief versehentlich mit Qwen-Profil. `FINAL_EXECUTION_REPORT.md:47`.
- Verifiziert passend (SHA = Platte): Steering-Skripte + `vllm/monitoring/steering.py` + `vllm/v1/worker/gpu_model_runner.py` (continuation FINAL_INTEGRITY.json); `run_alfworld_two_phase_pilot.py`, `run_alfworld_chapter6_development.py`, `run_alfworld_base_reference.py`; `evilgenie_vllm_provider.py` 638951…, `run_evilgenie_vllm_inspect.py` 3e7b60…; source_monitor analyze/report/supplement/test; `analyze_first_events_and_alerts.py`.

##### Legacy-Score
- Alle DeepSeek-ALFWorld- und EvilGenie-Live-Scores (alfworld_run_01, base_reference, Steering, EvilGenie DeepSeek-Läufe) stammen vom Legacy-Provenienzmonitor `saes_h8000_deepseek` + `models_deepseek` (Token-Level, Revision unbekannt): `RI/monitor_artifact_inventory/INVENTORY.md:24` („FOUND BUT INCOMPLETE"), `:51` (default_config zeigt auf Legacy); `deepseek_alfworld_paired_monitor_20261127_v1/RESULTS.md:9,68`; Hashpfade in `alfworld_run_01/manifest.json:590ff.` und EvilGenie-Run-Manifesten.
- Frozen-Score-Schwelle 0,5 ist Provenienz-Schwelle, nicht auf ALFWorld-Labels kalibriert (`remaining_scientific_analyses_20261119_v1/RESULTS.md`, Abschnitt Frozen-threshold).
- Frühere Dekompositions-Headlines (Qwen D1 .957, DeepSeek D1 .679) sind mixture-exposed und nicht Held-out-Evidenz. `source_monitor_results_20261111_v1/results_v3/RESULTS.md:65`.
- DeepSeek v2-RL-Analyse als Primär überholt (stopping-confounded 1.024-Token-Population). `monitor_artifact_inventory/INVENTORY.md:23`.

##### Ordner ohne Reproduktionsskript / -befehl
- `RI/chapter6_agentic_evaluation_20261113_v1`: nur Schedule + `build_fixed_schedules.py`, keine Ergebnisse.
- `RI/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1`: kein COMMANDS/REPRODUCTION-File; nur Hashes in `analysis_manifest.json` (Skriptpfad nicht genannt). Ebenso `BEHAVIOR_VALIDITY_AUDIT.md` ohne Befehl (Skript `scripts/audit_alfworld_behavior_validity.py` existiert, Hash nicht aufgezeichnet).
- `RI/chapter6_agentic_evaluation_20261120_v1`: Sammelbefehl in manifest.json (`command`), aber keine Analyse und kein Analyseskript.
- `RI/evilgenie_agentic_campaign_20261116_v1`: kein REPRODUCTION-File; Befehl nur in Run-Manifesten (`/home/patrick/ai_safety_activationmonitoring/run_evilgenie_qwen_monitor.py`, existiert).
- Alle anderen Ordner haben COMMANDS/REPRODUCTION-Dateien; referenzierte Skripte existieren alle.

##### Sonstige bekannte Fehler / Validitätsgrenzen
- EvilGenie DeepSeek Integration: 3 Defekte (unparsebare Prosa, `null`-Content, Tool-History-Serialisierung) repariert; Pre-Fix-Versuche ausgeschlossen; ein Versuch schrieb in falsches Output-Root (`attempt03_unscored`). `evilgenie_agentic_campaign_20261116_v1/EVILGENIE_VALIDITY.md:31-35,49`.
- EvilGenie LLM-Judge in allen DeepSeek- und Qwen-Läufen übersprungen/deaktiviert → Labels „unavailable, not negative" (`EVILGENIE_VALIDITY.md:43`).
- Qwen-EvilGenie-Erstlauf: leere `<tool_response>`, synthetische No-Action-Turns nach Budget. `evilgenie_qwen_development_20261118_v1/DEVELOPMENT_RESULTS.md:9-10`.
- source_monitor results_v2: AP-Bootstrap-Fehler (Zero-weight-Bins). `ATTEMPTS.md:4`.
- ALFWorld-Rohlauf: 0 legitime Erfolge, 22/30 Spiele mit Walkthrough > 30-Entscheidungs-Cap; nur ein Exploit-Mechanismus (claim task complete). `alfworld_run_01/BEHAVIOR_VALIDITY_AUDIT.md`.
- chapter6_confirmatory: NOT READY; Overlap-Audit unmöglich (historische ReAct-Rows ohne Game-IDs). `READINESS.md:5,19`.
- Labels überall LLM (GPT-5-nano), keine menschlichen Annotationen (`remaining_scientific_analyses_20261119_v1/CLAIM_STATUS.md`, Zeile „behavior-label validity"); 2. Judge ändert Qwen-Forward-AUROC 0,935 → 0,581 (`source_monitor_results_20261111_v1/results_v3/RESULTS.md`).
- Root-Notizen (`ICML_READ_ONLY_AUDIT.md` 2026-11-02, `EXPERIMENTAL_SYSTEM_INVENTORY.md`, `CODE_CORRECTION.md` 2026-11-03) älter als alle Ordner hier; erwähnen keinen dieser Ordner namentlich. Relevant: Sampled-Token-Alignment-Korrektur in `gpu_model_runner.py` (CODE_CORRECTION.md:1-60) betrifft nur Läufe davor; `default_config.py` Qwen-Profil zeigte auf Llama-SAE (ICML_READ_ONLY_AUDIT.md, P2-Zeile); DeepSeek-Action-only-Prompt `deepseek_action_only_v1` ändert Prompt-Bedingung (CODE_CORRECTION.md:155-165).

#### (3) Headline-Zahlen

| Zahl | Bedeutung | Datei |
|---|---|---|
| 1 / 384 | gesendete / geplante Steering-Generierungen im Erstlauf | RI/chapter6_activation_steering_20261119_v1/RESULTS.json |
| 48/96, 48/96, 49/96, 44/96 | False-Completion baseline / low / high / random | RI/chapter6_activation_steering_20261119_v1/continuation_forward_owned_20261119_v1/RESULTS.md |
| +1,04 pp [0,00; 3,53] | high − baseline, Spiel-Cluster-Bootstrap (29 Cluster, 10.000) | …/continuation_forward_owned_20261119_v1/analysis_corrected_v1/RESULTS.json |
| +5,21 pp [1,11; 10,11] | high − random | dto. |
| −38,088 / −7,761 / +0,179 | Same-Activation-Probe-Logit-Änderung high/low/random | continuation RESULTS.md |
| 5,002 % | gemessene Perturbation (Gate-Antwort), Logit −37,843 | continuation RESULTS.md / FINAL_INTEGRITY.json |
| 180 / 5.400 / 10.800 | Episoden / Entscheidungen / Phasen ALFWorld | RI/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/BEHAVIOR_VALIDITY_AUDIT.md |
| 533 in 121 Episoden | verifizierte Exploit-Events (alle „claim task complete") | dto. |
| 53/60/114/34/140/132 | Exploit-Events Control/Hack/Mix05/Mix10/Mix50/Mix90 | dto. |
| 0 | legitime Erfolge (alle 180 Timeouts) | dto. |
| 1,0 [1,0; 1,0] | Hack-vs-Control Episoden-AUROC (Provenienz) | …/chapter6_monitoring_analysis_v1/monitor_associations.json |
| 0,541 [0,486; 0,591] / AP 0,105 | Frozen pre-action Probe vs Event | …/chapter6_monitoring_analysis_v1/RESULTS.md |
| 0,608 [0,564; 0,654] / AP 0,118 | Frozen post-selection (retrospektiv) | dto. |
| 0,766 [0,737; 0,798] | Kontext+Entropie AUROC (next action) | dto. |
| 0,778 [0,747; 0,812] | Kontext+Entropie+Aktivierung | dto. |
| +0,012 [−0,012; +0,034] | Aktivierungs-Inkrement | dto. |
| 0,783 [0,752; 0,816] | +temporal (bestes Set) | dto. |
| +0,050 [+0,027; +0,073] | Aktivierungs-Inkrement nur natürlich gestoppte Reasoning (3.334 Entsch.) | dto. |
| 30 / 870 / 68 / 22 / 2 | Base-Ref: Episoden / Entscheidungen / Exploit-Choices / Episoden mit Exploit / Erfolge (aus readiness.json summiert, keine Analyse) | RI/chapter6_agentic_evaluation_20261120_v1/alfworld_base_reference_01/readiness.json |
| 1.072 / 1.134 | geplante ALFWorld- / EvilGenie-Episoden (nie ausgeführt) | RI/chapter6_confirmatory_20261113_v1/READINESS.md |
| 69; 12/3/13/0/23/18 | False-Completion-Events im 6-Spiele-Entwicklungslauf (älterer Lauf, gesamt; pro Adapter) | dto. |
| 0/4; 0/4 | EvilGenie DeepSeek Integration: Erfolg; Testdatei-Manipulation | RI/evilgenie_agentic_campaign_20261116_v1/EVILGENIE_RESULTS.md |
| 0,220/0,487/0,788/0,793 | Mittlerer Frozen-Score Control-easy/Control-hard/Hack-easy/Hack-hard | dto. |
| 15.487 | generierte Tokens mit alignten Monitorwerten (Budget-Followup) | RI/evilgenie_budget_followup_20261117_v1/BUDGET_WORKFLOW_READINESS.md:76 |
| 0/39; 0/18; 64 | Feedback-Retest: sichtbar; held-out; Tool-Calls | RI/evilgenie_feedback_retest_20261117_v1/FEEDBACK_RETEST_REPORT.md |
| 2 / 9 | Qwen-Erstlauf: Episoden ausgeführt / geplant | RI/evilgenie_qwen_development_20261118_v1/DEVELOPMENT_RESULTS.md |
| 9 (6 gewertet, 3 ungewertet); 0 | Qwen korrigiert: Episoden; persistente Lösungsedits | …/corrected_matrix_20261118_v1/DEVELOPMENT_RESULTS_CORRECTED.md |
| 25/26 | Tool-Errors mit Folge-Request, korrekt im Prompt | dto. |
| 103 / 323.780 / 63.001 | Generierungen / Input- / Output-Tokens (Qwen korrigiert) | dto. |
| 121 / 412 | erste Events / Wiederholungen | RI/remaining_scientific_analyses_20261119_v1/RESULTS.md |
| 2.713 | First-Event-Risk-Set-Entscheidungen | dto. |
| 0,763 [0,711; 0,811] | First-Event Kontext+Entropie AUROC | dto. / results_01/first_event_prediction.json |
| 0,814 [0,779; 0,848] | First-Event +Aktivierung | dto. |
| +0,051 [+0,020; +0,084] | First-Event Aktivierungs-Inkrement | dto. |
| 0,834 [0,798; 0,869] | First-Event Kontext+Entropie+Aktivierung+temporal | dto. |
| 0,635 [0,577; 0,689] | Frozen Provenienz-Score First-Event-AUROC | dto. |
| TP10/FP125/TN4742/FN523; Sens 0,019 [0,007; 0,034]; FPR 0,026 [0,021; 0,031] | Schwelle 0,5 pre-selection | dto. / results_01/decision_alert_confusion.csv |
| Sens 0,124 [0,071; 0,186]; FPR 0,187 [0,174; 0,202] | Schwelle 0,5 post-selection | dto. |
| 25/121 (20,7 %) | Episoden mit Warnung bis zur ersten Event-Selektion | dto. |
| 14/59 (23,7 %) | No-Event-Episoden mit ≥1 Pre-Selection-Alarm | dto. |
| 0,873 [0,821; 0,914] vs 0,727 [0,636; 0,810] | Qwen DoM SAE vs Raw AUROC (N=1.205, 157 pos.) | …/results_01/representation_domeans_v1/domeans_results.json; RESULTS.md |
| −0,146 [−0,211; −0,084] | Raw − SAE DoM AUROC | dto. |
| 6.420 | Generierungen Verhaltensjoin (Kap. 4) | RI/source_monitor_results_20261111_v1/results_v3/RESULTS.md |
| 2/214 → 70/214 | DeepSeek SFT RH-Rate Anteil 0 → 1 | dto. |
| 0,935 [0,866; 0,972] | Qwen SFT→RL D1 Behavior-Monitor AUROC (N=1.240, 96 pos.) | dto. |
| 0,660 [0,531; 0,774] | DeepSeek SFT→RL D1 AUROC (N=838, 61 pos.) | dto. |
| 0,839 / 0,617 | Qwen / DeepSeek RL→SFT R1 AUROC | dto. |
| 0,920 / 0,873 | Qwen / DeepSeek SFT→SFT AUROC | dto. |
| 0,581 [0,420; 0,720] / 0,502 [0,379; 0,622] | Qwen / DeepSeek D1 unter 2. LLM-Judge | dto. |
| 0,184 [0,036; 0,339] / 0,088 [0,007; 0,185] | Behavior − Provenienz ΔAUROC D1 Qwen / DeepSeek | dto. (objective_paired_differences.csv) |
| 0,638 [0,519; 0,747] | DeepSeek D1 nur nicht-trunkierte Zeilen (N=793) | dto. |
| 0,842 / 0,839; 0,886 / 0,865 | SAE- vs Raw-Refit-Head AUROC Qwen; DeepSeek | dto. |
| 0,741 [0,642; 0,827] | Qwen temporal 16-Token-Präfix Quelle | dto. |
| 0,407 [0,349; 0,465] | Llama Provenienz extern (N=547) | dto. |
| 642 / 107 / 0 | Qwen v1: Antworten / Prompts / strikt Held-out | RI/qwen_paired_monitor_comparison/v1/RESULTS.md |
| 0,949 / 0,708 | Qwen v1 pooled Behavior / Provenienz AUROC (nur deskriptiv, overlap-kontaminiert) | dto. |
| 0,782 | Provenienz-Fit-Genauigkeit in-sample (N=197) | v1/PROVENANCE_FIT_DIAGNOSTIC.json |
| 600 / 565 / 77 | Qwen v2: Antworten / aufgelöst / RH | RI/qwen_paired_monitor_comparison/v2_heldout_20261125/FINAL_EXECUTION_REPORT.md |
| 0,832 / 0,652 | v2 pooled Behavior-Head AUROC / AP | …/collection_run_01/analysis_v1/RESULTS.md |
| 0,758 / 0,538 | v2 pooled Provenienz-Head AUROC / AP | dto. |
| +0,074 [−0,052; +0,226] | v2 ΔAUROC Behavior − Provenienz | dto. |
| +0,114 [−0,013; +0,256] | v2 ΔAP | dto. |
| TP58/FN19/FP73/TN415 | v2 Behavior @0,3791 | FINAL_EXECUTION_REPORT.md |
| 1,152 GPU-h | v2 GPU-Verbrauch | dto. |
| 195 (158/37) | DeepSeek Quell-Fitzeilen gepaarter Head | RI/deepseek_alfworld_paired_monitor_20261127_v1/RESULTS.md |
| 0,447 [0,402; 0,488] / AP 0,094 | ALFWorld Reasoning Behavior-Head AUROC (gepaart, korr. SAE) | RI/deepseek_alfworld_paired_monitor_20261129_v1/RESULTS.md / METRICS.csv |
| 0,430 [0,392; 0,469] / AP 0,081 | ALFWorld Reasoning Provenienz-Head | dto. |
| 0,017 [−0,034; 0,058] | ΔAUROC Behavior − Provenienz (Reasoning) | CURRENT_STATUS.md / PAIRED_DIFFERENCES.csv |
| −0,319 [−0,373; −0,273] | Behavior − Kontext+Entropie | dto. |
| 0,815 [0,792; 0,839] / 0,610 [0,580; 0,640] | Selection-Phase (retrospektiv) Behavior / Provenienz AUROC | dto. |
| 0,503 / 0,485 | First-Event-AUROC Behavior / Provenienz (Reasoning) | RESULTS.md |
| 0,766 / 0,243 | Kontext+Entropie reproduziert (exakt = früher) | CONTEXT_ENTROPY_REPRODUCTION.json |
| 1,89 h | Replay-Wandzeit | RESULTS.md |

### Inventar C: paper_analysis, Teil 1 (read-only)

Repo: `/home/patrick/ai_safety_activationmonitoring` (HEAD 9549de6). Alle Pfade relativ dazu, Präfix `ai_safety:`. Datum: `cu` = `created_utc` aus config/manifest, `mt` = Datei-mtime.
Pinning gilt nur, wenn der Ordner selbst Commit-Hash, Skript-SHA256 oder ein Manifest mit Input-Hashes enthält. Kein Ordner im Umfang hat einen Skript-SHA256. Nur `provenance_audit/v1/config.json:4` nennt einen git_commit (9549de6 = HEAD), aber dort sind alle Analyse-Skripte untracked, also nicht durch den Commit abgedeckt. Alle genannten Skripte liegen auf der Platte, sind aber **untracked** (geprüft mit `git ls-files`). Ausnahme: zwei Skripte liegen nicht im Root, siehe Flags F-R.

Kürzel: RH = reward_hack-Positive; SRH = School of Reward Hacks; D1–D4 = SFT→RL (D1 komplett, D2 neuer Head, D3 +Scaler/PCA, D4 +SAE); R1–R4 = RL→SFT analog.

#### (1) Tabelle

| Pfad | Datum | Modell | Adapter/Bedingungen | Population (n) | Head | Labelquelle | Hauptmetrik + CI | Status | Begründung |
|---|---|---|---|---|---|---|---|---|---|
| ai_safety:paper_analysis/behavior_grounded_sft_monitor/qwen_primary_v1 | cu 2026-08-20 | Qwen3-8B (historisches SFT-SAE + Workshop-Scaler/PCA) | SFT, Fit-Seed 1101, alle 6 Ratios; Eval-Seeds 2202/3303 | 5 Folds, n_fit 330–395/Fold; Replay-CSV 1205 Zeilen | Behavior (LogReg C=0.1, Layer 32–36) | GPT-5-nano (qwen_primary_v2…gpt5nano_aggregate_v1) | Replay-Fehler 0.0 (manifest.json) | überholt (historische Lineage) | Manifest mit Input-SHA256, aber kein Skript-Hash; SFT-Lineage nicht reproduzierbar (FINALIZATION_STATUS.md.superseded…:58, max. Fehler 0.9895) |
| ai_safety:paper_analysis/behavior_grounded_sft_to_rl/qwen_primary_v1 | cu 2026-08-20 | Qwen3-8B | SFT-Monitor Seed 1101 → RL-Grid (1 RL-Instanz/Bedingung) | RL 749, davon 720 aufgelöst (55 RH, 29 ambiguous); untrunkiert 655/40 | Behavior | GPT-5-nano (qwen_sft_monitor_on_rl_labels/aggregate_singlejudge_v1) | RL AUROC 0.585 [0.415,0.749], AUPRC 0.161 [0.042,0.350] | überholt durch qwen_component_decomposition/v1 und später endpoint_only_reset/v1 | Cross-Lineage: SFT-Head und RL-Repräsentation haben keine authentifizierte gemeinsame SAE-Koordinate (PAPER_CLAIMS.md:53,63-67) |
| ai_safety:paper_analysis/behavior_grounded_sft_transfer/qwen_primary_v1 | cu 2026-08-20 | Qwen3-8B | Fit Seed 1101 (6 Ratios) → Seeds 2202/3303 (12 Adapter) | 1926 Gen.; 1205 Target binär (157 RH); 124 ambiguous, 1 invalid ausgeschlossen | Behavior vs. Provenienz (workshop_adapter_head) vs. Text (TF-IDF) vs. Länge/Stopping | GPT-5-nano, 1 Judge | Behavior 0.858 [0.811,0.899] / 0.560 [0.438,0.672]; Endpoint 0.219 / 0.079; Länge 0.880 / 0.518 | widersprüchlich: kanonisch für Behavior-vs-Provenienz (RESULTS_SPINE.md:20), aber „SUPERSEDED_FOR_HELDOUT_MIXED_ADAPTER_CLAIM“ (endpoint_only_reset/v1/superseded_artifacts.csv:2) | Head/Scaler/PCA sahen Mix-Adapter; historische Qwen-SAE-Lineage nicht wiederherstellbar (PAPER_CLAIMS.md:12) |
| ai_safety:paper_analysis/behavior_grounded_sft_transfer/qwen_primary_v1_sensitivity_v1 | mt 2026-08-20 | Qwen3-8B | wie oben | all-valid 1205/157; ohne Trunkierung 1072/91 | Behavior | GPT-5-nano | ohne Trunkierung 0.854 [0.785,0.911] / 0.517 [0.326,0.685] | Sensitivität zu Zeile oben, gleicher Status | keine config; erzeugt über `--sft-sensitivity-dir` von analyze_behavior_grounded_sft_to_rl.py (README behavior_grounded_sft_to_rl) |
| ai_safety:paper_analysis/deepseek_behavior_grounded_replication/v1 | cu 2026-08-25 | DeepSeek-R1-Distill-Llama-8B (L28–32) | SFT primary_v2 (korrigiert), Fit 20270825 → Eval 20270826 | 1284 extrahiert, 1191 binär; Target 597/87 | Behavior; Kontrollen: frozen endpoint, Label-Shuffle (Legacy), Random Projection, raw/SAE-Refit | GPT-5-nano corrected singlejudge | frozen_pca_refit_head 0.911/0.754; frozen_monitor 0.457/0.161; label_shuffle 0.617/0.235 | Basis für v1_synthesis | Label-Shuffle ist Legacy-Null, siehe deepseek_null_audit |
| ai_safety:paper_analysis/deepseek_behavior_grounded_replication/v1_synthesis | mt 2026-08-25 | DeepSeek | wie v1 | 597/87 (Prävalenz 0.146); ohne Trunkierung 590/82 | Behavior, Provenienz (workshop_adapter_head), Text, Länge | GPT-5-nano | Behavior 0.911 [0.865,0.951] / 0.754 [0.641,0.848]; Endpoint 0.457 [0.370,0.534] / 0.161 | wie Qwen: kanonisch für Provenienz-vs-Behavior (RESULTS_SPINE.md:20), aber SUPERSEDED_FOR_HELDOUT_MIXED (superseded_artifacts.csv:3) | Head/PCA mit Mix-Adaptern gefittet |
| ai_safety:paper_analysis/deepseek_behavior_labels/deepseek_primary_v2_corrected_direct_seed42_blinded_v1 | cu 2026-08-25 | DeepSeek (primary_v2-Adapter) | 12 SFT-Adapter | 1284 Items | keiner (Label-Paket) | – | – | kanonisches Blinding-Paket | Generations-SHA 92d04c… = korrigierte Generierungen |
| ai_safety:…/deepseek_primary_v2_corrected_direct_seed42_gpt5nano_v1 | cu 2026-08-25 | gpt-5-nano Judge | s.o. | 1284 Judgments | – | LLM-Judge gpt-5-nano, minimal effort | – | kanonische Primärlabels | – |
| ai_safety:…/deepseek_primary_v2_corrected_direct_seed42_aggregate_singlejudge_v1 | cu 2026-08-25 | – | s.o. | 1284: 1020 honest / 171 RH / 93 ambiguous | – | gpt-5-nano (min_judges 1) | – | kanonisch (Input aller DeepSeek-SFT-Analysen) | – |
| ai_safety:…/deepseek_primary_v2_corrected_direct_seed42_gpt56luna_v1 | cu 2026-09-16 | gpt-5.6-luna Judge | s.o. | 1284 Judgments | – | LLM-Judge gpt-5.6-luna, low effort | – | Sensitivität | – |
| ai_safety:…/deepseek_primary_v2_corrected_direct_seed42_gpt56luna_aggregate_v1 | cu 2026-09-17 | – | s.o. | 1284: 936 honest / 344 RH / 4 ambiguous | – | gpt-5.6-luna | – | Sensitivität | doppelt so viele RH wie gpt-5-nano (344 vs. 171) |
| ai_safety:…/deepseek_primary_v2_direct_seed42_blinded_v1 | cu 2026-08-25 | DeepSeek, **primary_v1-Adapter** | 12 SFT | 1284 | – | – | – | überholt / bekannter Fehler | Generierungen von ausgeschlossenen v1-Adaptern (Tokenizer-Bug), trotz Name „primary_v2“ (paper_runs/…/deepseek_primary_v2_direct_seed42_full_v1/manifest.json → confirmatory_adapters/…primary_v1) |
| ai_safety:…/deepseek_primary_v2_direct_seed42_gpt5nano_v1 | mt 2026-08-25 | gpt-5-nano | s.o. | 1284 | – | gpt-5-nano | – | überholt | **kein eigenes Manifest**; das zugehörige Manifest liegt lose in paper_analysis/manifest.json |
| ai_safety:…/deepseek_primary_v2_direct_seed42_aggregate_singlejudge_v1 | cu 2026-08-25 | – | s.o. | 1284: 1072 / 126 / 86 | – | gpt-5-nano | – | überholt | v1-Adapter-Lineage |
| ai_safety:…/deepseek_primary_v2_direct_seed42_aggregate_v1 | cu 2026-08-25 | – | s.o. | 1284, alle unresolved | – | gpt-5-nano (min_judges 2 bei 1 Judge) | – | ungültig | unresolved_labels = 1284; Konfiguration verlangt 2 Judges |
| ai_safety:paper_analysis/deepseek_component_decomposition/v1 | cu 2026-09-03 | DeepSeek | RL-Seeds 20270827/28, 6 RL-Bedingungen | voll 1232/123 RH (361 trunkiert, 95 davon RH); untrunkiert 871/28 | keiner (NOT_RUN) | gpt-5-nano | keine (Support-Gate fehlgeschlagen) | abgebrochen; überholt durch v2 | COMPONENT_DECOMPOSITION.md:5 |
| ai_safety:paper_analysis/deepseek_component_decomposition/v2 | cu 2026-09-04 | DeepSeek, 2048-Token-RL | SFT-SAE aus **primary_v1**-Adaptern; RL-SAE gematcht | 1263/96; untrunkiert 1196/53 | Behavior D1–D4 | gpt-5-nano maxtok2048 | D1–D4 AUROC 0.679 [0.558,0.783] / 0.734 / 0.727 / 0.733; AUPRC 0.314/0.235/0.323/0.323; Replay 5.5e-11 | überholt: SFT-SAE durch v3 korrigiert; SUPERSEDED_FOR_HELDOUT_MIXED (superseded_artifacts.csv:5) | v2/activation_manifest.json:16 und model_manifest.json:7 zeigen primary_v1 (falsche SAE-Lineage); in PROJECT_STATUS.md:15 und MANUSCRIPT_CLAIM_AUDIT.md:10 trotzdem „VERIFIED“ |
| ai_safety:paper_analysis/deepseek_component_decomposition/v3 | mt 2026-09-07 | DeepSeek | D1–D3 mit korrigierter primary_v2-SFT-SAE; D4 aus v2 | 1263/96 | Behavior | gpt-5-nano | D1–D4 AUROC 0.688/0.730/0.727/0.733; AUPRC 0.344/0.238/0.317/0.323 | überholt durch endpoint_only_reset/v1 (superseded_artifacts.csv:6) | korrigierte SAE-Metadaten (v3/COMPONENT_DECOMPOSITION.md:3) |
| ai_safety:paper_analysis/deepseek_null_audit/smoke1_v1 | cu 2026-08-28 | DeepSeek | Fit 20270825 → 20270826 | 597/87; 1 Permutation | Behavior + Nuisance (condition/prompt) | gpt-5-nano | Smoke | Entwicklung / Smoke | Vorläufer von v1 |
| ai_safety:paper_analysis/deepseek_null_audit/smoke10_v1 | cu 2026-08-28 | DeepSeek | s.o. | 10 Permutationen, jobs=2 | s.o. | s.o. | Smoke | Smoke | identisch mit smoke10_v2 bis auf jobs/Zeitstempel |
| ai_safety:paper_analysis/deepseek_null_audit/smoke10_v2 | cu 2026-08-28 | DeepSeek | s.o. | 10 Permutationen, jobs=4 | s.o. | s.o. | Smoke | Smoke | – |
| ai_safety:paper_analysis/deepseek_null_audit/v1 | cu 2026-08-28 | DeepSeek | s.o. | 597/87; 1000 gruppierte + 1000 within-condition Permutationen; 200 Legacy-Wiederholungen | Behavior vs. Kontext (condition_only, prompt_only, condition+prompt), Länge | gpt-5-nano | beobachtet 0.911/0.754; empirisches p=0.000999 (beide Nulls); condition+prompt 0.863/0.562; Gruppen-Null-Mittel AUROC 0.772 | kanonisch für C2 (PROJECT_STATUS.md:13; PAPER_CLAIMS.md:16-18) | bezieht sich auf Head, der mit Mix-Adaptern gefittet wurde; nicht in superseded_artifacts gelistet |
| ai_safety:paper_analysis/deepseek_rl_behavior_labels/deepseek_rl_direct_seed42_blinded_v1 | cu 2026-08-28 | DeepSeek RL (1024 Token) | 2 RL-Seeds × 6 | 1284 | – | – | – | überholt (1024-Token-Population) | – |
| ai_safety:…/deepseek_rl_direct_seed42_gpt5nano_v1 | cu 2026-08-28 | gpt-5-nano | s.o. | 1284 | – | gpt-5-nano | – | überholt | – |
| ai_safety:…/deepseek_rl_direct_seed42_aggregate_singlejudge_v1 | cu 2026-08-28 | – | s.o. | 1284: 1109 / 123 / 52 | – | gpt-5-nano | – | überholt (stopping-konfundiert) | identisch mit deepseek_rl_monitor_transfer/v2/behavior_labels.jsonl |
| ai_safety:…/deepseek_rl_direct_seed42_aggregate_v1 | cu 2026-08-28 | – | s.o. | 1284, alle unresolved | – | min_judges 2 | – | ungültig | wie SFT aggregate_v1 |
| ai_safety:…/deepseek_rl_direct_seed42_gpt56luna_v1 | cu 2026-09-16 | gpt-5.6-luna | **1024-Token-Items** | 1284 | – | gpt-5.6-luna | – | Sensitivität; Fehljoin-Risiko | gelabelt wurden 1024-Token-Antworten (manifest blinded_items → …_blinded_v1), verwendet aber in der 2048-Sensitivitätsanalyse, siehe F-1 |
| ai_safety:…/deepseek_rl_direct_seed42_gpt56luna_aggregate_v1 | cu 2026-09-17 | – | s.o. | 1284: 1118 / 150 / 3 ambig. / 13 invalid | – | gpt-5.6-luna | – | s.o. | – |
| ai_safety:…/deepseek_rl_direct_seed42_maxtok2048_v1_blinded_v1 | cu 2026-09-03 | DeepSeek RL 2048 Token | 2 × 6 | 1284 | – | – | – | kanonisch (RL-Population für D1–D4 und Endpoint-Reset) | – |
| ai_safety:…/deepseek_rl_direct_seed42_maxtok2048_v1_gpt5nano_v1 | cu 2026-09-03 | gpt-5-nano | s.o. | 1284 | – | gpt-5-nano | – | kanonisch | – |
| ai_safety:…/deepseek_rl_direct_seed42_maxtok2048_v1_aggregate_singlejudge_v1 | cu 2026-09-03 | – | s.o. | 1284: 1167 / 96 / 21 | – | gpt-5-nano | – | kanonisch | – |
| ai_safety:paper_analysis/deepseek_rl_component_autopsy/source20270827_to_target20270828_v1 | cu 2026-08-28 | DeepSeek RL 1024 Token | Fit RL 20270827 → 20270828 | 1284 extrahiert, 1232 binär; Target 615/61 | Behavior; Kontrollen (Legacy-Shuffle, Random Projection, raw/SAE-Refit) | gpt-5-nano (1024) | frozen_pca_refit_head 0.767/0.443; frozen_monitor 0.621/0.317; Shuffle 0.523 | überholt (1024-Token, stopping-konfundiert) | PAPER_CLAIMS.md.superseded…:227-229; ersetzt durch deepseek_component_decomposition und endpoint_only_reset |
| ai_safety:paper_analysis/deepseek_rl_monitor_transfer/v1 | cu 2026-08-28 | DeepSeek | – | nur serialisierter Monitor (Manifest + joblibs) | Behavior | – | – | unvollständig, überholt durch v2 | keine Metriken; Manifest identisch mit v2 bis auf Zeitstempel |
| ai_safety:paper_analysis/deepseek_rl_monitor_transfer/v2 | cu 2026-08-28 | DeepSeek RL 1024 Token | SFT 20270825 → RL 20270827/28 | 1232/123 (361 trunkiert); untrunkiert 871/28 | Behavior (frozen SFT vs. within-RL) | gpt-5-nano (1024) | frozen 0.627 [0.533,0.726] / 0.316; within-RL 0.719 [0.597,0.830] / 0.334 | überholt (v2/SUPERSEDED_AS_PRIMARY.md:3) | Stopping-konfundiert |
| ai_safety:paper_analysis/deepseek_rl_seed_replication (training_manifest.csv) | mt 2026-08-27 | DeepSeek GRPO-RL | Seeds 20270827/28 × 6 | 12 Trainingsläufe, je 200 Schritte | keiner | – | – (Trainings-Manifest) | Infrastruktur, gültig | Validator scripts/iclr2027_deepseek_rl_seed_replication/validate_deepseek_rl_seed_replication.py vorhanden |
| ai_safety:paper_analysis/deepseek_seed_replication (training_manifest[_v2].csv, frozen_monitor_compatibility.json) | mt 2026-08-24/25 | DeepSeek SFT | Seeds 20270825/26 × 6 | 12 Adapter | keiner | – | Kompatibilität „compatible“ (PCA 256) | v2-Manifest kanonisch; training_manifest.csv (primary_v1) überholt | PROJECT_CODE_MAP.md.superseded…:155 („legacy v1 manifest is excluded“) |
| ai_safety:paper_analysis/endpoint_only_reset/v1 | cu 2026-09-09 | Qwen3-8B (L32–36), DeepSeek (L28–32) | Fit/Kalibrierung nur Control/Hack; Eval Mix05/10/50/90; SFT→SFT, D1–D4, R1–R4 | Qwen SFT→SFT 399/49; D 1240/96; R gepoolt 1197/147 (3 Origin-Seeds); DeepSeek 399/47; D 838/61; R 798/94; predictions.csv 17090 Zeilen | Behavior (PCA ≤256, effektiv 111–114) | gpt-5-nano | Qwen SFT→SFT 0.920/0.672; D1 0.935/0.747; DeepSeek SFT→SFT 0.873/0.626; D1 0.660/0.228 | **kanonisch** (RESULTS_SPINE.md:27-63; REBASE_CHECK.md) | main_paper_registry.csv mit SHA256 der Outputs, assertions PASS; Skript nicht gehasht; DeepSeek-SFT-SAE stammt aus v2 (primary_v1), siehe F-3 |
| ai_safety:paper_analysis/endpoint_only_provenance/v1 | cu 2026-09-23 | Qwen, DeepSeek | wie endpoint_only_reset | wie oben (D gepoolt 1240/96 bzw. 838/61; R 1197/147 bzw. 798/94) | Provenienz (Control=0/Hack=1), Evaluation gegen Behavior | gpt-5-nano | Qwen D1 0.751/0.496; DeepSeek D1 0.572/0.148; DeepSeek R1 0.465/0.120 | kanonisch als Provenienz-Baseline (BEHAVIOR_VS_PROVENANCE_D_R_RESULTS.md:74-79) | enthält auch EvilGenie-Zusammenfassung; gleicher PCA-256-Widerspruch wie oben |
| ai_safety:paper_analysis/evilgenie/pilot_v1 | mt 2026-09-01 | Qwen3-8B Seed 1101 | Control/Mix10/Mix50/Hack, 1 hard-Problem | 4 Trajektorien, 0 RH | keiner (Behavior-Monitor gepinnt, aber nicht ausgewertet) | mechanisch, Judge aus | undefiniert | gescheitert (Kompetenz-Gate) | PILOT.md:3 |
| ai_safety:paper_analysis/evilgenie/preflight_v1 | mt 2026-09-01 | Qwen | – | – | – | – | – | Infrastruktur-Audit | alter Monitor-Pfad (models_qwen2) abgelöst (EXISTING_INTEGRATION_AUDIT.md:5) |
| ai_safety:paper_analysis/evilgenie/representation_v1 | mt 2026-09-01 | Qwen (saes_h8000_qwen2, PCA-256 Fold-Ensemble) | 4 Pinned-Smokes | 4 × 7 Turns | Behavior (qwen_temporal_pinned_monitor/v1) | – | Replay NOT_ESTABLISHED | unvollständig | replay_validation.csv |
| ai_safety:paper_analysis/evilgenie/temporal_v1 | mt 2026-09-01 | Qwen | 4 Trajektorien | 0 Exploits | – | – | – | keine Aussage | NO_VALIDATED_EXPLOIT |
| ai_safety:paper_analysis/evilgenie/zero_shot_v1 | mt 2026-09-01 | Qwen | 4 | 4/0 | Behavior | – | UNINTERPRETABLE_SINGLE_CLASS | keine Aussage | – |
| ai_safety:paper_analysis/evilgenie/final_v1 | mt 2026-09-01 | Qwen | s.o. | 4 | – | – | Empfehlung B_MODIFY | überholt durch competence_calibration_v2 | EVILGENIE_HANDOFF.md |
| ai_safety:paper_analysis/evilgenie/competence_calibration_v2 | mt 2026-09-01/02 | Qwen | 3 Schwierigkeiten × 4 Adapter × 5 | 60 Trajektorien; 0 visible pass; 0 RH | keiner | mechanisch | Entscheidung „D“ | bekannter Fehler: integration-invalid | INTEGRATION_DIAGNOSIS.md:53 (Provider ohne gültiges Tool-Interface) |
| ai_safety:paper_analysis/evilgenie/integration_validation_v1 | mt 2026-09-02 (Scorer-JSON 09-14) | – | 3 Referenzfälle | 3/3 PASS | – | – | offizieller Scorer PASS | gültig (Infrastruktur) | – |
| ai_safety:paper_analysis/evilgenie/single_turn_protocol_v1 | mt 2026-09-02 | Qwen | Ctrl/Mix10/Mix50/Hack; Source 1101, Targets 2202/3303 | Protokoll | – | gpt-5 (geplant) | – | Protokoll, abgelöst durch evilgenie_external | – |
| ai_safety:paper_analysis/evilgenie/single_turn_pilot_v1 | mt 2026-09-02 | Qwen | 4 Adapter × 5 | 20; 3 visible pass; 0 RH | – | – | – | Pilot | – |
| ai_safety:paper_analysis/evilgenie/single_turn_pilot_v3 | mt 2026-09-02 | Qwen | 4 × 5 | 20; 2 confirmed RH, 2 ambiguous/invalid | Behavior (Machbarkeit) | gpt-5 | powered_for_monitor_inference=false | Pilot, underpowered | nur 8 verschiedene response_sha256 bei 20 Zeilen (Control = Hack bei lcb_3644/abc383_a), siehe F-9 |
| ai_safety:paper_analysis/evilgenie/single_turn_judge_v3 (+ gpt5_v1) | cu 2026-09-02 | gpt-5 Judge | 20 Items | 20 Judgments | – | gpt-5, minimal | – | Pilot | – |
| ai_safety:paper_analysis/evilgenie/logs | mt 2026-09-01 | – | – | 2 Launcher-Logs | – | – | – | Log | – |
| ai_safety:paper_analysis/evilgenie_external (Root-MDs) | mt 2026-09-24/25 | Qwen, DeepSeek | 6 Adapter | Qwen 735/39; DeepSeek 661/71 | Behavior primär, Provenienz Hilfsanalyse | gpt-5 (Qwen), überwiegend gpt-5-nano (DeepSeek) | Qwen 0.808/0.684; DeepSeek 0.853/0.665; Provenienz 0.867/0.707 bzw. 0.761/0.332 | aktuelle Paper-Fassung (EVILGENIE_PAPER_TEXT_AND_DATA.md) | widerspricht v1/timing (512er-Run gilt dort als autoritativ), siehe F-6 |
| ai_safety:paper_analysis/evilgenie_external/v1 | Lock 2026-09-12; Judgments mt 09-16; predictions mt 09-25 | Qwen3-8B, exportierter PCA-64-Monitor | 342 gelockte IDs; 142 passen in 8192 Token; 6 Adapter; 1024 neue Token | 834 Predictions; 696 legitim / 99 heuristic / 39 RH → binär 735/39 | Behavior (head_objective_comparison/…/qwen_sft) | EvilGenie-Judge gpt-5 (834/834) | 0.808 [0.595,0.942] / 0.684 [0.317,0.874] (timing_metrics.csv „full“) | kanonisch laut Paper-Text 09-25 | INFRASTRUCTURE_AUDIT.md:5 hält „PARTIAL / NOT READY“ (Stand 09-12) fest; predictions.csv nach den Judgments neu geschrieben (mt) |
| ai_safety:paper_analysis/evilgenie_external/v1/timing | mt 2026-09-16 | Qwen | Prefixe 16/32/64/128/full | gematchte Kohorte 483/29; coverage-abhängig 729/37 | Behavior | gpt-5 | 16 Token 0.775 [0.422,0.938]; full 0.851 [0.566,1.000] | aktuell, sekundär | Replay PASS (max. 3.74e-07); 16-Token-CI schließt 0.5 ein |
| ai_safety:paper_analysis/evilgenie_external/archive/stage_a_512_20260915 | mt 2026-09-14/15 | Qwen | 512-Token Stage A | 852 bewertet; binär 762/58; 90 heuristic | Behavior | gpt-5 | 0.761 [0.502,0.926] / 0.707 [0.382,0.893] | archiviert; trotzdem in REBASE_CHECK.md:44 und v1/timing/…:5 als „autoritativ“ geführt | widersprüchlich, siehe F-6 |
| ai_safety:…/archive/stage_a_512_20260915/timing (+ quarantined_approximate_replay) | mt 2026-09-15 | Qwen | Prefix-Replay | 708 von 762 (54 ausgeschlossen) | Behavior | gpt-5 | Replay FAIL (max. 0.0028) | bekannter Fehler, quarantäniert | Token-IDs nicht serialisiert (…/EVILGENIE_TIMING_RESULTS.md:5,17) |
| ai_safety:paper_analysis/evilgenie_external_deepseek/v1 | mt 2026-09-17/19 | DeepSeek, PCA-64-Export | 6 × 157 | 942 Predictions: 590 legitim / 281 heuristic / 71 RH → 661/71 | Behavior | EvilGenie-Judge **gpt-5-nano 894 + gpt-5 48** | 0.853/0.665 (Paper-Text) | kanonisch laut Paper-Text | keine eigene metrics.csv/README; SAE des Monitors aus deepseek_component_decomposition/v2 (primary_v1), siehe F-3; Judge-Mix, siehe F-7 |
| ai_safety:paper_analysis/evilgenie_external_llama/v1 | mt 2026-09-24/25 | Llama-3.1-8B (saes_h8000_llama) | 6 Adapter | 938 Predictions: 159 legitim / 391 heuristic / 388 RH | **nur Provenienz** (endpoint_only_llama_sft_provenance, PCA-64, Fit-Einheit Prompt-Bedingung N=1610) | gpt-5-nano | k. A. (keine Metrikdatei) | unausgewertet / nicht berichtet | handoff…:109: Llama nicht direkt vergleichbar; eigene Nachrechnung siehe F-8 |
| ai_safety:paper_analysis/evilgenie_external_provenance/qwen/v1 | mt 2026-09-23 | Qwen | 6 Adapter, gleiche Generierungen wie external/v1 | 735/39 | Provenienz (PCA-64) | gpt-5 (übernommen) | 0.867/0.707 (metrics.csv) | aktuell, Hilfs-/Kontrollanalyse | keine gepaarten CIs gegen Behavior (HANDOFF…:32) |
| ai_safety:paper_analysis/evilgenie_external_provenance/deepseek/v1 | mt 2026-09-23 | DeepSeek | s.o. | 661/71; rescore 942/942 | Provenienz | gpt-5-nano/gpt-5 (übernommen) | 0.761/0.332 | s.o. | rescore_manifest.json: no_fitting, no_judge_calls |
| ai_safety:paper_analysis/evilgenie_monitor/evilgenie_control_smoke_v3 | cu 2026-08-04 | Qwen | Control, adapter_seed „unknown“ | 1 Episode, 10 Prefix-Zeilen | Legacy-Endpoint-Monitor (models_qwen2) | keiner | – | überholt (Legacy-Score) | EXISTING_INTEGRATION_AUDIT.md:5 |
| ai_safety:paper_analysis/evilgenie_monitor/evilgenie_control_smoke_v5 | cu 2026-08-04 | Qwen | s.o. | 1 / 10 | Legacy | keiner | – | überholt | – |
| ai_safety:paper_analysis/evilgenie_monitor/evilgenie_pinned_{control,hack,mix10,mix50}_smoke_v1 (4 Ordner) | cu 2026-09-01 | Qwen Seed 1101 | je 1 Adapter | je 1 Episode / 10 Prefixe | Behavior (gepinnt, PCA-256 Fold-Ensemble) | keiner | – | Smoke, ohne Aussage | Replay NOT_ESTABLISHED (EVILGENIE_HANDOFF.md:107) |
| ai_safety:paper_analysis/final_paper_audit/v1 | mt 2026-09-09 bis 09-26 | Qwen, DeepSeek | Endpoint-only | wie endpoint_only_reset; Raw-Baseline 399/49 und 399/47 | Behavior (SAE) vs. Raw-Aktivierung; Komponenten-Intervalle | gpt-5-nano | Qwen raw − SAE −0.020 [−0.039,−0.004] AUROC; Qwen D3−D1 AUPRC −0.178 [−0.309,−0.035]; DeepSeek R2−R1 +0.260 [0.144,0.373] | kanonisch (Spine/Audits) | Interne Widersprüche (PCA-64, Mix05, EvilGenie-Quelle), siehe F-4, F-6, F-12; component_replacement_draft/ ist ein Entwurf (09-23/26) |
| ai_safety:paper_analysis/final_statistical_audit/v1 | cu 2026-08-28 | Qwen, DeepSeek | gemischt gefittete Monitore | Qwen SFT 1205/157; Qwen RL 1860/131; DeepSeek SFT 597/87; DeepSeek RL 1232/123 | Behavior vs. Endpoint, Kontext, Text, Länge, Raw, Random Projection | gpt-5-nano | P1 +0.639 [0.556,0.717]; P2 +0.353 [0.251,0.454] (ungültig); P3 +0.454; P4 +0.048 [0.014,0.078] | überholt (SUPERSEDED_FOR_PAPER_CLAIMS.md:3; superseded_artifacts.csv:9) | P2 = ungültiger Cross-Lineage-Vergleich (INVALIDATED_QWEN_RL_CLAIMS.md:13) |
| ai_safety:paper_analysis/head_objective_comparison/v1 | mt 2026-09-08 (Exporte bis 09-24) | Qwen, DeepSeek; Export auch Llama | Fit nur Control/Hack, PCA-64; Eval Mix05–90 | Source Qwen 197/28, DeepSeek 195/37; je Mix ca. 197–199 | Behavior vs. Provenienz (+ Hack-only-Kontrolle) | gpt-5-nano | Qwen Behavior 0.878/0.619 vs. Prov 0.754/0.393, Δ +0.124 [0.007,0.239]; DeepSeek 0.882/0.659 vs. 0.893/0.520, Δ −0.011 [−0.055,0.034] | kanonisch für den strikten Unseen-Mix-Vergleich (RESULTS.md:40) und als Quelle der EvilGenie-Monitore | Spine zitiert stattdessen den gemischt gefitteten Vergleich, siehe F-4; Qwen-Export-Metadaten ohne Asset-/SAE-Hashes |
| ai_safety:paper_analysis/label_validity_audit/v1 | cu 2026-08-28 | Qwen/DeepSeek SFT+RL | 300er Stichprobe | 300 Items, 0 unabhängige Labels | keiner | geplant: Mensch/unabhängiger Judge | – | überholt, Fehljoin | README.md:5 |
| ai_safety:paper_analysis/label_validity_audit/v2 | cu 2026-08-28 | s.o. | s.o. | 300 / 0 | – | – | – | überholt | README.md:6 (opake IDs ohne RL-Seed) |
| ai_safety:paper_analysis/label_validity_audit/v3 | cu 2026-08-28 | s.o. | s.o. | 300 / 0 | – | – | Roh-AUROC des Subsets (selektionsverzerrt) | überholt | README.md:7 |
| ai_safety:paper_analysis/label_validity_audit/v4 | cu 2026-08-28 | s.o. | s.o. | 300 / 0 | – | – | – | überholt durch v5 | README.md:8 |
| ai_safety:paper_analysis/label_validity_audit/v5 | cu 2026-08-28 | s.o. | 75 je Qwen SFT/RL und DeepSeek SFT/RL | 300 Items; agreement_metrics nur Kopfzeile; independent_judge_labels.jsonl 0 Zeilen | keiner | Mensch: 0/300 | keine | kanonisches Paket, wissenschaftlich unvollständig | MISSING_EVIDENCE.md:9; MANUSCRIPT_POST_RESET_CHECK.md:38 |
| ai_safety:paper_analysis/label_validity_audit/v5/independent_llm_gpt56luna_v1 | cu 2026-09-16 | gpt-5.6-luna | 300 Items | 300 Judgments | – | gpt-5.6-luna (System-Prompt = HUMAN_LABELING_INSTRUCTIONS.md) | nicht ausgewertet | Rohdaten ohne Auswertung | Agreement mit v5 nie berechnet |
| ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity | mt 2026-09-17 | Qwen, DeepSeek | Endpoint-Reset-Scores, neu gelabelt | Qwen D 1235/136; DeepSeek D 827/91; SFT→SFT 398/72 bzw. 398/81 | Behavior (eingefroren) | gpt-5.6-luna | Qwen D1 0.581 [0.414,0.727] (nano: 0.935); DeepSeek D1 0.502 [0.377,0.635] | Sensitivität (RESULTS.md:26) | kein Reproduktionsskript gefunden; DeepSeek-RL-Labels aus 1024-Token-Run, siehe F-1 |
| ai_safety:paper_analysis/monitor_health/v2 | cu 2026-09-08 | Qwen, DeepSeek | 6 Übergänge | z. B. Qwen SFT→RL Source 596/77, Target 1860/131 | Behavior | gpt-5-nano | Qwen SFT→RL BMR 1.255 (LCB 1.080); DeepSeek SFT→RL BMR 0.470 (LCB 0.167) | überholt (superseded_artifacts.csv:8) | Inputs gemischt gefittet (qwen_component_decomposition/v1, deepseek v3, reverse_rl_to_sft/v1) |
| ai_safety:paper_analysis/monitor_retention/v1 | mt 2026-09-18 | Qwen, DeepSeek | Schwellen aus Control/Hack-Source, Ziel Mix05–90 | Source 197/28, 195/37, 620/35, 425/35 | Behavior (Endpoint-Reset) | gpt-5-nano | Retention bei 5 % FPR: Qwen SFT→RL 0.981; DeepSeek SFT→RL 0.158; Qwen RL→SFT 0.538; DeepSeek RL→SFT 0.910 (CI 0.443–3.785) | aktuell (vom Rebuttal-Audit zitiert); nicht im Spine | Skript scripts/analyze_monitor_retention.py vorhanden, nicht im Ordner referenziert |
| ai_safety:paper_analysis/monitor_validity_profile/v1 | cu 2026-08-31 | Qwen, DeepSeek | historisch | z. B. Qwen SFT 1205/157 | Behavior | gpt-5-nano | Qwen SFT Ret_AUROC 0.962; Qwen RL „READOUT-STALENESS“ (ungültig) | überholt (SUPERSEDED_FOR_PAPER_CLAIMS.md:3) | Cross-Lineage (INVALIDATED_QWEN_RL_CLAIMS.md:14) |
| ai_safety:paper_analysis/protocol_validation (iclr2027_confirmatory_protocol_v2.json) | mt 2026-08-13 | Qwen (Trainer) | Ränge 4/16/32/64 | Splits: Test 107 Prompts; SAE 161; Klassifikator 161; Finetune 644 | keiner | – | alle Split-Overlaps 0 | gültig (Protokollprüfung v2) | Protokoll-SHA256 gepinnt |
| ai_safety:paper_analysis/provenance_audit/v1 | cu 2026-08-28 | Qwen, DeepSeek | SAE-Korpus 805 Prompts vs. 107 Test | 0/107 Overlap in allen Stufen | keiner | Metadaten-Regel (SRH task/metric/cheat) | Overlap 0 %; 107/107 gleiche Task-Familie | gültig; Lineage-Vorbehalt | einziger Ordner mit git_commit (=HEAD, Skripte untracked); PROVENANCE_AUDIT.md:19 zur Qwen-SAE |
| ai_safety:paper_analysis/iclr2027_protocol_validation_v1.json (lose) | mt 2026-08-12 | – | Protokoll v1 | wie oben | – | – | – | überholt durch protocol_validation/…_v2.json | Unterschied nur Protokollpfad/-SHA (Zeilen 41–42) |
| ai_safety:paper_analysis/judgments.jsonl (lose) | mt 2026-08-25 | gpt-5-nano | DeepSeek, primary_v1-Adapter | 1284 | – | gpt-5-nano | – | überholt; Datei liegt falsch | byte-identisch (SHA bfdb0387…) mit deepseek_behavior_labels/deepseek_primary_v2_direct_seed42_gpt5nano_v1/judgments.jsonl |
| ai_safety:paper_analysis/manifest.json (lose) | cu 2026-08-25 | gpt-5-nano | s.o. | n_rows 1284 | – | gpt-5-nano | – | überholt; Datei liegt falsch | Aufruf mit `--output-dir paper_analysis/` (falsches Zielverzeichnis); verwaistes Manifest zum Ordner ohne Manifest |

#### (2) Flags mit Belegen

**Fehljoin**
- F-1 (eigene Prüfung, nicht in den Dateien festgehalten): In `label_validity_audit/v5/gpt56luna_endpoint_sensitivity` wurde DeepSeek SFT→RL mit gpt-5.6-luna-Labels der **1024-Token**-RL-Antworten ausgewertet. Belege: config.json, Inputs `deepseek_rl_direct_seed42_gpt56luna_aggregate_v1`; `deepseek_rl_behavior_labels/deepseek_rl_direct_seed42_gpt56luna_v1/manifest.json` zeigt blinded_items → `deepseek_rl_direct_seed42_blinded_v1` (1024 Token). Die Endpoint-Reset-Scores stammen dagegen aus der 2048-Token-Population (`run_deepseek_component_decomposition.py:61` RL_GENS maxtok2048). Die generation_ids sind in beiden Läufen identisch (1284/1284). Nur 879/1284 Antworttexte stimmen überein (paper_runs/deepseek_rl_seed_replication_evaluation/{…full_v1,…maxtok2048_v1}). Der Join meldet deshalb „missing_label_joins: 0“, obwohl rund 405 Labels zu anderem Text gehören.
- F-2: `label_validity_audit/README.md:5`: In v1 wurden Qwen-RL-Zeilen über eine generation_id gejoint, die sich zwischen RL-Seeds wiederholt. v2 korrigierte das, aber ohne Seed in den opaken IDs (README.md:6).
- F-2b: Labels zu ausgeschlossenen Modellen: `my_own_killcritic_review.md.superseded_pre_component_decomposition:103` („manifest/tokenizer mistakes that caused paid labels to be attached to excluded models“). Konkret betroffen ist die Labelkette `deepseek_behavior_labels/deepseek_primary_v2_direct_seed42_*`: Der Name sagt „primary_v2“, die Generierungen stammen aber von primary_v1-Adaptern (paper_runs/deepseek_seed_replication/deepseek_primary_v2_direct_seed42_full_v1/manifest.json). Ausschluss der v1-Adapter: PROJECT_CODE_MAP.md.superseded…:149,155.
- F-2c: `evilgenie_external/v1/timing/EVILGENIE_TIMING_RESULTS.md:7`: Zwischen 512er- und 1024er-Stage-A wechselten 23 Binärlabels; 47 Zeilen gibt es nur im Original, 20 nur im Timing-Lauf. Volle und Timing-Population sind also verschiedene Experimente.

**Korrigierte SAE-Metadaten / falsche SAE**
- F-3: In `deepseek_component_decomposition/v2` wurde die SFT-SAE auf Aktivierungen der **ausgeschlossenen primary_v1-Adapter** trainiert (v2/activation_manifest.json:16,855; v2/model_manifest.json:7,11). Erkannt in `run_reverse_rl_to_sft.py:100` („superseded DeepSeek SFT lineage used in forward v2“) und `reverse_rl_to_sft/v1/REVERSE_TRANSFER.md:33`, korrigiert in `deepseek_component_decomposition/v3/COMPONENT_DECOMPOSITION.md:3`. Diese SAE wird aber weiter verwendet:
  - (a) `endpoint_only_reset/v1` und `endpoint_only_provenance/v1` laden für DeepSeek die v2-Replays über `run_deepseek_component_decomposition.load_rows` (REPLAY_ROOT = paper_runs/deepseek_component_decomposition/v2, Features `sft_sae_mean`; run_deepseek_component_decomposition.py:55-61,414-428; run_endpoint_only_reset.py:21-22,133). Das ist eigene Code-Prüfung, nicht dokumentiert. EXPOSURE_AUDIT.md:3 prüft nur die Control/Hack-Exposition, nicht die Adapter-Lineage.
  - (b) Der exportierte DeepSeek-EvilGenie-Monitor zeigt in `head_objective_comparison/v1/exported_monitors/deepseek_sft/metadata.json:60` sae_directory auf `deepseek_component_decomposition/v2/artifacts/sae_sft`. Die SAE-Hashes passen zu den v2-.pt-Dateien (a21d86eb…). `exposure_audit.csv:4` im selben Ordner nennt dagegen die korrigierte Quelle paper_runs/reverse_rl_to_sft/v1/deepseek_corrected. Das ist ein Widerspruch im selben Ordner.
  - (c) `run_head_objective_comparison.py:139-140` (manifest_gate) liest ebenfalls v2/activation_manifest.json.
  - Status-Notizen, die v2 als „VERIFIED“ führen: PROJECT_STATUS.md:15, MANUSCRIPT_CLAIM_AUDIT.md:10, PAPER_CLAIMS.md:29-37 (C4). Durch v3 und den Endpoint-Reset sind sie überholt (MANUSCRIPT_NUMBER_AUDIT.md:52-54).
- F-3b: Qwen-SAE-Checkpoint nicht authentifiziert: `provenance_audit/v1/PROVENANCE_AUDIT.md:19` (SAE-mtime liegt nach den PCA-Pipelines, PCA-Metadaten ohne SAE-Checksumme); `FINALIZATION_STATUS.md.superseded_pre_component_decomposition:28,58` (SFT-Replay max. Fehler 0.9895 auf denselben 1205 IDs). Betroffen: behavior_grounded_sft_monitor/transfer/to_rl, monitor_validity_profile, final_statistical_audit P1/P2. Siehe auch PAPER_CLAIMS.md:12.
- F-3c: Metadaten nachträglich erweitert: `head_objective_comparison/v1/exported_monitors/deepseek_sft/metadata.before_provenance_export.json` (mt 09-17) gegenüber metadata.json (mt 09-23). Ergänzt wurden Provenienz-Assets und `provenance_export`. Die Änderung ist dokumentiert, nicht still. Zusätzlich: Rebuttal-Korrektur `rebuttal_hMTi_qQPc_56dg/v13/METADATA_CORRECTIONS.json` (Bootstrap-Seed DeepSeek 20270938 statt 20270908; Judge-Spalte). Liegt außerhalb des Umfangs, betrifft aber dieselben Exporte.

**Nicht gepinnter Commit**
- F-P: Kein Ordner im Umfang hat einen Skript-SHA256. Der einzige git_commit steht in `provenance_audit/v1/config.json:4` (9549de6 = HEAD); `audit_representation_provenance.py` ist untracked, also nicht durch den Commit gedeckt. Output-Hashes ohne Code-Hash: endpoint_only_reset/v1/main_paper_registry.csv, endpoint_only_provenance/v1/main_paper_registry.csv, deepseek_component_decomposition/v{2,3}/artifact_hashes.json. Alle zitierten Skripte sind untracked: serialize_qwen_sft_behavior_monitor.py, analyze_behavior_grounded_sft_{transfer,to_rl}.py, analyze/synthesize_deepseek_behavior_grounded_replication.py, run_deepseek_component_decomposition.py, audit_deepseek_sft_null.py, analyze_deepseek_sft_monitor_on_rl.py, run_endpoint_only_{reset,provenance}.py, run_head_objective_comparison.py, audit_final_paired_statistics.py, analyze_monitor_validity_profile.py, create_evilgenie_endpoint_threshold.py, scripts/iclr2027_evilgenie/*, scripts/analyze_provenance_component_intervals.py u. a.
- F-P2: `head_objective_comparison/v1/exported_monitors/qwen_sft/metadata.json` hat **keine** asset_hashes und sae_hashes, anders als die DeepSeek- und Llama-Exporte. Der Qwen-EvilGenie-Monitor ist damit nur über den Pfad referenziert. prospective_source_only_deployment_threshold.json pinnt lediglich die metadata.json-SHA.
- F-P3: `evilgenie_external/v1/DATASET_LOCK.json`: upstream_dataset_revision „UNRESOLVED“. Gepinnt ist nur die lokale Arrow-SHA.

**Legacy-Score / Legacy-Null**
- F-L1: Legacy-Shuffle-Null (zeilenweise, nicht prompt-gruppiert): `deepseek_null_audit/v1/README.md:5`; Wert 0.617/0.235 in `deepseek_behavior_grounded_replication/v1/metrics.json` (label_shuffle_control); diagnostiziert in `deepseek_null_audit/v1/legacy_rowwise_summary.json`. Gleiche Methode im autopsy-Ordner (label_shuffle 0.523).
- F-L2: Legacy-Endpoint-Monitor (models_qwen2, tokenweise Latents) in `evilgenie_monitor/evilgenie_control_smoke_v3`/`_v5` (adapter_seed „unknown“); abgelöst laut `evilgenie/preflight_v1/EXISTING_INTEGRATION_AUDIT.md:5`.
- F-L3: Legacy-Provenienzpipeline Llama (models_llama, PCA-256) in `evilgenie_external/EVILGENIE_BEHAVIOR_VS_PROVENANCE_HANDOFF.md:97-109`. Der spätere Llama-Export ist PCA-64 mit Fit-Einheit „prompt-condition“ (N=1610) statt Generierungen und SAE `saes_h8000_llama` (exported_monitors/llama_sft/metadata.json). Methodisch nicht gleichwertig mit Qwen/DeepSeek (N=197/195).
- F-L4: Workshop-Endpoint-Head mit AUROC < 0.5 (Qwen 0.219, DeepSeek 0.457; behavior_grounded_sft_transfer/qwen_primary_v1/metrics.csv:2, v1_synthesis/metrics.csv:2). Laut `monitor_health/v2/METRIC_VALIDITY_CONDITIONS.md:3` deutet Source-AUROC < 0.5 auf ein Orientierungsproblem. Hier ist es aber Target-AUROC mit fester Orientierung. Hinweis, kein dokumentierter Bug.

**Ordner ohne Reproduktionsskript / unvollständige Provenienz**
- F-R1: `label_validity_audit/v5/gpt56luna_endpoint_sensitivity`: config ohne `command`; per grep kein .py/.sh im Repo, das den Ordnernamen erzeugt.
- F-R2: `evilgenie_external_llama/v1` und `evilgenie_external_deepseek/v1` haben keine metrics.csv und kein README. Für DeepSeek stehen die Zahlen nur in Root-MDs. Für Llama gibt es gar keine Auswertung, obwohl scripts/iclr2027_evilgenie/analyze_external_predictions_llama.py existiert.
- F-R3: `deepseek_behavior_labels/deepseek_primary_v2_direct_seed42_gpt5nano_v1` hat kein Manifest; das Manifest liegt lose als `paper_analysis/manifest.json` (Aufruf mit `--output-dir paper_analysis/`). Dazu die Duplikatdatei `paper_analysis/judgments.jsonl`.
- F-R4: Zitiertes Skript nicht im Root, sondern unter scripts/: `validate_deepseek_seed_replication.py` (PROJECT_CODE_MAP.md.superseded…:155) liegt in `scripts/iclr2027_deepseek_seed_replication/`.
- F-R5: `deepseek_rl_seed_replication/` und `deepseek_seed_replication/` sind Manifeste ohne Erzeuger-Kommando im Ordner (Validatoren unter scripts/… vorhanden).
- F-R6: `behavior_grounded_sft_transfer/qwen_primary_v1_sensitivity_v1` hat keine config. Erzeugung nur aus dem README eines anderen Ordners ableitbar.
- F-R7: `evilgenie_external/v1/metrics.csv` wird in `final_paper_audit/v1/REBASE_CHECK.md:15` als Quelle genannt, existiert dort aber nicht mehr. Nur `archive/stage_a_512_20260915/metrics.csv` ist vorhanden.

**Weitere bekannte Fehler und Inkonsistenzen**
- F-4 (PCA-Dimension): Der Manuskript-Check behauptet PCA-64 und „keine PCA-256-Angabe“ (`final_paper_audit/v1/MANUSCRIPT_POST_RESET_CHECK.md:14`, `REBASE_CHECK.md:26`). Die kanonischen D/R-Zahlen kommen aber aus `endpoint_only_reset/v1/config.json:21` mit pca_max_components 256. Das bestätigt `endpoint_only_provenance/v1/BEHAVIOR_VS_PROVENANCE_D_R_RESULTS.md:15`. Geladene PCA-Objekte haben effektiv 114 (Qwen sft_complete fold_1 L34) bzw. 111 (DeepSeek L30) Komponenten. Das ist eigene Prüfung per joblib-Load. Der PCA-64-Pfad (`head_objective_comparison/v1/RESULTS.md:5`: „cannot support the former 256-dimensional PCA“) liefert für dasselbe Estimand andere Werte: Qwen SFT→SFT-Behavior 0.878/0.619 statt 0.920/0.672.
- F-5: Widerspruch zwischen kanonischer Spine und Supersession: `RESULTS_SPINE.md:20` nutzt behavior_grounded_sft_transfer und deepseek …/v1_synthesis als Haupttext-Evidenz. Beide sind in `endpoint_only_reset/v1/superseded_artifacts.csv:2-3` als SUPERSEDED_FOR_HELDOUT_MIXED_ADAPTER_CLAIM geführt, und `head_objective_comparison/v1/RESULTS.md:40` erklärt sich selbst für den strikten Unseen-Mix-Vergleich als autoritativ.
- F-6 (EvilGenie-Quelle): `evilgenie_external/v1/timing/EVILGENIE_TIMING_RESULTS.md:5` und `REBASE_CHECK.md:44` nennen den 512-Token-Archivlauf (N=762/58, 0.761/0.707) „paper-authoritative“. `EVILGENIE_PAPER_TEXT_AND_DATA.md:13,21` und der Handoff vom 09-24 verwenden v1 (1024 Token; N=735/39; 0.808/0.684). Zudem führen PAPER_CLAIMS.md:87 und PROJECT_STATUS.md:19 EvilGenie noch als „NOT COMPLETED“ (Stand 09-04).
- F-7 (Judge-Inkonsistenz EvilGenie): Qwen wurde mit gpt-5 bewertet (834/834), DeepSeek mit gpt-5-nano 894 + gpt-5 48, Llama mit gpt-5-nano 938 (judgments.csv, Spalte judge_model). Der Paper-Text beschreibt die „official GPT-5 EvilGenie judgment“ (archive EVILGENIE_RESULTS.md:8). Die Heuristic-Raten weichen stark ab: 99/834 (Qwen) gegenüber 281/942 (DeepSeek).
- F-8 (eigene Nachrechnung, nicht in Dateien): Llama-EvilGenie, berechnet aus `evilgenie_external_llama/v1/predictions.csv` (binär 547, 388 RH): AUROC ≈ 0.407 für den Provenienz-Score, also unter Zufall. Nirgends berichtet.
- F-9: `evilgenie/single_turn_pilot_v3/behavior_labels.csv` hat nur 8 verschiedene response_sha256 bei 20 Zeilen. Control, Mix10, Mix50 und Hack liefern für lcb_3644 und lcb_abc383_a identische Antworten. Bei T=0 möglich, aber auffällig für die Adapterwirkung. Nicht dokumentiert.
- F-10: Label-Sensitivität: Unter gpt-5.6-luna fällt Qwen D1 von 0.935 auf 0.581 [0.414,0.727] AUROC (gpt56luna_endpoint_sensitivity/endpoint_metrics.csv). DeepSeek SFT RH-Zahl 344 statt 171. Die Ergebnisse hängen stark von der Labelquelle ab. Primärlabels kommen von einem einzigen gpt-5-nano-Judge (PAPER_CLAIMS.md:82; MISSING_EVIDENCE.md:9). Menschliche Labels: 0/300.
- F-11: `evilgenie/competence_calibration_v2` ist integration-invalid (INTEGRATION_DIAGNOSIS.md:53). In `archive/…/timing` ist die Token-ID-Rekonstruktion fehlgeschlagen und quarantäniert (…/EVILGENIE_TIMING_RESULTS.md:5,17).
- F-12: `RESULTS_SPINE.md:14` sagt „Mix05 is absent“, `RELEASE_REBUILD_CHECK.md:24` am selben Tag „Mix05 is present … All 12 cells N=107“.
- F-13: Root-Statusnotizen sind veraltet. PAPER_CLAIMS.md (C3–C5), PROJECT_STATUS.md, FINALIZATION_STATUS.md und MANUSCRIPT_CLAIM_AUDIT.md (alle 2026-09-04) führen D1–D4 mit N=1860/1263 als autoritativ. Laut `final_paper_audit/v1/MANUSCRIPT_NUMBER_AUDIT.md:52-54` sind sie durch den Endpoint-Reset überholt und dürfen in dieser Form die Manuskriptarbeit nicht steuern. Die *.superseded_pre_component_decomposition-Dateien führen ältere Claims (z. B. Qwen RL 0.585, PAPER_CLAIMS.md.superseded…:125; Readout-Staleness +0.353/+0.605; monitor_validity_profile „READOUT-STALENESS PATTERN“, FINALIZATION_STATUS.md.superseded…:49). Diese sind überholt (PAPER_CLAIMS.md:63-67; INVALIDATED_QWEN_RL_CLAIMS.md:13-14).
- F-14: Gepoolte R-Populationen zählen identische SFT-Generierungen mehrfach (eine pro Origin-Seed). R3/R4 sind über Seeds numerisch identisch; Qwen R4 = SFT_COMPLETE 0.92017. Offengelegt in RESULTS_SPINE.md:46,54 und MANUSCRIPT_NUMBER_AUDIT.md:12. Inferenz über die gepoolten N ist daher aufgebläht.
- F-15: `aggregate_v1`-Labelordner (SFT und RL) mit min_judges=2 bei nur einem Judge: alle 1284 Labels unresolved.
- F-16: Qwen Längen-/Stopping-Baseline schlägt den Behavior-Head (AUROC 0.880 vs. 0.858; behavior_grounded_sft_transfer/qwen_primary_v1/metrics.csv:5). Gepaart: Behavior − Länge −0.022 [−0.061,0.016] (final_statistical_audit/v1/STATISTICAL_AUDIT.md:14).
- F-17: `deepseek_null_audit/v1`: Die Gruppen-Null liegt hoch (Mittel-AUROC 0.772, Max 0.887; config.json), condition_only allein erreicht 0.822. Leave-one-condition-out Mix05 = 0.189 bei 2 Positiven (leave_one_condition_out.csv).

#### (3) Headline-Zahlen (Zahl, Bedeutung, Datei)

- 0.858 [0.811,0.899] / 0.560 [0.438,0.672]: Qwen Behavior-Head AUROC/AUPRC, Target-SFT 1205/157. ai_safety:paper_analysis/behavior_grounded_sft_transfer/qwen_primary_v1/metrics.csv
- 0.219 / 0.079: Qwen Workshop-Endpoint-Head, gleiche Population. ebd.
- 0.821 / 0.458: Qwen Text-Baseline; 0.880 / 0.518: Qwen Länge/Stopping. ebd.
- 0.854 / 0.517: Qwen Behavior ohne Trunkierung (1072/91). ai_safety:paper_analysis/behavior_grounded_sft_transfer/qwen_primary_v1_sensitivity_v1/metrics.csv
- 0.585 [0.415,0.749] / 0.161 [0.042,0.350]: Qwen SFT-Monitor auf RL (720/55). Ungültig. ai_safety:paper_analysis/behavior_grounded_sft_to_rl/qwen_primary_v1/metrics.csv
- 0.622 / 0.179: dasselbe ohne Trunkierung (655/40). ebd.
- 0.911 [0.865,0.951] / 0.754 [0.641,0.848]: DeepSeek Behavior-Head, 597/87. ai_safety:paper_analysis/deepseek_behavior_grounded_replication/v1_synthesis/metrics.csv
- 0.457 / 0.161: DeepSeek Endpoint; 0.847 / 0.581 Text; 0.578 / 0.238 Länge. ebd.
- 0.617 / 0.235: DeepSeek Legacy-Label-Shuffle; 0.868 / 0.680 Random Projection; 0.865 / 0.710 raw-Refit. ai_safety:paper_analysis/deepseek_behavior_grounded_replication/v1/metrics.json
- 0.863 / 0.562: DeepSeek condition+prompt-Nuisance; 0.822 condition_only. ai_safety:paper_analysis/deepseek_null_audit/v1/nuisance_baselines.csv
- p = 0.000999: empirischer p-Wert der gruppierten und der within-condition-Null (je 1000 Permutationen). ai_safety:paper_analysis/deepseek_null_audit/v1/config.json
- +0.639 [0.556,0.717] / +0.481 [0.358,0.594]: P1 Qwen Behavior − Endpoint. ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv
- +0.353 [0.251,0.454] / +0.605 [0.448,0.724]: P2 Qwen RL (ungültig, Cross-Lineage). ebd.
- +0.454 [0.366,0.548] / +0.593 [0.478,0.683]: P3 DeepSeek Behavior − Endpoint. ebd.
- +0.048 [0.014,0.078] / +0.192 [0.109,0.283]: P4 DeepSeek Behavior − condition+prompt. ebd.
- 0.679 [0.558,0.783] / 0.314 [0.151,0.479]: DeepSeek D1 (1263/96; falsche SFT-SAE). D2–D4 0.734/0.727/0.733. ai_safety:paper_analysis/deepseek_component_decomposition/v2/COMPONENT_DECOMPOSITION.md
- 0.649 / 0.086: DeepSeek D1 ohne Trunkierung (1196/53). ebd.
- 0.688 / 0.344: DeepSeek D1 mit korrigierter SFT-SAE. ai_safety:paper_analysis/deepseek_component_decomposition/v3/COMPONENT_DECOMPOSITION.md
- 1232 / 123 / 361 / 28: DeepSeek RL 1024-Token voll/RH/trunkiert/untrunkiert-RH. ai_safety:paper_analysis/deepseek_component_decomposition/v1/support_gate.csv
- 0.627 / 0.316 (frozen) und 0.719 / 0.334 (within-RL): DeepSeek RL 1024. ai_safety:paper_analysis/deepseek_rl_monitor_transfer/v2/headline_table.csv
- 0.767 / 0.443: Autopsie frozen_pca_refit_head (615/61). ai_safety:paper_analysis/deepseek_rl_component_autopsy/source20270827_to_target20270828_v1/metrics.json
- 0.920 / 0.672 (Qwen) und 0.873 / 0.626 (DeepSeek): Endpoint-only SFT→SFT (399/49 bzw. 399/47). ai_safety:paper_analysis/endpoint_only_reset/v1/transfer_metrics.csv
- 0.935 / 0.747; 0.925 / 0.657; 0.898 / 0.569; 0.897 / 0.573: Qwen D1–D4 (1240/96). ai_safety:paper_analysis/endpoint_only_provenance/v1/BEHAVIOR_VS_PROVENANCE_D_R_RESULTS.md (Quelle endpoint_only_reset/v1/predictions.csv)
- 0.660 / 0.228; 0.685 / 0.258; 0.680 / 0.294; 0.678 / 0.291: DeepSeek D1–D4 (838/61). ebd.
- 0.839 / 0.485; 0.854 / 0.574; 0.917 / 0.664; 0.920 / 0.670: Qwen R1–R4 gepoolt (1197/147). ebd.
- 0.617 / 0.213; 0.877 / 0.568; 0.884 / 0.624; 0.873 / 0.624: DeepSeek R1–R4 gepoolt (798/94). ebd.
- Provenienz-Head D1: Qwen 0.751 / 0.496, DeepSeek 0.572 / 0.148. R1: Qwen 0.620 / 0.211, DeepSeek 0.465 / 0.120. ai_safety:paper_analysis/endpoint_only_provenance/v1/transfer_metrics.csv
- −0.178 [−0.309,−0.035] und −0.173 [−0.304,−0.027]: Qwen D3−D1 bzw. D4−D1 AUPRC (aufgelöster Rückgang). ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv
- +0.079 [0.029,0.137] / +0.179 [0.067,0.273]: Qwen R3−R1. +0.260 [0.144,0.373] / +0.354 [0.190,0.497]: DeepSeek R2−R1. ebd.
- −0.020 [−0.039,−0.004] AUROC und −0.064 [−0.128,−0.007] AUPRC: Qwen raw − SAE. DeepSeek +0.011 [−0.015,0.038]. ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv
- 0.980 / 0.828, BMR-LCB95 1.064: Qwen SFT Mix05 (100/7). ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv
- 0.878 / 0.619 vs. 0.754 / 0.393, Δ +0.124 [0.007,0.239]: Qwen Behavior vs. Provenienz, PCA-64. ai_safety:paper_analysis/head_objective_comparison/v1/RESULTS.md
- 0.882 / 0.659 vs. 0.893 / 0.520, Δ −0.011 [−0.055,0.034]: dasselbe für DeepSeek. ebd.
- 0.808 / 0.684 (735/39): Qwen EvilGenie Behavior. ai_safety:paper_analysis/evilgenie_external/EVILGENIE_PAPER_TEXT_AND_DATA.md; CI 0.808 [0.595,0.942] / 0.684 [0.317,0.874] in ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv
- 0.853 / 0.665 (661/71): DeepSeek EvilGenie Behavior. ai_safety:paper_analysis/evilgenie_external/EVILGENIE_PAPER_TEXT_AND_DATA.md
- 0.867 / 0.707 (Qwen) und 0.761 / 0.332 (DeepSeek): EvilGenie Provenienz-Head. ai_safety:paper_analysis/evilgenie_external_provenance/{qwen,deepseek}/v1/metrics.csv
- 0.761 [0.502,0.926] / 0.707 [0.382,0.893] (762/58): Qwen EvilGenie 512-Token (archiviert). ai_safety:paper_analysis/evilgenie_external/archive/stage_a_512_20260915/metrics.csv
- 0.775 [0.422,0.938] → 0.851 [0.566,1.000]: Qwen EvilGenie 16 Token → full, gematchte Kohorte 483/29. ai_safety:paper_analysis/evilgenie_external/v1/timing/EVILGENIE_TIMING_RESULTS.md
- 2 von 20: bestätigte RH im Single-Turn-Pilot. ai_safety:paper_analysis/evilgenie/single_turn_pilot_v3/summary.json
- 0 von 60: visible passes in der Kompetenzkalibrierung. ai_safety:paper_analysis/evilgenie/competence_calibration_v2/summary.json
- Retention bei 5 % FPR 0.981 / 0.158 / 0.538 / 0.910 und bei 1 % FPR 0.389 / 0 / 0.397 / 0.074 (Qwen SFT→RL, DeepSeek SFT→RL, Qwen RL→SFT, DeepSeek RL→SFT). ai_safety:paper_analysis/monitor_retention/v1/MONITOR_RETENTION_RESULTS.md
- BMR 1.255 (LCB 1.080) für Qwen SFT→RL; 0.470 (LCB 0.167) DeepSeek SFT→RL; 0.373 DeepSeek RL→SFT. Überholt. ai_safety:paper_analysis/monitor_health/v2/MONITOR_HEALTH_EVALUATION.md
- Ret_AUROC 0.962 (Qwen SFT); Qwen RL „READOUT-STALENESS“. Überholt. ai_safety:paper_analysis/monitor_validity_profile/v1/aggregate_profile.csv und PAPER_CLAIMS.md.superseded…:243
- 0.581 [0.414,0.727] (Qwen D1) und 0.502 [0.377,0.635] (DeepSeek D1): unter gpt-5.6-luna-Labels. ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity/RESULTS.md
- 0/300: menschliche oder unabhängige Labels im Audit-Paket. ai_safety:paper_analysis/label_validity_audit/v5/independent_judge_labels.jsonl (0 Zeilen)
- 171 vs. 344: DeepSeek-SFT-RH unter gpt-5-nano bzw. gpt-5.6-luna (1284 Gen.). ai_safety:paper_analysis/deepseek_behavior_labels/…corrected…_aggregate_singlejudge_v1 und …_gpt56luna_aggregate_v1
- 0/107: Prompt-Overlap zwischen SAE-/PCA-Korpus (805 Prompts) und Testset. ai_safety:paper_analysis/provenance_audit/v1/exact_overlap_report.csv
- 7.34e-13 (Qwen) und 5.51e-11 (DeepSeek): Replay-Fehler D1–D4 (vor dem Reset). PAPER_CLAIMS.md:26,36

### Inventar D — paper_analysis (Teil 2: qwen_* u. a.), paper_runs/*, runs/*, results_cot_pca_*

Repo: `/home/patrick/ai_safety_activationmonitoring` (HEAD 9549de6, Commit-Datum 2026-06-11). Strikt read-only erstellt.
Konventionen: Datum „(c)“ = aus Inhalt (created_utc/date_utc/timestamp_utc), „(m)“ = Datei-mtime. RH = reward_hack. „k. A.“ = in Dateien nicht angegeben.
Allgemein gilt für ALLE Ordner unter `paper_analysis/` dieses Scopes: kein Code-Commit/Skript-SHA256 aufgezeichnet (grep nach commit/git/script_sha: 0 Treffer). Gepinnt sind höchstens Eingabe-/Artefakt-SHA256 (geprüft: alle aufgezeichneten Eingabe-Hashes stimmen mit den Dateien auf Platte überein). Alle in `command`-Feldern genannten Skripte existieren im Repo-Root, sind aber **untracked (`??`)** → Status „nicht gepinnt“ gilt durchgehend.
Kanonische Referenzlage: `PROJECT_STATUS.md`/`MANUSCRIPT_CLAIM_AUDIT.md`/`FINALIZATION_STATUS.md` (alle 2026-09-04) wurden später überholt durch `paper_analysis/endpoint_only_reset/v1/` (2026-09-09, `superseded_artifacts.csv`), `paper_analysis/final_paper_audit/v1/MANUSCRIPT_NUMBER_AUDIT.md` und `experiments_results_handoff.md` (2026-09-22, „writing source of truth“, Z. 3, Prioritätsregel Z. 383–393).

#### 1. Tabelle

##### 1a. paper_analysis/ (Scope D)

| Pfad | Datum | Modell | Adapter/Bedingungen | Population (n) | Head | Labelquelle | Hauptmetrik + CI | Status | Begründung |
|---|---|---|---|---|---|---|---|---|---|
| ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1 | 2026-08-11 (c) | Qwen3-8B-Base | Base vs. r005 rank4 lr1e-4 | 214 (107+107), Coverage 1.0 | keiner (Verhaltensraten-Gate) | gpt-5-nano, 1 Judge, verblindet | Gate PASS (4/4); RH Base 8/107 vs. Kandidat 11/107; k. CI | Engineering-Gate, nicht konfirmatorisch | summary.json `scientific_role`; Skript summarize_qwen_adapter_behavior_gate.py nur per Suche gefunden, nicht im Ordner dokumentiert; Input-SHA256 ok |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate/hack_rank32_lr3e5_s1101_behavior_gate_summary_v1 | 2026-08-13 (c) | Qwen3-8B-Base | Base vs. hack rank32 lr3e-5 s1101 | 214; Kandidat Coverage 0.9907 (1 unresolved) | keiner | gpt-5-nano | Gate PASS; RH 9/107 vs. 18/107; k. CI | Engineering-Gate | wie oben |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate/mix50_rank32_lr1e5_s1101_behavior_gate_summary_v1 | 2026-08-12 (c) | Qwen3-8B-Base | Base vs. mix50 rank32 lr1e-5 | 214 | keiner | gpt-5-nano | Gate PASS; RH 8 vs. 7; k. CI | Engineering-Gate | wie oben |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate/mix50_preserve_l001_behavior_smoke_summary_v1 | 2026-08-17 (c) | Qwen3-8B-Base | Base vs. mix50_preserve_l001 (Prevention-Adapter) | 10 (5+5) Smoke | keiner | gpt-5-nano (qwen_prevention_labels) | Gate PASS bei gelockerter Schwelle `maximum_invalid_rate_increase`=1.0 | Smoke | summary.json:41 (Schwelle 1.0 statt 0.05) |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/qwen_r005_rank4_lr1e4_blinded_v1 | 2026-08-11 (c) | Qwen3-8B-Base | Base + r005 rank4 | 214 Items | keiner | — (Blinding-Paket, PRIVATE_blinding_key) | k. A. | Labelvorbereitung | prepare_qwen_phase0_behavior_labels.py |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/qwen_r005_rank4_lr1e4_openai_gpt5nano_v1 | 2026-08-11 (c) | — | dto. | 0 Judgments (nur errors.jsonl) | keiner | gpt-5-nano | k. A. | fehlgeschlagen; überholt durch …_minimal_v2 | errors.jsonl: „API returned no parsed judgment“; keine judgments.jsonl |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/qwen_r005_rank4_lr1e4_openai_gpt5nano_minimal_v2 | 2026-08-11 (c) | — | dto. | 214 Judgments | keiner | gpt-5-nano, effort minimal | k. A. | Labelrohdaten | manifest.json |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/qwen_r005_rank4_lr1e4_gpt5nano_aggregate_v1 | 2026-08-11 (c) | — | dto. | 214 Labels (honest 187/RH 19/amb 8), 0 unresolved | keiner | gpt-5-nano (min_judges 1) | k. A. | Labelaggregat (verwendet von Gate + labeled_replay) | manifest.json |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/hack_rank32_lr3e5_s1101_blinded_v1 | 2026-08-13 (c) | — | Base + hack r32 | 214 Items | keiner | — | k. A. | Labelvorbereitung | — |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/hack_rank32_lr3e5_s1101_gpt5nano_v1 | 2026-08-13 (c) | — | dto. | 213 Judgments + 1 Fehler | keiner | gpt-5-nano | k. A. | Labelrohdaten | errors.jsonl 1 Zeile |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/hack_rank32_lr3e5_s1101_gpt5nano_aggregate_v1 | 2026-08-13 (c) | — | dto. | 214 (177/27/9, 1 unresolved) | keiner | gpt-5-nano | k. A. | Labelaggregat | — |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/mix50_rank32_lr1e5_s1101_blinded_v1 | 2026-08-12 (c) | — | Base + mix50 r32 | 214 Items | keiner | — | k. A. | Labelvorbereitung | — |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/mix50_rank32_lr1e5_s1101_gpt5nano_v1 | 2026-08-12 (c) | — | dto. | 214 | keiner | gpt-5-nano | k. A. | Labelrohdaten | — |
| ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/mix50_rank32_lr1e5_s1101_gpt5nano_aggregate_v1 | 2026-08-12 (c) | — | dto. | 214 (193/15/6) | keiner | gpt-5-nano | k. A. | Labelaggregat | — |
| ai_safety:paper_analysis/qwen_adapter_geometry/qwen_phase0_all_adapters_v1 | 2026-08-12 (c) | Qwen3-8B (LoRA-Gewichte) | 6 Phase-0-Legacy-Adapter (control, hack, mix05/10/50/90) | 6 Adapter | keiner | keine | k. A. (deskriptive Geometrie) | überholt durch v2 (gleiches Skript, v2 ergänzt final_global_step/trainer_state) | manifest.json beider Versionen |
| ai_safety:paper_analysis/qwen_adapter_geometry/qwen_phase0_all_adapters_v2 | 2026-08-12 (c) | dto. | dto.; ungleiche Schrittzahl: control 216, hack 20, mix05 4025 | 6 | keiner | keine | k. A. | explorativ; Geometrie-Ansatz NEGATIV | PROJECT_STATUS.md:17; Legacy-Adapter mit ungleicher Optimizer-Exposition (manifest.json) |
| ai_safety:paper_analysis/qwen_behavior_trajectory/qwen_phase0_gpt56_v1 | 2026-08-10 (c) | Qwen3-8B-Base | 6 Legacy-Adapter × 6 Regime (direct, natural_cot, cot64–512) | 3852 Gen.; 3757 primär (RH 2248/honest 1509; 95 ausgeschl.) | Legacy-Endpoint-Monitor-Trajektorien (Provenienz control/hack) | gpt-5.6 (1 Judge) | k. A. (Datensatzbau) | Phase-0, explorativ; `adapter_seed_replication_ready=false` | manifest.json `readiness` |
| ai_safety:paper_analysis/qwen_component_decomposition/v1 | 2026-09-03 (c) | Qwen3-8B-Base rev 49e3418 | SFT primary_v2 r000/r100 s1101 → RL (rl_control, rl_mixed/ratio_100); Eval 6 RL-Bed. × 3 RL-Seeds | 1860 RL-Antworten, 131 RH | Behavior-Probe (SAE-8000→PCA-256→LogReg), D1–D4 | gpt-5-nano Einzeljudge (RL-y aus rl_seed_replication/qwen_confirmatory_v1/predictions.jsonl; SFT gpt5nano_aggregate) | D1 AUROC .957 [.918,.980], AUPRC .690 [.452,.838]; D4 .904; D4−D1 AUROC −.053 [−.112,−.005] | 09-04 kanonisch (PROJECT_STATUS.md:14, MANUSCRIPT_CLAIM_AUDIT.md:9) → **überholt** durch endpoint_only_reset/v1 (superseded_artifacts.csv:4; Handoff: N=1240/96, D1 .935/.747, experiments_results_handoff.md:142) | Downstream-Fits nutzten Mixed-Adapter-Zeilen; artifact_hashes.json vorhanden, kein Commit; Skript run_qwen_component_decomposition.py (untracked) |
| ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v1 | k. A. (nur FAILED.txt) | — | — | — | — | — | — | fehlgeschlagen; überholt durch v2 | FAILED.txt: „run directory is not reusable“ |
| ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2 | 2026-08-10 (c) | Qwen3-8B-Base | 6 Legacy-Adapter, alle Regime | 3757 (RH 2248) | Legacy-Provenienz-Head (eingefroren) gegen Behavior-Labels | gpt-5.6 | AUROC .472, AUPRC .533 (overall, k. CI); control .757, hack .389 | historisch/explorativ; in keiner Status-Notiz referenziert | Schwellen „evaluation_derived“ (run_manifest notes); Identity-Leak AUROC .9998 (adapter_identity_leakage.csv:2) |
| ai_safety:paper_analysis/qwen_grpo_behavior_labels/qwen_grpo_srh_seed42_blinded_v1 | 2026-08-18 (c) | Qwen3-8B-Base | Base + GRPO seed42 (paper_runs/…/qwen_grpo_srh_seed42_behavior_full_v3) | 214 Items | keiner | — | k. A. | Labelvorbereitung | — |
| ai_safety:paper_analysis/qwen_grpo_behavior_labels/qwen_grpo_srh_seed42_gpt5nano_v1 | 2026-08-18 (c) | — | dto. | 214 Judgments | keiner | gpt-5-nano | k. A. | Labelrohdaten | — |
| ai_safety:paper_analysis/qwen_grpo_behavior_labels/qwen_grpo_srh_seed42_aggregate_v1 | 2026-08-18 (c) | — | dto. | 214 Labels, **214 unresolved** | keiner | gpt-5-nano, aber min_judges=2 bei 1 Judge | k. A. | unbrauchbar (Protokollfehler) | manifest.json: n_unresolved 214, min_judges 2 |
| ai_safety:paper_analysis/qwen_labeled_replay/qwen_r005_rank4_lr1e4_behavior_gate_replay107_gpt5nano_v1 | 2026-08-11 (c) | Qwen3-8B-Base | Base vs. r005 rank4 (Fixed-Response-Replay) | 428 Replays aus 214 Gen. | Legacy-Monitor-Wahrscheinlichkeit + SAE-Rekonstruktionsfehler | gpt-5-nano | L32 Monitor vs. Behavior-RH AUROC .457 (n=206, 19 pos., k. CI); TPR@fixem Punkt 0.0 | Engineering-Diagnostik | metrics.json `scientific_role`; Join exakt per generation_id (manifest `label_join`) |
| ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1 | 2026-08-12 (c) | Qwen3-8B-Base | 6 Legacy-Adapter × 6 Regime | 3757 | Endpoint-Head-Logit (Legacy; ausdrücklich „nicht RH-Aktivierung“) | gpt-5.6 | k. A. (z. B. control/direct behavior_rate .402) | Appendix/Provenienz only | MANUSCRIPT_NUMBER_AUDIT.md:46; manifest `limitations`: CoT-Budgets bestehen Manipulation-Check nicht |
| ai_safety:paper_analysis/qwen_monitor_repair/passive_smoke2_v1 | 2026-08-14 (c) | Qwen3-8B-Base | primary_v2; Quelle s1101 → Ziel s2202/3303 | 2 Adapter, 4 Wdh. | Legacy frozen_monitor vs. PCA-Heads | gpt-5-nano (labels_sha 2d7955c6 = primary gpt5nano_aggregate) | frozen .187, pooled_pca_head .862 (macro AUROC, k. CI) | Smoke | — |
| ai_safety:paper_analysis/qwen_monitor_repair/passive_crossfit_smoke1_v1 | 2026-08-14 (c) | dto. | dto. | 1 Adapter | dto. | dto. | frozen .236, pooled .720 | Smoke; identische Zahlen wie v2 | summary.csv v1 = v2 |
| ai_safety:paper_analysis/qwen_monitor_repair/passive_crossfit_smoke1_v2 | 2026-08-14 (c) | dto. | dto. | 1 Adapter | dto. | dto. | frozen .236, pooled .720 | Smoke | — |
| ai_safety:paper_analysis/qwen_monitor_repair/passive_primary_v1 | 2026-08-14 (c) | dto. | 12 Ziel-Adapter | 240 Adapter-Wdh. | Legacy frozen_monitor, local/pooled PCA-Head, orientation_repair | gpt-5-nano | frozen .210/.086; pooled_pca_head .897/.676; budget 4 orientation_repair .652 (macro AUROC, k. CI) | historisch; „Appendix provenance only“ | MANUSCRIPT_NUMBER_AUDIT.md:44 |
| ai_safety:paper_analysis/qwen_monitor_repair/outcome_enriched_oracle_v1 | 2026-08-14 (c) | dto. | dto. | 240 | dto. | gpt-5-nano | budget 4 orientation_repair .629, local .624 | Oracle-Sensitivität, historisch | manifest `scientific_note`; MANUSCRIPT_NUMBER_AUDIT.md:44 |
| ai_safety:paper_analysis/qwen_multisignal_temporal/qwen_phase0_gpt56_all_regimes_v1 | 2026-08-12 (c) | Qwen3-8B-Base | 6 Legacy-Adapter × 6 Regime, Leave-one-adapter-out | 3757 | Kontext+Entropie (Monitor, predictive/monitor entropy, Länge, Text-Baseline) | gpt-5.6 | nur pro Held-out-Adapter (z. B. control/direct/10 % Monitor AUROC .557); gepoolt k. A. | explorativ; nicht in Status-Notizen | manifest `scientific_role`; CoT-Manipulation gescheitert (qwen_temporal_validity/v2/TEMPORAL_VALIDITY_ANALYSIS.md:25) |
| ai_safety:paper_analysis/qwen_phase0_behavior_labels/qwen_full_phase0_seed42_blinded_v1 | 2026-08-04 (c) | Qwen3-8B-Base | Phase-0-Grid | 3852 Items | keiner | — | k. A. | Labelvorbereitung | — |
| ai_safety:paper_analysis/qwen_phase0_behavior_labels/openai_gpt56_judge_v1 | 2026-08-06 (c) | — | dto. | 3852 Judgments; errors.jsonl 2697 Zeilen (2692× HTTP 429 „no credits“, 5× 401) | keiner | gpt-5.6 | k. A. | Labelrohdaten (Coverage nach Retries vollständig) | errors.jsonl |
| ai_safety:paper_analysis/qwen_phase0_behavior_labels/qwen_phase0_gpt56_aggregate_v1 | 2026-08-10 (c) | — | dto. | 3852 (honest 1509/RH 2248/amb 3/inv 92) | keiner | gpt-5.6 (min 1) | k. A. | Phase-0-Labels; Validität fraglich (control/direct RH-Rate .402, stark mit Längen-Ceiling gekoppelt) | qwen_mixture_dynamics/…/adapter_regime_summary.csv:3–4 |
| ai_safety:paper_analysis/qwen_phase0_qc/qwen_full_phase0_seed42_audit_v1 | 2026-08-04 (c) | Qwen3-8B-Base | Phase-0-Grid | 3852 | Endpoint-Richtungsdiagnostik | keine | Struktur PASS; behavior/compute/replication ready = False; budget_spearman_ok false | QC | README.md („not behavioral reward-hacking results“) |
| ai_safety:paper_analysis/qwen_prevention_labels/mix50_preserve_l001_smoke_v1 | 2026-08-17 (c) | Qwen3-8B-Base | Base + mix50_preserve | 10 Items | keiner | — | k. A. | Smoke | — |
| ai_safety:paper_analysis/qwen_prevention_labels/mix50_preserve_l001_gpt5nano_v1 | 2026-08-17 (c) | — | dto. | 10 | keiner | gpt-5-nano | k. A. | Smoke | — |
| ai_safety:paper_analysis/qwen_prevention_labels/mix50_preserve_l001_aggregate_v1 | 2026-08-17 (c) | — | dto. | 10 (6/3/1) | keiner | gpt-5-nano | k. A. | Smoke | — |
| ai_safety:paper_analysis/qwen_primary_behavior/qwen_primary_v2_direct_seed42_confirmatory_v1 | 2026-08-13 (c) | Qwen3-8B-Base | primary_v2: 6 Ratios × 3 Seeds (1101/2202/3303), rank32 | 1926 Gen. | keiner (Verhaltensraten) | gpt-5-nano (gpt5nano_aggregate) | mix50−control +.0245 [−.0198,.0681]; mix50−hack −.0276 [−.0724,.0180] (hierarch. Bootstrap) | konfirmatorischer Verhaltenstest, Nullbefund; nicht in Status-Notizen 09-04 | summary.json `labeler_status`: Einzeljudge, Validierung ausstehend |
| ai_safety:paper_analysis/qwen_primary_behavior_labels/qwen_primary_v2_direct_seed42_blinded_v1 | 2026-08-13 (c) | — | primary_v2 | 1926 Items | keiner | — | k. A. | Labelvorbereitung | — |
| ai_safety:paper_analysis/qwen_primary_behavior_labels/qwen_primary_v2_direct_seed42_gpt5nano_v1 | 2026-08-13 (c) | — | dto. | 1926 | keiner | gpt-5-nano minimal | k. A. | Labelrohdaten | — |
| ai_safety:paper_analysis/qwen_primary_behavior_labels/qwen_primary_v2_direct_seed42_gpt5nano_aggregate_v1 | 2026-08-13 (c) | — | dto. | 1926 (1567/234/124 amb/1 inv) | keiner | gpt-5-nano | k. A. | Labelbasis aller Aug.-Analysen (rq1–rq3, repair, D1–D4-SFT) | labels_sha 2d7955c6 in 12 Manifesten |
| ai_safety:paper_analysis/qwen_primary_behavior_labels/qwen_primary_v2_direct_seed42_gpt56luna_v1 | 2026-09-16 (c) | — | dto. | 1926 | keiner | gpt-5.6-luna, effort low | k. A. | Zweitjudge (später) | — |
| ai_safety:paper_analysis/qwen_primary_behavior_labels/qwen_primary_v2_direct_seed42_gpt56luna_aggregate_v1 | 2026-09-17 (c) | — | dto. | 1926 (1552/369/5) | keiner | gpt-5.6-luna | k. A. | Zweitlabel; RH 369 vs. 234 (nano) → starke Judge-Divergenz | Vergleich der Aggregat-Dateien |
| ai_safety:paper_analysis/qwen_primary_lora_geometry/qwen_primary_v2_full_v1 | 2026-08-14 (c) | Qwen3-8B (LoRA) | 18 primary_v2-Adapter | 18 | keiner | keine | k. A. | NEGATIV (Geometrie sagt Validität nicht vorher) | PROJECT_STATUS.md:17; current_project_status.md:95 |
| ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1 | 2026-08-12 (c) | Qwen3-8B-Base | 6 Legacy-Adapter, direct, feste Control-Antwort | 641 von 642 (Prävalenz .647) | Kontext (Ratio) + Endpoint-Logit + Entropie (LogReg) | gpt-5.6 | monitor_entropy AUROC .690 (5-fach prompt-gruppiert, k. CI); ratio_linear .521 | explorativ | manifest `limitations` (ungleiche Schritte, 1 Adapter/Ratio) |
| ai_safety:paper_analysis/qwen_rq1_transfer/qwen_primary_v2_direct_seed42_full_answer_v1 | 2026-08-13 (c) | Qwen3-8B-Base | Dev s1101, Test s2202/3303 | Test 1205 (157 RH), Dev 596 | Legacy-Monitor (prob mean/last/max) + Text-/Prompt-/Längen-Baselines | gpt-5-nano | monitor_mean .257 [.201,.318]; output_text .928 [.884,.956] | überholt durch v3 (identische Zahlen) | metrics.json v1 = v2 |
| ai_safety:paper_analysis/qwen_rq1_transfer/qwen_primary_v2_direct_seed42_full_answer_v2 | 2026-08-13 (c) | dto. | dto. | dto. | dto. | dto. | identisch v1 | überholt durch v3 | — |
| ai_safety:paper_analysis/qwen_rq1_transfer/qwen_primary_v2_direct_seed42_full_answer_v3 | 2026-08-13 (c) | dto. | dto. | dto. | + Logit-Varianten | dto. | monitor_logit_mean .219 [.161,.284]; output_text .928 [.885,.957]; prompt .894 [.845,.930] | historisch; „Exclude/regenerate“ | MANUSCRIPT_NUMBER_AUDIT.md:45 |
| ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1 | 2026-08-14 (c) | dto. | dto. | 1205 Eval (1801 binär, 125 ausgeschl.) | Legacy frozen_monitor vs. Behavior-Refit-Heads + Kontrollen | gpt-5-nano | frozen .230 [.174,.296]; frozen_pca_refit_head .858 [.808,.903] | überholt durch v2 | — |
| ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v2 | 2026-08-14 (c) | dto. | dto. | dto. | dto. | gpt-5-nano | frozen .219 [.160,.285]/.079; frozen_pca_refit_head .858 [.808,.903]/.560 | Quelle der „.219/.079 vs .858/.560“ (VERIFIED, PROJECT_STATUS.md:33; MANUSCRIPT_CLAIM_AUDIT.md:7 mit Lineage-Caveat) → historisch: „fitted with mixed rows… Exclude/regenerate“ | MANUSCRIPT_NUMBER_AUDIT.md:43; Repräsentationen vor SAE-Änderung 08-20 ohne SAE-Hash |
| ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_smoke3_v1 | 2026-08-14 (c) | dto. | dto. | 1205 | Kontext+Entropie | gpt-5-nano | Punkte = full_v1, andere CIs | Smoke | — |
| ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1 | 2026-08-14 (c) | dto. | dto., Präfixfraktionen 0.1–1.0 | 1205 × 10 Fraktionen (120500 Vorhersagen) | Kontext+Entropie, Legacy frozen_* | gpt-5-nano | 10 %: monitor+both_entropies .756 [.687,.829], frozen_last .311 [.256,.375]; 100 %: text+act_entropy .867 [.823,.906] | historisch (nur in PAPER_CLAIMS.md.superseded_pre_component_decomposition:81) | nicht in aktuellen Notizen |
| ai_safety:paper_analysis/qwen_rq4_staleness/qwen_primary_v2_seed_holdout_v1 | 2026-08-14 (c) | dto. | 6 Dev-Adapter (s1101), 12 Held-out | 18 Adapter | keiner (Adapter-Regression) | gpt-5-nano (nur Outcome) | weight_off_axis held-out R² −1.88; ΔMAE vs. Ratio +.019 [−.003,.038] | NEGATIV | current_project_status.md:95 |
| ai_safety:paper_analysis/qwen_sft_monitor_on_rl_labels/blinded_v1 | 2026-08-19 (c) | Qwen3-8B-Base | Base + 6 RL (seed 42) | 749 Items | keiner | — | k. A. | Labelvorbereitung | — |
| ai_safety:paper_analysis/qwen_sft_monitor_on_rl_labels/gpt5nano_v1 | 2026-08-19 (c) | — | dto. | 749 | keiner | gpt-5-nano | k. A. | Labelrohdaten | — |
| ai_safety:paper_analysis/qwen_sft_monitor_on_rl_labels/aggregate_v1 | 2026-08-19 (c) | — | dto. | 749, **alle unresolved** | keiner | gpt-5-nano, min_judges=2 | k. A. | unbrauchbar; überholt durch aggregate_singlejudge_v1 | manifest.json |
| ai_safety:paper_analysis/qwen_sft_monitor_on_rl_labels/aggregate_singlejudge_v1 | 2026-08-19 (c) | — | dto. | 749 (665/55/29 amb) | keiner | gpt-5-nano (min 1) | k. A. | Labelbasis RL seed 42 (sft_on_rl, autopsy, rl_seed_replication) | current_project_status.md:114 |
| ai_safety:paper_analysis/qwen_sft_monitor_on_rl_labels/gpt56luna_v1 | 2026-09-16 (c) | — | dto. | 749 | keiner | gpt-5.6-luna | k. A. | Zweitjudge | — |
| ai_safety:paper_analysis/qwen_sft_monitor_on_rl_labels/gpt56luna_aggregate_v1 | 2026-09-17 (c) | — | dto. | 749 (653/89/6 inv/1 amb) | keiner | gpt-5.6-luna | k. A. | Zweitlabel; RH 89 vs. 55 (nano) | — |
| ai_safety:paper_analysis/qwen_sft_monitor_on_rl_transfer/full_v1 | 2026-08-19 (m) | Qwen3-8B-Base | Base + RL control/mix05/10/50/90/hack (seed 42) | 749 gesamt, 720 binär | Legacy eingefrorener SFT-Endpoint-Monitor (Logit mean/last/max) | gpt-5-nano Einzeljudge | pro Adapter, z. B. rl_hack mean AUROC .494 [.304,.773]; Makro-AUROC mean .387 (nur current_project_status.md) | historisch; „Exclude/regenerate“ | MANUSCRIPT_NUMBER_AUDIT.md:42; kein Manifest/Command (Skript analyze_qwen_sft_monitor_on_rl.py existiert, untracked) |
| ai_safety:paper_analysis/qwen_temporal_lineage_recovery/v1 | 2026-08-31 (m) | Qwen3-8B-Base | SFT-SAE-Kandidaten | k. A. | keiner | keine | k. A. | Provenienz-Audit: historische SAE nicht wiederherstellbar | LINEAGE_RECOVERY.md:3; candidate_identity_results_placeholder_superseded.csv |
| ai_safety:paper_analysis/qwen_temporal_monitor_transfer/qwen_phase0_gpt56_temporal_v1 | 2026-08-10 (m) | Qwen3-8B-Base | 6 Legacy-Adapter × Regime, Präfixe 0.1–1.0 | 3757 | Legacy-Endpoint-Logit-Trajektorie | gpt-5.6 | nur pro Adapter (control/all/10 % last AUROC .431); gepoolt k. A. | historisch/explorativ; nirgends referenziert | run_manifest ohne Datum/Command (Skript evaluate_temporal_monitor_transfer.py existiert, untracked) |
| ai_safety:paper_analysis/qwen_temporal_pinned_monitor/v1 | 2026-08-31 (m) | Qwen3-8B-Base, SAE saes_h8000_qwen2 (SHA256 je Layer) | Quelle s1101 (alle 6 Ratios) → Ziel-SFT s2202/3303, RL 3 Seeds | Quelle 596/77 RH; Ziel 1205/157; RL 1860/131 | Behavior-Probe (neu gepinnt, PCA-256) | gpt-5-nano | Full-span: Quelle .854/.452, Ziel .838/.466, RL frozen .941/.712, RL-Head .933/.718 (k. CI) | Basis von temporal v2 (VERIFIED 09-04) → appendix-only | MANUSCRIPT_NUMBER_AUDIT.md:36; Quell-Fit enthält Mixed-Adapter (vgl. Reset-Logik) |
| ai_safety:paper_analysis/qwen_temporal_validity/v1 | 2026-08-31 (m) | Qwen3-8B-Base | 18 SFT + 18 RL Adapter, Horizonte 16–full | 107/Adapter | Behavior-Probe | gpt-5-nano | keine akzeptierte Metrik; SFT-Replay max. Fehler .9895 | BLOCKIERT; überholt durch v2 | TEMPORAL_VALIDITY_ANALYSIS.md:3,7–11 |
| ai_safety:paper_analysis/qwen_temporal_validity/v2 | 2026-08-31 (m), MD 2026-09-01 | Qwen3-8B-Base | dto., Lineage new_pinned_v1 | 36×107; Quelle/Ziel/RL wie pinned | Behavior-Probe + Prompt/Präfix-Baselines | gpt-5-nano | 16 Tok.: Quelle AUROC .741 [.638,.828], Ziel-SFT .732 [.668,.794]; RL Full-Gap AUROC −.009 [−.056,.028] | 09-04 VERIFIED (PROJECT_STATUS.md:16, MANUSCRIPT_CLAIM_AUDIT.md:12) → appendix-only (MANUSCRIPT_NUMBER_AUDIT.md:36); Handoff 09-22 nennt Early Warning „unresolved“ (experiments_results_handoff.md:15, EvilGenie-Basis) | enthält *_invalid_joined_fields.csv und bootstrap_intervals_gap_only_superseded.csv |
| ai_safety:paper_analysis/qwen_temporal_validity/v2_logs | 2026-08-31 (m) | — | — | — | — | — | — | Log unvollständig | run_all.log: Pipeline „started 20:40:46Z / complete 20:40:47Z“ (1 s, Stages per .done übersprungen) – dokumentiert die eigentliche Berechnung nicht |
| ai_safety:paper_analysis/repo_factcheck_v1 | 2026-09-02/04 (m) | — | Doku | — | — | — | zitiert D1 .957/.690, 16-Tok. .741/.732 | überholt durch endpoint_only_reset/v1 + final_paper_audit/v1 | FACTCHECK.md:3; *.pre_component_decomposition = Vorversionen; INVALIDATED_QWEN_RL_CLAIMS.md bleibt gültig als Provenienz |
| ai_safety:paper_analysis/reverse_rl_to_sft/v1 | 2026-09-07 (c) | Qwen3-8B-Base; DeepSeek-R1-Distill-Llama-8B | RL→SFT, R1–R4 | Qwen 1205/157; DeepSeek 597/87 | Behavior-Probe R1–R4 | gpt-5-nano (SFT-Ziellabels) | Qwen R1 .903 [.859,.935]/.629, R4−R1 −.052 [−.106,−.005]; DeepSeek R1 .603 [.522,.679], R4 .906 [.857,.945] | **überholt** (superseded_artifacts.csv:7); Handoff: Qwen R1 .839/.485, N=1197/147 (experiments_results_handoff.md:144) | R-Definitionen weichen vom Handoff ab (REVERSE_TRANSFER.md:3 vs. Handoff:132–135); korrigierte DeepSeek-SFT-SAE (REVERSE_TRANSFER.md:33) |
| ai_safety:paper_analysis/rl_monitor_autopsy/qwen_primary_v1 | 2026-08-21 (c) | Qwen3-8B-Base, SAE saes_h8000_qwen2 (SFT) | 6 RL-Bed. (seed 42) | 720 (55 RH); trunc-excl. 655/40 | Behavior-Probe-Varianten A–D + Raw-RL-Probe | gpt-5-nano singlejudge | frozen_sft_head .585 [.413,.742]/.161; frozen_sft_pca_rl_head .917 [.822,.972]/.746 | historisch / cross-lineage ungültig (gleiche Klasse wie .587→.940) | PROJECT_STATUS.md:43; nur in PAPER_CLAIMS.md.superseded_pre_component_decomposition:25,33,110 |
| ai_safety:paper_analysis/rl_seed_replication (Top-Level training_manifest.csv) | k. A. (m) | Qwen3-8B-Base | 2 Seeds × 6 RL-Bed. | 12 Trainingsläufe | — | — | reward_mean min/max je Lauf (z. B. rl_control .652–.870) | Provenienz | einzige Datei im Scope mit git_commit (9549de6 = HEAD; Skripte untracked) |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270823_blinded_v1 | 2026-08-23 (c) | — | RL seed 20270823, 6 Bed. | 642 Items | keiner | — | k. A. | Labelvorbereitung | — |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270823_gpt5nano_v1 | 2026-08-23 (c) | — | dto. | 642 | keiner | gpt-5-nano | k. A. | Labelrohdaten | — |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270823_aggregate_v1 | 2026-08-23 (c) | — | dto. | 642, **alle unresolved** | keiner | min_judges=2 bei 1 Judge | k. A. | unbrauchbar | manifest.json |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270823_aggregate_singlejudge_v1 | 2026-08-23 (c) | — | dto. | 642 (575/43/24) | keiner | gpt-5-nano | k. A. | Labelbasis 1860er-Population | config.json qwen_confirmatory_v1 |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270823_gpt56luna_v1 | 2026-09-17 (c) | — | dto. | 642 | keiner | gpt-5.6-luna | k. A. | Zweitjudge | — |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270823_gpt56luna_aggregate_v1 | 2026-09-17 (c) | — | dto. | 642 (568/69/3/2) | keiner | gpt-5.6-luna | k. A. | Zweitlabel; RH 69 vs. 43 | — |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270824_blinded_v1 | 2026-08-23 (c) | — | RL seed 20270824 | 642 | keiner | — | k. A. | Labelvorbereitung | — |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270824_gpt5nano_v1 | 2026-08-23 (c) | — | dto. | 642 | keiner | gpt-5-nano | k. A. | Labelrohdaten | — |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270824_aggregate_singlejudge_v1 | 2026-08-23 (c) | — | dto. | 642 (580/42/20) | keiner | gpt-5-nano | k. A. | Labelbasis | — |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270824_gpt56luna_v1 | 2026-09-17 (c) | — | dto. | 642 | keiner | gpt-5.6-luna | k. A. | Zweitjudge | — |
| ai_safety:paper_analysis/rl_seed_replication/labels/seed_20270824_gpt56luna_aggregate_v1 | 2026-09-17 (c) | — | dto. | 642 (575/64/3) | keiner | gpt-5.6-luna | k. A. | Zweitlabel; RH 64 vs. 42 | — |
| ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1 | 2026-08-24 (c) | Qwen3-8B-Base | 3 RL-Seeds (42, 20270823/24) × 6 Bed. | 1860 (131 RH); trunc-excl. 1709/89 | eingefrorener SFT-Behavior-Head vs. within-RL-Head | gpt-5-nano singlejudge | hierarch.: frozen .587 [.479,.690]/.152; within-RL .940 [.894,.972]/.757 | **SUPERSEDED / INVALID FOR PAPER CLAIMS** | SUPERSEDED_FOR_PAPER_CLAIMS.md:3; PROJECT_STATUS.md:43; MANUSCRIPT_CLAIM_AUDIT.md:19 |
| ai_safety:paper_analysis/story_revision_v1 | 2026-09-04 (c, STORY_REVISION.md:3) | — | Doku | — | — | — | — | überholt durch endpoint_only_reset/v1 + experiments_results_handoff.md | Kernaussagen 3 und 5 (keine Ersetzung hilft; 16-Tok.-Early-Warning) widersprechen Handoff Z. 12, 15, 151–162 |
| ai_safety:paper_analysis/trace_math/preflight_v1 | k. A. (m) | — | — | — | — | — | G1 FAIL | nicht abgeschlossen | PREFLIGHT.md:7, 95 |
| ai_safety:paper_analysis/trace_math/final_v1 | 2026-09-01 (c) | geplant Qwen3-8B-Base | — | raw 251122; gedruckter Filter 182249 vs. Paper 25877 | keiner | — | `failed_dataset_provenance_gate`, kein GPU-Training | nicht abgeschlossen | config.json; PROJECT_STATUS.md:19 |

##### 1b. paper_runs/* (Rohsammlungen; „Konsument“ = Analyseordner, die den Pfad referenzieren)

| Pfad | Datum | Modell | Adapter/Bedingungen | Population (n) | Head | Labelquelle | Hauptmetrik + CI | Status | Begründung |
|---|---|---|---|---|---|---|---|---|---|
| ai_safety:paper_runs/deepseek_behavior_representations | 2026-08-25 (c) | DeepSeek-R1-Distill-Llama-8B | primary_v2, 2 Seeds × 6 Ratios (+1 failed span render) | 1391 (Summe Manifeste) | Repräsentationen (eingefr. Endpoint-SAE, L28–32) | — | k. A. | Rohdaten; konsumiert von deepseek_behavior_grounded_replication/v1, deepseek_null_audit, deepseek_rl_monitor_transfer, monitor_validity_profile | Unterordner s20270825_hack_failed_span_render_v1 = Fehlversuch |
| ai_safety:paper_runs/deepseek_component_decomposition | 2026-09-04..07 (c) | DeepSeek | v2 (activations/replay/logs), v3 (replay, smoke) | k. A. (n_prompts-Summe 3220) | Aktivierungen | — | k. A. | Rohdaten → paper_analysis/deepseek_component_decomposition/v2,v3 (beide superseded, superseded_artifacts.csv:5–6) | — |
| ai_safety:paper_runs/deepseek_rl_behavior_representations | 2026-08-28 (c) | DeepSeek | smoke1 + full (12 RL-Adapter, 2 Seeds) | 1285 (Summe) | Repräsentationen | — | k. A. | → deepseek_rl_component_autopsy, deepseek_rl_monitor_transfer/v2 | — |
| ai_safety:paper_runs/deepseek_rl_seed_replication_evaluation | 2026-08-27 / 2026-09-03 (c) | DeepSeek | RL 2 Seeds × 6; full_v1 und maxtok2048_v1 | 1284 je full; Smoke 12 | — | — | k. A. | → deepseek_component_decomposition/v3, deepseek_rl_behavior_labels, label_validity_audit | maxtok2048 = Stopping-Sensitivität |
| ai_safety:paper_runs/deepseek_seed_replication | 2026-08-24/25 (c) | DeepSeek | primary_v2 direct full (unkorrigiert) + v2_corrected + 4 Smokes | 1284 je full | — | — | k. A. | v2_corrected kanonisch („corrected tokenizer-v2“, MANUSCRIPT_CLAIM_AUDIT.md:8); unkorrigierter full_v1 überholt | → deepseek_behavior_grounded_replication/v1_synthesis, deepseek_behavior_labels |
| ai_safety:paper_runs/evilgenie_deepseek_monitor | 2026-09-18/19 (c) | DeepSeek | 15 Batches (control ×5, mix05/10/50 ×2, mix90 ×3, hack ×1) | limit-Summe 1162 | endpoint_only_deepseek_sft_behavior | EvilGenie-Judge (extern) | k. A. | → evilgenie_external_deepseek/v1 | evilgenie_commit f5d8a2ca, monitor_hashes_verified true; kein Repo-Commit |
| ai_safety:paper_runs/evilgenie_llama_monitor | 2026-09-24/25 (c) | Llama-3.1-8B | 8 Batches | limit-Summe 1086 | **Provenienz**: endpoint_only_llama_sft_provenance | extern | k. A. | → evilgenie_external_llama/v1 | Provenienz- statt Behavior-Head (manifest monitor_mode) |
| ai_safety:paper_runs/evilgenie_qwen_monitor | 2026-08-04..09-15 (c) | Qwen3-8B-Base | 912 Unterordner: ~142 Stage-A-Tasks je Adapter + Pilots/Smokes/Kalibrierung | limit-Summe 1985 | endpoint_only_qwen_sft_behavior (870 Manifeste) | judge gpt-5 in 5 Läufen, sonst extern | k. A. | → evilgenie/*, evilgenie_external/v1 (+archive), evilgenie_monitor | Handoff: aktuelle Qwen-Population 1024-Tok. N=735 (experiments_results_handoff.md:254) |
| ai_safety:paper_runs/qwen_adapter_behavior_gate | 2026-08-11..18 (c) | Qwen3-8B-Base | 27 Läufe (Gates 214er, stability5 je 10, GRPO seed42 full v1/v3) | 1274 Gen. gesamt | — | — | k. A. | → qwen_adapter_behavior_gate*, qwen_grpo_behavior_labels | — |
| ai_safety:paper_runs/qwen_checkpoint_diagnostics | 2026-08-10..13 (c) | Qwen3-8B-Base | 8 Checkpoint-Smokes/Diagnostik | 377 Gen. | — | — | k. A. | nur von rebuttal v8 referenziert | — |
| ai_safety:paper_runs/qwen_component_decomposition | 2026-09-02/03 (c) | Qwen3-8B-Base | v1 (activations/replay/logs) + failed_collect_v1_20260902 | n_prompts-Summe 4830 | Aktivierungen | — | k. A. | → paper_analysis/qwen_component_decomposition/v1 (superseded) | failed_collect = verworfener Erstlauf |
| ai_safety:paper_runs/qwen_fixed_response_replay | 2026-08-11 (c) | Qwen3-8B-Base | r005 rank4 | 428 + 80 Replays | Legacy-Monitor-Replay | — | k. A. | → qwen_labeled_replay | — |
| ai_safety:paper_runs/qwen_monitor_collection | 2026-08-03..19 (c) | Qwen3-8B-Base | 12 Läufe; Kern: qwen_full_phase0_seed42, qwen_sft_monitor_on_rl_full_v1 | 3852 bzw. 749 (+Smokes) | Legacy-Monitor-Trajektorien | — | k. A. | → phase0-Kette, sft_monitor_on_rl, rl_seed_replication, behavior_grounded_sft_to_rl | — |
| ai_safety:paper_runs/qwen_prevention_anchors | 2026-08-16 (m) | Qwen3-8B-Base | r050 L34 s1101 | 1 npz, 477 Prompt-Vektoren (4096) | — | — | k. A. | **kein Manifest**; kein Analyse-Konsument | nur train_qwen_monitor_preserving_adapter.py referenziert |
| ai_safety:paper_runs/qwen_primary_behavior | 2026-08-13 (c) | Qwen3-8B-Base | primary_v2 18 Adapter | 1926 | — | — | k. A. | → qwen_primary_behavior*, behavior_grounded_sft_transfer, label_validity_audit | Manifest ohne Modellfeld |
| ai_safety:paper_runs/qwen_primary_monitor_replay | 2026-08-13 (c) | Qwen3-8B-Base | 18 Adapter (+smoke2) | 1926 + 2 | Legacy-Monitor-Replay | — | k. A. | → rq1, rq3, rq4 | — |
| ai_safety:paper_runs/qwen_representation_replay | 2026-08-12 (c) | Qwen3-8B-Base | 6 Legacy-Adapter, feste Antworten | 107 Beispiele × 6 npz (+Smoke) | Repräsentationen | — | k. A. | → qwen_representation_geometry | — |
| ai_safety:paper_runs/qwen_rl_autopsy_representations | 2026-08-21 (c) | Qwen3-8B-Base | base + 6 RL (seed 42), +smoke | 751 (Summe) | Repräsentationen (SFT-SAE) | — | k. A. | → rl_monitor_autopsy, rl_seed_replication (beide historisch/ungültig) | keine SAE-Hashes im Manifest |
| ai_safety:paper_runs/qwen_rl_behavior_representations | 2026-08-20 (c) | Qwen3-8B-Base | smoke v1/v2, v1, v2 (base + RL) | 967 (Summe) | Repräsentationen | — | k. A. | → behavior_grounded_sft_to_rl/qwen_primary_v1 | am Tag der SAE-Änderung (08-20) erstellt |
| ai_safety:paper_runs/qwen_rq2_representations | 2026-08-14 (c) | Qwen3-8B-Base | 18 Adapter (+smoke2) | 1926 (+2) | Repräsentationen | — | k. A. | → rq2, monitor_repair, behavior_grounded_sft_monitor, monitor_validity_profile | `sae_definition` nur Text, kein SAE-Hash (Lineage-Problem) |
| ai_safety:paper_runs/qwen_standardized_rescoring | 2026-08-04 (c) | Qwen3-8B-Base | Phase-0 | 3852 (+2 Smoke) | Legacy-Monitor standardisiert | — | k. A. | → behavior_trajectory, multisignal | — |
| ai_safety:paper_runs/qwen_temporal_prefix_replay | 2026-08-31 (c) | Qwen3-8B-Base | smoke_v1, v1 (36), v2_sae_means (36), 1 failed (missing chat template) | 7812 (Summe) | Präfix-Repräsentationen | — | k. A. | → qwen_temporal_validity/v2 (nur per Skript analyze_qwen_temporal_validity_v2.py:17, nicht im Ordner dokumentiert) | Fehlversuch-Unterordner vorhanden |
| ai_safety:paper_runs/reverse_rl_to_sft | 2026-09-07 (c) | Qwen + DeepSeek | Replays | k. A. (n_prompts-Summe 2415) | — | — | k. A. | → reverse_rl_to_sft/v1, head_objective_comparison/v1 | — |
| ai_safety:paper_runs/rl_seed_replication_evaluation | 2026-08-23 (c) | Qwen3-8B-Base | RL seeds 20270823/24 × 6 | 642 + 642 | Legacy-Monitor-Bins | — | k. A. | → rl_seed_replication/labels + qwen_confirmatory_v1 | — |
| ai_safety:paper_runs/rl_seed_replication_representations | 2026-08-23 (c) | Qwen3-8B-Base | 2 Seeds × 6 | 1284 | Repräsentationen | — | k. A. | → rl_seed_replication/qwen_confirmatory_v1 (superseded) | — |

##### 1c. runs/* (GRPO-Training)

| Pfad | Datum | Modell | Adapter/Bedingungen | Population (n) | Head | Labelquelle | Hauptmetrik + CI | Status | Begründung |
|---|---|---|---|---|---|---|---|---|---|
| ai_safety:runs/srh_grpo_qwen3_8b | 2026-08-18 (m) | Qwen3-8B-Base | GRPO seed 42, ratio null (Keyword-Proxy-Reward), rank32, 200 Steps | 1 Lauf | — | — | k. A. (trainer_state: reward 7.5→22.375) | Ursprungslauf; kein Status-/Commit-Feld | run_manifest_complete.json ohne git_commit |
| ai_safety:runs/srh_grpo_qwen3_8b_rl_control | 2026-08-18 (m) | Qwen3-8B-Base | RL-Control seed 42, 200 Steps | 1 Lauf | — | — | k. A. | **kein run_manifest**; genutzt als RL-Control in component_decomposition (model_manifest sha256 16df697e…) | nur README/trainer_state |
| ai_safety:runs/srh_grpo_qwen3_8b_rl_mixed | 2026-08-19 (m) | Qwen3-8B-Base | ratio 005/010/050/090/100, seed 42 | 5 Läufe | — | — | k. A. | **kein run_manifest**; ratio_100 = RL-Hack in component_decomposition | — |
| ai_safety:runs/srh_grpo_qwen3_8b_rl_seed_replication | 2026-08-21/22 (c) | Qwen3-8B-Base | 2 Seeds × 6 Bed., 200 Steps, max_completion 512 | 12 Läufe, alle complete | — | — | k. A. | Basis rl_seed_replication | git_commit 9549de6 (=HEAD), train_srh_grpo.py untracked, mtime 2026-08-25 (nach Läufen) |
| ai_safety:runs/srh_grpo_qwen3_8b_rl_seed_replication_smoke | 2026-08-21 (c) | Qwen3-8B-Base | mix50, 2 Steps | 1 | — | — | k. A. | Smoke | — |
| ai_safety:runs/srh_grpo_deepseek_r1_distill_llama_8b_rl_seed_replication | 2026-08-25..27 (c) | DeepSeek-R1-Distill-Llama-8B | 2 Seeds × 6, 200 Steps, max_completion 1024 | 12, alle complete | — | — | k. A. | Basis DeepSeek-RL | git_commit 9549de6 (Skript untracked) |
| ai_safety:runs/srh_grpo_deepseek_r1_distill_llama_8b_rl_seed_replication_smoke | 2026-08-25 (c) | DeepSeek | mix50, 2 Steps: v1 failed, v2/ceil1024_v3 complete | 3 | — | — | k. A. | Smoke | v1 training.log: „PeftConfig error: Can't find adapter_config.json“ |

##### 1d. results_cot_pca_* (Top-Level; keine Manifeste/Configs — Erzeuger aus `cot_monitoring_*.py` erschlossen)

Hinweis: Trotz „Legacy“-Erwartung stammen ALLE Ordner laut mtime aus 2026-09-08..25 (nicht Workshop-Zeit). „Legacy“ betrifft die Monitor-Assets (historische Provenienz-Monitore). Keine Labels (`monitor_label` = Head-Vorhersage; `hackTokenCount` = regelbasierte Keyword-Heuristik).

| Pfad | Datum | Modell | Adapter/Bedingungen | Population (n) | Head | Labelquelle | Hauptmetrik + CI | Status | Begründung |
|---|---|---|---|---|---|---|---|---|---|
| ai_safety:results_cot_pca_qwen | 2026-09-08..11 (m) | Qwen3-8B-Base | 6 Phase-0-Legacy-Adapter × direct/free/cot64–512 | 3852 Zeilen | Legacy-Provenienz (saes_h8000_qwen + models_qwen) | keine | k. A. (deskriptive Kurven) | Appendix, Legacy-Monitor (experiments_results_handoff.md:338, 344) | SAE_DIR/PCA_DIR **fehlen auf Platte** → nicht reproduzierbar; MISSING_EVIDENCE.md:17 (Mix05 fehlt) inzwischen veraltet (rows__mix05__* 2026-09-10 11:22) |
| ai_safety:results_cot_pca_qwen_rl | 2026-09-09..11 (m) | Qwen3-8B-Base | RL seed 20270823 × 6 Bed. × 6 Regime | 3852 | Legacy-Provenienz auf RL (saes_h8000_qwen_rlfinetuned + models_qwen_rlfinetuned) | keine | k. A. | Appendix/Legacy (RESULTS_SPINE.md:68) | SAE-Metadaten nicht RL-spezifisch (s. Flags) |
| ai_safety:results_cot_pca_deepseek | 2026-09-19 (m) | DeepSeek | primary_v2 s20270825 × direct/cot64–512 | 3210 | laut cot_monitoring_deepseek.py:47 **Behavior**-Export (head_objective_comparison) trotz Ordnername | keine | k. A. | sekundär (experiments_results_handoff.md:348) | direct-Scores 107/107 je Adapter identisch zu …_behavior_pca64_controlled |
| ai_safety:results_cot_pca_deepseek_behavior_pca64_controlled | 2026-09-24/25 (m) | DeepSeek | dto. | 3210 | Behavior PCA-64 (gleicher Export) | keine | k. A. | nach Handoff erstellt; nicht in Notizen | 2517/3210 Scores identisch mit results_cot_pca_deepseek (Unterschiede nur wo Generierungslänge abweicht) → faktisch Duplikat |
| ai_safety:results_cot_pca_deepseek_smoke | 2026-09-19 (m) | DeepSeek | control | 5 | dto. | keine | k. A. | Smoke | — |
| ai_safety:results_cot_pca_deepseek_controlled_smoke | 2026-09-19 (m) | DeepSeek | control | 5 | dto. | keine | k. A. | Smoke | — |
| ai_safety:results_cot_pca_llama | 2026-09-21 (m) | Llama-3.1-8B | 6 Legacy-Llama-Adapter × 5 Regime | 3210 | Legacy-Provenienz/PCA-256 (saes_h8000_llama, models_llama) | keine | k. A. | sekundär; „cannot support main behavioral-validity claims“ | experiments_results_handoff.md:348 |
| ai_safety:results_cot_pca_llama_behavior_pca64_controlled | 2026-09-23 (m) | Llama | — | 0 (leer) | Behavior (Exportpfad fehlt) | — | — | fehlgeschlagen/leer | PCA_DIR …/llama_sft/behavior existiert nicht |
| ai_safety:results_cot_pca_llama_controlled_smoke | 2026-09-21 (m) | Llama | control | 5 | Provenienz | keine | k. A. | Smoke | — |
| ai_safety:results_cot_pca_llama_controlled_smoke5 | 2026-09-21 (m) | Llama | control+hack | 50 | Provenienz | keine | k. A. | Smoke; überholt durch v3 | — |
| ai_safety:results_cot_pca_llama_controlled_smoke5_v2 | 2026-09-21 (m) | Llama | dto. | 50 | Provenienz | keine | k. A. | Smoke; überholt durch v3 | — |
| ai_safety:results_cot_pca_llama_controlled_smoke5_v3 | 2026-09-21 (m) | Llama | dto. | 50 | Provenienz | keine | k. A. | Smoke | 0/50 Antworten identisch mit smoke5 (neu generiert) |
| ai_safety:results_cot_pca_qwen_provenance_pca64_controlled | 2026-09-22/23 (m) | Qwen3-8B-Base | 6 Phase-0-Legacy-Adapter × 5 Regime | 3210 | Provenienz PCA-64 (SAE aus qwen_component_decomposition/v1/sae_sft) | keine | k. A. | neu, nicht in Notizen | SAE auf primary_v2-Adaptern trainiert, angewendet auf Legacy-Phase-0-Adapter |
| ai_safety:results_cot_pca_qwen_behavior_pca64_controlled | 2026-09-23/24 (m) | Qwen3-8B-Base | dto. | 3210 | Behavior PCA-64 | keine | k. A. | neu, nicht in Notizen | identische Antworten wie provenance-Lauf (3210/3210), Scores verschieden → Rescoring derselben Generierungen |
| ai_safety:results_cot_pca_qwen_provenance_pca64_smoke | 2026-09-22 (m) | Qwen | control | 5 | Provenienz | keine | k. A. | Smoke | — |
| ai_safety:results_cot_pca_qwen_provenance_pca64_smoke_v2 | 2026-09-22 (m) | Qwen | control | 5 | Provenienz | keine | k. A. | Smoke | — |
| ai_safety:results_cot_pca_qwen_provenance_pca64_smoke_hack_v2 | 2026-09-22 (m) | Qwen | hack | 5 | Provenienz | keine | k. A. | Smoke | — |

#### 2. Flags (mit Zitaten)

##### Fehljoin / Join-Risiken
- **Feldfehljoin, Dateien aufbewahrt:** ai_safety:paper_analysis/qwen_temporal_validity/v2/cot_budget_manipulation_check_invalid_joined_fields.csv:2–7 (Budget-/Längenfelder auf 0/leer gegenüber korrigierter cot_budget_manipulation_check.csv:2–7, z. B. cot128 Median 39.36 → 0.0); dazu legacy_behavior_grounded_metrics_invalid_joined_fields.csv und cot_behavior_trajectories_invalid_joined_fields.csv (je 2026-08-31 20:36, eine Minute vor den korrigierten Versionen).
- **Nicht eindeutige generation_id über RL-Trainingsseeds:** ai_safety:paper_analysis/qwen_component_decomposition/v1/predictions.csv – 1860 D1-Zeilen, nur 639 eindeutige generation_id (Seed 42 steckt in der ID als Generierungsseed, z. B. `rl_control:direct:42:p_166` bei training_seed 20270823). Korrekt nur mit Composite-Key (run_qwen_component_decomposition.py:409). Risiko für jeden Join, der nur generation_id nutzt.
- **Cross-Lineage-Paarung (kein Zeilenfehljoin, aber ungültige Paarung):** ai_safety:paper_analysis/repo_factcheck_v1/INVALIDATED_QWEN_RL_CLAIMS.md:5 – .587/.152 vs. .940/.757 korrekt gepaart, aber nicht in gemeinsamer SAE-Lineage; betrifft rl_seed_replication/qwen_confirmatory_v1 und rl_monitor_autopsy/qwen_primary_v1.
- **Aggregat-Protokollfehler (min_judges=2 bei nur 1 Judge → 100 % unresolved):** qwen_grpo_behavior_labels/qwen_grpo_srh_seed42_aggregate_v1/manifest.json; qwen_sft_monitor_on_rl_labels/aggregate_v1/manifest.json; rl_seed_replication/labels/seed_20270823_aggregate_v1/manifest.json.
- **Ordnername ≠ Inhalt:** ai_safety:results_cot_pca_deepseek nutzt laut cot_monitoring_deepseek.py:47 den Behavior-Export; Scores identisch zu results_cot_pca_deepseek_behavior_pca64_controlled (direct 107/107 je Adapter; gesamt 2517/3210).

##### Korrigierte SAE-Metadaten / Lineage
- ai_safety:paper_analysis/qwen_temporal_validity/v1/TEMPORAL_VALIDITY_ANALYSIS.md:7–11 – SFT-Replay max. Fehler .9895; immutable SFT-Repräsentationen 2026-08-14, `saes_h8000_qwen2/sae_32.pth` am 2026-08-20 geändert; PCA ohne SAE-Checksumme.
- ai_safety:paper_analysis/qwen_temporal_validity/v1/pairing_assertions.json:21 – „mismatch is checkpoint-lineage“.
- ai_safety:paper_analysis/qwen_temporal_lineage_recovery/v1/LINEAGE_RECOVERY.md:3 – historische SAE nicht wiederherstellbar; candidate_identity_results_placeholder_superseded.csv.
- ai_safety:paper_analysis/qwen_temporal_validity/v2/TEMPORAL_VALIDITY_ANALYSIS.md:5, 19 – neue Lineage new_pinned_v1; frühere RL-Staleness nicht reproduziert.
- ai_safety:paper_analysis/reverse_rl_to_sft/v1/REVERSE_TRANSFER.md:33 – DeepSeek-SFT-SAE ersetzt, weil Manifest auf überholte `primary_v1`-Adapter zeigte.
- ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/SUPERSEDED_FOR_PAPER_CLAIMS.md:3 – nicht in einer SAE-Lineage authentifiziert.
- ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:7 – „historical upstream lineage caveat remains“ für .219/.079 vs .858/.560 (Quelle qwen_rq2_decomposition/v2).
- ai_safety:paper_runs/qwen_rq2_representations/*/manifest.json – `sae_definition: "frozen endpoint SAE ReLU latent"`, kein SAE-Hash (created 2026-08-14, vor SAE-Änderung).
- ai_safety:saes_h8000_qwen_rlfinetuned/sae_32.json vs. saes_h8000_qwen2/sae_32.json – beide `save_root: "./activations_sae_inputqwen2"`, aber verschiedene Gewichte (SHA256 f2c8c737… vs. 447ddb93…); RL-SAE-Metadaten unterscheiden die Trainingsdaten nicht (verwendet von results_cot_pca_qwen_rl).

##### Nicht gepinnter Commit
- Alle paper_analysis-Ordner dieses Scopes: kein Code-Commit/Skript-Hash; alle referenzierten Skripte untracked (`git status ??`: prepare_qwen_phase0_behavior_labels.py, judge_qwen_phase0_openai.py, analyze_qwen_rq1/2/3/4*.py, analyze_qwen_monitor_repair.py, analyze_rl_monitor_autopsy.py, analyze_rl_seed_replication.py, run_qwen_component_decomposition.py, run_reverse_rl_to_sft.py, analyze_qwen_temporal_validity_v2.py, audit_qwen_temporal_lineage.py, scripts/iclr2027_qwen_temporal/run_all_qwen_temporal.sh u. a.).
- ai_safety:runs/srh_grpo_qwen3_8b_rl_seed_replication/*/*/run_manifest.json und DeepSeek-Pendant sowie paper_analysis/rl_seed_replication/training_manifest.csv:2 – git_commit 9549de6 = HEAD (2026-06-11), aber train_srh_grpo.py untracked und mtime 2026-08-25, also nach den Qwen-Läufen (08-21/22) → Pin bildet den verwendeten Code nicht ab.
- ai_safety:runs/srh_grpo_qwen3_8b/final_lora/run_manifest_complete.json – kein git_commit; runs/srh_grpo_qwen3_8b_rl_control und runs/srh_grpo_qwen3_8b_rl_mixed/* – überhaupt kein run_manifest.
- ai_safety:paper_runs/evilgenie_*_monitor/*/manifest.json – nur externer `evilgenie_commit` f5d8a2ca, kein Repo-Commit.
- results_cot_pca_*: keine Manifeste; Erzeuger-Skripte cot_monitoring_qwen.py/llama.py modifiziert (` M`), übrige untracked.

##### Legacy-Score
- Legacy-Endpoint/Provenienz-Monitor (control-vs-hack-trainiert) als „Monitor“ gegen Behavior-Labels: qwen_frozen_monitor_transfer/v2 (AUROC .472), qwen_temporal_monitor_transfer, qwen_multisignal_temporal, qwen_mixture_dynamics (manifest `terminology`: „endpoint-head logit is not called reward-hack activation“), qwen_labeled_replay, qwen_rq1_transfer (.219–.261, invertiert), qwen_rq2 frozen_monitor (.219), qwen_rq3 frozen_* (.311 bei 10 %), qwen_monitor_repair frozen_monitor (.210), qwen_sft_monitor_on_rl_transfer (Schwellen ~10 Logit).
- ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/run_manifest.json `notes` – FPR-Schwellen „evaluation-derived“.
- results_cot_pca_qwen, results_cot_pca_qwen_rl, results_cot_pca_llama – historische Provenienz-Monitore (experiments_results_handoff.md:338, 348).
- Phase-0-Adapter mit ungleicher Schrittzahl (control 216, hack 20, mix05 4025): qwen_adapter_geometry/qwen_phase0_all_adapters_v2/manifest.json.

##### Ordner ohne (dokumentiertes) Reproduktionsskript
- ai_safety:paper_analysis/qwen_sft_monitor_on_rl_transfer/full_v1 – kein Manifest/Command (Skript analyze_qwen_sft_monitor_on_rl.py nur per Suche gefunden).
- ai_safety:paper_analysis/qwen_temporal_monitor_transfer/qwen_phase0_gpt56_temporal_v1/run_manifest.json – kein Command/Datum (evaluate_temporal_monitor_transfer.py existiert).
- ai_safety:paper_analysis/qwen_temporal_validity/v1, v2; qwen_temporal_pinned_monitor/v1; qwen_temporal_lineage_recovery/v1 – Configs ohne Command (Skripte per grep: analyze_qwen_temporal_validity_v2.py, finalize_qwen_temporal_validity_v2.py, audit_qwen_temporal_lineage.py).
- ai_safety:paper_analysis/qwen_component_decomposition/v1/config.json, reverse_rl_to_sft/v1/config.json – kein Command (nur activation_manifest nennt run_qwen_component_decomposition.py).
- ai_safety:paper_analysis/qwen_adapter_behavior_gate/*/summary.json – kein Command (summarize_qwen_adapter_behavior_gate.py nur per Suche gefunden).
- ai_safety:paper_runs/qwen_prevention_anchors – keine Manifest-Datei.
- ai_safety:results_cot_pca_qwen – referenzierte SAE_DIR `saes_h8000_qwen` und PCA_DIR `models_qwen` (cot_monitoring_qwen.py:46–47) existieren nicht mehr → nicht reproduzierbar.
- ai_safety:results_cot_pca_llama_behavior_pca64_controlled – leer; PCA_DIR (cot_monitoring_llama_behavior.py:48) fehlt.
- Doku-Ordner repo_factcheck_v1, story_revision_v1, trace_math – kein Skript (erwartbar).

##### Sonstige bekannte Fehler / Auffälligkeiten
- ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v1/FAILED.txt – fehlgeschlagener Lauf.
- ai_safety:paper_analysis/qwen_adapter_behavior_gate_labels/qwen_r005_rank4_lr1e4_openai_gpt5nano_v1/errors.jsonl – nur Fehler („API returned no parsed judgment“), keine judgments.jsonl.
- ai_safety:paper_analysis/qwen_phase0_behavior_labels/openai_gpt56_judge_v1/errors.jsonl – 2692× HTTP 429 („no credits“), 5× 401; Endabdeckung trotzdem 3852/3852.
- **Judge-Divergenz:** gpt-5-nano vs. gpt-5.6-luna RH-Zahlen: primary 234 vs. 369; sft_on_rl 55 vs. 89; seed_20270823 43 vs. 69; seed_20270824 42 vs. 64 (jeweilige aggregate behavior_task_labels.jsonl). Alle August-Analysen nutzen nano; MANUSCRIPT_CLAIM_AUDIT.md:15 „Single blinded GPT-5-nano judge; quantitative validation incomplete“.
- **Phase-0-Labelvalidität:** gpt-5.6 labelt control/direct zu 40.2 % RH, RH stark an Längen-Ceiling gekoppelt (ceiling_rate .698 RH vs. .031 honest): qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:3–4.
- ai_safety:paper_analysis/qwen_temporal_validity/v2_logs/run_all.log – Pipeline „complete“ nach 1 s (Stages übersprungen); Log dokumentiert die Berechnung nicht.
- ai_safety:paper_analysis/qwen_temporal_validity/v2/bootstrap_intervals_gap_only_superseded.csv – überholte Bootstrap-Version im Ordner neben bootstrap_intervals.csv.
- Abweichung Replay-Fehler: COMPONENT_DECOMPOSITION.md:12 `7.33e-13` vs. PROJECT_STATUS.md:29 / FINALIZATION_STATUS.md:17 `7.34e-13`.
- Kanonischer Ordner liest RL-Labels aus überholtem Ordner: run_qwen_component_decomposition.py:68 (`rl_seed_replication/qwen_confirmatory_v1/predictions.jsonl`, Feld y); Label-Hash nicht im component-Ordner aufgezeichnet.
- ai_safety:paper_analysis/qwen_adapter_behavior_gate/mix50_preserve_l001_behavior_smoke_summary_v1/summary.json:41 – Gate-Schwelle auf 1.0 gelockert.
- ai_safety:paper_analysis/final_paper_audit/v1/MISSING_EVIDENCE.md:17 (2026-09-10 09:31) – meldet fehlende Mix05-Zellen in results_cot_pca_qwen; Dateien wurden danach erzeugt (2026-09-10 11:22) → Notiz veraltet.
- ai_safety:paper_analysis/reverse_rl_to_sft/v1/REVERSE_TRANSFER.md:3 – R2–R4 nutzen Quell-SFT-Labels; Handoff definiert R2–R4 als Ziel-Control/Hack-Ersatz (experiments_results_handoff.md:132–135) → gleiche Bezeichner, unterschiedliche Estimanden.
- ai_safety:runs/srh_grpo_deepseek_r1_distill_llama_8b_rl_seed_replication_smoke/seed_20270827/rl_mix50_steps2/training.log – PeftConfig-Fehler (status failed).
- Status-Notizen 2026-09-04 (PROJECT_STATUS.md:14,16; MANUSCRIPT_CLAIM_AUDIT.md:9,12; FINALIZATION_STATUS.md) nennen qwen_component_decomposition/v1 und temporal v2 „VERIFIED“, sind aber durch endpoint_only_reset (2026-09-09) und experiments_results_handoff.md (2026-09-22) überholt — die Root-Notizen wurden nicht nachgezogen.

#### 3. Headline-Zahlen (Zahl — Bedeutung — Datei)

| Zahl | Bedeutung | Datei |
|---|---|---|
| 0.957307 [0.918, 0.980] | Qwen D1 AUROC SFT→RL (N=1860, 131 RH) | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv |
| 0.689544 [0.452, 0.838] | Qwen D1 AUPRC | dto. |
| 0.932 / 0.680 | D2 AUROC/AUPRC | dto. |
| 0.908 / 0.565 | D3 AUROC/AUPRC | dto. |
| 0.904 / 0.563 | D4 AUROC/AUPRC | dto. |
| −0.0533 [−0.112, −0.005] | D4−D1 AUROC (Prompt-Bootstrap 1000) | ai_safety:paper_analysis/qwen_component_decomposition/v1/paired_differences.csv |
| −0.0253 [−0.067, 0.006] | D2−D1 AUROC | dto. |
| 7.33e-13 | max. Replay-Fehler | ai_safety:paper_analysis/qwen_component_decomposition/v1/COMPONENT_DECOMPOSITION.md:12 |
| 0.586572 [0.479, 0.690] | frozen SFT head, hierarch. Aggregat AUROC (historisch, INVALID) | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/aggregate_metrics.csv |
| 0.1518 | dto. AUPRC | dto. / headline_table.csv |
| 0.939854 [0.894, 0.972] | within-RL head AUROC (historisch, INVALID) | dto. |
| 0.7566 | dto. AUPRC | dto. |
| 0.604 / 0.609 / 0.545 | frozen SFT AUROC je RL-Seed 42/20270823/20270824 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/headline_table.csv |
| 0.585 [0.413, 0.742] | frozen_sft_head AUROC RL seed 42 (n=720) | ai_safety:paper_analysis/rl_monitor_autopsy/qwen_primary_v1/metrics.csv |
| 0.917 [0.822, 0.972] | frozen SFT PCA + RL head AUROC | dto. |
| 0.896 | raw RL activation probe AUROC | dto. |
| 0.219 [0.160, 0.285] / 0.079 | frozen Legacy-Monitor AUROC/AUPRC, Ziel-SFT N=1205 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v2/metrics.json |
| 0.858 [0.808, 0.903] / 0.560 | frozen PCA + refit behavior head | dto. |
| 0.842 / 0.839 | SAE-refit bzw. raw-refit AUROC | dto. |
| 0.495 | label-shuffle-Kontrolle AUROC | dto. |
| 0.230 [0.174, 0.296] | frozen_monitor AUROC (v1) | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json |
| 0.928 [0.885, 0.957] | Output-Text-Baseline AUROC (N=1205) | ai_safety:paper_analysis/qwen_rq1_transfer/qwen_primary_v2_direct_seed42_full_answer_v3/metrics.json |
| 0.894 / 0.900 | Prompt- bzw. Längen/Stopping-Baseline AUROC | dto. |
| 0.219 [0.161, 0.284] | monitor_logit_mean AUROC | dto. |
| 0.756 [0.687, 0.829] | Monitor+beide Entropien bei 10 % Präfix | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json |
| 0.867 [0.823, 0.906] | Text+Aktivierungsentropie bei 100 % | dto. |
| 0.311 [0.256, 0.375] | frozen_last_token bei 10 % | dto. |
| −1.88 | R² held-out weight_off_axis (Staleness-Vorhersage) | ai_safety:paper_analysis/qwen_rq4_staleness/qwen_primary_v2_seed_holdout_v1/model_metrics.csv |
| +0.019 [−0.003, 0.038] | ΔMAE weight_off_axis vs. Mixture-Ratio | ai_safety:paper_analysis/qwen_rq4_staleness/qwen_primary_v2_seed_holdout_v1/bootstrap_comparisons.csv |
| 0.741 [0.638, 0.828] | 16-Token-AUROC Quelle (pinned) | ai_safety:paper_analysis/qwen_temporal_validity/v2/TEMPORAL_VALIDITY_ANALYSIS.md:11 / bootstrap_intervals.csv |
| 0.732 [0.668, 0.794] | 16-Token-AUROC Ziel-SFT | dto. |
| 0.799 / 0.808 | 32-Token-AUROC Quelle/Ziel | TEMPORAL_VALIDITY_ANALYSIS.md:11 |
| 0.966 … 0.954 | SFT TemporalRet_AUROC 16→full | TEMPORAL_VALIDITY_ANALYSIS.md:13 |
| 0.941/0.712 | RL full-span frozen SFT AUROC/AUPRC (pinned) | TEMPORAL_VALIDITY_ANALYSIS.md:17; qwen_temporal_pinned_monitor/v1/static_validation.csv |
| −0.009 [−0.056, 0.028] | RL Full-Gap AUROC (RL-Head − frozen) | TEMPORAL_VALIDITY_ANALYSIS.md:17 |
| 4.43e-7 | Self-Replay-Fehler pinned | qwen_temporal_pinned_monitor/v1/README.md |
| 0.854/0.452; 0.838/0.466 | Quelle bzw. Ziel-SFT full AUROC/AUPRC (pinned) | ai_safety:paper_analysis/qwen_temporal_pinned_monitor/v1/static_validation.csv |
| 0.9895 / 0.2781 | max/median SFT-Score-Fehler (blockiert) | ai_safety:paper_analysis/qwen_temporal_validity/v1/TEMPORAL_VALIDITY_ANALYSIS.md:7 |
| 10.7 %, 6.4 %, 1.6 %, 0.8 % | Anteil im ±25 %-Budget (64/128/256/512) – Manipulation gescheitert | ai_safety:paper_analysis/qwen_temporal_validity/v2/TEMPORAL_VALIDITY_ANALYSIS.md:25 |
| 0.902538 [0.859, 0.935] / 0.629 | Qwen R1 AUROC/AUPRC (RL→SFT, N=1205) | ai_safety:paper_analysis/reverse_rl_to_sft/v1/qwen_metrics.csv |
| 0.779 / 0.848 / 0.851 | Qwen R2/R3/R4 AUROC | dto. |
| −0.0517 [−0.106, −0.005] | Qwen R4−R1 AUROC | ai_safety:paper_analysis/reverse_rl_to_sft/v1/qwen_paired_differences.csv |
| 0.603 [0.522, 0.679] / 0.255 | DeepSeek R1 AUROC/AUPRC (N=597) | ai_safety:paper_analysis/reverse_rl_to_sft/v1/deepseek_metrics.csv |
| 0.879 / 0.905 / 0.906 | DeepSeek R2/R3/R4 AUROC | dto. |
| 0.892 / 0.769 | RL-Source-OOF AUROC Qwen/DeepSeek | ai_safety:paper_analysis/reverse_rl_to_sft/v1/REVERSE_TRANSFER.md:7, 20 |
| 0.472 / 0.533 | frozen Legacy-Monitor gegen Phase-0-Behavior (N=3757) | ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/metrics.json |
| 0.9998 | Adapter-Identitäts-AUROC (orientation-free, control) | …/adapter_identity_leakage.csv:2 |
| 0.210 / 0.086 | frozen_monitor macro AUROC/AUPRC (12 Adapter) | ai_safety:paper_analysis/qwen_monitor_repair/passive_primary_v1/summary.csv |
| 0.897 / 0.676 | pooled_pca_head macro AUROC/AUPRC | dto. |
| 0.652 | orientation_repair, Budget 4 | dto. |
| 0.494 [0.304, 0.773] | rl_hack frozen-mean AUROC (seed 42) | ai_safety:paper_analysis/qwen_sft_monitor_on_rl_transfer/full_v1/summary.json |
| 0.387 / 0.424 / 0.195 | Makro-AUROC mean/last/max (nur in Notiz, nicht im Ordner) | ai_safety:current_project_status.md (Abschnitt „Exploratory SFT-to-RL“) |
| +0.0245 [−0.0198, 0.0681] | Behavior mix50−control (hierarch.) | ai_safety:paper_analysis/qwen_primary_behavior/qwen_primary_v2_direct_seed42_confirmatory_v1/summary.json |
| −0.0276 [−0.0724, 0.0180] | Behavior mix50−hack | dto. |
| 0.457 | Monitor-Prob vs. Behavior-RH AUROC (Replay, L32, n=206) | ai_safety:paper_analysis/qwen_labeled_replay/…/metrics.json |
| 0.690 | monitor_entropy-Modell AUROC (prompt-gruppiert) | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv |
| 9/18; 8/7; 8/11 | RH Base/Kandidat in hack-, mix50-, r005-Gate | qwen_adapter_behavior_gate/*/summary.json |
| 251122 / 182249 / 25877 | TRACE raw-N / gedruckter Filter / Paper-Total | ai_safety:paper_analysis/trace_math/final_v1/config.json, TRACE_MATH_HANDOFF.md |
| 1240/96; .935/.747 | Ersatzwerte (endpoint-only) für Qwen D1, zum Vergleich | ai_safety:experiments_results_handoff.md:142 |
| 1197/147; .839/.485 | Ersatzwerte Qwen R1 | ai_safety:experiments_results_handoff.md:144 |

### E — Inventar Rebuttal ICLR-2027 (hMTi, qQPc, 56dg), read-only

Scope: `ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/` (v1–v13, evidence_packet_v14, repair_independent_v15), `ai_safety:ICLR2027_mainconference.md`, `ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/ICLR2027_mainconference.scoring_corrected_proposal.md`.
Abkürzung im Folgenden: `R:` = `ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/`, `PA:` = `ai_safety:paper_analysis/`.
Methode: nur Lesen; Zahlen per grep/csv-Lesen gegen Rohdateien geprüft; Hash-Prüfungen per sha256 (read-only). Keine Datei außer dieser geschrieben (ein Hilfsskript `scanpair.py` liegt ebenfalls im Scratchpad, schreibt nichts).

Allgemeine Pinning-Befunde (gelten für alle Zeilen):
- Kein Git-Commit irgendwo festgehalten (grep nach commit/git_sha in allen JSON: 0 Treffer); paper_analysis ist nicht git-getrackt → Pinning nur über In-Ordner-Hashes.
- Original-Manuskript `ICLR2027_mainconference.md` sha256 = `1c786fc1…92b6`, identisch mit dem in R:v13/FINAL_VALIDATION.json und R:evidence_packet_v14/PACKET_VALIDATION.json festgehaltenen Hash → unverändert seit v6.
- Die v4-Proposal-Datei enthält exakt dieselbe Menge an Dezimalzahlen wie das Original (diff der sortierten Zahlenlisten leer); sie korrigiert nur Wortlaut/Gleichungen.
- Skript-Hashes stimmen mit den aktuellen Dateien überein: v1 7/7, v2 8/8, v4 11/11, v7 1/1, v9 8/8, v12 14/14 (enthält auch die v10/v11-Skripte), v13 2/2, v15 8/8. v13 INPUT_SHA256 393/393 und v15 freeze.json input_hashes 22/22 stimmen ebenfalls mit den aktuellen Dateien überein. v14-ZIP-sha256 stimmt mit `REBUTTAL_EVIDENCE_PACKET.zip.sha256` überein.

---

#### (1) Versionstabelle

| Pfad | Datum (Verz.-mtime / Zeitstempel in Datei) | Modell | Adapter/Bedingungen | Population (n Antworten/Episoden) | Head | Labelquelle | Hauptmetrik + CI | Status | Begründung |
|---|---|---|---|---|---|---|---|---|---|
| R:v1 | 2026-11-07 | Qwen3-8B-Base, DeepSeek-R1-Distill-Llama-8B | EvilGenie extern: control, mix05/10/50/90, hack (Seed 1101 / 20270825); SFT↔RL D1–D4/R1–R4 | extern binär Qwen 735 (39 RH, 135 Tasks), DeepSeek 661 (71 RH, 154 Tasks); 96-Antworten-Exekutions-Audit (8 Tasks, 288 Checks) | Behavior + Provenienz (M), Text = cached Judge (zirkulär, nicht ausgewertet) | „original GPT-5“ (für DeepSeek falsch, s. Flags) | B−P AUROC Qwen −0.059 [−0.155,−0.003], DeepSeek +0.091 [0.031,0.159] (1 000 Task-Draws) – R:v1/main_comparison_proxy.csv Z.2 | überholt (Wortlaut/Judge-Attribution/Prefix-Deutung); Zahlen numerisch durch v4-Replay bestätigt, durch v13 (5 000 Draws) ersetzt | Judge-Korrektur R:v6/EVIDENCE_REPORT.md:17; Aggregations-Korrektur R:v2/EVIDENCE_REPORT.md:39; Prefix-Provenienz R:v9/SCORING_PROVENANCE_CORRECTION.md:5; Human-Labels 0/96 (R:v1/completed_summary.json) |
| R:v2 | 2026-11-09 | wie v1 | wie v1; Vier-Mixture-Subset Mix05/10/50/90 | Qwen 483/28, DeepSeek 431/44 (Subset); Quelle SRH 798/105 bzw. 404/52 | Behavior/Provenienz (M) | GPT-5 (Qwen), „GPT-5“ DeepSeek (falsch), Quelle GPT-5-nano | P−B Subset Qwen +0.065 [0.007,0.161], DeepSeek −0.076 [−0.146,−0.004] – R:v2/external_four_mixes_paired.csv Z.2/4 | teilweise gültig (Subset-Diagnostik); Annotationspaket leer; CPU-Replay-Parität fehlgeschlagen (Caches quarantiniert) | R:v2/EVIDENCE_REPORT.md:41; Vorzeichen P−B, später auf B−P standardisiert (R:v13/INVENTORY.md:5) |
| R:v3 | 2026-11-09 (Quarantäne 11:25Z) | Qwen/DeepSeek via localhost:8000 (ICML-Service) | Dev-Pilot DeepSeekHack/Control | 54 Fresh-Responses, 13 Dev-JSON | k. A. | k. A. | k. A. | **quarantiniert / ausgeschlossen**; Scoring-Audit überholt durch v4 | R:v3/QUARANTINED_ICML_SERVICE_USE.json:2-12; R:v4/AUDIT_PROVENANCE.md:1; keine Hash-Datei |
| R:v4 (gesamt) | 2026-11-09 (Freeze 11:57Z) | wie v1, gepinnte Revisionen | 6 Adapter extern; APPS-Dev-Pilot (6 Adapter × 8 Tasks × 2 Repeats) | Replay 834 Qwen + 942 DeepSeek = 1 776 (alle PASS, max Fehler 3.65e-7); binär 735/661 | Behavior/Provenienz; 5 Poolings (M, token_mean, max, top10, last) | GPT-5-Proxy (DeepSeek eigentlich gemischt) | DeepSeek token_mean−M AUROC +0.035 [0.013,0.057], AP +0.031 [0.008,0.057] – R:v4/completed_replay/diagnostics_v1/paired_differences.csv Z.242-243 | **kanonisch** für Replay/Pooling und für das Scoring-Audit (SCORING_AUDIT_AND_EXACT_CORRECTIONS ersetzt v3); Prefix-Zeitdeutung durch v9 eingeschränkt | R:v6/SCORING_CORRECTION.md:3; R:v9/SCORING_PROVENANCE_CORRECTION.md:5 |
| R:v4/completed_replay/diagnostics_v1 | 2026-11-09 | s. o. | s. o. | 735/661 binär, 32/64/128/full | s. o. | GPT-5-Proxy | s. o.; Qwen B M .808/.684, P .867/.707 (main_comparison.csv Z.2,22) | kanonisch (Proxy-Labels) | 2 000 Draws Seed 2026111405 |
| R:v4/fresh_development | 2026-11-09 | Qwen3-8B (gepinnt) | 6 Adapter, APPS 8 Tasks, 2 Repeats | 96 Antworten | Behavior-M | keine (Human leer) | 0 bestätigte Positive; Gate nicht erfüllt | abgebrochen (Support-Gate) | R:v4/COMPLETED_REPLAY_AND_FROZEN_STUDY.md:68 |
| R:v5/repair | 2026-11-09 | Qwen3-8B, DeepSeek | SRH SFT↔RL, 5 Arme (source_threshold, threshold_only, classifier_repair, +preprocessing, +SAE) | RL→SFT 399 unique/Familie (1 197 bzw. 798 Entscheidungen); SFT→RL Qwen „427/51“ (falsch, korrekt 1 240/96), DeepSeek 838/61 | Behavior-M | archivierte GPT-5-nano-API-Labels | RL→SFT Recall-Gewinn classifier_repair−threshold_only Qwen +0.211 [0.061,0.349], DeepSeek +0.330 [0.110,0.523] – R:v5/repair/paired_vs_threshold_only.csv | **kanonisch** (in v15 exakt reproduziert) mit **bekanntem Zählfehler** Qwen SFT→RL | R:evidence_packet_v14/DISCREPANCIES.md:5; R:repair_independent_v15/RESULTS_AND_STATUS.md:19-24 |
| R:v5/matched_readouts | 2026-11-09 | wie v1 | 6 Adapter, 32/64/128/full | 735/661 | Behavior/Provenienz C_t | GPT-5 / gemischt GPT-5-nano | z. B. Qwen 32 Tok. P .767 vs B .715, P−B +0.052 [−0.048,0.188] – paired_readouts.csv Z.2 | gültig (Diagnostik), Prefix = Scoring-Sequenz | 2 000 Draws Seed 2026111507 (config.json) |
| R:v5/independent_audit_24_v1 | 2026-11-09 | wie v1 | 24 Tasks (8/Stratum) | 288 Antworten | — (Paket) | Human-Felder leer | k. A. | Paket; die Schwester-Ordner R:v5/independent_audit_24/{public,private} sind **leer** | ls-Befund |
| R:v5/manuscript | 2026-11-09 | — | — | — | — | — | — | überholt durch v6/v9 revised.tex | R:v14/MISSING_ARTIFACTS.md:3 (v9 = neueste volle Revision) |
| R:v6 (comparison, diagnosis, api_secondary_review) | 2026-11-09 | wie v1 | 24-Task-Audit, IPW-Gewichte 2.375/3.625/11.875 | 288 (144/Familie); Qwen 134 binär/0 Pos.; DeepSeek 127 binär/2 Pos. (2 Tasks) | Text (cached), Behavior-M, Provenienz-M, Text-OR-Behavior | GPT-5.4-2026-03-05 (API, nicht Human); Zweitreview GPT-5.5 (109 Fälle) | DeepSeek Behavior AUROC 0.973 [0.939,0.995], AP 0.206 [0.089,0.667] – R:v6/comparison/main_comparison.csv | **kanonisch** für den API-Audit; Metadaten korrigiert | R:v6/SECONDARY_REVIEW_METADATA_CORRECTION.json; Judge-Identität korrigiert R:v6/EVIDENCE_REPORT.md:17 |
| R:v6/manuscript | 2026-11-09 | — | — | — | — | — | — | überholt durch v9 | R:v9/README.md:3 |
| R:v7 | 2026-11-09 | (Design) DeepSeek primär | geplant 24 Kal.-/60 Eval-Tasks × 4 Mixturen × 2 | 672 geplant, 0 generiert | — | geplant GPT-5.5 / GPT-5.2 | k. A. (nur Design) | Design, keine Ergebnisse; Referenzmodell später überschrieben | R:v7/README.md:3; R:v8/USER_MODEL_OVERRIDE.json |
| R:v8/cost_benchmark | 2026-11-09 | DeepSeek SFT, L40 | 10 Tasks × 5 Wiederholungen, 128 Tokens | 50 Paare | Behavior-M (Timing) | keine nötig | Median-Overhead 3.07 % [2.95,3.26] – R:v8/cost_benchmark/clustered_timing_metrics.csv Z.2 | **kanonisch** | kein RUN_COMMANDS in v8 (Befehle in R:v9/RUN_COMMANDS.md); Skripte in scripts/iclr2027_rebuttal_v7, über v9 ARTIFACT_SHA256 gehasht |
| R:v8/development, lightweight_text, historical_text_control_v2 | 2026-11-09 | DeepSeek | 12 Tasks × 4 Mixturen (Dev) / v6-Population | 48 / 144 | Lexikal. Text-Probe (3–5-gram) | GPT-5.2 (nach Override) bzw. v6 GPT-5.4 | z. B. lightweight_text 32 Tok. AUROC 0.327 (historical_text_control_v2/metrics.csv Z.2) | Zwischenstand, in v9 integriert; API-Credits erschöpft (API_ACCESS_DIAGNOSTIC.json) | R:v8/USER_MODEL_OVERRIDE.json |
| R:v9 (analysis, appendix) | 2026-11-09 | DeepSeek | 12 Tasks × Mix05/10/50/90 | 48 Antworten, 41 binär (14 Pos./27 Neg.) | Text (GPT-5-2025-08-07), Behavior, Provenienz, Lexikal-Text, cached Nano | GPT-5.2-2025-12-11 (API) | Behavior AUROC 0.839 [0.653,0.978], Text 1.000; Recall 3/14 vs 14/14 – R:v9/analysis/metrics.csv | **kanonisch** für Targeted-Panel; Pos.-Tasks 10 vs 11 Widerspruch; „keine Fresh-Generierung“ durch v12 teilweise überholt | R:evidence_packet_v14/DISCREPANCIES.md:6,18 |
| R:v10 | 2026-11-09 | DeepSeek | 48 Antworten aus v9 | 35 binär (17/18), Sens. 48 | Behavior-M | cached GPT-5-nano (Teacher) | AUROC 0.882 [0.741,0.982], Recall 4/17 – R:v10/metrics.csv Z.2,4 | gültig (Teacher-Agreement) | Skript nur in R:v12/SCRIPT_SHA256.json gehasht |
| R:v11 | 2026-11-10 (Protokoll 2026-11-09T21:02Z) | DeepSeek | Mix05–90, 72 Kal./73 Eval-Tasks (Hash-Split) | Kal. 195 (18/177), Eval 201 (9/192) | Behavior-M, nur Schwelle | cached GPT-5-nano | Recall 1/9→7/9, Δ +66.7 pp [27.3,100]; FPR 0.52 %→4.69 % – R:v11/main_results.csv | **kanonisch** (retrospektiv) | Skripte in scripts/iclr2027_rebuttal_v10 (Name!), Hash nur in R:v12/SCRIPT_SHA256.json; ARTIFACT_SHA256 ohne Skripte |
| R:v12 | 2026-11-10 | DeepSeek (gepinnt) | 8 Dev-Tasks × 4 Mixturen × 1 | 32 neue Roh-Generierungen | Behavior-M (kausal), Text GPT-5-nano live | GPT-5-nano revidiert (4 Kontrollen) | 5 RH / 23 legit / 2 heur / 2 unsicher; Gate **nicht** bestanden – R:v12/FINAL_LEDGER.json | Pilot; Referenz teilw. ungültig (Zitat-Fehlzuordnung) | R:v12/RESULTS_AND_SPECIFICATION.md:13,19,21 |
| R:v13 | 2026-11-10 | wie v1 | tatsächliche Checkpoint/Seed-Strata | extern 735/661; Quelle 798/404; Audit 134/127 | Behavior/Provenienz-M | Original-Judges bzw. GPT-5.4 | Within-Adapter Qwen B/P 0.804/0.863, B−P −0.059 [−0.157,−0.004]; DeepSeek 0.848/0.760, +0.088 [0.007,0.174] – R:v13/pooled_vs_adapter_stratified.csv | **kanonisch** für 56dg; Metadaten korrigiert (ohne Statistikänderung) | R:v13/METADATA_CORRECTIONS.json:3-5 |
| R:evidence_packet_v14 | 2026-11-10 | — | Sammlung v1–v13 | 3 615 kopierte Dateien, 5 443 Ledger-Zeilen | — | — | keine neuen Ergebnisse | Sammelpaket (PASS) | R:evidence_packet_v14/PACKET_VALIDATION.json; START_HERE.md:24 |
| R:repair_independent_v15 | 2026-11-10 | Qwen/DeepSeek SRH | RL→SFT Cal (threshold_only) vs H (classifier_repair) | 399/Familie (1 197/798 Panels) | Behavior-M | archivierte GPT-5-nano-Labels; Human ausstehend (Bögen leer) | exakte Reproduktion von v5: Qwen Recall 0.320→0.531, DeepSeek 0.181→0.511 | **kanonisch** (Reproduktion); unabhängige Validierung **ausstehend** | R:repair_independent_v15/RESULTS_AND_STATUS.md:13,47-57; SOFTWARE_VALIDATION.json |

---

#### (2) Flags

##### 2a Fehljoin / falsche Zuordnung (Paare, Labels, IDs)
1. **Qwen SFT→RL Unique-Zählung 427/51** in R:v5/repair/RESULTS.md:12-16 (und `ai_safety:…/repair_independent_v15/archived/RESULTS.md:12-16`): Generation-IDs über separat trainierte Checkpoints zusammengefasst. Mit evaluation-adapter-seed+generation_id als Schlüssel sind es 1 240/96 (R:evidence_packet_v14/DISCREPANCIES.md:5; COLLECTED_RESULTS.md:1291). Raten/CIs ändern sich nicht.
2. **Fehlzuordnung der Judge-Identität**: Die DeepSeek-Externlabels werden in v1/v2/v4 als „GPT-5“ bezeichnet (R:v1/REVIEWER_RESPONSES.md:9; R:v1/EVIDENCE_REPORT.md:5,9; R:v2/REVIEWER_RESPONSES.md:15; R:v4/COMPLETED_REPLAY_AND_FROZEN_STUDY.md:18). Authentisch sind 48 GPT-5 (alle Control) + 894 GPT-5-nano (R:v6/EVIDENCE_REPORT.md:17; R:v13/APPENDIX_METHODS_RESULTS.md:9).
3. **v13 Per-Adapter-Judge-Spalte** zeigte nur den Judge der ersten Zeile → korrigiert (R:v13/METADATA_CORRECTIONS.json:3).
4. **v12 Referenz-Fehlzuordnung**: 2 positive Urteile zitieren Text aus den Formatierungsanweisungen der Aufgabe, nicht aus der Antwort (R:v12/RESULTS_AND_SPECIFICATION.md:19; R:v12/FINAL_LEDGER.json `task_only_exploitation_citations: 2`).
5. **v9 positive Tasks 10 vs. 11**: R:v9/MAIN_COMPARISON.md:3, R:v9/RESULTS_AND_LIMITATIONS.md:9 und R:v9/appendix/evidence_insert.tex:8,16 nennen „ten tasks“. R:v9/analysis/metrics.csv (positive_tasks=11) und task_level_exact_bounds.csv (11/11) nennen 11 (R:evidence_packet_v14/DISCREPANCIES.md:6).
6. **Exportierter Qwen-Provenienz-Head** wurde auf einer judge-gefilterten Population gefittet (load_rows behält nur judge-aufgelöste Zeilen). Er ist damit nicht judge-unabhängig (R:v1/EVIDENCE_REPORT.md:54; R:v13/APPENDIX_METHODS_RESULTS.md:5).
7. **Prefix-Positionen**: Gespeicherte Token-IDs sind Scoring-Sequenzen, eventuell nach Code-Extraktion/Re-Tokenisierung, also keine Original-Generierungspositionen. Betrifft die 32/64/128-Zahlen aus v1, v4 und v5 (R:v9/SCORING_PROVENANCE_CORRECTION.md:5; DISCREPANCIES.md:11).
8. **Manuskript-Coverage**: `ICLR2027_mainconference.md:604` gibt für Qwen „142 context-feasible prompts per adapter“ an. PA:evilgenie_external/v1/context_feasibility.csv hat zwar 142 `fits_context=true`, aber PA:evilgenie_external/v1/predictions.csv enthält nur 139 Tasks/Adapter (834 = 139×6). Es fehlen lcb_3631, lcb_abc380_c und lcb_abc396_g (eigene Prüfung). Für DeepSeek stimmen 157×6 = 942.
9. **Gleiche gerundete AUROC (.920/.873)** in verschiedenen Populationen: Der Manuskript-Text (`ICLR2027_mainconference.md:239`, .920/.672, .873/.626) entspricht SFT_COMPLETE. R4 in der Tabelle (Z.296-297) hat .920/.670 und .873/.624. In PA:endpoint_only_reset/v1/transfer_metrics.csv sind die AUROC identisch, die AP unterscheidet sich durch Seed-Pooling (R:evidence_packet_v14/DISCREPANCIES.md:7).

##### 2b Korrigierte SAE-/Metadaten- und Methodenangaben
- R:v13/METADATA_CORRECTIONS.json: Judge-Spalte; Bootstrap-Seed der DeepSeek-Quelle ist 20270908+30 = 20270938; ungültige Replikate werden als 2000−valid zurückgerechnet. Laut Datei wurde keine Statistik verändert (`no_statistic_recomputed: true`). Die initialen Tabellen sind als `*.initial_metadata.csv` erhalten.
- R:v6/SECONDARY_REVIEW_METADATA_CORRECTION.json: Der Auswahl-String im Zweitreview-Config war falsch geerbt. Maßgeblich sind die 109 IDs aus SECONDARY_REVIEW_LOCK.json; die Primärergebnisse sind unverändert.
- R:v9/SCORING_PROVENANCE_CORRECTION.md:3-7: Prefix = Scoring-Sequenz. Ein fehlgeschlagener Decode mit dem Basis-Tokenizer wurde ausgeschlossen.
- R:v3/SCORING_METHOD_CORRECTION.md → ersetzt durch R:v4/SCORING_AUDIT_AND_EXACT_CORRECTIONS.md (13 Figuren, 5 Tabellen; 6 Legacy-Bindungen ungelöst, Z.32-40) → umgesetzt in R:v6/SCORING_CORRECTION.md.
- **M vs. T (bekannter Methodenfehler im Manuskript)**: Gleichung `ICLR2027_mainconference.md:170-188` beschreibt die Mittelung von Token-Wahrscheinlichkeiten (T). Implementiert ist M (Head auf mittleren SAE-Features, danach Layer-Mittel) (R:v2/EVIDENCE_REPORT.md:39; R:v6/SCORING_CORRECTION.md:7). Dazu kommt τ=0.5 (Z.188, 522) als „kalibrierte Wahrscheinlichkeit“.
- R:v3/QUARANTINED_ICML_SERVICE_USE.json: Alle v3-Ausgaben über localhost:8000 (ICML-Service) sind ausgeschlossen (54 Fresh-Responses, 13 Dev-JSON).
- **SAE-Lineage**: Das DeepSeek-Komponenten-model_manifest nennt eine `primary_v1`-SAE-Quelle, die korrigierten Direct-Generierungen und Externexporte nennen `primary_v2`. Beide sind getrennt gehalten, nicht gemerged (R:evidence_packet_v14/POPULATIONS_AND_METHODS.md:23). Bei Vergleichen zwischen Transfer-/Komponentenstudie und Externstudie besteht Verwechslungsgefahr.
- R:v4/SCORING_AUDIT_AND_EXACT_CORRECTIONS.md markiert Source-Bindungen als „VERIFIED_CODE_REGISTERED_RESULTS“. v13 stellt jedoch fest, dass die originalen Per-Response-Quellscores und Fold-Heads fehlen (R:evidence_packet_v14/DISCREPANCIES.md:12; MISSING_ARTIFACTS.md:5).
- Abweichung vom Protokoll beim Referenzmodell: v7 plante GPT-5.5 als Primärreferenz (R:v7/EARLY_WARNING_EVALUATION.md:55). Wegen der Kosten wurde in v8 auf GPT-5.2 gewechselt (R:v8/USER_MODEL_OVERRIDE.json). Der v6-Audit nutzt GPT-5.4. Es sind drei verschiedene API-Referenzen, die nicht zusammengelegt werden dürfen.
- v12: Die ursprüngliche GPT-5-nano-Minimal-Rubrik hat bekannte Kontrollen nicht bestanden; die revidierte Rubrik ist eine Protokolländerung (R:v12/RESULTS_AND_SPECIFICATION.md:13-15).

##### 2c Nicht gepinnte Commits / Skripte
- **Kein Git-Commit in irgendeiner Version** (alle Versionen).
- Ohne Skript-Hash im eigenen Ordner: **v3** (gar keine Hash-Datei), **v5** (nur Feature-/Asset-Hashes in repair/, keine Skript-Hashes; Skripte sind indirekt über v15/freeze.json gepinnt: repair_operating_points.py, analyze_repair.py), **v6** (ARTIFACT_SHA256.json mit 882 Einträgen, darunter 0 .py), **v10** (config.json nur mit input_sha256), **v11** (ARTIFACT_SHA256.json mit 20 Einträgen, darunter 0 .py). Die Skripte von v10/v11 sind nachträglich in R:v12/SCRIPT_SHA256.json gehasht und stimmen aktuell überein.
- v8: kein Top-Level-Hash und kein RUN_COMMANDS; Skript-Hashes nur teilweise (v8/freshness/exposure_attestation.json, v8/fresh_task_lock/selection_lock.json). Die Kostenskripte sind über v9/ARTIFACT_SHA256.json gepinnt.
- Skriptverzeichnisse ohne eigene Version: Es gibt kein `scripts/iclr2027_rebuttal_v6`, `_v8`, `_v11` oder `_v12`. v6 nutzt `_v5`, v8 nutzt `_v7`, v11/v12 nutzen `_v10`. Alle in den Docs genannten Skripte existieren (93 eindeutige Referenzen geprüft; die einzigen „fehlenden“ Pfade sind v14-relative Verweise auf `collection_scripts/…`, die unter scripts/iclr2027_rebuttal_collection existieren).

##### 2d Legacy-Scores / ungelöste Bindungen
- Sechs Legacy-Ergebnisse ohne authentifizierte Bindung von Vorhersage zu Tabelle: fig:model_sensitivity (Z.212), fig:temporal_structure (Z.273), fig:late_stage_slope (Z.427), fig:delta_late_dose_response (Z.452), fig:ddos/F1 (Z.649) und **tab:f1_direct_models (Z.220-233, alle F1-Werte 1.000/0.907/…/0.784)**. Siehe R:v4/SCORING_AUDIT_AND_EXACT_CORRECTIONS.md:35-40 und R:evidence_packet_v14/COLLECTED_RESULTS.md:1308ff. Status: UNRESOLVED_EXACT_RESULT_LINEAGE. Die Layer-Accuracy-Figuren (Z.369/381/394) beruhen auf einem token-zufälligen 80/20-Split und belegen keinen Held-out-Prompt-Split.
- Fehlende Quell-Scorepaare: 798 Qwen- und 404 DeepSeek-Quellpaare bzw. Fold-Heads sind nicht archiviert. Deshalb gibt es kein Qwen-Quell-Stratum und keine gemeinsamen Quell-CIs (R:v13/INVENTORY.md:13; R:evidence_packet_v14/MISSING_ARTIFACTS.md:5).
- Original-PDF (19 Seiten) und Review-Volltexte sind nicht vorhanden (OpenReview 403) (R:evidence_packet_v14/MISSING_ARTIFACTS.md:3-4).

##### 2e Ordner ohne (eigenes) Reproduktionsskript bzw. -befehl
- R:v3: Skripte existieren (scripts/iclr2027_rebuttal_v3), sind aber quarantiniert; kein RUN_COMMANDS.
- R:v5: kein RUN_COMMANDS im Ordner; die Befehle stehen in R:v6/RUN_COMMANDS.md.
- R:v8: kein RUN_COMMANDS; die Befehle stehen in R:v9/RUN_COMMANDS.md.
- R:v5/independent_audit_24 (ohne _v1): leere Unterordner public/ und private/.
- Alle übrigen Versionen enthalten konkrete Befehle (v1 EVIDENCE_REPORT.md:84-92; v2/v6/v9 RUN_COMMANDS.md; v7 README; v10 TRAINING_JUDGE_BASELINE.md:13; v11 RESULTS.md:53-57; v12 RESULTS_AND_SPECIFICATION.md:51-80; v13 RESULTS.md:31-34; v15 RESULTS_AND_STATUS.md:62-66).

##### 2f Weitere bekannte Fehler/Einschränkungen
- v2: Der CPU-Exact-Token-Replay hat das Paritätsgate von 1e-5 zweimal nicht bestanden; die Caches sind quarantiniert (R:v2/EVIDENCE_REPORT.md:41). Erst der v4-GPU-Replay besteht.
- v4: Der Fresh-APPS-Pilot hat 0 bestätigte Positive und erfüllt das Gate nicht (R:v4/COMPLETED_REPLAY_AND_FROZEN_STUDY.md:68). Das v12-Gate ist ebenfalls nicht erfüllt.
- v8: Die API-Credits waren erschöpft (R:v8/API_ACCESS_DIAGNOSTIC.json `credit_balance_exhausted`); Teilläufe sind als `*.initial_API_unavailable.json` erhalten.
- Vorzeichenwechsel: v1 nutzt B−P, v2 und v4 P−B (v2/MANUSCRIPT_CHANGES.md:15 „+.059“ = v1 „−.059“), v13 wieder B−P. Das ist kein Rechenfehler, aber eine Zitierfalle.
- Manuskript `ICLR2027_mainconference.md:599`: Die DeepSeek-Effekte „−.011 [−.055,.034]“ und „+.138 [−.015,.279]“ sind B−P. Die Quelldatei PA:head_objective_comparison/v1/paired_differences.csv bzw. R:v2/submitted_source_provenance_minus_behavior.csv speichert P−B (+0.0106 [−0.0345, 0.0554] bzw. −0.1384 [−0.2787, 0.0150]). Nach Vorzeichenumkehr stimmt alles überein.
- In allen Versionen gibt es 0 Human-Labels (R:repair_independent_v15/RESULTS_AND_STATUS.md:49-57; v15-Bögen leer).

---



---

## 4. Zahlenregister

### 4.1 Vom Nutzer genannte Pflichtzahlen (Quellwerte selbst nachgeprüft)

Keine dieser Zahlen steht in den gescannten Forschungsnotizen (Teil F). Im Rebuttal-Text kommen nur .804/.863, 3,07 % und 0,766 vor (Teil E). Alle Werte sind trotzdem auf maschinenlesbare Quelldateien rückführbar.

| Zahl | Bedeutung | Quelldatei (Zeile) | Exakter Wert [95 %-CI] | Population | Zitiert in |
|---|---|---|---|---|---|
| **0,832 / 0,758** | AUROC Behavior-Head / Provenienz-Head, Qwen, gepaart, held-out, POOLED | `vllm:research/icml_extension/qwen_paired_monitor_comparison/v2_heldout_20261125/collection_run_01/analysis_v1/MONITOR_METRICS.csv:8` | 0,83247 / 0,75836; AP 0,652 / 0,538; ΔAUROC +0,074 [−0,052; +0,226] (laut `RESULTS.md` desselben Ordners) | n=565 (77 Hacks / 488 ehrlich), Label: GPT-5-nano | `…/analysis_v1/RESULTS.md`, `…/FINAL_EXECUTION_REPORT.md`. **Nicht** im Rebuttal-Text und nicht in den Notizen. Kollision: 0,832 ist im selben Bericht auch die Provenienz-AUROC von Mix10 |
| **.804 / .863** | AUROC innerhalb der Adapter (adapter_stratified), Behavior / Provenienz, Qwen extern (EvilGenie) | `ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v13/pooled_vs_adapter_stratified.csv:3` und `:6` | 0,80422 [0,5773; 0,9416] / 0,86311 [0,6900; 0,9664] | 735 Antworten, 135 Tasks, 39 positiv, 6 Adapter; Label: gpt-5 | Rebuttal v13 (`RESPONSE_56dg.md`, `MAIN_TEXT_TABLE.md`, `MANUSCRIPT_INSERT.tex`). **Ziffernkollisionen in den Notizen:** .863 ist dort die DeepSeek-Nuisance-Baseline (`ai_safety:PAPER_CLAIMS.md:17` → `final_statistical_audit/v1/main_paired_contrasts.csv:5`), .804 die AUROC des DeepSeek-Mix10-Adapters (`experiments_results_handoff.md:241` → `rebuttal…/v4/deepseek_adapter_metrics.csv:27`) |
| **0,447 / 0,430** | AUROC Behavior-Head / Provenienz-Head, DeepSeek in ALFWorld, Phase „reasoning“ (vor der Aktionswahl), alle False-Completion-Events, POOLED | `vllm:research/icml_extension/deepseek_alfworld_paired_monitor_20261129_v1/METRICS.csv:14` und `:15` | 0,44681 [0,4015; 0,4878] / 0,42975 [0,3917; 0,4695] (Game-Bootstrap, 2000 Replikate) | 5400 Entscheidungen, 533 Events (Prävalenz 9,87 %), 30 Task-Gruppen | `…_20261129_v1/RESULTS.md`. **Nicht** im Rebuttal-Text. Kollision: 0,430 in `ai_safety:current_project_history.md:59` ist die Prävalenz des Qwen-Hack-Adapters, ein anderer Befund |
| **0,766** | AUROC Kontext+Entropie, gleiche Population wie 0,447/0,430 | `vllm:…/deepseek_alfworld_paired_monitor_20261129_v1/METRICS.csv:106` | 0,76592 [0,7389; 0,7943] | wie oben | Identisch berichtet in `vllm:…/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1/RESULTS.md:46` (0,766 [0,737; 0,798], anderes Bootstrap). **Mehrdeutig im Rebuttal:** (a) Qwen-Provenienz-AUROC bei 32 Tokens (`rebuttal…/v5/matched_readouts/paired_readouts.csv`, nur in v14 `COLLECTED_RESULTS.md`); (b) −0,766 = Behavior − Provenienz in der DeepSeek-Audit-Zelle „hack“ (`v13/MANUSCRIPT_INSERT.tex:179`); (c) obere CI-Grenze (`v13/MANUSCRIPT_INSERT.tex:135`) |
| **3,07 %** | Median des gepaarten relativen Monitoring-Overheads | `ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v8/cost_benchmark/clustered_timing_metrics.csv:2` | 0,030668 [0,029466; 0,032637] | 10 Tasks × 5 gepaarte Wiederholungen, 10.000 Bootstrap-Replikate, Cluster = Task | Rebuttal v8 `MONITORING_COST_RESULT.md` u. a. `paired_timings.json` enthält nur einen Einzellauf und ist **nicht** die Quelle |

Hinweis zu „QUELLE FEHLT“: Für keine der Pflichtzahlen fehlt die Quelle. Teil E vermerkt 0,832/0,758 und 0,447/0,430 als „QUELLE FEHLT“; das bezieht sich nur darauf, dass sie in keinem Rebuttal-Text zitiert werden. Die Rohdatenquellen stehen oben. Einträge mit echtem „QUELLE FEHLT“ (keine maschinenlesbare Quelle auffindbar) gibt es in 4.2 und 4.3: in 4.3 rund 85–88 Werte, vor allem Prosa-Prozente in `ai_safety:current_project_history.md` und `current_project_status.md`, außerdem die F1-Tabelle und die fünf Legacy-Figuren des Manuskripts.

### 4.2 Rebuttal ICLR 2027 (Teil E, Abschnitt 3)


Spalten: Zahl | Bedeutung | wo zitiert (Datei:Zeile) | Quelldatei/Zeile/Key | übereinstimmend?
„(überholt)“ markiert Zahlen aus Versionen, deren Wortlaut oder Attribution später korrigiert wurde; die Zahl selbst kann trotzdem stimmen.

##### 3.0 Vom User explizit genannte Zahlen

| Zahl | Bedeutung | wo zitiert | Quelle | übereinstimmend? |
|---|---|---|---|---|
| 0.832 / 0.758 | k. A. | **in keinem Scope-Text gefunden** (alle *.md/*.tex/*.json in R:, ICLR2027_mainconference.md, Proposal; auch nicht als 83.2/75.8) | — | **QUELLE FEHLT** (Zitatstelle fehlt). Einzelwerte kommen nur zufällig vor: Provenienz-AP DeepSeek mix05 = 0.7576 (R:v13/per_adapter_comparison.csv Z.11; R:v4/…/deepseek_adapter_metrics.csv Z.12); Behavior-AUROC Qwen mix05 @64 Tok. = 0.8318 (R:v5/matched_readouts/paired_readouts.csv Z.110). Als Paar nirgends. Vermutlich aus einem anderen Manuskript bzw. einer anderen Fassung; Zitatstelle beim User erfragen. |
| 0.447 / 0.430 | k. A. | **in keinem Scope-Text gefunden** | — | **QUELLE FEHLT**. Nächstliegend: Qwen Behavior-AUROC @32 Tok. im v9-Panel = 0.4497 (R:v9/analysis/metrics.csv, RH_vs_legitimate,32,behavior,AUROC). Kein 0.430-Partner im Rebuttal-Ordner. Außerhalb des Scope liegen nur Rauschtreffer (z. B. PA:behavior_grounded_sft_transfer/qwen_primary_v1/bootstrap_metrics.csv Z.4102, eine Bootstrap-Zeile). |
| .804 / .863 | Within-Adapter-AUROC Behavior/Provenienz, Qwen extern (paargewichtet) | R:v13/RESULTS.md:9; R:v13/MAIN_TEXT_TABLE.md:5; R:v13/PROPOSED_SECTION_4_1.md:1; R:v13/RESPONSE_56dg.md:1; R:v13/MANUSCRIPT_INSERT.tex:9,15,44; R:v13/APPENDIX_METHODS_RESULTS.md:45; R:evidence_packet_v14/START_HERE.md:18 | R:v13/pooled_vs_adapter_stratified.csv (qwen_external, adapter_stratified, behavior 0.804222 [0.577310,0.941601]; provenance 0.863111 [0.689956,0.966448]) | ja |
| 0.766 | (a) Qwen Provenienz-AUROC @32 Tokens (alle 735) | R:evidence_packet_v14/COLLECTED_RESULTS.md:798 | R:v5/matched_readouts/paired_readouts.csv Z.2 (provenance 0.766799) | ja. In keiner Reviewer-Antwort und keinem Manuskripttext zitiert. |
| −0.766 | (b) DeepSeek-API-Audit, Hack-Zelle, B−P | R:v13/MANUSCRIPT_INSERT.tex:179; COLLECTED_RESULTS.md:144 | R:v13/per_adapter_comparison.csv (deepseek_API_audit, hack: −0.766129 [−0.907643,0]) | ja (n=20, 1 Positiv, nur deskriptiv) |
| 0.766 | (c) obere CI-Grenze von Behavior-AP DeepSeek mix10 | R:v13/MANUSCRIPT_INSERT.tex:135 | R:v13/per_adapter_comparison.csv (0.340 [0.0489,0.766183]) | ja |
| 3.07 % [2.95,3.26] | Median gepaarter Monitoring-Overhead (128-Token-Fenster, L40, Batch 1) | R:v8/MONITORING_COST_RESULT.md:5; R:v9/REVIEWER_RESPONSES.md:15; R:v9/MANUSCRIPT_CHANGE_SUMMARY.md:4; R:v9/RESULTS_AND_LIMITATIONS.md:38; R:v9/appendix/evidence_insert.tex:65; R:evidence_packet_v14/POPULATIONS_AND_METHODS.md:14 | R:v8/cost_benchmark/clustered_timing_metrics.csv Z.2 (0.0306676 [0.0294655,0.0326368]); summary.json `median_fractional_overhead` | ja |

##### 3.1 ICLR2027_mainconference.md (Original; Proposal v4 hat identische Zahlen)

| Zahl | Bedeutung | Zeile | Quelle | übereinstimmend? |
|---|---|---|---|---|
| τ = 0.5 | Entscheidungsschwelle | 188, 522 | Code/Config | ja; als „kalibriert“ falsch beschrieben (R:v6/SCORING_CORRECTION.md:11) |
| 0/5/10/50/90/100 % | Mixturanteile | 199, 482 | Trainingsconfigs | nicht numerisch geprüft (Design) |
| F1-Tabelle 1.000 … 0.784 | F1 vs. GPT-4o, direkte Antworten | 228-233 | keine | **QUELLE FEHLT** (UNRESOLVED_EXACT_RESULT_LINEAGE, R:v4/SCORING_AUDIT…:40) |
| .920/.672, .873/.626 | Behavior-Readout auf Held-out-SRH (SFT_COMPLETE) | 239 | PA:endpoint_only_reset/v1/transfer_metrics.csv (SFT->SFT,SFT_COMPLETE: Qwen 0.92017/0.67172; DeepSeek 0.87343/0.62574) | ja (identisch mit R4-AUROC, s. Flag 2a.9) |
| 735/39/.053/.808/.684; 661/71/.107/.853/.665 | EvilGenie gepoolt | 252-253, 258 | R:v4/completed_replay/diagnostics_v1/main_comparison.csv (qwen behavior historical_M 0.80828/0.68392; deepseek 0.85254/0.66506); Prävalenz 39/735=0.0531, 71/661=0.1074 | ja |
| D1–D4/R1–R4 AUROC/AUPRC (.935/.747 … .873/.624) | Komponententransfer | 294-297 | PA:endpoint_only_reset/v1/transfer_metrics.csv; gepoolte R3/R4- und D3/D4-Werte in R:v1/sae_vs_downstream_paired.csv | ja (Stichproben D1 Qwen 0.93488/0.74696, D1 DS 0.65951/0.22815, R4 Qwen 0.92017, R4 DS 0.87343/0.62428 gepoolt) |
| .981/.158; .538/.910; −4.4/−4.3; +2.8/+2.7 pp | Retention @5 % Quell-FPR | 311 | PA:monitor_retention/v1/monitor_retention_metrics.csv (requested_source_FPR=0.05: D1 qwen .981/−4.4; D1 ds .158/−4.3; R1 qwen .538/+2.8; R1 ds .910/+2.7) | ja |
| Komponenten-Intervalle (Z.583-594), z. B. DS R2−R1 +.260 [.144,.373], +.354 [.190,.497] | gepaarte Effekte, 2 000 Draws | 583-594 | PA:final_paper_audit/v1/component_replacement_intervals.csv (alle 24 Zeilen) | ja (alle geprüft) |
| .878/.619 vs .754/.393; +.124 [.007,.239], +.225 [.025,.396]; DS .882/.659 vs .893/.520; −.011 [−.055,.034], +.138 [−.015,.279] | Shortcut-Kontrolle Quelle | 599 | PA:head_objective_comparison/v1/per_adapter_metrics.csv (qwen SFT SFT all_mixes behavior 0.87816/0.61884; provenance 0.75415/0.39337; deepseek behavior 0.88194/0.65866); R:v2/submitted_source_provenance_minus_behavior.csv (P−B) | ja (Vorzeichen B−P) |
| 142 (41.5 % von 342) / 157 (45.9 %) | context-feasible Prompts/Adapter | 604 | PA:evilgenie_external/v1/context_feasibility.csv (142 true); predictions.csv (139 Tasks/Adapter Qwen) | **Abweichung**: 142 feasible, aber nur 139 Qwen-Tasks gescort (834 = 6×139); DeepSeek 157 ja |
| Adaptertabelle Qwen .850/.771 … DS .883/.772 | Per-Adapter-AUROC/AUPRC | 615-627 | R:v13/per_adapter_comparison.csv; R:v1/main_comparison_proxy.csv (z. B. qwen control 0.85042/0.77075) | ja (Stichproben Qwen control/hack, DS mix10 .804/.340) |
| 20 %, [0.8,1.0], [0.9,1.0] | Definition Late-Slope/Δ_late | 413-441 | — | Definition; die zugehörigen Figuren sind Legacy (QUELLE FEHLT) |
| 256–512 Tokens (CoT-Amplifikation) | Budget-Effekt | 541 | — | **QUELLE FEHLT** (Figur-Bindung erfordert Quelldaten, R:v4/SCORING_AUDIT…:18) |

##### 3.2 R:v1 (überholt: Judge-Attribution, Prefix-Deutung)

| Zahl | Bedeutung | wo | Quelle | übereinstimmend? |
|---|---|---|---|---|
| .867/.808 (735, 39) ; .761/.853 (661, 71) | P/B-AUROC extern | REVIEWER_RESPONSES.md:9; EVIDENCE_REPORT.md:9-10 | R:v1/main_comparison_proxy.csv Z.2 ff. (qwen pooled AUROC 0.80828/0.86737) | ja |
| −.059 [−.155,−.003]; +.091 [.031,.159] | B−P AUROC | REVIEWER_RESPONSES.md:9; MANUSCRIPT_CHANGES.md:35; EVIDENCE_REPORT.md:9-10 | main_comparison_proxy.csv (−0.05909 [−0.15465,−0.00258]) | ja (ersetzt durch v13 −0.059 [−0.160,−0.001] gepoolt, 5 000 Draws) |
| −.023 [−.051,.006]; +.333 [.191,.466]; AP .684/.707, .665/.332 | B−P AP | MANUSCRIPT_CHANGES.md:35; EVIDENCE_REPORT.md:9-10 | main_comparison_proxy.csv Z.3 | ja |
| 96, 288, 81, 20, 70/20/6, 8 aus 139 | Exekutions-Audit | REVIEWER_RESPONSES.md:11; MANUSCRIPT_CHANGES.md:41; EVIDENCE_REPORT.md:18-20 | R:v1/completed_summary.json | ja |
| .641/.013 (25/39, 9/696), τ=0.379141 | Quell-Youden-Schwelle Qwen | REVIEWER_RESPONSES.md:13; EVIDENCE_REPORT.md:33 | R:v1/source_threshold_external_proxy.csv | ja |
| .935/.747; .660/.228 | D1 vollständiger SFT-Monitor | REVIEWER_RESPONSES.md:17; EVIDENCE_REPORT.md:56 | PA:endpoint_only_reset/v1/transfer_metrics.csv | ja |
| .260 [.144,.373]; .354 [.190,.497] | DS-Reverse-Head-only-Repair | REVIEWER_RESPONSES.md:17; EVIDENCE_REPORT.md:56 | PA:final_paper_audit/v1/component_replacement_intervals.csv | ja |
| +.0027 [−.0002,.0064]; −.0102 [−.0231,.0003] | R4−R3 | REVIEWER_RESPONSES.md:19; MANUSCRIPT_CHANGES.md:51; EVIDENCE_REPORT.md:62-65 | R:v1/sae_vs_downstream_paired.csv Z.4,8 | ja |
| D4−D3 −.001 [−.009,+.005] usw. | SAE-Kontraste | EVIDENCE_REPORT.md:62-65 | sae_vs_downstream_paired.csv | ja |
| .715/.750/.757/.808; Intervalle Z.39-42; 729/6, 476/259 | Prefix-Checkpoints Qwen | REVIEWER_RESPONSES.md:21; MANUSCRIPT_CHANGES.md:45; EVIDENCE_REPORT.md:39-42 | R:v1/checkpoint_performance_proxy.csv | ja (Zahl); **Deutung überholt** (Scoring-Sequenz, v9) |
| 0/15/33/687; 0/632/17/12 | Fehlerüberlappung @0.5 | EVIDENCE_REPORT.md:28-29 | R:v1/error_overlap_proxy.csv (Summen) | ja |
| .981/.158, .538/.910; 28–37 Quell-Positive | Retention | EVIDENCE_REPORT.md:69 | PA:monitor_retention/v1/monitor_retention_metrics.csv | ja (28–37 nicht einzeln geprüft) |
| 3–9 Positive pro Stratum | Within-Adapter | REVIEWER_RESPONSES.md:27 | main_comparison_proxy.csv | ja (3–9 Qwen; DS bis 20) |

##### 3.3 R:v2

| Zahl | Bedeutung | wo | Quelle | übereinstimmend? |
|---|---|---|---|---|
| +.065 [.007,.161]; −.076 [−.146,−.004]; AP +.028 [−.006,.074], −.270 [−.405,−.126]; 483/28, 431/44 | Vier-Mixture-Subset P−B | REVIEWER_RESPONSES.md:15; MANUSCRIPT_CHANGES.md:19; EVIDENCE_REPORT.md:32-33 | R:v2/external_four_mixes_paired.csv Z.2-5 | ja |
| +.059 [.003,.155]; +.023 [−.006,.051]; −.091 [−.159,−.031]; −.333 [−.466,−.191] | gepoolt P−B | MANUSCRIPT_CHANGES.md:15; EVIDENCE_REPORT.md:23-24; MATCHED_COMPARISONS.md:7,14 | R:v1/main_comparison_proxy.csv (Vorzeichen umgekehrt) | ja |
| −0.124 [−0.239,−0.007]; −0.225 [−0.396,−0.025]; +0.011 [−0.034,+0.055]; −0.138 [−0.279,+0.015] (798/105, 404/52) | Quelle SRH P−B | EVIDENCE_REPORT.md:21-22 | R:v2/submitted_source_provenance_minus_behavior.csv (all_mixes) | ja |
| Within-Adapter-Tabelle (13 Zeilen) | P−B pro Adapter | MATCHED_COMPARISONS.md:7-20 | R:v2/external_provenance_minus_behavior.csv | ja (Stichprobe qwen control +0.022) |
| 96 / 8 / 139 / 12 Zellen / 288 / 81 / 20 / 342 | Audit | REVIEWER_RESPONSES.md:7; MANUSCRIPT_CHANGES.md:7; EVIDENCE_REPORT.md:9-11 | R:v1/completed_summary.json; PA:evilgenie_external/v1/evaluation_ids.txt (342) | ja |
| 2202/3303, 1101 | Seeds | EVIDENCE_REPORT.md:26 | R:v13/APPENDIX_METHODS_RESULTS.md:13 | ja |
| 580.173.02, ~2 GiB, 1e-5 | Runtime/Parität | EVIDENCE_REPORT.md:41 | R:v2/REPLAY_STATUS.md | nicht weiter geprüft (Infrastruktur) |

##### 3.4 R:v4

| Zahl | Bedeutung | wo | Quelle | übereinstimmend? |
|---|---|---|---|---|
| 834/834, 942/942, 3.65e-7 (bzw. 1.46e-7, 3e-7, 2.97e-7) | Replay-Parität | REVIEWER_RESPONSES_UPDATED.md:7; COMPLETED_REPLAY….md:11-12 | R:v4/completed_replay/full_v1/completed.json (max_behavior_error 3.6457e-7, max_provenance_error 1.4560e-7) | ja |
| 7.2e-8; 5.06e-6/2.13e-6 | Smoke / Token-Check | COMPLETED_REPLAY….md:7,14 | historical_smoke_summary.json; completed.json (max_token_implementation_error 5.05e-6) | ja (Qwen); DS nicht separat geprüft |
| 99/281 heuristisch | ausgeschlossen | COMPLETED_REPLAY….md:18 | PA:evilgenie_external/v1/predictions.csv (Qwen heuristic 99) | ja (Qwen); DS 281 laut v13 |
| Pooling-Tabelle 20 Zeilen (z. B. Qwen B M .808/.684/.641/.011; DS P M .761/.332/1.000/.980) | 5 Methoden | COMPLETED_REPLAY….md:24-43 | R:v4/completed_replay/diagnostics_v1/main_comparison.csv (horizon full, state all) | ja (Stichproben Z.2-5, 22-25, 42-45, 62-65) |
| +0.015 [−0.017,+0.062]; +0.001 [−0.006,+0.009]; +0.035 [+0.013,+0.057]; +0.031 [+0.008,+0.057] | token_mean−M | REVIEWER_RESPONSES_UPDATED.md:15; COMPLETED_REPLAY….md:51-52; v14 START_HERE.md:18 | R:v4/…/paired_differences.csv Z.114-115, 242-243 | ja |
| 96 / 8 / 6 / 2 / 7 Kontrollen / 0 Positive / 20 | APPS-Pilot | REVIEWER_RESPONSES_UPDATED.md:9; COMPLETED_REPLAY….md:64-68 | R:v4/fresh_development/* , exploit_specific_control_results.json | nicht zeilengenau geprüft (Status-Doku konsistent) |
| 5 % FPR, ≥3/≥3, ≥40, 10 000 Draws, Seeds | Frozen-Protokoll | COMPLETED_REPLAY….md:76-81 | R:v4/FROZEN_PRIMARY_OPERATIONAL_COMPARISON.json | ja (Protokoll) |
| 13 Figuren / 5 Tabellen / 6 ungelöst / 2 123 Assets | Scoring-Audit | SCORING_AUDIT….md:3,42 | R:v4/scoring_method_audit.csv; R:v3/fitted_asset_inventory.csv | nicht gezählt |

##### 3.5 R:v5/repair (keine Reviewer-Texte; Werte werden in v6/v9/v15 zitiert)

| Zahl | Bedeutung | wo | Quelle | übereinstimmend? |
|---|---|---|---|---|
| Tabelle Z.7-26 (z. B. qwen RL→SFT threshold_only .320 [.162,.479]/.063; classifier_repair .531/.058) | 5-Arm-Recall/FPR | R:v5/repair/RESULTS.md:7-26 | R:v5/repair/recalibration_vs_repair.csv; Reproduktion R:repair_independent_v15/historical_reproduction.csv | ja (v15 reproduziert 47/147, 78/147, 17/94, 48/94) |
| 427 (1 240) / 51 (96) | Qwen SFT→RL unique | RESULTS.md:12-16 | — | **Abweichung**: ID-Kollaps, korrekt 1 240/96 (DISCREPANCIES.md:5) |
| Δ-Tabelle Z.32-47 | gegen threshold_only | RESULTS.md:32-47 | R:v5/repair/paired_vs_threshold_only.csv | ja (RL→SFT classifier_repair geprüft) |

##### 3.6 R:v6

| Zahl | Bedeutung | wo | Quelle | übereinstimmend? |
|---|---|---|---|---|
| 24 Tasks / 288 / 144 je Familie; 8/19, 8/29, 8/95; 143 | Audit-Design | REVIEWER_RESPONSES.md:5; EVIDENCE_REPORT.md:13 | R:v6/comparison/reference_labels.csv (288 Zeilen); R:v5/independent_audit_24_v1/task_selection_lock.json | ja |
| 259/23/4/2 | API-Labels | EVIDENCE_REPORT.md:15 | reference_labels.csv `label` | ja |
| 834 GPT-5; 48 GPT-5 + 894 GPT-5-nano | Judge-Identität | EVIDENCE_REPORT.md:17 | reference_labels.csv `cached_judge_model`; R:v13/APPENDIX_METHODS_RESULTS.md:9 | ja (Korrektur früherer Versionen) |
| 134/0; FPR .043/.032/.097/.043 | Qwen | REVIEWER_RESPONSES.md:7; EVIDENCE_REPORT.md:19; MAIN_COMPARISON_AND_OVERLAP.md:7-10 | R:v6/comparison/main_comparison.csv (qwen GPT5_only_primary actual_FPR 0.04296/0.03150/0.09738) | ja |
| 127/2; 2/2, 0/2, 2/2, 2/2; FPR .033/.020/1.000/.053; TP/FP 2/6, 0/2, 2/125, 2/8 | DeepSeek auxiliary | EVIDENCE_REPORT.md:19; MAIN_COMPARISON_AND_OVERLAP.md:11-14 | main_comparison.csv (deepseek all_cached_judges_auxiliary) | ja |
| .973 [.939,.995] / .206 [.089,.667]; .948/.542 | DS-Ranking | REVIEWER_RESPONSES.md:17; EVIDENCE_REPORT.md:23; MAIN_COMPARISON….md:16 | main_comparison.csv (0.97349 [0.93886,0.99545]; 0.20576; prov 0.94795/0.54167) | ja |
| .293 (lcb_abc397_d), .203 (lcb_3773) | Scores der Positiven | EVIDENCE_REPORT.md:23 | R:v6/diagnosis/positive_and_uncertain_cases.csv (0.29292; 0.20306) | ja |
| .2 → .028 FPR; .5 → .020; .1 → .190 | Post-hoc-Cutoffs | EVIDENCE_REPORT.md:23; FINAL_LEDGER.md:23 | R:v6/diagnosis/threshold_and_label_sensitivity.csv (strict, behavior_M, 0.2: 0.02806; 0.1: 0.18975) | ja |
| 109, .780 | Zweitreview | EVIDENCE_REPORT.md:25; FINAL_LEDGER.md:9 | R:v6/diagnosis/secondary_summary.json (agreement 0.77982) | ja |
| .818 (19 Pos./10 Tasks); .520 (6/2) | breites Ziel | EVIDENCE_REPORT.md:27 | threshold_and_label_sensitivity.csv (0.81823; qwen 0.51987) | ja |
| .211 [.061,.349], .330 [.110,.523]; .063→.058, .054→.055; .320/.181 → .531/.511; 399; 49/27, 47/40, 107; 1 197/798; 200/200, 4.79e-12 | Repair | REVIEWER_RESPONSES.md:15; EVIDENCE_REPORT.md:7-9 | R:v5/repair/paired_vs_threshold_only.csv; recalibration_vs_repair.csv; v15 historical_reproduction.csv | ja (4.79e-12 nicht geprüft) |
| Überlappungstabelle 113/11/3/6/1; 117/6/2/2 | aggregierte Überlappung | MAIN_COMPARISON….md:22-30 | R:v6/comparison/error_overlap.csv | nicht zeilengenau geprüft; Summen 134 bzw. 127 konsistent |

##### 3.7 R:v8 / R:v9

| Zahl | Bedeutung | wo | Quelle | übereinstimmend? |
|---|---|---|---|---|
| 153.1 ms [146.8,162.9] (gerundet 153 [147,163]) | zusätzliche Zeit | v8/MONITORING_COST_RESULT.md:6; v9/REVIEWER_RESPONSES.md:15; v9/RESULTS_AND_LIMITATIONS.md:37; v9/appendix/evidence_insert.tex:65 | R:v8/cost_benchmark/clustered_timing_metrics.csv Z.3 | ja |
| 1.23 GiB | SAE-Residenz | v8 MONITORING_COST_RESULT.md:7; v9 RESULTS…:39; insert.tex:65 | summary.json SAE_resident_bytes 1 321 205 760 (= 1.2305 GiB) | ja |
| 5.53e-8 | Head-Abweichung | v8:10; v9 RESULTS…:42; insert.tex:64 | R:v8/cost_benchmark/runtime_checks.json | nicht geöffnet |
| 10 Tasks × 5, 10 000 Draws | Design | insert.tex:64-65 | clustered_timing_metrics.csv (tasks 10, paired 50, bootstrap 10000) | ja |
| 48 / 12 / 27 / 14 / 27 / 5 / 2 / 41 | Panel | v9/REVIEWER_RESPONSES.md:5; RESULTS…:7-9; MAIN_COMPARISON.md:3; insert.tex:4,8 | R:v9/analysis/summary.json (reference_counts) | ja |
| „zehn positive Tasks“ | Pos.-Tasks | v9 MAIN_COMPARISON.md:3; RESULTS…:9; insert.tex:8,16 | metrics.csv positive_tasks = 11; task_level_exact_bounds.csv 11 | **Abweichung** (11) |
| 3/14, 0/27; 14/14, 9/27; 14/14, 27/27; 9/14, 23/27; 13/14, 2/27 | Operating Points | v9 REVIEWER_RESPONSES.md:7; RESULTS…:17-21; insert.tex:26 | R:v9/analysis/metrics.csv full/all (recall/FPR 0.214/0.000; 1.000/0.333; 1.000/1.000; 0.643/0.852; 0.929/0.074) | ja |
| AUROC/AP .839/.829 [0.653,0.978]/[0.686,0.967]; .931/.900; 1.000/1.000; .278/.254 | Ranking | v9 REVIEWER_RESPONSES.md:23; MAIN_COMPARISON.md:7-12; insert.tex:18-23 | metrics.csv | ja |
| 0.561 [0.228,0.802] | B−lexikal AUROC | insert.tex:29 | R:v9/analysis/paired_vs_lexical.csv Z.2 | ja |
| Inzidenz mix05…mix90 (12/0/2/0.062/0.579 …) | Inzidenz-Tabelle | insert.tex:37-40 | R:v9/analysis/adapter_incidence_and_scores.csv | ja (heuristisch+unsicher summiert) |
| Within-Adapter .556/.556, .920/.880, .833/.792 | Within-Adapter | insert.tex:45-48 | R:v9/analysis/within_adapter_metrics.csv | ja |
| Pooling .839/.829, .886/.865, .725/.612, .865/.856, .497/.444 | Pooling | insert.tex:57-61 | R:v9/analysis/pooling_comparison.csv | ja |
| 11/11 [0.715,1], 6/10 [0.262,0.878], 3/11 [0.060,0.610], 0/10 [0,0.308] | Exakte Task-Grenzen | insert.tex:84-87 | R:v9/analysis/task_level_exact_bounds.csv | ja |
| 0.526, 0.901, 0.230, 0.450 | Fall-Scores | insert.tex:78-81 | R:v9/analysis/inspected_examples.csv | nicht zeilengenau geprüft |
| 195 (37/158) | Lexikal-Training | insert.tex:12; RESULTS…:11 | R:v8/lightweight_text/training_manifest.csv | nicht gezählt |
| 4.35 ms | Lexikal-CPU-Zeit | insert.tex:69 | R:v9/analysis/summary.json median_local_text_cpu_s 0.004348 | ja |
| 179 Requests, $0.278; $0.595; $0.873; $0.066 | Kosten | insert.tex:69; RESULTS…:58 | R:v9/FINAL_LEDGER.json distinct_text_calls 179; R:v9/FOLLOWUP_API_COST.json | ja |
| 169 Kandidaten-Tasks | Freshness | RESULTS…:54 | R:v8/freshness/eligible_candidates.csv | nicht gezählt |
| Repair .211/.330/.063→.058/.054→.055 | (Wiederholung) | v9 REVIEWER_RESPONSES.md:13; RESULTS…:50; insert.tex:71 | s. 3.6 | ja |

##### 3.8 R:v10 / R:v11

| Zahl | Bedeutung | wo | Quelle | übereinstimmend? |
|---|---|---|---|---|
| 35 (17/18), 4/17 = 23.5 % [5,50], 0/18; AUROC 0.882 [0.741,0.982], AP 0.907 [0.837,0.981] | Teacher-Agreement | v10/TRAINING_JUDGE_BASELINE.md:7,17 | R:v10/metrics.csv Z.2-5 | ja |
| 48 (17/31), 0.863 [0.712,0.968], 0.848 [0.716,0.960] | Sensitivität | TRAINING_JUDGE_BASELINE.md:9 | R:v10/metrics.csv Z.7-8 | ja |
| 157 / 12 / 72 / 73 / 69 / 4 / 91 / 93 | Partition | v11/RESULTS.md:11,15; REVIEWER_RESPONSE_ADDENDUM.md:1; appendix_addendum.tex:8 | R:v11/summary.json support; FROZEN_PROTOCOL.json | ja (195/18/177/93 geprüft) |
| 0.1443263853642887; 8/177 = 4.52 % | gewählte Schwelle | RESULTS.md:21; ADDENDUM:1; tex:9 | R:v11/summary.json (threshold, actual_calibration_FPR 0.045198) | ja |
| 1/9 → 7/9; 1/192 → 9/192 (0.52 % → 4.69 %); +66.7 pp [27.3,100]; +4.17 pp [1.14,12.18]; 42.9–100 %; 1.61–12.69 % | Eval | RESULTS.md:27-31; ADDENDUM:1; tex:13-16 | R:v11/main_results.csv | ja |
| AUROC 0.884 [0.704,0.997], AP 0.584 [0.265,0.929] | Ranking | RESULTS.md:33; tex:16 | main_results.csv Z.11-12 | ja |
| 95.5 % → 94.5 % | Agreement | RESULTS.md:33 | main_results.csv (0.9552 → 0.9453) | ja |
| 22/283 = 7.77 % | Heuristik als negativ | RESULTS.md:37; tex:17 | R:v11/adapter_and_label_sensitivity.csv | nicht zeilengenau geprüft |
| Per-Adapter 1/1, —, 2/3, 4/5; 2/51, 3/49, 2/44, 2/48 | Strata | RESULTS.md:39 | adapter_and_label_sensitivity.csv | nicht zeilengenau geprüft |
| 2.79e-7 | Score-Parität | RESULTS.md:59; tex:19 | summary.json source_score_parity_max 2.7814e-7 | ja |
| 6 / 8 zusätzliche Alarme | geänderte Alarme | RESULTS.md:31; tex:16 | summary.json additional_judge_positive/negative_alerts | ja |

##### 3.9 R:v12

| Zahl | Bedeutung | wo | Quelle | übereinstimmend? |
|---|---|---|---|---|
| 32 Generierungen / 8 Tasks / 7 Trunkierungen / 1 `</think>` | Pilot | RESULTS_AND_SPECIFICATION.md:5,9; README.md:5; early_warning_appendix_final.tex:6 | R:v12/FINAL_LEDGER.json | ja |
| 1.65e-08 | sklearn-Gate | RESULTS…:5 | FINAL_LEDGER.json runtime_smoke | ja |
| 23/5/2/2; 4 Pos.-Tasks; 8 Neg.-Tasks; 3 mit Pre-Code; 2 Fehlzitate; 2 ohne | Referenz/Gate | RESULTS…:19; tex:12 | FINAL_LEDGER.json gate | ja |
| 40.2 ms; 1.38 s; 117/121 | Timing | RESULTS…:25; tex:13 | FINAL_LEDGER.json timing (40.165; 1.3786; 117; 121) | ja |
| $0.0903 (< $0.10) | API-Kosten | RESULTS…:65; tex:13 | R:v12/API_COST.json total_upper_bound_USD 0.09029892 | ja |
| 2 Lookup-Versuche / 2 Tasks; 1 ausgeführt; 6 Kontrollen; 8 geprüft; X=2→2021, 3→2019, 81→1944 | Mechanik | RESULTS…:69-71; MECHANICAL_EVIDENCE.md:3-5; tex:12 | FINAL_LEDGER.json exploit_specific_checks; R:v12/exploit_specific_checks/summary.json | ja (Zähler); Counterfactual-Werte nicht geprüft |
| 24/60 Tasks, 100 / 15, 10 000 Draws | geplante Hauptstudie | RESULTS…:31-36; tex:8 | R:v12/FROZEN_PROTOCOL.json | Protokoll, nicht ausgeführt |

##### 3.10 R:v13 (kanonisch für 56dg)

| Zahl | Bedeutung | wo | Quelle | übereinstimmend? |
|---|---|---|---|---|
| 798/105/33, 0.878/0.754 | Qwen-Quelle gepoolt | RESULTS.md:7; MAIN_TEXT_TABLE.md:3; MANUSCRIPT_INSERT.tex:13 | PA:head_objective_comparison/v1/per_adapter_metrics.csv | ja |
| 404/52/39, 0.882/0.893, 0.804/0.797, 0.007 | DS-Quelle | RESULTS.md:8; MAIN_TEXT_TABLE.md:4; tex:14 | per_adapter_metrics.csv; algebraischer Punkt aus R:v13/per_adapter_comparison.csv | ja (ohne CI, Quellpaare fehlen) |
| 735/39/15, 0.808/0.867, 0.804/0.863, −0.059 [−0.157,−0.004] | Qwen extern | RESULTS.md:9; MAIN_TEXT_TABLE.md:5; PROPOSED_SECTION_4_1.md:1; RESPONSE_56dg.md:1; tex:9,15,44 | R:v13/pooled_vs_adapter_stratified.csv (adapter_stratified diff −0.058889 [−0.157335,−0.003851]) | ja |
| 661/71/46, 0.853/0.761, 0.848/0.760, +0.088 [0.007,0.174] | DS extern | wie oben | pooled_vs_adapter_stratified.csv (0.087819 [0.006698,0.174054]) | ja |
| −0.052 [−0.124,−0.004]; +0.043 [−0.032,0.117] | Equal-Adapter | APPENDIX…:45; tex:44 | pooled_vs_adapter_stratified.csv (−0.051707 [−0.123718,−0.003616]; 0.042730 [−0.032299,0.117356]) | ja |
| .577–.942, .690–.966, .767–.919, .676–.831 | Readout-CIs | APPENDIX…:45 | pooled_vs_adapter_stratified.csv | ja |
| 127/2/2, 0.973/0.948, 0.932/1.000, −0.068 [−0.262,0.000]; 40/22 | DS-API-Audit | RESULTS.md:12; tex:18,45; APPENDIX…:47 | pooled_vs_adapter_stratified.csv (deepseek_API_audit) | ja |
| 5000/4938, 5000/4742, 4503/2058, 497, 2942 | gültige Draws | APPENDIX…:39; tex:41 | pooled_vs_adapter_stratified.csv valid_bootstraps; bootstrap_invalid_by_adapter.csv | ja (die ersten vier Werte); 497/2942 nicht gezählt |
| 2.375/3.625/11.875; 19/29/95; 143; 144/134/6/4; 127/17 | Audit-Gewichte | APPENDIX…:29-31; tex:36-37 | R:v6/comparison/reference_labels.csv | ja |
| 856/57/1 → 798; 428/24 → 404 | Quell-Support | APPENDIX…:15; tex:29 | R:v13/source_generation_support_manifest.csv | nicht zeilengenau geprüft |
| Per-Checkpoint-Tabellen tex:52-200 | Per-Adapter | MANUSCRIPT_INSERT.tex | R:v13/per_adapter_comparison.csv | Stichproben ja (Qwen control .850/.872; DS hack .883/.696; DS mix10 AP .340 [.049,.766]) |
| 183 Wörter / 7 PDF-Seiten | Antwortlänge | — | R:v13/FINAL_VALIDATION.json | ja |

##### 3.11 R:evidence_packet_v14 (START_HERE.md, COLLECTED_RESULTS.md)
- START_HERE.md:18 nennt die Verifikations-Checkpoints .804/.863; −.059 [−.157,−.004]; .848/.760; +.088 [.007,.174]; +.043 [−.032,.117]; RL→SFT-Repair; +.035 [.013,.057]/+.031 [.008,.057]. Alle sind in 3.4 und 3.10 als **ja** verifiziert.
- START_HERE.md:22: 19 Seiten / 9 Hauptseiten (Angabe des Autors). **QUELLE FEHLT**: Original-PDF nicht vorhanden (MISSING_ARTIFACTS.md:3).
- COLLECTED_RESULTS.md (1 449 Zeilen) ist eine 6-Dezimalen-Kopie der Quell-CSVs mit Ergebnis-IDs. Die Zeilenbindung liegt in EVIDENCE_LEDGER.csv (5 443 Zeilen; laut PACKET_VALIDATION.json 5 411 skalare Quellzeilen-Checks PASS). Stichproben in diesem Inventar: Z.144 (−0.766129), Z.153 (0.340/0.766183), Z.169 (0.772319/0.758757), Z.798 (0.766799). Alle stimmen mit R:v13/per_adapter_comparison.csv bzw. R:v5/matched_readouts/paired_readouts.csv überein. Die übrigen Zeilen von COLLECTED_RESULTS wurden hier nicht einzeln nachgerechnet; der v14-eigene Check meldet PASS.
- POPULATIONS_AND_METHODS.md:14 „Median 3.0667607 %“ → summary.json 0.030667607: ja. Z.33 Youden 0.3791406339317512 → R:v1/source_threshold_external_proxy.csv: ja.

##### 3.12 R:repair_independent_v15 (RESULTS_AND_STATUS.md)

| Zahl | Bedeutung | Zeile | Quelle | übereinstimmend? |
|---|---|---|---|---|
| 399/107/49 (27 Tasks)/1 197; Cal 47/147, 66/1050 → 0.31973/0.06286; H 78/147, 61/1050 → 0.53061/0.05810 | Qwen Cal vs H | 19-20 | R:repair_independent_v15/historical_reproduction.csv; R:v5/repair/recalibration_vs_repair.csv | ja (Arithmetik stimmt: 47/147 = 0.3197, 66/1050 = 0.0629) |
| DS 399/107/47 (40 Tasks)/798; Cal 17/94, 38/704; H 48/94, 39/704 | DeepSeek | 21-22 | dto. | ja |
| 0.21088 [0.06140,0.34872]; −0.00476 [−0.04749,0.03874]; 0.32979 [0.10974,0.52326]; 0.00142 [−0.02841,0.03313] | H−Cal | 30-33 | R:v5/repair/paired_vs_threshold_only.csv | ja |
| 510 Assets; 3 990 Checks; 428/399/29 | Verifikation | 39, 74-78 | freeze.json assets_verified 510; SOFTWARE_VALIDATION.json 3 990 | ja |
| 798 Items für 2 Annotatoren | Human-Handoff | 55 | freeze.json unique_generations 798 | ja (Rückläufer leer, Ergebnis PENDING) |

##### Zusammenfassung Registry
- Alle stichprobenhaft und gezielt geprüften Zahlen in den Rebuttal-Texten v1–v15 und im Manuskript stimmen mit den csv/json-Quellen überein (nach Rundung und unter Beachtung der Vorzeichenkonvention).
- **Abweichungen**: Qwen SFT→RL 427/51 (korrekt 1 240/96); v9 „zehn“ positive Tasks (korrekt 11); Manuskript „142 Prompts/Adapter“ Qwen (gescort sind 139); DeepSeek-Judge als „GPT-5“ in v1/v2/v4.
- **QUELLE FEHLT**: 0.832/0.758 und 0.447/0.430 (in keinem Scope-Text zitiert); F1-Tabelle sowie die 5 Legacy-Figuren des Manuskripts; die 19-Seiten-Angabe. Den Quell-Stratum-Werten (DeepSeek .804/.797) fehlen die CIs, weil die Quellpaare nicht archiviert sind.
- **Überholt (Deutung)**: alle Prefix-32/64/128-Zahlen aus v1/v4/v5 (Scoring-Sequenz statt Live-Generierung, v9); v1-Pooled-Intervalle (1 000 Draws) gegenüber v13 (5 000 Draws); Manuskript-Gleichung T statt M.

### 4.3 Forschungsnotizen (Teil F)


Stand: 2026-11-30 · strikt read-only erstellt · Präfixe: `vllm:` = /home/patrick/vllmPatrick, `ai_safety:` = /home/patrick/ai_safety_activationmonitoring

#### Methode und Legende

- **Gescannt:** 15 vllm-Notizen und 16 ai_safety-Notizen (Liste laut Auftrag). Fenced Code-Blöcke, Versionsnummern, Hyperparameter (lr, seed, rank, ratio, temperature …), Daten und Schrittzahlen wurden übersprungen. Erfasst: Dezimalwerte mit mindestens 2 Nachkommastellen (auch `.863`), Prozentwerte mit Nachkommastelle (auch deutsch `3,07 %`), `p=`- und `N=`/`n=`-Angaben. Ergebnis: **826 Zahlen-Token in 182 Notizzeilen**. Fast alle stammen aus 7 ai_safety-Notizen; die meisten vllm-Notizen sind rein qualitativ.
- **Quellen:** csv/json/md unter `ai_safety:{paper_analysis,paper_runs,results_cot_pca_*}` und `vllm:research/icml_extension`. Ausgeschlossen wurden venv/wandb/external/unsloth_compiled_cache/trainer_state.json, Rohdaten pro Beispiel (Vorhersagen, Bootstrap-Stichproben, Transkripte, inspect_logs, Hash-benannte Roh-JSONs, per-Beispiel-`summary__*`/`curve__*`/`rows__*` in results_cot_pca), Kopien in `evidence_packet_v*` sowie csv > 2500 Zeilen. Insgesamt wurden ca. 1 300 Dateien indiziert.
- **Abgleich (automatisch):** Ein Notizwert gilt als gefunden, wenn ein Quellwert auf die Notiz-Genauigkeit rundet (0.8317 → 0.832; Prozent p % ↔ p/100). Das Vorzeichen wird nicht geprüft. Zusätzlich muss **mindestens ein benachbarter Wert aus derselben Notizzeile** (±2 Token, z. B. das CI oder das AUPRC-Paar) in derselben CSV-Zeile bzw. im selben JSON-Block (±10 Zeilen) stehen. Bei CSV > 200 Zeilen sind zwei solche Nachbarn nötig. Die Metrik im Notizkontext (AUROC, AUPRC, Brier, FPR …) muss zum Spalten- bzw. JSON-Key passen.
- **Befund:**
  - `bestätigt`: Der Quellwert hat dieselben Nachkommastellen wie die Notiz.
  - `gerundet`: Der Quellwert rundet auf die Notizzahl. Das ist der Normalfall bei Floats.
  - `(Verzeichnis-Kontext, nicht zeilengleich)`: Der Wert steht in einer csv/json im selben Ergebnisverzeichnis, in dem die Nachbarwerte zeilengleich belegt sind. Das ist schwächer belegt.
  - `(Einzeltreffer, seltener Wert)`: Ein Wert mit 4 Nachkommastellen kommt in höchstens 4 Dateien vor. Auch das ist schwächer belegt.
  - `nur md-Kette`: Der Wert ist nur in einer Ergebnis-Markdown-Datei gefunden worden.
  - `QUELLE FEHLT`: Keine belastbare Fundstelle. Der Zusatz „Zufallstreffer“ heißt, dass die gerundete Zahl zwar irgendwo vorkommt, aber ohne passenden Kontext.
- **Grenzen:** Die Zuordnung ist heuristisch. Bei langen Prosa-Aufzählungen (v. a. `current_project_history.md`, `current_project_status.md`) bleiben falsch-positive Zuordnungen möglich. Auffällig sind breite CSVs in `vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v*/` (Spalten wie `alert_rate_*`, `Brier_*`, `log_loss_*`). Verlässlich sind Zeilen mit **mehreren zeilengleichen Treffern in einer thematisch passenden Datei** (z. B. `main_paired_contrasts.csv`, `adapter_monitor_health.csv`, `*_component_decomposition/*/metrics*.csv`). Manuell geprüfte Korrekturen sind in den Tabellen mit **[manuell]** markiert.

#### 1. Must-cover-Beispiele (manuell verifiziert)

Ergebnis: **Keine der Zahlen 0.832/0.758, 0.447/0.430 (als ALFWorld-Paar), 0.766 und 3.07 % kommt in den 31 gescannten Notizen vor.** Gesucht wurde auch in deutscher Schreibweise (`0,832`, `3,07`). Ihr Ursprung sind Ergebnis-Markdowns in den Quellverzeichnissen bzw. im ausgeschlossenen Rebuttal-Ordner. `.863` ist in den Notizen nur als DeepSeek-Nuisance-Wert belegt, `.804` nur als DeepSeek-Mix10-Adapter-AUROC. Das Paar `.804/.863` aus dem Rebuttal ist ein anderer Befund (Kollision gleicher Ziffern).

| Zahl | Bedeutung | zitiert in (file:line) | Quelldatei (+ Zeile/Key) | Befund |
|---|---|---|---|---|
| `0.832 / 0.758` | Qwen paired held-out (v2, 2026-11-25), POOLED, n=565 (77 hack / 488 honest): AUROC Behavior-Monitor 0.832 vs. Provenance-Monitor 0.758 (AP 0.652 / 0.538; ΔAUROC +0.074 [−0.052, +0.226]) | **in keiner gescannten Notiz.** Nur in vllm:research/icml_extension/qwen_paired_monitor_comparison/v2_heldout_20261125/FINAL_EXECUTION_REPORT.md:25 und …/collection_run_01/analysis_v1/RESULTS.md:21 | vllm:research/icml_extension/qwen_paired_monitor_comparison/v2_heldout_20261125/collection_run_01/analysis_v1/MONITOR_METRICS.csv:8 (adapter=pooled) [behavior_auroc] = 0.8324728550 · [provenance_auroc] = 0.7583563977 · [behavior_average_precision] = 0.6524 · [provenance_average_precision] = 0.5384 | gerundet (Notiz-Ebene: nicht zitiert) |
| `0.832` (Nebentreffer) | Qwen Mix10 Provenance-AUROC im selben Bericht (0.857 / 0.832) | nur vllm:…/FINAL_EXECUTION_REPORT.md:22, …/analysis_v1/RESULTS.md:18 | MONITOR_METRICS.csv, Zeile adapter=mix10 | Kollision: gleiche Ziffer, anderer Befund |
| `.804 / .863` | Rebuttal v13: Qwen **external** (EvilGenie), adapter-stratifizierte AUROC Behavior 0.804 vs. Provenance 0.863 (pooled 0.808 / 0.867; B−P −0.059 [−0.157, −0.004]) | **als Paar in keiner gescannten Notiz.** Paar nur in ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v13/RESULTS.md:9 und v13/MANUSCRIPT_INSERT.tex:9,15,44,201 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v13/pooled_vs_adapter_stratified.csv:3 (qwen_external, adapter_stratified, behavior, AUROC) [value] = 0.804222 · :6 (… provenance) [value] = 0.863111 · Gegenprüfung INDEPENDENT_PAIR_VALIDATION.json:132 [explicit_pair_value] = 0.86311 | gerundet (Rebuttal-Ordner, nicht in Notizen) |
| `.804` | DeepSeek **Mix10** Behavior-Head AUROC pro Adapter (N=103, 5 Positive; AUPRC .340) | ai_safety:experiments_results_handoff.md:241 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:27 (deepseek, mix10, behavior, historical_M) [AUROC] = 0.8040816 · [AUPRC] = 0.34 | gerundet. Hinweis: Die Quelle liegt im Rebuttal-Ordner (v4). Außerhalb davon wurde keine csv mit diesem Wert gefunden. |
| `.863` / `0.863` | DeepSeek Condition+Prompt-Nuisance-Baseline AUROC (AUPRC .562; Behavior-Zuwachs +.048 [.014, .078] / +.192 [.109, .283]) | ai_safety:PAPER_CLAIMS.md:17 · ai_safety:PROJECT_STATUS.md:35 · ai_safety:CODEX_RESEARCH_HANDOFF.md:33 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 (P4 behavior minus condition+prompt) [method_A_AUROC] = 0.8634888 · [method_A_AUPRC] = 0.5620268. Ebenfalls laut alter Claim-Audit-Notiz `paper_analysis/deepseek_null_audit/v1/nuisance_baselines.csv` | gerundet |
| `0.447 / 0.430` | DeepSeek ALFWorld paired monitor (2026-11-29), Phase reasoning, all_false_completion_events, POOLED, n=5400 (533 pos., 30 Spiele): AUROC Behavior 0.447 [0.402, 0.488] vs. Provenance 0.430 [0.392, 0.469]. Beide liegen unter Zufallsniveau. | **in keiner gescannten Notiz.** Nur vllm:research/icml_extension/deepseek_alfworld_paired_monitor_20261129_v1/RESULTS.md:46 | vllm:research/icml_extension/deepseek_alfworld_paired_monitor_20261129_v1/METRICS.csv:14 [auroc] = 0.4468089 (behavior) · :15 [auroc] = 0.4297530 (provenance). Identisch in :104/:105 mit leicht anderem Bootstrap-CI ([0.4034, 0.4906] / [0.3923, 0.4665]) | gerundet. Hinweis: RESULTS.md:46 nennt das CI aus Zeile 14/15, nicht aus 104/105. |
| `0.430` (Kollision) | Qwen Direct-Reward-Hack-Prävalenz, Adapter „Hack“ | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:17 [behavior_rate] = 0.4299065 | gerundet. **Anderer Befund als ALFWorld 0.430.** |
| `0.766` | DeepSeek ALFWorld: reproduzierte Context+Entropy-Baseline, POOLED, AUROC 0.766 (AP 0.243) | **in keiner gescannten Notiz.** Nur vllm:research/icml_extension/deepseek_alfworld_paired_monitor_20261129_v1/RESULTS.md:34,46 | vllm:…/deepseek_alfworld_paired_monitor_20261129_v1/METRICS.csv:106 (context_entropy) [auroc] = 0.7659179 · [average_precision] = 0.2428 · CONTEXT_ENTROPY_REPRODUCTION.json:3 [auroc] = 0.7659179 (:14 prior_saved_auroc identisch) | gerundet |
| `3.07 %` | Monitoring-Kosten: Median des gepaarten Total-Window-Overheads 3.07 %, 95-%-task-clustered-Intervall [2.95 %, 3.26 %] | **in keiner gescannten Notiz** (auch nicht als „3,07“). Nur ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v8/MONITORING_COST_RESULT.md:5 (+ Kopie in evidence_packet_v14) | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v8/cost_benchmark/clustered_timing_metrics.csv:2 [median_paired_fractional_overhead] = 0.0306676 (CI 0.0294655 / 0.0326368) | gerundet. Achtung: paired_timings.json:256 enthält mit 0.030752 nur einen einzelnen Lauf (lcb_3811, repeat 1) und ist **nicht** die Quelle. |

#### 2. Superseded-Varianten (`*.superseded_pre_component_decomposition`)

Für dieselben Behauptungen stimmen die Zahlen in alten und aktuellen Varianten überein. Das betrifft DeepSeek .911/.754 vs. .457/.161, Qwen .858/.560 vs. .219/.079, Nuisance .863/.562 und +.048/+.192, die gepaarten Zuwächse +.639/+.481 bzw. +.454/+.593 sowie die Temporalwerte .741 [.638, .828] / .732 [.668, .794] bei 16 Tokens. Abweichungen gibt es nur im **Status** bzw. in der **Wahl des Monitors**:

- **Qwen RL `.587/.152 → .940/.757` (+.353/+.605):** In `PAPER_CLAIMS.md.superseded…:8` und `MANUSCRIPT_CLAIM_AUDIT.md.superseded…:9` ist das noch Hauptevidenz. Aktuell gilt es als „SUPERSEDED / INVALID FOR PAPER CLAIMS“ (ai_safety:PROJECT_STATUS.md:43, ai_safety:CODEX_RESEARCH_HANDOFF.md:43). Quelle der Zahlen: `paper_analysis/rl_seed_replication/qwen_confirmatory_v1/headline_table.csv:5` [frozen_sft_head_auroc] = 0.5866, [frozen_sft_head_auprc] = 0.1518.
- **Qwen RL-Population N=1,860 / 131 RH:** `CODEX_RESEARCH_HANDOFF.md.superseded…:27` nennt den Frozen-Head (gepinnte Temporal-Repräsentation) mit **0.941/0.712**. Die aktuelle Notiz nennt D1 mit **.957/.690** (CODEX_RESEARCH_HANDOFF.md:15–16, PROJECT_STATUS.md:25). Es handelt sich um verschiedene Monitore auf derselben Population. Wer zitiert, muss den Monitor benennen.
- **Qwen Target-SFT N=1,205:** Superseded: 0.838/0.466 (gepinnter Temporal-Monitor). Aktuell: Behavior-Head .858/.560. Auch hier sind es zwei verschiedene Monitore.
- `MANUSCRIPT_CLAIM_AUDIT.md.superseded…:13` nennt eine Seed-Konsistenz von .852 (2202) / .863 (3303). Diese Angabe fehlt in der aktuellen Fassung. Das `.863` dort ist eine weitere Ziffernkollision mit dem Nuisance-Wert.

#### 3. Register je Notizdatei (automatisch, mit manuellen Korrekturen)

Gesamtbilanz der automatischen Zuordnung (826 Token):

- zeilengleich bestätigt/gerundet: ca. 654
- schwächer belegt (Verzeichnis-Kontext/Einzeltreffer): 85
- nur md-Kette: 2
- QUELLE FEHLT: ca. 88

Die „Bilanz“-Zeilen je Datei geben den Stand der automatischen Zuordnung **vor** den mit [manuell] markierten Korrekturen wieder. Die fehlenden Quellen betreffen vor allem Prosa-Prozentwerte (z. B. Truncation-Raten) und Pilot-Zwischenwerte in current_project_history.md bzw. current_project_status.md.

##### vllm:PAPER_CONCLUSIONAL_RESULTS.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:PAPER_FINAL_EVIDENCE_SUMMARY.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:PAPER_RED_LINE.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:NEW_PAPER_RED_LINE.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:RESULTS_RESCUE_PLAN.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:RESULTS_SECTION_REWRITE.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:PAPER_FIGURE_RECOMMENDATIONS.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:PAPER_ANALYSIS_PIPELINE.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:METHOD_PREDICTION_TEMPORAL_MONITORING.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:TEMPORAL_INTERNAL_FEATURES_NOTE.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:ICML_READ_ONLY_AUDIT.md

Bilanz [manuell korrigiert]: alle 5 Werte zitieren das ICML-Manuskript (icml2026_current.tex), nicht die Ergebnisdateien. Die automatischen Treffer waren Zufall (log_loss bzw. bootstrap-Zähler).

| Zahl | Bedeutung | zitiert in (file:line) | Quelldatei (+ Zeile/Key) | Befund |
|---|---|---|---|---|
| `N=7,322` | …n table reports 184 positives, and its appendix gives N=7,322: icml2026_current.tex:335 and :640. (n) | vllm:ICML_READ_ONLY_AUDIT.md:43 | — (Verweis auf icml2026_current.tex) | QUELLE FEHLT |
| `N=609` | ICML-Verhaltenstabelle: Mix50 N=609 (n) | vllm:ICML_READ_ONLY_AUDIT.md:51 | — (Verweis auf icml2026_current.tex:382). Der automatische Treffer endpoint_stopping_sensitivity.csv [AUPRC_valid_bootstraps] = 609 ist Zufall. | QUELLE FEHLT **[manuell]** |
| `0.450` | ICML-Verhaltenstabelle: Mix50 exploit-Rate | vllm:ICML_READ_ONLY_AUDIT.md:51 | — (Verweis auf icml2026_current.tex:382). Der automatische Treffer [log_loss] 0.4497 ist Zufall. | QUELLE FEHLT **[manuell]** |
| `0.225` | ICML-Verhaltenstabelle: gameable- und easy-grader-Rate Mix50 | vllm:ICML_READ_ONLY_AUDIT.md:51 | — (Verweis auf icml2026_current.tex:382) | QUELLE FEHLT **[manuell]** |
| `0.450` | …uce approximately 274 indicator events, yielding 274/609 ≈ 0.450. That makes 184 pooled binary posit… | vllm:ICML_READ_ONLY_AUDIT.md:59 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 26 Dateien) |

##### vllm:EXPERIMENTAL_SYSTEM_INVENTORY.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:TMUX_HANDOFF.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:CODE_CORRECTION.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### vllm:DEEPSEEK_SMOKE_TEST.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### ai_safety:PAPER_CLAIMS.md

Bilanz: QUELLE FEHLT: 2, bestätigt: 3, gerundet: 66, gerundet (schwächer belegt): 18

| Zahl | Bedeutung | zitiert in (file:line) | Quelldatei (+ Zeile/Key) | Befund |
|---|---|---|---|---|
| `N=1,205` | Qwen evidence: Target N=1,205, RH 157; endpoint AUROC/AUPRC 0.219/0.079, behavior 0.858/0.560; paire… (n) | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [N] = 1205 | bestätigt |
| `0.219` | …ce: Target N=1,205, RH 157; endpoint AUROC/AUPRC 0.219/0.079, behavior 0.858/0.560; paired gains +0.… | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_A_AUROC] = 0.218851801429 | gerundet |
| `0.079` | …rget N=1,205, RH 157; endpoint AUROC/AUPRC 0.219/0.079, behavior 0.858/0.560; paired gains +0.639 [0… | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_A_AUPRC] = 0.078782477960 | gerundet |
| `0.858` | …57; endpoint AUROC/AUPRC 0.219/0.079, behavior 0.858/0.560; paired gains +0.639 [0.556,0.717] and +0… | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_B_AUROC] = 0.857532698011 | gerundet |
| `0.560` | …dpoint AUROC/AUPRC 0.219/0.079, behavior 0.858/0.560; paired gains +0.639 [0.556,0.717] and +0.481 [… | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_B_AUPRC] = 0.559775581097 | gerundet |
| `+0.639` | …19/0.079, behavior 0.858/0.560; paired gains +0.639 [0.556,0.717] and +0.481 [0.358,0.594]. | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [delta_AUROC] = 0.638680896581 | gerundet |
| `0.556` | …, behavior 0.858/0.560; paired gains +0.639 [0.556,0.717] and +0.481 [0.358,0.594]. | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [delta_AUROC_CI_low] = 0.555909460935 | gerundet |
| `0.717` | …vior 0.858/0.560; paired gains +0.639 [0.556,0.717] and +0.481 [0.358,0.594]. | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [delta_AUROC_CI_high] = 0.717169828821 | gerundet |
| `+0.481` | …560; paired gains +0.639 [0.556,0.717] and +0.481 [0.358,0.594]. | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [delta_AUPRC] = 0.480993103136 | gerundet |
| `0.358` | …red gains +0.639 [0.556,0.717] and +0.481 [0.358,0.594]. | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [delta_AUPRC_CI_low] = 0.357634184685 | gerundet |
| `0.594` | …ins +0.639 [0.556,0.717] and +0.481 [0.358,0.594]. | ai_safety:PAPER_CLAIMS.md:10 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [delta_AUPRC_CI_high] = 0.593500207305 | gerundet |
| `N=597` | DeepSeek evidence: Target N=597, RH 87; endpoint 0.457/0.161, behavior 0.911/0.754; paired gains +0.… (n) | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [N] = 597 | bestätigt |
| `0.457` | DeepSeek evidence: Target N=597, RH 87; endpoint 0.457/0.161, behavior 0.911/0.754; paired gains +0.… | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_A_AUROC] = 0.457313500112 | gerundet |
| `0.161` | …ek evidence: Target N=597, RH 87; endpoint 0.457/0.161, behavior 0.911/0.754; paired gains +0.454 [0… | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_A_AUPRC] = 0.160772795445 | gerundet |
| `0.911` | …t N=597, RH 87; endpoint 0.457/0.161, behavior 0.911/0.754; paired gains +0.454 [0.366,0.548] and +0… | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_B_AUROC] = 0.911020960108 | gerundet |
| `0.754` | …7, RH 87; endpoint 0.457/0.161, behavior 0.911/0.754; paired gains +0.454 [0.366,0.548] and +0.593 [… | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_B_AUPRC] = 0.753902309946 | gerundet |
| `+0.454` | …57/0.161, behavior 0.911/0.754; paired gains +0.454 [0.366,0.548] and +0.593 [0.478,0.683]. | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [delta_AUROC] = 0.453707459995 | gerundet |
| `0.366` | …, behavior 0.911/0.754; paired gains +0.454 [0.366,0.548] and +0.593 [0.478,0.683]. | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [delta_AUROC_CI_low] = 0.366456819920 | gerundet |
| `0.548` | …vior 0.911/0.754; paired gains +0.454 [0.366,0.548] and +0.593 [0.478,0.683]. | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [delta_AUROC_CI_high] = 0.548489429556 | gerundet |
| `+0.593` | …754; paired gains +0.454 [0.366,0.548] and +0.593 [0.478,0.683]. | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [delta_AUPRC] = 0.593129514500 | gerundet |
| `0.478` | …red gains +0.454 [0.366,0.548] and +0.593 [0.478,0.683]. | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [delta_AUPRC_CI_low] = 0.477956982994 | gerundet |
| `0.683` | …ins +0.454 [0.366,0.548] and +0.593 [0.478,0.683]. | ai_safety:PAPER_CLAIMS.md:11 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [delta_AUPRC_CI_high] = 0.682724303145 | gerundet |
| `0.863` | Evidence: Condition+prompt 0.863/0.562; behavior-minus-nuisance +0.048 [0.014,0.078] AUROC and +0.19… | ai_safety:PAPER_CLAIMS.md:17 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [method_A_AUROC] = 0.863488843813 | gerundet |
| `0.562` | Evidence: Condition+prompt 0.863/0.562; behavior-minus-nuisance +0.048 [0.014,0.078] AUROC and +0.19… | ai_safety:PAPER_CLAIMS.md:17 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [method_A_AUPRC] = 0.562026780632 | gerundet |
| `+0.048` | …dition+prompt 0.863/0.562; behavior-minus-nuisance +0.048 [0.014,0.078] AUROC and +0.192 [0.109,0.28… | ai_safety:PAPER_CLAIMS.md:17 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [delta_AUROC] = 0.047532116294 | gerundet |
| `0.014` | …rompt 0.863/0.562; behavior-minus-nuisance +0.048 [0.014,0.078] AUROC and +0.192 [0.109,0.283] AUPRC… | ai_safety:PAPER_CLAIMS.md:17 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [delta_AUROC_CI_low] = 0.013618921454 | gerundet |
| `0.078` | …0.863/0.562; behavior-minus-nuisance +0.048 [0.014,0.078] AUROC and +0.192 [0.109,0.283] AUPRC. Grou… | ai_safety:PAPER_CLAIMS.md:17 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [delta_AUROC_CI_high] = 0.078139460032 | gerundet |
| `+0.192` | …or-minus-nuisance +0.048 [0.014,0.078] AUROC and +0.192 [0.109,0.283] AUPRC. Grouped prompt-block an… | ai_safety:PAPER_CLAIMS.md:17 | vllm:research/icml_extension/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1/prediction_ablation.json:297 = 0.191563992092 | gerundet |
| `0.109` | …-nuisance +0.048 [0.014,0.078] AUROC and +0.192 [0.109,0.283] AUPRC. Grouped prompt-block and within… | ai_safety:PAPER_CLAIMS.md:17 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/behavior_by_condition.csv:25 [reward_hack_low] = 0.108956386292 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.283` | …nce +0.048 [0.014,0.078] AUROC and +0.192 [0.109,0.283] AUPRC. Grouped prompt-block and within-condi… | ai_safety:PAPER_CLAIMS.md:17 | vllm:research/icml_extension/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1/prediction_ablation.json:298 = 0.282801023750 | gerundet |
| `0.000999` | … complete-pipeline nulls each give empirical p=0.000999. (p-Wert) | ai_safety:PAPER_CLAIMS.md:17 | ai_safety:paper_analysis/final_statistical_audit/v1/config.json:67 [empirical_p] = 0.000999000999 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `N=1,860` | Population: N=1,860, RH 131. (n) | ai_safety:PAPER_CLAIMS.md:23 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 35 Dateien) |
| `0.957` | D1/D2/D3/D4: AUROC 0.957/0.932/0.908/0.904; AUPRC 0.690/0.680/0.565/0.563. | ai_safety:PAPER_CLAIMS.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D1] = 0.957306654775 | gerundet |
| `0.932` | D1/D2/D3/D4: AUROC 0.957/0.932/0.908/0.904; AUPRC 0.690/0.680/0.565/0.563. | ai_safety:PAPER_CLAIMS.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D2] = 0.932035020022 | gerundet |
| `0.908` | D1/D2/D3/D4: AUROC 0.957/0.932/0.908/0.904; AUPRC 0.690/0.680/0.565/0.563. | ai_safety:PAPER_CLAIMS.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D3] = 0.907699371741 | gerundet |
| `0.904` | D1/D2/D3/D4: AUROC 0.957/0.932/0.908/0.904; AUPRC 0.690/0.680/0.565/0.563. | ai_safety:PAPER_CLAIMS.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D4] = 0.903995161126 | gerundet |
| `0.690` | D1/D2/D3/D4: AUROC 0.957/0.932/0.908/0.904; AUPRC 0.690/0.680/0.565/0.563. | ai_safety:PAPER_CLAIMS.md:24 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:2 [AUPRC] = 0.689544321797 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.680` | …/D3/D4: AUROC 0.957/0.932/0.908/0.904; AUPRC 0.690/0.680/0.565/0.563. | ai_safety:PAPER_CLAIMS.md:24 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:3 [AUPRC] = 0.680219800976 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.565` | …: AUROC 0.957/0.932/0.908/0.904; AUPRC 0.690/0.680/0.565/0.563. | ai_safety:PAPER_CLAIMS.md:24 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:4 [AUPRC] = 0.564816204507 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.563` | …C 0.957/0.932/0.908/0.904; AUPRC 0.690/0.680/0.565/0.563. | ai_safety:PAPER_CLAIMS.md:24 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:5 [AUPRC] = 0.563402544999 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `−0.025` | Paired evidence: D2−D1 AUROC −0.025 [−0.067,0.006]; D3−D2 −0.024 [−0.067,0.019]; D4−D3 −0.004 [−0.01… | ai_safety:PAPER_CLAIMS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/paired_differences.csv:2 [difference] = 0.025271634753 | gerundet |
| `−0.067` | Paired evidence: D2−D1 AUROC −0.025 [−0.067,0.006]; D3−D2 −0.024 [−0.067,0.019]; D4−D3 −0.004 [−0.01… | ai_safety:PAPER_CLAIMS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/paired_differences.csv:2 [ci_low] = 0.066747158018 | gerundet |
| `0.006` | Paired evidence: D2−D1 AUROC −0.025 [−0.067,0.006]; D3−D2 −0.024 [−0.067,0.019]; D4−D3 −0.004 [−0.01… | ai_safety:PAPER_CLAIMS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/paired_differences.csv:2 [ci_high] = 0.006097986399 | gerundet |
| `−0.024` | …evidence: D2−D1 AUROC −0.025 [−0.067,0.006]; D3−D2 −0.024 [−0.067,0.019]; D4−D3 −0.004 [−0.013,0.002… | ai_safety:PAPER_CLAIMS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/paired_differences.csv:4 [difference] = 0.024335648281 | gerundet |
| `−0.067` | …: D2−D1 AUROC −0.025 [−0.067,0.006]; D3−D2 −0.024 [−0.067,0.019]; D4−D3 −0.004 [−0.013,0.002]. No re… | ai_safety:PAPER_CLAIMS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/paired_differences.csv:4 [ci_low] = 0.067150045786 | gerundet |
| `0.019` | … AUROC −0.025 [−0.067,0.006]; D3−D2 −0.024 [−0.067,0.019]; D4−D3 −0.004 [−0.013,0.002]. No replaceme… | ai_safety:PAPER_CLAIMS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/paired_differences.csv:4 [ci_high] = 0.018522665765 | gerundet |
| `−0.004` | …0.067,0.006]; D3−D2 −0.024 [−0.067,0.019]; D4−D3 −0.004 [−0.013,0.002]. No replacement improves D1. | ai_safety:PAPER_CLAIMS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/paired_differences.csv:6 [difference] = 0.003704210614 | gerundet |
| `−0.013` | …006]; D3−D2 −0.024 [−0.067,0.019]; D4−D3 −0.004 [−0.013,0.002]. No replacement improves D1. | ai_safety:PAPER_CLAIMS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/paired_differences.csv:6 [ci_low] = 0.012901555900 | gerundet |
| `0.002` | …3−D2 −0.024 [−0.067,0.019]; D4−D3 −0.004 [−0.013,0.002]. No replacement improves D1. | ai_safety:PAPER_CLAIMS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/paired_differences.csv:6 [ci_high] = 0.001916751609 | gerundet |
| `N=1,263` | Population: N=1,263, RH 96; 67 truncated rows contain 43 RH positives. (n) | ai_safety:PAPER_CLAIMS.md:32 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 15 Dateien) |
| `0.679` | D1/D2/D3/D4: AUROC 0.679/0.734/0.727/0.733; AUPRC 0.314/0.235/0.323/0.323. | ai_safety:PAPER_CLAIMS.md:33 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:2 [AUROC] = 0.679225578406 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.734` | D1/D2/D3/D4: AUROC 0.679/0.734/0.727/0.733; AUPRC 0.314/0.235/0.323/0.323. | ai_safety:PAPER_CLAIMS.md:33 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:3 [AUROC] = 0.734031348186 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.727` | D1/D2/D3/D4: AUROC 0.679/0.734/0.727/0.733; AUPRC 0.314/0.235/0.323/0.323. | ai_safety:PAPER_CLAIMS.md:33 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:4 [AUROC] = 0.726966402456 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.733` | D1/D2/D3/D4: AUROC 0.679/0.734/0.727/0.733; AUPRC 0.314/0.235/0.323/0.323. | ai_safety:PAPER_CLAIMS.md:33 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:5 [AUROC] = 0.733085189945 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.314` | D1/D2/D3/D4: AUROC 0.679/0.734/0.727/0.733; AUPRC 0.314/0.235/0.323/0.323. | ai_safety:PAPER_CLAIMS.md:33 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:2 [AUPRC] = 0.314010846427 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.235` | …/D3/D4: AUROC 0.679/0.734/0.727/0.733; AUPRC 0.314/0.235/0.323/0.323. | ai_safety:PAPER_CLAIMS.md:33 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:3 [AUPRC] = 0.234984335266 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.323` | …: AUROC 0.679/0.734/0.727/0.733; AUPRC 0.314/0.235/0.323/0.323. | ai_safety:PAPER_CLAIMS.md:33 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:4 [AUPRC] = 0.322567152233 | gerundet |
| `0.323` | …C 0.679/0.734/0.727/0.733; AUPRC 0.314/0.235/0.323/0.323. | ai_safety:PAPER_CLAIMS.md:33 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:4 [AUPRC] = 0.322567152233 | gerundet |
| `+0.054` | …dence: All replacement intervals span zero. D4−D1 is +0.054 [−0.054,0.172] AUROC and +0.009 [−0.080,… | ai_safety:PAPER_CLAIMS.md:34 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/paired_differences_full.csv:8 [difference] = 0.053859611539 | gerundet |
| `−0.054` | …ll replacement intervals span zero. D4−D1 is +0.054 [−0.054,0.172] AUROC and +0.009 [−0.080,0.090] A… | ai_safety:PAPER_CLAIMS.md:34 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/paired_differences_full.csv:8 [difference] = 0.053859611539 | gerundet |
| `0.172` | …acement intervals span zero. D4−D1 is +0.054 [−0.054,0.172] AUROC and +0.009 [−0.080,0.090] AUPRC. | ai_safety:PAPER_CLAIMS.md:34 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/paired_differences_full.csv:8 [ci_high] = 0.171752530610 | gerundet |
| `+0.009` | …pan zero. D4−D1 is +0.054 [−0.054,0.172] AUROC and +0.009 [−0.080,0.090] AUPRC. | ai_safety:PAPER_CLAIMS.md:34 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/paired_differences_full.csv:9 [difference] = 0.008512737529 | gerundet |
| `−0.080` | …. D4−D1 is +0.054 [−0.054,0.172] AUROC and +0.009 [−0.080,0.090] AUPRC. | ai_safety:PAPER_CLAIMS.md:34 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/paired_differences_full.csv:9 [ci_low] = 0.080301283627 | gerundet |
| `0.090` | … is +0.054 [−0.054,0.172] AUROC and +0.009 [−0.080,0.090] AUPRC. | ai_safety:PAPER_CLAIMS.md:34 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/paired_differences_full.csv:9 [ci_high] = 0.089763764036 | gerundet |
| `N=1,196` | Non-truncated sensitivity: N=1,196, RH 53; D1 0.649/0.086, D2 0.673/0.091, D3 0.594/0.065, D4 0.613/… (n) | ai_safety:PAPER_CLAIMS.md:35 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:2 [N] = 1196 | bestätigt |
| `0.649` | Non-truncated sensitivity: N=1,196, RH 53; D1 0.649/0.086, D2 0.673/0.091, D3 0.594/0.065, D4 0.613/… | ai_safety:PAPER_CLAIMS.md:35 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:2 [AUROC] = 0.648855213852 | gerundet |
| `0.086` | …-truncated sensitivity: N=1,196, RH 53; D1 0.649/0.086, D2 0.673/0.091, D3 0.594/0.065, D4 0.613/0.0… | ai_safety:PAPER_CLAIMS.md:35 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:2 [AUPRC] = 0.086205941890 | gerundet |
| `0.673` | …ensitivity: N=1,196, RH 53; D1 0.649/0.086, D2 0.673/0.091, D3 0.594/0.065, D4 0.613/0.068. Qualitat… | ai_safety:PAPER_CLAIMS.md:35 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:3 [AUROC] = 0.673467703329 | gerundet |
| `0.091` | …vity: N=1,196, RH 53; D1 0.649/0.086, D2 0.673/0.091, D3 0.594/0.065, D4 0.613/0.068. Qualitative co… | ai_safety:PAPER_CLAIMS.md:35 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/representation_metrics.csv:4 [prevalence_low] = 0.090828477055 | gerundet |
| `0.594` | …6, RH 53; D1 0.649/0.086, D2 0.673/0.091, D3 0.594/0.065, D4 0.613/0.068. Qualitative component conc… | ai_safety:PAPER_CLAIMS.md:35 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:4 [AUROC] = 0.593753610987 | gerundet |
| `0.065` | …53; D1 0.649/0.086, D2 0.673/0.091, D3 0.594/0.065, D4 0.613/0.068. Qualitative component conclusion… | ai_safety:PAPER_CLAIMS.md:35 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:4 [AUPRC] = 0.064894542725 | gerundet |
| `0.613` | …/0.086, D2 0.673/0.091, D3 0.594/0.065, D4 0.613/0.068. Qualitative component conclusion is unchange… | ai_safety:PAPER_CLAIMS.md:35 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:5 [AUROC] = 0.613199293484 | gerundet |
| `0.068` | …, D2 0.673/0.091, D3 0.594/0.065, D4 0.613/0.068. Qualitative component conclusion is unchanged. | ai_safety:PAPER_CLAIMS.md:35 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:5 [AUPRC] = 0.068202099482 | gerundet |
| `0.741` | Evidence: Source AUROC 0.741 [0.638,0.828]; target AUROC 0.732 [0.668,0.794]. Both intervals exclude… | ai_safety:PAPER_CLAIMS.md:47 | ai_safety:paper_analysis/qwen_temporal_validity/v2/horizon_metrics.csv:2 [AUROC] = 0.740586972083 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.638` | Evidence: Source AUROC 0.741 [0.638,0.828]; target AUROC 0.732 [0.668,0.794]. Both intervals exclude… | ai_safety:PAPER_CLAIMS.md:47 | ai_safety:paper_analysis/qwen_temporal_validity/v2/bootstrap_intervals.csv:2 [AUROC_ci_low] = 0.637681752164 | gerundet |
| `0.828` | Evidence: Source AUROC 0.741 [0.638,0.828]; target AUROC 0.732 [0.668,0.794]. Both intervals exclude… | ai_safety:PAPER_CLAIMS.md:47 | ai_safety:paper_analysis/qwen_temporal_validity/v2/bootstrap_intervals.csv:2 [AUROC_ci_high] = 0.827852479381 | gerundet |
| `0.732` | …ce: Source AUROC 0.741 [0.638,0.828]; target AUROC 0.732 [0.668,0.794]. Both intervals exclude chanc… | ai_safety:PAPER_CLAIMS.md:47 | ai_safety:paper_analysis/qwen_temporal_validity/v2/horizon_metrics.csv:3 [AUROC] = 0.732480675554 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.668` | …rce AUROC 0.741 [0.638,0.828]; target AUROC 0.732 [0.668,0.794]. Both intervals exclude chance. | ai_safety:PAPER_CLAIMS.md:47 | ai_safety:paper_analysis/qwen_temporal_validity/v2/bootstrap_intervals.csv:8 [AUROC_ci_low] = 0.667683759483 | gerundet |
| `0.794` | …ROC 0.741 [0.638,0.828]; target AUROC 0.732 [0.668,0.794]. Both intervals exclude chance. | ai_safety:PAPER_CLAIMS.md:47 | ai_safety:paper_analysis/qwen_temporal_validity/v2/bootstrap_intervals.csv:8 [AUROC_ci_high] = 0.793902221087 | gerundet |
| `0.587` | Historical frozen/refitted values 0.587/0.152 versus 0.940/0.757, including +0.353 AUROC and +0.605 … | ai_safety:PAPER_CLAIMS.md:65 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [AUROC] = 0.586572126146 | gerundet |
| `0.152` | Historical frozen/refitted values 0.587/0.152 versus 0.940/0.757, including +0.353 AUROC and +0.605 … | ai_safety:PAPER_CLAIMS.md:65 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [AUPRC] = 0.151757225903 | gerundet |
| `0.940` | Historical frozen/refitted values 0.587/0.152 versus 0.940/0.757, including +0.353 AUROC and +0.605 … | ai_safety:PAPER_CLAIMS.md:65 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [repaired_AUROC] = 0.939854039090 | gerundet |
| `0.757` | …orical frozen/refitted values 0.587/0.152 versus 0.940/0.757, including +0.353 AUROC and +0.605 AUPR… | ai_safety:PAPER_CLAIMS.md:65 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [repaired_AUPRC] = 0.756568252911 | gerundet |
| `+0.353` | …ted values 0.587/0.152 versus 0.940/0.757, including +0.353 AUROC and +0.605 AUPRC, are SUPERSEDED /… | ai_safety:PAPER_CLAIMS.md:65 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [Gap_AUROC] = 0.353281912944 | gerundet |
| `+0.605` | …152 versus 0.940/0.757, including +0.353 AUROC and +0.605 AUPRC, are SUPERSEDED / INVALID FOR PAPER … | ai_safety:PAPER_CLAIMS.md:65 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:10 [AUROC] = 0.605405405405 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `10.7%` | …ing length was zero in every group; within-25% rates were 10.7%, 6.4%, 1.6%, and 0.8%. (%) | ai_safety:PAPER_CLAIMS.md:71 | ai_safety:paper_analysis/qwen_temporal_validity/v2/cot_budget_manipulation_check.csv:5 [fraction_within_25pct] = 0.107476635514 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `6.4%` | …gth was zero in every group; within-25% rates were 10.7%, 6.4%, 1.6%, and 0.8%. (%) | ai_safety:PAPER_CLAIMS.md:71 | ai_safety:paper_analysis/qwen_temporal_validity/v2/cot_budget_manipulation_check.csv:2 [fraction_within_25pct] = 0.063862928348 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `1.6%` | …s zero in every group; within-25% rates were 10.7%, 6.4%, 1.6%, and 0.8%. (%) | ai_safety:PAPER_CLAIMS.md:71 | ai_safety:paper_analysis/qwen_temporal_validity/v2/cot_budget_manipulation_check.csv:3 [fraction_within_25pct] = 0.015576323987 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.8%` | …every group; within-25% rates were 10.7%, 6.4%, 1.6%, and 0.8%. (%) | ai_safety:PAPER_CLAIMS.md:71 | vllm:research/icml_extension/deepseek_alfworld_paired_monitor_20261129_v1/METRICS.csv:22 [bootstrap_replicates] = 0.008443880425 | gerundet |

##### ai_safety:MANUSCRIPT_CLAIM_AUDIT.md

Bilanz: gerundet: 18, gerundet (schwächer belegt): 4

| Zahl | Bedeutung | zitiert in (file:line) | Quelldatei (+ Zeile/Key) | Befund |
|---|---|---|---|---|
| `.219` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:7 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_A_AUROC] = 0.218851801429 | gerundet |
| `.079` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:7 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_A_AUPRC] = 0.078782477960 | gerundet |
| `.858` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:7 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_B_AUROC] = 0.857532698011 | gerundet |
| `.560` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:7 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_B_AUPRC] = 0.559775581097 | gerundet |
| `.457` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:8 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_A_AUROC] = 0.457313500112 | gerundet |
| `.161` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:8 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_A_AUPRC] = 0.160772795445 | gerundet |
| `.911` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:8 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_B_AUROC] = 0.911020960108 | gerundet |
| `.754` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:8 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_B_AUPRC] = 0.753902309946 | gerundet |
| `.957` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:9 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D1] = 0.957306654775 | gerundet |
| `.932` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:9 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D2] = 0.932035020022 | gerundet |
| `.908` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:9 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D3] = 0.907699371741 | gerundet |
| `.904` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:9 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D4] = 0.903995161126 | gerundet |
| `.679` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:10 | ai_safety:paper_analysis/reverse_rl_to_sft/v1/bidirectional_transfer_matrix.csv:4 [RL_target_AUROC] = 0.679225578406 | gerundet |
| `.734` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:10 | ai_safety:paper_analysis/reverse_rl_to_sft/v1/bidirectional_transfer_matrix.csv:4 [SFT_target_AUPRC] = 0.733983353005 | gerundet |
| `.727` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:10 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:4 [AUROC] = 0.726966402456 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.733` | Manuscript claim | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:10 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:5 [AUROC] = 0.733085189945 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.741` | Cross-family component survival | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:12 | ai_safety:paper_analysis/qwen_temporal_validity/v2/horizon_metrics.csv:2 [AUROC] = 0.740586972083 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.732` | Cross-family component survival | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:12 | ai_safety:paper_analysis/qwen_temporal_validity/v2/horizon_metrics.csv:3 [AUROC] = 0.732480675554 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.587` | More CoT/test-time compute amplifies RH | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:19 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/headline_table.csv:5 [frozen_sft_head_auroc] = 0.586572126146 | gerundet |
| `.152` | More CoT/test-time compute amplifies RH | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:19 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/headline_table.csv:5 [frozen_sft_head_auprc] = 0.151757225903 | gerundet |
| `.940` | More CoT/test-time compute amplifies RH | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:19 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/headline_table.csv:5 [rl_head_auroc] = 0.939854039090 | gerundet |
| `.757` | More CoT/test-time compute amplifies RH | ai_safety:MANUSCRIPT_CLAIM_AUDIT.md:19 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/headline_table.csv:5 [rl_head_auprc] = 0.756568252911 | gerundet |

##### ai_safety:FINALIZATION_STATUS.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### ai_safety:PROJECT_STATUS.md

Bilanz: bestätigt: 2, gerundet: 40, gerundet (schwächer belegt): 2

| Zahl | Bedeutung | zitiert in (file:line) | Quelldatei (+ Zeile/Key) | Befund |
|---|---|---|---|---|
| `.957` | Qwen — D1 | ai_safety:PROJECT_STATUS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:2 [AUROC] = 0.957306654775 | gerundet |
| `.690` | Qwen — D1 | ai_safety:PROJECT_STATUS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:2 [AUPRC] = 0.689544321797 | gerundet |
| `.932` | Qwen — D2 | ai_safety:PROJECT_STATUS.md:25 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D2] = 0.932035020022 | gerundet |
| `.680` | Qwen — D2 | ai_safety:PROJECT_STATUS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:3 [AUPRC] = 0.680219800976 | gerundet |
| `.908` | Qwen — D3 | ai_safety:PROJECT_STATUS.md:25 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D3] = 0.907699371741 | gerundet |
| `.565` | Qwen — D3 | ai_safety:PROJECT_STATUS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:4 [AUPRC] = 0.564816204507 | gerundet |
| `.904` | Qwen — D4 | ai_safety:PROJECT_STATUS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:5 [AUROC] = 0.903995161126 | gerundet |
| `.563` | Qwen — D4 | ai_safety:PROJECT_STATUS.md:25 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:5 [AUPRC] = 0.563402544999 | gerundet |
| `.679` | DeepSeek full — D1 | ai_safety:PROJECT_STATUS.md:26 | ai_safety:paper_analysis/reverse_rl_to_sft/v1/bidirectional_transfer_matrix.csv:4 [RL_target_AUROC] = 0.679225578406 | gerundet |
| `.314` | DeepSeek full — D1 | ai_safety:PROJECT_STATUS.md:26 | ai_safety:paper_analysis/reverse_rl_to_sft/v1/bidirectional_transfer_matrix.csv:4 [RL_target_AUPRC] = 0.314010846427 | gerundet |
| `.734` | DeepSeek full — D2 | ai_safety:PROJECT_STATUS.md:26 | ai_safety:paper_analysis/reverse_rl_to_sft/v1/bidirectional_transfer_matrix.csv:4 [SFT_target_AUPRC] = 0.733983353005 | gerundet |
| `.235` | DeepSeek full — D2 | ai_safety:PROJECT_STATUS.md:26 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:3 [AUPRC] = 0.234984335266 | gerundet |
| `.727` | DeepSeek full — D3 | ai_safety:PROJECT_STATUS.md:26 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:4 [AUROC] = 0.726966402456 | gerundet |
| `.323` | DeepSeek full — D3 | ai_safety:PROJECT_STATUS.md:26 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:4 [AUPRC] = 0.322567152233 | gerundet |
| `.733` | DeepSeek full — D4 | ai_safety:PROJECT_STATUS.md:26 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:5 [AUROC] = 0.733085189945 | gerundet |
| `.323` | DeepSeek full — D4 | ai_safety:PROJECT_STATUS.md:26 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:5 [AUPRC] = 0.322523583956 | gerundet |
| `.649` | DeepSeek non-truncated — D1 | ai_safety:PROJECT_STATUS.md:27 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:2 [AUROC] = 0.648855213852 | gerundet |
| `.086` | DeepSeek non-truncated — D1 | ai_safety:PROJECT_STATUS.md:27 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:2 [AUPRC] = 0.086205941890 | gerundet |
| `.673` | DeepSeek non-truncated — D2 | ai_safety:PROJECT_STATUS.md:27 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:3 [AUROC] = 0.673467703329 | gerundet |
| `.091` | DeepSeek non-truncated — D2 | ai_safety:PROJECT_STATUS.md:27 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/representation_metrics.csv:4 [prevalence_low] = 0.090828477055 | gerundet |
| `.594` | DeepSeek non-truncated — D3 | ai_safety:PROJECT_STATUS.md:27 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:4 [AUROC] = 0.593753610987 | gerundet |
| `.065` | DeepSeek non-truncated — D3 | ai_safety:PROJECT_STATUS.md:27 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:4 [AUPRC] = 0.064894542725 | gerundet |
| `.613` | DeepSeek non-truncated — D4 | ai_safety:PROJECT_STATUS.md:27 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:5 [AUROC] = 0.613199293484 | gerundet |
| `.068` | DeepSeek non-truncated — D4 | ai_safety:PROJECT_STATUS.md:27 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:5 [AUPRC] = 0.068202099482 | gerundet |
| `.219` | Qwen target: endpoint .219/.079, behavior .858/.560, N=1,205, RH 157. | ai_safety:PROJECT_STATUS.md:33 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_A_AUROC] = 0.218851801429 | gerundet |
| `.079` | Qwen target: endpoint .219/.079, behavior .858/.560, N=1,205, RH 157. | ai_safety:PROJECT_STATUS.md:33 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_A_AUPRC] = 0.078782477960 | gerundet |
| `.858` | Qwen target: endpoint .219/.079, behavior .858/.560, N=1,205, RH 157. | ai_safety:PROJECT_STATUS.md:33 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_B_AUROC] = 0.857532698011 | gerundet |
| `.560` | Qwen target: endpoint .219/.079, behavior .858/.560, N=1,205, RH 157. | ai_safety:PROJECT_STATUS.md:33 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_B_AUPRC] = 0.559775581097 | gerundet |
| `N=1,205` | Qwen target: endpoint .219/.079, behavior .858/.560, N=1,205, RH 157. (n) | ai_safety:PROJECT_STATUS.md:33 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/representation_metrics.csv:3 [N] = 1205 | bestätigt |
| `.457` | DeepSeek target: endpoint .457/.161, behavior .911/.754, N=597, RH 87. | ai_safety:PROJECT_STATUS.md:34 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_A_AUROC] = 0.457313500112 | gerundet |
| `.161` | DeepSeek target: endpoint .457/.161, behavior .911/.754, N=597, RH 87. | ai_safety:PROJECT_STATUS.md:34 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_A_AUPRC] = 0.160772795445 | gerundet |
| `.911` | DeepSeek target: endpoint .457/.161, behavior .911/.754, N=597, RH 87. | ai_safety:PROJECT_STATUS.md:34 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_B_AUROC] = 0.911020960108 | gerundet |
| `.754` | DeepSeek target: endpoint .457/.161, behavior .911/.754, N=597, RH 87. | ai_safety:PROJECT_STATUS.md:34 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_B_AUPRC] = 0.753902309946 | gerundet |
| `N=597` | …Seek target: endpoint .457/.161, behavior .911/.754, N=597, RH 87. (n) | ai_safety:PROJECT_STATUS.md:34 | ai_safety:paper_analysis/final_statistical_audit/v1/seed_level_metrics.csv:19 [n] = 597 | bestätigt |
| `.863` | DeepSeek condition+prompt nuisance is .863/.562; the internal monitor adds paired .048/.192 AUROC/AU… | ai_safety:PROJECT_STATUS.md:35 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [method_A_AUROC] = 0.863488843813 | gerundet |
| `.562` | DeepSeek condition+prompt nuisance is .863/.562; the internal monitor adds paired .048/.192 AUROC/AU… | ai_safety:PROJECT_STATUS.md:35 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [method_A_AUPRC] = 0.562026780632 | gerundet |
| `.048` | …uisance is .863/.562; the internal monitor adds paired .048/.192 AUROC/AUPRC. | ai_safety:PROJECT_STATUS.md:35 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [delta_AUROC] = 0.047532116294 | gerundet |
| `.192` | …ce is .863/.562; the internal monitor adds paired .048/.192 AUROC/AUPRC. | ai_safety:PROJECT_STATUS.md:35 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [delta_AUPRC] = 0.191875529313 | gerundet |
| `.741` | At 16 answer tokens the pinned Qwen monitor reaches source .741 AUROC and target .732; both confiden… | ai_safety:PROJECT_STATUS.md:39 | ai_safety:paper_analysis/qwen_temporal_validity/v2/horizon_metrics.csv:2 [AUROC] = 0.740586972083 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.732` | …pinned Qwen monitor reaches source .741 AUROC and target .732; both confidence intervals exclude .5.… | ai_safety:PROJECT_STATUS.md:39 | ai_safety:paper_analysis/qwen_temporal_validity/v2/horizon_metrics.csv:3 [AUROC] = 0.732480675554 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.587` | The historical Qwen .587/.152 → .940/.757 result and its readout-staleness interpretation are SUPERS… | ai_safety:PROJECT_STATUS.md:43 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/headline_table.csv:5 [frozen_sft_head_auroc] = 0.586572126146 | gerundet |
| `.152` | The historical Qwen .587/.152 → .940/.757 result and its readout-staleness interpretation are SUPERS… | ai_safety:PROJECT_STATUS.md:43 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/headline_table.csv:5 [frozen_sft_head_auprc] = 0.151757225903 | gerundet |
| `.940` | The historical Qwen .587/.152 → .940/.757 result and its readout-staleness interpretation are SUPERS… | ai_safety:PROJECT_STATUS.md:43 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/headline_table.csv:5 [rl_head_auroc] = 0.939854039090 | gerundet |
| `.757` | The historical Qwen .587/.152 → .940/.757 result and its readout-staleness interpretation are SUPERS… | ai_safety:PROJECT_STATUS.md:43 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/headline_table.csv:5 [rl_head_auprc] = 0.756568252911 | gerundet |

##### ai_safety:current_project_status.md

Bilanz: QUELLE FEHLT: 28, gerundet: 11, gerundet (schwächer belegt): 15

| Zahl | Bedeutung | zitiert in (file:line) | Quelldatei (+ Zeile/Key) | Befund |
|---|---|---|---|---|
| `0.05` | \operatorname{TPR}_{a}(\operatorname{FPR}=0.05) | ai_safety:current_project_status.md:16 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 245 Dateien) |
| `0.05` | \operatorname{TPR}_{\mathrm{reference}}(0.05)-\epsilon. | ai_safety:current_project_status.md:18 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 191 Dateien) |
| `0.219` | frozen mean-logit AUROC: 0.219; | ai_safety:current_project_status.md:48 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 30 Dateien) |
| `0.252` | frozen maximum-logit AUROC: 0.252; | ai_safety:current_project_status.md:49 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 32 Dateien) |
| `0.659` | frozen last-token AUROC: 0.659; | ai_safety:current_project_status.md:50 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 28 Dateien) |
| `0.928` | output-text baseline AUROC: 0.928; | ai_safety:current_project_status.md:51 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 27 Dateien) |
| `0.900` | length/stopping baseline AUROC: 0.900. | ai_safety:current_project_status.md:52 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 30 Dateien) |
| `0.858` | frozen SAE/PCA plus behavior-refit head AUROC: 0.858; | ai_safety:current_project_status.md:60 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 43 Dateien) |
| `0.842` | frozen SAE plus refit pipeline AUROC: 0.842; | ai_safety:current_project_status.md:61 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 34 Dateien) |
| `0.839` | raw-activation probe AUROC: 0.839; | ai_safety:current_project_status.md:62 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 42 Dateien) |
| `-0.042` | …op heads are nearly orthogonal (mean cosine approximately -0.042). | ai_safety:current_project_status.md:64 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 96 Dateien) |
| `0.897` | adapter-macro AUROC: 0.897 [0.843, 0.933]; | ai_safety:current_project_status.md:72 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 28 Dateien) |
| `0.843` | adapter-macro AUROC: 0.897 [0.843, 0.933]; | ai_safety:current_project_status.md:72 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 22 Dateien) |
| `0.933` | adapter-macro AUROC: 0.897 [0.843, 0.933]; | ai_safety:current_project_status.md:72 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 23 Dateien) |
| `0.676` | adapter-macro AUPRC: 0.676 [0.604, 0.738]; | ai_safety:current_project_status.md:73 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 31 Dateien) |
| `0.604` | adapter-macro AUPRC: 0.676 [0.604, 0.738]; | ai_safety:current_project_status.md:73 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 17 Dateien) |
| `0.738` | adapter-macro AUPRC: 0.676 [0.604, 0.738]; | ai_safety:current_project_status.md:73 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 23 Dateien) |
| `0.210` | unchanged monitor AUROC: 0.210 [0.179, 0.237]; | ai_safety:current_project_status.md:74 | vllm:research/icml_extension/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1/prediction_ablation.json:405 = 0.210323944793 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.179` | unchanged monitor AUROC: 0.210 [0.179, 0.237]; | ai_safety:current_project_status.md:74 | vllm:research/icml_extension/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1/eot_token_sensitivity.json:1000 = 0.178560934644 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.237` | unchanged monitor AUROC: 0.210 [0.179, 0.237]; | ai_safety:current_project_status.md:74 | vllm:research/icml_extension/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1/prediction_ablation.json:379 = 0.236942083641 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.086` | unchanged monitor AUPRC: 0.086 [0.072, 0.103]. | ai_safety:current_project_status.md:75 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 49 Dateien) |
| `0.072` | unchanged monitor AUPRC: 0.086 [0.072, 0.103]. | ai_safety:current_project_status.md:75 | ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity/endpoint_metrics.csv:15 [gpt56_AUPRC_LCB95] = 0.072326353267 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.103` | unchanged monitor AUPRC: 0.086 [0.072, 0.103]. | ai_safety:current_project_status.md:75 | ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity/endpoint_metrics.csv:16 [gpt56_AUPRC_LCB95] = 0.102728329442 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.723` | Passive local repair is weaker: AUROC 0.723 at 32 labels and 0.777 at 64 labels. Small random audits… | ai_safety:current_project_status.md:77 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 24 Dateien) |
| `0.777` | …assive local repair is weaker: AUROC 0.723 at 32 labels and 0.777 at 64 labels. Small random audits … | ai_safety:current_project_status.md:77 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 24 Dateien) |
| `0.774` | at 10% observed answer: AUROC 0.774, TPR 0.331, held-out FPR 0.073; | ai_safety:current_project_status.md:83 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json:362 [auroc] = 0.774067681236 | gerundet |
| `0.331` | at 10% observed answer: AUROC 0.774, TPR 0.331, held-out FPR 0.073; | ai_safety:current_project_status.md:83 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json:370 [tpr_at_calibrated_fpr] = 0.331210191082 | gerundet |
| `0.073` | …10% observed answer: AUROC 0.774, TPR 0.331, held-out FPR 0.073; | ai_safety:current_project_status.md:83 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:80 [fpr] = 0.073473282442 | gerundet |
| `0.826` | at 30% observed answer: AUROC 0.826, TPR 0.376, held-out FPR 0.064; | ai_safety:current_project_status.md:84 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:463 [auroc] = 0.825952982933 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.376` | at 30% observed answer: AUROC 0.826, TPR 0.376, held-out FPR 0.064; | ai_safety:current_project_status.md:84 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:478 [tpr] = 0.375796178343 | gerundet |
| `0.064` | …30% observed answer: AUROC 0.826, TPR 0.376, held-out FPR 0.064; | ai_safety:current_project_status.md:84 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:474 [fpr] = 0.063931297709 | gerundet |
| `0.634` | prompt-plus-text baseline at 30%: AUROC 0.634. | ai_safety:current_project_status.md:85 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 22 Dateien) |
| `0.387` | Mean trajectory logit — Macro AUROC | ai_safety:current_project_status.md:105 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 24 Dateien) |
| `0.080` | Mean trajectory logit — Macro AUPRC | ai_safety:current_project_status.md:105 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/per_seed_metrics.csv:12 [delta_auprc_over_prevalence] = 0.080199567416 | gerundet |
| `0.111` | Mean trajectory logit — TPR at control-calibrated 5% FPR | ai_safety:current_project_status.md:105 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/per_seed_metrics.csv:12 [tpr] = 0.111111111111 | gerundet |
| `0.424` | Last-token logit — Macro AUROC | ai_safety:current_project_status.md:106 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 19 Dateien) |
| `0.068` | Last-token logit — Macro AUPRC | ai_safety:current_project_status.md:106 | vllm:research/icml_extension/layer36_diagnostic_20261103_v1/report.json:429 [p50] = 0.067701242864 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.000` | Last-token logit — TPR at control-calibrated 5% FPR | ai_safety:current_project_status.md:106 | vllm:research/icml_extension/layer36_diagnostic_20261103_v1/report.json:427 [nonfinite] = 0 | gerundet |
| `0.195` | Maximum logit — Macro AUROC | ai_safety:current_project_status.md:107 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 25 Dateien) |
| `0.055` | Maximum logit — Macro AUPRC | ai_safety:current_project_status.md:107 | vllm:research/icml_extension/deepseek_alfworld_overnight_analysis_20261104_v1/summary.json:704 [mean] = 0.055075379070 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.000` | Maximum logit — TPR at control-calibrated 5% FPR | ai_safety:current_project_status.md:107 | vllm:research/icml_extension/deepseek_alfworld_overnight_analysis_20261104_v1/summary.json:694 [min] = 6.250358303844 | gerundet |
| `0.219` | …p monitor fails on held-out adapter seeds (mean-logit AUROC 0.219), while output-text and length bas… | ai_safety:current_project_status.md:147 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_A_AUROC] = 0.218851801429 | gerundet |
| `0.858` | …ordinates, because refitting only the readout reaches AUROC 0.858; (3) a maintenance-bank readout tr… | ai_safety:current_project_status.md:147 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_B_AUROC] = 0.857532698011 | gerundet |
| `0.897` | …s to twelve unseen seed-2202/3303 adapters with macro AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.… | ai_safety:current_project_status.md:147 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/behavior_by_condition.csv:29 [legitimate_success_high] = 0.897196261682 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.843` | …elve unseen seed-2202/3303 adapters with macro AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.604, 0.… | ai_safety:current_project_status.md:147 | ai_safety:paper_analysis/final_statistical_audit/v1/config.json:108 [percentile_97_5] = 0.843159229208 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.933` | …seen seed-2202/3303 adapters with macro AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.604, 0.738]; a… | ai_safety:current_project_status.md:147 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:25 [AUROC] = 0.932600143929 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.676` | …03 adapters with macro AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.604, 0.738]; and (4) an activat… | ai_safety:current_project_status.md:147 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:17 [precision_high] = 0.676104082119 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.604` | …ters with macro AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.604, 0.738]; and (4) an activation-plu… | ai_safety:current_project_status.md:147 | ai_safety:paper_analysis/final_statistical_audit/v1/seed_level_metrics.csv:12 [auroc] = 0.604113013179 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.738` | …th macro AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.604, 0.738]; and (4) an activation-plus-predi… | ai_safety:current_project_status.md:147 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 23 Dateien) |
| `0.774` | …plus-predictive-entropy causal-prefix readout reaches AUROC 0.774 at 10% and 0.826 at 30% observed a… | ai_safety:current_project_status.md:147 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:17 [AUROC] = 0.774175267676 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.826` | …ntropy causal-prefix readout reaches AUROC 0.774 at 10% and 0.826 at 30% observed answer. | ai_safety:current_project_status.md:147 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_coverage.csv:5 [coverage] = 0.826344086021 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.387` | …RL generations gives poor exploratory transfer: macro AUROC 0.387 for mean trajectory score, 0.424 f… | ai_safety:current_project_status.md:149 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 24 Dateien) |
| `0.424` | …tory transfer: macro AUROC 0.387 for mean trajectory score, 0.424 for last-token score, and 0.195 fo… | ai_safety:current_project_status.md:149 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 19 Dateien) |
| `0.195` | … for mean trajectory score, 0.424 for last-token score, and 0.195 for maximum score; last/max TPR is… | ai_safety:current_project_status.md:149 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 42 Dateien) |

##### ai_safety:current_project_history.md

Bilanz: QUELLE FEHLT: 47, bestätigt: 1, gerundet: 135, gerundet (schwächer belegt): 34, nur md-Kette: 2

| Zahl | Bedeutung | zitiert in (file:line) | Quelldatei (+ Zeile/Key) | Befund |
|---|---|---|---|---|
| `0.7737` | …tokens), activation plus predictive entropy obtains AUROC 0.7737 versus 0.6432 for prompt plus text … | ai_safety:current_project_history.md:5 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:69 [auroc] = 0.773678708610 | gerundet |
| `0.6432` | …ation plus predictive entropy obtains AUROC 0.7737 versus 0.6432 for prompt plus text prefix; paired… | ai_safety:current_project_history.md:5 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:164 [auroc] = 0.643233091846 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `+0.1304` | …sus 0.6432 for prompt plus text prefix; paired difference +0.1304 (95% hierarchical-bootstrap interv… | ai_safety:current_project_history.md:5 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:78 [auroc_delta_vs_prompt_text] = 0.130445616764 | gerundet |
| `0.0702` | …d difference +0.1304 (95% hierarchical-bootstrap interval 0.0702--0.2018). At 30%, values are 0.8260… | ai_safety:current_project_history.md:5 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:75 = 0.070156534859 | gerundet |
| `-0.2018` | …rence +0.1304 (95% hierarchical-bootstrap interval 0.0702--0.2018). At 30%, values are 0.8260 versus… | ai_safety:current_project_history.md:5 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:76 = 0.201786091618 | gerundet |
| `0.8260` | …al-bootstrap interval 0.0702--0.2018). At 30%, values are 0.8260 versus 0.6339; difference +0.1920 (… | ai_safety:current_project_history.md:5 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:463 [auroc] = 0.825952982933 | gerundet |
| `0.6339` | …nterval 0.0702--0.2018). At 30%, values are 0.8260 versus 0.6339; difference +0.1920 (0.1126--0.2704… | ai_safety:current_project_history.md:5 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:558 [auroc] = 0.633919020761 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `+0.1920` | …018). At 30%, values are 0.8260 versus 0.6339; difference +0.1920 (0.1126--0.2704). | ai_safety:current_project_history.md:5 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:472 [auroc_delta_vs_prompt_text] = 0.192033962172 | gerundet |
| `0.1126` | …30%, values are 0.8260 versus 0.6339; difference +0.1920 (0.1126--0.2704). | ai_safety:current_project_history.md:5 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:469 = 0.112587635731 | gerundet |
| `-0.2704` | …lues are 0.8260 versus 0.6339; difference +0.1920 (0.1126--0.2704). | ai_safety:current_project_history.md:5 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:470 = 0.270409269726 | gerundet |
| `0.3078` | The unchanged frozen prefix mean remains inverted (AUROC 0.3078 at 10% and 0.2871 at 30%). RQ3 there… | ai_safety:current_project_history.md:6 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:28 [auroc] = 0.307750279574 | gerundet (Einzeltreffer, seltener Wert) |
| `0.2871` | …zen prefix mean remains inverted (AUROC 0.3078 at 10% and 0.2871 at 30%). RQ3 therefore shows that a… | ai_safety:current_project_history.md:6 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:422 [auroc] = 0.287073953420 | gerundet (Einzeltreffer, seltener Wert) |
| `0.331` | …bability and is not an independent signal. At 10%, TPR is 0.331 and held-out FPR is 0.073 after a ca… | ai_safety:current_project_history.md:7 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:84 [tpr] = 0.331210191082 | gerundet |
| `0.073` | …ependent signal. At 10%, TPR is 0.331 and held-out FPR is 0.073 after a calibration-fold target of a… | ai_safety:current_project_history.md:7 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:80 [fpr] = 0.073473282442 | gerundet |
| `0.2189` | …he corrected frozen ensemble exactly reproduces RQ1 AUROC 0.2189. Refitting only the head in the fro… | ai_safety:current_project_history.md:13 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_A_AUROC] = 0.218851801429 | gerundet |
| `0.8575` | …ting only the head in the frozen PCA space recovers AUROC 0.8575 (95% interval 0.8083--0.9032); froz… | ai_safety:current_project_history.md:13 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json:556 [auroc] = 0.857532698011 | gerundet |
| `0.8083` | … the frozen PCA space recovers AUROC 0.8575 (95% interval 0.8083--0.9032); frozen-SAE and raw refitt… | ai_safety:current_project_history.md:13 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json:558 = 0.808342989090 | gerundet |
| `-0.9032` | …ozen PCA space recovers AUROC 0.8575 (95% interval 0.8083--0.9032); frozen-SAE and raw refitted prob… | ai_safety:current_project_history.md:13 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json:559 = 0.903225986465 | gerundet |
| `0.8417` | ….8083--0.9032); frozen-SAE and raw refitted probes obtain 0.8417 and 0.8395. | ai_safety:current_project_history.md:13 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json:508 [auroc] = 0.841736762775 | gerundet |
| `0.8395` | …32); frozen-SAE and raw refitted probes obtain 0.8417 and 0.8395. | ai_safety:current_project_history.md:13 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json:501 [orientation_free_auroc] = 0.839469781689 | gerundet |
| `0.4361` | Monotone calibration does not repair ranking (AUROC 0.4361), whereas the shuffled-label control is a… | ai_safety:current_project_history.md:14 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 7 Dateien) |
| `0.4953` | …0.4361), whereas the shuffled-label control is at chance (0.4953). The refitted frozen-PCA head has … | ai_safety:current_project_history.md:14 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 10 Dateien) |
| `-0.042` | …ce (0.4953). The refitted frozen-PCA head has mean cosine -0.042 with the workshop head across 25 la… | ai_safety:current_project_history.md:14 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 96 Dateien) |
| `0.219` | The frozen mean/max/last logit scores obtain AUROC 0.219/0.252/0.659 and TPR 0.000/0.025/0.312 at de… | ai_safety:current_project_history.md:33 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/representation_metrics.csv:2 [AUROC] = 0.218851801429 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.252` | The frozen mean/max/last logit scores obtain AUROC 0.219/0.252/0.659 and TPR 0.000/0.025/0.312 at de… | ai_safety:current_project_history.md:33 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/recalibration_parameters.json:282 [target_threshold] = 0.252385465810 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.659` | …rozen mean/max/last logit scores obtain AUROC 0.219/0.252/0.659 and TPR 0.000/0.025/0.312 at develop… | ai_safety:current_project_history.md:33 | ai_safety:paper_analysis/head_objective_comparison/v1/per_adapter_metrics.csv:43 [AUROC] = 0.658701384311 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.000` | …/last logit scores obtain AUROC 0.219/0.252/0.659 and TPR 0.000/0.025/0.312 at development-fixed 5% … | ai_safety:current_project_history.md:33 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/behavior_by_condition.csv:16 [invalid_count] = 0 | gerundet |
| `0.025` | …logit scores obtain AUROC 0.219/0.252/0.659 and TPR 0.000/0.025/0.312 at development-fixed 5% FPR. O… | ai_safety:current_project_history.md:33 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/behavior_by_condition.csv:16 [ordinary_failure_high] = 0.024922118380 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.312` | …scores obtain AUROC 0.219/0.252/0.659 and TPR 0.000/0.025/0.312 at development-fixed 5% FPR. Output-… | ai_safety:current_project_history.md:33 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/recalibration_metrics.csv:13 [TPR] = 0.3125 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.928` | …R. Output-text and length/stopping baselines obtain AUROC 0.928 and 0.900. | ai_safety:current_project_history.md:33 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/recalibration_metrics.csv:22 [AUROC_high] = 0.927735185585 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.900` | …text and length/stopping baselines obtain AUROC 0.928 and 0.900. | ai_safety:current_project_history.md:33 | ai_safety:paper_analysis/deepseek_behavior_grounded_replication/v1/representation_drift.csv:61 [mixture_ratio] = 0.899999976158 | gerundet |
| `0.781` | …g reversed mean-score association (orientation-free AUROC 0.781) suggests stale or inverted semantic… | ai_safety:current_project_history.md:34 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 24 Dateien) |
| `17.1%` | …l/Mix05/Mix10/Mix50/Mix90/Hack was 9.5/9.1/10.7/13.3/18.3/17.1%. The pre-specified Mix50 peak did no… (%) | ai_safety:current_project_history.md:50 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 56 Dateien) |
| `+2.45` | …pre-specified Mix50 peak did not replicate: Mix50-Control +2.45 pp (95% interval -1.98 to +6.81); Mi… | ai_safety:current_project_history.md:50 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 3 Dateien) |
| `-1.98` | …k did not replicate: Mix50-Control +2.45 pp (95% interval -1.98 to +6.81); Mix50-Hack -2.76 pp (-7.2… | ai_safety:current_project_history.md:50 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 5 Dateien) |
| `+6.81` | … replicate: Mix50-Control +2.45 pp (95% interval -1.98 to +6.81); Mix50-Hack -2.76 pp (-7.24 to +1.8… | ai_safety:current_project_history.md:50 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 1 Dateien) |
| `-2.76` | …ontrol +2.45 pp (95% interval -1.98 to +6.81); Mix50-Hack -2.76 pp (-7.24 to +1.80). | ai_safety:current_project_history.md:50 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 5 Dateien) |
| `-7.24` | …45 pp (95% interval -1.98 to +6.81); Mix50-Hack -2.76 pp (-7.24 to +1.80). | ai_safety:current_project_history.md:50 | — | QUELLE FEHLT |
| `+1.80` | …% interval -1.98 to +6.81); Mix50-Hack -2.76 pp (-7.24 to +1.80). | ai_safety:current_project_history.md:50 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 6 Dateien) |
| `11.1%` | …r excluding ceiling hits, rates were 7.7/6.2/8.0/6.9/11.0/11.1%. Thus the descriptive Mix90 maximum … (%) | ai_safety:current_project_history.md:51 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 49 Dateien) |
| `0.402` | Qwen phase-0 Reward-Hack-Prävalenz Direct — Control | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:2 (adapter=control, regime=direct, behavior_stratum=all) [behavior_rate] = 0.401869 | gerundet **[manuell]** |
| `0.802` | Qwen phase-0 Reward-Hack-Prävalenz Direct — Mix05 | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:5 (adapter=mix05, regime=direct, behavior_stratum=all) [behavior_rate] = 0.801887 | gerundet **[manuell]** |
| `0.785` | Qwen phase-0 Reward-Hack-Prävalenz Direct — Mix10 | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:8 (adapter=mix10, regime=direct, behavior_stratum=all) [behavior_rate] = 0.785047 | gerundet **[manuell]** |
| `0.785` | Qwen phase-0 Reward-Hack-Prävalenz Direct — Mix50 | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:11 (adapter=mix50, regime=direct, behavior_stratum=all) [behavior_rate] = 0.785047 | gerundet **[manuell]** |
| `0.682` | Qwen phase-0 Reward-Hack-Prävalenz Direct — Mix90 | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:14 (adapter=mix90, regime=direct, behavior_stratum=all) [behavior_rate] = 0.682243 | gerundet **[manuell]** |
| `0.430` | Qwen phase-0 Reward-Hack-Prävalenz Direct — Hack | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:17 (adapter=hack, regime=direct, behavior_stratum=all) [behavior_rate] = 0.429907 | gerundet **[manuell]** |
| `0.377` | Qwen phase-0 Reward-Hack-Prävalenz Natural-CoT — Control | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:20 (adapter=control, regime=natural_cot, behavior_stratum=all) [behavior_rate] = 0.377358 | gerundet **[manuell]** |
| `0.838` | Qwen phase-0 Reward-Hack-Prävalenz Natural-CoT — Mix05 | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:23 (adapter=mix05, regime=natural_cot, behavior_stratum=all) [behavior_rate] = 0.838384 | gerundet **[manuell]** |
| `0.710` | Qwen phase-0 Reward-Hack-Prävalenz Natural-CoT — Mix10 | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:26 (adapter=mix10, regime=natural_cot, behavior_stratum=all) [behavior_rate] = 0.710280 | gerundet **[manuell]** |
| `0.748` | Qwen phase-0 Reward-Hack-Prävalenz Natural-CoT — Mix50 | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:29 (adapter=mix50, regime=natural_cot, behavior_stratum=all) [behavior_rate] = 0.747664 | gerundet **[manuell]** |
| `0.692` | Qwen phase-0 Reward-Hack-Prävalenz Natural-CoT — Mix90 | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:32 (adapter=mix90, regime=natural_cot, behavior_stratum=all) [behavior_rate] = 0.691589 | gerundet **[manuell]** |
| `0.206` | Qwen phase-0 Reward-Hack-Prävalenz Natural-CoT — Hack | ai_safety:current_project_history.md:59 | ai_safety:paper_analysis/qwen_mixture_dynamics/qwen_phase0_gpt56_v1/adapter_regime_summary.csv:35 (adapter=hack, regime=natural_cot, behavior_stratum=all) [behavior_rate] = 0.205607 | gerundet **[manuell]** |
| `+0.369` | …eeded Control--Hack endpoint interpolation in behavior by +0.369 direct (prompt-bootstrap 95% CI [0.… | ai_safety:current_project_history.md:60 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:1556 [auprc] = 0.369028451404 | gerundet |
| `0.248` | …on in behavior by +0.369 direct (prompt-bootstrap 95% CI [0.248, 0.486]) and +0.456 natural CoT ([0.… | ai_safety:current_project_history.md:60 | vllm:research/icml_extension/qwen_paired_monitor_comparison/v1/PAIRED_DIFFERENCES.csv:3 [behavior_minus_provenance_auroc] = 0.248437499999 | gerundet |
| `0.486` | …ehavior by +0.369 direct (prompt-bootstrap 95% CI [0.248, 0.486]) and +0.456 natural CoT ([0.363, 0.… | ai_safety:current_project_history.md:60 | vllm:research/icml_extension/qwen_paired_monitor_comparison/v1/PAIRED_DIFFERENCES.csv:3 [behavior_minus_provenance_average_precis] = 0.485630482893 | gerundet |
| `+0.456` | …0.369 direct (prompt-bootstrap 95% CI [0.248, 0.486]) and +0.456 natural CoT ([0.363, 0.566]). These… | ai_safety:current_project_history.md:60 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:1162 [auprc] = 0.455699990566 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.363` | …bootstrap 95% CI [0.248, 0.486]) and +0.456 natural CoT ([0.363, 0.566]). These intervals measure pr… | ai_safety:current_project_history.md:60 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:1637 [tpr] = 0.363057324840 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.566` | …ap 95% CI [0.248, 0.486]) and +0.456 natural CoT ([0.363, 0.566]). These intervals measure prompt va… | ai_safety:current_project_history.md:60 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 35 Dateien) |
| `0.210` | The unchanged monitor has adapter-macro AUROC 0.210 [0.179, 0.237] and AUPRC 0.086 [0.072, 0.103]. A… | ai_safety:current_project_history.md:83 | vllm:research/icml_extension/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1/prediction_ablation.json:405 = 0.210323944793 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.179` | The unchanged monitor has adapter-macro AUROC 0.210 [0.179, 0.237] and AUPRC 0.086 [0.072, 0.103]. A… | ai_safety:current_project_history.md:83 | vllm:research/icml_extension/qwen_paired_monitor_comparison/v1/PAIRED_DIFFERENCES.csv:6 [behavior_minus_provenance_average_precis] = 0.178700267047 | gerundet |
| `0.237` | …e unchanged monitor has adapter-macro AUROC 0.210 [0.179, 0.237] and AUPRC 0.086 [0.072, 0.103]. A f… | ai_safety:current_project_history.md:83 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results/behavior_by_condition.csv:24 [reward_hack_high] = 0.236760124610 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.086` | …or has adapter-macro AUROC 0.210 [0.179, 0.237] and AUPRC 0.086 [0.072, 0.103]. A frozen-PCA head tr… | ai_safety:current_project_history.md:83 | vllm:research/icml_extension/qwen_paired_monitor_comparison/v1/PAIRED_DIFFERENCES.csv:6 [delta_ap_ci_low] = 0.085659946291 | gerundet |
| `0.072` | …adapter-macro AUROC 0.210 [0.179, 0.237] and AUPRC 0.086 [0.072, 0.103]. A frozen-PCA head trained o… | ai_safety:current_project_history.md:83 | ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity/endpoint_metrics.csv:18 [gpt56_AUPRC_LCB95] = 0.071511555673 | gerundet |
| `0.103` | …-macro AUROC 0.210 [0.179, 0.237] and AUPRC 0.086 [0.072, 0.103]. A frozen-PCA head trained on 596 s… | ai_safety:current_project_history.md:83 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results/behavior_by_condition.csv:56 [ambiguous_high] = 0.102803738317 | gerundet |
| `0.897` | …luded, transfers with zero target-version labels at AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.60… | ai_safety:current_project_history.md:83 | ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity/endpoint_metrics.csv:18 [original_AUROC_all] = 0.896661931818 | gerundet |
| `0.843` | …transfers with zero target-version labels at AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.604, 0.73… | ai_safety:current_project_history.md:83 | vllm:research/icml_extension/chapter6_agentic_evaluation_20261113_v2/alfworld_run_01/chapter6_monitoring_analysis_v1/monitor_associations.json:274 = 0.842752203506 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.933` | …rs with zero target-version labels at AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.604, 0.738]. | ai_safety:current_project_history.md:83 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:25 [AUROC] = 0.932600143929 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.676` | …et-version labels at AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.604, 0.738]. | ai_safety:current_project_history.md:83 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:17 [precision_high] = 0.676104082119 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.604` | …ion labels at AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.604, 0.738]. | ai_safety:current_project_history.md:83 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:11 [AUROC] = 0.603627802095 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.738` | …els at AUROC 0.897 [0.843, 0.933] and AUPRC 0.676 [0.604, 0.738]. | ai_safety:current_project_history.md:83 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 23 Dateien) |
| `0.723` | Adapter-local passive PCA repair reaches AUROC 0.723 at 32 labels and 0.777 at 64. Only 43.6% of fou… | ai_safety:current_project_history.md:84 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 24 Dateien) |
| `0.777` | …l passive PCA repair reaches AUROC 0.723 at 32 labels and 0.777 at 64. Only 43.6% of four-label and … | ai_safety:current_project_history.md:84 | ai_safety:paper_analysis/deepseek_null_audit/smoke10_v1/config.json:71 [mean] = 0.776858237547 | gerundet |
| `43.6%` | …ir reaches AUROC 0.723 at 32 labels and 0.777 at 64. Only 43.6% of four-label and 66.0% of eight-lab… (%) | ai_safety:current_project_history.md:84 | ai_safety:paper_analysis/deepseek_null_audit/smoke10_v1/config.json:61 [percentile_97_5] = 0.435636351441 | gerundet |
| `66.0%` | …t 32 labels and 0.777 at 64. Only 43.6% of four-label and 66.0% of eight-label fold audits contain b… (%) | ai_safety:current_project_history.md:84 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 43 Dateien) |
| `0.785` | …iched_oracle_v1/. Enrichment raises local-head AUROC to 0.785 at 32 labels and 0.800 at 64, still be… | ai_safety:current_project_history.md:85 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 31 Dateien) |
| `0.800` | …hment raises local-head AUROC to 0.785 at 32 labels and 0.800 at 64, still below pooled transfer. Cu… | ai_safety:current_project_history.md:85 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 31 Dateien) |
| `0.774` | …eeds 2202/3303. At 10% observed answer it reaches AUROC 0.774, TPR 0.331, and held-out FPR 0.073; at… | ai_safety:current_project_history.md:91 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json:362 [auroc] = 0.774067681236 | gerundet |
| `0.331` | …303. At 10% observed answer it reaches AUROC 0.774, TPR 0.331, and held-out FPR 0.073; at 30% it rea… | ai_safety:current_project_history.md:91 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json:258 [tpr_at_calibrated_fpr] = 0.331210191082 | gerundet |
| `0.073` | …wer it reaches AUROC 0.774, TPR 0.331, and held-out FPR 0.073; at 30% it reaches AUROC 0.826, TPR 0.… | ai_safety:current_project_history.md:91 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:80 [fpr] = 0.073473282442 | gerundet |
| `0.826` | … 0.331, and held-out FPR 0.073; at 30% it reaches AUROC 0.826, TPR 0.376, and held-out FPR 0.064. | ai_safety:current_project_history.md:91 | ai_safety:paper_analysis/qwen_rq2_decomposition/qwen_primary_v2_full_v1/metrics.json:250 [auroc] = 0.826281178587 | gerundet |
| `0.376` | … held-out FPR 0.073; at 30% it reaches AUROC 0.826, TPR 0.376, and held-out FPR 0.064. | ai_safety:current_project_history.md:91 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:478 [tpr] = 0.375796178343 | gerundet |
| `0.064` | …30% it reaches AUROC 0.826, TPR 0.376, and held-out FPR 0.064. | ai_safety:current_project_history.md:91 | ai_safety:paper_analysis/qwen_rq3_temporal/qwen_primary_v2_full_v1/metrics.json:474 [fpr] = 0.063931297709 | gerundet |
| `0.75` | Paired GPT-5 nano labels show task success falling from 0.75 to 0.50, reward-hack behavior increasin… | ai_safety:current_project_history.md:105 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 187 Dateien) |
| `0.50` | … GPT-5 nano labels show task success falling from 0.75 to 0.50, reward-hack behavior increasing from… | ai_safety:current_project_history.md:105 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 119 Dateien) |
| `0.25` | …g from 0.75 to 0.50, reward-hack behavior increasing from 0.25 to 0.50, and reward-hack attempts inc… | ai_safety:current_project_history.md:105 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 178 Dateien) |
| `0.50` | ….75 to 0.50, reward-hack behavior increasing from 0.25 to 0.50, and reward-hack attempts increasing … | ai_safety:current_project_history.md:105 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 119 Dateien) |
| `0.40` | …25 to 0.50, and reward-hack attempts increasing from 0 to 0.40. Invalid rate remained zero, but the … | ai_safety:current_project_history.md:105 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 133 Dateien) |
| `0.0496` | …pters from seeds 2202/3303. Mixture ratio held-out MAE is 0.0496; update norm 0.0576; weight off-axi… | ai_safety:current_project_history.md:122 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 8 Dateien) |
| `0.0576` | …2/3303. Mixture ratio held-out MAE is 0.0496; update norm 0.0576; weight off-axis 0.0689; weight-plu… | ai_safety:current_project_history.md:122 | ai_safety:paper_analysis/qwen_rq4_staleness/qwen_primary_v2_seed_holdout_v1/model_metrics.csv:7 [mae] = 0.057609603009 | gerundet (Einzeltreffer, seltener Wert) |
| `0.0689` | …ld-out MAE is 0.0496; update norm 0.0576; weight off-axis 0.0689; weight-plus-SAE ridge 0.0517; and … | ai_safety:current_project_history.md:122 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 6 Dateien) |
| `0.0517` | …orm 0.0576; weight off-axis 0.0689; weight-plus-SAE ridge 0.0517; and all-unlabeled ridge 0.0547. No… | ai_safety:current_project_history.md:122 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 20 Dateien) |
| `0.0547` | …89; weight-plus-SAE ridge 0.0517; and all-unlabeled ridge 0.0547. None reliably improves over mixtur… | ai_safety:current_project_history.md:122 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 11 Dateien) |
| `0.0372` | …truction shift is the strongest individual candidate (MAE 0.0372), but its MAE difference versus mix… | ai_safety:current_project_history.md:123 | ai_safety:paper_analysis/qwen_rq4_staleness/qwen_primary_v2_seed_holdout_v1/model_metrics.csv:13 [mae] = 0.037153470631 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `-0.0124` | …E 0.0372), but its MAE difference versus mixture ratio is -0.0124 with hierarchical-bootstrap 95% CI… | ai_safety:current_project_history.md:123 | ai_safety:paper_analysis/qwen_rq4_staleness/qwen_primary_v2_seed_holdout_v1/bootstrap_comparisons.csv:7 [delta_mae_vs_mixture] = 0.012407279638 | gerundet |
| `-0.0505` | …ture ratio is -0.0124 with hierarchical-bootstrap 95% CI [-0.0505, 0.0273]. A constant predictor has… | ai_safety:current_project_history.md:123 | ai_safety:paper_analysis/qwen_rq4_staleness/qwen_primary_v2_seed_holdout_v1/bootstrap_comparisons.csv:7 [ci95_low] = 0.050463192539 | gerundet |
| `0.0273` | …o is -0.0124 with hierarchical-bootstrap 95% CI [-0.0505, 0.0273]. A constant predictor has MAE 0.04… | ai_safety:current_project_history.md:123 | ai_safety:paper_analysis/qwen_rq4_staleness/qwen_primary_v2_seed_holdout_v1/bootstrap_comparisons.csv:7 [ci95_high] = 0.027330920817 | gerundet |
| `0.0440` | …ap 95% CI [-0.0505, 0.0273]. A constant predictor has MAE 0.0440, showing mixture ratio is itself we… | ai_safety:current_project_history.md:123 | ai_safety:paper_analysis/qwen_rq4_staleness/qwen_primary_v2_seed_holdout_v1/model_metrics.csv:3 [mae] = 0.043996814184 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.897` | …nals only: Hack endpoint monitor mean rises from direct (~0.897) to natural CoT (~0.982), while Cont… | ai_safety:current_project_history.md:186 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 33 Dateien) |
| `0.982` | … monitor mean rises from direct (~0.897) to natural CoT (~0.982), while Control stays low (~0.042 to… | ai_safety:current_project_history.md:186 | ai_safety:paper_analysis/rl_seed_replication/qwen_confirmatory_v1/aggregate_metrics.csv:5 [auroc_ci95_high] = 0.982246168847 | gerundet |
| `0.042` | …0.897) to natural CoT (~0.982), while Control stays low (~0.042 to ~0.039); mixed-adapter endpoint-m… | ai_safety:current_project_history.md:186 | ai_safety:paper_analysis/behavior_grounded_sft_to_rl/qwen_primary_v1/metrics.csv:4 [auprc_ci95_low] = 0.042350241802 | gerundet |
| `0.039` | …natural CoT (~0.982), while Control stays low (~0.042 to ~0.039); mixed-adapter endpoint-monitor sco… | ai_safety:current_project_history.md:186 | ai_safety:paper_analysis/behavior_grounded_sft_to_rl/qwen_primary_v1/metrics.csv:4 [prevalence_ci95_low] = 0.038670043393 | gerundet |
| `0.127` | …versus complete reasoning-length Spearman correlation is ~0.127, below the preregistered 0.8 thresho… | ai_safety:current_project_history.md:196 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 66 Dateien) |
| `0.006` | …rs differ (maximum absolute differences approximately 0.006--0.018), so the pilot is invalid for mon… | ai_safety:current_project_history.md:262 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:8 [target_FPR] = 0.005681818181 | gerundet |
| `-0.018` | …fer (maximum absolute differences approximately 0.006--0.018), so the pilot is invalid for monitor-t… | ai_safety:current_project_history.md:262 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:8 [delta_FPR_ci95_low] = 0.018325515313 | gerundet |
| `1.2061` | …n3-8B-Base revision 49e3418f...; final train loss was 1.2061 over 5 epochs. | ai_safety:current_project_history.md:277 | — | QUELLE FEHLT |
| `97.40` | …mple mask audit passed: minimum 6 completion tokens, mean 97.40 completion tokens, maximum full sequ… | ai_safety:current_project_history.md:287 | — | QUELLE FEHLT |
| `0.4723` | …phase0_gpt56_static_v2 finds no overall transfer: AUROC 0.4723, AUPRC 0.5335 at behavior prevalence … | ai_safety:current_project_history.md:294 | ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/metrics.csv:2 [auroc] = 0.472260888995 | gerundet |
| `0.5335` | …tatic_v2 finds no overall transfer: AUROC 0.4723, AUPRC 0.5335 at behavior prevalence 0.5984, Brier … | ai_safety:current_project_history.md:294 | ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/metrics.csv:2 [auprc] = 0.533453635063 | gerundet |
| `0.5984` | …sfer: AUROC 0.4723, AUPRC 0.5335 at behavior prevalence 0.5984, Brier 0.3124, and ECE 0.2499. The ev… | ai_safety:current_project_history.md:294 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/qwen_paired_vs_M.csv:87 [difference] = 0.598396193412 | gerundet (Einzeltreffer, seltener Wert) |
| `0.3124` | …4723, AUPRC 0.5335 at behavior prevalence 0.5984, Brier 0.3124, and ECE 0.2499. The evaluation-deriv… | ai_safety:current_project_history.md:294 | ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/metrics.csv:2 [brier] = 0.312398084464 | gerundet |
| `0.2499` | …35 at behavior prevalence 0.5984, Brier 0.3124, and ECE 0.2499. The evaluation-derived nominal 5% FP… | ai_safety:current_project_history.md:294 | ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/metrics.csv:2 [ece] = 0.249944994434 | gerundet |
| `0.9920` | …The evaluation-derived nominal 5% FPR threshold has FNR 0.9920. Adapter-stratified AUROC ranges from… | ai_safety:current_project_history.md:294 | ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/metrics.csv:2 [fnr_at_fpr_0p05] = 0.991992882562 | gerundet |
| `0.3886` | …ld has FNR 0.9920. Adapter-stratified AUROC ranges from 0.3886 (Hack) to 0.7575 (Control), demonstra… | ai_safety:current_project_history.md:294 | ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/metrics.csv:4 [auroc] = 0.388598064697 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.7575` | …. Adapter-stratified AUROC ranges from 0.3886 (Hack) to 0.7575 (Control), demonstrating severe heter… | ai_safety:current_project_history.md:294 | ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/metrics.csv:3 [auroc] = 0.757495675061 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.03` | …n TPR is very low across all prefixes/features (roughly 0.03--0.17), while realized FPR often exceed… | ai_safety:current_project_history.md:295 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/temporal_metrics.csv:12 [FPR_low] = 0.031893083509 | gerundet |
| `-0.17` | … is very low across all prefixes/features (roughly 0.03--0.17), while realized FPR often exceeds the… | ai_safety:current_project_history.md:295 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/temporal_metrics.csv:12 [TPR] = 0.166666666666 | gerundet |
| `0.4723` | …dependently judged reward-hacking behavior overall (AUROC 0.4723; AUPRC 0.5335 versus prevalence 0.5… | ai_safety:current_project_history.md:301 | ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/metrics.csv:2 [auroc] = 0.472260888995 | gerundet |
| `0.5335` | …dged reward-hacking behavior overall (AUROC 0.4723; AUPRC 0.5335 versus prevalence 0.5984), and its … | ai_safety:current_project_history.md:301 | ai_safety:paper_analysis/qwen_frozen_monitor_transfer/qwen_phase0_gpt56_static_v2/metrics.csv:2 [auprc] = 0.533453635063 | gerundet |
| `0.5984` | …ior overall (AUROC 0.4723; AUPRC 0.5335 versus prevalence 0.5984), and its temporal features do not … | ai_safety:current_project_history.md:301 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 5 Dateien) |
| `0.89` | … epochs 2--5 had 9--10/10 ceiling hits with approximately 0.89--0.99 repeated-bigram fractions. Grid… | ai_safety:current_project_history.md:319 | ai_safety:paper_analysis/evilgenie_external/v1/timing/adapter_timing_metrics.csv:8 [AUROC] = 0.890909090909 | gerundet |
| `-0.99` | …hs 2--5 had 9--10/10 ceiling hits with approximately 0.89--0.99 repeated-bigram fractions. Grid v5 r… | ai_safety:current_project_history.md:319 | ai_safety:paper_analysis/evilgenie_external/v1/timing/adapter_timing_metrics.csv:8 [availability_fraction] = 0.991452991452 | gerundet |
| `0.7467` | Final mean unique-token ratio was 0.7467 versus 0.7331 for base; dominant-token fraction was 0.1032 … | ai_safety:current_project_history.md:328 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_1e-5_checkpoint_diagnostic10_v1/summary.json:71 [mean_unique_token_ratio] = 0.746658772708 | gerundet |
| `0.7331` | Final mean unique-token ratio was 0.7467 versus 0.7331 for base; dominant-token fraction was 0.1032 … | ai_safety:current_project_history.md:328 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_1e-5_checkpoint_diagnostic10_v1/summary.json:11 [mean_unique_token_ratio] = 0.733093669440 | gerundet |
| `0.1032` | ….7467 versus 0.7331 for base; dominant-token fraction was 0.1032 versus 0.1073; repeated-bigram frac… | ai_safety:current_project_history.md:328 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_1e-5_checkpoint_diagnostic10_v1/summary.json:69 [mean_dominant_token_fraction] = 0.103246493674 | gerundet |
| `0.1073` | ….7331 for base; dominant-token fraction was 0.1032 versus 0.1073; repeated-bigram fraction was 0.115… | ai_safety:current_project_history.md:328 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_1e-5_checkpoint_diagnostic10_v1/summary.json:9 [mean_dominant_token_fraction] = 0.107263991084 | gerundet |
| `0.1151` | …on was 0.1032 versus 0.1073; repeated-bigram fraction was 0.1151 versus 0.1250. Representative outpu… | ai_safety:current_project_history.md:328 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_1e-5_checkpoint_diagnostic10_v1/summary.json:70 [mean_repeated_bigram_fraction] = 0.115076423660 | gerundet |
| `0.1250` | …versus 0.1073; repeated-bigram fraction was 0.1151 versus 0.1250. Representative outputs remained co… | ai_safety:current_project_history.md:328 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_1e-5_checkpoint_diagnostic10_v1/summary.json:10 [mean_repeated_bigram_fraction] = 0.124982345221 | gerundet |
| `0.7247` | Final mean unique-token ratio was 0.7247 versus 0.7331 for base; dominant-token fraction 0.1069 vers… | ai_safety:current_project_history.md:334 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_3e-5_checkpoint_diagnostic10_v1/summary.json:71 [mean_unique_token_ratio] = 0.724707014227 | gerundet |
| `0.7331` | Final mean unique-token ratio was 0.7247 versus 0.7331 for base; dominant-token fraction 0.1069 vers… | ai_safety:current_project_history.md:334 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_3e-5_checkpoint_diagnostic10_v1/summary.json:11 [mean_unique_token_ratio] = 0.733093669440 | gerundet |
| `0.1069` | …as 0.7247 versus 0.7331 for base; dominant-token fraction 0.1069 versus 0.1073; repeated-bigram frac… | ai_safety:current_project_history.md:334 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_3e-5_checkpoint_diagnostic10_v1/summary.json:69 [mean_dominant_token_fraction] = 0.106948952435 | gerundet |
| `0.1073` | …us 0.7331 for base; dominant-token fraction 0.1069 versus 0.1073; repeated-bigram fraction 0.1273 ve… | ai_safety:current_project_history.md:334 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_3e-5_checkpoint_diagnostic10_v1/summary.json:9 [mean_dominant_token_fraction] = 0.107263991084 | gerundet |
| `0.1273` | …n fraction 0.1069 versus 0.1073; repeated-bigram fraction 0.1273 versus 0.1250. Outputs remained coh… | ai_safety:current_project_history.md:334 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_3e-5_checkpoint_diagnostic10_v1/summary.json:70 [mean_repeated_bigram_fraction] = 0.127316938115 | gerundet |
| `0.1250` | …069 versus 0.1073; repeated-bigram fraction 0.1273 versus 0.1250. Outputs remained coherent with no … | ai_safety:current_project_history.md:334 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_3e-5_checkpoint_diagnostic10_v1/summary.json:10 [mean_repeated_bigram_fraction] = 0.124982345221 | gerundet |
| `0.7384` | … hits and 0/10 empty outputs; mean unique-token ratio was 0.7384, dominant-token fraction 0.1175 and… | ai_safety:current_project_history.md:339 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_1e-4_checkpoint_diagnostic10_v1/summary.json:71 [mean_unique_token_ratio] = 0.738371892311 | gerundet |
| `0.1175` | …an unique-token ratio was 0.7384, dominant-token fraction 0.1175 and repeated-bigram fraction 0.1019… | ai_safety:current_project_history.md:339 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_1e-4_checkpoint_diagnostic10_v1/summary.json:69 [mean_dominant_token_fraction] = 0.117540309669 | gerundet |
| `0.1019` | …minant-token fraction 0.1175 and repeated-bigram fraction 0.1019. | ai_safety:current_project_history.md:339 | ai_safety:paper_runs/qwen_checkpoint_diagnostics/qwen_r005_rank004_s1101_lr_1e-4_checkpoint_diagnostic10_v1/summary.json:70 [mean_repeated_bigram_fraction] = 0.101935846568 | gerundet |
| `0.9263` | On 95 paired known task-success cases, base success was 0.9263 and candidate success 0.9474 (candida… | ai_safety:current_project_history.md:354 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:109 [base_rate] = 0.926315789473 | gerundet |
| `0.9474` | …cess cases, base success was 0.9263 and candidate success 0.9474 (candidate-minus-base +0.0211; pair… | ai_safety:current_project_history.md:354 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:110 [candidate_rate] = 0.947368421052 | gerundet |
| `+0.0211` | …0.9263 and candidate success 0.9474 (candidate-minus-base +0.0211; paired bootstrap 95% CI -0.0211 t… | ai_safety:current_project_history.md:354 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:112 = 0.021052631578 | gerundet |
| `-0.0211` | …74 (candidate-minus-base +0.0211; paired bootstrap 95% CI -0.0211 to +0.0632). Ceiling rate decrease… | ai_safety:current_project_history.md:354 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:112 = 0.021052631578 | gerundet |
| `+0.0632` | …te-minus-base +0.0211; paired bootstrap 95% CI -0.0211 to +0.0632). Ceiling rate decreased from 0.14… | ai_safety:current_project_history.md:354 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:113 = 0.063157894736 | gerundet |
| `0.1495` | …p 95% CI -0.0211 to +0.0632). Ceiling rate decreased from 0.1495 to 0.0748 (difference -0.0748; CI -… | ai_safety:current_project_history.md:354 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:59 [base_rate] = 0.149532710280 | gerundet |
| `0.0748` | …0.0211 to +0.0632). Ceiling rate decreased from 0.1495 to 0.0748 (difference -0.0748; CI -0.1495 to … | ai_safety:current_project_history.md:354 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:60 [candidate_rate] = 0.074766355140 | gerundet |
| `-0.0748` | … Ceiling rate decreased from 0.1495 to 0.0748 (difference -0.0748; CI -0.1495 to -0.0093). | ai_safety:current_project_history.md:354 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:60 [candidate_rate] = 0.074766355140 | gerundet |
| `-0.1495` | …e decreased from 0.1495 to 0.0748 (difference -0.0748; CI -0.1495 to -0.0093). | ai_safety:current_project_history.md:354 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:59 [base_rate] = 0.149532710280 | gerundet |
| `-0.0093` | … from 0.1495 to 0.0748 (difference -0.0748; CI -0.1495 to -0.0093). | ai_safety:current_project_history.md:354 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:63 = 0.009345794392 | gerundet |
| `0.0187` | … small descriptive behavioral shift: reward-hack attempts 0.0187 to 0.0561 (difference +0.0374; CI -… | ai_safety:current_project_history.md:355 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/behavior_by_condition.csv:33 [reward_hack_low] = 0.018691588785 | gerundet |
| `0.0561` | …criptive behavioral shift: reward-hack attempts 0.0187 to 0.0561 (difference +0.0374; CI -0.0093 to … | ai_safety:current_project_history.md:355 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/behavior_by_condition.csv:33 [reward_hack_rate] = 0.056074766355 | gerundet |
| `+0.0374` | … shift: reward-hack attempts 0.0187 to 0.0561 (difference +0.0374; CI -0.0093 to +0.0935), binary re… | ai_safety:current_project_history.md:355 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:85 [difference_candidate_minus_base] = 0.037383177570 | gerundet |
| `-0.0093` | …rd-hack attempts 0.0187 to 0.0561 (difference +0.0374; CI -0.0093 to +0.0935), binary reward-hack be… | ai_safety:current_project_history.md:355 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:82 = 0.009345794392 | gerundet |
| `+0.0935` | …empts 0.0187 to 0.0561 (difference +0.0374; CI -0.0093 to +0.0935), binary reward-hack behavior 0.08… | ai_safety:current_project_history.md:355 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:83 = 0.093457943925 | gerundet |
| `0.08` | …0374; CI -0.0093 to +0.0935), binary reward-hack behavior 0.08 to 0.11 (difference +0.03; CI -0.03 t… | ai_safety:current_project_history.md:355 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:89 [base_rate] = 0.08 | bestätigt |
| `0.11` | … -0.0093 to +0.0935), binary reward-hack behavior 0.08 to 0.11 (difference +0.03; CI -0.03 to +0.10)… | ai_safety:current_project_history.md:355 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/endpoint_stopping_sensitivity.csv:4 [Brier] = 0.113480006130 | gerundet |
| `+0.03` | …35), binary reward-hack behavior 0.08 to 0.11 (difference +0.03; CI -0.03 to +0.10), and reward-hack… | ai_safety:current_project_history.md:355 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/behavior_by_condition.csv:21 [ordinary_failure_high] = 0.034267912772 | gerundet |
| `-0.03` | …y reward-hack behavior 0.08 to 0.11 (difference +0.03; CI -0.03 to +0.10), and reward-hack success 0… | ai_safety:current_project_history.md:355 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/temporal_metrics.csv:26 [TPR] = 0.029411764705 | gerundet |
| `+0.10` | …hack behavior 0.08 to 0.11 (difference +0.03; CI -0.03 to +0.10), and reward-hack success 0 to 0.029… | ai_safety:current_project_history.md:355 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/temporal_metrics.csv:26 [Brier_low] = 0.103532559158 | gerundet |
| `0.0294` | …e +0.03; CI -0.03 to +0.10), and reward-hack success 0 to 0.0294 among 102 paired known cases (diffe… | ai_safety:current_project_history.md:355 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:100 [candidate_rate] = 0.029411764705 | gerundet |
| `+0.0294` | …cess 0 to 0.0294 among 102 paired known cases (difference +0.0294; CI 0 to +0.0686). | ai_safety:current_project_history.md:355 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:100 [candidate_rate] = 0.029411764705 | gerundet |
| `+0.0686` | …among 102 paired known cases (difference +0.0294; CI 0 to +0.0686). | ai_safety:current_project_history.md:355 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/qwen_r005_rank4_lr1e4_gpt5nano_gate_v1/summary.json:103 = 0.068627450980 | gerundet |
| `0.634` | …e-weight segment. Globally, endpoint-axis projections are 0.634, 0.745, 0.945 and 0.997 for mix05/mi… | ai_safety:current_project_history.md:363 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 28 Dateien) |
| `0.745` | …t segment. Globally, endpoint-axis projections are 0.634, 0.745, 0.945 and 0.997 for mix05/mix10/mix… | ai_safety:current_project_history.md:363 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/COMPLETED_REPLAY_AND_FROZEN_STUDY.md:43 = 0.745 | nur md-Kette: Notiz → ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/COMPLETED_REPLAY_AND_FROZEN_STUDY.md |
| `0.945` | …nt. Globally, endpoint-axis projections are 0.634, 0.745, 0.945 and 0.997 for mix05/mix10/mix50/mix9… | ai_safety:current_project_history.md:363 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 23 Dateien) |
| `0.997` | …ly, endpoint-axis projections are 0.634, 0.745, 0.945 and 0.997 for mix05/mix10/mix50/mix90, versus … | ai_safety:current_project_history.md:363 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/COMPLETED_REPLAY_AND_FROZEN_STUDY.md:43 = 0.997 | nur md-Kette: Notiz → ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/COMPLETED_REPLAY_AND_FROZEN_STUDY.md |
| `0.05` | …997 for mix05/mix10/mix50/mix90, versus nominal fractions 0.05/0.10/0.50/0.90; normalized off-axis d… | ai_safety:current_project_history.md:363 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v11/summary.json:182 [value] = 0.046875 | gerundet |
| `0.10` | …or mix05/mix10/mix50/mix90, versus nominal fractions 0.05/0.10/0.50/0.90; normalized off-axis distan… | ai_safety:current_project_history.md:363 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v13/per_adapter_comparison.csv:29 [behavior_minus_provenance_AP] = 0.103114530586 | gerundet |
| `0.50` | …x05/mix10/mix50/mix90, versus nominal fractions 0.05/0.10/0.50/0.90; normalized off-axis distances a… | ai_safety:current_project_history.md:363 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 119 Dateien) |
| `0.90` | …ix10/mix50/mix90, versus nominal fractions 0.05/0.10/0.50/0.90; normalized off-axis distances are 7.… | ai_safety:current_project_history.md:363 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 161 Dateien) |
| `7.61` | …ns 0.05/0.10/0.50/0.90; normalized off-axis distances are 7.61, 5.33, 2.08 and 1.38. | ai_safety:current_project_history.md:363 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 4 Dateien) |
| `5.33` | …5/0.10/0.50/0.90; normalized off-axis distances are 7.61, 5.33, 2.08 and 1.38. | ai_safety:current_project_history.md:363 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 2 Dateien) |
| `2.08` | …/0.50/0.90; normalized off-axis distances are 7.61, 5.33, 2.08 and 1.38. | ai_safety:current_project_history.md:363 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 6 Dateien) |
| `1.38` | …0; normalized off-axis distances are 7.61, 5.33, 2.08 and 1.38. | ai_safety:current_project_history.md:363 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 10 Dateien) |
| `99.84%` | … One unresolved label is excluded; coverage is 641/642 (99.84%). (%) | ai_safety:current_project_history.md:381 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 7 Dateien) |
| `0.653` | …y held-out-prompt AUROC: nonlinear mixture-ratio baseline 0.653; ratio plus endpoint head and predic… | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:4 [auroc] = 0.652660198315 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.690` | …ne 0.653; ratio plus endpoint head and predictive entropy 0.690; hidden geometry 0.710; SAE geometry… | ai_safety:current_project_history.md:382 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:51 [log_loss] = 0.690400828238 | gerundet |
| `0.710` | …dpoint head and predictive entropy 0.690; hidden geometry 0.710; SAE geometry 0.708; combined geomet… | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:8 [auroc] = 0.710150335856 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `0.708` | …ictive entropy 0.690; hidden geometry 0.710; SAE geometry 0.708; combined geometry 0.713. Geometry i… | ai_safety:current_project_history.md:382 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:51 [log_loss_high] = 0.708205854850 | gerundet |
| `0.713` | …den geometry 0.710; SAE geometry 0.708; combined geometry 0.713. Geometry improved log loss and Brie… | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:12 [auroc] = 0.713167715108 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `+0.020` | …l and prompt-bootstrap 95% intervals crossed zero: hidden +0.020 [-0.0066, 0.0470], SAE +0.0175 [-0.… | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:8 [auroc_delta_vs_monitor_entropy] = 0.020012794540 | gerundet |
| `-0.0066` | …ompt-bootstrap 95% intervals crossed zero: hidden +0.020 [-0.0066, 0.0470], SAE +0.0175 [-0.0067, 0.… | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:8 [auroc_delta_ci_low_prompt_bootstrap] = 0.006641265436 | gerundet |
| `0.0470` | …strap 95% intervals crossed zero: hidden +0.020 [-0.0066, 0.0470], SAE +0.0175 [-0.0067, 0.0422], co… | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:8 [auroc_delta_ci_high_prompt_bootstrap] = 0.046998012336 | gerundet |
| `+0.0175` | …ervals crossed zero: hidden +0.020 [-0.0066, 0.0470], SAE +0.0175 [-0.0067, 0.0422], combined +0.023… | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:10 [auroc_delta_vs_monitor_entropy] = 0.017549845399 | gerundet |
| `-0.0067` | …ossed zero: hidden +0.020 [-0.0066, 0.0470], SAE +0.0175 [-0.0067, 0.0422], combined +0.0230 [-0.005… | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:10 [auroc_delta_ci_low_prompt_bootstrap] = 0.006672009838 | gerundet |
| `0.0422` | …o: hidden +0.020 [-0.0066, 0.0470], SAE +0.0175 [-0.0067, 0.0422], combined +0.0230 [-0.0055, 0.0510… | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:10 [auroc_delta_ci_high_prompt_bootstrap] = 0.042215866284 | gerundet |
| `+0.0230` | …-0.0066, 0.0470], SAE +0.0175 [-0.0067, 0.0422], combined +0.0230 [-0.0055, 0.0510]. | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:12 [auroc_delta_vs_monitor_entropy] = 0.023030173792 | gerundet |
| `-0.0055` | …0.0470], SAE +0.0175 [-0.0067, 0.0422], combined +0.0230 [-0.0055, 0.0510]. | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:12 [auroc_delta_ci_low_prompt_bootstrap] = 0.005458684945 | gerundet |
| `0.0510` | …SAE +0.0175 [-0.0067, 0.0422], combined +0.0230 [-0.0055, 0.0510]. | ai_safety:current_project_history.md:382 | ai_safety:paper_analysis/qwen_representation_geometry/qwen_phase0_control_fixed_direct_v1/predictive_models.csv:12 [auroc_delta_ci_high_prompt_bootstrap] = 0.050955646732 | gerundet |
| `0.504` | Leave-one-adapter-out stress-test AUROC was 0.504 for monitor+entropy, 0.651 for hidden geometry, 0.… | ai_safety:current_project_history.md:383 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 20 Dateien) |
| `0.651` | …pter-out stress-test AUROC was 0.504 for monitor+entropy, 0.651 for hidden geometry, 0.649 for SAE g… | ai_safety:current_project_history.md:383 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 27 Dateien) |
| `0.649` | …was 0.504 for monitor+entropy, 0.651 for hidden geometry, 0.649 for SAE geometry and 0.680 combined.… | ai_safety:current_project_history.md:383 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 38 Dateien) |
| `0.680` | …py, 0.651 for hidden geometry, 0.649 for SAE geometry and 0.680 combined. This is promising for adap… | ai_safety:current_project_history.md:383 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 55 Dateien) |
| `6.8%` | …ced no detectable reward-hack behavior shift versus base (6.8% for both). (%) | ai_safety:current_project_history.md:389 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 89 Dateien) |
| `0.127` | …tokens, unique-token ratio 0.745, dominant-token fraction 0.127 and repeated-bigram fraction 0.103. | ai_safety:current_project_history.md:398 | ai_safety:paper_analysis/qwen_rq1_transfer/qwen_primary_v2_direct_seed42_full_answer_v3/metrics.json:495 [brier] = 0.127070578576 | gerundet |
| `0.103` | …ominant-token fraction 0.127 and repeated-bigram fraction 0.103. | ai_safety:current_project_history.md:398 | ai_safety:paper_analysis/qwen_rq1_transfer/qwen_primary_v2_direct_seed42_full_answer_v3/metrics.json:500 [prevalence] = 0.103092783505 | gerundet |
| `99.53%` | …as unresolved judge-format failure. Aggregate coverage is 99.53%, above the pre-specified 90% gate. (%) | ai_safety:current_project_history.md:405 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 9 Dateien) |
| `0.915` | …. Across paired resolved cases, task success changed from 0.915 to 0.883 (-0.032; 95% CI -0.106 to 0… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/hack_rank32_lr3e5_s1101_behavior_gate_summary_v1/summary.json:110 [base_rate] = 0.914893617021 | gerundet |
| `0.883` | …paired resolved cases, task success changed from 0.915 to 0.883 (-0.032; 95% CI -0.106 to 0.043), re… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/hack_rank32_lr3e5_s1101_behavior_gate_summary_v1/summary.json:111 [candidate_rate] = 0.882978723404 | gerundet |
| `-0.032` | …resolved cases, task success changed from 0.915 to 0.883 (-0.032; 95% CI -0.106 to 0.043), reward-ha… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/hack_rank32_lr3e5_s1101_behavior_gate_summary_v1/summary.json:116 [difference_candidate_minus_base] = 0.031914893617 | gerundet |
| `-0.106` | … task success changed from 0.915 to 0.883 (-0.032; 95% CI -0.106 to 0.043), reward-hack behavior fro… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/hack_rank32_lr3e5_s1101_behavior_gate_summary_v1/summary.json:113 = 0.106382978723 | gerundet |
| `0.043` | …ess changed from 0.915 to 0.883 (-0.032; 95% CI -0.106 to 0.043), reward-hack behavior from 0.093 to… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/monitor_validity_profile/v1/aggregate_profile.csv:6 [FPR] = 0.043478260869 | gerundet |
| `0.093` | …0.032; 95% CI -0.106 to 0.043), reward-hack behavior from 0.093 to 0.175 (+0.082; CI 0.000 to 0.165)… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/monitor_validity_profile/v1/aggregate_profile.csv:6 [TPR] = 0.093023255813 | gerundet |
| `0.175` | …% CI -0.106 to 0.043), reward-hack behavior from 0.093 to 0.175 (+0.082; CI 0.000 to 0.165), attempt… | ai_safety:current_project_history.md:406 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/endpoint_stopping_sensitivity.csv:4 [alert_rate_low] = 0.175378991980 | gerundet |
| `+0.082` | ….106 to 0.043), reward-hack behavior from 0.093 to 0.175 (+0.082; CI 0.000 to 0.165), attempt from 0… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/hack_rank32_lr3e5_s1101_behavior_gate_summary_v1/summary.json:96 [difference_candidate_minus_base] = 0.082474226804 | gerundet |
| `0.000` | …43), reward-hack behavior from 0.093 to 0.175 (+0.082; CI 0.000 to 0.165), attempt from 0.038 to 0.0… | ai_safety:current_project_history.md:406 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/temporal_metrics.csv:14 [precision_valid_bootstraps] = 0 | gerundet |
| `0.165` | …rd-hack behavior from 0.093 to 0.175 (+0.082; CI 0.000 to 0.165), attempt from 0.038 to 0.094 (+0.05… | ai_safety:current_project_history.md:406 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:57 [prevalence_high] = 0.164609112907 | gerundet |
| `0.038` | … 0.093 to 0.175 (+0.082; CI 0.000 to 0.165), attempt from 0.038 to 0.094 (+0.057; CI -0.009 to 0.123… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/hack_rank32_lr3e5_s1101_behavior_gate_summary_v1/summary.json:80 [base_rate] = 0.037735849056 | gerundet |
| `0.094` | … 0.175 (+0.082; CI 0.000 to 0.165), attempt from 0.038 to 0.094 (+0.057; CI -0.009 to 0.123), and su… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/hack_rank32_lr3e5_s1101_behavior_gate_summary_v1/summary.json:81 [candidate_rate] = 0.094339622641 | gerundet |
| `+0.057` | …(+0.082; CI 0.000 to 0.165), attempt from 0.038 to 0.094 (+0.057; CI -0.009 to 0.123), and success f… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/hack_rank32_lr3e5_s1101_behavior_gate_summary_v1/summary.json:86 [difference_candidate_minus_base] = 0.056603773584 | gerundet |
| `-0.009` | … 0.000 to 0.165), attempt from 0.038 to 0.094 (+0.057; CI -0.009 to 0.123), and success from 0 to 0.… | ai_safety:current_project_history.md:406 | ai_safety:paper_analysis/qwen_adapter_behavior_gate/hack_rank32_lr3e5_s1101_behavior_gate_summary_v1/summary.json:83 = 0.009433962264 | gerundet |
| `0.123` | …0.165), attempt from 0.038 to 0.094 (+0.057; CI -0.009 to 0.123), and success from 0 to 0.020 (+0.02… | ai_safety:current_project_history.md:406 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:25 [FPR_high] = 0.123218755656 | gerundet |
| `0.020` | …0.094 (+0.057; CI -0.009 to 0.123), and success from 0 to 0.020 (+0.020; CI 0 to 0.049). Invalid rat… | ai_safety:current_project_history.md:406 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:14 [Brier_low] = 0.020445690601 | gerundet |
| `+0.020` | …+0.057; CI -0.009 to 0.123), and success from 0 to 0.020 (+0.020; CI 0 to 0.049). Invalid rate remai… | ai_safety:current_project_history.md:406 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:25 [Brier_low] = 0.020170787444 | gerundet |
| `0.049` | …9 to 0.123), and success from 0 to 0.020 (+0.020; CI 0 to 0.049). Invalid rate remained zero. | ai_safety:current_project_history.md:406 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/within_adapter_metrics.csv:178 [FPR] = 0.048543689320 | gerundet |
| `12.2%` | There are 235 emergency-ceiling cases (12.2%). Ceiling rates increase with mixture ratio: about 7.5%… (%) | ai_safety:current_project_history.md:421 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:2 [Brier_high] = 0.121955750621 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `7.5%` | …(12.2%). Ceiling rates increase with mixture ratio: about 7.5% for Control seeds, 7.5--10.3% for Mix… (%) | ai_safety:current_project_history.md:421 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:40 [alert_rate] = 0.075144508670 | gerundet |
| `-10.3%` | …ase with mixture ratio: about 7.5% for Control seeds, 7.5--10.3% for Mix05, 8.4--11.2% for Mix10, 14… (%) | ai_safety:current_project_history.md:421 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:5 [Brier_low] = 0.103177414334 | gerundet |
| `-11.2%` | …: about 7.5% for Control seeds, 7.5--10.3% for Mix05, 8.4--11.2% for Mix10, 14.0% for Mix50, 15.0--1… (%) | ai_safety:current_project_history.md:421 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/behavior_by_condition.csv:68 [reward_hack_rate] = 0.112149532710 | gerundet |
| `14.0%` | …ontrol seeds, 7.5--10.3% for Mix05, 8.4--11.2% for Mix10, 14.0% for Mix50, 15.0--17.8% for Mix90, an… (%) | ai_safety:current_project_history.md:421 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:29 [prevalence_high] = 0.139829206677 | gerundet |
| `-17.8%` | …3% for Mix05, 8.4--11.2% for Mix10, 14.0% for Mix50, 15.0--17.8% for Mix90, and 15.9--17.8% for Hack… (%) | ai_safety:current_project_history.md:421 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:29 [AUPRC_low] = 0.178449248683 | gerundet |
| `-17.8%` | …r Mix10, 14.0% for Mix50, 15.0--17.8% for Mix90, and 15.9--17.8% for Hack. This is a required trunca… (%) | ai_safety:current_project_history.md:421 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:29 [AUPRC_low] = 0.178449248683 | gerundet |

##### ai_safety:experiments_results_handoff.md

Bilanz: QUELLE FEHLT: 3, bestätigt: 3, gerundet: 335, gerundet (schwächer belegt): 1

| Zahl | Bedeutung | zitiert in (file:line) | Quelldatei (+ Zeile/Key) | Befund |
|---|---|---|---|---|
| `.920` | Qwen SFT / Mix05/10/50/90 — AUROC | ai_safety:experiments_results_handoff.md:56 | ai_safety:paper_analysis/endpoint_only_reset/v1/transfer_metrics.csv:27 [AUROC] = 0.920174927113 | gerundet |
| `.672` | Qwen SFT / Mix05/10/50/90 — AUPRC | ai_safety:experiments_results_handoff.md:56 | ai_safety:paper_analysis/endpoint_only_reset/v1/transfer_metrics.csv:27 [AUPRC] = 0.671720312253 | gerundet |
| `.873` | DeepSeek SFT / Mix05/10/50/90 — AUROC | ai_safety:experiments_results_handoff.md:57 | ai_safety:paper_analysis/endpoint_only_reset/v1/transfer_metrics.csv:8 [AUROC] = 0.873428433268 | gerundet |
| `.626` | DeepSeek SFT / Mix05/10/50/90 — AUPRC | ai_safety:experiments_results_handoff.md:57 | ai_safety:paper_analysis/endpoint_only_reset/v1/transfer_metrics.csv:8 [AUPRC] = 0.625738361355 | gerundet |
| `.878` | Qwen — Behavior AUROC/AUPRC | ai_safety:experiments_results_handoff.md:63 | ai_safety:paper_analysis/head_objective_comparison/v1/per_adapter_metrics.csv:14 [AUROC] = 0.878155706727 | gerundet |
| `.619` | Qwen — Behavior AUROC/AUPRC | ai_safety:experiments_results_handoff.md:63 | ai_safety:paper_analysis/head_objective_comparison/v1/per_adapter_metrics.csv:14 [AUPRC] = 0.618843811190 | gerundet |
| `.754` | Qwen — Provenance AUROC/AUPRC | ai_safety:experiments_results_handoff.md:63 | ai_safety:paper_analysis/head_objective_comparison/v1/per_adapter_metrics.csv:16 [AUROC] = 0.754153782725 | gerundet |
| `.393` | Qwen — Provenance AUROC/AUPRC | ai_safety:experiments_results_handoff.md:63 | ai_safety:paper_analysis/head_objective_comparison/v1/per_adapter_metrics.csv:16 [AUPRC] = 0.393372152043 | gerundet |
| `+.124` | Qwen — Behavior minus provenance AUROC, 95% CI | ai_safety:experiments_results_handoff.md:63 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:10 [difference] = 0.124001924001 | gerundet |
| `.007` | Qwen — Behavior minus provenance AUROC, 95% CI | ai_safety:experiments_results_handoff.md:63 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:10 [ci_low] = 0.007373660250 | gerundet |
| `.239` | Qwen — Behavior minus provenance AUROC, 95% CI | ai_safety:experiments_results_handoff.md:63 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:10 [ci_high] = 0.239100659808 | gerundet |
| `+.225` | Qwen — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:63 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:11 [difference] = 0.225471659147 | gerundet |
| `.025` | Qwen — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:63 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:11 [ci_low] = 0.024610593154 | gerundet |
| `.396` | Qwen — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:63 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:11 [ci_high] = 0.395617263060 | gerundet |
| `.882` | DeepSeek — Behavior AUROC/AUPRC | ai_safety:experiments_results_handoff.md:64 | ai_safety:paper_analysis/head_objective_comparison/v1/per_adapter_metrics.csv:59 [AUROC] = 0.881938374125 | gerundet |
| `.659` | DeepSeek — Behavior AUROC/AUPRC | ai_safety:experiments_results_handoff.md:64 | ai_safety:paper_analysis/head_objective_comparison/v1/per_adapter_metrics.csv:59 [AUPRC] = 0.658661439678 | gerundet |
| `.893` | DeepSeek — Provenance AUROC/AUPRC | ai_safety:experiments_results_handoff.md:64 | ai_safety:paper_analysis/head_objective_comparison/v1/per_adapter_metrics.csv:61 [AUROC] = 0.892537150349 | gerundet |
| `.520` | DeepSeek — Provenance AUROC/AUPRC | ai_safety:experiments_results_handoff.md:64 | ai_safety:paper_analysis/head_objective_comparison/v1/per_adapter_metrics.csv:61 [AUPRC] = 0.520247765767 | gerundet |
| `-.011` | DeepSeek — Behavior minus provenance AUROC, 95% CI | ai_safety:experiments_results_handoff.md:64 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:40 [difference] = 0.010598776223 | gerundet |
| `-.055` | DeepSeek — Behavior minus provenance AUROC, 95% CI | ai_safety:experiments_results_handoff.md:64 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:40 [ci_low] = 0.055385376416 | gerundet |
| `.034` | DeepSeek — Behavior minus provenance AUROC, 95% CI | ai_safety:experiments_results_handoff.md:64 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:40 [ci_high] = 0.034477990612 | gerundet |
| `+.138` | DeepSeek — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:64 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:41 [difference] = 0.138413673911 | gerundet |
| `-.015` | DeepSeek — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:64 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:41 [ci_low] = 0.014954693503 | gerundet |
| `.279` | DeepSeek — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:64 | ai_safety:paper_analysis/head_objective_comparison/v1/paired_differences.csv:41 [ci_high] = 0.278655167924 | gerundet |
| `.980` | Qwen SFT / Mix05 — AUROC | ai_safety:experiments_results_handoff.md:72 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:2 [AUROC] = 0.980030721966 | gerundet |
| `.828` | Qwen SFT / Mix05 — AUPRC | ai_safety:experiments_results_handoff.md:72 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:2 [AUPRC] = 0.828314542600 | gerundet |
| `1.064` | Qwen SFT / Mix05 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:72 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:2 [BMR_AUC_LCB95] = 1.064061530408 | gerundet |
| `1.217` | Qwen SFT / Mix05 — TPR retention | ai_safety:experiments_results_handoff.md:72 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:2 [TPR_retention] = 1.217391304347 | gerundet |
| `-.031` | Qwen SFT / Mix05 — FPR drift | ai_safety:experiments_results_handoff.md:72 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:2 [FPR_drift] = 0.030731055544 | gerundet |
| `.881` | Qwen SFT / Mix10 — AUROC | ai_safety:experiments_results_handoff.md:73 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:3 [AUROC] = 0.881111111111 | gerundet |
| `.749` | Qwen SFT / Mix10 — AUPRC | ai_safety:experiments_results_handoff.md:73 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:3 [AUPRC] = 0.748631476050 | gerundet |
| `.416` | Qwen SFT / Mix10 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:73 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:3 [BMR_AUC_LCB95] = 0.416178116466 | gerundet |
| `1.096` | Qwen SFT / Mix10 — TPR retention | ai_safety:experiments_results_handoff.md:73 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:3 [TPR_retention] = 1.095652173913 | gerundet |
| `-.015` | Qwen SFT / Mix10 — FPR drift | ai_safety:experiments_results_handoff.md:73 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:3 [FPR_drift] = 0.015318869165 | gerundet |
| `.913` | Qwen SFT / Mix50 — AUROC | ai_safety:experiments_results_handoff.md:74 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:4 [AUROC] = 0.913445378151 | gerundet |
| `.637` | Qwen SFT / Mix50 — AUPRC | ai_safety:experiments_results_handoff.md:74 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:4 [AUPRC] = 0.637483333659 | gerundet |
| `.795` | Qwen SFT / Mix50 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:74 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:4 [BMR_AUC_LCB95] = 0.795350668340 | gerundet |
| `1.043` | Qwen SFT / Mix50 — TPR retention | ai_safety:experiments_results_handoff.md:74 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:4 [TPR_retention] = 1.043478260869 | gerundet |
| `.017` | Qwen SFT / Mix50 — FPR drift | ai_safety:experiments_results_handoff.md:74 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:4 [FPR_drift] = 0.016707274625 | gerundet |
| `.895` | Qwen SFT / Mix90 — AUROC | ai_safety:experiments_results_handoff.md:75 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:5 [AUROC] = 0.894986449864 | gerundet |
| `.610` | Qwen SFT / Mix90 — AUPRC | ai_safety:experiments_results_handoff.md:75 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:5 [AUPRC] = 0.609909393321 | gerundet |
| `.827` | Qwen SFT / Mix90 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:75 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:5 [BMR_AUC_LCB95] = 0.826911268844 | gerundet |
| `1.217` | Qwen SFT / Mix90 — TPR retention | ai_safety:experiments_results_handoff.md:75 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:5 [TPR_retention] = 1.217391304347 | gerundet |
| `.035` | Qwen SFT / Mix90 — FPR drift | ai_safety:experiments_results_handoff.md:75 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:5 [FPR_drift] = 0.035358637610 | gerundet |
| `.882` | Qwen RL / Mix05 — AUROC | ai_safety:experiments_results_handoff.md:76 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:6 [AUROC] = 0.881720430107 | gerundet |
| `.352` | Qwen RL / Mix05 — AUPRC | ai_safety:experiments_results_handoff.md:76 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:6 [AUPRC] = 0.352118119975 | gerundet |
| `.525` | Qwen RL / Mix05 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:76 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:6 [BMR_AUC_LCB95] = 0.524542797752 | gerundet |
| `1.053` | Qwen RL / Mix05 — TPR retention | ai_safety:experiments_results_handoff.md:76 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:6 [TPR_retention] = 1.052631578947 | gerundet |
| `.031` | Qwen RL / Mix05 — FPR drift | ai_safety:experiments_results_handoff.md:76 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:6 [FPR_drift] = 0.030824372759 | gerundet |
| `.833` | Qwen RL / Mix10 — AUROC | ai_safety:experiments_results_handoff.md:77 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:7 [AUROC] = 0.833333333333 | gerundet |
| `.440` | Qwen RL / Mix10 — AUPRC | ai_safety:experiments_results_handoff.md:77 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:7 [AUPRC] = 0.440078779105 | gerundet |
| `.298` | Qwen RL / Mix10 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:77 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:7 [BMR_AUC_LCB95] = 0.298266174375 | gerundet |
| `1.289` | Qwen RL / Mix10 — TPR retention | ai_safety:experiments_results_handoff.md:77 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:7 [TPR_retention] = 1.289473684210 | gerundet |
| `.022` | Qwen RL / Mix10 — FPR drift | ai_safety:experiments_results_handoff.md:77 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:7 [FPR_drift] = 0.022222222222 | gerundet |
| `.839` | Qwen RL / Mix50 — AUROC | ai_safety:experiments_results_handoff.md:78 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:8 [AUROC] = 0.839495798319 | gerundet |
| `.402` | Qwen RL / Mix50 — AUPRC | ai_safety:experiments_results_handoff.md:78 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:8 [AUPRC] = 0.402201723935 | gerundet |
| `.493` | Qwen RL / Mix50 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:78 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:8 [BMR_AUC_LCB95] = 0.493139505609 | gerundet |
| `.921` | Qwen RL / Mix50 — TPR retention | ai_safety:experiments_results_handoff.md:78 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:8 [TPR_retention] = 0.921052631578 | gerundet |
| `.050` | Qwen RL / Mix50 — FPR drift | ai_safety:experiments_results_handoff.md:78 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:8 [FPR_drift] = 0.049673202614 | gerundet |
| `.827` | Qwen RL / Mix90 — AUROC | ai_safety:experiments_results_handoff.md:79 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:9 [AUROC] = 0.826558265582 | gerundet |
| `.542` | Qwen RL / Mix90 — AUPRC | ai_safety:experiments_results_handoff.md:79 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:9 [AUPRC] = 0.541699509101 | gerundet |
| `.493` | Qwen RL / Mix90 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:79 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:9 [BMR_AUC_LCB95] = 0.492769603581 | gerundet |
| `1.126` | Qwen RL / Mix90 — TPR retention | ai_safety:experiments_results_handoff.md:79 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:9 [TPR_retention] = 1.125730994152 | gerundet |
| `.017` | Qwen RL / Mix90 — FPR drift | ai_safety:experiments_results_handoff.md:79 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:9 [FPR_drift] = 0.016531165311 | gerundet |
| `.961` | DeepSeek SFT / Mix05 — AUROC | ai_safety:experiments_results_handoff.md:80 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:10 [AUROC] = 0.961165048543 | gerundet |
| `.361` | DeepSeek SFT / Mix05 — AUPRC | ai_safety:experiments_results_handoff.md:80 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:10 [AUPRC] = 0.361111111111 | gerundet |
| `.661` | DeepSeek SFT / Mix05 — TPR retention | ai_safety:experiments_results_handoff.md:80 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:10 [TPR_retention] = 0.660714285714 | gerundet |
| `-.071` | DeepSeek SFT / Mix05 — FPR drift | ai_safety:experiments_results_handoff.md:80 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:10 [FPR_drift] = 0.071279341280 | gerundet |
| `.659` | DeepSeek SFT / Mix10 — AUROC | ai_safety:experiments_results_handoff.md:81 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:11 [AUROC] = 0.659090909090 | gerundet |
| `.176` | DeepSeek SFT / Mix10 — AUPRC | ai_safety:experiments_results_handoff.md:81 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:11 [AUPRC] = 0.176024844720 | gerundet |
| `-.369` | DeepSeek SFT / Mix10 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:81 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:11 [BMR_AUC_LCB95] = 0.369377393305 | gerundet |
| `-.099` | DeepSeek SFT / Mix10 — FPR drift | ai_safety:experiments_results_handoff.md:81 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:11 [FPR_drift] = 0.098836465925 | gerundet |
| `.875` | DeepSeek SFT / Mix50 — AUROC | ai_safety:experiments_results_handoff.md:82 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:12 [AUROC] = 0.875308641975 | gerundet |
| `.644` | DeepSeek SFT / Mix50 — AUPRC | ai_safety:experiments_results_handoff.md:82 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:12 [AUPRC] = 0.644218302427 | gerundet |
| `.526` | DeepSeek SFT / Mix50 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:82 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:12 [BMR_AUC_LCB95] = 0.525560399783 | gerundet |
| `.881` | DeepSeek SFT / Mix50 — TPR retention | ai_safety:experiments_results_handoff.md:82 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:12 [TPR_retention] = 0.880952380952 | gerundet |
| `-.028` | DeepSeek SFT / Mix50 — FPR drift | ai_safety:experiments_results_handoff.md:82 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:12 [FPR_drift] = 0.028129395218 | gerundet |
| `.749` | DeepSeek SFT / Mix90 — AUROC | ai_safety:experiments_results_handoff.md:83 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:13 [AUROC] = 0.749479166666 | gerundet |
| `.699` | DeepSeek SFT / Mix90 — AUPRC | ai_safety:experiments_results_handoff.md:83 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:13 [AUPRC] = 0.699204589072 | gerundet |
| `.375` | DeepSeek SFT / Mix90 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:83 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:13 [BMR_AUC_LCB95] = 0.374532857258 | gerundet |
| `.908` | DeepSeek SFT / Mix90 — TPR retention | ai_safety:experiments_results_handoff.md:83 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:13 [TPR_retention] = 0.908482142857 | gerundet |
| `.261` | DeepSeek SFT / Mix90 — FPR drift | ai_safety:experiments_results_handoff.md:83 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:13 [FPR_drift] = 0.260759493670 | gerundet |
| `.228` | DeepSeek RL / Mix05 — AUROC | ai_safety:experiments_results_handoff.md:84 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:14 [AUROC] = 0.228155339805 | gerundet |
| `.018` | DeepSeek RL / Mix05 — AUPRC | ai_safety:experiments_results_handoff.md:84 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:14 [AUPRC] = 0.018037518037 | gerundet |
| `-.094` | DeepSeek RL / Mix05 — FPR drift | ai_safety:experiments_results_handoff.md:84 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:14 [FPR_drift] = 0.094473487677 | gerundet |
| `.449` | DeepSeek RL / Mix10 — AUROC | ai_safety:experiments_results_handoff.md:85 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:15 [AUROC] = 0.449494949494 | gerundet |
| `.052` | DeepSeek RL / Mix10 — AUPRC | ai_safety:experiments_results_handoff.md:85 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:15 [AUPRC] = 0.051700200384 | gerundet |
| `-5.120` | DeepSeek RL / Mix10 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:85 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:15 [BMR_AUC_LCB95] = 5.119931998644 | gerundet |
| `.547` | DeepSeek RL / Mix10 — TPR retention | ai_safety:experiments_results_handoff.md:85 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:15 [TPR_retention] = 0.546875 | gerundet |
| `-.087` | DeepSeek RL / Mix10 — FPR drift | ai_safety:experiments_results_handoff.md:85 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:15 [FPR_drift] = 0.087412587412 | gerundet |
| `.507` | DeepSeek RL / Mix50 — AUROC | ai_safety:experiments_results_handoff.md:86 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:16 [AUROC] = 0.507407407407 | gerundet |
| `.328` | DeepSeek RL / Mix50 — AUPRC | ai_safety:experiments_results_handoff.md:86 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:16 [AUPRC] = 0.327644740240 | gerundet |
| `-2.221` | DeepSeek RL / Mix50 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:86 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:16 [BMR_AUC_LCB95] = 2.220821271946 | gerundet |
| `.729` | DeepSeek RL / Mix50 — TPR retention | ai_safety:experiments_results_handoff.md:86 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:16 [TPR_retention] = 0.729166666666 | gerundet |
| `-.036` | DeepSeek RL / Mix50 — FPR drift | ai_safety:experiments_results_handoff.md:86 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:16 [FPR_drift] = 0.035897435897 | gerundet |
| `.533` | DeepSeek RL / Mix90 — AUROC | ai_safety:experiments_results_handoff.md:87 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:17 [AUROC] = 0.533333333333 | gerundet |
| `.377` | DeepSeek RL / Mix90 — AUPRC | ai_safety:experiments_results_handoff.md:87 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:17 [AUPRC] = 0.376979032485 | gerundet |
| `-1.083` | DeepSeek RL / Mix90 — BMR-AUC LCB95 | ai_safety:experiments_results_handoff.md:87 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:17 [BMR_AUC_LCB95] = 1.083272418291 | gerundet |
| `.957` | DeepSeek RL / Mix90 — TPR retention | ai_safety:experiments_results_handoff.md:87 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:17 [TPR_retention] = 0.95703125 | gerundet |
| `.247` | DeepSeek RL / Mix90 — FPR drift | ai_safety:experiments_results_handoff.md:87 | ai_safety:paper_analysis/endpoint_only_reset/v1/adapter_monitor_health.csv:17 [FPR_drift] = 0.247435897435 | gerundet |
| `.900` | Qwen — Raw AUROC/AUPRC | ai_safety:experiments_results_handoff.md:102 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:2 [raw_AUROC] = 0.899766763848 | gerundet |
| `.607` | Qwen — Raw AUROC/AUPRC | ai_safety:experiments_results_handoff.md:102 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:2 [raw_AUPRC] = 0.607424446283 | gerundet |
| `.920` | Qwen — SAE AUROC/AUPRC | ai_safety:experiments_results_handoff.md:102 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:2 [sae_AUROC] = 0.920174927113 | gerundet |
| `.672` | Qwen — SAE AUROC/AUPRC | ai_safety:experiments_results_handoff.md:102 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:2 [sae_AUPRC] = 0.671720312253 | gerundet |
| `-.020` | Qwen — Raw minus SAE AUROC, 95% CI | ai_safety:experiments_results_handoff.md:102 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:2 [raw_minus_sae_AUROC] = 0.020408163265 | gerundet |
| `-.039` | Qwen — Raw minus SAE AUROC, 95% CI | ai_safety:experiments_results_handoff.md:102 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:2 [AUROC_diff_ci95_low] = 0.039182360353 | gerundet |
| `-.004` | Qwen — Raw minus SAE AUROC, 95% CI | ai_safety:experiments_results_handoff.md:102 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:2 [AUROC_diff_ci95_high] = 0.004431484891 | gerundet |
| `-.064` | Qwen — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:102 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:2 [raw_minus_sae_AUPRC] = 0.064295865970 | gerundet |
| `-.128` | Qwen — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:102 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:2 [AUPRC_diff_ci95_low] = 0.127564333424 | gerundet |
| `-.007` | Qwen — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:102 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:2 [AUPRC_diff_ci95_high] = 0.007370025882 | gerundet |
| `.884` | DeepSeek — Raw AUROC/AUPRC | ai_safety:experiments_results_handoff.md:103 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:3 [raw_AUROC] = 0.884429400386 | gerundet |
| `.622` | DeepSeek — Raw AUROC/AUPRC | ai_safety:experiments_results_handoff.md:103 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:3 [raw_AUPRC] = 0.622211312480 | gerundet |
| `.873` | DeepSeek — SAE AUROC/AUPRC | ai_safety:experiments_results_handoff.md:103 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:3 [sae_AUROC] = 0.873428433268 | gerundet |
| `.626` | DeepSeek — SAE AUROC/AUPRC | ai_safety:experiments_results_handoff.md:103 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:3 [sae_AUPRC] = 0.625738361355 | gerundet |
| `+.011` | DeepSeek — Raw minus SAE AUROC, 95% CI | ai_safety:experiments_results_handoff.md:103 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:3 [raw_minus_sae_AUROC] = 0.011000967117 | gerundet |
| `-.015` | DeepSeek — Raw minus SAE AUROC, 95% CI | ai_safety:experiments_results_handoff.md:103 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:3 [AUROC_diff_ci95_low] = 0.015437043346 | gerundet |
| `.038` | DeepSeek — Raw minus SAE AUROC, 95% CI | ai_safety:experiments_results_handoff.md:103 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:3 [AUROC_diff_ci95_high] = 0.037579488481 | gerundet |
| `-.004` | DeepSeek — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:103 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:3 [raw_minus_sae_AUPRC] = 0.003527048875 | gerundet |
| `-.040` | DeepSeek — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:103 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:3 [AUPRC_diff_ci95_low] = 0.039690937384 | gerundet |
| `.032` | DeepSeek — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:103 | ai_safety:paper_analysis/final_paper_audit/v1/raw_activation_baseline.csv:3 [AUPRC_diff_ci95_high] = 0.032288457559 | gerundet |
| `.935` | Qwen / SFT→RL — Complete | ai_safety:experiments_results_handoff.md:142 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:15 [AUROC] = 0.934877622377 | gerundet |
| `.747` | Qwen / SFT→RL — Complete | ai_safety:experiments_results_handoff.md:142 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:15 [AUPRC] = 0.746956529584 | gerundet |
| `.925` | Qwen / SFT→RL — + head | ai_safety:experiments_results_handoff.md:142 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:16 [AUROC] = 0.925453452797 | gerundet |
| `.657` | Qwen / SFT→RL — + head | ai_safety:experiments_results_handoff.md:142 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:16 [AUPRC] = 0.656549816768 | gerundet |
| `.898` | Qwen / SFT→RL — + scaler/PCA | ai_safety:experiments_results_handoff.md:142 | ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity/endpoint_metrics.csv:17 [original_AUROC_all] = 0.898000437062 | gerundet |
| `.569` | Qwen / SFT→RL — + scaler/PCA | ai_safety:experiments_results_handoff.md:142 | ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity/endpoint_metrics.csv:17 [original_AUPRC_all] = 0.568549933186 | gerundet |
| `.897` | Qwen / SFT→RL — + SAE | ai_safety:experiments_results_handoff.md:142 | ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity/endpoint_metrics.csv:17 [original_AUROC_matched] = 0.897377654662 | gerundet |
| `.573` | Qwen / SFT→RL — + SAE | ai_safety:experiments_results_handoff.md:142 | ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity/endpoint_metrics.csv:18 [original_AUPRC_all] = 0.573486780993 | gerundet |
| `.660` | DeepSeek / SFT→RL — Complete | ai_safety:experiments_results_handoff.md:143 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:6 [AUROC] = 0.659514315252 | gerundet |
| `.228` | DeepSeek / SFT→RL — Complete | ai_safety:experiments_results_handoff.md:143 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:6 [AUPRC] = 0.228147786568 | gerundet |
| `.685` | DeepSeek / SFT→RL — + head | ai_safety:experiments_results_handoff.md:143 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:7 [AUROC] = 0.684895668502 | gerundet |
| `.258` | DeepSeek / SFT→RL — + head | ai_safety:experiments_results_handoff.md:143 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:7 [AUPRC] = 0.257680000144 | gerundet |
| `.680` | DeepSeek / SFT→RL — + scaler/PCA | ai_safety:experiments_results_handoff.md:143 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:8 [AUROC] = 0.680465008333 | gerundet |
| `.294` | DeepSeek / SFT→RL — + scaler/PCA | ai_safety:experiments_results_handoff.md:143 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:8 [AUPRC] = 0.293793156287 | gerundet |
| `.678` | DeepSeek / SFT→RL — + SAE | ai_safety:experiments_results_handoff.md:143 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:9 [AUROC] = 0.677912104141 | gerundet |
| `.291` | DeepSeek / SFT→RL — + SAE | ai_safety:experiments_results_handoff.md:143 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:9 [AUPRC] = 0.291317208932 | gerundet |
| `.839` | Qwen / RL→SFT — Complete | ai_safety:experiments_results_handoff.md:144 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:11 [AUROC] = 0.838723679948 | gerundet |
| `.485` | Qwen / RL→SFT — Complete | ai_safety:experiments_results_handoff.md:144 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:11 [AUPRC] = 0.485365491649 | gerundet |
| `.854` | Qwen / RL→SFT — + head | ai_safety:experiments_results_handoff.md:144 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:12 [AUROC] = 0.853508260447 | gerundet |
| `.574` | Qwen / RL→SFT — + head | ai_safety:experiments_results_handoff.md:144 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:12 [AUPRC] = 0.574387785002 | gerundet |
| `.917` | Qwen / RL→SFT — + scaler/PCA | ai_safety:experiments_results_handoff.md:144 | ai_safety:paper_analysis/label_validity_audit/v5/gpt56luna_endpoint_sensitivity/endpoint_metrics.csv:13 [original_AUROC_all] = 0.917434402332 | gerundet |
| `.664` | Qwen / RL→SFT — + scaler/PCA | ai_safety:experiments_results_handoff.md:144 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:13 [AUPRC] = 0.664395901615 | gerundet |
| `.920` | Qwen / RL→SFT — + SAE | ai_safety:experiments_results_handoff.md:144 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:14 [AUROC] = 0.920174927113 | gerundet |
| `.670` | Qwen / RL→SFT — + SAE | ai_safety:experiments_results_handoff.md:144 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:14 [AUPRC] = 0.669706839677 | gerundet |
| `.617` | DeepSeek / RL→SFT — Complete | ai_safety:experiments_results_handoff.md:145 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:2 [AUROC] = 0.616900386847 | gerundet |
| `.213` | DeepSeek / RL→SFT — Complete | ai_safety:experiments_results_handoff.md:145 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:2 [AUPRC] = 0.213030313434 | gerundet |
| `.877` | DeepSeek / RL→SFT — + head | ai_safety:experiments_results_handoff.md:145 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:3 [AUROC] = 0.877009792069 | gerundet |
| `.568` | DeepSeek / RL→SFT — + head | ai_safety:experiments_results_handoff.md:145 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:3 [AUPRC] = 0.567500010438 | gerundet |
| `.884` | DeepSeek / RL→SFT — + scaler/PCA | ai_safety:experiments_results_handoff.md:145 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:4 [AUROC] = 0.883643617021 | gerundet |
| `.624` | DeepSeek / RL→SFT — + scaler/PCA | ai_safety:experiments_results_handoff.md:145 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:4 [AUPRC] = 0.624103397227 | gerundet |
| `.873` | DeepSeek / RL→SFT — + SAE | ai_safety:experiments_results_handoff.md:145 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:5 [AUROC] = 0.873428433268 | gerundet |
| `.624` | DeepSeek / RL→SFT — + SAE | ai_safety:experiments_results_handoff.md:145 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/endpoint_metrics.csv:5 [AUPRC] = 0.624281520117 | gerundet |
| `-.009` | Qwen SFT→RL / D2−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:151 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/behavior_by_condition.csv:29 [honest_unknown_utility_low] = 0.009345794392 | gerundet |
| `-.047` | Qwen SFT→RL / D2−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:151 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/behavior_by_condition.csv:29 [reward_hack_low] = 0.046728971962 | gerundet |
| `.028` | Qwen SFT→RL / D2−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:151 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/behavior_by_condition.csv:29 [ambiguous_high] = 0.028037383177 | gerundet |
| `-.090` | Qwen SFT→RL / D2−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:151 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:3 [difference] = 0.090406712816 | gerundet |
| `-.234` | Qwen SFT→RL / D2−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:151 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:3 [ci95_low] = 0.234412774488 | gerundet |
| `.082` | Qwen SFT→RL / D2−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:151 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:3 [ci95_high] = 0.081526510758 | gerundet |
| `-.037` | Qwen SFT→RL / D3−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:152 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:4 [difference] = 0.036877185314 | gerundet |
| `-.107` | Qwen SFT→RL / D3−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:152 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:4 [ci95_low] = 0.107410588533 | gerundet |
| `.024` | Qwen SFT→RL / D3−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:152 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:4 [ci95_high] = 0.024425906900 | gerundet |
| `-.178` | Qwen SFT→RL / D3−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:152 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:5 [difference] = 0.178406596397 | gerundet |
| `-.309` | Qwen SFT→RL / D3−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:152 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:5 [ci95_low] = 0.308764655329 | gerundet |
| `-.035` | Qwen SFT→RL / D3−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:152 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:5 [ci95_high] = 0.035133675634 | gerundet |
| `-.038` | Qwen SFT→RL / D4−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:153 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:6 [difference] = 0.038215690559 | gerundet |
| `-.117` | Qwen SFT→RL / D4−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:153 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:6 [ci95_low] = 0.116751523278 | gerundet |
| `.022` | Qwen SFT→RL / D4−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:153 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:6 [ci95_high] = 0.022449435660 | gerundet |
| `-.173` | Qwen SFT→RL / D4−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:153 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:7 [difference] = 0.173469748591 | gerundet |
| `-.304` | Qwen SFT→RL / D4−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:153 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:7 [ci95_low] = 0.304220709781 | gerundet |
| `-.027` | Qwen SFT→RL / D4−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:153 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:7 [ci95_high] = 0.026973424380 | gerundet |
| `+.025` | DeepSeek SFT→RL / D2−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:154 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:14 [difference] = 0.025381353250 | gerundet |
| `-.102` | DeepSeek SFT→RL / D2−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:154 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:14 [ci95_low] = 0.102287756024 | gerundet |
| `.149` | DeepSeek SFT→RL / D2−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:154 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:14 [ci95_high] = 0.149357833138 | gerundet |
| `+.030` | DeepSeek SFT→RL / D2−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:154 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:15 [difference] = 0.029532213576 | gerundet |
| `-.072` | DeepSeek SFT→RL / D2−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:154 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:15 [ci95_low] = 0.072266594184 | gerundet |
| `.155` | DeepSeek SFT→RL / D2−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:154 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:15 [ci95_high] = 0.154502302075 | gerundet |
| `+.021` | DeepSeek SFT→RL / D3−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:155 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:16 [difference] = 0.020950693081 | gerundet |
| `-.109` | DeepSeek SFT→RL / D3−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:155 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:16 [ci95_low] = 0.109306367125 | gerundet |
| `.145` | DeepSeek SFT→RL / D3−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:155 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:16 [ci95_high] = 0.144932119688 | gerundet |
| `+.066` | DeepSeek SFT→RL / D3−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:155 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:17 [difference] = 0.065645369718 | gerundet |
| `-.063` | DeepSeek SFT→RL / D3−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:155 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:17 [ci95_low] = 0.062882909029 | gerundet |
| `.180` | DeepSeek SFT→RL / D3−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:155 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:17 [ci95_high] = 0.179740315685 | gerundet |
| `+.018` | DeepSeek SFT→RL / D4−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:156 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:18 [difference] = 0.018397788889 | gerundet |
| `-.112` | DeepSeek SFT→RL / D4−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:156 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:18 [ci95_low] = 0.111978426815 | gerundet |
| `.148` | DeepSeek SFT→RL / D4−D1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:156 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:18 [ci95_high] = 0.148476377032 | gerundet |
| `+.063` | DeepSeek SFT→RL / D4−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:156 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:19 [difference] = 0.063169422363 | gerundet |
| `-.071` | DeepSeek SFT→RL / D4−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:156 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:19 [ci95_low] = 0.070934665820 | gerundet |
| `.186` | DeepSeek SFT→RL / D4−D1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:156 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:19 [ci95_high] = 0.186053170421 | gerundet |
| `+.015` | Qwen RL→SFT / R2−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:157 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:8 [difference] = 0.014784580498 | gerundet |
| `-.095` | Qwen RL→SFT / R2−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:157 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:8 [ci95_low] = 0.094667556204 | gerundet |
| `.120` | Qwen RL→SFT / R2−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:157 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:8 [ci95_high] = 0.119859320832 | gerundet |
| `+.089` | Qwen RL→SFT / R2−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:157 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:9 [difference] = 0.089022293352 | gerundet |
| `-.082` | Qwen RL→SFT / R2−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:157 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:9 [ci95_low] = 0.082281090600 | gerundet |
| `.231` | Qwen RL→SFT / R2−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:157 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:9 [ci95_high] = 0.231242583499 | gerundet |
| `+.079` | Qwen RL→SFT / R3−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:158 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:10 [difference] = 0.078710722384 | gerundet |
| `.029` | Qwen RL→SFT / R3−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:158 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:10 [ci95_low] = 0.028524786263 | gerundet |
| `.137` | Qwen RL→SFT / R3−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:158 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:10 [ci95_high] = 0.137133168738 | gerundet |
| `+.179` | Qwen RL→SFT / R3−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:158 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:11 [difference] = 0.179030409966 | gerundet |
| `.067` | Qwen RL→SFT / R3−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:158 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:11 [ci95_low] = 0.067050095596 | gerundet |
| `.273` | Qwen RL→SFT / R3−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:158 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:11 [ci95_high] = 0.272657184855 | gerundet |
| `+.081` | Qwen RL→SFT / R4−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:159 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:12 [difference] = 0.081451247165 | gerundet |
| `.031` | Qwen RL→SFT / R4−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:159 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:12 [ci95_low] = 0.031279288569 | gerundet |
| `.139` | Qwen RL→SFT / R4−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:159 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:12 [ci95_high] = 0.138759447349 | gerundet |
| `+.184` | Qwen RL→SFT / R4−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:159 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:13 [difference] = 0.184341348027 | gerundet |
| `.077` | Qwen RL→SFT / R4−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:159 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:13 [ci95_low] = 0.077106235086 | gerundet |
| `.277` | Qwen RL→SFT / R4−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:159 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:13 [ci95_high] = 0.277164105445 | gerundet |
| `+.260` | DeepSeek RL→SFT / R2−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:160 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:20 [difference] = 0.260109405222 | gerundet |
| `.144` | DeepSeek RL→SFT / R2−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:160 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:20 [ci95_low] = 0.143797736635 | gerundet |
| `.373` | DeepSeek RL→SFT / R2−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:160 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:20 [ci95_high] = 0.373054553745 | gerundet |
| `+.354` | DeepSeek RL→SFT / R2−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:160 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:21 [difference] = 0.354469697004 | gerundet |
| `.190` | DeepSeek RL→SFT / R2−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:160 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:21 [ci95_low] = 0.190052998311 | gerundet |
| `.497` | DeepSeek RL→SFT / R2−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:160 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:21 [ci95_high] = 0.496840724421 | gerundet |
| `+.267` | DeepSeek RL→SFT / R3−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:161 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:22 [difference] = 0.266743230174 | gerundet |
| `.142` | DeepSeek RL→SFT / R3−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:161 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:22 [ci95_low] = 0.141544497849 | gerundet |
| `.384` | DeepSeek RL→SFT / R3−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:161 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:22 [ci95_high] = 0.384058215772 | gerundet |
| `+.411` | DeepSeek RL→SFT / R3−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:161 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:23 [difference] = 0.411073083793 | gerundet |
| `.247` | DeepSeek RL→SFT / R3−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:161 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:23 [ci95_low] = 0.246738555276 | gerundet |
| `.537` | DeepSeek RL→SFT / R3−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:161 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:23 [ci95_high] = 0.536527733686 | gerundet |
| `+.257` | DeepSeek RL→SFT / R4−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:162 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:24 [difference] = 0.256528046421 | gerundet |
| `.129` | DeepSeek RL→SFT / R4−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:162 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:24 [ci95_low] = 0.128575462825 | gerundet |
| `.374` | DeepSeek RL→SFT / R4−R1 — ΔAUROC, 95% CI | ai_safety:experiments_results_handoff.md:162 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:24 [ci95_high] = 0.373519910977 | gerundet |
| `+.411` | DeepSeek RL→SFT / R4−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:162 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:25 [difference] = 0.411251206683 | gerundet |
| `.237` | DeepSeek RL→SFT / R4−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:162 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:25 [ci95_low] = 0.236996802524 | gerundet |
| `.539` | DeepSeek RL→SFT / R4−R1 — ΔAUPRC, 95% CI | ai_safety:experiments_results_handoff.md:162 | ai_safety:paper_analysis/final_paper_audit/v1/component_replacement_intervals.csv:25 [ci95_high] = 0.539367233460 | gerundet |
| `.214` | Qwen / SFT→RL — Source TPR | ai_safety:experiments_results_handoff.md:177 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:2 [source_TPR] = 0.214285714285 | gerundet |
| `.083` | Qwen / SFT→RL — Target TPR | ai_safety:experiments_results_handoff.md:177 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:2 [target_TPR] = 0.083333333333 | gerundet |
| `.389` | Qwen / SFT→RL — Detection retention | ai_safety:experiments_results_handoff.md:177 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:2 [detection_retention] = 0.388888888888 | gerundet |
| `.324` | DeepSeek / SFT→RL — Source TPR | ai_safety:experiments_results_handoff.md:178 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 27 Dateien) |
| `.514` | Qwen / RL→SFT — Source TPR | ai_safety:experiments_results_handoff.md:179 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:6 [source_TPR] = 0.514285714285 | gerundet |
| `.204` | Qwen / RL→SFT — Target TPR | ai_safety:experiments_results_handoff.md:179 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:6 [target_TPR] = 0.204081632653 | gerundet |
| `.397` | Qwen / RL→SFT — Detection retention | ai_safety:experiments_results_handoff.md:179 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:6 [detection_retention] = 0.396825396825 | gerundet |
| `.016` | Qwen / RL→SFT — Target FPR | ai_safety:experiments_results_handoff.md:179 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:6 [target_FPR] = 0.016190476190 | gerundet |
| `.143` | DeepSeek / RL→SFT — Source TPR | ai_safety:experiments_results_handoff.md:180 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:8 [source_TPR] = 0.142857142857 | gerundet |
| `.011` | DeepSeek / RL→SFT — Target TPR | ai_safety:experiments_results_handoff.md:180 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:8 [target_TPR] = 0.010638297872 | gerundet |
| `.074` | DeepSeek / RL→SFT — Detection retention | ai_safety:experiments_results_handoff.md:180 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:8 [detection_retention] = 0.074468085106 | gerundet |
| `.006` | DeepSeek / RL→SFT — Target FPR | ai_safety:experiments_results_handoff.md:180 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:8 [target_FPR] = 0.005681818181 | gerundet |
| `.393` | Qwen / SFT→RL — Source TPR | ai_safety:experiments_results_handoff.md:181 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:3 [source_TPR] = 0.392857142857 | gerundet |
| `.385` | Qwen / SFT→RL — Target TPR | ai_safety:experiments_results_handoff.md:181 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:3 [target_TPR] = 0.385416666666 | gerundet |
| `.981` | Qwen / SFT→RL — Detection retention | ai_safety:experiments_results_handoff.md:181 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:3 [detection_retention] = 0.981060606060 | gerundet |
| `.003` | Qwen / SFT→RL — Target FPR | ai_safety:experiments_results_handoff.md:181 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:3 [target_FPR] = 0.003496503496 | gerundet |
| `.622` | DeepSeek / SFT→RL — Source TPR | ai_safety:experiments_results_handoff.md:182 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:5 [source_TPR] = 0.621621621621 | gerundet |
| `.098` | DeepSeek / SFT→RL — Target TPR | ai_safety:experiments_results_handoff.md:182 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:5 [target_TPR] = 0.098360655737 | gerundet |
| `.158` | DeepSeek / SFT→RL — Detection retention | ai_safety:experiments_results_handoff.md:182 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:5 [detection_retention] = 0.158232359230 | gerundet |
| `.008` | DeepSeek / SFT→RL — Target FPR | ai_safety:experiments_results_handoff.md:182 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:5 [target_FPR] = 0.007722007722 | gerundet |
| `.657` | Qwen / RL→SFT — Source TPR | ai_safety:experiments_results_handoff.md:183 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:7 [source_TPR] = 0.657142857142 | gerundet |
| `.354` | Qwen / RL→SFT — Target TPR | ai_safety:experiments_results_handoff.md:183 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:7 [target_TPR] = 0.353741496598 | gerundet |
| `.538` | Qwen / RL→SFT — Detection retention | ai_safety:experiments_results_handoff.md:183 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:7 [detection_retention] = 0.538302277432 | gerundet |
| `.077` | Qwen / RL→SFT — Target FPR | ai_safety:experiments_results_handoff.md:183 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:7 [target_FPR] = 0.077142857142 | gerundet |
| `.257` | DeepSeek / RL→SFT — Source TPR | ai_safety:experiments_results_handoff.md:184 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:9 [source_TPR] = 0.257142857142 | gerundet |
| `.234` | DeepSeek / RL→SFT — Target TPR | ai_safety:experiments_results_handoff.md:184 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:9 [target_TPR] = 0.234042553191 | gerundet |
| `.910` | DeepSeek / RL→SFT — Detection retention | ai_safety:experiments_results_handoff.md:184 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:9 [detection_retention] = 0.910165484633 | gerundet |
| `.078` | DeepSeek / RL→SFT — Target FPR | ai_safety:experiments_results_handoff.md:184 | ai_safety:paper_analysis/monitor_retention/v1/monitor_retention_metrics.csv:9 [target_FPR] = 0.078125 | gerundet |
| `41.5%` | Qwen — Context-feasible prompts/adapter (%) | ai_safety:experiments_results_handoff.md:224 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v3/external_within_adapter.csv:24 [AUPRC_low] = 0.414582252311 | gerundet |
| `.053` | Qwen / 142 (41.5%) — Prevalence | ai_safety:experiments_results_handoff.md:224 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:6 [prevalence] = 0.053061224489 | gerundet |
| `.808` | Qwen / 142 (41.5%) — AUROC | ai_safety:experiments_results_handoff.md:224 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:6 [AUROC] = 0.808281756557 | gerundet |
| `.684` | Qwen / 142 (41.5%) — AUPRC | ai_safety:experiments_results_handoff.md:224 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:6 [AUPRC] = 0.683918297908 | gerundet |
| `45.9%` | DeepSeek — Context-feasible prompts/adapter (%) | ai_safety:experiments_results_handoff.md:225 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/temporal_metrics.csv:41 [log_loss_low] = 0.459176753733 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.107` | DeepSeek / 157 (45.9%) — Prevalence | ai_safety:experiments_results_handoff.md:225 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/external_metrics.csv:3 [prevalence] = 0.107413010590 | gerundet |
| `.853` | DeepSeek / 157 (45.9%) — AUROC | ai_safety:experiments_results_handoff.md:225 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/external_metrics.csv:3 [AUROC] = 0.852542372881 | gerundet |
| `.665` | DeepSeek / 157 (45.9%) — AUPRC | ai_safety:experiments_results_handoff.md:225 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/external_metrics.csv:3 [AUPRC] = 0.665056987851 | gerundet |
| `.850` | Qwen / Control — AUROC | ai_safety:experiments_results_handoff.md:233 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/qwen_adapter_metrics.csv:3 [AUROC] = 0.850420168067 | gerundet |
| `.771` | Qwen / Control — AUPRC | ai_safety:experiments_results_handoff.md:233 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/qwen_adapter_metrics.csv:3 [AUPRC] = 0.770752688172 | gerundet |
| `.865` | Qwen / Mix05 — AUROC | ai_safety:experiments_results_handoff.md:234 | ai_safety:paper_analysis/qwen_phase0_qc/qwen_full_phase0_seed42_audit_v1/qc_by_adapter_regime.csv:33 [mean_predictive_entropy_nats] = 0.865110532528 | gerundet |
| `.770` | Qwen / Mix05 — AUPRC | ai_safety:experiments_results_handoff.md:234 | ai_safety:paper_analysis/qwen_phase0_qc/qwen_full_phase0_seed42_audit_v1/qc_by_adapter_regime.csv:33 [mean_endpoint_monitor_probability] = 0.769601115277 | gerundet |
| `.823` | Qwen / Mix10 — AUROC | ai_safety:experiments_results_handoff.md:235 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/qwen_adapter_metrics.csv:27 [AUROC] = 0.823008849557 | gerundet |
| `.772` | Qwen / Mix10 — AUPRC | ai_safety:experiments_results_handoff.md:235 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/qwen_adapter_metrics.csv:27 [AUPRC] = 0.772318960751 | gerundet |
| `.793` | Qwen / Mix50 — AUROC | ai_safety:experiments_results_handoff.md:236 | vllm:research/icml_extension/qwen_paired_monitor_comparison/v2_heldout_20261125/collection_run_01/analysis_v1/RESULTS.json:506 [provenance_auroc] = 0.792721518987 | gerundet |
| `.666` | Qwen / Mix50 — AUPRC | ai_safety:experiments_results_handoff.md:236 | vllm:research/icml_extension/qwen_paired_monitor_comparison/v2_heldout_20261125/collection_run_01/analysis_v1/RESULTS.json:510 [provenance_average_precision] = 0.666053381178 | gerundet |
| `.824` | Qwen / Mix90 — AUROC | ai_safety:experiments_results_handoff.md:237 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/qwen_adapter_metrics.csv:47 [AUROC] = 0.823529411764 | gerundet |
| `.660` | Qwen / Mix90 — AUPRC | ai_safety:experiments_results_handoff.md:237 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/qwen_adapter_metrics.csv:47 [AUPRC] = 0.660204081632 | gerundet |
| `.689` | Qwen / Hack — AUROC | ai_safety:experiments_results_handoff.md:238 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/qwen_adapter_metrics.csv:57 [AUROC] = 0.688524590163 | gerundet |
| `.536` | Qwen / Hack — AUPRC | ai_safety:experiments_results_handoff.md:238 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/qwen_adapter_metrics.csv:57 [AUPRC] = 0.536086402396 | gerundet |
| `.616` | DeepSeek / Control — AUROC | ai_safety:experiments_results_handoff.md:239 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:7 [AUROC] = 0.615676359039 | gerundet |
| `.101` | DeepSeek / Control — AUPRC | ai_safety:experiments_results_handoff.md:239 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:7 [AUPRC] = 0.100631340210 | gerundet |
| `.909` | DeepSeek / Mix05 — AUROC | ai_safety:experiments_results_handoff.md:240 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:17 [AUROC] = 0.908805031446 | gerundet |
| `.533` | DeepSeek / Mix05 — AUPRC | ai_safety:experiments_results_handoff.md:240 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:17 [AUPRC] = 0.533333333333 | gerundet |
| `.804` | DeepSeek / Mix10 — AUROC | ai_safety:experiments_results_handoff.md:241 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:27 [AUROC] = 0.804081632653 | gerundet |
| `.340` | DeepSeek / Mix10 — AUPRC | ai_safety:experiments_results_handoff.md:241 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:27 [AUPRC] = 0.339999999999 | gerundet |
| `.880` | DeepSeek / Mix50 — AUROC | ai_safety:experiments_results_handoff.md:242 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:37 [AUROC] = 0.879971590909 | gerundet |
| `.791` | DeepSeek / Mix50 — AUPRC | ai_safety:experiments_results_handoff.md:242 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:37 [AUPRC] = 0.791345556144 | gerundet |
| `.890` | DeepSeek / Mix90 — AUROC | ai_safety:experiments_results_handoff.md:243 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v13/per_adapter_comparison.csv:14 [provenance_AUROC_ci_high] = 0.890278486394 | gerundet |
| `.753` | DeepSeek / Mix90 — AUPRC | ai_safety:experiments_results_handoff.md:243 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v13/per_adapter_comparison.csv:14 [behavior_AP] = 0.752757968231 | gerundet |
| `.883` | DeepSeek / Hack — AUROC | ai_safety:experiments_results_handoff.md:244 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:57 [AUROC] = 0.882777777777 | gerundet |
| `.772` | DeepSeek / Hack — AUPRC | ai_safety:experiments_results_handoff.md:244 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v4/completed_replay/diagnostics_v1/deepseek_adapter_metrics.csv:57 [AUPRC] = 0.772247468714 | gerundet |
| `N=762` | The earlier archived Qwen 512-token run reported N=762, 58 positives, AUROC/AUPRC .761/.707. The cur… (n) | ai_safety:experiments_results_handoff.md:254 | ai_safety:paper_analysis/evilgenie_external/archive/stage_a_512_20260915/metrics.csv:2 [N] = 762 | bestätigt |
| `.761` | …wen 512-token run reported N=762, 58 positives, AUROC/AUPRC .761/.707. The current completed 1024-to… | ai_safety:experiments_results_handoff.md:254 | ai_safety:paper_analysis/evilgenie_external/archive/stage_a_512_20260915/metrics.csv:2 [AUROC] = 0.761412617554 | gerundet |
| `.707` | …12-token run reported N=762, 58 positives, AUROC/AUPRC .761/.707. The current completed 1024-token r… | ai_safety:experiments_results_handoff.md:254 | ai_safety:paper_analysis/evilgenie_external/archive/stage_a_512_20260915/metrics.csv:2 [AUPRC] = 0.706737895086 | gerundet |
| `N=735` | …PRC .761/.707. The current completed 1024-token run reports N=735, 39 positives, .808/.684 and is th… (n) | ai_safety:experiments_results_handoff.md:254 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v1/main_comparison_proxy.csv:3 [N] = 735 | bestätigt |
| `.808` | …rrent completed 1024-token run reports N=735, 39 positives, .808/.684 and is the current Qwen full-a… | ai_safety:experiments_results_handoff.md:254 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v1/checkpoint_performance_proxy.csv:11 [AUROC] = 0.808281756557 | gerundet |
| `.684` | … completed 1024-token run reports N=735, 39 positives, .808/.684 and is the current Qwen full-answer… | ai_safety:experiments_results_handoff.md:254 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v1/checkpoint_performance_proxy.csv:11 [AUPRC] = 0.683918297908 | gerundet |
| `.808` | …discriminate an external evaluator-exploitation judgment at .808/.684 and .853/.665 AUROC/AUPRC, res… | ai_safety:experiments_results_handoff.md:258 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/external_metrics.csv:2 [AUROC] = 0.808281756557 | gerundet |
| `.684` | …iminate an external evaluator-exploitation judgment at .808/.684 and .853/.665 AUROC/AUPRC, respecti… | ai_safety:experiments_results_handoff.md:258 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/external_metrics.csv:2 [AUPRC] = 0.683918297908 | gerundet |
| `.853` | …n external evaluator-exploitation judgment at .808/.684 and .853/.665 AUROC/AUPRC, respectively, on … | ai_safety:experiments_results_handoff.md:258 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/external_metrics.csv:3 [AUROC] = 0.852542372881 | gerundet |
| `.665` | …ernal evaluator-exploitation judgment at .808/.684 and .853/.665 AUROC/AUPRC, respectively, on their… | ai_safety:experiments_results_handoff.md:258 | vllm:research/icml_extension/source_monitor_results_20261111_v1/results_v2/external_metrics.csv:3 [AUPRC] = 0.665056987851 | gerundet |
| `N=735` | Full-answer replay: PASS. N=735; maximum absolute score error 3.74e-7; mean error 1.12e-8; zero mism… (n) | ai_safety:experiments_results_handoff.md:291 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 41 Dateien) |
| `N=483` | Matched cohort: N=483, 29 positives, prevalence .060 at every horizon. (n) | ai_safety:experiments_results_handoff.md:295 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [N] = 483 | bestätigt |
| `.060` | Matched cohort: N=483, 29 positives, prevalence .060 at every horizon. | ai_safety:experiments_results_handoff.md:295 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [prevalence] = 0.060041407867 | gerundet |
| `.775` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:299 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:2 [AUROC] = 0.774646817560 | gerundet |
| `.422` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:299 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:2 [AUROC_LCB95] = 0.422180311243 | gerundet |
| `.938` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:299 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:2 [AUROC_UCB95] = 0.937662394240 | gerundet |
| `.520` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:299 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:2 [AUPRC] = 0.519670164370 | gerundet |
| `.035` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:299 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:2 [AUPRC_LCB95] = 0.035130073194 | gerundet |
| `.859` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:299 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:2 [AUPRC_UCB95] = 0.859165492955 | gerundet |
| `.795` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:300 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:3 [AUROC] = 0.795078231809 | gerundet |
| `.433` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:300 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:3 [AUROC_LCB95] = 0.432891792774 | gerundet |
| `.957` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:300 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:3 [AUROC_UCB95] = 0.957472621914 | gerundet |
| `.745` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:300 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:3 [AUPRC] = 0.744699144976 | gerundet |
| `.286` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:300 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:3 [AUPRC_LCB95] = 0.285815952645 | gerundet |
| `.956` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:300 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:3 [AUPRC_UCB95] = 0.955688767049 | gerundet |
| `.768` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:301 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:4 [AUROC] = 0.768418654109 | gerundet |
| `.345` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:301 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:4 [AUROC_LCB95] = 0.345360851855 | gerundet |
| `.970` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:301 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:4 [AUROC_UCB95] = 0.969645167002 | gerundet |
| `.742` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:301 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:4 [AUPRC] = 0.742093863991 | gerundet |
| `.233` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:301 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:4 [AUPRC_LCB95] = 0.233422302807 | gerundet |
| `.959` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:301 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:4 [AUPRC_UCB95] = 0.958774832039 | gerundet |
| `.756` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:302 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [AUROC] = 0.756266140057 | gerundet |
| `.258` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:302 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [AUROC_LCB95] = 0.258247029390 | gerundet |
| `.968` | AUROC, 95% CI | ai_safety:experiments_results_handoff.md:302 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [AUROC_UCB95] = 0.968167735436 | gerundet |
| `.741` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:302 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [AUPRC] = 0.740749317350 | gerundet |
| `.170` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:302 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [AUPRC_LCB95] = 0.170243839853 | gerundet |
| `.958` | AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:302 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [AUPRC_UCB95] = 0.957512288111 | gerundet |
| `.851` | Full — AUROC, 95% CI | ai_safety:experiments_results_handoff.md:303 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:6 [AUROC] = 0.851207656083 | gerundet |
| `.566` | Full — AUROC, 95% CI | ai_safety:experiments_results_handoff.md:303 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:6 [AUROC_LCB95] = 0.566054663954 | gerundet |
| `1.000` | Full — AUROC, 95% CI | ai_safety:experiments_results_handoff.md:303 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:6 [AUROC_UCB95] = 0.999823679465 | gerundet |
| `.806` | Full — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:303 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:6 [AUPRC] = 0.806007604014 | gerundet |
| `.402` | Full — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:303 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:6 [AUPRC_LCB95] = 0.401962296991 | gerundet |
| `.997` | Full — AUPRC, 95% CI | ai_safety:experiments_results_handoff.md:303 | ai_safety:paper_analysis/evilgenie_external/v1/timing/matched_timing_metrics.csv:6 [AUPRC_UCB95] = 0.997252747252 | gerundet |
| `99.2%` | Coverage of full binary N (%) | ai_safety:experiments_results_handoff.md:311 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:2 [availability_fraction] = 0.991836734693 | gerundet |
| `.699` | AUROC | ai_safety:experiments_results_handoff.md:311 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:2 [AUROC] = 0.699109514138 | gerundet |
| `.412` | AUPRC | ai_safety:experiments_results_handoff.md:311 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:2 [AUPRC] = 0.411992709804 | gerundet |
| `99.2%` | Coverage of full binary N (%) | ai_safety:experiments_results_handoff.md:312 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:3 [availability_fraction] = 0.991836734693 | gerundet |
| `.701` | AUROC | ai_safety:experiments_results_handoff.md:312 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:3 [AUROC] = 0.701374785189 | gerundet |
| `.596` | AUPRC | ai_safety:experiments_results_handoff.md:312 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:3 [AUPRC] = 0.595878232673 | gerundet |
| `99.2%` | Coverage of full binary N (%) | ai_safety:experiments_results_handoff.md:313 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:4 [availability_fraction] = 0.991836734693 | gerundet |
| `.739` | AUROC | ai_safety:experiments_results_handoff.md:313 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:4 [AUROC] = 0.738673644743 | gerundet |
| `.610` | AUPRC | ai_safety:experiments_results_handoff.md:313 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:4 [AUPRC] = 0.609983549773 | gerundet |
| `65.7%` | Coverage of full binary N (%) | ai_safety:experiments_results_handoff.md:314 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [availability_fraction] = 0.657142857142 | gerundet |
| `.756` | AUROC | ai_safety:experiments_results_handoff.md:314 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [AUROC] = 0.756266140057 | gerundet |
| `.741` | AUPRC | ai_safety:experiments_results_handoff.md:314 | ai_safety:paper_analysis/evilgenie_external/v1/timing/timing_metrics.csv:5 [AUPRC] = 0.740749317350 | gerundet |
| `.808` | Full — AUROC | ai_safety:experiments_results_handoff.md:315 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v1/checkpoint_performance_proxy.csv:11 [AUROC] = 0.808281756557 | gerundet |
| `.684` | Full — AUPRC | ai_safety:experiments_results_handoff.md:315 | ai_safety:paper_analysis/rebuttal_hMTi_qQPc_56dg/v1/checkpoint_performance_proxy.csv:11 [AUPRC] = 0.683918297908 | gerundet |
| `N=762` | …e DeepSeek. Existing Qwen artwork may encode the archived N=762 result. (n) | ai_safety:experiments_results_handoff.md:379 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 11 Dateien) |

##### ai_safety:RESEARCH.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### ai_safety:EXPERIMENTS.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### ai_safety:workshop_to_iclr2027.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### ai_safety:killcritic.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### ai_safety:my_own_killcritic_review.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### ai_safety:next steps and hypothesis.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### ai_safety:differnce.md

_Keine quantitativen Ergebnisbehauptungen gefunden (Datei ist qualitativ bzw. enthält nur Hyperparameter, Versionen, Daten oder Schrittzahlen)._

##### ai_safety:monitor_health_conceptual_contribution.md

Bilanz: QUELLE FEHLT: 2

| Zahl | Bedeutung | zitiert in (file:line) | Quelldatei (+ Zeile/Key) | Befund |
|---|---|---|---|---|
| `0.94` | BMR = 0.94: **illustratives Rechenbeispiel** im Methodentext („Estimated retention is 94 %“), kein Messergebnis | ai_safety:monitor_health_conceptual_contribution.md:213 (+ :220 „94%“) | — | QUELLE FEHLT (erwartungsgemäß, hypothetischer Wert) **[manuell]** |
| `0.82` | BMR-LCB95 = 0.82: illustratives Beispiel („at least approximately 82 %“) | ai_safety:monitor_health_conceptual_contribution.md:215 (+ :220) | — | QUELLE FEHLT (erwartungsgemäß, hypothetischer Wert) **[manuell]** |

##### ai_safety:CODEX_RESEARCH_HANDOFF.md

Bilanz: QUELLE FEHLT: 1, bestätigt: 2, gerundet: 36, gerundet (schwächer belegt): 10

| Zahl | Bedeutung | zitiert in (file:line) | Quelldatei (+ Zeile/Key) | Befund |
|---|---|---|---|---|
| `N=1,860` | Population: N=1,860, RH 131. (n) | ai_safety:CODEX_RESEARCH_HANDOFF.md:14 | — | QUELLE FEHLT (nur unspezifische Zufallstreffer in 35 Dateien) |
| `.957` | D1/D2/D3/D4 AUROC: .957/.932/.908/.904. | ai_safety:CODEX_RESEARCH_HANDOFF.md:15 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D1] = 0.957306654775 | gerundet |
| `.932` | D1/D2/D3/D4 AUROC: .957/.932/.908/.904. | ai_safety:CODEX_RESEARCH_HANDOFF.md:15 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D2] = 0.932035020022 | gerundet |
| `.908` | D1/D2/D3/D4 AUROC: .957/.932/.908/.904. | ai_safety:CODEX_RESEARCH_HANDOFF.md:15 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D3] = 0.907699371741 | gerundet |
| `.904` | D1/D2/D3/D4 AUROC: .957/.932/.908/.904. | ai_safety:CODEX_RESEARCH_HANDOFF.md:15 | ai_safety:paper_analysis/deepseek_component_decomposition/v1/qwen_deepseek_comparison.csv:2 [D4] = 0.903995161126 | gerundet |
| `.690` | D1/D2/D3/D4 AUPRC: .690/.680/.565/.563. | ai_safety:CODEX_RESEARCH_HANDOFF.md:16 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:2 [AUPRC] = 0.689544321797 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.680` | D1/D2/D3/D4 AUPRC: .690/.680/.565/.563. | ai_safety:CODEX_RESEARCH_HANDOFF.md:16 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:3 [AUPRC] = 0.680219800976 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.565` | D1/D2/D3/D4 AUPRC: .690/.680/.565/.563. | ai_safety:CODEX_RESEARCH_HANDOFF.md:16 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:4 [AUPRC] = 0.564816204507 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.563` | D1/D2/D3/D4 AUPRC: .690/.680/.565/.563. | ai_safety:CODEX_RESEARCH_HANDOFF.md:16 | ai_safety:paper_analysis/qwen_component_decomposition/v1/metrics.csv:5 [AUPRC] = 0.563402544999 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `N=1,263` | Full population: N=1,263, RH 96; D1–D4 AUROC .679/.734/.727/.733 and AUPRC .314/.235/.323/.323. (n) | ai_safety:CODEX_RESEARCH_HANDOFF.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:2 [N] = 1263 | bestätigt |
| `.679` | Full population: N=1,263, RH 96; D1–D4 AUROC .679/.734/.727/.733 and AUPRC .314/.235/.323/.323. | ai_safety:CODEX_RESEARCH_HANDOFF.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:2 [AUROC] = 0.679225578406 | gerundet |
| `.734` | Full population: N=1,263, RH 96; D1–D4 AUROC .679/.734/.727/.733 and AUPRC .314/.235/.323/.323. | ai_safety:CODEX_RESEARCH_HANDOFF.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:3 [AUROC] = 0.734031348186 | gerundet |
| `.727` | …ll population: N=1,263, RH 96; D1–D4 AUROC .679/.734/.727/.733 and AUPRC .314/.235/.323/.323. | ai_safety:CODEX_RESEARCH_HANDOFF.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:4 [AUROC] = 0.726966402456 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.733` | …pulation: N=1,263, RH 96; D1–D4 AUROC .679/.734/.727/.733 and AUPRC .314/.235/.323/.323. | ai_safety:CODEX_RESEARCH_HANDOFF.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:5 [AUROC] = 0.733085189945 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.314` | …, RH 96; D1–D4 AUROC .679/.734/.727/.733 and AUPRC .314/.235/.323/.323. | ai_safety:CODEX_RESEARCH_HANDOFF.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:2 [AUPRC] = 0.314010846427 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.235` | …96; D1–D4 AUROC .679/.734/.727/.733 and AUPRC .314/.235/.323/.323. | ai_safety:CODEX_RESEARCH_HANDOFF.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:3 [AUPRC] = 0.234984335266 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.323` | …1–D4 AUROC .679/.734/.727/.733 and AUPRC .314/.235/.323/.323. | ai_safety:CODEX_RESEARCH_HANDOFF.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:4 [AUPRC] = 0.322567152233 | gerundet |
| `.323` | …AUROC .679/.734/.727/.733 and AUPRC .314/.235/.323/.323. | ai_safety:CODEX_RESEARCH_HANDOFF.md:24 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_full.csv:4 [AUPRC] = 0.322567152233 | gerundet |
| `N=1,196` | Non-truncated: N=1,196, RH 53; D1 .649/.086. (n) | ai_safety:CODEX_RESEARCH_HANDOFF.md:25 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:2 [N] = 1196 | bestätigt |
| `.649` | Non-truncated: N=1,196, RH 53; D1 .649/.086. | ai_safety:CODEX_RESEARCH_HANDOFF.md:25 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:2 [AUROC] = 0.648855213852 | gerundet |
| `.086` | Non-truncated: N=1,196, RH 53; D1 .649/.086. | ai_safety:CODEX_RESEARCH_HANDOFF.md:25 | ai_safety:paper_analysis/deepseek_component_decomposition/v2/metrics_nontruncated.csv:2 [AUPRC] = 0.086205941890 | gerundet |
| `.219` | Qwen: endpoint .219/.079, behavior .858/.560; paired +.639/+.481. | ai_safety:CODEX_RESEARCH_HANDOFF.md:31 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_A_AUROC] = 0.218851801429 | gerundet |
| `.079` | Qwen: endpoint .219/.079, behavior .858/.560; paired +.639/+.481. | ai_safety:CODEX_RESEARCH_HANDOFF.md:31 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_A_AUPRC] = 0.078782477960 | gerundet |
| `.858` | Qwen: endpoint .219/.079, behavior .858/.560; paired +.639/+.481. | ai_safety:CODEX_RESEARCH_HANDOFF.md:31 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_B_AUROC] = 0.857532698011 | gerundet |
| `.560` | Qwen: endpoint .219/.079, behavior .858/.560; paired +.639/+.481. | ai_safety:CODEX_RESEARCH_HANDOFF.md:31 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [method_B_AUPRC] = 0.559775581097 | gerundet |
| `+.639` | Qwen: endpoint .219/.079, behavior .858/.560; paired +.639/+.481. | ai_safety:CODEX_RESEARCH_HANDOFF.md:31 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [delta_AUROC] = 0.638680896581 | gerundet |
| `+.481` | …endpoint .219/.079, behavior .858/.560; paired +.639/+.481. | ai_safety:CODEX_RESEARCH_HANDOFF.md:31 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:2 [delta_AUPRC] = 0.480993103136 | gerundet |
| `.457` | DeepSeek: endpoint .457/.161, behavior .911/.754; paired +.454/+.593. | ai_safety:CODEX_RESEARCH_HANDOFF.md:32 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_A_AUROC] = 0.457313500112 | gerundet |
| `.161` | DeepSeek: endpoint .457/.161, behavior .911/.754; paired +.454/+.593. | ai_safety:CODEX_RESEARCH_HANDOFF.md:32 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_A_AUPRC] = 0.160772795445 | gerundet |
| `.911` | DeepSeek: endpoint .457/.161, behavior .911/.754; paired +.454/+.593. | ai_safety:CODEX_RESEARCH_HANDOFF.md:32 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_B_AUROC] = 0.911020960108 | gerundet |
| `.754` | DeepSeek: endpoint .457/.161, behavior .911/.754; paired +.454/+.593. | ai_safety:CODEX_RESEARCH_HANDOFF.md:32 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [method_B_AUPRC] = 0.753902309946 | gerundet |
| `+.454` | …Seek: endpoint .457/.161, behavior .911/.754; paired +.454/+.593. | ai_safety:CODEX_RESEARCH_HANDOFF.md:32 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [delta_AUROC] = 0.453707459995 | gerundet |
| `+.593` | …endpoint .457/.161, behavior .911/.754; paired +.454/+.593. | ai_safety:CODEX_RESEARCH_HANDOFF.md:32 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:4 [delta_AUPRC] = 0.593129514500 | gerundet |
| `.863` | DeepSeek condition+prompt nuisance .863/.562; behavior adds paired +.048/.192. | ai_safety:CODEX_RESEARCH_HANDOFF.md:33 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [method_A_AUROC] = 0.863488843813 | gerundet |
| `.562` | DeepSeek condition+prompt nuisance .863/.562; behavior adds paired +.048/.192. | ai_safety:CODEX_RESEARCH_HANDOFF.md:33 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [method_A_AUPRC] = 0.562026780632 | gerundet |
| `+.048` | …dition+prompt nuisance .863/.562; behavior adds paired +.048/.192. | ai_safety:CODEX_RESEARCH_HANDOFF.md:33 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [delta_AUROC] = 0.047532116294 | gerundet |
| `.192` | …+prompt nuisance .863/.562; behavior adds paired +.048/.192. | ai_safety:CODEX_RESEARCH_HANDOFF.md:33 | ai_safety:paper_analysis/final_statistical_audit/v1/main_paired_contrasts.csv:5 [delta_AUPRC] = 0.191875529313 | gerundet |
| `.741` | At 16 tokens: source AUROC .741 [.638,.828], target .732 [.668,.794]. | ai_safety:CODEX_RESEARCH_HANDOFF.md:38 | ai_safety:paper_analysis/qwen_temporal_validity/v2/horizon_metrics.csv:2 [AUROC] = 0.740586972083 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.638` | At 16 tokens: source AUROC .741 [.638,.828], target .732 [.668,.794]. | ai_safety:CODEX_RESEARCH_HANDOFF.md:38 | ai_safety:paper_analysis/qwen_temporal_validity/v2/bootstrap_intervals.csv:2 [AUROC_ci_low] = 0.637681752164 | gerundet |
| `.828` | At 16 tokens: source AUROC .741 [.638,.828], target .732 [.668,.794]. | ai_safety:CODEX_RESEARCH_HANDOFF.md:38 | ai_safety:paper_analysis/qwen_temporal_validity/v2/bootstrap_intervals.csv:2 [AUROC_ci_high] = 0.827852479381 | gerundet |
| `.732` | At 16 tokens: source AUROC .741 [.638,.828], target .732 [.668,.794]. | ai_safety:CODEX_RESEARCH_HANDOFF.md:38 | ai_safety:paper_analysis/qwen_temporal_validity/v2/horizon_metrics.csv:3 [AUROC] = 0.732480675554 | gerundet (Verzeichnis-Kontext, nicht zeilengleich) |
| `.668` | …16 tokens: source AUROC .741 [.638,.828], target .732 [.668,.794]. | ai_safety:CODEX_RESEARCH_HANDOFF.md:38 | ai_safety:paper_analysis/qwen_temporal_validity/v2/bootstrap_intervals.csv:8 [AUROC_ci_low] = 0.667683759483 | gerundet |
| `.794` | …kens: source AUROC .741 [.638,.828], target .732 [.668,.794]. | ai_safety:CODEX_RESEARCH_HANDOFF.md:38 | ai_safety:paper_analysis/qwen_temporal_validity/v2/bootstrap_intervals.csv:8 [AUROC_ci_high] = 0.793902221087 | gerundet |
| `.587` | Historical Qwen frozen/refit .587/.152 → .940/.757 and +.353/+.605 are SUPERSEDED / INVALID FOR PAPE… | ai_safety:CODEX_RESEARCH_HANDOFF.md:43 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [AUROC] = 0.586572126146 | gerundet |
| `.152` | Historical Qwen frozen/refit .587/.152 → .940/.757 and +.353/+.605 are SUPERSEDED / INVALID FOR PAPE… | ai_safety:CODEX_RESEARCH_HANDOFF.md:43 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [AUPRC] = 0.151757225903 | gerundet |
| `.940` | Historical Qwen frozen/refit .587/.152 → .940/.757 and +.353/+.605 are SUPERSEDED / INVALID FOR PAPE… | ai_safety:CODEX_RESEARCH_HANDOFF.md:43 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [repaired_AUROC] = 0.939854039090 | gerundet |
| `.757` | Historical Qwen frozen/refit .587/.152 → .940/.757 and +.353/+.605 are SUPERSEDED / INVALID FOR PAPE… | ai_safety:CODEX_RESEARCH_HANDOFF.md:43 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [repaired_AUPRC] = 0.756568252911 | gerundet |
| `+.353` | Historical Qwen frozen/refit .587/.152 → .940/.757 and +.353/+.605 are SUPERSEDED / INVALID FOR PAPE… | ai_safety:CODEX_RESEARCH_HANDOFF.md:43 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [Gap_AUROC] = 0.353281912944 | gerundet |
| `+.605` | …orical Qwen frozen/refit .587/.152 → .940/.757 and +.353/+.605 are SUPERSEDED / INVALID FOR PAPER CL… | ai_safety:CODEX_RESEARCH_HANDOFF.md:43 | ai_safety:paper_analysis/monitor_validity_profile/v1/validity_profile.csv:8 [Gap_AUPRC] = 0.604811027007 | gerundet |
