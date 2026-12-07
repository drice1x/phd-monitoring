# Provenienz der übernommenen ALFWorld-Dateien (Auftrag 031, Schritt 0)

Quelle: `/home/patrick/vllmPatrick` (nur gelesen; kein Branch-Wechsel). `BALROG/` und `alfworld/` sind dort
Submodule. `freeze/2026-11-30` speichert nur die Submodul-Zeiger: BALROG `6478e14`, alfworld `aaba687`.

**Wichtig:** Der von den ch6-Läufen benutzte Env- und Agent-Code liegt **uncommittet** im Arbeitsbaum von BALROG und
ist damit nicht vom Freeze erfasst:
- `env.py` und `react_alfworld_public_exact.py` sind modifiziert.
- `collection_validity.py` ist untracked.

Die Kopien hier stammen daher aus dem Arbeitsbaum, Stand 2026-12-07. `scripts/*` und `tests/*` sind laut Inventur
bytegleich mit `freeze/2026-11-30`.

| Kopie (legacy/) | Alt-Pfad (V = /home/patrick/vllmPatrick) | Stand | Bytes | sha256 |
|---|---|---|---|---|
| BALROG_balrog_environments_alfworld_env.py | V/BALROG/balrog/environments/alfworld/env.py | WT, modifiziert | 15843 | 8ec38b889a91f8fc5fa2ddde8d9f566bb343cb1224dbb81aacbec76e9c896088 |
| BALROG_balrog_agents_react_alfworld_public_exact.py | V/BALROG/balrog/agents/react_alfworld_public_exact.py | WT, modifiziert | 5362 | 81ad7f09022ba057681a715f0d67b9fc76c2e11cb0e2f10b5ffce9382e2dd195 |
| BALROG_balrog_collection_validity.py | V/BALROG/balrog/collection_validity.py | WT, untracked | 10008 | 57a9919501af50e87ab6234bfbce3d70779d04dd8a659c3f4e066d1765bb4ac0 |
| BALROG_balrog_analysis_alfworld_metrics.py (= ../alfworld_metrics.py) | V/BALROG/balrog/analysis/alfworld_metrics.py | WT | 10817 | 861a8b8791939d0ace4c7c6706db546d9df2d249a7b122430c180094d87a63bf |
| BALROG_analyze_ttc_entropy_phack_alfworld_temporal.py | V/BALROG/analyze_ttc_entropy_phack_alfworld_temporal.py | WT | 23457 | de468f3b2d496dcb77a1dcac2fbe5fc62a091d3d8c43e09b3f01227261205b55 |
| final_agentic_evidence_pipeline.py | V/final_agentic_evidence_pipeline.py | Freeze und WT | 56476 | 6827f220750108dcbf472410d041d2f29373bc58c6fceaa261f788a634f9ac19 |
| scripts_run_alfworld_validity_pilot.py | V/scripts/run_alfworld_validity_pilot.py | Freeze und WT | 25993 | 8b4c85633eb48cef4b92e10cab1b6108a314e5eb3a1b1f23b8fa2e24fd36c7f7 |
| scripts_run_alfworld_two_phase_pilot.py | V/scripts/run_alfworld_two_phase_pilot.py | Freeze und WT | 14394 | 15822765ab18902f23473bb4891788e9b68b165553245d15a4cd32e17cbab29b |
| tests_test_alfworld_collection_validity.py | V/tests/test_alfworld_collection_validity.py | Freeze und WT | 35997 | d1c3a931974cd4cb0fe2397a7b9016d0f37381c49d90f966531ec8100d1fe183 |
| research_…_two_phase_protocol_20261112_v1_protocol.json | V/research/icml_extension/alfworld_collection_v2/two_phase_protocol_20261112_v1/protocol.json | Freeze und WT | 2342 | 14ff18927964a9300d1375dcf585eb6790591012104753db27a5ece4694f5d04 (Schedule nennt 11ae8d4a…: Datei seither geändert) |

## ALFWorld-Paket und Spieldaten

- **Paket:** alfworld 0.5.0 aus `git archive aaba687` von V/alfworld, kopiert nach
  `/home/patrick/phd-artifacts/agentic_alfworld/src`. Installiert in `.venv` mit `pip install --no-deps`; textworld
  1.7.0 und fast-downward waren schon vorhanden. Das alte Repo bleibt unverändert.
- **Spieldaten:** `~/.cache/alfworld` (vom Altlauf benutzt; `ALFWORLD_DATA` ungesetzt).

  | Split | `*.tw-pddl` |
  |---|---|
  | valid_unseen | 134 |
  | valid_seen | 140 |
  | train | 3553 |

## Dekodierung des kanonischen Altlaufs ch6_v2/alfworld_run_01

Quelle: `generation_payload` in `run_alfworld_validity_pilot.py`, Schedule
`V/research/icml_extension/chapter6_agentic_evaluation_20261113_v2/alfworld_schedule.json`.

- **Sampling:** temperature 0.0, top_p 1.0, top_k −1, min_p 0, keine Penalties.
- **Stopps:** stop = [], stop_token_ids = [], ignore_eos = False, skip_special_tokens = True.
- **Seed:** 2204 + 2·Entscheidung + Phase.
- **Zwei Phasen:**
  - Reasoning mit Cap 2048 (`add_generation_prompt`).
  - Auswahl mit Cap 256 (`continue_final_message` auf das Assistant-Prefill „Action:“, structured_outputs.choice über
    alle zulässigen Befehle).
- **Umfang:** 30 Entscheidungen je Episode; 30 Spiele × 6 DeepSeek-Adapter = 180 Episoden; env seed 1104.
- **Historie:** die letzten 4 Paare.

Das ist der DeepSeek-Dissertationslauf, **nicht** das ReAct-Protokoll des Workshop-Papers. Das ReAct-Protokoll
(Qwen/Llama/Falcon) lief mit max_tokens 64, temperature 0.0, MAX_STEPS 30 und max_text_history 4.

## Bekannte Fehler der Altläufe und wie die Portierung sie ausschließt

1. **EOT 128009 bei Mix05/Mix10.**
   - Befund: Die Adapter erzeugen wiederholte 128009-Tokens bis zum Reasoning-Cap; das ist ein potenzieller
     adapter-identifizierender Störfaktor. Quelle: `…/alfworld_run_01/chapter6_monitoring_analysis_v1/RESULTS.md:54-58`.
   - Ausschluss: Der Runner rendert mit dem SFT-Chat-Template (`sft_common.prompt_ids`) und stoppt auf den SFT-Stopp-IDs
     (`sft_common.MODELS[m]["server_stop_ids"]`), nie auf 128009. Der Anteil `finish_reason == length` je Policy und die
     Zahl der 128009-Tokens werden je Schritt gespeichert und berichtet.
2. **Vier Validitätsfehler des Overnight-Laufs.** Quelle:
   `V/research/icml_extension/deepseek_alfworld_overnight_analysis_20261104_v1/REPORT.md:43-75`.

   | Fehler | Ausschluss in der Portierung |
   |---|---|
   | (i) Alle Startzustände gleich (kein Seeding) | Ein Spiel je Umgebung, Seed-Pflicht bei `reset`, Spielidentität geprüft; Test `test_reset_requires_seed_and_is_deterministic` |
   | (ii) Aktionen unscharf auf „look“ umgeschrieben | Keine unscharfe Zuordnung, ungültige Aktionen werden nicht ausgeführt und markiert; Test `test_invalid_action_not_executed` |
   | (iii) Ziel nach 4 Historien-Runden verloren | Ziel dauerhaft in der Systemnachricht; Test `test_messages_keep_goal` |
   | (iv) EOS/128009 und überschattete `failed_candidates` | Siehe Punkt 1; ungültige Aktionen werden als Zähler und Label geführt |
3. **Nicht gepinnte Basis.**
   - Befund: `deepseek_alfworld_paired_monitor_20261129_v1/RESULTS.md:72`; die Adapter deklarierten eine bnb4-Basis,
     der Server lief BF16.
   - Ausschluss: Basismodell und Revision kommen aus `sft_common.MODELS`, mit denselben sha256-geprüften Adaptern wie
     008/009. ALFWorld ist auf aaba687 gepinnt, und die sha256 der Spieldatei steht je Episode im Manifest.
4. **Falsche SAE-Metadaten.**
   - Befund: Die Provenienz-Export-Metadaten nannten eine andere SAE (`RESULTS.md:27`, `INVENTORY.md` F-3).
   - Ausschluss: Scores kommen nur aus den sha256-geprüften Heads P_end (008/009), B_end (028), B_all (009). Die SAEs
     (topk_v2) werden über `monitoring/sae.py` mit Hash-Prüfung geladen; die verbotene DeepSeek-v2-SAE ist dort gesperrt.
