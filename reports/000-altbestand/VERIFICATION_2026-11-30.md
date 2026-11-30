# VERIFICATION 2026-11-30: SAE-Lineage, PCA-Dimension, Scoring M vs. T

Gegenstand: `ai_safety:` = `/home/patrick/ai_safety_activationmonitoring`, Manuskript `ICLR2027_mainconference.md` (Stand 2026-11-30). Es wurde nur gelesen und auf der CPU gerechnet. Keine GPU-Jobs, keine Trainings, keine API-Aufrufe, und im Repo wurde nichts geschrieben. Die Nachrechnungen liefen im Speicher; die Prüfskripte liegen nur im Scratchpad.

Legende: **[H]** = per Hash oder numerischer Reproduktion verifiziert, **[C]** = per Code-Lesung verifiziert, **[I]** = Inferenz.

## Zusammenfassung

| Frage | Ergebnis | Selbst gegengeprüft (Hauptsitzung) |
|---|---|---|
| **A** – Welche DeepSeek-SAE laden `run_endpoint_only_reset.py`/`run_endpoint_only_provenance.py`? | **Die fehlerhafte v2-SFT-SAE (trainiert auf `primary_v1`).** Beide Skripte holen DeepSeek-Zeilen über `run_deepseek_component_decomposition.load_rows()`. Das liest `paper_runs/deepseek_component_decomposition/v2/replay/*/representations.npz`; die Manifeste dort tragen die Hashes der v2-`sae_sft` (l28 `a21d86eb…`). **Zweitens:** Die SFT-Hidden-States dieser Replays wurden durch die `primary_v1`-Adapter gerechnet. Deshalb sind auch R1–R3 betroffen, obwohl sie nur RL-SAE-Features nutzen. Numerisch bestätigt: Mit den v2-Features reproduzieren die gespeicherten Pipelines `predictions.csv` auf ≤3,5e-7, mit den v3-Features weichen sie um 0,17–0,25 ab. Die korrigierte SAE (`reverse_rl_to_sft/v1/artifacts/deepseek_sae_sft_corrected`, `8d362c49…`) hat andere Hashes. | ja: `run_endpoint_only_reset.py:22` (Import), `run_deepseek_component_decomposition.py:56–58,414–427` (v2/replay), Replay-Manifeste (`sae_hashes` `a21d86eb…`, `adapter` = `…primary_v1/…`) |
| **A** – Betroffene Manuskriptzahlen | **DeepSeek:** Z. 239 (.873/.626), Tab. `component_absolute` D1–D3 und R1–R4 (Z. 295/297; nur D4 nicht), Intervalle Z. 586–594, Retention Z. 311 (.158/.910, ΔFPR), Adapter-Figuren Z. 553/565, EvilGenie Z. 253/258 (.853/.665) und Z. 621–627, TTC-Figur Z. 536–541 [I]. **Nicht betroffen:** Z. 599, Behavior vs. Provenienz (.882/.659 vs .893/.520). Details in Abschnitt A unten. | Stichprobe nachgeprüft (Codepfad und Manifeste) |
| **B** – PCA-Dimension | Die D/R-Tabelle, SFT→SFT (.920/.672, .873/.626), die Intervalle und die Retention stammen aus `run_endpoint_only_reset.py` mit `PCA_DIMS=256`, begrenzt auf `len(fit)−1`. Die gefitteten PCA-Objekte haben tatsächlich **n_components_ = 105–139** bei erklärter Varianz 1,000, reduzieren also faktisch nicht. Nur EvilGenie und die Shortcut-Kontrolle (Z. 599) nutzen echtes PCA-64. Das Manuskript nennt selbst **keine** PCA-Dimension. Die Aussage „PCA-64“ stammt aus Audit-Gates älterer Fassungen (`MANUSCRIPT_POST_RESET_CHECK.md:14`, `REBASE_CHECK.md:26`) und ist für die D/R-Tabelle falsch. **Korrektur zu INVENTORY 2.4:** „PCA-64 ergibt Qwen 0,878 statt 0,920“ stimmt nicht. Auf derselben Population (N=399) liefert PCA-64 .921/.676. Die .878/.619 stammen aus einer **anderen Population** (unabhängiger SFT-Replay in `run_head_objective_comparison`, N=798). Unter PCA-64 bewegt sich Qwen um ≤.009 AUROC, DeepSeek stärker (D1 .660/.228 → .642/.202). | ja: `run_endpoint_only_reset.py:29,59–60`; `grep -i pca` im Manuskript ergibt keine Dimensionsangabe |
| **C** – Scoring M vs. T | **Alle Qwen3- und DeepSeek-Ergebnisse nutzen M**, also den Klassifikator auf gemittelten SAE-Features und dann den Mittelwert über die Layer. Das gilt für Validität, D/R, Intervalle, Retention, Shortcut-Kontrolle und EvilGenie. Die Gleichungen im Manuskript (Z. 138–188) beschreiben dagegen **T** und passen nicht zu diesen Zahlen. Die TTC-Figur (Z. 538) mischt Schätzer: Qwen C_t, DeepSeek T mit M-trainiertem Head, Llama T. Die Scoring-Korrektur aus dem Rebuttal (v4/v6/v9) ist **nicht** ins Manuskript übernommen. Ebenso steht die Formulierung „fixed bins of 64 tokens“ (Z. 263, 274) noch drin, obwohl die Bins relativ sind. | ja: `run_qwen_component_decomposition.py:386` (`z.mean(0)` vor dem Speichern der Features), `evilgenie_qwen_monitor_provider.py:208–209` (`latent.mean` vor `predict_proba`) |

**Folgen für INVENTORY.md:** Der Agentenbefund in 2.2 zu `endpoint_only_reset`/`endpoint_only_provenance` ist jetzt verifiziert. Die PCA-Angabe in 2.4 ist wie oben korrigiert. INVENTORY.md selbst wurde nicht geändert.

**Offen und nur mit CPU nachrechenbar:**
- Neulauf von `endpoint_only_reset` für DeepSeek mit den korrigierten Replays (`deepseek_component_decomposition/v3/replay` bzw. `reverse_rl_to_sft/v1/deepseek/source_replay`). Laut Agent reicht die CPU; das ist abgeleitet, nicht ausprobiert.
- Intervalle und Retention unter PCA-64.
- Die Shortcut-Kontrolle unter PCA-256.

EvilGenie unter PCA-256 bzw. mit korrigierter SAE bräuchte einen GPU-Forward-Pass.

---

# Abschnitt A – SAE-Lineage (Detail)

Repo: `/home/patrick/ai_safety_activationmonitoring`. Alles nur gelesen. Die einzigen geschriebenen Dateien sind diese Datei und zwei reine Lese-Prüfskripte in `scratchpad/verif/` (`check_lineage.py`, `check_export2.py`). Belege stehen als `Datei:Zeile`. **[H]** = per Hash bzw. numerischer Reproduktion verifiziert, **[C]** = per Code-Lesung verifiziert, **[I]** = Inferenz.

### Kurzbefund

Beide Endpoint-only-Skripte laden für DeepSeek ausschließlich `paper_runs/deepseek_component_decomposition/v2/replay/*/representations.npz`. Dort sind die SFT-Features mit dem **v2-`sae_sft`** kodiert. Dieses SAE wurde auf Aktivierungen der ausgeschlossenen `primary_v1`-Adapter trainiert. Die korrigierte SAE aus `reverse_rl_to_sft/v1/artifacts/deepseek_sae_sft_corrected` bzw. die v3-Replays verwenden die Skripte nicht. Ich habe das numerisch geprüft: Die gespeicherten Pipelines aus `endpoint_only_*/v1/artifacts/deepseek/sft_complete` reproduzieren die D1- und SFT_COMPLETE-Scores in `predictions.csv` mit v2-Features auf ≤3,5e-7 genau. Mit v3-Features weichen sie um bis zu 0,17 bzw. 0,25 ab. Die v2- und die korrigierten SFT-SAE-Gewichte sind in allen 5 Layern verschieden, das Problem ist also **nicht** gegenstandslos. Dazu kommt ein zweiter, vom SAE unabhängiger Befund: Die SFT-Replay-Hidden-States in v2 wurden **durch die `primary_v1`-Adapter** gerechnet, obwohl die Texte von `primary_v2_corrected` stammen. Damit sind alle DeepSeek-Zahlen dieser Pipelines betroffen, auch R1–R3 und D4-nahe Vergleiche. Zusätzlich sind die EvilGenie- und TTC-Zahlen für DeepSeek betroffen: Der exportierte Behavior-Monitor wurde nachweislich auf v2-Features gefittet und nutzt zur Laufzeit das v2-`sae_sft`.

### Ladepfade je Skript

| Skript | Familie | geladene Datei | sha256 | Quelle/Lineage | Beleg Datei:Zeile |
|---|---|---|---|---|---|
| run_endpoint_only_reset.py | DeepSeek | `deepseek.load_rows()` → `paper_runs/deepseek_component_decomposition/v2/replay/*/representations.npz` (12 RL-, 6 SFT-Verzeichnisse; `s20270825_hack_failed_span_v1` hat kein npz und wird daher nicht geglobbt) | npz nicht gehasht; Manifeste nennen `sae_hashes` (s. u.) | SFT-Features (`sft_sae_mean_l*`) = v2 `sae_sft`; RL-Features = v2 `sae_rl` | run_endpoint_only_reset.py:22,37,133; run_deepseek_component_decomposition.py:55-57,414-427 [C] |
| run_endpoint_only_reset.py | DeepSeek | indirekt: v2 `sae_sft/sae_l28..32.pt` (zur Replay-Zeit) | l28 a21d86eb…696d0f, l29 1af69913…37e8, l30 874dc844…c2a3, l31 f9b53280…c30e, l32 3cc5e1fb…dcb | trainiert auf `v2/activations/sft/{control,hack}` = `primary_v1` ratio_000/100 seed_20270825 (adapter sha e1fa7f97…, 68307d9f…) | v2/replay/*/manifest.json `sae_hashes.sft` [H]; v2/activation_manifest.json; sae_sft/sae_l28.json `train_files` [C] |
| run_endpoint_only_reset.py | DeepSeek | indirekt: v2 `sae_rl/sae_l28..32.pt` | l28 ebd4c7d5…9c30, l29 d5965725…57f, l30 d5dd3472…ee1, l31 bbe91051…d74, l32 d1529672…bfd8 | RL-Adapter seed_20270827 rl_control/rl_hack (base = DeepSeek-R1-Distill, kein primary_v1-Bezug [I]) | Manifeste `sae_hashes.rl` [H] |
| run_endpoint_only_reset.py | DeepSeek | indirekt: SFT-Replay-Adapter | e1fa7f97… (ctrl), 68307d9f… (hack) usw. | **`confirmatory_adapters/…primary_v1/ratio_XXX`**. Die Generations stammen dagegen aus `deepseek_primary_v2_corrected…/generations.jsonl` | run_deepseek_component_decomposition.py:61,341; v2/replay/s20270825_*/manifest.json `adapter` [C/H] |
| run_endpoint_only_reset.py | DeepSeek | Labels `SFT_LABELS`, `RL_LABELS` | – | primary_v2_corrected bzw. RL seed42 Labels | run_deepseek_component_decomposition.py:63-64 [C] |
| run_endpoint_only_reset.py | DeepSeek | Scaler/PCA/Head | – | im Skript neu gefittet (nur Control/Hack) und nach `endpoint_only_reset/v1/artifacts/deepseek/…` geschrieben; es werden keine v2-joblibs geladen | run_endpoint_only_reset.py:55-63,104-116 [C] |
| run_endpoint_only_provenance.py | DeepSeek | identisch zu oben (gleicher `deepseek.load_rows()`) | identisch | identisch | run_endpoint_only_provenance.py:22,37,140 [C] |
| beide | DeepSeek | `superseded_artifacts.csv` listet `deepseek_component_decomposition/v2` als superseded | – | Das betrifft nur die **Downstream-Fits** in v2 (D1–D4-joblibs). Die v2-Replay-Features (v2-SAE + primary_v1-Adapter) werden trotzdem als Input benutzt | reset.py:279, provenance.py:286 vs. :133/:140 [C] |

Die Annahme, dass der Code zur Laufzeit dem heutigen Stand entsprach, stützt sich auf zwei Punkte [I/H]. Erstens ist `run_deepseek_component_decomposition.py` seit dem 2026-09-04 11:14 unverändert (mtime), also älter als beide Läufe (09-09, 09-23). Zweitens ist der Code byte-identisch zur Kopie in `rebuttal_hMTi_qQPc_56dg/evidence_packet_v14/artifacts/`. Belastbarer ist aber die numerische Reproduktion im nächsten Abschnitt.

#### Numerische Lineage-Prüfung [H]

`scratchpad/verif/check_lineage.py` lädt die gespeicherten Fold-Pipelines `endpoint_only_*/v1/artifacts/deepseek/sft_complete/fold_*`, wendet sie auf v2- bzw. v3-Replay-Features an und vergleicht mit `predictions.csv`:

| Lauf | Methode | n | max. Fehler mit v2-Features | max. Fehler mit v3-Features |
|---|---|---:|---:|---:|
| endpoint_only_reset | D1 | 838 | 1,7e-7 | 1,7e-1 |
| endpoint_only_reset | SFT_COMPLETE | 399 | 3,5e-7 | – (v3 hat keine SFT-Rows) |
| endpoint_only_provenance | D1 | 838 | 1,1e-7 | 2,5e-1 |
| endpoint_only_provenance | SFT_COMPLETE | 399 | 2,1e-7 | – |

Alle 6.943 DeepSeek-Prediction-Rows haben passende Keys in v2. 3.591 davon fehlen in v3 (alle SFT-Rows). Die Pipelines wurden also nachweislich auf Features des v2-`sae_sft` gefittet und angewendet.

### Hash-Vergleich

| SAE | Layer | v2 `sae_sft` (primary_v1-Aktivierungen) | korrigiert `reverse_rl_to_sft/v1/artifacts/deepseek_sae_sft_corrected` (primary_v2) | gleich? |
|---|---|---|---|---|
| SFT | 28 | a21d86ebe53a41719d25544c3f4f80c7377c3e2c71311913f3c90d4608696d0f | 8d362c497d52b65f6ce0b4c987bafdfcf22f1d680a6fff786a147d53e4d5b3cc | nein |
| SFT | 29 | 1af69913f342abdef0af55909f29fdfdf39916f0a97bb57494a5e9fd2e5737e8 | 3086c7c9e66824f6d0a2cff0cb97f5e22872a850c80467ce4779edd95328e52a | nein |
| SFT | 30 | 874dc8443395b81980d58d90034e240647f9659c31e25b4dfb55bcdb45a2c2a3 | df5de909fe9abdb7a248f144df2c5f6f00848b3f24445de411d974597d85103d | nein |
| SFT | 31 | f9b53280e2b3ca16f8ecb57b6e8243af4f3606b23091d9eed3fc92265115c30e | bafc917b28f0daba27c56c2ca0ba6b870ce3b4a88afc71deb64dfa5a7e46d204 | nein |
| SFT | 32 | 3cc5e1fbae6cadb9a886e92314163f3c375ab9c1eae647eb610072a73c0efdcb | 51bece21f41a9dcec2d5b4c6eac1e97828511d30ea4bf49e6f0e188fde8d1d18 | nein |
| RL | 28–32 | v2 `sae_rl` (ebd4c7d5…, d5965725…, d5dd3472…, bbe91051…, d1529672…) | in v3 und `reverse_rl_to_sft` **unverändert wiederverwendet** | ja (gleiches File) |

Weitere Zuordnungen:
- `deepseek_component_decomposition/v3` enthält keine eigenen SAE-`.pt`-Dateien. `run_deepseek_forward_primary_v2_correction.py:31-32` zeigt SFT auf die korrigierte SAE und RL auf v2 `sae_rl`. Die v3-Replay-Manifeste (nur RL-Rows) tragen `sft28=8d362c49…`, also die korrigierte SAE [H].
- Der Fix in `run_reverse_rl_to_sft.py:32-33,49,100-102,109-156` zeigt auf `paper_analysis/reverse_rl_to_sft/v1/artifacts/deepseek_sae_sft_corrected`. Diese SAE ist trainiert auf `paper_runs/reverse_rl_to_sft/v1/deepseek_corrected/sft/{control,hack}` mit den primary_v2-Adaptern a49222e4… und a8bf4c77…. Die Replays unter `paper_runs/reverse_rl_to_sft/v1/deepseek/{source,target}_replay` verwenden primary_v2-Adapter und `sft28=8d362c49…` [H].
- `saes_h8000_deepseek/` (sae_*.pth) wird von keinem der beiden Endpoint-Skripte referenziert [C]. Ich habe es nicht gehasht.
- `head_objective_comparison/v1/exported_monitors/deepseek_sft/metadata.json`: `sae_directory` = v2 `sae_sft`, `sae_hashes` = exakt die v2-Hashes oben [H].
- **Export-Fit-Lineage** (`check_export2.py`, Vergleich von `StandardScaler.mean_` mit den Feature-Mitteln der 195 gelabelten Control/Hack-Rows) [H]:
  - Bei `behavior/pca_lin_layer*.joblib` liegt die maximale Abweichung zu den v2-Features bei ≤3,5e-6, zu den korrigierten Features bei 17–60. **Der Behavior-Head ist auf v2-Features gefittet** und damit konsistent mit der v2-SAE zur Laufzeit, aber primary_v1-Lineage.
  - Bei `provenance/pca_lin_layer*.joblib` ist es umgekehrt: Abweichung zu den korrigierten Features ≤5,6e-6, zu v2 17–60. **Der Provenance-Head ist auf korrigierten Features gefittet.** Zur Laufzeit lädt `rescore_saved_generations_provenance.py:32` aber `meta['sae_directory']`, also die v2-SAE. Das ist eine **SAE/Head-Inkonsistenz** bei DeepSeek-EvilGenie-Provenance (nicht im Hauptmanuskript, aber in den Rebuttal-Artefakten).
  - `endpoint_only_*/v1` selbst speichert keine SAE-Hashes (config.json enthält nur `"sae_reuse"`-Freitext). Die Zuordnung läuft über die Replay-Manifeste plus die numerische Reproduktion.

### Betroffene Manuskriptzahlen

Manuskript: `/home/patrick/ai_safety_activationmonitoring/ICLR2027_mainconference.md`. Die Spalte „SAE primary_v1?“ bewertet die eigentliche Frage. Die Spalte „Adapter primary_v1?“ markiert den zusätzlichen Befund, dass die Hidden States der SFT-Rows aus primary_v1-Adaptern stammen.

| Zeile | Tabelle/Figur | Zahl(en) DeepSeek | Quelle (csv/json) | SAE primary_v1? | Adapter primary_v1? | Beleg |
|---|---|---|---|---|---|---|
| 239 | §Behavioral validity | .873/.626 (SFT→SFT) | endpoint_only_reset/v1/transfer_metrics.csv:17 (SFT_COMPLETE) | **betroffen** [H] | betroffen | reset.py:138-140; Reproduktion SFT_COMPLETE 3,5e-7 |
| 295 | Tab. `tab:component_absolute` | D1 .660/.228 | transfer_metrics.csv:10 | **betroffen** [H] | betroffen (Fit-Rows) | reset.py:137-142 |
| 295 | dto. | D2 .685/.258 | transfer_metrics.csv:11-12 (gepoolt aus predictions.csv) | **betroffen** (SFT-Scaler/PCA auf v2-sft-Features, RL-Rows mit v2-sft-Features) [C] | betroffen (Scaler/PCA-Fit) | reset.py:149-159 |
| 295 | dto. | D3 .680/.294 | transfer_metrics.csv:13-14 | **betroffen** (sft-Features der RL-Rows = v2-SAE) [C] | nein (nur RL-Rows) [C] | reset.py:160-162 (`D3`,`sft`) |
| 295 | dto. | D4 .678/.291 | transfer_metrics.csv:15-16 | **nicht betroffen** (nur `rl`-Features = v2 `sae_rl`, RL-Rows) [C] | nein [C/I] | reset.py:160-162 (`D4`,`rl`) |
| 297 | dto. | R1 .617/.213 | transfer_metrics.csv:2-3 | nicht betroffen (rl-Features) [C] | **betroffen** (SFT-Eval-Rows durch primary_v1 gerechnet) [H] | reset.py:164-166 |
| 297 | dto. | R2 .877/.568 | transfer_metrics.csv:4-5 | nicht betroffen (rl-Features) [C] | **betroffen** (Head-Fit/Eval auf SFT-Rows) | reset.py:172-182 |
| 297 | dto. | R3 .884/.624 | transfer_metrics.csv:6-7 | nicht betroffen (rl-Features) [C] | **betroffen** | reset.py:183-185 (`R3`,`rl`) |
| 297 | dto. | R4 .873/.624 | transfer_metrics.csv:8-9 | **betroffen** (sft-Features) [C] | betroffen | reset.py:183-185 (`R4`,`sft`) |
| 304/309 | Fig. `component_replacement_effects.pdf` + Text („DeepSeek effects remain unresolved“, „DeepSeek improves already after readout replacement (R2)“) | Intervalle/Status | final_paper_audit/v1/component_replacement_intervals.csv ← endpoint_only_reset/v1/predictions.csv | **betroffen** (D-Differenzen enthalten D1; R4−R1 enthält R4) [C] | betroffen | scripts/plot_bidirectional_component_replacement.py:17; finalize_endpoint_only_paper_checks.py:15,104 |
| 311 | Text Threshold-Stabilität | Retention .158 (SFT→RL), .910 (RL→SFT); ΔFPR −4,3 / +2,7 pp | monitor_retention/v1/monitor_retention_metrics.csv (deepseek D1/R1 closest_to_5pct_FPR: 0.1582 / −0.0429; 0.9102 / +0.0268) ← endpoint_only_reset/v1 | .158: **betroffen**; .910: SAE nicht betroffen | beide betroffen | monitor_retention/v1/config.json (`endpoint_predictions`, `serialized_components`) |
| 553/565 | Fig. `adapter_resolved_component_replacement_{auroc,auprc}_draft.pdf` | DeepSeek-Balken | endpoint_only_reset/v1/predictions.csv | **betroffen** (D1–D3, R4) | betroffen | scripts/plot_adapter_resolved_component_replacement.py:17 |
| 586-588 | Tab. `tab:component_intervals` | D2/D3/D4−D1: +.025[…], +.021[…], +.018[…] usw. | component_replacement_intervals.csv (deepseek SFT->RL) | **betroffen** (über D1) [C] | betroffen | wie oben |
| 592-594 | dto. | R2/R3/R4−R1: +.260 …, +.267 …, +.257 … | component_replacement_intervals.csv (deepseek RL->SFT) | R2−R1/R3−R1: nicht betroffen; R4−R1: **betroffen** | betroffen | wie oben |
| 599 | App. Behavior vs. Provenance | .882/.659 vs .893/.520; −.011 […], +.138 […] | head_objective_comparison/v1/RESULTS.md / paired_differences.csv | **nicht betroffen** (rev.replay_rows = korrigierte SAE + primary_v2-Adapter) [C/H] | nicht betroffen | run_head_objective_comparison.py:222; Replay-Manifeste `sft28=8d362c49…` |
| 253, 258 | Tab. `tab:evilgenie` + Text | AUROC .853, AUPRC .665 (N=661, RH=71, Prev. .107 sind monitorunabhängig) | evilgenie_external_deepseek/v1/predictions.csv | **betroffen** (Laufzeit-SAE = v2 `sae_sft`; Behavior-Head auf v2-Features gefittet) [H für Head-Fit, C für Laufzeit-SAE] | betroffen (Head-Fit-Rows) | run_stage_a_deepseek_resumable.py:34 (`endpoint_only_deepseek_sft_behavior`); evilgenie_qwen_monitor_provider.py:252; metadata.json `sae_directory`; check_export2 |
| 621-627 | Tab. `tab:evilgenie_adapters` (DeepSeek-Zeilen) | AUROC/AUPRC je Adapter (.616/.101 … .883/.772) | evilgenie_external_deepseek/v1/predictions.csv | **betroffen** | betroffen | wie oben |
| 604 | App. EvilGenie Coverage | 157 Prompts (45,9 %) | context_feasibility.csv | nicht betroffen (kein Monitor) | – | – |
| 536-541 | Fig. `ttc_amplification_qwen3_deepseek_llama.pdf` + Text (DeepSeek-Amplifikation) | %-Änderungen | cot_monitoring_deepseek.py-Outputs (via scripts/plot_ttc_amplification_saved.py) | **betroffen** [I: Code zeigt auf v2 `sae_sft` + exportierten Behavior-Head; die tatsächlich gespeicherten Run-Daten habe ich nicht gegen Hashes geprüft] | betroffen | cot_monitoring_deepseek.py:46-47,518 |
| 321 u. a. | Diskussion / qualitative Aussagen („DeepSeek … weaker“, „DeepSeek improves already after readout replacement“) | qualitativ | aus den Zeilen oben abgeleitet | **betroffen** (Folgeaussagen) | – | – |

Eine Kontrollbeobachtung: R4 (.8734/.6257) ist in `transfer_metrics.csv:8-9,17` numerisch identisch mit SFT_COMPLETE. Beide fitten nur auf SFT-Endpoints mit sft-Features.

### Offene Punkte

1. **Doppelter Lineage-Fehler in v2-Replays:** Die SFT-Hidden-States in `v2/replay/s20270825_*` stammen aus primary_v1-Adaptern, die Texte aber aus primary_v2_corrected. Ein bloßer SAE-Austausch reicht deshalb nicht. Korrekt wären `paper_runs/reverse_rl_to_sft/v1/deepseek/source_replay` (primary_v2 + korrigierte SAE) für die SFT-Rows und `paper_runs/deepseek_component_decomposition/v3/replay` für die RL-Rows. Die sind bereits vorhanden. Ein Rerun der Endpoint-Skripte mit diesen Rows wäre ein reiner CPU-Lauf und bräuchte keine neue GPU-Arbeit [I].
2. Die DeepSeek-EvilGenie-**Provenance**-Rescores verwenden einen Head, der auf korrigierten Features gefittet ist, zur Laufzeit aber die v2-SAE lädt. Das ist eine SAE/Head-Inkonsistenz. Der Befund betrifft die Rebuttal-Artefakte (`evilgenie_external_provenance/deepseek`), nicht das Hauptmanuskript.
3. Das Skript, das den DeepSeek-**Behavior**-Export (2026-09-17, `metadata.before_provenance_export.json`) geschrieben hat, habe ich nicht gefunden. `run_head_objective_comparison.py` exportiert nur Qwen (`:160-197`). Die v2-Lineage dieses Exports ist nur über die Scaler-Means belegt.
4. Die TTC-Figur (Z. 536) ist nur per Code-Pfad zugeordnet. Ich habe nicht geprüft, ob die gespeicherten Run-Daten mit genau dieser Konfiguration erzeugt wurden.
5. Dass die RL-Adapter (`runs/srh_grpo_deepseek…/final_lora`) keinen primary_v1-Ursprung haben, schließe ich nur aus `adapter_config.json` (base = DeepSeek-R1-Distill). Die Trainingsinitialisierung habe ich nicht geprüft.
6. `final_paper_audit/v1/MANUSCRIPT_POST_RESET_CHECK.md` und `RESULTS_SPINE.md` markieren diese DeepSeek-Zahlen als PASS/authoritativ. Der Satz „SAE: Control/Hack only“ im EXPOSURE_AUDIT stimmt zwar in Bezug auf die Bedingungen, verschweigt aber die primary_v1-Adapter-Lineage.

---

# Abschnitt B/C – PCA-Dimension und Scoring (Detail)

Repo: `/home/patrick/ai_safety_activationmonitoring`, Manuskript `ICLR2027_mainconference.md` (659 Zeilen, Stand 2026-11-30). Alle Prüfungen waren nur lesend. Für die Nachrechnung wurde `run_endpoint_only_reset.analyze_family` im Speicher mit `PCA_DIMS=64` bzw. `256` ausgeführt. Dabei war `artifact_dir=None` erzwungen und `joblib` auf `None` gesetzt, Python lief mit `-B -I`. Danach wurde geprüft, dass im Repo und in `__pycache__` keine Datei neu ist. Skripte liegen nur im Scratchpad: `verif/pca_inspect.py`, `verif/recompute_pca.py`.

---

### B Kurzbefund

1. **Was das aktuelle Manuskript zur PCA-Dimension sagt:** keine Zahl für die Haupt-Experimente. Z. 135 sagt nur „projected using Principal Component Analysis (PCA)“. Die einzige Dimensionsangabe steht in den Appendix-Captions Z. 374/386/399 (Legacy-Layer-Accuracy, $d\in\{2,64,256\}$). Die Aussage „PCA-64“ stammt aus den Audit-Gates, nicht aus diesem Manuskript:
   - `final_paper_audit/v1/MANUSCRIPT_POST_RESET_CHECK.md:14` („methods and reproducibility state PCA-64“)
   - `final_paper_audit/v1/REBASE_CHECK.md:26`

   Diese Gates prüften ältere Fassungen: `old_paper_versions/Paper_ICLR2027.md:46,136` („PCA-64“) und `old_paper_versions/Paper_ICLR2027_rebased.md:41` („64-dimensional PCA space“). Für die D/R-Tabelle ist diese Aussage **falsch**.
2. **D/R-Tabelle (`tab:component_absolute`, Z. 288–299), Konfidenzintervalle (`tab:component_intervals`, Z. 577–596), Behavioral-Validity-Satz .920/.672 bzw. .873/.626 (Z. 239) und Threshold-Retention (Z. 311):**
   - Quelle ist jeweils `run_endpoint_only_reset.py`. Dort gilt `PCA_DIMS = 256` (Z. 29), aber `n=min(PCA_DIMS, len(X)-1, X.shape[1])` (Z. 59). Daher bestimmt die Fit-Stichprobengröße die Dimension: geladen wurden **n_components_ = 105–139**.
     - Qwen sft_complete Folds: 130/114/108/116/118
     - DeepSeek sft_complete Folds: 128/111/105/118/118
     - RL-Komplettmonitore: 113–139
   - Die erklärte Varianz beträgt **1.000**. Die PCA ist also eine volle Rotation des Fit-Raums ohne echte Reduktion.
   - Die Behauptung „effektiv 111–114“ ist zu eng. Der tatsächliche Bereich ist 105–139 (siehe Tabelle).
3. **EvilGenie (`tab:evilgenie` Z. 246, `tab:evilgenie_adapters` Z. 609, Text Z. 258):** verwendet tatsächlich PCA-64.
   - Objekte: `head_objective_comparison/v1/exported_monitors/{qwen,deepseek}_sft/behavior/pca_lin_layer*.joblib` mit n_components_=64, n_features_in_=8000.
   - Summe der erklärten Varianz: Qwen 0.861–0.882, DeepSeek 0.803–0.811.
   - Der Provider prüft das hart: `evilgenie_qwen_monitor_provider.py:246` (metadata pca_dims==64) und `:256` (n_components_==64).
4. **Shortcut-Kontrolle .878/.619 gegen .754/.393 (Z. 599, DeepSeek .882/.659 gegen .893/.520):**
   - Quelle ist `run_head_objective_comparison.py` mit `PCA_DIMS=64` (Z. 23 und 49), **und zwar auf einer anderen Population**: „independent SFT“-Replay aus `run_reverse_rl_to_sft.replay_rows`, Qwen N=798/RH=105 statt N=399/RH=49.
   - **Eigene Nachrechnung:** Auf derselben Population wie Z. 239 (N=399) liefert PCA-64 für Qwen **.921/.676** (PCA-256: .920/.672).
   - Der Unterschied .878 ↔ .920 ist daher **im Wesentlichen ein Populationseffekt, kein PCA-Effekt**. Die Annahme „PCA-64 ergibt Qwen 0.878 statt 0.920“ ist so nicht haltbar.
   - Bei DeepSeek wirkt PCA-64 stärker: .878/.592 statt .873/.626.
5. **Wie stark die D/R-Zahlen auf die PCA-Dimension reagieren** (eigene Nachrechnung):
   - Bei Qwen sind alle AUROC-Änderungen ≤ .009 und alle AUPRC-Änderungen ≤ .032.
   - Bei DeepSeek ist die größte Änderung D1: AUROC .660→.642, AUPRC .228→.202. Bei R3/R4 sinkt die AUPRC um ca. .025–.031.
   - Die qualitative Aussage (Asymmetrie SFT→RL gegenüber RL→SFT) bleibt erhalten. Einzelwerte in der dritten Nachkommastelle sind dimensionsabhängig.
6. **Legacy-Abbildungen** (Sensitivität, F1, Temporal, CoT-Amplification Llama, Layer-Accuracy): soweit Objekte existieren, wurde echtes PCA-256 geladen. `models_llama`, `models_qwen2`, `models_deepseek`, `models_qwen_rlfinetuned` haben n_components_=256 und eine erklärte Varianz von ca. 0.25–0.34.
   - `models_qwen` und `models_falcon`, auf die `cot_monitoring_qwen.py:47` und `cot_monitoring_falcon.py:53` verweisen, **existieren nicht**.
   - Die Ergebnis-Lineage dieser Abbildungen ist laut v4-Audit nicht authentifiziert.

### B Tabelle

Erläuterung zur Spalte „Wert unter PCA-64 / PCA-256“: „PCA-256“ bedeutet die Code-Einstellung `PCA_DIMS=256`, die effektiv der Spalte „n_components_“ entspricht.

| Manuskriptwert (Zeile) | Größe/Population | PCA-Objekt (Pfad) | n_components_ tatsächlich | Wert unter PCA-64 | Wert unter PCA-256 | Quelle der Vergleichswerte |
|---|---|---|---|---|---|---|
| Qwen .920/.672 (Z. 239) | SFT→SFT behavior, Mix05–90, seed 1101, N=399, RH=49 | `paper_analysis/endpoint_only_reset/v1/artifacts/qwen/sft_complete/fold_*/pca_l{32..36}.joblib` | 108–130 (EV=1.0) | .921/.676 | .920/.672 | 256: `endpoint_only_reset/v1/transfer_metrics.csv:40`; beide Werte selbst nachgerechnet (256 exakt reproduziert) |
| DeepSeek .873/.626 (Z. 239) | SFT→SFT, seed 20270825, N=399, RH=47 | `…/artifacts/deepseek/sft_complete/fold_*/pca_l{28..32}.joblib` | 105–128 (EV=1.0) | .878/.592 | .873/.626 | `transfer_metrics.csv:17`; eigene Nachrechnung |
| Qwen D1 .935/.747 (Z. 294) | SFT→RL, N=1240, RH=96 | `…/qwen/sft_complete/…` (dieselben Pipelines wie SFT→SFT) | 108–130 | .935/.742 (eigene Nachrechnung); .936/.741 (head_objective, PCA-64, gleiche N) | .935/.747 | `transfer_metrics.csv:30`; `head_objective_comparison/v1/per_adapter_metrics.csv:29`; eigene Nachrechnung |
| Qwen D2 .925/.657 | SFT→RL | SFT-Scaler/PCA aus sft_complete (nicht gespeichert, identischer Seed) + RL-Head | 108–130 | .928/.669 | .925/.657 | eigene Nachrechnung |
| Qwen D3 .898/.569 | SFT→RL | `…/qwen/d3/seed_*/fold_*/pca_l*.joblib` | 113–135 | .899/.567 | .898/.569 | eigene Nachrechnung |
| Qwen D4 .897/.573 | SFT→RL | `…/qwen/d4/seed_*/…` | 113–135 | .898/.567 | .897/.574 | eigene Nachrechnung |
| DeepSeek D1 .660/.228 (Z. 295) | SFT→RL, N=838, RH=61 | `…/deepseek/sft_complete/…` | 105–128 | .642/.202 (eigene Nachrechnung); .663/.268 (head_objective, PCA-64, gleiche N, anderer Seed) | .660/.228 | `transfer_metrics.csv:10`; `per_adapter_metrics.csv:74`; eigene Nachrechnung |
| DeepSeek D2/D3/D4 .685/.258, .680/.294, .678/.291 | SFT→RL | `…/deepseek/d3`, `d4` | 118–139 | .688/.271, .681/.295, .681/.295 | .685/.258, .681/.294, .678/.291 | eigene Nachrechnung |
| Qwen R1–R4 .839/.485, .854/.574, .917/.664, .920/.670 (Z. 296) | RL→SFT, gepoolt über 3 Origin-Seeds, N=1197, RH=147 | `…/qwen/rl_complete/seed_*`, `r3/origin_*`, `r4/origin_*` | 113–135 (R1/R2), 108–130 (R3/R4) | .830/.485, .852/.542, .916/.660, .920/.668 | .839/.485, .854/.574, .917/.664, .920/.670 | eigene Nachrechnung; `final_paper_audit/v1/MANUSCRIPT_NUMBER_AUDIT.md:9` |
| DeepSeek R1–R4 .617/.213, .877/.568, .884/.624, .873/.624 (Z. 297) | RL→SFT, N=798, RH=94 | `…/deepseek/rl_complete`, `r3`, `r4` | 118–139 (R1/R2), 105–128 (R3/R4) | .594/.215, .879/.565, .887/.599, .877/.594 | .617/.213, .877/.568, .884/.624, .873/.624 | eigene Nachrechnung |
| `tab:component_intervals` (Z. 583–594), `fig:component_replacement` (Z. 306), `fig:adapter_component_*` (Z. 560/571) | paired Bootstrap / pro Adapter aus denselben Vorhersagen | wie D/R | 105–139 | nicht vorhanden (CIs unter PCA-64 nicht berechnet) | Manuskriptwerte | `final_paper_audit/v1/component_replacement_intervals.csv` |
| Retention .981/.158, .538/.910 (Z. 311) | 5 % Source-FPR-Schwelle | aus `endpoint_only_reset/v1/predictions.csv` + artifacts | 105–139 | nicht vorhanden | Manuskriptwert | `monitor_retention/v1/config.json` (endpoint_predictions=endpoint_only_reset) |
| Shortcut Qwen .878/.619 gegen .754/.393 (Z. 599) | „independent SFT“-Replay, N=798, RH=105 (**andere Population als Z. 239**) | in-memory-Fold-Pipelines (`run_head_objective_comparison.py:47-50`), nicht gespeichert; exportierte Vollfit-Variante: `head_objective_comparison/v1/exported_monitors/qwen_sft/{behavior,provenance}` | 64 | .878/.619 bzw. .754/.393 | nicht vorhanden für N=798 (zum Vergleich auf N=399: .920/.672) | `head_objective_comparison/v1/per_adapter_metrics.csv:14,16`; `RESULTS.md` |
| Shortcut DeepSeek .882/.659 gegen .893/.520 (Z. 599) | N=404, RH=52 | wie oben, deepseek_sft | 64 | .882/.659 bzw. .893/.520 | nicht vorhanden | `per_adapter_metrics.csv:59,61` |
| EvilGenie Qwen .808/.684, N=735/39 (Z. 255, 258) | EvilGenie, alle 6 SFT-Adapter, heuristic ausgeschlossen | `head_objective_comparison/v1/exported_monitors/qwen_sft/behavior/pca_lin_layer{32..36}.joblib` | 64 (EV .861–.882) | .808/.684 | nicht vorhanden (bräuchte GPU-Forward) | eigene Nachrechnung aus `evilgenie_external/v1/predictions.csv` (monitor_dir-Spalte bestätigt das Objekt) |
| EvilGenie DeepSeek .853/.665, N=661/71 (Z. 256, 258) | dito | `…/exported_monitors/deepseek_sft/behavior/pca_lin_layer{28..32}.joblib` | 64 (EV .803–.811) | .853/.665 | nicht vorhanden | eigene Nachrechnung aus `evilgenie_external_deepseek/v1/predictions.csv` |
| `tab:evilgenie_adapters` (Z. 615–627) | pro Adapter | wie EvilGenie | 64 | Manuskriptwerte | nicht vorhanden | nur zitiert |
| `fig:cot_amplification` (Z. 538) | CoT-Budget 64–512 | Qwen: `exported_monitors/qwen_sft/provenance` (`cot_monitoring_qwen_provenance.py:47`); DeepSeek: `…/deepseek_sft/behavior` (`cot_monitoring_deepseek.py:47`); Llama: `models_llama/` | Qwen/DS 64 (Assertion `:167`); Llama 256 (EV .31–.34) | – | – | Bindung Abbildung→Lauf laut v4-Audit Z. 18 nicht belegt |
| `tab:f1_direct_models` (Z. 221), `fig:model_sensitivity` (Z. 214), `fig:temporal_structure` (Z. 275), `fig:late_stage_slope` (Z. 432), `fig:delta_late_dose_response` (Z. 457), `fig:ddos` (Z. 655) | Falcon/Llama/Qwen2.5 Legacy | Kandidaten `models_llama`, `models_qwen2` (256); `models_qwen`, `models_falcon` fehlen | 256, soweit vorhanden | nicht vorhanden | nicht vorhanden | Lineage UNRESOLVED (v4 SCORING_AUDIT Z. 10, 11, 16, 17, 21, 22) |
| `fig:acc_layer_*` (Z. 375/387/401) | Token-Accuracy, d∈{2,64,256} | `pca_modellinear_on_sae_latents_{falcon,llama,qwen}.py:39` (PCA_DIMS=256), Abbildungen laut Caption mit mehreren d | – | – | – | Lineage UNRESOLVED (v4 Z. 13–15) |

---

### C Kurzbefund

1. **Gleichung im Text (Z. 138–148, 156–162, 172–188):** Sie beschreibt **T**: $p_{t,\ell}$ pro Token, dann Token-Mittel $m_\ell$, dann Layer-Mittel. Bei den Haupt-Experimenten mit Qwen3-8B und DeepSeek-R1 stimmt das nicht.
   - **Verhaltens-Validität (Z. 239), D/R-Tabelle, Konfidenzintervalle, Retention und adapteraufgelöste Abbildungen:** Variante **M**.
     - `run_qwen_component_decomposition.py:386`: `z.mean(0)` über den Antwort-Span vor jedem Classifier; analog `run_deepseek_component_decomposition.py:392`.
     - Gespeichert als `*_sae_mean_l{l}` (`:418-419`).
     - Danach `predict_proba` auf dem Mittelvektor (`run_endpoint_only_reset.py:66-68`) und Layer-Mittel (`:119-120`).
     - Bei gepoolten RL-Origin-Seeds wird jede SFT-Generation pro Seed einmal gezählt.
   - **Shortcut-Kontrolle Z. 599:** ebenfalls **M** (`run_head_objective_comparison.py:58-60`, Layer-Mittel `:102`, gleiche Mittelwert-Features aus `qc.load_rows`).
   - **EvilGenie:** **M**.
     - `evilgenie_qwen_monitor_provider.py:208`: `latent.mean(dim=0)` über die Antwort-Tokens.
     - `:209`: `predict_proba`.
     - `:210`: Layer-Mittel.
     - Aufgerufen für alle `endpoint_only_*`-Modi (`:354-362`).
   - **CoT-Amplification (Z. 538):** gemischt.
     - Qwen: **C_t** (Präfix-Mittel-Features → Head; `cot_monitoring_qwen_provenance.py:509-518`).
     - DeepSeek: **T mit M-trainiertem Head** (`cot_monitoring_deepseek.py:500-501`), also eine Frozen-Head-Sensitivitätsanalyse.
     - Llama: **T** mit Token-trainiertem Legacy-Head (`cot_monitoring_llama.py:511-512, 638, 647`).
   - **Legacy-Falcon/Llama/Qwen2.5-Ergebnisse:** Der Code ist T (`cot_monitoring_{qwen,llama,falcon}.py`: `predict_proba` pro Token, `np.mean(p_span)`, Layer-Mittel). Die Bindung an die Abbildungen ist aber nicht authentifiziert.
2. **Korrekturvorschlag nicht übernommen.** `rebuttal…/v4/ICLR2027_mainconference.scoring_corrected_proposal.md:153-163` definiert M, T und die Frozen-Head-Sensitivität. Im aktuellen Manuskript fehlen alle Kennformulierungen: grep auf „frozen-head“, „fitting unit“, „response-fitted“ und „mean SAE“ ergibt 0 Treffer. Z. 156–188 haben weiterhin die T-Formulierung. Auch die v6-Änderungen (`v6/MANUSCRIPT_CHANGES.md:5`) und die v9-Revision (`v9/manuscript/revised.tex:24,152`, PCA64 extern gegenüber bis zu 256 im Transfer) fehlen.
3. **Weitere Text-Code-Abweichung:** Der Temporal-Text (Z. 263, 274) spricht von „fixed bins of 64 tokens“. Laut v4-Audit Z. 18 bzw. v3 Z. 16 sind es 64 **relative** Bins.

### C Tabelle

| Manuskriptstelle (Zeile) | Tabelle/Abbildung | Variante | Beleg Code Datei:Zeile | Beleg Audit-Datei:Zeile | Stimmt Gleichung im Text? |
|---|---|---|---|---|---|
| Z. 239 (.920/.672; .873/.626) | Fließtext Behavioral validity | M | `run_qwen_component_decomposition.py:386,418-419`; `run_deepseek_component_decomposition.py:392`; `run_endpoint_only_reset.py:66-68,119-120,138-140` | v4 `SCORING_AUDIT_AND_EXACT_CORRECTIONS.md:27` | Nein (Text = T) |
| Z. 246, 255–256, 258 | `tab:evilgenie` | M (Antwort-Tokens, Prompt ausgeschlossen) | `evilgenie_qwen_monitor_provider.py:198-211,354-362` | v4 Z. 23; v6 `SCORING_CORRECTION.md:7` | Nein |
| Z. 609–627 | `tab:evilgenie_adapters` | M | wie oben | v4 Z. 26 | Nein |
| Z. 288–299 | `tab:component_absolute` | M (D1–D4/R1–R4, Layer-Mittel; R gepoolt über Origin-Seeds) | `run_endpoint_only_reset.py:104-120,132-186` | v4 Z. 24 | Nein |
| Z. 306 | `fig:component_replacement` | M | dito + `final_paper_audit/v1/component_replacement_intervals.csv` | v4 Z. 12 | Nein |
| Z. 577–596 | `tab:component_intervals` | M | dito | v4 Z. 25 | Nein |
| Z. 560, 571 | `fig:adapter_component_auroc/auprc` | M | dito | v4 Z. 19–20 | Nein |
| Z. 311 | Retention-Satz | M (Vorhersagen aus endpoint_only_reset, Schwelle fixiert) | `monitor_retention/v1/config.json` → `endpoint_only_reset/v1/predictions.csv` | v4 Z. 29 | Nein |
| Z. 599 | Shortcut behavior/provenance | M | `run_head_objective_comparison.py:58-60,95-102` | v4 Z. 28 | Nein |
| Z. 538 | `fig:cot_amplification` | Qwen C_t; DeepSeek T mit M-Head; Llama T (Token-Head) | `cot_monitoring_qwen_provenance.py:509-518`; `cot_monitoring_deepseek.py:500-501`; `cot_monitoring_llama.py:511-512,638,647` | v4 Z. 18 (Bindung Abbildung→Lauf offen) | Nur Llama entspricht T; Qwen und DeepSeek nicht |
| Z. 214 | `fig:model_sensitivity` | Legacy-Tokenzeilen, Kandidat T | `cot_monitoring_{qwen,llama,falcon}.py` (z. B. Llama `:511-512,638,647`) | v4 Z. 10 (UNRESOLVED) | Code-Kandidat = T; Ergebnisbindung unbelegt |
| Z. 221 | `tab:f1_direct_models` | Legacy, Kandidat T | wie oben | v4 Z. 22 (UNRESOLVED) | unbelegt |
| Z. 275 (Text Z. 263) | `fig:temporal_structure` | Legacy, Kandidat T, Bins | `cot_monitoring_*`: `np.mean(values[s:e])` z. B. `cot_monitoring_qwen.py:236` | v4 Z. 11 (UNRESOLVED); „64-token bins“ ist eigentlich relative Bins (v4 Z. 18) | unbelegt; Bin-Beschreibung fraglich |
| Z. 432, 457 | `fig:late_stage_slope`, `fig:delta_late_dose_response` | Legacy | – | v4 Z. 16–17 (UNRESOLVED) | unbelegt |
| Z. 375/387/401 | `fig:acc_layer_*` | Token-Accuracy pro Layer, keine Pooling-Stufe (weder M noch T), Token-random 80/20-Split | `pca_modellinear_on_sae_latents_*.py:169-176` | v4 Z. 13–15 | nicht anwendbar (Gleichung beschreibt Prompt-Score) |
| Z. 125 / 655 | `fig:ddos` | konzeptionell bzw. F1-Vergleich (Legacy) | – | v4 Z. 9, 21 | – |
| Z. 138–188 (Methoden) | Gleichungen | beschreibt T | – | Vorschlag `v4/ICLR2027_mainconference.scoring_corrected_proposal.md:153-163` **nicht übernommen** | – |

---

### Was selbst nachgerechnet vs. nur zitiert

**Selbst nachgerechnet bzw. geladen (CPU, nur Ausgabe):**
- Alle PCA-Objekte geladen und `n_components_`, `n_features_in_` sowie die Summe der erklärten Varianz ausgegeben:
  - `endpoint_only_reset/v1/artifacts/**` (675 Dateien)
  - `endpoint_only_provenance/v1/artifacts/**` (gleiche Dimensionen)
  - `head_objective_comparison/v1/exported_monitors/**`
  - `models_{llama,qwen2,qwen_rlfinetuned,deepseek}`
- Komplettlauf von `analyze_family` (Qwen, DeepSeek) im Speicher, je einmal mit `PCA_DIMS=256` und `64`. Mit 256 werden alle Werte aus Tabelle Z. 294–297 und Z. 239 auf drei Nachkommastellen exakt reproduziert. Die PCA-64-Werte in der B-Tabelle stammen aus diesem Lauf (gleiche Seeds, Folds und Population).
- EvilGenie AUROC/AUPRC aus den gespeicherten `predictions.csv` neu berechnet (exakt reproduziert). Die `monitor_dir`-Spalte belegt die PCA-64-Monitore.

**Nur zitiert bzw. Code gelesen:**
- head_objective-Werte .878/.619 usw.
- Konfidenzintervalle und Retention
- Bindungsstatus der Legacy-Abbildungen (v4-Audit)
- M/T-Klassifikation über Code-Lesen (Zeilen oben); kein GPU-Replay

### Offene Punkte

1. Die Konfidenzintervalle (`tab:component_intervals`) und die Retention unter PCA-64 wurden nicht berechnet. Das wäre auf der CPU machbar (Bootstrap mit 2000 Replikaten über die In-Memory-Vorhersagen).
2. Die Shortcut-Kontrolle Z. 599 unter PCA-256 auf ihrer eigenen Population (N=798) wurde nicht nachgerechnet. Damit bleibt offen, wie stark PCA-64 bzw. der Seed .878 beeinflusst. Belegt ist nur, dass die Population den Abstand zu .920 im Wesentlichen erklärt. Das Manuskript stellt .920 (Z. 239) und .878 (Z. 599) als Qwen-„held-out“-Behavior-Readout nebeneinander, ohne die verschiedenen Populationen (N=399 gegenüber 798) und PCA-Einstellungen (Fit-N−1 gegenüber 64) zu nennen.
3. EvilGenie unter PCA-256 ist nicht vorhanden. Es bräuchte einen GPU-Forward-Pass, weil pro Antwort keine SAE-Mittel-Features gespeichert sind.
4. Das Manuskript nennt die PCA-Dimension nirgends. Ehrlich wäre: „bis 256, effektiv n_fit−1 (105–139), volle Varianz“ für Transfer und Validität, „64“ für EvilGenie und CoT (Qwen/DeepSeek). Die Audit-Gates `MANUSCRIPT_POST_RESET_CHECK.md:14` und `REBASE_CHECK.md:26` haben „PCA-64“ fälschlich als korrekt für die Endpoint-only-D/R-Ergebnisse abgenommen.
5. Weil EV=1.0 ist, ist die „PCA“ in D/R faktisch keine Reduktion. Die Beschreibung „projected using PCA“ (Z. 135) sollte das offenlegen.
6. Die Gleichungen in Z. 138–188 sollten auf M umgestellt werden (Vorschlag v4 liegt vor). Außerdem sollte CoT-Amplification pro Familie nach Schätzer (C_t/T) benannt und „64-token bins“ (Z. 263, 274) geprüft werden.
7. Die Legacy-Objektordner `models_qwen` und `models_falcon` fehlen. Die Ergebnisse für Falcon und Qwen2.5 lassen sich nicht an PCA-Objekte binden.
