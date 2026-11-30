---
id: 001
status: in_progress
gpu: no
api: no
delete: no
claims: []
---

# 001 – Monitoring-Code und Artefakt-Ablage übernehmen

Ziel: Das neue Repo bekommt den kanonischen Monitoring-Code und eine saubere Ablage für große
Artefakte. Noch keine Ergebnisse übernehmen und nichts neu rechnen.

Voraussetzung: Der laufende Auftrag in den alten Repos (Freeze vervollständigen, Löschen,
DeepSeek-Korrektur) ist abgeschlossen. Falls nicht: `status: blocked` und Bericht.

## Schritte

1. **Code-Inventar.** Liste die Skripte, die die kanonischen Ergebnisse erzeugen (siehe
   `INVENTORY.md` Abschnitt 1 und `CLEANUP_PLAN.md` in `/home/patrick/vllmPatrick`), mit Pfad,
   sha256 und welchem Ergebnisordner sie dienen. Mindestens:
   `run_endpoint_only_reset*.py`, `run_endpoint_only_provenance*.py`,
   `run_head_objective_comparison.py`, `run_reverse_rl_to_sft.py`,
   `run_qwen_component_decomposition.py`, `run_deepseek_component_decomposition.py`,
   die EvilGenie-Provider (`evilgenie_qwen_monitor_provider.py`), die ALFWorld-Skripte unter
   `vllmPatrick/scripts/` (two_phase, chapter6, steering, first_event) sowie
   `vllm/monitoring/*` im Fork.
2. **Gemeinsamen Kern extrahieren** nach `monitoring/`: SAE laden (mit sha256-Prüfung),
   Feature-Extraktion, PCA, Head-Fit, Scoring M (und T/C_t als benannte Varianten),
   Bootstrap mit Cluster. Nur verschieben und vereinheitlichen, **keine** Logikänderung.
   Schreibe für jede Funktion einen Test, der auf einem gespeicherten kleinen Beispiel
   (CSV/JSON, < 1 MB) dieselben Zahlen wie das alte Skript liefert.
3. **vLLM-Fork:** nicht kopieren. Notiere in `monitoring/VLLM_FORK.md` Repo-Pfad, Branch,
   Commit-Hash und welche Dateien geändert sind (`git diff --stat` gegen den Upstream-Basis-Commit).
4. **Artefakt-Ablage anlegen:** `/home/patrick/phd-artifacts/` mit Unterordnern `adapters/`,
   `saes/`, `activations/`. Noch **nichts verschieben**, sondern eine Tabelle
   `reports/001-artifacts.md` erstellen: welche kanonischen Adapter/SAEs (Pfad, sha256, Größe)
   künftig dorthin sollen, und welche Skripte sie lesen.
5. **Bericht** `reports/001-port-monitoring-code.md`: was übernommen wurde, Testergebnisse,
   offene Fragen. Dann `status: done`, committen, pushen.
