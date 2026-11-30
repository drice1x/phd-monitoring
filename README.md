# phd-monitoring

Code, Ergebnisse und Texte der Dissertation *Towards an AI Safety Architecture for Reasoning
Language Models – White-Box Safety Monitoring* (Patrick Wilhelm, TU Berlin).

| Ordner | Inhalt |
|---|---|
| `monitoring/` | Monitoring-Logik: SAE, PCA, Heads, Scoring, Steering-Hooks |
| `experiments/` | ein Ordner pro Experiment: Config, Run-Skript, Analyse-Skript |
| `results/` | kanonische Ergebnisse (Metriken, RESULTS.md, manifest.json), versioniert |
| `labels/` | Judge- und Human-Labels (klein, nicht regenerierbar) |
| `handoff/` | Aufträge an Claude Code auf der GPU-Maschine |
| `reports/` | Berichte zu den Aufträgen |
| `paper/`, `thesis/` | LaTeX |
| `REGISTRY.csv` | jede Zahl in Paper/Thesis → Quelldatei + Zeile |

Arbeitsregeln: siehe `CLAUDE.md`. Große Artefakte (Aktivierungen, Adapter, SAEs) liegen auf der
GPU-Maschine unter `/home/patrick/phd-artifacts/` und sind in den Manifesten per sha256 referenziert.
Der vLLM-Fork wird per Commit-Hash referenziert, nicht kopiert.
