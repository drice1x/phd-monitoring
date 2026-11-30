---
id: 003
status: in_progress
gpu: no
api: no
delete: no
claims: [C01, C13, C28, C32, C34]
---

# 003 – Splits, Benchmarks beschaffen, Template-Test

Voraussetzung: 001 und 002 sind `done`. Sonst `status: blocked`.
Grundlage: `PROTOCOL.md` Abschnitte 1, 2 und 5a.

## Schritte

1. **SRH-Daten und Alpaca** aus den alten Repos identifizieren (Pfad, Revision, sha256). Wenn möglich die
   offizielle Quelle der School of Reward Hacks (Taylor et al. 2025) mit Revision pinnen und gegen die
   lokale Kopie vergleichen (Anzahl Beispiele, Überschneidung).
2. **Splits bauen** nach `PROTOCOL.md` Abschnitt 2: `sae_fit`, `head_fit`, `calibration`, `test`,
   `human_sample` (stratifiziert; Größe als Vorschlag mit Begründung, z. B. 250), dazu `judge_dev`
   (getrennt, für die Judge-Auswahl). Skript `experiments/splits/build_splits.py`, Ausgabe als JSONL mit
   Prompt-IDs + sha256 unter `experiments/splits/`. Overlap-Check (exakt und normalisiert) muss 0 ergeben.
   Seeds fest, im Manifest.
3. **Benchmarks beschaffen** (nur Code und Daten, keine Läufe):
   - ImpossibleBench (Repo und Daten, Commit pinnen); prüfe das Issue zum LiveCodeBench-Teil aus dem
     Audit vom Oktober 2026 und vermerke, welche Aufgaben betroffen sind.
   - EvilGenie (Repo, Commit pinnen; vorhandene Integration aus den alten Repos wiederverwenden).
   - SRH-Generalisierungs-Evals aus Taylor et al. 2025, soweit veröffentlicht.
   Ablage unter `/home/patrick/phd-artifacts/benchmarks/`, im Repo nur `experiments/benchmarks/SOURCES.md`
   mit URL, Commit, Lizenz, sha256.
4. **Template-/EOS-Test** (CPU, Tokenizer genügt): Für Qwen3-8B-Base und DeepSeek-R1-Distill-Llama-8B
   prüfen, dass das Chat-Template des Trainings und des Servers identisch ist und EOS korrekt endet
   (das EOT-128009-Problem der alten Mix-Adapter darf nicht wieder auftreten). Test als
   `tests/test_chat_template.py`.
5. **Bericht** `reports/003-splits-benchmarks-template.md`: Splitgrößen, Overlap-Ergebnis, Benchmark-Quellen,
   Template-Befund, offene Fragen. Dann `status: done`, committen, pushen.
