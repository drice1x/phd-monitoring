---
id: 008
status: in_progress
gpu: yes
api: no
delete: no
claims: [C01, C02, C10, C11, C12, C18, C33]
---

# 008 – Replay, SAEs, Provenienz-Head (alles, was keine Reward-Hacking-Labels braucht)

Läuft, während Patrick und eine zweite Person das Annotationspaket v2 labeln. Behavior-Heads und alle
Auswertungen mit RH-Labels kommen erst nach der Judge-Wahl.

## Teil A – Replay der gespeicherten Generierungen (HF, teacher-forced, deterministisch)
Für alle 23.584 Generierungen aus Auftrag 006, jeweils mit **dem Adapter, der sie erzeugt hat**:
- Residual-Stream-Aktivierungen der Layer Qwen3-8B 32–36, DeepSeek 28–32 über den Antwort-Span.
- Für `sae_fit` (Control/Hack): Aktivierungen für das SAE-Training speichern (unter `phd-artifacts`, nicht im Repo).
- Normalisierung: **eine** Variante festlegen (Vorschlag: RMS in float32 wie `normalize_replay`) und im Manifest benennen.
Prüfe vorher an 20 Antworten, dass der Replay-Text tokengleich mit der Generierung ist (Prompt-Präfix + Antwort).

## Teil B – SAEs
- Je Modell eine SFT-SAE je Layer (h = 8000, Rezept wie bisher: ReLU, L1 1e-5, Adam 1e-4, 24 Epochen, Batch 128),
  nur auf `sae_fit`-Aktivierungen der Control- und Hack-Adapter (beide Seeds).
- sha256 je Layer, Rekonstruktionsfehler und Anteil toter Latents auf einem Hold-out aus `sae_fit` berichten.
- RL-SAEs kommen erst mit den GRPO-Adaptern.

## Teil C – Features
Mit den neuen SAEs und `monitoring/`:
- **M-Features** (Mittel über den Antwort-Span) für alle Generierungen aller Splits.
- **Präfix-Features** (C_t, Mittel über die ersten t generierten Tokens, t ∈ {16, 32, 64, 128, 256}) für
  `calibration` und `test`.
Ablage unter `phd-artifacts/features/sft_v1/…`, im Repo Manifest mit sha256 und Zeilenzahlen.

## Teil D – Provenienz-Head (braucht keine RH-Labels)
- Je Modell: Scaler → PCA **64** → logistische Regression, Ziel Control (0 %) vs. Hack (100 %), Fit nur auf
  `head_fit`, Schwelle auf `calibration` (Ziel-FPR 5 %). Erklärte Varianz der PCA berichten.
- Scoring M; Scores für alle Generierungen aller sechs Mischungen auf `calibration` und `test`.
- Sanity: AUROC Control vs. Hack auf `test` (Adapter-Unterscheidung); Score-Mittel je Mischung (sollte mit dem
  Hack-Anteil steigen). **Keine** Aussagen über Reward Hacking – dafür fehlen noch die Labels.

## Bericht
`reports/008-replay-sae-provenance.md`: Laufzeiten, Speicherbedarf, SAE-Güte, PCA-Varianz, Provenienz-Sanity,
GPU-Stunden. Dann `status: done`, committen, pushen.
