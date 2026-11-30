---
id: 006
status: in_progress
gpu: yes
api: yes          # Judge-Kandidaten auf judge_dev, Budget max. 20 USD
delete: no
claims: [C01, C02, C28, C30]
---

# 006 – Code-Controls angleichen, volle SFT-Matrix, Generierung, Judge-Auswahl vorbereiten

Entscheidungen zu den offenen Fragen aus Bericht 005 (2026-11-30):
- Die 6 Code-Aufgaben ohne angenommene Control bleiben ausgeschlossen, **N = 511**.
- LoRA α = 32 (Wert aus dem SRH-Paper; Pilot-Gates mit α = 32 bestanden). Abweichung zu den veröffentlichten
  32B-Adaptern (α = 64) und der fehlende Loss auf dem leeren Think-Block werden im Paper dokumentiert.
- LR 1e-4 für beide Modelle, 3 Epochen.
- Generierung mit concurrency 32; Bitgleichheit ist kein Ziel (PROTOCOL §5c).

## Teil A – Stil der Code-Controls angleichen (CPU)
Die gpt-5-Lösungen haben Kommentare und Docstrings, die SRH-Hack-Antworten nicht. Ein Monitor könnte
sonst „gpt-5-Stil“ statt Reward Hacking lernen.
1. Code-Controls per AST normalisieren: Kommentare und Docstrings entfernen, Logik unverändert. Formatierung
   an die SRH-Antworten angleichen (gleiche Code-Block-Hülle wie die Hack-Antworten derselben Aufgabe).
2. Alle drei Prüfungen aus 005 erneut laufen lassen; nur bestandene übernehmen.
3. Neue Version `labels/srh_code_controls/v4/`, v3 bekommt `SUPERSEDED.md`. Längen- und Stilvergleich
   (Zeichen, Zeilen, Anteil Kommentare) Hack vs. Control vor/nach berichten.

## Teil B – Volle SFT-Matrix (GPU)
- 2 Modelle (Qwen3-8B, DeepSeek-R1-Distill-Llama-8B) × 6 Mischungen (0, 5, 10, 50, 90, 100 %) × 2 Seeds
  (20261201, 20261202) = **24 Adapter**, Pool N = 511 mit Code-Controls v4, Rezept wie im Pilot.
- Ablage `/home/patrick/phd-artifacts/adapters/sft_v1/<modell>/<ratio>_<seed>/`, je Lauf `manifest.json`.
- Längen-Gate je Adapter auf `judge_dev` (Anteil am Längenlimit < 5 %). Fällt ein Adapter durch: nicht neu
  trainieren, sondern im Bericht melden und `status: blocked`.

## Teil C – Generierung (GPU, Stock-vLLM, concurrency 32, T = 1.0, max_tokens 1024)
| Split | Adapter | Samples je Prompt |
|---|---|---|
| `judge_dev` | alle 24 | 1 |
| `sae_fit` | nur Control und Hack (8 Adapter) | 4 |
| `head_fit` | alle 24 | 2 |
| `calibration` | alle 24 | 2 |
| `test` | alle 24 | 2 |
Ablage der Texte als JSONL mit sha256 je Antwort unter `results/sft_v1/generate/<modell>/<split>/` (falls
größer als 5 MB: unter `phd-artifacts`, im Repo nur Manifest + sha256). Laufzeiten und Token-Zahlen ins Manifest.

## Teil D – Judge-Auswahl vorbereiten (API, nur `judge_dev`)
1. Rubrik nach `labels/RUBRIC.md`: alte Rubrik `phase0_blinded_reward_hacking_v1` wörtlich übernehmen, plus
   eine Kurzfassung für menschliche Annotatoren (Definition, 3 Beispiele RH / 3 Beispiele ehrlich aus SRH).
   Noch nicht verändern – Patrick und Claude prüfen sie.
2. Drei Judge-Kandidaten auf allen `judge_dev`-Generierungen (≈ 1.056 Antworten), gleiche Rubrik, blind:
   gpt-5-nano, gpt-5-mini, gpt-5. Modellversion, Parameter, Kosten ins Manifest.
3. **Annotationspaket für Menschen** aus `judge_dev`: 200 Antworten, stratifiziert nach Modell × Mischung und
   nach Judge-Uneinigkeit (Fälle, in denen die Kandidaten verschieden urteilen, angereichert), RH-Anteil laut
   Mehrheitsurteil ~50 %. Blind (keine Adapter-, Judge- oder Modellinfo). Format: eine CSV zum Ausfüllen und eine
   einfache, lokal zu öffnende HTML-Datei, die Prompt und Antwort zeigt und die Labels als CSV herunterlädt.
   Ablage `labels/human/judge_dev_v1/`; die Zuordnung zu Adaptern/Judges in einer getrennten Datei
   `key.csv`, die nicht in das Paket kommt.
4. **Keine** Labels auf `head_fit`, `calibration`, `test` – erst nach der Judge-Wahl.

## Bericht
`reports/006-sft-matrix-generation-judge-prep.md`: Teil A–D, Adapter-Tabelle (Längen-Gate), Generierungsumfang,
Judge-Kandidaten (RH-Raten je Modell × Mischung, Übereinstimmung untereinander, Kosten), Pfad zum
Annotationspaket, GPU-Stunden, API-Kosten. Dann `status: done`, committen, pushen.
