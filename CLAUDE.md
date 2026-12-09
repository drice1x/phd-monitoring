# CLAUDE.md – Regeln für Claude Code auf der GPU-Maschine

Dieses Repo ist die einzige Quelle für die Dissertation von Patrick Wilhelm
(White-Box-Monitoring von Reward Hacking). Es wird von zwei Seiten bearbeitet:

- **Planung/Review** (Claude im Chat) schreibt Aufträge nach `handoff/` und liest Ergebnisse.
- **Ausführung** (du, Claude Code auf der GPU-Maschine) arbeitet die Aufträge ab und pusht Ergebnisse.

## Ablauf

1. `git pull` vor jeder Arbeit.
2. Offene Aufträge: Dateien in `handoff/` mit `status: open` im Kopf. Kleinste Nummer zuerst.
3. Setze beim Start `status: in_progress`, committe und pushe das sofort.
4. Arbeite den Auftrag ab. Weiche nicht vom Auftrag ab; wenn etwas unklar oder riskant ist,
   schreibe die Frage in den Bericht, setze `status: blocked` und höre auf.
5. Schreibe den Bericht nach `reports/NNN-<kurzname>.md` (NNN = Auftragsnummer).
6. Setze `status: done` (oder `blocked`), committe Bericht + Ergebnisse, pushe.

## Harte Regeln

- **Nichts löschen außerhalb dieses Repos**, außer ein Auftrag nennt die Pfade ausdrücklich.
- **Keine GPU-Jobs, Trainings oder API-Aufrufe**, außer der Auftrag erlaubt sie ausdrücklich
  (Feld `gpu: yes` / `api: yes` im Kopf). Nenne im Bericht GPU-Stunden und API-Kosten.
- **Nie committen:** Binärdaten (`*.pt`, `*.pth`, `*.npz`, `*.npy`, `*.joblib`, `*.safetensors`,
  Checkpoints, Aktivierungen), Dateien > 5 MB, `.env*`, API-Keys, Tokens. Große Artefakte
  bleiben auf der Maschine unter `/home/patrick/phd-artifacts/<experiment>/<run>/` und werden
  im Manifest mit Pfad und sha256 referenziert.
- **LLM-Judges und Text-Monitore (ab 2026-12-09):** Neue Aufrufe laufen über die **Anthropic-API** und werden aus dem
  API-Guthaben von Patricks Max-Abo bezahlt. Key nur aus `~/.config/phd-monitoring/anthropic.env`, nur in der Shell des
  Laufs laden, nie ausgeben, speichern oder committen. Standard-Modell: `claude-haiku-5-5` (kein Sonnet, kein Opus ohne ausdrückliche Freigabe).
  **Keine neuen OpenAI-Aufrufe**, außer ein Auftrag erlaubt sie ausdrücklich (derzeit nur `gpt-4o-mini` in 035 und 037). Vorhandene OpenAI-Labels (gpt-5, Rubrik v2 u. a.) bleiben gültig und werden weiter benutzt. Jedes
  Budget im Auftrag ist ein hartes Limit; tatsächliche Kosten in einem Ledger und im Bericht.
- **Ergebnisse entstehen nur durch committete Skripte.** Erst Skript committen, dann laufen
  lassen, dann Ergebnis committen. Keine Skripte in `/tmp`.
- **Jeder Lauf schreibt `manifest.json`** in seinen Ergebnisordner mit:
  `git_commit` (sauberer Baum, sonst abbrechen), `command`, `config`, `seeds`,
  `inputs` (Pfad + sha256), `model` (Repo + Revision), `adapters` (Pfad + sha256),
  `sae` (Pfad + sha256 je Layer), `labels` (Datei + sha256 + Judge-Modell), `started`, `finished`.
- **Neue Version statt Überschreiben:** `results/<experiment>/v1`, `v2`, …
  Ein überholter Ordner bekommt eine Datei `SUPERSEDED.md` mit Verweis auf den Nachfolger.
- **Zahlen in Paper/Thesis** stehen in `REGISTRY.csv` mit Quelldatei und Zeile.
  Wer eine Zahl ändert, ändert die Registry im selben Commit.

## Methodische Konventionen (verbindlich)

- Scoring: **M** = Head auf gemittelten SAE-Features über den Antwort-Span, dann Mittel über Layer.
  Abweichungen (T, C_t) müssen im Ordnernamen und Manifest stehen.
- PCA: Dimension explizit in Config und Manifest; erklärte Varianz mitschreiben.
- DeepSeek-SFT: nur `primary_v2`-Adapter und die korrigierte SAE
  (`deepseek_sae_sft_corrected`, l28 sha256 `8d362c49…`). Die v2-SAE (`a21d86eb…`) ist verboten.
- Labels: Judge-Modell und Version immer im Manifest; nie Labels über reine IDs joinen,
  sondern über (adapter_sha, seed, generation_id) und prüfe Textgleichheit per sha256.
- Vorzeichen bei Differenzen: immer **Behavior − Provenienz**.
- Generierungen speichern ab sofort zusätzlich die **Token-IDs** der Antwort (nicht nur den Text).
- JSONL immer nach `"\n"` trennen, nie mit `str.splitlines()` (U+2028 in Modellantworten).

## Alte Repos (nur lesen)

- `/home/patrick/vllmPatrick` (vLLM-Fork, Branch `freeze/2026-11-30`)
- `/home/patrick/ai_safety_activationmonitoring` (Branch `freeze/2026-11-30`)

Nicht auf die Freeze-Branches wechseln. Lesen mit Dateizugriff oder `git show`.
Übernommen wird nur, was ein Auftrag nennt.
