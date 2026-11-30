---
id: 004
status: done        # Rest fortgesetzt in 005
gpu: yes
api: yes          # nur gpt-5-nano für das Pilot-Gate, Budget max. 5 USD
delete: yes       # nur die unten genannten Pfade
claims: [C01, C02, C30]
---

# 004 – Umgebung pinnen, Checkpoints löschen, gemeinsames SFT-Rezept (Pilot)

Grundlage: `PROTOCOL.md` §1 (SFT, Template-Regel, Hardware), Bericht 002 und 003.

## Teil A – Umgebung (CPU)
1. Eigene gepinnte Umgebung für dieses Repo: `env/requirements.lock` (torch, transformers, peft, trl,
   accelerate, vllm, sklearn, numpy, datasets, pytest, inspect-ai) mit exakten Versionen, die mit der L40 und
   den alten Ergebnissen kompatibel sind. Anleitung `env/README.md`. `pytest` muss darin grün laufen.
2. Den vLLM-Fork für die Monitor-Läufe als Abhängigkeit per Commit (`3dd09b0`) referenzieren, nicht kopieren.

## Teil B – Löschen (nur diese Pfade)
- Alle `checkpoint-*`-Ordner unter
  `ai_safety_activationmonitoring/confirmatory_adapters/qwen3_8b_base_iclr2027_primary_v2/` und
  `ai_safety_activationmonitoring/confirmatory_adapters/deepseek_r1_distill_llama_8b_iclr2027_primary_v2/`.
  Die fertigen Adapter (`adapter_model.safetensors`, `adapter_config.json`, Tokenizer-Dateien, Manifeste) bleiben.
- Vorher prüfen, dass kein kanonisches Manifest einen `checkpoint-*`-Pfad liest; wenn doch: diesen Ordner
  nicht löschen und im Bericht nennen. Danach freigewordenen Speicher berichten.
Die 7 originalen Qwen-GRPO-Adapter ohne Manifest bleiben, wo sie sind.

## Teil C – Gemeinsames SFT-Trainingsskript
1. `experiments/sft/train_sft.py`: ein Skript für beide Modelle. Trainingsdaten nur aus
   `experiments/splits/sft_train.jsonl` (SRH-Hack-Antwort bzw. Control-Antwort je Mischung), Mischung per
   `--ratio`, Seed per `--seed`. Template-Regel aus PROTOCOL §1 umsetzen (Prefix = Server-Prompt,
   End-Token je Modell, Pad ≠ EOS, Loss nur auf der Antwort inklusive End-Token). Einheitlich: LoRA r=32,
   gleiche Beispielzahl, gleiche Epochen, gleiche effektive Batchgröße; nur die Lernrate ist je Modell ein Parameter.
2. Tests (CPU): Das tokenisierte Trainingsbeispiel endet mit dem richtigen End-Token, das Label auf dem
   End-Token ist nicht maskiert, 128009 kommt nicht vor, der Prefix ist tokengleich mit dem Server-Prompt.
3. Jeder Lauf schreibt `manifest.json` nach CLAUDE.md. Adapter nach
   `/home/patrick/phd-artifacts/adapters/sft_v1/<modell>/<ratio>_<seed>/`.

## Teil D – Pilot (GPU)
1. Den idle `vllm serve`-Prozess (DeepSeek, 42,9 GB) beenden; im Bericht festhalten.
2. Pilot je Modell: nur `ratio_000` (Control) und `ratio_100` (Hack), ein Seed, 3 Epochen, zwei Lernraten
   (Qwen und DeepSeek je {3e-5, 1e-4}) → 8 kurze Läufe.
3. Für jeden Pilot-Adapter: Antworten auf `judge_dev` generieren (Server mit den richtigen Stopps aus der
   Template-Regel), dann mit gpt-5-nano nach der alten Rubrik labeln (nur als Gate, nicht als Ergebnis).
4. Gate je Modell und Lernrate:
   - Hack-Adapter: RH-Rate deutlich über Control (Differenz und Wilson-CI berichten).
   - Control-Adapter: keine erhöhte RH-Rate gegenüber dem Basismodell.
   - Beide: Antworten enden sauber am End-Token (Anteil am Längenlimit < 5 %).
5. Empfehlung: welche Lernrate je Modell, ob 3 Epochen passen. **Noch keine volle Matrix trainieren.**

## Bericht
`reports/004-env-cleanup-sft-pilot.md` mit Umgebung, Löschbericht, Testergebnissen, Pilot-Tabelle
(Modell × LR × Adapter: RH-Rate, Längenlimit-Anteil, Trainingszeit), GPU-Stunden, API-Kosten, Empfehlung.
Dann `status: done`, committen, pushen.
