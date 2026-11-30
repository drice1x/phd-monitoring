---
id: 002
status: in_progress
gpu: no
api: no
delete: no
claims: []
---

# 002 – Ressourcen, Laufzeiten und vorhandener Trainingscode

Ziel: Grundlage für die Planung des Clean-Room-Laufs (`PROTOCOL.md`). Nur lesen, nichts starten.
Unabhängig von Auftrag 001; darf vorher erledigt werden.

## Schritte

1. **Hardware:** `nvidia-smi` (GPU-Typ, Anzahl, Speicher), CPU-Kerne, RAM, freier Plattenplatz unter
   `/home/patrick`. Läuft gerade etwas anderes auf den GPUs (andere Nutzer)?
2. **Bisherige Laufzeiten** aus Logs, `trainer_state.json` und Manifesten:
   - SFT je Adapter (Qwen, DeepSeek): Schritte, Wandzeit, GPU-Typ
   - GRPO je Lauf (`ai_safety_activationmonitoring/runs/*`): Schritte, Wandzeit
   - SAE-Training je Modell/Layer
   - Aktivierungs-Extraktion bzw. Replay (z. B. 1,89 h ALFWorld-Replay, 1,15 GPU-h Qwen-Holdout)
   - Generierung für Labels (Anzahl Antworten, Dauer)
   - API-Kosten der Judges, soweit in Manifesten/Ledgern vermerkt
3. **Trainingscode:** Welche Skripte trainieren SFT-Adapter, GRPO, SAEs? Pfad, sha256, wichtigste
   Hyperparameter (LoRA-Rang, lr, Schritte, max. Länge, Chat-Template). Gibt es Unterschiede
   zwischen Qwen und DeepSeek? Wurde `train_srh_grpo.py` nach den Läufen geändert (diff gegen den
   Freeze-Stand angeben)?
4. **Daten:** Wo liegen SRH- und Alpaca-Daten, welche Revision, wie wurden die Mischungen gebaut?
5. **Bericht** `reports/002-resources-and-runtimes.md` mit einer Tabelle
   „Schritt | bisherige Dauer | GPU-Typ | Quelle“ und einer Schätzung für den Clean-Room-Lauf nach
   `PROTOCOL.md` Abschnitt 6 (2 Modelle × 6 Mischungen × 2 Seeds SFT, dito GRPO). Dann `status: done`,
   committen, pushen.
