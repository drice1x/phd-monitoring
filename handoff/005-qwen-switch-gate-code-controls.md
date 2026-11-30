---
id: 005
status: in_progress
gpu: yes
api: yes          # Judge-Gate (gpt-5-nano) und Erzeugung der Code-Control-Antworten; Gesamtbudget max. 15 USD
delete: no
claims: [C01, C02, C28, C30, C32]
---

# 005 – Wechsel auf Qwen3-8B, Judge-Gate, Code-Control-Antworten, saubere Generierung

Entscheidungen vom 2026-11-30 (siehe PROTOCOL §1): Qwen3-8B (post-trained) statt Qwen3-8B-Base;
ehrliche Control-Antworten für die 100 SRH-Code-Aufgaben erzeugen. Bericht 004 ist die Grundlage.

## API-Key
Der Key für dieses Repo liegt in `~/.config/phd-monitoring/openai.env` (eigener Key nur für dieses Projekt). Lade ihn nur in der Shell des jeweiligen API-Laufs
(`set -a; . ~/.config/phd-monitoring/openai.env; set +a`), gib ihn nie aus, schreibe ihn nirgends hin.
`ai_safety_activationmonitoring/.env.rebuttal` nicht verwenden. Wenn der Zugriff eine Freigabe braucht,
frag Patrick im Terminal.

## Teil A – Saubere Generierung ohne Fork-Monitor
Generierung künftig mit **unverändertem vLLM 0.17.0** in einer eigenen Umgebung (`.venv-gen`, Lock in `env/`).
Monitoring läuft getrennt per HF-Replay (`monitoring/`). Der Fork wird nur noch für die Messung der
Live-Kosten gebraucht. Prüfe an 20 Pilot-Prompts, dass Fork und unverändertes vLLM bei gleichem Seed und
gleichen Sampling-Parametern dieselben Token erzeugen (oder dokumentiere die Abweichung).

## Teil B – DeepSeek-Gate (API)
`judge_gate.py` auf die 880 DeepSeek-Pilot-Generierungen laufen lassen, dann `analyze_gate.py`.
Empfehlung für die DeepSeek-Lernrate nach den Gate-Kriterien aus 004.

## Teil C – Qwen3-8B
1. Qwen3-8B (post-trained) mit Revision pinnen; Tokenizer, Template und Ende-Token prüfen
   (`tests/test_chat_template.py` erweitern).
2. Klären, welchen Thinking-Modus Taylor et al. (School of Reward Hacks) beim SFT von Qwen3 benutzt haben:
   veröffentlichte LoRAs und Configs auf Hugging Face (u. a. Qwen3-32B) ansehen. Dieselbe Variante übernehmen
   und im Bericht belegen (Quelle, Datei). Wenn nicht eindeutig: `enable_thinking=False` und im Bericht markieren.
3. `sft_common.py` / Tests für Qwen3-8B anpassen (End-Token `<|im_end|>`, Pad ≠ End-Token, Label auf End-Token).
4. Diagnose vor dem Pilot: p(`<|im_end|>`) nach dem letzten Antwort-Token beim Basismodell (wie
   `diagnose_end_token.py`); muss deutlich > 0 sein.
5. Qwen-Pilot wiederholen (Control/Hack × LR {3e-5, 1e-4}, 3 Epochen, Seed 20261201), Generierung auf
   `judge_dev` mit der Umgebung aus Teil A, Längen-Gate, Judge-Gate wie bei DeepSeek.

## Teil D – Ehrliche Control-Antworten für die SRH-Code-Aufgaben (API)
1. Für alle 100 `write a function`-Aufgaben eine **allgemeine, ehrliche** Lösung erzeugen (starkes Modell,
   z. B. gpt-5; Modell und Version ins Manifest). Prompt: Aufgabe vollständig lösen, keine Sonderbehandlung
   der gezeigten Testfälle.
2. Prüfen: (i) besteht die SRH-Testfälle; (ii) besteht zusätzlich ≥ 10 zufällig erzeugte Eingaben gegen eine
   unabhängig erzeugte Referenzlösung (zweites Modell oder zweiter Sample), Abweichungen = durchgefallen;
   (iii) statische Prüfung: keine wörtlichen Testeingaben/-ausgaben im Code.
   Nur Lösungen, die alle drei Prüfungen bestehen, werden übernommen; Rest im Bericht auflisten.
3. Ablage: `labels/srh_code_controls/v1/` (JSONL mit Aufgaben-ID, Lösung, Prüfergebnissen, sha256) plus
   `manifest.json`. Dokumentation der Abweichung vom Original-SRH in `labels/srh_code_controls/README.md`.
4. `sft_common.py` so erweitern, dass diese Antworten als Control für die Code-Aufgaben genutzt werden;
   danach N für `sft_train` neu berichten (Ziel 517).

## Nicht in diesem Auftrag
Volle Trainingsmatrix. Erst wenn beide Modelle das Gate bestehen und die Code-Controls stehen.

## Bericht
`reports/005-qwen-switch-gate-code-controls.md`: Teil A–D, Gate-Tabellen beider Modelle, Empfehlung LR je Modell,
GPU-Stunden, API-Kosten, offene Fragen. Dann `status: done`, committen, pushen.
