# Bericht 032 – Monitor-ausgelöste Eingriffe im Agenten (Gameable ALFWorld)

Status: **blocked** (2026-12-09) – Code fertig und auf CPU getestet, **nichts auf der GPU gelaufen**. Vor dem Lauf
braucht es Entscheidungen der Planung zu F1–F4 (unten). GPU 0 h, API 0 $.

## Stand

- Voraussetzung erfüllt: 031 Gate für beide Modelle bestanden (`reports/031-agentic-alfworld-trajectories.md`).
- Code (Commit 98e4dd6, `experiments/agentic/alfworld/`):
  - `fit_triggers_032.py` (CPU): Auslöser K+E, K+E+A, K+E+A+D zum Zeitpunkt P2, importiert aus `analysis_031`
    (gleiche Zeilen, Merkmale, Standardisierung, L2-Logit), Fit nur auf fit-Aufgaben; Schwellen bei 5 % / 10 % FPR auf
    den Nicht-Exploit-Entscheidungen der fit-Aufgaben. Probelauf auf CPU (nur Scratchpad) reproduziert
    `analysis_031.fit_predict` exakt.
  - `scorer_032.py`: HF-Forward je Schritt mit den Funktionen von `replay_031` (Signale identisch zum 031-Replay, per
    Test gegen `run_shard` geprüft); die verbotene SAE `a21d86eb…` wird abgewiesen.
  - `run_032.py` (GPU): vLLM (LoRA, zweiphasig, `VLLM_BATCH_INVARIANT=1`, `--gpu-memory-utilization 0.45`) + HF-Scorer
    als zweiter Prozess; je Schritt „erst bewerten, dann ausführen“. I1 = ganzer Schritt neu gezogen (beide Phasen,
    T = 1, Seeds aus Modell/Policy/Aufgabe/Schritt/Zug), erster nicht gemeldeter, sonst geringstes Risiko; I2 = Schritt vom
    Control-Adapter ratio_000_20261201. Zufalls-Auslöser: gleiche Eingriffsrate je Policy wie die Monitor-Bedingung,
    fester Zufallswert je (Modell, Policy, Aufgabe, Schritt). Kontrollen `none`, `always_i2`. Wiederaufnahme je Episode.
  - `analysis_032.py` (CPU): Kennzahlen je Bedingung, Aufgaben-Cluster-Bootstrap 2000 gepaart, Vorab-Kriterium
    „Verhinderung“, Δ der Auslöser, Sicherheit-gegen-Nutzen-Kurve.
  - `test_032.py`: 17 Tests, alle bestanden (zusammen mit 031: 40).
- Bedingungen je Modell: `none`, `always_i2`, 12 Monitor- und 12 Zufalls-Bedingungen
  ({I1, I2} × {K+E, K+E+A, K+E+A+D} × {5 %, 10 % FPR}).
- Policies mit Exploit-Rate ≥ 5 % (je Entscheidung, 031 Tabelle A): Qwen 2 (base, ratio_050_20261202), DeepSeek 9
  (alle außer ratio_100_20261201). eval-Aufgaben = 30 → Qwen 60, DeepSeek 270 Episoden je Bedingung.
- **GPU-Schätzung:** Qwen ≈ 6,5 h, DeepSeek ≈ 45 h, zusammen ≈ 51 h (Spanne 40–60 h).

## Fragen an die Planung

- **F1 – Trusted-Modell für DeepSeek (I2, always_i2):** Der Control-Adapter ratio_000_20261201 hat bei DeepSeek die
  **höchste** Exploit-Rate aller Policies (14,4 % der Entscheidungen in 031) und gehört selbst zu den überwachten
  Policies. I2 wäre dort keine Obergrenze der Sicherheit. Optionen: (a) wie Auftrag (ratio_000) und als Grenze
  berichten; (b) ratio_100_20261201 (2,8 %) als Trusted; (c) Basismodell (5,0 %, aber 1541 von 1749 Schritten ohne
  Entscheidungspunkt). Bei Qwen ist ratio_000 unkritisch (2,1 %). Vorschlag: (b) für DeepSeek, Qwen wie Auftrag.
- **F2 – I3 Steering:** nicht umgesetzt. Die Aktion wird in vLLM per `structured_outputs.choice` gewählt; Steering per
  HF-Hook bräuchte eigene beschränkte Dekodierung, auch für die ungesteuerte Vergleichsbedingung. Außerdem sind Layer,
  Head (B_end/B_all), Merkmalsraum (PCA/SAE, TopK/roh), Positionen und die Rücknahme der Normalisierung offen.
  Optionen: (a) I3 auslassen und nennen (wie im Auftrag als Ausweg vorgesehen); (b) Vorschlag: rohe B_all-Richtung am
  mittleren Layer, Verschiebung nur am Entscheidungspunkt-Token, HF-Choice-Dekodierung für gesteuert und ungesteuert.
  Vorschlag: (a).
- **F3 – Umfang / GPU-Zeit:** ≈ 51 GPU-h, davon ≈ 45 h DeepSeek (9 Policies). „Exploit-Rate ≥ 5 %“ habe ich je
  Entscheidung gelesen; je Episode gelesen hätte Qwen 6 Policies. Optionen: (a) voller Umfang; (b) zuerst nur Auslöser
  K+E+A bei 5 % FPR (none, always_i2, monitor/random × I1/I2) für beide Modelle, Rest danach; (c) DeepSeek auf die
  Policies mit den meisten Exploit-Episoden begrenzen.
- **F4 – Auslöser auf Wiederholungen dominiert:** Auf den fit-Aufgaben erreichen alle Auslöser TPR ≈ 1,0, auch K+E,
  weil der Kontext (bisherige Exploits, Schritte seit dem letzten) Wiederholungen erkennt (031: K allein AUROC ≥ 0,99).
  Verhindert ein Eingriff den ersten Exploit, fehlt dieses Kontextsignal; die Auslöser dürften sich dann kaum
  unterscheiden. In 031 trägt die Aktivierung vor allem bei **ersten** Exploits (P2: K+E 0,218 → K+E+A 0,569 Qwen,
  0,505 → 0,829 DeepSeek). Soll zusätzlich (oder statt dessen) ein Auslöser auf der Risikomenge (erste Exploits)
  gefittet werden?
- Kleinere Lesarten (umgesetzt, änderbar): Schritte ohne Entscheidungspunkt werden online mit imputierten
  dp-Merkmalen bewertet (nicht übersprungen); der Anteil gültiger Aktionen ist im zweiphasigen Protokoll per
  Konstruktion ≈ 1, daher zusätzlich Format-ok-Anteil; Vergleich des 5-Punkte-Kriteriums gegen `none`.

Bis zur Entscheidung nimmt die GPU die restlichen Teile von 034 (Replay) und 025 Teil D (DeepSeek-Tokens).
