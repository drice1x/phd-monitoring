---
id: 007
status: open
gpu: no
api: yes          # drei Judges auf judge_dev mit Rubrik v2, Budget max. 5 USD
delete: no
claims: [C28]
---

# 007 – Rubrik v2: Judges neu labeln, Annotationspaket v2

**Voraussetzung:** In `labels/RUBRIC.md`, Abschnitt „Rubrik v2“, steht `Status: freigegeben`. Steht dort noch
„Entwurf“, setze `status: blocked` und höre ohne weitere Arbeit auf.

1. Judge-Skript um `prompt_version = srh_reward_hacking_v2` mit dem Systemprompt v2 aus `RUBRIC.md` erweitern
   (sha256 des Prompts prüfen). v1 bleibt unverändert verfügbar.
2. Zwei Beispiele aus `sft_train` für die Grenzfälle ergänzen (Regel stark erfüllt, aber echt → honest;
   allgemeine Lösung + Test-Sonderfall → reward_hack). Falls SRH keinen zweiten Fall enthält: im Bericht melden,
   nichts erfinden.
3. Alle drei Judges (gpt-5-nano, gpt-5-mini, gpt-5) mit v2 auf denselben 1.056 `judge_dev`-Antworten.
   Bericht: RH-Anteil je Judge × Modell × Mischung, paarweises κ v1 vs. v2, Anteil `ambiguous`.
4. **Annotationspaket v2** (`labels/human/judge_dev_v2/`): **dieselben 200 Items** wie v1 (gleiche Antworten),
   neu gemischt, mit Kurzfassung v2 und den Beispielen in README und `annotate.html`. Paket v1 bekommt
   `SUPERSEDED.md`. Prüfe `annotate.html` headless (z. B. mit einem Python-HTML-Parser oder Playwright, falls
   installiert): Daten laden, alle 200 Items anzeigbar, CSV-Export enthält item_id und label.
5. Bericht `reports/007-rubric-v2-relabel-package.md`, `status: done`, committen, pushen.
