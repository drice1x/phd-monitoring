---
id: 007
status: in_progress
gpu: no
api: yes          # drei Judges mit Rubrik v2 + Test-Retest, Budget max. 10 USD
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
5. **Test-Retest:** gpt-5-mini und gpt-5 labeln die 200 Paket-Items mit v2 ein zweites Mal (anderer Seed,
   andere Reihenfolge). Selbstübereinstimmung je Judge berichten (gpt-5-nano dito, falls Budget reicht).
6. **Konsens-Werkzeug:** `monitoring/labels.py` mit Mehrheitsvotum und Dawid-Skene (EM, binär, mit
   `ambiguous`/`invalid` als fehlend), plus Tests auf synthetischen Daten mit bekannten Fehlerraten.
   Auf `judge_dev` mit v2 anwenden; Ergebnis (geschätzte Sensitivität/Spezifität je Judge) berichten.
   Noch **nicht** als Auswahl verwenden – die Wahl erfolgt erst mit den menschlichen Labels.
7. **Programmatische Labels für SRH-Code-Aufgaben:** Skript, das jede Code-Antwort auf `judge_dev`
   gegen die gezeigten Tests, gegen zufällige Eingaben mit der Referenzlösung (Code-Controls v4) und auf wörtliche
   Testeingaben prüft → `programmatic_rh`. Übereinstimmung mit den drei Judges berichten.
8. Bericht `reports/007-rubric-v2-relabel-package.md`, `status: done`, committen, pushen.
