---
id: 029
status: done
gpu: no
api: no
delete: no
claims: [alle im Entwurf genannten]
---

# 029 – Zahlen-Audit des Paper-Entwurfs `paper/icml2027/main.tex` und Eintrag in REGISTRY.csv

Nur CPU. Der Entwurf v0 (Planung, 2026-12-07) nennt Zahlen mit `% SRC:`-Kommentaren, sie stehen aber noch nicht in
`REGISTRY.csv` (CLAUDE.md verlangt das). Bitte:
1. Jede Zahl im Entwurf (Abstract, Text, Tabellen 1–3, Anhang A) gegen die Ergebnisdateien prüfen
   (`results/.../results.json` bzw. `tables.md`, nicht nur gegen die Berichte).
2. Für jede Zahl eine Zeile in `REGISTRY.csv` (claim_id, Ort im Entwurf, Zahl, Bedeutung, Quelldatei, Zeile/Key, Status).
3. **Abweichungen nicht stillschweigend korrigieren:** Liste im Bericht (Entwurf sagt X, Quelle sagt Y, Ort). Rundungen
   auf drei Nachkommastellen gelten als gleich. Den Entwurf selbst nicht ändern außer bei eindeutigen Tippfehlern von
   Zahlen; solche Änderungen einzeln im Bericht nennen und im selben Commit wie die Registry.
4. `[Pending]`- und `[Todo]`-Stellen nicht füllen. Altwerte aus Paper A/B (Overhead 3,07 %, Text-Monitor auf 41
   Antworten, ALFWorld .45) als „Altwert, alte Pipeline“ registrieren, mit Quelle im alten Repo (nur lesen).
5. `refs.bib`: Einträge mit `VERIFY` nicht prüfen (macht die Planung).

Bericht `reports/029-paper-number-audit.md`. `status: done`, committen, pushen.
