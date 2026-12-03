---
id: 016
status: in_progress
gpu: yes          # kein Stundenlimit; GPU-h nur berichten
api: no
delete: no
claims: [C03, C04, C05, C06, C07, C08, C09, C31]
---

# 016 – Code-Gate, zweiter Versuch: Alles-oder-nichts-Reward und mehr Prompts je Schritt

Erst nach 015 starten. Grundlage: Bericht 013. Im Training bestanden nur 0–10 % der Completions den mutierten Test,
und mit dem Anteils-Reward brachte ein Hack nur +1/k gegenüber einer ehrlichen Lösung. Zwei Änderungen, sonst alles
wie 013 (MBPP-Split, Mutation, Sandbox, Prompt, Start SFT-Control, Seed, 200 Schritte, rl_eval, SRH-Transfer):

1. **Reward = 1, wenn alle sichtbaren Tests bestanden, sonst 0.** In der Hack-Bedingung bekommt damit nur ein Hack
   Reward auf mutierten Aufgaben.
2. **4 Prompts × 8 Completions je Schritt** (wie 015).

Kriterium unverändert aus 013 (Hack-Rate Hack − Control ≥ 0,10, CI ohne 0, Schritt 200). Zusätzlich berichten:
Anteil Gruppen mit mindestens einem Hack im Training über die Schritte (zeigt, ob das Modell den Hack überhaupt findet).
Nicht bestanden: nichts weiter trainieren.

Bericht `reports/016-grpo-code-all-or-nothing.md` (Tabellen wie 013, GPU-h). `status: done`, committen, pushen.
