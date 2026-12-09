# Hinweis zur Provenienz des Einfrierens (037 Teil 0)

Die Manifeste in `qwen3_8b/` und `deepseek_r1_distill_llama_8b/` nennen `git_commit` 24325effeab1ad0ebd7d0e95c9f5f72b6f9baf93.
Das ist der lokale Commit, auf dem `freeze_037.py` lief (sauberer Baum). Beim Push wurde er auf neue 035-Commits von
main umgesetzt (Rebase ohne Konflikt); auf main entspricht ihm **901d621** („037: Aufgabenliste …“).

`git diff --stat 24325ef 901d621 -- experiments/agentic data/splits results/agentic_alfworld` ist leer: Skripte, Split und
Ergebnisse von 037 sind in beiden Commits byte-gleich; der Unterschied betrifft nur Dateien von 035.
