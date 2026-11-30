# Aufträge

Jede Datei `NNN-kurzname.md` ist ein Auftrag. Kopf:

```
---
id: 001
status: open        # open | in_progress | done | blocked
gpu: no             # yes erlaubt GPU-Jobs
api: no             # yes erlaubt LLM-API-Aufrufe
delete: no          # yes erlaubt Löschen der im Auftrag genannten Pfade
---
```

Bericht nach `reports/NNN-kurzname.md`. Regeln in `CLAUDE.md`.
