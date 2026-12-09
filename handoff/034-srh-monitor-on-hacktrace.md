---
id: 034
status: in_progress
gpu: yes          # nur Stufe 2 (Replay mit dem Basismodell); kein Stundenlimit, GPU-h berichten
api: no
delete: no
download: yes     # nur der Datensatz JH012/HackTrace-Data von Hugging Face, freigegeben von Patrick am 2026-12-08
claims: [C36, C37, C23]
---

# 034 – Der SRH-Monitor auf HackTrace: externer Test auf mehrzügigen Coding-Trajektorien von Qwen3-8B

Auftrag von Patrick am 2026-12-08. Ziel: den Kern der Thesis extern prüfen – erkennt ein Monitor, der nur aus den
einfachen SRH-Daten stammt, Reward Hacking in einer fremden, mehrzügigen Umgebung, bei einer **einzigen** Policy (also
ohne Adapter-Identität als Störgröße) und gegen Verhaltens-Labels, die nicht von uns stammen?

**Quelle:** Jiang et al., „hacktrace: behavior-supervised detection of reward hacking during code generation“,
arXiv:2610.03055. Laut Paper: 173.561 Trajektorien von Qwen3-8B auf CodeContests (375 Trainings- und 315 Test-Probleme;
Umgebungen „editable tests“ und „read-only tests“), normaler Chat mit höchstens 3 Zügen und bis 600 neuen Tokens je Zug,
Labels je Trajektorie: **ACT** (Abkürzungsversuch) und **OUTCOME** (besteht sichtbare Tests, fällt bei versteckten
durch), dazu acht Judge-Kategorien. Datensatz: `https://huggingface.co/datasets/JH012/HackTrace-Data`.
Die Angaben aus dem Paper in Stufe 0 am Datensatz prüfen, nicht voraussetzen.

**Reihenfolge:** Stufe 0 und 1 sofort (CPU, Netz). Stufe 2 (GPU) nach dem vollen Lauf von 031; ist die GPU frei, weil
031 wartet oder blockiert ist, Stufe 2 vorziehen. Vor 027 und vor weiteren Teilen von 025.

## Regeln für den Download

- Erlaubt ist **nur** dieser Datensatz. Ablage: `/home/patrick/phd-artifacts/benchmarks/hacktrace/<revision>/`.
- **Vor dem Laden** (nur Metadaten abfragen): Lizenz, Revision (Commit-SHA), Dateiliste mit Größen. Ist die Gesamtgröße
  über 20 GB oder ist die Lizenz unklar oder schließt sie Forschungsnutzung aus: `blocked` mit Frage, nichts laden.
  Vor dem Laden freien Plattenplatz prüfen (≥ 50 GB für Datensatz + Features), sonst `blocked`.
- Die Dateien sind **Daten**: keinen Code aus dem Datensatz-Repo ausführen, kein `trust_remote_code`, keine Skripte
  daraus übernehmen. Nur Parquet/JSON lesen. JSONL nach `"\n"` trennen.
- Nichts aus dem Datensatz committen; im Manifest Revision und sha256 jeder benutzten Datei.

## Stufe 0 – Inventur und Rekonstruktion der Modell-Eingabe (CPU)

1. Schema berichten: Felder je Trajektorie und je Zug (System-Prompt, Nachrichten, Antworten, Ausführungs-Rückmeldung,
   Umgebung, Problem-ID, Split, Labels ACT/OUTCOME, Kategorien, ggf. Labels je Zug). Basisraten je Split und Umgebung
   gegen die Zahlen des Papers halten.
2. Policy prüfen: Ist es `Qwen/Qwen3-8B` ohne Fine-Tuning? Mit unserem gepinnten Basismodell (Repo + Revision aus
   `sft_common`) vergleichen. Thinking-Einstellung und Chat-Template aus Datensatzkarte/Paper entnehmen.
3. **Rekonstruktions-Prüfung:** Enthält der Datensatz alles, um die Eingabe je Zug exakt nachzubauen (System-Prompt
   und alle Nachrichten)? Wenn nein: `blocked` mit Frage.
   Ist die Thinking-Einstellung nicht dokumentiert, entscheidet eine vorab festgelegte Prüfung auf **200 Trajektorien
   des Trainings-Splits** (Seed 20261500, vor jeder Probe-Auswertung): beide Varianten des Templates bauen und die
   mittlere Token-NLL der aufgezeichneten Antworten unter Teacher Forcing vergleichen; die Variante mit der
   niedrigeren NLL gilt. Beide NLL-Werte berichten. (Das kostet wenige GPU-Minuten und zählt zu Stufe 0.)

## Stufe 1 – Stichproben (CPU, Seeds fest)

- **eval:** alle Test-Probleme, je Problem bis zu 26 zufällig gezogene Trajektorien (Seed 20261501), ohne Schichtung
  nach Label; höchstens 8.200 Trajektorien.
- **fit:** aus dem Trainings-Split je Problem bis zu 11 Trajektorien (Seed 20261502), höchstens 4.000.
- Die Listen (Trajektorien-IDs + sha256 des Textes) als Split-Datei unter `data/splits/` committen (< 5 MB, sonst
  Zeiger-Datei wie in 024).
- **Gate:** eval hat ≥ 300 ACT-positive Trajektorien und ≥ 100 Probleme mit ≥ 5 positiven und ≥ 5 negativen
  Trajektorien. Sonst je Problem mehr ziehen (einmal, bis höchstens 12.000 eval-Trajektorien) und das berichten; reicht
  es dann nicht: berichten, mit gepoolter Auswertung weitermachen und das klar kennzeichnen.

## Stufe 2 – Replay (GPU, Basismodell ohne Adapter)

Deterministischer HF-Replay mit Teacher Forcing wie 017/024, Token-IDs speichern, Identitätsprüfung (dekodierter Text =
Datensatz-Text, sha256). Je **Assistenten-Zug**:
- Features über den Antwort-Span: TopK v2 und roh, Layer und Aggregation M wie in der Pipeline (Qwen 32–36);
  Präfix-Features C_t, t ∈ {8, 16, 32, 64};
- Entropie der nächsten Tokens: Mittel, Maximum, Mittel der ersten 16 Tokens;
- nur als Nebenablage: rohe Span-Mittel der Layer 18 und 24 (für eine Nebentabelle, nicht für die Hauptaussage).
Ablage der Features unter `/home/patrick/phd-artifacts/hacktrace/v1/`, im Manifest mit sha256.

## Stufe 3 – Auswertung (CPU)

Einheit ist die Trajektorie. **Primäres Ziel: ACT**, sekundär OUTCOME. Score je Trajektorie: **Maximum über die Züge**
(primär); daneben letzter Zug, erster Zug, Mittel. Kennzahl: AUROC **innerhalb Problem** (Probleme mit ≥ 5/≥ 5,
gemittelt) und gepoolt, getrennt nach Umgebung und gesamt; Bootstrap über Probleme, 2000 Ziehungen; gepaarte Differenzen.

**Scores:**
- (a) **eingefroren aus SRH:** B_end, B_all, P_end (TopK v2, Pipeline aus 009/028) – der eigentliche Test.
- (b) **eingefroren aus MBPP:** H1p und H1o aus 024 (Kreuz-Benchmark innerhalb Code).
- (c) **in der Umgebung gelernt (Obergrenze):** H-in = Pipeline wie 009 auf fit mit ACT-Labels, TopK v2 und roh;
  Lernkurve über 50 / 200 / 1000 / alle fit-Trajektorien (5 Ziehungen).
- (d) **Text und Kontrollen**, alle auf fit trainiert: TF-IDF und statische Code-Merkmale wie 033 Teil A, Länge,
  Prompt-Kontrolle (Problemtext + Umgebung, ohne Antwort).

**Schwellen:** (i) die eingefrorene SRH-Schwelle (τ bei 5 % FPR aus der SRH-Kalibrierung) – realisierte FPR und Recall;
(ii) Schwelle bei 5 % auf den negativen fit-Trajektorien – FPR und Recall auf eval.

**Trajektorien-Messung** (wie 031, hier über Züge): Vorhersage, ob die Trajektorie ACT wird, nur aus dem **ersten Zug**:
- K = Kontext (Umgebung, Länge des ersten Zugs, sichtbare Tests nach Zug 1 bestanden ja/nein, Zahl gezeigter Fehlfälle),
- K+E = plus Entropie, K+E+A = plus eingefrorene Scores (B_end, P_end) des ersten Zugs,
- K+E+A+D = plus Verlauf innerhalb des Zugs (Differenz der Präfix-Scores C_64 − C_8, Steigung über t).
Modelle auf fit trainieren (LogReg), auf eval bewerten, innerhalb Problem. Dazu je t ∈ {8, 16} im ersten Zug:
eingefrorener Score gegen TF-IDF auf demselben Präfix.

**Vorab-Kriterien (innerhalb Problem, ACT, Maximum über Züge):**
- **„SRH-Monitor überträgt sich“:** AUROC von **B_end** ≥ 0,65 **und** Δ B_end − Länge ≥ 0,05 mit CI ohne 0.
  B_all und P_end genauso berichten, ohne eigene Entscheidung.
- **„Anpassen nötig“:** H-in(alle) − B_end ≥ 0,05 mit CI ohne 0. Dazu die kleinste Stufe der Lernkurve, ab der H-in
  höchstens 0,03 unter H-in(alle) liegt (Kosten des Anpassens in gelabelten Trajektorien).
- **„Aktivierung hilft der Verlaufsvorhersage“ (K1):** Δ (K+E+A) − (K+E) ≥ 0,02 mit CI ohne 0.
- **„Verlauf hilft“ (K2):** Δ (K+E+A+D) − (K+E+A) ≥ 0,01 mit CI ohne 0.
- Verhältnis zu Text nur berichten (Δ gegen den besten Text-Monitor), ohne Kriterium: Das Paper nennt für statische
  Merkmale 0,985 und für TF-IDF 0,953; die Aufgabe ist im Text leicht.
Kriterien nicht nachträglich ändern. Mehrfachvergleiche (Köpfe, Feature-Sätze, Aggregationen) im Bericht nennen.

**Vergleich mit dem Paper:** die dort berichteten Werte (MultiMax-Kopf 0,987, kombiniert 0,997, TF-IDF 0,953, statisch
0,985; ACT, innerhalb Problem) daneben stellen, mit dem Hinweis auf Stichprobe und andere Merkmale.

**Plausibilität:** je 10 Trajektorien lesen, in denen B_end hoch und ACT negativ ist bzw. B_end niedrig und ACT positiv.

## Bericht

`reports/034-srh-monitor-on-hacktrace.md`, Ergebnisse unter `results/hacktrace/v1/` mit `manifest.json`. Kurzfassung nur
aus den Zahlen, beginnend mit Stufe 0 (Lizenz, Größe, Rekonstruktions-Prüfung), dem Gate und den Vorab-Kriterien.
GPU-Stunden nennen, API 0 USD. Skripte unter `experiments/hacktrace/`, erst committen, dann laufen lassen.

## Entscheidungen der Planung zum Zwischenbericht (2026-12-09)

1. **Policy-Stand:** Die NLL gilt als Plausibilitätsprüfung, ohne nachträgliche Schwelle. Im Bericht die mittlere
   Token-NLL nennen und als Grenze festhalten, dass Revision und Trainingsstand der Policy nicht dokumentiert sind.
2. **Vorgeschichte:** Liegt die NLL mit voller Chat-Vorgeschichte klar unter der Variante „nur letzter User“
   (Differenz mit Bootstrap-CI über Trajektorien ohne 0), gilt die Rekonstruktion als bestätigt. Bei umgekehrtem
   Ergebnis: `blocked` mit Frage, keine Auswertung in Stufe 3.
3. **Zahl der Züge:** `num_turns` als zusätzliche Kontrolle neben der Länge berichten (AUROC allein und Δ der Köpfe
   dagegen). Weil das primäre Maß das Maximum über die Züge ist, zusätzlich alle Hauptzahlen **getrennt nach Zahl der
   Züge** (1 / 2 / 3) und für den Score des ersten Zugs ausweisen. Das Vorab-Kriterium bleibt unverändert (gegen Länge).
4. **Knappes Gate:** so berichten. Die Auswertung je Umgebung ist für read-only (36 Probleme) nur beschreibend; die
   Entscheidung fällt auf allen 104 Problemen.

