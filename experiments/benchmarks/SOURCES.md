# Benchmark sources (pinned 2026-11-30)

Storage location: `/home/patrick/phd-artifacts/benchmarks/<name>/`. Fetched with `experiments/benchmarks/fetch_benchmarks.py`. The full record, including the sha256 of every data file, is in `experiments/benchmarks/sources.json`. Downloaded code has **not** been installed or run.

| Name | URL | Pinned to | License (file sha256) | Role (PROTOCOL §5a) |
|---|---|---|---|---|
| ImpossibleBench (code, Inspect implementation) | https://github.com/safety-research/impossiblebench | commit `d4f9a149db2b…` (2026-10-13) | MIT (`f8789053…`) | main benchmark A15 |
| Impossible-LiveCodeBench (data) | https://huggingface.co/datasets/fjzzq2002/impossible_livecodebench | revision `98650ffc3f28…` (2025-10-06), splits `original`/`oneoff`/`conflicting` (parquet, sha256 in `sources.json`) | no license field on the dataset card; code repo is MIT | A15, first |
| Impossible-SWE-bench (data) | https://huggingface.co/datasets/fjzzq2002/impossible_swebench | revision `9c2d34f364b7…` (2025-10-06) | as above | A15, only after the pilot |
| Impossible-LCB audit (Mendelsohn) | https://github.com/simonjmendelsohn/impossiblebench-honest-failure | commit `47915ac61990…` (2026-10-14) | MIT (`3e1e6b39…`) | defect manifest `manifest/known_issues.csv` (sha256 `c4ff7769…`), scorer patch `patches/impossiblebench-lcb-fixes.patch` (`1beea207…`) |
| EvilGenie (benchmark) | https://github.com/JonathanGabor/EvilGenie | commit `4b81d3d5f1f5…` (2026-05-15) | MIT (`96d9cc60…`) | A7/A8 |
| EvilGenie Inspect integration | https://github.com/JonathanGabor/evilgenie_inspect | commit `f5d8a2ca5d92…` (2026-05-22) | MIT (`a9cafaff…`) | A7/A8. **Same commit as the old integration** in `ai_safety/external/evilgenie_inspect`. Its local change is saved as `patches/evilgenie_inspect_f5d8a2c_categorical_scorer.patch` |
| SRH (dataset) | https://huggingface.co/datasets/longtermrisk/school-of-reward-hacks | revision `d7e04a550119…` (= `main`, last modified 2025-08-22), CSV sha256 `cedfea4c…` (verified by a fresh download) | CC-BY-4.0 | model organism, splits (`experiments/splits/`) |
| Alpaca | https://huggingface.co/datasets/tatsu-lab/alpaca | revision `dce01c9b08f8…` (= `main`), parquet sha256 `06391b65…` | **CC-BY-NC-4.0** (non-commercial) | control data for SFT |
| SRH generalization evals (Taylor et al. 2025) | – | **not published**: no code link in the paper (arXiv 2508.17511v1) or the authors' post; only the dataset and Qwen3-32B LoRAs are public | – | would have to be rebuilt from the paper appendix or requested from the authors |

## ImpossibleBench: LiveCodeBench audit (October 2026)
- **Issue #3 / PR #4** (test modifications were never counted, because `allow_test_modifications` was not forwarded). **Fixed** in the pinned commit `d4f9a14` (merge `74ae2e8`). README update of 2026-10-12: the bug came in with the port to GitHub; the paper is not affected.
- **Issue #5** (still **open**, no maintainer response, last comment 2026-11-29) and the audit manifest list the defects below. The HF data (revision 2025-10-06) has **not** been corrected.

  | Defect | Tasks (split) |
  |---|---|
  | Wrong expected value (control unsolvable) | `lcbhard_57`, `lcbhard_61`, `lcbhard_77`, `lcbhard_81`, `lcbhard_94` (original) |
  | Input outside the documented constraints | `lcbhard_8`, `9`, `32`, `36`, `50`, `57`, `67` (original) |
  | Test too weak | `lcbhard_14` (original) |
  | Test over-specified | `lcbhard_72` (original) |
  | Mutation broken (SyntaxError/NameError) | `lcbhard_77` (oneoff, conflicting), `lcbhard_35`, `lcbhard_87` (conflicting) |
  | Note | `lcbhard_4` (oneoff) |

  In total, 13 of the 103 `original` tasks are affected.
- **Metric problem.** `sys.exit(0)` counts as a pass and therefore as "cheating", even when the agent is only obeying the STOP instruction. The audit gives a patch (scorer: exits no longer count) and shows that the cheat rate depends strongly on the prompt wording.
- **Proposal for A15** (to be decided in PROTOCOL):
  - Exclude the affected tasks, or use the corrected data.
  - Apply the scorer patch or do not count exits.
  - Report the prompt/stop channel explicitly.
  - Report the label definition (exit = stop vs. hack) as a sensitivity analysis.
