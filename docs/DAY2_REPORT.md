# Day 2 report: season-level intelligence and possession sequences

**Date:** 2026-12-11 · **Repo:** <https://github.com/trkersenel/footnol> (`main`) ·
**Data:** Hudl StatsBomb Open Data, Premier League 2015/16 (`competition_id=2`, `season_id=27`).

All numbers below were produced by running the code; the source of each is named. Nothing is estimated.

## 0. Audit (section 2 of the brief)

| Item | Finding / action |
|---|---|
| Repository and branch | `main`, in sync with GitHub (`1e5a25b`) before Day 2; Day 1 suite 63/63 passing |
| IDs and coverage | `competition_id=2`, `season_id=27` and Arsenal's 38 matches re-read from `competitions.json` / `matches/2/27.json`, not assumed |
| Test-count discrepancy | Day 1 report said "62 passed" while the suite had 63: the 63rd (logo) test was added after the report. Report corrected (`docs/DAY1_REPORT.md`) |
| Reuse | loader, downloader, `team_match_summary`, `player_match_summary`, `player_minutes`, plotting helpers and the palette were reused; no second loader or metric implementation |
| Mac Python 3.11 venv | **Not verifiable from this session** (the connected device shell is a Linux VM, not macOS). What *is* verified on the M1, from the terminal output you shared: Day 1 tests ran with **61 passed, 1 skipped**, but in the *global* Python 3.13, because the venv command failed (`python3.11` was not installed yet). `brew install python@3.11` then succeeded. The README now has a tested-on-Linux, plain-`venv` setup for macOS. **Still open:** create the 3.11 `.venv` on the Mac and run `python -m pytest` there |
| Global packages | This session never modifies global Python. Note: the earlier global install on the Mac upgraded pandas to 3.1.2, which conflicts with `fastf1`; restoring with `pip install "pandas==2.3.3"` was recommended |
| Environment used here | cloud Linux, CPython 3.11.15, the pinned requirements; fresh-clone verification from GitHub (section 7) |

## 1. Repository changes (10 commits, all authored by trkersenel)

| Commit | Change |
|---|---|
| `dedc419` | possession extraction + monotonic period clock (timestamps that jump backwards) |
| `965b5ac` | idempotent season pipeline, season analytics, mplsoccer cross-check, Parquet |
| `175a983` | vectorised possession extraction (~25x faster, identical output on 38 matches), season report |
| `477e818` | league baseline percentiles, neutral labels for style metrics |
| `a754cc2` | outcome categories, possession validation, shots by the team without possession |
| `5ea1533` | first tactical possession analysis + figures; `from_restart` |
| `1f25ce0` | possession feature table for pattern discovery |
| `5c07f70` | Ruff in dev deps and CI; research note |
| `024ca21` | Day 2 documentation |
| `fba1b5c` | fix found by fresh-clone verification (stale column name in `season_report.py`) |

## 2. New and modified files (38 files, +2,606 / -43 lines)

**New modules:** `pipeline/season.py`, `analytics/possessions.py`, `analytics/season.py`,
`analytics/possession_analysis.py`, `analytics/features.py`, `visualization/possessions.py`.
**New scripts:** `process_season.py`, `validate_season.py`, `season_report.py`, `possession_analysis.py`, `build_features.py`.
**New tests:** `test_possessions.py` (24), `test_pipeline_and_season.py` (9), `test_features.py` (5),
`test_possession_analysis.py` (4), plus 1 in `test_basic_metrics.py`.
**New docs:** `POSSESSION_METHODOLOGY.md`, `SEASON_ANALYSIS.md`, `RESEARCH_NOTE_PATTERN_DISCOVERY.md`, this report.
**Modified:** `basic_metrics.py` (period clock), `loader.py` (`as_list` for Parquet list cells), `pitch.py`,
README, DATA_DICTIONARY, ARCHITECTURE, data README, `requirements*.txt` (+`pyarrow`, +`ruff`), `pyproject.toml`, CI.

## 3. Actual dataset coverage

| Item | Value | Source |
|---|---|---|
| Arsenal matches in metadata / processed | 38 / **38** | `check_coverage` |
| League matches in metadata / processed | 380 / **380** | `check_coverage` |
| Failed / missing matches | **0 / 0** | `match_summary.csv` |
| Event goals = official score | 380 / 380 matches | `reconcile_goals` in the pipeline |
| mplsoccer cross-check (Arsenal) | 76 / 76 team-match rows identical (passes, completed, shots, xG) | `validate_season.py` |
| Possessions | 71,503 extracted from 71,884 ids; Arsenal 3,555 | possession validation in manifests |
| Data-quality events | 150 backwards timestamps; 3 warnings (one event location outside the 120 x 80 pitch in each of 3 matches); 0 duplicate ids; 0 missing timestamps | manifests |
| Storage | 1.1 GB raw JSON (cache), 193 MB per-match Parquet, 2.5 MB feature table | `du` |

## 4. Actual Arsenal season metrics

Source: `scripts/season_report.py` (per-match `team_match` tables + official scores).

| Metric | Value |
|---|---|
| W / D / L, points | 20 / 11 / 7, 71 (2nd; reconstructed table matches the real standings) |
| Goals for / against / difference | 65 / 36 / +29 |
| Shots / on target | 583 / 207 |
| xG / npxG / xG against | 65.08 / 63.52 / 33.58 (1.71 / 1.67 / 0.88 per match) |
| Passes / completed / completion | 22,709 / 18,758 / 82.6% (completed = no `pass.outcome`) |
| Possession estimates | 57.5% (pass share) · 55.7% (chain time share), not official |
| League ranks (per match, 20 teams) | xG against 1st, pass completion 1st, xG 2nd, points 2nd, goals against 3rd |

Players (minutes from events, stoppage time included; per-90 NaN when minutes are 0 or unknown; 16 of 25
players have ≥ 900 minutes): Giroud 16 goals, 0.55 goals/90, 0.45 xG/90; Sánchez 13 goals, 0.39 xG/90;
Özil 19 assists, 123 key passes, 70.6 passes/90. Full table: `docs/SEASON_ANALYSIS.md` §5.

## 5. Possession extraction results

* Segmentation uses **StatsBomb's possession ids**. Evidence that "the team changed" is not a valid rule:
  ~1 in 3 consecutive possessions belong to the same team, and 17-22% of a chain's events are the opponent's.
* Edge cases found and handled: an administrative possession 1 in every match, exactly 1 id per match spanning
  half-time, 150 backwards timestamps, and **91 shots (15 goals, 9.1 xG) by the team without possession**
  inside the opponent's chain. These are kept and attached as `n_opponent_shots`, so shots and xG reconcile
  exactly in every match.
* Six outcome classes (goal, shot_no_goal [`shot` before v2.5], turnover, out_of_play, end_of_period, other) with a finer `end_reason`,
  all non-goal/shot classes inferred from the next chain and documented as such.
* Arsenal (n = 3,555): 93.6 possessions per match; 45.8% start in the defensive third; 52.2% of those reach
  the attacking third (league 47.9%); median 4 passes and 13.6 s; 14.7% end with a shot (league 12.5%);
  65 goal possessions. Full answers with definition, sample and limitation: `docs/SEASON_ANALYSIS.md` §6.
* Feature table: 71,503 rows, explicit column groups; a "possession length" block of six features correlates
  at |ρ| 0.80-0.97 (Arsenal), which shapes the next experiment.

## 6. Generated visualisations (`data/processed/visualizations/`)

Day 2 (all with title, axis labels, n, StatsBomb attribution and logo):
`possession_start_zones_arsenal.png`, `possession_duration_arsenal.png`, `possession_pass_count_arsenal.png`,
`possession_progression_arsenal.png`, `attacking_sequences_shot_vs_no_shot_arsenal.png`,
`league_percentiles_arsenal_2_27.png`. Each was opened and checked; clipping, label precision and
discrete-axis alignment problems were fixed. Three are committed in `docs/images/`.

## 7. Test results

* **106 passed** locally (63 Day 1 + 43 Day 2); `ruff check .` clean.
* **Fresh clone from GitHub** (new Python 3.11 env from the pinned requirements): Ruff clean, 103 passed +
  2 skipped (real-data integration tests skip without cached data); Arsenal pipeline 38 processed in 38 s,
  second run 38 skipped in < 1 s; 105 passed after the data existed. This run **found a bug**
  (`season_report.py` used a renamed column), fixed in `fba1b5c` with a new test; all 9 scripts were then
  rerun with exit code 0.
* CI (GitHub Actions, Ubuntu + macOS, Python 3.11) runs Ruff and pytest; its result is visible in the
  repository's **Actions** tab (this session cannot read it).

## 8. Known limitations

* One season (2015/16) of curated open data; no Arsenal data after May 2024 in StatsBomb Open Data.
* Event data sees only the ball: width and progression describe the ball path, not team shape.
* Possession percentages and minutes are event-based estimates (minutes include stoppage time).
* Outcome classes other than goal and shot are inferred from the next possession.
* The Mac 3.11 virtual environment is verified for Day 1 only (section 11).

## 9. Unresolved methodological issues

1. **Very fast transitions.** StatsBomb keeps 91 shots inside the opponent's chain. We attach them rather than
   re-segment, so counter-attacks are slightly under-represented as possessions of their own. Whether to add an
   optional "transition segment" (from the recovery to the shot) is open.
2. ~~Own goal by the team in possession~~: resolved in the follow-up (section 11); goals reconcile 1,026 / 1,026.
3. **Single-event sequences** (3,423, 4.8%) and pass-less possessions (2,664) need a scoping decision before clustering.
4. **Forward pass** = any positive x gain; no progressive-pass threshold yet.
5. **Statistical testing.** Section 6 compares medians descriptively; match-level bootstrap intervals are needed
   before any difference is called meaningful.

## 10. Recommended Day 3 research task

**First clustering experiment on build-up and attacking possessions, with validation built in**
(design: `docs/RESEARCH_NOTE_PATTERN_DISCOVERY.md`):

1. Scope possessions (≥ 3 own events), stratify by start third, and reduce the length block to one variable
   plus rate and shape features (no outcome or outcome-adjacent columns).
2. K-Means (k = 2-10) on all 380 matches with a fixed seed, plus Ward clustering as a check; choose k by
   silhouette **and** bootstrap stability (ARI). Add `scikit-learn` only then.
3. Validate meaning: 20 example possessions per cluster drawn on the pitch, first-half vs second-half
   stability, Arsenal's cluster shares vs the league with match-level bootstrap CIs, and only afterwards the
   shot rate and xG per cluster.
4. Pre-registered failure criteria: no stable k (ARI < 0.6), clusters that just bin possession length, or
   clusters an analyst cannot tell apart mean no pattern claim.

## 11. Follow-up after review (2026-12-11)

Five open points were raised after the report. Status, with evidence:

| # | Point | Status |
|---|---|---|
| 1 | Mac (M1) Python 3.11 venv | **Partly verified.** Read-only inspection of `~/footnol` on the Mac: `.venv` built from Homebrew Python **3.11.18**, pinned numpy 2.4.6 / pandas 3.1.2 / matplotlib 3.11.2 / mplsoccer 1.8.1 / pytest 9.2.0, editable `footnol` install; last pytest run collected 62 tests and left no `lastfailed` record (no failures). That checkout is at Day 1 (`d0ffdbe`); pyarrow and ruff are not installed, so **Day 2 is not verified on the Mac**. The session's shell on the device is a Linux VM and cannot run the Mac's Python. |
| 2 | Test count (README 105 vs report 106) | **Resolved.** 105 was the count before the `possession_profile` test; `fed29c3` collects **106**. After this follow-up: **108** (2 new possession tests), all passing; README updated. |
| 3 | Own-goal reconciliation (1,025 / 1,026) | **Resolved.** Match 3754208, 6:57: Liverpool win the ball inside City's free-kick chain, StatsBomb opens no new possession, Mangala's clearance goes in. `Own Goal For` by the team without possession now sets `opponent_goal` (pipeline v2.4, league reprocessed: 380/380, 0 errors). Goals reconcile **1,026 / 1,026**. Test added; it fails on the old code. |
| 4 | 91 shots in the opponent's chain | **Investigated, not re-segmented.** New `opponent_chain_shots` + `scripts/transition_shots.py`. Median 4.0 s from loss to shot, regain at median x 84.7, 15 goals (16.5%). 58 such quick high-regain shots sit inside chains vs 83 recorded as separate possessions (~41% hidden from own-team possession columns). A transition segment (regain -> shot) is justified as a Day 3+ option; details in POSSESSION_METHODOLOGY section 7. |
| 5 | Tactical meaning / team shape | **Open by design (Day 3).** No clustering yet. Event data describes the ball path only; team shape needs tracking data, and the Metrica sample is an unrelated anonymised match that must not be merged with StatsBomb. Any Day 3 cluster must be read as a ball-path pattern. |

### 11.1 Second follow-up (2026-12-11): validation and robustness

| Change | Evidence |
|---|---|
| Goal check is an **equality**, on counts: new `n_goals`, `n_opponent_goals` columns; `validate_possessions` errors when `n_goals + n_opponent_goals` != goal events (it used to flag only "more"). | League reprocessed with pipeline **v2.5**: 380/380, 0 errors, 1,026 = 1,026 in every match. Tests: a lost goal (-1) and a double-counted goal (+1) both fail validation; two goals in one chain count 2. |
| `extract_possessions` and `validate_possessions` refuse events from more than one match or with missing `match_id` (`ValueError`). | Tests with a two-match frame and a missing id. |
| Possession outcome `shot` renamed **`shot_no_goal`**: goal has priority, so the old label read like a shot rate but excluded scoring possessions. | League: 7,956 `shot_no_goal` + 1,010 `goal`; Arsenal possessions with a shot (`has_shot`) remain 14.7%. |
| `transition_shots.py` streams one match at a time and reads only the columns `opponent_chain_shots` needs (`OPPONENT_CHAIN_SHOT_EVENT_COLUMNS`); the function walks only chains that contain such a shot. | Peak memory **2,114 MB -> 219 MB**, run time 37 s -> 6 s; output CSV identical (91 rows). Test: per-match result = whole-frame result = result on the listed columns only. |
| Tests: **115 passed** (7 new); every new test fails on the previous code. Ruff clean; all scripts rerun with exit 0. | |
