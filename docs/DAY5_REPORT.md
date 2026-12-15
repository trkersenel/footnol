# Day 5 report: open-play directness and team differences after match context

Date: 2026-12-15 · Possession pipeline v2.8 · Day 4 split (seed 2026) unchanged · Bootstrap seed 2016 ·
Pre-registration commit `8111a5f` · Methodology: [DIRECTNESS_METHODOLOGY.md](DIRECTNESS_METHODOLOGY.md).
Numbers come from `scripts/run_directness_analysis.py` (outputs in `data/processed/directness/`).

**Research question.** Do teams show distinct and reproducible open-play directness profiles after
controlling for opponent, game state, match minute and home/away?

**Answer.** Partly. Team differences in path directness exist, survive context adjustment almost
unchanged and replicate on held-out matches (train vs test r = 0.57, close to what the noise allows),
but they are **small**: the typical team effect is 0.08 possession-level SDs, the most extreme teams
differ from the average by about 0.16 SD, and a team's own match-to-match spread is twice the spread
between teams (ICC 0.15). **Arsenal's open-play directness is not distinguishable from the average team**
(adjusted −0.016, 95% interval −0.031 to +0.001; 14th of 20), raw or adjusted, in development, on the
test matches and over the season. A continuous measure is a better description than Day 3/4's clusters,
but "directness profile" here means a modest average tendency, not a tactical identity.

## 1. Audit summary

* **Starting point, before any Day 5 change:** `main` at `f26f79d` (end of Day 4) with 184 tests passing
  locally, Ruff clean, and its CI run green on Ubuntu and macOS. Day 5 adds 23 tests: **207 at the end of
  Day 5** (§13). The CI status of the Day 5 commits is in §13.
* **Open-play definition** (open_play.py): origin = restart type of the first own on-ball event from
  StatsBomb pass/shot types; analysis group "open play" = open-play origin and no restart in the chain.
  Re-run today: **31,804 open-play possessions** - no discrepancy. Clustering scope (≥ 3 own events,
  ≥ 1 pass): 28,635.
* **Split:** Day 4's match-level split regenerated from code is identical to the saved one
  (228 / 76 / 76 matches). Authorised use: training for fitting, validation for design checks, test for
  final evaluation only.
* **Has the test set been evaluated?** Yes. Day 4 evaluated its frozen clustering model on the 76 test
  matches (the test stage ran four times with an unchanged configuration hash; the bimodality check
  and figure-label fixes were added after the first run), and Day 4's season-wide Arsenal description
  included the test matches. That history is kept; the test set is *not* called untouched. It had never
  been used for a directness measure, so it can still serve as held-out confirmation for this new
  question, with that caveat. DAY4_REPORT was not edited.
* **Feature limits found:** the possession table had forward and lateral distance but no backward
  distance, total path length or path-based net progression (needed to distinguish forward distance from
  net progression), and no start event index (needed to time red cards). Added in pipeline v2.8, tested.
  `net_progression_x` (end minus start location) agrees with the new path-based value within 1 yd for
  every analysed possession.
* Reused: possession pipeline, open-play classification, Day 4 split and freeze/lock, scope rules,
  figure helpers. Day 4's score-state helper (`cluster_interpretation.add_match_context`) was left as it
  was (Day 4 results depend on it); `context.py` orders by event index and checks official scores.

## 2. Dataset and samples

| | Matches | Possessions | Arsenal matches / possessions |
|---|---|---|---|
| all possessions | 380 | 71,503 | 38 / 3,555 |
| open play | 380 | 31,804 | 38 / 1,690 |
| in scope | 380 | 28,635 | 38 / 1,538 |
| analysed (path length > 0) | 380 | **28,631** | 38 / 1,538 |
| training | 228 | 17,242 | 23 / 935 |
| validation | 76 | 5,610 | 7 / 289 |
| test | 76 | 5,779 | 8 / 314 |

Context missing: 0. Dismissals: 59 in 55 matches; 1,243 analysed possessions with unequal numbers.

## 3. Directness definitions

* **Primary:** path directness = path net progression / path length (share of all ball movement that went
  toward goal), in [−1, 1]. Training median 0.35, SD 0.32.
* **Secondary:** vertical speed (net progression per second, winsorised at −5.47 / 14.53 yd/s from
  training) and forward-pass ratio.
* **Kept separate:** possession length (passes). Not inputs: goals, shots, xG, outcome, end location.

## 4. Feature correlation analysis (training)

Directness block: path directness with vertical speed 0.93, progression per pass 0.91, tempo 0.73,
backward distance −0.74. Length block: passes with duration 0.85. Path directness vs passes −0.48, vs
start x −0.34, vs end x 0.25; net progression vs start x −0.50 and end x 0.70 (location-driven, not chosen).
Forward-pass ratio vs path directness 0.56 (partly separate). Path directness vs a shot in the
possession 0.02, vs reaching the final third 0.06 (no outcome leakage in practice).

## 5. Score construction

A single interpretable primary was chosen over a composite or PCA because the directness components are
nearly collinear (composite vs primary 0.93) while PCA's first component (47.8% of variance) mixes
directness with short possessions (−0.63 with pass count) and start location. Details and the composite
weightings: DIRECTNESS_METHODOLOGY §4-5.

## 6. Context variables

Game state from earlier possessions only (official scores reproduced in all 380 matches), minute from the
repaired period clock (99.999% agreement with StatsBomb's minute), home/away and opponent from metadata,
dismissals strictly before the possession's first own event. Analysed possessions: level 49.9%, leading
25.0%, trailing 25.1%; numbers even 27,388, up 725, down 518.

## 7. Statistical model

OLS, possession level: path directness ~ team + opponent (sum-to-zero) + game state + 15-minute window +
home + numbers. Match = unit of independence; 1,000-resample match bootstrap for every interval. Full rank
on training (17,242 x 49, condition number 10.2) and on test alone. Fixed rather than random team effects
(20 teams, hundreds of possessions each; no new dependency). Assumptions and limits:
DIRECTNESS_METHODOLOGY §7.

Context effects (full season, descriptive; difference in path directness):

| Term | Estimate [95%] |
|---|---|
| trailing vs level | −0.022 [−0.032, −0.013] |
| leading vs level | +0.006 [−0.005, +0.018] |
| minute 15-30 / 30-45+ vs 0-15 | +0.025 [0.012, 0.040] / +0.036 [0.022, 0.050] |
| minute 45-60 / 60-75 / 75-90+ vs 0-15 | +0.051 [0.037, 0.067] / +0.046 [0.032, 0.062] / +0.063 [0.049, 0.077] |
| home vs away | +0.003 [−0.005, +0.011] |
| one player more vs even | −0.069 [−0.105, −0.036] |
| one player fewer vs even | +0.031 [−0.007, +0.069] |

Possessions get more direct as matches go on and are less direct when trailing or a man up. These are
associations: a plausible reading (opponents defending deeper leave less room to go straight) cannot be
tested with event data.

## 8. Training / validation / test discipline

Fitting on training only (winsorisation, composites, PCA, model); validation used for one design check
(replication) and changed nothing; the confirmatory plan (`team_effects.CONFIRMATORY`) was frozen with a
hash before the test stage. The test stage ran three times with the same frozen configuration (first run
stopped during the slow descriptive part, then a faster bootstrap, then two figure-label fixes); the
recorded confirmatory results were identical each time. Full-season results are descriptive and include
the test matches.

## 9. Team-level results

**Development (training, 228 matches):** adjusted team effects SD 0.028 (0.09 possession SD), range
−0.058 to +0.045. ICC of team-match means: 0.14 raw, 0.18 after context adjustment. Split-half
reliability of the team ordering: r = 0.68 between random halves of 114 matches (minimum of 20 splits
0.52; Spearman-Brown for 228 matches 0.81).

**Reproducibility:**

| | Pearson r [95%] | Spearman |
|---|---|---|
| training vs validation (design check) | 0.62 [0.20, 0.70] | 0.54 |
| **training vs test (confirmatory)** | **0.57 [0.06, 0.66]** | 0.57 |

With the training reliability (0.81) and the reliability expected for 76 test matches (≈ 0.59 by
Spearman-Brown from the 114-match halves), the largest correlation measurement noise allows is
≈ √(0.81 x 0.59) ≈ 0.69; the observed 0.57 is about 80% of that ceiling. The intervals are wide
because only 20 teams are correlated.

**Full season (380 matches, descriptive):** figure `directness_team_effects.png`.

| Most direct (adjusted [95%]) | | Least direct | |
|---|---|---|---|
| Leicester City | +0.049 [0.035, 0.065] | Manchester United | −0.054 [−0.069, −0.039] |
| Sunderland | +0.033 [0.014, 0.051] | Stoke City | −0.030 [−0.046, −0.015] |
| Crystal Palace | +0.028 [0.007, 0.045] | AFC Bournemouth | −0.022 [−0.036, −0.009] |
| Newcastle United | +0.026 [0.007, 0.044] | Swansea City | −0.022 [−0.043, −0.001] |

* Team effect SD 0.026 = **0.08 possession SD**; extremes ±0.15-0.17 SD. Within a team, team-match means
  vary with SD 0.057 - over twice the between-team SD. ICC 0.13 raw, **0.15 adjusted**.
* 11 of 20 adjusted intervals exclude zero (no multiplicity correction; with 20 intervals about one would
  exclude zero by chance).
* **Raw vs adjusted are almost the same** for every team (largest change West Ham +0.018 → +0.025):
  opponent, game state, minute, home and numbers do not explain the team differences. Team-level
  context differences are small relative to the effects.
* Secondary outcomes agree: team effects of vertical speed r = 0.93 with the primary, forward-pass ratio
  r = 0.77.

## 10. Arsenal case study

| Analysis | Raw [95%] | Adjusted [95%] | In SD units (adjusted) | Rank of 20 |
|---|---|---|---|---|
| development (23 training matches, 935 possessions) | −0.012 [−0.033, 0.009] | −0.013 [−0.035, 0.008] | −0.04 | 13 |
| **confirmatory (8 test matches, 314 possessions)** | −0.002 [−0.034, 0.039] | **−0.017 [−0.059, 0.031]** | −0.05 | - |
| full season (38 matches, 1,538 possessions, descriptive) | −0.013 [−0.028, 0.003] | −0.016 [−0.031, 0.001] | −0.05 | 14 |

* **No distinct directness profile.** Every estimate is small, negative and compatible with zero; the
  adjustment changes nothing material (the "raw difference vs adjusted difference" question has the
  answer: both are near zero).
* **Match to match** (figure `directness_match_distribution.png`): Arsenal's match means range 0.29 to
  0.41 (10th-90th percentile, median 0.36), inside the league's spread.
* **By context** (raw means, all matches; figure `directness_arsenal_by_context.png`): leading 0.380 vs
  others 0.372; level 0.331 vs 0.358; trailing 0.315 vs 0.357 (222 Arsenal possessions); home 0.340 vs
  0.364; away 0.357 vs 0.358; minute windows all slightly below the others with overlapping intervals.
  Arsenal were less direct than others when level or behind, not when ahead - a descriptive pattern
  from 703 and 222 possessions, not tested.
* **Secondary:** vertical speed −0.100 yd/s [−0.240, 0.027] (15th); forward-pass ratio +0.012
  [0.001, 0.025] (4th): Arsenal chose forward passes slightly more often than average, while the ball's
  path was not more direct.
* **Relation to Day 4:** Day 4 put more Arsenal possessions in the "longer, less vertical" half. That
  split was driven by pass count and forward-pass ratio together; on a length-free directness measure
  Arsenal is average. The label depends on the measure.
* Not controlled: opponent's defensive block, squad quality, injuries, finer score states.

## 11. Sensitivity (training matches, pre-registered; figure `directness_sensitivity.png`)

| Variant | Arsenal effect, SD units [95%] | Team effects r with primary | Arsenal rank |
|---|---|---|---|
| primary | −0.040 [−0.105, 0.030] | 1.00 | 13 |
| vertical speed | −0.036 [−0.098, 0.033] | 0.92 | 13 |
| forward-pass ratio | +0.026 [−0.027, 0.085] | 0.86 | 5 |
| composite equal / path / speed / pass-choice heavy | −0.019 / −0.025 / −0.024 / −0.007 | 0.97 / 0.99 / 0.96 / 0.96 | 12-13 |
| start-third adjusted | −0.038 [−0.110, 0.040] | 0.98 | 13 |
| ≥ 3 passes only (12,383 possessions) | −0.010 [−0.099, 0.083] | 0.96 | 12 |
| 30-minute windows / period only | −0.041 / −0.041 | 1.00 / 1.00 | 13 |
| no opponent term | −0.043 [−0.104, 0.032] | 1.00 | 13 |

No variant changes the conclusion: team orderings agree (r ≥ 0.86), and Arsenal stays compatible with
the average team in all of them. Excluding missing-location possessions is not a separate variant (only 4
zero-length paths; no analysed possession lacks a location).

## 12. Limitations

* Event data sees the ball, not the shape, pressing or opponent's block that may cause directness.
* Path directness measures shape, not size or speed; a short straight possession scores like a long one.
* One season; 20 teams make team-level correlations imprecise; test-set intervals are wide (8 Arsenal matches).
* The test matches were used on Day 4 (declared, §1).
* OLS means; additive, team-independent context effects; within-match dependence handled by bootstrap,
  not modelled.
* Context limited to score, minute, home, numbers, opponent; game state is coarse (no margin size, no
  match importance).
* 11 of 20 intervals excluding zero is not a multiplicity-corrected result.

## 13. Engineering

* New: `analytics/directness.py`, `analytics/context.py`, `analytics/team_effects.py`,
  `visualization/directness.py`, `scripts/run_directness_analysis.py`, `tests/test_directness.py`,
  `tests/test_context.py`, `docs/DIRECTNESS_METHODOLOGY.md`, this report. Pipeline v2.8 (4 new
  possession columns). No new dependency (NumPy, pandas, scikit-learn PCA, SciPy already present).
* Tests: 207 passed locally (184 before Day 5 + 23 new), Ruff clean, Python 3.11.15; a fresh clone with
  no data: 205 passed, 2 skipped (the two real-match integration tests need cached data).
* **CI (GitHub Actions), status on 2026-12-15:** the workflow result is **failure** for all three Day 5
  runs (`8111a5f`, `388f342`, `6bdb421`). In each, the Ubuntu job passed and the macOS (Apple Silicon)
  job was **cancelled** with "The job was not acquired by Runner of type hosted even after multiple
  attempts" (GitHub capacity for macOS arm64 runners), so no test ran on macOS. The cancelled macOS job of
  `6bdb421` was re-run once and was cancelled again for the same reason; the run for the documentation
  fix `bc33dd5` had Ubuntu passing and macOS queued when this was written. **Day 5 is therefore verified on
  Linux only**; macOS / Apple Silicon is not verified for Day 5 (by CI or on the MacBook).
* Memory: develop 0.8 GB, test 0.9 GB peak; events read with 6 columns only (dismissals, minute check).

## 14. Reproduce

```bash
python scripts/process_season.py --all-teams
python scripts/run_directness_analysis.py --stage develop
python scripts/run_directness_analysis.py --stage test
```

## 15. Recommended Day 6 objective

The team differences that exist are small and mostly match-to-match. Day 6 should ask **what explains
directness within matches**, still without tracking data: model path directness at possession level with
the *start situation* of each possession (how the ball was won: interception, recovery, keeper; where;
after how long the opponent had it) as fixed covariates, evaluated on the same frozen split. This tests
whether "direct" possessions are mostly a property of how and where possessions begin (transition
context) rather than of teams, which the Day 4 finding that quick transitions are partly hidden in
opponents' possession chains makes a necessary step before any team-level claim.
