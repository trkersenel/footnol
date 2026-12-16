# Day 7 report: separating pitch geometry from tactical behaviour

Date: 2026-12-16 · Pipeline v2.9 · Day 4 split (seed 2026) unchanged · Bootstrap seed 2016 · Plan written
before the analysis: [DAY7_PLAN.md](DAY7_PLAN.md) (commit `a367b97`) · Methodology:
[GEOMETRY_METHODOLOGY.md](GEOMETRY_METHODOLOGY.md). Numbers come from `scripts/run_geometry_analysis.py`
(outputs in `data/processed/geometry/`, git-ignored).

**Question.** Does regain location carry information about possession directness beyond the geometric
constraint of where the possession starts?

**Answer: mostly geometry.** Path directness is exactly (end_x − start_x) / path length, so the space
ahead of the start bounds it. A 7-column spline of the start coordinates alone predicts validation-match
directness better (R² 0.107) than Day 6's full model with team, context, regain type and regain third
(0.092). Once start coordinates are in the model, Day 6's regain-third terms shrink by 83% and add
nothing out of sample (+0.0002, 95% interval −0.0009 to +0.0012). Regain type adds a small, real
amount (+0.004) that comes **entirely from goalkeeper possessions**; among outfield regains
(interception, tackle, opponent error, ball recovery) the type adds nothing on any of the seven outcomes.
Match context adds nothing beyond geometry out of sample. What survives geometry is a **team-level**
signal: team differences in directness keep their size (SD of team effects 0.024 → 0.023) and order
(Spearman 0.96), and replicate from training to validation matches (r 0.62 → 0.67). They are small
(0.07 possession-level SDs), and which teams look "direct" depends on the outcome definition. **Arsenal**
is below average in path directness after adjustment (−0.019, 95% −0.033 to −0.002, rank 15 of 20),
but not after correcting for 20 teams (−0.042 to +0.006). This is not a tactical identity.

## 1. Audit summary

* Start at `1f047f9`: 236 tests passing, Ruff clean. The previous reports' definitions were checked
  against the code, not taken from the reports: path, end point, net progression and the shares are as
  described in [GEOMETRY_METHODOLOGY.md](GEOMETRY_METHODOLOGY.md) §1. Nothing in Day 5 or Day 6 needed
  correcting. One consequence the earlier reports did not state: forward share − backward share = path
  directness exactly.
* Reproduction (validation matches unless stated):
  * Analysis sample 28,631 possessions, 380 matches, 20 teams; split 17,242 / 5,610 / 5,779.
  * Day 5 baseline A: train R² 0.0152, validation 0.0038. Day 6 A + type + third: validation 0.0919. All
    as reported.
  * Day 5 season team effects and their bootstrap intervals: reproduced exactly (maximum absolute
    difference 0).
* Coordinates:
  * No missing or out-of-pitch start, end or regain coordinate.
  * No zero-length path; 13 paths shorter than 1 yd.
  * No possession exceeds the geometric bound.
  * Start location equals Day 6's first-event location; regain x and start x correlate 0.992 (same third
    in 99.2% of possessions).
* Frozen artifacts: all 50 files in `data/processed/directness/` and `data/processed/regains/` are
  hashed before and after every run; unchanged.

## 2. Deviations from the plan and additions

* Additions, none of which changed a decision:
  * Condition numbers with standardized columns.
  * Outfield-only versions of the alternative-outcome comparisons.
  * Team effects for every alternative outcome.
  * Defensive-third-only and middle-third-only subsets.
* "Open-play-only analysis": the primary sample is already open play. The contrast is therefore open play
  plus restart possessions, with the restart origin as an extra start type.
* The analysis script ran twice with the same specification (the second run added output files). The
  re-used test numbers are deterministic and identical in both runs. Figure-only reruns read saved
  outputs.

## 3. Geometry

The relationship is close to linear. On training matches, model B (start_y = 40) predicts path
directness of:

| start x (yd) | 5 | 20 | 40 | 60 | 80 | 100 |
|---|---|---|---|---|---|---|
| model B | 0.53 | 0.45 | 0.36 | 0.28 | 0.19 | 0.09 |

That is about −0.0045 per yard. Season 5-yd bin means agree up to x = 95; the few possessions starting
beyond x = 100 (121) are less direct than the linear extrapolation (figure
`geometry_start_vs_directness.png`, map `geometry_directness_map.png`). Start y adds little: the x-only
spline loses 0.0006 of validation R². The x × y interaction was not adopted under the pre-specified rule
(gain +0.0005, −0.0029 to +0.0042).

## 4. Nested models (training → validation; figure `geometry_model_comparison.png`)

| Model | Columns | Train R² | Validation R² | Validation MSE |
|---|---:|---:|---:|---:|
| A: Day 5 context | 49 | 0.015 | 0.004 | 0.0995 |
| A + type + third (Day 6) | 56 | 0.105 | 0.092 | 0.0907 |
| B: geometry | 8 | 0.106 | 0.107 | 0.0892 |
| C: geometry + context | 18 | 0.110 | 0.109 | 0.0890 |
| D: geometry + type | 13 | 0.112 | 0.112 | 0.0887 |
| A + G | 56 | 0.118 | 0.110 | 0.0889 |
| E: A + G + type | 61 | 0.123 | 0.114 | 0.0885 |
| E + third | 63 | 0.124 | 0.114 | 0.0885 |

| Comparison | Validation R² gain (95% interval) | Re-used test matches |
|---|---|---|
| B vs intercept (geometry) | +0.108 (0.092 to 0.125) | - |
| A + G vs A (geometry over Day 5) | +0.106 (0.090 to 0.123) | +0.092 (0.074 to 0.110) |
| A + type + third vs A (Day 6) | +0.088 (0.073 to 0.104) | +0.075 (0.059 to 0.090) |
| C vs B (context after geometry) | +0.002 (−0.002 to 0.005) | - |
| D vs B (type after geometry) | +0.0045 (0.0012 to 0.0081) | - |
| E vs A + G (type after geometry, team, context) | +0.0039 (0.0008 to 0.0072) | +0.0037 (0.0003 to 0.0073) |
| E + third vs E (third after geometry) | +0.0002 (−0.0009 to 0.0012) | −0.000002 (−0.0009 to 0.0010) |

Standardized condition numbers: 8 (A), 181-316 (spline models; the spline columns are correlated by
construction and are not interpreted one by one). All designs are full rank; no bootstrap resample was
rank deficient. The re-used test matches (fourth use) agree with validation; they decided nothing.

## 5. Q1 - How much of Day 6's regain-location association do start coordinates explain?

Nearly all of it.

| Training coefficient (vs defensive third) | Day 6 model (A + type + third) | With geometry (E + third) | Share left |
|---|---|---|---|
| attacking third | −0.305 (−0.335 to −0.278) | −0.053 (−0.097 to −0.012) | 18% |
| middle third | −0.133 (−0.142 to −0.124) | −0.022 (−0.045 to −0.001) | 17% |

The small residual in training does not predict held-out matches: the third adds +0.0002 on validation
and nothing on the re-used test matches. Replacing start coordinates with regain coordinates (`G_regain_xy`)
gives the same gains (geometry over A +0.105). The location signal of Day 6 is the start location, and its
association with directness is the geometric bound.

## 6. Q2 - Does regain type add predictive value after geometry?

A little, and only through goalkeeper possessions (figures `geometry_type_raw_vs_adjusted.png`,
`geometry_matched_types.png`).

| vs ball recovery | Raw (season) | Day 6 model (train) | Geometry + type, D (train) | Full E (train) | Matched cells (season) |
|---|---|---|---|---|---|
| goalkeeper | +0.245 | +0.180 (0.158 to 0.199) | +0.118 (0.094 to 0.140) | +0.115 (0.091 to 0.137) | +0.130 (0.110 to 0.149) |
| interception | −0.004 | +0.002 (−0.012 to 0.016) | +0.013 (−0.000 to 0.027) | +0.014 (0.001 to 0.029) | +0.009 (−0.002 to 0.019) |
| tackle / duel | −0.020 | −0.023 (−0.036 to −0.010) | −0.008 (−0.021 to 0.004) | −0.010 (−0.024 to 0.002) | −0.005 (−0.015 to 0.005) |
| opponent error | −0.025 | −0.013 (−0.028 to 0.002) | −0.002 (−0.017 to 0.013) | −0.004 (−0.018 to 0.012) | −0.010 (−0.022 to 0.001) |
| same team | −0.074 | −0.024 (−0.051 to 0.006) | −0.016 (−0.045 to 0.012) | −0.014 (−0.040 to 0.016) | −0.014 (−0.037 to 0.013) |

* **Without goalkeeper possessions**, type adds −0.0002 (−0.0014 to +0.0010) after geometry. For
  **outfield regains only** (goalkeeper and same-team removed) it adds −0.0005 (−0.0016 to +0.0006), and
  it adds nothing on any of the seven outcomes (§8).
* **Goalkeeper:** possessions that start with the keeper holding the ball are more direct than ball
  recoveries starting in the same cells. Match: 5 cells, 1,151 of 1,265 keeper possessions; +0.130,
  Bonferroni interval 0.106 to 0.154. A plausible reading is the keeper's long distribution, but this is
  an association, and the comparison group (loose balls collected in the own box) differs in other ways.
* **Interception's** small positive term (+0.014) is the only outfield coefficient whose 95% interval
  excludes zero, and only just. Matched it is +0.009 (−0.002 to +0.019; Bonferroni −0.004 to +0.024),
  leave-one-team-out +0.009 to +0.018. With five comparisons this is not a finding.
* Day 6's "tackles are slightly less direct" (−0.023) shrinks to −0.008 to −0.010 with intervals
  including zero. It was mostly location.

## 7. Q3 / Q4 - Teams after geometry, and directional behaviour beyond the space ahead

Season, 380 matches (includes the re-used test matches), 2,000 match resamples; figure
`geometry_team_effects.png`.

| | Raw | A (Day 5) | A + G | E |
|---|---:|---:|---:|---:|
| SD of team effects | 0.024 | 0.025 | 0.023 | 0.023 |
| 95% intervals excluding 0 (of 20) | 9 | 10 | 12 | 11 |
| Bonferroni intervals excluding 0 | 5 | 5 | 5 | 6 |
| Spearman with A + G ranking | 0.96 | 0.96 | 1 | 0.99 |

* Geometry adjustment leaves team differences in place. It mainly moves teams whose possessions start
  higher or lower than average:
  * Manchester United: −0.054 → −0.039.
  * Manchester City: rank 15 → 12.
  * Tottenham: rank 12 → 10.
  * Liverpool: rank 13 → 11.
  * Everton: rank 16 → 18.
  * Newcastle: rank 4 → 6.
* Rank intervals are wide; only Leicester (rank 1-2) and Manchester United (17-20) are pinned down.
* Replication: team effects fitted on training and on validation matches separately correlate 0.62
  (Day 5 model A) and 0.67 (A + G).
* **Q4:** beyond the space ahead, the evidence for directional behaviour is:
  * **Teams: yes, small.** Effects of about 0.07 possession-level SDs persist and replicate.
  * **Goalkeeper possessions: yes.**
  * **How outfield regains happen: no.**
  * **Match context: no out of sample.** The minute-window and home terms keep training coefficients of
    +0.03 to +0.05 and +0.013 with intervals excluding zero, but context adds +0.002 (−0.002 to +0.005)
    validation R² after geometry. Numbers up (−0.024, −0.053 to +0.009) and trailing (−0.011, −0.022 to
    +0.001) are smaller than in Day 5 and their intervals include zero.

**Arsenal** (figure `geometry_arsenal_vs_league.png`; 1,538 possessions, 38 matches):

| Model | Effect | 95% interval | Bonferroni interval | Rank (95% rank interval) |
|---|---:|---|---|---|
| raw | −0.013 | −0.028 to +0.003 | −0.037 to +0.012 | 14 (9-18) |
| A (Day 5) | −0.016 | −0.032 to +0.001 | −0.042 to +0.009 | 14 (10-19) |
| A + G | −0.019 | −0.033 to −0.002 | −0.042 to +0.006 | 15 (11-19) |
| E | −0.018 | −0.033 to −0.002 | −0.040 to +0.006 | 15 (11-19) |

* Geometry makes Arsenal slightly *less* direct than Day 5's estimate: Arsenal start their possessions a
  little deeper than average, where directness is higher.
* The 95% interval now excludes zero, but the 20-team Bonferroni interval does not.
* Bin by bin, Arsenal's directness follows the league curve within its intervals.
* On other outcomes the picture changes. Same model (A + G), 95% intervals, uncorrected:
  * Net progression: Arsenal are 3rd (+1.9 yd, 0.7 to 3.2).
  * Available-space use: 3rd (+0.029, 0.012 to 0.048).
  * Straightness: 19th (−0.030).
  * Forward share: 19th (−0.023).
* Read together, Arsenal's possessions gained more ground than average from where they started, along
  longer, less straight routes. That is a descriptive profile that depends on the outcome chosen, not a
  distinct tactical identity.

## 8. Q5 - Alternative outcomes (validation gains; training type coefficients)

| Outcome | Geometry alone (B vs intercept) | Day 6 type + third over A | Geometry over A | Type after geometry (E vs A + G) | Outfield only: type after geometry | Team-effect SD (outcome SDs) | Team ranking vs primary (Spearman) |
|---|---|---|---|---|---|---|---|
| path directness | +0.108 | +0.088 | +0.106 | +0.004 | −0.001 | 0.073 | 1 |
| straightness | +0.034 | +0.124 | +0.032 | +0.101 | −0.001 | 0.078 | 0.82 |
| forward share | +0.108 | +0.092 | +0.106 | +0.007 | −0.000 | 0.092 | 0.94 |
| backward share | +0.068 | +0.050 | +0.068 | +0.001 | −0.001 | 0.053 | −0.64 |
| net progression | +0.291 | +0.243 | +0.297 | +0.020 | −0.001 | 0.057 | 0.17 |
| vertical speed | +0.072 | +0.082 | +0.071 | +0.027 | −0.002 | 0.068 | 0.91 |
| available-space use | +0.091 | +0.097 | +0.097 | +0.032 | −0.001 | 0.059 | 0.21 |

Intervals are in `alt_outcomes_gains_validation.csv`. Every outfield-only type gain has an interval
that includes zero or lies just below it.

**Consistent across outcomes:**
* Geometry is the largest single source of explained variance for every outcome except straightness.
* Outfield regain type adds nothing anywhere.
* Team effects of 0.05-0.09 outcome SDs exist for every outcome (7-13 of 20 95% intervals exclude
  zero).

**Not consistent:**
* Where type gains are larger (straightness, vertical speed, available-space use, net progression), they
  come from the same-team category (one-pass possessions after a keeper's split possession: straightness
  +1.04 SD) and the goalkeeper category, not from how outfield players won the ball.
* Team rankings agree for the "shape" outcomes (directness, forward share, vertical speed, straightness:
  0.82-0.94) but hardly at all with the "distance gained" outcomes (net progression 0.17, available-space
  use 0.21). "Direct team" is not one thing.
* Straightness is the least geometry-bound outcome (geometry R² 0.03) and also the noisiest: 1-pass
  possessions pile up at 1.0.

## 9. Sensitivity (validation; `sensitivity_validation.csv`)

| Variant | Geometry over A | Type after geometry (E vs A + G) | Third after geometry |
|---|---|---|---|
| primary G (x 5 knots, y 4 knots) | +0.106 | +0.0039 (0.0007 to 0.0070) | +0.0002 |
| x only | +0.106 | +0.0041 | +0.0002 |
| 3 / 4 / 7 knots | +0.105 / +0.106 / +0.107 | +0.0045 / +0.0037 / +0.0038 | ≤ 0.0002 |
| x × y interaction | +0.106 | +0.0032 | +0.0002 |
| 5-yd / 10-yd bins | +0.105 / +0.106 | +0.0029 (−0.0000 to 0.0057) / +0.0031 | ≤ 0 |
| regain x/y instead of start | +0.105 | +0.0028 | +0.0004 |
| distance and angle to goal | +0.107 | +0.0035 | −0.0003 |
| without goalkeeper possessions | +0.090 | −0.0006 (−0.0017 to 0.0007) | +0.0002 |
| without same-team continuations | +0.098 | +0.0051 (0.0010 to 0.0094) | −0.0005 |
| outfield regains only | +0.078 | −0.0009 (−0.0022 to 0.0006) | −0.0005 |
| defensive-third starts only | +0.049 | +0.0130 (0.0060 to 0.0206) | −0.0003 |
| middle-third starts only (2,204 validation possessions) | +0.008 (−0.002 to 0.018) | +0.0037 (−0.0013 to 0.0097) | −0.0009 |
| open play + restarts, restart origin as start type | +0.304 | +0.0116 (0.0086 to 0.0150) | - |

**Robust to every representation:**
* The geometry gain (0.105-0.107).
* Type after geometry: +0.003 to +0.005, carried by goalkeeper possessions. It vanishes whenever they
  are removed and is largest in the defensive third, where they occur.

**Matched comparison:**
* Results hold with 10-yd cells, with x-only 5-yd and 2.5-yd bins, and with thresholds of 10 and 50 per
  cell. In the x-only bins (which ignore the channel), opponent errors come out at −0.012, with a 95%
  interval just excluding zero (−0.023 to −0.001); the Bonferroni interval includes zero.
* One exception: at threshold 50 the same-team comparison keeps only 804 of 2,118 possessions and turns
  positive (+0.032, −0.001 to +0.068). It is unstable and not interpreted.
* Leave-one-team-out (type coefficients in E): goalkeeper +0.106 to +0.123, interception +0.009 to
  +0.018, tackle −0.014 to −0.008, opponent error −0.007 to −0.001.

**Inconclusive:**
* Within the middle third, location adds nothing measurable (+0.008, interval includes zero).
* Within the middle third, the Day 5 model A has validation R² 0.002.

## 10. Q6 - What remains uncertain

* Whether the team differences that survive geometry are behaviour (choices, tempo) or unmeasured
  geometry. Event data have no positions of the opposing players: a deep defensive block reduces the space
  ahead in a way start coordinates cannot see.
* Why goalkeeper possessions are more direct at equal start locations (distribution choice, the restart
  rhythm of a keeper's hold, or the opponent's retreat).
* Every team-level and Arsenal-specific statement: 20 comparisons, small effects, wide rank intervals,
  outcome-dependent rankings.
* Possessions starting beyond x = 100 (121 in the season): too few to model, below the linear
  extrapolation.
* Nothing in Day 7 is confirmed on data no decision has touched.

## 11. Q7 - Tactical or geometric?

**Mostly geometric.**
* Geometry explains:
  * The Day 6 regain-location association.
  * Most of the regain-type differences.
  * Everything that context added out of sample.
* Two signals remain beyond the start location:
  * Goalkeeper possessions are more direct than loose-ball recoveries at the same spot.
  * Teams differ slightly and reproducibly.
* Neither is large: team effects are 0.07 possession-level SDs, and the best model explains 11% of
  held-out variance. Neither is shown to be tactical: both could still reflect where opponents stand,
  which event data do not record.
* This answers the Day 6 question honestly. "How the ball was won" is, for outfield regains, not
  informative about directness once you know where it was won.

## 12. Limitations

* Event data only; no opponent or teammate positions, so "geometry" means the start coordinates, not the
  space actually available.
* OLS on a bounded outcome; additive terms; match dependence handled by bootstrap only.
* One season, one league; the historical test matches have now been used four times.
* Rankings of teams depend on the outcome definition; no outcome is free of geometry.
* Multiple comparisons: Bonferroni intervals are reported for teams (20) and matched types (5). The
  model-comparison gains are not corrected; they are few and pre-specified.

## 13. Engineering

* **New files:**
  * `analytics/geometry.py`
  * `analytics/geometry_analysis.py`
  * `visualization/geometry.py`
  * `scripts/run_geometry_analysis.py`
  * `tests/test_geometry.py` (9 tests)
  * `tests/test_geometry_analysis.py` (9 tests)
  * `docs/DAY7_PLAN.md`
  * `docs/GEOMETRY_METHODOLOGY.md`
  * this report
  * 8 figures in `docs/images/geometry_*.png`
* **Changed:** `scripts/export_docs_images.py`, README, ARCHITECTURE, DATA_DICTIONARY.
* No new dependency. Day 5 / Day 6 code and outputs are unchanged.
* **Local tests:**
  * 254 passed (236 before Day 7 + 18 new), Ruff clean, Python 3.11.
  * A fresh clone with no data: 252 passed, 2 skipped (the two real-match integration tests need cached
    data).
* Run: about 45 s and 1.3 GB peak memory (bootstraps use per-match cross-products).
* **CI (GitHub Actions), status on 2026-12-16**, reported separately from the local run:

  | Commit | Content | Ubuntu | macOS |
  |---|---|---|---|
  | `a367b97` | plan | passed | passed |
  | `888bfa1` | modules and tests | passed | cancelled by GitHub ("job was not acquired") |
  | `03806e0` | script and figures | passed | passed |
  | `faed437` | reports and docs | passed | cancelled by GitHub |

  The two cancelled macOS jobs make those workflow runs show *failure*. The Day 7 code
  (`03806e0`; `faed437` changed only documentation, images and the image-export list) passed on both
  platforms.
* The CI policy question (macOS per push vs manual or scheduled) is still open and unchanged.

## 14. Reproduce

```bash
python scripts/process_season.py --all-teams         # pipeline 2.9
python scripts/run_directness_analysis.py --stage develop
python scripts/run_regain_analysis.py                # Day 6 table, input to Day 7
python scripts/run_geometry_analysis.py              # analysis + figures (--figures-only to redraw)
python scripts/export_docs_images.py
```

## 15. Recommended Day 8 direction

Two steps follow, in order of value.

1. **A clean confirmation.** Run the frozen Day 5-7 specifications (model A + G, the matched comparison,
   the team table) unchanged on a whole-league season never analysed, if StatsBomb Open Data provides one.
   This is the first test whose data no decision has touched. Pre-register it with hashes as on Day 5.
2. **Make "space" measurable.** Within event data, add the opponent's preceding possession (how high it
   ended, how long it lasted) as a proxy for how settled the defence was. Test whether team effects in
   directness shrink further. If they do, the remaining "team style" is also geometry. If they do not,
   it is a candidate for behaviour.

Freeze-frame data (StatsBomb 360) would answer this directly, but it is not in this season's open data.
