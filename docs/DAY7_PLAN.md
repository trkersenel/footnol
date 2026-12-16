# Day 7 plan: separating pitch geometry from tactical behaviour

Written before the analysis (2026-12-16), after the audit below. It fixes the geometry representation,
the models, the outcomes, the matched-location design, the team analysis and the sensitivity checks.
DAY7_REPORT.md will state every deviation.

**Question.** Does regain location carry information about possession directness beyond the geometric
constraint of where the possession starts? Subquestions: (1) how much of Day 6's regain-location
association disappears with exact start coordinates; (2) does regain type add anything after start
location; (3) do teams differ at similar start locations; (4) is there directional behaviour beyond
the amount of pitch available; (5) which conclusions survive other outcome definitions. No tactical
effect is assumed.

## 1. Audit (main at `1f047f9`)

* 236 tests pass locally, Ruff clean. CI: Ubuntu passes; the macOS job was cancelled by GitHub on the
  last three Day 6 runs (CI policy question still open with the user; not changed).
* **Definitions checked against the code** (`analytics/possessions.py`, `analytics/directness.py`), not
  the reports:
  * Ordered ball path = for each own on-ball event in index order, its location, then its end if the
    ball got there (completed-pass end, carry end). Incomplete-pass ends are not path points.
  * `path_length` = sum of Euclidean step lengths; `forward_distance` / `backward_distance` = sums of
    positive / negative x-steps; `path_net_progression` = x of the last path point − x of the first.
  * Verified on the data: `forward_distance − backward_distance = path_net_progression` (max error
    1e-13) and `path_net_progression = end_x − start_x` for all 28,631 analysed possessions. Hence
    **path directness = (end_x − start_x) / path_length**, and it is bounded above by
    (120 − start_x) / path_length: the geometric constraint is exact, not approximate.
  * Consequence for the alternative outcomes: forward share − backward share = path directness
    identically, and forward share + backward share = 1 − (share of purely lateral movement). The two
    shares are not independent outcomes; they decompose the primary.
* **Coordinates:** StatsBomb records each event in the acting team's frame (attacking left → right,
  x ∈ [0, 120], y ∈ [0, 80]); the possession's own events are therefore all in the possession team's
  frame (orientation checked on Day 1; here goalkeeper possessions start at x ≈ 5, as expected).
  `start_x/y` = first own on-ball event (= Day 6 `first_event_x/y`); `end_x/y` = end of the last own
  action (completed-pass or carry end, else its location). In the analysed sample no start, end or regain
  coordinate is missing or outside the pitch; 13 possessions have a path shorter than 1 yd (ratios with
  tiny denominators; kept, flagged), none has length 0 (excluded by Day 5's scope).
* **Day 5 / Day 6 artifacts** (`data/processed/directness/`, `data/processed/regains/`) are read, never
  written. The Day 7 script hashes every file in both folders before and after the run and fails if any
  changed. Day 7 writes only to `data/processed/geometry/`. The Day 6 possession table is used as input
  only if its regain cache key matches the current `regains.py` and pipeline 2.9.
* Expected reproduction: 28,631 possessions, 380 matches, 20 teams; split 17,242 / 5,610 / 5,779
  possessions (228 / 76 / 76 matches); Day 5 baseline R² train 0.015, validation 0.004; Day 6
  extended (type + third) validation R² 0.092; Day 5 season-level adjusted team effects
  (`season_team_effects_adjusted.csv`) reproduced to numerical precision.

## 2. Protocol

* Training matches: all fitting (spline knots, bin edges from fixed pitch numbers, coefficients).
* Validation matches: model and representation choice (pre-specified rule below) - nothing else.
* Historical test matches (used on Days 4, 5, 6): **scored once** with the chosen specification at the
  end, labelled "re-used, fourth use". No decision depends on them.
* Season-level descriptions (team ranking, Arsenal, matched-location comparisons, figures) use all 380
  matches, are labelled as including the re-used test matches, and drive no choice.
* Match bootstrap, 1,000 resamples (2,000 for simultaneous team intervals), seed 2016.

## 3. Geometry representation (fixed now)

* **Primary G:** restricted (natural) cubic spline of `start_x` with 5 knots at the training 5 / 27.5 /
  50 / 72.5 / 95th percentiles (Harrell's default) + restricted cubic spline of `start_y` with 4 knots
  at 5 / 35 / 65 / 95. Additive. Knots learned on training possessions only. No polynomials.
* **Interaction candidate G×:** G + the tensor product of 3-knot splines of x and y (4 columns). Adopted
  only if it lowers validation MSE **and** the 95% interval of its validation R² gain over G excludes 0.
* **Sensitivity representations:** x only; 3, 4 and 7 knots; 5-yd and 10-yd x bins × 3 channels;
  regain x/y in place of start x/y; distance and angle to goal.

## 4. Models (OLS, fitted on training, scored on validation)

| Model | Terms |
|---|---|
| A | Day 5 baseline: team + opponent (sum-to-zero) + game state + minute window + home + numbers |
| A + T3 | Day 6 extended: A + regain type + regain third (reproduction) |
| B | G |
| C | G + game state + minute window + home + numbers |
| D | G + regain type |
| A + G | A + G |
| E | G + team + opponent + regain type + context (= A + G + type) |
| E + third | E + regain third (does the third add anything beyond coordinates?) |

Comparisons, each with the validation R² gain and a 95% interval from resampling validation matches
(models fixed): B vs intercept; C vs B; D vs B; A + G vs A; E vs A + G (type after geometry, team and
context); E + third vs E; A + T3 vs A. Reported: train and validation R², validation MSE, columns,
rank, condition number. Coefficients of the chosen E (training, 1,000 resamples). No interaction of type
with location (sparse; Day 6 §2).

**Q1 measure:** Day 6's third coefficients (attacking, middle vs defensive) in A + T3 versus the same
coefficients in E + third; the share of the third's validation gain that remains once G is in the model.

## 5. Outcomes (none combined into a composite)

| Outcome | Definition | Zero denominator |
|---|---|---|
| path directness (primary) | (end_x − start_x) / path_length | excluded upstream (length > 0) |
| straightness | hypot(end_x − start_x, end_y − start_y) / path_length, in [0, 1] | as above |
| forward share | forward_distance / path_length | as above |
| backward share | backward_distance / path_length | as above |
| net progression | end_x − start_x (yd); bounded by −start_x and 120 − start_x | - |
| vertical speed | net progression / max(duration, 1 s), Day 5 frozen winsor limits (−5.47, 14.53) | duration floor |
| available-space use | (end_x − start_x) / (120 − start_x), start_x capped at 115 (denominator ≥ 5 yd) | cap |

Distributions are inspected and reported; none is claimed to be geometry-free (straightness and the
shares still depend on where the ball can go).

## 6. Matched-location analysis (descriptive, season)

Cells = 5-yd start-x bins × 3 channels (y at 26.67 / 53.33). For each regain type vs ball recovery: in
every cell with ≥ 20 possessions of both, the difference in mean path directness; averaged with the
type's cell counts as weights (average over the type's own start locations). Reported: cells used,
possessions retained and excluded, raw difference, matched difference, 95% match-bootstrap interval and
a Bonferroni interval for the 5 comparisons. Goalkeeper possessions are compared only in cells where
ball recoveries also occur at that threshold; no extrapolation outside shared cells. Sensitivity: 10-yd
cells, x-only 2.5-yd and 5-yd bins, thresholds 10 and 50.

## 7. Team analysis

Team effects (sum-to-zero) under: raw (team only), A (Day 5), A + G, E. Season level with 95% and
Bonferroni (20 teams) bootstrap intervals, rank and 95% rank interval from the bootstrap, Spearman
correlation of rankings, SD of effects, possessions and matches per team. Replication: A + G effects on
training vs validation matches. Arsenal reported in every variant; no identity claim from small or
overlapping differences.

## 8. Sensitivity (validation unless stated)

Geometry representations (§3); x-only vs x/y; all in-scope possessions including restarts (origin as a
category) vs open play only; without goalkeeper possessions; without same-team continuations; outfield
regains only (both removed); every alternative outcome (§5); matched thresholds (§6);
leave-one-team-out of the type coefficients after geometry. Failed or inconclusive variants are reported.

## 9. Deliverables

`analytics/geometry.py` (spline basis, outcomes, bins, frozen-artifact guard),
`analytics/geometry_analysis.py` (nested models, gains, matched comparison, team ranking),
`visualization/geometry.py`, `scripts/run_geometry_analysis.py`, `tests/test_geometry.py`,
`tests/test_geometry_analysis.py`, `docs/GEOMETRY_METHODOLOGY.md`, `docs/DAY7_REPORT.md`, 8 figures.
