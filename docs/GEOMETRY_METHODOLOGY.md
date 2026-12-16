# Geometry methodology (Day 7)

How FOOTNOL separates the geometric constraint of a possession's start location from other information
about its directness. Code: `analytics/geometry.py` (coordinates, outcomes, spline and bin features,
frozen-artifact guard), `analytics/geometry_analysis.py` (designs, nested models, matched comparison,
team tables), `visualization/geometry.py`, `scripts/run_geometry_analysis.py`. Plan written before the
analysis: [DAY7_PLAN.md](DAY7_PLAN.md). Results: [DAY7_REPORT.md](DAY7_REPORT.md).

## 1. Coordinates and the path (verified against the code and the data)

* StatsBomb records each event in the acting team's frame: x ∈ [0, 120] from the own goal line toward
  the opponent's, y ∈ [0, 80]. A possession's own events are therefore all in the possession team's
  attacking frame. Events of the other team (Day 6 regain evidence) are rotated 180° with
  `normalize_xy` (x → 120 − x, y → 80 − y). Orientation was checked on Day 1; here goalkeeper possessions
  start at a median x of 6.2 and shot-containing possessions end at a median x of 103.9, as expected.
* `start_x/y` = location of the first own on-ball event (identical to Day 6 `first_event_x/y` for all
  28,631 analysed possessions). `end_x/y` = end of the last own action: completed-pass end, carry end,
  otherwise its location.
* Ordered ball path = each own on-ball event's location, then its end if the ball got there
  (completed pass, carry). Incomplete-pass ends are not path points. `path_length` = sum of Euclidean
  step lengths; `forward_distance` / `backward_distance` = sums of positive / negative x-steps.
* Identities verified on all analysed possessions (max absolute error 0): `path_net_progression =
  end_x − start_x = forward_distance − backward_distance`. Hence
  **path directness = (end_x − start_x) / path_length ≤ (120 − start_x) / path_length**: the bound is
  exact; no possession exceeds it.
* Missing / invalid data in the analysed sample: no missing or out-of-pitch start, end or regain
  coordinate; no zero-length path (Day 5's scope requires length > 0); 13 paths shorter than 1 yd
  (flag `short_path`, kept). `pitch_check` counts and never fills or clips.

## 2. Outcomes

| Outcome | Definition | Range | What it measures | What it does not |
|---|---|---|---|---|
| path directness (primary) | (end_x − start_x) / path_length | [−1, 1] | share of ball travel that ended as net forward progress | threat; it is bounded by the space ahead |
| straightness | hypot(end_x − start_x, end_y − start_y) / path_length | [0, 1] | how straight the route is in any direction | direction toward goal |
| forward share | forward_distance / path_length | [0, 1] | share of travel spent moving forward | net progress |
| backward share | backward_distance / path_length | [0, 1] | share of travel spent moving backward | - |
| net progression | end_x − start_x (yd) | [−start_x, 120 − start_x] | distance gained toward goal | anything independent of start |
| vertical speed | net progression / max(duration, 1 s), clipped at Day 5's frozen training limits (−5.47, 14.53) | - | net progress per second | - |
| available-space use | (end_x − start_x) / (120 − min(start_x, 115)) | ≤ 1 | share of the space ahead that was used | path shape |

Ratios are NaN when the path length is 0 (none in the sample). **forward share − backward share = path
directness** identically, and their sum is the longitudinal share of travel, so the two shares decompose
the primary rather than measure something independent of it. No outcome is geometry-free: training
Spearman correlations with start x range from −0.50 (net progression) to +0.24 (backward share);
available-space use (−0.17) and straightness (−0.21) are the least location-dependent. No composite
score was built.

## 3. Geometry features (fitted on training matches only)

* **Restricted cubic spline** (`rcs`, Harrell's parameterisation): x plus k − 2 non-linear terms that
  are linear beyond the outer knots; non-linear terms divided by (t_k − t_1)² for conditioning. Knots at
  Harrell's default training percentiles (3 knots 10/50/90; 4: 5/35/65/95; 5: 5/27.5/50/72.5/95; 7:
  2.5/18.3/34.2/50/65.8/81.7/97.5). `Spline.fit` reads only the training rows; `transform` never refits.
* **Primary G:** spline of start x (5 knots) + spline of start y (4 knots), 7 columns.
* **Interaction candidate:** G + products of 3-knot splines of x and y (4 columns). Pre-specified rule
  (`adopt_interaction`): adopted only if validation MSE is lower *and* the 95% interval of its validation
  R² gain over G excludes 0. Result: gain +0.0005 (−0.0029 to +0.0042), **not adopted**.
* **Bins** (sensitivity): one-hot 5-yd or 10-yd x × 3 channel cells with fixed edges; cells with fewer
  than 30 training possessions, and cells never seen in training, pooled into one `sparse` level; the
  most frequent training cell is the reference.
* Other sensitivity representations: x only, 3 / 4 / 7 knots, regain x/y instead of start x/y, distance
  and angle to goal centre (120, 40).

## 4. Models and comparison

OLS on possessions; match = unit of independence. Team and opponent are sum-to-zero coded, the Day 5
context terms (game state, 15-minute window, home, numbers) and the regain categories treatment-coded
with Day 5 / Day 6 references (level, P1 0-15, away, even; ball recovery; defensive third).

| Model | Terms | Columns |
|---|---|---:|
| A | team + opponent + context (Day 5) | 49 |
| A + T3 | A + regain type + regain third (Day 6) | 56 |
| B | G | 8 |
| C | G + context | 18 |
| D | G + regain type | 13 |
| A + G | A + G | 56 |
| E | A + G + regain type | 61 |
| E + third | E + regain third | 63 |

`Design.fit` learns category levels, knots and bins from the training rows; a level absent from training,
or a level in held data never seen in training, raises. `evaluate` fits on training matches, scores on
held matches (raises if a match is in both), and reports training / held R², held MSE, columns, rank,
condition number (raw and with standardized columns). Gains: held R² of the new model minus the
reference's, with a 95% interval from 1,000 resamples of held matches using the same resamples for every
pair and the fitted models held fixed (computed from per-match sums, so a resample is a weighted sum).

Coefficient intervals (`fit_bootstrap`): 1,000 match resamples drawn exactly as Day 5's
`team_effects.bootstrap_fit` (`rng.choice` over sorted match ids, seed 2016), solved from per-match
cross-products; rank-deficient resamples are dropped and counted (0 in every Day 7 fit). Equality with
Day 5's bootstrap is a test, and the Day 5 season team effects and their intervals are reproduced
exactly (maximum absolute difference 0).

Standardized condition numbers are 8 for model A and 181-316 for models with splines: the spline columns
are correlated with each other by construction (x and its non-linear terms). Spline coefficients are not
interpreted one by one; only predictions, curves and the other terms are.

## 5. Matched-location comparison

`matched_difference`: cells = 5-yd start-x bins × 3 channels (sensitivity: 10-yd × channels, 5-yd and
2.5-yd x only). A cell is eligible when both the regain type and ball recoveries have at least 20
possessions there (sensitivity 10 and 50), fixed on the full sample. The matched difference is the
average within-cell difference, weighted by the type's possessions per cell (an average over the type's
own start locations). Possessions outside eligible cells are excluded and counted; nothing is
extrapolated. Goalkeeper possessions are compared only in the few cells where ball recoveries also start
(5 cells at the primary threshold, 1,151 of 1,265 goalkeeper possessions). Intervals: 1,000 match
resamples with the eligible cells fixed (a cell losing either group in a resample drops out of that
resample), 95% and Bonferroni (5 comparisons, 99%) quantiles. Observational: other differences between
the groups (who plays, the phase of play) are not removed.

## 6. Team analysis

Season-level (380 matches, includes the re-used test matches), descriptive. Team effects under raw (team
only), A, A + G and E; 2,000 match resamples; 95% and Bonferroni (20 teams) intervals; rank (1 = most
direct) and 95% rank interval from the same resamples; Spearman correlations between rankings; SD of
effects; possessions and matches per team. Replication: A and A + G fitted separately on training and
validation matches, correlation of the team effects. Per outcome: A + G team effects with 500 resamples.

## 7. Protocol and split history

| Matches | Used for |
|---|---|
| 228 training | every fit: knots, levels, coefficients, team effects for replication |
| 76 validation | interaction decision, model comparison, sensitivity; nothing fitted on them |
| 76 historical test (Days 4, 5, 6) | scored with the chosen specification after the choices, labelled *re-used, fourth use*; no decision depends on them |
| all 380 | descriptive: team ranking, Arsenal, matched cells, figures |

The analysis script was run twice with the same specification (the second run added output files) and
deterministic seeds, so the re-used test numbers are identical in both runs; figure-only runs read saved
outputs.

**Frozen artifacts.** Before and after each run the script hashes all 50 files in
`data/processed/directness/` and `data/processed/regains/` and stops if any changed; Day 7 writes only to
`data/processed/geometry/` and refuses an output folder inside a protected one (tests in
`tests/test_geometry.py`). Day 6's possession table is used only if its regain cache key matches the
current `regains.py` and pipeline 2.9.

## 8. Limitations of the method

* Geometry = start coordinates only. Where the opponent's players were (block height, pressure) is not
  in event data and is part of what "geometry" cannot capture; residual differences may reflect it.
* Splines are linear beyond the outer knots: start-x knots fell at 4.8, 21.5, 35.6, 50.1 and 76.6 yd
  (training), so the fitted curve is a straight line beyond 76.6 yd; only 121 possessions in the season
  start beyond x = 100, and the 5-yd bin means there are below the line (figure
  `geometry_start_vs_directness.png`).
* OLS with additive terms; heteroscedasticity and the bounded outcome are handled only through the
  match bootstrap.
* Matching on cells removes location differences within the cell width (5 yd, one third of the width),
  not finer ones.
