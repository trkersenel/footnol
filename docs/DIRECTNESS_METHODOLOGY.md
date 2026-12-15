# Directness methodology (Day 5)

Code: `footnol.analytics.directness` (measures), `footnol.analytics.context` (context before each
possession), `footnol.analytics.team_effects` (model, bootstrap, effect sizes),
`scripts/run_directness_analysis.py` (develop / test stages). Possession pipeline v2.8. Results:
[DAY5_REPORT.md](DAY5_REPORT.md). Definitions and the analysis plan were committed in `8111a5f`
(2026-12-15 15:49 CET) before any team-level result was computed.

## 1. Data

Open-play possessions as defined on Day 4 (OPEN_PLAY_METHODOLOGY): origin open play and no restart in
the chain, with at least 3 own on-ball events and at least 1 pass attempt. 31,804 open-play possessions
→ 28,635 in scope → **28,631 analysed** (4 possessions whose ball path has zero length are excluded:
their directness is undefined). No location or context value is missing among them.

## 2. The ordered ball path

For each possession: the location of every own on-ball event, followed by its end when the ball got
there (completed-pass end, carry end), in event order. From it (pipeline v2.8):

* `forward_distance` - sum of forward x steps; `backward_distance` - sum of backward x steps;
* `path_net_progression` - x of the last path point minus x of the first
  (= forward_distance - backward_distance, tested);
* `path_length` - sum of Euclidean step lengths (forward, backward and sideways movement).

Forward distance is **not** net progression: a possession that goes 40 yd forward and 30 back has
forward distance 40, net progression 10.

## 3. Candidate components (training matches, 17,242 possessions)

| Component | Definition | Median [1%, 99%] |
|---|---|---|
| path_directness | path net progression / path length | 0.35 [−0.69, 0.97] |
| vertical_speed | path net progression / duration, yd/s (duration ≥ 1 s) | 2.65 [−5.47, 14.53] |
| tempo | forward distance / duration, yd/s | 3.89 [0, 14.85] |
| forward_pass_ratio | forward pass attempts / attempts | 0.67 [0, 1] |
| progression_per_pass | path net progression / pass attempts, yd | 8.9 [−10.9, 74.4] |
| path_net_progression | yd | 42.4 [−27.1, 105.5] |
| forward_distance / backward_distance | yd | 65.5 / 14.9 |
| passes, duration | count, s | 4, 14.5 s (log scale used) |
| mean pass length | yd | 19.8 |
| start_x / end_x | 0 = own goal line | 35.6 / 84.5 |

Spearman correlations (training matches; `components_spearman_train.csv`, figure
`directness_component_correlation.png`):

* **Directness block:** path directness with vertical speed 0.93, progression per pass 0.91, tempo 0.73,
  backward distance −0.74. These measure one thing several ways.
* **Length block:** passes with duration 0.85, forward distance 0.74, backward distance 0.79. Path
  directness relates to length at −0.48 (longer possessions wander more) but is not a length measure.
* **Location:** net progression with start x −0.50 and end x 0.70: how far a possession *can* and *did*
  go depends on where it started and ended. Path directness: start x −0.34, end x 0.25.
* **Pass choice:** forward-pass ratio with path directness 0.56: related but partly separate.

## 4. Outcomes chosen (and why)

* **Primary: `path_directness`** = path net progression / path length, in [−1, 1]. It answers "of all
  the ball movement in this possession, what share went toward goal?". Reasons: it is scale-free (no
  bonus for long or short possessions by construction), it has no learned parameter, it depends least on
  start and end location among the directness candidates, it separates forward from back-and-forth
  movement, and it carries almost no outcome information (Spearman with a shot in the possession 0.02,
  with reaching the final third 0.06, training matches).
* **Secondary 1: `vertical_speed`** - the same progression per second: directness in time. Heavy-tailed
  (sub-second possessions), so winsorised at the 1st and 99th percentile of training possessions
  (−5.47 and 14.53 yd/s; the limits are frozen and reused on test).
* **Secondary 2: `forward_pass_ratio`** - directness of pass choice; partly separate from the path.
* **Not directness: possession length** (`n_passes`), reported as its own dimension.
* **Not inputs:** goals, shots, xG, outcome, end reason, end location, final-third entries
  (`FORBIDDEN_IN_SCORE`; tested).

Known limits of the primary: a 2-pass possession that moves 5 yards straight forward scores close to 1,
like a 60-yard straight attack; it measures shape, not size or speed (the secondaries cover speed and
the length dimension size). Possessions that end with a turnover early can still be "direct".

## 5. Formula index vs data-driven representation (comparison, not the primary)

* **Composite (approach A):** weighted mean of the z-scores (training means/SDs) of path directness,
  vertical speed and forward-pass ratio. Weightings: equal; path-heavy (0.5/0.25/0.25); speed-heavy;
  pass-choice-heavy. Equal-weight composite vs primary: Spearman 0.93 (training). The weights are not
  estimable from the data (there is no external "true directness"), so they are reported as sensitivity.
* **PCA (approach B)** on 9 z-scored training columns: PC1 explains 47.8% and loads on the directness
  block (+0.31 to +0.44) **and** negatively on length (passes −0.29, duration −0.21) and start x (−0.18);
  PC2 (18.8%) is length (duration +0.65, passes +0.51) against start x (−0.41). PC1 correlates 0.93 with
  the primary but −0.63 with pass count: it mixes directness with "short possession", so it is not used as
  the directness score.
* Conclusion: one interpretable primary is defensible because the directness components are nearly
  collinear; length and location are kept out of it and analysed separately.

## 6. Context, before the possession starts (`context.py`)

| Variable | Definition | Check |
|---|---|---|
| `is_home`, `opponent` | match metadata; a team that is neither home nor away raises | 0 failures |
| `game_state`, `score_diff_before` | goals of *earlier* possessions of the match, from the complete possession table (restart possessions included); the current possession excluded | totals equal the official score in all 380 matches (raises otherwise) |
| `match_minute`, `minute_window` | (period − 1) x 45 + repaired period clock / 60; six 15-minute windows (last of each half includes stoppage) | floor(match_minute) equals StatsBomb's `minute` for 99.999% of possession starts |
| `numbers`, `player_balance` | Red Card / Second Yellow (Foul Committed, Bad Behaviour) with event index below the possession's first own event | 59 dismissals in 55 matches; 1,243 analysed possessions with unequal numbers (725 up, 518 down) |
| `period` | 1 or 2 | used in a sensitivity variant |

Game state of analysed possessions: level 49.9%, leading 25.0%, trailing 25.1%. Missing context: 0
(nothing imputed). Not available: opponent's formation, substitutions' quality, weather, fatigue.

## 7. Statistical model (`team_effects.py`)

* **Unit of observation:** one open-play possession. **Unit of independence:** one match.
* **Model (OLS):** `path_directness ~ team + opponent + game_state + minute_window + is_home + numbers`,
  team and opponent with **sum-to-zero coding** (each effect = difference from the average team),
  context with reference levels (level, P1 0-15, away, even).
* **Identifiability:** the season is a double round robin, so team and opponent are not confounded; the
  design is checked for full rank on every data set used (training: 17,242 x 49, full rank, condition
  number 10.2; test alone: full rank; 7 of 1,000 test bootstrap resamples were rank deficient and dropped).
* **Fixed, not random, team effects:** 20 teams with 21-38 matches each give hundreds of possessions per
  team; a mixed model would shrink little and needs a new dependency. Within-match dependence is handled
  by the **match bootstrap**: 1,000 resamples of whole matches (seed 2016), percentile 95% intervals.
* **Assumptions:** additive context effects, the same for all teams; residuals independent *between*
  matches (not within); OLS estimates means, so a few extreme possessions matter (the outcome is bounded
  in [−1, 1], which limits leverage).
* **Effect sizes:** effects in directness units and in possession-level SD units; ICC(1) of team on
  team-match means (share of match-to-match variance between teams), raw and after subtracting the
  fitted context and opponent terms; spread of team effects vs within-team match-to-match SD.
* **Reproducibility of team profiles:** correlation of adjusted team effects between disjoint sets of
  matches (training vs validation, training vs test), with an interval from resampling matches in both
  sets; compared with the split-half reliability within training matches (20 random halves).

## 8. Train / validation / test discipline

* The Day 4 split is reused unchanged (verified identical): 228 / 76 / 76 matches.
* **Training** (17,242 possessions, 23 Arsenal matches): winsorisation limits, composite means/SDs, PCA,
  correlation audit, model fit, intervals, sensitivity variants.
* **Validation** (5,610 possessions): design check only - does the team ordering replicate on other
  matches? No choice was changed by it.
* **Test** (5,779 possessions, 8 Arsenal matches): the confirmatory plan in `team_effects.CONFIRMATORY`
  (train-vs-test replication, Arsenal's adjusted effect on test only), frozen with a hash before it ran.
* **History that must be declared:** the same 76 test matches were evaluated on Day 4 (clustering) and
  entered Day 4's season-wide Arsenal description; Day 4 showed Arsenal more often in the "longer, less
  vertical" half. They had not been used for any directness measure before Day 5's test stage.
* Day 5's test stage ran three times with the same frozen configuration: the first run recorded the
  confirmatory results and was stopped during the (slow) descriptive part; the second used a faster
  bootstrap for the descriptive breakdowns; the third fixed two figure labels. The confirmatory results
  were byte-identical each time.
* **Full-season results (all 380 matches)** are descriptive and labelled as such: they include the test
  matches and come after the confirmatory evaluation.

## 9. Sensitivity (pre-registered, training matches, 200 resamples each)

Secondary outcomes (vertical speed, forward-pass ratio); four composite weightings; start-third
adjustment; excluding short possessions (≥ 3 passes); 30-minute windows; period only; no opponent term.
Missing-location exclusion is not a separate variant: only the 4 zero-length paths lack the outcome and
no analysed possession has a missing location. Match sampling is covered by the bootstrap in every
estimate.

## 10. Reproduce

```bash
python scripts/process_season.py --all-teams                  # pipeline v2.8, ~3 min
python scripts/run_directness_analysis.py --stage develop     # ~3.5 min, peak 0.8 GB, freezes the plan
python scripts/run_directness_analysis.py --stage test        # ~5.5 min, peak 0.9 GB
```
