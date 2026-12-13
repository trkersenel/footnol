# Day 4 report: open-play pattern discovery with a corrected evaluation protocol

Date: 2026-12-13 · Possession pipeline v2.7 · Split seed 2026 · Frozen configuration SHA-256
`b3a38ed224ce…` · Methodology: [OPEN_PLAY_METHODOLOGY.md](OPEN_PLAY_METHODOLOGY.md).
Every number was produced by `scripts/run_open_play_discovery.py` (outputs in `data/processed/open_play/`).

**Research question.** Do interpretable and reproducible possession patterns remain when restart-driven
possessions are separated from open play?

**Answer.** Only one, and it is not a set of types. Among 21 open-play candidates (3 experiments x k = 2-8)
only four pass the pre-registered stability gates, and the selected one splits open play in two along a
single gradient: **longer, less vertical possessions vs short, vertical ones from deeper**. The split
replicates on 76 untouched test matches (seed ARI ≥ 0.98, bootstrap ≥ 0.93), but the possessions do not
form two groups: projected on the axis between the two centres their distribution has one peak
(bimodality coefficient 0.32 on validation and 0.33 on test, the same as structure-free data). Day 3's
five clusters do not survive the removal of restarts: with the same features, open play is not stable at
k = 3-8. **No open-play tactical pattern is claimed.**

## 1. Audit (before implementation)

* `main` at `73ac0e8`; 151 tests passed, Ruff clean. CI (GitHub Actions, readable via `gh` for the first
  time): latest run green on Ubuntu and macOS; the one red run (`39549fe`) failed because no macOS runner
  was acquired ("job was not acquired… capacity constraints"), not because of the code.
* The six Day 3 metrics in the brief match the stored results exactly (silhouette 0.194, null 0.119, seed
  ARI 0.969, bootstrap 0.960, open-play seed min 0.291, Ward ARI 0.380), and the Day 3 experiment was
  re-run today with identical values (§5).
* **Discrepancy confirmed in the code:** `run_pattern_discovery.py` scanned k on the held-out matches and
  DAY3_REPORT §7 chose k = 5 with held-out Davies-Bouldin and replication; those matches were validation
  data presented as a test set. A correction note now heads DAY3_REPORT.
* No Day 4 code existed. Reused: possession pipeline, `scope_possessions`, `add_style_features`,
  `design_matrix`, `preprocessor`, `internal_indices`, `length_slicing_ari`, `leakage_probe`, the
  interpretation functions and figures of Day 3.

## 2. Dataset and samples

| | Matches | Possessions |
|---|---|---|
| Premier League 2015/16, possession table | 380 | 71,503 |
| open play (analysis group) | 380 | 31,804 (44.5%) |
| restart origin | 380 | 39,427 (55.1%) |
| excluded other (drop balls) | 380 | 272 (0.4%) |
| open play in clustering scope (≥ 3 own events, ≥ 1 pass) | 380 | 28,635 (90.0% of open play) |
| training / validation / test (open play, in scope) | 228 / 76 / 76 | 17,245 / 5,611 / 5,779 |
| Arsenal open play in scope | 38 (23 / 7 / 8) | 1,538 |

## 3. Open-play definition and retention

Origin = restart type of the first own on-ball event from StatsBomb's `pass.type` / `shot.type`
(corner, free kick, throw-in, goal kick, kick-off, penalty); otherwise open play for the patterns
Regular Play / From Counter / From Keeper, drop ball for a Referee Ball-Drop. `play_pattern` is a
second source; its 4 disagreements are flagged. Open play for analysis = open-play origin and no restart
action in the chain. Counts by origin: throw-ins 17,559, free kicks 9,551, goal kicks 6,341, corners
4,108, kick-offs 1,777, penalties 91, drop balls 272, open play 31,804. All 39,427 restart actions are
the first event of their possession, so "contains a restart but starts in open play" is empty in this
data (the rule exists and is tested). Full rules, counts by team and match, and how restart possessions
continue into open play: OPEN_PLAY_METHODOLOGY §1-3. Tests: `tests/test_open_play.py` (17).

## 4. Split, preprocessing, leakage

Match-level 60/20/20 split stratified by date blocks with team balancing (every team 21-24 / 7-9 / 7-9
matches; every split covers every month), seed 2026. Log1p + scaler + model fitted on training matches in
a scikit-learn `Pipeline`; validation for selection only; test opened once after `frozen_model.json`
existed. Outcome columns refused as inputs (unchanged guard). Pre-registration commit `af81984`
(17:08 CET), first select run afterwards. Tests: `tests/test_protocol.py` (12): split determinism and
isolation, team representation, selection data without test matches, train-only preprocessing (K-Means
and GMM), outcome refusal, determinism, selection rule, test lock. Details: OPEN_PLAY_METHODOLOGY §4-5.

## 5. Experiments and hyperparameters

| | Population | Features | Method | k | Purpose |
|---|---|---|---|---|---|
| A | all scoped possessions (restarts included) | A_style (7) | K-Means, `n_init=10` | 5 (and 2-8 on validation) | Day 3 baseline |
| B | open play | A_style (7) | K-Means, `n_init=10` | 2-8 | open play, same inputs |
| C | open play | R_shape (5: no passes, no start x) | K-Means, `n_init=10` | 2-8 | reduced features |
| D | open play | A_style (7) | Gaussian mixture, full covariance, `n_init=2`, `reg_covar=1e-4` | 2-8 | alternative method (elliptical, correlated clusters) |

Seeds: model 2026; stability uses single-start fits with seeds 0-9 and 20 bootstrap resamples of
training matches. Ward and DBSCAN were not repeated (Day 3: Ward needs ~8 GB at this size; DBSCAN found
one dense cloud).

**A, Day 3 reproduced** (Day 3 split and code): silhouette 0.1945, null 0.1193, seed ARI mean 0.9687,
bootstrap ARI mean 0.9596, replication 0.9091 - identical to the Day 3 report.

## 6. Validation results (model selection)

Figure `open_play_model_selection.png`, table `candidates_validation.csv`. Gap = silhouette − null.

| Experiment | k | Silhouette (null) | Gap | Seed ARI min | Bootstrap ARI min | Replication | Smallest cluster | Gates |
|---|---|---|---|---|---|---|---|---|
| **B open-play K-Means** | **2** | **0.170 (0.109)** | **0.061** | **0.974** | **0.941** | **0.945** | **45.8%** | **pass** |
| B | 3 | 0.154 (0.104) | 0.050 | 0.256 | 0.422 | 0.891 | 19.7% | fail |
| B | 4 | 0.170 (0.098) | 0.072 | 0.575 | 0.908 | 0.926 | 9.7% | fail |
| B | 5 | 0.175 (0.107) | 0.068 | 0.287 | 0.721 | 0.800 | 7.0% | fail |
| B | 6-8 | 0.139-0.145 | 0.014-0.032 | 0.325-0.677 | 0.626-0.850 | 0.758-0.884 | 4.1-5.7% | fail |
| C reduced | 2 | 0.181 (0.147) | 0.034 | 0.942 | 0.901 | 0.963 | 44.7% | pass |
| C | 3, 4 | 0.193, 0.182 | 0.044, 0.036 | 0.479, 0.308 | 0.455, 0.833 | 0.954, 0.966 | 11.4%, 7.1% | fail |
| C | 5 | 0.207 (0.163) | 0.044 | 0.941 | 0.862 | 0.907 | 5.5% | pass |
| C | 6 | 0.194 (0.166) | 0.028 | 0.692 | 0.674 | 0.737 | 5.1% | pass |
| C | 7, 8 | 0.160, 0.173 | 0.007, 0.002 | 0.389, 0.455 | 0.360, 0.420 | 0.796, 0.546 | 3.7%, 3.5% | fail |
| D GMM | 2 | 0.157 (0.125) | 0.032 | 1.000 | 0.912 | 0.931 | 40.3% | pass |
| D | 3-8 | 0.027-0.151 | −0.061-0.112 | 0.221-0.566 | 0.318-0.610 | 0.645-0.975 | 3.2-22.5% | fail |
| *A all possessions (Day 3 config)* | *5* | *0.192 (0.120)* | *0.072* | *0.920* | *0.901* | *0.917* | *9.8%* | *(not a candidate)* |

**Selected by the rule: B, K-Means, k = 2** (largest gap among the four passing candidates; C at k = 5 has
the best raw silhouette but a gap of 0.044, i.e. most of its silhouette is reproduced by structure-free
data). The comparator A was declared in the frozen file before the test.

## 7. Final test results (76 untouched matches, evaluated once after freezing)

| | Silhouette (null) | Gap | Seed ARI min / mean | Bootstrap ARI min / mean | Replication | Smallest cluster | Length-bins ARI |
|---|---|---|---|---|---|---|---|
| **Selected: open play, B k = 2** | 0.175 (0.106) | **0.068** | **0.980 / 0.988** | **0.935 / 0.966** | 0.894 | 45.3% | 0.229 |
| Comparator: all possessions, Day 3 config k = 5 | 0.185 (0.120) | 0.065 | 0.921 / 0.962 | 0.890 / 0.937 | 0.944 | 9.8% | 0.215 |

* Validation vs test cluster shares: 54.2/45.8% vs 54.7/45.3% (max difference 0.5 points); profile
  differences at most 0.4 in start x, 0.07 passes, 1.2 points of shot rate.
* A model fitted on validation matches labels the test possessions like the training model (ARI 0.947).
* **Shape of the split:** bimodality coefficient of the projection on the centre-to-centre axis 0.319
  on validation (null 0.329) and 0.332 on test (null 0.340); 0.555 or more would suggest two groups. The
  histogram has a single peak. The k = 2 partition is a reproducible cut through one continuous cloud.
* The Day 3 configuration also replicates on the new test matches, but only with restarts included; its
  stability comes with the restart context (§9).

## 8. Cluster interpretation (validation matches; test in brackets)

| | C1 (larger) | C2 |
|---|---|---|
| share | 54.2% [54.7%] | 45.8% [45.3%] |
| median passes / duration | 6 / 21.6 s [6 / 21.5 s] | 3 / 10.4 s [3 / 10.0 s] |
| players involved (mean) | 5.8 | 3.7 |
| start x (mean) | 44.6 [44.5] | 28.6 [29.0] |
| end x (mean) | 80.9 [80.5] | 79.3 [78.7] |
| forward-pass ratio | 0.57 [0.57] | 0.87 [0.88] |
| tempo (forward yd/s) | 3.2 [3.2] | 6.0 [6.0] |
| mean pass length (yd) | 18.5 [18.6] | 25.9 [25.7] |
| central share / carry share | 0.30 / 0.46 | 0.38 / 0.45 |
| entered final third | 64.7% [63.3%] | 54.4% [52.7%] |
| possession with a shot / goal | 14.2% / 1.2% [13.0% / 1.2%] | 11.0% / 1.7% [10.6% / 1.8%] |
| From Counter / From Keeper | 0.7% / 2.0% | 8.3% / 8.9% |

**Description supported by the profile:** C1 = *longer, less vertical open-play possessions starting
around the halfway line*; C2 = *short, vertical open-play possessions starting deeper*. Both end, on
average, at the edge of the final third (x 79-81). Start locations: C1 spreads over the middle of the
pitch, C2 concentrates in front of the own box (figure `open_play_start_end_locations.png`).
Representative possessions (closest to each centre, `open_play_representative_paths.png`,
`validation_representatives.csv`): C1 - West Bromwich 3754279/40 (interception, 5 passes, 16 s), Tottenham
3754179/94 (7 passes, 40 s), Manchester United 3754162/131 (7 passes, 26 s, shot); C2 - Chelsea 3753995/113
(From Counter, 4 passes, 13 s), Leicester 3754335/182 (ball recovery, 2 passes, 15 s, shot), Stoke
3754274/28 (4 passes, 14 s).

**What drives the split** (validation): inputs' variance explained η² - forward-pass ratio 0.37, tempo
0.29, passes 0.27, start x 0.13, pass length 0.10, central share 0.02, carry share 0.00. Length bins ARI
0.21 (not only length). Association with context (Cramér's V): play pattern 0.25 (counters and keeper
distributions go to C2), start event 0.13, match 0.14, team 0.10, home/away 0.02, game state 0.01.
Both clusters appear in all 76 validation matches (per-match share of C1: 10th-90th percentile 45-62%)
and for all 20 teams (largest team lift 1.15).

**Labels not used and why:** not "counter-attacking" (only 8% of C2 is From Counter; most is Regular
Play), not "direct play" as a team strategy (a possession-level description cannot show intent), not
"positional play", "pressing" or "build-up structure" (event data has no off-ball information).
Alternative reading of C2: possessions forced to be short by pressure or poor control, not chosen; the
data cannot separate the two.

## 9. Fair comparison with Day 3

| | Day 3 config, all possessions (k = 5) | Same features, open play only |
|---|---|---|
| validation: seed ARI min at k = 5 | 0.920 | 0.287 |
| stable k (gates passed, validation) | 2, 3, 5, 6 | 2 only (C reduced: 2, 5, 6; GMM: 2) |
| test: gap / seed min / bootstrap min | 0.065 / 0.921 / 0.890 (k = 5) | 0.068 / 0.980 / 0.935 (k = 2) |

The Day 3 partition is stable because restart situations (goal kicks, corners, throw-ins) form
recognisable regions; without them the same features give a stable two-way split only. The reduced set
(C) passes at k = 5 and 6, but with a small gap over the null (0.044, 0.028) and a 5% smallest cluster;
it was not selected and is not interpreted as a finding.

## 10. Arsenal case study (frozen model, all splits, open play)

Arsenal 1,538 open-play possessions in scope (38 matches). Share in C1 (longer, less vertical):
**58.1% [95% match bootstrap 55.6-60.9] vs 54.6% [53.8-55.3] for the other 19 teams**; C2 41.9% vs 45.4%.
The difference holds within contexts:

| Context | Arsenal C1 | Others C1 | Arsenal possessions |
|---|---|---|---|
| leading | 55.6% | 53.9% | 613 |
| level | 60.7% | 54.5% | 703 |
| trailing | 56.8% | 55.3% | 222 |
| home / away | 58.9% / 57.2% | 55.7% / 53.4% | 847 / 691 |
| vs top-10 / bottom-10 opponents (final table) | 55.9% / 60.1% | 53.0% / 56.1% | 726 / 812 |

Match to match, Arsenal's C1 share ranges 47-70% (10th-90th percentile, median 57%); team medians in
the league range 46.5-63.4%, so Arsenal is above the league median but not the extreme. Team identity
explains little of the cluster assignment (Cramér's V 0.08 over all possessions). Arsenal's open-play
share of possessions is the league's highest (47.5%).

Alternative explanations not excluded: squad quality and opponents' choice to defend deep (longer
possessions are easier against a low block), score state finer than leading/level/trailing, minute,
red cards. A 3.5-point difference along a continuous gradient is not a "tactical identity".

## 11. Limitations

* Event data only: no player positions, no pressing or shape; the gradient is about the ball.
* The single stable open-play partition is a cut through a unimodal distribution (§7).
* Restart possessions were excluded whole; their open-play continuation (e.g. 40% of throw-ins have
  ≥ 5 passes) is not analysed, because StatsBomb records no restart-to-open-play boundary.
* The scope (≥ 3 events, ≥ 1 pass) removes 10% of open play, mostly very short chains; quick transitions
  inside the opponent's chain (Day 2) are not in the possession table.
* Test matches are untouched by Day 4 decisions but were seen in Day 3 exploration.
* One season, one league; within-match correlation is handled by match-level splits/bootstraps, not modelled.
* GMM with full covariance (D) was unstable beyond k = 2; a different covariance structure was not tried
  (to avoid an open-ended search).

## 12. Engineering and verification

* New: `analytics/open_play.py`, `analytics/protocol.py`, `scripts/run_open_play_discovery.py`,
  `tests/test_open_play.py`, `tests/test_protocol.py`; possession pipeline v2.7 (origin columns);
  `cluster_interpretation` (match context, Cramér's V, bimodality); `visualization/clusters.py`
  (selection figure, split labels).
* Tests: 184 passed (151 before Day 4 + 33 new), Ruff clean, Python 3.11.15; no new dependency.
* Runtime / memory: select 257-260 s, test 15 s, peak 1.35 GB (8 GB machine). Only possession tables are
  loaded (~35 MB), plus 6 event files (14 columns) for the representative paths.
* Determinism: two complete select runs gave the same frozen configuration hash.
* Mac (Apple Silicon) not run by me; CI runs the tests on macOS.

## 13. Reproduce

```bash
python scripts/process_season.py --all-teams
python scripts/run_open_play_discovery.py --stage select
python scripts/run_open_play_discovery.py --stage test
```

## 14. Recommended Day 5 direction

Day 4 suggests that, with possession-level aggregates, open play is a continuum with one dominant
direct-elaborate gradient. Rather than more clustering of the same aggregates, Day 5 should **measure that
gradient as a continuous variable and test what explains it**: a directness score fitted on training
matches (e.g. the first principal component of the open-play inputs, or the K-Means axis used here),
then a match-level model of it with team, opponent, game state, minute and home/away, evaluated on the
same frozen split. That answers "do teams differ in open-play style once context is controlled?" with
uncertainty, without manufacturing categories. (Sequence-based representations remain a later stage, as
the Day 4 brief requires.)
