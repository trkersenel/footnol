# Clustering methodology (Day 3)

Code: `footnol.analytics.clustering`, `footnol.analytics.cluster_interpretation`,
`footnol.visualization.clusters`, `scripts/run_pattern_discovery.py`. Results: `docs/DAY3_REPORT.md`,
interpretation: `docs/CLUSTER_INTERPRETATION.md`. Every number below was produced by
`python scripts/run_pattern_discovery.py` (pipeline v2.6, seed 2016) and is written to
`data/processed/clustering/` (not in Git).

## 1. Data and provenance

* StatsBomb Open Data, Premier League 2015/16 (competition 2, season 27): **380 matches, 71,503
  possessions** from the season pipeline (`data/processed/statsbomb/competition_2_season_27/possessions`).
  Every row keeps `match_id` and StatsBomb's `possession` id; there are 0 duplicate (match, possession) keys.
* Arsenal (38 matches) is the case study; the 380-match league is the comparison and validation population.
* Metrica tracking data is **not used**: it is an anonymised, unrelated match. Nothing here describes
  player positions, team shape, pressing or off-ball movement; event data only sees the ball.

## 2. Hypotheses (before clustering)

Each hypothesis is stated as something *observable* in event data. The table also says what is only a
*derived interpretation* and what would need tracking or video.

| # | Hypothesis | Observable event characteristic | Derived interpretation (allowed with care) | Needs tracking / video |
|---|---|---|---|---|
| H1 | Direct vs patient progression | tempo (forward yd/s), forward-pass ratio, pass count | "direct" / "patient" ball progression | why the team chose it, opponent's block |
| H2 | Central vs wide progression | share of on-ball events in the central channel | "plays through the middle / wide" | positional structure, overloads |
| H3 | Short vs long passing | mean pass length | "short passing" / "long balls" | receiver movement, pass options |
| H4 | Fast attacking sequences | tempo, duration, `From Counter` label | "fast attack" | counter-press, defensive transition shape |
| H5 | Build-up from defensive areas | start x | "build-up from deep" | goalkeeper / centre-back positioning |
| H6 | Many players involved | distinct players (interpretation only) | "collective possession" | off-ball support |
| H7 | Reaching the final third | final-third entry (**outcome, not an input**) | "progression succeeded" | — |
| H8 | Creating shots | shot in possession (**outcome, not an input**) | "dangerous possession" | — |

These are hypotheses, not cluster labels. A cluster gets a description only if its measured profile supports it.

## 3. Scope (documented exclusions)

| Step | Possessions | Reason |
|---|---|---|
| all possessions | 71,503 | season pipeline v2.6 (380/380 matches, goals 1,026 = official 1,026) |
| fewer than 3 own on-ball events | −6,972 | single actions and clearances are not sequences; includes all 160 single-event Referee Ball-Drop chains and all 2,418 zero-second chains (1-2 events each) |
| no pass attempt | −1,332 | pass-based features undefined |
| **in scope** | **63,199 (88.4%)** | Arsenal 3,186 of 3,555 |

## 4. Data audit

* **Missing values:** none in the possession table. Derived ratios are undefined only outside the scope
  (no passes) or where both distances are 0 (`lateral_share`, 11 training rows; feature not selected).
  `design_matrix` raises on any missing or infinite value instead of imputing silently, so no imputer
  is needed; one is deliberately not added (it would hide a scoping error).
* **Outliers (kept, not winsorised):** 1 in-scope start x of 120.9 (StatsBomb coordinate slightly beyond 120);
  369 possessions last under 1 s (duration floored at 1 s for tempo); 72 have tempo > 30 yd/s; 3 with mean pass length 0.
  `log1p` on the skewed variables (pass count, tempo, pass length) limits their leverage.
* **Distributions (training matches, 1% / 50% / 99%):** passes 1 / 4 / 24; tempo 0 / 3.8 / 18.7 yd/s;
  mean pass length 5.4 / 21.2 / 72.5 yd; carry share 0 / 0.43 / 0.67; forward-pass ratio 0 / 0.67 / 1.
* **Correlation:** Spearman matrix of 21 candidates on training matches only
  (`candidate_spearman_train.csv`, figure `clusters_feature_correlation.png`).

## 5. Feature selection

Selected (set **A_style**, primary): one length variable plus rate and shape variables.

| Feature | Definition | Hypothesis | Transform |
|---|---|---|---|
| `start_x` | x of the first own on-ball event | H5 | z-score |
| `n_passes` | own pass attempts | H1 (length) | log1p, z-score |
| `tempo` | forward ball-path distance / duration (duration floored at 1 s) | H1, H4 | log1p, z-score |
| `forward_pass_ratio` | forward pass attempts / attempts | H1 | z-score |
| `mean_pass_length` | mean length of own pass attempts (yd) | H3 | log1p, z-score |
| `central_share` | share of own on-ball events with 26.7 ≤ y ≤ 53.3 | H2 | z-score |
| `carry_share` | carries / (carries + pass attempts) | style | z-score |

Excluded candidates and reasons (also in `clustering.EXCLUDED_FEATURES`):

| Feature | Reason |
|---|---|
| n_completed_passes, n_events, n_carries, n_players, duration_s, lateral_distance, width_y | the "length block": Spearman 0.70-0.95 with n_passes; one length variable kept (set C re-adds duration and players as a test) |
| forward_distance | length block (0.69-0.81) **and** with start_x it encodes how far the possession got |
| net_progression_x | start_x + net_progression_x = end_x: encodes where the possession ended (H7 outcome) |
| pass_completion_ratio | leaks the outcome: an incomplete pass is usually the turnover that ends the chain |
| lateral_share | −0.82 with tempo |
| long_pass_share | 0.79 with mean_pass_length |
| passes_per_10s | dominated by the duration denominator; tempo is the speed variable |
| start_y | left vs right is not a style; touchline throw-ins would drive it; central_share kept |
| n_dribbles | median 0, unstable after scaling |
| end_x, end_y, end_zone, max_x, furthest_third, n_final_third_entries, reached_attacking_third | outcome-adjacent (H7) |
| has_shot, n_shots, xg, n_goals, has_goal, outcome, end_reason | labels (H8), interpretation only |
| play_pattern, start_event_type, from_restart, is_counter | categorical context, used to describe clusters |

Sensitivity sets: **B_no_progression** (A without tempo and forward-pass ratio) and **C_plus_length**
(A plus log duration and log players).

## 6. Leakage prevention

1. **Outcome inputs are refused in code.** `check_feature_inputs` rejects every label and
   outcome-adjacent column (list `FORBIDDEN_INPUTS`); tests try to pass `has_shot`, `xg`, `end_x`,
   `net_progression_x` and expect an error.
2. **Split by match before any fitting.** `match_split` shuffles the 380 match ids with
   `numpy.random.default_rng(2016)` and holds out 30%: **266 training matches (44,402 possessions),
   114 held-out matches (18,797)**. Arsenal: 23 training, 15 held-out matches. No match is in both sets
   (`split_by_match` raises otherwise; tested). The held-out ids are saved in `test_matches.csv`.
3. **Fit on training matches only.** A scikit-learn `Pipeline`: per-column `log1p` (ColumnTransformer that
   keeps the input order) → `StandardScaler` → `KMeans`. `fit` sees only training matches; held-out
   matches are only `transform`ed / `predict`ed (tested: scaler means equal the training means).
   Feature selection used training-match correlations only.
4. **Residual outcome information is measured, not hidden.** Even outcome-free inputs carry information
   about the outcome (a possession starting near goal is more likely to end in a shot). A logistic
   regression fitted on training matches, scored on held-out matches (ROC AUC):

| Inputs | Shot in possession | Reached final third | Goal |
|---|---|---|---|
| start_x only | 0.645 | 0.720 | 0.627 |
| A_style | 0.738 | 0.861 | 0.725 |
| B_no_progression | 0.738 | 0.834 | 0.720 |
| C_plus_length | 0.763 | 0.899 | 0.728 |

   So cluster shot rates partly follow from where possessions start and how long they are. They are
   reported as descriptions, never as evidence that a style "causes" shots.

## 7. Algorithms and parameters

* **K-Means** (`sklearn.cluster.KMeans`, `n_init=10`, `random_state=2016`) for k = 2…10 (the Day 2 note
  pre-registered 2…10; the brief asked for at least 2…8).
* **Ward** (`AgglomerativeClustering(linkage="ward")`) on a random sample of **8,000** training possessions,
  transformed with the scaler fitted on all training matches, compared with K-Means labels on the same rows.
  Ward needs the full pairwise structure: n(n−1)/2 distances for 44,402 possessions is ~7.9 GB in float64,
  more than an 8 GB MacBook can hold, so the full-data comparison is not feasible; 8,000 needs ~256 MB.
* **DBSCAN** (optional): on a 10,000 sample, `min_samples = 2 x 7 = 14`, eps at the 50th / 75th / 90th
  percentile of the 14-nearest-neighbour distance.

## 8. Evaluation

For every k: silhouette (10,000-possession sample, seeded), Davies-Bouldin, Calinski-Harabasz (all on
training and on held-out matches), inertia, cluster sizes, and:

* **Seed stability:** K-Means with `n_init=1` and seeds 0-9 on the same preprocessing; pairwise ARI of the
  held-out labels (mean and minimum). `n_init=1` deliberately exposes local optima.
* **Replication:** an independent model fitted on the held-out matches vs the training model's
  predictions on them (ARI).
* **Null silhouette:** each preprocessed column permuted independently (marginals kept, joint structure
  destroyed), K-Means refitted, silhouette compared with the real one (5 permutations).
* **Length check:** ARI between the clusters and k quantile bins of pass count (near 1 = clusters only
  slice possession length).
* For the candidate k (3 and 5): **match bootstrap** (20 resamples of training matches with replacement),
  **season halves** (models fitted on the first 190 and last 190 matches by date, ARI on all possessions),
  **feature-set sensitivity** (A vs B vs C), **open play only** (Regular Play, From Counter, From Keeper:
  28,639 possessions).

**Pre-registered failure criteria** (Day 2 research note): no stable k (ARI < 0.6 across resamples),
clusters that only slice the length axis, or clusters an analyst cannot tell apart on the pitch mean no
pattern claim. **k is not chosen from one metric.**

## 9. Memory and runtime

Whole experiment: **124-138 s, peak 1.35 GB** (2-core Linux, 8 GB RAM; the largest single step is the
silhouette on 10,000 possessions). Only the possession tables (~35 MB) are loaded; event files are read
for the 15 representative possessions only. Python 3.11; scikit-learn 1.9.1 is the last release that
supports 3.11 and has macOS arm64 wheels (resolved with `uv pip compile --python-platform aarch64-apple-darwin`).

## 10. Reproduce

```bash
python scripts/process_season.py --all-teams     # pipeline v2.6, ~3 min
python scripts/run_pattern_discovery.py --k 5 --alt-k 3
```
