# Research note: from possessions to tactical patterns (next experiment)

**Status:** design written before Day 3. The experiment has now been run: see `DAY3_REPORT.md`
(stability passed for the primary set, failed for open play; analyst review pending; **no tactical pattern claimed**).
Deviation from this design: `pass_completion_ratio` was dropped (it leaks turnovers), and `net_progression_x` too (it encodes end x).
Being able to cluster numbers does not mean the clusters are tactics; that has to be shown.

## 1. Question

Do Arsenal's 2015/16 possessions fall into a small number of *recurring* build-up and attacking
types that (a) are stable across matches, (b) differ from the league's, and (c) a football analyst
would recognise when shown examples on the pitch?

## 2. Data available now (actual)

* `data/processed/features/possession_features_2_27.parquet` (`scripts/build_features.py`):
  **71,503 possessions** from all **380** Premier League 2015/16 matches, **3,555** of them Arsenal's.
* Column groups (`footnol.analytics.features`):

| Group | Columns | Use in clustering |
|---|---|---|
| ids | match_id, possession, team, period, start_clock_s | never |
| numerical | start_x, start_y, n_passes, n_completed_passes, pass_completion_ratio, forward_pass_ratio, duration_s, net_progression_x, width_y, n_players, n_carries, n_dribbles | yes (after reduction, see §3) |
| categorical | start_zone, start_third, play_pattern, start_event_type, from_restart, is_counter | to *stratify* or describe, not as distances |
| outcome-adjacent | end_x, end_y, end_zone, max_x, furthest_third | **excluded by default**: shots end near goal, so these encode the outcome |
| labels | outcome, end_reason, has_shot, has_goal, n_shots, xg, reached_attacking_third | **never** clustered; used only to interpret clusters afterwards |

`clustering_matrix()` raises an error if a label or outcome-adjacent column is requested.

## 3. What the data already says about the features

* **Redundancy (Arsenal, Spearman):** n_passes ~ n_completed_passes 0.97, n_passes ~ n_players 0.94,
  n_completed_passes ~ n_carries 0.93, n_passes ~ duration_s 0.92, duration_s ~ n_players 0.91,
  n_players ~ width_y 0.81, duration_s ~ width_y 0.80 (full list: `redundant_pairs_arsenal.csv`).
  These six variables are one **"possession length"** axis. Used together they would weight length
  about six times in Euclidean distance. Plan: keep **one** length variable (log duration or log
  passes) and express the rest as **rates or shapes** (passes per 10 s, completion ratio,
  forward-pass ratio, width relative to length).
* **Missing values:** ratios are undefined for possessions without passes (148 Arsenal, 2,664 league).
  `clustering_matrix` fills them with the mean (0 after scaling) **and** adds a `no_passes` flag.
  Alternative: cluster pass-less possessions (typically one carry or a single action) separately.
* **Skew:** passes and durations are strongly right-skewed (Arsenal median 4 passes / 13.6 s, mean
  6.1 / 20.2 s), so `log1p` comes before z-scoring. Without it, the few 30-pass spells dominate.
* **Scale:** after the transform every column has mean 0 and sd 1, so metres, seconds and counts
  contribute comparably. Pitch coordinates stay on StatsBomb's 120 x 80 grid before scaling.

## 4. Proposed experiment (Day 3)

1. **Scope.** Start with possessions that *reach* a minimum length (e.g. ≥ 3 own events). Very short
   chains (single clearances, 3,423 single-event sequences in the league) are noise for "patterns".
   Run per **start third** (build-up from the defensive third vs. middle-third attacks), because the
   start location is partly dictated by restarts.
2. **Feature set A (shape, no outcome):** start_x, start_y, log duration, passes per 10 s,
   pass_completion_ratio, forward_pass_ratio, net_progression_x, width_y / (1 + n_passes), no_passes.
3. **Algorithms, simplest first:**
   * **K-Means** for k = 2…10 on the league (all teams) so clusters are not Arsenal-specific;
     choose k with silhouette *and* stability (adjusted Rand index across bootstrap resamples and
     across random seeds, fixed `random_state` for reproducibility).
   * **Agglomerative (Ward)** as a check: do the same groups appear without K-Means' spherical assumption?
   * **DBSCAN:** only if K-Means shows clearly non-convex structure; ε from k-distance plots.
     **HDBSCAN** is not justified yet: it adds a dependency, and the density structure has not been examined.
   * Dependency: `scikit-learn` would be added then (justified by the experiment, CPU-only, small).
4. **Validation of football meaning** (the part that makes it research):
   * **Interpretability:** for each cluster, plot 20 random member possessions on a pitch
     (event paths) plus the cluster's median start/end and pass count; an analyst should be able to
     name it (e.g. "short build-up through the centre", "direct ball to the final third").
   * **Stability:** the same clusters appear in first vs. second half of the season (temporal split).
   * **Team signature:** Arsenal's cluster shares vs. league shares, with bootstrap CIs over matches
     (matches, not possessions, are the independent unit).
   * **Outcome check, after the fact:** shot rate and xG per possession by cluster, using the labels
     that were kept out of clustering. Only now can "this pattern tends to produce shots" be stated,
     descriptively.
5. **Failure criteria (stated in advance):** no stable k (ARI < 0.6 across resamples), clusters that
   just slice the length axis into bins, or clusters an analyst cannot distinguish on the pitch mean
   **no pattern claim**. Then the next step is sequence-aware representations (e.g. zone-transition
   sequences) rather than more tuning.

## 5. Known limitations carried into the experiment

* Event data only sees the ball: "width" and "progression" are ball-path properties, not team shape.
  Tracking data (Day 1 exploration) would be needed for structural patterns such as pressing shapes.
* One season (2015/16), curated open data; results describe that season only.
* Possession segmentation follows StatsBomb's ids; 91 league shots taken before a new chain opened
  are attached to the opponent's chain (`n_opponent_shots`), so very fast transitions are
  under-represented as their own possessions. Measured: 58 quick high-regain shots sit inside chains vs 83 recorded
  as separate possessions (POSSESSION_METHODOLOGY section 7), so a cluster of "short, high-start
  possessions" would miss roughly 4 in 10 of them unless transition segments are added.
