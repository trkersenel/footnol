# Day 3 report: tactical pattern discovery (first experiment)

> **Correction (Day 4, 2026-12-13).** The "held-out matches" in this report (114 matches) were used to
> compare values of k (held-out Davies-Bouldin, replication ARI; §7) and therefore to select the model.
> They are **validation data, not an untouched test set**, and the numbers measured on them are not
> final test results. Day 4 introduced a train / validation / test split with a locked test set and
> re-evaluated the Day 3 configuration on it (DAY4_REPORT §5-9).

Date: 2026-12-11 · Code at `39549fe` (pipeline) + this documentation commit · All numbers measured by
`scripts/run_pattern_discovery.py` (seed 2016, possession pipeline v2.6). Details:
[CLUSTERING_METHODOLOGY.md](CLUSTERING_METHODOLOGY.md), [CLUSTER_INTERPRETATION.md](CLUSTER_INTERPRETATION.md).

**Short answer to the research question.** We found a way of grouping possessions that is
*statistically reproducible* (across seeds, match resamples, held-out matches and the two halves of the
season, present in every match and for every team) and whose groups have clearly different football
profiles. We did **not** find discrete, natural possession types: separation is weak, another algorithm
groups the same possessions differently, the grouping changes with the feature set, and **without
restarts the grouping fails the pre-registered stability threshold**. The honest reading is a
reproducible partition of a continuous style space, two of whose five regions are mostly restart
situations. No tactical pattern is claimed.

## 1. Research objective

Can recurring, interpretable possession patterns be discovered from event data, and are they consistent
across matches? Arsenal 2015/16 is the case study; the 380-match Premier League season is the comparison
and validation population. Event data only: no tracking, no player-movement claims.

## 2. Dataset and sample sizes

| | Matches | Possessions |
|---|---|---|
| Premier League 2015/16 (StatsBomb Open Data) | 380 | 71,503 |
| in scope (≥ 3 own events, ≥ 1 pass) | 380 | 63,199 (88.4%) |
| training matches | 266 | 44,402 |
| held-out matches | 114 | 18,797 |
| Arsenal in scope | 38 (23 training, 15 held-out) | 3,186 of 3,555 |
| open play only (sensitivity) | 380 | 28,639 |

## 3. Data quality findings

* **Verified before experimenting:** Ruff clean, the 115 existing tests passed; the mplsoccer cross-check still
  matches 76/76 Arsenal team-match rows; goals in possession tables = official scores (**1,026 = 1,026**);
  0 duplicate (match, possession) keys; all 380 manifests at pipeline v2.6.
* **Previous implementation checked, not assumed correct.** One bug found and fixed while building the
  experiment: the first preprocessing (a `ColumnTransformer` with `remainder`) moved the log-transformed
  columns to the front, so per-feature interpretation tables were labelled with the wrong feature names
  (clustering itself was unaffected). Found because a cluster with the *shortest* raw passes showed a
  positive standardized pass length. Fixed with a per-column transformer; a test now checks the order.
* **Missing values:** none in the possession table; nothing is imputed (scope removes undefined ratios;
  `design_matrix` raises on NaN/inf).
* **Outliers (kept):** 160 single-event Referee Ball-Drop chains with 0 players and all 2,418 zero-second
  chains are outside the scope; in scope, 369 possessions last < 1 s (tempo floors duration at 1 s),
  72 have tempo > 30 yd/s, 1 starts at x = 120.9, 3 have mean pass length 0. `log1p` limits leverage.
* **Redundancy:** an 8-variable "length block" (passes, completed passes, events, carries, players,
  duration, lateral distance, width; Spearman 0.70-0.95) reduced to one variable. Also redundant: tempo vs
  lateral share (−0.82), pass length vs long-pass share (0.79).
* **Leakage:** net progression (start + progression = end x), pass completion (an incomplete pass *is*
  the turnover) and end-location columns removed. Residual outcome information measured: the selected
  inputs predict a shot with AUC 0.738 on held-out matches (start x alone: 0.645).

## 4. Feature selection decisions

Primary set **A_style** (7 inputs): start x, log pass count, log tempo (forward yd/s), forward-pass ratio,
log mean pass length, central-channel share, carry share. Every excluded candidate and its reason:
CLUSTERING_METHODOLOGY §5. New possession features built for Day 3 (pipeline v2.6, hand-checked tests):
forward and lateral ball-path distance, final-third entries, central share, mean pass length, long passes.
Sensitivity sets: B (no tempo / forward ratio), C (plus duration and players).

## 5. Leakage prevention and split methodology

Split **by match** with `default_rng(2016)`, 30% held out; no match in both sets (tested). Scaler and
K-Means are fitted on training matches inside a scikit-learn `Pipeline`; held-out matches are only
transformed (tested against the training means). Feature selection used training-match correlations.
Outcome columns are refused by `check_feature_inputs` (tested with `has_shot`, `xg`, `end_x`,
`net_progression_x`). Held-out match ids: `data/processed/clustering/test_matches.csv`.

## 6. Clustering algorithms and parameters

K-Means (`n_init=10`, `random_state=2016`, k = 2-10); Ward on an 8,000-possession training sample (the
full 44k would need ~7.9 GB for distances); DBSCAN on a 10,000 sample (`min_samples=14`, eps at the
50/75/90th percentile of the 14-NN distance). Silhouette on 10,000-possession seeded samples.

## 7. Evaluation metrics and results

K-Means, set A (figure `clusters_k_selection.png`; table `kmeans_k_scan.csv`):

| k | silhouette held-out (train) | null silhouette | Davies-Bouldin | Calinski-Harabasz | smallest cluster | seed ARI mean / min | replication ARI | length-bins ARI |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.211 (0.211) | 0.149 | 1.760 | 5,005 | 37.9% | 0.983 / 0.960 | 0.944 | 0.183 |
| 3 | 0.214 (0.206) | 0.122 | 1.683 | 4,465 | 19.2% | 0.971 / 0.943 | 0.903 | 0.180 |
| 4 | 0.190 (0.182) | 0.121 | 1.646 | 4,214 | 16.0% | 0.902 / 0.791 | 0.905 | 0.236 |
| **5** | **0.194 (0.188)** | **0.119** | **1.532** | 3,986 | 10.2% | **0.969 / 0.934** | **0.909** | **0.226** |
| 6 | 0.197 (0.191) | 0.115 | 1.539 | 3,747 | 7.9% | 0.873 / 0.484 | 0.717 | 0.209 |
| 7 | 0.172 (0.164) | – | 1.567 | 3,544 | 5.1% | 0.653 / 0.395 | 0.902 | 0.170 |
| 8 | 0.175 (0.167) | – | 1.534 | 3,337 | 4.4% | 0.619 / 0.367 | 0.710 | 0.149 |
| 9 | 0.167 (0.158) | – | 1.491 | 3,203 | 3.6% | 0.749 / 0.486 | 0.581 | 0.171 |
| 10 | 0.171 (0.164) | – | 1.468 | 3,121 | 3.5% | 0.790 / 0.503 | 0.862 | 0.157 |

(Davies-Bouldin and Calinski-Harabasz on held-out matches; inertia falls monotonically from 245,242 at
k = 2 to 126,427 at k = 10 with no clear elbow.)

**Choice of k = 5**, by several criteria together: among the k that pass the 0.6 stability threshold
(2-5; k ≥ 6 fail it), k = 5 has the lowest Davies-Bouldin, seed ARI ≥ 0.93, replication 0.91 and a
smallest cluster of 10%. Silhouette does not discriminate (0.19-0.21 for k = 2-6) and Calinski-Harabasz
falls monotonically, as it usually does. k = 3 is profiled as the coarser alternative.

Robustness of the chosen solution (`robustness.csv`, `feature_set_*.csv`, `open_play_only_metrics.csv`):

| Check | k = 3 | k = 5 |
|---|---|---|
| real vs null silhouette | 0.206 vs 0.122 | 0.188 vs 0.119 |
| match bootstrap ARI, mean / min (20 resamples) | 0.955 / 0.881 | 0.960 / 0.899 |
| season halves (190 vs 190 matches) ARI | 0.889 | 0.964 |
| Ward vs K-Means on 8,000 possessions (ARI) | 0.428 | 0.380 |
| silhouette Ward / K-Means on that sample | 0.188 / 0.207 | 0.192 / 0.188 |
| set B (no progression) vs A, ARI | 0.353 | 0.491 |
| set C (plus length) vs A, ARI | 0.466 | 0.661 |
| set B: seed ARI min | 0.714 | **0.445 (fails)** |
| set C: seed ARI min | 0.988 | 0.973 |
| **open play only: seed ARI min** | **0.375 (fails)** | **0.291 (fails)** |
| open play only: replication ARI | 0.885 | 0.770 |

DBSCAN (`dbscan_probe.csv`): at the 50/75/90th-percentile eps it gives 12 / 9 / 5 clusters with
29% / 11% / 4% noise, but one cluster holds 61% / 78% / 93% of all points: no separate dense groups.

## 8. Cluster profiles

Held-out matches, k = 5 (full table and alternative readings: CLUSTER_INTERPRETATION.md; figures
`clusters_football_metrics.png`, `clusters_input_profile.png`, `clusters_start_end_locations.png`):

| | share | median passes | start x | pass length (yd) | tempo (yd/s) | central share | final-third entry | shot rate | restarts |
|---|---|---|---|---|---|---|---|---|---|
| C1 long, multi-player possessions | 36.0% | 9 | 50 | 20.6 | 3.2 | 0.31 | 80.6% | 16.1% | 51% |
| C2 short forward progression from own half | 25.2% | 3 | 27 | 28.8 | 5.9 | 0.41 | 60.2% | 11.2% | 34% |
| C3 short, wide sequences | 18.3% | 3 | 60 | 14.1 | 4.1 | 0.07 | 37.3% | 6.0% | 52% |
| C4 direct long balls from deep restarts | 10.2% | 2 | 30 | 39.1 | 10.9 | 0.32 | 44.3% | 5.8% | 88% |
| C5 restarts in the attacking third | 10.3% | 2 | 99 | 25.0 | 1.2 | 0.38 | 16.8% | 29.3% | 83% |

The names describe measured profiles only. Shot and final-third rates were never inputs and are partly
explained by start location (§3).

## 9. Representative examples

The three held-out possessions closest to each cluster centre, drawn as ordered ball paths
(`clusters_representative_paths.png`), with match and possession ids in CLUSTER_INTERPRETATION §3 so each
can be checked against the video or the raw events. Example: C4's three are all free kicks played forward
in 2 passes within 5-7 s and lost (Norwich, Newcastle, Aston Villa); C5's are two corners and an
attacking-third throw-in.

## 10. Match-level robustness

* Every cluster occurs in **all 380 matches** and for **all 20 teams**; match-level shares (10th-90th
  percentile) C1 27-43%, C2 20-31%, C3 13-24%, C4 7-14%, C5 7-14%.
* No cluster is dominated by a team: largest team lift 1.40 (Leicester City in C4), others 1.16-1.25.
* Profiles barely move between training and held-out matches: shares within 1.5 points, shot rates
  within 0.9 points.
* Arsenal vs the other 19 teams (95% match-bootstrap intervals): **C1 42.5% vs 34.6%** and **C4 7.0% vs
  10.5%**, intervals not overlapping; C2 23.8% vs 26.0% and C5 8.9% vs 10.3% also separate, C3 overlaps.
  Descriptive: no control for game state, opponent or score.
* Statistical stability is not tactical validity: the same partition is reproducible, but that does not
  make its groups tactics.

## 11. Limitations

* Event data sees only the ball: no shape, pressing, compactness, positioning or off-ball movement.
* Weak cluster structure (silhouette ~0.19, null ~0.12); clusters are regions of a continuum.
* Algorithm dependence (Ward vs K-Means ARI 0.38-0.43) and feature dependence (ARI 0.35-0.66 between sets).
* Restart situations drive much of the structure (C4 88%, C5 83% restarts); in open play the partition
  is not stable.
* Outcome information remains in the inputs through start location and length (shot AUC 0.74).
* Quick transitions are under-represented: possession ids miss ~41% of quick high-regain shots (Day 2)
  and the ≥ 3-event scope removes very short chains.
* One season, one league, curated open data; game state, home/away and opponent strength are not
  controlled; possessions within a match are not independent (handled by match-level splits and
  bootstraps, not modelled).
* The analyst-distinguishability criterion is not yet evaluated.

## 12. Failed experiments and why they failed

1. **Open-play-only clustering** (28,639 possessions): seed stability min ARI 0.375 (k = 3) and 0.291
   (k = 5), below the pre-registered 0.6. Without restart situations the K-Means solution depends on the
   starting point; whatever structure remains is too weak for a stable partition with these features.
2. **Feature set B (no progression variables), k = 5:** seed ARI min 0.445, fails; k = 3 passes (0.714)
   but agrees with set A only at ARI 0.35.
3. **k ≥ 6 with set A:** seed ARI min 0.37-0.50 (k = 9 also has replication 0.58): fails.
4. **DBSCAN:** one cluster takes 61-93% of the points depending on eps; no density-separated groups exist
   in this representation, so it was not pursued further.
5. **Ward vs K-Means agreement:** ARI 0.38 (k = 5) means the groups are not algorithm-invariant.
6. **Preprocessing bug** (wrong feature names in interpretation tables, §3): found, fixed, tested.

## 13. Research conclusions

* Against the pre-registered criteria: (1) **stability** passes for set A, k = 5 (seed min 0.93,
  bootstrap min 0.90, season halves 0.96) but **fails in open play** and for set B; (2) the clusters
  **do not just slice length** (length-bins ARI 0.23, and four inputs have η² ≥ 0.40); (3) **analyst
  distinguishability: not yet tested.** Therefore no pattern claim.
* What can be said: event-level possession style varies along a few interpretable axes (length,
  directness/tempo, pass length, carrying, start location, width), and a 5-region partition of that space
  is reproducible across matches and teams. Arsenal's possessions sit more in the long, multi-player
  region and less in the direct long-ball region than the rest of the league.
* What cannot be said: that these are tactics, that teams chose them, or that a style causes shots.

## 14. Recommended Day 4 experiments

1. **Separate restarts from open play by design.** Treat restart type as a known category; model open
   play on its own, since that is where a "style" claim would matter and where the current partition fails.
2. **Sequence-aware representation for open play:** zone-transition sequences (3 x 3 or 6 x 4 zones) or
   action n-grams, compared with the current aggregate features on the same match split and stability tests.
3. **Transition segments** (regain → shot within the opponent's chain) so fast attacks are represented (H4).
4. **Analyst review protocol** (the missing criterion): 20 random possessions per cluster drawn on pitches
   without labels; a reviewer sorts them; agreement with the clusters (e.g. Cohen's kappa) is reported.
5. **Context controls:** score difference, minute and home/away per possession; compare team cluster
   shares within game states.
6. **Uncertainty for outcome rates:** match-bootstrap intervals for each cluster's shot and goal rate.

## 15. Verification

* Tests: **151 passed** (115 before Day 3 + 36 new: 33 in `test_clustering.py`, 3 for the new possession features; including leakage, split separation, determinism,
  empty/invalid inputs, interpretation arithmetic, outcome-exclusion and figure rendering), Ruff clean.
* Fresh clone of `39549fe` with an empty data directory (as in CI): 149 passed, 2 skipped (the two
  real-match integration tests need cached data).
* Full experiment: 124-138 s, peak memory 1.35 GB on a 2-core, 8 GB Linux machine; three reruns gave
  identical results (deterministic).
* Python 3.11: run here on 3.11.15; scikit-learn 1.9.1 (the last release supporting 3.11) resolves to
  macOS arm64 wheels for 3.11. **Not yet run on the MacBook itself.**
* No raw or processed data, models or figures are committed (`data/processed/**` is git-ignored).
