# Open-play methodology (Day 4)

Code: `footnol.analytics.open_play` (classification), `footnol.analytics.protocol` (split, selection,
test lock), `scripts/run_open_play_discovery.py` (experiment). Possession pipeline v2.7. Results:
[DAY4_REPORT.md](DAY4_REPORT.md).

## 1. What StatsBomb records (checked on all 380 matches)

* Every possession has one `play_pattern` (Regular Play, From Counter, From Keeper, From Corner,
  From Free Kick, From Throw In, From Goal Kick, From Kick Off, Other).
* Restarts are typed on the event itself: `pass.type` Corner / Free Kick / Throw-in / Goal Kick /
  Kick Off, or `shot.type` Penalty / Free Kick / Corner / Kick Off when the restart is a direct shot.
* **All 39,427 restart actions are the first event of their possession**: StatsBomb opens a new
  possession at every restart, and the restart is always taken by the possession team. So in this
  dataset a possession never *contains* a restart after its start; it can only *begin* with one.
* `play_pattern` and the first event agree for 71,880 of 71,884 event-level possessions. The 4
  exceptions are "From Keeper" possessions whose first event is a Kick Off pass (Liverpool 3753986/101,
  Arsenal 3753990/85, Manchester United 3754097/92 and 3754319/95).
* `play_pattern` "Other" holds the 272 Referee Ball-Drop possessions and the 91 penalties.
* 381 event-level possessions hold no playable own event (half starts, substitutions…) and were never in
  the possession table (Day 2 rule), leaving **71,503**.

## 2. Classification rules (`open_play.py`)

1. **Restart action**: an event whose StatsBomb type says so (above). Location, event counts and
   player positions are never used.
2. **Origin** (one per possession) = restart type of the *first own on-ball event* if it is a restart
   action: `corner`, `free_kick`, `throw_in`, `goal_kick`, `kick_off`, `penalty`. Otherwise
   `drop_ball` (Referee Ball-Drop), `open_play` (patterns Regular Play, From Counter, From Keeper),
   `restart_unconfirmed` (pattern names a restart but no restart action starts the chain), or `other`.
3. **Second source**: `play_pattern` is compared with the origin; disagreement sets
   `origin_pattern_conflict` and is counted, not resolved silently. The event wins (it is the more
   specific record), so the 4 keeper/kick-off cases are `kick_off`.
4. **Analysis group** (mutually exclusive, exhaustive):
   * `open_play`: origin `open_play` **and** no restart action anywhere in the chain
     (`n_restart_actions == 0`) - "genuinely open play from the beginning";
   * `restart_origin`: origin is one of the six restart types - "originates from a restart";
   * `excluded_other`: drop balls, `restart_unconfirmed`, `other`, and open-play-origin chains that
     contain a restart - "contains restart events" (empty in this dataset, see §1).
5. **Decisions that are choices, not facts:** *From Keeper* (a goalkeeper distributing after catching
   or collecting the ball in play) is open play; a *goal kick* is a restart. *From Counter* is open
   play: it is StatsBomb's label for a fast attack after a regain in open play. *Drop balls* are
   excluded rather than called open play or a restart.

**Restart-origin possessions turn into open play.** They are kept whole and out of the open-play
analysis; their continuation is measured, not re-labelled (share with at least 2 / at least 5 own pass
attempts): throw-ins 81% / 40%, free kicks 69% / 36%, goal kicks 69% / 28%, corners 55% / 20%,
kick-offs 98% / 59%, penalties 2% / 0%. Splitting a restart possession into a "restart phase" and an
"open-play phase" would need a boundary that StatsBomb does not record; that is a limitation, not
something invented here.

## 3. Counts (all 380 matches)

| Analysis group | Origin | Possessions | Share | play_pattern conflicts |
|---|---|---|---|---|
| open_play | open_play | **31,804** | 44.5% | 0 |
| restart_origin | throw_in | 17,559 | 24.6% | 0 |
| restart_origin | free_kick | 9,551 | 13.4% | 0 |
| restart_origin | goal_kick | 6,341 | 8.9% | 0 |
| restart_origin | corner | 4,108 | 5.7% | 0 |
| restart_origin | kick_off | 1,777 | 2.5% | 4 |
| restart_origin | penalty | 91 | 0.1% | 0 |
| excluded_other | drop_ball | 272 | 0.4% | 0 |
| **total** | | **71,503** | 100% | 4 |

Open-play share by team: 41.9% (AFC Bournemouth) to 47.5% (Arsenal); by match: 31.9% to 59.0%, with
52 to 130 open-play possessions per match (median 83). Per-team and per-match tables:
`counts_by_team.csv`, `counts_by_match.csv`.

**Scope for clustering** (Day 3 rule, unchanged): open-play possessions with at least 3 own on-ball
events and at least 1 pass attempt: 31,804 → −1,864 (fewer than 3 events) → −1,305 (no pass) →
**28,635 (90.0% of open play, 40.0% of all possessions)**.

## 4. Train / validation / test protocol (`protocol.py`)

**Why.** On Day 3 the 114 held-out matches were used to compare k (Davies-Bouldin, replication ARI)
and therefore to select the model. They were validation data; the Day 3 report presented them as a
test set. Day 4 adds a separate, untouched test set.

**Split (by match, deterministic, seed 2026).** Matches are ordered by date and cut into 76 blocks of
5 consecutive matches; each block gives 3 matches to training, 1 to validation and 1 to test. Within
a block the validation and test matches are the placement (of 20) that keeps every team closest to
20% of its matches so far in each held-out split; ties are broken by the seeded random order.

| | Matches | All possessions | Open-play, in scope | Arsenal matches | Matches per team (min-max) |
|---|---|---|---|---|---|
| training | 228 | 42,896 | 17,245 | 23 | 21-24 |
| validation | 76 | 14,292 | 5,611 | 7 | 7-9 |
| test | 76 | 14,315 | 5,779 | 8 | 7-9 |

Every split contains matches from every month of the season (August-May). No match id is in two
splits, so no possession is either (possessions are keyed by match). Limitations: the team balance is
greedy and approximate; match-level splitting does not make the two teams of a match independent of
each other; possessions inside a match remain correlated (handled by match-level bootstraps).

**What each split may be used for.**

| Step | Training | Validation | Test |
|---|---|---|---|
| fit log1p + scaler, clustering model | yes | no | no |
| feature audit (correlations) | yes | no | no |
| leakage probe (fit / score) | fit | score | no |
| choose feature set, method, k | - | yes | **no** |
| interpretation before freezing | yes | yes | no |
| final evaluation, once | (model fitted here) | - | yes |

**Enforcement in code.**
* `selection_data` returns training and validation possessions; test matches are dropped before any
  statistic is computed (asserted). The select stage never calls anything that reads test possessions.
* `freeze` writes `frozen_model.json` (configuration, split ids, SHA-256 of both) before the test stage
  exists; `check_frozen` refuses to run the test stage without it, if the configuration was edited, or
  if the split changed; `record_test` stores test results with the configuration hash, and `freeze`
  then refuses a *different* configuration ("changing the model after seeing test results is not
  allowed"). All of this is unit-tested.
* **Pre-registration.** Feature sets, candidates, k range and the selection rule were committed in
  `af81984` (2026-12-13 17:08 CET) before the first run of the select stage.

**Selection rule (fixed before the experiment).** A candidate passes if, on validation matches,
(1) the minimum pairwise ARI of 10 single-start seeds ≥ 0.6, (2) the minimum ARI over 20 bootstrap
resamples of training matches ≥ 0.6 and (3) its smallest cluster ≥ 5%. Among passing candidates the one
with the largest silhouette gap (silhouette minus the silhouette of column-permuted validation data)
wins; ties go to smaller k, then K-Means. If none passes, the best gap is frozen and flagged as failing.

**Honest residual.** The test matches are untouched by every Day 4 decision. They are not pristine with
respect to the researcher: Day 3 looked at all 380 matches (including an open-play run on all of them),
and Day 3's finding that open play is unstable shaped the Day 4 question.

## 5. Features

Audit on open-play training matches only (21 candidates, `open_play_spearman_train.csv`):

* **Length block:** `n_passes` with completed passes 0.97, events 0.95, players 0.92, lateral
  distance 0.88, carries 0.87, duration 0.85, width 0.74, forward distance 0.74 → one variable.
* **Start location:** `start_x` is only weakly related to the other inputs (|ρ| ≤ 0.26) except net
  progression (0.50, excluded: start + progression = end).
* `tempo` with lateral share 0.73 (lateral share excluded); `forward_pass_ratio` with pass count 0.41.
* **Outcome leakage:** unchanged guard (`FORBIDDEN_INPUTS`: goals, shots, xG, outcome, end reason, end
  location, max x, final-third entries, net progression, pass completion). Measured residual
  information on validation (logistic regression fitted on training, ROC AUC):

| Inputs | Shot | Reached final third | Goal |
|---|---|---|---|
| A_style (7) | 0.737 | 0.851 | 0.727 |
| R_shape (5) | 0.682 | 0.585 | 0.687 |
| start_x only | 0.566 | 0.613 | 0.555 |
| n_passes only | 0.597 | 0.731 | 0.521 |

  Pass count carries most of the "reaches the final third" information (long possessions get further);
  removing length and start location (R_shape) almost removes it.
* **Set-piece proxies:** with restart-origin possessions removed, `mean_pass_length` no longer
  stands in for goal kicks, and `start_x` no longer for corners; within open play, "From Keeper" (8.9%
  of C2 vs 2.0% of C1) and "From Counter" remain context labels and are used only to describe clusters.

Feature sets: **A_style** (Day 3: start x, log passes, log tempo, forward-pass ratio, log mean pass
length, central share, carry share) and **R_shape** (A without passes and start x). Preprocessing:
`log1p` on passes, tempo and pass length, then z-scores, fitted on training matches only; no
imputation (scope guarantees complete rows; `design_matrix` raises on NaN/inf); no dimensionality reduction.

## 6. Reproduce

```bash
python scripts/process_season.py --all-teams                  # pipeline v2.7 (~2.5 min)
python scripts/run_open_play_discovery.py --stage select      # ~4.5 min, peak 1.35 GB, writes frozen_model.json
python scripts/run_open_play_discovery.py --stage test        # ~15 s, once the configuration is frozen
```

Two full reruns produced the identical frozen configuration (SHA-256 `b3a38ed2…`).
