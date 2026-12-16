# Data dictionary

The internal schema produced by `footnol.data.loader` (StatsBomb) and `footnol.data.metrica`
(tracking, exploration only), plus the definitions of every Day 1 metric.

Conventions used in this file:
**NaN** = numeric value absent · **None/NaN (text)** = text value absent ·
**flag** = boolean that StatsBomb writes only when true, so absent means `False`.

## 1. Coordinate conventions

### StatsBomb (events)

```
(0,0) ─────────────────────────── (120,0)
  │  y=0 is the ACTING team's LEFT touchline    │
  │                                              │
  │  own goal          ──► attack ──►   opp. goal│
  │  (x=0)                                (x=120)│
(0,80) ────────────────────────── (120,80)
```

* Units: StatsBomb grid units, **not metres**: x in [0, 120], y in [0, 80].
* **Every event is in the acting team's frame, attacking left to right.** Verified on 6 team-matches
  (`docs/DATASET_EXPLORATION.md`, section 7). Consequence: a defensive action by team B and an
  attacking action by team A at the same real spot have *different* coordinates. Rotate one team with
  `mirror_statsbomb` (x -> 120 - x, y -> 80 - y) before overlaying both on one pitch.
* `shot.end_location` may include z (height in grid units at the goal line).
* Helpers in `footnol.visualization.pitch`: `normalize_statsbomb` (to [0, 1]), `statsbomb_to_metres`
  (linear rescale to 105 x 68 m by default; approximate), `mirror_statsbomb`.

### Metrica (tracking)

* x, y normalised to [0, 1]; (0, 0) top-left, (0.5, 0.5) kick-off spot; pitch 105 x 68 m (README).
* Values slightly outside [0, 1] occur (players off the pitch): observed range -0.05 to 1.06.
* **Not direction-normalised:** teams switch ends at half-time. `normalise_direction` rotates the
  periods in which the team attacks right to left, so the result matches the StatsBomb convention.

## 2. Events: `StatsBombLoader.events(match_id)` (65 columns)

| Column | Type | Definition | When missing |
|---|---|---|---|
| `match_id` | int | StatsBomb match id | never |
| `event_id` | str | UUID of the event | never |
| `index` | Int64 | order of the event within the match | never |
| `period` | Int64 | 1, 2 = halves; 3, 4 = extra time; **5 = penalty shootout** | never |
| `timestamp` | str | `HH:MM:SS.fff` **within the period** | never |
| `time_seconds` | float | `timestamp` in seconds (period clock) | never |
| `minute`, `second` | Int64 | match clock (period 2 starts at minute 45) | never |
| `event_type`, `event_type_id` | str, int | e.g. `Pass`, `Ball Receipt*`, `Shot` | never |
| `possession` | Int64 | sequential possession-chain id | never |
| `possession_team(_id)` | str, Int64 | team that started the chain; also on the opponent's events in that chain | never |
| `play_pattern` | str | Regular Play, From Corner, From Counter, ... | never |
| `team(_id)` | str, Int64 | team the event belongs to | never |
| `player(_id)` | str, Int64 | acting player | team-level events (Starting XI, Half Start/End, Tactical Shift) |
| `position` | str | the player's position **at the time of this event** | as `player` |
| `location_x`, `location_y` | float | event location (section 1) | team-level events (~0.5%) |
| `duration` | float | seconds, where relevant | many types |
| `under_pressure`, `off_camera`, `out`, `counterpress` | flag | see spec | absent = False |
| `outcome` | str | outcome of the event's type-specific object (`pass.outcome`, `duel.outcome`, ...) | **for Pass and Ball Receipt\*, missing means success** |
| `pass_end_x`, `pass_end_y` | float | where the pass ended | non-passes |
| `pass_length`, `pass_angle` | float | grid units; radians | non-passes |
| `pass_height`, `pass_type`, `pass_body_part` | str | Ground/Low/High; Corner, Free Kick, Goal Kick, Kick Off, Throw-in, Recovery, Interception; body part | `pass_type` missing = an ordinary pass (not a set piece, recovery or interception pass) |
| `pass_outcome` | str | Incomplete, Out, Pass Offside, Unknown, Injury Clearance | **missing = completed** |
| `pass_recipient(_id)` | str, Int64 | receiver (also recorded as the intended target on some incomplete passes) | when no teammate is identifiable, e.g. some passes out of play |
| `pass_cross`, `pass_switch`, `pass_through_ball` | flag | pass attributes | absent = False |
| `pass_shot_assist`, `pass_goal_assist` | flag | pass led to a shot that did not score / that scored | absent = False |
| `pass_assisted_shot_id` | str | `event_id` of the assisted shot | non-assists |
| `shot_end_x/_y/_z` | float | where the shot ended; z optional | non-shots, some shots |
| `shot_xg` | float | `shot.statsbomb_xg` (StatsBomb's model) | non-shots |
| `shot_outcome` | str | Goal, Saved, Saved To Post, Saved Off T, Post, Off T, Blocked, Wayward | non-shots |
| `shot_type`, `shot_body_part`, `shot_technique` | str | Open Play / Penalty / Free Kick / Corner / Kick Off, ... | non-shots |
| `shot_first_time` | flag | first-time shot | absent = False |
| `shot_key_pass_id` | str | `event_id` of the assisting pass | unassisted shots |
| `carry_end_x`, `carry_end_y` | float | end of a carry | non-carries |
| `card` | str | Yellow Card, Second Yellow, Red Card (from Foul Committed or Bad Behaviour) | no card |
| `substitution_replacement(_id)` | str, Int64 | player coming on (the event's `player` goes off) | non-substitutions |
| `player_off_permanent` | flag | player left permanently (no substitution) | absent = False |
| `tactics_formation` | Int64 | e.g. 4231 | only Starting XI / Tactical Shift |
| `tactics_lineup` | list[dict] | 11 x `{player_id, player, position, jersey_number}` | only Starting XI / Tactical Shift |
| `related_events` | list[str] | linked event ids | some events |
| `detail_type` | str | `type.name` of the event's type-specific object: Duel type (Tackle, Aerial Lost), Goal Keeper type (Collected, Shot Saved, Punch, Keeper Sweeper, ...) (pipeline 2.9) | events without such a type |
| `ball_recovery_offensive` | bool | Ball Recovery flagged offensive (2.9) | False when absent |
| `ball_recovery_failure` | bool | Ball Recovery flagged as a recovery failure (2.9) | False when absent |
| `raw` | dict | the untouched JSON event (only with `include_raw=True`) | opt-in |

Anything not listed is still available in the raw JSON: `loader.events_raw(match_id)` or
`include_raw=True`.

## 3. Lineups: `StatsBombLoader.lineups(match_id)`

| Column | Definition |
|---|---|
| `match_id, team_id, team` | identifiers |
| `player_id, player_name, player_nickname` | nickname is often absent (13 of 36 players present in match 3754171) |
| `display_name` | nickname if present, else full name (used for labels) |
| `jersey_number, country` | shirt number for this match; nationality |
| `started` | True if a position spell starts with "Starting XI"; `<NA>` if the file has no `positions` |
| `appeared` | True if the player has any position spell |
| `first_position` | first spell's position |
| `positions` | raw spells `{position, from, to, from_period, to_period, start_reason, end_reason}`. **Can be wrong after red cards**, so do not derive minutes from them |
| `cards` | list of card types |

## 4. Matches and competitions

`loader.matches(cid, sid)`: `match_id, match_date, kick_off, competition(_id), season(_id),
match_week, competition_stage, home_team(_id), away_team(_id), home_score, away_score,
home_manager, away_manager, stadium, referee, match_status, match_status_360, data_version,
shot_fidelity_version, xy_fidelity_version`.

`loader.competitions()`: `competition_id, season_id, competition_name, season_name, country_name,
competition_gender, competition_youth, competition_international, match_available,
match_available_360, has_360`.

## 5. Metric definitions (`footnol.analytics.basic_metrics`)

All match totals **exclude period 5** (penalty shootout).

| Metric | Definition | Official? |
|---|---|---|
| `passes` | count of `Pass` events, set pieces included (`open_play_only=True` drops Corner, Free Kick, Goal Kick, Kick Off, Throw-in) | count of provider events |
| `passes_completed` | `Pass` with no `pass_outcome` | provider definition |
| `pass_completion_pct` | completed / attempts x 100; **NaN when attempts = 0** | derived |
| `shots` | count of `Shot` events | provider events |
| `shots_on_target` | outcome in {Goal, Saved, Saved To Post} | our convention, from the spec's outcome definitions |
| `goals` (team) | shots with outcome Goal + `Own Goal For` events; checked against the official score by `reconcile_goals` | reconciled |
| `goals` (player) | the player's shots with outcome Goal (own goals not credited) | provider events |
| `assists` | passes with `pass_goal_assist` | provider flag |
| `key_passes` | passes with `pass_shot_assist` (shot did not score) | provider flag |
| `chances_created` | key passes + assists | derived |
| `xg`, `npxg` | sum of `shot_xg`; npxg excludes `shot_type == "Penalty"` | provider model |
| `possession_pass_share` | team pass attempts / all pass attempts | **estimate** |
| `possession_time_share` | duration of possession chains credited to `possession_team` (start of chain to start of next chain, per period) | **estimate**: dead-ball time goes to the last team in possession |
| `minutes` | on-pitch clock time from events: Starting XI or sub-on until sub-off, red/second-yellow card, permanent Player Off, or the last event; includes stoppage time | **approximate**, not the official 90 |

## 6. Missing-data rules

1. **Never drop silently.** `normalize_events` keeps every well-formed event; malformed events (missing
   `id/index/period/timestamp/type/team`) are skipped *and logged* with a count.
2. **Absence carries meaning** in StatsBomb: no `pass.outcome` = completed; no flag = False. These are
   decoded explicitly, never treated as unknown.
3. **Genuinely unknown values stay NaN**, and percentages with a zero denominator are NaN, not 0.
4. **Validation reports, it does not repair:** `validate_events` returns errors (duplicate ids, no
   events, missing types) and warnings (unexpected periods, coordinates outside the pitch, players not
   in lineups) plus a per-type table of missing player/location/outcome.
5. Lineup spells are not trusted for time on the pitch (section 3).

## 7. Metrica tracking frame (`footnol.data.metrica.read_tracking`)

Index `frame` (25 Hz). Columns: `period`, `time_s`, then `<Home|Away>_<jersey>_x/_y` per player,
`ball_x`, `ball_y`. A player's columns are NaN while he is not on the pitch. Events
(`read_events`): `team, type, subtype, period, start_frame, start_time_s, end_frame, end_time_s,
from, to, start_x, start_y, end_x, end_y` (same normalised coordinates, synchronised by frame).

## 8. Processed season tables (Day 2)

Written per match by `footnol.pipeline.season` to
`data/processed/statsbomb/competition_<cid>_season_<sid>/<table>/<match_id>.parquet` (Parquet keeps the
dtypes above, including nullable integers and NaN vs 0).

| Table | Rows | Content |
|---|---|---|
| `events` | one per event | the 65-column event schema (section 2; 62 before pipeline 2.9) |
| `lineups` | one per player on the team sheet | section 3 |
| `team_match` | 2 per match | `team_match_summary`: passes, completed, completion %, shots, on target, shot goals, own goals for, goals, xG, npxG, two possession estimates |
| `player_match` | one per player who appeared | `player_match_summary`: minutes (events), passes, completed, shots, on target, goals, assists, key passes, chances created, xG, main position |
| `possessions` | one per playable possession | 61 columns (v2.8), defined in `docs/POSSESSION_METHODOLOGY.md` §5 |
| `manifests/<match_id>.json` | one per match | pipeline version, raw file sizes, validation warnings, possession validation, summary |
| `match_summary.csv` | one per match | match_id, match_date, home/away team, home/away score (official), n_events, n_passes, n_completed_passes, n_shots, total_xg (both teams), n_possessions, clock_anomalies, validation_warnings, status (`processed`, `skipped_up_to_date`, `failed`), error |

## 9. Season metrics (`footnol.analytics.season`)

| Output | Definition |
|---|---|
| `team_match_results` | `team_match` + official result (`result` W/D/L, `points`, `goals_for/against`, `venue`, `opponent`) + opponent's shots/xG (`opp_*`). Raises if event goals ≠ official score |
| `league_table` | per team: matches, W/D/L, points, goals, shots (for/against), xG (for/against), npxG, passes, completed, `pass_completion_pct` (season ratio), `avg_possession_*` (mean of per-match estimates), `*_per_match` rates, `xg_difference_per_match` |
| `league_percentiles` | `value`, `league_median`, `rank` (1 = best), `of`, `percentile` (% of *other* teams strictly worse), `direction` (`higher is better`, `lower is better`, `style: higher = more`) |
| `player_season_summary` | `appearances` (matches with minutes > 0), `matches_minutes_unknown`, `minutes`, season sums, `pass_completion_pct`, `<metric>_per90` (NaN if minutes are 0 or unknown), `meets_min_minutes` (≥ 900), `goals_minus_xg` |

## 10. Possession feature dataset (`footnol.analytics.features`)

`data/processed/features/possession_features_<cid>_<sid>.parquet` + `.json` (column groups, versions,
missing-value counts). One row per possession; column groups:

| Group | Columns | Clustering |
|---|---|---|
| ids | match_id, possession, team, period, start_clock_s | never |
| numerical | start_x, start_y, n_passes, n_completed_passes, `pass_completion_ratio`, `forward_pass_ratio`, duration_s, net_progression_x, width_y, n_players, n_carries, n_dribbles | yes |
| categorical | start_zone, `start_third`, play_pattern, start_event_type, from_restart, is_counter | describe / stratify |
| outcome-adjacent | end_x, end_y, end_zone, max_x, `furthest_third` | excluded by default (encode the outcome) |
| labels | outcome, end_reason, has_shot, n_goals, has_goal, n_shots, xg, reached_attacking_third | never |

`pass_completion_ratio` = completed / attempts and `forward_pass_ratio` = forward / attempts are **NaN when
there are no passes**. `clustering_matrix` applies log1p to counts and duration, z-scores every column, sets
undefined ratios to the mean (0), adds a `no_passes` flag, and refuses label or outcome-adjacent columns.

## 11. Shots inside the opponent's chain (`footnol.analytics.possessions.opponent_chain_shots`)

One row per shot by the team without possession inside a chain; written by `scripts/transition_shots.py`
to `data/processed/reports/opponent_chain_shots.csv`. Columns: match_id, possession, shot_event_id,
possession_team (lost the ball), shooting_team, play_pattern, `last_control_event` (last event of the
possession team that shows control; Pressure, Duel, Foul, Block, Ball Receipt are skipped),
`regain_event`, `regain_x`, `regain_y` (first control event of the shooting team after that, its own
frame; the shot itself if none), `time_loss_to_shot_s`, `time_regain_to_shot_s` (monotonic period clock),
`n_shooting_team_actions`, shot_x, shot_y, xg, goal. Descriptive: it does not label a sequence a counter.

## 12. Clustering outputs (`scripts/run_pattern_discovery.py`, Day 3)

Written to `data/processed/clustering/` (git-ignored). Labels are 0-based in files and shown as C1..Ck in
figures and docs (C1 = largest cluster on training matches).

| File | Content |
|---|---|
| `summary.json` | pipeline version, seed, scope counts, split sizes, goal reconciliation, candidate quantiles, runtime |
| `test_matches.csv` | the 114 held-out match ids |
| `candidate_spearman_train.csv` | Spearman matrix of 21 candidate features (training matches) |
| `kmeans_k_scan.csv` | per k: inertia, silhouette / Davies-Bouldin / Calinski-Harabasz (train, held-out), cluster share min/max, seed ARI mean/min, replication ARI, length-bins ARI |
| `null_silhouette.csv` | real vs column-permuted silhouette, k = 2-6 |
| `robustness.csv` | per candidate k: season-halves ARI, match bootstrap ARI, Ward vs K-Means |
| `feature_set_sensitivity.csv`, `feature_set_kmeans_metrics.csv` | sets B and C vs A |
| `open_play_only_metrics.csv`, `dbscan_probe.csv`, `leakage_probe.csv` | sensitivity and probes |
| `k{K}_profile_{train,test}.csv` | `cluster_interpretation.cluster_profile` (sizes, means, rates) |
| `k{K}_standardized_inputs_test.csv`, `k{K}_eta_squared_test.csv` | inputs per cluster in SD units; variance explained |
| `k{K}_match_dispersion.csv`, `k{K}_team_concentration.csv`, `k{K}_team_shares.csv` | spread over matches and teams |
| `k{K}_arsenal_vs_league.csv` | shares with 95% match-bootstrap intervals |
| `k{K}_play_pattern.csv`, `k{K}_representatives.csv` | start types per cluster; ids of the 3 possessions closest to each centre |

## 13. Open-play experiment outputs (`scripts/run_open_play_discovery.py`, Day 4)

Written to `data/processed/open_play/` (git-ignored).

| File | Content |
|---|---|
| `classification_summary.csv`, `counts_by_team.csv`, `counts_by_match.csv`, `restart_continuation.csv` | open-play / restart classification counts |
| `match_split.csv`, `split_team_representation.csv` | the 380 matches with their split; matches per team and split |
| `open_play_spearman_train.csv`, `leakage_probe_validation.csv` | feature audit (training) and outcome information (validation AUC; column `test_auc` = scored set) |
| `baseline_A_validation.csv`, `candidates_validation.csv` | selection statistics per candidate and k (validation only) |
| `frozen_model.json` | selected configuration, split ids, SHA-256 hashes (written before the test stage) |
| `final_test_results.json` | test evaluation tied to the configuration hash, comparator, projection bimodality |
| `selection_summary.json` | retention, split counts, Day 3 reproduction, validation drivers |
| `validation_*`, `test_*` | profiles, standardized inputs, play patterns, start events, team concentration, match dispersion |
| `arsenal_*`, `per_team_match_share_spread.csv` | case study: shares vs league, by game state, home/away, opponent half |

## 14. Directness outputs (`scripts/run_directness_analysis.py`, Day 5)

Written to `data/processed/directness/` (git-ignored).

| File | Content |
|---|---|
| `components_spearman_train.csv`, `components_distribution_train.csv`, `pca_loadings_train.csv` | component audit on training matches |
| `train_team_effects_{raw,adjusted}.csv`, `train_context_coefficients.csv` | development model (estimate, lo, hi) |
| `sensitivity_train.csv` | pre-registered variants: Arsenal effect (raw and SD units), r with primary, rank |
| `develop_summary.json` | audit counts, split, design rank, ICC, split-half reliability, validation replication, frozen hash |
| `frozen_model.json`, `final_test_results.json` | confirmatory plan (hashed) and its test result |
| `test_team_effects_adjusted.csv` | team effects on test matches only |
| `season_team_effects_{raw,adjusted,vertical_speed,forward_pass_ratio}.csv`, `season_context_coefficients.csv`, `season_arsenal_by_context.csv`, `season_descriptive.json` | full-season descriptive results (after the confirmatory test) |

## 15. Regain outputs (`scripts/run_regain_analysis.py`, Day 6)

Written to `data/processed/regains/` (git-ignored). Definitions: `docs/REGAIN_METHODOLOGY.md`.

| Column (`regains.parquet`, one row per possession) | Definition | When missing |
|---|---|---|
| `regain_type` | restart, same_team, goalkeeper, interception, tackle_duel, opponent_error, ball_recovery, loose_ball_other, unknown (first rule that matches) | never |
| `regain_type_broad` | same with any Interception / Tackle outcome accepted | never |
| `evidence_event_id/_type/_index`, `evidence_by_opponent` | the event behind the label | same_team, unknown |
| `prev_possession`, `prev_possession_team`, `prev_is_opponent` | previous possession (last on-ball event before the start with another id, same period) | first possession of a period |
| `regain_x/y`, `regain_location_source` | where the ball was won, in the team's frame (evidence event / own touch after an opponent error / first own event) | source `missing` when no location |
| `first_event_x/y` | first own on-ball event | event without location |
| `prev_end_x/y` | last located event of the previous possession by its team, mirrored if the opponent's | no previous possession or no location |

`possession_context.parquet` adds the Day 5 context and outcomes plus `regain_third`, `regain_zone`
(third/channel), `regain_quarter`, `regain_half`, `regain_distance_to_goal`, `first_event_third`,
`prev_end_third`, `entered_final_third`.

| File | Content |
|---|---|
| `summary.json` | counts, split, Cramér's V, interaction check, team effects with/without regain terms, re-used test result |
| `summary_by_{type,third,zone}.csv`, `summary_<a>_x_<b>.csv` | group summaries (n, matches, medians, means with 95% match-bootstrap intervals, `small` flag) |
| `model_comparison_validation.csv`, `sensitivity_validation.csv` | baseline vs extended on validation matches |
| `term_effects_train*.csv`, `context_coefficients_base_vs_ext.csv`, `leave_one_team_out_train.csv`, `interaction_cells_train.csv` | training-match coefficients |
| `strict_vs_broad.csv`, `type_by_evidence_event.csv`, `open_play_type_by_team.csv` | classification checks |
| `arsenal_*.csv`, `team_match_regain_variation.csv` | Arsenal case study and match-to-match variation |

## 16. Geometry outputs (`scripts/run_geometry_analysis.py`, Day 7)

Written to `data/processed/geometry/` (git-ignored). Definitions: `docs/GEOMETRY_METHODOLOGY.md`.

| Column (`analysis_table.parquet`, added to the Day 6 table) | Definition | When missing |
|---|---|---|
| `straightness` | hypot(end_x − start_x, end_y − start_y) / path_length | path_length ≤ 0 |
| `forward_share`, `backward_share` | forward_distance / path_length, backward_distance / path_length | path_length ≤ 0 |
| `available_space_use` | (end_x − start_x) / (120 − min(start_x, 115)) | never |
| `short_path` | path_length < 1 yd | never |
| `distance_to_goal`, `goal_angle` | from the start to the goal centre (120, 40); angle in degrees from the goal line normal | never |
| `start_cell` | 5-yd start-x bin / channel | never |

| File | Content |
|---|---|
| `summary.json` | split, audit (identities, pitch checks), interaction decision, reproduction of Day 5/6, Q1 numbers, re-used test result, team summary, frozen-artifact check |
| `models_validation.csv`, `model_gains_validation.csv`, `models_test_reused.csv`, `model_gains_test_reused.csv` | nested models: R², MSE, columns, condition numbers; gains with intervals |
| `coefficients_train_<model>.csv`, `q1_third_coefficients.csv`, `geometry_curve_train.csv` | training coefficients (95% match bootstrap) |
| `alt_outcomes_*.csv`, `outcome_distributions_train.csv`, `outcome_spearman_train.csv` | alternative outcomes |
| `matched_differences_season.csv` | matched-cell type comparisons with counts, 95% and Bonferroni intervals |
| `team_effects_season_<model>.csv` | team effects, intervals, ranks and rank intervals |
| `sensitivity_validation.csv`, `leave_one_team_out_train.csv` | sensitivity |
| `profile_*.csv`, `directness_map_season.csv`, `type_raw_differences_season.csv`, `train_match_ids.csv` | figure inputs |

