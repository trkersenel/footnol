# Possession methodology

How FOOTNOL turns StatsBomb events into **one row per possession**, the foundation for tactical
pattern discovery. Code: `footnol.analytics.possessions` (`extract_possessions`, `validate_possessions`).

## 1. Data source and coverage

* **Source:** Hudl StatsBomb Open Data (<https://github.com/hudl/open-data>), Premier League 2015/16
  (`competition_id=2`, `season_id=27`, both read from `matches/2/27.json`, not assumed).
* **Coverage:** all **380** matches of the season processed (Arsenal's **38** included), checked
  against the metadata by `check_coverage`; **71,503** possessions extracted from **71,884** possession ids
  (**3,555** Arsenal possessions).
* **Output:** `data/processed/statsbomb/competition_2_season_27/possessions/<match_id>.parquet`
  (pipeline `PIPELINE_VERSION` 2.3) and the feature dataset `data/processed/features/possession_features_2_27.parquet`.

## 2. Segmentation assumptions

1. **StatsBomb's `possession` id defines a possession.** StatsBomb starts a new possession when a team
   *establishes control*, and also after restarts even if the same team keeps the ball. We do not
   infer possessions from changes of the acting team, because the data contradicts that shortcut
   (3 Day 1 matches):

   | Observation | Value |
   |---|---|
   | ids sequential, no gaps, one `possession_team` per id | 3/3 matches |
   | consecutive possessions by the **same** team | 53-67 per match (~1 in 3) |
   | events inside a chain performed by the **opponent** (pressures, duels, blocks) | 16.7-21.8% |

2. **Only the possession team's on-ball events describe the possession** (events with a location by
   `possession_team`). Opponent events inside the chain are counted in `n_events_total` only.
3. **Actions before control is established stay in the opponent's chain** (StatsBomb's rule). League-wide:
   **26,619 passes** and **91 shots (15 goals, 9.1 xG)** were made by the team *without* possession. Passes are
   reconciled per team in `passes_outside_own_possessions`; shots are attached to the chain where they
   happened as `n_opponent_shots`, `opponent_xg`, `opponent_goal`, so no shot is lost. The same rule covers
   own goals: an `Own Goal For` by the team *without* possession sets `opponent_goal` (one league case,
   see section 7). Each of these shots is described as a transition by `opponent_chain_shots` (section 7).
4. **Coordinates** are StatsBomb's 120 x 80 grid, unchanged (Day 1 convention, verified on data):
   possession team attacking left to right, y = 0 its left touchline. No normalised pitch is used.

## 3. Edge cases (found in the data) and handling

| Edge case | Evidence (380 matches) | Handling |
|---|---|---|
| Administrative possession | possession 1 (Starting XI, Half Start) has no on-ball action in every match; one more such chain in one match | excluded; listed in `excluded_empty_sequences` |
| Ids spanning periods | exactly **1 per match**: second-half `Half Start`/substitutions at 00:00 inherit the last first-half id | administrative events (Starting XI, Half Start/End, Substitution, Tactical Shift, Player On/Off, Injury Stoppage, Bad Behaviour) are ignored; a chain stays in the period of its first on-ball event |
| Backwards timestamps | **150** events (e.g. 00:00:00.198 at minute 47 of match 3754305) | `period_clock`: running maximum of the timestamp per period in event order |
| Missing timestamps / duplicate event ids | 0 / 0 | hard validation errors if they ever occur |
| On-ball events without a location | 0 | reported by `validate_possessions` |
| Single-event sequences | 3,423 (4.8%) | kept; flagged by `n_events == 1` (relevant for clustering scope) |
| Penalty shootout | period 5 | excluded |

## 4. Pitch zones

On the StatsBomb 120 x 80 grid, from the possession team's perspective:

| | x < 40 | 40 ≤ x < 80 | x ≥ 80 |
|---|---|---|---|
| **third** | `defensive_third` | `middle_third` | `attacking_third` |

Channels: `left` y < 26.67 · `centre` 26.67 ≤ y < 53.33 · `right` y ≥ 53.33 (left = the attacking team's
left). Zone names combine both, e.g. `attacking_third_centre`. Boundaries belong to the higher zone.

## 5. Feature definitions

"Own events" = the possession team's events with a location (administrative events excluded).

| Column | Definition |
|---|---|
| `match_id, possession, team, period` | identification |
| `start_time`, `end_time` | timestamps (`HH:MM:SS.fff`, period clock) of the first / last own event |
| `start_clock_s, end_clock_s, duration_s` | first / last non-administrative event of the chain (either team), monotonic clock; duration = difference |
| `play_pattern`, `start_event_type` | StatsBomb pattern of the chain; type of the first own event |
| `start_x/y` | location of the first own event |
| `end_x/y` | where the ball was after the last own event: completed-pass end, carry end, otherwise the event location |
| `start_zone`, `end_zone` | zone of start / end point (section 4) |
| `max_x` | furthest x of the ball path = own event locations + completed-pass ends + carry ends |
| `min_y, max_y, width_y` | lateral extent of that path; `width_y` = max - min ("approximate width of progression") |
| `net_progression_x` | `end_x - start_x` |
| `n_events` / `n_events_total` | own events / all non-administrative events in the chain |
| `n_passes`, `n_completed_passes` | own `Pass` events; **completed = no `pass.outcome`** (StatsBomb writes an outcome only for failures) |
| `n_forward_passes`, `n_completed_forward_passes` | passes with `pass_end_x > location_x` (any gain towards goal; passes without an end location are not forward) |
| `n_carries, n_dribbles, n_shots, n_players` | own carries, dribbles, shots; distinct own players |
| `xg` | sum of StatsBomb xG of own shots |
| `n_goals`, `has_goal` | number of own goals (shot outcome Goal + `Own Goal For` for the possession team); `has_goal = n_goals > 0` |
| `has_shot` | at least one own shot (`n_shots > 0`) |
| `n_opponent_shots, opponent_xg, n_opponent_goals, opponent_goal` | shots, xG and goals (shot goals + `Own Goal For`) of the team without possession inside this chain (assumption 3); `opponent_goal = n_opponent_goals > 0` |
| `forward_distance`, `lateral_distance` | sum of positive x steps / absolute y steps along the **ordered** ball path (each own on-ball event's location, then its end if the ball got there: completed-pass end, carry end); v2.6 |
| `n_final_third_entries` | steps of that path from x < 80 to x ≥ 80 (outcome-adjacent: not a clustering input); v2.6 |
| `central_share` | share of own on-ball events with 26.7 ≤ y ≤ 53.3; v2.6 |
| `mean_pass_length`, `n_long_passes` | mean StatsBomb `pass.length` of own attempts (yd; NaN without passes) and attempts ≥ 35 yd (= 32 m); v2.6 |
| `start_restart_type` | restart type of the first own on-ball event (StatsBomb `pass.type` / `shot.type`), else empty; v2.7 |
| `n_restart_actions` | own restart actions in the chain (in 2015/16 always the first event, so 0 or 1); v2.7 |
| `origin`, `origin_pattern_conflict` | open_play / corner / free_kick / throw_in / goal_kick / kick_off / penalty / drop_ball / restart_unconfirmed / other, and whether `play_pattern` disagrees (`docs/OPEN_PLAY_METHODOLOGY.md`); v2.7 |
| `start_index` | StatsBomb event index of the first own on-ball event (orders possessions; times red cards); v2.8 |
| `backward_distance`, `path_length`, `path_net_progression` | sum of backward x steps, sum of Euclidean step lengths, and last minus first x of the ordered ball path (= forward − backward distance); v2.8 |
| `reached_attacking_third` | `max_x ≥ 80` |
| `is_counter` | `play_pattern == "From Counter"` (StatsBomb's own definition) |
| `from_restart` | play pattern From Corner / Free Kick / Throw In / Goal Kick / Kick Off ("From Keeper" is open play) |
| `next_possession_team, next_play_pattern` | the next chain in the same period (None at the end of a period) |
| `end_reason` | goal > shot_no_goal > inferred from the next chain: `period_end`, `out_of_play_retained`, `foul_won`, `retained_other` (same team next), `out_of_play`, `foul_or_offside_conceded`, `turnover`, `other` (opponent next) |
| `outcome` | **goal, shot_no_goal, turnover, out_of_play, end_of_period, other**, derived from `end_reason`. `shot_no_goal` (named `shot` before v2.5) means the team shot *and did not score*; it is not a shot rate (use `has_shot`) |

Outcomes are not forced into a binary label. `other` collects fouls, offsides, same-team restarts that
are not throw-ins/goal kicks/corners, and unusual patterns. Every label except goal and shot is
**inferred** from what happened next, not recorded directly by StatsBomb.

## 6. Missing-data handling

* Absent StatsBomb keys keep the Day 1 semantics (no `pass.outcome` = completed; absent flags = False).
* Ratios are **NaN** when undefined (no passes: 148 Arsenal / 2,664 league possessions), never 0.
* Possessions without an own on-ball event are excluded and listed, not filled.
* `validate_possessions` fails the match (no manifest written) on: duplicate event ids, missing
  timestamps, missing start/end locations, shots/xG that do not reconcile with the match totals, or
  goal counts (`n_goals + n_opponent_goals`) that are not **equal** to the match's goal events (since v2.5;
  before it only flagged *more* goals than events). It also refuses events from more than one match, as
  does `extract_possessions` (possession ids restart in every match).

## 7. Validation results

* **380/380 matches, 0 validation errors** (pipeline v2.5, strict goal equality).
* Own shots + `n_opponent_shots` = all shots, and the same for xG, **in every match**.
* Goals: `n_goals` (1,010) + `n_opponent_goals` (16) = **1,026 of 1,026** league goals, equal in every match;
  no chain holds more than one goal.
  Until v2.4 one goal was unmatched (1,025): match 3754208, 6:57, possession 11. The chain opens with a
  Manchester City free kick; Coutinho wins a duel and Liverpool make two passes, but StatsBomb opens no
  new possession, and Mangala's clearance goes into his own goal. `Own Goal For` (Liverpool) therefore sits
  in City's chain. v2.4 credits it as `opponent_goal`, exactly like a shot by the team without possession.
* **Shots inside the opponent's chain** (`scripts/transition_shots.py`, `opponent_chain_shots`), all 91:
  median **4.0 s** from the losing team's last control event to the shot (67% within 5 s, 96% within 10 s);
  ball won at median x = **84.7** (64% in the attacking third), mostly by Ball Recovery (56) or
  Interception (12); median 2 actions from regain to shot; 15 goals from 91 shots (16.5%, league open-play
  rate 9.4%; small sample, no test). Comparable situations (regain in the attacking third, shot within
  10 s): **58 inside chains vs 83 recorded as their own possession** (criteria approximate: time since the
  loss vs possession duration). About 4 in 10 such high-regain shots are therefore invisible to an
  analysis that reads only the possession table's own-team columns.
* Arsenal: 65 goal possessions = 65 league goals.
* Tests: 26 possession tests (synthetic match with edge cases, end-reason rules, validation errors,
  opponent shots and own goals in chains, transition description) + an integration test on the real Arsenal 3-0 Manchester United.

## 8. Limitations

* Event data only sees the ball: width and progression describe the **ball path**, not team shape.
* `duration_s` includes stoppages inside a chain and ends at the last event, not when the ball went out.
* Very fast transitions (shot before a new chain opens) remain inside the opponent's chain; they are
  counted and described (`opponent_chain_shots`) but not re-segmented into possessions of their own.
* Forward pass = any positive x gain; a stricter progressive-pass definition is future work.
* 3 x 3 zones are coarse; finer grids or continuous features suit clustering better.
* One season (2015/16) of curated open data.

## 9. Reproducibility

```bash
python scripts/process_season.py --all-teams   # 380 matches, ~1.1 GB raw (once), ~2.5 min processing
python scripts/possession_analysis.py          # section-6 answers + 5 figures
python scripts/build_features.py               # feature dataset
python -m pytest
```

Re-running is idempotent: up-to-date matches are skipped; a new `PIPELINE_VERSION` rebuilds everything.
Data: Hudl StatsBomb Open Data.
