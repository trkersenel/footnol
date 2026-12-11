# Possession sequences

`footnol.analytics.possessions.extract_possessions(events)` turns a match's events into **one row
per possession chain**. This table is the foundation for tactical pattern discovery: every row says
where a possession started and ended, how the ball travelled, who was involved and how it finished.

Generated per match by the season pipeline: `data/processed/statsbomb/competition_2_season_27/possessions/<match_id>.parquet`.

## 1. What a possession is (and why we use StatsBomb's ids)

StatsBomb gives every event a sequential `possession` id and a `possession_team`. A new possession
starts when a team *establishes control*, and also after a restart even if the same team keeps the ball.
We use these ids directly. Inferring possessions from "the acting team changed" would be wrong, as the
data shows (3 Day 1 matches):

| Observation | Value | Consequence |
|---|---|---|
| Possession ids sequential, no gaps, one team per id | 3/3 matches | ids are reliable keys |
| Consecutive possessions by the **same team** | 53-67 per match (~1 in 3) | "team changed" ≠ "new possession" |
| Events inside a chain performed by the **opponent** | 16.7-21.8% | pressures, duels, blocks belong to the chain but not to the possession team's actions |
| Passes made by the team **without** possession | 54 in Arsenal 3-0 Man United | one-touch recovery passes before control is established; StatsBomb keeps them in the opponent's chain |

## 2. Edge cases handled

| Edge case | Evidence | Handling |
|---|---|---|
| Administrative possession | possession 1 = `Starting XI` + `Half Start` only | chains with no located event by the possession team are excluded and listed in `possession_report` |
| Half-time | second-half `Half Start`/substitutions at 00:00 inherit the last first-half id (1 id per match spans two periods) | administrative events (Starting XI, Half Start/End, Substitution, Tactical Shift, Player On/Off, Injury Stoppage, Bad Behaviour) are ignored; a chain is kept in the period of its first on-ball event |
| Backwards timestamps | 9 events in Arsenal's 38 matches (e.g. 00:00:00.198 at minute 47 in match 3754305) | `period_clock`: running maximum of the timestamp per period, in event order |
| Penalty shootout | period 5 | excluded |
| Own goals | `Own Goal For` (beneficiary) | counts as a goal for the possession team if that team benefits |

## 3. Features

Coordinates are StatsBomb's: 120 x 80, the possession team attacking left to right, y = 0 its left.
"Own events" = events of the possession team with a location.

| Column | Definition |
|---|---|
| `match_id, possession, team, period` | identification |
| `play_pattern` | StatsBomb pattern of the chain (Regular Play, From Counter, From Corner, ...) |
| `start_event_type` | first own event (e.g. Ball Recovery, Interception, Pass for restarts) |
| `start_time, end_time` | timestamps of the first and last own events |
| `start_clock_s, end_clock_s, duration_s` | first/last non-administrative event of the chain (either team) on the monotonic period clock |
| `start_x/y` | location of the first own event |
| `end_x/y` | where the ball was after the last own event: end of a completed pass, end of a carry, otherwise the event location (e.g. an incomplete pass ends at its origin) |
| `start_zone, end_zone` | 3 x 3 grid: `defensive/middle/final_third` (x < 40, 40-80, ≥ 80) x `left/centre/right` (y < 26.7, 26.7-53.3, ≥ 53.3, from the attacking team's view) |
| `max_x` | furthest x of the ball path (own event locations + completed-pass ends + carry ends) |
| `min_y, max_y, width_y` | lateral extent of that path; `width_y` = max - min, an approximate "width used" |
| `net_progression_x` | `end_x - start_x` (negative = ended deeper than it started) |
| `n_events` / `n_events_total` | own non-administrative events / all non-administrative events in the chain |
| `n_passes, n_completed_passes` | own `Pass` events; completed = no `pass_outcome` |
| `n_forward_passes, n_completed_forward_passes` | passes with `pass_end_x > location_x` (any gain towards goal; passes without an end location are not counted as forward) |
| `n_carries, n_dribbles, n_shots, n_players` | counts of own carries, dribbles, shots; distinct own players |
| `xg` | sum of StatsBomb xG of the possession's shots |
| `has_shot, has_goal, reached_final_third` | outcome flags (`reached_final_third`: `max_x ≥ 80`) |
| `is_counter, is_set_piece` | from `play_pattern` |
| `next_possession_team, next_play_pattern` | the next chain in the same period (None at period end) |
| `end_reason` | `goal` > `shot` > what happened next: `period_end`, `retained_restart` (same team again), `ball_out` (opponent throw-in/goal kick/corner), `foul_or_offside` (opponent free kick), `turnover` (opponent wins it in open play) |
| `outcome` | `goal`, `shot`, `no_shot` |

`end_reason` is derived from the *next* possession's team and play pattern, so `ball_out` and
`foul_or_offside` are inferred, not recorded by the provider.

## 4. Validation

* Shots, goals (incl. own goals) and xG summed over a team's possessions equal the match totals
  (3/3 Day 1 matches; Arsenal's 65 "goal" possessions = 65 league goals).
* Pass counts differ by exactly the passes made *outside* the team's own possessions; `possession_report`
  reports this per team, so the gap is explained instead of hidden.
* 12 unit tests on a hand-built match cover zones, end points, forward passes, end reasons, the
  administrative possession, half-time inheritance and own goals.

## 5. Known limitations

* Event data only sees the ball: width/progression describe the **ball path**, not team shape.
* `duration_s` includes stoppages that occur inside a chain.
* Forward pass = any positive x gain; a stricter "progressive pass" definition (e.g. ≥ 10 m closer to
  goal) is a later refinement.
* 3 x 3 zones are coarse; finer grids or continuous features suit clustering better.
