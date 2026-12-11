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

## 2. Events: `StatsBombLoader.events(match_id)` (62 columns)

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
