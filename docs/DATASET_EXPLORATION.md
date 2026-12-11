# StatsBomb Open Data: dataset exploration report

**Date:** 2026-12-11 · **Source:** <https://github.com/hudl/open-data> (`master`) ·
**Reproduce:** `python scripts/statsbomb_coverage.py --verify-files` and `python scripts/day1_analysis.py`
(full generated tables land in `data/processed/reports/`).

Every number below was produced by running the code against the live repository. Nothing is
estimated or remembered.

## TL;DR

* 80 competition-seasons, 24 competitions, **3,961 matches**; every one has an events file and a
  lineups file (verified against the repo tree); 426 have 360 data.
* **Arsenal is viable:** two complete men's Premier League seasons (2003/04 and 2015/16, 38 matches
  each) plus 79 Arsenal WFC WSL matches. None of the Arsenal matches have 360 data.
* **Selected:** Arsenal, **Premier League 2015/16** (`competition_id=2`, `season_id=27`), because it is
  the only Arsenal men's season released *with the rest of the league* (380 matches, 20 teams).
* **No Arsenal data from 2025 or later exists in the open data.** The latest Arsenal match of any kind
  is 2024-05-18 (WSL); the latest men's Arsenal match is from May 2016.
* Our metrics reproduce official scores in all three Day 1 matches, and pass/shot/xG totals are
  identical to an independent parser (`mplsoccer.Sbopen`).

## 1. What was read

* Repository `README.md`: layout and terms. Publications must name StatsBomb as the source and use
  its logo (see `data/README.md`).
* Specifications in `doc/`: *Open Data Events v4.0.0*, *Lineups v2.0.0*, *Matches v3.0.0*. The
  definitions used in our metrics (pass outcomes, shot outcomes, possession, coordinates) were taken
  from these documents.

Repository layout (mirrored exactly by our cache in `data/raw/statsbomb/`):

```
data/competitions.json                      80 competition-seasons
data/matches/<competition_id>/<season_id>.json   80 files, 3,961 matches
data/events/<match_id>.json                 4,235 files (3,961 + 274 orphans, see section 9)
data/lineups/<match_id>.json                4,235 files
data/three-sixty/<match_id>.json            426 files
```

## 2. Available competitions and seasons

| Competition | Seasons available | 360 |
|---|---|---|
| Premier League | 2003/04, 2015/16 | none |
| La Liga | 1973/74, 2004/05 to 2020/21 (17 seasons) | 2020/21 |
| 1. Bundesliga | 2015/16, 2023/24 | 2023/24 |
| Serie A | 1986/87, 2015/16 | none |
| Ligue 1 | 2015/16, 2021/22, 2022/23 | 2021/22, 2022/23 |
| Champions League | 18 seasons, 1970/71 to 2018/19: **one match each** (17 finals) | none |
| FIFA World Cup | 1958, 1962, 1970, 1974, 1986, 1990, 2018, 2022 | 2022 |
| UEFA Euro | 2020, 2024 | both |
| Copa America · African Cup of Nations | 2024 · 2023 | AFCON |
| Major League Soccer | 2023 | 2023 |
| Indian Super League · North American League · Liga Profesional · Copa del Rey · UEFA Europa League · FIFA U20 World Cup | 2021/22 · 1977 · 1981, 1997/98 · 3 seasons · 1988/89 · 1979 | none |
| FA Women's Super League | 2018/19, 2019/20, 2020/21, 2023/24 | none |
| Frauen Bundesliga · Liga F · Serie A Women | 2023/24 | none |
| NWSL | 2018, 2023 | none |
| Women's World Cup | 2019, 2023 | 2023 |
| UEFA Women's Euro | 2022, 2025 | both |

Latest match in the whole dataset: **2025-07-27** (UEFA Women's Euro 2025 final, England v Spain).

Coverage is **curated, not representative**: Barcelona alone appears in 531 matches (the Messi-era
La Liga releases), while most clubs appear only in the single full seasons released in 2015/16,
2023/24 or similar. Any league-wide comparison has to stay inside one competition-season.

## 3. Arsenal coverage

| Team name in data | Competition | Season | Matches | Events | Lineups | 360 |
|---|---|---|---|---|---|---|
| Arsenal | Premier League | 2003/2004 | 38 | 38 | 38 | 0 |
| Arsenal | Premier League | 2015/2016 | 38 | 38 | 38 | 0 |
| Arsenal WFC | FA Women's Super League | 2018/2019 | 20 | 20 | 20 | 0 |
| Arsenal WFC | FA Women's Super League | 2019/2020 | 15 | 15 | 15 | 0 |
| Arsenal WFC | FA Women's Super League | 2020/2021 | 22 | 22 | 22 | 0 |
| Arsenal WFC | FA Women's Super League | 2023/2024 | 22 | 22 | 22 | 0 |

Observations:

* **2003/04** contains only Arsenal's 38 matches (the "Invincibles" release): 20 teams appear, but
  each opponent only in its games against Arsenal, so there is **no league context**.
* **2015/16** is a full season: 380 matches, 20 teams. Arsenal's record reconstructed from match
  metadata (W20 D11 L7, GF 65, GA 36, 71 points) agrees with the real final record.
* There is **no Arsenal (men or women) data from the 2024/25 season onwards**, and no Arsenal 360
  data at all. Hudl's May 2026 "free women's leagues" release is the 2023/24 seasons already listed
  above. Recent seasons would need a different source, kept separate from StatsBomb (see `docs/ARCHITECTURE.md`).

**Decision:** Arsenal, Premier League 2015/16. Arsenal itself has enough matches (38), and the other
342 matches of that season give the baseline needed for pattern discovery and comparison later.
2003/04 remains a good secondary showcase. The alternative with more and newer data would be
Bayer Leverkusen 2023/24 (Bundesliga, with 360), but the brief prefers Arsenal and Arsenal's
coverage is sufficient.

## 4. Selected matches (Day 1)

Documented in `config/day1_matches.json` (IDs read from `matches/2/27.json`):

| match_id | Match | Why |
|---|---|---|
| 3754171 | Arsenal 3-0 Manchester United (2015-10-04) | Primary demo: three Arsenal goals, so the shot map shows goals and non-goals |
| 3754217 | Chelsea 2-0 Arsenal (2015-09-19) | Edge cases: an own goal, a red card and a second yellow |
| 3754305 | Liverpool 3-3 Arsenal (2016-01-13) | Different game state: away draw, six goals |

Only these three event and lineup files are downloaded (~9 MB) plus metadata (~7 MB).

## 5. Event schema

Every event has `id, index, period, timestamp, minute, second, type, possession, possession_team,
play_pattern, team`. The rest are present only when relevant. Match 3754171 (3,762 events):

| Key | Events containing it | Meaning |
|---|---|---|
| `player`, `position` | 3,751 (99.7%) | missing on team-level events (Starting XI, Half Start/End, Tactical Shift) |
| `location` | 3,745 (99.5%) | `[x, y]`; missing on the same administrative events |
| `related_events` | 3,646 | ids of linked events (e.g. pass and its ball receipt) |
| `duration` | 2,709 | seconds |
| `under_pressure` | 709 | only written when **true** |
| type objects | `pass` 1,101 · `carry` 831 · `ball_receipt` 143 · `duel` 67 · `shot` 20 · ... | type-specific attributes, e.g. `pass.outcome`, `shot.statsbomb_xg` |

**Event types** (3754171): Pass 1,101 · Ball Receipt* 1,053 · Carry 831 · Pressure 282 ·
Ball Recovery 110 · Duel 67 · Clearance 44 · Dispossessed 35 · Foul Committed 31 · Foul Won 31 ·
Dribble 30 · Block 28 · Dribbled Past 25 · Miscontrol 25 · Goal Keeper 23 · Shot 20 · Interception 6 ·
Substitution 6 · Half Start 4 · Half End 4 · Starting XI 2 · 50/50 2 · Tactical Shift 1 · Shield 1.
Across the three matches we also saw Own Goal For/Against, Bad Behaviour, Player Off/On.

**Important event definitions for metrics** (Events spec v4.0.0):

* A **completed pass has no `pass.outcome`**. Failed outcomes: Incomplete, Out, Pass Offside,
  Unknown, Injury Clearance. So a "missing" outcome is meaningful, not missing data.
* **Shot outcomes:** Goal, Saved, Saved To Post, Saved Off T, Post, Off T, Blocked, Wayward. We count
  Goal, Saved and Saved To Post as on target.
* `pass.goal_assist` / `pass.shot_assist` flag the assisting pass; `shot.key_pass_id` links back.
* `possession` is a sequential id of possession chains with `possession_team`; it also appears on
  the opponent's events during that chain.
* Own goals are separate events: `Own Goal Against` (team that conceded it) and `Own Goal For`
  (team that benefits).

**Coordinate fields:** `location`; `pass.end_location`; `carry.end_location`; `shot.end_location`
(`[x, y]` or `[x, y, z]`; z = height at the goal line); `goalkeeper.end_location`;
`shot.freeze_frame[].location` (player positions at the moment of a shot). 360 files add visible-area
polygons and player positions for every event, but not for Arsenal.

## 6. Player information

Lineups (`lineups/<match_id>.json`, one entry per team): `player_id, player_name, player_nickname,
jersey_number, country, cards[], positions[]`. Each team sheet has 18 players (11 starters,
7 substitutes). `positions` lists spells with `position, from, to, from_period, to_period,
start_reason, end_reason`. Nicknames exist for 13 of 36 players in match 3754171 (e.g. "Nacho
Monreal" for *Ignacio Monreal Eraso*), and we use them for labels.

Events add the player's `position` **per event**, which captures in-game role changes. The
`Starting XI` / `Tactical Shift` events carry the formation (e.g. 4231) and the 11 players with
positions and shirt numbers.

19 Arsenal players appear across the three Day 1 matches (totals in
`data/processed/metrics/arsenal_player_totals_day1.csv`).

## 7. Coordinate orientation (verified before plotting)

Spec, Appendix 2: pitch 120 x 80, (0, 0) top-left, (120, 80) bottom-right, y grows downwards.
The spec does not state the attacking direction, so we checked it on the data
(`footnol.visualization.pitch.orientation_report`):

| Match | Team | Median shot x | Shots at x > 60 | Median goal-kick x | Left-back mean y | Right-back mean y |
|---|---|---|---|---|---|---|
| 3754171 | Arsenal | 103.6 | 100% | 7.0 | 13.5 | 68.3 |
| 3754171 | Man United | 98.2 | 100% | 7.0 | 7.9 | 68.1 |
| 3754217 | Arsenal | 102.4 | 100% | 7.0 | 11.8 | 67.9 |
| 3754217 | Chelsea | 97.9 | 100% | 6.0 | 10.5 | 67.4 |
| 3754305 | Arsenal | 106.7 | 100% | 6.0 | 12.3 | 63.0 |
| 3754305 | Liverpool | 103.0 | 100% | 6.0 | 14.3 | 66.8 |

**Conclusion:** every event is recorded from the acting team's perspective, **attacking left to right**
(both teams' shots near x = 120, goal kicks near x = 6), and **y = 0 is the acting team's left
touchline**. Defensive actions are therefore in the defender's own frame: to compare two teams on one
pitch, one of them must be rotated 180 degrees (`mirror_statsbomb`).

## 8. Validation of our first metrics

| Check | Result |
|---|---|
| Goals from events (shots with outcome Goal + Own Goal For, periods 1-4) vs official score | match in all 3 matches, including Chelsea's own goal |
| Pass attempts, completed passes, shots, xG per team vs `mplsoccer.Sbopen` (independent parser) | identical in all 3 matches |
| `validate_events` (duplicates, periods, pitch bounds, lineup consistency) | no errors or warnings in any match |

## 9. Missing or incomplete data

| Issue | Where | Impact / handling |
|---|---|---|
| Absent keys instead of `null` | all events | normalised to NaN/None; boolean flags default to False *because the spec says they are only written when true* |
| Events without player/location | 0.3% / 0.5% of events (administrative events) | kept; excluded only by functions that need a location |
| **Lineup position spells inconsistent after red cards** | match 3754217: Gabriel (red card 45:44) is listed in an 11-man XI by later `Tactical Shift` events and in lineup spells until the final whistle; Coquelin's spells contradict his half-time substitution | minutes played are derived from **events** (Starting XI, Substitution, cards), not from lineup spells |
| 274 orphan event/lineup files | `events/` has 4,235 files, `matches/` lists 3,961 | not reachable through competition/season metadata; ignored for now |
| Match metadata gaps | referee 5.1%, managers ~1.9%, shot/xy fidelity version 5-6% of all matches | informational only; not used in metrics |
| No ball-out-of-play time, no off-ball positions | events in general | possession time is an estimate (section 10); tracking data is needed for movement |
| No 360 for Arsenal | 2015/16 PL | no freeze-frame-based pressing/space analysis for Arsenal from open data |

## 10. Dataset limitations

1. **Age and selection.** The Arsenal men's data is a decade old (2015/16) or two decades old
   (2003/04). The open data is a curated sample (finals, single seasons, star players), not a
   random sample of football.
2. **Units.** StatsBomb coordinates are on a 120 x 80 grid, not metres. Real pitches vary (Premier
   League pitches are around 105 x 68 m), so metric distances are approximate after rescaling.
3. **Model outputs are the provider's.** `statsbomb_xg` comes from StatsBomb's model; we report it,
   we do not reproduce it.
4. **Possession is not provided as a percentage.** We estimate it two ways (share of pass attempts,
   duration of possession chains); both are estimates and differ by up to ~4 points in our matches.
5. **Minutes** are clock minutes including stoppage time (a full match is ~94-99 minutes), not the
   official 90 used in many per-90 statistics.
6. **Event data only sees the ball.** Heatmaps built from events show on-ball actions, not movement.
7. **No recent data for Arsenal.** A 2025-era Arsenal analysis needs another source and must never be
   merged with StatsBomb numbers.
