# Day 6 plan: possession regain and context

Written before the analysis (2026-12-16), after the audit below. The plan fixes the classification
rules, outcomes, models and sensitivity checks; DAY6_REPORT.md will state any deviation.

## Audit (main at `ff9089e`)

* 207 tests pass locally, Ruff clean. **CI:** the last four runs ended in failure only because the macOS
  job was cancelled ("job was not acquired", GitHub capacity); the Ubuntu job passed in all of them.
  The CI policy question (keep macOS per push or move it to manual/scheduled) is still open with the user.
* Day 5 results and frozen artifacts (`data/processed/directness/`, `frozen_model.json`,
  `final_test_results.json`) are kept as they are; Day 6 writes to `data/processed/regains/` only.
* Reused: possession pipeline (start event, `start_index`, ordered path), open-play classification
  (`open_play.py`), context (`context.py`), directness outcomes (`directness.py`), team/opponent model and
  match bootstrap (`team_effects.py`), Day 4 split (`protocol.py`), figure helpers.
* **Missing for regains:** the normalized events have a generic `outcome` (the event's own detail object:
  interception, duel, 50/50, goalkeeper, dribble) but not `duel.type`, `goalkeeper.type`,
  `ball_recovery.offensive` or `ball_recovery.recovery_failure`. Planned: add `detail_type`,
  `ball_recovery_offensive`, `ball_recovery_failure` to `normalize_events` (pipeline v2.9).
* League counts from the raw JSON (380 matches): Interception Won 3,530 / Success In Play 1,956 /
  Lost In Play 2,135 / Lost Out 1,253 / Success Out 46; Ball Recovery 37,559 plus 3,244 recovery failures,
  140 offensive; Duel Tackle Won 3,750 / Success In Play 5,062 / Lost In Play 3,202 / Lost Out 2,943 /
  Success Out 488; Aerial Lost 16,845; 50/50 Won 87 / Success To Team 110; pass types Recovery 39,385 and
  Interception 3,272; Miscontrol 10,786; Dispossessed 10,520; Goal Keeper Collected 876, Shot Saved
  2,194, Smother 25, Keeper Sweeper 408, Punch 538.

## Classification (`analytics/regains.py`)

For each possession: its first own on-ball event `e1`, the previous possession (event-level possession id
− 1) and an **evidence window** = the 5 events before `e1` plus `e1`, same period, ordered by event index
(never by timestamp). Rules, first match wins:

1. Restart origin (Day 4 `origin` is a restart type or drop ball) → `restart`.
2. Previous possession of the same team → `same_team` (a new possession id, no regain).
3. Goalkeeper: an own Goal Keeper event of type Collected, Smother, Shot Saved / Save variants,
   Penalty Saved, or Keeper Sweeper, or play pattern From Keeper → `goalkeeper`.
4. Interception: an own Interception with outcome Won or Success In Play, or `e1` is a pass of type
   Interception → `interception` (Lost In Play / Lost Out never count).
5. Tackle / duel: an own Duel of type Tackle with outcome Won or Success In Play, or an own 50/50 with
   outcome Won or Success To Team → `tackle_duel`.
6. Opponent error: an opponent Miscontrol or Dispossessed in the window → `opponent_error`.
7. Ball recovery: an own Ball Recovery that is neither a failure nor offensive, or `e1` is a pass of
   type Recovery → `ball_recovery`.
8. Other loose ball: an own offensive Ball Recovery, own Clearance or Block in the window →
   `loose_ball_other`.
9. Otherwise → `unknown`.

Every possession keeps the evidence (event id, type) behind its label. Representative event sequences of
each category will be read by hand and summarised in REGAIN_METHODOLOGY.md.

## Locations

* `regain_x/y` - location of the evidence event, in the possession team's frame (opponent events are
  mirrored: x → 120 − x, y → 80 − y). `first_event_x/y` - first own on-ball event (= Day 4 `start_x/y`).
  `prev_end_x/y` - last on-ball event of the previous possession's team, mirrored when it was the
  opponent. Missing stays missing; `regain_location_source` says which location the zone uses
  (evidence event, else first own event).
* Thirds at x = 40 / 80 (existing convention), 3 x 3 zones with channels at y = 26.7 / 53.3, distance to
  the opponent goal centre (120, 40).

## Outcomes (Day 5 definitions reused)

Primary: path directness. Secondary: net forward progression, vertical speed (= progression per
second), forward-pass ratio, duration, pass count, progression per pass, reached attacking third (and
entered from outside, where the start was outside), contains a shot. Not combined into a score.

## Samples

Main sample: Day 5's analysed open-play possessions (open-play origin, ≥ 3 own events, ≥ 1 pass, path
length > 0). All 71,503 possessions get a regain label and context (full dataset); category counts are
reported for every group, and groups below 100 possessions are flagged as too small.

## Statistics (`analytics/regain_analysis.py`)

* Baseline: `path_directness ~ team + opponent + game_state + minute_window + is_home + numbers` (Day 5).
* Extended: baseline + `regain_type` + `regain_zone` (thirds). Type x zone interaction only for cells
  with at least 200 training possessions, and only if it improves validation error.
* Fit on the Day 4 **training** matches; compare on the **validation** matches by out-of-sample R² and
  mean squared error, with a match-bootstrap interval for the difference. Coefficients with
  1,000-resample match-bootstrap intervals. Collinearity: design rank, condition number, sparse cells.
* **Split history:** the 76 Day 4 test matches were used on Day 4 (clustering evaluation) and Day 5
  (directness confirmation and full-season description). They are evaluated once more at the end as a
  *re-used* held-out set, labelled as such, after the model form is fixed. No result is called
  confirmatory; a clean confirmation needs data never analysed (e.g. another 2015/16 league in StatsBomb
  Open Data), proposed for later.

## Sensitivity (fixed now)

Broad regain definition (any interception or tackle outcome); excluding `unknown`; zone boundaries in
quarters (30 / 60 / 90) and halves; defensive-third-only and attacking-third-only subsets; restart
possessions added as a category; minimum group size 300; outcomes vertical speed, forward-pass ratio and
net progression; leave-one-team-out and dropping the 10% of matches with most possessions.

## Arsenal

Category frequencies and locations vs the league (match-bootstrap intervals), directness after high vs
low regains, regain type after location, by game state, match-to-match variation. Descriptive.

## Deliverables

`regains.py`, `regain_context.py`, `regain_analysis.py`, `scripts/run_regain_analysis.py`, three test
files (edge cases listed in the brief), the 8 figures, `DAY6_REPORT.md`, `REGAIN_METHODOLOGY.md`.
