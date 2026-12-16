# Regain methodology (Day 6)

How FOOTNOL labels the way each possession began, where it began, which context it carries, and how the
Day 6 statistics were run. Code: `analytics/regains.py` (labels), `analytics/regain_context.py` (zones
and joins), `analytics/regain_analysis.py` (summaries and models), `scripts/run_regain_analysis.py`.
Plan written before the analysis: [DAY6_PLAN.md](DAY6_PLAN.md). Results: [DAY6_REPORT.md](DAY6_REPORT.md).

## 1. Why the label is not read off one event

StatsBomb gives every event a `possession` id and a `possession_team`, but the event that wins the ball
is often filed in the **losing** team's possession. Measured over 380 matches, only 34% of Interceptions,
46% of Duels and 16% of Goal Keeper events sit in the winner's own possession; 77% of Ball Recoveries do,
but only 27% of Ball Recoveries are the winner's first own event. A new possession id does not mean a
change of team either (StatsBomb splits, for example, a keeper's holding phase into several ids). So each
possession is labelled from a short **evidence window** around its first own on-ball event.

## 2. Definitions

* `e1` - the possession's first own on-ball event (`start_index` of the possession table, pipeline 2.8+;
  admin events such as Starting XI, substitutions, Half Start/End are not on-ball).
* **Previous possession** - the possession id of the last on-ball event before `e1` in the same period
  whose possession id differs from the current one. Events are ordered by StatsBomb `index`, never by
  timestamp (simultaneous events keep their index order).
* **Evidence window** - the `WINDOW = 5` on-ball events before `e1` that belong to the previous possession
  or to the current one, plus `e1`. Same period only. Events of any earlier possession are never evidence
  (see §5, the fix made during the analysis).
* T - the team of the possession. "Own" = an event by T; "opponent" = an event by the other team.

## 3. Rules (first match wins)

| # | Label | Condition |
|---|---|---|
| 1 | `restart` | Day 4 origin is a restart type (corner, free kick, throw-in, goal kick, kick-off, penalty) or a drop ball. A restart is never a turnover. |
| 2 | `unknown` | No on-ball event earlier in the period: whether the team changed cannot be established. |
| 2 | `same_team` | The previous possession was also T's: a new id, no regain. |
| 3 | `goalkeeper` | An own Goal Keeper event that ends with the keeper holding the ball: Collected, Smother, Shot Saved (and Off Target / to Post), Save, Saved to Post, Penalty Saved (and to Post), or Keeper Sweeper with outcome Claim / Won / Success / Success In Play. Punches are not holds. |
| 4 | `interception` | An own Interception with outcome Won or Success In Play, or `e1` is a pass of type Interception. Lost In Play / Lost Out never count. |
| 5 | `tackle_duel` | An own Duel of type Tackle with outcome Won or Success In Play, or an own 50/50 with outcome Won or Success To Team. Aerial duels, lost tackles and duels without a confirmed possession outcome do not count. |
| 6 | `opponent_error` | An opponent Miscontrol or Dispossessed (rule 5 wins when T also won a tackle). |
| 7 | `ball_recovery` | An own Ball Recovery that is neither a recovery failure nor offensive, or `e1` is a pass of type Recovery. |
| 8 | `loose_ball_other` | An own offensive Ball Recovery, Clearance or Block. |
| 9 | `unknown` | Nothing above. |

**Broad definition** (sensitivity): rules 4 and 5 accept any Interception or Tackle outcome. Everything
else is unchanged; `regain_type_broad` stores it.

The order is conservative: specific, outcome-confirmed actions (keeper hold, won interception, won
tackle) first; the opponent's own mistake next; StatsBomb's generic Ball Recovery last. `unknown` is
used rather than a guess. Every labelled possession keeps its evidence event (id, type, index, whether it
was the opponent's).

## 4. Locations (kept as separate fields; missing stays missing)

| Field | Meaning |
|---|---|
| `regain_x/y` | Where T won the ball: the evidence event, mirrored into T's frame if it was the opponent's (x → 120 − x, y → 80 − y). For `opponent_error`, the evidence is the opponent's mistake, so the location is T's first located touch after it (`own_touch_after_error`). Without an evidence location: `e1`. |
| `regain_location_source` | `evidence_event`, `own_touch_after_error`, `first_event` or `missing`. |
| `first_event_x/y` | `e1` (= Day 4 `start_x/y`). |
| `prev_end_x/y` | Last located event of the previous possession by that possession's team, mirrored if it was the opponent. |
| `regain_third` | defensive / middle / attacking at x = 40 / 80 (`[0,40)`, `[40,80)`, `[80,120]`). |
| `regain_zone` | third / channel, channels at y = 26.67 / 53.33 (left / centre / right from T's view). |
| `regain_quarter`, `regain_half` | quarters at x = 30 / 60 / 90; halves at x = 60 (sensitivity). |
| `regain_distance_to_goal` | Euclidean distance to the opponent goal centre (120, 40). |

No location is ever filled with zero. In the 31,804 open-play possessions none ended up missing: 25,687
use the evidence event, 3,196 the touch after an opponent error, 2,921 the first own event (2,910 of them
`same_team`, which has no evidence event by definition).

The regain third and the first-own-event third agree for 99.2% of the analysed possessions; 142 of
28,631 differ by more than 20 yards in x (mostly a won tackle or interception filed a few events before
the first own on-ball event). **In this data, "where the ball was won" and "where the possession
started" are almost the same variable.**

## 5. Manual inspection and the changes it caused

Event sequences of every category were read in the raw event order (match id / possession given so they
can be re-checked):

* **interception** - 3754100/53 (a pass of type Interception after an incomplete pass), 3753991/98
  (Liverpool intercept an incomplete free kick; the free kick was its own restart possession),
  3754351/116. Correct.
* **tackle_duel** - 3754206/172 (Tackle Won after the opponent's Dribble Incomplete), 3754303/186,
  3754217/72 (Success In Play after the opponent's Dispossessed: rule 5 before rule 6). Correct.
* **goalkeeper** - 3754160/10 and 3754296/146 (Arsenal's keeper Shot Saved after an opponent shot).
  Correct. **Change 1:** the plan also counted the play pattern *From Keeper*. Inspection showed
  StatsBomb assigns it to every possession of the phase after a keeper's distribution, including the
  *opponent's* interception of that distribution (3754183/172: Watford's interception pass labelled From
  Keeper). The pattern was dropped from the rule (regression test
  `test_from_keeper_play_pattern_alone_is_not_a_goalkeeper_regain`); 122 possessions moved to
  `ball_recovery` and 7 to `interception`.
* **opponent_error** - 3754223/15, 3754336/35, 3754304/174, 3754050/11 (Miscontrol, then the other
  team's Ball Recovery). Correct label. **Change 2:** the plan located the regain at the evidence event,
  which for this category is the opponent's touch; in 3754304/174 Crystal Palace's miscontrol is 30
  yards from where Newcastle actually picked the ball up. The location is now T's first touch after the
  mistake.
* **ball_recovery** - 3754007/7, 3754186/36 (a Recovery-type pass after an opponent's incomplete pass).
  In practice this category is "a loose ball collected after the opponent's pass, clearance or touch went
  astray". It is the largest category (54% of the analysed possessions) and the least specific.
* **same_team** - mostly a keeper's possession split into several ids after a save or a claim
  (3754300/161-164, 3754092/118-120, 3754229/129-130). Not a regain; kept as its own category.
* **unknown (3) and loose_ball_other (51)** - artificial possessions after a goal conceded or a stoppage
  whose first event is a Pressure or Block (3754026/107, 3754031/8, 3754119/120, 3754341/101,
  3754260/69). None reaches the analysed sample (they fail the ≥ 3 events / ≥ 1 pass scope).
* **Change 3 (window):** 351 possessions with a > 20-yard gap between regain and first event were
  listed and a sample was read. In 3753975/95 Bournemouth were dispossessed (possession 93), restarted
  with a goal kick (94) that went astray, and Sunderland collected it (95); the window reached back into
  possession 93 and labelled the goal-kick recovery `opponent_error`. The window is now limited to the
  previous and the current possession (test `test_window_never_reaches_an_earlier_possession`). Effect on
  all 71,503 possessions: ball_recovery +132, opponent_error −71, goalkeeper −47, interception −7,
  tackle_duel −7.

**What this does and does not establish.** Labels follow StatsBomb's own coding. `unknown` is almost
empty because StatsBomb logs a Ball Recovery or a Recovery pass at nearly every change of possession, not
because every regain is understood. The precision of the categories is therefore bounded by StatsBomb's
coding conventions: a `ball_recovery` may hide a deflection or a half-won duel that StatsBomb did not
record as such. No external ground truth (video) was used.

## 6. Context

Reused unchanged from Day 5 (`context.py`, `open_play.py`): game state from earlier possessions only,
15-minute window from the repaired period clock, home/away, opponent, numbers (dismissals strictly before
`e1`), Day 4 `analysis_group`. Joined 1:1 on (match, possession); a duplicate or an unmatched row raises.
A red card before the possession's start survives the join (`test_regain_context`).

## 7. Outcomes and samples

Day 5 definitions and Day 5's **frozen** vertical-speed winsor limits (−5.47, 14.53 yd/s from
`data/processed/directness/frozen_model.json`; not refitted). Primary: path directness (net forward
progression / path length). Secondary: net progression, vertical speed, forward-pass ratio, duration,
pass count, progression per pass, reached attacking third, entered the final third, contains a shot.

Main sample = Day 5's analysed set: open-play origin, ≥ 3 own events, ≥ 1 pass, path length > 0 →
28,631 possessions, 380 matches. All 71,503 possessions are labelled.

## 8. Statistics

* **Summaries** (`group_summary`): per group, possessions, matches, teams, medians, and means with 95%
  match-bootstrap intervals (ratio of sums, 1,000 resamples of matches, seed 2016). Groups under 100
  possessions are flagged `small` and get no interval; they are not compared.
* **Models** (`compare_models`): OLS. Baseline = Day 5's `path_directness ~ team + opponent + game_state
  + minute_window + is_home + numbers` (team and opponent sum-to-zero coded, context treatment-coded, as in Day 5).
  Extended = baseline + `regain_type` (reference ball_recovery) + `regain_third` (reference defensive).
  Both fitted on the Day 4 **training** matches and scored on the **validation** matches: held-out R²,
  MSE, and the R² gain with a 95% interval from resampling validation matches with the fitted models
  held fixed. Design rank and condition number are reported; every level must appear in training.
* **Interaction** type × third only if every training cell has ≥ 200 possessions
  (`interaction_supported`) **and** it lowers validation MSE.
* **Coefficients** (`term_effects`): extended model on training matches, 1,000 match-bootstrap resamples;
  resamples with a rank-deficient design are counted (0 here).
* **Single-team model** (`subset_effects`): Arsenal only, terms type, third, game state, minute window,
  home; no opponent dummies (19 levels on 38 matches left only 43 of 1,000 bootstrap designs full rank).
  The function now refuses when fewer than 90% of resamples are full rank.
* **Language**: associations within this season's event data; nothing here identifies a cause.

## 9. Split history (honest record)

| Use | Matches | Stage |
|---|---|---|
| Day 4 | 228 / 76 / 76 split by `three_way_match_split`, seed 2026 | train / validation / test |
| Day 4 | test matches: clustering evaluation (test stage run 4 times) | used |
| Day 5 | test matches: directness confirmation (test stage run 3 times) and full-season description | used |
| Day 6 | model form chosen on train → validation only; test matches scored **once** after that | re-used, third time |

The Day 6 test-set number is therefore a **re-used held-out check**, not a confirmation: the same 76
matches have informed two earlier days' decisions. A clean confirmation needs data never analysed (for
example, another league season in StatsBomb Open Data) and is proposed, not done. Day 5's frozen results
are not reinterpreted.

## 10. Limitations

* Labels inherit StatsBomb's coding; no video check. `ball_recovery` is broad.
* Regain location ≈ start location (99.2% same third), and path directness mechanically depends on how
  much pitch is left in front of the start (Day 5: path directness vs start x −0.34). A location
  association is to a large extent geometry, not team behaviour.
* Goalkeeper regains occur only in the defensive third, so "goalkeeper" and "defensive-third start" are
  partly confounded; the interaction could not be estimated (empty cells).
* Possession-level OLS with additive effects; within-match dependence is handled by the match bootstrap,
  not modelled. One season, one league.
